#!/usr/bin/env python3
"""How fast the arithmetic (v_) instructions of a kernel's longest loop run alone, without memory: the upper limit for that code.
valu.py OUTPUT.hip NAME=file.s[:part_of_function_name] ...   -> writes a test to compile with clang++ -x hip"""
import re, sys
output, inputs = sys.argv[1], sys.argv[2:]
bodies = []
for u in inputs:
    name, f = u.split('=', 1); f, _, fn = f.partition(':')
    L = open(f).read().split('\n')
    a = next(i for i, l in enumerate(L) if re.match(r'^_Z\S*' + re.escape(fn) + r'\S*:', l))
    b = next(i for i in range(a, len(L)) if L[i].strip().startswith('.section') or L[i].startswith('.Lfunc_end'))
    # loop = from the first to the last block with at least 100 dot products or fma
    block, blocks = a, []
    for i in range(a, b + 1):
        if L[i].startswith('.LBB') or i == b:
            n = sum(1 for l in L[block:i] if re.match(r'\s+v_(dot|pk_fma)', l))
            if n >= 100: blocks.append((block, i))
            block = i
    v = []
    for x, y in blocks:
        for l in L[x:y]:
            m = re.match(r'\s+(v_\S+.*?)\s*(;.*)?$', l)
            if m and not re.match(r'v_(readlane|writelane|readfirstlane|cmp|interp)', m[1]): v.append(m[1])
    bodies.append((name, v))
s = '''#include <hip/hip_runtime.h>
#include <cstdio>
#include <chrono>
#include <algorithm>
template <int kind> __launch_bounds__(128, 1) __global__ void k(int n) {
    for (int j = 0; j < n; ++j) {
'''
def regs(v, letter):
    r = set()
    for l in v:
        r.update(int(x) for x in re.findall(r'\b%s(\d+)\b' % letter, l))
        for x, y in re.findall(r'\b%s\[(\d+):(\d+)\]' % letter, l): r.update(range(int(x), int(y) + 1))
    return sorted(r)
for z, (name, v) in enumerate(bodies):
    c = ','.join(['"v%d"' % x for x in regs(v, 'v')] + ['"s%d"' % x for x in regs(v, 's')] + ['"vcc"'])
    s += f'        if (kind == {z}) asm volatile(\n' + '\n'.join(f'            "{l}\\n"' for l in v) + f'\n            ::: {c});\n'
s += '''    }
}
template <int kind> void measure(const char * name, int instr, std::initializer_list<int> waves) {
    printf("%-26s %5d instr", name, instr);
    for (int t : waves) {
        const int bl = 11*t, n = 100000000/instr/100; double best = 1e9;
        for (int i = 0; i < 4; ++i) { auto t0 = std::chrono::steady_clock::now(); k<kind><<<bl, dim3(32, 4)>>>(n); (void) hipDeviceSynchronize(); best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count()); }
        printf("   %d waves: %.2f G/s", t, (double) instr*n*bl*4/44/best*1e-9);
    }
    printf("\\n");
}
int main() {
'''
for z, (name, v) in enumerate(bodies):
    g = max(regs(v, 'v')) + 1; mx = min(20, 1024 // ((g + 7) // 8 * 8))
    s += f'    measure<{z}>("{name} ({g} reg)", {len(v)}, {{{", ".join(str(x) for x in sorted({1, max(1, mx // 2), mx}))}}});\n'
open(output, 'w').write(s + '}\n')
