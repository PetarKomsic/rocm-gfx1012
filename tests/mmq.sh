#!/usr/bin/env bash
# MMQ kernel for Q4_K, Q5_K, Q6_K and Q8_0 against an exact computation on the CPU, for awkward matrix shapes.
# tests/mmq.sh [OLD/libggml-hip.so.1]     with an old library it also prints the times side by side
P=$(cd "$(dirname "$0")/.." && pwd); B=$P/build/llama-gfx1012/bin; d=$P/build/mmq-shapes; mkdir -p "$d"
[ -z "$1" ] || [ -f "$1" ] || { echo "no such file: $1"; exit 1; }
g++ -O2 -march=native -I"$P/src/llama-gfx1012/ggml/include" "$P/tests/tools/mmq-shapes.cpp" -o "$d/mmq-shapes" -L"$B" -lggml -lggml-base -Wl,-rpath,"$B" -Wl,--allow-shlib-undefined || exit 1
"$P/tests/gpu.sh" 120 "$d/mmq-shapes" /dev/null > "$d/new.txt" 2>&1; rm -f "$d/old.txt"
[ -z "$1" ] || LD_PRELOAD=$1 "$P/tests/gpu.sh" 120 "$d/mmq-shapes" /dev/null > "$d/old.txt" 2>&1
# one input for several multiplications: the quantized copy must not be used after the input has changed
g++ -O2 -march=native -I"$P/src/llama-gfx1012/ggml/include" "$P/tests/tools/input-reuse.cpp" -o "$d/input-reuse" -L"$B" -lggml -lggml-base -Wl,-rpath,"$B" -Wl,--allow-shlib-undefined || exit 1
"$P/tests/gpu.sh" 60 "$d/input-reuse" > "$d/input.txt" 2>&1 || { grep -h "WRONG\|gpu.sh" "$d/input.txt"; echo "input-reuse FAILED"; exit 1; }
grep -h gpu.sh "$d"/*.txt
python3 -I - "$d" <<'PY'
import os, sys
d = sys.argv[1]; read = lambda v: [l.split() for l in open(f"{d}/{v}.txt") if l[0] == "q"]
new = read("new"); assert len(new) >= 252, "the test did not finish"
if os.path.exists(f"{d}/old.txt"):
    for s, n in zip(read("old"), new): print(f"{n[0]} {n[1]:>5s} x {n[2]:>3s} x {n[3]:>4s}  {float(s[4]):7.3f} -> {float(n[4]):7.3f} ms  {float(s[4])/float(n[4]):5.2f}x")
bad = [n for n in new if int(n[2]) >= 32 and not float(n[5]) < 1e-6]   # below 32 columns the old kernel runs (scales in fp16)
for n in bad: print("WRONG", *n)
print(f"{len(new)} shapes, largest error of the new kernel {max(float(n[5]) for n in new if int(n[2]) >= 32):.1e}, wrong: {len(bad)}"); sys.exit(bool(bad))
PY
