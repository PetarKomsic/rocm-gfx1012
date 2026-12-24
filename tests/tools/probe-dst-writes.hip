#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdio>
#include <vector>
#define LD4(p) (*(const uint4 *)(p))
static __device__ __forceinline__ float row_part(const char * row, const char * y, int kb, int part) {
    const int j = part/2, half = part%2;
    const uint4 q = LD4(row + kb*144 + 16 + 16*part), h = LD4(row + kb*144);
    const char * yy = y + size_t(kb*8 + 2*j) * 36;
    const unsigned d0 = *(const unsigned *) yy, d1 = *(const unsigned *) (yy + 36);
    const uint4 u0 = LD4(yy + 4 + 16*half), u1 = LD4(yy + 40 + 16*half);
    const unsigned qa[4] = {q.x,q.y,q.z,q.w}, a0[4] = {u0.x,u0.y,u0.z,u0.w}, a1[4] = {u1.x,u1.y,u1.z,u1.w};
    int s0 = 0, s1 = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) { s0 = __builtin_amdgcn_sdot4(qa[i] & 0x0F0F0F0F, a0[i], s0, false); s1 = __builtin_amdgcn_sdot4((qa[i] >> 4) & 0x0F0F0F0F, a1[i], s1, false); }
    return float(s0) * float(h.y & 63) * float(d0 & 255) + float(s1) * float(h.z & 63) * float(d1 & 255) + float(h.x & 255) * float(h.w & 255);
}
template <bool NT> static __device__ __forceinline__ float row_part2(const char * row, const char * y, int kb, int part) {
    if constexpr (!NT) return row_part(row, y, kb, part);
    const int j = part/2, half = part%2;
    typedef unsigned v4 __attribute__((ext_vector_type(4)));
    const v4 q = __builtin_nontemporal_load((const v4 *)(row + kb*144 + 16 + 16*part)), h = __builtin_nontemporal_load((const v4 *)(row + kb*144));
    const char * yy = y + size_t(kb*8 + 2*j) * 36;
    const unsigned d0 = *(const unsigned *) yy, d1 = *(const unsigned *) (yy + 36);
    const uint4 u0 = LD4(yy + 4 + 16*half), u1 = LD4(yy + 40 + 16*half);
    const unsigned a0[4] = {u0.x,u0.y,u0.z,u0.w}, a1[4] = {u1.x,u1.y,u1.z,u1.w};
    int s0 = 0, s1 = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) { s0 = __builtin_amdgcn_sdot4(q[i] & 0x0F0F0F0F, a0[i], s0, false); s1 = __builtin_amdgcn_sdot4((q[i] >> 4) & 0x0F0F0F0F, a1[i], s1, false); }
    return float(s0) * float(h.y & 63) * float(d0 & 255) + float(s1) * float(h.z & 63) * float(d1 & 255) + float(h.x & 255) * float(h.w & 255);
}
static __device__ __forceinline__ float red(float f) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) f += __shfl_xor(f, o, 32);
    return f;
}

enum { NORM, NTSTORE, GLC, ATOMIC, NTLOAD, NTBOTH, SLOAD };
template <int HOW, int EVERY> __global__ void kt(const char * __restrict__ w, const char * __restrict__ y, float * __restrict__ dst, int nb) {
    const int t = threadIdx.x; const char * row = w + size_t(blockIdx.x) * nb * 144; float f = 0;
    for (int kb = t/8; kb < nb; kb += 4) f += row_part2<HOW == NTLOAD || HOW == NTBOTH>(row, y, kb, t%8);
    f = red(f);
    if (t == 0 && blockIdx.x % EVERY == 0) {
        float * d = dst + blockIdx.x;
        if constexpr (HOW == NTSTORE || HOW == NTBOTH) __builtin_nontemporal_store(f, d);
        else if constexpr (HOW == GLC) __atomic_store_n((int *) d, __float_as_int(f), __ATOMIC_RELAXED);
        else if constexpr (HOW == ATOMIC) atomicExch(d, f);
        else *d = f;
    }
}
template <class F> void run(const char * name, F launch, int rows, int nb, size_t total) {
    std::vector<double> v; const size_t bytes = size_t(rows) * nb * 144; const int n = std::min<size_t>(total / bytes, 24);
    for (int r = 0; r < 7; ++r) {
        hipEvent_t a, b; hipEventCreate(&a); hipEventCreate(&b); hipEventRecord(a);
        for (int i = 0; i < n; ++i) launch(i*bytes);
        hipEventRecord(b); hipEventSynchronize(b); float ms; hipEventElapsedTime(&ms, a, b); v.push_back(ms / n);
    }
    std::sort(v.begin(), v.end());
    printf("%-40s %6d x %4d: %7.1f us  %6.1f GB/s\n", name, rows, nb*256, v[3]*1e3, bytes / v[3] / 1e6);
}
int main() {
    const size_t total = size_t(1) << 30; char * w, * y; float * dst;
    if (hipMalloc(&w, total) || hipMalloc(&y, 1 << 20) || hipMalloc(&dst, 1 << 27)) return 1;
    hipMemset(w, 3, total); hipMemset(y, 1, 1 << 20);
#define KT(name, HOW, E) run(name, [&](size_t o) { kt<HOW, E><<<rows, 32>>>(w + o, y, dst, nb); }, rows, nb, total)
    for (auto [rows, nb] : {std::pair{151936, 10}, {9728, 10}, {2560, 38}, {4096, 10}}) {
        KT("plain write in each row", NORM, 1);
        KT("write in every 8th row", NORM, 8);
        KT("write in every 64th row", NORM, 64);
        KT("write in every 1024th row", NORM, 1024);
        KT("write only in row 0", NORM, 1 << 30);
        KT("nontemporal write (slc)", NTSTORE, 1);
        KT("atomic relaxed write", GLC, 1);
        KT("atomicExch", ATOMIC, 1);
        KT("nontemporal read of weights", NTLOAD, 1);
        KT("nontemporal read and write", NTBOTH, 1);
        puts("");
    }
    return hipGetLastError() != hipSuccess;
}
