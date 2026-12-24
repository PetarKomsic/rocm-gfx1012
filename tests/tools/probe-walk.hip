#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdio>
#include <vector>
#include <tuple>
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
static __device__ __forceinline__ float red(float f) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) f += __shfl_xor(f, o, 32);
    return f;
}

template <int HOW> __global__ void k1(const char * __restrict__ w, const char * __restrict__ y, float * __restrict__ dst, int nb) {
    const int t = threadIdx.x; const char * row = w + size_t(blockIdx.x) * nb * 144; float f = 0;
    for (int kb = t/8; kb < nb; kb += 4) f += row_part(row, y, kb, t%8);
    f = red(f);
    if (t == 0) dst[blockIdx.x] = f;
}
// persistent thread groups: thread n keeps the result of row n, written only when there are 32 of them or at the end
__global__ void kp(const char * __restrict__ w, const char * __restrict__ y, float * __restrict__ dst, int nb, int rows) {
    const int t = threadIdx.x, step = gridDim.x; float keep = 0; int n = 0; int first = blockIdx.x;
    for (int r = blockIdx.x; r < rows; r += step) {
        const char * row = w + size_t(r) * nb * 144; float f = 0;
        for (int kb = t/8; kb < nb; kb += 4) f += row_part(row, y, kb, t%8);
        f = red(f);
        if (t == n) keep = f;
        if (++n == 32) { dst[first + t*step] = keep; n = 0; first = r + step; }
    }
    if (t < n) dst[first + t*step] = keep;
}

template <int MATS> __global__ void k2(const char * __restrict__ w, const char * __restrict__ y, float * __restrict__ dst, int nb, int rows) {
    const int t = threadIdx.x; float f[MATS] = {};
    for (int kb = t/8; kb < nb; kb += 4)
#pragma unroll
        for (int m = 0; m < MATS; ++m) f[m] += row_part(w + size_t(m*rows + blockIdx.x) * nb * 144, y, kb, t%8);
    float v = 1;
#pragma unroll
    for (int m = 0; m < MATS; ++m) v *= red(f[m]);
    if (t == 0) dst[blockIdx.x] = v;
}
template <int MATS, int N> __global__ void kl(const char * __restrict__ w, const char * __restrict__ y, float * __restrict__ dst, int nb, int rows) {
    __shared__ float res[N];
    const int t = threadIdx.x, step = gridDim.x; int n = 0, first = blockIdx.x;
    for (int r = blockIdx.x; r < rows; r += step) {
        float f[MATS] = {};
        for (int kb = t/8; kb < nb; kb += 4)
#pragma unroll
            for (int m = 0; m < MATS; ++m) f[m] += row_part(w + size_t(m*rows + r) * nb * 144, y, kb, t%8);
        float v = 1;
#pragma unroll
        for (int m = 0; m < MATS; ++m) v *= red(f[m]);
        if (t == 0) res[n] = v;
        ++n;
        if (n == N || r + step >= rows) {
            __syncthreads();
            for (int i = t; i < n; i += 32) dst[first + i*step] = res[i];
            __syncthreads();
            n = 0; first = r + step;
        }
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
    for (auto [rows, nb, mats] : {std::tuple{151936, 10, 1}, {9728, 10, 2}, {2560, 38, 1}, {2560, 16, 1}, {4096, 10, 1}, {1024, 10, 1}}) {
        printf("matrices: %d\n", mats);
        auto both = [&](const char * name, auto f1, auto f2) { mats == 1 ? run(name, f1, rows, nb, total) : run(name, f2, rows*2, nb, total); };
        both("1 row per thread group (stock)", [&](size_t o) { k2<1><<<rows, 32>>>(w + o, y, dst, nb, rows); }, [&](size_t o) { k2<2><<<rows, 32>>>(w + o, y, dst, nb, rows); });
        for (int waves : {220, 308, 352, 396, 440, 528, 616, 704}) { char name[64]; snprintf(name, 64, "persistent thread groups: %d", waves); const int g = std::min(waves, rows);
            both(name, [&](size_t o) { kl<1, 512><<<g, 32>>>(w + o, y, dst, nb, rows); }, [&](size_t o) { kl<2, 512><<<g, 32>>>(w + o, y, dst, nb, rows); }); }
    }
    return hipGetLastError() != hipSuccess;
}
