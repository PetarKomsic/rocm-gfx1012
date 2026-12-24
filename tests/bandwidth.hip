// How many GB/s the card's memory really delivers: each thread reads its own part of the buffer (like a mat-vec kernel).
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdio>
#include <vector>

__global__ void read_all(const uint4 * p, size_t per_group, unsigned * out) {
    const int n = blockDim.x;
    const uint4 * q = p + per_group * blockIdx.x;
    unsigned s = 0;
    for (size_t i = threadIdx.x; i < per_group; i += n) { uint4 v = q[i]; s ^= v.x ^ v.y ^ v.z ^ v.w; }
    if (s == 0x12345678) *out = s; // so the compiler keeps the reads
}

int main() {
    const size_t bytes = size_t(1) << 30;
    uint4 * p; unsigned * out;
    if (hipMalloc(&p, bytes) || hipMalloc(&out, 4) || hipMemset(p, 1, bytes)) return 1;
    for (int block : {32, 64, 128, 256}) for (size_t row_bytes : {1440, 5760, 65536}) {
        const size_t per_group = row_bytes / sizeof(uint4);
        std::vector<double> t;
        for (int r = 0; r < 9; ++r) {
            hipEvent_t a, b; hipEventCreate(&a); hipEventCreate(&b);
            hipEventRecord(a); read_all<<<bytes / row_bytes, block>>>(p, per_group, out); hipEventRecord(b);
            hipEventSynchronize(b); float ms; hipEventElapsedTime(&ms, a, b); t.push_back(ms);
        }
        if (hipGetLastError() != hipSuccess) return 2;
        std::sort(t.begin(), t.end());
        printf("group of %3d threads, %6zu B per group: %6.1f GB/s\n", block, row_bytes, bytes / t[t.size() / 2] / 1e6);
    }
}
