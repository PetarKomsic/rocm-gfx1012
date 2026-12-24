// Smallest possible test: one kernel writes 0 1 2 3. Based on the report ROCm/TheRock#7472 (mahbd).
#include <hip/hip_runtime.h>
#include <cstdio>

__global__ void fill(int *p) { p[threadIdx.x] = threadIdx.x; }

#define CHECK(call)                                                      \
    do {                                                                 \
        hipError_t e = (call);                                           \
        if (e != hipSuccess) {                                           \
            printf("FAIL %s: %s\n", #call, hipGetErrorString(e));        \
            return 1;                                                    \
        }                                                                \
    } while (0)

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    int *d, h[4] = {-1, -1, -1, -1};
    CHECK(hipMalloc(&d, sizeof h));
    puts("malloc ok");
    hipLaunchKernelGGL(fill, dim3(1), dim3(4), 0, 0, d);
    CHECK(hipGetLastError());
    CHECK(hipDeviceSynchronize());
    CHECK(hipMemcpy(h, d, sizeof h, hipMemcpyDeviceToHost));
    printf("result %d %d %d %d\n", h[0], h[1], h[2], h[3]);
    return !(h[0] == 0 && h[1] == 1 && h[2] == 2 && h[3] == 3);
}
