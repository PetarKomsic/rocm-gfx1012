// MUL_MAT PTQ1_0 on the card against an exact computation, for awkward matrix shapes. The error is given relative to the rounding noise of the input.
// g++ -O2 -march=native -fopenmp -Isrc/llama-prism/ggml/include tests/tools/ptq1_0-shapes.cpp -Lbuild/prism-hip/bin -lggml -lggml-base -Wl,-rpath,$PWD/build/prism-hip/bin -Wl,--allow-shlib-undefined
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

int main() {
    ggml_backend_t be = ggml_backend_init_by_name("ROCm0", nullptr);
    if (!be) { printf("no card\n"); return 1; }
    struct shape { int m, n, k; bool view; };
    std::vector<shape> o;
    for (int k : {128, 1024, 2048, 3072, 5120, 6144, 7168, 10240, 17408}) for (int m : {1, 2, 3, 31, 100, 1000}) o.push_back({m, 1, k, false}); // generation
    o.push_back({30000, 1, 5120, false}); // more rows than fit into the shared memory at once
    for (int n : {9, 16, 17, 31, 32, 33, 64, 65, 80, 81, 96, 97, 127, 129, 200}) { o.push_back({1500, n, 1024, false}); o.push_back({5120, n, 640, true}); }
    for (int m : {1, 31, 32, 33, 127, 128, 129}) for (int n : {13, 70}) o.push_back({m, n, 384, true});

    std::mt19937 rng(1); std::normal_distribution<float> nd; double worst = 0; int bad = 0;
    for (const shape & s : o) {
        ggml_context * c = ggml_init({ggml_tensor_overhead()*8 + ggml_graph_overhead(), nullptr, true});
        ggml_tensor * a = ggml_new_tensor_2d(c, GGML_TYPE_PTQ1_0, s.k, s.m), * bv = ggml_new_tensor_2d(c, GGML_TYPE_F32, s.k + (s.view ? 256 : 0), s.n);
        ggml_tensor * r = ggml_mul_mat(c, a, s.view ? ggml_view_2d(c, bv, s.k, s.n, bv->nb[1], 0) : bv);
        ggml_cgraph * g = ggml_new_graph(c); ggml_build_forward_expand(g, r);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(c, be);
        std::vector<uint8_t> w(ggml_nbytes(a)); std::vector<float> x(ggml_nelements(bv)), y(ggml_nelements(r)), f(size_t(s.m)*s.k);
        for (size_t i = 0; i < w.size(); i += 28) {
            for (int j = 0; j < 24; ++j) w[i + j] = ((rng() % 243)*256 + 242)/243;
            for (int j = 24; j < 26; ++j) w[i + j] = ((rng() % 81)*3*256 + 242)/243;
            const ggml_fp16_t d = ggml_fp32_to_fp16(1e-3f*(1 + rng() % 100)*(rng() % 2 ? 1 : -1)); memcpy(&w[i + 26], &d, 2);
        }
        for (auto & v : x) v = nd(rng)*(rng() % 100 ? 1 : 8);
        ggml_get_type_traits(GGML_TYPE_PTQ1_0)->to_float(w.data(), f.data(), f.size());
        ggml_backend_tensor_set(a, w.data(), 0, w.size()); ggml_backend_tensor_set(bv, x.data(), 0, x.size()*4);
        ggml_backend_graph_compute(be, g); ggml_backend_tensor_get(r, y.data(), 0, y.size()*4);
        double e = 0, z = 0;
#pragma omp parallel for reduction(+ : e, z)
        for (int j = 0; j < s.n; ++j) for (int i = 0; i < s.m; ++i) {
            double t = 0; for (int l = 0; l < s.k; ++l) t += double(f[size_t(i)*s.k + l])*x[size_t(j)*bv->ne[0] + l];
            const double q = y[size_t(j)*s.m + i] - t; e += q*q; z += t*t;
        }
        // expected error from rounding the input: step^2/12 per value, with the steps the two kernels use
        const bool vec = s.n == 1 && s.k % 1024 == 0; double noise = 0, power = 0;
        for (int j = 0; j < s.n; ++j) for (int l = 0; l < s.k; l += 128) {
            double sum = 0, max = 0; for (int i = 0; i < 128; ++i) { const double v = std::fabs(x[size_t(j)*bv->ne[0] + l + i]); sum += v; max = std::fmax(max, v); power += v*v; }
            const double step = vec ? std::fmax(sum/32600, max/8191) : max/127; noise += 128*step*step/12;
        }
        e = e/z/(noise/power); if (!(e <= worst)) worst = e;
        const double limit = s.m*s.n >= 1000 ? 1.3 : 12; // a few results scatter more
        if (!(e < limit)) { ++bad; printf("WRONG %d x %d x %d: %.2f\n", s.m, s.n, s.k, e); }
        ggml_backend_buffer_free(buf); ggml_free(c);
    }
    printf("%zu shapes, wrong: %d, largest error %.2f of the expected rounding noise\n", o.size(), bad, worst);
    return bad != 0;
}
