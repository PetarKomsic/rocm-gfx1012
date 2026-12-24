// One input for several multiplications: the quantized copy may be reused only until the input changes.
// Compares the card with the CPU; the third result is computed after an in-place change of the input.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

int main() {
    const int n = 1024, m = 768;
    std::mt19937 rng(1); std::normal_distribution<float> nd;
    std::vector<float> w(n*m), x(2*n); for (auto & v : w) v = nd(rng); for (auto & v : x) v = nd(rng);
    std::vector<float> y[2][7]; int bad = 0;
    for (int b = 0; b < 2; ++b) {
        ggml_backend_t be = ggml_backend_init_by_name(b ? "CPU" : "ROCm0", nullptr);
        if (!be) { printf("no device found\n"); return 2; }
        ggml_context * c = ggml_init({64*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
        ggml_tensor * w4 = ggml_new_tensor_2d(c, GGML_TYPE_Q4_K, n, m), * w6 = ggml_new_tensor_2d(c, GGML_TYPE_Q6_K, n, m);
        ggml_tensor * u = ggml_new_tensor_1d(c, GGML_TYPE_F32, 2*n), * t = ggml_scale(c, u, 1.0f), * p = ggml_view_1d(c, t, n, 4*n); // p = second half of t
        ggml_tensor * r[7]; ggml_cgraph * g = ggml_new_graph(c); int k = 0;
        auto add = [&](ggml_tensor * a, ggml_tensor * in) { r[k] = ggml_mul_mat(c, a, in); ggml_build_forward_expand(g, r[k++]); };
        add(w4, p); add(w6, p);                                                             // one input, two matrices
        ggml_build_forward_expand(g, ggml_scale_inplace(c, t, -3.0f)); add(w4, p);            // change through another view of the same memory
        add(w6, p);
        ggml_tensor * q = ggml_view_1d(c, t, n, 0); add(w4, q); add(w4, p); add(w4, q);   // two inputs in turn
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(c, be);
        std::vector<char> z(ggml_nbytes(w6));
        for (ggml_tensor * a : {w4, w6}) { ggml_quantize_chunk(a->type, w.data(), z.data(), 0, m, n, nullptr); ggml_backend_tensor_set(a, z.data(), 0, ggml_nbytes(a)); }
        for (int round = 0; round < 2; ++round) { // second round: same graph, new data
            if (round) for (auto & v : x) v = 0.5f - v;
            ggml_backend_tensor_set(u, x.data(), 0, 8*n);
            if (ggml_backend_graph_compute(be, g) != GGML_STATUS_SUCCESS) { printf("computation failed\n"); return 2; }
        }
        for (auto & v : x) v = 0.5f - v; // restore the input for the other device
        for (int i = 0; i < 7; ++i) { y[b][i].resize(m); ggml_backend_tensor_get(r[i], y[b][i].data(), 0, 4*m); }
        ggml_backend_buffer_free(buf); ggml_free(c); ggml_backend_free(be);
    }
    for (int i = 0; i < 7; ++i) {
        double e = 0, s = 0; for (int j = 0; j < m; ++j) { const double d = y[0][i][j] - y[1][i][j]; e += d*d; s += (double) y[1][i][j]*y[1][i][j]; }
        const bool ok = e/s < 1e-4; bad += !ok; printf("multiplication %d  nmse %.1e%s\n", i, e/s, ok ? "" : "  WRONG");
    }
    return bad > 0;
}
