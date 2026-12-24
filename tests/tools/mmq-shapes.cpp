// MUL_MAT Q4_K/Q5_K/Q6_K/Q8_0 on the card for many matrix shapes: results to a file, time per operation to the output. Used by tests/mmq.sh.
// mmq-shapes OUTPUT [rows columns K]...   (without shapes: the built-in list)
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 2 || argc % 3 != 2) { printf("mmq-shapes OUTPUT [rows columns K]...\n"); return 1; }
    ggml_backend_t be = ggml_backend_init_by_name("ROCm0", nullptr);
    FILE * f = fopen(argv[1], "wb");
    if (!be || !f) { printf("no card or no output file\n"); return 1; }

    struct shape { int m, n, k; bool view; };
    std::vector<shape> o;
    for (int i = 2; i < argc; i += 3) o.push_back({atoi(argv[i]), atoi(argv[i + 1]), atoi(argv[i + 2]), false});
    if (o.empty()) {
    for (int n : {9, 12, 15, 16, 17, 24, 31, 32, 33, 40, 48, 63, 64, 65, 72, 80, 96, 97, 127, 128, 129, 200, 512}) o.push_back({2560, n, 2560, false});
    for (int n : {9, 16, 32, 48, 64, 128, 512}) { o.push_back({1024, n, 2560, false}); o.push_back({9728, n, 2560, false}); }
    for (int m : {1, 2, 31, 32, 33, 127, 128, 129, 255, 1000}) for (int n : {13, 70}) o.push_back({m, n, 512, true});
    for (int n : {10, 64, 100}) { o.push_back({300, n, 256, false}); o.push_back({300, n, 768, true}); }
    }

    std::mt19937 rng(1);
    std::normal_distribution<float> nd;
    std::vector<float> noise(1000003); // random numbers for the input, made once
    for (auto & v : noise) v = nd(rng);
    std::vector<uint8_t> w;
    shape prev = {0, 0, 0, false}; ggml_type prev_type = GGML_TYPE_F32;
    for (ggml_type type : {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0}) for (const shape & s : o) {
        const int reps = 20;
        ggml_context * c = ggml_init({ggml_tensor_overhead()*(reps + 8) + ggml_graph_overhead(), nullptr, true});
        ggml_tensor * a  = ggml_new_tensor_2d(c, type, s.k, s.m);
        ggml_tensor * bv = ggml_new_tensor_2d(c, GGML_TYPE_F32, s.k + (s.view ? 256 : 0), s.n);
        ggml_tensor * b  = s.view ? ggml_view_2d(c, bv, s.k, s.n, bv->nb[1], 0) : bv;
        ggml_cgraph * g = ggml_new_graph(c);
        ggml_tensor * r = nullptr;
        for (int i = 0; i < reps; ++i) ggml_build_forward_expand(g, r = ggml_mul_mat(c, a, b));
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(c, be);
        if (!buf) { printf("out of memory\n"); return 1; }

        // random bits in the blocks, only the scales (fp16 at the end or start of a block) are reasonable
        const size_t block_size = ggml_type_size(type);
        const bool same = prev.m == s.m && prev.k == s.k && prev_type == type;
        prev = s; prev_type = type;
        if (!same) {
            w.resize(ggml_nbytes(a));
            for (size_t i = 0; i + 4 <= w.size(); i += 4) { const uint32_t v = rng(); memcpy(&w[i], &v, 4); }
        }
        for (size_t i = 0; !same && i < w.size(); i += block_size) {
            const ggml_fp16_t d[2] = {ggml_fp32_to_fp16(1e-3f*(1 + rng() % 100)), ggml_fp32_to_fp16(1e-3f*(1 + rng() % 100))};
            memcpy(&w[type == GGML_TYPE_Q6_K ? i + block_size - 2 : i], d, type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K ? 4 : 2);
        }
        std::vector<float> x(ggml_nelements(bv));
        for (size_t i = 0; i < x.size(); ++i) x[i] = i / 32 % 11 == 5 ? 0.0f : noise[i % noise.size()]*(1 + i / 64 % 7); // also blocks of all zeros
        ggml_backend_tensor_set(a, w.data(), 0, w.size());
        ggml_backend_tensor_set(bv, x.data(), 0, x.size()*4);

        int64_t best = INT64_MAX;
        for (int i = 0; i < 6; ++i) {
            const int64_t t = ggml_time_us();
            if (ggml_backend_graph_compute(be, g) != GGML_STATUS_SUCCESS) { printf("computation failed\n"); return 1; }
            best = std::min(best, ggml_time_us() - t);
        }
        std::vector<float> y(ggml_nelements(r));
        ggml_backend_tensor_get(r, y.data(), 0, y.size()*4);
        fwrite(y.data(), 4, y.size(), f);

        // exact computation for some elements: input quantized as on the card (32 values per scale), sum in double
        double error = 0;
        std::vector<float> wf(s.k);
        for (int i = 0; i < s.m; i += (i + 40 >= s.m ? 1 : 97)) {
            ggml_get_type_traits(type)->to_float(&w[i*a->nb[1]], wf.data(), s.k);
            for (int j = 0; j < s.n; j += (j + 9 >= s.n ? 1 : 7)) {
                const float * xj = &x[j*(bv->nb[1]/4)];
                double sum = 0, sum_abs = 0;
                for (int k = 0; k < s.k; k += 32) {
                    float amax = 0;
                    for (int l = 0; l < 32; ++l) amax = std::max(amax, fabsf(xj[k + l]));
                    if (amax == 0) continue;
                    const float d_inv = 127.0f/amax, d = 1.0f/d_inv;
                    for (int l = 0; l < 32; ++l) { const double t = (double) wf[k + l]*d*roundf(xj[k + l]*d_inv); sum += t; sum_abs += fabs(t); }
                }
                const double err = sum_abs > 0 ? fabs(y[(size_t) j*s.m + i] - sum)/sum_abs : fabs(y[(size_t) j*s.m + i]);
                if (!(err <= error)) error = std::isnan(err) ? INFINITY : err; // std::max would silently skip NaN
            }
        }
        printf("%s %d %d %d %.4f %.2e\n", ggml_type_name(type), s.m, s.n, s.k, 1e-3*best/reps, error);
        ggml_backend_buffer_free(buf);
        ggml_free(c);
    }
    fclose(f);
    ggml_backend_free(be);
}
