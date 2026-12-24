// Looks for rare wrong results: the same computation many times, each time with a new upload, compared bit by bit with the first.
// fa-stress SECONDS PAUSE_MS [heads heads_kv queries n_kv]...     (head size 128; the pause lets the card go idle)
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include <unistd.h>

struct shape { int h, hk, nq, kv; bool holes; std::vector<float> q, first; std::vector<ggml_fp16_t> k, v, m; long n = 0; };

int main(int argc, char ** argv) {
    if (argc < 7) { printf("fa-stress SECONDS PAUSE_MS [heads heads_kv queries n_kv]...\n"); return 2; }
    const double seconds = atof(argv[1]); const int pause = atoi(argv[2]), d = 128, reps = 10;
    ggml_backend_t be = ggml_backend_init_by_name("ROCm0", nullptr);
    if (!be) { printf("no card found\n"); return 2; }
    std::mt19937 rng(1); std::normal_distribution<float> nd;
    std::vector<shape> o;
    for (int i = 3; i + 3 < argc; i += 4) for (int holes = 0; holes < 2; ++holes) { // plain mask and mask with holes
        shape s; s.holes = holes; s.h = atoi(argv[i]); s.hk = atoi(argv[i + 1]); s.nq = atoi(argv[i + 2]); s.kv = atoi(argv[i + 3]);
        s.q.resize((size_t) d*s.h*s.nq); s.k.resize((size_t) d*s.hk*s.kv); s.v.resize(s.k.size()); s.m.resize((size_t) s.kv*s.nq);
        for (auto & x : s.q) x = nd(rng);
        for (auto & x : s.k) x = ggml_fp32_to_fp16(nd(rng));
        for (auto & x : s.v) x = ggml_fp32_to_fp16(nd(rng));
        for (int j = 0; j < s.nq; ++j) for (int c = 0; c < s.kv; ++c) {
            const int last = s.kv - s.nq + j;
            const bool visible = c <= last && (!holes || c == last || (c > last - s.kv/2 && (c/40 + j/24) % 3 != 0));
            s.m[(size_t) j*s.kv + c] = ggml_fp32_to_fp16(visible ? 0.0f : -INFINITY);
        }
        o.push_back(std::move(s));
    }
    long checks = 0, bad = 0, bad_inputs = 0; const int64_t t0 = ggml_time_us();
    for (size_t round = 0; (ggml_time_us() - t0)*1e-6 < seconds; ++round) {
        shape & s = o[round % o.size()];
        ggml_context * c = ggml_init({ggml_tensor_overhead()*(4*reps + 8) + ggml_graph_overhead(), nullptr, true});
        ggml_tensor * u[4] = {ggml_new_tensor_3d(c, GGML_TYPE_F32, d, s.h, s.nq), ggml_new_tensor_3d(c, GGML_TYPE_F16, d, s.hk, s.kv),
            ggml_new_tensor_3d(c, GGML_TYPE_F16, d, s.hk, s.kv), ggml_new_tensor_2d(c, GGML_TYPE_F16, s.kv, s.nq)};
        ggml_cgraph * g = ggml_new_graph(c); std::vector<ggml_tensor *> r;
        for (int i = 0; i < reps; ++i) {
            r.push_back(ggml_flash_attn_ext(c, ggml_permute(c, u[0], 0, 2, 1, 3), ggml_permute(c, u[1], 0, 2, 1, 3), ggml_permute(c, u[2], 0, 2, 1, 3), u[3], 1.0f/sqrtf(d), 0.0f, 0.0f));
            ggml_build_forward_expand(g, r.back());
        }
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(c, be);
        const void * p[4] = {s.q.data(), s.k.data(), s.v.data(), s.m.data()};
        for (int i = 0; i < 4; ++i) ggml_backend_tensor_set(u[i], p[i], 0, ggml_nbytes(u[i]));
        if (pause) usleep(pause*1000);
        for (int x = 0; x < 3; ++x) {
            if (ggml_backend_graph_compute(be, g) != GGML_STATUS_SUCCESS) { printf("computation failed\n"); return 2; }
            for (int i = 0; i < reps; ++i) {
                std::vector<float> y(ggml_nelements(r[i])); ggml_backend_tensor_get(r[i], y.data(), 0, y.size()*4);
                if (s.first.empty()) s.first = y;
                ++checks; ++s.n;
                if (memcmp(y.data(), s.first.data(), y.size()*4)) {
                    size_t diff = 0, at = 0; double mx = 0;
                    for (size_t j = 0; j < y.size(); ++j) if (y[j] != s.first[j]) { if (!diff++) at = j; mx = std::max(mx, (double) fabsf(y[j] - s.first[j])); }
                    if (++bad <= 20) printf("DIFFERENCE round %zu pass %d operation %d shape %d/%d %dx%d%s: %zu of %zu numbers, first %zu (query %zu head %zu dim %zu), max %.3g\n",
                        round, x, i, s.h, s.hk, s.nq, s.kv, s.holes ? " holes" : "", diff, y.size(), at, at/(d*s.h), at/d%s.h, at%d, mx);
                }
            }
        }
        for (int i = 0; i < 4; ++i) { // are the inputs on the card still the same
            std::vector<char> y(ggml_nbytes(u[i])); ggml_backend_tensor_get(u[i], y.data(), 0, y.size());
            if (memcmp(y.data(), p[i], y.size())) { ++bad_inputs; printf("INPUT %d changed, round %zu\n", i, round); }
        }
        ggml_backend_buffer_free(buf); ggml_free(c);
    }
    printf("checks %ld, different %ld, bad inputs %ld\n", checks, bad, bad_inputs);
    return bad || bad_inputs;
}
