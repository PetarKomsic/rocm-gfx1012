// FLASH_ATTN_EXT on the card: time per operation and deviation from the CPU, same memory layout as in llama.cpp.
// fa-shapes [heads heads_kv queries n_kv]...     (head size 128, or FA_D)
// fa = plain causal mask (time and error), fr = mask with a window and holes (only the error matters).
// The error limit 1e-4 is 5 times stricter than in test-backend-ops (5e-4); K and V are fp16, so the error is not zero.
// FA_CACHE=folder keeps the CPU results, so later runs do not compute them again.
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

struct shape { int h, hk, nq, kv, ns = 1; }; // ns = number of independent sequences (ne[3])

static ggml_tensor * build(ggml_context * c, ggml_cgraph * g, const shape & s, int d, int reps, ggml_tensor ** in) {
    in[0] = ggml_new_tensor_4d(c, GGML_TYPE_F32, d, s.h, s.nq, s.ns);
    in[1] = ggml_new_tensor_4d(c, GGML_TYPE_F16, d, s.hk, s.kv, s.ns);
    in[2] = ggml_new_tensor_4d(c, GGML_TYPE_F16, d, s.hk, s.kv, s.ns);
    in[3] = ggml_new_tensor_4d(c, GGML_TYPE_F16, s.kv, s.nq, 1, s.ns);
    ggml_tensor * r = nullptr;
    for (int i = 0; i < reps; ++i) {
        r = ggml_flash_attn_ext(c, ggml_permute(c, in[0], 0, 2, 1, 3), ggml_permute(c, in[1], 0, 2, 1, 3), ggml_permute(c, in[2], 0, 2, 1, 3), in[3], 1.0f/sqrtf(d), 0.0f, 0.0f);
        ggml_build_forward_expand(g, r);
    }
    return r;
}

static bool visible(const shape & s, int i, int j, int holes) {
    const int last = std::max(s.kv - s.nq + j, 0);
    if (i > last) return false;
    return !holes || i == last || (i > last - s.kv/2 && (i/40 + j/24) % 3 != 0);
}

int main(int argc, char ** argv) {
    std::vector<shape> o;
    for (int i = 1; i + 3 < argc; i += 4) o.push_back({atoi(argv[i]), atoi(argv[i + 1]), atoi(argv[i + 2]), atoi(argv[i + 3])});
    if (o.empty()) o = {{32, 8, 512, 512}, {32, 8, 512, 2048}, {32, 8, 100, 768}, {32, 8, 40, 256}, {28, 4, 512, 512}, {28, 4, 512, 2048}, {28, 4, 100, 768}, {28, 4, 33, 1024}, {16, 16, 512, 1024}, {32, 16, 65, 512}, {8, 1, 77, 256}, {28, 4, 1, 1024}, {32, 8, 1, 512}, {12, 2, 333, 1536}, {32, 32, 200, 264}, {32, 8, 512, 4096}, {32, 8, 128, 512, 4}, {28, 4, 100, 768, 3},
        {28, 4, 1, 4096}, {40, 8, 1, 4096}, {12, 2, 1, 512}, {24, 8, 1, 2048}, {36, 2, 1, 1024}, {9, 3, 1, 512}, {16, 8, 1, 1024}, {32, 32, 1, 1024}, {28, 4, 2, 1024}, {40, 8, 3, 768}, {24, 8, 5, 512}, {20, 2, 9, 1024}, {28, 4, 16, 512}, {12, 2, 24, 2048}, {28, 4, 3, 512, 2}};

    ggml_backend_t be = ggml_backend_init_by_name("ROCm0", nullptr), cpu = ggml_backend_init_by_name("CPU", nullptr);
    if (!be || !cpu) { printf("no card found\n"); return 1; }
    std::mt19937 rng(1); std::normal_distribution<float> nd;
    std::vector<float> noise(1000003); for (auto & z : noise) z = nd(rng);
    int bad = 0;
    for (const shape & s : o) for (int holes = 0; holes < 2; ++holes) {
        const int d = getenv("FA_D") ? atoi(getenv("FA_D")) : 128, reps = 10;
        std::vector<float> q((size_t) d*s.h*s.nq*s.ns);
        std::vector<ggml_fp16_t> k((size_t) d*s.hk*s.kv*s.ns), v(k.size()), m((size_t) s.kv*s.nq*s.ns);
        for (size_t i = 0; i < q.size(); ++i) q[i] = noise[i % noise.size()];
        for (size_t i = 0; i < k.size(); ++i) { k[i] = ggml_fp32_to_fp16(noise[(i + 500) % 999983]); v[i] = ggml_fp32_to_fp16(noise[(i + 1234) % 999979]); }
        for (int n = 0; n < s.ns; ++n) for (int j = 0; j < s.nq; ++j) for (int i = 0; i < s.kv; ++i) m[((size_t) n*s.nq + j)*s.kv + i] = ggml_fp32_to_fp16(visible(s, i + 8*n, j, holes) || i == 0 ? 0.0f : -INFINITY);

        std::vector<float> y[2]; double ms = 0;
        const char * cache = getenv("FA_CACHE");
        char path[512]; snprintf(path, sizeof(path), "%s/f%c%s-%d-%d-%d-%d-%d.bin", cache ? cache : "", holes ? 'r' : 'a', d == 128 ? "" : getenv("FA_D"), s.h, s.hk, s.nq, s.kv, s.ns);
        for (int b = 0; b < 2; ++b) {
            if (b && cache) {
                y[b].resize(y[0].size());
                FILE * f = fopen(path, "rb"); const bool found = f && fread(y[b].data(), 4, y[b].size(), f) == y[b].size();
                if (f) fclose(f);
                if (found) break;
            }
            ggml_context * c = ggml_init({ggml_tensor_overhead()*(4*reps + 8) + ggml_graph_overhead(), nullptr, true});
            ggml_cgraph * g = ggml_new_graph(c); ggml_tensor * u[4];
            ggml_tensor * r = build(c, g, s, d, b ? 1 : reps, u);
            ggml_backend_t e = b ? cpu : be;
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(c, e);
            const void * p[4] = {q.data(), k.data(), v.data(), m.data()};
            for (int i = 0; i < 4; ++i) ggml_backend_tensor_set(u[i], p[i], 0, ggml_nbytes(u[i]));
            int64_t best = INT64_MAX;
            for (int i = 0; i < (b ? 1 : 6); ++i) {
                const int64_t t = ggml_time_us();
                if (ggml_backend_graph_compute(e, g) != GGML_STATUS_SUCCESS) { printf("computation failed\n"); return 1; }
                best = std::min(best, ggml_time_us() - t);
            }
            if (!b) ms = 1e-3*best/reps;
            y[b].resize(ggml_nelements(r)); ggml_backend_tensor_get(r, y[b].data(), 0, y[b].size()*4);
            ggml_backend_buffer_free(buf); ggml_free(c);
            if (b && cache) if (FILE * f = fopen(path, "wb")) { fwrite(y[b].data(), 4, y[b].size(), f); fclose(f); }
        }
        double e = 0, n = 0, mx = 0;
        for (size_t i = 0; i < y[0].size(); ++i) { const double r = y[0][i] - y[1][i]; e += r*r; n += (double) y[1][i]*y[1][i]; mx = std::max(mx, fabs(r)); }
        const bool ok = e/n < 1e-4; bad += !ok;
        printf("%s %d %d %d %d %.4f nmse %.1e max %.1e%s\n", holes ? "fr" : "fa", s.h, s.hk, s.nq, s.kv, ms, e/n, mx, ok ? "" : "  WRONG");
    }
    return bad > 0;
}
