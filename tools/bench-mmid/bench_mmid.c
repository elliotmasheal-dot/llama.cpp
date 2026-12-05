// micro-benchmark: CPU MUL_MAT_ID at decode shapes, DRAM-resident weights.
// usage: bench_mmid [n_threads] [MB_total] [batch] [pinned]
//   pinned=1: all tokens select the SAME 8 experts (measures duplicate-dequant
//   cost at fixed bytes); pinned=0: random selection per pass (decode-like,
//   4 tokens x 8 slots spread over ~30 distinct experts)
// measures the deployed-path rate (allocator + wrapper + TLB + DRAM),
// to compare against test-quantize-perf's L2-resident kernel ceiling.
#include "ggml.h"
#include "ggml-cpu.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_sec(void) {
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

int main(int argc, char ** argv) {
    const int  nth    = argc > 1 ? atoi(argv[1]) : 8;
    const int  mb_tot = argc > 2 ? atoi(argv[2]) : 800;   // simulated model size
    const int  batch  = argc > 3 ? atoi(argv[3]) : 4;     // tokens per pass
    const int  pinned = argc > 4 ? atoi(argv[4]) : 0;    // 1: same 8 experts every token/pass
    // optional argv[5]: weight type name (default q4_k; iq4_nl compares the Qwen4 file)
    enum ggml_type wtype = GGML_TYPE_Q4_K;
    if (argc > 5) {
        if (strcmp(argv[5], "iq4_nl") == 0)       wtype = GGML_TYPE_IQ4_NL;
        else if (strcmp(argv[5], "iq4_xs") == 0)  wtype = GGML_TYPE_IQ4_XS;
        else if (strcmp(argv[5], "q5_k") == 0)    wtype = GGML_TYPE_Q5_K;
        else if (strcmp(argv[5], "q8_0") == 0)    wtype = GGML_TYPE_Q8_0;
        else if (strcmp(argv[5], "q4_0") == 0)    wtype = GGML_TYPE_Q4_0;
    }
    const int  n_exp  = 256;
    const int  n_used = 8;
    const int64_t K = 2048, R = 512;   // gate-shaped expert: [K, R, n_exp]

    ggml_time_init();

    // simulate a big host model: fill mb_tot of dummy pages, then place the
    // expert tensor inside so reads come from DRAM-cold regions
    size_t dummy = (size_t) mb_tot * 1024 * 1024;
    char * dummy_buf = (char *) malloc(dummy);
    memset(dummy_buf, 1, dummy);

    const size_t row_bytes = ggml_row_size(wtype, K);
    const size_t expert_bytes = row_bytes * R;
    const size_t wbytes = expert_bytes * n_exp;

    struct ggml_init_params ip = { 16*1024*1024, NULL, /*no_alloc=*/true };
    struct ggml_context * ctx = ggml_init(ip);

    // allocate outside the ctx with plain malloc (DRAM), then wrap
    uint8_t * wdata = (uint8_t *) malloc(wbytes);
    // random-ish quantized payload (noisy so nothing is zero-optimized)
    {
        unsigned seed = 12345;
        for (size_t i = 0; i < wbytes; i++) {
            seed = seed * 1664525u + 1013904223u;
            wdata[i] = (uint8_t) (seed >> 24);
        }
    }

    struct ggml_tensor * w = ggml_new_tensor_3d(ctx, wtype, K, R, n_exp);
    w->data = (void *) wdata;

    struct ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, n_used, batch);
    x->data = malloc(ggml_nbytes(x));
    {
        float * xf = (float *) x->data;
        for (int64_t i = 0; i < K * n_used * batch; i++) xf[i] = (float) ((i * 2654435761u) % 17 - 8) / 8.0f;
    }
    struct ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, batch);
    ids->data = malloc(ggml_nbytes(ids));
    {
        int32_t * idf = (int32_t *) ids->data;
        unsigned seed = 777;
        for (int b = 0; b < batch; b++) {
            for (int e = 0; e < n_used; e++) {
                seed = seed * 1103515245u + 12345u;
                idf[b * n_used + e] = pinned ? e : (int) ((seed >> 16) % n_exp);
            }
        }
    }

    struct ggml_tensor * out = ggml_mul_mat_id(ctx, w, x, ids);
    out->data = malloc(ggml_nbytes(out));

    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);

    struct ggml_threadpool_params tp = ggml_threadpool_params_default(nth);
    struct ggml_threadpool * tpool = ggml_threadpool_new(&tp);
    if (!tpool) { fprintf(stderr, "threadpool failed\n"); return 1; }

    struct ggml_cplan plan = ggml_graph_plan(gf, nth, tpool);
    plan.work_data = (uint8_t *) malloc(plan.work_size + 64);

    // warmup
    ggml_graph_compute(gf, &plan);

    const int iters = 30;
    double t_best = 1e9;
    double bytes_best = 0.0;
    for (int it = 0; it < iters; it++) {
        // rotate the expert selection every pass so reads are DRAM-cold
        int32_t * idf = (int32_t *) ids->data;
        unsigned seed = (unsigned) (it * 7919 + 3);
        uint8_t seen[256] = {0};
        int distinct = 0;
        for (int b = 0; b < batch; b++) {
            for (int e = 0; e < n_used; e++) {
                int pick;
                if (pinned) {
                    pick = e;
                } else {
                    seed = seed * 1103515245u + 12345u;
                    pick = (int) ((seed >> 16) % n_exp);
                }
                idf[b * n_used + e] = pick;
                if (!seen[pick]) { seen[pick] = 1; distinct++; }
            }
        }
        const double t0 = now_sec();
        ggml_graph_compute(gf, &plan);
        const double dt = now_sec() - t0;
        if (dt < t_best) {
            t_best = dt;
            bytes_best = (double) distinct * expert_bytes;
        }
    }

    // NOTE: the weight bytes actually read are distinct x expert_bytes
    // (4 tokens x 8 slots land on ~30 distinct experts, not 8)
    fprintf(stderr, "threads=%d batch=%d pinned=%d type=%s pass_time=%.3f ms  distinct=%d expert_reads=%.1f MB/pass  rate=%.2f GB/s (weights only)\n",
            nth, batch, pinned, ggml_type_name(wtype), t_best * 1e3, (int) (bytes_best / expert_bytes), bytes_best / 1e6, bytes_best / t_best / 1e9);

    // per-pass over 30 layers equivalent: report ms/layer too
    fprintf(stderr, "per-layer (8 experts, %d rows, K=%lld): %.3f ms\n", R, (long long) K, t_best * 1e3);

    free(plan.work_data);
    ggml_threadpool_free(tpool);
    ggml_free(ctx);
    free(wdata);
    free(dummy_buf);
    return 0;
}
