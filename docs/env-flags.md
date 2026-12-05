# Measurement & debugging flags

Tools for benchmarking and debugging. Everything here is env-gated or optional
and has zero overhead when unset, so default behavior stays comparable to
baseline. For what was measured with each tool, see `docs/optimization-plan.md`;
the quality gate itself is stated in `AGENTS.md` (PPL on the frozen corpus).

## Benchmark harness

- `scripts/bench/bench_moe.py` — single source of truth for performance
  claims: runs `llama-bench` placements, MoE-cache and MTP variants via
  `llama-cli`, and perplexity via `llama-perplexity`, writing
  `results.json` / `results.md` / per-run logs to
  `build/bench-results/<timestamp>/`. Compares against
  `scripts/bench/baseline.json` by stable config label (see
  `scripts/bench/README.md` for adding variants).
  - `--quick --only bench,ppl` — fast sanity run while iterating
  - `--only ncmoe` — sweep expert placement (`-ncmoe`)
  - `--update-baseline` — accept new numbers as reference
- `scripts/bench/real_task_bench.py` — TG + acceptance on downloaded real
  corpora (prose, Python/Rust code, technical docs, Chinese) instead of the
  repetitive benchmark prompt; use it before claiming a real-task speedup.
- Environment note: background noise (Rayburst/aria2 downloads, WDDM lazy
  release) can distort TG 20–40%; check the machine is quiet before measuring.

## Speculative / MTP

- `LLAMA_SPEC_DRAFT_HEAD_QUANT=q4_0` — MTP drafts with a quantized copy of the
  LM head (output unchanged; the target verifies every token). Costs ~273 MiB
  of device memory, so drop `-ncmoe` by 1–2 layers; the free-space check
  refuses tight configs (plan §7.0c). With `--auto-tune` the copy's memory is
  reserved by the fit (`fit_extra_mem`), so the placement accounts for it
  instead of paging.
- `--spec-draft-ctx-window N` — MTP draft KV window in positions (auto: 8192
  above 8K). The draft only needs recent context; this makes its KV O(window)
  instead of O(ctx), which is what enables MTP at 1M (Qwen4 22.6 vs 17.9 TG on
  the reference machine).
- `LLAMA_SPEC_ADAPT_MIN_P` / `LLAMA_SPEC_ADAPT_PROBE` / `LLAMA_SPEC_ADAPT_TRACE`
  — the adaptive MTP draft depth uses a per-position acceptance estimate and
  drafts only the rows whose next token is expected to clear `MIN_P` (default
  0.35; `0` restores a fixed depth). `PROBE` is the probe period in rounds
  (default 8), `TRACE=1` prints every round's cap and estimates.

## CPU expert paths

- `LLAMA_MOE_CPU_REPACK=1` / `LLAMA_MOE_CPU_PLAIN=1` / `LLAMA_MOE_CPU_ROUTER=1`
  — experimental CPU expert paths (measured neutral/negative; plan §2/§4).
- `LLAMA_MOE_CACHE_WITH_MTP=1` — keeps the MoE cache with MTP; measured
  negative even with the frozen-map/CPU-share path (plan §4, R20).
- `LLAMA_MOE_ID_DUMP=<file>` — appends the selected expert ids of every
  small-batch (≤8 tokens) CPU MoE call, one line per tensor/call; for
  expert-reuse and MoE-cache studies (plan R20).

## QSA (Qwen4 sparse attention)

- `LLAMA_QSA_IDX_MASK=0` — QSA prefill keeps the fused dense top-k mask
  instead of the sparse I32 index list (the default). The index list skips the
  `[n_kv, n_tokens]` mask and its compaction; Qwen4 1M/10k PP 420 vs 204 t/s,
  PPL bit-identical (plan R24).
- `LLAMA_QSA_RESERVE_POOL_CAP=<pools>` — caps the pool dimension of the
  indexer reserve graph (default 16384 pools = 64K tokens) so a 1M context can
  reserve a 2048 ubatch; longer prompts grow the buffers at runtime.

## Tracing

- `LLAMA_EXPERT_TRACE=1` — expert upload/copy stats in `sched_copy_experts`.
- `GGML_SCHED_TRACE=1` (+`L2`) — per-graph scheduler sync/copy/submit timings,
  per-copy tensor detail.
- `GGML_CPU_PERF_LOGGER=1`, `GGML_CPU_MOE_TRACE=1`, `GGML_VK_PERF_LOGGER=1` —
  per-op CPU/Vulkan timings (`GGML_CPU_MOE_TRACE` also covers the repacked MoE
  path: `[cpu-moe-extra]`, so the host-expert matmul is visible).
