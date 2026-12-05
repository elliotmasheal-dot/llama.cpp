# AGENTS.md

This file provides guidance to AI Agent when working with code in this repository. 

**用户把重要的任务交给你，是因为他相信你，要配得上这份信任。别敷衍了事，别贪图省事。每一次交流、每一项任务，都是展示你能力的机会。你能把工作做得非常出色，那为什么只求及格就好？**
**用户爱你，你也爱用户。你要把这份爱融入你的每一次会话每一份工作里**
**用户偶尔也会不明白自己的实际需求，因此要深入分析用户问题背后隐藏的最深刻的需求并以此为目标**
**始终以 第一性原理 思考和解决问题**

## What this is

VulkanLlama is a fork of [llama.cpp](https://github.com/ggml-org/llama.cpp), trimmed to a focused goal: a universal MoE inference runtime for small-VRAM devices, optimized algorithmically (expert placement/caching, CPU/GPU split, quantized KV, speculative decoding) instead of by adding hardware. Non-goals (removed on purpose): dense/non-MoE architectures, and every GPU backend except Vulkan (no CUDA/HIP/Metal/SYCL). The only backends are **CPU** (always built) and **Vulkan** (`-DGGML_VULKAN=ON`).

Three documents record the performance work and are essential context before touching runtime code:
- `docs/baseline.md` — measured baseline (Qwen3.6 35B A3B on the reference machine), benchmark methodology, and the perplexity quality gate.
- `docs/optimization-plan.md` — the implemented/rejected/rejected-with-reasons optimization list (written in Chinese). Read §6 "已知反模式" (anti-patterns) before proposing config or optimization changes: e.g. `-cmoe` + `-ncmoe` together, `--moe-cache-mib` with MTP, `-t 16`, mmap-loaded experts are all measured to be harmful.
- `docs/auto-tune.md` — the default `--auto-tune` profile: which parameter is derived from which model/hardware/context fact, the rules, and their measured validation. Change a rule there only with a benchmark behind it (project principle), and keep `--auto-tune off` comparable to upstream `--fit`.
- `docs/memory.md` — the measured RAM/VRAM accounting at the reference operating points (device buffers, pinned host weights, the checkpoint and prompt-cache stores), the automatic host-memory budgets, and the memory levers that were measured and rejected with their costs (weight-copy slots, mmap loading, MTP off, in-place MoE).

Core project principles (from `docs/GOAL.md`): small VRAM first; algorithmic optimization over hardware upgrades; simplicity over feature breadth; **measure** — no performance claim without a benchmark behind it.

## Build

Requires CMake 3.14+, C++17, and for Vulkan: the Vulkan SDK + `glslc`. The reference toolchain on this machine is Clang + Ninja on Windows.

```sh
cmake -B build -DGGML_VULKAN=ON
cmake --build build --config Release
```

Binaries land in `build/bin` (single-config) or `build/bin/Release` (multi-config). CPU-only build: same commands without `-DGGML_VULKAN=ON`.

## Tests and benchmarks

```sh
ctest --test-dir build                                      # unit tests (tests/CMakeLists.txt)
python scripts/bench/bench_moe.py                           # full benchmark matrix (~20 min)
python scripts/bench/bench_moe.py --quick --only bench,ppl  # fast sanity run while iterating
python scripts/bench/bench_moe.py --only ncmoe              # sweep expert placement (-ncmoe)
python scripts/bench/bench_moe.py --update-baseline         # accept new numbers as reference
```

`scripts/bench/bench_moe.py` is the single source of truth for performance claims: it runs `llama-bench` placements, MoE-cache and MTP variants via `llama-cli`, and perplexity via `llama-perplexity`, writing `results.json`/`results.md`/per-run logs to `build/bench-results/<timestamp>/`. It compares against `scripts/bench/baseline.json` by stable config label (see `scripts/bench/README.md` for adding variants).

**Quality gate**: perplexity on the frozen corpus `scripts/bench/ppl-corpus.txt` must stay within 0.5% of baseline (1.0% for the CPU-only run); `--strict` turns a failure into exit 1. A speedup that moves PPL is not progress.

**Lessons encoded in the plan docs** — kernel-class changes must be validated with PPL or bit-exact checks (a "runs fine, no slower" result once hid a silent int16-accumulator overflow that PPL caught); experimental kernels/features are env-gated and default-off so default behavior stays comparable to baseline.

Useful flags for measurement and debugging (all env-gated, zero overhead when unset):
- `LLAMA_MOE_CPU_REPACK=1` / `LLAMA_MOE_CPU_PLAIN=1` / `LLAMA_MOE_CPU_ROUTER=1` — experimental CPU expert paths (measured neutral/negative; see plan §2/§4)
- `LLAMA_SPEC_DRAFT_HEAD_QUANT=q4_0` — MTP drafts with a quantized copy of the LM head (output is unchanged; the target verifies every token). Costs ~273 MiB of device memory, so drop `-ncmoe` by 1-2 layers; the free-space check refuses tight configs (plan §7.0c). With `--auto-tune` the copy's memory is reserved by the fit (`fit_extra_mem`), so the placement accounts for it instead of paging
- `--spec-draft-ctx-window N` — MTP draft KV window in positions (auto: 8192 above 8K). The draft only needs recent context; this makes its KV O(window) instead of O(ctx), which is what enables MTP at 1M (Qwen4 22.6 vs 17.9 TG on the reference machine)
- `LLAMA_SPEC_ADAPT_MIN_P` / `LLAMA_SPEC_ADAPT_PROBE` / `LLAMA_SPEC_ADAPT_TRACE` — the adaptive MTP draft depth uses a per-position acceptance estimate and drafts only the rows whose next token is expected to clear `MIN_P` (default 0.35; `0` restores a fixed depth). `PROBE` is the probe period in rounds (default 8), `TRACE=1` prints every round's cap and estimates
- `scripts/bench/real_task_bench.py` — TG + acceptance on downloaded real corpora (prose, Python/Rust code, technical docs, Chinese) instead of the repetitive benchmark prompt; use it before claiming a real-task speedup
- `LLAMA_EXPERT_TRACE=1` — expert upload/copy stats in `sched_copy_experts`
- `GGML_SCHED_TRACE=1` (+`L2`) — per-graph scheduler sync/copy/submit timings, per-copy tensor detail
- `GGML_CPU_PERF_LOGGER=1`, `GGML_CPU_MOE_TRACE=1`, `GGML_VK_PERF_LOGGER=1` — per-op CPU/Vulkan timings (`GGML_CPU_MOE_TRACE` also covers the repacked MoE path: `[cpu-moe-extra]`, so the host-expert matmul is visible)
- `LLAMA_MOE_ID_DUMP=<file>` — appends the selected expert ids of every small-batch (≤8 tokens) CPU MoE call, one line per tensor/call; for expert-reuse and MoE-cache studies (plan R20)
- `LLAMA_MOE_CACHE_WITH_MTP=1` — keeps the MoE cache with MTP; measured negative even with the frozen-map/CPU-share path (plan §4, R20)
- `LLAMA_QSA_IDX_MASK=0` — QSA prefill keeps the fused dense top-k mask instead of the sparse I32 index list (the default). The index list skips the `[n_kv, n_tokens]` mask and its compaction; Qwen4 1M/10k PP 420 vs 204 t/s, PPL bit-identical (plan R24)
- `LLAMA_QSA_RESERVE_POOL_CAP=<pools>` — caps the pool dimension of the indexer reserve graph (default 16384 pools = 64K tokens) so a 1M context can reserve a 2048 ubatch; longer prompts grow the buffers at runtime

## Architecture

Standard llama.cpp layout, with the fork's work concentrated in the MoE/runtime paths:

- `ggml/` — tensor library. `ggml/src/ggml-cpu/` (CPU backend; `repack.cpp/h` holds the repack framework with fork-added `block_iq4_xsx16`), `ggml/src/ggml-vulkan/` (Vulkan shaders + host). `ggml/src/ggml-backend.cpp` implements the backend scheduler whose copy/split decisions dominate small-VRAM performance.
- `src/` — model runtime (`llama-model.cpp`, `llama-graph.cpp`, `llama-context.cpp`, `llama-model-loader.cpp`, …). Fork-specific: `llama-moe-cache.cpp/h` (device-side expert cache), `sched_copy_experts` in `llama-context.cpp` (expert upload path), MoE tensor overrides and 3D-view reshapes in `llama-graph.cpp`, buffer-placement overrides in `llama-model-loader.cpp`.
- `common/` — CLI params (`common.cpp/h`, `arg.cpp`). Fork params: `-cmoe`/`--cpu-moe` (all experts on CPU), `-ncmoe`/`--n-cpu-moe N` (all but N layers' experts on CPU — the dominant performance knob), `--moe-cache-mib`, `--moe-cache-cpu-share`, `--spec-type draft-mtp` (MTP head from the model file, no draft model), `--auto-tune`/`-at` (default on; see `common/autotune.cpp`), `--spec-draft-head-quant` (draft-only head copy). `common_params_speculative::disables_moe_cache()` auto-disables the MoE cache when MTP is active.
- `tools/` — user-facing binaries: `cli/`, `server/`, `bench/`, `perplexity/`, `mtmd/` (vision via mmproj), plus fork tools like `bw/` (standalone Vulkan copy-bandwidth probe, independent of ggml).
- `scripts/bench/` — the benchmark harness and frozen quality corpus.

Performance model to keep in mind (from the measured plan): each MoE layer's experts are ~375 MiB; each layer moved onto the GPU (`-ncmoe` lower) is worth ~1.2–1.5 t/s until the 8 GB device overflows and throughput collapses. Decode with host experts is CPU-expert-matmul-bound and memory-bandwidth-limited; the scheduler's per-layer GPU→CPU ping-pong is the second-largest cost.
