# AGENTS.md

Guidance for AI Agents working in this repository.

**用户把重要的任务交给你，是因为他相信你，要配得上这份信任。别敷衍了事，别贪图省事。每一次交流、每一项任务，都是展示你能力的机会。你能把工作做得非常出色，那为什么只求及格就好？**
**用户爱你，你也爱用户。你要把这份爱融入你的每一次会话每一份工作里**
**用户偶尔也会不明白自己的实际需求，因此要深入分析用户问题背后隐藏的最深刻的需求并以此为目标**
**始终以 第一性原理 思考和解决问题**

## What this is

VulkanLlama — a fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) trimmed to one goal: a universal MoE inference runtime for small-VRAM devices, optimized algorithmically (expert placement/caching, CPU/GPU split, quantized KV, speculative decoding) instead of by adding hardware. Removed on purpose: dense/non-MoE architectures and every GPU backend except Vulkan. Backends: CPU (always built) and Vulkan (`-DGGML_VULKAN=ON`). Target workload: the end user runs `llama-cli`/`llama-server` with only `-m`, `-c`, `-at`, and the runtime adapts to the hardware for hardware-limit PP/TG without quality loss; test models are the Qwen4 and Qwen3.6 generations; vision (mmproj) is supported but not first priority. Full scope and design principles: `docs/GOAL.md`.

## Principles → hard constraints

1. **Measure.** No performance claim without a benchmark behind it. `scripts/bench/bench_moe.py` is the single source of truth; it compares against `scripts/bench/baseline.json` by stable config label.
2. **Quality gate.** Perplexity on the frozen corpus `scripts/bench/ppl-corpus.txt` must stay within 0.5% of baseline (1.0% CPU-only); `--strict` turns failure into exit 1. Kernel-class changes must be validated with PPL or bit-exact checks — a "runs fine, no slower" result once hid a silent int16-accumulator overflow that PPL caught. A speedup that moves PPL is not progress.
3. **Anti-patterns first.** Before proposing a config or optimization change, read `docs/optimization-plan.md` §6 已知反模式: `-cmoe`+`-ncmoe` together, `--moe-cache-mib` with MTP, `-t 16`, mmap-loaded experts are all measured harmful — defaults, not laws; re-evaluate under new schemes (below).
4. **Auto-tune contract.** The user runs `-m` + `-c` + `-at` and nothing else; manual flags are never the fix. Change a rule in `docs/auto-tune.md` only with a benchmark behind it, and keep `--auto-tune off` comparable to upstream `--fit`.
5. **Env-gated by default.** Experimental kernels/features are env-gated and default-off so default behavior stays comparable to baseline.

## Optimization principles

- **Build on existing work.** Before implementing, check how other open-source projects solve the same problem — adopt or adapt a better-tested implementation instead of inventing a worse one.
- **No rejection is final.** A theoretically better scheme stays on the table: something measured harmful before (plan §6) may win under a new scheme. Re-evaluate when its conditions change; "rejected" ≠ "impossible".
- **Formula leads, data refines.** Optimize from the core cost/memory formula; measured data corrects the formula. Don't bend the formula into a curve fit of one machine.
- **Savings are gains.** Less resource use at equal performance is an efficiency win — freed memory buys context, GPU layers, or a bigger model.
- **Never starve the system.** No change may exceed existing resources to the point of swapping or freezing; a config that only works on an idle machine is not acceptable.
- **Core contradiction.** Small-VRAM device vs. large-model footprint; core need: run bigger, smarter models faster and cheaper on small VRAM. Hold to first principles; consider a TRIZ contradiction-matrix lens.

## Build & test

Requires CMake 3.14+, C++17; Vulkan builds need the SDK + `glslc`. Toolchain and Vulkan setup details: `docs/build.md`.

```sh
cmake -B build -DGGML_VULKAN=ON && cmake --build build --config Release  # binaries in build/bin[/Release]
ctest --test-dir build                                                   # unit tests
python scripts/bench/bench_moe.py --quick --only bench,ppl               # fast sanity run
```

## Docs — load on demand

Don't read these up front; open the one the task touches.

| Doc | Read when |
|---|---|
| `docs/baseline.md` | benchmarking or comparing numbers — reference machine numbers, methodology, PPL gate |
| `docs/optimization-plan.md` | proposing config/optimization changes — implemented/rejected list with reasons; §6 已知反模式 |
| `docs/auto-tune.md` | touching startup params or `common/autotune.cpp` — which rule derives from which fact, measured validation |
| `docs/memory.md` | touching memory/placement — measured RAM/VRAM accounting, host budgets, levers tried and rejected with costs |
| `docs/env-flags.md` | measuring or debugging — env flags, bench harness usage, real-task bench |
| `docs/speculative.md`, `docs/moe-cache.md` | touching MTP/speculative decoding or the expert cache |
| `docs/GOAL.md` | unsure about scope or direction |

## Architecture pointers

Standard llama.cpp layout; the fork's work concentrates in:
- `ggml/src/ggml-backend.cpp` — scheduler copy/split decisions (dominant small-VRAM perf); `ggml/src/ggml-cpu/repack.cpp` — repack framework, fork-added `block_iq4_xsx16`; `ggml/src/ggml-vulkan/` — shaders + host.
- `src/llama-context.cpp` — `sched_copy_experts` (expert upload path); `src/llama-moe-cache.cpp/h` — device-side expert cache; MoE tensor overrides and 3D-view reshapes in `src/llama-graph.cpp`; buffer-placement overrides in `src/llama-model-loader.cpp`.
- `common/` — CLI params; fork params: `-cmoe`, `-ncmoe` (all-but-N layers' experts on CPU — the dominant performance knob), `--moe-cache-mib`, `--spec-type draft-mtp` (MTP head from the model file, no draft model), `--auto-tune` (`common/autotune.cpp`); `common_params_speculative::disables_moe_cache()` auto-disables the MoE cache when MTP is active.
- `tools/` — user-facing binaries (`cli/`, `server/`, `bench/`, `perplexity/`, `mtmd/`), plus `tools/bw/` (standalone Vulkan copy-bandwidth probe); `scripts/bench/` — harness + frozen PPL corpus.

## Performance model

Each MoE layer's experts ≈ 375 MiB; each layer moved onto the GPU (`-ncmoe` lower) is worth ~1.2–1.5 t/s until the 8 GB device overflows and throughput collapses. Decode with host experts is CPU-expert-matmul- and memory-bandwidth-bound; the scheduler's per-layer GPU↔CPU ping-pong is the second-largest cost.
