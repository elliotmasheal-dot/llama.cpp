# Project Goal

## Objective

VulkanLlama is a universal MoE inference runtime for devices with small VRAM.

The project goal, in the original words:

> 小显存设备的通用MoE运行时，在不增加硬件的基础上通过算法优化性能追硬件上限

In English: a universal MoE runtime for small-VRAM devices; without adding
hardware, use algorithmic optimization to approach the hardware limit.

Concretely, the runtime should let a user run MoE models on the hardware they
already have - consumer GPUs with little VRAM, integrated GPUs, or unified
memory systems - and get as close to that hardware's limit as the software can
get. Performance work therefore focuses on the algorithm side: memory layout,
expert placement and caching, scheduling, cache management, and decoding
strategy. This is a direction and a goal, not a claim that any particular
speedup has already been reached.

The core contradiction (TRIZ lens): **small device VRAM vs. the large
resource footprint of large models**. The core need: run bigger, smarter
models faster and with fewer resources on small VRAM. Every optimization is an
attempt to resolve this contradiction without adding hardware, and first
principles - what bytes must move, where, and why - decide the argument.

## Target workload

- Runtime: a single binary with exactly two backends, Vulkan (GPU) and CPU,
  running MoE models from GGUF files.
- Final usage: `llama-cli` / `llama-server` invoked with only `-m` (model),
  `-c` (context), and `-at` (auto-tune). The runtime derives everything else
  from the model and the hardware and reaches the best performance those
  inputs allow. Manual flags exist for development; they are never part of
  the user contract.
- Test models: the Qwen4 and Qwen3.6 generations (both are available for
  benchmarking on the reference machine).
- Vision input through mmproj is in scope but not the first priority.
- Target metric: hardware-limit PP (prompt processing) and TG (token
  generation) throughput, without quality loss (PPL gate as in AGENTS.md).

## Scope

- MoE model architectures only, loaded from GGUF files.
- Two compute backends: Vulkan (GPU) and CPU. Both can be built into the same
  binary.
- Text generation and inference, plus vision input through an mmproj projector:
  `llama-cli`, `llama-mtmd-cli`, `llama-server`, and the related command-line
  tools.
- Decoding acceleration: MTP (multi-token prediction) heads, n-gram
  lookup/lookahead greedy decoding, and speculative decoding are part of the
  runtime.
- Small-VRAM devices first: the runtime must degrade gracefully when the model
  and the context do not fit in device memory.

## Non-goals

- Dense (non-MoE) transformer architectures. Their support was removed on
  purpose; this is not a general-purpose LLM runtime.
- GPU backends other than Vulkan (CUDA, HIP/ROCm, Metal, SYCL, OpenCL, CANN,
  OpenVINO, WebGPU, and similar). They are not planned.
- Training or fine-tuning. Quantization is supported for inference only.
- Audio, speech, and music input or output. Only vision input through an mmproj
  projector is kept.
- Vision-only (non-MoE) models. The text model must be a supported MoE
  architecture.

## Design principles

- Small VRAM first. Prefer memory-mapped weights, CPU/GPU split execution
  (`-ngl`, `-cmoe`), an expert cache (`--moe-cache-mib`), and quantized KV
  cache (`-ctk`, `-ctv`) so that the model and context fit before optimizing
  raw speed.
- Algorithmic optimization over hardware upgrades. When something is slow,
  look for better placement, caching, batching, or decoding before asking for
  more memory or a faster device.
- Simplicity over feature breadth. A small backend set and a single model
  family keep the code base maintainable and the failure modes few. A simple
  change that solves most of a problem is preferred over a complex one that
  solves all of it.
- Measure. Changes are justified with measurements, not assumptions. No
  performance numbers are promised without a benchmark behind them.
- Build on existing work. Before implementing an algorithm, check how other
  open-source projects solve the same problem. Someone may already have a
  better-tested implementation - reuse or adapt it instead of inventing a
  worse one.
- No rejection is final. A theoretically better scheme stays on the table.
  Something measured negative earlier may win under a new scheme, because the
  codebase, the models, or the hardware have moved since. Entries in
  `docs/optimization-plan.md` are "rejected under these conditions", not
  "impossible"; re-evaluate when those conditions change.
- The formula leads, measurement refines. Optimization starts from the core
  cost/memory formula - what bytes move, where, at what cost. Benchmark data
  is used to correct and refine the formula. Do not bend the formula into a
  curve fit of one machine's measurements; when measurement and formula
  disagree, first find out why before trusting either.
- Fewer resources at equal performance is also a gain. Memory or bandwidth
  saved is budget for more context, more GPU layers, or a bigger model - the
  real currency on small-VRAM devices.
- Never starve the system. No optimization or configuration may exceed the
  machine's existing resources to the point of swapping or freezing. A config
  that only works when nothing else runs is not acceptable; degrade
  gracefully before overflow.
- Stay close to upstream. VulkanLlama is a fork of
  [llama.cpp](https://github.com/ggml-org/llama.cpp); shared code and file
  formats are kept compatible where the goal allows it.
