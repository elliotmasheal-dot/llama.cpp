# VulkanLlama

VulkanLlama is a universal MoE inference runtime for devices with small VRAM.

Project goal: a universal MoE runtime for small-VRAM devices; without adding hardware, use algorithmic optimization to approach the hardware limit.

> 小显存设备的通用MoE运行时，在不增加硬件的基础上通过算法优化性能追硬件上限

The runtime keeps two compute backends only: Vulkan for GPU acceleration and CPU
as the portable fallback. Only MoE (mixture-of-experts) model architectures are
supported.

The approach is memory-efficient MoE inference plus algorithmic optimization:
expert placement and caching, CPU/GPU split execution, memory-mapped and
quantized weights, quantized KV cache, and techniques such as speculative
decoding. The aim is to raise throughput and fit larger contexts on the same
hardware, not to require more or faster hardware.

## Backends

| Backend | Status | Notes |
|---------|--------|-------|
| Vulkan | supported | GPU backend, built with `-DGGML_VULKAN=ON` |
| CPU | supported | always built |

Other GPU and accelerator backends are not part of this project.

## Model support

Only MoE (mixture-of-experts) architectures are supported, loaded from GGUF
files. Dense and non-MoE architectures were intentionally removed from the
runtime.

MoE models with vision support keep it: the vision encoder ships as a separate
mmproj GGUF and is loaded by the `mtmd` runtime, so text-only use pays no extra
memory. See [docs/multimodal.md](docs/multimodal.md).

See [docs/models.md](docs/models.md) for obtaining and quantizing models, and
[docs/development/HOWTO-add-model.md](docs/development/HOWTO-add-model.md) for
adding a new MoE architecture.

## Build

Requirements: CMake 3.14 or newer, a C++17 compiler, and - for the Vulkan
backend - the Vulkan SDK, a Vulkan driver, and `glslc`.

CPU only:

```bash
cmake -B build
cmake --build build --config Release
```

Vulkan + CPU:

```bash
cmake -B build -DGGML_VULKAN=ON
cmake --build build --config Release
```

See [docs/build.md](docs/build.md) for platform-specific setup and build
options.

## Usage

`llama-cli` runs a chat session with a local GGUF MoE model:

```bash
./build/bin/llama-cli -m /path/to/moe-model.gguf -p "Hello"
```

The model and the context are the only required numbers: `--auto-tune` (on by
default) derives the KV cache types, MTP speculative decoding and draft depth,
the draft head precision, the batch sizes, pinned loading and the expert
placement from the model file, the hardware and `-c`. See
[docs/auto-tune.md](docs/auto-tune.md).

```bash
./build/bin/llama-cli    -m /path/to/moe-model.gguf -c 4096 -p "Hello"
./build/bin/llama-server -m /path/to/moe-model.gguf -c 262144 --host 127.0.0.1 --port 8080
```

Every derived parameter can be set explicitly; explicit flags win, and
`--auto-tune off` restores the manual behavior. On small-VRAM devices the
experts stay in host memory automatically; the hot experts can additionally be
cached on the device with `--moe-cache-mib` (see [docs/moe-cache.md](docs/moe-cache.md)).

MoE models with vision support load their projector with `--mmproj`:

```bash
./build/bin/llama-mtmd-cli -m /path/to/moe-model.gguf --mmproj /path/to/mmproj.gguf --image photo.jpg -p "Describe this image." --jinja
```

See [docs/multimodal.md](docs/multimodal.md).

Models can be downloaded from Hugging Face with `-hf` or loaded from a local
file; see [docs/models.md](docs/models.md).

## Decoding

Decoding acceleration is part of the runtime, not an optional extra:

- MTP: models that carry MTP / nextn layers use `--spec-type draft-mtp`, which
  `--auto-tune` enables for them. The server builds a small MTP context from the
  target model, so no separate draft file is needed.
- Greedy n-gram acceleration: `llama-lookup` and `llama-lookahead` accelerate
  repetitive greedy output with token-level lookups, and the `ngram-*` spec
  types are available in `llama-server`.
- Speculative decoding with a draft model stays available through the same
  `-md` / `--spec-type` interface; see
  [docs/speculative.md](docs/speculative.md).

Plain greedy sampling (`--temp 0`) needs no flag and is unaffected.

## Documentation

- [Project goal, scope, and design principles](docs/GOAL.md)
- [Build guide (CPU + Vulkan)](docs/build.md)
- [Obtaining and quantizing models](docs/models.md)
- [MoE cache for small-VRAM devices](docs/moe-cache.md)
- [Baseline performance (Qwen3.6 35B A3B)](docs/baseline.md)
- [Multimodal vision](docs/multimodal.md)
- [Speculative decoding](docs/speculative.md)
- [INI presets](docs/preset.md)
- [Function calling](docs/function-calling.md)
- [Auto-parser](docs/autoparser.md)
- [LLGuidance constrained decoding](docs/llguidance.md)
- [Shell completions](docs/completions.md)
- [GGML operation support per backend](docs/ops.md)
- [PEG parser for model output](docs/development/parsing.md)
- [Adding a model architecture](docs/development/HOWTO-add-model.md)
- [Debugging tests](docs/development/debugging-tests.md)

Tool documentation:

- [llama-cli](tools/cli/README.md)
- [llama-server](tools/server/README.md)
- [quantize](tools/quantize/README.md)
- [GBNF grammars](grammars/README.md)

## License

MIT. VulkanLlama is derived from [llama.cpp](https://github.com/ggml-org/llama.cpp),
Copyright (c) 2023-2026 The ggml authors. See [LICENSE](LICENSE).

Upstream project: [llama.cpp](https://github.com/ggml-org/llama.cpp).
