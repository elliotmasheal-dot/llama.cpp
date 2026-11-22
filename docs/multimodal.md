# Multimodal vision

VulkanLlama supports vision input for MoE models that ship a multimodal
projector (mmproj) file. The text model itself stays a regular MoE GGUF; the
vision encoder is a separate mmproj GGUF, so a MoE runtime without a projector
uses no extra memory.

The vision runtime lives in the `mtmd` library. The `clip` architecture in
`libllama` is a quantize-only stub: it lets `llama-quantize` open mmproj GGUFs,
but it never runs inference. Encoders are implemented in `tools/mtmd/models/`.

Examples of MoE models with vision: Gemma 4, Llama 4, Qwen3-VL-MoE, MiniMax-M3,
Inkling 2 and other MoE architectures in `tools/mtmd/models/`. The text-side
architecture must be one of the MoE architectures listed in
[docs/models.md](models.md).

## Running

`llama-mtmd-cli` is a single-turn multimodal CLI:

```sh
./build/bin/llama-mtmd-cli \
    -m moe-model.gguf \
    --mmproj mmproj-model.gguf \
    --image photo.jpg \
    -p "Describe this image." \
    --jinja \
    -ngl 99
```

Most MoE chat templates are Jinja-only; pass `--jinja` unless the model has a
legacy template. `llama-cli` and `llama-server` accept the same `--mmproj`,
`--image` (or `--audio`, `--video`) and `--jinja` flags. With
`-hf <user>/<model-GGUF>` the projector is downloaded automatically when the
repository provides one; pass `--no-mmproj` to disable that.

The projector can be offloaded independently of the text model with
`--mmproj-offload`, `-mmdev`, and `--mmproj-device`. Its device memory cost is
separate from the MoE experts, so on small-VRAM devices keep the text model
mostly in host memory (`-ngl`, `-cmoe`) and offload only the projector if it
helps.

## Image token budget

Each image becomes a fixed number of tokens in the text context. The budget is
controlled with `--image-min-tokens` and `--image-max-tokens`. A smaller budget
saves context and compute on small-VRAM devices.

## Quantizing the projector

The projector is a normal GGUF file and can be quantized independently:

```sh
./build/bin/llama-quantize mmproj-model-f16.gguf mmproj-model-q8_0.gguf Q8_0
```

Keeping the projector at Q8_0 is usually enough; the experts dominate memory.
