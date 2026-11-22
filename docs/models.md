# Obtaining and quantizing models

VulkanLlama runs MoE models stored in the [GGUF](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md)
file format. Dense (non-MoE) models are not supported. MoE models with vision
support work with a separate mmproj projector; see
[docs/multimodal.md](multimodal.md).

The [Hugging Face](https://huggingface.co) platform hosts many GGUF models:

- [Trending GGUF models](https://huggingface.co/models?library=gguf&sort=trending)

You can download and run a model directly from Hugging Face with `-hf <user>/<model>[:quant]`:

```sh
llama-cli -hf <user>/<model-GGUF>[:quant]
```

The same invocation can download from other sites by pointing the
`MODEL_ENDPOINT` environment variable to an endpoint compatible with the
Hugging Face API. Models downloaded to the local filesystem are loaded with
`-m <path>`.

Models in other data formats can be converted to GGUF with the `convert_*.py`
Python scripts in this repo. To learn more about model quantization, read the
[quantize documentation](../tools/quantize/README.md).

The Hugging Face platform provides online tools for converting, quantizing, and
hosting models:

- Use the [GGUF-my-repo space](https://huggingface.co/spaces/ggml-org/gguf-my-repo)
  to convert a model to GGUF format and quantize its weights to smaller sizes
- Use the [GGUF-my-LoRA space](https://huggingface.co/spaces/ggml-org/gguf-my-lora)
  to convert LoRA adapters to GGUF format
- Use the [GGUF-editor space](https://huggingface.co/spaces/CISCai/gguf-editor)
  to edit GGUF metadata in the browser
- Use the [Inference Endpoints](https://ui.endpoints.huggingface.co/) to host
  GGUF models in the cloud
