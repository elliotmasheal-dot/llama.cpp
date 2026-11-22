# Building VulkanLlama

VulkanLlama is built with CMake. There are two compute backends:

- CPU - always built, no extra dependencies
- Vulkan - opt-in GPU backend, enabled with `-DGGML_VULKAN=ON`

## Quick start

Build a CPU-only binary set:

```bash
cmake -B build
cmake --build build --config Release
```

Build with the Vulkan backend:

```bash
cmake -B build -DGGML_VULKAN=ON
cmake --build build --config Release
```

The binaries are written to `build/bin` on single-config generators (Linux,
macOS) and to `build/bin/Release` on multi-config generators (Visual Studio).
On Windows, run the commands from a Developer Command Prompt for your compiler.

Requirements:

- CMake 3.14 or newer
- A C++17 compiler (GCC, Clang, or MSVC)
- Vulkan builds: the Vulkan SDK, a Vulkan driver, and the `glslc` shader
  compiler

## Vulkan setup

### Linux

Install the LunarG Vulkan SDK and load its environment in the current shell:

```bash
source /path/to/vulkan-sdk/setup-env.sh
```

Alternatively, install the distribution packages. On Debian and Ubuntu:

```bash
sudo apt-get install libvulkan-dev glslc spirv-headers
```

On Fedora and openSUSE the packages are usually named `vulkan-loader-devel`,
`glslc`, and `spirv-headers-devel`; on Arch, `vulkan-icd-loader`,
`vulkan-headers`, `shaderc`, and `spirv-headers`.

Check that a Vulkan device is visible:

```bash
vulkaninfo
```

### Windows

Install the [Vulkan SDK](https://vulkan.lunarg.com/sdk/home#windows) with the
default settings, then build from a Visual Studio Developer Command Prompt:

```bat
cmake -B build -DGGML_VULKAN=ON
cmake --build build --config Release
```

With MSYS2, install `mingw-w64-ucrt-x86_64-vulkan-devel`,
`mingw-w64-ucrt-x86_64-shaderc`, and `mingw-w64-ucrt-x86_64-spirv-headers`
before running the same CMake commands.

### macOS

CPU builds work with the Xcode command line tools. Vulkan on macOS needs a
translation layer such as MoltenVK, which is not covered here.

## Build options

| Option | Default | Description |
|--------|---------|-------------|
| `GGML_VULKAN` | `OFF` | Build the Vulkan backend |
| `GGML_CPU` | `ON` | Build the CPU backend |
| `GGML_NATIVE` | `ON` | Optimize for the current CPU. Set to `OFF` to produce portable binaries |
| `GGML_OPENMP` | `ON` | Use OpenMP for CPU parallelism |
| `BUILD_SHARED_LIBS` | `OFF` | Build shared libraries instead of static ones |
| `CMAKE_BUILD_TYPE` | - | `Release`, `Debug`, `RelWithDebInfo`. Ignored by multi-config generators |

For example, a portable Vulkan build:

```bash
cmake -B build -DGGML_VULKAN=ON -DGGML_NATIVE=OFF
cmake --build build --config Release -j 8
```

For faster repeated builds, install [ccache](https://ccache.dev/).

## Verifying the build

`llama-cli` prints the detected Vulkan devices when it starts. With a Vulkan
build:

```bash
./build/bin/llama-cli -m /path/to/moe-model.gguf -p "Hello" -ngl 99
```

The log should contain a line similar to:

```text
ggml_vulkan: Found 1 Vulkan devices
```

Use `--list-devices` to list the devices and `--device Vulkan0` to select one.
`-ngl` (`--n-gpu-layers`) controls how many layers are offloaded to the GPU;
use a large value to offload as many layers as fit in device memory.

## Troubleshooting

- `CMake Error: Could NOT find Vulkan` - the Vulkan SDK is not visible. Source
  the SDK environment script on Linux, or check the `VULKAN_SDK` environment
  variable on Windows.
- `glslc` not found - install the shader compiler from the Vulkan SDK or the
  distribution packages listed above.
- No Vulkan device found - install or update the GPU driver. The Vulkan loader
  needs an ICD for the GPU.
- Vulkan initialization fails at runtime - rebuild without `-DGGML_VULKAN=ON`
  to fall back to the CPU backend, then check `vulkaninfo` output.
- Out of device memory - lower `-ngl`, use a smaller context (`-c`), or keep
  more experts in host memory. See [moe-cache.md](moe-cache.md).
