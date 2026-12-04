# Memory usage (measured)

This document accounts for the RAM and device memory the runtime uses at the reference
operating point, and records the memory levers that were measured and either taken or
rejected. It is the companion of [auto-tune.md](auto-tune.md): every number here was read
from the runtime's own logs (`-v`) or from the OS, on the reference machine, with the
default `--auto-tune` configuration.

Reference machine and model: Ryzen 7 6800HS (8C/16T), RX 6700S 8 GiB (Vulkan1) with
Windows WDDM, 680M iGPU (Vulkan0, unused), 39.2 GiB RAM. Qwen3.6-35B-A3B UD-Q4_K_XL
(21.27 GiB, 40 trunk blocks + one NextN block, 256 experts top-8, 10 full-attention
layers + 30 gated-delta-net layers). `-c 262144`, one slot, 10k-token prompt unless
stated otherwise; the machine was idle (see [baseline.md](baseline.md) on environment
noise).

## Device memory (VRAM) at 256K

The fit reported `42 layers (40 overflowing), 6551 MiB used, 827 MiB free` of the
7378 MiB free at start. The device buffers are:

| MiB | buffer | note |
|---:|---|---|
| 2930.2 | model, Vulkan1 | dense 1443 (attn/SSM/shared experts), output head 515 (Q8_0), NextN block 504 (incl. its 464 MiB of experts), one trunk expert layer 468 |
| 1440.0 | target KV | 262144 cells x 10 full-attention layers, q4_0 (K 720 + V 720) |
| 704.0 | target compute | reserved worst case at `-ub 2048` |
| 630.0 | host-weight copy slots | 3 x 210; the upload rotation for host experts (prompt processing) |
| 272.8 | draft head copy | q4_0 copy of the output head, drafts only |
| 251.3 | recurrent state (RS) | 1 live + 3 rollback planes of the gated-delta-net state (n_max 3) |
| 77.0 | MoE router shadows | device copies of the 39 host routers, large batches only |
| 16.0 | MTP draft KV | f16, window 8192 |
| 16.0 | `h_nextn` | rows handed from the target to the draft context |
| 3.5 | MTP draft compute | reserved with the draft ubatch (8) |
| 2.7 | KV rotation | Hadamard signs for the quantized cache |
| 64.2 | host compute | the Vulkan_Host side of the compute buffer (system RAM) |
| 3.8 | output/logits | system RAM |

Token embedding (515 MiB) lives in host memory (`Vulkan_Host`): the input layer always
runs on the CPU. The `Vulkan_Host` model buffer (18854 MiB) is the 39 host expert layers
(18258) plus the host routers (80) and the token embedding (515). The remaining ~200 MiB
between the buffer list and the 6551 MiB the fit reports is the Vulkan backend's own
allocations (command buffers, descriptors, staging) plus driver reserve; the OS-reported
dedicated usage was 6616 MiB in the same configuration.

The device budget is spent on things that are used: the fit stops one whole layer short
because the next expert layer (468 MiB) plus the 273 MiB draft-head reservation would
exceed its target (6913 MiB). Each item that is not model weights or cache is tied to a
throughput mechanism (see "Rejected levers" for what removing them costs).

At short context the same buffers are smaller (KV 47 MiB, compute 164 MiB, RS 359 MiB at
`n_max 5`) and the fit keeps ~8 expert layers on the device (33 in host memory, matching
the hand-tuned `-ncmoe 33`); the total Vulkan device allocation in the 4K run was
7.36 GiB.

## Host memory (RAM)

Measured with `llama-server`, three 10k-token prompts, one slot, sampled every 0.8 s:

| MiB | item |
|---:|---|
| 18854 | pinned model weights (`Vulkan_Host`: 39 host expert layers 18258 + host routers 80 + token embedding 515) |
| ~6600 | the device buffers above (WDDM counts them in the process commit) |
| 251 | RS buffer |
| 64 | host compute buffer |
| 126 | live context checkpoints (2 x 62.8 MiB) |
| up to `--cache-ram` | prompt cache (a 10k-token entry measured 259.9 MiB) |
| ~300 | runtime, tokenizer, token-id tables |

Peak: **28.9 GiB private commit / 20.8 GiB working set**, 6.6 GiB of it device memory.
The two caches are the part that scales with use, not with the model.

Sustained sessions, `llama-server`, 20 distinct 10k-token prompts (each one saved to the
prompt cache when the next arrives), one slot, 256K context, peak sampled every 0.8 s:

| prompt-cache limit | peak private commit | peak working set | prompt cache reached |
|---|---:|---:|---|
| upstream (`-ccm 0 -cram 8192`) | 33.31 GiB | 25.21 GiB | 19 states, 4943 MiB |
| auto (`--ctx-checkpoint-mib` 627, `--cache-ram` 2510) | **30.70 GiB** | 22.61 GiB | 9 states, 2342 MiB |

**−2607 MiB of peak host RAM (−7.8%)** for the same 20 requests with the same PP/TG
(505-517 t/s / 30.3 t/s in both runs): the cache keeps the most recent 9 prompts instead of
19. Shorter sessions (3 prompts) do not reach either limit and are unchanged.

### Context checkpoints

A checkpoint stores the *recurrent* state of the model, not the KV of the full-attention
layers (the cache writes nothing for full attention under `PARTIAL_ONLY`; the KV can be
truncated instead). For this model a checkpoint is **62.821 MiB**: one plane of the S
state (60.0 MiB), one plane of the R state (2.8 MiB) and the speculative state. The size
follows the model, not the context: 62.821 MiB at 4K and at 10k/256K alike.

Checkpoints are created at user-message boundaries that are at least `--checkpoint-min-step`
tokens past the last one, and at the end of the prompt: a single-message completion holds 2
of them (126 MiB), whatever the context. The upstream count limit of 32 is reached in a long
multi-turn chat, where it costs **2.0 GiB per slot** at any context length, and the prompt
cache keeps its own copies of those checkpoints on top.

### Prompt cache

`--cache-ram` defaults to 8 GiB. A cached prompt holds the full sequence state (KV of the
used cells) plus its checkpoints: 259.9 MiB for the first 10k tokens (KV ~134 MiB +
checkpoints 126 MiB), and ~3.5 GiB for a full 256K prompt. Several long prompts are enough
to reach the 8 GiB limit on top of the 18.9 GiB of pinned weights.

### Automatic budgets

With `--auto-tune` (default on) the two caches are priced as a share of the physical RAM:

| parameter | rule | reference machine |
|---|---|---|
| `--ctx-checkpoint-mib` | `host_total / 64`, clamped to [256, 2048] MiB | 627 MiB (9 checkpoints instead of 32) |
| `--cache-ram` | `host_total / 16`, clamped to [512, 8192] MiB, but at least one full state (KV of `-c` + the checkpoint budget + 256 MiB), so the cache can always hold the prompt it is meant to reuse | 2510 MiB (instead of 8192); one full state is estimated at 2467 MiB |

A checkpoint remains the unit of partial prompt reuse with `--checkpoint-min-step`
spacing; the budget only bounds how many of them are kept (the oldest go first, the same
eviction order as the existing count limit). `--ctx-checkpoint-mib 0` and `--cache-ram
8192` restore the upstream behavior, and `--auto-tune off` leaves both at their upstream
defaults.

## Rejected levers (measured)

Each row was implemented or forced and measured; the cost column is the reason it is not
the default.

| lever | memory saved | measured cost |
|---|---|---|
| host-weight copy slots 3 -> 2 (`GGML_SCHED_MAX_COPIES-1`) | 210 MiB device | prefill 495/497 -> 455/462 t/s (-8%), TG 30.9/31.0 -> 30.4/29.2 at 256K/10k. The second slot lets the down-projection upload overlap the whole previous layer instead of waiting for the gate of the same layer |
| in-place `ffn_moe_weighted` multiply (router weights are its last consumer) | ~128 MiB of the compute graph in theory | access violation in the first forward pass on Vulkan; the reserved buffer did not shrink (704.02 MiB before and after), so there was nothing to gain. Reverted |
| mmap loading (`-lm mmap`) instead of pinned (`-lm none`) | 18.9 GiB of process commit (28.4 -> 9.5 GiB) | prefill 504 -> 441 t/s (-12.6%), TG 31.0 -> 29.1 (-6%). Pageable expert pages are copied through the upload ring instead of DMA'd from pinned memory. Kept as an explicit option for machines that cannot afford the pinned copy |
| MTP off at 256K (`--spec-type none`) | 973 MiB device (draft 793 incl. its 464 MiB of experts + 180 MiB of RS rollback planes); the fit then places 3 more expert layers | TG 31.0 -> 19.0 (-39%), prefill 504 -> 726 (+44%). The draft is what makes host-expert decode usable; it stays |
| MTP draft experts on the host | 464 MiB device | the draft step gains a CPU expert pass (~1 ms/step) and the freed memory buys one expert layer (+2.3% TG): a net loss |
| quantizing below q4_0 KV | ~340 MiB | q4_0 is the floor of the measured quality ladder (+0.15% PPL at c512 with the Hadamard rotation); the next step is outside the gate and the frozen corpus does not exercise a 256K cache |
| smaller `-ub` at 256K | 344 MiB (compute 704 -> ~360) | the tuner already measured `-ub 2048` at ~2x prefill on long prompts; this is a user knob, not a free reduction |
| smaller `-c` | KV scales with the context | the only lever that improves TG and host RAM together (docs/optimization-plan.md), but it changes what the runtime can accept |

## Levers that were taken

- `--ctx-checkpoint-mib` + the auto rule above: bounds a cache that is O(32 x model state)
  and does not shrink with the context.
- `--cache-ram` auto rule: bounds the prompt cache to a share of RAM while keeping at
  least one full state.
- The checkpoint budget also applies to `llama-cli` (it runs the same slot machinery);
  the visible evidence is `dropping context checkpoint beyond the N MiB budget`.

## Reproduce

```sh
# device and host accounting (fit, buffers, KV, RS, slots, checkpoints)
build/bin/llama-cli -m model.gguf -c 262144 -st -n 1 -f prompt-10k.txt --temp 0 -v

# checkpoint size and the budget
build/bin/llama-cli -m model.gguf -c 262144 -st -n 1 -f prompt-10k.txt -ccm 60 -v
#   -> "created context checkpoint 1 of 32 (size = 62.821 MiB)"
#   -> "dropping context checkpoint beyond the 60 MiB budget"

# the cache budgets chosen by auto-tune
build/bin/llama-cli -m model.gguf -c 262144 -st -n 1 -f prompt-10k.txt -v
#   -> "context checkpoint budget 627 MiB"
#   -> "prompt cache 2510 MiB"

# the rejected levers
build/bin/llama-cli -m model.gguf -c 262144 -st -n 32 -f prompt-10k.txt --temp 0 -lm mmap
build/bin/llama-cli -m model.gguf -c 262144 -st -n 32 -f prompt-10k.txt --temp 0 --spec-type none
```
