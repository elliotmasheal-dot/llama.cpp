# Automatic performance tuning (`--auto-tune`)

With `--auto-tune` (on by default) the runtime derives the configuration from the model file,
the hardware and the context. The command line reduces to:

```sh
build/bin/llama-cli    -m model.gguf -c 4096     -p "..." -n 128
build/bin/llama-server -m model.gguf -c 262144
```

Everything else that the optimization work measured by hand is filled in: KV cache types, MTP
speculative decoding and its draft depth, the draft-only low-precision output head, prompt batch
sizes, pinned loading, the expert placement budget, and the CPU router of the host-expert layers.
Explicit flags always win; `--auto-tune off` restores the previous behavior (upstream `--fit`
with a 1 GiB margin and default KV types).

## What is derived from what

| parameter | model | hardware | context |
|---|---|---|---|
| KV cache type | KV elements per token, read from the K/V projection shapes of the attention blocks | device total (`q8` → `q5_1` → `q4_0` until the cache stays below 1/4 of it) | `-c`, number of sequences |
| MTP draft + depth | `nextn_predict_layers` and the output head | — | 5 at ≤ 8K, 3 above |
| draft head copy | output tensor size and type | device memory left by the placement (runtime guard) | — |
| batch / ubatch | — | — | 512/512 at ≤ 8K, 2048/2048 above |
| load mode | file size | device size, host RAM | — |
| expert placement (`--fit` budget) | expert layer sizes | device free memory | KV + compute + draft state |
| CPU router | expert count | — | enabled above 8K |

The full measured model is in [optimization-plan.md](optimization-plan.md); this document records
the rules and the numbers behind them.

## The rules and the measurements behind them

**KV cache.** `q8_0` costs ~0.01% perplexity against f16 and halves the cache. A cache larger than
a quarter of the device is moved to host-visible memory by the runtime, and a host cache costs
decode bandwidth (~8 ms/round at 256K), so above that threshold the cache is compressed to `q5_1`
and then `q4_0`. On the reference machine (8 GiB dGPU) a 256K context therefore gets `q4_0`
(1.5 GiB, PPL +0.15% at the c512 gate); the same context on a 24 GiB device would keep `q8_0`.

**MTP speculative decoding.** Models that ship a NextN block (`nextn_predict_layers > 0`) get
`--spec-type draft-mtp` automatically for the CLI, server and completion tools. The draft depth
trades verify-batch size for accepted tokens: 5 at short context, 3 above 8K (R9/R15/R17). The
target verifies every token with its exact head, so the output distribution is unchanged.

**Draft head copy.** A draft-only `q4_0` copy of the output head makes a draft step 1.9x cheaper.
The copy is built automatically when the output head is q8/q6/q5/q4/f16 and the runtime's own
guard leaves room for it (`total - used >= max(compute, 768 MiB) + copy`, R17). If the placement
is tight the guard refuses the copy and drafting uses the target head.

**Batch sizes.** ≤ 8K: 512/512, which keeps the verify compute buffer small. Above: 2048/2048,
which amortizes the expert uploads over the prompt (~2x PP on long prompts, R7/R9).

**Pinned loading.** When the model does not fit the device and the host has 25% more RAM than the
file, `load_mode` is set to `none`: mmap'd host expert pages are not pinned and cost ~2x on
upload and ~1.5x on decode (baseline.md, benchmark 2).

**Placement.** `--fit` searches the layer placement with a memory measurement per candidate. With
`--auto-tune` it uses a 192 MiB margin instead of the 1 GiB default, and it no longer places a
*partial* boundary layer (a layer whose gate/up is on the GPU and down on the CPU). Both changes
are measured:

| context | 1 GiB margin, partial layers | 192 MiB, whole layers |
|---|---:|---:|
| 4096 | 18.2 TG | 41.5–43.5 TG |
| 16384 | 38.4 TG (192 MiB, partial allowed: 24.4) | 40.9 TG |
| 262144, 10k prompt | — | 652 PP / 29.8 TG |

Margins below ~128 MiB start to place layers into the driver's own reservation, which on WDDM is
where the paging cliff is (measured collapse to 22–24 t/s; see the fit's margin rule).

**CPU router.** Above 8K the routers of the host-expert layers move to the CPU, which removes one
GPU→CPU sync point per layer (R7: +13% TG at 10k; neutral at short context).

## Validation (reference machine, Qwen3.6-35B-A3B Q4_K_XL)

`llama-cli`, greedy (`--temp 0 --top-k 1 --seed 1234`), short prompt, one run each. The
hand-tuned column uses the configs from optimization-plan.md §1 with the same draft head copy and
router.

| context | auto (only `-m`, `-c`) | hand-tuned | previous default |
|---|---|---|---|
| 4096 | **PP 41.2 / TG 41.5** (capital, n=64); TG **43.5** (digit content, n=128) | TG 42.0 (digit, `-ncmoe 33`, n_max 5) | PP 25.7 / TG 18.2 |
| 16384 | TG **40.9** (digit, n=128) | TG 40.7 (`-ncmoe 36`, n_max 3) | — |
| 262144 | PP 82.5 / TG **35.8** (digit, n=128) | TG 36.7 (`-ncmoe 39`, q4 KV, n_max 3) | — |
| 262144, 10k prompt | **PP 652.5 / TG 29.8** | PP 659.9 / TG 31.7 (R17) | — |

The acceptance rate differs between placements (CPU and GPU expert kernels are not bit-identical),
so the token rates are compared on content where both runs report the same acceptance; where they
differ the accepted-token rate is within 2–6%.

**Quality.** Perplexity with auto at the frozen c512 corpus: **6.7507** against the Q4_K_XL
reference 6.7566 (−0.09%, gate ±0.5%). The MoE expert cache is disabled with MTP (as before), the
draft head copy cannot change the output, and the KV compression at 256K is within the gate.

## Behavior details

- Only unset parameters are changed. `-ctk/-ctv`, `-ub/-b`, `--spec-type`, `--spec-draft-n-max`,
  `--spec-draft-head-quant`, `-fitt` and any tensor placement override (`-ncmoe`, `-cmoe`, `-ot`)
  are left alone; when a placement override is present the tuner does nothing at all.
- `LLAMA_SPEC_DRAFT_HEAD_QUANT` still works and takes precedence over the automatic choice
  (`none` disables the copy). `LLAMA_MOE_CPU_ROUTER=0` disables the automatic CPU router.
- `llama-bench` has its own argument parser and does not use the tuner; pass its configs
  explicitly as before.
- `llama-server -hf <repo>` resolves the model after argument parsing, so auto-tune only runs
  when the model path is already known (`-m`). Use `-m` to get the automatic configuration.
- The fit runs before the model is loaded and takes a few seconds; auto-tune adds one GGUF
  metadata read to argument parsing and no extra model loads.

## Reproduce

```sh
# short context: PP ~41, TG ~41-43 on the reference machine
build/bin/llama-cli -m model.gguf -c 4096 -st -n 128 -p "Continue the digit sequence exactly, separated by commas: 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10," --temp 0 --top-k 1 --seed 1234 -v

# long context: PP ~650 with a 10k-token prompt
build/bin/llama-cli -m model.gguf -c 262144 -st -n 32 -f prompt-10k.txt --temp 0 --top-k 1 --seed 1234

# A/B against the pre-tuner behavior
build/bin/llama-cli -m model.gguf -c 4096 --auto-tune off ...
```

The `-v` log prints every decision (`common_autotune_apply` / `common_autotune_fit_target`) and
the fit's placement and memory breakdown.
