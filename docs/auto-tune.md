# Automatic performance tuning (`--auto-tune`)

With `--auto-tune` (on by default) the runtime derives the configuration from the model file,
the hardware and the context. The command line reduces to:

```sh
build/bin/llama-cli    -m model.gguf -c 4096     -p "..." -n 128
build/bin/llama-server -m model.gguf -c 262144
```

Everything else that the optimization work measured by hand is filled in: KV cache types, MTP
speculative decoding and its draft depth, the draft-only low-precision output head, prompt batch
sizes, pinned loading, the expert placement budget, the CPU router of the host-expert layers, the
number of server slots, the host-memory budgets of the context checkpoints and the prompt cache,
and the device of a multimodal projector.
Explicit flags always win; `--auto-tune off` restores the previous tuning decisions (upstream
`--fit` with a 1 GiB margin, default KV types, four server slots and a GPU projector). The KV
host-visible decision and the fit's host accounting are placement correctness fixes, not tuning,
so they apply in both modes. `--auto-tune off` still keeps f16 KV and the 1 GiB margin: at 1M that
makes an 11.7 GiB host-visible cache and can exhaust the Vulkan allocation budget (Qwen4:
`ErrorOutOfDeviceMemory`); the automatic q4_0 selection is part of what makes 1M fit.

## What is derived from what

| parameter | model | hardware | context |
|---|---|---|---|
| KV cache type | K and V elements per token, read from the K/V projection shapes | device total (K = q8_0 → q5_1 → q4_0 while K+V(q4_0) stays below 1/4; host-visible above 7 GiB cap) | `-c`, number of sequences; device-local asymmetric pairs above 64K fall back to q4_0/q4_0 |
| KV memory | cache bytes from the model shapes | device total (host-visible above 1/4 of it) | `-c`, number of sequences |
| MTP draft + depth | `nextn_predict_layers`, the draft KV/reserve/head bytes, the indexer per-row scan, the expert layer size | device total and free, the expert layer size | 5 at ≤ 8K, 3 above; off when the cost model says the draft displaces more than `~3.5×(1-indexer_share)` expert layers or its KV leaves device-local memory; off with an indexer model when the target is ≥64× the draft window (measured 1M: 19.3 without MTP vs 10.9 with) |
| draft context ubatch | `n_max` and the number of sequences | — | 8 (or the next power of two above `(n_max+1)×streams`) above 8K; the target ubatch below |
| draft head copy | output tensor size and type | device memory left by the placement (runtime guard) | — |
| batch / ubatch | relative-bias length and head count (Inkling 2) | host RAM left by the pinned weights and the KV cache | 512/512 at ≤ 8K, 2048/2048 above; an indexer model above 256K sizes the sparse-selection reserve (pool cap) with the ubatch so it stays under 1/16 of the device — and raises to 4096 when the KV cache is host-visible (1M: measured PP 436 -> 500, TG unchanged; see below). A model with a gathered relative-position bias caps the ubatch so the bias stays inside the host budget (Inkling 2 at 256K: 2048 -> 256) |
| explicit `-ngl` | file size vs device | device total | `-ngl` ≥ all layers on a model larger than the device is handed back to the fit (see below); `-ncmoe`/`-ot` still win |
| load mode | file size | device size, host RAM | — |
| expert placement (`--fit` budget) | expert layer sizes | device free memory | KV + compute + draft state |
| CPU router | expert count | — | enabled above 8K |
| server slots | model does not fit the device (host experts) | — | `-np` auto → 1 |
| checkpoint budget | — | host RAM | — |
| prompt cache | KV of `-c` (one full state) | host RAM | `-c`, number of slots |
| projector device | `--mmproj` given | device total, KV cache size | GPU when KV ≤ 5% of the device, else CPU (host experts) |
| vision ubatch | — | — | 2048 with one slot; capped at 1024 with more slots above 32K |

The full measured model is in [optimization-plan.md](optimization-plan.md); this document records
the rules and the numbers behind them.

## The rules and the measurements behind them

**Explicit `-ngl`.** `-ngl 99` is the common "put everything on the GPU" spelling, but the fit
aborts whenever `n_gpu_layers` differs from its default (`common/fit.cpp`), and the loader then
places the whole file on the device. On a 21–31 GiB model and an 8 GiB device that is WDDM paging,
not GPU compute: measured Qwen3.6-35B at 256K **27.6 → 6.7 t/s** (Qwen4 16.1 → 5.4), with the GPU
engine reporting 96–98% busy. `--auto-tune` therefore treats `-ngl` ≥ all layers as the loader
default (fit decides the expert placement) when the model is larger than the device, and logs a
warning. Measured after the change: Qwen3.6 256K **29.2 t/s**, Qwen4 256K **17.4 t/s** with the
same command. A smaller explicit `-ngl` is still honoured, and `-ncmoe`/`-ot` disable auto-tune
altogether, so the hand-tuned configurations in the plan are unaffected.

**Indexer models at 1M.** Three decisions mattered for Qwen4 with only `-m` and `-c 1000000`:

- the QSA selection used to be a dense `[n_ctx, n_ubatch]` f16 mask per indexer layer: with the
  2048 ubatch that is 4 GiB and the fit placed **0/42 layers** on the GPU (whole model on CPU:
  6.8 t/s). The selection is now a **compact I32 index list** `[n_sel, n_ubatch]` built from the
  top-k picks (sorted by pool, so the K/V gather is sequential; see the plan's R24), read by the
  Vulkan flash attention directly. What remains O(n_pool x n_ubatch) is the indexer score; its
  reserve is bounded by `LLAMA_QSA_RESERVE_POOL_CAP` (16384 pools = 64K tokens), and the ubatch
  rule now sizes `(pool_cap*6 + top_k*4)*ubatch` against 1/16 of the device, so 1M keeps the
  **2048 ubatch**. Measured Qwen4 1M/10k prompt: PP **204 -> 420 t/s**, PPL bit-identical.
- the windowed draft (window 8192, target 1M) sees <1% of the context, while every verify row
  pays the target's QSA scan. Measured with the same ubatch: **19.3 TG without MTP vs 10.9 with**
  (the draft steps also grow from ~5 to 16-22 ms at 1M). The cost model now marks an indexer
  model verify-limited when the target is >=64x the draft window, even if the KV is host-visible.
  `--spec-type draft-mtp` still forces it, and a forced MTP now gets the window/ubatch defaults
  and its fit reservation (it used to allocate a full-context draft KV and fail with
  `ErrorOutOfDeviceMemory`). Measured Qwen3.6 1M forced MTP: TG 17.6, still below the no-MTP
  path on the same content (18.1) because the verify rows read the host-visible KV.

At 256K the ubatch stays 2048 and the existing verify cap keeps MTP off; at 128K and below MTP
stays on (Qwen4 32K measured 25.8 t/s, Qwen4 256K 16.3 t/s unchanged).

**Indexer-model ubatch at 1M.** With the KV in host-visible memory every prompt pass uploads
every host expert layer once (~14.6 GiB/pass on Qwen4), so the upload bytes per token are what
caps PP, and doubling the ubatch halves them. Measured Qwen4 1M/10k: ub 2048 -> **4096** gives
PP 436 -> 500 t/s with TG unchanged (16.6 -> 16.3, within noise); ub 8192 overruns the device and
dies at the first decode (`ErrorOutOfDeviceMemory`). Qwen3.6 (no indexer layers) OOMs at ub 4096
and 1M, so the raise is confined to the indexer branch and still guarded by the same reserve cap.
The raise only applies when the KV has left device-local memory (KV bytes > device/4): at 256K
the larger reserve would displace device-local expert layers, and TG is worth more than PP there.
Validated at 512K the same way (A/B, same session): ub 4096 **PP 434.6 / TG 16.42** vs ub 2048
PP 392.7 / TG 16.69 — PP +11%, TG within noise.

**Gathered relative-position bias (Inkling 2).** `inkling2` / `inkling2_loop` has no RoPE: every
full-attention layer gathers a learned bias from a `[relative_length, extent]` table into
`[n_head, n_kv, n_tokens]` f32 before flash attention. `n_kv` is the number of cache cells, so the
tensor scales with the context and the ubatch at once, and two are live during a graph pass. With
the default 2048 ubatch at 256K the gathered bias is **48 GiB per tensor** and context creation
fails (`failed to allocate buffer of size 51539607552`, the `Vulkan_Host` reserve at 99 GiB). The
tuner now sizes the ubatch against the host RAM left by the pinned host weights and the KV cache:

| context | ubatch | per-tensor bias | host compute reserve |
|---:|---:|---:|---:|
| 4K | 512 (unchanged) | 192 MiB | — |
| 32K | 2048 (unchanged) | 6.0 GiB | — |
| 256K before | 2048 | 48 GiB | 99 GiB -> allocation failure |
| 256K after | **256** | 6.0 GiB | **12.7 GiB**, context created |

The cap only binds where the 2048 ubatch no longer fits; 4K and 32K keep their measured PP
configuration. At 256K the host budget is `host_total - host weights - KV - 2.5 GiB` and the two
live tensors are priced as `2 * n_head * n_kv * n_ubatch * 4`; `n_head` and the relative length are
read from the GGUF metadata, so no architecture name is matched. The run also emits
`Failed to allocate pinned memory` for the 12.7 GiB compute buffer and falls back to unpinned host
memory; the context still initializes and decodes.

**KV cache (asymmetric K/V).** K and V are quantized separately. K feeds the attention scores
and is the sensitive half; V is averaged by the softmax and tolerates `q4_0`. Measured on
Qwen3.6 (PPL; `q8_0/q8_0` = 6.7507 at c512, 4.8838 at c4096):

| K / V | c512 | c4096 |
|---|---:|---:|
| q4_0 / q4_0 | 6.7720 (+0.32%) | 4.9160 (+0.66%, fails the 0.5% gate) |
| q5_1 / q4_0 | 6.7567 (+0.09%) | 4.8940 (+0.21%) |
| q8_0 / q4_0 | 6.7631 (+0.18%) | 4.8821 (−0.03%) |
| f16 / q4_0 | — | 4.8900 (+0.13%) |
| q8_0 / q8_0 | 6.7507 | 4.8838 |

So the tuner spends the budget on K and keeps V at `q4_0`: `q8_0` K whenever the pair stays under
a quarter of the device (≤64K on 8 GiB), `q5_1` K when only that fits (host-visible caches ≥512K),
`q4_0` only when nothing better fits. A device-local asymmetric pair costs expert layers in the
128K–256K band (measured Qwen4 q8/q4 128K −8.5%, q5_1/q4 256K −30%, while the decode kernel itself
is free: identical TG at a fixed placement), so that band keeps uniform `q4_0` until the fit
accounts for the mixed-type compute reserve. Host-visible caches keep the asymmetric pair:
Qwen3.6 1M gets `q5_1/q4` (21.4–22.7 vs 21.7 TG for `q4/q4`); Qwen4 (31.5 GiB of weights) stays
at `q4_0` there because a 7.05 GiB `q5_1` pair intermittently fails context init
(`ErrorOutOfDeviceMemory`) while `q4_0` (6.04 GiB) is stable. The host-visible selection keeps
2.5 GiB of headroom after the weights and caps the allocation itself at 7 GiB (an 8.7 GiB `q8_0`
K pair at 1M is rejected outright).

The asymmetric cache needed a graph fix: `build_attn_gemm_prefill` truncated the reserve KV with
**K's** strides applied to V, which is only correct when both use the same type. With mixed types
it built a view past the V buffer (`GGML_ASSERT` in `ggml_view_impl`, reproduced by PPL at c512).
Each tensor now uses its own `nb[1]/nb[2]`.

The host-visible decision is made from the first **GPU** layer the cache filter includes. The
old loop read the device total of the first KV layer, which with back-to-front placement is a CPU
layer: its host total made every GPU layer keep its cache device-local. The decision is now also
made in the fit's `no_alloc` measurement, and the fit charges a host-visible buffer to the host
rather than the device. At 1M this moves 7.2 GiB of Qwen4/Qwen3.6 KV to system memory and lets the
fit place expert layers it previously left on the host: with the same prompt, Qwen4 9.9 → 17.8 TG
(+79%) and Qwen3.6 14.0 → 20.4 TG (+46%). At ≤256K the cache stays device-local, so the change is
neutral there (Qwen4 256K 14.9 → 15.7, within run noise plus the MTP policy).

**MTP speculative decoding.** Models that ship a NextN block (`nextn_predict_layers > 0`) get
`--spec-type draft-mtp` only when the speculation cost model below says the draft context fits in
spare device capacity. The configured draft depth is an upper bound: 5 at short context, 3 above
8K (R9/R15/R17); the runtime narrows it per round (next paragraph). The target verifies every token
with its exact head, so the output distribution is unchanged.

**Adaptive draft depth.** The speed benchmark's prompt is highly repetitive, so it accepts nearly
every draft token. Real text does not: on the downloaded corpora the first draft token is accepted
on 68–98% of rounds, but a third consecutive one only ~20–30% on prose and code. A fixed depth 5
therefore pays for four verify rows per round on drafts that cannot land, and on a host-expert
model every extra row costs a CPU expert-union pass. Measured at 4096 (no head copy, one run):
depth 5 gave 15.6–15.7 TG on Shakespeare and Python — below plain decoding (18.0–18.5) — while
depth 1 gave 21.2 and 20.8.

The runtime estimates `P(the first i drafts are accepted)` per position as
`(hits + 0.8) / (observations + 2)` over a sliding window (the counts halve at 32; the 0.4 prior
lets the first round measure the full depth), and drafts the longest prefix whose next row is
expected to clear `p = 0.35`. One probe row beyond the cap every 8 rounds keeps the deeper
estimates fresh. A landed probe does not shorten the interval: a single hit is common on a row
whose survival is far below the threshold, and re-probing on every hit made a 28%-survival row a
fifth of the rounds (32K: mean 1.92 vs 1.80, 23.9 vs 25.4 TG).

The threshold and the estimator were checked with the synthetic-acceptance mode
(`--spec-synth-rates`), which gives every depth the same per-position distribution:

| context | survival rates | fixed 1 | fixed 2 | fixed 3 | fixed 5 | adaptive |
|---|---:|---:|---:|---:|---:|---:|
| 4096 | 0.8/0.35/0.12/0.04/0.01 | **23.6** | 23.0 | — | 17.6 | 23.4 |
| 32768 | 0.8/0.35/0.12 | 24.5 | **25.9** | 23.2 | — | 23.9 |
| 32768 | 0.99/0.95/0.9 | — | — | 35.3 | — | **35.6** |

TG at one slot, 1.5k prompt, n=256. The 32K prose row is the threshold's boundary case: the second
row's survival is exactly 0.35, the estimate oscillates around the threshold and the controller
half-commits. Real content does not sit on it (measured second-token survival 0.25–0.27 for prose
and Python, 0.73+ for enwik8/technical/Chinese). At high acceptance the full configured depth is
kept, so the benchmark-shaped content is unchanged.

`LLAMA_SPEC_ADAPT_MIN_P=0` restores a fixed depth, `LLAMA_SPEC_ADAPT_PROBE=<n>` changes the probe
period and `LLAMA_SPEC_ADAPT_TRACE=1` prints every round's cap and survival estimates.

**Speculation cost model.** Whether MTP is worth its memory is decided from model and hardware
terms, not from a per-model sweep. The terms are printed at `-v` as `MTP cost model: ...`.

The draft context's fixed bytes are

```
M_draft    = KV_draft + KV_indexer_draft + R_draft + head_copy + NextN_weights
n_ctx_draft = n_ctx_window ? min(n_ctx, n_ctx_window) : n_ctx
KV_draft   = mtp_kv_tok_elems * 2 B * n_ctx_draft * n_streams   (f16, one NextN block)
R_draft    = n_ctx_draft*ub_draft*2 + n_pool*ub_draft*2 + n_pool*ub_draft*4
ub_draft   = next_pow2(max(8, (n_max+1)*n_streams))
```

The first `R_draft` term is the f16 attention mask, the second the indexer pool mask, the third
the f32 indexer scores; only indexer models have the last two. The draft context never sees more
than `n_max+1` tokens per sequence, so its ubatch is capped structurally — inheriting the target's
2048 reserved `n_ctx × 2048` buffers, which at 1M was 9.4 GiB of host compute for a context that
drafts four tokens.

The draft only predicts the next few tokens, so above 8K it runs with a recent-context window
(8192 positions by default; `--spec-draft-ctx-window` overrides it). The window is what makes MTP
affordable at 1M: the draft KV drops from **2 GiB to 16 MiB**, its reserved graph from 9.4 GiB to
a few MiB, and `M_draft` from 7.9 to 2.0 displaced expert layers. At 1M the windowed MTP measured
**22.6 TG vs 17.9 without MTP** (PP 68.7 vs 85.8), with the same draft acceptance (0.64 / mean
2.03) as the full-context draft on the 571-token prompt; a 9k-token prompt stays coherent and the
sliding-window eviction runs (`memory_seq_rm`) without incident (accept 0.57 / mean 2.33).

The fit moves whole expert layers. One layer pushed off the device costs about 2.3% TG at long
context, and speculation must buy at least 8% TG to justify its extra context and memory, so the
draft may displace at most

```
allowed = (0.08 / 0.023) * (1 - indexer_share)  ≈ 3.5 * (1 - indexer_share)   layers
```

where

```
indexer_share = c_idx / (c_idx + b_row)
c_idx  = n_indexer_layers * (n_ctx / kpool) * indexer_head_size * bytes_per_kv_elem
b_row  = n_layer * n_expert_used * expert_layer_bytes / n_expert
```

A block-sparse indexer scores every pool once per query row, and a verify batch of L rows pays it
L times. It therefore cannot be amortized by drafting, unlike a fixed per-round cost. This is why
a QSA model loses MTP at long context while a regular-attention model keeps it, even when their
draft KV footprints are similar.

Three gates complete the rule:

- **Driving KV.** If the draft KV is still larger than `dev_total/4` after the window, it must
  live in host-visible memory, where it competes with the target's host cache and page cache and
  collapses prefill (measured: forced full-context MTP at 1M gives PP 35.0 vs 87.7, and Qwen3.6
  fails to allocate the MTP context). With the default window this only happens if the window is
  deliberately set very large.
- **Target verify budget.** The verify graph's selection/mask is O(n_ctx) per verify row. With the
  main KV device-local, MTP is allowed only up to `dev_total/MiB × 16 + 4096` positions for a
  block-sparse indexer (131K on the reference 8 GiB device; 256K Qwen4 measured 15.6 without MTP
  vs 11.7 with it) and `× 32 + 4096` for dense attention (262K; Qwen3.6 256K still wins, 1M
  exceeds the budget and would OOM). When the main KV is host-visible the verify buffers are host
  too, so the cap does not apply — the 1M windowed Qwen4 case.
- **Displacement.** `M_draft / expert_layer_bytes <= allowed`; otherwise the displaced expert
  layers cost more than the draft returns.

Both constants are hardware/placement aggregates, not model facts: 2.3% is one expert layer's
measured relative TG near the long-context operating point on the reference machine, and 8% is the
minimum gain that justifies a second context. A machine with more device memory or a larger host
shifts the thresholds automatically through `dev_total`, `host` and the per-token KV sizes.

**Draft head copy.** A draft-only low-precision copy of the output head makes a draft step cheaper.
The copy is built automatically when the output head is q8/q6/q5/q4/f16 and the runtime's own
guard leaves room for it (`total - used >= max(compute, 768 MiB) + copy`, R17). The copy type is
matched to the source precision: `q4_0` for a `q8_0` head (measured +7% TG with unchanged
acceptance, R17), `q5_1` for the other K-quants — a `q4_0` copy of Qwen4's `q6_K` head dropped the
draft's own acceptance (0.688 -> 0.614, the R6 "pay twice" trap) and cost more than it saved,
while the `q5_1` copy proposed the exact same draft tokens (identical acceptance counts) and
saves ~0.5 ms per draft call (measured Qwen4 32K: 26.9 vs 26.6 TG, same content and draft counts).
A tied output (`token_embd.weight`, no literal `output.weight` — Qwen4 ships this way) is now
recognized, so its head copy exists at all; the draft step was 4-9 ms without one. The target
still verifies every token with the exact head, so the output distribution is unchanged. Its
memory is now
reserved through the fit (`fit_extra_mem`, like the projector): without the reservation the fit
fills the device to its 192 MiB margin and the copy overflows it into WDDM paging — measured at
4096 with an identical layer placement, that cost 20–25% TG (147 → 182 ms/round) on every content.
With the reservation the fit places one (partial) layer less and the copy is 4–6% faster per round
on prose. If the placement is tight the guard still refuses the copy and drafting uses the target
head.

**Batch sizes.** ≤ 8K: 512/512, which keeps the verify compute buffer small. Above: 2048/2048,
which amortizes the expert uploads over the prompt (~2x PP on long prompts, R7/R9).

**Pinned loading.** When the model does not fit the device and the host has room for the **host
share** of the weights (file size minus the device capacity) plus 6 GiB for the host-visible KV,
the compute buffers and the OS, `load_mode` is set to `none`: mmap'd host expert pages are not
pinned and cost ~2x on upload and ~1.5x on decode (baseline.md, benchmark 2). The host-share
test replaced a whole-file test that could never pass at 1M (Qwen4: 30.8 GiB + 25% + 2 GiB >
39.2 GiB), which silently kept mmap and capped prefill at ~2 GB/s: Qwen3.6 1M/10k **PP 88 -> 685**.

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
GPU→CPU sync point per layer (R7: +13% TG at 10k; neutral at short context). At PP-scale batches
(≥ `LLAMA_MOE_ROUTER_DEV_MIN`, 64 tokens) the router runs on the device through the shadow copies
of the host router weights — the large-batch path uploads every expert anyway, so the ids are
never read back and a CPU router would only cost one RAW copy-out wait per layer (measured
Qwen4 1M: the shadow path is worth PP 505.7 -> 664.9, R27). The shadow creation needs the
layer's norm tensors to locate the device; hc architectures (Qwen4) carry them in
hc_attn_norm/hc_ffn_norm, which the creation now falls back to — without that, Qwen4 never had
shadows and its whole PP ran the router on the CPU.

**Server slots.** When the model does not fit the device and `-np` is left at auto, the server
uses one slot instead of the default four. With four unified slots the per-slot contexts compete
for the device compute buffers that the expert uploads need. Measured at 256K (Q4_K_XL, Q8_0
projector, same placement): one slot **36.4 TG / 650 PP**, four slots **27.6 TG / 493 PP**. A
first image request also slowed every later text request by ~30% on the other slots; with one
slot the cost is ~3%. Pass `-np N` to keep N slots.

**Host prompt-memory budgets.** The server keeps two RAM caches besides the model, and
they are priced from RAM rather than from a fixed count. A context checkpoint stores the
*recurrent* state of the model, not the KV of the full-attention layers (the cache writes
nothing for full attention under `PARTIAL_ONLY`), so its size follows the model and not
the context: **62.821 MiB** for Qwen3.6-35B-A3B, which makes the upstream default of 32
checkpoints a **2.0 GiB per-slot cache at any context length**. The prompt cache
(`--cache-ram`, default 8 GiB) stores whole sequence states (a 256K prompt is ~3.5 GiB,
a 10k-token prompt 259.9 MiB). On a machine that already pins 18.9 GiB of expert weights
these two are the part that grows with use. The tuner therefore sets

- `--ctx-checkpoint-mib` = `host_total / 64`, clamped to [256, 2048] MiB (627 MiB on the
  39 GiB reference machine: 9 checkpoints instead of 32), and
- `--cache-ram` = `host_total / 16`, clamped to [512, 8192] MiB but never below one full
  state (the KV of `-c` plus the checkpoint budget plus 256 MiB), so the cache can always
  hold the prompt it exists to reuse (2510 MiB here, instead of 8192).

Checkpoints are evicted oldest-first beyond the budget, the same order as the existing
count limit; partial prompt reuse (`--checkpoint-min-step`) keeps working, with fewer
reuse points. The full measurement is in [memory.md](memory.md).

**Long-context placement.** At 256K on the reference 8 GiB device the target KV (q4_0,
1.4 GiB), the MTP context's own f16 KV (0.5 GiB), the two compute buffers at a 2048-token
ubatch (1.36 GiB), the weight-copy slots (630 MiB), the delta-net rollback snapshots
(251 MiB), the draft head copy (273 MiB) and the dense weights (~1.5 GiB) leave room for two
expert layers; 39–40 layers stay in host memory (19.3 GiB). That is the decode profile —
dGPU compute ~30%, CPU ~60% — and it is not a tuning error: decode is the strict
attention → host-expert chain, and the GPU has no more experts to run. The one lever that
improves TG and host RAM together is the context: 131072 (q8_0 KV, three layers) measured
+3% TG and −0.46 GiB host on the same prompt, 65536 four layers. The MTP context's KV and
ubatch must stay at their defaults: quantizing the draft KV or halving its ubatch to free
memory collapses decode (measured, optimization-plan R19a).

**Multimodal projector.** An offloaded projector is charged against the device budget through
`fit_extra_mem`, so it displaces expert layers. With host experts and no explicit
`--mmproj-offload`/`-mmdev`, the projector stays on the CPU when the KV cache is more than 5% of
the device, otherwise it is offloaded. The 5% threshold is where the text cost of the device
memory overtakes the image speedup. Measured with a Q8_0 projector (BF16 is ~5–10% slower on the
image path and costs ~0.3 GiB more device memory):

| context | text TG / 10k PP | CPU projector TG / PP / image PP | GPU projector TG / PP / image PP |
|---|---:|---:|---:|
| 4096 | 47.1 / — | 33.3 / — / 56.5 | **43.3 / — / 88.5** |
| 32768 | 38.8 / 626 | 37.0 / 623 / 59.2 | **35.6 / 649 / 84.2** |
| 131072 | 36.6 / 644 | **36.2 / 645 / 57.6** | 25.3 / 607 / 68–75 |
| 262144 | 36.5 / 648 | **34.9 / 646 / 56.7** | 23.5 / 555 / 73.9 |

One slot, `-ub/-b` left to the tuner (512 at 4K, 2048 above). Image PP is the same 640×488 JPEG
(319 prompt tokens), `cache_prompt=false`. The Q8_0 projector is 586 MiB instead of the BF16
861 MiB; BF16 is ~5–10% slower on the image path and costs ~0.3 GiB more device memory. At 4K the
CPU projector is useless: the model is already close to CPU-bound, and the projector's host
memory and thread pool cost ~29% TG. At long context the offloaded projector costs 31–34% TG for
1.3–1.4x image speed, so the CPU wins.

R20 re-measured the trade-off with the *default user command* at 262144 (BF16 projector, prose
content, one slot): CPU projector image PP 47.7–48.2 t/s and text TG 21–22; `--mmproj-offload`
gives image PP 56.3–56.7 (+18%) but text TG **12.6–13.0 (−41%)** — the lost expert layer costs
more than the doc's Q8_0/high-acceptance rows because the lower-acceptance content makes the
verify rows a larger share of the round. The automatic CPU choice is right for text-first use;
pass `--mmproj-offload` only when image latency dominates. **Converting the projector to Q8_0 is
free** (`llama-quantize mmproj-BF16.gguf mmproj-Q8_0.gguf Q8_0`): at 256K the CPU projector then
does 55.0–55.9 image t/s (+15% over BF16) with the same text TG (22.2–22.5) and 275 MiB less host
memory; offloading that Q8 file still collapses (image 9.5, text 14.2 — the 256K fixed footprint
leaves no room), so keep it on the CPU.

With more than one slot the 2048-token text compute buffer no longer fits beside the placed
layers at long context; the tuner then creates the context with `n_ubatch = 1024` (256K image
prefill fails at 1536 and 2048, succeeds at 1024). One slot keeps 2048 because it leaves enough
device memory for the image prefill.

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

**Real content.** `scripts/bench/real_task_bench.py`, `llama-server` one slot, greedy, one run
each. Prompts are 1.5k-token slices at 4096 (n=256) or 8k-token prompts at 32768 (n=192) from the
downloaded corpora. Plain decoding has no draft head copy and uses the same fit, so the comparison
is end to end; the acceptance column is what the adaptive depth uses.

| prompt | context | plain TG | auto TG | accept / mean |
|---|---:|---:|---:|---|
| Shakespeare | 4096 | 18.5 | **23.1** | 0.61 / 2.21 |
| CPython | 4096 | 18.0 | **25.2** | 0.83 / 2.32 |
| enwik8 prose | 4096 | 18.2 | **31.5** | 0.88 / 3.45 |
| Rust | 4096 | 18.3 | **37.9** | 0.96 / 5.80 |
| technical docs | 4096 | 17.9 | **24.7** | 0.70 / 2.41 |
| Chinese | 4096 | 17.9 | **24.1** | 0.55 / 3.30 |
| Shakespeare | 32768 | 13.9* | **20.3** | 0.57 / 1.67 |
| CPython | 32768 | 18.0 | **26.0** | 0.79 / 2.83 |
| technical docs | 32768 | 18.4 | **29.2** | 0.81 / 3.22 |
| Chinese | 32768 | 17.4 | **31.4** | 0.93 / 3.75 |

\* the first request after a model load is slower; the stable plain rate at 32768 is the 17–18
TG of the other rows. The 256K context gives the same rate at the same prompt length (measured
21.3 / 28.6 / 29.3 TG on Shakespeare / technical docs / Chinese). The gap to the 30–43 TG
headline numbers is the content: the speed and digit prompts accept nearly every draft, the
realistic corpora do not.

Sampling (`temperature 0.7`, rejection verification) measures the same rates as greedy in the
same server process — 22.2 vs 22.3 TG on Shakespeare, 19.4 vs 19.7 on CPython, 21.2 vs 22.8 on
technical docs — so the numbers are not specific to greedy decoding. Benchmarks must run with
the machine idle: a background download extended a model load from 25 s to 268 s and depressed
every rate by ~40% in one run.

**Quality.** Perplexity with auto at the frozen c512 corpus: **6.7507** against the Q4_K_XL
reference 6.7566 (−0.09%, gate ±0.5%). The MoE expert cache is disabled with MTP (as before), the
draft head copy cannot change the output, and the KV compression at 256K is within the gate.

## Cross-model validation (2026-12-04)

`llama-cli`, greedy, 571-token prose prompt, n=64, one run each, same 8 GiB machine, downloads
idle. "before" is the best per-model hand/tuned value; "after" is what `--auto-tune` chose with the
cost model and the KV/fit fixes. TG t/s:

| model | ctx | before | after auto | auto MTP |
|---|---:|---:|---:|---|
| Qwen4-35B-A3B UD-IQ4_NL | 32K | 21.1 | 21.3 | on |
| | 64K | 19.6 | 21.6 | on |
| | 128K | 18.7 (ub 16) | 20.0 | on, ub 8 |
| | 256K | 14.9 (off) | 15.6 | off (verify over budget) |
| | 1M | 9.9 (off/on) | **22.6** | on, window 8192 + host KV + 8 expert layers |
| Qwen3.6-35B-A3B Q4_K_XL | 32K | 25.8 | 27.1 | on |
| | 64K | — | 24.2 | on |
| | 128K | 27.5 | **28.1** | on, ub 8 + window |
| | 256K | 25.1 | **25.9** | on, ub 8 + window |
| | 1M | 14.0 (off) | **20.9** | off (verify over budget) + host KV |

Single runs; session-to-session variance is ~5–10% (WDDM/thermal). Repeats of the committed build:
Qwen3.6 256K 22.7 / 23.8 / 25.0 / 25.5, Qwen4 128K 18.8 / 20.0 / 20.1; the auto decisions were
identical, so treat the table as the upper end, not a fixed number.

MTP on costs 10–15% PP at 32–128K and buys 5–30% TG; at 256K the Qwen4 verify graph exceeds the
device budget and the cost model turns it off; at 1M the 8192-position draft window keeps Qwen4's
MTP (22.6 TG vs 17.9 without it, PP 68.7 vs 85.8), while Qwen3.6's dense verify mask exceeds the
1M budget and stays off (20.9). Forcing Qwen3.6 MTP at 1M allocates past the device budget
(`ErrorOutOfDeviceMemory`); the cap prevents that. The auto 1M rows also include the KV/fit fix:
without it, Qwen4 9.9 / Qwen3.6 14.0.

**Quality.** Qwen4 PPL on the same 16k-char slice: 6.8937 before and after (identical). Qwen3.6
on the same slice: 5.9847 with auto vs 5.9809 with `-at off` (+0.06%, well inside the 0.5% gate).

## Behavior details

- Only unset parameters are changed. `-ctk/-ctv`, `-ub/-b`, `--spec-type`, `--spec-draft-n-max`,
  `--spec-draft-n-ubatch`, `--spec-draft-ctx-window`, `--spec-draft-head-quant`, `-fitt`,
  `-np` (`--parallel`), `--ctx-checkpoints`, `--ctx-checkpoint-mib`, `--cache-ram`,
  `--mmproj-offload`/`--no-mmproj-offload`, `-mmdev` and any tensor placement
  override (`-ncmoe`, `-cmoe`, `-ot`) are left alone; when a placement override is present the
  tuner does nothing at all. Above 8K the automatic draft window is 8192 positions.
- The mmproj is not added to `--fit-target`: the server passes its measured per-device usage to
  the fit as extra memory, so it is reserved on the device that owns it (the backend registry
  order differs from the model's GPU-first device order).
- `LLAMA_SPEC_DRAFT_HEAD_QUANT` still works and takes precedence over the automatic choice
  (`none` disables the copy). `LLAMA_MOE_CPU_ROUTER=0` disables the automatic CPU router.
- The speculation cost model only runs while speculation is left at its default. An explicit
  `--spec-type draft-mtp` forces MTP even where the model would disable it, and
  `--spec-draft-n-ubatch` overrides the automatic draft ubatch (8 above 8K). The terms and the
  decision are printed at `-v` as `MTP cost model: ...`.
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

# 1M: the draft KV leaves device-local memory, so MTP is off; the KV is host-visible and the
# fit spends the freed device memory on expert layers
build/bin/llama-cli -m model.gguf -c 1048576 -st -n 64 -f prompt.txt --temp 0 -v

# vision: the projector device and the server slot count are derived
build/bin/llama-server -m model.gguf --mmproj mmproj-Q8_0.gguf -c 262144

# real content: per-corpus TG and draft acceptance (plain, auto, and 32K/8k prompts)
python scripts/bench/real_task_bench.py --spec auto
python scripts/bench/real_task_bench.py --ctx 32768 --prompt-chars 32000 --n-predict 192

# controlled depth check: synthetic acceptance gives every depth the same distribution
python scripts/bench/real_task_bench.py --spec draft-mtp --n-max 5 \
    --synth-rates 0.8,0.35,0.12,0.04,0.01 --only shakespeare

# A/B against the pre-tuner behavior
build/bin/llama-cli -m model.gguf -c 4096 --auto-tune off ...
```

The `-v` log prints every decision (`common_autotune_apply` / `common_autotune_fit_target`) and
the fit's placement and memory breakdown.
