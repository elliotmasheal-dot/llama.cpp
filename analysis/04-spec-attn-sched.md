# 04 — Speculative Decoding (MTP), Attention/KV, Scheduler & Fusion Analysis

Codebase: E:\VulkanLlama (MoE-only llama.cpp fork; CPU + Vulkan backends; small-VRAM target).
Baseline machine: Ryzen 7 6800HS (8C/16T, 39 GiB), dGPU RX 6700S 8 GiB GDDR6 PCIe 4.0 x8.
Baseline model: Qwen3.6-35B-A3B IQ4_XS — 256 experts, top-8, expert FFN 512 + shared expert 512, 40 blocks, block 40 = MTP/NextN head (`--spec-type draft-mtp`).
Baseline measurements (docs/baseline.md): 19.1 t/s MTP n_max=3 (acceptance 72.5%, mean accepted len 3.17) vs 15.5 t/s best non-MTP; MoE cache 4096 MiB *hurts* MTP (19.1→17.2); cache 2048 → 12.8; n_max=4 worse (13.6); prompt eval ~125 t/s (MTP) vs 136 (no MTP).

All identifiers below were read directly from source; anything marked *unverified* is reasoned, not measured.

---

## 1. MTP verify loop — graph shapes and sync points

### 1.1 Framework structure

- `common/speculative.cpp` type map :72-86 maps `draft-mtp` → `COMMON_SPECULATIVE_TYPE_DRAFT_MTP`.
- MTP model detection: `types_from_gguf` :2849-2882 looks for the `blk.N-1.nextn.eh_proj.weight` GGUF tensor → `DRAFT_MTP` (:2869-2871).
- The **draft context never gets a MoE cache**: `common_base_params_to_speculative` :3025-3077 sets `result.moe_cache_size = 0` at :3066-3067 with the comment "the MoE cache is only used by the target context" (`examples/speculative/speculative.cpp:107` does the same). Consequence: the draft MTP head (block 40, which contains its own MoE FFN) pays the full host→GPU expert upload path (`sched_copy_experts`, see §3) on **every draft step**, cache or not.

### 1.2 Draft MTP impl (`common_speculative_impl_draft_mtp`, common/speculative.cpp:1793-2323)

Three modes (:1807-1813): `is_mem_shared` (gemma4-style: shares target KV, one graph for all heads), `chain_heads` (n_mtp_layers>1 && !shared), or the plain single-trained-head mode used by Qwen3-family MoE. For the baseline model: **single head, 1 draft token per llama_decode call on ctx_dft**.

Key state:
- `pending_h` [n_seq][n_embd] (:1815-1818): hidden-state carryover across batches (h_p paired with x_{p+1}).
- `dev_rows` mode :1917-1923: `llama_set_embeddings_nextn_dev(ctx_tgt, true)` + `llama_set_ctx_state_src(ctx_dft, ctx_tgt)` → target h rows **stay on the dGPU**; the draft reads them in place (`supports_state_row` src/llama-context.cpp:1656-1672). This is the zero-copy fast path; when it fails, the host fallback copies **the whole verify batch's h rows to CPU** per step (:2101-2107).

Per-round flow (server-driven, tools/server/server-context.cpp post_decode :4755+):

1. **Verify decode (target, ctx_tgt)**: batch of n_draft+1 = 4 tokens (base + 3 drafts) — a *normal* target decode graph with n_tokens=4. The graph is the standard decoder graph; per token 8 experts → `mul_mat_id` with M = 32 rows (n_tokens × n_expert_used) into the expert banks.
2. **Acceptance + sampling** (common/sampling.cpp):
   - Greedy/low-effort path `common_sampler_sample_and_accept_n` :698-730: sequential `common_sampler_sample(gsmpl, ctx, idxs[i])` per draft position → **`llama_get_logits_ith` per position** (common/sampling.cpp:157); breaks on first mismatch :716.
   - Rejection path `common_sampler_sample_and_accept_n_rejection` :744-848: `common_sampler_sample` :761 + `common_sampler_get_candidates` :763, grammar masking + p_norm rescale :766-790, q_x = prob of draft token under draft distribution :793, accept w.p. min(1, p/q) :803-807, else residual-sample norm(max(0, p−q)) :809-836. Exact-preserving.
   - `llama_get_logits_ith` **synchronizes the whole context first** (src/llama-context.cpp:4661-4666 → `ggml_backend_sched_synchronize`, ggml-backend.cpp:2490-2494 — syncs **all** backends).
3. **Catch-up draft decode** (`process()`, common/speculative.cpp:1966-2111): for each seq, the draft batch pairs token k with target h row k−1; `llama_process(ctx_dft, DECODE)` per head :2055. h rows come from target via event-based `get_h_nextn_rows` (src/llama-context.cpp:1623-1634, waits only the h-write event, not a full sync) or, on the host fallback path, full-batch row fetch :2101-2107.
4. **Draft steps** (`draft()`, :2113-2277): per step: `llama_process(ctx_dft)` :2175, sample :2193, read draft h row :2194 (`llama_get_embeddings_nextn_ith` — CPU readback per step), p_min cutoff :2208, re-add batch with `set_embd_state` :2243-2253. With `params.backend_sampling` (:1874-1886), ctx_dft carries a `top_k(10)` sampler chain and only the top-10 candidates/probs are read back (`get_sampled_candidates_ith`, src/llama-context.cpp:1283-1299; filled by `copy_tensor_async_rows` at :2522) — the full vocab logits copy is skipped (`needs_raw_logits` :2121-2136).
5. **Accept** (:2279-2299): `pending_h` row i_h = min(n_accepted, n_rows-1) via `llama_get_embeddings_nextn_rows` :2290-2295 (event-based) or host memcpy :2298.

### 1.3 Sync-point count per MTP round (n_max=3, dev_rows, backend_sampling)

| Step | Hard syncs | Evidence |
|---|---|---|
| Target verify decode | **1** ids-readback sync (no-cache path, one per layer is avoided by st.ids caching — see §3; with cache: 1 per layer) | src/llama-context.cpp:3156-3157 |
| Verify sampling | **1** full ctx_tgt sync at first `llama_get_logits_ith` | src/llama-context.cpp:4661-4666 |
| Draft catch-up decode (1) | 1 ids sync (ctx_dft sched) | src/llama-context.cpp:3156-3157 |
| Draft steps ×3 | 1 ids sync + 1 ctx_dft sync each (sampled-candidates readback; *likely* via output_reorder→synchronize — unverified whether output_reorder itself syncs) | :3156-3157; :1283-1299 |
| h handoffs | 0 hard syncs (event-based) if dev_rows | src/llama-context.cpp:1623-1634 |

≈ **8 hard device syncs per ~3.17-token round** plus the expert-upload gaps (below). Each sync drains the Vulkan pipeline and blocks the CPU's graph-construction thread; at 19.1 t/s (52 ms/token ≈ 165 ms/round) the syncs themselves are cheap (µs-ms) but each ends GPU/CPU overlap.

Draft graph shapes: ctx_dft runs a **1-token decoder graph** per draft step (own sched, own split cache). Target verify: **4-token decoder graph**. Both are stable across steps → `can_reuse` (src/llama-graph.cpp:1623-1670, per-input checks incl. kq-mask reuse :53-90) succeeds → `model.build_graph` and `ggml_backend_sched_alloc_graph` are skipped on the reuse path (src/llama-context.cpp:1811-1884) — **split assignment is cached across steps**; only `compute_splits` re-runs (and with it, every per-split input copy and copy callback, every step).

---

## 2. Why the MoE cache hurts MTP (19.1 → 17.2)

### 2.1 What the cache actually does per step

`src/llama-moe-cache.cpp`, per MoE layer per decode step, via the scheduler's **host-weight copy callback** (`compute_splits` copies host WEIGHTS inputs last "so the copy callback can read the other inputs of the split", ggml-backend.cpp:2235):

- `impl::copy` :767-862: finds the GET_ROWS slot-lookup node in the split graph (:780-788, asserted not first node :790-798), **reads back the router's selected expert ids and fully synchronizes the backend** (:804-806, `ggml_backend_tensor_get_async` + `ggml_backend_synchronize`), runs the CRF-LRU plan (:820; 8 recency classes :27, half-life 128 tokens :28, victim score age/2^c :166; clock advances by n_tokens per plan), updates the CPU map (:823-833), **uploads missing experts** per bank with consecutive-id run merging (:836-850, async), writes the slot map back (:859).
- The slot map itself (`slots = ggml_get_rows(slot_map, ids)` :929) is a **host weight pinned to the layer's device backend** (:933) with the comment :927 "slot map is a host weight → scheduler starts a NEW SPLIT here and copies it with the copy callback" → **one extra forced split per layer per step** (ggml-backend.cpp:1753-1760: any host-weights src on an incompatible backend forces a split).
- Cache-hit path: `build_experts` :949-963 places the cached mul_mat_id first and the (optional) CPU-part second via `ggml_add` (:955-958) so misses upload while the cached part runs.

### 2.2 The gating condition — hypothesis (a) is FALSE

`get_slot_map` :691-703 returns nullptr only when `n_tokens == 0 || n_tokens > max_batch (32, :369) || min(n_tokens*n_expert_used, slot_map->ne[1]) > n_slots`. The MTP verify batch is 4 tokens → **the cache is still fully active for MTP** (hypothesis (a) "batch>1 disables cache" is refuted for n_max=3). Only a cache small enough that n_slots < 32 per group would trip the third condition and fall back to the no-cache path.

### 2.3 Actual mechanisms (code-verified, impact estimated)

1. **4× faster LRU clock + 4× slots per step → churn.** Each verify step demands up to 32 expert slots per layer and advances the CRF clock by n_tokens (:166 area). The effective recency half-life (128 tokens) becomes ~32 verify steps instead of ~128 decode steps. At 4096 MiB the cache covers only ~20-25% of the ~10k expert instances (256 experts × 40 layers; IQ4_XS FFN-512 expert ≈ 3 × 512×n_embd×0.53 B ≈ 1.5-1.7 MiB, *unverified dims*), and 4 diverse tokens per step hit a wider expert set than 1 token → hit rate collapses relative to non-MTP, so the cache uploads about as much as the no-cache path **plus** it pays the slot-map machinery.
2. **Per-layer mid-graph sync + CPU plan stall, 40×/step.** `impl::copy` :804-806 synchronizes the device per layer to read 32 ids. Between that sync and the async upload issue, the GPU is idle (router→ids was just computed; the next heavy node — the expert mul_mat_id — waits for the upload). Without the cache the same count of per-layer syncs exists (see §3.1) but the CPU work between sync and upload is trivial (id grouping, :3172-3180) vs a CRF plan over 256 experts; and there is no GET_ROWS/slot-map split/write-back per layer.
3. **Extra splits + ops per layer:** forced slot-map split (:927-933) + GET_ROWS dispatch + slot-map write-back (:859) + stats bookkeeping (:852-856) — ~40 extra small dispatches and one extra split boundary per step vs no-cache.
4. **pipeline_parallel is disabled when moe_cache_size > 0** (src/llama-context.cpp:575-581, "not supported by the MoE cache") — irrelevant on the single-dGPU baseline but blocks a future CPU/GPU pipeline path.
5. **The draft context never uses the cache** (:3066-3067) — the MTP head's own MoE pays full uploads 3×/round regardless. This is a constant cost, not the cause of the delta, but it means the cache only ever accelerates the 1-of-4 graphs per round (the target verify) while its overhead is also paid only there.

**Net:** for MTP the cache is pure overhead at 4096 MiB (≈10% = ~5 ms/token: 40 GPU-idle sync/plan gaps ≈ 0.1 ms each plus churned upload volume ≈ no-cache volume + slot-map ops). At 2048 MiB the measured 12.8 t/s is *not explained by the code path I could trace*: either the slot-count gate (:698-699) trips per-layer with heavy fallback re-probing, or churn reaches near-full upload volume every step plus re-planning. **Unverified** — needs a runtime trace (`MCT1` trace exists, :644-680; `log_stats` :864+ reports hit rate + MiB uploaded; run with `--moe-cache 2048` and compare `hit rate`/`MiB uploaded` against 4096).

### 2.4 Fix proposals for the MTP×cache interaction (ranked)

1. **Gate the cache off for multi-token verify batches** (or auto-scale): in `build_ffn` (src/llama-graph.cpp:2514-2516) / `get_slot_map` (:691-703), skip lookup when `n_tokens > 1` in spec-verify contexts and let `sched_copy_experts` handle the batch (it uploads only the union of used experts). Restores the no-cache 19.1 t/s path for MTP while keeping the cache for non-MTP.
2. **Decouple the per-layer sync from the plan**: issue the ids readback for layer L+1's router while layer L's attention/FFN still occupies the GPU (graph reordering or a pre-pass that computes all routers first). Removes ~40 GPU-idle gaps/step for both cache and no-cache paths (see §6).
3. **Cache the drafts too** (give ctx_dft its own small MoE cache, or share banks): the MTP head's MoE uploads 3×/round for ~1 layer's worth of experts; with its own slot map it would upload ~nothing after warmup. Removes ~3 sync+upload rounds per spec round.
4. **Token-major LRU**: plan() could accept the 4-token batch as 4 recency observations with per-token expert sets, keeping hot-expert residency closer to the 1-token cadence. Cheaper but less certain than (1).

---

## 3. Scheduler per-decode-step overhead

### 3.1 Split structure and the copy-experts callback

- `split_graph` (ggml/src/ggml-backend.cpp:1483-1826) forces a **new split whenever a backend changes or a WEIGHTS src lives on an incompatible backend** (:1753-1760). With experts on host buffers and everything else on the dGPU, the decode graph gets ~2 forced splits per MoE layer (gate_up `mul_mat_id`, down `mul_mat_id`) → ≈ **80-90 splits per verify step** (plus slot-map splits with the cache → ~125). Each split boundary costs: event record (ggml-backend.cpp:2292-2294), input copies (:2236-2250), and a backend `graph_compute` submit. Vulkan supports scheduler events (`ggml_backend_vk_event_record` :16351-16387 / `event_wait` :16389-16405), so split boundaries are **not** hard syncs — only no-input backend changes hard-synchronize (:2226-2232).
- **Expert upload path (no cache)** — `sched_copy_experts` (src/llama-context.cpp:3127-3209), invoked from `compute_splits` as `callback_copy` on host weights (:2134-2137):
  - Requires the split's first node to be `MUL_MAT_ID` with `src[0] == dst` (:3141-3144); ids = node->src[2] (:3146).
  - **Ids readback + full backend sync** (:3156-3157) once per **distinct ids tensor per graph compute** (st.ids cache :3154-3169, reset per compute :3115): the same ids tensor serves gate_up and down within a layer (→ 1 sync/layer), different per layer → **~40 hard syncs per verify step** even without the MoE cache.
  - Marks used experts (:3159-3166), groups consecutive ids (:3172-3180), uploads each group **async** (`ggml_backend_tensor_set_async` :3197-3203; 512 B padding after the last expert for CUDA MMQ NaN safety :3197-3199 — wasted 512 B/upload on Vulkan, harmless).
- **With the cache**, `moe_cache->copy` runs first (:3131) and the MUL_MAT_ID-first-node check no longer matches (the split starts at GET_ROWS(slot_map)), so the ids sync is replaced by the per-layer slot-map sync (§2.3.2) — the sync **count is the same (~40/step)**; the cache adds plan time, slot-map ops, and churn.
- Prefetch: `prefetch_inputs` (ggml-backend.cpp:2155-2189) copies the **next** split's host inputs early so a CPU split overlaps GPU — but only for `GGML_BACKEND_BUFFER_USAGE_COMPUTE` buffers (:2178-2182). **Expert weights are `USAGE_WEIGHTS` (src/llama-moe-cache.cpp:614-620; model weights likewise) → never prefetched.** The upload of layer L+1's experts can only start after layer L+1's router ids sync — serializing upload bandwidth against compute for every layer.

### 3.2 Split caching, realloc, parallel copies

- `ggml_backend_sched_alloc_graph` (:2450-2467) runs `split_graph` + `alloc_splits` on **every new graph**; reuse-stable decode graphs (§1.3) skip it. Split count can be queried (`get_n_splits` :2521-2523) — worth logging per step in a trace build.
- `graph_realloc_callback` (src/llama-context.cpp:3077-3094) logs `n_reallocs_same/diff` — reallocs force a full re-split + realloc of split buffers; watch this counter when switching between draft (1 tok) and verify (4 tok) graphs on contexts with shared gaTensors. *Unverified whether the MTP round triggers reallocs between the alternating shapes (different contexts, so likely no).*
- Parallel copy buffers: `n_copies = parallel ? GGML_SCHED_MAX_COPIES : 1` (:2326). After a full sync, `next_copy=0` ("same copy every time during generation", :2495-2499). *Unverified* whether `parallel` is enabled for this build — if not, activation double-buffering between verify and draft contexts is off.

### 3.3 What runs on the CPU at all

In the default no-cache config, all ops are claimed by the GPU (host experts are uploaded, not computed). The CPU only builds graphs, runs copy callbacks, plans LRUs, and samples. `pipeline_parallel` (src/llama-context.cpp:575-600; needs n_devices>1 → inactive on the single-dGPU baseline; and blocked by the cache anyway) is the only CPU-compute overlap machinery — a CPU expert tier (`--moe-cache-cpu-share`, common/arg.cpp:2769; `cpu_part` in `build_experts` src/llama-moe-cache.cpp:949-963) exists but adds GPU→CPU→GPU activation traffic per layer with misses (small: 512×n_tokens floats).

---

## 4. KV cache, quantized KV, attention build

- **KV write is a single fused op**: `ggml_set_rows(ctx, k, k_cur, k_idxs)` (src/llama-kv-cache.cpp:1514, V at :1549/:1570). Vulkan SET_ROWS supports dst **q8_0/Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/IQ4_NL** with F32/F16 src (ggml-vulkan.cpp:16864-1685) → `-ctk/-ctv q8_0` writes are one dispatch, quantization in-op. docs/ops.md's 🟡 for SET_ROWS is presumably about non-quant dst types/backends, not q8_0 on Vulkan (*unverified — check the 🟡 reason in ops.md*).
- **Quantized V requires flash attention** (src/llama-context.cpp:615-618 throws otherwise). Vulkan FLASH_ATTN_EXT accepts K/V in F32/F16/BF16/Q8_0/Q5_1/Q5_0/Q4_1/Q4_0/IQ4_NL (ggml-vulkan.cpp:16797-16812) → **q8_0 KV works in the FA path**. Restrictions: q must be F32 (:16788), mask F16 (:16794), HSK/HSV %8 == 0 (:16782), needs coopmat2 or subgroup_shuffle+vote (:16819). The 🟡 on FA in docs/ops.md is explained by the **src[5] kv_rows form being unsupported** (:16775-16778).
- **kv_rows (unified cache) is dead on Vulkan**: `resolve_fused_ops` (src/llama-context.cpp:707-731) probes `LLM_FUSED_OP_FLASH_ATTN_KV_ROWS` per device and requires the fused op's device == `model.dev_layer(il)` (:686-696); on Vulkan the probe fails → "the fallback attends to the whole unified cache with a dense mask" (:712-717). So with the unified KV cache, every verify/draft token attends **the whole padded n_kv** — attention flops/bandwidth scale with total cache size (including other slots and rolled-back draft rows), not the seq's cells. Impact is second-order at single-seq small n_ctx; grows with n_kv (each token scans n_kv K/V rows × n_layer). Implementing `src[5]` kv_rows in the Vulkan FA kernel removes this.
- **K-shift is unfused but rare**: `build_rope_shift` (src/llama-kv-cache.cpp:2130-2178): plain-K fast path is a single `ggml_rope_ext_inplace` on the rot-dim view (:2144); quantized/K-normed path is dequant → div → `ggml_rope_ext` (:2162) → requant via `ggml_cpy` (:2178) over full rows. Only runs on context shift.
- **Rope→KV-write is fused at the Vulkan layer**: pattern `rms_norm_mul_rope_view_set_rows {RMS_NORM, MUL, ROPE, VIEW, SET_ROWS}` (ggml-vulkan-types.h:537-610; pulled forward in ggml_vk_graph_optimize :16188-16241) — the per-layer q/k prep chain collapses into one dispatch group.

---

## 5. Fusion machinery

Two independent fusion layers exist:

### 5.1 llama-level fused-op registry (small)

`LLM_FUSED_OP` enum (src/llama-graph.h:50-55): FLASH_ATTN, FLASH_ATTN_KV_ROWS, DSV4_HC_PRE/COMB/POST, TOP_K_MASK. `res->add_fused_node` sites: flash attn src/llama-graph.cpp:3159; top-k mask :3571; DSV4 hyper-connect models/deepseek4.cpp:293,398,424, models/glm5-next.cpp:377,471,497,948, models/qwen4exp.cpp:395,438,891, models/xing4-0.cpp:429,527,560. Probes (src/llama-context.cpp:121-161) drive device capability resolution (:707-731). This registry marks *intentionally fused single ops*, not a general pattern matcher.

### 5.2 Backend-level fusion — Vulkan graph_optimize (the real machinery)

`ggml_vk_graph_optimize` (ggml/src/ggml-vulkan/ggml-vulkan.cpp:15964-16349, registered as backend `graph_optimize` :16423; disable via `GGML_VK_DISABLE_GRAPH_OPTIMIZE` :4595): reorders each **split graph** into consecutive dispatch groups ("current_set") so the dispatch loop submits one pipeline batch per group.

**Fused patterns today** (ggml-vulkan-types.h:537-610, exact edge-wiring asserted):
- MoE routing chains — 5 top-k variants (`topk_moe_early_softmax_norm {SOFT_MAX,RESHAPE,ARGSORT,VIEW,GET_ROWS,RESHAPE,SUM_ROWS,CLAMP,DIV,RESHAPE}`, `..._sigmoid_norm_bias`, `..._sqrt_softplus_norm_bias`, `..._early_softmax`, `..._late_softmax`) + `snake`, `topk_qsa`.
- Norm chains: `rms_norm_mul_add_mul`, `rms_norm_mul_add` (fused-residual), `rms_norm_view_set_rows`, **`rms_norm_mul_rope_view_set_rows`** (norm+mul+rope+KV-write in one group).
- `hc_post_gate {SCALE,UNARY,SCALE,DSV4_HC_POST}`.

**Pull-forward heuristics** (:16125-16306, NUM_TO_CHECK=20 window): RMS_NORM+MUL→ROPE :16188-16204; ROPE/RMS_NORM+VIEW+SET_ROWS :16206-16241 (`ggml_can_fuse_subgraph_ext` :16225); **MUL_MAT_ID+ADD_ID→MUL** :16242-16256; MUL_MAT+ADD+ADD :16257-16271; SSM chains :16272-16284; UNARY+MUL :16286-16305; view pull pass :16308-16333. Dispatch-side guards: `ggml_vk_can_fuse`/`ggml_can_fuse_subgraph`/`num_additional_fused_ops` :15667+ (e.g. :15746).

**Already fused via ggml builtins on the Qwen decode path**: `ggml_swiglu_split` (src/llama-graph.cpp:2597) fuses gate×up activation; merged `gate_up_exps` → one mul_mat_id :2532-2546; DSV4 HC ops; SET_ROWS quantizing KV writes; FA (K/V q8_0).

### 5.3 What remains UNFUSED on the decode path (per layer, per step)

1. **MoE aggregation add-chain**: `build_ffn` builds 8 per-expert views then a chain of 7 `ggml_add` nodes (src/llama-graph.cpp:2712-2725), plus the router-weight `MUL` (:2696-2699) and (for Qwen) post-expert `MUL`+`RMS_NORM` (:2690-2694). No vulkan pattern covers ADD-chains of views → **7 separate elementwise dispatches × 40 layers = ~280 dispatches/step** (verify) at ~5-20 µs dispatch+barrier each ≈ **2-6 ms/step of pure launch overhead** (*dispatch cost unverified; count is code-certain*).
2. **Shared-expert add + down-bias add** around the MoE (ggml_add sites adjacent to :2684-2687) — same class.
3. **MTP head glue** per draft step: eh_proj matmul + norm + embd-add chains are individually simple; the sampler top_k chain runs on ctx_dft GPU (fine).
4. K-shift chain (rare; §4).

### 5.4 test-fusion harness

tests/test-fusion.cpp (built tests/CMakeLists.txt:232; docs tests/fusion/README.md): runs every test-llama-archs dummy model per device in prefill (32 tok, 1 graph) + decode (16 tok, 16 graphs) modes; queries fusion counters via the ad-hoc proc-address API `ggml_backend_fusion_get/_stats_init/_stats_reset/_stats_get/_set_enabled` (:321-325; comment :39-41: "generic fusion debugging API — a backend that adopts fusion debugging exports these exact names"); gates NMSE(fused, unfused) ≤ 1e-4 :479 vs unfused run and vs CPU reference; baselines keyed `arch|moe|mode|label` — **a missing baseline row means a fusion pattern stopped matching** (:527-536). This is the regression harness for any new pattern added in §5.3.

### 5.5 ggml-backend-meta.cpp is NOT fusion

It is the **tensor-parallelism meta backend** (ggml-backend.h:212: "faster communication between backends, used for tensor parallelism"): composes multiple devices, splits weights along an axis, propagates split-state through views/reshapes (:503-1319), batched matmul with batches split across devices (:630); `graph_optimize = nullptr` (:2587); companion inter-backend comm in ggml-vulkan-comm.cpp (precision TODO :12-13). Inactive on the single-dGPU baseline.

---

## 6. Decode-step critical path audit & overlap opportunities

**Critical path per verify step (no cache, 4 tokens):**
graph reuse hit → set_inputs → `ggml_backend_sched_graph_compute_async` (src/llama-context.cpp:3117) → per split: event-wait inputs, **host-weights copy last → callback**: ids readback + **sync** (:3156-3157) → CPU groups ids → async expert upload → mul_mat_id split … ×40 layers → logits (async copy out, src/llama-context.cpp:2411-2424; skipped entirely if all outputs have backend samplers, :2121-2136) → CPU sampling after full sync.

**Idle-GPU structure:** for every MoE layer the sequence [router compute] → [sync + CPU id-grouping + upload] → [expert matmuls] serializes PCIe upload behind the ids sync — the dGPU is idle between router and mul_mat_id for upload-latency (≈ (32 experts×~1.6 MiB)/16 GB/s ≈ 3 ms/layer *if all 32 miss*; with typical reuse it's the union that uploads). Rough budget at 19.1 t/s = 165 ms/round: 40 × (sync+upload gap) dominates; the rest is attention + matmuls + ~300 dispatch overheads.

**Opportunities (ranked, see §7 for impact order):**
1. Kill the per-layer ids sync: either (a) upload the **union of ids across a window** — e.g. prefetch layer L+1's experts from *last step's* ids (temporal locality is exactly what the LRU exploits) during layer L's attention, or (b) reorder so all 40 routers run first, one readback, then bulk-upload. Removes up to 40 sync/step and overlaps upload with compute. This is the single biggest structural win for both cache and no-cache paths.
2. Give the draft context a (shared) expert cache or pin the MTP head's hot experts — 3 fewer upload+sync rounds per spec round.
3. Fuse the 7-add aggregation chain (§5.3.1) — needs one new keep-pattern in ggml-vulkan-types.h + dispatch support; guarded by test-fusion.
4. `needs_raw_logits` + backend sampling for the **verify** path too (currently the server samples target logits on CPU after a full sync; with backend samplers on ctx_tgt the sync moves after candidate readback — the sync itself remains but the 4×n_vocab copy disappears).
5. Implement FLASH_ATTN_EXT src[5] kv_rows on Vulkan to stop whole-cache scans under the unified cache.

---

## 7. Ranked findings & proposals (expected decode t/s impact)

| # | Finding / proposal | Mechanism (one line) | Evidence |
|---|---|---|---|
| 1 | Per-layer mid-graph ids sync + expert upload serialize behind compute | 40 hard `ggml_backend_synchronize` per verify step, GPU idle during upload each layer | src/llama-context.cpp:3156-3157; src/llama-moe-cache.cpp:804-806; ggml-backend.cpp:2235 |
| 2 | Gate MoE cache off for MTP verify batches (n_tokens>1) | Verify demands 32 slots/layer, 4× LRU clock → churn; cache ≈ pure overhead for MTP (19.1→17.2) | src/llama-moe-cache.cpp:691-703,:166; src/llama-graph.cpp:2514-2516 |
| 3 | Draft ctx has no MoE cache → MTP head uploads experts 3×/round | `moe_cache_size = 0` forced for draft | common/speculative.cpp:3066-3067 |
| 4 | Fuse the 8-view 7-add MoE aggregation chain | ~280 extra dispatches/step, no pattern covers ADD-chains | src/llama-graph.cpp:2712-2725; ggml-vulkan-types.h:537-610 |
| 5 | Prefetch/expert-upload overlap: weights excluded from `prefetch_inputs` | Only COMPUTE-usage buffers prefetch; expert uploads wait for ids sync | ggml-backend.cpp:2178-2182,:2155-2189 |
| 6 | Vulkan lacks FA kv_rows → unified cache scans whole n_kv | src[5] unsupported; probe fails; dense-mask fallback | ggml-vulkan.cpp:16775-16778; src/llama-context.cpp:712-717 |
| 7 | q8_0 KV fully supported on Vulkan (FA + SET_ROWS) → enable -ctk/-ctv q8_0 | Halves KV scan bytes + fits bigger ctx in 8 GiB | ggml-vulkan.cpp:16797-16812,:16864-16885 |
| 8 | 80-90 splits/step (2/layer) from host-weight boundaries; events (not syncs) at boundaries | WEIGHTS-on-host forces split; vulkan events avoid hard syncs | ggml-backend.cpp:1753-1760,:2292-2294 |
| 9 | Verify sampling full-vocab CPU readback + full ctx sync per round | `llama_get_logits_ith` syncs all backends; `needs_raw_logits` skips copy only if backend samplers registered | src/llama-context.cpp:4661-4666,:2121-2136; common/sampling.cpp:157 |
| 10 | Graph splits are cached across steps (reuse path) — not a per-step cost | can_reuse per-input checks; alloc_graph skipped | src/llama-context.cpp:1811-1884; src/llama-graph.cpp:1623-1670 |
| 11 | 2048 MiB cache → 12.8 t/s unexplained; needs runtime trace (MCT1) | gate :698-699 or churn+abort conditions — unverified | src/llama-moe-cache.cpp:644-680,:864+ |
| 12 | pipeline_parallel blocked by moe_cache_size>0 (future CPU/GPU overlap) | condition excludes cache | src/llama-context.cpp:575-581 |

*Draft logits/h readbacks (1 h row + top-10 candidates per draft step) are already minimal via dev_rows event handoffs (src/llama-context.cpp:1623-1634) and backend_sampling (common/speculative.cpp:1874-1886) — no action needed there.*

**Verification gaps:** per-dispatch cost estimate (§5.3), 2048-cache collapse cause (§2.3), whether `parallel` copies are enabled (§3.2), and ops.md 🟡 reasons for FA/SET_ROWS — all marked above; MCT1 trace + `--moe-cache` sweep with `log_stats` output would settle #2 and #11 empirically.
