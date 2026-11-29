# 05 — 性能 / 逻辑审计：小显存 MoE 运行时的第一性原理检查

- 日期：2026-11-29
- 代码：`fast-vulkan` @ `1c2032ecf`（“临时备份”提交）
- 机器：Ryzen 7 6800HS（8C/16T，39 GiB）+ RX 6700S 8 GiB（Vulkan1）
- 模型：`F:\models\Qwen3.6-35B-A3B\Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf`（22.85 GB，vocab 151936，256 experts / top-8）
- 方法：先做纯静态阅读，再用 MSVC 构建做针对性实测（§9）。

分级：**P0** = 直接决定小显存可用容量或正确性；**P1** = 明显性能/鲁棒性代价；**P2** = 卫生/边界。

| # | 问题 | 位置 | 影响 | 状态 |
|---|---|---|---|---|
| P0-1 | worst-case reserve 按 `n_outputs_max` 预留 LM head | `llama-context.cpp:860,1090,345` | CLI 安全；llama-bench 多预留 1.9 GiB | **已实测 + 已修** |
| P0-2 | host-weight 槽池延迟分配、脱离记账、每 context 一份 | `llama-context.cpp:3157+`、`common/fit.cpp:716` | 408–486 MiB 落在 WDDM 换页区 | 静态确认 |
| P0-3 | used 掩码按 ids 指针缓存 | `llama-context.cpp:3417` | 已由每次图计算的 `copy_experts.reset()` 限定作用域（上游 `6753a033f`） | **非缺陷（复核）** |
| P0-4 | `weight_slot` 在槽池接受前赋值 | `ggml-backend.cpp:1843,2185` | 回退路径的 WAR 竞争 | **已修复 + 验证** |
| P1-1 | router 设备阈值 64 vs offload 阈值 32 | `llama-graph.cpp:2378`、`ggml-vulkan.cpp:17595` | 32–63 token 三态区间未测且双输 | 静态确认 |
| P1-2 | PP 非权重跨后端拷贝回退到 host 级 drain | `ggml-backend.cpp:2243` | 长 ctx 敏感 | 静态确认 |
| P1-3 | 上传 ring 的 barrier / 失败路径 / 常量耦合 | `ggml-vulkan.cpp:14426+` | 脆弱 | 静态确认 |
| P1-4 | router shadow 归属首个 context 的设备集 | `llama-context.cpp:3241+` | 异构 draft 设备时 `GGML_ABORT` | 静态确认 |
| P1-5 | fused MTP 与质量门覆盖不足 | `bench_moe.py:411`、`common/speculative.cpp:2268` | 质量回归不被门禁拦截 | 静态确认 |
| P2 | 仓库卫生 / repack 边界 / 热路径 getenv | 见 §7 | 低 | — |

---

## 1. P0-1：worst-case reserve 按 `n_outputs_max` 预留 LM head

### 1.1 实测结论（本文件最重要的一条，且修正了最初的静态推断）

同一模型、同一 `-ngl 99 -ncmoe 41 -dev Vulkan1 -c 2048 -b 2048 -ub 2048`：

| 程序 | `n_outputs_max` | Vulkan1 compute buffer | 备注 |
|---|---:|---:|---|
| `llama-cli`（server 内部路径） | **1** | **304.02 MiB** | 与真实生成工作负载一致 |
| `llama-bench`（修复前） | 2048 | **2244.02 MiB** | 多预留 **1940 MiB** |
| `llama-bench`（`n_outputs_max = 1`） | 1 | **304.02 MiB** | 与 CLI 完全一致 |

原始日志：`build/p0-1/ub2048-v.log`、`build/p0-1/bench-pp2048-v.log`、`build/p0-1/bench-pp2048-fixed-v.log`。

结论：**CLI/server 不受影响**（它们通过 `server_context` 设置了输出上限，见 `tools/server/server-context.cpp:1233`）；**llama-bench 受影响**，修复前每 context 多预留约 1.9 GiB（其中 LM head 输出张量本身理论上约 1.16 GiB，其余为随 `n_outputs` 变化的图张量）。pp2048 从 640.7 → 647.3 t/s，差异来自分配/显存压力，不是运行时多算。

这一点直接推翻了“所有 CLI context 都付 1.16 GiB”的初始推断。测量再次证明：**先测再下结论**。

### 1.2 代码链（为什么只影响部分工具）

1. `src/llama-context.cpp:345`
   ```cpp
   cparams.n_outputs_max = params.n_outputs_max == 0 || has_encoder ? cparams.n_batch : params.n_outputs_max;
   ```
   `common/common.h:493` 默认 `n_outputs_max = 0`。
2. `src/llama-context.cpp:860`（`sched_reserve()`，构造函数 `:617` 调用）
   ```cpp
   const uint32_t n_outputs_pp = std::min(n_tokens, cparams.n_outputs_max);
   ```
3. `graph_reserve(..., n_outputs_pp, ...)` 写入 `this->n_outputs`（`:3025`）→ `graph_params.n_outputs`（`:3087`）→ 图上下文 `n_outputs`（`llama-graph.cpp:1709`）。
4. `build_inp_out_ids()` 建 `out_ids` 长度 `n_outputs`（`llama-graph.cpp:3001-3005`）；LM head 输入是 `get_rows(cur, out_ids)` → `t_logits = [n_vocab, n_outputs]`。

- `tools/cli` 本身没有设置参数，但它现在通过 `cli_server` 在后台线程启动 **llama-server** 并用 HTTP 交互（`tools/cli/cli-server.h:46`、`tools/cli/cli.cpp:61`）；日志中的 `srv decode`/`slot load_model` 即来自该路径。输出上限由 `server_output_limits()`（`tools/server/server-context.cpp:1233`）设置。
- `llama-bench` 直接调用 `llama_init_from_model`，只设置了 `n_outputs_max_per_seq = 1`；`n_outputs_max` 仍为 0 → `n_batch`。**这正是修复前的 1.9 GiB 来源。**

### 1.3 对既有测量的影响

`llama-bench` 是 `CLAUDE.md` 规定的性能声明唯一来源。修复前，它比真实 CLI 少约 **1.9 GiB** 显存余量：

- 所有 `-ncmoe` 放置扫描/悬崖位置都是在更紧的预算下测的，偏保守；
- R7 把 “bench 悬崖位置低于 CLI” 归因于 auto-ctx 的 KV 差（~1.2 GB）；现在看，**reserve 的 ~1.9 GiB 差异也是同一量级**，该归因需要重做；
- 长 prompt/PP 的绝对 t/s 也受显存余量影响。

### 1.4 已做修复

`tools/llama-bench/llama-bench.cpp` 的 `to_llama_cparams()` 现在：

```cpp
if (!embeddings) {
    cparams.n_outputs_max = 1;   // test_prompt/test_gen 都只输出一行
}
cparams.n_outputs_max_per_seq = 1;
```

`test_prompt` 只把最后一个 token 标记为 output、`test_gen` 每次 1 个 token，因此非 embedding 模式下 1 是正确的最坏值。`-embd 1` 需要每个 token 的 logits，保留完整预留（实测 `-p 32` 时 `n_outputs_max=32`，compute 31.56 MiB，无 realloc）。若未来某个 bench 变体需要更多输出行，必须同步调大，否则 scheduler 会走已有的 realloc 路径（结果仍正确，只是会多一次分配并打日志）。

**注意**：`llama-perplexity` 需要每个 ubatch token 的 logits，不应把它的 `n_outputs_max` 调小。

### 1.5 仍建议

- 对任何直接使用 `llama_init_from_model`、且不设置 `n_outputs_max` 的新工具，默认值 `n_batch` 会在 `-ub 2048` 下预留 ~1.16 GiB。可在 `sched_reserve` 把预留上限压到 `n_seqs × n_outputs_max_per_seq`（不改变运行时正确性），或在 common 层统一设置。
- 该问题已不再是 CLI/server 的运行时问题，优先级从 P0 降为“测量一致性 + 新工具防呆”。

---

## 2. P0-2：host-weight 轮转槽池的分配时机与记账（已处理，A/B 见 §9）

`src/llama-context.cpp:3157` `sched_alloc_weight_copy()`。**实测后的机制修正**：

- lazy 路径并不是“第一次真实 PP”才分配：`sched_reserve()` 的 PP 图（`n_tokens = min(n_ctx, n_ubatch)`）本身包含 host-weight 拷贝，因此槽池在 **context 构造期间**、`graph_reserve` 的 split 阶段分配。顺序是：
  `模型权重 → output buffer → KV cache → [PP split: 槽池] → gallocr compute buffer`。
  所以它并非“最后一个分配”，但确实在 **KV 之后**；KV 会随 `-c` 增长（16k q8 ≈ 0.67 GiB），是先于槽池提交的大块。
- 本次改为 eager：`init_weight_copy_pools()` 在 `init_moe_router_shadows()` 之后、output/KV/compute 之前分配（`llama-context.cpp:521` 附近），顺序变为
  `模型权重 → 槽池 → output → KV → compute`。`LLAMA_MOE_EAGER_SLOTS=0` 可回退到 lazy 做 A/B。
- **槽池尺寸按“本 placement 的 host 专家最大张量”计算**，不是固定值：
  - `-ncmoe 41`（全部专家 host）：最大单张量 210 MiB（层的 q5_K down）→ **630 MiB**；
  - `-ncmoe ≤33`：210 MiB 的层（34/38/39）在 GPU 上，host 最大为 176 MiB → **528 MiB**。
  文档此前写的 486 MiB 是层平均值的估计，低于实际池大小；层的专家实际是 464–562 MiB（取决于该层 down 是 q4_K 还是 q5_K）。
- 槽池不属于 gallocr，常规显存分解看不到。auto-fit 的 `common/fit.cpp:716-729` 会补 `3 × max_exps_bytes`；
  本次把条件从“设备上有任何层”收紧为 **`op_offload && n_ubatch ≥ 32 && n_part > 0`**（只有真正有 host 专家溢出的设备才需要）。
- 每 **context** 一份：MTP 时 target 与 draft 各一个 context。当 MTP head 的专家也在 host（`-cmoe` / `-ncmoe 41`）时，draft 的 catch-up 预填充会建第二个池；推荐配置 `-ncmoe 33` 下 MTP block 的专家在 GPU，draft 不需要池。

第一性原理：槽池是上传流的 3 级双缓冲，作用是把 copy(i) 的等待从“紧邻前一 compute”放宽到“3 个 split 之前”，换来上传/计算重叠（2 槽实测 643 vs 3 槽 674 t/s PP）。它是**真实的工作集**，不能靠“晚点分配”消除；能做的只有：

1. **让分配顺序确定、成本可见**（本次 eager + 日志 + fit 记账）；
2. **不要用看不见的 630 MiB 去做放置决策**（长 ctx 下的 `-ncmoe` 必须把它算进去）；
3. 多 context 共享/减少槽数是后续可选项（2 槽省 210 MiB，但 PP −4.6%，不划算）。

本次实现：`llama_context::init_weight_copy_pools()`、`weight_copy_slot_stride()`、`ensure_weight_copy_pool()`；lazy 路径保留作为兜底；MTP context 只扫描 NextN 层；fit/measurement（`no_alloc`）context 的临时分配保留，以维持 estimator 口径。日志：

```
ensure_weight_copy_pool: weight copy slots on Vulkan1: 176.0 MiB x 3 (total 528.0 MiB)
init_weight_copy_pools: reserved 1 host-weight slot pool(s), 528.0 MiB total, before the KV/compute allocations
```

A/B 结果（eager vs lazy，同一 `-d 6000 -p 10000` 工况）见 §9。若 eager 中性，则它的价值是“确定性与记账”；若为负，则回退默认 lazy。

---

## 3. P0-3：used 掩码按 ids 张量指针缓存（复核结论：**非缺陷**）

初始静态分析（保留于此作为教训）：`src/llama-context.cpp:3417` 只用 ids **指针**判断是否重算 used 掩码；图复用时同一 ids 张量对象会在多个 ubatch 间重复使用而内容已变，单层 MTP 图在 `32..127` token 的 catch-up 上可能沿用旧掩码而漏上传专家。

**复核**：`llama_context::graph_compute()` 在每次图计算前调用 `copy_experts.reset()`（`src/llama-context.cpp:3135`，上游 `6753a033f` "ggml: refactor selective expert copying to user code"）。因此缓存的作用域就是一个 ubatch 图（其所有 split），跨 graph/ubatch 必然失效；单层 MTP 图的复用也被覆盖。**无需修改**。

- 保留该 reset 是正确性的前提；若未来移动/删除它，上述失效模式会重新出现。header 里已有 “reset before each graph compute” 的注释。
- 教训：静态审计必须检查状态的生命周期，而不只看缓存键本身；这次误报已从修复清单移除。

---

## 4. P0-4：`weight_slot` 在槽池接受之前赋值

`ggml/src/ggml-backend.cpp:1843-1848`：

```cpp
if (pingpong && is_host_weight(src) && callback_alloc_copy) {
    if (split->weight_slot < 0) {
        split->weight_slot = weight_slot_next++ % (GGML_SCHED_MAX_COPIES - 1);
    }
    pooled = callback_alloc_copy(backend, src, split->weight_slot, ...);
}
if (pooled != NULL) { ... } else { /* 普通 galloc 拷贝 */ }
```

但 `copy_event_slot()`（`:2185-2189`）与 split 结尾的 event 记录只看 `split->weight_slot >= 0`。若回调返回 NULL（`src->view_src != NULL`、`ggml_nbytes(src) > slot_stride`、分配失败），拷贝落到普通 galloc 区域，却仍然：

- 只等待“同一 slot 在 3 个 split 之前”的事件（跳过了紧邻前一 split 对同一 galloc 区域的写入）；
- 记录 slot 事件而非通用事件。

这是明确的 WAR 竞争/潜在数据损坏路径。当前专家权重是 base tensor 且首个 PP 图即建池，主路径未触发；任何 host 权重的 view/超大张量会触发。

**修复（2026-11-29）**：

- `ggml_backend_sched_split` 新增与 `inputs` 平行的 `bool * inputs_pooled`；在 `split_graph` 里每创建一个输入拷贝就记录 `pooled != NULL`；`inputs_grow`/`sched_free` 同步 realloc/free。
- `copy_event_slot()` 只有在**该输入**确实使用池张量时才返回槽事件；回退输入返回 `last_event_slot`（最近一次 compute 的通用事件），恢复原始 WAR 语义。
- split 结尾仍按 `weight_slot >= 0` 记录槽事件：即使该 split 的某个输入回退，记录也是保守正确的（下一个同槽拷贝多等一点，不会少等）；`last_ev_slot` 因此始终指向最近事件。

**验证**：构造强制回退路径 `-ot '^output\.weight=CPU'`（output.weight 515 MiB > 槽步长 210 MiB → `sched_alloc_weight_copy` 返回 NULL）。1-chunk PPL：正常路径 **7.6176**，回退路径 **7.6176**，逐位一致；完整 PPL 门在 P0-4 构建上复跑：**6.7566 / 6.7566 / 6.7451**，与修复前逐位一致（见 §9.5）。该人工配置每 pass 134s 是 515 MiB host 权重拷贝叠加显存压力的副作用，不是正常路径的回退成本。

---

## 5. P1：调度器与上传路径

### 5.1 32 / 64 双阈值

- Vulkan `offload_op` 阈值：`GGML_OP_OFFLOAD_MIN_BATCH` 默认 **32**（`ggml-vulkan.cpp:17595`）。
- host router 设备影子阈值：`LLAMA_MOE_ROUTER_DEV_MIN` 默认 **64**（`llama-graph.cpp:2378`）。

`n_tokens ∈ [32,63]` 时：router 在 CPU，专家被 offload 到 GPU，ids/激活需要额外跨后端拷贝——**比全 CPU 和全 GPU 都差**，且从未被基准覆盖。建议对齐（用同一个阈值或直接引用 `op_offload_min_batch_size`）。

### 5.2 PP 图中非权重拷贝的兜底 drain

`ggml-backend.cpp:2243-2260`：异步拷贝失败时执行 `ggml_backend_synchronize(input_backend)` 与 `event_synchronize`（host 阻塞、排空 GPU）。decode 由 presync 规避，但 presync 的前置条件是 `!use_events && n_copies==1 && 至少 2 个跨后端非权重输入`（`:2389-2415`）。长 ctx 下任何新的输入形态都会退回逐拷贝完整同步。建议把该条件写成断言/计数并在 trace 中可见。

### 5.3 上传 ring

`ggml-vulkan.cpp:14426+`：

- 2 槽 + 每次拷贝一次 host 阻塞 `waitSemaphores`，对 136 MiB 粒度可以接受；
- 相比 pinned 直写多一份 memcpy；
- host→coherent 写入与 DMA 之间没有显式 barrier，消费顺序靠 transfer timeline；`ggml_backend_vk_event_wait` 把 compute 事件 push 进 transfer ctx 的 wait 列表（`:16540`）是 WAR 真正成立的关键，重构时不能丢；
- `ggml_vk_submit_transfer_ctx` 的失败分支实际不可达；
- `upload_staging_size` 只增不减；
- 槽数 `3` 同时硬编码在 `GGML_SCHED_MAX_COPIES-1` 与 `weight_copy_pool::n_slots` 两处，应改成一处常量。

### 5.4 router shadow 的设备归属

`llama-context.cpp:3241+` `init_moe_router_shadows()` 在**第一个** context 构造时创建，buffer 存在 `llama_model` 上，设备取自该 context 的 `backends`。若后续 context（如把 draft 放到另一设备）的设备集不同，预分配张量的 buffer 对该 scheduler 不可识别 → `GGML_ABORT`（“pre-allocated tensor ... cannot run the operation”）。另外 `host_router` 的“整段 MoE 单 split”假设在存在 router bias/LoRA 时会被设备侧小张量打破，优化静默失效。

---

## 6. P1：MTP fused catch-up 与质量门

1. **默认开启但不在质量门内。** `LLAMA_SPEC_FUSE_CATCHUP` 默认 1；`scripts/bench/bench_moe.py` 的 PPL 只跑 `-ncmoe 41`、无 MTP、无 `LLAMA_MOE_CPU_ROUTER`；mtp 段只打印 acceptance，不设下限。建议：
   - mtp 配置增加 acceptance / mean-len 相对 `baseline.json` 的下限（如 −1%）；
   - 增加 `-ncmoe 28 + LLAMA_MOE_CPU_ROUTER=1 + MTP` 的 PPL 变体。
2. **fused 视觉行丢失 `n_rows`**：`common/speculative.cpp:2268` 把 stash 的 embedding 重建成 `{data, 1, total}`，多行 embedding token 的几何会变。纯文本不受影响。
3. `fuse_pend` 只表达“上一轮 draft 后预期一次 verify”，不校验下一个 `process()` 的批内容；`begin()`、`accepted=-1`、`pos0` 检查覆盖主要情况，但被丢弃的 stash 要等下一次 eager catch-up 才补齐。`accept(is_other)` 被忽略。
4. `quality_gate()` 在缺少 `ppl-gpu-split` 时直接 `return True`（`:425-428`），因此 `--strict` 在 `--only bench` 下不是质量门。建议 `--strict` 强制要求 ppl 段。

---

## 7. P2：杂项 / 仓库卫生

- 根目录提交了 5 个 `apply-*.ps1`（约 540 行）与 `common/speculative.cpp.bak`（3789 行）。**本次已 `git rm` 删除。**
- `repack_iq4_xs_to_iq4_xs_16_bl` 用 `t->ne[1] % 16` 做校验；对 3D 张量应检查 `ggml_nrows(t) % 16`（当前模型 512/2048 都能过，属潜伏）。
- `sched_copy_experts` 每次调用读两次 `getenv("LLAMA_MOE_ALL_USED_MIN")`；loader 每个 tensor 读 `getenv`。量级小，可静态化。
- `llama-quant` 的手动 override 提前返回修复了 COPY 模式，但也改变了非 COPY 下 manual 与 default/imatrix 的优先级，建议再用 Q4_K→Q4H 的一次 requant + PPL 复核。

---

## 8. 显存账（`-c 16384`，Q4_K_XL，`-ncmoe 33`，q8_0 KV，ub 2048）

| 项 | 估算 |
|---|---|
| KV（q8_0，16k，40 层） | ≈ 0.67 GiB |
| compute buffer（真实 CLI 路径，n_outputs=1） | ≈ 0.30 GiB |
| host-weight 槽池（3×host 最大专家张量；`-ncmoe 33` 时为 176 MiB） | ≈ 0.52 GiB |
| GPU 常驻专家（layer 33–39：464–562 MiB/层） | ≈ 3.4–3.6 GiB |
| 非专家权重 + 输出头 + router shadow | ≈ 2.0–2.4 GiB |
| **合计** | **≈ 6.9–7.3 GiB** |

8 GiB 卡在 WDDM 下的有效预算约 6.5 GiB。槽池的 0.52 GiB 恰好约等于一层专家的成本：它不是“浪费”，而是上传管线的必需工作集；把它提前分配只能改变换页顺序，不能增加预算。真正能多放一层的手段是减少总工作集（KV/权重量化、2 槽换 176 MiB 但 PP −4.6%、或 `-ncmoe` 放置）。bench 的 1.9 GiB 预留只影响测量，不影响 CLI。

---

## 9. 验证记录（2026-11-29）

### 9.1 工具链与构建

- VS 18 Community，MSVC 19.52.37029.0 x64；VS 自带 CMake 4.3.1、Ninja。
- Vulkan SDK 1.4.363（scoop：`D:\Scoop\apps\vulkan\current`），glslc 可用。
- 配置：`cmake -S . -B build -G "Visual Studio 18 2026" -A x64 -DGGML_VULKAN=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_CURL=OFF`
- 构建：`llama-cli`、`llama-server`、`llama-bench`（Release）均成功；产物在 `build/bin/Release/`。
- `llama-cli` 默认 `params.verbosity = LOG_LEVEL_ERROR`（`tools/cli/cli.cpp:36`），实测需加 `-v` 才能看到 `llama_context`/`sched_reserve` 日志。
- 既有告警（非本次引入）：`ggml.c:6696/6716/6733` 把 `grad_accs[...]`（指针）隐式转成 `bool inplace`（C4047/C4024）；`tiled-kernel.cpp` 的 GCC pragma 在 MSVC 下 C4068。均为上游代码，构建不失败。

### 9.2 P0-1 实测

| 配置 | `n_outputs_max` | Vulkan1 compute | pp2048 |
|---|---:|---:|---:|
| `llama-cli` ub2048 | 1 | 304.02 MiB | — |
| `llama-bench` ub2048（修复前） | 2048 | 2244.02 MiB | 640.69 t/s |
| `llama-bench` ub2048（修复后） | 1 | 304.02 MiB | 601.23–647.29 t/s |
| `llama-bench` ub512（修复前） | 2048 | 505.00 MiB | 301.81 t/s |
| `llama-bench -embd 1`（修复后，p32） | 32 | 31.56 MiB | 22.70 t/s |

compute buffer 的数字是确定性的；pp t/s 的 601–647 差异是笔记本热漂移/运行间噪声（文档已记录 ±5–10%）。embedding 模式保留完整预留，未触发 realloc。

日志：`build/p0-1/` 下的 `ub2048-v.log`、`bench-pp2048-v.log`、`bench-pp2048-fixed-v.log`（含最终版 `bench-pp2048-final-v.log`）、`bench-pp2048-ub512-v.log`、`bench-embd-v.log`、`build-cli-server.log`。

### 9.3 本次改动

1. 删除仓库垃圾：5×`apply-*.ps1`、`common/speculative.cpp.bak`（`git rm`）。
2. `tools/llama-bench/llama-bench.cpp`：非 embedding 模式下 `cparams.n_outputs_max = 1`（与已有 `n_outputs_max_per_seq = 1` 配套），使 bench 的显存预留与 CLI/server 一致；`-embd 1` 保留完整预留；新增默认关闭的 `LLAMA_BENCH_RESERVE_FULL=1` 对照开关。
3. P0-2：`llama_context::init_weight_copy_pools()` 在 context 初始化时、output/KV/compute 之前分配槽池；**MTP context 只扫描 NextN 层**（否则会为 target 的 trunk host 专家层在 draft 里白占一份池）；fit/measurement（`no_alloc`）context 仍经 lazy 路径临时分配一次池，以保持 estimator 的 `3×max_exps` 记账不重复；fit 记账收紧为 `op_offload && n_ubatch ≥ 32 && n_part > 0`。`LLAMA_MOE_EAGER_SLOTS=0` 可回退 lazy 做 A/B。
4. `scripts/bench/bench_moe.py`：`find_tool` 兼容 VS 多配置的 `build/bin/<Config>/`；PPL 门用 scoop 的 Python 3.15.2 运行。
5. 本文档。

### 9.4 P0-2 实现与长上下文重跑（2026-11-29）

**实现**（`src/llama-context.cpp`、`src/llama-context.h`、`common/fit.cpp`）：

- `init_weight_copy_pools()` 在 context 构造时、output/KV/compute 之前分配槽池；`LLAMA_MOE_EAGER_SLOTS=0` 回退 lazy 做 A/B。
- 只给“本 context 会运行、且非专家权重在设备上的 host 专家层”所在的 backend 建池；**MTP context 只扫描 NextN 层**（否则会为 target 的 trunk host 专家层白占 528 MiB）。
- `weight_copy_slot_stride()` 统一计算 stride；`ensure_weight_copy_pool()` 是 eager/lazy 共用的分配入口；lazy 回调保留兜底。
- fit 记账条件改为 `op_offload && n_ubatch ≥ 32 && n_part > 0`（此前是“设备上有任何层”）。
- bench 增加默认关闭的 `LLAMA_BENCH_RESERVE_FULL=1` 对照开关（恢复到 `n_outputs_max = n_batch`）。

**长上下文扫描**（`-p 10000 -d 6000 -n 0 -b 2048 -ub 2048 -ngl 99 -dev Vulkan1 -t 8 -fa on -ctk/-ctv q8_0 -lm none -r 1`，总上下文 ≈16k，修复后的 bench，eager 槽池）：

| `-ncmoe` | pp10000 @ d6000 (t/s) | 备注 |
|---:|---:|---|
| 28 | 74.08 | 过预算区 |
| 29 | 76.37 | 过预算区 |
| 30 | 127.45 | 健康 |
| 31 | 134.36 | 最好 |
| 32 | 133.26 | 健康 |
| 33 | 133.05 | 健康 |

悬崖在 **29 → 30 之间**（≈1.7×）。槽池 528 MiB（176 MiB × 3），compute 351–355 MiB。

**对照 1：只恢复 reserve 的旧行为**（`LLAMA_BENCH_RESERVE_FULL=1`，运行时仍是 1 行输出，compute 2291–2295 MiB）：

| 配置 | 1 行 reserve | 全 reserve |
|---|---:|---:|
| ncmoe 31 @16k | 134.36 | **132.90** |
| ncmoe 30 @16k | 127.45 | **127.95** |

→ 1.9 GiB 的 reserve 即使在被测位置的**预算边缘**也几乎无影响：它是“分配但不读写”的冷内存，会被换出而不拖慢热工作集。**P0-1 是测量/记账问题，不是运行时性能问题。**

**对照 2：eager vs lazy 槽池**（ncmoe 31 @16k）：

| 槽池分配 | pp (t/s) |
|---|---:|
| eager（默认） | 134.36 |
| lazy（`LLAMA_MOE_EAGER_SLOTS=0`） | 133.86 |

→ 分配顺序同样中性。eager 的价值是确定性与显式记账（以及 MTP draft 不误分配），不是提速。

**对 R7 归因的修正**：旧 bench 的 2× 塌陷来自 `test_prompt` 的**全输出运行时图**——每 pass 的热 logits 输出 buffer（`n_batch × n_vocab × 4` ≈1.24 GiB）与 2048 行 LM head 计算张量（≈1.24 GiB）。这两块是热工作集；reserve 的 1.16 GiB 是冷内存。修复后，同样 16k 的可用放置从旧记录的 ~30–31 降到 **29–30**。

**对照 3：与 R7 同协议重跑**（`-p 10000 -n 0`，无 depth，auto ctx ≈10.4k，修复后的 bench）：

| `-ncmoe` | 修复后 pp (t/s) | R7 旧 bench |
|---:|---:|---:|
| 30 | **228.47** | 125.5（塌陷） |
| 31 | **256.49** | 259.6 |
| 33 | **255.90** | “33 不再更好” |

旧 R7 的 `30 → 31` 2.07× 塌陷消失：31/33 与旧值一致，30 从塌陷恢复。这与 16k 的 29→30 悬崖自洽——旧 bench 在 10.4k 下少约 2.5 GiB 热内存，等价于多一层。

**端到端 CLI 10k**（`-ncmoe 33 -c 16384 -ub 2048 -lm none --spec-type draft-mtp --spec-draft-n-max 3 -f prompt-10k.txt`，`LLAMA_MOE_CPU_ROUTER=1`）：

| 版本 | 槽池 | Prompt (t/s) | Generation (t/s) |
|---|---|---:|---:|
| 未含 MTP gate（误用未重链的 `llama.dll`） | target 528 + **draft 528** | 199.3 | **8.4** |
| MTP gate + eager | target 528 only | 238.5 | 23.3 |
| MTP gate + lazy | target 528 only | 238.5 | 23.3 |
| MTP gate + eager（复测） | target 528 only | 238.0 | 23.6 |

- `-ncmoe 33` 下 MTP block 的专家在 GPU，draft context **不应**建池。首次复测误用了未重链的 `llama.dll`（MTP gate 未编入），多出的 528 MiB 使 TG 从 ~23 掉到 **8.4**。教训：只构建 `llama-bench` 不会可靠地重链 `llama.dll`，改 `src/` 后必须显式构建 `llama-cli`/`llama-server` 目标并核对 DLL 时间戳。
- eager vs lazy：23.3 vs 23.6 t/s（PP 238.5 vs 238.0）→ 分配顺序中性；保留 eager 作为确定性与记账手段。
- `no_alloc` 的 fit/measurement context 会经 lazy 路径**临时**分配一次池（日志 0.01s 的 `ensure_weight_copy_pool`）。这是有意保留的：fit 的 estimator 额外加 `3×max_exps`，若池拷贝改走 galloc，compute 估算会把同一块内存重复计入。该分配在 fit 结束即释放，不影响运行时。
- 同协议 `-n 256` 复测：PP **237.3**、TG **21.9**、acceptance **0.702** / mean len **3.10**。与 R7 的 27.9 的差异主要来自 acceptance/mean-len（文档短 prompt 为 0.85 / 3.53；长 prompt 的 acceptance 本身更低），而不是 eager/分配顺序（A/B 已证明中性）。长 ctx 下**没有塌陷**（相对 R7 前的 4.9 t/s）。
- 三组 `-n 64/256` 结果（PP 237–238，TG 21.9–23.6）与文档 R7（PP 201.4，TG 27.9）在测量口径/热漂移/acceptance 范围内自洽；本次改动未引入 TG 回归。

### 9.5 PPL 质量门（Q4_K_XL，按文件自身基线）

命令：`python3 scripts/bench/bench_moe.py --only ppl --model F:\models\...\Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf`（12 chunks × 512，`-lm none`）。

| 配置 | PPL |
|---|---:|
| ppl-gpu-split | **6.7566** |
| ppl-gpu-split-cache | **6.7566** |
| ppl-cpu | **6.7451** |

- gpu-split 与文档 R6 的 Q4_K_XL 基线 **6.7566 逐位一致**；cache 与 split 逐位一致（cache 不改变数值路径）；CPU vs GPU **−0.17%**（≤1% 门限）。
- 脚本对 `baseline.json`（IQ4_XS 的 6.8903）报 FAIL，是模型文件不同所致；按 docs 的“换模型文件时按文件自身基线判定”规则，本次 **PASS**。
- 附带修复：`bench_moe.py:find_tool` 支持 VS 多配置生成器的 `build/bin/Release/` 路径（此前直接 `missing tool`）。
- **P0-4 构建复跑同一门**：6.7566 / 6.7566 / 6.7451，与修复前逐位一致。

### 9.6 后续验证顺序

1. P0-4 已完成并验证（§4）：强制回退路径 PPL 一致，完整 PPL 门逐位一致。
2. P0-3 经复核为非缺陷（§3），无需修改；保留 `copy_experts.reset()`。
3. `bench_moe.py` 增加 MTP acceptance 下限与生产放置的 PPL 变体。
4. 长 ctx 下用 `LLAMA_EXPERT_TRACE` / `GGML_VK_UPLOAD_TRACE` 复测槽池是否仍会被换页（本次只测了放置悬崖与分配顺序）。
