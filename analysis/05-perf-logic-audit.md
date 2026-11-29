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
| P0-3 | `copy_experts` 的 used 掩码按 ids 指针缓存 | `llama-context.cpp:3417` | 图复用时漏上传专家（错误输出） | 静态确认 |
| P0-4 | `weight_slot` 在槽池接受前赋值 | `ggml-backend.cpp:1843,2185` | 回退路径的 WAR 竞争 | 静态确认 |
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

## 2. P0-2：host-weight 轮转槽池的分配时机与记账

`src/llama-context.cpp:3157` `sched_alloc_weight_copy()`：

- 第一次 host-weight 拷贝（第一个 PP 图）时才 `ggml_backend_buft_alloc_buffer(stride × 3)`。此刻 KV cache、compute buffer 均已分配，**槽池落在显存分配顺序的末尾**——WDDM 预算边缘最先进入分页区。R7 观测的“上传 4.4 → 1.4 GB/s、warmup 29–33 s”与该机制一致。
- 槽池不属于 gallocr，常规显存分解看不到；只有 auto-fit 的 `common/fit.cpp:716-729` 会补 `3 × max_exps_bytes`。而推荐配置是手写 `-ncmoe`，不会跑 fit。
- 每 **context** 一份：MTP 时 target 与 draft 各一个 context。当 MTP head 的专家也在 host（`-cmoe` / `-ncmoe 41`，bench 基线）时，draft 的 catch-up 预填充同样会建第二个池，而 estimator 只记一次。
- 尺寸：Q4_K_XL 单个 `_exps` ≈162 MiB → 486 MiB；IQ4_XS ≈136 MiB → 408 MiB。

建议：

1. 在 context 初始化早期（KV/compute 之前）显式分配并打印；或纳入 scheduler 的分配/记账。
2. 多 context 共享一个池（draft 与 target 同设备时可共用）。
3. 至少在 `common_context_params_to_llama` / CLI 层给出 “slots + KV + compute + reserve” 的总账。

---

## 3. P0-3：used 掩码按 ids 张量指针缓存的失效

`src/llama-context.cpp:3417`：

```cpp
if (ids != st.ids || (int64_t) st.used.size() != n_expert) { ... 重新计算 ... }
```

`st.ids` 是**指针**。图复用时（`llama-context.cpp:1841`），同一 ids 张量对象会在多个 ubatch 之间重复使用，但内容已变。

- 40 层 target 图：本层 ids ≠ 上一层 ids，天然绕过。
- **MTP draft context 的图只有一个 MoE 层**（`src/models/qwen35moe.cpp:640` 的 `graph_mtp` 只建 MTP block）。当 MTP head 专家在 host（`-cmoe`/`-ncmoe 41`）、且预填充 catch-up 的 ubatch 在 `32..127` token 时：
  - `ids->ne[0] × ids->ne[1] < 4 × n_expert`（1024），走“读回 ids + 部分 used 掩码”；
  - 下一个同尺寸 ubatch 复用同一 ids 指针 → 沿用上一条的掩码 → **漏上传专家** → 输出错误。
- `≥128` token 时走 all-used 路径，掩码恒真，只会多传不会漏传，所以 `-ub 2048` 一直未暴露。

建议：缓存键加入“图执行序号/ubatch 序号”，或在每次图计算入口清空；也可在非 all-used 路径不做跨调用缓存（同图内的重复调用收益很小）。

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

这是明确的 WAR 竞争/潜在数据损坏路径。当前专家权重是 base tensor 且首个 PP 图即建池，主路径未触发；任何 host 权重的 view 形式会触发。

建议：在 split 上记录 `pooled` 布尔值，仅当返回池张量时才使用 slot 事件；否则退回“最近一次 compute”事件。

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
| host-weight 槽池（3×162 MiB） | ≈ 0.49 GiB |
| GPU 常驻专家（7 层 × 486 MiB） | ≈ 3.32 GiB |
| 非专家权重 + 输出头 + router shadow | ≈ 2.0–2.4 GiB |
| **合计** | **≈ 6.8–7.2 GiB** |

8 GiB 卡在 WDDM 下的有效预算约 6.5 GiB。**主要可回收项是 P0-2 的 0.49 GiB 槽池（分配时机）**；bench 的 1.9 GiB 预留只影响测量，不影响 CLI。要让 `-c 16384` 下的 `-ncmoe` 再降 1–2 层，优先处理槽池的提前分配/记账，其次才是 KV/权重量化。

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
2. `tools/llama-bench/llama-bench.cpp`：非 embedding 模式下 `cparams.n_outputs_max = 1`（与已有 `n_outputs_max_per_seq = 1` 配套），使 bench 的显存预留与 CLI/server 一致；`-embd 1` 保留完整预留。
3. 本文档。

### 9.4 后续验证顺序

1. 用修复后的 `llama-bench` 重跑 `-c 16384 -p 10000` 的 `-ncmoe` 扫描，与 CLI 对比悬崖位置；确认 R7 的归因中 KV 与 reserve 各占多少。
2. P0-2：把槽池改为 context 初始化时分配并纳入记账，复测长 ctx 上传 GB/s 与 `-ncmoe` 悬崖。
3. P0-3/P0-4 修复后：`LLAMA_GRAPH_REUSE_DISABLE=0/1` 同 prompt 输出逐位对比；MTP + `-cmoe` + 小 ubatch 预填充复现。
4. `bench_moe.py` 增加 MTP acceptance 下限与生产放置的 PPL 变体。
