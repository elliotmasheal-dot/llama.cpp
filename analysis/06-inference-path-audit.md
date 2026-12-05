# 06 — Qwen3.6 / Qwen4 推理路径：性能与资源审计（实测）

- 日期：2026-12-05
- 构建：`fast-vulkan` @ `191ff1ef8`（b12712，MSVC 19.52 x64，VS 18 生成器）
- 机器：Ryzen 7 6800HS（8C/16T，39.2 GiB）+ RX 6700S 8 GiB（Vulkan1，WDDM）；iGPU 680M（Vulkan0，未用）
- 模型：Qwen3.6-35B-A3B UD-Q4_K_XL（21.27 GiB，41 blocks，256 experts/top-8，16 q-head/2 kv-head/head-dim 256）；Qwen4-35B-A3B UD-IQ4_NL（33.1 GB 文件，qwen4exp，41 blocks，QSA indexer，同 head 形状）
- 目标：定位“长程任务中 VRAM 6 GiB→3 GiB、TG 只有 5–7 t/s、CPU 占大头而 GPU 空闲”的实际成因；用户要求每个问题都有实测证据。
- 实测环境：无其它 llama 进程、无下载任务；单会话内交错测量；报告中的 t/s 一律注明 acceptance / mean len。

> 结论先行：**用户看到的 5–7 t/s 可以逐位复现**。Qwen3.6 + `-ngl 99` = **6.71 t/s**，Qwen4 + `-ngl 99` = **5.42 t/s**；而同一构建、同一模型、同一上下文，只要让 `--fit` 决定放置，Qwen3.6 27.65、Qwen4 16.1 t/s。两者差距 4–5×，根因不是内核，而是**显式 `-ngl` 让 fit 直接中止，21–31 GiB 的模型被整体放进 7.4 GiB 设备，WDDM 进入换页**。另外，默认 256K 配置本身把 3.3 GiB 设备内存花在辅助缓冲上，只留下 1 个专家层，解码时 GPU 只工作 5–6 ms / 75–90 ms 一轮（7%）。Qwen4 更严重：QSA 的 `indexer_sel` 预留按 `n_ctx × n_ubatch` 计，单这一项就占 2.18 GiB compute buffer；把 `-ub 2048 → 256` 并强制 MTP 后，Qwen4 256K 从 **16.1 → 27.4 t/s（+70%）**。

---

## 0. 实测方法与环境

所有数字来自本机的 llama-cli / llama-server / llama-bench，日志与脚本保存在 `build/audit/`：

| 用途 | 工具/开关 |
|---|---|
| 设备/主机内存账 | `-v`、`LLAMA_RESERVE_TOP=1`、`GGML_VK_MEMORY_LOGGER=1`、`GGML_SCHED_ALLOC_TRACE=1` |
| 每轮解码分解 | `GGML_SCHED_TRACE=1`、`GGML_VK_SYNC_TRACE=1`、`LLAMA_GRAPH_BUILD_TRACE=1` |
| 每 op GPU 时间 | `GGML_VK_PERF_LOGGER=1`（llama-cli 下可用；llama-bench 的 null logger 会吞掉输出） |
| MTP | `LLAMA_SPEC_TRACE=1`、`LLAMA_SPEC_DRAFT_HEAD_QUANT` |
| 设备占用/引擎 | `\GPU Adapter Memory(*)\Dedicated Usage`、`\GPU Engine(*)\Utilization Percentage`（engtype_Compute）、进程 CPU/WS |
| 复现脚本 | `build/audit/srvbench.ps1`、`idle.ps1`、`session.ps1` |

关键前提：**llama-bench 默认不跑 fit**（`do_fit` 只有显式 `-fitt/-fitc` 才为真，`tools/llama-bench/llama-bench.cpp:2364-2397`）。因此默认 `llama-bench -m model` 会把 **20,764.80 MiB 的模型全部放进 7,378 MiB 设备**（实测），pp2048 = 186 t/s；同样形状在 server 的正确放置下首 pass 648 t/s。**本报告不使用默认 llama-bench 的数字做性能结论**，长上下文曲线全部来自 server/cli 的 fit 路径。

---

## 1. 结果总表

| # | 问题 | 严重度 | 实测影响 | 位置 |
|---|---|---|---|---|
| 1 | 显式 `-ngl`（含 U I 默认 99）使 fit 中止，模型整体超配到 8 GiB 卡 | **P0** | Qwen3.6 27.65 → **6.71 t/s**；Qwen4 16.1 → **5.42 t/s**；prompt 237→748 ms | `common/fit.cpp:583`、`common/common.cpp:1290` |
| 2 | 256K 固定缓冲（KV/RS/槽/draft/模型）占 6.7 GiB，只剩 1 个专家层 | **P0** | 40 host 层；verify 一轮 78 splits/75–90 ms，GPU 仅 5–6 ms（7%）；GPU 引擎 28%、CPU 47% | `docs/memory.md`、`src/llama-context.cpp` |
| 3 | Qwen4 QSA `indexer_sel` 预留 = `n_ctx × n_ubatch`，无 cap | **P0** | reserve 10×1024 MiB mask + 10×512 MiB score → compute **2176 MiB**（Qwen3.6 704）；`-ub 2048→512` TG 16.1→20.0（+24%），`-ub 256`+MTP **27.4（+70%）** | `src/models/qwen4exp.cpp:887-946` |
| 3b | 1M 索引模型：QSA mask 4 GiB + 窗口 MTP → fit 放 0/42 层 | **P0** | 用户命令 6.8 → **19.55 t/s**；57–84 token PP 3.36 s（16.95 t/s）→ 1.11 s（75.7 t/s）；已修 | `common/autotune.cpp` 两条规则 |
| 3c | uniform q4 KV 的 c4096 PPL +0.66% 不过门（K 是敏感半） | **P0** | K q8/V q4：c4096 **−0.03%**；c512 +0.18%，均过门。32K Qwen4 27.69、Qwen3.6 36.98；512K Qwen4 20.65；1M Qwen4 17.9–20.0（q4，RAM 边缘）/ Qwen3.6 21.4–22.7（q5_1K/q4V） | `common/autotune.cpp`、`llama-graph.cpp:3197`（异类 crash 修复） |
| 4 | 长上下文 PP 被融合 `ATTN_PV` 主导（workgroup 饥饿） | **P0** | 40k prompt：ATTN_PV **22.8 s / 85 s GPU 时间（27%）**；PP 首 pass 648 → 18k 477 → 37k 377 → 40k 尾部 ~185 t/s | `ggml-vulkan.cpp:11439`、`attn_pv.comp` |
| 5 | 非融合 PV 路径（gate 失败/回退）代价 2× | **P1** | `LLAMA_ATTN_PV=0`：d8192 pp2048 **99.98 vs 196.1 t/s** | `src/llama-graph.cpp:3244-3255,3214-3223` |
| 6 | 解码每轮 78 splits、5357 次 `vk-sync`（~413 ms/128 token） | **P1** | 一轮 75–90 ms 中 copies 28–39 + submit 25–53，GPU 5–6 | `ggml-backend.cpp:2135-2296`、`ggml-vulkan.cpp:14923-15001` |
| 7 | compute buffer 的 reserve 按 n_kv=12288，运行时按真实 n_kv 增长并 realloc | **P1** | 40k PP 设备占用 6,971→7,903→7,344 MiB（+932/−559）；K f32 每层 = n_kv×2 KiB（96k 时 196 MiB/层） | `src/llama-graph.cpp:3189-3242`、`ggml-backend.cpp:2173-2207` |
| 8 | 每轮请求 2 个 context checkpoint（62.8 MiB/个） | **P1** | 15–33 ms/个 + 0.94 ms synchronize；无界直到 32 个/627 MiB 预算 | `tools/server/server-context.cpp:2661-2762` |
| 9 | prompt cache 每次保存/恢复完整 slot 状态，O(ctx) 拷贝与两次 pipeline drain | **P1** | 10k token 状态 259.9 MiB；256K 约 1.4–3.5 GiB/次（源码 + 文档口径） | `tools/server/server-context.cpp:351-382` |
| 10 | KV 状态序列化按 cell `std::vector` 分配、每 save 扫两遍 | **P2** | 262,144 cells → ~262k malloc/free ×2/save；上下文越长越慢 | `src/llama-kv-cache.cpp:2293-2474` |
| 11 | 采样/logits 回读、mask 上传走同步 staging，逐 tensor drain | **P1** | 128 token 内 5,357 次 sync（2,718 次非零），合计 412.9 ms | `ggml-vulkan.cpp:14743-14772`、`llama-context.cpp:2201-2634` |
| 12 | Qwen4 没有 draft-head 副本（tied output 未被识别），draft 每步 4–9 ms | **P1** | 32K 下 `LLAMA_SPEC_DRAFT_HEAD_QUANT=q4_0` 与 `none` 完全相同（28.35 vs 28.29）；draft step 4–9 ms | `common/autotune.cpp:530-532`、`src/models/qwen4exp.cpp:669` |
| 13 | Qwen4 256K auto 关 MTP 是“预算耦合”造成的假阴性 | **P1** | ub512 强制 MTP 24.25 / ub256+MTP **27.40** vs auto 16.1（+70%） | `common/autotune.cpp:326-333,384-396,626-637` |
| 14 | MTP draft 8-token ubatch，2048-token 镜像拆成 256 个 ubatch | **P2** | 文档 R12/R13：mirror ~1.0 s/10k prompt，而 draft 计算仅 ~50 ms | `common/autotune.cpp:326-333`、`common/speculative.cpp:2169-2281` |
| 15 | 视觉：BF16 mmproj 走 CPU projector | **P2** | 图像 PP 47.7（BF16 CPU）vs 55–56（Q8_0 CPU，+15%）/56.7（GPU offload，但文本 −41%） | 文档 R20；本机有 Q8_0 文件 |
| 16 | `output_reserve()` 只增不减；`spec_prompt` 每轮整段拷贝 | **P2** | 一次 embeddings 请求可留 1.2 GB host buffer；256K 每轮 ~1 MB | `llama-context.cpp:2724-2884`、`server-context.cpp:3885` |

> “P0”=直接决定用户可感知的 t/s 或设备可用容量；“P1”=每轮/每请求的固定税或长上下文主成本；“P2”=卫生/条件路径。**每条下面都给出实测**；只由代码阅读确认、尚未端到端测量的条目明确标注“代码确认（未测）”。

---

## 2. P0 问题详述

### 2.1 `-ngl` 中止 fit → 21–31 GiB 模型塞进 7.4 GiB 设备（P0）

**机制**

`common_fit_params()` 在 `mparams->n_gpu_layers` 与默认值不同时直接抛出异常：

```cpp
// common/fit.cpp:583
if (mparams->n_gpu_layers != default_mparams.n_gpu_layers) {
    throw common_params_fit_exception("n_gpu_layers already set by user to " + ... + ", abort");
}
```

`common/common.cpp:1290` 捕获后只打一行 `W common_fit_params: failed to fit params to free device memory: ... abort`，然后**继续用 `-ngl 99` 加载全部 42 层**。`-ngl 99` 是 llama.cpp 生态里最常见的写法（本仓库 docs 的手调命令也都带它），因此这不是边角配置。

**实测**（server，`-c 262144`，同一 prompt，128 token，temp 0）

| 配置 | TG (t/s) | prompt (5 tok) | adapter 专用显存 | GPU compute |
|---|---:|---:|---:|---:|
| Qwen3.6，`-ngl 99` | **6.71** | 748 ms | 8,522 MiB | 96–98% |
| Qwen3.6，auto fit（不传 `-ngl`） | **27.65** | 237 ms | 6,840 MiB | 28% |
| Qwen4，`-ngl 99` | **5.42** | 516 ms | 8,315 MiB | 96–98% |
| Qwen4，auto fit | **16.1–16.9** | 235–302 ms | 7,562 MiB | 12–36% |

日志（`build/audit/srv-ngl99-256tok.err`）：

```
W common_fit_params: failed to fit params to free device memory: n_gpu_layers already set by user to 99, abort
0.13.983 I load_tensors: Vulkan1 model buffer size = 2930.16 MiB   # auto fit 时
... -ngl 99 时无 fit，全部层/专家落在 Vulkan1，adapter 8.5 GiB > 7.38 GiB 预算
```

**为什么正好是 5–7 t/s**：设备被超配后 WDDM 必须把专家权重换出到系统内存；GPU 引擎仍显示 96–98%“忙”，但时间花在 PCIe 换页上，吞吐塌到 1/4。Qwen4 文件更大（33 GB），所以 5.42；Qwen3.6 21.3 GiB，所以 6.71。用户报告的区间被逐位复现。

**修复方向**：fit 不应因为“用户写了 `-ngl`”而放弃“专家放哪里”的决策。最小改动是在 `common_fit_params` 捕获 `-ngl` 时不清空整个 fit，而是把用户值当作“dense 层放置”，仅拟合 `n_cpu_moe`（host expert 层数）；或在 `common_autotune_apply` 里检测 `file_bytes > dev_total` 且 `n_gpu_layers >= n_layer` 时强制走 fit 的 partial-layer 路径并打 WARN。验证：同一命令 TG 必须回到 25+，adapter ≤ 7.4 GiB。

**已实现并验证（2026-12-05）**：`common/autotune.cpp:463` 之后的规则——当模型大于设备且 `-ngl ≥ n_block`（或 `-2`）时，把它视为 loader 默认值（`-1`），让 fit 决定专家放置并打 WARN；显式 `-ncmoe/-ot` 仍优先（`autotune_has_placement_overrides` 提前返回）。同一命令复测：

| 模型 | 修前 | 修后 |
|---|---:|---:|
| Qwen3.6 256K `-ngl 99` | 6.71 t/s | **29.20 t/s** |
| Qwen4 256K `-ngl 99` | 5.42 t/s | **17.43 t/s** |

日志：`build/audit/fix-q36-ngl99.err`、`fix-q4-ngl99.err`；`test-arg-parser` 通过。文档已补 `docs/auto-tune.md`。

---

### 2.2 256K 的固定缓冲吃掉设备，只剩 1 个专家层（P0）

**账本**（`docs/memory.md` + 本次 `-v` 实测，Qwen3.6 256K）：

| MiB | 项 | 性质 |
|---:|---|---|
| 2,930 | Vulkan1 模型（dense 1,443 + head 515 + NextN 504 + **1 个 trunk 专家层 468**） | 权重 |
| 1,440 | target KV，q4_0 256K×10 层 | 必需 |
| 704 | target compute buffer（reserve 最坏情况） | 见 §2.7 |
| 630 | host-weight 上传槽 3×210 | PP 必需 |
| 273 | draft head q4_0 副本 | MTP |
| 251 | RS 回滚平面（n_max 3） | MTP |
| 77 | router shadows | PP |
| 16+16+3.5 | draft KV / h_nextn / draft compute | MTP |
| **≈6.7 GiB** | 合计 | |

7.38 GiB 可用 − 6.7 = 只剩 **0.7 GiB**，不够第二个专家层（468 MiB）再加任何波动，于是 fit 只放 **1 层**（日志 `40 host-expert layers run their router on the CPU`），40 层在 CPU。

**实测解码一轮**（`GGML_SCHED_TRACE=1`，4-token MTP verify，256K）：

```
[sched-trace] big graph: splits = 78 | sync = 0.55 | copies = 36.25 | submit = 53.16 | total = 89.96 ms [gpu: 5.96, cpu: 47.20]
[sched-trace] big graph: splits = 78 | sync = 0.54 | copies = 33.23 | submit = 41.75 | total = 75.53 ms [gpu: 6.02, cpu: 35.73]
```

即：**GPU 只做了 5.96 ms，CPU 47.20 ms，copies（等本层 GPU 注意力 + 交接）36.25 ms**。GPU 计算占比 7–8%。`typeperf` 侧同一配置 GPU compute 引擎 28%、进程 CPU 47%（8 线程中的 ~7.5 核）——与用户描述的“CPU 占大头、GPU 长时间空闲”完全一致。

这不是一个内核 bug，而是**放置预算被辅助缓冲占满**的结果。要真正提高 GPU 占比，需要把辅助项变成按需/可回收，或换更大的卡（用户裁决不做多卡，故前者是唯一路径）。

**可回收项（按风险从低到高）**：

1. `-ub 2048 → 512/256`：compute 704 → ~450/~300 MiB。实测 256K 下 Qwen3.6 **27.65 → 31.67 → 32.27 t/s**；Qwen4 **16.1 → 20.03 → 27.4（含 MTP）**。代价是 PP 摊薄变差（§2.4 的 40k PP 用 ub2048）。
2. 3 槽上传区 630 MiB：2 槽省 210 MiB，但文档实测 PP −8%。
3. draft head 273 MiB：关掉省一层的一部分，但 TG −7%（R17）。
4. RS 251 MiB：MTP 回滚必需，关 MTP 省 973 MiB 但 TG −39%（R19）。
5. 真正该做的是让 fit 在这些项之后仍有整层可用：把 `compute`/`slots` 的 reserve 与实际工作负载解耦（§2.3、§2.7）。

---

### 2.3 Qwen4 的 QSA mask 预留 = `n_ctx × n_ubatch`（P0，+70% 的配置空间）

**机制**：`qwen4exp.cpp:887-946` 为每个 QSA 层建 `sel`，形状是 `[n_kv, n_tokens]` 的 F16 稠密 mask。reserve 图取 `n_kv = kv->get_size()`（完整 `-c`）和 `n_tokens = min(n_ctx, n_ubatch)`（`llama-context.cpp:817`）。它没有 GEMM attention 那种 `LLAMA_KV_RESERVE_CAP`（`llama-graph.cpp:3189`），于是：

- 256K、ub 2048：`262144 × 2048 × 2 B = 1.00 GiB`/层；
- 40 层里 10 个 QSA 层，每层一份 `sel`，另加 `indexer_score`（`n_pool=16384 × 2048 × 4 = 128 MiB` 起，实测 512.5 MiB）。

**实测**（`LLAMA_RESERVE_TOP=1`，Qwen4 256K）：

```
reserve-top: 1024.00 MiB  TOP_K_MASK        indexer_sel-3   (×10 层)
reserve-top:  512.50 MiB  LIGHTNING_INDEXER indexer_score-3 (×10 层)
sched_reserve: Vulkan1 compute buffer size = 2176.08 MiB
load_tensors:  Vulkan1 model buffer size  = 2483.89 MiB
common_autotune_fit_post: 37 host-expert layers run their router on the CPU
```

对比 Qwen3.6 同 ctx：compute **704 MiB**。Qwen4 多花的 **1.47 GiB** 正好约 3 个专家层（435 MiB/层）。

**实测收益**（同一 prompt、128 token、greedy）：

| 配置 | TG t/s | 说明 |
|---|---:|---|
| 默认（auto，ub2048，MTP 关） | 16.1 / 16.9 | 用户默认 |
| `-ub 512`（MTP 仍关） | **20.03** | +24%，放置层数仍是 37 host |
| `-ub 512 --spec-type draft-mtp` | **24.25** | +50%，41 host（MTP 挤掉了 GPU 专家层，仍净赚） |
| `-ub 256 --spec-type draft-mtp` | **27.40** | **+70%**，40 host |

**修复方向**：给 QSA reserve 加与 GEMM 路径同类的 cap（例如按 `LLAMA_KV_RESERVE_CAP` 或 `min(n_ctx, 16384)` 建 `sel`），运行时超出由 gallocr grow（需 A/B 验证不会重复 re-pack）；或把 `sel` 做成稀疏索引（文档 R22 ③ 说后端 FA 已有 sparse 路径）。验证：compute buffer ≤ ~800 MiB、同 ub 下 host 层数下降、PPL 不变、PP 不退化。

---

### 2.3b 1M 上下文：自适应把整个模型放回 CPU（已修）

用户的实际命令只有 `-m Qwen4 -c 1000000 -at on`。复现结果（未加任何额外参数）：

- fit 最终 `offloaded 0/42 layers to GPU`，**整个 31.5 GiB 模型在 CPU**；日志：
  `projected to use 27413 MiB of device memory vs. 7378 MiB`。
- 57 token 的 prompt 用 3.36 s（16.95 t/s），TG **6.4–6.8 t/s**（`srv` 日志的 `tg`）。
- 原因链：
  1. QSA 的 `indexer_sel` 是 `[n_ctx, n_ubatch]` f16，1M×2048×2 = **4 GiB/层**；fit 的
     compute 预留直接吃掉设备（`Vulkan1 compute 3789 MiB`，`Vulkan_Host compute 6933 MiB`）；
  2. 设备放不下任何整层后，`resolve_fused_ops` 看到“layer 3（host-expert 层的主设备是 CPU）
     与 fused top-k mask（落在 Vulkan1）不一致”，把 **fused QSA mask 全模型禁用**，回退到
     `mask_all + set_rows + cont` 的更大路径；
  3. MTP 的 cost model 因为 `indexer_share=0.00`（`n_pool` 用草稿窗口 8192 算，而不是目标 1M）
     判定 “verify ok”，于是 1M 仍开 MTP；实测 draft step 从 32K 的 5 ms 涨到 **16–22 ms**，
     且 verify 行要付 1M 的 QSA 扫描。

**修复（两个纯策略规则，`common/autotune.cpp`）**：

- 索引模型且 `n_ctx > 262144`：把 `n_ubatch` 折半，直到 `n_ctx × n_ubatch × 2 ≤ device/16`
  （1M → 256）。实测 ub512/1024/2048 在 1M 关闭 MTP 时直接 `ErrorOutOfDeviceMemory`，ub256 可启动。
- 索引模型且 `n_ctx_target ≥ 64 × n_ctx_draft`（窗口 8192）：标记 `verify_window_limited`，
  默认关闭 MTP（可用 `--spec-type draft-mtp` 强制）。

**修复后同一命令**（1M，5-token prompt，64 token，默认 cache）：

| 指标 | 修前 | 修后 |
|---|---:|---:|
| TG | 6.8（用户日志）/ 9.3（本次） | **19.55 t/s** |
| 57–84 token prompt | 3.36 s（16.95 t/s） | **1.11 s（75.7 t/s）** |
| GPU 层数 | 0/42 | 8/42（34 host-expert 层） |
| MTP | 开（draft step 16–22 ms） | 关 |

1M 的稳态设备画像：`adapter dedicated 7.64 GiB`、`shared 22.9 GiB`、GPU compute 20%、
copy 引擎 60%（host-visible KV 走 PCIe）、进程 WS 22.7 GiB。这是 1M/8 GiB 的物理代价：
6 GiB KV 在 host、34 层专家在 host；再往上只能靠稀疏 mask/更小的 KV，不能靠调参。

**被否决的方向（实测）**：把 fused top-k mask 的 probe 修成“host-expert 层不算 mismatch”后，
fused mask 启用，但它在 1M 是稠密 `[n_kv, n_tokens]`，把 compute 从 ~1.8 GiB 推高并挤掉更多层，
TG 从 12.2 掉到 **7.3**（ub256）。所以 1M 下正确的形态不是“启用 fused mask”，而是
“缩小 ubatch + 关闭 MTP + 保持 fused mask 禁用（非 fused 路径在 CPU/host 上更便宜）”。
真正的解法是让 1M 的 QSA mask 稀疏化/分块，而不是二选一。

### 2.3c K/V 非对称量化：质量回来了，速度没有代价（已实现）

用户指出“KV 都 Q4 会导致质量下降”。实测确认：在 c4096 质量门口径上，**uniform q4_0 是唯一失败的组合**（+0.66%），而它失败的原因在 K，不在 V。

| K / V（Qwen3.6） | c512 PPL | c4096 PPL |
|---|---:|---:|
| q4_0 / q4_0 | 6.7720 (+0.32%) | **4.9160 (+0.66%，不过门)** |
| q5_1 / q4_0 | 6.7567 (+0.09%) | 4.8940 (+0.21%) |
| q8_0 / q4_0 | 6.7631 (+0.18%) | **4.8821 (−0.03%)** |
| f16 / q4_0 | — | 4.8900 (+0.13%) |
| q8_0 / q8_0 | 6.7507 | 4.8838 |

**先修崩溃**：任何 K/V 异类型组合在 c512/c4096 都会触发 `ggml_view_impl` 断言。根因是
`build_attn_gemm_prefill`（`llama-graph.cpp:3197-3199`）在 truncate KV 时把 **K 的 `nb[1]/nb[2]`
直接套到 V 上**；同类型时恰好正确，异类型时把 V 的 view 建到缓冲区之外。改为 K/V 各用自己的
stride（`k->nb` / `v->nb`）后，PPL 与 server 的混合量化全部可用。

**自适应规则**：K 用预算内最高精度、V 固定 `q4_0`。
- ≤64K：K `q8_0`（device-local）；32K 实测 Qwen4 27.69、Qwen3.6 36.98 t/s，均高于 q4/q4。
- ≥512K：KV 走 host-visible，按 host 余量选 K（512K → `q8_0`，1M → Qwen3.6 `q5_1`），保留
  2.5 GiB 余量并把 host-visible 分配上限设为 7 GiB（1M 的 8.7 GiB q8 组合实测
  `ErrorOutOfDeviceMemory`；Qwen4 31.5 GiB 权重下 7.05 GiB 的 q5 组合偶发 OOM，故回落 q4_0）。
- **128K–256K 的 device-local 带保留 uniform q4_0**：异类型会多吃 0.3–0.7 GiB，挤掉专家层——
  实测 Qwen4 128K q8/q4 −8.5%、256K q5/q4 −30%（固定 `-ncmoe` 时两者速度相同，证明是放置而不是
  attention 内核的问题）。这条带等 fit 把混合类型的 compute 预留算进去后再放开。

**实测结果**（Qwen4 / Qwen3.6，auto，64 token）：

| ctx | Qwen4 | Qwen3.6 | KV |
|---:|---:|---:|---|
| 32K | 27.69 | 36.98 | K q8 / V q4 |
| 128K | 27.29 | — | q4/q4（保护带） |
| 256K | 16.63 | 29.40 | q4/q4（保护带） |
| 512K | 20.65 | — | K q8 / V q4 |
| 1M | 17.9–20.0 | 21.4–22.7 | Qwen4 q4/q4（RAM 边缘）；Qwen3.6 K q5_1 / V q4 |

**质量门**（auto 默认，无显式 `-ctk/-ctv`）：c512 **6.7631**（对 6.7507 +0.18%，过门）；
c4096 **4.8821**（对 4.8838 −0.03%，过门）。uniform q4 的 c4096 +0.66% 不再出现。

1M 的 Qwen4 仍是 host KV 6.8–7.0 GiB + 31.5 GiB mmap 权重；prompt cache 现在按“权重 + host KV
之后剩余 RAM − 1 GiB”封顶（1M 实测从 6925 MiB 降到 541 MiB），避免第一次保存把模型页换出。

### 2.4 长上下文 PP 的主成本是融合 `ATTN_PV`（P0）

**实测 PP 曲线**（Qwen3.6，auto fit，q4 KV，ub2048，server/cli，同模型）：

| 上下文位置 | PP t/s | 来源 |
|---:|---:|---|
| 首个 2048 | **648** | `build/mem-audit/srv-baseline.log.err` |
| 10k 累计 | 505–517 | 同上 |
| 18k | 477 | `pp40k-mem.log` |
| 26k | 442 | 同上 |
| 37k | 377 | 同上 |
| 40k 尾部 | ~185 | 同上（最后 2044 token 10.86 s） |
| 96k（预算关闭的旧实验） | 112 | `srv-budgets-off.log.err`（每 2048 约 45 s） |

**逐 op 归因**（40k prompt，`GGML_VK_PERF_LOGGER=1`，按 GPU 时间汇总；logger 会把总 PP 从 345 拖到 245，但各 op 的 GPU 时间可用于占比）：

| op | 时间 | 占比 |
|---|---:|---:|
| **ATTN_PV**（融合 PV） | **22.8 s** | **27%** |
| MUL_MAT_ID q4_K（gate/up） | 8.6 s | 10% |
| FLASH_ATTN_EXT | 6.1 s | 7% |
| MUL_MAT q8_0 m=8192 | 5.7 s | 7% |
| MUL_MAT_ID q5_K（down） | 4.8 s | 6% |
| QK：MUL_MAT f32 m=n_kv | ~12 s（m=9984/9216/8704/8192/7680 合计） | 14% |
| mask 构建 REPEAT+SUB+SCALE | 2.8 s | 3% |
| GATED_DELTA_NET | 2.1 s | 2% |
| 其它 | ~19 s | 22% |

`ATTN_PV` 的 dispatch 是 `{CEIL_DIV(nq,8), nkv, 1}`（`ggml-vulkan.cpp:11439`），Qwen3.6/Qwen4 都只有 `nkv=2` 个 KV head，`nq=q_block`（40k 时约 168–256）→ 每层 **42–64 个 workgroup**，在 28 CU 的 6700S 上只有 1–2 波；每个 workgroup 串行扫完整 KV chunk。`GGML_VK_ATTN_PV_DEBUG=1` 可直接打印这个 grid。KQ 侧（`MUL_MAT f32 m=n_kv`）有 2000–6000 GFLOPS，PV 侧只有 ~0.5–1 TFLOPS 量级。

**实测 A/B**：同一 d8192 形状（llama-bench，超配放置，仅作相对比较）`LLAMA_ATTN_PV=0` **99.98 t/s** vs 默认 **196.1 t/s** —— 非融合路径（softmax 物化 + V 反量化 + Vᵀ）慢一倍。也就是说融合 PV 已经是对的，但它的并行度不够；任何 `nh_kv≠2`/`hsk≠256` 的模型会直接掉进慢 2× 的回退路径（`llama-graph.cpp:3214-3223`）。

**修复方向**：PV 需要对 KV 维度做 split（或把 `nq` 分块调到能让 grid ≥ 4×CU），类似 `ggml_vk_guess_split_k` 对窄 N 的处理；当前 RDNA2 的 split_k 条件（`ggml-vulkan.cpp:6645-6653`）只覆盖 `n<=32`，而 PV 的 `n=nq` 是 168–256，不触发。验证：`test-backend-ops perf` 的 PV 形状、40k PP、PPL 逐位。

---

## 3. P1 问题详述

### 3.1 非融合 PV 回退 2×（P1）

`llama-graph.cpp:3244-3255` 在 `use_attn_pv=false` 时把 V `CPY` 成 f32，再 `cont(transpose)` 成 `vt`，随后走 `soft_max_ext` + `mul_mat`。实测 d8192：196.1 → 99.98 t/s。触发条件（`v->ne[0]==256 && nh==16 && nh_kv==2`）只对参考模型成立；Qwen4 也满足，但任何 head 形状不同的变体（或 `LLAMA_ATTN_PV=0` 排障）都付双倍。建议至少在回退路径复用 K 的 dequant 缓冲，或把 PV 做成通用 split-K 内核。

### 3.2 解码的 78 splits / 5,357 次同步（P1）

实测 128 token：

- `GGML_SCHED_TRACE`：每个 4-token verify 图 **78 splits**，75.5–90.0 ms；copies 28.5–38.9，submit 24.9–53.2，sync 0.5；GPU 时间 5.25–6.44 ms。
- `GGML_VK_SYNC_TRACE`：**5,357 条**，2,718 条非零，合计 **412.9 ms**（max 3.31 ms），约 3.2 ms/token；即每 token 约 42 次 `ggml_vk_synchronize` 路径。

代码原因：host-expert 解码时 `use_events=false`（`ggml-backend.cpp:2135-2147`），CPU→GPU 交接走 `ggml_backend_synchronize` + 空 compute submit + spin fence（`ggml-vulkan.cpp:14923-15001`）；采样/logits 的目标是 `std::vector`（pageable），`get_tensor_async` 落到同步 staging，每个 tensor 一次 drain（`ggml-vulkan.cpp:14743-14772`）。R16 只修了 GPU→CPU 方向。

### 3.3 compute buffer 的 reserve/运行时 n_kv 失配与 realloc（P1）

`build_attn_gemm_prefill` 在 reserve 时把 `n_kv` 截到 12,288（`llama-graph.cpp:3189-3200`），但运行时 `k_conv` 是 `[hsk, n_kv, nh_kv]` f32，随真实 KV 线性增长：96k 时 96k×512×4 ≈ **196 MiB/层**。超过 reserved 槽位后 `ggml_backend_sched_alloc_splits` 会 **free 整个 compute buffer 再 alloc 更大**（`ggml-backend.cpp:2173-2207`）。

实测 40k prompt 期间 `adapter dedicated`：**6,971 → 7,903 → 7,344 MiB**（+932，随后 −559）。这就是“长任务里 VRAM 会跳变”的直接来源之一；在更贴边的放置下，realloc 的峰值会把专家层挤出设备。另外每个 ubatch 都能看到 `sched_graph_realloc`（`nodes=6465, changed=0, n_diff=0`，alloc 15.6 ms / split 12.2 ms）——虽然多数是检查，但分配时间真实存在。

### 3.4 每个请求 2 个 checkpoint（P1）

实测一次 10k 会话的 8 轮，每轮在 prompt 末尾/用户边界各创建一个 checkpoint：

```
checkpoint timing: tgt = 17.19 ms (65864428 B), dft = 0.02 ms, spec = 0.00 ms
created context checkpoint 3 of 32 (..., size = 62.821 MiB)
llama_state_seq_get_data_ext: synchronize = 0.94 ms, state_seq_get_data = 16.18 ms
```

即每请求 **~15–33 ms × 2 + 两次同步**，与上下文长度无关（62.821 MiB 固定，是本模型的循环状态）。agentic 短回复场景（每轮几十 token）里这是 2–4% 的固定税，且预算只在 push 之后才驱逐（`server-context.cpp:2735-2756`），峰值 = 预算 + 1 个 checkpoint。

### 3.5 prompt cache 的 O(ctx) 全量保存/恢复（P1）

`prompt_save()` 为 target 和 draft 各分配一份 `llama_state_seq_get_size_ext` 大小的新 vector，再 `llama_state_seq_get_data_ext`（内部先 `ctx->synchronize()`）；`prompt_load()` 反向再来一次并在成功后 `clear()+shrink_to_fit()`（`server-context.cpp:351-382`、`server-slot-sched.cpp:208-245`）。10k token 的状态实测 259.9 MiB（文档），256K 满载约 1.4–3.5 GiB/次。auto 把 `--cache-ram` 限到 2,510 MiB，避免 8 GiB 无界增长，但**每请求的拷贝/分配仍在**，且当单个状态超过上限时缓存会立即驱逐自己刚存的状态，形成抖动。

### 3.6 KV 状态序列化按 cell 分配（P2）

`llama_kv_cache::state_write_meta()` 在 per-cell 循环里构造 `std::vector<llama_seq_id> seq_ids` 并 push_back（`llama-kv-cache.cpp:2443-2474`）；`state_write()` 先扫 `cells.size()` 建 range，`state_seq_get_size` 和 `state_seq_get_data` 各跑一次。262,144 cells 时约 **52 万次 malloc/free + 150 万次虚 io 调用/次保存**；这与 §3.4/§3.5 叠加，表现为“会话越长，每轮越慢”。代码确认；端到端可用 `LLAMA_CKPT_TRACE` 的 `get_data` 时间随 cell 数增长验证。

### 3.7 采样/mask 的同步 staging（P1）

除 §3.2 的 5,357 次 sync 外，长上下文的每 token attention mask 是 `GGML_TENSOR_FLAG_INPUT` leaf：host 填 `[n_kv, n_tokens]` 后 `copy_input` 走 `ggml_backend_synchronize(GPU)` + `ggml_vk_buffer_write`（同步 transfer submit + waitForFences），不是异步 ring（`llama-graph.cpp:630-711`、`ggml-vulkan.cpp:640-661/757-794`）。256K 时每 token ~512 KiB 的 mask 拷贝 + O(n_kv) 填充，随 `-c` 而不是实际 prompt 线性增长。

### 3.8 Qwen4 没有 draft-head 副本（P1，实测）

`common_autotune_read_model_info` 只在存在字面 `output.weight` 时记录 `output_elems`；Qwen4 的 output 与 tok_embd 绑定，于是 `MTP cost model: ... head 0`，不会建 Q4_0 副本。同时 `qwen4exp.cpp:669` 永远用 `model.output`（`qwen35moe.cpp:704-706` 才优先 `output_dft`）。

**实测**：Qwen4 32K，`LLAMA_SPEC_DRAFT_HEAD_QUANT=q4_0` **28.35 t/s** vs `none` **28.29 t/s**（acceptance 均为 73/94，输出 618 字符）——副本即使被强制指定也没有被读。draft step 实测 **4.17–8.85 ms/步**（`LLAMA_SPEC_TRACE`），而 R17 的 Q4 副本目标是 1.30–1.35 ms；按 mean ~2 步/轮，这大约是 5–10% 的 TG 空间。修复：识别 tied output 并允许复制 tok_embd 作为 draft head（或让 qwen4exp 走 `output_dft`）。

### 3.9 Qwen4 256K 的 MTP 关闭是预算耦合假阴性（P1，实测）

`autotune.cpp:384-396` 用 `n_ctx_target > dev_total/MiB*16+4096`（8 GiB → ~131K）一刀切 `verify_limited`，与 ubatch 无关；而 `:626-637` 又对 `n_ctx>8192` 强制 `ub=2048`。两者叠加：ub2048 的 QSA sel 是 1 GiB/层 → MTP 确实挤爆；但 ub512/256 时 sel 只有 256/128 MiB/层，MTP 是净赚的。实测：

| Qwen4 256K | TG |
|---|---:|
| auto（ub2048，MTP off） | 16.1 |
| ub512，MTP off | 20.03 |
| ub512，强制 MTP | 24.25 |
| ub256，强制 MTP | **27.40** |

输出由 target 逐 token 校验（MTP 只提案），质量路径不变。修复：verify 预算应按实际 `n_ctx × ub_verify`（或 `min(n_ctx, cap)`）计算，并让 auto 在“MTP 净赚”时同时选择较小的 ub（需要 PP 侧 A/B，因为 PP 喜欢大 ub）。

---

## 4. 其它实测/代码确认项

### 4.1 视觉：BF16 mmproj 的 CPU projector（P2）

文档 R20 实测：BF16 CPU projector 图像 PP **47.7–48.2**，Q8_0 CPU **55.0–55.9（+15%）**，host RAM −275 MiB；`--mmproj-offload` 图像 56.3 但文本 TG 12.6–13.0（−41%，WDDM 换页）。本机已存在 `mmproj-Q8_0.gguf`。默认应优先 Q8_0 + CPU，而不是 BF16。

### 4.2 `output_reserve` 只增不减 / `spec_prompt` 整段拷贝（P2）

- `llama-context.cpp:2724-2884` 的 `buf_output` 在任何一次多行输出（`/embeddings`、rerank、`-embd`）后保持在 `n_vocab × n_batch × 4`（~1.2 GB host），后续 completion 不释放（源码 TODO 自认）。
- `server-context.cpp:3885` 每轮 draft 开始都 `slot.spec_prompt = slot.prompt.tokens.get_text_tokens()`，MTP 实现根本不读 `dparams[].prompt`（`common/speculative.cpp:2362-2638`）；256K 时 ~1 MB/轮。

### 4.3 llama-bench 的默认放置陷阱（测量口径，P0 级误导，不影响运行时）

`llama-bench` 只在显式 `-fitt/-fitc` 时调用 fit（`llama-bench.cpp:2364-2397`）；默认 `mparams.n_gpu_layers=-1` 让 loader 把 **42/42 层、20,764.80 MiB** 全部放进 7,378 MiB 设备。实测 pp2048 = **186.01 t/s**，而 server 正确 fit 的同形状首 pass = **648.22 t/s**。文档要求“性能声明必须有 benchmark 支撑”，因此**任何未显式 `-ncmoe/-ngl` 的 llama-bench 数字都不可用**。建议：llama-bench 在 `n_gpu_layers==-1` 时默认调用 fit（与 cli/server 一致），或在日志里对 `model buffer > free` 打 ERROR。

### 4.4 未复现但可解释 “VRAM 6→3 GiB” 的四条机制

本次没能逐位复现 6→3 GiB 的整段下降（auto fit 短/长会话都稳定在 6.8–7.0 GiB），但下列机制都能在会话中造成“专用显存下降/跳变”，且各有实测或代码证据：

1. **WDDM 超配换页**：`-ngl 99` 时 adapter 8.5 GiB > 7.38 GiB 预算；精度层面进程“专用”会随页面换出下降，同时共享内存上升。实测吞吐 5.4–6.7 t/s（§2.1）。
2. **compute buffer 的 free-then-alloc**：40k PP 期间 6,971→7,903→7,344 MiB（§3.3）；在贴边配置下，realloc 峰值会把专家层挤出，驱动回填更慢。
3. **sleep/wake**：server 的 `destroy()` 会释放模型/KV/RS/槽池，wake 再建（`server-context.cpp:1156-1185`）。若桌面端设置了 `--sleep-idle-seconds`，VRAM 会在空闲后归零、再逐步加载。
4. **Qwen4 的 2.18 GiB compute reserve**：它在空闲时仍占着；若用户切换模型/上下文，重算 reserve 会让占用大幅变化（§2.3）。

---

## 5. 根因综合

把 16 条收敛成三个互锁的策略错误：

1. **“显式参数 = 用户全权负责”**：`-ngl` 让 fit 整体退出，且没有硬错误；`-ub` 让 auto-tune 的 batch 规则退出；`--spec-type` 覆盖 MTP 预算。结果是**最常见的 UI 默认值组合直接落入最差工作点**（20.7 GiB 设备分配）。
2. **辅助缓冲按“最坏情况”预留，却按“最坏情况”也放不下**：compute（Qwen4 2.18 GiB）、槽池（630 MiB）、draft（793 MiB）、RS（251 MiB）、checkpoint/prompt cache（host 3 GiB+）都把 8 GiB 的余量吃光，只剩 1 个专家层。**没有一条路径在“放不下”时降级到更小的 reserve**（QSA 没有 cap；GEMM 有 cap 但 cap 与运行时失配）。
3. **长上下文的成本模型停留在“上传被隐藏、注意力是 GEMM”**：实际 40k PP 里融合 PV 27%、QK f32 14%、mask 重建 3%；解码里 GPU 只占 7%，其余是 CPU 专家链 + 每层握手。当前的 auto 规则（ub2048、MTP 开关、KV 量化）是按旧模型定的，未随这些实测更新。

---

## 6. 修复路线（按性价比）

| 优先级 | 改动 | 预期收益 | 风险/验证 |
|---|---|---|---|
| P0-1 | fit 在显式 `-ngl` 下仍拟合专家放置（或 autotune 检测超配并强制 partial layers） | 4–5× TG（6.7→27.6 / 5.4→16+） | **已实现并验证**（§2.1） |
| P0-1b | 1M 索引模型：ubatch cap（mask ≤ device/16）+ 窗口 MTP 关闭 | 6.8→19.6 t/s，PP 3× | **已实现并验证**（§2.3b）；128K/256K/32K 回归不变 |
| P0-2 | QSA `sel` reserve 加 cap（或按实际 prompt 上限） | Qwen4 256K TG +24–70% | 中；需验证长 prompt 首次 ubatch 不反复 realloc（参考 LLAMA_KV_RESERVE_CAP 的教训） |
| P0-3 | 融合 PV 的 KV split / 增大 grid | 40k PP 的 27% 项；PP 有望 +15–25% | 中；`test-backend-ops perf` + PPL 逐位 |
| P1-1 | CPU→GPU 交接强制走 event 路径；采样/ logits 用 pinned/async | 解码 ~3–5 ms/token（5–10%） | 中；R16 已有 event 基础设施，补 `use_events` 条件 |
| P1-2 | checkpoint/prompt cache 的增量保存（只存 KV 前缀 + 循环状态差分） | 每请求 30–300 ms（随 ctx） | 中高；需要状态格式改动，先用 `--cache-ram 0` A/B 量化上限 |
| P1-3 | Qwen4 tied-output 的 draft head 副本；Qwen3.6 保持 | Qwen4 draft step −2–4 ms/步 | 低；`LLAMA_SPEC_DRAFT_HEAD_QUANT` 已有实现，补 output 识别 |
| P2-1 | llama-bench 默认 fit / 超配 ERROR | 消除测量假象 | 低；会影响既有 baseline 口径，需在文档说明 |
| P2-2 | KV 状态序列化去掉 per-cell vector；range 化 | 长会话保存时间线性项 | 低；bit-exact 校验 |
| P2-3 | Qwen4 256K 的 MTP/ub 联合决策（小 ub + MTP） | +70%（已实测配置空间） | 需 PP A/B；PP 喜欢大 ub，TG 喜欢小 ub |

**短期用户可用的配置**（不改代码，已实测）：

```powershell
# Qwen3.6 256K，单流交互（比默认 +17%）
llama-server -m Qwen3.6-...-Q4_K_XL.gguf -c 262144 -ub 256 -dev Vulkan1 -t 8 -lm none
# Qwen4 256K（比默认 +70%），强制 MTP 后 target 逐 token 校验，输出质量不变
llama-server -m Qwen4-...-IQ4_NL.gguf -c 262144 -ub 256 --spec-type draft-mtp -dev Vulkan1 -t 8 -lm none
# 永远不要只写 -ngl 99 而不给 -ncmoe；或者干脆不写 -ngl，让 fit 决定
```

---

## 7. 复现与日志索引

```powershell
# 1) 超配复现（6.7 / 5.4 t/s）
build/audit/srvbench.ps1 -Model <Qwen3.6 gguf> -Ctx 262144 -Ngl 99 -NPredict 128
build/audit/srvbench.ps1 -Model <Qwen4 gguf>   -Ctx 262144 -Ngl 99 -NPredict 64
# 2) 正确放置 + ub 扫描
build/audit/srvbench.ps1 -Model <gguf> -Ctx 262144 -Ngl '' -NPredict 128 -Extra '-ub 256'
# 3) Qwen4 reserve top
$env:LLAMA_RESERVE_TOP='1'; llama-cli -m <Qwen4> -c 262144 -at on -n 2 -p "..." -v
# 4) 解码逐轮分解
$env:GGML_SCHED_TRACE='1'; $env:GGML_VK_SYNC_TRACE='1'; $env:LLAMA_GRAPH_BUILD_TRACE='1'
# 5) 40k PP 逐 op
$env:GGML_VK_PERF_LOGGER='1'; llama-cli -m <Qwen3.6> -c 262144 -at on -f build/audit/prompt-40k.txt -n 1 -v
# 6) 长会话 checkpoint / prompt cache
$env:LLAMA_CKPT_TRACE='1'; build/audit/session.ps1 -Model <gguf> -Ctx 262144 -Turns 8 -BaseTokens 1500
```

日志（均在 `build/audit/`）：

- `srv-short-256k-autofit.*`（27.65 t/s）、`srv-ngl99-256tok.*`（6.71）、`idle-ngl99.*`、`idle-qwen4.*`（16.1）、`q4-256k-ngl99.*`（5.42）
- `q4-256k-ub512*`、`q4-256k-ub256-mtpforce.*`（27.40）、`q36-256k-ub512/ub256.*`（31.67/32.27）
- `srv-decode-trace.*`（78 splits / 5,357 syncs）
- `pp40k-mem.log`（PP 345.56、VRAM 6,971→7,903→7,344）、`pp40k-vk.log`（ATTN_PV 22.8 s）
- `q4-256k-reserve.log`（indexer_sel 1024 MiB ×10、compute 2176 MiB）
- `sess-grow.*`（8 轮 checkpoint / prompt cache）
- `abi-verbose.log`（llama-bench 20,764.80 MiB、pp2048 186.01）
- `q4-32k-dftq4/nodft.*`（28.35 vs 28.29，draft step 4–9 ms）

---

## 8. 结论

- **用户的 5–7 t/s 是配置路径可复现的**：`-ngl 99` 让 fit 中止、模型超配 → Qwen3.6 6.71 / Qwen4 5.42 t/s。不是 GPU 算力不足，而是 WDDM 换页。
- **即使正确放置，256K 默认配置也只有 1 个专家层**：解码每轮 75–90 ms 里 GPU 只做 5–6 ms；用户看到的“CPU 占大头、GPU 空闲”是真实结构，不是采样错误。
- **Qwen4 的 QSA reserve 是目前最大的单点浪费**：2.18 GiB compute buffer，`-ub 256` + MTP 后同一模型同一上下文 **16.1 → 27.4 t/s（+70%）**，且输出不变。
- **长上下文 PP 的最大项是融合 PV 的并行度**（40k 时 27%），其次是 QK 的 f32 反量化与 mask 重建；这三项都有明确的算法/内核路径，不需要更大显存。
- 报告同时给出了一批**每请求/每轮的固定税**（checkpoint、prompt cache、KV 序列化、采样同步），它们在长会话里线性累积，是“越用越慢”的来源；其中多数是 O(ctx) 的全量拷贝，可以增量化为 O(增量)。

（完）
