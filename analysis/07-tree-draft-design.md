# 07 — 树形 draft（tree speculative decoding）实施设计

- 日期：2026-12-05
- 状态：设计完成，未实施（代码实施是调度/图层的多轮工程）
- 动机：R16 §7.0a 定位——在线性 draft 深度扫描（n_max 3/5/6/7/8 全部实测）中，verify 行数的 CPU 专家并集按行增长，边际收益与边际成本打平；**把 mean 从 ~3.3 推向 4.5+ 而不增加每轮 verify 行成本的结构改动只剩树形 draft**。①口径（交互 TG 50）的最后一根杠杆。
- 前置实测（R16/R17/R18/R26）：verify 行成本 = CPU 专家并集（4 行 ≈ 1.18× 单行×3 张量带宽墙）+ 每行 FA/QSA 扫描 + head；draft 每步 ~1.2-1.5 ms（q4_0/q5_1 副本后）；acceptance 由内容决定（0.55-0.96）。

## 1. 核心思想与实测依据

线性链 draft 每轮提交 n_max 行 verify，被拒的**后缀行全部浪费**（它们的 CPU 专家并集、FA 扫描、head 行都白付）。树形 draft 在每个分叉点提交 k 个候选，一次 verify 后取最长被验证路径——被拒的是**分支**，同一深度的候选共享祖先的 verify 成本。

实测成本模型（R16 表，短 ctx 31 host 层）：

| 方案 | 每轮 verify 行数 | mean（可期） | 每轮成本 | TG |
|---|---:|---:|---|---|
| 线性 n_max 5（现状） | 6 | 3.3-5.1 | 6 行并集 + 6 行扫描 | 40-43 |
| 树形 k=2, D=4（8 节点） | 9 | ~4.5-5.5 | 9 行并集（并集次线性增长）+ 9 行扫描 | 目标 48-55 |
| 树形 k=4, D=3（13 节点） | 14 | ~5-6 | 14 行 | 由实测定 |

关键收益机制：**每轮浪费行数从 (n_max − mean) 变为 (节点数 − mean)**，而节点数的并集增长是次线性的（同层候选多数落入相同专家）。R16 的分块税实测（batch 3×2 = 1.5% 额外）说明 CPU 并集对行数不敏感——树形的主要新增成本是 FA/QSA 的每行扫描与 head 行。

## 2. Qwen4（QSA）/ Qwen3.6（dense）的 verify 端差异

- **Qwen4**：每个 verify 行已有独立的 QSA indexer 扫描与 per-row 选择（`indexer_sel`），树形 mask 天然兼容——每行的注意力列由它自己的 indexer 决定，唯一要加的是**行间因果关系从"全前缀"改为"仅祖先链"**：fused top-k mask 之外还要乘一个树形因果 mask（[n_rows, n_rows] 三角按树结构置 0/−inf）。索引器扫描本身不看其它 verify 行（它只对池打分），无需改动。
- **Qwen3.6**：dense verify 的 mask 是 [n_kv, n_rows] 因果；树形要把它换成"祖先掩码"（同上），GDN 层的递推状态按行推进**与树形不兼容**——GDN 是严格串行扫描（每行依赖前一行的状态）。**树形 verify 对 Qwen3.6 的 30 个 GDN 层必须按祖先链分批递推**（每条根到叶路径一段），即 GDN 层要按树深度分 D 次 forward（每段 batch = 该深度所有存活节点）。这是 Qwen3.6 树形的主要实现成本；Qwen4 同样有 GDN 层（30/40），同样受此约束。

## 3. draft 端的分支 KV 问题（最大的工程点）

树形候选在分叉后各自有独立 hidden 状态 → draft ctx 的 KV 必须按分支保存。三个方案：

1. **每分支独立 KV 区**（seq per branch）：draft ctx 用 n_seqs = 树宽的逻辑序列，每候选一条；draft ubatch 现有结构支持多序列（`n_seqs`）。成本：draft KV × 树宽（窗口 8192 × k=4 × f16 × 1 层 ≈ 64 MiB，可承受）；draft 计算按层批量（同深度节点一个 ubatch，n_seqs 个分支）。
2. **重算式**：verify 后只保留被接受路径，其余分支 KV 用 `llama_memory_seq_rm` 丢弃（窗口 MTP 已有该机制）。每个 draft 步只对存活分支计算。
3. **混合**：宽度 2-4 时方案 1 足够；宽度 >4 才考虑重算。

draft ubatch 公式相应改为 `ub_draft = next_pow2(max(8, 节点数))`（现为 `(n_max+1)×streams`）。

## 4. accept/采样端

- greedy：从 verify 的逐行 argmax 中走树——从根开始，若子节点与 verify 行的 argmax 一致则下降，取最长一致路径。现有 `common_speculative` 的 accept 逻辑改为树遍历（~50 行）。
- probabilistic：rejection sampling 沿被接受路径照旧（target 分布不变，无偏性保持）。
- 自适应深度控制器（R18 的 P(survival) 估计器）映射到树的剪枝：survival 阈值改为"该分支继续扩展的期望增益 > 该分支的 verify 边际成本"。

## 5. 图层改动

- verify ubatch 行数上限从 `n_max+1`（8）放宽到节点数（k×D+1，k=4/D=3 → 13）——QSA reserve 与 verify compute buffer 公式按新行数计（`common/autotune.cpp` 的 MTP cost model 加树形项）。
- 树形因果 mask 生成：`llama-graph.cpp` 的 mask 填充处加树结构模式（现有 host 侧 mask 填充分支即可）。
- MTP 镜像（draft 侧 prefill）不受影响（仍是线性链）。

## 6. 预期与验收

- **目标**：①口径（4K digit/count 内容）TG 43.5 → **50+**（mean 3.3→4.5+，每轮成本 +30-50%）；256K/1M 的 TG 预计 +10-20%（verify 行成本占比更高，收益折损）。
- **质量门**：greedy 输出与线性 draft 逐位一致（target 逐 token 校验不变）；PPL 不经过 draft，逐位一致；acceptance 语义变化需在 A/B 中对照 mean/round。
- **回归风险**：R16 的行分块执行器失败教训（行分块让 FA 的 K/V 重复读翻倍）不适用于树形——树形的额外行是 draft 提案，不是同一 batch 的重扫。
- **分阶段**：先做 k=2/D=3（5 节点，改动集中在 mask + draft 分支 KV + accept 遍历），量化收益后再扩宽度。

## 7. 与已否决方向的边界

- R16 行分块执行器（verify-chunks）：同 batch 行的分块重扫，已实测负——树形不共享该机制。
- R18 自适应深度：树形是它的推广（线性 = 宽度 1 的树），R18 的生存率估计器直接复用。
- R26 的 draft head 副本：树形的每步 draft GEMV 次数不变（每节点一次），副本继续有效。

## 8. draft_mtp 代码流程图（2026-12-05 会话实测读通，`common/speculative.cpp`）

- **draft()**（:2362）：每 seq 一个 draft 链。结构 = ①自适应 cap（:2378-2413，R18 的生存率估计器与 probe）；②fuse catch-up 预置行（:2437-2480，上一轮 verify 的已接受前缀作为本轮 step-0 的 KV 预置，`batch.set_embd_state_row` 配对设备 h 行）；③step-0（:2482，`batch.add(id_last, pos0)` + `set_embd_state(pending_h)`）；④循环（:2499-2612）：`llama_process(ctx_dft, DECODE, batch)` → 采样（:2544，greedy 取 `cur_p->data[0]`）→ `p_min` 早停（:2559）→ cap 停止（:2577）→ **growing-KV 增量**（:2600-2604，只加新 token + `set_embd_state(h_row)`，KV 已含前缀）。
- **每步 KV 语义**：非 chain_heads 时 draft KV 按位置增长（`batch.add(id, pos0+i+1)`）——分支候选 B 在 pos0+cap 的 forward 会**覆盖链上 A 的同层 KV cell**（同 seq 同位置）。→ 分支必须走独立 seq：`llama_memory_seq_cp(mem, seq, seq_b, 0, fork_pos)`（KV 前缀复制 ≤8 cell × 1 层，字节量微小）后对 seq_b 做一次 forward；draft ctx 的 reserve 按 `ub_draft` 计，单 token 的 seq_b decode 行在其内。
- **chain_heads 路径**（:2506-2514，n_mtp_layers>1 的模型）：每步整链重算 + `llama_set_nextn_layer_offset`，KV 天然按 head 层分离——分支在这个模式下只需给 seq_b 一次同样的整链重算（成本 ×k，仅适用 k=2 原型）。
- **verify 批**由调用方从 `dp.result` 构造（本文件之外）；树形 verify = 链行 + 叶行，mask 的唯一改动是叶行不看兄弟行（llama-graph 的 mask 填充处加树模式）。
- **accept()**（:2640）与 `fuse_pend`（:2626）：树形 accept 的改动点——走链到分叉，然后检查两个叶行的 target argmax。
- **环境门**：所有新行为置于 `LLAMA_SPEC_TREE_FORK=1`（默认关），`--spec-draft-tree-fork` 显式覆盖；`n_max` 不变，树形只在 cap≥2 时启用。

## 9. verify 侧的 KV 碰撞与影子 seq 方案（读 server-context.cpp :616-669 后的修正）

服务端 verify 批把 sampled + draft tokens 按**顺序位置**线性添加（`batch.add(tok, pos0++)`）。树形叶 2 与叶 1 在同一 fork 位置：两行会在 KV cache 写入**同位置的两个 cell**，dense/因果 mask 按 cell 索引可以互相屏蔽，但**接受后的清理无法用 position-based `seq_rm` 区分同位置的两个 cell**——拒绝叶会连带删除正确叶。且位置失序会破坏 `prompt.tokens.pos_next()` 的簿记。

**修正方案（verify-on-shadow-seq）**：树形 verify 行加到一个 seq_cp 出来的影子序列上（前缀 KV 复制一次），行 mask = 完整祖先链；verify 图完成后按 accept 遍历结果把接受的 token **线性追加回主 seq**（正常位置），然后 `seq_rm` 整个影子。这与 draft ctx 的窗口回滚（`memory_seq_rm`，R22 已有）同机制，不触碰主 seq 的位置簿记。成本：影子 seq 的行数 KV（≤树节点数 cell）+ 一次前缀 seq_cp。

## 10. 实施状态（2026-12-05 会话更新）

- **已落地（`5c30d07c2`）**：draft fork 叶脚手架——draft-mtp 在链到达 cap 时把采样器 runner-up 记入可选的 `result_alt` 通道（"1+2" 分叉零额外 draft 成本）；server 侧 `LLAMA_SPEC_TREE_FORK` 门控接线到 `slot.spec_draft_alt`（置于 struct 末尾以保持既有位置初始化器有效）；每轮开始清空 alt 缓冲防 p_min 早退残留。**verify 侧未接线**：env 开启时叶被计算但未消费（Qwen4 32K A/B：off 24.9 / on 25.6，噪声内一致；默认路径逐位不变）。
- **下一步（verify 接线，按 §9 影子 seq 方案）**：server-context.cpp `handle_last_sampled_token`(:646) 的树形行路由 + llama-graph 的祖先 mask 模式 + accept 遍历两叶行 + `n_max+1` 行数上限放宽。Qwen4 的 QSA 同位置 cell 需先验证池索引行为（kpool 按位置聚合——同位置两 cell 是否互染）。

## 11. verify 接线的完整文件级方案（读 accept 流程后的定稿）

- **accept 行走器**（greedy）：`common_sampler_sample_and_accept_n(smpl, ctx_tgt, spec_i_batch, spec_draft)`（common/sampling.cpp）按 spec_i_batch 逐行走链；树形需要新增树感知变体 `..._n_tree`：走链到 fork，然后检查叶 1（row n-1）与叶 2（row n，spec_draft_alt）——叶 1 匹配则接受链+叶 1，否则叶 2 匹配则接受链+叶 2（alt token 作为位置 fork+1 的接受 token），否则停在 fork 前。probabilistic 路径走 rejection（`spec_draft_q`），树形叶 2 需要 alt 的分布（result_q 扩展，原型可先 greedy-only）。
- **回滚**：部分接受走 `slot.spec_ckpt.load_tgt(...)`（checkpoint 恢复到已接受前缀）——**同位置叶 cell 的清理由 checkpoint restore 自动完成**（§9 的 seq_rm 局限被 checkpoint 机制绕开），影子 seq 仅在无 checkpoint 的 RS 路径才必需。
- **mask**：llama-graph 的 mask 填充处为叶 2 的行加"屏蔽叶 1 cell"（树模式输入，env 门控）。
- **行数**：`n_draft + 1` 行（alt 行）；`spec_i_batch` 与 `GGML_ASSERT(spec_i_batch.size() == n_draft + 1)`（server-context.cpp :4944）相应 +1。
- **改动文件**：common/speculative.h/.cpp（alt 通道——已落地）、common/sampling.cpp（树行走器）、tools/server/server-context.cpp（行路由 + 行走器调用 + alt 的 spec_prompt/q 配对）、src/llama-graph.cpp（mask 树模式）。验证门：greedy 输出与线性 draft 逐位一致 + LLAMA_SPEC_ACCEPT_TRACE 的接受统计 + ①口径 TG A/B。

### §11 修正（2026-12-05 深读 accept 行走器后）

- **行走器语义核实**：`idxs[0]` = sampled 行、`idxs[i]` = 预测 draft[i] 的行（其输入是前一 token）、末行 = bonus。树形 bonus 结构完整：叶 1 被接受后 bonus = 叶 1 自己的行（idxs[C]）；叶 2 被接受后 bonus = 叶 2 的行（idxs[C+1]）；两叶都被拒则停在 fork。叶 2 的正确性检验复用叶 1 的同一采样（`sample(idxs[C-1]) == B`），无需额外前向。
- **影子 seq 升级为必需**：checkpoint 的 `PARTIAL_ONLY` 恢复**不重建全注意力层的 KV**（文档 R23：full attention 在该模式下不写）——同位置双叶 cell 在接受后仍互染，position-based seq_rm 会把接受的叶一起删。→ 树形 verify 行必须走 seq_cp 影子序列（接受后 `seq_cp(shadow→main, fork_pos, fork_pos+m)` 把接受范围的 cell 拷回主 seq，再 `seq_rm(shadow, -1, -1)` 整序列清除）；`llama_memory_seq_cp` 的位置区间签名已核实（common/common.cpp:1691）。

### §12 实施状态更新（2026-12-05 第二批）

- **树行走器已落地（`b396393ba`）**：`common_sampler_sample_and_accept_n_tree`（common/sampling.cpp/h）——按 §11 核实的语义实现：走链 → 复用 `idxs[fork]` 行的首采样检验两叶 → 叶 1 接受取 `idxs[fork+1]` bonus、叶 2 接受取 `idxs[fork+2]` bonus、双叶落空返回链。无调用者（编译即惰性）。
- **剩余接线**（③号原子单元的最后两块）：server `handle_last_sampled_token` 的影子 seq 行路由 + llama-graph 的 mask 屏蔽兄弟 cell + 调用行走器。mask 改动需先读 mask 填充代码（llama-graph.cpp:630-711）确认按位置比较的可见性规则。

### §13 mask 兄弟屏蔽零改动（读 fill_mask 后的简化）

`fill_mask`（llama-graph.cpp:630-673）的位置可见性规则 = `p0 > p1` 则屏蔽——同位置两行**互相可见**（污染确认）。但同一函数的 decision_group 分支（:652）已实现所需语义：**不同非零组互不可见、与组 0 行互相可见**。→ 叶 1/叶 2 设组 1/组 2 即得树形可见性（两叶都能看到链、互相不可见），**llama-graph 零改动**；组值可在 server 侧对 `batch.tokens[idx].decision_group` 直接赋值（common.h:1157 公有字段）。原子单元从 4 文件缩到 3 文件（speculative.h/.cpp 已落地、sampling.cpp 行走器已落地，剩 server-context.cpp 的影子 seq 路由 + 组赋值 + 行走器调用）。

### §14 剩余路由的两条路（2026-12-05 会话末的机制权衡记录）

**A. 影子 seq（§9/§11）**：叶行走 seq_id_slot+N 的影子序列（seq_cp 前缀 + 决策组），接受后 `seq_cp(shadow→main, fork_pos, fork_pos+m)` 拷回 + `seq_rm(shadow)` 整清。零 replay 税；前提 = 目标 ctx 的 n_seq_max 有富余 seq id（单 slot 时 n_seq_max=1，需 ctx 以 n_seq_max≥2 创建或复用 draft 的 seq 语义）。
**B. 同 seq 不同位置编码**：叶 2 放 fork_pos+1 + 决策组（组内互不可见）+ 叶 2 胜出或叶 1 胜出时**强制走 replay 路径**（`spec_is_replay = true`，checkpoint restore + 重放已接受 token → 叶 cell 在正确位置重建、越界 cell 被 seq_rm 清理）。复用全部现有机制，但每 fork 轮付 replay 税（实测 checkpoint restore 15-33 ms/个 + 重放），fork 命中率需 >~60% 才可能净赚；优点 = 无 seq id 约束、改动面最小。
**选择依据（待实测）**：先测 B（改动最小、全复用），若 replay 税吃掉收益再上 A。B 的验证门：greedy 输出与线性逐位一致（叶 1 命中路径 = 线性 bonus 结构不变）+ ①口径 TG A/B + `LLAMA_SPEC_ACCEPT_TRACE` 的接受统计。

### §15 路线 B 证伪（2026-12-05 会话末）——影子 seq 定为唯一路径

深读 accept 后处理（:5036-5042）与 replay 语义（`server_accept_replay` :77-99 = 下一轮 verify 重放）：叶 2 胜出时其 cell 在 fork_pos+1、被拒叶 1 的 cell 在 fork_pos；`seq_rm(pos_next)` 只清 fork_pos+1 之后——**叶 2 的正确 cell 被删、叶 1 的错误 cell 保留**；下一轮重放在 fork_pos 写新 cell → 同位置双 cell（陈旧 tC + 新 B）互相可见（fill_mask 的 `p0 > p1` 规则），污染不可用位置 seq_rm 消除。统一 KV 无 cell 级删除 API。→ **路线 B 证伪，路线 A（影子 seq）唯一**。实施前提：树形 fork 开启时目标 ctx 需 n_seq_max ≥ 2（auto 的 ctx 创建规则联动——影子 seq 复用 slot.id+1，单 slot 时 n_seq_max 必须为 2，其对 ubatch/放置规则的联动需在 auto 侧评估）。

### §16 树形 fork 前提证伪（2026-12-05 会话末，行走器深读的结论）——①口径该杠杆关闭

线性行走器（`sample_and_accept_n` :698-730）的 bonus 行为：链断在位置 k 时，位置 k 的正确 token 由最后一行**无条件采出并接受**（bonus）——即每个 verify 轮的 mean = E[链接受数] + 1，最后一个位置**从不丢失正确 token**。"1+2" fork 的叶 2（同位置 runner-up）命中当且仅当 bonus 采样等于叶 2——而线性行走器在该情形已把该 token 作为 bonus 接受。**fork 对 mean 的边际增益为零**；它只可能减少被拒后缀行的计算浪费——但被拒行浪费的是计算不是 token，且行数成本（CPU 专家并集 + FA 扫描）不因树形下降。R16"树形提 mean"的前提（被拒分支丢 token）对带 bonus 行的本 fork MTP verify 不成立；现有 MTP 循环的 fuse-catchup 已经实现"从最近验证 token 续链"（跨轮树形等价物）。

**结论**：①口径 TG 50 的"树形 draft"杠杆在 bonus-row verify 结构下无效——已落地 fork 叶（5c30d07c2）与树行走器（b396393ba）保留为惰性代码并在此记录其前提不成立；更深树（k>2 共享计算）同样受行成本与 bonus 结构约束。①口径的剩余杠杆回到：每行 acceptance（draft 质量，模型分布决定）与每行成本（CPU 专家并集带宽墙）——两者均已实测到墙。

### §17 MTP@1M 的强制路径崩溃记录（2026-12-05 夜）

`--spec-type draft-mtp -fitt 2048` 在 Qwen4 1M：draft ctx 创建时 `GGML_ASSERT(ctx->mem_buffer != NULL)`（ggml.c:1658）——前置 "Failed to allocate pinned memory" ×2。host 内存压力下（23.4 GiB 权重 + 6 GiB host KV + draft ctx）pinned 分配失败未被捕获。待修：draft ctx 的分配失败应回退（关 MTP + WARN）而非 assert。auto 的 MTP-off 规则维持。
