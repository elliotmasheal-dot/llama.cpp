# VulkanLlama 优化方案与实测结果（MoE / Vulkan / 小显存）

> 第二轮：**逐项实现 + 实测**（2026-11-22，build `b12628-5f98e06ea`，含本文所有改动）。
> 目标：保持质量（PPL 门限 6.8903，容差 ±0.5%），以提升吞吐为唯一目标。
> 机器：Ryzen 7 6800HS（8C/16T）+ RX 6700S 8GB（Vulkan1）+ 680M iGPU（Vulkan0）；
> 模型：Qwen3.6-35B-A3B IQ4_XS（256 experts / top-8 / FFN 512 + shared 512 / blk.40 MTP head）。
> 基线：`-ngl99 -ncmoe41 -dev Vulkan1 -t8 -lm none` → pp 114.5 / tg 15.44；MTP n_max3 → **19.1–21.7 t/s**。

## 0. 一句话结论

1. **本轮最大的收益不在 kernel 里，在专家放置**：把尽量多层的专家权重放进 8 GB 显存（`-ncmoe` 往小调直到显存刚好放得下），MTP decode **21.7 → 27.3–29.6 t/s（+34~38%）**，非 MTP **15.44 → 19.2 t/s（+24%）**，PPL 完全不变（6.8903）。已把扫描做成工具：`python scripts/bench/bench_moe.py --only ncmoe`。
2. **MTP 下 MoE 专家缓存（`--moe-cache-mib`）是纯负收益**，本轮已在 common 层做成"投机解码时自动禁用"，消除 19.1 → 17.2 / 12.8 的倒退。
3. **CPU IQ4_XS 专用 gemv（原 P0-2）已完整实现、数值正确但无收益**：CPU 专家路径是内存带宽受限（~46–52 GB/s，接近双通道 DDR5 上限的 ~65%），换内核不会更快（实测 tg -7%、pp -32%）。代码保留，env 开关默认关闭。验证过程中靠 PPL 抓到一个 int16 累加溢出 bug（详见 §2）。
4. **每轮 84 ms 的剩余构成**（`-ncmoe28` + MTP，调度器实测）：CPU 专家 matmul ≈53 ms（63%）、GPU↔CPU 小张量乒乓 ≈24 ms（29%，每层 0.85 ms）、GPU ≈7 ms（8%）；跨后端 event 同步只有 0.01 ms。**「预测式路由」已按本节数据实测否决**——decode 阶段既没有专家上传也没有 ids 同步，它瞄的开销根本不存在（§4 P0-3）。
5. **「整段 MoE 子图下沉 CPU」也已实现并实测否决**：split 合并成功、`ffn_moe_topk` 回读消失，但 CPU 上多付 9 个小算子 ≈45 µs/层，端到端 **-2~-3%**（`-ncmoe28` 32.0 → 31.0 t/s）；顺带修掉"同一激活被拷两份"的问题（copies 24.7 → 21.6 ms/round）。代码 env 门控默认关闭（§4 P0-4）。

## 1. 实测最佳配置（立即可用）

`-c 4096`、q8_0 KV（省显存换更多 GPU 专家层），MTP n_max 3：

| 配置 | pp t/s | tg t/s | 相对基线 |
|---|---:|---:|---:|
| `-ncmoe 41`（基线，全部专家在 CPU） | 121.3 | 20.3 | — |
| `-ncmoe 36` | 143.5 | 23.3 | +15% |
| `-ncmoe 33` | 157.8 | 25.5 | +26% |
| `-ncmoe 30` | 174.5 | 27.1 | +33% |
| `-ncmoe 28`（推荐） | 180.5 | **27.3** | **+34%** |
| `-ncmoe 26`（已溢出，权重反复换入换出） | 58.1 | 19.9 | 悬崖 |

短上下文（`-c 2048`、f16 KV）可以压到 `-ncmoe 27`：**29.6 t/s**，`-ncmoe 26` 立刻掉到 12.5。
非 MTP 的 llama-bench（p256/tg64，`-ncmoe41/32/29`）= pp 114.5/134.8/145.2、tg 15.44/17.95/19.20。

### 方案 A（2026-11-24）：批大小调优，PP 大幅提升

根因：dGPU 上 `-ncmoe` 的 CPU 专家在每个 ubatch、每个 split 都要经 PCIe 重新上传（`sched_copy_experts`），ubatch 越大，同一批上传摊得越薄。因此 `-b/-ub` 是 PP 的摊销旋钮，而不只是显存旋钮。

| 配置（MTP n_max3，`-c 4096 -ctk/-ctv q8_0 -ncmoe 28`，prompt ≈ 1.2k token） | PP t/s | TG t/s | PPL |
|---|---:|---:|---:|
| `-b 512 -ub 512`（旧推荐） | 234.5 | 27.0 | 6.8903 |
| `-b 4096 -ub 4096`（新推荐，长 prompt） | **374.3** | 25.7 | 6.8818（-0.12%，过门） |

非 MTP llama-bench（`-ncmoe 28`，`-fa 1`）：pp2048 在 ub512 / ub2048 下为 216 / 428 t/s；pp4096 在 ub1024 / 2048 / 4096 下为 273 / 347 / 421 t/s。iGPU（Vulkan0，UMA，无上传）pp2048 在 ub512 与 ub2048 下都约 140 t/s，与 ub 无关，印证上述根因。

注意：
- ub 4096 下 `common_params_fit_impl` 报告 projected 8504 MiB > 可用 7378 MiB，但模型能加载并跑通；model buffer 与 ub512 相同（Vulkan1 6871.70 MiB / Vulkan_Host 10483.31 MiB），仅 compute buffer 从 576 增至 752 MiB。**尚未证明无 WDDM 换页**，长时间运行需要复核。
- TG 在 ub 4096 下约 -5%（单次测量，27.0 → 25.7）。因此：长 prompt / 批量 PP 场景用 `-b 4096 -ub 4096`；以对话 TG 为主的场景保留 `-ub 512`。
- PPL 在 ub 4096 下走 `n_seq=8` 的批处理路径，与 ub 512 不逐位相同，但仍在门限内。

推荐组合（8 GB + 39 GB RAM，长上下文对话）：

```
-ngl 99 -ncmoe 28 -dev Vulkan1 -t 8 -lm none -c 4096 -ctk q8_0 -ctv q8_0 \
  --spec-type draft-mtp --spec-draft-n-max 3
```

质量：PPL 在 `-ncmoe 41 / 29 / 28` 三种放置下都是 **6.8903**（与基线逐位相同，专家放置只改变累加设备，不改变权重）。

**为什么这么快**：每层专家权重 ≈375 MiB。放在 CPU 时，每步要读 ~2.09 GB 专家权重（~40–45 ms），且每层都要 GPU(attn+router) → CPU(MoE) → GPU 乒乓一次；放在显存时读的是 224 GB/s 的 GDDR6，单层 MoE 从 ~1.25 ms 降到 ~0.1 ms，同时少一次往返。`-ncmoe` 每降 1 = 一层搬上 GPU，实测 +1.2–1.5 t/s，直到显存耗尽后断崖式下跌（权重被反复换入换出）。

显存账（`-lv 4` 的 `load_tensors` 输出，`-c 2048` f16 KV）：`-ncmoe 41` 时 Vulkan1 model buffer = 1962 MiB / Vulkan_Host = 15393 MiB；`-ncmoe 28` 时 Vulkan1 = 6872 MiB / Vulkan_Host = 10483 MiB。即 13 层专家（≈4.9 GiB）搬上显卡后还剩 ~1.3 GiB 给 KV 与 compute buffer——这就是 8 GB 卡上的实际上限，也是把推荐配置配成 `-c 4096` + q8_0 KV 的原因（KV 减半腾出的显存直接换成更多 GPU 专家层）。

## 2. 已实现（本轮代码）

### P0-1 投机解码时自动禁用 MoE 专家缓存（已完成）

- **代码**：`common/common.h:432` 新增 `common_params_speculative::disables_moe_cache()`（spec types 含 `COMMON_SPECULATIVE_TYPE_DRAFT_MTP`）；`common/common.cpp:1786-1791` 在 `common_context_params_to_llama()` 里当 `moe_cache_size > 0` 且投机启用 MTP 时告警并置 0（同时清 `moe_cache_cpu_share`）。
- **根因**：MTP 的 target 上下文只跑 4-token verify、从不单 token decode，缓存对它永远无益；而 4096 MiB 缓存仍然分配，挤掉本该装 GPU 专家层的显存。
- **实测**（`-ncmoe 41`，MTP n_max3，128 token）：无 cache 19.9 → 加 `--moe-cache-mib 4096` 旧行为 18.1；本轮把 caching gate 改成"按 max_batch 关"时反而更糟 12.8（缓存白占显存 + no-cache 路径要每 split 一份 ~427 MB 专家副本），最终定为**整体禁用**：告警 + 19.9，等于无 cache 基线。
- `src/llama-moe-cache.cpp:376-378` 默认 `max_batch` 恢复 32，保留 `LLAMA_MOE_CACHE_MAX_BATCH` 环境变量供实验。

### P0-2 CPU IQ4_XS 专家 16×1 重排 + AVX2 gemv（已实现，实测中性，默认关闭）

新增约 280 行，全部在现有 repack 框架内、数值与 stock `vec_dot` 完全一致：

| 文件 | 内容 |
|---|---|
| `ggml/src/ggml-cpu/repack.h` | `block_iq4_xsx16`（2176 B = 16×`block_iq4_xs`，满足 repack buffer 的等长约束）、4 个函数声明 |
| `ggml/src/ggml-cpu/repack.cpp:1663+` | `ggml_gemv_iq4_xs_16x1_q8_0(_generic)`、AVX2 版 `_avx2`（LUT shuffle + i16 累加 + 子块 scale）、gemm 包装、`make_block_iq4_xsx16`、`repack_iq4_xs_to_iq4_xs_16_bl`、`repack/gemv/gemm` 模板特化、`ggml_quantize_mat_t<1,Q8_0>` 特化 |
| `ggml/src/ggml-cpu/repack.cpp:4970+` | 注册表 `IQ4_XS` 分支（AVX2 + 3 维 + `name` 含 `exps` + `ne[0]%256==0` + `ne[1]%16==0`） |
| `src/llama-model-loader.cpp:1335-1350` | CPU-override 且 `op==MUL_MAT_ID` 时跳过 pinned host buffer（否则专家权重永远落在 `Vulkan_Host`，repack 永不被选中），由 `LLAMA_MOE_CPU_REPACK` 开启；另有 `LLAMA_MOE_CPU_PLAIN`（专家权重放普通可分页 CPU 内存）用于对照 |

**实测**（640 token prompt、`-n 128`、temp 0、seed 1234、`-ncmoe 41`）：

| 指标 | 默认（pinned host，stock `vec_dot`） | repack 开（本 kernel） |
|---|---:|---:|
| pp t/s，非 MTP | 136.18 | 92.50（-32%，批量走了逐 token gemv） |
| tg t/s，非 MTP | 14.96 | 14.12 |
| tg t/s，MTP n_max3 | 23.2 | 21.5（-7%，acceptance 与默认路径逐位一致） |
| PPL | 6.8903 | 6.8808（-0.14%，容差内；差异来自累加顺序） |

- **结论**：CPU 专家路径是**内存带宽受限**，不是指令受限。每轮读 ~2.09 GB 专家权重，40–45 ms 即 46–52 GB/s（双通道 DDR5 理论 76.8 GB/s 的 ~65%），实测 stock `vec_dot` 已达 218 GFLOPS 而 q4_K 上限 473 GFLOPS —— 换内核对端到端没有帮助，反而因为 16×1 布局只有逐 token gemv、丢了批量路径而更慢。默认关闭；`LLAMA_MOE_CPU_REPACK=1` 可复现上表。
- **验证中抓到并修掉一个真实 bug**：第一版 AVX2 核用 int16 累加（误以为 `kvalues_iq4nl` 是 -8..7 的 4 bit code，实际是 ±127 的 int8 电平），32 个乘积求和溢出 → PPL 7.8953。改成"乘积留 int16、立即展宽到 int32 再累加"后 PPL 6.8808。**教训：kernel 类改动必须用 PPL/bit-exact 校验，光看"跑得通、速度没变"会把静默错误当成功**。
- 附带排除两个假设：(a) `LLAMA_MOE_CPU_PLAIN=1`（无 pinned、无每步拷贝）tg 21.07 vs 21.47、pp 121.6 vs 118.4 → **每步专家拷贝不是瓶颈**；(b) 强制 tiled 核处理 decode 批次（`GGML_CPU_TILED_MM_FORCE=1`）tg 7.6 vs 14.5，更慢。

### 新增工具：`-ncmoe` 扫描

`scripts/bench/bench_moe.py --only ncmoe --ncmoe-values 41,38,35,32,29,27,26`：用 MTP 配置逐个跑 `-ncmoe`，输出 gen t/s 与 GPU 专家权重占用，自动标出最优值和溢出点（结果写入 `build/bench-results/<stamp>/results.md` 的
"Tuned expert placement" 表）。**注意**：脚本 `run_cli_matrix` 的 `-cmoe` 会把所有专家钉回 CPU 并覆盖 `-ncmoe`（实测 `-ncmoe 29`：不加 `-cmoe` 28.6 t/s，加 `-cmoe` 21.3 t/s），所以扫描步骤不带 `-cmoe`。

### 诊断插桩（env 门控，默认零开销）

- `LLAMA_EXPERT_TRACE=1`：`src/llama-context.cpp` 的 `sched_copy_experts` 累计调用/同步次数、ids 回读耗时、专家上传字节。
- `GGML_CPU_MOE_TRACE=1`：`ggml/src/ggml-cpu/ggml-cpu.c` 的 `MUL_MAT_ID` 计时（每 100 次打印均值）。
- `GGML_CPU_PERF_LOGGER=1`：CPU 后端每 op 累计耗时（`ggml_cpu_perf_logger_graph_start/end`，每 20 个 graph 打印一次）。
- `GGML_SCHED_TRACE=1`：调度器每个 graph 的 sync / copies / submit 三段耗时与各后端 submit 时间；`GGML_SCHED_TRACE_L2=1` 再打印每一次输入拷贝的张量名、字节数与耗时（下面 §3 的数据就是它给的）。
- `GGML_VK_PERF_LOGGER=1`：Vulkan 每 op / 每 split 的 GPU 时间（已有）。

## 3. 每轮时间构成（MTP，调度器实测）

`GGML_SCHED_TRACE` 实测（`-p Hello -n 64 -st -c 4096 -ctk/-ctv q8_0 --temp 0 --top-k 1 --seed 1234 --spec-type draft-mtp --spec-draft-n-max 3 -ngl 99 -dev Vulkan1 -t 8 -lm none`）：

| 配置 | splits/轮 | sync | copies | GPU submit | CPU submit | 合计/轮 | gen |
|---|---:|---:|---:|---:|---:|---:|---:|
| `-ncmoe41`（全部专家留 host） | 82 | 0.01 ms | 35.2 ms | 7.5 ms | 75.8 ms | 118 ms | 23.6 t/s |
| `-ncmoe28`（§1 推荐） | 58 | 0.01 ms | 24.4 ms | 6.8 ms | 53–56 ms | 84 ms | 30.9–31.7 t/s |

- **sync 仅 0.01 ms/轮**：调度器跨后端的 event 同步可忽略；GPU 计算完全异步、被 CPU 时间掩盖（末尾一次性 sync），所以 GPU 不是瓶颈。
- **CPU 后端耗时 95% 是专家 matmul**：`GGML_CPU_PERF_LOGGER` 一次运行 `MUL_MAT_ID` 1093 ms / 总 1154 ms，`GET_ROWS`+`GLU` 合计 < 3 ms。
- **copies ≈ 24 ms/轮（29%）**。逐拷贝拆开（`GGML_SCHED_TRACE_L2`）——每个 CPU-MoE 层固定三笔：

| 拷贝 | 张量 | 字节 | 单次耗时 |
|---|---|---:|---:|
| `Vulkan1 → CPU` | `attn_post_norm-N (reshaped)`（MoE 输入 h） | 24 KB | **≈ 690 µs** |
| `Vulkan1 → CPU` | `ffn_moe_topk-N`（真实 ids + 权重） | 2.1 KB | ≈ 125 µs |
| `Vulkan_Host → Vulkan1` | `ffn_moe_down-N`（MoE 输出 dst） | 192 KB | ≈ 40 µs |

  24 KB 要 690 µs —— 那不是搬运，是**等 GPU 把本层 attention+router 算完的流水线排空**；即 GPU→CPU 乒乓的固定成本约 0.85 ms/层（round 里 16 个 CPU-MoE 层实例：verify 图 13 个 + 3 个 draft 图各 1 个）。

## 4. 未实现项：方案、风险与判定

### P0-3 预测式路由（已实测否决）

设想是"用上一步的 ids 预测让 CPU 先把 MoE 算起来，GPU router 算完再批量比对、错层重算"，目标是吃掉旧版 §3 里那块"同步/调度"开销。实测把这条路堵死了：

1. **decode 根本没有专家上传，也没有 ids 同步**：`LLAMA_EXPERT_TRACE` 在 `-p Hello -n 64`（MTP 与非 MTP）下**一次都不触发**——专家权重常驻 `Vulkan_Host` pinned 内存，decode 的 MoE 直接在 CPU 上读它；`sched_copy_experts` 只在 pp（大 batch）被调用（640 token prompt：200 次调用、13.3 ms/次、上传 11076 MiB、ids 回读只占 0.198 ms/次）。**没有可预取的东西**。
2. **可省的 stall 只有 0.01 ms/轮**；每层那 690 µs 的 `attn_post_norm` 读取是"等 GPU 算完本层"，预测 ids 省不掉——CPU 必须等真实残差，等真实残差就是等 GPU。
3. 唯一还能省的是 `ffn_moe_topk` 的 125 µs/层（≈ 5 ms/轮 ≈ 6%），代价是 CPU 影子计算 + 错层重算（错一层重算该层 MoE ≈ 1.7 ms，错层率 >30% 就倒亏）；layer 间严格串行还意味着"预取"必须整段重排静态图（ggml 图不可条件化），风险/收益比极差。
4. 结论：**不做**。它瞄的开销在这个 fork 的专家放置方式下不存在。

### P0-4 整段 MoE 子图下沉 CPU（已实现，实测净负，默认关闭）

目标：让 CPU 在一个 split 里跑完 router → softmax → top-k → 专家 → 加权和，省掉每层 `ffn_moe_topk` 的 GPU→CPU 回读（≈125 µs/层）和一个 split 边界。

实现（约 30 行，全部 env 门控）：

| 文件 | 内容 |
|---|---|
| `common/common.h:436-450` | `LLM_FFN_ROUTER_REGEX = "\\.ffn_gate_inp\\.weight"` + `llm_moe_cpu_router_enabled()`（`LLAMA_MOE_CPU_ROUTER=1` 才开，默认关） |
| `common/arg.cpp`（`-cmoe` / `-ncmoe` 两个 lambda） | 在专家 override 之后，把同样层数的 router 权重一起 override 到 host（`LLM_FFN_ROUTER_REGEX`）；带 `.weight` 后缀以避开同前缀的 `ffn_gate_inp_shexp` |
| `src/llama-graph.cpp:2360-2382` | `host_router` 成立时，把 MoE 输入 reshape 成专家用的 3D 视图后再喂 router，router 输出再 reshape 回 2D（连续结果，免费视图） |
| `src/llama-graph.cpp:2519` | 专家入参复用同一 3D 视图（原来是这里才 reshape）；避免调度器为同一激活拷两份 |

**为什么需要"单视图"**：不改时调度器会看到同一个 `attn_post_norm-N` 的 2D 张量（router 的 src1）和 3D 视图（`MUL_MAT_ID` 的 src1），对同一 split 的两个 input 各拷一份、不去重 → 每层多 122 µs（`GGML_SCHED_TRACE_L2` 里表现为 `attn_post_norm-N` 690 µs + `attn_post_norm-N (reshaped)` 122 µs）。改成单视图后 copies 24.7 → 21.6 ms/round。

**实测**（`-ncmoe 28` 与 `-ncmoe 41`，`-c 4096` + q8_0 KV，MTP n_max3，`-n 96`，同 build 交替各跑 2 次）：

| 配置 | router 在 GPU（默认） | router 在 CPU（本改动） |
|---|---:|---:|
| `-ncmoe 28` gen t/s | **32.0 / 32.0** | 31.0 / 31.0（-3.1%） |
| `-ncmoe 41` gen t/s | **23.9 / 23.9** | 23.4 / 23.5（-1.9%） |
| PPL（12 chunks） | 6.8903 | 6.8815（-0.13%，容差内） |

调度器 10-graph 汇总（`-ncmoe28`）：copies 151.9 → 130.3 ms（省掉 ids 回读 1.08 ms/graph），但 CPU submit 333.8 → 358.9 ms（+1.38 ms/graph）→ **净亏**。原因：router 链在 CPU 上多出 9 个小算子（`mul_mat` / `softmax` / `argsort_top_k` / `get_rows`×2 / `sum_rows` / `clamp` / `div` / `mul`），每个在 CPU 上约 5 µs 固定开销 ≈ 45 µs/层，大于省下的 125 µs 回读里真正落在关键路径上的部分。`GGML_SCHED_DEBUG=2` 确认整条 MoE 链确实都进了同一个 CPU split（从 `#2826 MUL_MAT ← blk.27.ffn_gate_inp.weight [CPU]` 一直到 `MUL_MAT_ID down`），但聚合链（`MUL ffn_moe_weighted` + 7×`ADD`）被调度器 pass2 的 "expand gpu up" 从下一层 GPU 节点反向吞回 Vulkan1，仍要回拷 `ffn_moe_down (64 KB)`。

**结论**：结构上 split 合并成功、ids 回读消失，但省的拷贝被 CPU 小算子开销抵消，端到端 -2~-3%。**默认关闭**（`LLAMA_MOE_CPU_ROUTER=1` 可复现），单视图修复保留（它让 copies 少 3 ms/round，也是这条路径做对的前提）。另测得 `-ub 512→32` 只能把 Vulkan1 compute buffer 从 374 降到 348 MiB（Vulkan_Host 20→1.25 MiB），**不足以再塞一层专家（≈375 MiB）**，所以"缩 ubatch 腾显存换更多 GPU 层"这条路也无效。把聚合链（`MUL ffn_moe_weighted` + 7×`ADD`）也用 `ggml_backend_sched_set_tensor_backend` 钉在 CPU 估计还能再省 ~1%（回拷 64 KB → 24 KB），不足以把 -3% 翻正，未做。

### 真正剩下的三个大头（按 §3 实测排序，作为后续优先级）

| 项 | 量级（`-ncmoe28`） | 判定与可行改法 |
|---|---:|---|
| CPU 专家 matmul | 53 ms/轮（63%） | 已在 kernel/带宽效率上限（实测 218 GFLOPS；IQ4_XS 16×1 repack 只打平，见 P0-2）。除非给 `iq3_s/q3_K/q4_K/q6_K` 也写重排 kernel——模型是 dynamic 混合量化，15 GB 专家里只有 5.3 GB 是 IQ4_XS |
| GPU↔CPU 小张量乒乓 | 24 ms/轮（29%） | 每层 0.85 ms。① 整段 MoE 子图下沉 CPU：**已实现并实测净负 -2~-3%**（见 P0-4，省 125 µs 回读但多付 45 µs/层的 CPU 小算子开销）；② 让 MoE 输入/输出激活常驻 host-visible buffer，把拷贝退化成 memcpy：估 ~15% 但需改调度器分配逻辑，风险高 |
| GPU 计算 + 提交 | 7 ms/轮（8%） | 已接近带宽上限（大 matvec ~200 GB/s ≈ 理论 224 GB/s 的 91%），无空间 |

### P1-4 verify weights-mul 融合（放弃：需要改 shader + push constant，收益 <1%）

`ggml_vk_mul_mat_id` 的 scale 融合要求 `scale` 2-D 且 `ne[2]==1`（`ggml-vulkan.cpp:14869-14899`），decode 的 `[1,8,1]` 命中、verify 的 `[1,8,4]` 不命中。shader 侧 `mul_mat_vec_base.glsl:111-114` 用 `data_fuse0[expert_i0]` 只按专家索引取值，**不支持逐 token scale**；dispatch 循环按 token 逐个提交（`ggml-vulkan.cpp:8836-8853`），理论上可按 token 传 subbuffer 偏移，但 8 专家 × 4 B = 32 B 小于 `minStorageBufferOffsetAlignment`（通常 64/256 B）。正规做法是加 push constant 步长并改 shader，预估收益仅 0.5–1 ms/轮（<1%），不做。

### P1-5 MoE 聚合 7×ADD → 归约融合（未做：需要新 op）

聚合是 `weights mul` + 8×`ggml_view_2d` + 7×`ggml_add` 串链（`src/llama-graph.cpp:2697-2725`），Vulkan 现有融合（`MMID+ADD_ID+MUL`，`ggml-vulkan.cpp:14901-14951`）不匹配这种形状。真正融合要新增一个 reduce 类算子（CPU + Vulkan 双后端）或一次多 slot 原子累加 epilogue shader，加上 `tests/fusion --record/--check` 守护。按 §3 的 per-op 预算估算，7 个小 dispatch ≈ 0.15 ms/层 × 40 ≈ 6 ms/轮（~4%），扣除实现与回归成本后优先级低于 §1 的放置优化。

### P1-6 moe-cache 层组预算（降级：MTP 下缓存已整体禁用，收益场景消失）

`n_slots < n_expert_used` 时整组放弃（`src/llama-moe-cache.cpp:512-515`）在单 token decode 下是硬约束：单 token 必须同时驻留 8 个专家 slot，少于 8 无法缓存。P0-1 之后缓存的适用场景只剩非投机 decode（4096 MiB → +4%），继续优化它的 ROI 低于其他项。

### P1-7 verify 采样后端化（未做：~0.5–1 ms/轮）

verify 采样仍在 host 侧全词表回读（`src/llama-context.cpp:4661-4666`），draft 已有 backend sampler 链（`common/speculative.cpp:1874-1886`）可照搬。收益 <1%，列入后续。

### P2（保持不变，均为配置级或长上下文收益）

- **KV q8_0**：与 f16 同速，省一半 KV 显存 —— **本轮已把它作为 §1 推荐配置的一部分**（换来更多 GPU 专家层，间接提速，见上表 `-c 4096` q8 KV 那一列）。
- **prefetch 扩 WEIGHTS**、**Vulkan FA `kv_rows`**（>16K ctx 才有意义）、**管线参数微调**（`matmul_id_subgroup_iq4_xs_q8_1` 的 split_k、`mul_mat_vec_max_cols` 阈值）、**draft 跑 iGPU**：作测量驱动的后续项。
- **已实测否决**：专家放 iGPU（`-dev Vulkan1,Vulkan0 -ot "blk\.\d+\.ffn_(gate_up|down)_exps=Vulkan0"` → pp 85.8 / tg 10.1，远差于 CPU 复制的 142/16.1）。

## 5. 复现与验收

```
# 质量门（本轮三条配置 + 调优后的放置都跑了）
python scripts/bench/bench_moe.py --only ppl                 # PPL 6.8903 PASS
llama-perplexity ... -ngl 99 -ncmoe 28 -dev Vulkan1          # 6.8903（放置无关）

# 专家放置扫描（本轮新增）
python scripts/bench/bench_moe.py --only ncmoe --ncmoe-values 41,36,33,30,28,26 --runs 1

# 性能对比
python scripts/bench/bench_moe.py --quick --only bench,mtp
```

- PPL 门限 6.8903 ±0.5%（脚本内 `quality_gate`，基线 `scripts/bench/baseline.json` 缺失时只做 cache-vs-split 对比）。
- 融合类改动需 `tests/fusion --record` 后 `--check`（NMSE ≤1e-4）。
- 本轮所有代码改动默认行为与上游一致（新 kernel 走 env 开关），因此基线数字可直接对比。

## 6. 已知反模式（勿做）

- `-t16`：SMT 与 expert 核竞争，tg 4.20 vs 8 线程 8.14；8 线程是最优点（4→8 线程 +36%）。
- 默认 mmap 载入专家：68 pp / 12.3 tg，远差于 pinned（136/14.9）。
- `--moe-cache-mib` 与 MTP 同开：负收益（本轮已自动禁用，配置里留着只会得到一条告警）。
- **`-cmoe` 与 `-ncmoe` 同开**：`-cmoe` 把全部专家钉回 CPU 并覆盖 `-ncmoe`（实测 `-ncmoe 29`：28.6 → 21.3 t/s）。想要"部分层上 GPU"就只用 `-ncmoe N`。
- 把 `-ncmoe` 调得过小：显存溢出后权重反复换入换出，比全部放 CPU 还慢（26 层：19.9，24 层：18.9）。
- `--moe-cache-cpu-share`：pinned 上传已满速，无效。
- MTP `n_max 4`（13.6）与 `n_max 2`（15.0），3 最优。

## 7. PP 上传路径优化（2026-11-25 第三轮）

目标维度新增 PP / 显存 / 功耗（见 memory 与 CLAUDE.md）。基线（build 5f98e06ea，模型移至 `F:\LLM\Qwen3.6-35B-A3B\`）：
`pp2048 -ub2048 -fa1 -ncmoe28` = **398–422 t/s**（docs 的 428 可复现；此前测到的 180 是 iGPU 实验扰乱页缓存后的瞬态伪影，`-t 1` 与 `-t 8` 同为 ~405 证明 PP 时 CPU 空转、全部专家 matmul 被 offload 到 GPU）。

### 7.1 瓶颈定位（探针 `tools/bw/vk_bw.exe` + `GGML_SCHED_TRACE`）

- 每 pass 上传 ~10–17 GiB 专家（大 ubatch 下 256 个专家全命中），占单 pass 的 ~81%。
- 裸 H2D DMA = **13.2 GB/s**（64 KiB 小块同速）；应用内只有 **4.3 GB/s**。差距全是软件：
  1. 专家权重在普通 CPU 内存（非 pinned），`tensor_set_async` 走 staging fallback：`memcpy 进单块 sync_staging + copyBuffer + **每拷贝一次 `ggml_vk_synchronize`（全设备排空）**`，~80 拷贝/pass 完全串行。
  2. `sched_copy_input`（ggml-backend.cpp）在**每次输入拷贝前还有一次全设备同步**（events 未启用时）。
- memcpy 可换页 RAM → 映射 BAR = 14.8 GB/s、BAR 读回 = 0.2 GB/s（不可用）；dGPU 的 host-visible 类型在系统内存堆（23.7 GiB）上，staging **零显存成本**。
- PP 时 `-ncmoe 28/41` 差距 ~10%（447 vs ~364–400），两者同为上传受限。

### 7.2 已实现（默认启用，数值已过 PPL 门）

| 改动 | 文件 | 实测 |
|---|---|---|
| 异步上传 ring：2 槽系统内存 staging + timeline 保序（等本槽上次 DMA → eager memcpy → 记 DMA → 异步 flush+signal），memcpy 流 ~13 GB/s | `ggml-vulkan.cpp`、`ggml-vulkan-types.h` | memcpy 段 12.4–13 GB/s（原 4.3） |
| 大 batch 整层上传：`ids->ne[0]*ne[1] >= LLAMA_MOE_ALL_USED_MIN(默认4)*n_expert` 时跳过 ids 回读+每层同步（优惠券收集：错漏 <2% 字节；decode 4-token 批 32 选择不触发） | `llama-context.cpp` | 消掉 28 次/pass 的每层排空 |
| `LLAMA_MOE_CACHE_MAX_BATCH`、`LLAMA_MOE_ALL_USED_MIN`、`GGML_VK_DISABLE_UPLOAD_RING` 环境开关 | 同上 | 诊断/回退用 |

**pp2048 -ncmoe28：398–422 → 447.6（-lm none）/ 461.4（mmap+mlock），+8~13%**；TG（MTP）30.4 t/s 无回归；PPL 三配置 6.8903/6.8903/6.8902 全 PASS。

### 7.3 已实测否决 / 教训

- **调度器每拷贝同步（`sched_copy_input`）不能改成"每 graph 一次"**：实测 ppl 全 NaN（数值损坏）。原因未完全定位，最可能是 graph 内 WAR——拷贝区域按 `(输入, 后端, cur_copy)` 索引，同一输入张量被多个 split 使用（或以不同视图出现）时共享同一区域，前一个 split 的 compute 还在读时下一个 split 的拷贝覆写它；每拷贝同步恰好挡住。`ggml_vk_synchronize` 的 fence 覆盖（空 batch + timeline）在分析中看似完备但实测不足。**代码里已留警告注释；移除该同步必须有事件级插桩证明。**
- **WDDM 上 DMA 与 matmul 并发互相干扰**：移除每 split 排空后（p512）DMA 掉到 ~3 GB/s（pp 136 t/s，比基线还差），而"DMA 突发独占 → 排空 → compute"串行结构反而总量更优（p512 303 t/s，+29%）。大 prompt（pp2048）并发版能到 736 t/s 但因上一条不安全，数字作废。
- iGPU 承担专家 matmul（`-dev Vulkan1,Vulkan0 -ot ...=Vulkan0`）：9.3–9.4 t/s，三设备调度下 op 归属混乱（单轮 58.9 ms 记录含全部注意力 op），维持否决。

### 7.4 下一步（按预期收益排序）

1. ~~**事件化的按输入拷贝同步**~~ —— **已完成，见 §7.5**（pp2048 447.6 → 537–541）。
2. **大拷贝区双缓冲**：目前专家拷贝区在 galloc 里被逐层复用，DMA(层 j) 的 WAR 事件等待必须等 compute(层 j-1) 读完同一区域 → 逐层串行。为大的 host-weight 拷贝做 2 槽轮转（n_copies 语义但只作用于大拷贝，约 +375–750 MiB 显存），让 DMA(j) 与 compute(j-1) 真重叠，预估 pp 700+；需重算 -ncmoe 显存账。
3. TG 侧：CPU 专家 matmul 带宽（46 → 65 GB/s，kernel/预取），仍是 TG 最大单项（~53 ms/轮）。
4. 混合量化（CPU 层 IQ3 / GPU 层 Q4）：PP 上传字节 -25% 且 TG RAM 读字节 -25%；需原始权重或接受双重量化 + PPL 门判定。
5. 功耗测量手段（LibreHardwareMonitor 或 CPU 占用代理）——四维目标之一，尚无数据。

### 7.5 事件化拷贝同步（2026-11-25 第四轮，已完成）

**根因修正**：§7.3 里"每拷贝同步不能删"的顺序依赖最可能不是 WAR 而是 **RAW**——split j 的输入拷贝必须等生产者 split j-1（或上一 graph）算完；改成"每 graph 一次同步"恰好破坏了 graph 内的 RAW，故 PPL NaN。事件等待（timeline 信号插入设备队列、host 不阻塞）同时覆盖 RAW 与 WAR，且不需要双缓冲拷贝区，是删全设备同步的安全替代。

**实现**（`ggml-backend.cpp`，默认开启，`GGML_SCHED_EVENTS=0` 回退）：
- `ggml_backend_sched_new` 为所有后端创建 events，但 `n_copies` 保持 1——不给 375 MiB 级专家拷贝开 4 份 galloc 区域（`parallel=true` 会那样做，显存不够）。CPU 后端无 event 支持，events 为 NULL，自然保持旧路径。
- `split_graph` 末尾按图内容判定 `use_events`：图中存在 host-weight 且需拷贝的输入（即专家上传图，PP 的特征）才启用。decode 图没有这类拷贝，走旧路径，避免每 split 的 event record 强制提交+信号开销。
- `copy_input` 的 4 处同步点（FLAG_INPUT / WAR 等待 / cpy fallback / 无输入 split）与 split 事件 record 全部由 `use_events` 门控；`use_events=false` 时与旧代码逐位一致。

**实测**（`-ncmoe 28`，pp2048 `-b 2048 -ub 2048 -fa 1`，TG 用 MTP n_max3 `-n 96` 配对）：

| 状态 | pp2048 t/s | TG (MTP) | PPL |
|---|---:|---:|---:|
| §7 基线（docs） | 398–422 | 30.4 | 6.8903 |
| ring + all-used（第三轮，task b5lp6cnub） | 447.6（默认）/ 461.4（mmap+mlock） | 30.4 | 6.8903 PASS |
| + 事件化（本轮） | **537.3 / 541.5**（两种载入模式同值） | 31.1–31.4（配对 3+3，无回归） | 6.8903 / 6.8903 / 6.8902 PASS |

- **无条件开 events 会让 TG -2~3%**（30.5→29.6，配对）：每个 split 的 `event_record` 强制提交一次 compute ctx + 时间线信号。按图内容门控后 TG 无回归、PP 收益不减——这是门控存在的理由。
- pp2048 单 pass 构成（`GGML_SCHED_TRACE`，事件开启）：copies 2882 ms / 3814 ms ≈ **76%**，submit 17 ms，sync 1.5 ms。上传并发吞吐 ~4.2 GB/s（裸 DMA 13.2 GB/s），WDDM 的 DMA/计算并发干扰仍在，但净收益为正（串行结构 447 vs 并发 537）。
- mlock 的 461 vs 447 差异消失（两者都 537–541）：上传不再被同步串行化后，页错误/锁页对上传路径的影响被掩盖。

