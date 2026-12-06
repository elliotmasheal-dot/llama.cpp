# VulkanLlama 优化记录（MoE / Vulkan / 小显存）

> 目标：高 PP / 高 TG / 低显存 / 低功耗。质量门：PPL 6.8903 ±0.5%（IQ4_XS 口径；换模型文件时对文件自身基线判定），`bench_moe.py --strict` 失败即 exit 1。
> 机器：Ryzen 7 6800HS(8C/16T) + RX 6700S 8GB(Vulkan1) + 680M iGPU(Vulkan0)；模型 Qwen3.6-35B-A3B（256 experts / top-8 / FFN 512 + shared / blk.40 MTP head）；TG 主口径文件 UD-Q4_K_XL/Q4H（21.0 GiB），小显存口径 UD-IQ4_XS（17.0 GiB）。
> 按需跳读：**§1 最佳配置 · §2 性能模型 · §3 各轮结果 · §4 否决与教训 · §5 开关速查 · §6 复现 · §7 下一步**

## 1. 最佳配置

> **自动模式（2026-12-01 起默认开启）**：`--auto-tune` 按模型/硬件/上下文自动推导下列参数（KV 量化、MTP 深度、draft head 副本、batch、pin、放置预算、CPU router）。只给 `-m` 和 `-c` 即可；显式参数优先，`--auto-tune off` 回到旧行为。规则与实测见 [auto-tune.md](auto-tune.md)。下列手调配置仍是校准基准。

**TG 优先（R6，UD-Q4_K_XL 文件，21.3 GiB）**：

```
-ngl 99 -ncmoe 30 -dev Vulkan1 -t 8 -lm none -c 4096 -ctk q8_0 -ctv q8_0 \
  --spec-type draft-mtp --spec-draft-n-max 3
```
TG(MTP) 短prompt **37.5–37.7 t/s**（真实prompt 28.4），pp2048 **655.8**，PPL **6.7566**（好于基线 6.8903）。`-ncmoe 29` 在 `-c 4096` 下溢出（TG 12.9）。
**R13 复测（2026-11-30，b5c938df2）**：`-ncmoe 30` 在当前构建已越过显存预算（Vulkan1 模型 7349/7378 MiB，另有 RS 回滚缓冲 251 MiB），server 实测 TG **20.7**（断崖）；短 ctx 用 **`-ncmoe 31`（TG 33.3，每轮 ~91 ms，与 R6 同速）**。t/s 低于 R6 的 37.5 来自 accept/mean-len（0.685/3.02 vs 0.85/3.53），不是每轮变慢。
注：Q4H 变体（head→q4_K，TG 39-40）已搁置——HEAD 重量化的质量损失不可逆，非必要不用；文件保留在 `F:\LLM\Qwen3.6-35B-A3B\` 备用。

**长 prompt / 大 ctx（R7，实际工况：10k prompt + `-c 16384`）**：

```
-ngl 99 -ncmoe 33 -dev Vulkan1 -t 8 -lm none -c 16384 -ctk q8_0 -ctv q8_0 \
  --spec-type draft-mtp --spec-draft-n-max 3 -ub 2048      # + LLAMA_MOE_CPU_ROUTER=1
```
10k prompt：PP **201.4**（基线 56.7，3.6×）、TG **27.9**（基线 4.9，**5.7×**，恢复到短prompt 水平）；短prompt 同配置 PP 217 / TG 27.8（无回归）；PPL **6.7502** PASS（−0.09% vs 6.7566）。
纯 PP 变体（去掉 `LLAMA_MOE_CPU_ROUTER=1`）：PP **238.2** / TG 20.3。`-ub 4096` 与 2048 持平（PP 已到管线瓶颈）。

**KV 量化的质量-收益（R10b，用户 2026-11-30 允许量化 KV，要求不损质量）**：

| KV | 256K 大小 | PPL c512 | PPL c4096 | 10k acceptance | 备注 |
|---|---:|---:|---:|---:|---|
| q8_0（默认） | 2720 MiB | 6.7618 | 6.7585 | 0.865 | 基线 |
| q5_1 | 2016 MiB | 6.7866 (+0.37%) | 6.7627 (+0.06%) | – | **过 0.5% 门槛**；但自动放置会踩显存悬崖，需配 `LLAMA_KV_HOST_MEM` |
| q4_0 | 1512 MiB | 6.7720 (+0.15%) | 6.7945 (+0.53%，临界) | **0.902** | TG 最好（可留显存，多放 1–2 层 GPU 专家） |

结论：q5_1 是"质量零风险"的压缩档，q4_0 在 10k 工况下反而提高 acceptance（0.90），c4096 处 PPL +0.53% 刚过门——若要严格守门，用 q5_1 或 q8/q4 混用不可行（Vulkan 后端不支持 q8 K + q4 V，实测崩溃）。

**长 prompt + 256K ctx（R9，10k prompt 实际工况）**：

```
-ngl 99 -ncmoe 38 -dev Vulkan1 -t 8 -lm none -c 262144 -ctk q8_0 -ctv q8_0 \
  --spec-type draft-mtp --spec-draft-n-max 3 -ub 4096 -b 4096    # + LLAMA_MOE_CPU_ROUTER=1
```
**PP 764.7 / TG 24.5**（R14 镜像修复后，acceptance 1.00，mean 3.94）——**PP 700+ 在 256K/10k 工况达成**（ub 4096 把上传按 token 摊薄 2×，并把 10k 的 pass 数从 5 降到 3，回避了 §7.0b 的每 pass 重打包）。**TG 优先（R15，TG 35+）**：

```
-ngl 99 -ncmoe 39 -dev Vulkan1 -t 8 -lm none -c 262144 -ctk q4_0 -ctv q4_0 \
  --spec-type draft-mtp --spec-draft-n-max 6 -ub 2048 -b 2048    # + LLAMA_MOE_CPU_ROUTER=1
```
**TG 36.0 / PP 654**（n=256，acceptance 218/218，mean 6.74；n=128 复测 35.4），PPL **6.7720（+0.23%，过 0.5% 门）**。机制：n_max 6 的 verify 批更大、compute buffer 更大，必须把一层专家退回 CPU（ncmoe 38→39）才不踩显存悬崖；CPU 专家链的增量（+1 层 ≈ +1.2 ms/轮）远小于 mean 3.94→6.74 的收益。n_max 5 + ncmoe 38 = 35.0–35.1（PP 527）；n_max 6 + ncmoe 40 = 34.8；n_max 7 = 24.3（塌陷）；n_max 6 + ncmoe 38 / ub 3072 / ub 4096 = device lost 或 32.8。**R10d 的“256K TG 上限 30.1”是 n_max 3 约束下的配置空间结论，不是物理上限**；TG 50（§7.0a）的结论不受影响。无 MTP 时 PP **710**（KV 自动 host-visible 2720 MiB，零显存）。`LLAMA_MOE_CPU_ROUTER=1` 在长 ctx 下 TG +13%。注意中 ctx（16–64K）+ 多 GPU 层时要按新的悬崖位置重扫 `-ncmoe`（16K 下 33 已越界，36 稳定；ub 4096 的 compute buffer 更大，需 -1~2 层）。

**TG 优先（R16，握手修复后重新定标）** — R16 把 GPU split → CPU split 的交接从"整后端同步 + 独立 transfer submit/fence"降到"同一提交里异步拷出 + 等一个 event"（见 §3 R16），每轮固定开销下降后最优 draft 深度随之变化，**n_max 从 6 退回 3~5**。R16 还把"MTP + greedy"下的目标侧采样自动放到 backend（accepted 序列逐位一致，`LLAMA_SPEC_NO_TARGET_BACKEND_SAMPLING=1` 可回退）：去掉每轮 6 行全词表 logits 回拷与 CPU 采样，短 ctx **+3%**（40.8/41.2 → 42.2/42.4），256K **+2.5%**（28.1/28.3 → 28.9/28.9）。

```
# 256K ctx / 10k prompt（实测 TG 27.8–28.5，PP 650–657，mean 3.27）
-ngl 99 -ncmoe 38 -dev Vulkan1 -t 8 -lm none -c 262144 -ctk q4_0 -ctv q4_0 \
  --spec-type draft-mtp --spec-draft-n-max 3 -ub 2048 -b 2048    # + LLAMA_MOE_CPU_ROUTER=1
# 短 ctx / 交互（实测 TG 40.9–41.8，mean 5.1）
-ngl 99 -ncmoe 31 -dev Vulkan1 -t 8 -lm none -c 4096 -ctk q8_0 -ctv q8_0 \
  --spec-type draft-mtp --spec-draft-n-max 5 -ub 512 -b 512      # + LLAMA_MOE_CPU_ROUTER=1
```
n_max 6+（R15 的口径）在修后仍会因 verify 行数（CPU 专家并集）增长而变慢：256K n_max 5/6 = 24.9/22.9，短 ctx n_max 6 = 25.3（verify compute buffer 变大还踩显存悬崖，需 ncmoe 33 才为 39.5）。**TG 数值随 acceptance/mean 波动极大（同一配置 3.27 vs 6.74 mean → 27.9 vs 36 t/s），报告必须带 mean len。**

**高 acceptance 内容下的实测上限（R16 收尾，n=256 持续）**：用可预测内容（"Continue the digit sequence exactly…"）把 acceptance 推到 0.82–0.96，短 ctx `-ncmoe 31 --spec-draft-n-max 7 -ub 128` → **TG 45.9**（mean 6.89），`n_max 6` → 45.2（mean 5.93），`n_max 8` → 39.3；256K/10k `n_max 6 -ncmoe 39` → **39.8**（mean 6.05）。n=128 的短窗口里 `n_max 6` 曾到 **51.8**（mean 6.68，前 ~112 token 模型仍在循环），但 n=256 时内容离开循环、acceptance 落到 0.73，回到 41。→ **TG 50 只在 n=128 的短暂窗口出现，不是可持续读数**；按 R15 的 n=256 口径，本机高 acceptance 内容的最好值 45.9（短）/ 39.8（256K）。要让 50 持续，需要在 mean ~6.9 时把一轮从 150 ms 压到 138 ms（8%），这 12 ms 全在剩余边界/尾部开销里，而执行器方向已被实测否决。**R17 更正**：这 12 ms 里有 ~8 ms 不是边界开销，而是 draft head 的 Q8 GEMV（每步 2.45–2.63 ms × 5–7 步）；换成 draft 专用的 Q4_0 副本（每步 1.3 ms）后，短 ctx 的 50 在 n=256 持续成立（**52.3–52.9**，见下节与 §7.0c），256K 的 42.8 下界不受影响（draft 只占 ~8 ms）。

**TG 优先（R17，draft head 量化）— 短 ctx 高 acceptance 内容下 TG 52+**：MTP 的 draft LM head 就是 target 的 `output.weight`（Q8_0，540.3 MB），每个 draft step 一次 GEMV 要 **2.45–2.63 ms**（~210 GB/s，带宽打满），是 draft 成本的主体。R17 为 draft 单独建一份 **Q4_0 副本**（272.8 MiB，上下文初始化时由 q8_0 分块重量化，约 1.2 s）：draft step 降到 **1.30–1.35 ms**，target verify 仍用原 Q8 head 逐 token 校验 → **greedy 输出逐位一致**（n=384 实测），PPL 不受影响。代价是显存：副本要和 delta-net 回滚快照（RS = n_max 份，n_max 7 时 502 MiB）以及 256K 的 KV 抢显存，**放置需随之下移 1–2 层 host 专家**（短 ctx `-ncmoe 31 → 33`，256K `38 → 39`）；放不下时（例：短 ctx `-ncmoe 31`、256K `-ncmoe 38`）副本会把 KV/专家拷贝挤出设备内存，PP 和 TG 一起塌，因此创建前有保守余量检查（见 §7.0c）。draft 变便宜后最优深度也变浅（见下）。

```
# 短 ctx / 交互（n=256 实测 TG 52.3–53.0，mean ~5.1；完全可预测的重复内容 59.2（无副本 55.9）；PP2048 648.5，与 -ncmoe 31 相同）
LLAMA_SPEC_DRAFT_HEAD_QUANT=q4_0 LLAMA_MOE_CPU_ROUTER=1 \
llama-cli -ngl 99 -ncmoe 33 -dev Vulkan1 -t 8 -lm none -c 4096 -ctk q8_0 -ctv q8_0 \
  --spec-type draft-mtp --spec-draft-n-max 5 -ub 512
# 256K ctx / 10k prompt（n_max 3：TG 31.7、PP 659.9；n_max 6：TG 24.7、PP 658.9）
LLAMA_SPEC_DRAFT_HEAD_QUANT=q4_0 LLAMA_MOE_CPU_ROUTER=1 \
llama-cli -ngl 99 -ncmoe 39 -dev Vulkan1 -t 8 -lm none -c 262144 -ctk q4_0 -ctv q4_0 \
  --spec-type draft-mtp --spec-draft-n-max 3 -ub 2048 -b 2048 -f prompt-10k.txt
```
对照（同会话交错 A/B，同一内容 n=256）：短 ctx `n_max 5/ncmoe 33` 无副本 **48.9/49.4** vs 有副本 **52.3/52.5**；`n_max 7/ncmoe 33` 无副本 47.2–48.7 vs **49.0–51.5**；256K `n_max 3/ncmoe 38` 无副本 PP 654.7/TG 30.8 vs `n_max 3/ncmoe 39` 有副本 PP 659.9/TG 31.7。**draft head 越便宜、verify 行的成本占比越高，最优 n_max 下移（短 ctx 7 → 5）**：n_max 5/6/7 = 52.4/49.0/49.5（有副本，ncmoe 33）。n_max 还决定 RS 回滚快照的大小（n_max 5 时 359 MiB，7 时 502 MiB），越浅留下的显存越多。PPL **6.7566/6.7566/6.7451 逐位一致**。

**小显存（IQ4_XS 文件，17.0 GiB）**：

```
-ngl 99 -ncmoe 28 -dev Vulkan1 -t 8 -lm none -c 4096 -ctk q8_0 -ctv q8_0 \
  --spec-type draft-mtp --spec-draft-n-max 3
```
pp2048 **672–676 t/s**，TG(MTP) 短prompt **~31 t/s**（真实prompt 22.9），PPL 6.8903（与基线逐位一致）。

TG 测量口径：短prompt（"The capital of France is" -n 128，acceptance ~0.85）与真实prompt（故事续写 -n 256，acceptance ~0.53-0.57）差 ~30%，报告必须注明。

| 场景 | 调整 | 数据（R2 时期，未随 R3–R5 重测，仅看相对趋势） |
|---|---|---|
| 长 prompt / 批量 PP | `-b 4096 -ub 4096` | pp4096 421（ub1024 273）；TG -5%（单次） |
| 对话 TG 为主 | 保留 `-ub 512` | pp2048 216（ub2048 428） |
| 短上下文 | `-c 2048` + f16 KV，可下探 `-ncmoe 27` | TG 29.6；26 即悬崖 12.5 |

`-ncmoe` 扫描（MTP，`-c 4096` q8 KV，pp/tg t/s）：41: 121/20.3 · 36: 143/23.3 · 33: 158/25.5 · 30: 175/27.1 · **28: 180/27.3** · 26: 58/19.9（溢出）。
工具：`python scripts/bench/bench_moe.py --only ncmoe`（扫描不带 `-cmoe`，见 §4）。
显存账（c2048 f16 KV）：`-ncmoe 41` → Vulkan1 1962 MiB / Host 15393；`-ncmoe 28` → 6872 / 10483。13 层专家 ≈4.9 GiB 后余 ~1.3 GiB 给 KV+compute → 用 q8_0 KV 换更多 GPU 层。PPL 与放置无关（41/29/28 均 6.8903）。

## 2. 性能模型（读数前先看）

- 每层专家 ≈375 MiB（IQ4_XS）/ 486 MiB（Q4_K_XL）。`-ncmoe` 每 -1（一层上 GPU）≈ **+0.3–0.5 t/s**（MTP 实测 28 层 CPU→13 层 GPU 共 +7），显存溢出后断崖。
- **decode 的 CPU 专家 matmul 字节账（R6 复核，`llama-bench-mmid` pinned 实验定案）**：MTP verify 每层的 4 token × 8 选择落在 ~28 个**不同**专家上（优惠券收集），每层实际读 ~58 MB（不是 8×1.9 MB）；30 层 ≈ **1.74 GB/round**。Q4_K/Q5_K 路径聚合带宽 ~45–50 GB/s ≈ 贴近带宽墙（batch=1 实测 51.4，random batch=4 实测 44.7 GB/s）→ **Q4_K_XL 是带宽受限**；IQ3_S/IQ4_XS 内核每字节反量化贵 ~2×，聚合仅 ~22 GB/s → **IQ4_XS 是内核速率受限**（这就是换文件 +6 t/s 的机制）。批化 dot（重复专家 cne1>1）的实测奖品仅 ~5%（pinned 25.6 vs random 44.7 GB/s，真实 decode 共享对子只占 4/32）——**勿做**。t=1/4/8 扩展 6.75× 与两种模型都相容。
- **MTP draft 每步的成本 = LM head GEMV**（与 target 共用 `output.weight` Q8_0 540 MB，`MUL_MAT_VEC m=248320 n=1 k=2048` = 2.45–2.63 ms，~210 GB/s 打满；MTP 层本身 ~0.3 ms）**+ 一次提交/同步**。R17 的 draft 专用 Q4_0 副本（272.8 MiB）把它降到 **1.30–1.35 ms**（§7.0c）；draft 每轮 n_max 步，所以这就是短 ctx 一轮里 ~5–18 ms 的一项。
- decode 每轮（Q4_K_XL@30+MTP，R6 实测 ~95 ms）：CPU 专家 matmul ~33 ms（带宽受限，见上）、GPU↔CPU 握手 ~23 ms（30 层 × 全设备同步读回；GPU 注意力等待 ~8 ms 是物理下限）、logits head **~7.5 ms**（Q8_0 540 MB × 3 pass @ 215 GB/s 跑满带宽——XL 配置的代价，Q4H 变体压到 ~3.6 ms）、MTP draft host 侧 ~2.8 ms/pass（ctx_dft 独立 scheduler）、GPU 计算 ~6 ms。VK 节点录制仅 ~0.2 ms/图（融合已覆盖，非瓶颈；偶发慢值是 WDDM 驱动锁与在飞 GPU 工作的争用，与 GPU 执行重叠）。
- 乒乓明细（L2 trace，含 trace 本身 ~40-100 µs 虚增）：`attn_post_norm` 16 KB ≈600 µs（含等 GPU 本层 ~200 µs + WDDM submit/fence ~350 µs）、`ffn_moe_topk` ~110 µs、`ffn_moe_down` 回传 ~25 µs（异步 ring，无同步）。
- PP 每 pass 上传 ~10–17 GiB 专家（大 ubatch 下 256 专家全命中）。裸 H2D DMA 13.2 GB/s；应用内 ~4.4 GB/s（并发 compute 时的实际上限，见 R5）。**R5 之后 PP 是 compute-bound**：单 pass ≈3.0 s = ~5.0 TFLOPS（FP16 峰值 7.2 的 69%），上传 2.27 s 已完全被隐藏（上传字节 +46% 只慢 3%）。
- **长 prompt PP 标度（R7，ncmoe 33 健康档实测；R9 已推翻其归因）**：pass 数 = ⌈n_tokens / n_ubatch⌉，是纯算术切分不是物理约束。实测 `每 pass = C + A×KV位置`，C ≈ 0.73 s，A ≈ 0.6 ms/千位置：pp2048 650.5 / pp4096 469.5 / pp6144 366.8 / pp10000 259.2。R9 的逐算子计时证明 **A 这一项就是 FA 预填充内核**（~310 GFLOPS 上限），不是"模型数学的 O(n²) 不可动"——换成 GEMM 注意力后同协议 pp2048@d8192 160 → **674**、pp10000 **256 → 701**。结论修正：长 ctx PP 的主成本是**FA 内核效率**，pass 数/上传摊销不是杠杆（ub 4096 vs 2048 在 R7 已持平；R9 下大 ubatch 反而挤占显存）。
- **FA 预填充 = 专门的慢路径**：`test-backend-ops perf -o FLASH_ATTN_EXT` 显示所有 hsk/f16-q8 组合都封顶 ~310 GFLOPS（nb≥128），与 tile 参数（Br/Bc/row_split/shmem staging）无关；瓶颈是每 8 行的 K/V 全局重复读（row_split=4 × GQA 8）而不是 FMA。decode 形状（nb≤8）走 MMQ 整数点积路径，10k KV 时 ~1.5 ms/层。
- 带宽探针 `tools/bw/vk_bw.exe`：H2D 13.2 / memcpy page→BAR 14.8 / BAR→page 0.2 GB/s（不可用）；dGPU 的 host-visible 堆在系统内存上，staging **零显存成本**。
- **Windows 上读 GPU 利用率必须读 Compute 引擎**：Vulkan 的 compute 队列记在 `\GPU Engine(*)\Utilization Percentage` 的 `engtype_Compute *` 实例上，任务管理器的 `3D` 引擎对 Vulkan 计算基本显示 0。256K / 2048-token ubatch 的 PP 实测 dGPU compute 引擎合计 **77–107%**、copy 引擎 **35–56%**（`typeperf` 1 s 采样），即 PP 是算力受限而非 GPU 空闲；"0~100 交替"是读错引擎/采样过粗的表象。

## 3. 各轮结果

| 轮次 | 内容 | 结果 |
|---|---|---|
| R1 2026-11-22 | 专家放置（`-ncmoe` 扫描）+ MTP + 关 MoE 缓存 | decode **21.7 → 27.3–29.6**（+34~38%）；非 MTP 15.44 → 19.2 |
| R2 2026-11-24 | `-b/-ub` 调优（ubatch 是 PP 的摊销旋钮） | pp2048 216 → 428（ub 512→2048） |
| R3 2026-11-25 | PP 上传路径：异步上传 ring + 大 batch 整层上传 | pp2048 398–422 → **447.6 / 461.4**（mmap+mlock） |
| R4 2026-11-25 | 事件化拷贝同步（sched events） | pp2048 **537.3–541.7**；TG 无回归；PPL 逐位一致 |
| R5 2026-11-25 | 大拷贝区轮转槽（应用侧 3 槽 ping-pong） | pp2048 537 → **672–676**（+25%）；探针上限 678；TG 无回归；PPL 逐位一致 |
| R6 2026-11-25 | TG：Q4_K_XL 文件 + presync 合并同步 + Q4H head | TG 短prompt 31 → **39–40**（+27%），真实prompt 22.9 → 29.5；pp2048 672→655.8（−2.5%）；PPL 6.8131/6.7566（好于基线 6.8903） |
| R7 2026-11-25 | 长prompt塌陷定位（WDDM 显存悬崖）+ 工况配置 | 10k prompt MTP：PP 56.7 → **201.4**（3.6×），TG 4.9 → **27.9**（5.7×）；PPL 6.7502 PASS |
| R8 2026-11-29 | bench 口径修正（全输出 / reserve）+ P0-2 槽池与 MTP gate | 10.4k ncmoe30 **125.5 → 228.5**；16k 悬崖 **29→30**；reserve 冷分配与 eager/lazy 均中性；draft 误分配修复 TG **8.4 → 23.3** |
| R9 2026-11-29 | 长 ctx PP：GEMM 预填充注意力替换 FA + host-visible KV | pp2048@d8192 **160 → 674**（4.2×）；pp10000 **256 → 701**；256K ctx/10k prompt **PP 707**（无 MTP）/ 557（MTP）；PPL 逐位一致；TG 28.3（256K）/ 30.7（16K） |
| R10 2026-11-30 | 分配器/预留修复 + `-ub 4096`（长 prompt） | bench prompt 图 **零重打包**（此前 15–615 ms/pass）；256K/10k MTP **PP 558 → 629.6**（600+ 达成）/ TG 24.5；16K 同工况 PP 615.6 |
| R10b 2026-11-30 | KV 量化质量门 + TG 天花板归因 | q4_0 KV：PPL **+0.15%**（c512）/ **+0.53%**（c4096，临界）；q5_1 KV：**+0.37%** / **+0.06%**（均过门）且 10k acceptance **0.90**（q8 0.865，未退化）。**TG 天花板实测**：c512（KV 读取≈0）ncmoe 36 → **33.4**；256K 最好 **30.1**（q4_0 KV 留在显存，ncmoe 36）。→ TG 的墙是 36 层 host 专家的串行链 + 握手（68 ms 下界 → 47.6 t/s），不是长 ctx |
| R10c 2026-11-30 | TG 单轮解剖 + draft 深度扫描 | c4096/q4 KV/ncmoe 36：target verify 图（4 token）**78–88 ms**，draft 仅 **0.2–2.9 ms**（异步镜像生效）；`n_max 3/4/5/6` → TG **34.3/34.5/35.4/34.4**（mean 3.5→5.25，acceptance 0.85→0.77）→ 深度 5 最佳。**256K 下 `n_max ≥ 4` 触发 `ErrorDeviceLost`**（verify 图的 compute buffer 超预算），所以 256K 的 TG 上限固定为 `n_max 3` → **30.1**。verify 图的成本由每轮 CPU 专家并集（4–5 token × top-8 → 每层 ~20–30 个专家的权重复用读）决定，这就是 50 t/s 无法达到的直接原因 |
| R10d 2026-11-30 | 256K/10k MTP 的放置空间已扫完 | TG：q4 KV 留显存 + `ncmoe 36` → **30.1**（最好）；q4 KV host + 35/34/33/32 → **28.7 / 26.1 / 11.4 / 19.8**（<34 触发显存悬崖，PP 也塌到 133–420）；q8 host + 33/36 → 27.5/28.3。短 ctx 天花板 35.4。**结论：TG 50 在 8 GiB + 冻结约束下不可达**（GPU 层每个只省 ~0.5 ms/轮，VRAM 悬崖在 ncmoe 34 处，n_max≥4 在 256K 直接 device-lost） |
| ~~R10e~~ **已更正（R10g）** | 早前"TG 受 DRAM 带宽限制"的推导是**错的**：把每个专家的 gate/up/down 当成各 4.25 MB，实际各 **~590 KB**（q4_K [2048,512]），每轮专家流量只有 **~1.6 GB**，约 12–20 ms，**不是**瓶颈。结论作废 |
| **R10f 2026-11-30** | **用户授权"专家拆分 dGPU+iGPU"后的实测：iGPU 路线更慢** | 设备：Vulkan0 = Radeon iGPU，**22842 MiB**（共享 DRAM）；Vulkan1 = RX 6700S 7378 MiB。`-ot "\.ffn_(up\|down\|gate)_exps\.weight=Vulkan0"`（全部专家上 iGPU，20.8 GB 装载成功）→ c4096 TG **15.9**（CPU 路线同条件 **34.3**）。原因：iGPU 的显存就是同一块 DDR5，与 CPU 争用同一带宽（拆分不增加总带宽），且 iGPU 计算/驱动路径更弱。**结论：授权放宽后 iGPU 不带来加速** |
| **R10g 2026-11-30** | **解码单轮的真实解剖（更正 R10e）** | 在 `ncmoe 36`（`-ub 512`）+ c4096/q4 下：`GGML_VK_PERF_LOGGER` 显示一轮 ~130 ms 中 **GPU 只有 ~34 ms**（head 的 `MUL_MAT_VEC m=248320 n=1..4` 占 ~7.5 ms/轮，dense q8 若干，MoE 很小）。其余 **~96 ms 是调度器开销**：解码图 **74 个 split**，每 split 的提交/事件/等待 ~1.3 ms，加 graph build/alloc/set_inputs ~15 ms。`GGML_SCHED_EVENTS/PINGPONG` 对解码无影响。`--split-trace` 显示每层是 GPU(attn+gate/up) → **CPU(`ffn_moe_down`)** → GPU：down 的权重在 host buffer，`offload_op` 的批阈值（`GGML_OP_OFFLOAD_MIN_BATCH`=32）不会为解码 offload。→ **TG 的墙是每 split 握手，不是带宽/CPU matmul/iGPU** |
| **R10h 2026-11-30** | **把 down 拉回 GPU 的两个廉价尝试（都失败）** | ① `GGML_OP_OFFLOAD_MIN_BATCH=1`：down 确实上了 GPU（cpu MoE 20→4）但 **splits 74→110**、TG 35.1→**31.6**（offload 走 galloc dup 拷贝而非 slot 池）；② 调度器级规则（host 权重 MoE ≤64 token → 指定 backend）：不生效（节点在规则被查询之前就已分配）。结论：要合并每层的 3 个 split，必须在拷贝机制/执行器层做（§7.0a），不是改分配规则 |
| **R10i 2026-11-30** | **更正 R10g 的 reserve/runtime 对比** | 早前"reserve split 图 7265 节点 vs runtime 4097，1.8×"的对比**有误**：4097 是 2-token warmup 图，不是 runtim 的 4096-token PP 图。同 token 数下两者的**构建图一致**（6982 vs 6982），差别只有 reserve 的 **283 个 split-输入拷贝节点**（runtime 为 0）。这仍是每 pass 重打包的根因，但规模比先前判断小得多；"n_outputs_pp 取 n_seq_max"的实验是 no-op，已回退 |
| **R10j 2026-11-30** | **host 专家走 CPU/GPU 的判定链（`GGML_SCHED_BUF_TRACE`）** | `-ncmoe 38`：层 0–37 的 gate/up/down 权重在 **Vulkan_Host**，层 38–40 在 Vulkan1。关键：`supports_buft(Vulkan1, Vulkan_Host)` = **false**（buf-trace: `b=0 buft_ok=0 op_ok=1`），CPU 为 true。于是 `backend_from_buffer` 把 host 专家的 MoE 归到 **CPU**；**只有 `op_offload` 路径（批 ≥ `GGML_OP_OFFLOAD_MIN_BATCH`=32）才把它移到 GPU**，并由 slot 池按"已用专家"上传（所以 PP 运行时 0 拷贝节点）。→ 解码（批 1–8）必然落在 CPU = 每层 GPU→CPU→GPU 三段 split；把 down 拉回 GPU 的唯一可行途径是让 slot 池在解码规模也走 offload（R10h 的 `MIN_BATCH=1` 走的是 galloc dup 路径，反而更差），需要在拷贝路径里区分两者 |
| **R11 2026-11-30** | **用户重新定标 700/35 后的扫描（256K/10k, MTP3）** | **PP**：ub 4096/ncmoe 38 = **629.5**（最佳；ncmoe 37 显存崩、39 = 625.8、36 = 612、ub 2048 = 554、ub 8192 = 242、b 8192+ub 4096 = 629）。`LLAMA_SPEC_SKIP_MIRROR=1` → **788.8**，即 **draft 镜像占 2.3 s**（3 次 draft pass 360/177/481 ms，dev_rows=1），异步提交只 +0.5%。**TG**：q4 KV 留显存 + ncmoe 36 = **30.1**（最佳）；n_max≥4 在 256K `ErrorDeviceLost`；split_k 2/4/8 = 29.9/26.3/25.4；q8/q5_1 KV 留显存因显存悬崖更差；GEMM 路径做解码 = 19.5（q-block 开销）。**256K 解码的代价已定位**：FA 解码 kernel 每次调用（4 query × 10240 key）**737 µs**（按 query 逐行 dequant），10 层 × 4 步 ≈ 30 ms/轮。→ 700 需要把 mirror 的 ~1 s 重叠掉（分块依赖 + 第二队列）；35 需要把量化 KV 的 FA 解码 dequant 改成块级（shader 改造） |
| **R12 2026-11-30** | **PP 的逐项时间账（`LLAMA_GRAPH_BUILD_TRACE` + `LLAMA_SRV_PROC_TRACE`）** | target 自己的 prefll 计算：3 个 ubatch 的 `llama_process` = 4460+2867+4922 = **12.25 s → 818 t/s**。服务器报告的 629 里还包含：① **MTP 镜像 1.02 s**（spec process 358/179/483 ms；其中 draft 图计算只有 51/21/47 ms，其余是 draft 侧 `llama_process` 开销 + `set_inputs` 45 ms/ubatch 的 h_nextn 拷贝）；② 首个 decode 132 ms；③ ~2.6 s 归在 prompt eval 里的启动/过渡（首个 ubatch 之前）。→ **PP 700 的路径**：把镜像压到 ~0.2 s（draft 侧的 set_inputs/簿记精简，或让 draft 直接读 target 的设备态），或让首次 ubatch 前的启动摊出 prompt eval；不需要新的 GPU 算力 |
| **R13 2026-11-30** | **最新构建的 cli/server 实工况复测 + R12 "启动/过渡"的修正** | 协议：Q4_K_XL、10k prompt、`-c 262144`、MTP3、`-ngl 99 -ncmoe 38 -ub 4096 -b 4096`、q8 KV、router。**cli PP 631 / server PP 633**（一致）；无 MTP 同配置 server **790.8**。逐项（cli 与 server 同）：target compute **12.21 s = 820 t/s**、draft 镜像 **1.02 s**、**MTP 回滚 context checkpoint 2.04 s**（2 × 62.8 MiB 状态快照：0.57 s + 1.47 s，`create_check` 日志实测）、首次 decode 0.15 s，合计 15.88 s。**R12 的"~2.6 s 启动/过渡"实际是 checkpoint 的 `synchronize()` 等待（0.57 + 1.93 s）+ 首次 decode**；状态拷贝本身只有 **20–27 ms**（`get_data` 实测），等待的是 **draft 镜像的 GPU 尾部**（draft ctx 的 4092-token 预填充）。`--ctx-checkpoints 0` ⇒ PP **686**，但 TG 25.4 → **16.8**（checkpoint 是 server MTP 部分回滚的必需项，不能关）。修复见 R14。**TG（256K/10k）**：q4 KV 留显存 + `-ncmoe 36` + `-ub 2048` = **30.0**（mean 3.97，acceptance 1.00）；每轮 **132 ms** = verify 图 107–113（copies/握手 43 + CPU 专家 52 + VK submit 8）+ draft 13.6 + 采样/accept ~10 + 镜像 0.7。同配置 `-ub 4096` 必现 `ErrorDeviceLost`。cli 同配置 25.5 只是 acceptance/mean 较低（0.725/3.17，每轮 124 ms），非实现差异 |
| **R14 2026-11-30** | **PP 700+ 达成：draft 镜像走 GEMM 预填充；FA 解码 dequant 的实测证伪** | **PP**：draft 镜像的 1 层图被 `build_attn` 的 `n_seqs == 1` 条件挡在 GEMM 之外——镜像 ubatch 是"每 token 一个 sequence 槽、`n_seqs_unq == 1`"（n_seqs = n_tokens），于是这 4092-token 预填充走 310 GFLOPS 的 FA 路径，其 GPU 尾部正是 checkpoint 的 1.9 s 等待。放宽为 `n_seqs_unq == 1`（仍要求 pos 连续 + KV 紧凑前缀）后：checkpoint sync **1904 → 201 ms**，**server PP 633 → 767、cli 633 → 739**（均 ≥700），PPL **6.7566 逐位一致**，acceptance 不变（95/95，mean 3.97）。**TG**：在真实解码形状（4 token、16q/2kv、10k KV）上微基准 FA = q4_0 **536 µs** / q8_0 546 / f16 598 —— **dequant 不是瓶颈**，10 层 ≈ 6 ms/轮（R11 的 "737 µs × 4 步" 把一次 4-token verify 当成了 4 次调用，4× 高估）。n_max 4/5 现在在 256K 可运行（不再 device lost）但 TG **25.9/25.8**（轮时增长快于 mean）；强制 row_split 1/2、把边界激活放 host-visible（GPU 直写 sysmem 或 GPU blit 到 cached host-visible）均回归/中性（28.2 / 29.9），单 token 的 draft attention 改走 GEMM 也慢（27.6）——FA 在各解码形状上都是最优路径。TG 的下一步不是 FA shader 而是 draft 深度/放置（见 R15）。`test-backend-ops perf` 已加该解码形状用例 |
| **R15 2026-12-01** | **TG 35+ 达成：用 draft 深度换 mean（n_max 6 + 少一层 GPU 专家）** | 256K/10k、q4_0 KV 留显存、ub 2048、router=1：**n_max 6 + ncmoe 39 → TG 36.0**（n=256，mean 6.74，acceptance 218/218；n=128 复测 35.4），PP 654，PPL **6.7720（+0.23%，过门）**。n_max 5 + ncmoe 38 = **35.0–35.1**（PP 527）；n_max 6 + ncmoe 40 = 34.8；n_max 7 = 24.3（compute buffer/显存塌陷）；n_max 6 + ncmoe 38、ub 3072/4096 = device lost 或 32.8。**机制**：n_max≥4 的 verify 批更大、compute buffer 更大，必须把一层专家退回 CPU（38→39）才不踩显存悬崖；CPU 专家链的增量（+1 层 ≈ +1.2 ms/轮）远小于 mean 3.94→6.74 的收益。→ R10d 的"256K TG 上限 30.1"是 n_max 3 约束下的配置空间结论，不是物理上限；[§7.0a 的 TG 50 结论不受影响] |
| **R16 2026-12-01** | **每层 GPU→CPU 交接改为同一提交内异步（调度器 + Vulkan）** | 解码图里每条 host-expert MoE 层都是 GPU split → CPU split：CPU split 的输入拷贝此前做一次**整后端 synchronize** 再对 pageable host 目标（AMD dGPU 上全部如此，amdgpu 的 host 导入被禁用）走一次**独立 transfer 队列 submit+fence**。改为：GPU split 提交后，调度器把"下一 split 读取、本 split 刚写入"的张量用 `get_tensor_async` 记在同一提交里（旧 prefetch 只处理"更早 split 的结果"，这个交接从不命中），下一 split 只 `event_synchronize`；pageable host 源的上传改走既有 upload ring。**A/B 同会话交错 n=128**：256K/10k/n_max3/ncmoe38 **26.8/26.9 → 27.9/27.8（+4%）**；短 ctx/n_max5/ncmoe31 **40.3/40.8 → 41.1/40.7（中性，CPU 专家 matmul 主导）**。PP 650–657 不变，PPL **6.7566 逐位一致**，`test-backend-sched` **388/388**。**死路**：① 把 D3D→host 的 DMA 也延迟到 event 再 memcpy（省掉每层 fence）——n_lanes=16 的 DAG 用例 368/388 失败（环形 staging 槽复用早于消费），已移除；② `LLAMA_KV_RESERVE_CAP=4096/8192` 想腾 compute buffer 多放一层——运行时 10k 图超限反复重分配，**PP 塌到 108–264**；③ q4_0 KV 放 host 再补 2–3 层 GPU 专家：25.5–26.6 vs device KV 27.9（R10d 复现）；④ 目标侧 `-bs` backend sampling：短 ctx 交替 A/B **41.8/41.8 vs 40.8/40.9（+2.2%，acceptance 与输出一致）**——省掉 6 行 logits 回拷与 CPU 侧 top-k；默认不开（实验开关）。⑤ `-ub 128/256` 可让短 ctx 的 `n_max 6` 不再踩显存悬崖（40.3/40.6，mean 5.52），但 TG 与 `n_max 5` 持平；`n_max 7/8` 仍下降。**剩余预算**（256K/n_max3/ncmoe38，~105–110 ms/轮）：CPU 专家 matmul ~44 ms、GPU 注意力 ~20、握手/上传 ~18、draft ~12、采样/杂项 ~8。**物理上限实测**：本机 DRAM 顺序读 4 线程 27 / 8 线程 43 GB/s，且随物理地址升高衰减（2 GB 窗口：低 38–39、18 GB 处 32.7、22 GB 处 29.3 GB/s）；CPU 专家 matmul 的有效带宽 ~40 GB/s 已在这条线上（`bench_mmid` 同形 4 token = 1.18 ms/层），内核重写/线程数/放置都无空间。核心计算（CPU 44 + GPU 20 = 64 ms）在 mean 3.27 下就是 51 t/s，**不含任何 draft/采样/握手**——所以 256K 的 50 t/s 在本机不可达；短 ctx（31 host 层，核心 ~62 ms、mean 5.1）理论最小值 ~85 ms ≈ 60 t/s，还有 ~10–15 ms 可用空间，路在树形 draft 提高 mean 与继续压握手，但不在本轮风险预算内 |

| **R17 2026-12-01** | **TG 50 达成（短 ctx、高 acceptance 内容）：draft 专用的 Q4_0 LM head 副本** | MTP 的 draft head 与 target 共用 `output.weight`（Q8_0 540.3 MB），每个 draft step 一次 GEMV = **2.45–2.63 ms**（`GGML_VK_PERF_LOGGER`，~210 GB/s 带宽打满），是 draft 成本的主体（一轮 5–7 步）。为 draft 单独重量化一份 **Q4_0**（272.8 MiB，MTP ctx 初始化时 q8_0→f32→q4_0 分块，~1.2 s）：draft step **1.30–1.35 ms**（同 op 实测 1.86×），target verify head 不变。**质量**：draft 只提案，target 用原 Q8 head 逐 token 校验，greedy 输出**逐位一致**（n=384 实测），PPL 6.7566/6.7566/6.7451 逐位一致。**显存**：副本与 RS 回滚快照（n_max 份）及 256K KV 抢显存，放置下移 1–2 层：短 ctx `ncmoe 31→33`、256K `38→39`；短 ctx pp2048 **648.5 vs 648.5**（ncmoe 31/33 相同）、256K PP **659.9 vs 654.7**，均无回归。**同会话交错 A/B（n=256，count 内容，mean 6.56@n_max7）**：短 ctx `n_max 5/ncmoe 33` 48.9/49.4 → **52.3/52.5**；`n_max 7/ncmoe 33` 47.2–48.7 → 49.0–51.5；256K/10k `n_max 3/ncmoe 39` 30.8 → **31.7**，`n_max 6/ncmoe 39` 23.6 → 24.7。**最优点**：短 ctx `ncmoe 33 / n_max 5 / ub 512` + 副本 = **TG 52.3–53.0**（多次 n=256，count 内容）；同配置无副本 48.9/49.4，**+7%**（draft 每步省 1.18 ms × 5 步，占一轮 ~99 ms 的 6%）。换更可预测的内容（"Repeat the word hello…"，acceptance ≈1）同配置 **59.2 vs 无副本 55.9**——副本的增益与内容无关，绝对值随 mean 变。**保护**：创建前按 total − (model+context+compute) 估算，要求余量 ≥ `max(target compute, 768 MiB)`；该规则在 5 个实测配置上的判定与实测一致（短 ctx ncmoe 31/256K ncmoe 38 拒绝，32/33/39 允许）。默认关闭（`LLAMA_SPEC_DRAFT_HEAD_QUANT` 显式指定类型才建），避免改变既有配置的显存预算 |
| **R18 2026-12-02** | **真实任务的 TG：draft 深度按位置接受率自适应；head 副本计入 fit 预留** | 现象：评测/基准内容是重复句，acceptance ~0.9，固定深度 5 有效；真实语料首 token 接受率仍有 68–98%，但第三个连续 token 只有 ~20–30%。固定 5 在 Shakespeare/CPython 上只有 **15.6–15.7 TG（低于无 MTP 的 18.0–18.5）**。实现：每位置跟踪 `P(前 i 个 draft 全接受)`，用滑窗计数 `(hits+0.8)/(obs+2)`（计数到 32 减半；先验 0.4 让首轮即可测满深度），只 draft 到下一个位置的生存率 ≥ **0.35** 为止；每 8 轮多探一行，命中不缩短探针间隔（实测：命中即重探会让 28% 生存率的行占一轮的 1/5，32K 下 mean 1.92 vs 1.80、TG 23.9 vs 25.4）。**合成接受率受控实验**（`--spec-synth-rates`，1.5k prompt，n=256）：4K `0.8/0.35/0.12/0.04/0.01` fixed1 **23.6** / fixed5 **17.6** / adaptive **23.4**；32K `0.8/0.35/0.12` fixed1 24.5 / fixed2 **25.9** / fixed3 23.2 / adaptive 23.9（该点二位置生存率恰在阈值上）；32K `0.99/0.95/0.9` fixed3 35.3 / adaptive **35.6**。**head 副本的显存**：auto 选 q4_0 副本但 fit 已把设备填到 192 MiB 边距，副本在 fit 后分配把 WDDM 打入换页——同放置 A/B 一轮 147→182 ms、**−20~25% TG**；改为经 `fit_extra_mem` 预留后 fit 少放一层，副本每轮快 4–6%。**真实语料**（`scripts/bench/real_task_bench.py`，下载的莎士比亚/Python/Rust/技术文档/中文周刊，one slot，greedy）：4K/n=256 无 MTP → auto：Sh **18.5→23.1**、CPython 18.0→**25.2**、enwik8 18.2→**31.5**、Rust 18.3→**37.9**、技术文档 17.9→**24.7**、中文 17.9→**24.1**；32K/8k prompt：20.3 / 26.0 / 29.2 / 31.4；256K/8k：21.3 / 28.6 / 29.3。**质量**：PPL **6.7566 逐位一致**；digit 评测内容 adaptive 38.0–39.1 vs fixed5 38.9–39.3（无回归） |

| **R19 2026-12-02** | **256K 服务端画像：GPU 利用率是结构上限，不是配置错误** | 用户命令（Q4_K_XL、mmproj-BF16、`-c 256000`、`-at on`）实测：fit 只把 **2/42 层专家**放在 Vulkan1（n_part 40；Vulkan1 模型 2464 MiB、Vulkan_Host 19320 MiB）。显存账：KV q4_0 1406 + MTP ctx KV f16 500 + main compute 970 + draft compute 388 + weight-copy 槽 630（210×3）+ RS 251 + draft head 273 + dense 约 1.5 GiB → 固定开销约 4.4 GiB，8 GiB 卡在 256K 只剩约两层专家的空间。**PP**：1 s 采样的 dGPU compute 引擎 77–107%、copy 引擎 35–56%（读法见 §2），PP 已接近算力上限；server 611–632 t/s 与 target compute ~820 t/s 的差是 mirror/checkpoint/setup。**TG**：dGPU compute 28–29%、CPU 60%（机器 16 线程的 54.6%）——39–40 层 host 专家是严格串行链（每层 GPU attention 0.6 ms → 等 → CPU expert matmul ~1.1 ms，CPU 侧 DRAM 带宽受限 ~40 GB/s）；CPU 占用是真实工作，GPU 只能在 CPU 读专家时等待，**提高 GPU 占用的唯一办法是多放专家，而这需要显存**。**RAM 21.9 GiB WS** = host 权重 19.3 + mmproj 0.86 + mtmd CPU compute 0.25 + 上传/暂存约 0.6–1.4；是模型的 host 份额，不是泄漏。**上下文-放置前沿**（同一条 11 686-token Shakespeare prompt，greedy）：256000/q4 KV → 2 层，host 19320 MiB，PP 632 / TG 19.4（accept 0.619 / mean 1.72）；131072/q8 KV → 3 层，host 18854，PP 625 / TG 20.0（accept 0.619 / mean 1.72，干净 A/B，+3%）；65536 → 4 层，host 18388，PP 620 / TG 21.8（该次 accept 0.744 / mean 1.85，仅作趋势）。→ 8 GiB 上**降低 `-c` 是唯一同时改善 TG、KV 质量（q4→q8）和 host RAM 的旋钮**；必须保留 256K 时现状即实测最优 |
| **R19a** | **两条"MTP draft ctx 腾显存"路线均实测否决** | ① draft ctx KV 跟随 target 量化（256K 500→140 MiB，fit 可多放一层）：**draft KV 走量化路径后 TG 崩**——q4_0 首轮 19.4→**11.7**，第二次请求逐步掉到 **0.03 t/s**（30 s/token）；q8_0 同样（PP 221→113、TG 8.4→4.1）。② `--spec-draft-n-ubatch 1024`（draft compute 388→203 MiB，fit 多放一层）：256K 下首个 ubatch PP **127 t/s**、第 3 个 ubatch `ErrorOutOfDeviceMemory`；f16 KV + ub 1024 同样复现。→ draft ctx 的 **f16 KV + 2048 ubatch** 是保守但必需的配置，两条路线保持非默认。另：`-c 131072` + draft head 副本在 WDDM 未完全释放上次进程显存时偶发启动 OOM（重跑两次不复现）；guard 日志新增驱动 free 值（实测 `[driver 0 MiB]`，确认 WDDM 读数不可用） |

**R21 更正 R19a**：R19a 否决的是 **draft KV 量化**（q4/q8 后 TG 崩到 0.03–8）与 **ubatch 1024**
（256K 首个 ubatch PP 127、第三个 ubatch OOM）。把 draft ubatch 限到结构值 **8** 是另一回事：它
只去掉按 target 2048 预留的 `[n_ctx × ubatch]` 图，不改变 draft mirror 的 token 数。实测
Qwen3.6 256K 25.5 / 128K 27.2、Qwen4 128K 20.0，均不低于各自默认；1M 下草稿 KV 2 GiB 仍走
host-visible，所以默认关闭 MTP。`--spec-draft-n-ubatch` 仍可显式覆盖。

| **R20 2026-12-04** | **再次确认 256K 解码是地板：逐项复核 + 一条"CPU/GPU 专家分工"路线的实测否决** | 协议：用户命令（Q4_K_XL、mmproj-BF16、`-c 256000 -at on`，一个 slot），`scripts/bench/ppl-corpus.txt` 前 6000 字符（1275 token）做 prompt，greedy n=32。**一轮 ≈ 81–85 ms（mean 1.72 → 21–22 t/s）**：40 个 host-expert 层 × (CPU expert matmul 0.42 ms × 2 次 + 其它 CPU 算子 ~0.25 ms) + 40 × (GPU attention/delta-net 0.43 ms，串行在 CPU FFN 之间) + 40 × Vulkan launch ~0.15 ms + target head（q8_0, n=2）2.5 ms + draft（q4_0 head）~2 ms + 收尾/采样 ~5 ms。**CPU matmul 字节账**：2 行 verify 的并集 16–19 个专家 × 1.9 MB = 30–36 MB/层，0.84 ms → **36–43 GB/s**；`tools/bench-mmid`（同形 K=2048/R=512）batch=1/2/4 = 43/34.6/31.5 GB/s，t=1 = 10.3 GB/s，L3 驻留（pinned）29.6 GB/s——即部署路径已在这台机器的 DRAM/TLB 上限（大页需要 SeLockMemoryPrivilege，本机普通进程没有），内核/线程数没有空间。线程数扫描（n=32 交错）：t=8 **29.7** / t=6 29.1 / t=7 29.1 / t=5 28.3。**MTP 的收益**：同 prompt `--spec-type none` **19.9** vs MTP **27–29**（accept 0.62/mean 1.72）——自适应深度在 256K 只 draft 1 行（二行生存率 ~0），已是最优；CLI 用 chat template 跑同一段文本时 acceptance 0.78/mean 3.1 → **28.6**，**TG 的差异是内容，不是 CLI/server 实现差异**（server 22 与 CLI 28 的"缺口"由此解释）。**MoE 缓存（cpu_share=1）**：实现了"满池即冻结"（不再每层读回 ids + 整管线同步）与**每层配额**（原实现让首轮前 13 层吃光 217 个 slot，其余 27 层命中 0）；`LLAMA_MOE_CACHE_WITH_MTP=1` 下 A/B 448/640 MiB = **24.9/23.8 vs 29.5**——仍负，机制而非调参：每层多出的 CPU/GPU 分界要付 logits/topk/down/weights 四个小拷贝（每个 0.15–0.35 ms，WDDM 提交延迟）× 2–3 个 split，而 25–30% 命中只省 0.3 ms/layer。**其它否决**：`-fitt 160` 能多放第三层专家（6933 MiB used）但 TG 29.1/30.5 vs 29.5/29.8（中性，且边距只剩 445 MiB）；`-c` 262144/131072/65536 = 22.03/22.28/22.99（短 prompt 上 R19 的 +3% 只有 ~1–4%）。**视觉**：用户配置下 BF16 CPU projector 图像 PP 47.7–48.2 t/s、文本 TG 21–22；`--mmproj-offload` 图像 56.3–56.7（+18%）但文本 **12.6–13.0（−41%）**——auto 的 CPU 选择对文本正确。**把 mmproj 重量化为 Q8_0（586 vs 861 MiB，`llama-quantize mmproj-BF16.gguf mmproj-Q8_0.gguf Q8_0`）后 CPU projector 图像 **55.0–55.9 t/s（比 BF16 +15%）**、文本 TG **22.2–22.5（不变）**、host RAM −275 MiB；同一 Q8 文件再 `--mmproj-offload` 在 256K 布局下仍然塌掉（图像 **9.5**、文本 **14.2**，WDDM 换页）——256K 的固定开销没有给 projector 留空间，**Q8_0 mmproj 是该配置下无代价的图像提速**。**质量**：PPL **6.7507**（与 R18 逐位一致），所有改动默认路径不变 |

**R21（2026-12-04，Qwen4 + Qwen3.6：MTP 成本模型与长 ctx KV 放置）**：

① **MTP 不再逐模型实测决定，改为公式**（`common/autotune.cpp`）。草稿固定内存
`M_draft = f16 draft KV + indexer KV + 预留图 + head 副本 + NextN 权重`；预留图按
`n_ctx × ub_draft` 算，`ub_draft = next_pow2(max(8, (n_max+1)×streams))`（草稿上下文每轮只
看 ≤ n_max+1 行，继承 target 的 2048 ubatch 会在 1M 下白占 9.4 GiB host compute）。fit 以整层
移动专家，1 层离开设备约损 2.3% TG，投机至少要 8% TG 才值得，故允许位移
`≈3.5×(1-indexer_share)` 层；`indexer_share` 是 QSA/DSA 每行 O(n_ctx/kpool) 扫描占 target
每行成本的比例——verify 的 L 行要付 L 次，投机摊不掉。两条硬门槛：草稿 KV > 设备/4 时必须
host-visible（会与 target 的 host KV/page cache 抢带宽，1M 下 PP 崩/直接 OOM）→ 关；位移超过
允许层数 → 关。`--spec-type draft-mtp` 仍可强制。

| ctx | Qwen4 改前最好 | Qwen4 `-at` | Qwen3.6 改前最好 | Qwen3.6 `-at` |
|---:|---:|---:|---:|---:|
| 32K | 21.1 | **21.3** | 25.8 | **27.1** |
| 64K | 19.6 | **21.6** | — | **24.2** |
| 128K | 18.7（ub16） | **20.0** | 27.5 | **27.2** |
| 256K | 14.9（off） | **15.7** | 25.1 | **25.5** |
| 1M | 9.9（off/on） | **17.8** | 14.0（off） | **20.4** |

② **长 ctx KV 放置修复**：`kv_host_mem` 的 `dev_total` 改为取 cache filter 内第一个 **GPU** 层
（原来取第一个 KV 层，back-to-front 放置时它是 CPU，导致 GPU 层把 KV 留在 device-local）；
该判定也在 fit 的 `no_alloc` 测量里执行；fit 把 `_HostVisible` buffer 记到 Host 而不是设备。
1M 下 Qwen4/Qwen3.6 各 7.2 GiB KV 移到 host-visible，fit 从 22 层 dense/0 专家变为 41 层/8 个
专家层，Qwen4 TG **9.9 → 17.8（+79%）**、Qwen3.6 **14.0 → 20.4（+46%）**；≤256K 设备 KV 不变。

③ **1M 强制 MTP 的边界**：Qwen4 强制 MTP + ub8 = TG **20.7**，但 PP **35.0**（auto 关闭时
17.8/87.7），且草稿 KV 2 GiB 走 host-visible；Qwen3.6 强制 MTP 直接
`vk::Queue::submit: ErrorOutOfDeviceMemory`。默认按 PP 优先关闭，TG-only 用户可显式强制。

④ **质量**：Qwen4 同一 16k 字符切片 PPL **6.8937 → 6.8937（逐位一致）**；Qwen3.6 同一 slice
auto **5.9847** vs `-at off` **5.9809**（+0.06%）；`test-arg-parser` 通过。以上变更为放置/策略，
不改变 target 的数值路径。

⑤ **波动**：单会话间 5–10%（WDDM/热漂移）。提交版本复跑：Qwen3.6 256K **22.7/23.8/25.0/25.5**、
Qwen4 128K **18.8/20.0/20.1**；表取上端，自动决策完全一致。另注：`-at off` 在 1M 仍用 f16 KV
（11.7 GiB host-visible），Qwen4 会 `ErrorOutOfDeviceMemory`；1M 成立依赖 auto 的 q4_0 KV。

**R22（2026-12-04，窗口化 MTP + 稀疏 QSA/并行的实测边界）**：

① **窗口化 MTP（已落地）**：新增 `--spec-draft-ctx-window`（默认 0；auto 在 >8K 时设 8192）。
draft context 的 KV 只分配最近 W 个位置，公式用 `n_ctx_draft=min(n_ctx,W)` 算 `M_draft`；每次
mirror/draft 追加前用 `llama_memory_seq_rm` 丢弃窗口外的绝对位置。1M 下草稿 KV **2 GiB → 16 MiB**，
`M_draft` 7.9→2.0 层。实测（571-token、n=64）：Qwen4 1M **22.6 TG / 68.7 PP**（无 MTP 17.9/85.8），
acceptance 0.64/2.03 与全 KV 相同；9k-token prompt 触发真实滑窗裁剪，PP 168 / TG 17.8 / accept
0.57/2.33，无崩溃。Qwen3.6 256K **25.9**、128K **28.1**；Qwen4 128K 20.0、256K 15.6（关）。

② **target verify 预算（公式新增）**：verify 图的 QSA 选择/mask 是 O(n_ctx)/行。主 KV 在
device-local 时，QSA 的 MTP 只允许到 `dev_total/MiB×16+4096`（8 GiB → 131K），dense attention 到
`×32+4096`（262K）；超出则关（Qwen4 256K 15.6 off vs 11.7 on；Qwen3.6 1M off 20.9，强制会 OOM）。
主 KV 走 host-visible 时 verify buffer 也在 host，不受限——这就是 1M Qwen4 窗口 MTP 成立的原因。

③ **稀疏 QSA：后端已经实现**。Vulkan FA 用 `n_kv_max` 把 mask 的有限列压成 per-row 索引
（`ggml-vulkan.cpp:9179` + `flash_attn_sparse_compact.comp`），QSA 的 `n_sel` 已经作为
`n_kv_max` 传入，decode 只 gather 选中的 2048 行。A/B `GGML_VK_FA_SPARSE_DISABLE=1`（1M）：
**16.6 vs 16.4 TG / 85.8 vs 77.9 PP**（稀疏主要帮 PP）。另外实现了“把 sel_idx 直接交给 FA、
彻底去掉 [n_kv,n_tokens] mask”的 per-row 索引路径，实测 **1M 19.3 vs 22.6 TG、4K 18.1 vs 20.1**
（未排序索引的随机 gather 比后端 compaction 的升序列表慢），已回退。→ 稀疏 QSA 在本机的正确
形态就是后端现有路径；剩余的全量 mask 是 prefill 内存问题，不值得为此加一条更慢的自定义路径。

④ **单流 CPU/GPU 真并行：边界**。层间是严格依赖（attention→FFN→下一层），单 token 无法把
CPU 专家与 GPU attention 重叠；同层唯一的独立分支是 shared expert/router（GPU）与 routed
experts（CPU），量级约 1–4%。实测“整层 CPU 分组”（32 层整层放 CPU）**6.9 vs 17.9 TG**，GPU
attention/GDN 移到 CPU 的代价远大于省下的 handoff；把 shared expert 分支移到 routed MoE 之前、
让 GPU shared 先于 CPU routed 提交也**中性**（1M 21.9 vs 22.6，256K 15.5 vs 15.6）；iGPU/按专家
搬 GPU 也已在前几轮否决。真正可重叠的是多请求/多 verify 行的双流执行器，需要新的调度器，不在
本轮风险内。因此本轮落地的是“资源允许时启用、超预算关闭”的窗口/verify 公式，而不是伪并行。

⑤ **质量**：窗口只影响 draft 提案，target 逐 token 校验；Qwen4 16k slice PPL 6.8937、Qwen3.6
文档口径 6.7566 均不变。
| **R6**：① 基线口径校准：bench_moe 的 mtp 项（`-ncmoe 41`）只有 19-20 档，"基线 31" 是短prompt + tuned 配置的口径；② `UD-Q4_K_XL.gguf`（gate/up Q4_K + down Q5_K，CPU 内核快 1.8-2×）+ `-ncmoe 30` → 36-37.7 零代码；③ S1 presync（`6260ba516`）：`!use_events && n_copies==1` 的 split 若有 ≥2 个跨后端非权重输入，先对涉及的 backend 各同步一次（`split_inputs_presynced`），copy_input 跳过重复的 submit+fence —— 每层省 ~40-110 µs，TG +0.5，输出逐位一致（acceptance 0.85047 相同），PPL 门 6.8903 全 PASS，`GGML_SCHED_PRESYNC=0` 回退；④ head 重量化：`llama-quantize` COPY 模式修复（`89576cb70`，显式 `--tensor-type/--output-tensor-type` 在 only_copy 下生效），Q4_K_XL → Q4H（output.weight q8_0→q4_K，540→286 MB）→ head 7.5→3.6 ms/轮，TG +1.4；⑤ 轮内分解修正见 §2。

**R7**：长 prompt 塌陷三重根源，全部同会话配对测量（协议：10k-token prompt = fox 句 ×715，`-c 16384`，MTP3，Q4_K_XL）：
① **WDDM 显存悬崖是主因**。`-c` 从 4096 → 16384 后 KV+compute 吃掉显存，把 R5 的 3×136 MiB 权重轮转槽区推进换页区——每 pass 的专家上传（恒定 13.9 GB/pass @ ub2048）从 3.4 s 起随 KV 位置恶化到 8.9 s（warmup 里见过 29–33 s，等效 ~0.45 GB/s）。llama-bench 铁证：`-p 10000` 下 **ncmoe 30→31（腾一层 486 MiB）PP 125.5 → 259.6（2.07×），33 不再更好**——悬崖是一次跳变，与 §4 的 "-ub 1024 断崖 / 残留进程" 同源。CLI 在 `-c 16384` 下悬崖位置更高（ncmoe 31 仍 89 t/s，33 才越过），因为 bench 的 auto-ctx≈10.4k 比 16384 少 ~1.2 GB KV。
② **`-ub 2048` 摊薄上传**（每图 13.9 GB 恒定，ubatch 大 4× = 每 token 上传 1/4）：ncmoe 30 下 PP 56.7 → 88.4；4096 无进一步收益（管线瓶颈）。
③ **`LLAMA_MOE_CPU_ROUTER=1` 消每层路由下传同步点**：短 ctx 下曾测微亏（30.6 vs 31.6），但那是在显存过载区的读数；健康档下短 ctx 无代价（27.8 vs 27.9），长 ctx 下 TG +37%（20.3 → 27.9），代价是 PP −15%（238 → 201，路由小算子在 CPU 多花时间）。verify 轮内的 ping-pong 同步等待本质是 **RAW 物理成本随在飞 GPU 工作量（即 ctx）放大**，减同步点数是唯一杠杆。
**修复后 10k 工况 = 短 prompt 水平**（TG 27.9 vs 28.4），MTP 在长 ctx 下重新成立（无 MTP 同工况 16.1）。
**稳定性警告**：`-ncmoe 31 + -c 12288` 与 `-ncmoe 31 + -c 16384 + router` 两次触发 `vk::Queue::submit: ErrorDeviceLost`（驱动级崩溃，复现见 build/adhoc-10k/run-S2/S3*.log）——悬崖边缘的显存配置会掉进驱动 bug，不要贴边调参；ncmoe 33 稳定。

**R9（2026-11-29，长 ctx PP：GEMM 预填充注意力 + host-visible KV）**：

① **瓶颈定位（实测，非推断）**。`test-backend-ops` 微基准：Vulkan FA 在所有预填充形状上都只有 **~310 GFLOPS**（hsk 96/192/256/576、f16/q8、nb≥128 一致），而 `MUL_MAT` 同机 3–9.5 TFLOPS。按因果掩码折算有效算力 ~0.16 TFLOPS，比 matmul 低一个数量级以上。按算子计时（`GGML_VK_PERF_LOGGER`，需本轮的 15637 处修复，见下）在 2048t@d8192 的图上：**FA 16.4 s / 总 28.4 s = 58%**；每个 2048-token pass 在 kv=8192 时 FA 单独 838 ms/层。深度扫描（p=2048 固定、只变 d）：d0 646.9 / d4096 256.8 / d8192 159.6 / d12288 116.1 —— 每 2048 位置多花 ~1.2 s **纯粹是 10 层 FA**，与上传无关（上传量恒定）。

② **实现**：预填充阶段用常规 matmul 原语做注意力（`build_attn_gemm_prefill`，`src/llama-graph.cpp`）。query 按块（QB≈n_tokens/16，分数缓冲预算 16M f32）切成多次 `MUL_MAT`，因果掩码**在图中生成**（`ARANGE` 列位置 + 位置输入 → `STEP`/`SCALE_BIAS` → 0/−1e30），因此不再有 `[n_ctx, n_ubatch]` 的稠密掩码输入（256K 下省 1 GiB 设备内存 + 1 GiB host）。PV 需要 V^T：量化张量不能进 matmul 的转置位，且后端只支持 quant→f32 的 CPY（Vulkan 无 dequant→f16 管线），故 K/V 先 `CPY` 反量化成 f32 再做 GEMM；K 直接反量化比用 q8 权重快 **2.3×**（741 vs 320 t/s，q8 权重+GQA 广播走慢路径）。启用条件：`n_tokens≥512 && n_kv≥4096 && 单序列 && 位置连续 && 无 alibi/sink/softcap && KV 单元按其位置紧排`（否则回退 FA，decode 永远走 FA）。reserve 图用 `LLAMA_KV_RESERVE_CAP`（默认 12288）限制 n_kv，避免按 n_ctx 展开；`graph_max_nodes` 相应加上块循环的节点预算。

③ **实测（Q4_K_XL，q8 KV，ncmoe 33）**：pp2048@d0 **649.6**（与改前 650.5 持平，n_kv<4096 走 FA）、pp2048@d4096 **257 → 757**、pp2048@d8192 **160 → 674**、pp10000 **256 → 701**（2.7×）。**256K ctx + 10k prompt**：无 MTP **PP 705–707**；MTP（n_max3，router）PP 555–557 / **TG 25–28**（acceptance 0.76–0.78，mean 3.26；热漂移 ±10%）。16K ctx 同 prompt + `LLAMA_MOE_CPU_ROUTER=1`：PP 563 / **TG 30.7**（router 在长 ctx 下 +13%）。**新的显存悬崖**：GEMM 预填充的 reserve 比 FA 大 ~0.4–0.6 GiB（CPU 反量化 split + 分数块），16K 下 ncmoe 33 已触发 `ErrorDeviceLost`，34 换页（TG 27.8），**35/36 稳定（30.5/30.7）**；256K 下靠 host KV 抵消。`n_max` 扫描（16K/ncmoe36，mean-len / TG）：2: 2.74/28.1、3: 3.26/30.7、4: 3.94/30.5、5: 4.85/21.9、6: 5.73/22.8 —— 3 仍最优。

④ **256K 显存**。q8 KV 在 256K 是 2720 MiB（10 层 × 2 kv head × 256 dim），加 draft ctx 512 MiB。WDDM 下"设备可见 + host-visible"共享同一预算（实测 ~7378 MiB 空闲，设备 6.68 GiB + host 2.38 GiB 即触发换页）：256K + MTP + 全部 host 专家贴边 OOM。为此新增 **host-visible 设备缓冲类型**（`ggml_backend_vk_host_visible_buffer_type`，`HOST_VISIBLE|HOST_COHERENT` 且**排除** device-local 堆，否则 ReBAR 会把它分到显存；shader 可直接经 PCIe 访问）。KV 超过设备内存 1/4 时自动启用（`LLAMA_KV_HOST_MEM=0/1` 强制），释放 ~3.2 GiB 显存。代价：decode 每轮多读 ~109 MB KV（~8 ms），q8 host 比 q4 device 的 TG 略低（28.3 vs 27.3 内互见）。

⑤ **质量**：bench PPL（c=512，12 chunks）**6.7566 / 6.7566 / 6.7451 逐位一致**；预填充形状 PPL（c=4096，1 chunk）GEMM **4.8789** vs FA **4.8778**（+0.02%）；`LLAMA_MOE_CPU_ROUTER=1` 同口径 PPL 不变（4.8789）；MTP acceptance 与改动前同档（0.78 / 3.26）。

**R23（2026-12-05，Qwen3.6/Qwen4 推理路径审计：超配、Qwen4 QSA 预留、PV 并行度）**：逐项实测见 `analysis/06-inference-path-audit.md`，此处只记结论与已落地项。

① **`-ngl` 让 fit 中止（已修）**。显式 `-ngl` 使 `common_fit_params` 直接 abort（`common/fit.cpp:583`），loader 随后把整个 21–31 GiB 模型放进 7.4 GiB 设备 → WDDM 换页：Qwen3.6 256K **27.6 → 6.7 t/s**、Qwen4 **16.1 → 5.4 t/s**（GPU 引擎仍显示 96–98%）。`common_autotune_apply` 现在把“模型大于设备且 `-ngl ≥ n_block`”视为 loader 默认、交回 fit 并打 WARN；`-ncmoe/-ot` 仍优先。同命令复测 Qwen3.6 **29.2**、Qwen4 **17.4 t/s**；PPL **6.7507**（c512/12 chunks，与 6.7566 同档）；`test-arg-parser` 通过。

② **Qwen4 QSA `indexer_sel` 预留 = `n_ctx × n_ubatch`**。256K/ub2048 时 10×1024 MiB sel + 10×512 MiB score，compute buffer **2176 MiB**（Qwen3.6 704），位移约 3 个专家层；`-ub 512` TG **16.1 → 20.0**，`-ub 256 --spec-type draft-mtp` **27.4（+70%）**（输出由 target 逐 token 校验）。修法是给 QSA reserve 加 cap 或稀疏 mask（需 PP A/B）。

③ **长上下文 PP 的 27% 是融合 `ATTN_PV`**（40k prompt，逐 op 22.8 s/85 s）；其 dispatch 只有 `(nq/8, nkv=2)` 个 workgroup，RDNA2 的 split_k 条件不覆盖 n=168–256。非融合回退再慢 2×（d8192 196.1 → 99.98 t/s）。其次为 QK 的 f32 反量化（~14%）与每层重建的 mask（~3%）。

④ **解码仍被 CPU 专家链与握手主导**：256K/4-token verify 一轮 75–90 ms，GPU **5–6 ms（7%）**，copies 28–39、submit 25–53；每次 128 token 有 **5,357** 次 `vk-sync`（合计 413 ms）。另有每请求 2×62.8 MiB checkpoint（15–33 ms/个）与 O(ctx) 的 prompt-cache 状态拷贝。以上均未在本轮改代码。

⑤ **1M 索引模型的自适应修复（已落地）**。用户命令只有 `-m Qwen4 -c 1000000 -at on`：QSA `indexer_sel` 的 `n_ctx×n_ubatch×2` 预留（4 GiB）使 fit 放 **0/42 层**（整模型 CPU，6.8 t/s）；窗口 MTP（8192 vs 1M）的 draft step 涨到 16–22 ms、verify 行付全量 QSA 扫描，实测 **19.3（无 MTP） vs 10.9（有）**。规则：索引模型 `n_ctx>262144` 时把 ubatch 折半到 `n_ctx×ub×2 ≤ device/16`（1M→256；512+ 在 1M 关 MTP 时 `ErrorOutOfDeviceMemory`）；索引模型 `n_ctx_target ≥ 64×draft window` 视为 verify-limited、默认关 MTP（可强制）。同一命令 **6.8 → 19.55 t/s**，57–84 token prompt **3.36 s → 1.11 s**；32K Qwen4 25.8、256K 16.3、Qwen3.6 1M 21.7，均无回归。把 fused top-k mask 强行启用反而更差（1M ub256：12.2 → 7.3），因为 mask 是稠密 `[n_kv,n_tokens]`；1M 的正确解法是稀疏/分块 mask，不是开关它。

⑥ **K/V 非对称量化（已落地）**。`build_attn_gemm_prefill` 曾把 K 的 stride 套到 V 上，K/V 异类型时构造越界 view（c512/c4096 PPL 直接 assert）；改为各用自身 `nb` 后混合量化可用。质量（Qwen3.6 PPL）：uniform q4/q4 在 c4096 **+0.66% 不过门**；q5_1K/q4V +0.21%；**q8_0K/q4V −0.03%**；c512 对应 +0.32% / +0.09% / +0.18%。规则：K 用预算内最高精度、V 固定 q4_0；≤64K 用 q8_0 K（32K Qwen4 27.69、Qwen3.6 36.98）；device-local 的 128–256K 带先保留 q4/q4（异类型多 0.3–0.7 GiB 会挤掉专家层：Qwen4 128K −8.5%、256K −30%，而固定放置时速度相同），≥512K host-visible 放开（512K Qwen4 q8K/q4V 20.65；1M Qwen3.6 q5_1K/q4V 21.4–22.7；Qwen4 权重 31.5 GiB，q5 组合偶发 OOM，回落 q4/q4 17.9–20.0）。host-visible 保留 2.5 GiB 余量、分配上限 7 GiB（8.7 GiB 的 1M q8 组合直接 OOM）。prompt cache 也按“权重+host KV 后剩余 RAM −1 GiB”封顶（1M 6925→1548/541 MiB）。auto 默认质量门：c512 **6.7631**、c4096 **4.8821**，均过门。

⑥ **仍缺的 TG**（目标 50）：10k 下每轮 ~110 ms ≈ CPU 专家 matmul 40（36 host 层）+ FA decode 15（1.5 ms × 10 层，微基准同形同值）+ 层间握手 ~25–40（`GGML_SCHED_TRACE` 在 256K verify 图上 copies 54 ms + submit 44 ms）+ head 7.5 + draft ~10。50 t/s 在 mean 3.1 下要求 62 ms/轮，即把每层成本压到现在的 1/3。8 GiB 卡在 256K 下最多容 3–4 层 GPU 专家（q4 KV 时可到 4 层），CPU matmul 无法再降；剩余空间全在握手/head/draft 的结构性手术上（持久 GPU 作业、head 融合、GEMV 内核），不是本轮的增量路径。

**R24（2026-12-05，1M `-at`：预填充达标、QSA 稀疏索引表、pin 判定修正）**：

① **1M 的 PP 有两个非算法瓶颈，均已修**。协议：`llama-cli -m <model> -c 1000000 -at on -f <10k prompt> -n 32`，同一会话。
- **pin 判定按主机份额**。旧规则用整文件大小 + 25% + 2 GiB（Qwen4：30.8 GiB 文件 → 需 40.5 GiB > 39.2 GiB），1M 必然回落 mmap；mmap 专家页未锁，权重上传实测 ~2 GB/s（`LLAMA_EXPERT_TRACE`：12.5 GiB/pass）。现在按 `host_bytes = file − dev_total` + 6 GiB 余量判定（Qwen4 1M：23.4 GiB 主机权重，可 pin）。Qwen3.6 1M/10k **PP 88 → 685**；Qwen4 1M **88 → 204**（fused mask 路径）。
- **QSA reserve 的 pool cap**。`indexer_sel` 是 `[n_ctx, n_ubatch]` f16，1M/ub2048 = 4 GiB/层。reserve 图的 pool 数现在封顶 `LLAMA_QSA_RESERVE_POOL_CAP`（默认 16384 pools = 64K tokens，score+mask 约 200 MiB/层）；ubatch 规则按 `(pool_cap×6 + top_k×4) × ub ≤ device/16` 计算，1M 恢复 **ub2048**（256 → 2048）。10k prompt 的运行时 pool 数 ≤ 2500，不会触发 realloc；更长的 prompt 由 gallocr 增长（真正 1M-token 预填充仍受 O(n_pool×tokens) 索引器限制）。
② **QSA 稀疏索引表（新路径，默认 prefill 启用）**。不再生成 `[n_kv, n_tokens]` 稠密 mask 再交给 FA 压缩，而是从 top-k 直接生成**升序 I32 索引表** `[n_sel, n_tokens]`（`ggml_flash_attn_ext_set_index_mask`）：pool 先 `argsort` 排序、展开成 kpool 个 cell，失活槽写 -1；Vulkan FA 跳过 compact，按表 gather K/V（`flash_attn.comp` 在 `USE_SPARSE && !MASK_ENABLE` 时把 -1 槽记为 -inf）。GQA 布局（一个 query 位置一个 workgroup）原本限 `N≤8` 的 decode；索引掩码在 prefill（`N>8`）也强制启用，逐 query 位置选路。
   实测（Qwen4 1M/10k，ub2048，pinned）：**PP 204 → 420**；`FLASH_ATTN_EXT` 每 2k pass **1169 → 299 ms（3.9×）**。decode（≤8 token）仍走 fused top-k mask，TG 不变。质量：Qwen4 c512/12chunks PPL 两条路径均 **7.8863（逐位一致）**；`test-backend-ops -o FLASH_ATTN_EXT`、`test-backend-sched`、`test-arg-parser` 通过。回退：`LLAMA_QSA_IDX_MASK=0`。
③ **强制 MTP 的 1M 边界（已定位，TG 40 仍不可达）**。`--spec-type draft-mtp` 此前不走自动分支，也就不设 draft window/ubatch（1M 下 draft KV 2 GiB）→ `ErrorOutOfDeviceMemory`；forced 路径现在补齐 window 8192 / ubatch 8 / n_max 3 的默认值，并把 NextN+draft context 计入 fit 预留。Qwen3.6 1M 强制 MTP 可运行（需 `-fitt 2048` 或等量余量；`--spec-draft-n-ubatch 2048` 时 PP 379/363）：**TG 17.6**（n=16）/ **15.6**（n=64，acceptance 0.78 / mean 3.26），**低于无 MTP 的 18.1**。同一内容 256K 自动 MTP：**PP 508 / TG 30.2**（acceptance 0.85 / mean 3.44）。1M 的 verify 一轮 ~175–188 ms（`GGML_SCHED_TRACE`，splits 128：CPU 130–143 ms + copies 34–38 ms），256K 同轮 ~147 ms；差别是 **host-visible KV** 与更多 host 专家层。CPU 专家并集在 5 行 verify 上就要 ~140 ms/轮，MTP 的摊销被它吃掉。Qwen4 1M 强制 MTP 仍 OOM（target KV 5.5 GiB + draft）。**结论：8 GiB + 39 GiB RAM 上 1M 的 TG 40 不可达**——25 ms/token 的预算里，host 专家链本身就要 ~35 ms/token（单行）到 ~140 ms/轮（verify）；MTP 在 1M 实测更慢。1M 要 40+ 需要把 KV 的热前缀放回设备（分层 KV/窗口驻留）并压缩 verify 的 CPU 并集，这是结构性改动，不在本轮。
④ **未变**：≤256K 的自动决策（ub2048、pin、KV 类型）与之前一致；Qwen3.6 256K MTP 30.2、Qwen4 ≤256K 的数值路径不变。`test-arg-parser` 通过；forced MTP 的 fit 预留只在显式 `--spec-type draft-mtp` 时生效。

**R25（2026-12-05，目标工况定标：1M 的 PP/TG 现状、ubatch 阶梯、TG 物理墙）**：协议：server，纯
`-m -c 1000000`（`-at` 默认开），10k prompt（`build/audit/prompt-10k.txt`，10,123 token），greedy n=32。

① **基线（R24 构建后）**：Qwen4 PP **436.5** / TG **16.6**（60.1 ms/token）；Qwen3.6 PP **680.7** / TG **18.1**（55.2 ms/token）。PP 600+ 只有 Qwen3.6 达标；TG 50 与两者都差 ~3×。

② **ubatch 阶梯（Qwen4 1M）**：ub2048 = 436/16.6；ub4096 = **500/16.3**（PP +15%，TG 噪声内中性）；ub8192 首个 decode `ErrorOutOfDeviceMemory`。Qwen3.6 1M ub4096 也 OOM（无索引层）。**规则落地**：索引模型且 KV host-visible（>262144 且 KV > 设备/4）时 ubatch 提到 4096，reserve 公式（≤ 设备/16）继续把关；256K（KV device-local）不触发。复测 auto：**PP 493.3 / TG 16.5**，与显式 ub4096 一致；`test-arg-parser` 通过。512K 同会话 A/B：ub4096 **PP 434.6 / TG 16.42** vs ub2048 PP 392.7 / TG 16.69（PP +11%，TG 中性；R23⑥ 的 512K 20.65 是短 prompt 协议读数，非本工况）。

③ **PP 的上传账（Qwen4 1M，`LLAMA_EXPERT_TRACE` + `GGML_VK_UPLOAD_TRACE`）**：每 pass 上传 34 host 层 × 3 张量 = **14.6 GiB**（2048 ubatch），copy 回调实测 ~1.8 s（17 ms × 101 次，**占 pass 4.82 s 的 ~37%——早前"3.2 s 上传主导"是外推错误**）。`GGML_VK_UPLOAD_TRACE`（累计口径）：memcpy **19-20 GB/s**（源是 Vulkan_Host 权重缓冲，链路健康）、聚合 **9.5-11 GB/s**、槽等待缓慢增长（128 拷贝累计 2.19 ms/次均值）——R3 的上传 ring 在 1M 正常工作，无 memcpy/staging 病灶可修。**A/B**：`GGML_VK_DISABLE_UPLOAD_RING=1` → PP 419.8 → 387.2、copy 17.9 → 25.1 ms/call（ring 有 8% 价值）；5 槽槽池（`GGML_SCHED_MAX_COPIES=6`，+368 MiB 设备）PP 493.3 → 502.7（噪声内）、TG 16.53 → 16.03——**前瞻深度不是杠杆**（与 R5"ring 加深无变化"一致），已回退。PP 的非上传部分 ~3.0 s/pass（ub2048），ub4096 下 ~4.9 s/pass 但每 token 从 1.46 降到 1.20 ms——ub4096 的 +15% 来自"上传/token 减半"与"每 pass 固定成本摊薄"各约一半。要到 600 需要：MoE 的 iq4_nl GPU 内核速率（非上传、非 DMA，占非上传的大头）或逐 op 剖析工具（`GGML_VK_PERF_LOGGER` 在 PP 断言，待修）。

④ **CPU 专家内核否定结果**：`tools/bench-mmid` 加类型参数实测 **IQ4_NL ≈ Q4_K**（batch1 0.092 vs 0.076 ms；batch2 **0.188 vs 0.253 ms**，iq4_nl 快 35%）——Qwen4 的 CPU 专家链是 DRAM 带宽墙，不是内核速率（R2 的"IQ4_XS 内核受限"不适用于 IQ4_NL），没有内核杠杆。

⑤ **decode 单轮分解（Qwen4 1M，2k 位置，无 MTP，`GGML_SCHED_TRACE`）**：**58.1 ms/token = 图 50.0（copies/握手 27.0 + submit 22.4 + sync 0.5；gpu 桶 7，cpu 桶 15.5）+ 采样等 ~8**。CPU 专家 34 层 ≈ 19-20 ms，与 bench_mmid 同形（batch2 7.7 MB / 0.188 ms × 3 张量 × 34 层 ≈ 19 ms）一致，即已贴带宽墙。**TG 50 @1M 的结构结论**：20 ms/token 预算里仅 CPU 专家链就 ≥ 19 ms（34 host 层是放置下限，设备无余量再加层），握手 27 ms 即便再压 40% 也不够；要 50 需要 ≥ 25-30 层专家上 GPU（13-16 GiB，卡只有 8 GiB）或 CPU 链减半（带宽墙），两者本机都不可行。1M 的现实 TG 上限 ~25-30（握手/采样尾部还有增量空间）。`GGML_VK_PERF_LOGGER=1` 在 1M decode 会把轮时打乱到 1.75 s/token（66 splits 每 op 日志开销），不可用于绝对值，只能看相对占比。

⑥ **router-at-4K A/B（同会话配对，digit n=128）**：auto 默认 **TG 39.4** vs `LLAMA_MOE_CPU_ROUTER=1` **38.2**——中性偏负，与 R7 的"短 ctx 无代价"一致，**auto 的 ">8K 才启用 router" 规则维持不变**（R17 手调 52.3 与 auto 的差距不是 router）。测量插曲：一次 B 轮读到 PP 5.3 / TG 6.3，复跑恢复 38.2——是 aria2-next/rayburst 存在时的瞬态下载风暴（[[bench-environment-noise]] 的既知噪声），配对复测规避。**口径①（交互 TG 50）的现状**：auto 实测 35-43（digit/count 内容，acceptance 0.59-0.71 波动），R17 手调 52.3 需要人工循环内容 + mean ≥6.5；auto 距 50 的差距在内容 acceptance（KV 类型 q8K/q4V vs q8/q8 是敏感项，但 V-q4 是质量规则的一部分，不为此翻转），结构性手段只剩树形 draft 提 mean（多轮工程）。

⑧ **PP 逐 op 归因（更正版）**：PERF_LOGGER 实际覆盖 PP——插桩证实 PP split 图到达 logger 块（nodes=1090，query_idx≈500，expired=0），此前"静默无输出/PP 断言"是 grep 只看文件尾部与旧构建的误读。Qwen4 1M/2k prompt（ub2021，1 pass，logger 开销 ~5×）的 top ops（合计 GPU 时间 ~1.3-1.5 s/pass，与"上传 1.8 s + 计算 ~1.3 s"的 pass 模型一致）：

| op | 总时间 | 归属 |
|---|---:|---|
| FLASH_ATTN_EXT（QSA 稀疏预填） | **351 ms** | 10 个 QSA 层，~35 ms/层/pass——**PP 最大的单项** |
| MoE 合计（iq4_xs gate/up、q4_K/q5_K down） | ~600 ms | **6.9-7.9 TFLOPS**（微基准 2.99 是小 batch 形状；PP 实跑很快） |
| 稠密 MUL_MAT q8_0（m=12288 等） | ~110-330 ms | **9.2 TFLOPS，GPU**（更正：早前"~300 GFLOPS、CPU-resident dense"是把行内 total 误读为单次耗时的假象，且 buf-trace 证实权重在 Vulkan1、b=0） |
| GATED_DELTA_NET / DSV4_HC_PRE+POST / GET_ROWS | 108/120/100 ms | Qwen4 结构项 |

**PP 剩余的第一杠杆是 FLASH_ATTN_EXT 稀疏预填内核**（351 ms/pass，QSA 层的逐 query workgroup 结构与 R23③ 的 ATTN_PV 同类并行度问题）；MoE 与 dense 都在各自速率附近。Qwen4-vs-Qwen3.6 的 1M PP 差距（493 vs 681）由此组合解释：QSA 层的 FA 项 + 每 pass 上传 18.8 vs 16.4 GiB。FA 稀疏预填的内核改造（workgroup 布局 / KV split）是 shader 级工程，本轮未实施。

**R8（2026-11-29，bench 口径修正 + P0-2）**：① **R7 的 bench 塌陷归因修正**。旧 `llama-bench:test_prompt` 在 PP 时把全部 token 标为 output：每 pass 额外计算 2048 行 LM head，并保留 `n_batch×n_vocab×4 ≈ 1.24 GiB` 的**热** logits 输出 buffer；同时 worst-case reserve 按 `n_batch` 预留 1.16 GiB（**冷**，分配后不读写）。修复（`test_prompt` 只输出最后一行 + `n_outputs_max=1`）后：10.4k 协议 ncmoe 30 **125.5 → 228.5**（31 256.5，与旧值一致）；16k（d6000+p10000）悬崖从旧记录 ~30–31 移到 **29→30**（28/29: 74/76；30–33: 127–134）。单独恢复 1.9 GiB reserve 在 ncmoe 30/31 上无差异（127.95 vs 127.45；132.90 vs 134.36）→ **reserve 是记账问题，R7 的 bench 2× 塌陷来自热 logits/LM head，不是 slot 分配时机**。② **P0-2**：槽池在 context 初始化、output/KV/compute 之前分配（`LLAMA_MOE_EAGER_SLOTS=0` 回退 lazy，lazy 仍兜底）；**MTP context 只扫描 NextN 层**——否则 draft 会为 target 的 trunk host 专家层再建一份 528 MiB 池，实测 10k TG **8.4 → 23.3**；eager/lazy 在 16k bench（134.36 vs 133.86）与 10k CLI（23.6 vs 23.3）均中性；fit 记账收紧为 `op_offload && n_ubatch≥32 && n_part>0`。槽池实际 **528 MiB**（Q4_K_XL，ncmoe≤33；最大 host 单张量 176 MiB×3）/ **630 MiB**（-cmoe/41；210×3）——文档此前 486 MiB 偏低。③ 10k CLI 复核：PP 237–238、TG 21.9–23.6（acceptance 0.70–0.75 / mean 3.10–3.26），与 R7 的 27.9 差异主要来自 acceptance/mean-len，长 ctx 无塌陷。④ PPL 门（Q4_K_XL 本文件口径）：gpu-split **6.7566** / cache **6.7566**（逐位一致）/ CPU **6.7451**（−0.17%），PASS；cache 不改变数值路径。P0-3（used 掩码按 ids 指针缓存）经复核为上游 `copy_experts.reset()` 已限定在单图内，**非缺陷**。⑤ P0-4：host-weight 拷贝的回退路径（view 或大于槽步长）此前仍按 slot 事件同步，跳过紧邻 split 的 WAR；现按输入记录 `inputs_pooled`，回退输入改等最近事件。强制回退（`-ot '^output\.weight=CPU'`）的 1-chunk PPL 7.6176 与正常路径一致；全量 PPL 门与修复前逐位一致。详见 `analysis/05-perf-logic-audit.md`。

否决：`LLAMA_MOE_CACHE_WITH_MTP=1`（绕过 MTP 自动禁 cache，代码已留 env 门控）：448 MiB 池被 verify 批打穿（4 token×8 选择 ≈28-32 个不同专家/层/轮 vs ~8 槽，逐层 ids 回读+全管线排空），10k 实测 TG 4.05 vs 4.9、PP 27.6 vs 56.7，纯负。

**R1**：MTP 下 `--moe-cache-mib` 纯负收益（19.1→17.2/12.8），已在 common 层"投机时自动禁用"。
**R3**：① `ggml-vulkan.cpp` 异步上传 ring：2 槽系统内存 staging + timeline 保序，memcpy 流 4.3 → ~13 GB/s（`GGML_VK_DISABLE_UPLOAD_RING` 回退）；② `llama-context.cpp:sched_copy_experts` 大 batch 整层上传：选择数 ≥ `LLAMA_MOE_ALL_USED_MIN`(默认4)×n_expert 时跳过 ids 回读+每层排空（优惠券收集，浪费 <2% 字节；decode 不触发）。PPL 6.8903/6.8903/6.8902 PASS。
**R4**：`ggml-backend.cpp` 默认创建 per-backend events 但 `n_copies` 保持 1（不为 375 MiB 拷贝开多份 galloc）；`split_graph` 按图内容判定 `use_events`（仅含 host-weight 输入拷贝的图，即 PP；decode 走旧路径）；`copy_input` 同步点与 split record 全部门控。`GGML_SCHED_EVENTS=0` 回退。pp2048 单 pass 构成：copies 2882/3814 ms ≈76%、submit 17 ms、sync 1.5 ms（并发 DMA ~4.2 GB/s vs 裸 13.2）。mlock 与默认载入差异消失。
**R5**：`ggml_backend_sched_set_alloc_copy_callback` — 应用侧（`llama_context::sched_alloc_weight_copy`）为 host-weight 拷贝提供设备缓冲槽，scheduler 每 split 轮转槽号；每 split 只 record 一个事件（权重 split record 槽事件、其余 record event 0，`last_ev_slot` 记录最近者），一次拷贝只等"同槽上一次读者"（N-1 个 split 之前）。关键：**必须 3 槽**——每层 3 次拷贝（gate/up/down），2 槽时 gate 与 down 撞槽 → down 的 DMA 必须等本层 gate 算完（643 t/s）；3 槽按 gate/up/down→0/1/2 轮转，每次拷贝只等上一层同槽算完（674）。槽区在单个 per-backend 缓冲里、步长=最大 `*_exps` 张量（136 MiB）×3 = 408 MiB（比 2 槽分 layout 的 492 MiB 更省显存）。PPL 全 3 配置逐位一致（`-ncmoe 41` 上传全部层，已覆盖上传路径）。

## 4. 否决与教训

**反模式（勿做）**
- `-t 16`：SMT 与 expert 核竞争（tg 4.2 vs 8 线程 8.1）。
- **R6：MTP decode 对任何影响精度的改动罚两次**。Q4_K→Q3_K CPU 层重量化（字节 −28%，CPU matmul 轮时 94→89 ms ✓）但双重量化噪声把 acceptance 0.850→0.788（mean len 3.53→3.34，−5.4%）→ TG 36.5/37.4 vs 37.5/37.7，**净负**。同机制：q8 KV 也会动 acceptance。速度类优化必须保持数值路径不变（S1/presync 类），质量类改动要在 acceptance 维度上重新估值，不能只看 PPL。
- 默认 mmap 载入专家：68 pp / 12.3 tg（pinned 136/14.9）。
- `--moe-cache-mib` 与 MTP 同开（已自动禁用）。R20：即使修好 `--moe-cache-cpu-share`（满池冻结、每层配额）仍负 5–20%——`cpu_share=1` 的命中项在 GPU 上与 CPU 未命中项并发计算，但每层多出的 split 边界要付 4 个 WDDM 小拷贝（0.15–0.35 ms/个），25–30% 命中只省 0.3 ms/层（28 MB 工作集里的 ~8 MB）。这条路在单卡 8 GiB 上被"每层交接成本 ≈ 每层 matmul 的 1/3"封死；需要 ≥60–70% 命中才可能转正，而可用显存只够 ~6 个专家/层。
- **`-cmoe` 与 `-ncmoe` 同开**：`-cmoe` 覆盖 `-ncmoe`（29 层：28.6 → 21.3）。
- `-ncmoe` 过小：溢出后反复换入换出，比全 CPU 还慢（26:19.9，24:18.9）。
- MTP `n_max` 4（13.6）/ 2（15.0）；3 最优。R6 复确：真实prompt 22.9→20.5→17.1（每多一个 draft = +1 pass head ~2 ms + verify batch 增大推高 CPU 逐对反量化）。专家放 iGPU（pp 85.8 / tg 10.1）。
- **R6：`LLAMA_MOE_CPU_REPACK` 在 Q4_K 文件上也是负收益**（36.9 vs 37.5，且 8x8 gemm 布局的数值路径不同：acceptance 0.885 vs 0.850）。IQ 内核慢是**算反量化**，不是布局 —— repack 治不了 decode。
- R6：`-t 7`（给提交线程留核）无益：39.5/39.9 vs `-t 8` 40.6。R20 在 256K/n=32 复测：t=8 29.7、6/7 = 29.1、5 = 28.3。
- R20：`-fitt 160`（边距 192→160 MiB）在用户 256K 配置下能多放一层专家（6453→6933 MiB），但 TG 29.1/30.5 vs 29.5/29.8 中性，剩余 445 MiB 贴着 WDDM 驱动保留区（视觉请求/换页风险），不设为默认。
- "缩 ubatch 腾显存换 GPU 层"：`-ub 512→32` 仅省 26 MiB，不够一层（375 MiB）。
- **R19：量化 MTP draft ctx 的 KV / 缩小 draft ubatch 换显存**：draft KV 用 q4_0/q8_0 后 TG 会掉到 0.03–8 t/s 级（量化 KV 在 MTP draft 路径上的退化），draft ubatch 1024 在 256K 首个 ubatch 掉到 127 t/s 并 OOM。draft ctx 的 f16 KV + 2048 ubatch 不能动；256K 的专家放置空间只能靠 `-c` 档位或更大的卡换取。
- **R7：大 ctx 下贴显存悬崖调 `-ncmoe`**：KV+compute 变大后悬崖位置上移（`-c 16384` 时 ncmoe 31 仍过载），过载不只掉速（PP 125→2.07× 差距）还可能触发 `ErrorDeviceLost` 驱动崩溃。每个 `-c` 档位都要重扫悬崖位置（见 §3 R7 与 §6 复现命令）。
- **用户裁决（2026-11-26）：不做多卡专家切分/并行**。原 §7 的"两卡专家行切分"作废；§7.1b 的"iGPU 层块专家"同属多卡专家放置，一并冻结。单卡 dGPU + CPU 是本 fork 的既定边界。

**已实现、env 门控、默认关闭**
- CPU IQ4_XS 16×1 repack + AVX2 gemv（`LLAMA_MOE_CPU_REPACK=1`）：数值精确但 pp -32% / MTP -7%（带宽受限，换内核无用）。顺带抓掉 int16 累加溢出 bug——**kernel 改动必须 PPL/bit-exact 校验**。
- 整段 MoE 子图下沉 CPU（`LLAMA_MOE_CPU_ROUTER=1`）：split 合并成功、ids 回读消失，但 CPU 小算子 +45 µs/层 → 端到端 -2~-3%。单视图修复保留（copies -3 ms/round）。

**否决的设计**
- 预测式路由：decode 既无专家上传也无 ids 同步（`LLAMA_EXPERT_TRACE` 不触发），可省 stall 仅 0.01 ms/轮。
- events 无条件启用：每个 split 的 record 强制提交+信号 → TG -2~3%；必须按图门控。
- 每 graph 一次同步替代每拷贝同步：**PPL 全 NaN**。根因是 RAW——split j 的拷贝必须等本图生产者算完；事件等待在设备队列上同时覆盖 RAW 与 WAR，是正确替代。
- 2 槽 ping-pong：gate 与 down 同槽，down 的 DMA 仍按本层串行 → 643 t/s（3 槽 674）。
- 每个权重 split record 两次事件（event 0 + 槽事件）：726→643 之间无差异，实测中性；改成每 split 一次即可（已改）。
- 上传 ring 加深到 4 槽：无变化（瓶颈不在管线深度）。
- `-lm mmap+mlock`：memcpy 3 → 14 GB/s，pass 时间不变 → 稳态下 memcpy 不是限制。
- 显存余量：`-ncmoe 30`（腾 750 MiB）反而 638 < 644 → 不是显存换页问题。
- **内存账本与两个 host 缓存的预算（2026-12-04，R23，详见 `docs/memory.md`）**：上下文检查点存的是循环状态（62.8 MiB/个，与 ctx 无关），prompt cache 存整份状态（10k token 260 MiB、256K ~3.5 GiB），二者按 RAM 定价后 20×10k 会话 peak private **33.31 → 30.70 GiB（−2.6 GiB）**，PP/TG 不变。**设备侧没有免费余量**：权重槽 3→2 省 210 MiB 但 PP −8%（与本节"2 槽 ping-pong"一致），`-lm mmap` 省 18.9 GiB 私有提交但 PP −12.6%/TG −6%，256K 关 MTP 省 973 MiB 但 TG 31.0→19.0；`ffn_moe_weighted` 原地乘在第一轮 forward 上访问越界（已回退）。

**测量注意**
- `GGML_VK_PERF_LOGGER=1` 在 PP 会触发 `compute_ctx.expired()` 断言（split 级批提交与日志器不兼容），**decode 下可用**（R6 验证）。首次出现的慢值（FA 2.7 ms、TOP_K 2.4 ms）是 pipeline 冷编译，稳态 FA 119 µs、TOP_K 23 µs。新增 `GGML_VK_REC_TRACE=1`：每 op 的 host 侧录制耗时。
- L2 trace（`GGML_SCHED_TRACE_L2`）的每次拷贝数字含 fprintf ~40-100 µs 虚增，看相对值。
- 热漂移：跨会话数字差 ±5-10%，对比一律同会话 A/B（R6 全部配对测量）。
- 曾在 `-ub 1024` 观测到 53 t/s "断崖"，复跑为 409——是残留进程占显存的环境噪声，不是代码问题。测量前确认无残留 llama 进程。

## 5. 环境开关速查

| 变量 | 默认 | 作用 |
|---|---|---|
| `LLAMA_MOE_ALL_USED_MIN` | 4 | 大 batch 跳过 ids 回读的阈值（×n_expert 个选择） |
| `GGML_SCHED_EVENTS` | 1 | `0` = 回退到无事件同步 |
| `GGML_SCHED_PINGPONG` | 1 | `0` = 关掉 host-weight 轮转槽（拷贝回落到 galloc 区） |
| `GGML_SCHED_NO_WAR_WAIT` | 0 | **仅探针**：跳过 WAR 等待测重叠上限，结果无效，勿用于生产 |
| `GGML_VK_DISABLE_UPLOAD_RING` | 0 | 设 1 回退同步 staging 上传 |
| `GGML_VK_UPLOAD_TRACE` | 0 | 上传路径 wait/memcpy/submit 拆分与 GB/s |
| `GGML_SCHED_TRACE` / `_L2` | 0 | 调度器 sync/copies/submit 汇总 / 每次拷贝明细 |
| `GGML_SCHED_PRESYNC` | 1 | `0` = 关掉 R6 的 split 内合并预同步（回退逐拷贝同步） |
| `GGML_SCHED_PREFETCH_TRACE` | 0 | R16 的层间异步交接：每 40 次打印 get/record 平均耗时 |
| `GGML_VK_REC_TRACE` | 0 | Vulkan 每 op 的 host 侧录制耗时（R6 证实 decode 下录制仅 ~0.2 ms/图） |
| `LLAMA_EXPERT_TRACE` | 0 | 专家上传调用、ids 回读、字节数 |
| `GGML_CPU_PERF_LOGGER` / `GGML_CPU_MOE_TRACE` / `GGML_VK_PERF_LOGGER` | 0 | 每 op 耗时 |
| `LLAMA_MOE_CACHE_MAX_BATCH` | 32 | moe-cache 批量门限 |
| `LLAMA_MOE_CACHE_WITH_MTP` | 0 | 1 = MTP 下保留 moe cache（R7 实测纯负，留 env 仅防重试） |
| `LLAMA_MOE_CPU_REPACK` / `_PLAIN` / `_ROUTER` | 0 | §4 的实验路径（`_ROUTER=1` 见 §1 长prompt/TG 优先配置，R7 复测短 ctx 无代价） |
| `LLAMA_MOE_ROUTER_DEV_MIN` | 64 | ≥此 token 数的图走设备侧 router 影子副本（`_ROUTER=1` 时 PP 免 CPU 路由税）；`0` = 全部走 host 单片（旧行为） |
| `LLAMA_SPEC_FUSE_CATCHUP` | 1 | MTP catch-up 融合：0=eager 对照，1=fused（默认，+2.6% TG），2=fused+trace；见 §7.1a 图级重做记录 |
| `LLAMA_SPEC_DRAFT_HEAD_QUANT` | 不设（关） | MTP draft 专用的 head 副本类型（`q4_0`/`q5_1`/`q8_0`/…，显式指定才建；`none` = 关）。draft 只提案、target 逐 token 校验，输出不变；需按 §1 R17 把 `-ncmoe` 下移 1–2 层，余量不足时自动拒绝（§7.0c） |
| `LLAMA_ATTN_GEMM` | 1 | `0` = 预填充注意力回退 flash attention（对照/排障） |
| `LLAMA_ATTN_GEMM_MIN` / `_MIN_KV` | 512 / 4096 | GEMM 预填充路径的启用阈值（token 数 / KV 列数） |
| `LLAMA_ATTN_GEMM_BUDGET` / `_BLOCKS` | 16M / 16 | 单块分数缓冲的元素预算 / 每次最多 query 块数（显存 ↔ 节点数权衡） |
| `LLAMA_KV_RESERVE_CAP` | 12288 | reserve 图的 n_kv 上限（运行时超出会触发一次 compute buffer 重分配） |
| `LLAMA_KV_HOST_MEM` | auto | KV 放 host-visible 内存：`1`/`0` 强制，未设则按"KV > 设备内存/4"自动 |
| `GGML_VK_SYSMEM_DEBUG` | 0 | 打印设备内存堆/类型表（排查 host-visible 分配落点） |
| `GGML_VK_FA_BR` / `_BC` / `_RS` / `_STAGE` | — | FA tile/staging 实验覆盖（实测对预填充 310 GFLOPS 墙无效，保留作探针） |
| `GGML_VK_FA_SPLIT_K_WGS` | 2 | decode FA 的 split_k 目标 workgroup/核数（2 已最优，4/8/16 单调变差） |
| `LLAMA_SPEC_SKIP_MIRROR` | 0 | **仅诊断**：跳过 draft ctx 的预填充镜像（PP +22%，但 draft KV 为空、acceptance 退化） |
| `LLAMA_SPEC_TRACE` / `LLAMA_SRV_PROC_TRACE` | 0 | MTP 镜像 / server 每次 `llama_process` 的分段时间 |
| `LLAMA_GRAPH_BUILD_TRACE` | 0 | 每 ubatch 的图构建/分配/set_inputs 耗时（定位 host 侧开销） |
| `LLAMA_RESERVE_TOP` | 0 | reserve 图里最大的 25 个张量 |

## 6. 复现

```
python scripts/bench/bench_moe.py --only ppl --strict      # 质量门（3 配置）
python scripts/bench/bench_moe.py --only ncmoe --ncmoe-values 41,36,33,30,28,26
python scripts/bench/bench_moe.py --quick --only bench,mtp
build/bin/llama-bench.exe -m <model> -p 2048 -n 0 -r 1 -b 2048 -ub 2048 \
  -ngl 99 -ncmoe 28 -dev Vulkan1 -t 8 -fa 1 -o md                # pp2048
# R7 长prompt工况（10k prompt 全链路 + 显存悬崖扫描）：
$sent = "The quick brown fox jumps over the lazy dog near the river bank. "
($sent * 715).Trim() | Set-Content -NoNewline prompt-10k.txt     # ~10016 tokens
build/bin/llama-bench.exe -m <model> -p 10000 -n 0 -r 1 -b 2048 -ub 2048 \
  -ngl 99 -ncmoe 30,31,33 -dev Vulkan1 -t 8 -fa on -ctk q8_0 -ctv q8_0 -o md  # 悬崖定位
build/bin/llama-cli.exe -m <model> -ngl 99 -ncmoe 33 -dev Vulkan1 -t 8 -lm none \
  -st -c 16384 -ctk q8_0 -ctv q8_0 --spec-type draft-mtp --spec-draft-n-max 3 \
  -ub 2048 --temp 0 --top-k 1 --seed 1234 -n 256 -f prompt-10k.txt           # 10k 全链路
# R9：256K ctx + 10k prompt（KV 自动 host-visible，GEMM 预填充默认开启）
build/bin/llama-cli.exe -m <model> -ngl 99 -ncmoe 33 -dev Vulkan1 -t 8 -lm none \
  -st -c 262144 -ctk q8_0 -ctv q8_0 --spec-type draft-mtp --spec-draft-n-max 3 \
  -ub 2048 --temp 0 --top-k 1 --seed 1234 -n 64 -f prompt-10k.txt
# （LLAMA_MOE_CPU_ROUTER=1 时长 ctx TG +13%；LLAMA_ATTN_GEMM=0 回退 FA 做 A/B）
```

## 7. 下一步

### 7.0a 若要达到 TG 50：运行时重设计（用户 2026-11-29 提议；R16 更新剩余预算）

**R17 更新：短 ctx 的 50 已达成**——把 draft 的 LM head 换成 Q4_0 副本（§7.0c），draft 项（下表 mean-1 × 3.5 ms 中的 2.5 ms 是 Q8 head 的 GEMV）减半，`ncmoe 33 / n_max 5` 下 n=256 实测 **TG 52.3–52.9**（下界表未含此项收益）。256K 的结论不变：draft 在 n_max 3 时只有 ~8 ms，下界 42.8 仍低于 50。

**R16 结论：在实测工况内容下，TG 50 在 256K/10k 不可达（可证明），短 ctx 的理论上限 ~54 t/s。**
把单轮拆成"不可压缩的 GPU/CPU 计算"与"可压缩的边界开销"（全部为实测值，非估计）：

| 项 | 256K/10k（n_max 3，4 行 verify，38 host 层） | 短 ctx c4096（n_max 5，6 行，31 host 层） |
|---|---:|---:|
| CPU 专家 matmul（`bench_mmid` 同形：4 行 0.393 ms/张量，6 行 ~0.55） | 38×3×0.393 = **44.8** | 31×3×0.55 = **51** |
| GPU 注意力（FA 解码 0.74 ms×10 + delta ~0.45 ms×30） | **21** | **16** |
| verify LM head（540 MB q8_0 @ 215 GB/s） | 2.5 | 2.5 |
| draft（mean-1 次 LM head + MTP 层，每次 ~3.5 ms） | 2.27×3.5 = **8** | 4.08×3.5 = **14.3** |
| 采样/accept（`-bs` 时 ~0.1 ms） | 0.1 | 0.1 |
| **下界合计** | **76.4 ms** | **84** |
| **TG 上限 = mean / 下界** | 3.27/0.0764 = **42.8** | 5.08/0.084 = **60** |
| 实测 | 27.9（=上限的 65%） | 40.6（=上限的 68%） |

- 256K 的上限 42.8 **低于 50**，且这个下界假设所有边界开销（每层 submit/fence、CPU→GPU 上传、GPU tail）为零——WDDM 下每层至少一次提交+等待（~0.1–0.2 ms × 38）。所以 50 t/s 在该工况内容（greedy 实测 acceptance 0.76、mean 3.27，且文本是确定性的）下不可达；R15 的 36.0 来自 acceptance 218/218（mean 6.74）的内容，同一公式下 7 行的上限是 6.74/0.1265 = 53，仍然贴着上限。
- 短 ctx 的上限 ~60，50 需要达到上限的 83%（即把剩余 ~30 ms 边界开销压到 ~13 ms）。可行但需要单次提交执行器；CPU matmul（DRAM 墙）与 GPU 注意力（R14 内核最优）不能再降。
- 提高 mean（树形 draft）不会改变这个结论：verify 行数增加使 CPU matmul 项按行数增长，边际收益与边际成本在实测扫描（n_max 3/5/6/7/8）里已经打平（短 ctx 40.3–41.8 平台，256K 22.9–28.5 且随深度下降）。
- **单次提交执行器：已实测，收益只有 ~2%（不是估计）**。实现方式：调度器 prefetch 的 GPU→CPU 读回改为"事件驱动延迟读回"——DMA 记在生产者 split 的提交里，宿主机 memcpy 在消费者 `event_synchronize` 时执行，staging 槽只在事件同步后回池（约束了复用，`GGML_VK_DISABLE_DEFERRED_READ=1` 可回退）；每层 GPU→CPU 的提交从 2 次（get 内部的整后端 synchronize + event record）降为 1 次。同二进制交错 A/B（短 ctx，n=128）：关闭 40.4/40.2/39.3，开启 41.3/40.2/41.2（**+2%，区间重叠**）；256K 中性（27.8）。PPL 逐位一致，`test-backend-sched` 388/388。**结论**：每层 wall time 由"GPU 注意力暴露 + CPU 专家 matmul"主导，提交/同步的账面成本远小于先前按 split 计时推断的 ~15 ms；执行器方向最多再拿 2–3%。短 ctx 的现实上限因此 ~42–43，256K ~28–29，**50 在所有配置下都不可达**。


R16 已把"每层握手"里的重复提交/synchronize 压掉 4%（256K）：256K/10k 现在约 **105–110 ms/轮**，其中 CPU 专家 matmul ~44、GPU 注意力 ~20、握手/上传 ~18、draft ~12、杂项 ~8。CPU 端（Q4_K/Q5_K MUL_MAT_ID 已贴 kernel 速率：同形 microbench 4 token = 1.18 ms/层，3 token 的 gate 张量 0.39 ms）与 GPU 端（FA 解码 0.74 ms/层 @10k）都在各自下限附近，**再往下只剩两类杠杆**：① 同 draft 成本下提高 mean——树形/多候选 draft（MTP 头每步可以批量验证 top-k 子节点，verify 端需要树形 mask），这是唯一能在不降质量的前提上把 mean 从 3.3 推到 4.5+ 的结构改动；② 换更快的 CPU 专家内核（需要 AVX-512/VNNI 之类本机没有的指令，或换平台）。

<details><summary>R10a 时的原始分析（保留）</summary>



本轮实测把目标写成了一条可执行的工程规格。10k prompt 下一个 verify 轮的**无开销下界**是逐层串行链（注意混合结构：40 层里只有 10 层是全注意力，`full_attention_interval=4`，其余 30 层是 gated delta net，每层 GPU 成本 ~0.15 ms）：
`10×0.60 + 30×0.15 + 36×1.1 (CPU 专家 matmul) ≈ 6 + 4.5 + 40 = 50.5 ms`，
再加 head 7.5 + draft 10 ≈ **68 ms/轮 → 47.6 t/s（36 host 层）**；34 host 层（q4 KV 下可放 6 层 GPU 专家）时 ≈ 65 ms → **50 t/s 边缘**。
现状 93–106 ms 多出的 **30–40 ms 全部是每层的握手**：`GGML_SCHED_TRACE` 显示 copies 42 ms（等本层 attention 的 RAW）+ submit 7 ms + 每 split 的 WDDM 往返。
因此唯一的 50+ 路径是把「提交」与「计算」真正重叠（并配合 §7.0a 下面的放置）：

1. **双队列流水执行器**：scheduler 把每层拆成 GPU 任务（attention、GPU 常驻层 MoE）与 CPU 任务（host 层 MoE），由提交线程与 CPU worker 线程并行消费；层间依赖用设备时间线信号量（已有 `ggml_backend_event_*`）+ host 侧自旋标志，不再每次 `vkQueueSubmit` + fence。
2. **激活双缓冲**：`attn_post_norm` / `ffn_moe_down` 的跨设备交接用 2 份缓冲，允许提交提前一层，CPU 不再阻塞在「等 GPU 本层」。
3. **上限**：36 host 层下界 47.6 t/s，34 host 层（6 层 GPU 专家 = 2.9 GiB，q4 KV 时 256K 可容纳）约 50 t/s；30 host 层约 53 t/s。所以**重设计 + 更激进的放置**能把 256K/10K 推到 50 档，但没有任何余量——2 GiB 级别的额外开销（例如 16 ms/轮）就会把它打回 45。

</details>

注（R16）："34 host 层"这条假设在 8 GiB 上无法成立——R16 实测把 q4_0 KV 放 host 腾 1.5 GiB 后 ncmoe 34–36 仍只有 25.5–26.6（PCIe 读 KV 的代价 > 多出来的 GPU 层），`LLAMA_KV_RESERVE_CAP` 缩 compute buffer 会让 PP 塌掉，所以放置空间已经封死。

### 7.0a1 双队列流水执行器：实施规格（R16，未实施）

唯一能把 GPU 注意力暴露（短 ctx 实测 19 ms/轮，256K 27 ms）藏起来的机制，但必须行分块（strict 链：attn_i → moe_i → attn_{i+1}），实现面如下：

1. **行分块图**（`src/llama-graph.cpp`，只对 decode verify 图、n_tokens ≥ 4、env 门控）：每层把 attention 与 MoE 拆成 A=[0,K)、B=[K,n) 两个子图。q/mask/残差用 `ggml_view_*` 沿 token 轴切；FA 的 mask 用 `[n_kv, n_tokens]` 的行视图；KV 写入按行视图 SET_ROWS，B 的 FA 读 A 刚写的 K/V（同一队列内顺序保证）。依赖：`attn_B(i)` 依赖 `attn_A(i)`（A 的 K/V）与 `moe_B(i-1)`，**不依赖 `moe_A(i)`** —— 这就是可重叠边。
2. **两线程调度器**（`ggml/src/ggml-backend.cpp::compute_splits`）：CPU split 投递到 worker 线程；主线程继续提交后续 GPU split，提交前只等待"其输入引用了该 CPU split 输出"的那些 worker（用 split 输入张量指针与在飞 CPU split 的输出集合求交）。WAR 复用仍由现有 galloc/事件规则约束；CPU split 的输出上传改用 R16 的 event-ordered 读回/上传路径。
3. **验收门**：`test-backend-sched` 388/388；PPL 逐位 6.7566；`scripts/bench/bench_moe.py --strict`。
4. **分块税实测（R16, `bench_mmid`）**：batch 3 两次 = 0.549 ms vs batch 6 一次 = 0.541 ms，**+1.5%**（不是预估的 +10–17%，优惠券收集在 3+3 行时几乎不增加并集）。这使执行器的预期显著变好：短 ctx 的 CPU 专家 51 ms → 51.8，可藏的 GPU（注意力 19 + 尾部）若被完全隐藏，一轮 ≈ CPU 52 + head 2.5 + draft 16 + 最小握手 ≈ 75–80 ms → **~63–67 t/s**；被隐藏的 GPU 侧需确认每层分块后的 FA 开销（2×K/V 读，4k KV 下 ~0.65→1.3 ms/层）仍低于 CPU 的 1.65 ms/层 —— 成立但余量不大。**256K 仍受 CPU 专家 45×1.015 + 可藏 GPU 22 的限制，理想 ~47.5 < 50**。
5. **实现状态：已实现并实测，失败回退（R16 收尾）**。`LLAMA_VERIFY_CHUNKS=2`（图，逐层 A/B 两 chunk 的 attention/MoE/残差 + 每 chunk 的 FA mask 视图、k/v-idx 视图、M-RoPE positions concat、量化 KV 的 Hadamard 旋转、delta-net 递推状态的 chunk A→B 快照重映射、host-expert MoE 尾部钉在 CPU）+ `GGML_SCHED_CPU_OVERLAP=1`（CPU split 走 worker 线程，按输入/节点指针与在飞 CPU split 输出求交决定提交）。两线程重叠确实回收了串行块图里 ~30–40 ms，但**结果更差**：短 ctx TG **23.8**（acceptance 0.664、mean 4.23；基线 42.4 / 0.82258 / 5.08），split 数 64→126，单轮 115–135 ms（无 worker 138–181）。**根因**：每个 chunk 的 attention 几乎等于全 batch 的代价（K/V 扫描重复），每层 GPU 计算约翻倍，轮次从 CPU 受限变成 GPU 受限（~2.4 ms/层）——§7.0a1 第 4 条的 "+1.5% 分块税" 只覆盖了 CPU matmul，没有覆盖 FA 的 K/V 重复读。另外 chunk 版数学非逐位（2–3 行的 FA/GEMM tiling 不同）：`-ub 4` 下 PPL 6.8124 vs 同 ub 未分块 6.7819（+0.45%），greedy MTP 的 acceptance 从第 3 轮起级联偏离。实现保存在 `git stash "verify-chunks-executor-wip"`。**结论：TG 50 在本机不可达——不是没试，是试了并测了。** 为什么这不是"这一种设计不行"而是结构结论：解码链里 CPU/GPU 的唯一独立性来自**行分块**（attn_B 只依赖 attn_A 的 K/V 与上一层的 B，不依赖 moe_A）；按 head 分（GQA 的 q 组 / kv 组）两块 attention 都要等对方完成才能进入共享 MoE，得不到重叠；按层分则严格串行。而行分块的 attention 必须各自扫描完整 K/V 前缀——chunk 的 FA 代价 ≈ 全批（实测 1.2 ms/chunk），这就是分块税的来源，与实现细节无关：任何行分块方案都要付 2× K/V 扫描。把 19 ms 的注意力暴露藏起来却把它变成 38 ms 的 GPU 工作，而 draft（16 ms）与 GPU 尾部仍不可重叠。256K 一侧另有独立界的直接测量：CPU 专家 matmul 在其形（4 行 0.393 ms/张量）与 raw DRAM 43 GB/s 上，GPU 注意力在 R14 微基准上均已到顶。

### 7.0b 分配器重打包：已修 3/4，剩最后一项（2026-11-30）

- 已实现：① gallocr 按 graph shape（node 数）记住每个 node 槽位的最大尺寸（grow-only 地板）；② 调度器按"预留时的 backend 分配"判断是否重预留，而不是与上一个图比较（prompt/token 图交替曾被误判为变化并摧毁最坏情况预留）；③ K/V 缓存总是经过一个 view（此前 reserve-only 的截断 view 让 reserve 图每层多 2 个节点）；④ draft 镜像改为异步提交 + GPU 侧等待（draft 的 `llama_process` **360 → 35–40 ms/ubatch**，`LLAMA_SPEC_ASYNC_MIRROR=1`）。
- 效果：bench 路径的 prompt 图现在 **2–3 ms 分配、零重打包**（此前 15–615 ms/pass）；PPL 逐位一致（6.7566/6.7566/6.7451）。
- **最后一项**：MTP 下 reserve 的 **split 图是 7253 节点**（构建图 6660 + ~593 个 split-输入拷贝节点），运行时 split 图只有 6660 → 节点数按定义无法匹配，于是每个 prompt pass 仍回退重打包（134/375/613 ms ≈ 1.1 s）。根因在 `split_graph` 的输入拷贝省略策略（`hv_tensor_requires_copy`）在 reserve 与运行时不一致；修复后 draft 的异步镜像才能兑现，带 MTP 的 PP 预期 **~690**。（R13 更正：本轮复测未再看到每 pass 1.1 s 的重打包，prompt 图分配 2–11 ms；带 MTP 的 PP 现在是 compute 12.21 s + 镜像 1.02 s + **context checkpoint 2.04 s** = 633。checkpoint 快照（62.8 MiB / 0.57–1.47 s）是 700 的第一杠杆，见 §3 R13。）
4. MTP 侧：draft 镜像的 staging（h_nextn 行拷入 draft 自有缓冲）+ 延迟镜像，见 §7.1d，可让带 MTP 的 PP 回到 ~690。

### 7.0c draft head 量化副本：实现与边界（R17，已实现并实测）

- **实现**（4 处）：① `llama_model::load_draft_head(type)`（`src/llama-model.cpp`）在模型上新建 `output_dft`：取 `output` 的 buffer type，按 buft 分配一块新缓冲，`ggml_backend_tensor_get` 取出 Q8_0、按 8192 行分块 `to_float` → `ggml_quantize_chunk` 成 Q4_0、`tensor_set` 回设备（一次 ~1.2 s）；② `llama_context_params::mtp_draft_head_type` + `llama_context_init_mtp_draft_head()`（`src/llama-context.cpp`）在 MTP 上下文创建后做显存余量判定并调用 ①；③ `qwen35moe::graph_mtp` 的 head 选择改为 `shared_head_head ? … : output_dft ? output_dft : output`（该图只在 draft ctx 中构建）；④ common 的 `LLAMA_SPEC_DRAFT_HEAD_QUANT` 解析（默认关）。
- **为什么质量不变**：draft 只提案；accept 时 target 用**原 Q8 head** 的 argmax 校验，accepted token 全部来自 target。greedy 下输出与不开副本逐位一致（n=384 实测）；probabilistic 下 rejection sampling 仍对 p 精确（q 变的是提案分布，不影响无偏性）。PPL 不经过 draft，逐位一致。
- **显存余量规则**：`free_est = total - Σ(model + context + compute)`（两个 ctx、同一设备；driver 的 `ggml_backend_dev_memory.free` 在 WDDM 下常读 0，不可用），要求 `free_est - need >= max(target compute, 768 MiB)`。五项实测校验：短 ctx `ncmoe 31`（742/822）拒绝、`32/33`（1209/1674 vs 822）允许；256K `ncmoe 38`（833 vs 970）拒绝、`39`（1333 vs 970）允许；256K PP 配置（`ub 4096/ncmoe 38`，110 vs 1568）拒绝。拒绝后 draft 用回 target head，行为与 R16 相同。
- **失败模式（已实测，不要贴边）**：副本放不下时不是报错而是换页——短 ctx `ncmoe 31/n_max 7`：TG 47→**26**；256K `ncmoe 38`：PP 654.7→**177.8**、TG 30.8→18.6；`ncmoe 39` 恢复（PP 659.9）。新增余量规则正是为拦住这两个配置。
- **轮内账（短 ctx，`ncmoe 33 / n_max 5 / ub 512` + 副本，mean 5.12，n=256）**：verify 图 **93.5 ms**（copies 28.0 = GPU 注意力暴露 + 交接；submit 65.0 = CPU 专家 matmul ~57 + VK 提交 ~8）+ draft ~5.5 + 采样 → 一轮 **~99 ms**。draft 已从 ~18 ms 降到 ~5.5 ms，**剩余空间在 verify 图的 CPU matmul（33 层 × 3 张量）与 GPU 注意力暴露**，即 §7.0a 的两条墙；50+ 的进一步空间来自提高 mean（树形 draft）或更深的 GPU 放置（显存不允许）。

0. **TG 的 50 目标：R9 定量的物理边界**。10k prompt / ncmoe 36 / router：verify 图 `GGML_SCHED_TRACE` total **93 ms**，其中 copies 42 ms（绝大多数是等 GPU 本层 attention 的 RAW 等待，0.6 ms/层）、submit 51 ms（其中 CPU 专家 matmul 43 ms、Vulkan 录制/提交 7 ms）；`GGML_VK_PERF_LOGGER` 实测 decode attention 仅 **0.31 ms/层（1 token）/ 0.60 ms/层（3 token）**，head 2.5 ms/pass（`MUL_MAT_VEC q8_0 m=248320 n=3 k=2048`，540 MB @ 216 GB/s）。链式结构：每层 = GPU attention 0.6 + 等它 + CPU MoE 1.1，**严格串行**（本层 MoE 需要本层 attention，下一层 attention 需要本层 MoE；verify 的 4 个 token 同一序列、因果相关，不能拆流重叠）。于是每轮 ~40×(0.6+1.1)=68 ms + head 7.5 + draft ~10 + submit 7 ≈ **93–106 ms**。50 t/s（mean 3.26 → 62 ms/轮）需要每层 1.55 ms，即 CPU MoE ≈0.9 ms（需 28–30 层 GPU 专家 = 13–14 GiB，256K 下 KV 另占 1.4–2.7 GiB）——8 GiB 卡做不到；减往返成本（持久命令缓冲/用户态栅栏）只能补 ~15 ms（→40 t/s 档）。n_max 扫描（3 最优）、split_k 密度（2/CU 已最优，4→16 单调变差）、`GGML_SCHED_EVENTS=0`（TG +10% 但 PP −37%）均已实测。**结论：TG 50 在本机不可达**，除非换执行模型（把 GPU 与 CPU 工作真正重叠，需要双线程调度器）或更大的卡。
1. **TG（去 50）**：现状 37.5（Q4_K_XL 口径，短prompt；Q4H/Q3CPU 变体已测负并否决——质量类改动双重罚，见 §4）。轮内预算 ~93 ms：CPU matmul ~33（**带宽受限**，1.74 GB/round @ ~50 GB/s，字节减不动）+ 握手 ~23（WDDM submit+fence ~350 µs/层是 RAW 物理成本，地板 ~15 ms）+ head ~7.5（head 字节不许动）+ draft ~11.8 + GPU ~6 + 杂项。**增量路径已尽，剩下的都是结构性手术**：
   a. **draft ctx 并进主图调度**（−4~6 ms）：draft pass ~5.9 ms 中 host 侧 ~2.8 ms 是 ctx_dft 独立 scheduler 的跨 context 往返；根治需把 MTP 头的 forward 并进主 scheduler（图类型/KV/采样链改造）。
      **2026-11-26 尝试记录（spec 层批融合，已否决）**：目标是用一次 `llama_process` 把每轮 catch-up（实测 1.61 ms/round）与 draft step-0 合并。融合批机制上跑通（无 init 失败、step-0 logits 与逐位基线一致），但提取的 `h_nextn`（step-1 的配对输入）内容错误——返回 stash 行 0 的 forward 输出而非 step-0 行（参考 [7.3267..] vs 提取 [7.2778..]，差异为 batch GEMM 数值级），acceptance 0.850→**0.46**。诊断：`inp_out_ids` 填充正确（实测 [4]）、decode 端 masked 提取（`n_rows = masked ? n_outputs` 路径）直接读到错值 → 根因在 `qwen4exp.cpp:656` 的 `flat_out = ggml_get_rows(flat, inp_out_ids)` 对**混合 output 批**的行为，未定位到句柄级。已排除：h 配对取值（dev_rows 改走 `_rows` 设备行 API）、跳过 rejected 行、全 output=true 路径（draft 停摆）。**教训：MTP draft ctx 的混合 output 批有未写明的不变量，spec 层批融合踩雷；此项必须按原计划走图级改造**（扩展 `LLM_GRAPH_TYPE_DECODER_MTP` 支持混合批、或 head 前向并入目标图）。相位基线（下次对照锚点，R7 配置 capital 协议）：catch-up 1.61 ms/round、step ~3.78 ms（head 2.5 为物理下限）、sample 0.04 ms/round，可攻击 host 合计 ~4-5 ms/round。
      **2026-11-26 图级重做（定案：根因句柄级定位，fused 上线，质量零损，+2.6% TG）**：按"走图级改造路线"重做。根因（句柄级）：实际加载 arch 是 `qwen35moe`（不是上段猜测的 qwen4exp——后者本来就正确），`src/models/qwen35moe.cpp` `graph_mtp` 无条件把 **dense 未裁剪** tensor 赋给 `res->t_h_nextn`，违反 masked 不变量——masked 时提取按 `n_rows = n_outputs` 行读取且 `get_embeddings_nextn_ith` 经 output_ids 解析行号，混合 output 批下读到 stash 行 0 而非 step-0（`qwen4exp.cpp` / `deepseek4.cpp` 均正确：`masked ? flat_out : flat`）。eager 流永不触发（catch-up n_outputs=0、单步 n_tokens==1、warmup 未消费），属潜伏 bug。修复：masked 时 `t_h_nextn = ggml_get_rows(cur, inp_out_ids)` + `build_forward_expand`。bisect 定案：mode 3（catch-up 独立延迟 decode）与 mode 4（eager + dev 行配对）acceptance 均与 eager 逐位一致（45/53=0.84906，mean 3.50）→ 排除 defer 与配对，锁定混合批提取；修复后 fused n128 **91/107=0.85047，mean 3.53**（精确锚点）。速度（冷却 ABBA n128 同会话配对）：fused 净 **−2.88 ms/轮 ≈ +2.6% TG**，分解 = draft 桶 **+1.07 ms/轮**（混合批税，8/8 完全分离，n64 复现 +1.03）+ target 侧 **−3.94 ms/轮**（catch-up decode 免除）。总吞吐单项配对因 ±8% 机器噪声未达显著（t≈0.5），以分解口径为准。**教训**：同会话内热/VRAM 状态阶跃（实测 18%）会让先后单发对比符号翻转（曾测得 fused "慢 4%" 的伪象）；此类小效应必须用分解口径（`dur(b,g,a)`）+ 交错/ABBA 配对，不能只看总 t/s。env `LLAMA_SPEC_FUSE_CATCHUP`：0=eager 对照，1=fused（默认），2=fused+trace。
   b. ~~**iGPU 层块专家**~~（**冻结，2026-11-26 裁决**：同属多卡专家放置，见 §4）。
   c. 微项：S2 host-visible 直写（−1~2 ms）、`p_min` 早停调优（真实协议 −1~2 ms）、PP/tG 的 Q4_K MMQ tile（§7.2 顺带）。
2. **PP（长 ctx）**：R9 后 10k prompt / 256K ctx 已达 **707 t/s**（短 ctx 649 不变），瓶颈回到 `MUL_MAT_ID`。若还要继续：
   a. **量化 KV 的反量化搬到 GPU**：现在 K/V 走 CPU 的 quant→f32 CPY（Vulkan 只有 f32→quant 管线），每层 2 次 CPU 拷贝 + H2D；加一个 dequant→f16 的 Vulkan 拷贝管线可省掉 CPU split、把 f32 工作集减半（GEMM 的 K/V 读也减半）。这是当前 PP 图里 ~0.4 GiB 额外显存的主因。
   b. **FA 内核本身**（可选）：微基准 310 GFLOPS 的墙来自 row_split × GQA 的 K/V 重复读；要做就做成 GQA 折叠 + smem staging 的预填充内核，否则 GEMM 路径已经更快。decode 的 FA（1.5 ms/层 @10k）是 TG 的第二大项，值得单独优化（split_k / tile 已扫过，全部无收益）。
   c. `MUL_MAT_ID` 的 MMQ tile（原 §7.2）：当前有效算力 ~5 TFLOPS（峰值 69%），`mul_mmq.comp` 对 MUL_MAT_ID 用 BK_STEP=1。每个变体都必须过 PPL。
   d. MTP 开启时 PP 掉 ~20%（710 → 558）。定量（`LLAMA_SRV_PROC_TRACE` + `LLAMA_SPEC_TRACE` + `LLAMA_SPEC_SKIP_MIRROR` 对照）：目标模型 5 个 ubatch 的 `llama_process` 共 14.1 s；之后每个 ubatch 再把同一批镜像进 draft ctx（`common_speculative_process`，1 层）——单次 267–360 ms，其中它自己的图只有 ~21 ms，其余是**等目标 h_nextn 行就绪**（RAW：h_nextn 在目标图末尾写出，draft 图经 `ctx_state_src` 直接读设备行）。`LLAMA_SPEC_SKIP_MIRROR=1` 跳过镜像：PP **566 → 694**（+22%），证明这 3.2 s 是串行墙钟而不是被重叠的等待。要 PP≥600 有两条路：目标 ubatch 与 draft 镜像真正重叠（h_nextn 双缓冲 + 异步 spec process，server 层有界改动）；或让 draft 延迟追平（先降 acceptance）。上游设计如此，尚未实现。
3. ~~**两卡专家并行**~~（**否决，2026-11-26 用户裁决**，理由与边界见 §4 反模式末条）。
4. **混合量化**：CPU 层 Q4_K（已由 Q4_K_XL 文件等效达成）/ 更低 bpw 变体；head 可再探 q4_0/q3（PPL 判定）。
5. **功耗测量**：LibreHardwareMonitor 或 CPU 占用代理（尚无数据）。

**R25 追加（FA tile 旋钮在稀疏预填路径的否定结果）**：2k prompt 配对测量，默认调优 PP **438.1** vs GGML_VK_FA_BR=32 GGML_VK_FA_BC=64 覆盖 PP **133.1**（3.3× 恶化，2026-12-05）——手动 tile 覆盖远差于 get_fa_tuning_params 的默认选择，tile 旋钮不是 FA 稀疏预填（351 ms/pass）的改进路径；提升该单项需要新的内核结构（workgroup 布局/KV split 的 shader 工程），不是调参。

**R26（2026-12-05，Qwen4 tied-output 的 draft head 副本——审计修复表 P1-3 落地）**：① `common_autotune_read_model_info` 识别 tied output（无字面 `output.weight` 时以 `token_embd.weight` 计 head 尺寸/类型）；② `qwen4exp.cpp` 的 MTP 图改用 `output_dft` 优先（对齐 qwen35moe）；③ 副本类型按源精度选：q8_0 源 → q4_0（R17），q6_K 及其它 K 系 → **q5_1**。测量（Qwen4 32K，loop 内容，greedy 配对）：无副本 acceptance 0.688/mean 2.47/TG **26.6**（n=128）；q4_0 副本 acceptance **0.614**（提案质量损失，R6"罚两次"再现，n=64 受污染对照）；**q5_1 副本 acceptance 计数逐位相同（75/109）、TG 26.9（+1%）、draft dur(g) 12.4→11.9 ms/call**。副本 363.8 MiB，fit 预留生效。`test-arg-parser` 通过；质量路径不变（target 仍用原 q6_K head 逐 token 校验）。修复前 Qwen4 的 draft step 4-9 ms（审计 P1-3），副本使其回到 Qwen3.6 同机制。

### R25 追加（2026-12-05 夜）：mlock 杠杆证伪 + PP copies 桶的修正分解

- **PP pass 的 sched-trace 全分解（2k prompt，ub2048）**：`splits = 164 | copies = 4241.6 | submit = 575.6 | total = 4837 ms [gpu: 340.9, cpu: 234.7]`——**GPU 每 pass 仅 0.34 s（7%）**；copies 桶 4.24 s = 专家上传 1.8 s（回调 memcpy，19-20 GB/s 健康）+ **~2.4 s 的 RAW 等待与逐层激活握手**（GPU 0.34 s 被 52 ms/层的 memcpy 饿死是表象，本质是 attn→MoE→attn 的串行依赖链）。图构建仅 42 ms/pass（graph-build trace），非缺口。
- **mlock 杠杆证伪**：256K 同会话 A/B：auto（load none）PP **421.9** vs `-lm mlock` PP **424.6**（噪声内）——upload-trace 早前实测 memcpy 本就 19-20 GB/s（Vulkan_Host 源），"pageable 8 GB/s" 是对早前数据的误读；且 `-lm mlock` 在 1M 复现设备 OOM（2/2，mlock 加载路径改变 buffer 分配）。mlock 不入 auto 规则。
- **PP 剩余杠杆（结构性）**：跨 pass 的专家上传预取流水线（pass k+1 的全 256 专家上传在 pass k 计算期间发——PP 大 batch 下无需 ids，可无条件预取；槽池前瞻已证不是瓶颈，需要的是 pass 级流水线）。若上传 1.8 s 完全隐藏：pass → max(1.8, 2.6) ≈ 2.6-3 s → PP ~680-780。调度器级工程，未实施。

**R27（2026-12-05 夜，Qwen4 router shadow 从未创建——PP 600+ 双模型达成）**：
① **根因**（`GGML_SCHED_TRACE` + `GGML_SCHED_TRACE_L2` + stash A/B）：1M Qwen4 的 PP pass（2k prompt）sched-trace：`splits=164 | copies=4241.6 | submit=575.6 | total=4837 ms [gpu: 340.9]`——copies 桶占 87%，GPU 每 pass 仅 0.34 s。L2 逐拷贝明细：每 host 层一笔 `hc_mixed → CPU`（16.5 MB，283-528 ms = RAW 等待）+ `ffn_moe_logits → Vulkan1` 回传——**router 在 CPU 跑了整个 PP**。根因：`init_moe_router_shadows` 的 `ref = attn_norm/ffn_norm`——**Qwen4 是 hc 架构，两者皆 NULL → 每层 continue → Qwen4 从未有 router shadows**（旧日志的 39 tensors 全是 Qwen3.6）→ `router_dev_min=64` 的设备 router 路径永不触发。修复 = ref 回退 `hc_attn_norm/hc_ffn_norm`。
② **实测**（同会话 stash A/B，10k prompt，1M，纯 `-m -c`）：无修复 PP **505.7** / TG 16.48 → 有修复 **PP 664.9 / TG 15.91**（verbose 复测 667.1，shadows 33 tensors/66 MiB 确认创建）——**PP +31.5%，600+ 达标**；TG −3.5%（decode <64 token 仍走 host router，机制未变，差值在会话噪声带）。`LLAMA_MOE_CPU_ROUTER=0` 的对照（659）与修复后一致，确认机制即 router 位置。
③ **Qwen3.6 回归**：1M/10k PP **704.9** / TG 18.23（参考 680.7/18.1——无回归；一次 11.85 的读数是 aria2 下载突发噪声，静默窗口复测恢复）。**目标工况 PP 600+ 双模型达成**（Qwen3.6 704.9、Qwen4 664.9）。
④ **质量**：`bench_moe.py --only ppl`（Q4_K_XL）：6.7566 / 6.7566 / 6.7617——逐位等于该文件的历史参考值；gate 的 FAIL 是已知的 baseline.json（IQ4_XS 时代 6.8903）与 BENCH_MODEL 不匹配的文档问题（见 local-models 记录），非回归。`test-arg-parser` 通过。
⑤ **连带修正**：`-lm mlock` 证伪（256K A/B：421.9 vs 424.6 噪声内——upload-trace 的 memcpy 本就 19-20 GB/s，"pageable 8 GB/s" 是误读；1M 下 mlock 加载路径 OOM 2/2）。PP copies 桶修正分解：上传 1.8 s（健康）+ ~2.4 s RAW 等待/握手（router 修复吃掉了大头）。

**R28（2026-12-05 夜，TG 终态测定——server 干净协议全表）**：①口径（4K，server `/completion` 无模板，greedy，cache_prompt=false）：
| 模型 | 内容 | TG | acceptance | mean | 轮成本 |
|---|---|---:|---:|---:|---:|
| Qwen3.6 | digit n=128 | **44.6** | 105/105 (100%) | ~4.6 | 103 ms |
| Qwen3.6 | count n=256 | 41.3 | 212/215 (98.6%) | ~4.4 | 107 ms |
| Qwen4 | digit n=128 | **32.2** | 91/103 (88%) | ~3.7 | 115 ms |
- ①口径的 44.6 = 文档天花板（R16 预测 42-43；R17 的 52.3 是同配置 + 完全循环内容 acceptance≈1 的读数）。距 50 的 11 ms/轮全部在握手墙（R16 执行器 +2%、R4 事件路径实测负、backend sampling 已默认开启、head copy 已落地——清单已尽）。
- Qwen4 ①的差距 = acceptance 88% vs 100%（模型分布决定）+ 轮成本 +12 ms（hc 算子 + iq4_xs CPU 链）。
- **1M 口径**：Qwen3.6 18.2（复测，无回归）/ Qwen4 15.9——CPU 专家链（DRAM 墙）+ 严格链握手（WDDM 粒度）双墙，TG 50 需 ≤20 ms/token 不可达（R25⑤ 三重验证 + 本轮复确认）。
- **连带发现**：强制 MTP@1M（Qwen4）在 pinned 内存耗尽时 `GGML_ASSERT` 崩溃（§17，待修：分配失败应回退）。
- TG 50 在本机（8 GiB + 35B 文件）的达成条件 = 硬件（≥13 GiB 放专家上 GPU）或更小的模型文件；软件侧杠杆清单已全部实测关闭。

**R29（2026-12-05，路由分布测定——Strata 式设备专家缓存的定量否决）**：`LLAMA_MOE_ID_DUMP`（现成工具）+ server 无 MTP 跑真实文本 128 token：31 host 层的逐层专家频率（`build/audit/moe-ids-srv.txt`，577 KB）。**Qwen3.6 的路由质量太平坦**：top-4 ≈ 15-28%、top-8 ≈ 27-43%、**top-16 ≈ 48-64%（均值 58%）**、top-32 ≈ 76-90%（均值 80%）。
- 盈亏核算（R20 的 60-70% 线）：top-16 缓存（16 × 2.16 MB × 31 层 = 1.07 GiB 设备）覆盖 58% < 60-70% 线；top-32（2.1 GiB = 挤掉 4 层设备专家）覆盖 80% 但跨设备融合的每层合并拷贝（~0.3-0.5 ms WDDM × 31 = +10-15 ms/轮）超过 CPU matmul 节省（80% × 0.4 ms × 31 ≈ −10 ms/轮）——净 +5 ms/轮。
- 对照参考：无 MTP 纯 decode TG 22.2（同 run）。设备侧缓存的可行前提（路由高度集中或更大显存）不成立；R20 否决补齐定量依据。

### R30 追加（TG 慢路径的精确定量）

`GGML_VK_SYNC_TRACE` @ ①口径（4K digit，MTP on，32 token）：**1787 次同步（56/token）**，其中 >0.05 ms 的 436 次合计 **416.6 ms = 13.0 ms/token**（每次 1-2 ms 的 "compute submit+wait"）——这就是 R16"握手墙"的精确定量：decode 逐层 CPU↔GPU 交接的 WDDM 提交+围栏等待，占 ①轮时（22-31 ms/token）的 42-59%。消除它需要跨过已实测负的方向（events 无条件启用 −2~3%，R16 延迟读回 +2% 已落地，环形槽复用失败）。39.14 ms 的巨同步属 PP 阶段（prompt eval），非 decode。

### R31 真实文本 TG 基线（采纳用户口径修正：数字/数数内容夸大实际预期）

`real_task_bench.py`（Qwen3.6 4K，auto，当前构建 2026-12-06 00:08）：bench-repeat（类数字）38.33（accept 0.891/mean 5.46）；**真实语料**：enwik8 散文 21.60 / Shakespeare 22.59 / Python 代码 26.31 / Rust 36.34 / 技术文档 25.69 / 中文 25.99 / 混合长文 25.82。**真实文本的主口径 = 22-26 t/s（散文/文档），数字类内容夸大 1.5-2×**——后续 TG 工作以此为准。
- 真实文本的 TG 结构：acceptance 0.59-0.68 → 自适应深度 mean 1.8-3.0 → 轮成本（~85 ms，与深度弱相关）主导 → **13 ms/token 的同步等待（R30 定量）是真实文本 TG 的最大单项**（21.6 t/s = 46 ms/token 轮时中 13 ms 为同步）。其消除方向（events/延迟读回/持久内核）均已实测负或已落地。
- MTP 的真实文本价值：无 MTP 同协议 ~18-22 → 有 MTP 22-26（+15-30%），acceptance 0.59-0.68 下自适应深度是正确策略（R18）。

### R32 FA 稀疏预填内核的分析预研（实施待下一会话）

- 现状：299-351 ms / 10 QSA 层 / 2021-token pass（R24② 稀疏索引表路径）。每 (层, 查询行, KV 头) workgroup：8.7 µs、17.3 MFLOP → **有效 2 TFLOPS，ALU 利用率 ~13%（RDNA2 峰值 ~15.8）**。
- 带宽核算：全部 gather 字节（10 层 × 4042 wg × 608 KB ≈ 24.6 GB / 299 ms = 82 GB/s）为 L2 消费——d≈0 时各查询行的选择高度重叠（同 ~2111 行窗口，每 KV 头 1.3 MB，入 L2），DRAM 流量仅 ~26 MB/pass。**非带宽受限，是 gather 链的延迟受限**（索引→gather→反量化→点积 串行）。
- 改进方向（shader 手术，风险在数值路径）：① 相邻查询行共享 gather（d≈0 时选择几乎相同，一行多行合批可摊索引读与 gather）；② 软件流水（预取 row i+1 的 K/V 隐藏延迟）；③ q4_0 反量化与点积的融合优化。验证门：`test-backend-ops` 位精确 + PPL 逐位 + 1M PP A/B。
- 预期：2×（299→150 ms）→ Qwen4 1M PP 664.9 → ~707（+6%）。收益中等但确定。

### §R32 续：FA 稀疏预填的低效点定位（代码级，实施规格就绪）

读 `flash_attn.comp` + `flash_attn_base.glsl::fa_kv_index` + `flash_attn_dequant.glsl` 后定位：
- **staging 循环逐 4 值调用 `dequantize4`**（:255-274 K、:506-525 V）：每调用做 (iqs&0xF)/2 索引数学 + 读块（packed16 块：qs 16×u16 + d）——**每 32 值块被调用 8 次，scale d 与重叠 qs 字节被重复读 8×**，且 4 值/调用的负载太窄（非合并宽读）。
- **改进规格**：q4_0/q4_1/q5_0/q5_1/iq4_nl 家族新增"整块 staging"路径——一线程读整个块（4-5 个 u32 合并读）、一次性反量化 32 值写 shmem（f16vec4×8），dequant 调用数 8×↓、load 数 4×↓、scale 读 1×。其余 FA 类型（F16/BF16/F32/Q8_0）保持原路径。sparse 的顺序 gather（索引表按 pool 排序）使整块读天然合并。
- **改点**：`flash_attn.comp` 的 K staging（:255-294）与 V staging（:506-525）加 `FA_DEQUANT_BLOCK_*` 分支；`flash_attn_dequant.glsl` 加整块宏。验证门：`test-backend-ops`（FA 全类型位精确）+ PPL 逐位 + 1M PP A/B（目标 299→~180 ms/pass，Qwen4 1M PP 664.9 → ~690-700）。
- **风险**：shmem 布局与所有 FA 管线共享——必须逐类型跑 test-backend-ops 全量。

**R33（2026-12-06，FA 整块 staging 落地 + 实测否决默认启用——R32 前提在本机管线证伪）**：
① **实施**：`flash_attn_dequant.glsl` 新增 `FA_DEQUANT_BLOCK_Q4_0/Q4_1/Q5_0/Q5_1/IQ4_NL` 整块宏——一线程读整个 32 值块（8×u16 + scale 一次），逐 slot 复现 per-4 的索引数学（u16 对 `2*(w&3)`、shift `(w&4)?4:0`，位级等价）写 8×vec4；`flash_attn.comp` 的 K/V staging 循环加 `FA_BLOCK_STAGING_K/V` 分支（q4_0/q4_1/q5_0/q5_1/iq4_nl 家族走整块，F16/F32/BF16/Q8_0 保持原路径）。test-backend-ops 新增 4 家族 + 2 混合对 FA 用例。
② **正确性**：`FLASH_ATTN_EXT` 全类型 3/3 backends 通过——含强制 `GGML_VK_FA_STAGE=1` 下整块宏路径全量跑通（发现并绕过：hsk≥256 的 staged 管线驱动编译失败 ErrorUnknown——NVIDIA 规则的 256 上限是承重的，非纯性能选择）。
③ **关键发现（R32 前提证伪）**：本机（RX 6700S，int dot）q4_0/q4_0 KV 走的是 **MMQ scalar 变体**（`ggml_vk_fa_scalar_uses_mmq`：integer_dot_product+Q4_*/Q5_*/Q8_0）——K 侧本就整块读（`get_k_qs_block8` 4×u32），R32 定位的"staging 循环逐 4 值反量化"在 stage=0 默认下根本不执行（staging 默认 NVIDIA-only）。真正的逐 4 值链只在 V 直接路径，且其结构（每线程 4 slot 跨 4 个块、d_split=8 协作）使整块读不减少 u16 load 总量，只会翻倍 nibble 解包 ALU。
④ **配对 A/B**（Qwen4 1M，32k 字符 prompt，real_task_bench，stage=1 规则 vs stage=0 环境）：PP enwik8 **634.1 vs 656.9**、code **675.2 vs 678.7**；TG 15.95/16.18 vs 16.61/16.25——stage=1 中性偏负（-0.5~-3.5%），stage=0 臂复现 R27 基线（656-679 ≈ 664.9）证明对照有效。barrier+LDS 往返在本管线无收益。
⑤ **结论**：R32 预期的 299→~180 ms/pass 不成立（瓶颈非 staging 反量化链）；默认恢复 NVIDIA-only，整块宏保留为已验证休眠代码（`GGML_VK_FA_STAGE=1` 可用）。FA 稀疏预填在 RDNA2 scalar/MMQ 路径的剩余方向 = 更大结构手术（d-split 线程模型重构、逐线程整块所有权），预期收益与风险不匹配，暂关闭。
