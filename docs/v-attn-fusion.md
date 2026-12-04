# V 解码与 Attention Weighted Sum 的融合：研究

> 目标：研究把 V 的反量化（decode）与 attention 的加权和（P·V）融合、避免生成完整浮点 V
> 中间张量的可行方案、收益与代价。
>
> 本文所有"实测"数字来自参考机（Ryzen 7 6800HS + RX 6700S 8 GiB，Qwen3.6-35B-A3B
> Q4_K_XL，`qwen35moe`：n_embd 2048、16 q heads / 2 kv heads、head_k = head_v = 256、
> 40 层里 10 层全注意力、GQA = 8、每层 V 行宽 512）。测量时后台有 Edge/aria2 活动，
> 绝对 t/s 偏低（同一配置文档值是 652 t/s，本次 397 t/s）；**逐 kernel 的 GPU 时间戳与
> 同会话内相对比较可信**，跨会话绝对值不要直接对比。

## 结论（TL;DR）

1. **decode 热路径已经完成融合**。Vulkan FA 的 V 分支直接读量化 V（q4/q5/q8/f16/f32），
   在寄存器里 `dequantize4` 后立刻做 `O += P·V`，不存在完整浮点 V 张量。256K 下 KV 放
   host-visible 内存、V 以量化格式走 PCIe，正是 256K decode 还能跑 35 t/s 的前提。
   这条路径不需要任何改动。
2. **唯一生成"完整浮点 V 张量"的热路径是 R9 的 GEMM 预填充**
   （`build_attn_gemm_prefill`）：V 先 `cpy` 成整张 F32，再 `transpose + cont` 成整张
   F32 V^T，然后做 `P·V^T` 的普通 GEMM。这条路径只在 prompt（n_tokens ≥ 512 且
   n_kv ≥ 4096）启用。
3. **融合它的直接"算力"收益有限**。实测该 PV GEMM 在 5.2–5.8 TFLOPS，已经是 RX 6700S
   FP32 峰值（≈6.8 TFLOPS）的 80–88%；把 V 留在量化格式能把同形 GEMM 推到 6.4–7.5
   TFLOPS，但其中一部分收益来自"沿 k 共享 scale 的 int8 dot"，而 KV cache 的量化
   block 是沿 d（输出维）排列的，融合内核用不上这半部分。可迁移的收益是带宽：
   V 4 B→0.56/1.06 B，加上 GQA 折叠；扣除不可用的整数点积后，PV 的现实目标是
   **快 10–25%**。
4. **真正的收益在显存和长上下文**。V F32 + V^T F32 = `2 × 512 × n_kv × 4 B`
   （10k = 41 MB，32K = 134 MB，256K 满长 = 1.07 GB），它们属于预填充图的 compute
   workspace。实测 32K ctx、强制 `-ncmoe 33` 时 workspace 越过 8 GiB 卡的预算，PV
   kernel 从 5.4 TFLOPS 掉到 0.2–0.5 TFLOPS（单次 6 ms → 70–127 ms，静默 demote 到
   系统内存）；`-ncmoe 37`（多 4 层专家在 CPU，腾出 ~1.5 GB）后恢复 5.3 TFLOPS。
   也就是说：**长 ctx 下预填充 workspace 是容量敏感项，V 融合首先是"省显存"优化。**
5. **结论**（设计 B 已实现并实测，见 §9）：
   - 设计 B 已作为 `GGML_OP_ATTN_PV` 落地并**默认开启**：PPL 不变（6.7546 vs
     6.7585），PP 在 8K +2.8%、16K +2.5~2.8%、32K **+10.4%**；`-ncmoe 33` 这类
     紧放置下 **+94%**（345 → 668 t/s）。TG 不经该路径，在噪声内。`LLAMA_ATTN_PV=0`
     可回退。
   - 只做 V 融合（设计 A）不划算：算力收益被"block 沿 d、整数点积不可用"吃掉，
     剩 ±1% PP；价值只在省 41 MB–1.07 GB workspace。
   - CPU FA 的每行 V32 临时缓冲（设计 C）只值 L1 流量，优先级最低。

## 1. V 今天在哪里被解码

| # | 路径 | 代码 | V 的格式 | 是否整张浮点 V | 何时使用 |
|---|------|------|----------|----------------|----------|
| 1 | Vulkan FA（decode 与短预填充） | `flash_attn.comp:485-545`、`flash_attn_dequant.glsl:121-146` | 量化，`dequantize4` 每 tile 解码进寄存器/shmem | **否**（只有 Bc×HSV 的 tile） | 默认 decode；MTP verify；短 prompt |
| 2 | GEMM 预填充 | `llama-graph.cpp:3217-3232`、`:3285-3292` | `ggml_cpy` 量化→F32 整张；`transpose+cont` 再整张 | **是**：V F32 + V^T F32 | n_tokens ≥ 512 且 n_kv ≥ 4096（或 reserve 图） |
| 3 | FA 预填充的 dequant scratch | `ggml-vulkan.cpp:9099-9132`、`:9470-9531` | 量化→F16 整张（`dequant_*_transpose`，目前只有 q8_0） | **是**（F16） | FA 且 N ≥ 64、K/V 都量化、dense cache |
| 4 | CPU FA | `ggml-cpu/ops.cpp:9024-9032` | 每行 `to_float` 到 `V32` 再 `vec_mad` | 否（每行 DV 个 float） | CPU-only / `-nkvo` / 其他后端回退 |

补充：

- KV cache 的存储布局是 `[n_embd_v_gqa, kv_size]`，量化 block 沿 **d**（每 token 的
  V 行）排列（`llama-kv-cache.cpp:1473-1503`）；FA 写入时也是按行写
  （`llama-kv-cache.cpp:1583-1596`）。这个布局决定了"沿 k 的整数点积"不可用（见 §4）。
- 非 FA 的经典 attention（`mul_mat(V, P)`）在量化 KV 下不可用：量化 V 缓存要求开启 FA
  （`llama-context.cpp:5131-5139`）；因此不存在"非 FA 路径整张反量化 V"的问题。

## 2. 为什么 decode 侧不需要再做什么

`flash_attn.comp` 的 PV 循环（`:516-545`）对每个 V tile：

```glsl
Vf = dequantize4(vcol * v_stride * BLOCK_SIZE_V + 4*(...), ...);  // 量化 → FLOAT_TYPEV4
for r: Of[r][d] += Pf[r] * Vf;                                    // 加权和
```

`dequantize4` 在 `flash_attn_dequant.glsl` 里对 Q4_0/4_1/5_0/5_1/8_0/IQ4_NL/F16/BF16/F32
做特化（spec constant 折掉其他分支）。`USE_DECODE_V` 对除 F16 外的所有类型都为真
（`flash_attn_base.glsl:122`），所以 F32/BF16 也走"读即转"。

这意味着：

- decode 的 V 读取量 = 量化字节数（q8_0 1.06 B/元素，q4_0 0.56 B），没有再乘以 4；
- 256K 下 KV 在 host-visible 内存时，FA 直接按量化格式读 PCIe，这是 decode 能维持的
  关键（文档实测 256K decode 35.8 t/s）；
- 没有任何"先 dequant 整层 V 再算"的窗口。

**对 decode 而言，本目标已经达成。**

## 3. 实测：GEMM 预填充里 V 的真实成本

配置：`Q4_K_XL`、`-ctk q8_0 -ctv q8_0`、`-ub 2048`、`-ngl 99 -dev Vulkan1 -ncmoe 33`、
`-p 10240 -n 0`，`GGML_VK_PERF_LOGGER=1`（设备时间戳），`LLAMA_ATTN_GEMM_DEBUG=1`。

`n_kv = 10240` 时，每个全注意力层（16 个 q-block × 128 token）的 Vulkan 计时：

| 节点 | 形状 | 次数 | 每次 | 合计 | 有效吞吐 |
|---|---|---:|---:|---:|---:|
| KQ GEMM（`attn_gemm_kq`） | `m=10240 n=128 k=256 batch=16` | 16 | 1.66 ms | 26.5 ms | 6.4 TFLOPS |
| PV GEMM（`attn_gemm_kqv`） | `m=256 n=128 k=10240 batch=16` | 16 | 2.04 ms | 32.7 ms | 5.2 TFLOPS |
| SOFT_MAX | `[10240,128,16]` f32 | 16 | 0.343 ms | 5.5 ms | — |
| CONCAT（q-block 输出拼接） | 15 × `[4096,128]` f32 | 15 | 0.23 ms | 3.4 ms | — |
| REPEAT/SUB/STEP/SCALE（mask） | — | 32/… | — | ~2.4 ms | — |
| CPY（K/V dequant） | 量化→F32 整张 | 2 | 0.093 ms | 0.19 ms | ~225 GB/s |
| CONT（含 V^T） | — | 18 | 0.048 ms | 0.87 ms | — |

单层 ≈ **71.6 ms**；10 个全注意力层 ≈ **716 ms / 2048-token ubatch**。10k prompt 的
5 个 ubatch（n_kv 2k→10k）合计约 **2.0 s**，在文档口径 652 t/s（15.7 s）里约占 **13%**；
其中 PV GEMM 约 1.0 s（注意力内的 49%），KQ 约 0.8 s，softmax+concat+mask 约 0.35 s。

两个与既有文档不一致、需要修正的事实：

- **dequant 的 CPY 在 Vulkan 上执行**（~225 GB/s），不是 `optimization-plan.md §7.2a`
  所说的"CPU quant→f32 CPY + H2D"。在 16K/10k、KV 在设备内存的配置下，反量化本身
  只花 0.19 ms/层，可以忽略；只有 256K 下 KV 位于 host-visible 内存时，这条拷贝才走
  PCIe，融合能顺带省掉它。
- **V^T 的 transpose+cont 也很便宜**（~0.05 ms/层，10.5 MB）。V 相关的成本不在
  "生成"它，而在 GEMM 反复读它：PV 的 A = V^T 会按 q-head/batch 维度被重复读
  （见 §4），F32 让它每次都是 4 B/元素。

### 32K 的容量悬崖（实测）

同样配置下把 prompt 拉到 32768（`-p 32768`）：

| `-ncmoe` | k=14336 的 PV | k=32768 的 PV | PP |
|---|---|---:|---:|
| 33 | 71–91 ms/次（0.17–0.21 TFLOPS） | 68–127 ms/次（0.27–0.5 TFLOPS） | 跑 11 分钟未完成 |
| 37 | — | 6.3–6.5 ms/次（5.3–5.4 TFLOPS） | 316 t/s |

同样的形状在 `test-backend-ops` 里单独跑是 5.5–5.8 TFLOPS；16K ctx 下 `-ncmoe 33` 的
k=16384 PV 也是 5.8 TFLOPS。所以这不是 kernel 或 reserve cap 的问题，而是 **8 GiB 卡的
显存预算**：32K 时模型 + KV + 预填充 workspace 越过 WDDM 预算，大缓冲被静默 demote 到
系统内存，GEMM 退化为 PCIe 带宽。`-ncmoe 37` 腾出 ~1.5 GB 后完全恢复。

预填充 workspace 的构成（n_kv=32768、qb=128、f32）：

| 缓冲 | 大小 |
|---|---:|
| scores `[n_kv, qb, 16]`（mul_mat 输出 + softmax 输出各一份） | 2 × 268 MB |
| K dequant F32 | 67 MB |
| V dequant F32 | 67 MB |
| V^T F32 | 67 MB |
| kqv 输出 / concat 中间 | ~67 MB |
| mask/vis/row/col | ~50–84 MB |

V 融合能省掉其中 **134 MB**（V + V^T）；而 softmax/score 的 **536 MB** 是更大的块。
这决定了建议的优先级：只融合 V 解决不了容量悬崖，必须连 score 一起融合（设计 B）。

## 4. 微基准：同形 GEMM 的算术上限

用 `test-backend-ops perf` 在 Vulkan1 上跑 PV 的形状
（`m=256, n=128, k∈{4096,10240,32768}, bs=[2,1], nr=[8,1]`，即 V^T 2 个 kv head
广播给 16 个 q head）。临时加在 `make_test_cases_perf()` 里，跑完已还原。

| A（V^T） | B（P） | k=10k | k=32k | 相对 f32/f32 |
|---|---|---:|---:|---:|
| F32 | F32 | 5.5–5.8 TF | 5.5–5.7 TF | 1.00 |
| F16 | F32 | 6.0–6.1 TF | 6.0–6.2 TF | ~1.06 |
| F16 | F16 | 6.1–6.2 TF | 6.4–6.5 TF | ~1.10 |
| Q8_0 | F32 | 6.4–6.8 TF | 6.4–6.6 TF | ~1.18 |
| Q4_0 | F32 | 6.7–7.5 TF | 6.7–7.2 TF | ~1.25 |

其他对照：

- **GQA 折叠**（A 用 16 个独立 head、nr=1，即 V 多读 8 倍）：F32 从 5.5 → 4.5 TF
  （−20%），F16 从 6.5 → 5.6 TF（−14%），Q4_0 从 6.8 → 6.6 TF（约 −3%）。V 字节越小，
  broadcast 越不重要——这符合"PV 有一部分是带宽受限"的判断。
- **P 的精度**：A=F32、B=F16 与 B=F32 基本相同（±3%），说明把 P 降到 F16 不划算；
  Q8_0 + F16 B 反而更慢（5.4 TF）。
- **q 行数**：n=16/32/64/128/256/512 时 f32 分别是 1.7/3.3/4.6/5.5/5.5/5.6 TF，
  q4_0 是 2.9/4.2/7.0/6.7/7.0/6.1 TF。q 行越少，量化 A 的优势越大（decode 形状收益
  最大，这正是 FA 已经融合的原因）；q=128 之后优势稳定在 10–25%。

**关键限制**：Q4_0/Q8_0 在标准 `mul_mat` 里沿 **k** 方向共享 block scale，可以用
`dotPacked4x8EXT` 做整数点积；而 KV cache 的 V 是沿 **d** 共享 scale
（`[n_embd_v_gqa, kv_size]`，见 `llama-kv-cache.cpp:280-281`），沿 k 的每一行都有独立
scale。因此自定义核心里 **整数点积不可用**，只能"逐 block 反量化 + FMA"；上表 q4/q8
的收益里，属于整数 ALU 的那部分拿不到，能拿到的是带宽部分。把这一点修正后，融合内核
的现实目标是 **比当前 F32 PV 快 10–25%**，而不是 1.3× 以上。

## 5. 设计 A：quantized V 的 PV GEMM（直接回答目标）

### 5.1 图与接口

在 `build_attn_gemm_prefill`（`llama-graph.cpp:3174`）里，把

```cpp
v_conv = ggml_cpy(v → F32);          // 整张 F32 V
vt     = ggml_cont(ggml_transpose(v_conv));  // 整张 F32 V^T
kqv    = ggml_mul_mat(vt, kq);       // [256, qb, 16]
```

替换为一个新节点（名字暂定 `GGML_OP_ATTN_PV`）：

```
src0 = v        // KV cache view [n_embd_head_v=256, n_kv, n_kv_head=2]，量化
src1 = kq       // softmax 输出 [n_kv, qb, 16] f32（或 f16）
dst  = kqv      // [256, qb, 16] f32
```

CPU 后端提供参考实现（逐 (head, d, q) 反量化求和），Vulkan 提供融合内核；`ggml_can_mul_mat`
式的 support 检查里，V 类型只接受 FA 已支持的量化集（q4_0/q4_1/q5_0/q5_1/q8_0/iq4_nl）。
图节点数与 reserve 图保持一致（R9 的约束：节点数不随 n_kv / ubatch 变化，否则
ggml-alloc 每个 pass 重打包）。

### 5.2 Vulkan 内核

按 GGML 的 `[k, m, n]` 约定，这里 k = n_kv（归约维）、m = 256（每个 kv head 的 V 行宽；
两个 kv head 由 batch 维覆盖）、n = qb（query 行），batch = 16 个 q head。与 `mul_mm`
不同的是 A 的量化 block 沿 m：

```
workgroup: 一个 32-d 量化 block × 16 q × 8 q-head（同一 kv head 的 GQA 组）
  → 4096 个 f32 输出；256 线程 × 16 个累加器/线程（2 d × 8 head × 1 q）
  k 循环（步长 16/32）：
    1. 协作读 32 个 k 行 × 1 个 d-block 的量化 V（q8_0: 32×34 B = 1088 B）到 shmem
    2. 每个 (k, d-block) 解码 32 个值（复用 flash_attn_dequant.glsl 的 FA_DEQUANT4_*），
       写 f32 shmem
    3. P tile [32 k × 16 q × 8 head] 读入 shmem（f32，16 KB）；同一 d-block 的 16 个
       workgroup 会重复读同一份 P，靠 L2/Infinity Cache 吸收
    4. 每个线程对自己 2 个 d 值、8 个 head、1 个 q 做 FMA：
       acc[d][h] += P[k][q][h] * Vf[d]
```

- 反量化摊薄：一个 (k, d-block) 的 32 个值只解码一次，服务 16 q × 8 head = 128 个输出
  （每个值 128 次 FMA）；即便按每值 4–8 条解包/转换指令，反量化 ALU 也 <10% 的 FMA。
- A 的读取字节 = `n_kv × 256 × (0.56|1.06) B`（相比 F32 少 4–7 倍），且 head fold 让
  同一 block 只读一次而不是 8 次；512/32 = 16 个 workgroup 覆盖一整行 V。
- `d_tid` 负责的 d 范围对齐 32 元素量化 block，保证每行 V 的读取是 34 B 的连续块，
  整行 544 B 由 16 个 workgroup 拼成，单次访问仍然合并。
- 精度：FLOAT_TYPE 用 F32（不是 F16），acc 用 F32；P 保持 F32。这样数值路径只差
  "反量化顺序/求和顺序"，不会引入 P 的量化误差，PPL 预期与现有路径同级
  （±0.1% 量级，仍需测）。若后续要 F16 shmem，先过 PPL（FA 预填充已经有 F16 P 的先例：
  `baseline.md` 记录 4.8789 vs 4.8778，+0.02%）。

### 5.3 预期

- PV GEMM：−10~25%（带宽 + GQA 折叠；受 §4 的整数点积限制）。
- 去掉 V F32 / V^T F32 的生成：0.24 ms/层，以及 41 MB（10k）/134 MB（32K）/
  1.07 GB（256K 满长）workspace。
- 10k prompt：PV 从 ~0.98 s 降到 0.75–0.9 s，PP +0.6–1.6%。
- 32K prompt：按 O(n²) 外推，PV ~10 s → 7.5–9 s，PP +1.5–4%（需实测；且必须先避开
  §3 的容量悬崖，否则数字无意义）。
- decode / TG：**零变化**（不经过该路径）。

### 5.4 风险

- 该 GEMM 已在 FP32 峰值的 80–88%，反量化 ALU 可能吃掉带宽收益 → 净收益可能接近 0。
  **先做 §4 的独立 microbench（按 5.2 的布局写一个只测 PV 的 shader），有 >10% 再接线。**
- 新 op 需要处理 reserve 图的 n_kv 截断、`ggml_backend_sched` 的 split / 张量放置、
  CPU 回退与 `test-backend-ops` 覆盖；工程量是"一个小 kernel + 一个图节点 + 测试"。
- 若 P 也降到 F16，会改变数值路径；PPL 门槛（0.5%，`--strict`）必须过。

## 6. 设计 B：flash 式预填充（长 prompt 的真正杠杆）

设计 A 只动 V，但 §3 的数据说明注意力预填充里更大的块是 **score/P 的物化**：

- `kq` 输出 + `softmax` 输出各一份 `[n_kv, qb, 16]` F32（10k 84 MB×2，32K 268 MB×2）；
- softmax 之后 PV 再把 P 按 m-tile / head 重复读；
- 16 个 q-block 的 `cont + concat`（3.4 ms/层）。

把这些融进一个 flash 式内核：KQ tile → 行 softmax（寄存器/shmem）→ 立刻用 V 量化
tile 做 P·V 累加，输出直接写 kqv。这样：

- 不生成 score / softmax 整张中间张量，省 168 MB（10k）/536 MB（32K）；
- 不需要 concat（15 次/层）；
- V 保持量化，不需要 F32 V / V^T；
- K 也不需要整张 F32（K 在 tile 内反量化）。

代价：这是"重写预填充注意力"，必须避免 R9 已测到的 FA 预填充墙（310 GFLOPS，
原因是 row_split × GQA 的 K/V 重复读）。要点是 GEMM 级的 query tile（Br=128）、
shmem 里按 GQA 折叠的 K/V、以及 F16/int8 点积（KQ 侧可以继承现有 MMQ 的 int8 点积，
因为 K 的量化 block 沿 k=256，正好是归约维）。

分阶段：先设计 A（V 侧融合，风险小），再在同一内核结构上加 softmax 融合与 K 的
tile 反量化，逐步替换 `build_attn_gemm_prefill`。每个阶段都要：
`test-backend-ops` 数值覆盖 + PPL 门槛 + `bench_moe.py` + 长 prompt 实测。

**收益模型**（以 10k 实测为锚，MoE/FFN 部分按 token 线性、注意力按 n² 外推）：

| prompt | 估算 PP | 注意力占比 | 设计 A（PV −25%） | 设计 B（PV −25% + 去掉 softmax/concat） |
|---:|---:|---:|---:|---:|
| 10k | 15.7 s | 13% | +1.5% | +3.8% |
| 32k | 64 s | 32% | +3.9% | +9.5% |
| 100k | 337 s | 60% | +7.3% | +17.7% |

表中 32k/100k 是**外推**，不是实测；32K 的容量悬崖意味着实际必须先保证不 spill。

## 7. 设计 C：CPU FA 的逐行反量化（低优先级）

`ggml_compute_forward_flash_attn_ext_f16_one_chunk`（`ops.cpp:9024-9032`）对每个 V 行：

```cpp
v_to_float(v_data, V32, DV);                    // 量化 → DV 个 float（栈/heap）
ggml_vec_mad_f32(DV, VKQ32, V32, vs);           // acc += vs * V32
```

可换成 `ggml_vec_mad_q8_0` / `vec_mad_q4_0` 的融合版：按 block 读 34 B / 18 B，
解出 32 个值直接 `acc[i] += vs * d * q[i]`，不写 V32。省的是每 32 元素 128 B 的
write+read（L1），不是 DRAM；DV=256、10k KV、10 层约 20 MB 的 L1 流量。
只有在 CPU-only / `-nkvo` 的 attention 上才可见，优先级最低；实现时注意 vs 是标量，
不需要整数点积，直接把 `vs*d` 折进 block 缩放即可。

## 8. 验证计划

1. **独立 microbench（先决条件）**：在 `make_test_cases_perf` 加一个 PV 形状的 case，
   并实现 5.2 的 shader 后，在 `test-backend-ops perf` 对比
   `PV(f32/f32)` 与 `PV(v=Q8_0, P=F32)`；目标 >10%，否则停。
2. **数值**：`test-backend-ops` 的 op 测试（新增 `ATTN_PV` 的 CPU 参考 vs Vulkan，
   NMSE 门槛与 FA 同量级）；不同 n_kv / qb / KV 类型 / 非对齐形状。
3. **质量**：`python scripts/bench/bench_moe.py --quick --only bench,ppl` 和
   `--strict`。PPL 不能超过 Q4_K_XL 参考 6.7566 的 ±0.5%；同时用 `-fa off` 与
   `-fa on` 的既有差异（0.3%）作为尺度参考。融合改变了求和顺序，不要求逐位一致。
4. **性能**：短/中/长 prompt（4K、10k、32K、100k）分别测 PP；**必须在 auto-tune/fit
   的放置下测**（§3 的 -ncmoe 33/32K 是反例），并记录 fit 的 free 估计，确认没有
   spill（per-kernel 时间戳突然掉 10 倍即为 spill）。
5. **显存**：对比同一配方的 `-ncmoe` 上限 / fit 余量，确认省下的 workspace 是否
   真的能换成 1–2 层 GPU 专家（每层 ~375 MiB，约 1.2–1.5 t/s TG）；用
   `scripts/bench/real_task_bench.py` 在长真实语料上复核 TG 不受影响。

## 9. 设计 B 的实现与实测（2026-12-04）

设计 B 已实现，**默认开启**（`LLAMA_ATTN_PV=0` 关闭）。§9 的前两轮迭代（整张 KQ
分数 + 每块 concat）在 16K 反而慢 4%，原因是 268 MB 的单块 score 张量；把 KV 分块、
在块之间传递 online-softmax 状态、并让最后一块直接写完整输出的 q 切片之后，8K–32K
全部持平或更快。

### 9.1 实现

- `GGML_OP_ATTN_PV`（`ggml/include/ggml.h`、`ggml/src/ggml.c`）：输入是**一块**原始
  KQ 分数 `[n_kv_chunk, n_q, n_head]`、整段 f32 掩码、量化 V cache、以及上一块的
  running state；参数为 scale、flags（mask/state/normalize）和 `kv_off`。输出是
  `[n_embd_v*n_head (+2*n_head), n_q]`：未归一化的块会在末尾多 2*n_head 行，存放
  running max 与 running denominator，前 `n_embd_v*n_head` 行是未归一化的部分和。
- `ggml_attn_pv_out`：dst 是完整输出 `[n_embd_v*n_head, n_q]` 的一个 q 切片（view）。
  最后一块直接写进该切片，**concat 与每块的 permute/cont 都不存在**。
- CPU 参考实现（`ggml-cpu/ops.cpp::ggml_compute_forward_attn_pv`）与 Vulkan 内核
  `attn_pv.comp`：一个 workgroup 处理 BQ=8 个 query 行 × 一个 KV head 的 8 个 GQA
  q-head × 256 维 V；每个 lane 2 个 softmax 行（共享 V tile，64 FMA/load），online
  softmax 的 m/l 在 shared，PV 用 f16 累加，V 逐 32 元素单位反量化进 shared
  （q8_0/q5_1/q4_0/q4_1/q5_0/f16/f32 七个变体）。
- 图侧（`build_attn_gemm_prefill`）：每个 q-block 把 KV 按
  `LLAMA_ATTN_PV_CHUNKS`（默认 4）分块；每块的 KQ 仍用现有 `mul_mat`（K 先 cpy 成
  F32），然后调 `ATTN_PV`。中间块的输出是**普通图节点**（不是 leaf view），因此
  allocator 只保留相邻两块的状态（每块 4128×qb×4 B）；最后一块归一化后把 q 切片写进
  完整输出。由于输出是通过 view 写的，writer 以图根（`ggml_build_forward_expand`）的
  形式加入，K 的 dequant 也作为根保留（它的 chunk view 不算依赖边）。
- 完整输出缓冲**整图共享一块**（`llm_graph_context::attn_pv_out`，每次建图按
  [n_embd_v*n_head, n_ubatch] 建一次）：每层的各 q-block 写自己的切片，下一层复用。
  层是顺序执行的——下一层的 attention 依赖上一层的完整输出，所以所有读者都在写者之前。
  必须共享：allocator 对"只被 view 写、view 从不作为 src"的张量不会释放
  （`n_views` 永远不归零），每层各开一块会多占约 300 MB（16K、ub=2048），在
  `-ncmoe 33` 这样的紧放置下直接越过预算（实测每层一块 184 t/s，共享后 668 t/s）。
- 数值：`test-backend-ops -o ATTN_PV` **85/85**（单块 NMSE ≤1e-5；分块 ≤1e-4——状态
  在 f16 累加器之间过一遍 f32，每块多一次 f16 舍入）；GPU PPL（`-c 4096`，Q4_K_XL）
  **6.7546** vs GEMM 6.7585（−0.06%，门槛 ±0.5%）。

### 9.2 实测（30 s cooldown 配对）

| 配置 | GEMM 路径 | ATTN_PV | 结论 |
|---|---:|---:|---|
| pp8192，ncmoe 37 | 689.1 | 708.5 | **+2.8%** |
| pp16384，ncmoe 37 | 646.5 / 642.1 | 662.4（4 块）/ 659.1（8 块） | **+2.5~2.8%** |
| pp32768，ncmoe 37 | 501.4 | 553.4 | **+10.4%** |
| pp16384，ncmoe 33（GEMM workspace 溢出） | 344.9 | 667.2 / 669.5 | **+94%** |
| TG 128（decode，不经该路径） | 21.4–21.6 | 20.8–21.6 | 噪声内 |
| PPL（c4096，2 块语料） | 6.7585 | 6.7546 | −0.06% |
| PPL 每 pass 时间（4K） | 18.0 s | 17.8–18.3 s | 噪声内（注意力在 4K 占比小） |

（本轮表是共享输出缓冲之后的最终数据；在此之前、每层各开一块输出的版本在 16K/
32K 也有收益，但紧放置下会失败——见 §9.1 的共享说明。）

块数扫描：8K 4 块 708.5 / 8 块（未测）；16K 4 块 662.4 / 8 块 659.1；32K 4 块
553.4 / 8 块（更早的版本 509.3）。**默认 4 块**。`LLAMA_ATTN_PV_BLOCKS`（默认 8，
即 qb=256）仍可调；score cap 现在按**单块** KQ 计算，长 ctx 不再把 qb 压回 128。

为什么 16K 从 −4% 变成正收益：整张 score 张量（268 MB）被换成一块 KQ
（16K/4 块 = 4096×256×16×4 = 67 MB），输出不再有 8 份 q-block 切片 + concat
（各 268 MB），状态只在相邻块之间驻留；32K 的收益更大，因为 GEMM 路径的
workspace 在那里开始接近预算。8K 的收益最小（峰值本来就没有越界）。

紧放置的对照（`-ncmoe 33`）：GEMM 路径的 workspace 越过 8 GiB 卡的预算，
PP 掉到 345 t/s；融合路径的常驻量小得多，仍能跑 668 t/s。注意这项对内存状态敏感，
必须用 120 s 以上的冷却时间重复测量。

### 9.3 剩余工作

1. **压 PV 内核的 ~1.35× 差距**：更宽的 per-thread tile / split-K，或驱动真正向量化
   的 f16 dot2（当前 SPIR-V 把 `fma` 降成 f32 mul/add）。
2. **K 的整张 F32 反量化**（16K 33.5 MB、32K 67 MB）仍在；可以按 chunk 做。
3. 每个 q-block 的 mask 链（5 个 `[n_kv, nqb]` 中间张量）仍按块重复计算，可以提升到
   q-block 之外（但会增加所有块同时驻留的 mask 内存）。
4. 更长的 ctx（64K+）下固定块数会让 ckv 线性增长；需要在"节点数恒定"与"块大小上限"
   之间重新取舍（当前用单块 score cap 压 qb）。

## 10. 结论

- 本目标在 **decode 上已经实现**（V 量化格式直接参与 P·V），无需改动；
  在 **GEMM 预填充上**，完整浮点 V 确实存在，但它的直接成本只有 0.2 ms/层，
  大头是后续 GEMM 反复读 F32 V^T。
- 把 V 留在量化格式做 PV，受"block 沿 d、整数点积沿 k 不可用"的限制，
  **算力收益上限约 10–25% 的 PV**，折到 10k prompt 只有 ~1% PP；它的主要价值是
  **省 41 MB–1.07 GB 的 workspace**，而长 ctx 下 workspace 正是容量悬崖的触发项。
- 若要在长 prompt 上拿到结构性收益，应把 V 融合作为 **flash 式预填充**（设计 B）的
  一部分：同时去掉 score/softmax 的整张中间张量（其体积是 V 的 4 倍）和 concat，
  这才是值 10%+ PP 的改动。

## 复现

```sh
# 1) 10k prompt 的逐 kernel 计时（设备时间戳）
set GGML_VK_PERF_LOGGER=1
set LLAMA_ATTN_GEMM_DEBUG=1
build/bin/llama-bench -m <Q4_K_XL.gguf> -p 10240 -n 0 -r 1 -ngl 99 -dev Vulkan1 ^
  -ncmoe 33 -t 8 -fa on -ub 2048 -b 2048 -ctk q8_0 -ctv q8_0 -lm none

# 2) PV 形状的独立吞吐（临时在 tests/test-backend-ops.cpp 的 make_test_cases_perf 加：
#    new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 256, 128, k, {2,1}, {8,1})
#    new test_mul_mat(GGML_TYPE_Q4_0, GGML_TYPE_F32, 256, 128, k, {2,1}, {8,1})
#    以及 bs={16,1}, nr={1,1} 的无广播对照）
build/bin/test-backend-ops perf -b Vulkan1 -o MUL_MAT -p "m=256.*k=32768"

# 3) 容量悬崖对照：-ncmoe 33（spill）vs -ncmoe 37（恢复）
build/bin/llama-bench -m <Q4_K_XL.gguf> -p 32768 -n 0 -r 1 -ngl 99 -dev Vulkan1 ^
  -ncmoe 37 -t 8 -fa on -ub 2048 -b 2048 -ctk q8_0 -ctv q8_0 -lm none

# 4) 设计 B 的融合路径（默认开启；LLAMA_ATTN_PV=0 回退到 GEMM 路径）
set LLAMA_ATTN_PV=0        # 对照组
build/bin/llama-bench -m <Q4_K_XL.gguf> -p 16384 -n 0 -r 1 -ngl 99 -dev Vulkan1 ^
  -ncmoe 37 -t 8 -fa on -ub 2048 -b 2048 -ctk q8_0 -ctv q8_0 -lm none
set LLAMA_ATTN_PV=1        # 融合路径；LLAMA_ATTN_PV_CHUNKS 默认 4
build/bin/llama-bench -m <Q4_K_XL.gguf> -p 16384 -n 0 -r 1 -ngl 99 -dev Vulkan1 ^
  -ncmoe 37 -t 8 -fa on -ub 2048 -b 2048 -ctk q8_0 -ctv q8_0 -lm none
build/bin/test-backend-ops test -b Vulkan1 -o ATTN_PV
```

（PowerShell 下 `set` 换成 `$env:NAME="1"`；`^` 换成反引号续行。）
