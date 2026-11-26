# apply-docs-hunks.ps1 - record the graph-level fused-catchup redo in docs/optimization-plan.md
$ErrorActionPreference = 'Stop'
$p = Join-Path $PSScriptRoot 'docs\optimization-plan.md'

$bytes = [System.IO.File]::ReadAllBytes($p)
$hasBom = $bytes.Length -ge 3 -and $bytes[0] -eq 0xEF -and $bytes[1] -eq 0xBB -and $bytes[2] -eq 0xBF
$enc = [System.Text.UTF8Encoding]::new($hasBom)
$text = $enc.GetString($bytes)
$crlf = $text.Contains("`r`n")

function Normalize([string]$s) {
    $s = $s.TrimEnd("`r`n")
    $s = $s -replace "`r`n", "`n"
    if ($crlf) { $s = $s -replace "`n", "`r`n" }
    return $s
}

$names = @()
$olds  = @()
$news  = @()

# D1: append the graph-level redo record right after the rejected spec-layer attempt note
$names += 'D1 graph-level redo record'
$olds += @'
可攻击 host 合计 ~4-5 ms/round。
   b.
'@
$news += @'
可攻击 host 合计 ~4-5 ms/round。
      **2026-11-26 图级重做（定案：根因句柄级定位，fused 上线，质量零损，+2.6% TG）**：按"走图级改造路线"重做。根因（句柄级）：实际加载 arch 是 `qwen35moe`（不是上段猜测的 qwen4exp——后者本来就正确），`src/models/qwen35moe.cpp` `graph_mtp` 无条件把 **dense 未裁剪** tensor 赋给 `res->t_h_nextn`，违反 masked 不变量——masked 时提取按 `n_rows = n_outputs` 行读取且 `get_embeddings_nextn_ith` 经 output_ids 解析行号，混合 output 批下读到 stash 行 0 而非 step-0（`qwen4exp.cpp` / `deepseek4.cpp` 均正确：`masked ? flat_out : flat`）。eager 流永不触发（catch-up n_outputs=0、单步 n_tokens==1、warmup 未消费），属潜伏 bug。修复：masked 时 `t_h_nextn = ggml_get_rows(cur, inp_out_ids)` + `build_forward_expand`。bisect 定案：mode 3（catch-up 独立延迟 decode）与 mode 4（eager + dev 行配对）acceptance 均与 eager 逐位一致（45/53=0.84906，mean 3.50）→ 排除 defer 与配对，锁定混合批提取；修复后 fused n128 **91/107=0.85047，mean 3.53**（精确锚点）。速度（冷却 ABBA n128 同会话配对）：fused 净 **−2.88 ms/轮 ≈ +2.6% TG**，分解 = draft 桶 **+1.07 ms/轮**（混合批税，8/8 完全分离，n64 复现 +1.03）+ target 侧 **−3.94 ms/轮**（catch-up decode 免除）。总吞吐单项配对因 ±8% 机器噪声未达显著（t≈0.5），以分解口径为准。**教训**：同会话内热/VRAM 状态阶跃（实测 18%）会让先后单发对比符号翻转（曾测得 fused "慢 4%" 的伪象）；此类小效应必须用分解口径（`dur(b,g,a)`）+ 交错/ABBA 配对，不能只看总 t/s。env `LLAMA_SPEC_FUSE_CATCHUP`：0=eager 对照，1=fused（默认），2=fused+trace。
   b.
'@

# D2: add the env switch to the §5 quick reference table
$names += 'D2 §5 env table row'
$olds += @'
| `LLAMA_MOE_CPU_REPACK` / `_PLAIN` / `_ROUTER` | 0 | §4 的实验路径（`_ROUTER=1` 见 §1 长prompt/TG 优先配置，R7 复测短 ctx 无代价） |
'@
$news += @'
| `LLAMA_MOE_CPU_REPACK` / `_PLAIN` / `_ROUTER` | 0 | §4 的实验路径（`_ROUTER=1` 见 §1 长prompt/TG 优先配置，R7 复测短 ctx 无代价） |
| `LLAMA_SPEC_FUSE_CATCHUP` | 1 | MTP catch-up 融合：0=eager 对照，1=fused（默认，+2.6% TG），2=fused+trace；见 §7.1a 图级重做记录 |
'@

$ok = $true
for ($i = 0; $i -lt $names.Count; ++$i) {
    $old = Normalize $olds[$i]
    $count = [regex]::Matches($text, [regex]::Escape($old)).Count
    if ($count -ne 1) {
        Write-Output "PRE-CHECK FAIL: $($names[$i]) matched $count times"
        $ok = $false
    }
}
if (-not $ok) { Write-Output "ABORT: file unchanged"; exit 1 }

for ($i = 0; $i -lt $names.Count; ++$i) {
    $old = Normalize $olds[$i]
    $new = Normalize $news[$i]
    $text = $text.Replace($old, $new)
    Write-Output "OK: $($names[$i])"
}
[System.IO.File]::WriteAllText($p, $text, $enc)
Write-Output "written: $((Get-Item $p).Length) bytes"
