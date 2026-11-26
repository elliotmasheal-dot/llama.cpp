# apply-fuse-hunks.ps1 - apply the mode 3/4 bisect edits to common\speculative.cpp
# All-or-nothing: every anchor must match exactly once; the file is written back
# only if all pairs apply. Run from the repo root (or anywhere; path is absolute).
$ErrorActionPreference = 'Stop'

$p = Join-Path $PSScriptRoot 'common\speculative.cpp'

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

# P1: fuse_mode comment - document modes 3 and 4
$names += 'P1 fuse_mode comment'
$olds  += @'
// 0 = eager catch-up only, 1 = fused (default), 2 = fused + trace
'@
$news  += @'
// 0 = eager catch-up only, 1 = fused (default), 2 = fused + trace,
                                               // 3 = deferred catch-up as its own decode (bisect), 4 = eager catch-up + dev-row step-0 (bisect)
'@

# P2a: process() defer - split fuse_record / fuse_defer (mode 4 records but keeps the eager catch-up)
$names += 'P2a process fuse_record'
$olds  += @'
if (fuse_mode > 0 && fuse_pend[seq_id]) {
'@
$news  += @'
const bool fuse_record = fuse_mode > 0 && fuse_pend[seq_id];
                // mode 4 keeps the eager catch-up: the stash is recorded only so that the
                // step-0 can pair with the dev row (the bisect control for the pairing)
                const bool fuse_defer = fuse_record && fuse_mode != 4;

                if (fuse_record) {
'@

# P2b: process() defer flag
$names += 'P2b process fuse_defer'
$olds  += @'
defer_seq[seq_id] = true;
'@
$news  += @'
defer_seq[seq_id] = fuse_defer;
'@

# P3: draft() fuse block - mode 3 runs the deferred catch-up as its own decode
$names += 'P3 draft mode-3 catch-up branch'
$olds  += @'
// prepend the accepted span rows (output=false: KV only)
'@
$news  += @'
if (fuse_mode == 3) {
                            // bisect control: the deferred catch-up as its own decode, separate
                            // from the step-0 below (tests the defer timing alone; the step-0
                            // pairs via the host pending_h like the classic path)
                            common_batch batch_cu(ctx_dft);
                            for (int32_t j = 0; j <= fuse_m; ++j) {
                                const auto & r = fs.rows[j];
                                int32_t jdx = -1;
                                if (r.embd.empty()) {
                                    jdx = batch_cu.add(r.id, r.pos[0], seq_id, false);
                                } else {
                                    llama_embd e = { r.embd.data(), 1, (size_t) r.embd.size() };
                                    jdx = batch_cu.add_embd(e, r.pos.data(), seq_id, false);
                                }
                                // identical pairings to the eager catch-up: row 0 reads the pending
                                // scratch row (uploaded at stash time), row j reads the dev row k-1
                                batch_cu.set_embd_state_row(jdx, r.k == fs.i_beg ? n_batch_tgt + seq_id : r.k - 1);
                            }
                            const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_cu.get());
                            if (rc != 0) {
                                SPC_ERR("deferred catch-up (mode 3) failed rc=%d\n", rc);
                                return;
                            }
                        } else if (fuse_mode != 4) {
                            // prepend the accepted span rows (output=false: KV only)
'@

# P4: draft() fuse block - close the else-if after the prepend loop
$names += 'P4 close else-if'
$olds  += @'
                            batch.set_embd_state_row(jdx, r.k == fs.i_beg ? n_batch_tgt + seq_id : r.k - 1);
                        }

                        if (fuse_mode > 1) {
'@
$news  += @'
                            batch.set_embd_state_row(jdx, r.k == fs.i_beg ? n_batch_tgt + seq_id : r.k - 1);
                        }
                        }

                        if (fuse_mode > 1) {
'@

# P5: draft() step-0 pairing - host pending_h in mode 3
$names += 'P5 step-0 pairing gate'
$olds  += @'
const int32_t idx = batch.add(dp.id_last, dp.pos0, seq_id, true);
            if (fuse_ok) {
'@
$news  += @'
const int32_t idx = batch.add(dp.id_last, dp.pos0, seq_id, true);
            if (fuse_ok && fuse_mode != 3) {
'@

# P6: trace message - include the mode
$names += 'P6 trace message'
$olds  += @'
SPC_INF("fused catch-up: seq %d, %d rows + step-0 @ pos %d\n",
'@
$news  += @'
SPC_INF("fused catch-up (mode %d): seq %d, %d rows + step-0 @ pos %d\n",
'@

# P7: trace args
$names += 'P7 trace args'
$olds  += @'
(int) seq_id, (int) (fuse_m + 1), (int) dp.pos0);
'@
$news  += @'
(int) fuse_mode, (int) seq_id, (int) (fuse_m + 1), (int) dp.pos0);
'@

# verify every anchor on the pristine text first
$ok = $true
for ($i = 0; $i -lt $names.Count; ++$i) {
    $old = Normalize $olds[$i]
    $count = [regex]::Matches($text, [regex]::Escape($old)).Count
    if ($count -ne 1) {
        Write-Output "PRE-CHECK FAIL: $($names[$i]) matched $count times"
        $ok = $false
    }
}

if (-not $ok) {
    Write-Output "ABORT: file unchanged"
    exit 1
}

# apply in memory
for ($i = 0; $i -lt $names.Count; ++$i) {
    $old = Normalize $olds[$i]
    $new = Normalize $news[$i]
    $count = [regex]::Matches($text, [regex]::Escape($old)).Count
    if ($count -ne 1) {
        Write-Output "APPLY FAIL: $($names[$i]) matched $count times"
        exit 1
    }
    $text = $text.Replace($old, $new)
    Write-Output "OK: $($names[$i])"
}

[System.IO.File]::WriteAllText($p, $text, $enc)
Write-Output "written: $((Get-Item $p).Length) bytes"
