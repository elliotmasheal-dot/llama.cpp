# apply-trim-hunks.ps1 - remove the mode 3/4 bisect scaffolding from common\speculative.cpp
# The bisect is complete and recorded in docs §7.1a; keep modes 0/1/2 only.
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

# T1: fuse_mode comment - drop the mode 3/4 line
$names += 'T1 fuse_mode comment'
$olds += @'
// 0 = eager catch-up only, 1 = fused (default), 2 = fused + trace,
                                               // 3 = deferred catch-up as its own decode (bisect), 4 = eager catch-up + dev-row step-0 (bisect)
'@
$news += @'
// 0 = eager catch-up only, 1 = fused (default), 2 = fused + trace
'@

# T2a: process() - drop the mode-4 keep-eager split
$names += 'T2a process fuse_record'
$olds += @'
const bool fuse_record = fuse_mode > 0 && fuse_pend[seq_id];
                // mode 4 keeps the eager catch-up: the stash is recorded only so that the
                // step-0 can pair with the dev row (the bisect control for the pairing)
                const bool fuse_defer = fuse_record && fuse_mode != 4;

                if (fuse_record) {
'@
$news += @'
if (fuse_mode > 0 && fuse_pend[seq_id]) {
'@

# T2b: process() - defer flag back to unconditional
$names += 'T2b process defer flag'
$olds += @'
defer_seq[seq_id] = fuse_defer;
'@
$news += @'
defer_seq[seq_id] = true;
'@

# T3: draft() - remove the mode-3 own-decode branch and the else-if chain
$names += 'T3 draft mode-3 branch removal'
$olds += @'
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
                            for (int32_t j = 0; j <= fuse_m; ++j) {
                                const auto & r = fs.rows[j];

                                int32_t jdx = -1;
                                if (r.embd.empty()) {
                                    jdx = batch.add(r.id, r.pos[0], seq_id, false);
                                } else {
                                    llama_embd e = { r.embd.data(), 1, (size_t) r.embd.size() };
                                    jdx = batch.add_embd(e, r.pos.data(), seq_id, false);
                                }

                                // identical pairings to the eager catch-up: row 0 reads the pending
                                // scratch row (uploaded at stash time), row j reads the dev row k-1
                                batch.set_embd_state_row(jdx, r.k == fs.i_beg ? n_batch_tgt + seq_id : r.k - 1);
                            }
                        }
'@
$news += @'
                        // prepend the accepted span rows (output=false: KV only)
                        for (int32_t j = 0; j <= fuse_m; ++j) {
                            const auto & r = fs.rows[j];

                            int32_t jdx = -1;
                            if (r.embd.empty()) {
                                jdx = batch.add(r.id, r.pos[0], seq_id, false);
                            } else {
                                llama_embd e = { r.embd.data(), 1, (size_t) r.embd.size() };
                                jdx = batch.add_embd(e, r.pos.data(), seq_id, false);
                            }

                            // identical pairings to the eager catch-up: row 0 reads the pending
                            // scratch row (uploaded at stash time), row j reads the dev row k-1
                            batch.set_embd_state_row(jdx, r.k == fs.i_beg ? n_batch_tgt + seq_id : r.k - 1);
                        }
'@

# T4: step-0 pairing gate - drop the mode-3 exclusion
$names += 'T4 step-0 pairing gate'
$olds += @'
            if (fuse_ok && fuse_mode != 3) {
'@
$news += @'
            if (fuse_ok) {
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
