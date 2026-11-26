# apply-cleanup-hunks.ps1 - post-bisect cleanup (all-or-nothing anchored replacements)
# 1. llama-context.cpp: drop the LLAMA_DBG_NEXTN one-off dump (bisect tool, served its purpose)
# 2. speculative.cpp: fix the off-by-4 indentation of the prepend loop inside the new else-if
$ErrorActionPreference = 'Stop'

function Apply-Hunks([string]$path, [string[]]$names, [string[]]$olds, [string[]]$news) {
    $bytes = [System.IO.File]::ReadAllBytes($path)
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

    # pre-check every anchor
    for ($i = 0; $i -lt $names.Count; ++$i) {
        $old = Normalize $olds[$i]
        $count = [regex]::Matches($text, [regex]::Escape($old)).Count
        if ($count -ne 1) {
            Write-Output "PRE-CHECK FAIL: $($names[$i]) matched $count times - ABORT, file unchanged"
            exit 1
        }
    }
    for ($i = 0; $i -lt $names.Count; ++$i) {
        $old = Normalize $olds[$i]
        $new = Normalize $news[$i]
        $text = $text.Replace($old, $new)
        Write-Output "OK: $($names[$i])"
    }
    [System.IO.File]::WriteAllText($path, $text, $enc)
    Write-Output "written: $path ($((Get-Item $path).Length) bytes)"
}

# --- 1. llama-context.cpp: remove the dbg dump block entirely ---
$ctx = Join-Path $PSScriptRoot 'src\llama-context.cpp'
Apply-Hunks $ctx @('ctx: drop dbg dump') @(
@'
            // [fused-catchup bisect] env-gated (LLAMA_DBG_NEXTN): dump the h_nextn tensor the
            // extraction is about to read - fires on the draft step-0 (n_tokens == 1) and the
            // fused mixed batch (n_outputs == 1 < n_tokens), the two shapes the bisect compares
            if (getenv("LLAMA_DBG_NEXTN") && t_h_nextn && !write_h_nextn &&
                    cparams.pooling_type == LLAMA_POOLING_TYPE_NONE &&
                    n_outputs == 1 && n_tokens_prev == 0 && (int64_t) ubatch.n_tokens <= 5) {
                const uint32_t  n_e  = hparams.n_embd_out();
                const int64_t   ne1  = t_h_nextn->ne[1];
                std::vector<float> row_dbg(n_e);

                synchronize();
                ggml_backend_tensor_get(t_h_nextn, row_dbg.data(), 0, n_e*sizeof(float));
                LLAMA_LOG_INFO("dbg_nextn: masked=%d n_tokens=%d t='%s' ne1=%lld row0: %.4f %.4f %.4f",
                        (int) masked, (int) ubatch.n_tokens, t_h_nextn->name, (long long) ne1,
                        row_dbg[0], row_dbg[1], row_dbg[2]);
                if (ne1 > 1) {
                    ggml_backend_tensor_get(t_h_nextn, row_dbg.data(), (size_t) (ne1 - 1)*n_e*sizeof(float), n_e*sizeof(float));
                    LLAMA_LOG_INFO(" rowL: %.4f %.4f %.4f", row_dbg[0], row_dbg[1], row_dbg[2]);
                }
                LLAMA_LOG_INFO("\n");
            }

'@
) @(
@'
'@
)

# --- 2. speculative.cpp: reindent the prepend loop inside the else-if ---
$spec = Join-Path $PSScriptRoot 'common\speculative.cpp'
Apply-Hunks $spec @('spec: prepend loop indentation') @(
@'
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
) @(
@'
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
)
