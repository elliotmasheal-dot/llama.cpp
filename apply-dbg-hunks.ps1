# apply-dbg-hunks.ps1 - fix qwen35moe::graph_mtp: respect embeddings_nextn_masked for t_h_nextn
$ErrorActionPreference = 'Stop'
$p = Join-Path $PSScriptRoot 'src\models\qwen35moe.cpp'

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

$old = @'
    cb(cur, "h_nextn", -1);
    res->t_h_nextn= cur;

    cur = ggml_get_rows(ctx0, cur, inp_out_ids);
'@
$new = @'
    cb(cur, "h_nextn", -1);
    // masked semantics: t_h_nextn must hold only the output rows - the extraction
    // (llama-context "extract nextn embeddings") reads rows [0, n_outputs) when
    // embeddings_nextn_masked is set, and get_embeddings_nextn_ith() resolves the
    // batch row through output_ids. The dense tensor is only valid unmasked; a
    // mixed-output batch would hand the extraction the wrong row (e.g. the fused
    // catch-up's row 0 instead of the step-0). See qwen4exp::graph_mtp, which does
    // the same via flat_out.
    res->t_h_nextn = cparams.embeddings_nextn_masked ? ggml_get_rows(ctx0, cur, inp_out_ids) : cur;
    if (cparams.embeddings_nextn_masked) {
        ggml_build_forward_expand(gf, res->t_h_nextn);
    }

    cur = ggml_get_rows(ctx0, cur, inp_out_ids);
'@

$oldN = Normalize $old
$newN = Normalize $new

$count = [regex]::Matches($text, [regex]::Escape($oldN)).Count
if ($count -ne 1) {
    Write-Output "FAIL: anchor matched $count times - aborting, file unchanged"
    exit 1
}

$text = $text.Replace($oldN, $newN)
[System.IO.File]::WriteAllText($p, $text, $enc)
Write-Output "OK: qwen35moe graph_mtp t_h_nextn masked fix applied"
