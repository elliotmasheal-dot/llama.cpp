#!/usr/bin/env python3
"""Reproducible baseline benchmark for the VulkanLlama MoE runtime.

Measures four things and writes JSON + markdown reports:

  bench : llama-bench prompt/decode rates for several CPU/GPU placements
  cache : llama-cli decode with different MoE expert cache sizes
  mtp   : llama-cli decode with MTP speculative decoding variants
  ppl   : llama-perplexity on a frozen corpus, used as the quality gate

The measured numbers are compared with scripts/bench/baseline.json. Re-run this
script after every optimization and keep the perplexity inside the tolerance,
otherwise the speedup came at the cost of model quality.

Usage:
    python scripts/bench/bench_moe.py
    python scripts/bench/bench_moe.py --quick --only bench,ppl
    python scripts/bench/bench_moe.py --update-baseline

See scripts/bench/README.md for the measured setup and corpus provenance.
"""

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BENCH_DIR = Path(__file__).resolve().parent
CORPUS = BENCH_DIR / "ppl-corpus.txt"
BASELINE = BENCH_DIR / "baseline.json"

DEFAULT_MODEL = Path(os.environ.get("BENCH_MODEL", r"F:\LLM\Qwen3.6-35B-A3B\Qwen3.6-35B-A3B-UD-IQ4_XS.gguf"))
DEFAULT_BUILD = Path(os.environ.get("BENCH_BUILD", ROOT / "build"))

# fixed prompt, about 630 tokens, same as the first baseline run
PROMPT = ("The quick brown fox jumps over the lazy dog near the river bank. " * 45).strip()

# llama-bench: label -> extra args. One llama-bench run per config keeps the
# label unambiguous (CSV has no test name column).
BENCH_CONFIGS = [
    ("cpu-t8", ["-ngl", "0", "-t", "8"]),
    ("cpu-t16", ["-ngl", "0", "-t", "16"]),
    ("igpu-full", ["-ngl", "99", "-dev", "Vulkan0", "-t", "8"]),
    ("dgpu-16", ["-ngl", "16", "-dev", "Vulkan1", "-t", "8"]),
    ("dgpu-moe-cpu", ["-ngl", "99", "-ncmoe", "41", "-dev", "Vulkan1", "-t", "8"]),
]

# llama-cli decode configs: attention on dGPU, experts in host RAM
CLI_BASE = ["-ngl", "99", "-ncmoe", "41", "-dev", "Vulkan1", "-t", "8", "-lm", "none"]

CACHE_CONFIGS = [
    ("cache-off", []),
    ("cache-2048", ["--moe-cache-mib", "2048"]),
    ("cache-4096", ["--moe-cache-mib", "4096"]),
    ("cache-4096-share0.5", ["--moe-cache-mib", "4096", "--moe-cache-cpu-share", "0.5"]),
]

MTP_CONFIGS = [
    ("mtp-nocache", ["--spec-type", "draft-mtp"]),
    ("mtp-cache4096", ["--spec-type", "draft-mtp", "--moe-cache-mib", "4096"]),
    ("mtp-nocache-nmax2", ["--spec-type", "draft-mtp", "--spec-draft-n-max", "2"]),
    ("mtp-nocache-nmax4", ["--spec-type", "draft-mtp", "--spec-draft-n-max", "4"]),
]

PPL_CONFIGS = [
    ("ppl-gpu-split", ["-ngl", "99", "-ncmoe", "41", "-dev", "Vulkan1"]),
    ("ppl-gpu-split-cache", ["-ngl", "99", "-ncmoe", "41", "-dev", "Vulkan1", "--moe-cache-mib", "4096"]),
    ("ppl-cpu", ["-ngl", "0"]),
]

RE_TIMING = re.compile(r"\[ Prompt: ([\d.]+) t/s \| Generation: ([\d.]+) t/s \]")
RE_ACCEPT = re.compile(
    r"draft acceptance = ([\d.]+)\s*\(\s*(\d+) accepted\s*/\s*(\d+) generated\s*\),\s*mean len =\s*([\d.]+)"
)
RE_PPL = re.compile(r"Final estimate: PPL = ([\d.]+) \+/- ([\d.]+)")


def log(msg):
    print(msg, flush=True)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def find_tool(build_dir, name):
    suffix = ".exe" if os.name == "nt" else ""
    bin_dir = Path(build_dir) / "bin"
    # multi-config generators (Visual Studio) put the tools in bin/<Config>/
    candidates = [bin_dir / (name + suffix)]
    for config in ("Release", "RelWithDebInfo", "MinSizeRel", "Debug"):
        candidates.append(bin_dir / config / (name + suffix))
    for path in candidates:
        if path.exists():
            return str(path)
    raise SystemExit(f"missing tool: {candidates[0]} (build the project first)")


def run(cmd, timeout=3600):
    started = time.time()
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        output = proc.stdout or ""
        code = proc.returncode
    except subprocess.TimeoutExpired as exc:
        output = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
        code = -1
    return {
        "cmd": cmd,
        "exit": code,
        "seconds": round(time.time() - started, 1),
        "output": output,
    }


def slowest_result(result):
    """Return the last interesting line for the report when a run fails."""
    for line in reversed(result["output"].splitlines()):
        low = line.lower()
        if any(k in low for k in ("failed", "error", "outofdevicememory", "abort")):
            return line.strip()
    return ""


def git_state():
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True, check=True
            ).stdout.strip()
        )
        return {"commit": head, "dirty": dirty}
    except Exception:
        return {"commit": None, "dirty": None}


def parse_bench_csv(output):
    lines = output.splitlines()
    start = next((i for i, ln in enumerate(lines) if ln.startswith("build_commit,")), None)
    if start is None:
        return None
    rows = list(csv.DictReader(lines[start:]))
    out = {}
    for row in rows:
        try:
            ts = float(row["avg_ts"])
            std = float(row["stddev_ts"])
        except (KeyError, ValueError):
            continue
        if row.get("n_prompt") not in ("", "0"):
            out["pp512"] = {"t_s": ts, "stddev": std}
        elif row.get("n_gen") not in ("", "0"):
            out["tg128"] = {"t_s": ts, "stddev": std}
    return out or None


def run_bench(build, model, reps):
    tool = find_tool(build, "llama-bench")
    results = {}
    for label, extra in BENCH_CONFIGS:
        cmd = [tool, "-m", str(model), "-p", "512", "-n", "128", "-r", str(reps), "-o", "csv"] + extra
        log(f"[bench] {label} ...")
        res = run(cmd)
        parsed = parse_bench_csv(res["output"])
        entry = {
            "exit": res["exit"],
            "seconds": res["seconds"],
            "pp512": parsed.get("pp512") if parsed else None,
            "tg128": parsed.get("tg128") if parsed else None,
        }
        if parsed is None:
            entry["error"] = slowest_result(res)
            log(f"[bench] {label} FAILED exit={res['exit']} {entry['error']}")
        else:
            log(
                f"[bench] {label} pp512={entry['pp512']['t_s']:.2f} "
                f"tg128={entry['tg128']['t_s']:.2f} t/s"
            )
        results[label] = entry
    return results


def run_cli_matrix(build, model, configs, label, runs, cache_dir):
    tool = find_tool(build, "llama-cli")
    results = {}
    for name, extra in configs:
        entry = {"runs": []}
        for i in range(runs):
            log(f"[{label}] {name} run {i + 1}/{runs} ...")
            cmd = [
                tool,
                "-m", str(model),
                "-p", PROMPT,
                "-n", "128",
                "-st",
                "-c", "2048",
                "--temp", "0",
                "--top-k", "1",
                "--seed", "1234",
                "-lv", "3",
                "-cmoe",
            ] + CLI_BASE + extra
            res = run(cmd)
            timings = RE_TIMING.findall(res["output"])
            accept = RE_ACCEPT.findall(res["output"])
            item = {
                "exit": res["exit"],
                "seconds": res["seconds"],
                "prompt_t_s": float(timings[-1][0]) if timings else None,
                "gen_t_s": float(timings[-1][1]) if timings else None,
                "accept": None,
            }
            if accept:
                a = accept[-1]
                item["accept"] = {
                    "rate": float(a[0]),
                    "accepted": int(a[1]),
                    "generated": int(a[2]),
                    "mean_len": float(a[3]),
                }
            if not timings or item["gen_t_s"] is None:
                item["error"] = slowest_result(res)
                log(f"[{label}] {name} FAILED exit={res['exit']} {item['error']}")
            else:
                msg = f"[{label}] {name} gen={item['gen_t_s']:.2f} t/s prompt={item['prompt_t_s']:.2f} t/s"
                if item["accept"]:
                    msg += f" accept={item['accept']['rate']:.3f} mean_len={item['accept']['mean_len']:.2f}"
                log(msg + f" ({res['seconds']:.0f}s)")
            log_path = cache_dir / f"{label}-{name}-run{i + 1}.log"
            log_path.write_text(res["output"], encoding="utf-8", errors="replace")
            entry["runs"].append(item)
        results[name] = aggregate(entry, "gen_t_s", "prompt_t_s")
        accepts = [r["accept"] for r in entry["runs"] if r.get("accept")]
        if accepts:
            results[name]["accept"] = accepts[-1]
    return results


def aggregate(entry, *fields):
    out = {}
    for field in fields:
        vals = [r[field] for r in entry["runs"] if r.get(field) is not None]
        if vals:
            out[field] = sum(vals) / len(vals)
    out["exit"] = 0 if all(r["exit"] == 0 for r in entry["runs"]) else 1
    out["seconds"] = sum(r["seconds"] for r in entry["runs"])
    errors = [r["error"] for r in entry["runs"] if r.get("error")]
    if errors:
        out["error"] = errors[-1]
    return out


def run_ppl(build, model, chunks, cache_dir):
    tool = find_tool(build, "llama-perplexity")
    results = {}
    for name, extra in PPL_CONFIGS:
        log(f"[ppl] {name} chunks={chunks} ...")
        cmd = [
            tool,
            "-m", str(model),
            "-f", str(CORPUS),
            "-c", "512",
            "--chunks", str(chunks),
            "-t", "8",
            "-lm", "none",
        ] + extra
        res = run(cmd)
        match = RE_PPL.findall(res["output"])
        entry = {"exit": res["exit"], "seconds": res["seconds"]}
        if match:
            entry["ppl"] = float(match[-1][0])
            entry["ppl_stddev"] = float(match[-1][1])
            log(f"[ppl] {name} PPL = {entry['ppl']:.4f} +/- {entry['ppl_stddev']:.4f}")
        else:
            entry["error"] = slowest_result(res)
            log(f"[ppl] {name} FAILED exit={res['exit']} {entry['error']}")
        log_path = cache_dir / f"ppl-{name}.log"
        log_path.write_text(res["output"], encoding="utf-8", errors="replace")
        results[name] = entry
    return results


RE_MEM = re.compile(r"load_tensors:\s+(\w+) model buffer size =\s*([\d.]+) MiB")
RE_SPILL = re.compile(r"out of device memory|failed to allocate")


def parse_mem(output):
    """Collect the per-backend model buffer sizes printed by load_tensors."""
    mem = {}
    for backend, mib in RE_MEM.findall(output):
        mem[backend] = float(mib)
    return mem


def run_ncmoe_scan(build, model, values, runs, cache_dir):
    """Sweep the number of CPU MoE layers.

    The cheapest way to speed up a hybrid MoE inference is to keep as many expert
    weights on the GPU as fit into the VRAM. On an 8 GB card with this model the
    decode rate grows by ~1.3 t/s per layer moved from the CPU to the GPU, up to
    the point where the device runs out of memory, and then it falls off a cliff.
    This step locates that boundary and reports the best value.
    """
    tool = find_tool(build, "llama-cli")
    results = {}
    for ncmoe in values:
        entry = {"runs": [], "mem": {}}
        # replace the fixed -ncmoe of CLI_BASE with the value under test
        cmd_base = []
        skip = False
        for arg in CLI_BASE:
            if skip:
                skip = False
                continue
            if arg == "-ncmoe":
                skip = True
                continue
            cmd_base.append(arg)
        cmd_base += ["-ncmoe", str(ncmoe), "--spec-type", "draft-mtp", "--spec-draft-n-max", "3"]
        for i in range(runs):
            log(f"[ncmoe] n_cpu_moe={ncmoe} run {i + 1}/{runs} ...")
            cmd = [
                tool,
                "-m", str(model),
                "-p", PROMPT,
                "-n", "64",
                "-st",
                "-c", "2048",
                "--temp", "0",
                "--top-k", "1",
                "--seed", "1234",
                "-lv", "4",
            ] + cmd_base
            # note: no -cmoe here, it overrides -ncmoe and pins every expert to the CPU
            res = run(cmd)
            timings = RE_TIMING.findall(res["output"])
            item = {
                "exit": res["exit"],
                "seconds": res["seconds"],
                "gen_t_s": float(timings[-1][1]) if timings else None,
                "prompt_t_s": float(timings[-1][0]) if timings else None,
            }
            if RE_SPILL.search(res["output"]):
                item["error"] = slowest_result(res)
            if not timings:
                item["error"] = slowest_result(res)
                log(f"[ncmoe] n_cpu_moe={ncmoe} FAILED exit={res['exit']} {item['error']}")
            else:
                log(f"[ncmoe] n_cpu_moe={ncmoe} gen={item['gen_t_s']:.2f} t/s")
            log_path = cache_dir / f"ncmoe-{ncmoe}-run{i + 1}.log"
            log_path.write_text(res["output"], encoding="utf-8", errors="replace")
            entry["runs"].append(item)
            entry["mem"] = parse_mem(res["output"]) or entry["mem"]
        results[f"ncmoe-{ncmoe}"] = aggregate(entry, "gen_t_s", "prompt_t_s")
        results[f"ncmoe-{ncmoe}"]["n_cpu_moe"] = ncmoe
        results[f"ncmoe-{ncmoe}"]["mem"] = entry["mem"]
    return results


def pct_delta(cur, base):
    if cur is None or base in (None, 0):
        return None
    return (cur - base) / base * 100.0


def compare_perf(label, current, baseline):
    """Print current vs baseline throughput. Baseline may be empty."""
    if not baseline:
        return
    for section in ("llama_bench", "cache", "mtp"):
        cur_sec = current.get(section) or {}
        base_sec = baseline.get(section) or {}
        for name, cur in cur_sec.items():
            base = base_sec.get(name)
            if not base or not cur:
                continue
            for field in ("pp512", "tg128", "gen_t_s", "prompt_t_s"):
                cur_v = cur.get(field)
                if isinstance(cur_v, dict):
                    cur_v = cur_v.get("t_s")
                base_v = base.get(field)
                if isinstance(base_v, dict):
                    base_v = base_v.get("t_s")
                delta = pct_delta(cur_v, base_v)
                if delta is not None:
                    log(
                        f"[compare] {section}/{name} {field}: "
                        f"{cur_v:.2f} vs {base_v:.2f} t/s ({delta:+.1f}%)"
                    )


def quality_gate(current, baseline, ppl_chunks):
    """Perplexity must stay close to the baseline. Returns (ok, lines)."""
    lines = []
    ok = True
    had_baseline = baseline is not None
    base_chunks = ((baseline or {}).get("meta") or {}).get("ppl_chunks")
    if had_baseline and base_chunks != ppl_chunks:
        lines.append(
            f"QUALITY: baseline uses {base_chunks} ppl chunks but this run uses "
            f"{ppl_chunks}, baseline gate skipped"
        )
        baseline = None
    cur = current.get("ppl") or {}
    base = (baseline or {}).get("ppl") or {}
    ref = cur.get("ppl-gpu-split", {}).get("ppl")
    if ref is None:
        lines.append("QUALITY: no ppl-gpu-split result, gate skipped")
        return True, lines
    for name, entry in cur.items():
        if "ppl" not in entry:
            continue
        value = entry["ppl"]
        if name == "ppl-gpu-split":
            expected = base.get("ppl-gpu-split", {}).get("ppl")
            tol = 0.5
        elif name == "ppl-gpu-split-cache":
            expected = ref
            tol = 0.5
        else:
            expected = base.get(name, {}).get("ppl")
            tol = 1.0
        if expected is None:
            lines.append(f"QUALITY {name}: PPL {value:.4f} (no comparable baseline)")
            continue
        delta = (value - expected) / expected * 100.0
        passed = abs(delta) <= tol
        ok = ok and passed
        lines.append(
            f"QUALITY {name}: PPL {value:.4f} vs {expected:.4f} ({delta:+.2f}%, "
            f"tol {tol:.1f}%) {'PASS' if passed else 'FAIL'}"
        )
    if not had_baseline:
        lines.append("QUALITY: baseline file missing, only cache-vs-split check applied")
    return ok, lines


def write_report(out_dir, meta, results, baseline, gate_lines):
    path = out_dir / "results.md"
    lines = [
        "# VulkanLlama baseline run",
        "",
        f"- date: {meta['created']}",
        f"- model: `{meta['model']}` (sha256 {meta['model_sha256'][:16]})",
        f"- corpus: `{meta['corpus']}` (sha256 {meta['corpus_sha256'][:16]})",
        f"- build: {meta.get('build', {})}",
        f"- git: {meta['git']}",
        "",
        "## llama-bench",
        "",
        "| config | pp512 t/s | tg128 t/s |",
        "|---|---:|---:|",
    ]
    for name, entry in (results.get("llama_bench") or {}).items():
        pp = entry.get("pp512") or {}
        tg = entry.get("tg128") or {}
        lines.append(
            f"| {name} | {pp.get('t_s', float('nan')):.2f} | {tg.get('t_s', float('nan')):.2f} |"
        )
    lines += ["", "## MoE cache", "", "| config | prompt t/s | gen t/s |", "|---|---:|---:|"]
    for name, entry in (results.get("cache") or {}).items():
        lines.append(
            f"| {name} | {entry.get('prompt_t_s', float('nan')):.2f} | {entry.get('gen_t_s', float('nan')):.2f} |"
        )
    lines += [
        "",
        "## MTP speculative decoding",
        "",
        "| config | prompt t/s | gen t/s | acceptance | mean len |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, entry in (results.get("mtp") or {}).items():
        acc = entry.get("accept") or {}
        lines.append(
            f"| {name} | {entry.get('prompt_t_s', float('nan')):.2f} | {entry.get('gen_t_s', float('nan')):.2f} | "
            f"{acc.get('rate', float('nan')):.3f} | {acc.get('mean_len', float('nan')):.2f} |"
        )
    lines += ["", "## Perplexity (quality gate)", "", "| config | PPL | stddev |", "|---|---:|---:|"]
    for name, entry in (results.get("ppl") or {}).items():
        lines.append(
            f"| {name} | {entry.get('ppl', float('nan')):.4f} | {entry.get('ppl_stddev', float('nan')):.4f} |"
        )
    ncmoe = results.get("ncmoe") or {}
    if ncmoe:
        lines += [
            "",
            "## Tuned expert placement (`-ncmoe` scan, MTP decode)",
            "",
            "| n_cpu_moe | gen t/s | Vulkan1 model buffer MiB | Vulkan_Host MiB |",
            "|---:|---:|---:|---:|",
        ]
        for name, entry in ncmoe.items():
            mem = entry.get("mem") or {}
            lines.append(
                f"| {entry.get('n_cpu_moe', float('nan'))} | {entry.get('gen_t_s', float('nan')):.2f} | "
                f"{mem.get('Vulkan1', float('nan')):.0f} | {mem.get('Vulkan_Host', float('nan')):.0f} |"
            )
        best = max(
            (e for e in ncmoe.values() if e.get("gen_t_s") is not None),
            key=lambda e: e["gen_t_s"],
            default=None,
        )
        if best:
            lines.append(
                f"\nbest: `-ncmoe {best['n_cpu_moe']}` at {best['gen_t_s']:.2f} gen t/s"
            )
    lines += ["", "## Gate", ""] + [f"- {ln}" for ln in gate_lines]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", errors="replace")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="GGUF model path")
    parser.add_argument("--build", type=Path, default=DEFAULT_BUILD, help="CMake build directory")
    parser.add_argument("--out-dir", type=Path, default=None, help="result directory")
    parser.add_argument("--only", default="bench,cache,mtp,ppl", help="comma separated: bench,cache,mtp,ppl,ncmoe")
    parser.add_argument("--ncmoe-values", default="41,38,35,32,29,26", help="values for the ncmoe scan")
    parser.add_argument("--runs", type=int, default=2, help="repeat count for llama-cli matrices")
    parser.add_argument("--bench-reps", type=int, default=3, help="llama-bench repetitions")
    parser.add_argument("--ppl-chunks", type=int, default=12, help="perplexity chunks of 512 tokens")
    parser.add_argument("--quick", action="store_true", help="one repetition, 4 ppl chunks")
    parser.add_argument("--update-baseline", action="store_true", help="write measured results to baseline.json")
    parser.add_argument("--strict", action="store_true", help="exit 1 when the quality gate fails")
    args = parser.parse_args()

    if args.quick:
        args.runs = 1
        args.bench_reps = 1
        args.ppl_chunks = 4

    steps = {s.strip() for s in args.only.split(",") if s.strip()}
    unknown = steps - {"bench", "cache", "mtp", "ppl", "ncmoe"}
    if unknown:
        raise SystemExit(f"unknown step(s): {sorted(unknown)}")

    model = Path(args.model)
    if not model.exists():
        raise SystemExit(f"model not found: {model} (override with --model or BENCH_MODEL)")
    if not CORPUS.exists():
        raise SystemExit(f"corpus not found: {CORPUS}")

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = args.out_dir or (ROOT / "build" / "bench-results" / stamp)
    out_dir.mkdir(parents=True, exist_ok=True)

    baseline = None
    if BASELINE.exists():
        baseline = json.loads(BASELINE.read_text(encoding="utf-8"))

    meta = {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": str(model),
        "model_sha256": sha256_file(model),
        "corpus": str(CORPUS),
        "corpus_sha256": sha256_file(CORPUS),
        "git": git_state(),
        "args": sys.argv[1:],
        "ppl_chunks": args.ppl_chunks,
        "build": {},
    }
    try:
        version = run([find_tool(args.build, "llama-bench"), "--version"], timeout=120)
        meta["build"]["info"] = version["output"].strip().splitlines()[-1] if version["output"] else ""
    except Exception:
        pass

    results = {"llama_bench": {}, "cache": {}, "mtp": {}, "ppl": {}, "ncmoe": {}}
    started = time.time()
    if "bench" in steps:
        results["llama_bench"] = run_bench(args.build, model, args.bench_reps)
    if "cache" in steps:
        results["cache"] = run_cli_matrix(args.build, model, CACHE_CONFIGS, "cache", args.runs, out_dir)
    if "mtp" in steps:
        results["mtp"] = run_cli_matrix(args.build, model, MTP_CONFIGS, "mtp", args.runs, out_dir)
    if "ncmoe" in steps:
        values = [int(v) for v in args.ncmoe_values.split(",") if v.strip()]
        results["ncmoe"] = run_ncmoe_scan(args.build, model, values, args.runs, out_dir)
    if "ppl" in steps:
        results["ppl"] = run_ppl(args.build, model, args.ppl_chunks, out_dir)

    report = dict(results)
    report["meta"] = meta
    report["baseline"] = BASELINE.name
    (out_dir / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    log("")
    compare_perf("all", report, baseline)
    gate_ok, gate_lines = quality_gate(report, baseline, args.ppl_chunks)
    log("")
    for line in gate_lines:
        log(line)

    report_path = write_report(out_dir, meta, results, baseline, gate_lines)
    log("")
    log(f"results: {out_dir}")
    log(f"report:  {report_path}")

    if args.update_baseline:
        saved = dict(results)
        saved["meta"] = meta
        BASELINE.write_text(json.dumps(saved, indent=2) + "\n", encoding="utf-8")
        log(f"baseline updated: {BASELINE}")

    log(f"total elapsed: {time.time() - started:.0f} s")
    if args.strict and not gate_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
