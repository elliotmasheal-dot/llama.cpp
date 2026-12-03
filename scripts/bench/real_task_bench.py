#!/usr/bin/env python3
"""Measure decode throughput and MTP acceptance on realistic corpora.

The server prints per-request speculative statistics ("draft acceptance = ...")
at INFO level; llama-cli does not, so this harness drives llama-server through
/completion and parses the log after every request.

Prompts are slices of downloaded real-world text (prose, code, technical docs,
Chinese) plus the synthetic repeated-sentence prompt used by the speed bench,
which is what the high acceptance numbers in the docs are measured on.

Corpora (downloaded to build/corpus-download, git-ignored):
  shakespeare/tinyshakespeare.txt  https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
  code/cpython_tasks.py            https://raw.githubusercontent.com/python/cpython/main/Lib/asyncio/tasks.py
  code/sort.rs                     https://raw.githubusercontent.com/rust-lang/rust/master/library/alloc/src/slice.rs
  wiki/README.md                   https://raw.githubusercontent.com/ggml-org/llama.cpp/master/README.md
  zh/weekly.md                     https://raw.githubusercontent.com/ruanyf/weekly/master/README.md
  enwik8 prose: the committed scripts/bench/ppl-corpus.txt

Usage:
  python scripts/bench/real_task_bench.py --spec "draft-mtp" --n-max 5
  python scripts/bench/real_task_bench.py --spec none
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BUILD = Path(os.environ.get("BENCH_BUILD", ROOT / "build"))
DEFAULT_MODEL = Path(os.environ.get(
    "BENCH_MODEL", r"F:\models\Qwen3.6-35B-A3B\Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf"))
DEFAULT_CORPUS = ROOT / "build" / "corpus-download"
REPO_PROSE = ROOT / "scripts" / "bench" / "ppl-corpus.txt"

BENCH_PROMPT = ("The quick brown fox jumps over the lazy dog near the river bank. " * 45).strip()

RE_ACCEPT = re.compile(
    r"draft acceptance = ([\d.]+)\s*\(\s*(\d+) accepted\s*/\s*(\d+) generated\s*\),\s*mean len =\s*([\d.]+)"
)


def log(msg):
    print(msg, flush=True)


def slice_text(path, chars=6000, skip=0):
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    return text[skip:skip + chars]


def build_prompts(corpus_dir, chars=6000):
    prompts = {}
    prompts["bench-repeat"] = BENCH_PROMPT
    if REPO_PROSE.exists():
        prompts["enwik8-prose"] = slice_text(REPO_PROSE, chars)
    sh = corpus_dir / "shakespeare" / "tinyshakespeare.txt"
    if sh.exists():
        prompts["shakespeare"] = slice_text(sh, chars, 20000)
    py = corpus_dir / "code" / "cpython_tasks.py"
    if py.exists():
        prompts["code-python"] = slice_text(py, chars, 2000)
    rs = corpus_dir / "code" / "sort.rs"
    if rs.exists():
        prompts["code-rust"] = slice_text(rs, chars, 2000)
    wk = corpus_dir / "wiki" / "README.md"
    if wk.exists():
        prompts["technical-doc"] = slice_text(wk, chars)
    zh = corpus_dir / "zh" / "weekly.md"
    if zh.exists():
        prompts["chinese"] = slice_text(zh, chars)
    # a long, mixed prompt shaped like an agentic/coding session: docs, prose, code, Chinese
    parts = []
    for name in ("technical-doc", "enwik8-prose", "code-python", "chinese", "shakespeare"):
        if name in prompts:
            parts.append(prompts[name])
    if parts:
        long_text = "\n\n".join(parts)
        while len(long_text) < chars:
            long_text += "\n\n" + long_text[:chars]
        prompts["long-mixed"] = long_text[:chars]
    return prompts


def wait_ready(port, proc, timeout=600):
    deadline = time.time() + timeout
    url = f"http://127.0.0.1:{port}/health"
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early with {proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(1)
    raise RuntimeError("server did not become ready")


def post_completion(port, prompt, n_predict, temp=0.0, timeout=1200):
    body = json.dumps({
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": temp,
        "top_k": 1 if temp <= 0 else 40,
        "top_p": 1.0 if temp <= 0 else 0.95,
        "seed": 1234,
        "cache_prompt": False,
        "stream": False,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/completion",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


RE_FIT_FREE = re.compile(r"projected to use \d+ MiB of device memory vs\. (\d+) MiB of free device memory")


def parse_fit_free(log_path):
    text = Path(log_path).read_text(encoding="utf-8", errors="replace")
    m = RE_FIT_FREE.search(text)
    return int(m.group(1)) if m else None


def parse_accept(log_path, offset):
    text = Path(log_path).read_text(encoding="utf-8", errors="replace")[offset:]
    matches = RE_ACCEPT.findall(text)
    if not matches:
        return None
    a = matches[-1]
    return {"rate": float(a[0]), "accepted": int(a[1]), "generated": int(a[2]), "mean_len": float(a[3])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default=None)
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--corpus", default=str(DEFAULT_CORPUS))
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--port", type=int, default=8123)
    ap.add_argument("--n-predict", type=int, default=128)
    ap.add_argument("--prompt-chars", type=int, default=6000)
    ap.add_argument("--temp", type=float, default=0.0)
    # comma separated temperatures, run in the same server process (one load, same background
    # load); e.g. "0,0.7" isolates the sampling path from machine noise
    ap.add_argument("--temps", default=None)
    # benchmarking-only: replace target verification with these unconditional per-position
    # acceptance probabilities, so depth experiments do not depend on the generated content
    ap.add_argument("--synth-rates", default=None)
    ap.add_argument("--auto-tune", default="on", choices=["on", "off"])
    ap.add_argument("--spec", default="auto", choices=["auto", "draft-mtp", "none"])
    ap.add_argument("--n-max", type=int, default=None)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", default=str(ROOT / "build" / "real-task-results"))
    # WDDM releases a dead process's device memory lazily; a server started too soon sees less
    # free VRAM and the fit places fewer expert layers (measured 3.8 vs 7.4 GiB). That changes
    # the placement, so every result records the fit's free-memory reading for validation.
    ap.add_argument("--cooldown", type=float, default=25.0)
    ap.add_argument("--only", default=None, help="comma separated prompt names")
    args = ap.parse_args()

    server = args.server
    if server is None:
        for cand in (DEFAULT_BUILD / "bin" / "Release" / "llama-server.exe",
                     DEFAULT_BUILD / "bin" / "llama-server.exe"):
            if cand.exists():
                server = str(cand)
                break
    if server is None:
        raise SystemExit("llama-server not found")

    out_dir = Path(args.out) / time.strftime("%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    server_log = out_dir / "server.log"

    cmd = [server, "-m", args.model, "-c", str(args.ctx), "-np", "1",
           "-t", str(args.threads), "--port", str(args.port),
           "--auto-tune", args.auto_tune, "-lv", "4"]
    if args.spec == "draft-mtp":
        cmd += ["--spec-type", "draft-mtp"]
        if args.n_max is not None:
            cmd += ["--spec-draft-n-max", str(args.n_max)]
    elif args.spec == "none":
        cmd += ["--spec-type", "none"]
    if args.synth_rates:
        cmd += ["--spec-synth-rates", args.synth_rates]

    log(" ".join(cmd))
    logf = open(server_log, "w", encoding="utf-8", errors="replace")
    t0 = time.time()
    proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT)
    try:
        wait_ready(args.port, proc)
        free_mib = parse_fit_free(server_log)
        log(f"server ready in {time.time() - t0:.1f}s, fit free device memory: {free_mib} MiB")
        prompts = build_prompts(Path(args.corpus), args.prompt_chars)
        only = set(args.only.split(",")) if args.only else None
        temps = [float(t) for t in args.temps.split(",")] if args.temps else [args.temp]
        results = {}
        for name, prompt in prompts.items():
            if only and name not in only:
                continue
            for temp in temps:
                logf.flush()
                offset = server_log.stat().st_size
                t = time.time()
                resp = post_completion(args.port, prompt, args.n_predict, temp)
                dt = time.time() - t
                timings = resp.get("timings", {})
                time.sleep(1.0)  # let the slot-release statistics reach the log
                accept = parse_accept(server_log, offset)
                item = {
                    "prompt_chars": len(prompt),
                    "temp": temp,
                    "wall_s": round(dt, 2),
                    "prompt_t_s": timings.get("prompt_per_second"),
                    "gen_t_s": timings.get("predicted_per_second"),
                    "n_prompt": timings.get("prompt_n"),
                    "n_predicted": timings.get("predicted_n"),
                    "accept": accept,
                }
                key = f"{name}@{temp:g}"
                results[key] = item
                acc = f" accept={accept['rate']:.3f} mean_len={accept['mean_len']:.2f}" if accept else " accept=n/a"
                log(f"{key:20s} prompt={item['prompt_t_s']:8.1f} t/s  gen={item['gen_t_s']:7.2f} t/s{acc}")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
        logf.close()
        if args.cooldown > 0:
            time.sleep(args.cooldown)

    summary = {
        "cmd": cmd,
        "ctx": args.ctx,
        "spec": args.spec,
        "n_max": args.n_max,
        "temp": args.temp,
        "temps": args.temps,
        "prompt_chars": args.prompt_chars,
        "fit_free_mib": parse_fit_free(server_log),
        "results": results,
    }
    (out_dir / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log(f"results: {out_dir / 'results.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
