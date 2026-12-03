# MoE runtime benchmark

Reproducible baseline for the VulkanLlama MoE runtime. The script measures
speed and model quality, keeps both in one report, and compares the numbers
with `baseline.json`. Use it after every optimization: a faster run that lowers
quality is not progress.

## What is measured

| step | tool | purpose |
|---|---|---|
| `bench` | `llama-bench` | prompt and decode rates for five CPU/GPU placements |
| `cache` | `llama-cli` | decode with different MoE expert cache sizes |
| `mtp` | `llama-cli` | decode with MTP speculative decoding variants |
| `ppl` | `llama-perplexity` | perplexity on a frozen corpus, quality gate |

The default setup is the reference machine:

- AMD Ryzen 7 6800HS (8C/16T, 39 GiB RAM)
- Radeon 680M iGPU (`Vulkan0`, shared 24 GiB), Radeon RX 6700S (`Vulkan1`, 8 GiB)
- Qwen3.6 35B A3B, IQ4_XS (about 17 GiB), attention on `Vulkan1`, experts in host RAM

## Requirements

- a completed CMake build with `GGML_VULKAN=ON` and `GGML_CPU=ON`
- Python 3.9 or newer, standard library only
- the default model at `F:\LLM\Qwen3.6-35B-A3B-UD-IQ4_XS.gguf`

Override the paths with `--model` and `--build`, or with the `BENCH_MODEL` and
`BENCH_BUILD` environment variables. The model must be the exact file recorded
in `baseline.json`, otherwise both speed and perplexity are not comparable
(the model sha256 is checked into the report).

## Usage

```sh
# full matrix, 2 runs per llama-cli config, 3 llama-bench repetitions
python scripts/bench/bench_moe.py

# fast sanity run while iterating on a kernel
python scripts/bench/bench_moe.py --quick --only bench,ppl

# only measure speed
python scripts/bench/bench_moe.py --only bench,cache,mtp

# accept the current numbers as the new reference
python scripts/bench/bench_moe.py --update-baseline
```

Results go to `build/bench-results/<timestamp>/` (`results.json`,
`results.md`, and one log per run). `build/` is already git ignored.

`--strict` makes the script exit with code 1 when the quality gate fails,
which is useful in automation.

## Quality gate

Perplexity is computed with `--chunks 12 -c 512` on `ppl-corpus.txt`, pinned
experts, and greedy sampling. The gate rules:

- `ppl-gpu-split` must stay within 0.5% of the value in `baseline.json`
- `ppl-gpu-split-cache` must stay within 0.5% of the current `ppl-gpu-split`,
  which proves the MoE expert cache does not change the math
- `ppl-cpu` must stay within 1.0% of the value in `baseline.json`

Anything above that means the code changed the model output, not just the
speed.

The baseline is recorded with 12 chunks. The gate only compares runs that use
the same `--ppl-chunks`, so `--quick` (4 chunks) skips the baseline comparison
but still checks the cache variant against the current split run.

## Real-content decode benchmark

`real_task_bench.py` drives `llama-server` through `/completion` and reports the
per-request `timings.predicted_per_second` and the server's speculative statistics
(`draft acceptance`, `mean len`). Only the server prints acceptance, so this is
the tool to check `--spec-type draft-mtp` on content that is not the repetitive
speed prompt.

```sh
# download once (git-ignored corpus dir), then:
python scripts/bench/real_task_bench.py --spec auto --n-predict 256
python scripts/bench/real_task_bench.py --ctx 32768 --prompt-chars 32000 --n-predict 192
python scripts/bench/real_task_bench.py --spec none          # plain-decode baseline
python scripts/bench/real_task_bench.py --temps 0,0.7        # one load, greedy vs sampling
python scripts/bench/real_task_bench.py --spec draft-mtp --n-max 5 \
    --synth-rates 0.8,0.35,0.12,0.04,0.01                    # controlled draft-depth test
```

Prompts are slices of Shakespeare, CPython, Rust, the llama.cpp README, a Chinese
technical weekly and the committed enwik8 prose. A run waits 30 s after the
server exits by default: WDDM releases device memory lazily, and a server started
too soon sees less free VRAM and the fit places fewer layers (the script prints
the fit's free-memory reading; runs should agree on it). Results land in
`build/real-task-results/<timestamp>/`.

## Corpus

`ppl-corpus.txt` is a frozen 39.7 KiB slice of English prose:

- source: [enwik8](http://mattmahoney.net/dc/enwik8.zip), the 2006 English
  Wikipedia dump prepared by Matt Mahoney, licensed CC BY-SA
- slice: characters 10,000,000 to 10,200,000 of the raw dump
- cleanup: wikitext links reduced to their display text, templates, HTML tags
  and entities removed, lines shorter than 60 characters dropped, first
  40,000 characters kept and trimmed to a whole line

The file is committed so the corpus never changes. Its sha256 is recorded in
every report.

## Adding a variant

Add a `(label, extra_args)` entry to `BENCH_CONFIGS`, `CACHE_CONFIGS`,
`MTP_CONFIGS` or `PPL_CONFIGS` in `bench_moe.py`. Keep the label stable: the
comparison with `baseline.json` is by label.
