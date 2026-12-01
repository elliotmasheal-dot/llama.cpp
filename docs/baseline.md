# Baseline performance: Qwen3.6 35B A3B

> The configuration for a given model/device/context is derived automatically by `--auto-tune`
> (on by default) since the auto-tune work: see [auto-tune.md](auto-tune.md). The numbers below
> are the measured baselines the tuner's rules are calibrated against.

Reference numbers for later optimization work. Measured on the `fast-vulkan`
trim (CPU + Vulkan only), build `b12627-225a5345b`, 2026-11-22.

All numbers below can be reproduced with `scripts/bench/bench_moe.py`, which
also computes perplexity and fails the run when quality drops. See
[Reproduce](#reproduce) at the end.

## Machine

| | |
|---|---|
| CPU | AMD Ryzen 7 6800HS, 8 cores / 16 threads |
| RAM | 39.2 GiB |
| iGPU | AMD Radeon 680M (Vulkan0, 24 GiB shared memory) |
| dGPU | AMD Radeon RX 6700S, 8 GiB GDDR6, PCIe 4.0 x8 (Vulkan1) |
| GPU driver | AMD proprietary, 26.11.2 (Vulkan 1.4.315) |
| OS | Windows 11 Pro for Workstations, 26300 |
| Toolchain | Clang 23.1.6, CMake 4.4.4, Ninja, Vulkan SDK 1.4.363 |

## Model

`F:\LLM\Qwen3.6-35B-A3B-UD-IQ4_XS.gguf`

| | |
|---|---|
| architecture | `qwen35moe` |
| parameters | 35.51 B total, about 3 B active (256 experts, top-8) |
| quantization | IQ4_XS, 4.25 bpw, 16.95 GiB, 753 tensors |
| blocks | 41 (block 40 is an MTP head; 40 transformer layers run, the MTP head drives speculative decoding) |
| expert FFN | 512, shared expert FFN 512 |
| embedding | 2048 |
| native context | 262144 |

## Benchmark 1: prompt and decode rates (llama-bench)

`-p 512 -n 128 -r 3`, default batch sizes, default flash attention.

| setup | device | pp512 t/s | tg128 t/s |
|---|---|---:|---:|
| CPU only, `-ngl 0 -t 8` | CPU | 149.14 +/- 16.51 | 8.14 +/- 0.02 |
| CPU only, `-ngl 0 -t 16` | CPU | 124.75 +/- 11.86 | 4.20 +/- 0.18 |
| full offload, `-ngl 99` | Vulkan0 (iGPU) | 215.30 +/- 1.61 | 11.68 +/- 0.02 |
| partial, `-ngl 16` | Vulkan1 (dGPU) | 196.61 +/- 12.82 | 11.50 +/- 0.03 |
| experts on CPU, `-ngl 99 -ncmoe 41` | Vulkan1 (dGPU) | 160.80 +/- 27.18 | 15.44 +/- 0.22 |

Notes:

- Best decode rate with the plain options is 15.44 t/s: attention on the 8 GiB
  dGPU, expert weights in host RAM. The iGPU can hold the whole model but its
  memory bandwidth is too low for decode.
- 16 threads are slower than 8 on this CPU (SMT and expert-kernel contention).
- The `backend` column of llama-bench says `Vulkan` even for `-ngl 0` runs
  because the binary is built with the Vulkan backend.

Command template:

```sh
build/bin/llama-bench -m model.gguf -p 512 -n 128 -r 3 -o md -ngl 99 -ncmoe 41 -dev Vulkan1 -t 8
```

## Benchmark 2: MoE cache and host expert placement (llama-cli)

Host experts pinned in RAM with `-lm none`, single turn, 636-token prompt,
128 generated tokens, greedy sampling (`--temp 0 --top-k 1 --seed 1234`),
`-t 8 -ngl 99 -dev Vulkan1 -c 2048`. Two runs per setting.

| setting | prompt eval t/s (run 1 / run 2) | generation t/s (run 1 / run 2) |
|---|---:|---:|
| `-cmoe`, cache off | 136.0 / 135.6 | 14.9 / 14.8 |
| `-cmoe`, `--moe-cache-mib 2048` | 144.5 / 139.5 | 12.2 / 12.2 |
| `-cmoe`, `--moe-cache-mib 4096` | 139.6 / 140.3 | 15.5 / 15.5 |
| `-cmoe`, 4096, `--moe-cache-cpu-share 0.5` | 139.3 / 138.3 | 14.3 / 14.2 |
| `-cmoe`, 4096, `--moe-cache-cpu-share 0.95` | 132.1 / 137.3 | 14.6 / 15.2 |
| `-cmoe`, `--moe-cache-mib 6144` | does not fit | does not fit |
| `-cmoe`, cache 4096, default mmap load | 68.4 | 12.3 |

Notes:

- Best measured decode rate without speculative decoding is 15.5 t/s with a
  4096 MiB MoE cache, about 4% above cache-off. MTP speculative decoding does
  much better, see benchmark 3.
- A 2048 MiB cache is worse than no cache (12.2 t/s): it does not cover enough
  expert layers, so most decode steps still pay the upload but also lose
  device memory to the cache. Cache sizing is worth attention.
- `--moe-cache-cpu-share` does not help here. Host experts are pinned with
  `-lm none`, so the device already uploads at link speed.
- 6144 MiB does not fit: the cache is split across devices and the 8 GiB dGPU
  fails a device allocation. 4096 MiB is the largest working cache on this
  machine for this model.
- The default mmap load is slower for host experts: with a 4096 MiB cache it
  drops to 68 t/s prompt eval and 12.3 t/s generation. mmap'd expert pages are
  not pinned, so cache uploads and page faults cost more. Small-VRAM users
  should pin the weights with `-lm none` (or `-lm mlock`).

Command template:

```sh
build/bin/llama-cli -m model.gguf -p "<636-token prompt>" -n 128 -st -t 8 \
    -ngl 99 -dev Vulkan1 -c 2048 --temp 0 --top-k 1 --seed 1234 -lv 3 \
    -cmoe -lm none --moe-cache-mib 4096
```

The generation rate is the `[ Prompt: ... t/s | Generation: ... t/s ]` line
printed at the end of the run.

## Benchmark 3: MTP speculative decoding

The model ships one MTP / NextN block (`blk.40.nextn.*`). `--spec-type draft-mtp`
loads it, no draft model file is needed. Same protocol as benchmark 2: pinned
experts with `-lm none`, 636-token prompt, greedy sampling, 128 tokens.

| setting | prompt eval t/s | generation t/s | draft acceptance |
|---|---:|---:|---:|
| MTP, n_max 3, cache off | 126.2 / 127.1 | 19.0 / 19.1 | 72.5%, mean len 3.17 |
| MTP, n_max 3, cache 4096 | 122.4 / 124.7 | 17.2 / 17.5 | 74.4%, mean len 3.23 |
| MTP, n_max 3, cache 2048 | 124.8 | 12.8 | 74.4%, mean len 3.23 |
| MTP, n_max 2, cache 4096 | 125.7 | 15.0 | 80.4%, mean len 2.59 |
| MTP, n_max 4, cache 4096 | 122.8 | 13.6 | 62.5%, mean len 3.50 |

Findings:

- Best measured decode rate is 19.1 t/s (MTP, n_max 3, cache off), about 28%
  above the best non-MTP setting and 31% above the non-MTP cache-off baseline.
  This is the current bar for optimization work.
- The MoE cache and MTP do not compose well on this machine: cache 4096 drops
  MTP from 19.1 to 17.2 t/s, and cache 2048 drops it to 12.8 t/s. MTP verifies
  a batch of draft tokens, so the cache wins less and its uploads cost more.
- More draft tokens is not better: n_max 4 raises the mean accepted length but
  lowers acceptance to 62.5% and generation to 13.6 t/s.
- With MTP active the `unused tensor blk.40.*` warnings disappear: the MTP head
  is loaded only when `--spec-type draft-mtp` is passed (earlier runs did not
  pass it).

Command template:

```sh
build/bin/llama-cli -m model.gguf -p "<636-token prompt>" -n 128 -st -t 8 \
    -ngl 99 -dev Vulkan1 -c 2048 --temp 0 --top-k 1 --seed 1234 -lv 3 \
    -cmoe -lm none --spec-type draft-mtp
```

The acceptance summary is the `draft acceptance = ... (N accepted / M
generated), mean len = ...` log line.

## Reproduce

`scripts/bench/bench_moe.py` runs the four measurements above, writes a JSON
and a markdown report, and compares the numbers with
`scripts/bench/baseline.json`:

```sh
python scripts/bench/bench_moe.py                      # full run, about 20 min
python scripts/bench/bench_moe.py --quick --only bench,ppl  # fast check
python scripts/bench/bench_moe.py --update-baseline    # accept new numbers
```

Results land in `build/bench-results/<timestamp>/` (`results.json`,
`results.md`, one log per run). The model path defaults to the file in the
model table and can be overridden with `--model` or `BENCH_MODEL`; the script
records the sha256 of both the model and the perplexity corpus, so a different
file is visible in the report.

## Quality: perplexity

A faster token stream is worthless if the model got dumber, so the benchmark
always measures perplexity on a frozen enwik8 slice with the same placement as
the decode runs (`scripts/bench/ppl-corpus.txt`, see
`scripts/bench/README.md` for provenance).

| config | PPL (12 x 512 tokens) |
|---|---:|
| gpu split, no cache | 6.8903 |
| gpu split, cache 4096 | 6.8903 |
| CPU only | 6.8903 |

Findings:

- The MoE expert cache does not change PPL, so it only moves where the experts
  are computed. A speedup from the cache is quality neutral.
- CPU and Vulkan compute give the same PPL here, which makes the gate stable
  across placements. Real math changes do move it: `-fa on` vs `-fa off`
  changes PPL by 0.3% on this corpus.
- Gate: 0.5% tolerance against the value in `scripts/bench/baseline.json`
  (1.0% for the CPU-only run). `--strict` turns a gate failure into exit code 1.

## Expert placement is the dominant knob (follow-up, 2026-11-22)

The baseline above uses `-ncmoe 41`, i.e. every expert weight in host RAM. That is
not the fastest placement on this machine: each MoE layer moved to the GPU
(≈375 MiB of experts) is worth about 1.2-1.5 t/s of decode, until the 8 GB device
runs out of memory and the rate collapses.

MTP decode, `-c 4096 -ctk q8_0 -ctv q8_0`, `-n 64`, temp 0:

| `-ncmoe` | pp t/s | tg t/s |
|---:|---:|---:|
| 41 (baseline) | 121.3 | 20.3 |
| 36 | 143.5 | 23.3 |
| 33 | 157.8 | 25.5 |
| 30 | 174.5 | 27.1 |
| 28 (recommended) | 180.5 | 27.3 |
| 26 (spills) | 58.1 | 19.9 |

Without speculative decoding, llama-bench `-ncmoe 41 / 32 / 29` gives
pp 114.5 / 134.8 / 145.2 and tg 15.44 / 17.95 / 19.20. Perplexity is 6.8903 for
every placement, so this is a free speedup. Sweep it with
`python scripts/bench/bench_moe.py --only ncmoe`; do not pass `-cmoe` together
with `-ncmoe` (it pins every expert to the CPU and overrides the count).
Details and the rest of the measured work are in
[docs/optimization-plan.md](optimization-plan.md).

## Long-context prompt processing (R9, 2026-11-29)

The prefill attention used to be the dominant long-context PP cost: Vulkan flash
attention caps at ~310 GFLOPS for every prefill shape (16x below the matmul
kernels), which made PP scale as `passes * (fixed + 0.6 ms per 1k KV positions)`.
Prefill now runs the attention through the regular matmul kernels (`MUL_MAT` with
a graph-generated causal mask, q blocked over the KV length); decode keeps FA.

`llama-bench`, Q4_K_XL, q8_0 K/V, `-ngl 99 -ncmoe 33 -t 8 -b 2048 -ub 2048`:

| test | before | after |
|---|---:|---:|
| pp2048 | 646.9 | 649.6 |
| pp2048 @ d4096 | 256.8 | 757.1 |
| pp2048 @ d8192 | 159.6 | 674.5 |
| pp10000 | 259.2 | 701.2 |

`llama-cli`, 10k-token prompt, `-c 262144 -ctk q8_0 -ctv q8_0` (the KV cache is
automatically placed in host-visible memory at this size; see the plan doc):

| setting | PP t/s | TG t/s |
|---|---:|---:|
| ncmoe 33, no MTP | 706.7 | - |
| ncmoe 33, MTP3 | 556.7 | 28.3 |
| ncmoe 38, q4_0 K/V, MTP3 | 563.6 | 27.3 |
| ncmoe 36, `-c 16384`, MTP3, `LLAMA_MOE_CPU_ROUTER=1` | 562.8 | 30.7 |

Quality: the bench gate is bit-identical (6.7566 / 6.7566 / 6.7451 on this
file), and a prefill-shaped perplexity run (`-c 4096`) gives 4.8789 against
4.8778 for the flash-attention path (+0.02%).

## Caveats

- Laptop hardware: long runs can thermal-throttle. llama-bench numbers use
  3 repetitions plus warmup; the llama-cli numbers are two runs per setting.
- Only one model and one prompt shape were measured. Different context sizes,
  batch sizes and speculative decoding will change the split between prompt
  and decode phases.
- Numbers were taken with the model on `F:`. Once the file is in the OS page
  cache, load time is not representative of a cold start.
- Run-to-run variance on this laptop is significant (about 10% for decode,
  more for prompt processing when the GPU is warm). Compare numbers from the
  same benchmark session, which is what the script does.
