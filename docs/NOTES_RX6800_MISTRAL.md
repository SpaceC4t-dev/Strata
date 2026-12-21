# RX 6800 notes for Mistral 5 Nano Compact

## Setup on 2026-12-21

This branch starts at upstream `7c98495a3` (Strata 0.2.37). The server
used the downloaded HIP RX 6000 engine 0.1.88. The Qwen changes on
`main` stayed in a separate worktree. No engine kernels changed here.

Linux, Radeon RX 6800 16 GiB (gfx1030), Ryzen 7 3700X, 32 GB RAM,
NVMe model storage and 2 GiB swap on a mechanical drive. Swap stayed on.
The Compact pack is 35.53 GiB. The server used 128K context, eight AVX2
expert workers, a promotion threshold of three misses, a pinned expert
limit of eight per step and a 6 GiB host RAM reserve. Vision and drafting
were off. The first 128K launch used 15.60 GiB of VRAM, including
9.12 GiB for experts, and pinned 23.23 GiB of host RAM.

## Run from the Mistral worktree

The launcher is specific to this machine. Check the model path and Python
environment in [server-mistral.sh](../server-mistral.sh) before using it
elsewhere. It serves on **all interfaces at port 8080 without a key**.
Anyone who can reach the port can use the model and any enabled tools.
Use only on a trusted network. The restart option interrupts Compact 128K.

```sh
./server-mistral.sh --restart
python3 bench_mistral.py --label baseline --suite long --max-tokens 1
python3 bench_mistral.py --label alternating --suite short
```

The Linux benchmark expects one running NemoChonk process. It reports
engine read bytes, system-wide swap pages, server timings and wall time.
Keep other clients idle. Compare runs with zero cached tokens for cold
prefill. One-token replies isolate prompt work. The short suite requests
up to 256 tokens each on coding, autumn leaves and coding again.

## Measured prompt processing at 128K context

The configured limit was 131,072 tokens. These prompts did not fill it.
The two synthetic requests below used temperature zero, one output token
and no cached prompt tokens. Each row is a single observation.

| Input tokens | Prefill | Prompt time | Wall time | Engine reads |
| ---: | ---: | ---: | ---: | ---: |
| 4,105 | 497.5 tok/s | 8.25 s | 8.28 s | 18 MiB |
| 16,393 | 493.7 tok/s | 33.21 s | 33.25 s | 150 MiB |

A follow-up reused 16,393 tokens and processed nine in 169 ms.
Changing the final question reused 12,288 and processed 4,100 in 8.63 s.
Keep stable instructions and shared material at the start of the prompt.

## Earlier tests at 32K context

Three alternating 128-token requests took 9.84 s with eight CPU workers,
11.34 s on repeat and 10.01 s after another restart. GPU copying with
the alternative heat-based cache policy took 83.82 s. These short tests
do not establish sustained speed. On a fresh eight-worker run with
256-token replies, decode fell from 42.7 to 40.1 to 9.3 tok/s as
system swap traffic rose. The thread sweep stopped early to focus on
prefill. Eight workers remain the reference setting.

## Next experiment

The default HIP prefill chunk was 4,096. Compare requested chunk sizes
with the same CPU settings, model and context. This restarts the server
for each size and runs the reference size last.

```sh
./sweep_mistral.sh --prefill 2048 8192 16384 4096
```

The script prints the temporary results directory. Each log includes
the engine's actual chunk size when available. Check it because memory
limits can reduce the requested size. Repeat in a different order and
compare prompt time, cache reuse, disk reads and swap traffic. The larger
chunks have not been benchmarked here. If a trial fails, restore the
reference setup with `NCX_PP_CHUNK=4096 ./server-mistral.sh --restart`.
