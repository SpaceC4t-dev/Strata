# Notes: Qwen4 on an RX 6800

Notes for this fork (the repository is public). The goal: make Qwen4 faster on this one computer, prompt reading first.
Every comparison is against our own build of the fork, never against the official release.

The first part is the current state. The second part is the log, in date order, with every measurement. Numbers are
ours unless a row says they are an author's.

# Part 1: current state (2026-12-14)

## Hardware

- RX 6800 16 GB (gfx1030, 60 CU, PCIe 4.0 x16), Ryzen 7 3700X (no AVX-512), 31 GiB RAM, Linux 7.3.7.
- rocBLAS from the system: package 7.2.0, the library reports itself as `5.2.0.`.
- `/home` and swap are on a TOSHIBA TR200 disk over USB. The PLE file and the conversation cache are on an NVMe disk
  (Samsung 970 EVO) mounted at `/mnt/nvme`.
- Under load, prompt reading is power-limited: median clock 2181 MHz at 202 W (limit 203 W, which is the maximum the
  driver allows). Decoding runs at 2325 MHz, 166 W.
- Theoretical peaks at 2181 MHz: FP32 16.7 TFLOPS, FP16 33.5 TFLOPS, int8 (`v_dot4_i32_i8`) 67 TOPS, memory 512 GB/s,
  Infinity Cache 128 MiB. No matrix cores.

## Model and server

- Model (since 2026-12-12): Swift-Qwen4-35B-A3B GSQ-RCO-IQ3_S (UkisAI), context 128K,
  `--kv int8 --kv-resident 32768 --prefill 4096`, MTP `--spec 3`.
- Profile `launch-swift-iq3_s-128k`, config `~/.local/state/strata/launch/swift-iq3_s-128k.json`. Listens only on
  `127.0.0.1:8080`, no API key.
- Start / stop / status: `./server.sh [start|stop|status]` in the repository (a helper script for this machine; it runs
  `strata runtime … --profile launch-swift-iq3_s-128k` and uses `sg render` in sessions opened before the user joined the
  `render` group).
- Engine log: `~/.local/state/strata/launch/swift-iq3_s-128k.engine.log`.
- 9525 of 10240 experts fit in VRAM (about 93%, about 680 MiB free).
- The MTP layer and the expert profile are borrowed from the IQ3_XXS folder (`mtp-rt-blk40`,
  `expert-profile-40x256.bin`).
- The old IQ3_XXS profile (`launch-gsq-rco-iq3_xxs-128k`) no longer starts: its PLE file
  `~/gguf/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf` is gone and its config has no `api_key`.

## Binary

`build-q4lite-hc2/strata`, built from `main` at `b15faf9de` (the former `q4-hc-kernels` branch, merged into `main` and
deleted on 2026-12-14). Do not delete the folder while `exe` in the profile points to it.

## What is switched on

Every row was measured on its own, before the next one was added. Gains are on prompt reading unless the row says
otherwise.

| Change | Where in the config | Gain (measured) | Section |
|---|---|---|---|
| rocBLAS table for the Qwen4 shapes | `env STRATA_ROCBLAS_TUNING` | +14% | [rocBLAS table](#rocblas-table-2026-12-08) |
| #8738, int8 for experts with i-quant downs | in the binary | +15% | [#8738](#8738-applied-and-measured-2026-12-08) |
| #8397, QSA attention on HIP | `env STRATA_PATTN_SM60=1` | +17% | [#8397](#8397-ported-measured-and-enabled-2026-12-08) |
| GDN recurrence | `env STRATA_GDN_HEAD=1`, `STRATA_GDN_PP=1` | +2–3% | [GDN recurrence](#gdn-recurrence-the-engines-own-switches-2026-12-08) |
| #7519, dense GEMMs as int8 | 6 x `env STRATA_DENSE_I8*` | +12% | [#7519](#7519-dense-products-in-int8-2026-12-08) |
| fused router/plan kernels | `env STRATA_Q4_OPT=1` | decoding +5–10% | [Decoding](#decoding-2026-12-08) |
| short chats do not evict long ones | `args --conversation-cache-min-tokens 2000` | conversation cache | [Stabilization](#stabilization-2026-12-08) |
| HC split-K and row-order up tiles | `env STRATA_DENSE_I8_SPLITK=1`, `STRATA_DENSE_I8_UPMIX_ROWS=1` | +4.7% | [HC kernels](#kernels-hc-hyper-connections-2026-12-13) |
| one uniform test per wave in the expert loop | in the binary | +2.0% | [Experts](#kernels-experts-int8-tile-8-2026-12-13) |
| QSA attention rebuilt (q once a query, DPP, larger query batches) | in the binary | +5.5% | [QSA attention rebuilt](#kernels-qsa-attention-rebuilt-2026-12-13) |
| PLE file on NVMe | `args --ple-gguf /mnt/nvme/gguf/…` | +8–9% on varied text | [PLE on NVMe](#ple-on-nvme-2026-12-14) |
| conversation cache on NVMe | `args --conversation-spill-dir /mnt/nvme/conversation-spill` | back to an evicted conversation in 0.8 s instead of 11–13 s | [Conversation cache](#conversation-cache-on-nvme-2026-12-14) |
| `quant_rows_v3` | `env STRATA_DENSE_I8_QV2=3` | about +3% | [HC down](#hc-down-activation-quantization-quant_rows_v3-2026-12-14) |
| QSA select, thread kernel on gfx1030 | `env STRATA_SCORES_THREAD=1`, `STRATA_SCORES_THREAD_MIN=1` | +3–5% at 29–34K | [QSA select](#qsa-select-on-a-long-prompt-2026-12-14) |

All rows from 2026-12-13 on give the same output bits as before (checked with parity tests and the first-token
logprobs after 6 long prompts). #8738, #7519 and `Q4_OPT` change rounding; they passed the quality tests in their
sections.

## Results now

- Prompt of 29–34K tokens of varied text: about 2390–2420 tok/s (2100–2140 the same morning with PLE on USB). A fresh
  build of `main` from 2026-12-08 did about 1240 tok/s on `strata_bench` text.
- Decoding: 78–85 tok/s.
- Gain of 2026-12-14 on the binary in use: prompt about +13% on varied text, decoding unchanged, return to an
  evicted conversation about 14x faster (see [Gain of the day](#gain-of-the-day-2026-12-14)).
- Prompt profile at 34K (about 14 s of GPU time): experts gate/up about 4.3 s, GDN about 3.1 s, HC about 1.9 s,
  QSA attention about 1.5 s, QSA projections 0.8 s, QSA select 0.6 s, PLE 0.1–0.3 s (1–3 s on the first long prompt
  after a start, see below).

## Decision and rules

- Decision (user, 2026-12-14): kernel work stops while further gains are marginal. Come back only for a concrete
  problem from daily use.
- Undervolting is a last resort only.
- A change whose gain is within noise is not switched on, unless it stacks with others into a clear gain.

## PLE read time: only the first long prompt after a start is slow (resolved 2026-12-14)

The same prompts on two server starts (`~/strata-ple-2026-12-14/`, see the log section): the first long prompt after a
start waits 1.1 s and 3.3 s for PLE; every later prompt 0.08–0.28 s, the same in both runs to within 1 ms. The disk
reads the same amount at the same speed in all prompts. It costs 1–3 s once per server start; nothing to change.

## Next steps

In order of expected value:

1. Experts: hand-written loop in assembly (about +3–6%, weeks of work). GDN: about +2–3%.
2. Decoding: megakernels / fusions (ceiling about 1.5–2x), the largest piece of work.
3. Before moving the profile to `build-q4lite-sync`: a longer decoding test (the A/B hinted at -3%, not proven).

Ongoing: use the server and watch the log for errors, `paused the GPU`, `Q4_OPT` and `spilled` during agent work.

Not checked yet: the full `python tools/check` (only the host-* and docs steps ran on 2026-12-08), long coding tasks,
many hours of work with all changes on.

## Rolling back a change

Each change kept a copy of the profile config with a suffix, in `~/.local/state/strata/launch/`. Swift profile:
`.before-speccost`, `.before-rdna23`, `.before-hc-on`, `.before-hc2-on`, `.before-nvme`, `.before-spill-on`,
`.before-qv3-on`, `.before-sel-on`. IQ3_XXS profile: `.before-fresh-build` (the original), `.before-8738`,
`.before-8397`, `.before-gdn`, `.before-7519`, `.before-lan`, `.before-main-build`, `.before-mintokens`,
`.before-q4opt`, `.before-rebuild`.

To roll back: stop the server, restore the file, `strata runtime start --profile …`. A running server restarts after a
config edit with `strata runtime restart --profile … --plan --allow-source-migration`, then the same without `--plan`
and with `--if-source-sha256` from the plan. Running `strata launch` again may overwrite the changes (not checked).

## Build

The engine has the model shape compiled in (`build-hip` is `flash_next`). For Qwen4:

```sh
cmake -S engine -B build-q4lite-X -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_ENABLE_HIP=ON \
    -DCMAKE_HIP_ARCHITECTURES=gfx1030 -DSTRATA_GEOMETRY=q4_lite -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_BUILD_TESTS=ON
cmake --build build-q4lite-X --target strata -j 10
```

Kernel tests (server stopped): `native_i8_parity`, `STRATA_PATTN_SM60=1 qsa_pattn_parity`, `hip_gdn_rec_head`.

## How to measure

- Built-in benchmark:

  ```sh
  ~/.local/share/strata/terminal/0.1.77/python/bin/python3.12 terminal/tools/strata_bench.py \
      --url http://127.0.0.1:8080 --long --out DIR_OUTSIDE_THE_REPO
  ```

  Its text has few distinct tokens, so PLE barely shows. Use varied text (for example `docs/*.md`) when PLE matters.
- Quick test (about 1 min a variant instead of about 12 min): `~/strata-rdna23-2026-12-13/quick.py LABEL`: warm-up
  (short prompt and a 2K prompt), 3 fresh prompts of about 8K (`strata_bench` text), 4 questions x 256 tokens x 2
  rounds, `temperature 0`, no thinking; speeds from the engine's `timings`; output in `LABEL.json` with the answers.
  `ab.sh` in the same folder switches variants (`exe`, `env`), restarts the server and checks the engine's `env` in
  `/proc`.
- Prompt profile: `STRATA_PREFILL_TIMING=1`. Its spans measure time between events on the stream, not kernel time:
  compare a span with the kernel's time in a standalone bench before estimating the gain from removing a kernel.
- A good check that a prompt-side change keeps the output: the first-token logprobs (top 20) after 6 long prompts
  (`lp.py`). Comparing greedy answers is not enough: the same binary gives different answers between runs (decoding).
- The first request after start is slowed by GPU pauses: warm the server up first, and take the second of two runs.
- During a measurement check the log for `paused the GPU` and `spilled`.
- A/B scripts and raw results from 2026-12-08: `~/strata-measurements-2026-12-08/` (`pf.py` prompt 4K/16K/32K, `t.py` 6
  control questions, `ab*.sh` and `ab*.out` per patch, `qd.*` the #7519 quality test, reference answers
  `pa-off.answers.txt`). The scripts have the temporary folder (variable `S`) and old builds written in; fix them before
  reuse, and add an `Authorization` header when an API key is on.
- First benchmark (no rocBLAS table): `~/strata-bench-q4-0.1.77-fresh/`.

# Part 2: log

## Starting point (2026-12-08)

- Model: Qwen4-35B-A3B GSQ-RCO-IQ3_XXS, context 128K, same flags as above. All 10,240 experts fitted in VRAM (about
  870 MiB free). Base code `3f72fa282` (engine 0.1.77).
- Profile `launch-gsq-rco-iq3_xxs-128k`, port 8080. MTP: the draft layer built into the ISTA-DASLab GGUF (`blk.40`,
  files in `prepared/…/mtp-rt-blk40`): Q4_K experts, Q8_0 projections, BF16 hyper-connections; about 540 MiB of VRAM;
  `--spec 3 --spec-min-p 0.5`.
- Prompt at 32K: about 1240 tok/s on the fresh build, about 2200 tok/s after the changes of the day (from different
  runs, a rough figure). Decoding with MTP about 109 tok/s with `Q4_OPT` on.
- Binary at the end of the day: `build-q4lite-main/strata`, rebuilt from `main` (`bc15b47c3`), 6/6 control answers
  correct.
- SSH: the `user` account joined the `render` group on 2026-12-08. Sessions opened earlier (an old tmux server) must run
  the server through `sg render -c '…'`.

### Network access (2026-12-08, IQ3_XXS profile only)

The IQ3_XXS profile listened on `0.0.0.0:8080` with an API key (field `api_key` in the config, file mode 600), over plain
HTTP, for a trusted network only. The address is set by a second file:
`~/.config/strata/profiles/launch-gsq-rco-iq3_xxs-128k.json`, `overrides.host`; `host` in the engine config alone does
not work with `strata runtime start`. `strata launch --status` and `runtime` still show `127.0.0.1`; `ss -tln` shows the
real listener. Copies from before: `….json.before-lan` and `…/launch/profile-gsq.before-lan`. The Swift profile is local
only.

### Other cards (community reports in `docs/bench-results`, not checked by us)

Different model, engine and tool versions, so only a rough guide.

| Card | Model | Prompt 16K | Decoding |
|---|---|---|---|
| RTX 5090 | UD-Q4_K_XL | 8400 | 233 (MTP 293) |
| RTX 4090 | IQ3_XXS | 5400 | 258 |
| RTX 4070 | UD-Q4_K_XL | 4580 | 133 |
| RTX 3090 | UD-Q4_K_M | 4410 | 144 |
| RX 7900 XTX | UD-Q4_K_XL | 3400–3770 | 116 (MTP) |
| R9700 | GSQ-RCO IQ3_XXS | about 3200 | about 85 |
| RX 6900 XT | Q6_K | 2460 | 104 |
| **RX 6800 (this one)** | GSQ-RCO IQ3_XXS | about 2250 | about 90 chat, about 110 mixed |
| RTX 2080 Ti | Q4_K_M | 1740 | 90 |
| Radeon VII | IQ3_XXS | 515 | 50 |

## rocBLAS table (2026-12-08)

File: `terminal/tools/hip/gfx1030-rocblas-5.2.0.txt` (182 rows, 149 with a faster kernel).

`strata_bench.py --long`, medians of 3 runs, without and with the table one after the other:

| Measurement | Without | With the table |
|---|---|---|
| Prompt 4K | 1251 tok/s | 1429 tok/s |
| Prompt 16K | 1247 tok/s | 1435 tok/s |
| Prompt 32K | 1238 tok/s | 1413 tok/s |
| Agent, to the first token | 3.33 s | 2.82 s |
| Decoding chat / agent | 85 / 92 tok/s | 90 / 92 tok/s |

Answers to the 6 control questions identical. No wider quality test. With the table one of 15 agent turns waited 10.9 s
(the others 1.7–5.8 s), cause unknown.

**Recalibrate after a rocBLAS update.** The version `5.2.0.` does not change when the package is rebuilt.

The default size list in `tune_rocblas` is for Flash-Next and does not fit Qwen4. The `N,K,ldy` sizes for Qwen4:

```
1,2048,1        4,8192,4        32,2048,64      128,2048,128    256,2048,256    256,8192,256    512,2048,512
1024,2048,1024  2048,512,2048   2048,2048,2048  2048,4096,2048  4096,2048,4096  8192,256,8192   8192,2048,8192
```

`T` thresholds: 32 64 128 256 512 768 1024 1536 2048 3072 4096 8192 12288. Calibration (server stopped):

```sh
cmake --build build-q4lite --target tune_rocblas
./build-q4lite/tune_rocblas --case T,N,K,ldy ... --tuning-out table.txt   # one --case for each size x T pair
```

`STRATA_ROCBLAS_VERBOSE=1` with `STRATA_ROCBLAS_TUNING` set shows which sizes the engine calls.

## First prompt profile (2026-12-08)

`STRATA_PREFILL_TIMING=1`, table on, cache writes to disk off. Prompt 32K, 1390 tok/s:

| Block | Share | Largest parts |
|---|---|---|
| Experts (MoE) | about 33% | gemm gate/up 17%, gemm down 10%, dequant 4% |
| QSA attention | about 31% | qsa attn 22%, qsa proj 5%, qsa select 4% |
| GDN | about 21% | gdn 10%, recurrence 7%, out proj 3% |
| Hyper-connections | about 12% | |
| Rest | about 3–5% | PLE 0.5% |

## Slow short answers: explained (2026-12-08)

Writing to the USB disk slows decoding. Qwen4 reads PLE from the same disk at that time (this explanation of the
mechanism is a hypothesis; the effect of the writes is measured).

| Variant (200 tokens) | Median |
|---|---|
| Default, after long prompts (the cache spills to disk) | 33 tok/s |
| `--conversation-spill-mib 0` | 87 tok/s |
| `--ple-io mmap`, cache writes on | 70 tok/s |
| No disk cache, an artificial write to `/home` | 23 tok/s |
| No disk cache, the same write to tmpfs | 90 tok/s |

Cache writes were switched off (`--conversation-spill-mib 0`) until the cache moved to NVMe on 2026-12-14. Swap was not
the cause (it barely worked in the sample, and variant B with the same swap was fast).

## `--prefill` chunk size (2026-12-08)

Short test: one server start a variant, 2 repeats, cache writes off, rocBLAS table on (no rows for 16384, the engine
takes the nearest threshold 12288). In brackets: a run with a GPU pause.

| `--prefill` | Prompt 16K | Prompt 32K | Decoding (1 try) | Cache borrowed during the prompt |
|---|---|---|---|---|
| 4096 (kept) | 1456 (670) | 1426, 1357 | 83 | 1.79 GiB |
| 8192 | 1518 (1212) | 1471 (1302) | 84 | 2.85 GiB |
| 16384 | 1576, 1583 | 1567, 1563 | 81 | 4.97 GiB |

16384 gave about +9–10% over the best clean 4096 run; all experts stayed in VRAM and the needle test passed in every
variant. After #8738 the gain from 16384 fell to about 1%, so **the profile keeps 4096**.

## Review of upstream forks and PRs (2026-12-08)

State at the time of the review, before any patch was applied (our results are in the next sections). Read: the
descriptions and some diffs. Looked at: open `Niko1221/Strata` PRs filtered by title words, one report in
`docs/bench-results` and the list of recently active forks (their branches not browsed). Numbers here are the authors'.

Worth taking (prompt):

1. **#8738, int8 for experts whose "down" is an i-quant.** Our log said `every chunk runs 40 of 40 layers on the FP16
   path`, and `i8_d_type` in `engine/src/kernels/cuda/i8_expert.cuh` had no IQ types (18 = IQ3_XXS among them). Author:
   GSQ-RCO-IQ3_XXS, +29–38% fresh prefill, but on a TITAN Xp (CUDA); HIP only compiled. `git apply --check` clean (3
   files, +19/-6).
2. **#8397, `STRATA_PATTN_SM60=1` on HIP.** Target: `qsa attn` (22%). Author on an RX 6750 XT: +15–17% prefill, 24/24
   needle. Its G=8 fix was already in `main` (#7795); two small parts of `qsa_pattn.cu` were left: the
   `STRATA_PATTN_BUILT` condition for HIP and `sm6x_device()` checking wave32. The diff itself did not apply.
3. **#7519, dense GEMMs as W8A8 int8 (`STRATA_DENSE_I8=1`).** Author: +8% (4K) and +20% (32K) on 2x RX 6900 XT, but on
   Flash-Next. Larger (+1259 lines, 9 files), a draft, not bit-exact.

Not now:

- #8400: rocBLAS table for gfx1031. We have our own for gfx1030.
- #8346 (`STRATA_Q4_OPT` on HIP): mostly decoding, +5% on an RX 7900 XTX.
- #8319 (`STRATA_IDX_FP16`): saves VRAM at long context, does not speed up the prompt.
- #8322 (`STRATA_Q6K_RDNA2`): Q6_K only; our model was IQ3_XXS.
- #8559: RX 6800 XT, `spec_min_p` 0.50 vs 0.70, +5.8% decoding for 0.50 (which we have).
- RX 6900 XT report (`docs/bench-results/2026-12-06-community-rx-6900-xt-...-q6k-384k`, fork `unixyo/Strata`, recipe
  `unixyo/strata-rdna2-gfx1030-recipe`): 2457 tok/s prompt at 16K, but another model (Q6_K) and the author did not
  measure `main`, so the gain of the patches alone is unknown.

## #8738 applied and measured (2026-12-08)

Branch `q4-i8-iq-down` (3 files), build `build-q4lite-8738`. `native_i8_parity` on the RX 6800: `all ok`. Log:
`40 of 40 layers on the int8 kernels` (FP16 before).

Medians of 3, rocBLAS table on, cache writes off:

| Variant | 4K | 16K | 32K | Decoding (1 try) |
|---|---|---|---|---|
| without the patch, `--prefill 4096` | disturbed by pauses | 1456 | 1425 | 84 |
| with the patch, 4096 | 1689 | 1685 (+16%) | 1639 (+15%) | 84 |
| with the patch, 16384 | 1699 | 1708 | 1662 | 84 |

Needle in a long text and the 6 control questions: correct, answers identical to the unpatched variant.

Quality test with the repository's tools (`~/strata-quality-8738/`):

| | Without | With |
|---|---|---|
| `needle_bench.py` (32K x3, 128K depth 10%) | 4/4 | 4/4 |
| `strata bench run`, correctness checks | 10/12 | 10/12 (the same I2, R4: JSON format) |
| `strata bench run`, prompt 4K / 16K | 1308 / 1194 tok/s | 1712 / 1676 tok/s |

The unpatched 16K in this run was lower than in the controlled test (1456), so the gain to quote is about 15% from that
test. 128K depths 50% and 90% were not measured with the patch. **Enabled** (`exe` = `build-q4lite-8738/strata`), merged
into `main`.

## #8397 ported, measured and enabled (2026-12-08)

Two parts of `qsa_pattn.cu` taken from the PR, plus a HIP test in CMake and a fixed assumption in
`qsa_pattn_parity.cpp` (it treated a run outside sm_6x as an error). `qsa_pattn_parity` on the RX 6800: 468 cases,
0 differences.

Same binary, medians of 3, `STRATA_PREFILL_TIMING=1` in both, cache writes off:

| `STRATA_PATTN_SM60` | 4K | 16K | 32K | Decoding (1 try) |
|---|---|---|---|---|
| 0 | 1670 | 1686 | 1628 | 84 |
| 1 | 1691 | 1970 (+17%) | 1906 (+17%) | 84 |

Needle and the 6 control questions: identical. `qsa attn` at 32K: 4961 -> 1994 ms.

Profile at 32K after #8738 and #8397 (16.4 s GPU): GDN about 29%, experts about 25%, QSA about 25% (attn 12%),
hyper-connections about 16%, router and shared expert about 4%.

## GDN recurrence: the engine's own switches (2026-12-08)

`STRATA_GDN_PAIR` from PolyStrata is not needed: the engine has `STRATA_GDN_HEAD=1` and `STRATA_GDN_PP`.
`hip_gdn_rec_head` (after setting the test's sizes to the compiled ones) on q4_lite: 32/32 identical.

| Setting | 16K | 32K | GDN recurrence at 32K |
|---|---|---|---|
| none | 1977 | 1921 | 1740 ms |
| `HEAD=1` | 1992 | 1940 | 1295 ms |
| `HEAD=1 PP=1` (enabled) | 2016 | 1971 | 972 ms |
| `HEAD=1 PP=2` | 2013 | 1971 | 996 ms |

## #7519: dense products in int8 (2026-12-08)

Branch `q4-dense-i8`, conflicts resolved by hand. Switches: `STRATA_DENSE_I8=1` plus `_ROT`, `_QV2`, `_ROT64`, `_F32O`,
`_UPMIX`. Same binary, medians of 3: 4K 1961 -> 2206, 16K 2029 -> 2268, 32K 1976 -> 2209 tok/s (+12%), decoding
unchanged. 6 control answers identical.

Quality test (`~/strata-quality-7519/`, int8 off / on): `needle_bench.py` 32K and 128K at 10/50/90: 6/6 / 6/6;
`strata bench run`: checks 10/12 / 11/12 (I2 in both: JSON format), tools 4/4 in both; prompt 4K 2001 / 2244, 16K
1941 / 2157 tok/s; decoding unchanged. A small test; long coding tasks not checked. **Enabled.**

## GPU pauses (2026-12-08)

Log: `the graphics driver paused the GPU for N ms ... while Linux moved memory the GPU uses`. First request after start
(4K): 24.2 s, 150 tok/s instead of about 1300. A 16K prompt with profiling, twice: about 2.4 s (about 1170 instead of
about 1430 tok/s). 32K and a second 4K: 0.2–0.3 s.

**Mechanism.** The driver (KFD) stops the process's GPU queues when Linux moves host memory pages the card maps. The
time is in `/sys/class/kfd/kfd/proc/<pid>/stats_*/evicted_ms`. Kernel logs say nothing (no resets, OOM or errors).

**Conditions.** 31 GiB RAM, 2 GiB swap on the USB disk 100% full, THP `always`, `compaction_proactiveness=20`. The
engine has about 16 GiB RSS, of which about 11.3 GiB is a copy of the experts registered with the driver, although all
10,240 experts were in VRAM.

**Who triggers it** (kprobe on `kfd_process_evict_queues`, 235 events; a count, not a time):

| Source | Share |
|---|---|
| memory compaction (`kcompactd0`, `khugepaged`) | about 63% |
| `munmap` by the engine itself (SVM path) | about 31% |
| reclaim / swap (`kswapd0`) | about 3% |
| process exit and other | about 3% |

**`STRATA_ARENA_PIN_GIB=none`** (the expert copy is not registered), total pause time a run: run 1 723 -> 269 ms, run 2
1555 -> 5432 ms. The spread is larger than the difference: **no effect shown, not enabled.** Prompt at 32K unchanged
(1966–1988 tok/s).

Unknown: the long 7–40 s pauses (first request after start) were not reproduced; the time of each source was not
measured; which `munmap` calls cause the stops was not found. To try (system changes, with the user's consent, low
priority): `vm.compaction_proactiveness=0`, THP `madvise`.

Files: `~/strata-pauses-2026-12-08/` (`trace.sh` run with sudo: `sh trace.sh out.txt stop-file`; `abpin.sh`,
`abpin.out`, `evmon.py`, `evmon.out`, `trace.out.gz`, `ptrace.py` reads `./trace.out`).

## PolyStrata and RedStrata (2026-12-08)

READMEs and selected documents read, not the code. Nothing ported or measured here.

- **PolyStrata** (`simplexai-labs/PolyStrata`): a fork on the Strata engine with many models. For Qwen4 on AMD HIP the
  authors say they did not measure it on their hardware. One idea: **`STRATA_GDN_PAIR`** (GDN state scan two columns a
  wave, bit-exact; on an RX 5700 XT 30 layers 769 -> about 395 ms). Not needed: see the GDN recurrence section.
- **RedStrata** (`0FL01/RedStrata`, a PolyStrata fork for RDNA2/RDNA3, RX 6700 XT),
  `docs/goals/H-qwen4-prefill-roofline-1k`: experts and dense products in int8 (MMQ) with `--prefill 4096`: about
  280 -> 900 tok/s (UD-IQ3_S, not bit-exact). Confirms the int8 direction. Their batched MTP layer append after the
  prompt (+15%) would do little here: 138 ms of 22.8 s in our profile.
- Upstream issue #8206 (RDNA2 prefill, Radeon 660M): on `.strata` packs the int8 path is empty on gfx1030. Another
  format than our GGUF.

## Decoding (2026-12-08)

- #8346 as in the PR no longer fit: `main` has these paths under `STRATA_Q4_OPT`, but on AMD only `STRATA_RDNA23` turns
  them on (the engine accepted only the RX 7900 XT and RX 6700 XT; part needs AVX-512, which the 3700X lacks).
- Branch `q4-decode-opt`: the fused router+plan kernels compiled for HIP wave32 (the `__match_any_sync` emulation from
  #8346), the PDL/MTP-pick parts stay CUDA-only, a new opt-in `STRATA_Q4_OPT=1` in `q4_opt.hpp`.
- Same binary, 2 alternating runs a variant (`~/strata-decode-q4opt/`), `Q4_OPT` 0 -> 1: short answer 91 -> 97 tok/s,
  after a 4K prompt 86 -> 95, after 16K 86 -> 90, 1200 tokens 116–120 -> 128–130. Prompt unchanged, checks 11/12 in
  both. Answers differ in wording (other rounding); the enabled variant is repeatable.
- **Enabled.** Test on the running server (`~/strata-decode-q4opt/live.out`): needle 6/6 (32K and 128K), checks 11/12,
  tools 4/4, `stab.py` 0 problems, `evict.py` ok, no errors in the log.
- The #8346 author on an RX 7900 XTX: about +5% without MTP, 1.6–4% with MTP.

## MTP (2026-12-08)

`~/strata-mtp-2026-12-08/mtp.py`: 8 different requests, total tokens / total decoding time, 2 runs.

| `--spec` (threshold 0.5) | tok/s | drafts accepted |
|---|---|---|
| no MTP (`--spec 2`) | 76 | about 56% |
| 2 | 101–103 | 3061/3500 |
| **3 (default, kept)** | **108–110** | 3650/4490 |
| 4 | 105–106 | 3738/4955 |
| 6 | 101–104 | 3700/5200 |

The `--spec-min-p` threshold **could not be measured**: for a Qwen4 GGUF the server always writes 0.5 (`gguf_spec_args`
in `strata_control/qwen4_family.py`), and passing `--mtp` directly in `args` removes MTP. It would need a code change;
dropped as unpromising.

## Stabilization (2026-12-08)

On the enabled configuration, binary from `main` (`~/strata-stability-2026-12-08/`):

- Kernel tests: `native_i8_parity` all ok, `qsa_pattn_parity` 468/0, `hip_gdn_rec_head` 0 errors. 6 control answers
  identical.
- `stab.py` (a conversation up to about 127K, a check code from any earlier turn, tools, short chats alongside): all
  codes and tool calls correct, no engine restart, RAM +about 350 MiB, two GPU pauses of about 0.46 s. A run to 114K with
  a coding task: 0 problems (the code was only syntax-checked, not run).
- Above 128K the server refuses (correct; it does not truncate).
- **Found and fixed:** without disk writes 5 short chats evicted a long one from the cache (limit 4 conversations), so
  it was read again (114K: about 52 s). Added `--conversation-cache-min-tokens 2000`; test `evict.py`: after 6 short
  chats 40543 of 40573 tokens came from the cache. Four other **long** conversations still evict a fifth.
- Not checked: many hours of work, a real agent on a large repository, images.

## `STRATA_PF_FUSED` and a first ceiling estimate (2026-12-08)

**`STRATA_PF_FUSED=1`: no gain, not enabled.** Same binary, alternating variants, 2 runs of 3 repeats,
`STRATA_PREFILL_TIMING=1` in both (`~/strata-pffused-2026-12-08/`):

| Prompt | without | with |
|---|---|---|
| 4K | about 2090–2290 | about 2070–2270 |
| 16K | about 2160–2270 | about 2230–2280 |
| 32K | about 2190–2200 | about 2190–2200 (one reading 1866) |

The log has no message about fused kernels, so the switch probably changes nothing here (not checked in the code).

`STRATA_SELECT_SIMT=2` is already on by default on this card (log: `FP32 tiled scorer`). `STRATA_HC_PERSIST=1` is about
verification during decoding, not the prompt.

Prompt profile after all changes (32K, 14.4 s GPU, total 14.41 s, so the card is the limit): experts about 32% (gemm
gate/up 25%), QSA attention about 26% (attn 14%, select 6%, proj 5%), GDN about 20%, hyper-connections about 20%.

The first ceiling estimate (2400–2500 tok/s) was replaced by the analysis of 2026-12-13 below.

## Swift IQ3_S (2026-12-12 and 2026-12-13)

From 2026-12-12 the server runs Swift IQ3_S with the same `env` switches as the IQ3_XXS profile, binary
`build-q4lite-main/strata`. Log: `40 of 40 layers on the int8 kernels`, rocBLAS table loaded. 9525 of 10240 experts in
VRAM (IQ3_XXS fitted all).

`strata_bench.py --long`, medians of 3, after warm-up, 0 GPU pauses during the measurement
(`~/strata-bench-swift-2026-12-13/`):

| Measurement | Swift IQ3_S | IQ3_XXS from 2026-12-08 (other scripts) |
|---|---|---|
| Prompt 4K | 2247 tok/s (first run 1722) | about 2090–2290 |
| Prompt 16K | 2267 tok/s | about 2160–2270 |
| Prompt 32K | 2196 tok/s | about 2190–2200 |
| Decoding, chat | 86 tok/s (78–111) | about 97 (short answer, `Q4_OPT`) |
| Agent: cache / to the first token / decoding | 71% / 1.64 s / 89 tok/s | |

Prompt at the same level. Decoding looks about 10% lower (missing experts in VRAM, borrowed MTP?), but these are other
scripts on another day, so uncertain. No same-day comparison of both models is possible (the IQ3_XXS profile no longer
starts).

### Review of PRs and forks for RDNA2 (2026-12-13)

Upstream PRs since 2026-12-07 and commits of AMD forks since 2026-12-08 (pancake-strata, RedStrata, GCNStrata,
Strata-Red, unixyo, PolyStrata, Lokza, schmittcn). Numbers are the authors'.

| PR | What | For us |
|---|---|---|
| #9544 | `STRATA_RDNA23` accepts the RX 6800 XT (gfx1030). Author (6800 XT, Windows, IQ3_XXS, no AVX-512): `RDNA23=1` prompt +10%; with `RDNA23_EXACT=1` decoding +9%, prompt -4% | best lead; the PR rejects the RX 6800 (60 CU) on purpose, needs adding |
| `STRATA_SPEC_COST=1` | written in `qwen4_family.py` for the IQ3_S and IQ2_S rows (MTP with cost) | missing in the Swift config (made by hand) |
| #9580 | EXPDEC: IQ3_S/IQ3_XXS down rows for q4_lite, decoding | works only with `RDNA23`; author did not measure |
| #9516 | `STRATA_GR_DOWN_PF=2`, decoding +3–6% on a 7900 XT | weak, at the noise level |
| #9510 | IQ2/IQ3 wave32 kernels | only compiled, not run |
| #9204 | GDN commit without dead work | bit-exact, gain in noise |
| #9674 | +27% prompt on an RX 6900 XT | Qwen3.6 engine (`q36`), not q4_lite |
| #9561 | rocBLAS table 5.8.0 | we have 5.2.0 |
| #9492, #9531, #9518, #9506, #9509 | RDNA3 (gfx11, WMMA) | not for RDNA2 |

Forks: nothing new for gfx1030 since 2026-12-08. Our `main` was 181 commits behind `upstream/main` (0.2.30, engine
0.1.79); nothing specific to RDNA2 there (a `--kv-grow` race fix on HIP, which we do not use).

### `STRATA_SPEC_COST=1` (2026-12-13): no gain, not enabled

`strata_bench.py --long`, medians of 3 (`~/strata-bench-speccost-2026-12-13/B-speccost`). "Without" is the morning
measurement above (the control run `A-bez` was stopped to save time).

| | without (morning) | `SPEC_COST=1` |
|---|---|---|
| Prompt 4K / 16K / 32K | 2247 / 2267 / 2196 | 2151 (one run 1106) / 2265 / 2195 |
| Decoding, chat | 86.1 (78–111) | 82.9 (75–110) |
| Agent: decoding / to the first token | 89.1 / 1.64 s | 88.5 / 1.67 s |

Within noise. The variable reaches the engine (checked in `/proc/<pid>/environ` for other variables); the engine does not
log it. Revisit only if something else (for example `RDNA23`) changes MTP behaviour. From here on the rule applies: a
change with a gain within noise is not switched on unless it stacks with others into a clear gain.

### `STRATA_RDNA23` on the RX 6800 (2026-12-13): rejected

Branch `q4-rdna23-rx6800`: the #9544 diff applied cleanly, plus a block for the RX 6800 in
`engine/include/strata/core/rdna23_opt.hpp` (gfx1030, 30 or 60 CU, 14–18 GiB, the name `RX 6800` without ` XT` or a
generic name with PCI 0x73BF) and 4 cases in `rdna23_match_test.cpp`. The card reports itself as `AMD Radeon RX 6800`,
gfx1030, 60 CU (`rocminfo`) and lands on the RX 6700 XT path, tuned for 40 CU. Build `build-q4lite-rdna23`; build and
`rdna23_match_test` ok; the engine accepts the card (`armed CPU share on AMD Radeon RX 6700 XT (gfx1031)`, the name from
the code), no `refused`.

Quick test (`~/strata-rdna23-2026-12-13/ab.sh`, `ab.out`, `*.json`), same binary, in table order:

| Variant | Decoding (median of 8) | Prompt about 8K | Experts in VRAM |
|---|---|---|---|
| without (1st) | 82.8 | 969 (cold) | 9526 |
| `RDNA23=1` | **87.9** | 1416 | 9741 |
| `RDNA23=1 EXACT=1` | 83.0 | 1216 | 9524 |
| without (2nd) | 81.2 | 1471 | 9526 |

- Decoding with `RDNA23=1` faster in each of the 8 questions (+4 to +10%, about +6–8%); between the two "without" runs
  about 2%. `EXACT` gives nothing (the PR author saw +9% on a 6800 XT).
- **The prompt numbers of this test are not reliable:** the `docs/` texts have many distinct tokens and the time
  depends on reading PLE from disk, not on the variant.
- Answers at `temperature 0` differ even between two unchanged starts (1/8 identical), so answers cannot show whether the
  path changes anything.

Repeat (`ab2.sh`, `ab2.out`, `v2-*.json`): `quick.py` with `strata_bench` text (36 distinct words, PLE irrelevant) and a
2K warm-up, alternating:

| Variant | Prompt 8K (median of 3) | Decoding (median of 8) |
|---|---|---|
| without (1st) | 2282 | 81.7 |
| `RDNA23=1` (1st) | 2101 | 80.3 |
| without (2nd) | 2277 | 80.2 |
| `RDNA23=1` (2nd) | 2115 | 83.6 |

Prompt **-7%** in both pairs. Decoding about +1% on average, within noise (the first test's +6–8% did not repeat).
**Rejected, not enabled.** #9580 falls with it (works only with `RDNA23`). The code changes are in `git stash` ("proba
RDNA23 na RX 6800 …"; the branch had no commit and was deleted on 2026-12-14); build `build-q4lite-rdna23` stays as a
record.

## Performance ceiling: research session (2026-12-13)

Files: `~/strata-ceiling-2026-12-13/` (`prof.sh`, `prof.py`, `prof.out`, `engine-prof.log`). Run: Swift IQ3_S, binary
`build-q4lite-main`, `STRATA_PREFILL_TIMING=1` and `STRATA_VERIFY_PROFILE=1`, one fresh prompt of 29,751 tokens from
`docs/*.md`, then 4 questions x 256 tokens; clock and power from `hwmon` every 0.2 s. The engine did not print a decoding
profile (the report probably comes at stop, and the log was taken earlier): the decoding part is **arithmetic**, not a
measurement of sections.

### PLE from the USB disk was 42% of the prompt (measured)

Prompt 29,751 tokens: **1221 tok/s, 24.4 s, of which PLE 10.1 s (41.8%)**. Without PLE the GPU works 14.1 s (about
2110 tok/s, in line with `strata_bench`).

- The PLE table (`per_layer_token_embd`) is the file `Swift-…-00002-of-00002.gguf`: 38.15 GiB, BF16, 20.5 billion
  values, about 160 KiB for each vocabulary token (all 40 layers).
- At start the engine warned: `--ple-io direct measures slow here (14936 rows/s, about 61 MB/s of random 4 KiB reads)`.
  `direct` mode bypasses the page cache.
- `strata_bench` text has few distinct tokens, so PLE barely shows (0.5% in the 2026-12-08 profile). In real work
  (code, varied text) PLE was the largest single cost of the prompt.
- Options at the time: `--ple-io mmap`, PLE quantized to Q8_0 or smaller (#9410 compares PLE Q8_0 with Q4_K_XL; Q4 could
  fit in RAM as `--ple-io ram`; quality to check), or the file on NVMe (done on 2026-12-14, below).

### The card under load (measured)

Prompt: median clock **2181 MHz** at **202 W** (limit 203 W), so power-limited. Decoding: 2325 MHz, 166 W, limited by
neither power nor clock.

### Prompt arithmetic: how well each block uses the card

Multiplies from the model shape (`engine/include/strata/core/geometries/q4_lite.hpp`) and tensor sizes in the GGUF.
Multiply-adds (MAC) per token: experts (8 of 256) 1007 M, GDN projections 1010 M, QSA projections 286 M, HC 339 M,
shared expert 126 M, router 21 M, PLE keys 21 M; total about 2.8 G MAC = **5.6 GFLOP per token**, plus attention and
GDN recurrence about 0.5 GFLOP at 32K. At the time (without PLE) about 13 TOPS, about 20% of int8 peak.

| Block (29,751 tokens) | Time | Use | What would help | Possible saving (estimate) |
|---|---|---|---|---|
| Experts gate/up (+down, dequant, combine) | 4.4 s | about 15 TOPS, 22% int8 | a better int8 kernel for IQ (decoders, wave32 tiles) | about 2 s |
| QSA attention | 1.8 s | about 5.5 TOPS | a real tiled prompt kernel for sparse attention | about 0.9 s (later shown wrong) |
| HC down+silu, up, write, inject | 2.6 s | about 10 TOPS, 15% int8 (awkward shapes 8192->256->8192) | fusing all of HC into one kernel | about 1–1.3 s |
| QSA select | 0.9 s | top-k choice, not multiplies | a faster top-k | about 0.4 s |
| GDN recurrence | 0.9 s | about 26% FP32 | chunked form on matrix products | about 0.5 s (later shown wrong) |
| GDN projections (in/out) | 1.7 s | 45–57% int8 | already good | little |
| QSA proj, router+shared | 1.3 s | 21–36% | small things | about 0.3 s |
| Rest | 0.5 s | | | |

- Rewriting everything would save about 5.5 s of 14.1 s, about **3400 tok/s**: an upper bound for weeks of work, not a
  promise. With moderate work: about 2600–2900 tok/s (+25–35%), mostly experts and HC.
- For comparison: an RX 7900 XTX with WMMA does 3400–3770, an R9700 about 3200, so 3400 is a ceiling rather than a goal.
  The absolute bound (100% int8) is about 11,000 tok/s, out of reach.

### Decoding arithmetic (no section measurement)

- An MTP verify step (window of about 4 tokens) reads about 3 GB: experts about 1.1 GB (about 22 distinct a layer),
  dense weights about 1.5 GB, output head 0.4 GB. At 512 GB/s that is **about 6–7 ms**.
- Measured: 256 tokens, 108 drafts accepted, so 148 steps in 3.5 s, **about 24 ms a step**. Memory used at about
  25–30%.
- The 7% of experts outside VRAM are read by the CPU from RAM: about 75 MB a step, about 3 ms on DDR4 (in parallel with
  the GPU).
- The rest is latency: about 40 layers x dozens of small kernels, synchronizations. Fusions and megakernels would help
  (upstream has a CUDA version: PR 3.4 "Mirage-style megakernels"). Realistic ceiling about 1.5–2x (about 130–170
  tok/s) with very large work. Other cards are also far from their memory bound (RTX 3090 144 tok/s at 936 GB/s), so
  this is an engine limit, not an RX 6800 limit.

### Conclusions of the session

1. PLE first (no kernels): `--ple-io mmap`, PLE Q8_0/Q4, or NVMe. Up to about 1.7x on varied text.
2. Kernels: the largest gains from experts (int8 IQ) and HC fusion. Realistically +25–35% prompt, weeks of work.
3. Decoding: fusions/megakernels, up to about 1.5–2x, the hardest.
4. Undervolting: the prompt is power-limited (202 W), a few percent.

## Kernels: HC (hyper-connections) (2026-12-13)

File `engine/src/prefill/dense_i8.cu` (+2 lines in `dense_i8.h`). Bench: `~/strata-hc-2026-12-13/hc_bench.hip`
(includes `dense_i8.cu`, Qwen4 q4_lite shapes, profile flags, writes `down_*.bin` / `up_*.bin` for a bit-exact
comparison). Server stopped during kernel measurements.

**What HC computes in the prompt** (each half-layer, 80 a token): norm of R (T x 8192 FP32) -> `xn16`; **down**
8192 -> 256 (int8, `i8_gemm_f16o` MODE 1) + SiLU; **up** 256 -> 8192 (int8, MODE 2, epilogue `gr_mix_r` reads R and
writes `mixed`); **inject** 8192 -> 4 (rocBLAS FP16, N=4); write of R after the layer.

Before the change (T=4096, one chunk): down 1.19 ms (activation quantization 0.33 ms, GEMM 0.80 ms, 21 TOPS, 32% int8);
up + mix 1.72 ms (GEMM alone 0.54 ms, mixing epilogue about 1.1 ms; memory minimum 0.39 ms).

Causes:

- **down:** slices of 2048 rows x 128x128 tiles = **32 workgroups on 60 CU**, each through the whole K=8192.
- **up:** at T=4096 R is 134 MB, **more than the Infinity Cache (128 MB)**; the tile order (`GROUP_M=8`) makes the card
  read R in scattered 64–128 B pieces from rows 32 KB apart: about 120 GB/s. At T=2635 (R 86 MB, fits) the same kernel
  was about 3x faster a token.

Changes (opt-in, both bit-exact):

- `STRATA_DENSE_I8_SPLITK=1`: a product with a grid under 120 tiles is split along K (up to 8 parts, here 8 x 1024),
  int32 sums (exact in any order: 8192 x 127 x 127 < 2^31) into a buffer, then `i8_splitk_reduce` with the same rounding
  as MODE 0/1. Buffer `buf.acc` up to 16 MiB of VRAM.
- `STRATA_DENSE_I8_UPMIX_ROWS=1`: the up kernel (MODE 2) with `GM=1` (tiles row by row), a new template parameter.
- Tried and **rejected**: a mixing epilogue through LDS with `float4` reads (MODE 4): bit-exact, no gain (0.76 ms with
  the order, the order alone 0.65 ms). Removed.

| T | down before -> after | up + mix before -> after | Output |
|---|---|---|---|
| 4096 | 1.19 -> 0.86 ms | 1.73 -> 0.65 ms (2.7x) | bit-identical (`cmp`) |
| 2635 | 0.90 -> 0.60 ms | 0.50 -> 0.38 ms | identical |
| 1000 | 0.37 -> 0.27 ms | 0.21 -> 0.17 ms | identical |

**In the server.** Quick test `ab_hc.sh` (without / HC / without / HC): disturbed by GPU pauses (1–4 a variant, one
prompt at 910 tok/s); clean runs about 2280–2290 -> 2330–2390 tok/s. The profile decides
(`~/strata-hc-2026-12-13/pf_hc.sh`, `pf_hc.out`): `STRATA_PREFILL_TIMING=1`, binary `build-q4lite-hc`, a prompt of
15,664 tokens of `strata_bench` text, the second run of each variant:

| Phase | without | HC (`SPLITK=1`, `UPMIX_ROWS=1`) |
|---|---|---|
| `hc read: up` | 506 ms | **219 ms** |
| `hc read: down+silu` | 506 ms | 434 ms |
| `hc read: inject` | 116 ms | 120 ms |
| experts `gemm gate/up`, `qsa attn` | 1844 / 929 ms | 1871 / 929 ms |
| GPU total | 6780 ms | **6473 ms (-4.5%)** |
| Prompt | 2255 tok/s | **2360 tok/s (+4.7%)** |

Down gained less than in the bench (71 instead of about 100 ms): the rest is activation quantization, SiLU and
dequantizing the HC weights from Q8_0 at each half-layer. **Enabled** (commit `ac20bb146`).

### Inject (8192 -> 4): tried, rejected

Own kernel `small_n_f16` (`STRATA_DENSE_SMALLN=1`, one wave a token, FP32 sums, result rounded to FP16 like rocBLAS +
`widen_rows_f16`). Bench `~/strata-hc-2026-12-13/inj_bench.hip`: 3.8x (T=4096) to 10x (T=512) faster than rocBLAS +
widen, but **not bit-exact**: 0.66% of results differ, usually by 1 FP16 ULP. In the engine (`pf_inj.sh`, `pf_inj.out`,
binary `build-q4lite-hc2`, HC on in both): `hc read: inject` 120 -> 93 ms on 15,664 tokens, GPU 6450 vs 6487 ms (in
noise). About 0.4% and not bit-exact: **rejected**, the change in `gemm.cu` reverted. Most of the 93 ms is not the
product itself (the span also holds the BF16 -> FP16 weight conversion and other steps).

## Kernels: experts (int8, tile 8) (2026-12-13)

Experts are the largest prompt block (`gemm gate/up` 1.86 s of 6.45 s GPU on 15,664 tokens). Swift IQ3_S has gate/up /
down pairs: 25 layers IQ3_S / IQ3_S, 7 IQ3_XXS / IQ3_S, the rest single (IQ2_S, IQ2_XXS, IQ1_M, IQ2_XS; `ggsum` over the
`ffn_*_exps` tensors). Both main pairs were added to `hip_prefill_expert_paths_bench` (`--i8` adds the int8 column;
without it the bench prints "no path covers this pair").

Baseline (bench, shape 2048 x 512, 256 experts, top 8, uniform routing, `i8b_kernel` = tile 8, which the engine picks
from about 3072 tokens):

| Chunk | Time | Per 4096 tokens | TOPS |
|---|---|---|---|
| 1024 | 5.33 ms | 21.3 ms | 9.7 |
| 2048 (tile 4) | 8.11 ms | 16.2 ms | 12.7 |
| 3072 | 8.40 ms | 11.2 ms | 18.4 |
| 4096 | 11.36 ms | 11.4 ms | 18.2 |
| 8192 | 24.30 ms | 12.2 ms | 17.0 |

Card int8 peak about 67 TOPS; the ceiling of this design (8 dp4a + 4 scale instructions per 32 values) about 4.6 ms at
4096. Tiles 2–4 (`--i8-tm`) are slower (15–19 ms). 177 VGPRs, 55.8 KB LDS: 2 blocks a WGP. No counter profiler, so
**ablations** (each a bench rebuild, 4096 tokens, IQ3_S / IQ3_S):

| Variant | Time | Conclusion |
|---|---|---|
| full kernel | 11.35 ms | |
| no multiplies (reads, decode, barriers only) | 5.57 ms | does not add up with the rest (with no compute nothing hides latency) |
| no weight decoding | 10.38 ms | IQ3_S decoding is only about 1 ms |
| (after the fix below) no activation reads from LDS | 8.62 ms (of 10.44) | activation reads about 17% |
| (after the fix) no scale instructions | 9.73 ms (of 10.44) | scales about 7%: the loop is not compute-bound |

**Cause found in the assembly:** the test `if (ebase + j < nv)` on each of the 16 entries made each entry a separate
basic block, so the compiler could not read the next entry's activations from LDS while computing the current one (one
exposed `s_waitcnt lgkmcnt` an entry). **Fix `I8B_WAVE_GUARD`** (`engine/src/kernels/cuda/i8_expert.cuh`): one uniform
test a wave (a wave with no entries skips the loop); entries past the end of the tile compute on entry 0's row and are
dropped in the epilogue, which already drops them. Sums of the kept entries: the same terms in the same order. After the
fix the compiler loads about 20 reads ahead.

| | before | after |
|---|---|---|
| bench, 4096 | 11.36 ms | **10.41 ms (-8%)**, result hashes identical (`064e09f6e07979cc`, `f3e3278a56ebeb5d`) |
| bench, 8192 | 24.30 ms | 22.8 ms |
| `native_i8_parity` (all formats, group sizes, tiles) | | all ok |
| server, `pf_exp.sh` / `pf_exp.out`, 15,664 tokens, HC on in both | `gemm gate/up` 1863 ms, GPU 6523 ms, 2343 tok/s | **1699 ms, 6365 ms, 2390 tok/s (+2.0%)** |

Bench noise: ±0.5% (three runs of the same version: 10.40–10.46 ms).

Tried and **rejected** (all gave the same bits):

- one LDS buffer instead of two (30 KB, a second barrier a stage): 10.95 ms, worse;
- the same with `amdgpu_waves_per_eu(6)`: 11.7 ms; a register limit alone: 13.4 ms (spilling). Occupancy is not the
  limit;
- activations through scalar memory (`s_load_dwordx8` from constant space, a wave-uniform address) instead of LDS:
  11.6 ms, worse: scalar memory latency is exposed.

Not tried: folding the row scale into the weight in float (about -5% of the kernel, not bit-exact; skipped under the
marginal-gain rule).

**Enabled** (commit `91a316538`, binary `build-q4lite-hc2/strata`).

## Kernels: QSA attention, first look (2026-12-13, no code change)

The `qsa attn` phase (0.93 s on 15,664 tokens, 14% of GPU) is the `STRATA_PATTN_SM60` path (`qsa_pattn.cu`):
`ps_score_x_kernel` (block = query x KV head x chunk of 64 cells, FP32 after dequantizing int8 K) and
`ps_value_d4_kernel`. The tiled `qsa_prompt_attn_batch` on HIP runs only on RDNA3/4 (WMMA); its variant
`qsa_prompt_attn_rx6700_batch` is RDNA23 code, already rejected (-7%).

Bench `~/strata-qsa-2026-12-13/qsa_bench.hip` (includes `qsa_pattn.cu`, both kernels timed apart; `SEL=` reads real
selections dumped by `STRATA_QSA_DUMP` + `_LAYER=5` + `_LAST=4096` + `_STEPS=1`; `sel.bin`: layer 5, chunk from 13,912,
3477 queries, cap 2051, 33 chunks):

| Variant | score | value | Output |
|---|---|---|---|
| current | 9.06 ms (6.4 TF) | 7.30 ms (8.0 TF) | |
| score without the score math (K loads and softmax only) | 1.65 ms | | the score math is about 80% |
| query-by-query grid (`ORD`, neighbouring queries together in L2) | 9.22 ms | | no gain, same bits |
| int8 scores (`dp4a`, q rounded to int8 per thread) | 9.82 ms | | slower, output RMS error 0.65% |
| lane exchanges through DPP `row_xmask` / `v_permlanex16` instead of `ds_bpermute` | **8.60 ms (-5%)** | | same bits |
| int8 + DPP | 9.61 ms | | slower |

Shared cells of 16 neighbouring queries (`STRATA_SEL_OVERLAP=1`, from DETAILS.md): a tile would read 7–30% of the cells,
but at 12K tokens it would compute about 5x more (query, cell) pairs: a tiled FP32 kernel does not pay off.

DPP alone gave about 0.5 ms a layer and chunk, about +0.4% prompt: marginal, reverted at the time (it came back in the
rebuild below).

## GDN: measurement (2026-12-13, no code change)

Prompt profile (`STRATA_PREFILL_TIMING=1`, `build-q4lite-hc2`, 15,659 tokens of `strata_bench` text, 2422 tok/s, GPU
6306 ms; `~/strata-hc-2026-12-13/pf_full.txt`): experts 1700 ms (27%), qsa attn 927, **gdn (input projections) 629,
recurrence 466, output projection 262, conv+gates 116 (GDN together 1473 ms, 23%)**, hc down 435, qsa proj 377,
router+shared 254, qsa select 232, hc up 220, hc write 206, combine 141, inject 120.

GDN projections (layer 0): `attn_qkv` IQ4_XS 2048 -> 8192, `attn_gate` IQ4_XS 2048 -> 4096, `ssm_alpha` / `ssm_beta`
BF16 2048 -> 32, `ssm_out` IQ4_XS 4096 -> 2048. Bench `~/strata-hc-2026-12-13/gdn_bench.hip` (int8 path
`strata_dense_i8_f16o` with the profile switches, chunk of 3915 tokens):

| Shape | Whole call | Weight / activation quant. | GEMM |
|---|---|---|---|
| qkv, N=8192 K=2048 | 2.94 ms | 0.14 / 0.08 ms | 2.86 ms = 46 TOPS |
| gate, N=4096 K=2048 | 1.50 ms | 0.09 / 0.08 ms | 1.30 ms = 51 TOPS |
| out, N=2048 K=4096 | 1.72 ms | 0.09 / 0.14 ms | 1.42 ms = 46 TOPS |

That is 69–76% of the int8 peak: little to take. The bench totals (about 533 ms for qkv+gate and 206 ms for out at 16K)
match the profile; the rest (about 96 and 56 ms) is IQ4_XS dequantization and alpha/beta. alpha/beta (rocBLAS,
`~/strata-hc-2026-12-13/nb_bench.hip`): 0.13 ms for N=32, together about 31 ms at 16K; merging into one N=64 is slower
(0.46 ms).

Recurrence: `gdn_rec_quad_pp_kernel` (`STRATA_GDN_HEAD=1`, `PP=1`) computes token by token, about 3.7 TFLOPS effective
(22% FP32). The chunked version (matrix products) exists only for WMMA cards (gfx11/gfx12).

## Chunked GDN on RDNA2: ported, slower, reverted (2026-12-13)

The chunked recurrence (WY form, FP32, chunks of 32 tokens) was ported as `STRATA_GDN_R2=1`, two kernels:

- `gdn_r2_prep_kernel`: a copy of the CUDA `gdn_chunk_prep_kernel`, computes T, P and the gate sum for each chunk.
- `gdn_r2_scan_kernel`: new, state in registers, products tiled through LDS.

Test `hip_gdn_r2` compared it with the token-by-token kernel at q4_lite sizes: tails, superblock boundaries at 2048, a
split call, slow and fast gate decay and a short call. All passed: FP16 output RMS about 1e-5 (at most 1 FP16 step),
state RMS about 2e-7. Correct, but slower.

One layer (recurrence + norm) for a chunk of 3915 tokens, same build:

| Version | Time | Notes |
|---|---|---|
| Current kernel (`quad_pp`) | 3.49 ms | reference |
| R2 v1: 2 columns × 32 rows a thread, 128 threads | 5.03 ms | prep 0.85+0.58, scan 1.76+1.61 ms |
| R2 v1 + prep grid with heads on the fast axis | about 4.4 ms | prep 0.33+0.30 ms |
| R2 v2: 1 column × 32 rows, 256 threads | 6.52 ms | scan 2.89+2.68 ms |
| R2 v3: 4 columns × 16 rows, 128 threads | 8.10 ms | scan 3.72+3.39 ms, spill 1164 B |

- **Prep: 2.5x faster after reordering the blocks.** Blocks launched together read the same head from rows 32 KB
  apart, so the same memory channel: the reads took 0.47 ms (about 70 GB/s). With the head on the fast grid axis they
  take 0.14 ms.
- **The scan cannot win in FP32 on this card.** In FP32 the chunked form has as many multiplies as token by token:
  about 3 per state element per token. The gain on RDNA3/4 comes from WMMA, which RDNA2 lacks. Parallelism is 32 heads
  × 128 columns, about 1 wave a SIMD, so LDS latency cannot be hidden. The best scan (v1) does about 4.3 TFLOPS, the
  same as the current kernel, and prep comes on top. More columns a thread spill; fewer columns mean more LDS reads per
  multiply.
- The earlier estimate "466 -> 200 ms" was wrong: it assumed more FP32 throughput than this number of waves allows.
- The one untried path is `v_dot2_f32_f16` (FP16 products, 2x throughput). At 1 wave a SIMD latency still limits, and
  the bits would differ. Days of work with an uncertain gain: shelved.

Code reverted. Patches and the test in `~/strata-gdn-2026-12-13/`: `gdn_r2_v3_2x32.patch` (v1 with the fixed prep grid),
`gdn_r2_v4_4x16.patch` (v3, with a temporary `R2DBG` switch), `gdn_r2.cpp` (test and bench, `--bench T`).

## Memory channels: kernel review (2026-12-13)

**Microbench** (`~/strata-gdn-2026-12-13/camp.hip`). Blocks read 32 rows, a band of SEG bytes from each. "Together":
blocks launched at once read the same column band (head on the slow grid axis). "Spread": neighbouring blocks read
different bands. The same total bytes.

| Row | Band 256 B | Band 512 B | Band 1 KB | Spread (any variant) |
|---|---|---|---|---|
| 2 KB | 65 GB/s | 130 GB/s | 254 GB/s | about 500 GB/s |
| 4 KB | 34 | 68 | 136 | about 500 |
| 8 KB | 36 | 72 | 138 | about 500 |
| 32 KB | 71 | 139 | 264 | about 500 |
| 64 KB | 116 | 235 | 395 | about 500 |

So it affects every row size, not only 32 KB: when blocks launched together read a narrow column band, throughput falls
2–15x. Safe rule: blocks launched together should read whole rows, so the head or column band goes on the fast grid
axis.

**Which kernels actually run in the prompt.** Server started briefly with `AMD_LOG_LEVEL=3`, a prompt of 4070 tokens;
kernel addresses resolved with `nm` from the `build-q4lite-hc2` binary (`kern_list.sh`, `kl_names.txt` in
`~/strata-gdn-2026-12-13/`). Profile config restored afterwards.

- **No narrow band:** `gdn_conv_tiled` (64 channel blocks on the fast axis), `gdn_l2` (heads on the fast axis),
  `gdn_rec_quad_pp` (128 blocks, all at once), `gdn_out_norm_loop`, `ps_score_x` (chunks on the fast axis), `ps_value_d4`,
  `block_scores` (key blocks on the fast axis), `gr_*`, `widen_rows`, `quant_rows`, `i8_splitk_reduce` (whole rows),
  `i8_gemm_f16o` and `i8_kernel`/`i8b_kernel` (the whole grid fits in 1–2 rounds, weights contiguous, activations read
  as whole rows).
- **The only hit: `kv_append_kernel`** (grid T × 2 × 8, token on the fast axis): reads a 256 B band from 2 KB rows, about
  65 instead of about 500 GB/s by the table. But it moves only K and V of the QSA layers, about 17 MB a layer for 4K
  tokens: about 10 ms instead of about 1 ms on a 16K prompt, about 0.14% of the GPU time. Marginal with nothing to stack
  with: unchanged. The fix would be a block reorder only, with the same bits.
- The chunked GDN prep (above) was the only large case, and it did not go into the code.

Conclusion: nothing worth changing in the current prompt path.

## Kernels: QSA attention rebuilt (2026-12-13)

Changes, all with the same output bits:

1. **q loaded once a query** (`qsa_pattn.cu`, HIP). Before, a block a chunk of 64 cells loaded q each time. Now one
   block computes all chunks of a query (`cpb = n_chunks`). CUDA keeps `cpb = 1`, the old grid.
2. **Exchanges through DPP / `v_permlanex16`** instead of `ds_bpermute` (`qsa_pattn.cu`, HIP).
3. **Larger query batches** (`prefill.cpp`, HIP with `STRATA_PATTN_SM60`). Before, the server computed attention in
   batches of about 100 queries (the buffer was sized for 32 queries in the decode kernel's layout), so the score grid
   had 200 blocks and the value grid 200 blocks of 64 threads: too few for the card.
   - The region shared by the attention half and the MoE half has the size of the largest buffer set (GDN / MoE). The
     room the QSA set leaves free now goes to the pattn buffer.
   - On a 15,664-token prompt that is 1340 queries a batch with 4096-token chunks (+205 MiB from the free room) and 666
     at 2304 tokens.
   - The engine uses no more memory. Log: `pattn scratch for N queries a batch`. Off switch: `STRATA_PATTN_ROOM=0`.
   - **Trap (found and fixed):** with `STRATA_PF_HC_REGION` the `xn16` buffer sits at the end of the region and is live
     during attention. The first version took room up to the end of the region and overwrote `xn16`: answers of the
     same binary differed between runs. Now the buffer ends before `xn16`.

Bench `~/strata-qsa-2026-12-13/qsa_bench4.hip` (kernels from the engine, real selections from layer 5: 3477 queries,
cap 2051, all queries in one batch; `mk.sh` builds it with the build flags):

| Variant | score | value | Total |
|---|---|---|---|
| before the changes | 9.07 ms | 7.34 ms | 16.41 ms |
| change 1 without DPP | 8.76 ms | | |
| changes 1+2 | 7.82 ms | 7.10 ms | 14.92 ms (-9%), same bits |

How many chunks shared q (no DPP): 1: 9.33, 2: 10.62, 4: 8.97, 8: 8.83, 33: 8.76 ms.

Bit checks: `qsa_pattn_parity` (built by hand on HIP, `~/strata-qsa-2026-12-13/pattn_parity`): 468 cases, 0 differences.
Bench: output identical to before. Server (`lp.sh`): first-token logprobs (top 20) after 6 long prompts of 3K–24K: the
new binary gives the same as the old to the bit; each binary gives the same in two runs.

Prompt profile (`STRATA_PREFILL_TIMING=1`, 15,664 tokens, the second of two tries, `pf_qsa.sh`):

| Variant | qsa attn | GPU | Prompt |
|---|---|---|---|
| binary before the changes (`strata.live-91a3`) | 926 ms | 6434 ms | 2373 tok/s |
| changes 1+2, batches of about 100 queries | 915 ms | 6404 ms | 2357 tok/s |
| changes 1+2+3 (first version, overwriting `xn16`) | 686 ms | 6093 ms | 2503 tok/s |
| changes 1+2+3 (final, `pf_qsa3.out`) | 687 ms | 6094 ms | **2503 tok/s (+5.5%)** |

**Enabled** (the bits are unchanged, so no new variable). Binary before the changes: `build-q4lite-hc2/strata.live-91a3`.

**FP16: tried and rejected.** `STRATA_PATTN_F16` computed products with `v_dot2_f32_f16` (FP32 sums, int8 codes exact
in FP16). Patch: `~/strata-qsa-2026-12-13/qsa_pattn_f16.patch`.

- Why: in the score loop only 112 of 247 instructions were FMAs. After the change the loop had 168 instructions, 64 of
  them `dot2`.
- Bench: total 11.39 ms (-31%), output RMS error on random K/V only 4e-4. Server: 539 ms `qsa attn`, 2560 tok/s.
- On the real model the output changes clearly, while the needle at 32K and 128K still passes 6/6:

| Variant | Most likely first token (6 prompts) | Max logprob change in the top 20 |
|---|---|---|
| scores and values in FP16 | different in 3 of 6 | up to 3.7 |
| values only in FP16 | the same | up to 4.3 |

Real attention scores are large and cancel strongly, so rounding q to FP16 distorts them. The random-data bench did
not show it.

## Kernels: QSA block selection (2026-12-13)

The `qsa select` phase (232 ms on 15,664 tokens) is the indexer block scores (`qsa_block_scores`) and top-k
(`qsa_block_topk`), in batches of 256 queries (`sel_batch`). Measured with temporary switches (`pf_sel.sh`, `pf_sel.out`
in `~/strata-sel-2026-12-13/`): without scores 73 ms, so scores about 160 ms and top-k about 73 ms; without top-k the
server crashes (garbage indices; a measurement variant only); a batch of 1024 crashes it too (GPU memory access fault),
not studied further.

**Scores.** On the RX 6800 `block_scores_kernel` ran: a warp per (query, key block) pair, the key read again for each
pair and 20 exchanges through LDS. The code also has `block_scores_thread_kernel` (a port of PR1825: 4 threads a query,
keys in LDS for 64 queries at once), with the same expression and the same sum tree, so the same bits. It was enabled
only on gfx1100 (on request) and gfx12 (default), from 16,385 active blocks.

Change (`qsa_select.cu`): gfx1030 can use it on request (`STRATA_SCORES_THREAD=1`); a new threshold
`STRATA_SCORES_THREAD_MIN` (default 16,385 as before); on gfx1030 64 key blocks a CTA instead of 512 (at batches of 256
queries and a 16K context, 512 gives only about 32 CTAs for the whole card).

Profile (15,664 tokens, the second of two tries, `pf_sel2.out`):

| Variant | qsa select | GPU | Prompt |
|---|---|---|---|
| unchanged | 232 ms | 6079 ms | 2510 tok/s |
| `thread`, 512 blocks a CTA | 188 ms | 6012 ms | 2536 tok/s |
| `thread`, 128 | 135 ms | 6025 ms | 2529 tok/s |
| `thread`, 64 | 129 ms | 6007 ms | 2537 tok/s |
| final (64 only on gfx1030, `pf_sel3.out`) | 129 ms | 6073 ms | 2511 tok/s |

The phase falls by about 100 ms, but GPU time and prompt move by 0–1%: lost in the noise of other phases (`qsa attn`
varies by ±20 ms). First-token logprobs after 6 long prompts (`lp4.sh`, `lp5.sh`): bit-identical. Judged marginal at
16K and reverted; the patch was kept as `~/strata-sel-2026-12-13/qsa_select_thread_gfx1030.patch`. It was measured again
at 34K on 2026-12-14 and enabled (below).

## Kernels: experts, second round (2026-12-14, no code change)

Files: `~/strata-exp-2026-12-14/` (`b.sh` measurement, `dp4a.hip` and `loop.hip` microbenches,
`i8b_w16_pf_ablacje.patch` with the ablations and variants). Separate build folder `build-q4lite-exp` (a bench rebuild
takes about 2.5 min). `hip_prefill_expert_paths_bench`, IQ3_S / IQ3_S, 4096 tokens, median of 7: **10.54–10.57 ms**,
hash `064e09f6e07979cc`.

**Card peak (`dp4a.hip`).** `v_dot4c_i32_i8` runs at full rate: 8.8 trillion operations a lane a second (about 70 TOPS
int8). A dependent chain: 1 chain at 4 waves a SIMD 42% of peak, 4 chains 82%. All expert work at 4096 tokens is 25.8
billion `v_dot4` a lane: **about 2.9 ms** of multiplies alone, about 4.4 ms with the scale instructions (the loop has
8 `v_dot4` + 4 scale instructions per 32 values).

**Kernel ablations** (temporary `STRATA_I8_BISECT` points in `i8b_kernel`):

| Variant | Time | Arithmetic alone (estimate) |
|---|---|---|
| whole | 10.57 ms | 4.4 ms |
| gate/up only | 6.79 ms | 2.9 ms |
| down only | 4.14 ms | 1.5 ms |
| multiplies only (no preparation of the next stages) | 9.24 ms | |

Stage preparation (reading and decoding weights, activations) costs only about 1.3 ms. **The multiply loop itself is
slow:** about 2–2.8x longer than its instruction count implies. The loop's assembly is clean (512 `v_dot4`, 256 scale
instructions, 51 LDS reads a half-stage). 177 registers and 55.8 KB LDS: 2 blocks a WGP, **4 waves a SIMD**.

**Loop microbench (`loop.hip`**, the loop alone with LDS as in the kernel, percent of the `v_dot4` peak):

| Variant | Result |
|---|---|
| as in the kernel | 35% |
| no activation reads from LDS | 46% |
| no float epilogue (`cvt`, `mul`, `fma`) | 46% |
| both | 59% |
| activations read 1 / 2 / 4 entries ahead | 38 / 35 / 36% |
| tile of 8 entries x 8 rows | 41% |
| **16 waves of 8 entries (512 threads, 109 registers, 8 waves a SIMD)** | **44% (-20% loop time)** |

**Moved into the kernel and rejected** (all variants gave the same hash, so the same bits):

| Variant in `i8b_kernel` | Registers | Time |
|---|---|---|
| current | 177 | 10.57 ms |
| 16 waves of 8 entries (waves 0–7 load weights, 8–15 activations) | 165 (1 block a WGP) | 13.10 ms |
| the same with `amdgpu_waves_per_eu(8)` | 126, no spilling | 11.84 ms (multiplies alone 10.48 instead of 9.24) |
| the same and activations 1 entry ahead | | 13.54 ms |
| only activations 1 entry ahead (old layout) | 203 | 11.71 ms |

At a 128-register limit the compiler reads each entry's activations into the same registers and waits on LDS at once,
so the higher occupancy does not win back the loss. The microbench gain did not carry over. Code reverted (patch in the
folder).

**Conclusion:** the loop issues at about 43% efficiency, but simple rewrites (occupancy, tile, prefetch) do not improve
it: the compiler already schedules the current version well. Only a hand-written loop (assembly / instruction ordering)
is left: large work with an uncertain result.

## PLE on NVMe (2026-12-14)

The PLE file `Swift-…-00002-of-00002.gguf` (41.0 GB) was copied from USB to `/mnt/nvme/gguf/` (1 min 40 s, about
410 MB/s). The USB copy (`~/gguf/…-00002-of-00002.gguf`) stays as a spare.

Measurement: `~/strata-nvme-2026-12-14/` (`run.sh`, `ple.py`, `*.out`, `*.engine.log`). Build `build-q4lite-hc2`,
profile `swift-iq3_s-128k` with `STRATA_PREFILL_TIMING=1`. Warm-up after start, then 2 fresh prompts from `docs/*.md`
(the same pieces in every variant), then 1 question x 256 tokens. One series a variant.

| Variant | Read probe at start | Prompt 34,241 tok | Prompt 28,772 tok | PLE in the profile | Decoding |
|---|---|---|---|---|---|
| USB `direct` | 25,063 rows/s | 2140 tok/s (16.00 s) | 2104 tok/s (13.68 s) | 1365 / 1339 ms | 83.3 tok/s |
| NVMe `direct` | 108,984 rows/s | **2339 tok/s (14.64 s)** | **2282 tok/s (12.61 s)** | 104 / 230 ms | 84.5 tok/s |
| NVMe `mmap` | (no probe) | 2316 tok/s (14.78 s) | 2243 tok/s (12.83 s) | 220 / 207 ms | 84.3 tok/s |

- NVMe `direct`: prompt **+9%** and +8% over USB under the same conditions. PLE falls from about 9% to 1–2% of the
  prompt.
- `mmap` on NVMe is no better than `direct` (1–2% slower, in noise). `direct` stays.
- Decoding unchanged (one question, in noise).
- **Mismatch with 2026-12-13:** the day before PLE from USB took 10.1 s (42%), now 1.3 s (9%); the read probe at start
  was 14,936 rows/s, now 25,063. Other text (`docs/` changed), another build (`main` -> `hc2`), and the day before the
  swap on the same USB disk was 100% full; now it was almost empty and the USB measurement came right after the whole
  file was read by the copy. Cause not checked. Under worse USB conditions the NVMe gain may be much larger than 9%.
- **Enabled:** `--ple-gguf` in the profile points to `/mnt/nvme/gguf/Swift-…-00002-of-00002.gguf` (`args`,
  `args_written`, `args_derived`). The server started, `generation checked`.

## Conversation cache on NVMe (2026-12-14)

Files: `~/strata-spill-2026-12-14/` (`run.sh`, `spill.py`, `*.out`, `*.engine.log`). Build `build-q4lite-hc2`, PLE from
NVMe. Test: 6 long conversations (26–30K tokens from `docs/*.md`); RAM holds 4 (about 4.9–5.1 GiB, about 550 MB a 30K
conversation). After each long conversation a short question x 200 tokens (decoding during the background write). At
the end a second question in conversations 0 and 1, which were evicted from RAM. One series a variant.

| Variant | Decoding of the short ones (median of 6) | Back to conversation 0 (26K) | Back to conversation 1 (29K) |
|---|---|---|---|
| `--conversation-spill-mib 0` (no disk) | 78.7 tok/s | 11.26 s (computed again) | 12.71 s (again) |
| `--conversation-spill-dir /mnt/nvme/conversation-spill` | 78.0 tok/s | **0.82 s** | **0.85 s** |

- Writing a conversation (about 510–550 MiB) to NVMe in the background: 0.95–1.08 s; reading: 0.41–0.43 s. The engine
  gave the disk tier a 20,597 MiB limit (from the free space).
- Decoding unchanged (0.7 tok/s difference, in noise; on USB the writes slowed it 87 -> 33 tok/s).
- Back to an evicted conversation about **14x faster**. For 114K (about 52 s from scratch before) not measured; from the
  size (about 2 GiB) the read should take about 2 s.
- **Enabled:** `--conversation-spill-mib 0` removed from `args`, `--conversation-spill-dir /mnt/nvme/conversation-spill`
  added. No `--conversation-spill-persist` (conversations on disk do not survive an engine restart).

## QSA attention: ceiling analysis (2026-12-14, no code change)

Goal: how much is left in `qsa attn` (1557 ms of 14,512 ms GPU on a 34K prompt, PLE from NVMe). No new kernels: the ISA
of the current kernels (`qsa_bench4.hip` with `-S`, the counter `isa.py` from `~/strata-qsa-2026-12-13/`) and the
selections from `sel.bin` (layer 5, 3477 queries, cap 2051, 13,912 cells before). The overlap script `ov.py` was in the
session's temporary folder and was not kept; its logic is described below.

**The kernel loops are bound by FP32 instruction issue, not memory** (from the instruction counts and the bench times:
7.82 ms scores, 7.10 ms values; 120 SIMDs, about 2.2 GHz):

| Kernel | Instructions in the loop | Of which product FMA/mul | VALU issue use |
|---|---|---|---|
| score (`ps_score_x`), a pair of cells | 219 | 128 (58%); the rest: quantization 32, reduction 32 | about 75% |
| value (`ps_value_d4`), 4 cells | 260 | 128 (49%); the rest: quantization 32, addresses about 30, LDS 10 | about 99% |

- The earlier estimate in "Performance ceiling" (5.5 TOPS, "underused", about 0.9 s to save) was **wrong**: it counted
  only the multiplies, but kernels that keep FP32 bits must also convert int8 codes and sum across lanes.
- **A tiled kernel for many queries does not pay off.** Neighbouring queries share few cells: the union of the
  selections of 4 consecutive queries is 1.72x the cells of one, 8 queries 2.23x, 16 queries 2.87x. The local window
  (the contiguous tail of a selection) has a median of only 70 of 2051 cells. A tile would compute 1.7–2.9x more
  products.
- What remains with the same bits: addresses in the value kernel (32-bit row offsets instead of 64-bit addresses through
  `readfirstlane`, about -8% of the kernel) and merging DPP with the add in the scores (about -4%). Together about 5–6%
  of `qsa attn`, about 90 ms of 14.5 s (**about 0.6% of the prompt**): marginal, not done.
- A larger gain needs lower precision (FP16 / int8 q), already rejected (logprob up to 3.7–4.3).
- **Conclusion:** QSA attention is near its ceiling on an RX 6800 without matrix cores. Off the list.

## HC down: activation quantization `quant_rows_v3` (2026-12-14)

Files: `~/strata-hcdown-2026-12-14/` (`prof.out`, `prof.engine.log`, `qv3_bench.hip`, `ab.sh`, `ab.out`, `q*.out`,
`lp_*.json`).

**Phase breakdown in the engine.** Temporary markers in `prefill.cpp` / `dense_i8.cu` (removed after the measurement), a
prompt of 28,767 tokens, PLE from NVMe: `hc read: down+silu` = 819 ms, of which **activation quantization 425 ms
(52%)**, GEMM (split-K) 319 ms, weight quantization 38 ms, SiLU 11 ms, rest 26 ms. The "32 groups on 60 CU" argument no
longer held (split-K from 2026-12-13).

**Cause.** `quant_rows_v2` (one wave a row of 8192) reads and rotates each Hadamard block twice: once for the row
maximum, once to quantize; exchanges through `__shfl_xor` (`ds_bpermute`).

**Change** (`dense_i8.cu`, opt-in `STRATA_DENSE_I8_QV2=3`): `quant_rows_v3`. Up to 8 waves a row; each rotates its
blocks once and keeps them in registers. Maximum: per wave, then across the row's waves through LDS (`fmaxf` in any
order gives the same). Exchanges through DPP `row_xmask` / `v_permlanex16` (the same values). The write comes after a
barrier, so in-place weight quantization is safe too. Only block 128 without `CLIP`; other cases stay on v2. Used by all
int8 projections (HC, GDN, QSA).

Bench `qv3_bench.hip` (K from 128 to 12,288, T 4096 / 1000 / 129, rows with a stride like `xn16`, outliers, a zero row,
in place): **30/30 bit-identical** (int8 and scales). Time:

| K | T | v2 | v3 |
|---|---|---|---|
| 8192 | 4096 | 0.268 ms | **0.134 ms (2.0x)** |
| 4096 | 4096 | 0.146 ms | 0.080 ms (1.8x) |
| 2048 | 4096 | 0.083 ms | 0.052 ms (1.6x) |
| 256 | 4096 | 0.018 ms | 0.016 ms |

**Server** (`ab.sh`: the same binary, `QV2=1` / `3` alternating, twice; `STRATA_PREFILL_TIMING=1`):

| Variant | HC down activation quant. (34K / 29K) | GPU at 28,767 tok | Prompt 28,772 tok |
|---|---|---|---|
| `QV2=1` (1st) | 502 / 426 ms | 12,573 ms | 2241 tok/s |
| `QV2=3` (1st) | 262 / 224 ms | 12,302 ms | 2286 tok/s |
| `QV2=1` (2nd) | 503 / 426 ms | 12,737 ms | 2224 tok/s |
| `QV2=3` (2nd) | 261 / 224 ms | 12,239 ms | 2313 tok/s |

- Quantization in HC down: **-48%** (about -200 ms at 29K). GDN and QSA projections also about 30–50 ms less each.
- GPU at 29K: about **-3%**; prompt at 29K: **+2.0% and +4.0%** (about +3% on average). Prompt at 34K: in noise (the
  first long prompt after start moves by ±4%).
- First-token logprobs (6 prompts, `lp.py`): `QV2=1` = `QV2=3` in both pairs and on the final binary without markers
  (`lp_final.json`). `native_i8_parity`: all ok (with and without `QV2=3`).
- **Enabled:** `env STRATA_DENSE_I8_QV2=3`, binary `build-q4lite-hc2/strata` rebuilt with the change (no markers).
  Binary before: `strata.pre-hcprof`.
- Not run: `python tools/check` (a change in HIP code only, the default path unchanged).

## HC: fusing quantization into the norm write (2026-12-14): same bits, no gain, reverted

Idea: the HC write (`gr_write_norm_rs`), which computes the norm for the next half-layer, also writes the int8 rows and
scales of `xn16` at once, and HC down uses them instead of quantizing.

- The norm write works on stream rows (2048), while the int8 scale is one a token (4 x 2048 = 8192). The new kernel
  `gr_write_norm_rs_q8` therefore has one block a token: 4 rows in turn on the old kernel's vector path (the same thread
  mapping and `block_sum`), then the H128 rotation and quantization from LDS like `quant_rows_v3`.
- Switch `STRATA_HC_QFUSE=1`, check `STRATA_HC_QFUSE_CHECK=N` (both paths, byte-by-byte comparison).
- Check in the server (12 writes, T=3207): R, rs, `xn16`, int8 rows and scales **identical**. The ready rows were taken
  by HC down (checked by a print: the same pointer, T and K).

A/B (`ab2.sh`, `ab2.out`; `QV2=3` in both, alternating, twice):

| Variant | `hc write` (34K / 29K) | `hc read: down+silu` | GPU at 29K | Prompt 29K |
|---|---|---|---|---|
| no fusion (1st) | 467 / 382 ms | 690 / 591 ms | 12,263 ms | 2309 tok/s |
| fusion (1st) | 588 / 487 ms | 708 / 582 ms | 12,409 ms | 2260 tok/s |
| no fusion (2nd) | 467 / 382 ms | 691 / 593 ms | 12,336 ms | 2296 tok/s |
| fusion (2nd) | 588 / 486 ms | 702 / 585 ms | 12,389 ms | 2286 tok/s |

- The fused write is about 105–120 ms slower: 4x fewer blocks and 24 KB of LDS a block.
- HC down gained only about 10 ms, although the markers of the previous section showed 224 ms of quantization. The v3
  kernel alone takes about 0.13 ms for 4096 tokens in the bench, about 100 ms at 29K. The rest of the "x quant" span is
  most likely GPU waiting that moves to the next kernel once the quantization is gone (not checked).
- Logprobs: identical.
- **Conclusion:** net about -100 ms (slower). Even a perfect fusion would give at most about 100 ms (about 0.8%):
  **reverted**. Patch: `~/strata-hcdown-2026-12-14/hc_qfuse.patch` (`git apply`).
- Lesson: `STRATA_PREFILL_TIMING` spans measure time between stream events, not kernel time. Compare a span with the
  kernel's bench time before estimating the gain from removing a kernel.

## QSA select on a long prompt (2026-12-14)

The 2026-12-13 patch (`qsa_select_thread_gfx1030.patch`) was reverted because at 16K it gave only about 100 ms. But the
phase grows faster than the prompt: at 34K `qsa select` is about 955 ms (6.4% of GPU). Files: `~/strata-sel-2026-12-14/`
(`ab.sh`, `ab.out`, `ab_t.sh`, `ab_t.out`).

- First try (`ab.out`) with `STRATA_SCORES_THREAD=1` alone changed nothing (956 / 957 ms): the default threshold
  `STRATA_SCORES_THREAD_MIN` (16,385 active blocks) keeps the new path off. The 2026-12-13 numbers were taken with
  `MIN=1`.
- Second try (`ab_t.out`): the same binary, `STRATA_SCORES_THREAD=1` + `STRATA_SCORES_THREAD_MIN=1` alternating:

| Variant | `qsa select` 34K / 29K | GPU 34K / 29K | Prompt 34K / 29K |
|---|---|---|---|
| without (1st) | 953 / 875 ms | 15,004 / 12,505 ms | 2256 / 2264 tok/s |
| thread (1st) | 580 / 503 ms | 14,562 / 11,844 ms | 2324 / 2388 tok/s |
| without (2nd) | 957 / 874 ms | 14,143 / 12,216 ms | 2393 / 2317 tok/s |
| thread (2nd) | 580 / 503 ms | 13,962 / 11,820 ms | 2424 / 2390 tok/s |

- Phase **-39% / -43%** (about -370 ms), stable. GPU at 29K -5.3% and -3.2%; prompt at 29K **+5.5% and +3.2%**.
- First-token logprobs: identical in both pairs.
- **Enabled:** code in `qsa_select.cu` (opt-in, default unchanged), `env STRATA_SCORES_THREAD=1` and
  `STRATA_SCORES_THREAD_MIN=1`, binary `build-q4lite-hc2/strata`.

## Repository tidy-up (2026-12-14)

The `q4-hc-kernels` branch was fast-forwarded into `main` and deleted, together with the older work branches that were
already contained in `main` (`q4-decode-opt`, `q4-decode-opt2`, `q4-dense-i8`, `q4-i8-iq-down`, `q4-pattn-hip`,
`q4-rdna23-rx6800`). The fork now has only `main`. These notes were rewritten in English (they were in Polish, as
`docs/NOTATKI_RX6800_QWEN4.md`), with the current state moved to the top.

The 15 settings this fork added had no status in `terminal/data/settings-register.json`, so
`tools/test_settings_register.py` failed. They now have one: `opt-in` for `STRATA_DENSE_I8` and the sub-switches the
profile uses (`_ROT`, `_ROT64`, `_F32O`, `_UPMIX`, `_QV2`, `_SPLITK`, `_UPMIX_ROWS`) and for
`STRATA_SCORES_THREAD_MIN`; `research` for the tuning and diagnosis switches (`_ROT_BLOCK`, `_CLIP`, `_CHECK`,
`_SKIP_K`, `_MIN_N`); `rollback` for `STRATA_PATTN_ROOM` (on whenever pattn runs, `=0` turns it off). `docs/SETTINGS.md`
was regenerated from the register.

## Engine rebuilt after the upstream sync (2026-12-14): same bits, no prompt change, decoding maybe 2–4% slower

`main` was merged with `upstream/main` (227 commits, merge `aaeceb246`). New build `build-q4lite-sync` from
`aaeceb246`, the same CMake options as `build-q4lite-hc2` (build took 310 s at `-j 8`). Kernel tests on the RX 6800:
`native_i8_parity` all ok, `qsa_pattn_parity` 468 cases 0 differ, `hip_gdn_rec_head` 0 failures.

A/B: `~/strata-sync-2026-12-14/ab.sh` (`ab.out`, `*.out`, `q_*.out`, `lp_*.json`, `*.engine.log`). The same profile and
`env` with `STRATA_PREFILL_TIMING=1`, only `exe` changes; order old, new, old, new. Each run: first-token logprobs after
6 long prompts (`lp.py`), 2 prompts of varied `docs/*.md` text with a 256-token answer (`ple.py`), then `quick.py` (3
prompts of about 8K, 8 answers of 256 tokens).

| Variant | Prompt 33,650 tok | Prompt 28,862 tok | Prompt 8K (median of 3) | Decoding (median of 8) | GPU pauses |
|---|---|---|---|---|---|
| old `hc2` (1st) | 2309 tok/s | 2400 tok/s | 2596 tok/s | 83.5 tok/s | 6 |
| new `sync` (1st) | 2404 tok/s | 2395 tok/s | 2579 tok/s | 79.8 tok/s | 4 |
| old `hc2` (2nd) | 2360 tok/s | 2379 tok/s | 2545 tok/s | 83.4 tok/s | 8 |
| new `sync` (2nd) | 2270 tok/s | 2395 tok/s | 2597 tok/s | 81.3 tok/s | 5 |

- First-token logprobs: identical in all four runs, so the prompt path gives the same bits.
- Prompt: no change. The 34K prompt moves ±4% in both directions (the first long prompt after a start); 29K and 8K
  are within 1%.
- Decoding: the new engine is lower in both pairs (79.8 and 81.3 against 83.5 and 83.4, about -3%), but the single
  answers spread 73–97 tok/s in every run. A possible small decoding loss, not proven.
- Not switched: the profile stays on `build-q4lite-hc2`. `build-q4lite-sync` is kept for a longer decoding test.

## PLE read time variance: explained (2026-12-14)

Test `~/strata-ple-2026-12-14/run.sh NAME` with `ple2.py` (`run.sh` now calls `server.sh` and starts the server again at
the end): one server start, a short warm-up, then 5 fresh prompts of 26–33K tokens from `docs/*.md`; for each, the NVMe
reads from `/proc/diskstats` and the disk temperature. Binary `build-q4lite-hc2`, `STRATA_PREFILL_TIMING=1`. Two runs
(`base1`, `base2`), the same prompts. Files: `base1.out`, `base2.out`, `*.engine.log`.

| Prompt | Tokens | NVMe reads | MB | us a read | PLE (GPU timeline) run 1 / run 2 | Prompt run 1 / run 2 |
|---|---|---|---|---|---|---|
| p0 (first after the start) | 32,730 | 253,268 | 1102 | 103 / 94 | **1131 / 3260 ms** | 2343 / 2022 tok/s |
| p1 | 28,205 | 237,726 | 1035 | 107 / 107 | 200 / 201 ms | 2465 / 2479 tok/s |
| p2 | 31,647 | 196,460 | 855 | 106 / 106 | 277 / 278 ms | 2455 / 2482 tok/s |
| p3 | 31,665 | 115,024 | 500 | 106 / 106 | 77 / 78 ms | 2499 / 2517 tok/s |
| p4 | 25,986 | 200,099 | 871 | 106 / 106 | 239 / 239 ms | 2416 / 2432 tok/s |

- Only the first long prompt after a start is slow, and by a different amount each start (1.1 s and 3.3 s). Every
  later prompt matches the other run to within 1 ms.
- The disk is not the cause: the same number of reads and bytes in both runs, 94–107 us a read, 40–45 °C.
- GPU pauses are not the cause: run 2 had none during p0 and was the slower one.
- The host-side `PLE … ms` in the log is a running total since the start (it grows by 150–200 ms a prompt); its first
  value is the first prompt's cost.
- This explains the earlier spread: the A/B scripts restart the server for each variant, so their first long prompt
  always paid it (about 1.2 s), and later prompts did not (about 0.35 s).
- What the engine does differently on the first prompt (for example filling the row cache or starting its read
  threads) was not checked. It costs 1–3 s once per server start, so it is not worth more work; no change.

## Gain of the day (2026-12-14)

Same binary (`build-q4lite-hc2`, rebuilt during the day with `quant_rows_v3`), varied `docs/*.md` text. "Morning" is
the USB run of the PLE on NVMe section; "now" is the old-binary runs of the post-sync A/B and the later prompts of the
PLE variance test, after the server was warm.

| | Morning | Now | Change |
|---|---|---|---|
| Prompt 29–34K | 2104–2140 tok/s | 2309–2517 tok/s (usually about 2400) | **about +13%** (+10–15%) |
| Decoding | 83.3 tok/s | 76–83 tok/s | unchanged (in noise) |
| Back to an evicted conversation (26–29K) | 11–13 s | 0.8 s | **about 14x faster** |

- The prompt gain is the sum of three changes measured one by one: PLE on NVMe +8–9%, `quant_rows_v3` about +3%, QSA
  select +3–5% (grows with the prompt length).
- Not one same-day A/B: the morning value is one run, and today's runs spread by a few percent, hence the range.
- The first long prompt after a server start is 1–3 s slower (see the PLE section); the table uses warm prompts.
- On text with few distinct tokens (`strata_bench`) PLE reads almost nothing, so the NVMe gain barely shows; there
  the day's gain is about the 6–8% of `quant_rows_v3` and QSA select (not measured as one number).

## Quality check of the NVMe changes (2026-12-14): both lossless

**PLE file.** `cmp` of the NVMe copy against the USB original (`~/gguf/…-00002-of-00002.gguf`, 40,960,917,696 bytes):
identical (107 s). The engine reads the same bytes, so PLE on NVMe cannot change the output.

**Conversation cache on NVMe.** `~/strata-spill-2026-12-14/spillcheck.py` (`spillcheck.out`, `spillcheck.json`,
`spillcheck.engine.log`), binary `build-q4lite-hc2`, the profile as in use. One conversation of 33,598 tokens, then the
same follow-up question with the top-20 logprobs of the first token: twice while the conversation is in RAM, then 5
other long conversations (26–35K), then the same question again. The log shows the conversation spilled to the SSD tier
(33,668 tokens) and restored (33,663 tokens in 53.6 ms).

| Request | Computed / from cache | Top-20 logprobs |
|---|---|---|
| `ram1` (first follow-up) | 23 / 33,645 tokens | reference |
| `ram2` (the same again, in RAM) | 5 / 33,663 tokens | differs from `ram1` by up to 0.0996 |
| `disk` (after the spill and restore) | 5 / 33,663 tokens | **identical to `ram2`** |

- The disk round trip keeps the state bit for bit: `ram2` and `disk` start from the same cached prefix and give the
  same logprobs.
- `ram1` differs from both because it computed 23 tokens on top of a shorter cached prefix. That is how the
  conversation cache splits work, not the disk: the top token is the same (`**`), the logprobs move by up to 0.1.

## Quality on Swift IQ3_S (2026-12-14): fork profile and plain path both 6/6 needle, 11/12 checks

The first quality test on the Swift IQ3_S model (the 2026-12-08 tests were on IQ3_XXS). Binary `build-q4lite-sync`
(current `main`; the engine code has not changed since `aaeceb246`). Script `~/strata-quality-2026-12-14/run.sh`
(`run.out`, `needle_*.json`, `bench_*/`, `*.engine.log`):

- **A**, the fork's profile as in use.
- **B**, the switches that change rounding off: no `STRATA_DENSE_I8*` (#7519) and `STRATA_Q4_OPT=0`. #8738 is compiled
  in and stays in both.

Each: `terminal/tools/needle_bench.py --lengths 32k,128k --depths 10,50,90`, then `strata bench run` (`standard-v1`:
3 x short / 4K / 16K prompts, 12 sanity checks: instructions I1–I4, retrieval R1–R4, tool calls T1–T4).

| | A (fork) | B (no int8 dense, no `Q4_OPT`) |
|---|---|---|
| Needle 32K (10/50/90%) | 3/3 | 3/3 |
| Needle 128K (10/50/90%) | 3/3 | 3/3 |
| Sanity checks | 11/12 | 11/12 |
| Failed check | I2 | I2 |
| Prompt 4K / 16K (median of 3) | 2581 / 2633 tok/s | 2032 / 2140 tok/s |
| Decoding short / 4K / 16K | 90.5 / 83.1 / 81.7 tok/s | 81.7 / 81.6 / 79.0 tok/s |
| Needle 128K time a prompt | 37–44 s | 59–91 s |

- I2 fails the same way in both: the answer is right (`[-4, 1, 2, 9]`) but wrapped in a ```` ```json ```` block,
  and the check wants one strict JSON value. A format habit of the model, not the switches (the 2026-12-08 runs on
  IQ3_XXS failed I2 the same way).
- No quality loss shown from the fork's switches on this test; prompt about +23–27% faster with them.
- A small test: 6 needles and 12 checks. No long coding tasks, no broad evaluation set.

## Decoding profile, `STRATA_HC_PERSIST=1` and built-in fusions (2026-12-17)

Binary: `build-q4lite-hc2/strata` (clean `main`), model: Swift IQ3_S.

1. **Decoding GPU stage profile** (`STRATA_DECODE_TIMING=1` + `STRATA_VERIFY_PROFILE=1`, `q2`: 256 tokens, 79.3 tok/s,
   `24.10 ms/window`, `22.40 ms/window` GPU across 40 layers + head):
   - MoE total `9.50 ms` (`VRAM hits 4.61`, `shared+quant 1.61`, `router 0.76`, `PCIe 0.51`, `copy+combine 0.53`,
     `plan+bell 0.32`, `waits 1.16`).
   - Hyper-connections `4.53 ms` (`hc0` + `hc1` across GDN `3.43 ms` and QSA `1.10 ms`).
   - GDN `4.53 ms` (`qkv 1.59`, `out-proj 1.01`, `z 0.92`, `rec 0.50`, `ab 0.31`, `conv 0.20`).
   - QSA `2.51 ms` (`q+q-idx 0.79`, `attention 0.49`, `out-proj 0.33`, rest `0.90`); LM head `1.24 ms`.
2. **`STRATA_HC_PERSIST=1` enabled in `swift-iq3_s-128k.json`** (backup `.before-hc-persist`; start-up check: 80 blocks on
   30 MPs, 0 timeouts, max relative difference `2.1e-07`):
   - `quick.py` A/B (median of 3 x 8K prompts / median of 8 x 256-token answers):
     - Baseline (`ab_hc_base`): prompt `2560 tok/s`, decode `81.5 tok/s` (`82, 99, 82, 80, 83, 96, 79, 80`).
     - `STRATA_HC_PERSIST=1` (`ab_hc_persist`): prompt `2658 tok/s`, decode `85.2 tok/s` (**+4.5%**, `82, 97, 77, 84, 90, 100, 77, 86`).
3. **Tested and not kept** (within run-to-run noise over `STRATA_HC_PERSIST=1`):
   - Fusing `q8_mixed` into `persist_kernel` (`ab_hc_persist_q8`): prompt `2640 tok/s`, decode `82.6 tok/s`; reverted.
   - `STRATA_FUSE_CONVAB=1` (`ab_convab`: `85.3 tok/s`), `STRATA_VERIFY_QDEDUP=1` (`ab_qdedup`: `83.9 tok/s`),
     `STRATA_FUSE_HITS=1` (`ab_fusehits`: `85.4 tok/s`); combined (`ab_fusions_all`: `87.4 tok/s`, not kept individually).

## `STRATA_MEGAKERNEL=1` extended to `Q4_K`/`Q5_K`/`Q6_K`/`IQ4_XS` (2026-12-17): within noise, kept opt-in

`Swift-GSQ-RCO-IQ3_S` uses `Q4_K`, `Q5_K`, `Q6_K`, and `IQ4_XS` (not `Q8_0`) on GDN projections (`attn_qkv`, `attn_gate`,
`ssm_out`). Extended [megakernel_gdn.cu](../engine/src/kernels/cuda/megakernel_gdn.cu), [megakernel.hpp](../engine/include/strata/kernels/megakernel.hpp),
and [verify.cpp](../engine/src/core/verify.cpp) to accept types `8, 12, 13, 14, 23` under `STRATA_MEGAKERNEL=1` (off by default).

- Runs cleanly on all 30 GDN layers of Swift IQ3_S (0 timeouts, 0 stalls).
- `quick.py` A/B on `build-q4lite-hc2/strata` with `STRATA_HC_PERSIST=1`:
  - Without `STRATA_MEGAKERNEL` (`ab_hc_persist`): prompt 8K `2658 tok/s`, decode `85.2 tok/s` (`82, 97, 77, 84, 90, 100, 77, 86`).
  - With `STRATA_MEGAKERNEL=1` (`ab_mk_gdn`): prompt 8K `2598 tok/s`, decode `86.0 tok/s` (`81, 100, 79, 87, 85, 102, 84, 88`).
- Gain (~+0.8 tok/s) is within run-to-run noise, so `STRATA_MEGAKERNEL=1` stays off in `swift-iq3_s-128k.json` and opt-in in the code.

## Hybrid `STRATA_EXP_MODE=9` and stacked decode switches (2026-12-17): 81.5 -> 88.0 tok/s (+8.0%)

Added `STRATA_EXP_MODE=9` in [iq_kernels.cu](../engine/src/kernels/cuda/iq_kernels.cu) (and geometry auto-size in
[native_expert_bench.cpp](../engine/src/kernels/native_expert_bench.cpp)): uses `mode 8` (`native_down_lds_kernel`) for all
`down` projections and `mode 8` (`native_gu_fused_kernel`) for `gate/up` at `cap_groups <= 10` (`T=1`), keeping `mode 0`
`gate/up` at `cap_groups > 10` (`T >= 2`).

- `native_expert_bench` (`IQ3_S / IQ3_S`, `2048 x 512`, 100 iters, bitwise equal to `mode 0`, `0 differing`):
  - `G=10, T=1`: `77.2 -> 64.5 us` (-16.5%)
  - `G=12, T=2`: `90.7 -> 82.1 us` (-9.5%; `gu` `42.3 vs 42.4`, `down` `48.4 -> 39.9 us`)
  - `G=10, T=3`: `92.4 -> 82.5 us` (-10.7%; `down` `46.0 -> 39.1 us`)
- `quick.py` A/B on `build-q4lite-hc2/strata` (prompt 8K median / decode median of 8 x 256 tokens):
  - Baseline (`ab_hc_base`): `2560 tok/s` / `81.5 tok/s` (`82, 99, 82, 80, 83, 96, 79, 80`)
  - `STRATA_HC_PERSIST=1` (`ab_hc_persist`): `2658 tok/s` / `85.2 tok/s` (**+4.5%**)
  - `+ STRATA_EXP_MODE=9` (`ab_exp_mode9`): `2649 tok/s` / `86.8 tok/s` (**+6.5% vs base**)
  - Full stack (`ab_stacked`: all 7 switches below): `2544 tok/s` / **`88.0 tok/s`** (**+8.0% vs base**, `82, 103, 80, 89, 90, 105, 79, 87`; 7/8 prefixes match base, all 8 coherent).

### Impact ranking of the enabled decode switches (`swift-iq3_s-128k.json`, backup `.before-stacked`)

1. **Primary win:** `STRATA_HC_PERSIST=1` (+3.7 tok/s, **+4.5%** alone — eliminates ~160 HC kernel launches/window).
2. **Secondary win:** `STRATA_EXP_MODE=9` (+1.6 tok/s over `HC_PERSIST`, **-9.5% to -16.5%** on `IQ3_S / IQ3_S` experts, bitwise equal).
3. **Minor / stackable (~0.8–1.0 tok/s each, within single-run noise alone, +1.2 tok/s when stacked):**
   - `STRATA_IQ_STAGE_GRID_MMVQ=1` (86.2 tok/s alone over `HC_PERSIST`)
   - `STRATA_MEGAKERNEL=1` (86.0 tok/s alone over `HC_PERSIST`)
   - `STRATA_FUSE_HITS=1` (85.4 tok/s), `STRATA_FUSE_CONVAB=1` (85.3 tok/s), `STRATA_VERIFY_QDEDUP=1` (83.9 tok/s alone, 87.4 tok/s combined with `FUSE_CONVAB` + `FUSE_HITS`).
- `STRATA_HEAD_MIX_MULTI=1` + `STRATA_FUSE_WAIT=1` on top of the stacked profile (`ab_head_wait`): prompt 8K `2648 tok/s`,
  decode `88.4 tok/s` (`83, 101, 78, 86, 91, 106, 80, 91`; +0.4 tok/s over `ab_stacked`, within noise, not added to profile).
- `STRATA_SH_STREAM=1` (`ab_sh_stream`): prompt 8K `2597 tok/s`, decode `88.3 tok/s` (neutral, +0.3 tok/s);
  `+ STRATA_SIDE_MIXER=2 + STRATA_GRAPH_PRIO=1` (`ab_sh_side`): `2640 tok/s` / `85.3 tok/s` (-2.7 tok/s, worse). Neither kept.
- `use_sub8` for `IQ3_S` `down` (`n_items == 16`) in `native_down_lds_kernel`: `31.2 -> 29.5 us` at `G=10, T=1` in
  `native_expert_bench`, but differed from `mode 0` (`7524/20480` outputs, `worst rel 2.51e-04`); reverted.

## Cross-layer megakernel ideas for RX 6800 (2026-12-17, design notes only)

No hardware PDL on RDNA2, so cross-layer fusion must use `grid_sync` (`s_memrealtime` timeout, as in `HC_PERSIST` /
`megakernel_gdn`):

1. **Medium scope — fuse `moe_combine` (layer `l`) + `hc0` (layer `l+1`):** `persist_kernel` reads `parts_`, `shared_`,
   `w_` directly into `R_out` + `norm` + `down` + `up`, skipping the `bo_` write/read. Ceiling ~1.5–2.5% (`copy+combine`
   is `0.53 ms/window`); complicated by the ~7% CPU/PCIe expert misses on `Swift IQ3_S`.
2. **Large scope — persistent sublayer megakernel:** keep a 30-CU persistent grid across `GDN/QSA -> hc1 -> router -> MoE`
   (or `out_proj + hc1` first). Main constraint on 16 GB VRAM: 7% CPU/PCIe misses (`waitA/waitB/waitCPU`) cannot sit inside
   a long `grid_sync` spin, so the CPU pool would stay outside or only the GPU-resident prefix would be fused. Realistic
   ceiling ~115–140 tok/s, multi-week work.

## Switched to `Swift IQ3_XXS` (2026-12-17): 100% experts in VRAM, 93.2 tok/s decode

Downloaded `ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF` (`IQ3_XXS` shards 1 and 2) to `/mnt/nvme/gguf/` (replacing the
`IQ3_S` PLE copy on NVMe; `IQ3_S` remains in `~/gguf/`), prepared `trunk40-Swift-GSQ-RCO-IQ3_XXS.gguf` and pack
`swift-iq3_xxs`, and switched `swift-iq3_s-128k.json` (backup `.before-xxs`):

- All **10,240 / 10,240** experts fit in VRAM (`840 MiB` free after load, `775–781 MiB` after window graphs).
- `quick.py` (`ab_swift_xxs`, with the `ab_stacked` switches): prompt 8K `2576 tok/s` (`2185, 2679, 2576`), decode
  **`93.2 tok/s`** (`89, 114, 93, 91, 94, 116, 95, 93`, vs `88.0 tok/s` on `Swift IQ3_S`).
- **`STRATA_LFUSE=1` enabled on `Swift IQ3_XXS`** (requires 100% VRAM residency `ar_on()`; backup `.before-lfuse`):
  `quick.py` (`ab_xxs_lfuse`): prompt 8K `2669 tok/s` (`2645, 2692, 2669`), decode **`96.3 tok/s`** (**+3.3%**, `95, 113, 97, 96, 96, 118, 97, 95`).

### Swift IQ3_XXS GPU stage profile (`ar_on()` zero-doorbell)

Measured with `STRATA_DECODE_TIMING=1` and `STRATA_VERIFY_PROFILE=1` on `Swift IQ3_XXS` (10240/10240 resident experts in VRAM, `ab_stacked`, `STRATA_LFUSE=1`, `STRATA_EXP_MODE=9`, `STRATA_MEGAKERNEL=1`, `STRATA_HC_PERSIST=1`):
- `warmup`: `83.0 tok/s`; `q1`: `256 tok, 82.1 tok/s`; `q2`: `256 tok, 106.8 tok/s`.
- **`q2` host/verify breakdown** (`122 windows, avg T 2.38, 2.10 tokens/window`):
  `19.65 ms/window` = `adapt wait 0.00` + `verify 17.42` (`GPU-reach wait 0.00`, `per-layer host 0.00`, `stage 0.17`) + `commit/emit 0.01` + `draft 2.21`.
  `CPU experts 0.00, VRAM hits 0.00, PCIe 0.00, 0.0 swaps/window` (all-resident zero-doorbell path active across all 40 layers).
- **`q2` GPU stages (`strata decode GPU stages`, `17.99 ms/window` over `134 windows`, vs `22.40 ms/window` on `IQ3_S`):**
  - **GDN layers (30 layers):** `hc-read0 1.36`, `q8+qkv/q-idx gemv 3.73`, `conv 0.08`, `ab 0.08`, `z 0.08`, `rec 0.08`, `out-proj 0.08`, `plan+bell 1.97` (`hc-read1` + `router` + `plan`), `shared+quant 0.85`, `waitA 0.08`, `VRAM hits 3.01`, `copy+combine 0.20`, `(gap) 0.08`, `head 1.25`.
  - **QSA layers (10 layers):** `hc-read0 0.38`, `q8+kv-idx 0.13`, `k/v+norm-rope 0.25`, `kv+idx append 0.19`, `q+q-idx 0.80`, `scores+topk 0.13`, `kv-resolve 0.16`, `attention 0.49`, `gate 0.06`, `out-proj 0.33`, `plan+bell 0.66`, `shared+quant 0.28`, `waitA 0.03`, `VRAM hits 1.10`, `copy+combine 0.07`, `(gap) 0.02`.
- **`q1` GPU stages (`16.53 ms/window` over `182 windows`, `avg T 1.83, 1.49 tokens/window`, `18.13 ms/window` total):**
  - **GDN layers:** `hc-read0 1.30`, `q8+qkv/q-idx gemv 3.28`, `conv/ab/z/rec/out-proj 4*0.08`, `plan+bell 1.92`, `shared+quant 0.85`, `VRAM hits 2.57`, `copy+combine 0.20`, `head 1.14`.
  - **QSA layers:** `hc-read0 0.37`, `q+q-idx 0.74`, `attention 0.50`, `plan+bell 0.64`, `shared+quant 0.28`, `VRAM hits 0.91`, `copy+combine 0.07`.
- **Aggregated `q2` GPU time shares (`17.99 ms/window`):**
  1. `HC (hc0) + (hc1 + router + plan)`: `1.74 + 2.63 = 4.37 ms` (`24.3%`)
  2. `MoE VRAM hits`: `4.11 ms` (`22.8%`)
  3. `GDN (30 layers)`: `4.05 ms` (`22.5%`)
  4. `QSA (10 layers)`: `2.49 ms` (`13.8%`)
  5. `LM Head`: `1.25 ms` (`6.9%`)
  6. `shared+quant`: `1.13 ms` (`6.3%`)
  7. `copy+combine`: `0.27 ms` (`1.5%`)

### Cross-layer megakernel plan for 100% VRAM (`ar_on()`) on RX 6800 (`gfx1030`)

With `Swift IQ3_XXS`, `ar_on() == true` eliminates all per-layer host doorbells and CPU/PCIe waits (`0.00 ms`), so layers 0..39 execute 100% on GPU. This unlocks staged cross-sublayer and cross-layer fusion on top of `hcp::persist_kernel` (`fused_gr.cu`) and `mk_gdn_kernel` (`megakernel_gdn.cu`):

1. **Stage 1 — Fuse `moe_combine` (layer `l`) + `hc0` (`persist_kernel`, layer `l+1`) and `hc1` + `router + device_plan` (lowest risk):**
   - Targets the largest GPU block (`HC + router + plan`: `4.37 ms/window`) plus `copy+combine` (`0.27 ms/window`).
   - Because all `10240/10240` experts reside in VRAM, `device_plan` has no CPU-pool/PCIe branching and can run directly at the tail of `hc1` + router projection/topk.
   - Fusing `moe_combine(l)` with `hc0(l+1)` eliminates the intermediate global `x` write/read and inter-layer dispatch gap.
2. **Stage 2 — Extend `megakernel_gdn.cu` (`mk_gdn_kernel`) to absorb `hc1 + router + device_plan` (and optionally `hc0`):**
   - Targets `GDN` (`4.05 ms/window`) + `plan+bell` (`1.97 ms/window` on GDN layers).
   - `mk_gdn_kernel` already runs persistently across all 30 GDN layers using `grid_sync` (`s_memrealtime` guard). Absorbing `hc1` + `router` at the tail turns the entire GDN attention/recurrence + post-attention HC + MoE routing into a single persistent kernel per GDN layer.
3. **Stage 3 — Two-persistent-kernel sublayer architecture per layer (full RDNA2 megakernel):**
   - Kernel A (persistent): `hc0 + GDN/QSA + hc1 + router + device_plan`.
   - Kernel B (persistent): `MoE VRAM hits + shared+quant + moe_combine` (keeping `native_expert_grouped` / `STRATA_EXP_MODE=9` occupancy and LDS budgets intact on 30 WGPs / 60 SIMDs, avoiding register/LDS spill).
   - Note: `QSA` (`2.49 ms/window`, 10 layers) and `MoE VRAM hits` (`4.11 ms/window`) remain separate from Kernel A/B merging until occupancy/LDS pressure is measured, so `native_down_lds_kernel` and `native_gu_fused_kernel` do not lose wave occupancy.
- **Measured Stage 1 result (`hc1 + router GEMV + route_and_plan_256x8` in `persist_kernel`, reverted):**
  Implemented and A/B tested on `Swift IQ3_XXS` (`decode_prof.py`, `STRATA_VERIFY_PROFILE=1`):
  - `STRATA_HC_ROUTER_FUSE=0` (baseline): `q1 82.3 tok/s` (`GDN plan+bell 1.91 ms`, `QSA plan+bell 0.64 ms`), `q2 104.0 tok/s` (`GDN plan+bell 1.97 ms`, `QSA plan+bell 0.66 ms`).
  - `STRATA_HC_ROUTER_FUSE=1` (fused): `q1 82.1 tok/s` (`GDN plan+bell 1.91 ms`, `QSA plan+bell 0.64 ms`), `q2 103.9 tok/s` (`GDN plan+bell 1.97 ms`, `QSA plan+bell 0.66 ms`), greedy `strata --max-new 256` token-for-token identical.
  - **Takeaway:** inside a captured `hipGraph`, kernel boundaries already cost only ~`2.5 us` (`conv/ab/z/rec/out-proj` are `0.08 ms` each across 30 layers), and `mixed_` (`16-40 KB`) is hot in RDNA2 L2/Infinity Cache. Adding two `grid_sync` barriers inside `persist_kernel` and reducing router GEMV parallelism (`257 -> 64` CTAs) cancels out the saved graph nodes (`0.00 ms` net gain). Reverted to keep the codebase clean. Further decode gains on RX 6800 require reducing VRAM bandwidth (e.g., `HC` `640 MB/window` BF16 -> Q8_0, or `MoE` / `GDN` / `Head` weight streaming), not merging small-activation kernels via `grid_sync`.
- **Measured `STRATA_EXP_MODE=9` tuning for `Swift IQ3_XXS` (`iq_kernels.cu`, bitwise equal):**
  1. Skip `fused_gu` (`mode 8`) for `iq2_s` (`L.gu_type == 22`) at `cap_groups <= 10` (`T=1`), keeping `mode 0` `gu`: `layer 8` & `layer 10` (`iq2_s/iq3_xxs`, `G=8, T=1`) `59.2 -> 52.5 us` (`-11.3%`, bitwise equal).
  2. Specialize `native_down_lds_kernel` with `MAX_NTC = 2` (`STRATA_DOWN_NTC2=1` default for `em0 == 9 && cap_entries <= 32` on formats `16, 17, 18, 21, 22`) to avoid `NTC = 3..4` VGPR pressure / occupancy drop on `T = 2..3`:
     - `native_expert_bench` (`G=8, T=2`, `down`): `iq3_s` `29.7 -> 19.1 us` (`-35.7%`), `iq2_xxs` `17.8 -> 16.2 us` (`-9.0%`), `iq2_xs` `29.3 -> 18.1 us` (`-38.2%`), `iq2_s` `29.5 -> 18.3 us` (`-38.0%`), `iq3_xxs` `29.2 -> 18.3 us` (`-37.3%`), all `bitwise equal`.
     - End-to-end `decode_prof.py` (`STRATA_VERIFY_PROFILE=1`):
       - `warmup`: `83.2 -> 84.4 tok/s` (`18.05 ms/window`)
       - `q1`: `82.2 -> 83.2 tok/s` (`VRAM hits` `2.57+0.91 = 3.48 -> 2.39+0.85 = 3.24 ms`, total GPU `16.52 -> 16.29 ms/window`)
       - `q2`: `103.9 -> 105.5 tok/s` (`VRAM hits` `3.03+1.10 = 4.13 -> 2.83+1.03 = 3.86 ms`, `-0.27 ms/window` / `-6.5%`, total GPU `18.00 -> 17.73 ms/window`).
- **Upstream `#9510` (`STRATA_IQ_W32` wave32 IQ2/IQ3 decode variants on `gfx1030`, `iq_kernels.cu` + `hip_backend.cmake`):**
  Ported from `upstream/main` (`20a500baf` + `5fdf49b58`) on top of `MAX_NTC=2`:
  - `native_expert_bench` (`G=8, T=2`, `mode 9` vs `mode 0`, all `bitwise equal`):
    - `layer 0` (`iq2_xxs/iq3_s`): `49.7 -> 38.6 us` (`gu 29.4 -> 19.9 us`, `down 19.1 -> 17.2 us`)
    - `layer 2` (`iq2_xxs/iq2_xs`): `49.0 -> 38.6 us` (`gu 29.4 -> 20.0 us`, `down 18.1 -> 17.4 us`)
    - `layer 3` (`iq2_s/iq2_s`): `52.5 -> 43.0 us` (`gu 32.8 -> 24.0 us`, `down 18.3 -> 17.8 us`)
    - `layer 8` (`iq2_s/iq3_xxs`): `51.9 -> 40.9 us` (`gu 32.8 -> 23.9 us`, `down 18.3 -> 15.7 us`)
  - End-to-end `decode_prof.py` (`STRATA_VERIFY_PROFILE=1`):
    - `warmup`: `84.4 -> 85.2 tok/s` (`17.88 ms/window`)
    - `q1`: `83.2 -> 84.1 tok/s` (`VRAM hits` `3.24 -> 3.05 ms`, total GPU `16.29 -> 16.09 ms/window`, total `17.70 ms/window`)
    - `q2`: `105.5 -> 107.0 tok/s` (`VRAM hits` `3.86 -> 3.59 ms`, total GPU `17.73 -> 17.45 ms/window`, total `19.14 ms/window`).
  - **Tested and not kept** (slower on `Swift IQ3_XXS` / `gfx1030`):
    - Upstream `#9686` (`STRATA_HIP_MMVQ_IL=1`): `q1 75.7 tok/s`, `q2 100.5 tok/s` (`stage` jumped `0.16 -> 1.18 ms/window`); reverted `native_mmvq.cu`.
    - `STRATA_B6_MMVQ_ROWS=1` + `STRATA_Q80_ROWS1=1` + `STRATA_SIDE_MIXER=2` (from `#9688` `STRATA_RDNA2_PERF`): `q1 76.6 tok/s`, `q2 100.6 tok/s` (`verify` `16.90 -> 17.69 ms/window`); not added to config.
- **Additional A/B checks on `Swift IQ3_XXS` (kept opt-off / reverted):**
  - `STRATA_HC_Q8=1` (disables `STRATA_HC_PERSIST=1`, falls back to 3-kernel `fused_gr_read_multi`): `warmup 81.9 tok/s`, `q1 83.1 tok/s` (`16.96 ms/window` GPU), `q2 100.0 tok/s` (`18.26 ms/window` GPU vs `17.45–18.00 ms` with `HC_PERSIST=1`); not enabled.
  - `MAX_NTC=2` in `native_gu_fused_kernel` (`STRATA_GU_NTC2=1` vs `0` in `native_expert_bench`, `G=8, T=2`): neutral (`0.0–0.2 us`, `gu` keeps `res` in LDS rather than VGPRs); reverted.
- **MTP speculation depth (`qwen4_mtp_spec`) A/B on `Swift IQ3_XXS` (`8bf4a23dc`):**
  - `qwen4_mtp_spec=2`: `warmup 74.00`, `q1 78.00`, `q2 101.70 tok/s`.
  - `qwen4_mtp_spec=3` (kept): `warmup 85.00`, `q1 84.10`, `q2 107.00 tok/s` (live server verification: `warmup 85.80`, `q1 83.90`, `q2 107.10 tok/s`).
  - `qwen4_mtp_spec=4`: `warmup 83.10`, `q1 83.00`, `q2 104.90 tok/s`.
