# Mistral 5 Nano GSQ-RCO on AMD Radeon RX 6800 (`gfx1030`)

This note documents the opt-in HIP/RDNA2 optimization series for running
`NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_XXS.gguf` (39 GiB) on a single
16 GiB RX 6800 with 31.2 GiB system RAM and a 128K context (`--ctx 131072`).
Every number below comes from a log or microbenchmark run on this machine.

Branch: `rx6800/mistral5-nano-gsq-rco` (originally `mistral-gsq-rco-rx6800`
from `b931c3063`; merged with `upstream/main` `v0.2.44` at `9d4c32add`). See
the `2026-12-28` session at the bottom for the latest `v0.2.44 + ROCm 10.2.0`
numbers (`1,260–1,403 t/s` pp up to `127K`, `61.8–62.0 t/s` decode). All new
behaviors are behind opt-in environment flags; the default path stays unchanged.

## Hardware and Model

- **GPU:** AMD Radeon RX 6800 16 GiB (`gfx1030`, RDNA2, 30 WGPs / 60 CUs,
  512 GB/s VRAM, 128 MiB Infinity Cache, no WMMA, no native BF16 tensor
  cores; pinned H2D probe ~25.3–26.7 GB/s).
- **CPU:** AMD Ryzen 7 3700X (8 cores / 16 threads, AVX2 + FMA + F16C).
- **RAM:** 31.2 GiB total, `Swap: 0B` (disabled). TTM pinned limit
  `pages_limit = 4094437` (15.62 GiB).
- **Storage:** `/mnt/nvme` is a Samsung SSD 970 EVO 500GB NVMe (`3.1 GB/s`
  sequential `O_DIRECT`, `3.53–3.56 GB/s` 8-thread 1.5 MiB `O_DIRECT`).
  `/` is a USB SSD (`TOSHIBA-TR200`, ~294 MB free). `/tmp` is `tmpfs`.
- **Toolchain:** ROCm Clang 22 (`/usr/lib64/rocm/llvm/bin/clang++`),
  `cmake --build ... --target ncx -j4`.
- **Model layout:** 40 blocks, 32 GDP layers (`w_in` `Q8_0` split_in=true,
  `wo` `Q8_0`), 8 DSA layers (`ATT_HEADS=16`, `ATT_HD=256`, `IDX_HEADS=4`,
  `IDX_HD=128`, `DSA_TOPK=2048`), 4 Dense FFN (`12288x3072`: `Q6_K`×3,
  `Q8_0`×1), 28 MoE layers × 512 experts (33.98 GiB packed experts):
  - `W1`: `MXFP4` (21), `IQ3_XXS` (6), `IQ3_S` (1).
  - `W2`: `Q2_K` (9), `IQ3_XXS` (9), `IQ1_M` (6), `IQ2_XXS` (3), `IQ2_XS` (1).

## Benchmark Configuration

All headline runs use `strata-nemochonk bench` with:
- `--ctx 131072 --cpu-experts 8 --ram-gib 14 --vram-gib 15.3`
- `NCX_RAM_KEEP_GIB=4 NCX_PAGEABLE_RAM_GIB=6 NCX_PP_CHUNK=4096`
- `NCX_CPU_MAX_PINNED=10 NCX_CPU_MAX_PAGEABLE=10 NCX_PROMO_BUDGET=1 NCX_CPU_ADMIT=6`
- Prompts: `build-nemochonk-gsq/bench-prompts.json`, `M=16384` (`S=4` chunks of
  4096 tokens), `--gen 0`.
- VRAM plan: 14.93 GiB planned / 15.30 GiB ready / 15.58 GiB during prefill
  (`4406` hot expert slots + `128` scratch slots; `1063` hot slots borrowed
  for the `2.11 GiB` prefill arena and restored in `pp_end()`).
- Off-card experts uploaded per 16K prefill: `27.56 GiB` (`10993` copies across
  `129` staging groups, `96` slots per half).

`Pure GPU (lm-prof)` is the sum of `[lm-prof]` CUDA/HIP event timers (excludes
`pp_end()` restore and uninstrumented host stalls). `Clean Wall` is the
unprofiled `[bench] prefill 16384 tokens` wall time **including** `pp_end()`
restore of the `1063` borrowed slots.

## 16K Prefill Optimization Progression (`--ctx 131072`)

| Build | Commit / Flags | Load | Pure GPU (`lm-prof`) | Clean Wall (incl. restore) |
|---|---|---:|---:|---:|
| `p1` (BF16 baseline) | `9b18ab31d` (GSQ-RCO HIP/AVX2 + `Q2_K` grp + `GDP_FULL_SOLVE` + `PPReadPool`) | 37.4–46.6 s | 42.12 s (`389 tok/s`, `2.571 ms/tok`) | 61.74 s (`265.4 tok/s`) |
| `f16` | `NCX_R2_F16_GEMM=1` (`hipblasGemmEx` FP16 + FP32 acc) | 37.2–38.7 s | 26.19 s (`625.8 tok/s`, `1.598 ms/tok`) | 30.13 s (`543.8 tok/s`, profiled) / 50.60 s (`323.8 tok/s`) |
| `p3` | Compact active-only `k_expert_act_q8_grp_hip` + direct `Q->FP16` | 25.0 s | 25.00 s (`655.4 tok/s`, `1.526 ms/tok`) | 46.03 s (`356.0 tok/s`, w/ `KEEP_CACHE`, dropped) |
| `p4` | `NCX_GDP_WY_R2=1` (v5 block-inv) + `NCX_R2_SB=1` (`MXFP4`/`Q2_K`/`IQ1_M`) | 41.5 s | 18.09 s (`905.7 tok/s`, `1.104 ms/tok`) | 25.59 s (`640.3 tok/s`, profiled) |
| `p5` | `a2723bb7d`: `WY-R2-v6` (`P=AQ@M`, f16 `sM`, 28 VGPRs) + `IQ3_XXS`/`IQ2_XXS` sb kernels | 43.9 s | 17.66 s (`928 tok/s`, `1.078 ms/tok`) | 64.00 / 58.68 / 24.71 s (`256 / 279 / 663 tok/s`) |
| `p6` | `33bb956aa`: `NCX_DIRECT_IO=1` (`O_DIRECT` pack reads) | 17.7 s | 16.80 s (`975 tok/s`, `1.025 ms/tok`) | 19.51 / 19.46 / 19.49 s (`840–842 tok/s`) |
| `p7` | `188254f18`: `rocBLAS` `K=12288` split-2 + `NCX_R2_DSA=1` (`fdot2` idx + MQA) | 16.4 s | 14.07 s (`1,164.5 tok/s`, `0.859 ms/tok`) | 16.99 / 17.00 s (`964 tok/s`) |
| `p8` | `4ce1f3375`: Fused strided GDP `split_in` FP16 GEMM (skips `k_pack_6_bf16`) | 16.3 s | 13.94 s (`1,175.3 tok/s`, `0.851 ms/tok`) | 16.88 / 16.88 s (`970.4 tok/s`) |
| `p10` | `NCX_R2_MOE_F16=1`: `B=8` batched FP16 NN MoE (`M_CAP=1024`) + coalesced `R_TILE=32` `W_T` | 21.3 s | 12.04 s (`1,360.8 tok/s`, `0.735 ms/tok`) | 14.85 / 14.61 s (`1,103.2 / 1,121.8 tok/s`) |
| `p10b` | Adaptive `(B, M)` (`1×8192`, `2×4096`, `4×2048`, `8×640`), `ovf` `-91%` (`869→79`) | 21.3 s | 11.74 s (`1,395.6 tok/s`, `0.717 ms/tok`) | 14.77 / 14.58 s (`1,109.4 / 1,123.9 tok/s`) |
| **`p11`** | **`NCX_PP_BG=1`**: background prefetcher thread for `issue_stg()` | **16.4 s** | **13.02 s** (incl. `1.07 s` real `B2_wait_cp`) | **13.47 / 13.28 s (`1,216.6 / 1,233.9 tok/s`)** |
| `p11` (`PAGEABLE=8`) | Same as `p11` with `NCX_PAGEABLE_RAM_GIB=8` (`28.02 GiB` RSS) | 28.5 s | — | 13.50 / 13.12 s (`1,213.4 / 1,248.8 tok/s`) |
| *GPU ceiling* | `p10b` with `NCX_PP_NOCOPY=1` (skips staging reads/copies) | 21.4 s | — | **11.45 s (`1,431.4 tok/s`); `10.68 s` (`1,534.1 tok/s`) pre-restore** |

Total improvement on clean 16K prefill wall time: **`61.74 s → 13.28 s` (`4.65×` faster, `265.4 → 1,233.9 tok/s`)**.
Total improvement on load time: **`37.4–46.6 s → 16.4 s`**.

Note on `PAGEABLE=8` vs `PAGEABLE=6`: `NCX_PAGEABLE_RAM_GIB=8` saved only
`0.16 s` on the warm pass (`13.28 → 13.12 s`) while increasing load time from
`16.4 s` to `28.5 s` and pushing RSS from `26.95 GiB` to `28.02 GiB` (leaving
less headroom on 31.2 GiB RAM). `start.sh` keeps `NCX_PAGEABLE_RAM_GIB=6`.

## Phase Breakdowns (`M=16384`, `S=4`, `--ctx 131072`)

### `p11` (`lm-prof`, `ctx128k-p11-prof.log`)
- Total: `13.02 s` (`0.795 ms/tok`)
  - `dense+mix`: `0.132 ms/tok` (`16.7%`, `~2.16 s`)
  - `B1_mix+rtr`: `0.271 ms/tok` (`34.1%`, `~4.44 s`)
  - `B2_res_exp`: `0.064 ms/tok` (`8.1%`, `~1.05 s`)
  - `B2_wait_cp`: `0.065 ms/tok` (`8.2%`, `~1.07 s`) — previously hidden outside `lm-prof`
  - `B2_stg_exp`: `0.182 ms/tok` (`22.8%`, `~2.98 s`)
  - `B3_up+sh`: `0.080 ms/tok` (`10.1%`, `~1.31 s`)
- `pp_end()` restore: `781 ms` in `lm-prof` (`1,320 ms` in clean because
  `pp_end()` starts `t0` before `cudaStreamSynchronize(st)` drains the last
  ~540 ms of in-flight GPU work).

### `p8` mixer sub-profile (`mix-prof`, `ctx128k-p8-prof.log`)
- `rtr+dn`: `544.6 ms`
- `gdp`: `3,848.4 ms`
- `gdp_wo`: `287.1 ms`
- `dsa`: `1,207.2 ms` (`idx=204.3`, `topk=47.7`, `mqa=751.1 ms` in `p7`)
- `dsa_wo`: `159.0 ms`
- `dffn`: `484.1 ms` (down from `1,535.9 ms` before `K=12288` split-2)

### `p10` vs `p10b` MoE FP16 sub-profile (`calls=112` of `157`, `NCX_MOEF16_PROF=1`)
- `p10` (`B=8, M_CAP=1024`): `batches=1996, ovf=869, eff=79.0%`,
  `grp=18.5 w1d=170.0 gat=42.4 w1g=1552.0 act=94.5 w2d=160.5 w2g=1574.5 sct=87.0 (sum=3699.5 ms)`
- `p10b` (adaptive `B/M`): `batches=1572, ovf=79 (-91%), eff=76.0%`,
  `grp=18.5 w1d=136.2 gat=40.1 w1g=1447.4 act=89.7 w2d=130.1 w2g=1499.5 sct=84.2 (sum=3445.6 ms)`
- Coalesced `R_TILE=32` `k_dec_wT_f16_batch` (`sT[32][256]`, 64 B sector writes)
  cut `W2_T` transpose decode from `~408 ms` (earlier `R_TILE=8` proto) to
  `130.1 ms` across the first 112 calls.

## Key Findings & Microbenchmarks

### 1. `rocBLAS` `gfx1030` `K=12288` and `W2 TN` Cliffs
- `dffn_w2` (`M=4096, N=3072, K=12288`, `TN`): `79.77 ms` (`3.88 TF/s`).
  Splitting `K` into `2 × 6144` drops it to `12.53 ms` (`24.68 TF/s`, **6.37×**).
- `W2 TN` (`N=768, K=4096`): hits a severe `rocBLAS` slowdown
  (`1.65–2.05 TF/s`). Transposing `W2` to `[K, N]` and calling `OP_N, OP_N`
  with `HIPBLAS_COMPUTE_32F` restores **23.1–28.8 TF/s**.

### 2. Measured `rocBLAS` Batched FP16 `NN` Sweep (`p10_sweep`, `p10b_sweep`, RX 6800)
Selected sweet spots used by `pick_m_r2()` in `ncx_moe_f16_r2.cuh`:

| Config | `W1_NN` (`N=4096, K=768`) | `W2_NN` (`N=768, K=4096`) | Notes |
|---|---:|---:|---|
| `B=8, M=128` | `0.297 ms` (`21.71 TF/s`) | `0.551 ms` (`11.69 TF/s`) | Small batch tier |
| `B=8, M=256` | `0.517 ms` (`24.92 TF/s`) | `0.787 ms` (`16.37 TF/s`) | Avoided (`M=320` is faster!) |
| `B=8, M=320` | `0.672 ms` (`23.97 TF/s`) | `0.698 ms` (`23.06 TF/s`) | Beats `M=256` on `W2` |
| `B=8, M=384` | `0.678 ms` (`28.51 TF/s`) | `0.872 ms` (`22.17 TF/s`) | `+6 us` vs `M=320` on `W1` |
| `B=8, M=512` | `0.914 ms` (`28.19 TF/s`) | `1.097 ms` (`23.49 TF/s`) | `86 MiB` scratch |
| `B=8, M=640` | `1.349 ms` (`23.87 TF/s`) | `1.268 ms` (`25.41 TF/s`) | `95.5 MiB` scratch |
| `B=8, M=1024` | `1.795 ms` (`28.72 TF/s`) | `2.049 ms` (`25.16 TF/s`) | `124 MiB` (near Infinity Cache edge) |
| `B=4, M=1024` | `0.861 ms` (`29.91 TF/s`) | `1.056 ms` (`24.40 TF/s`) | Beats `B=8, M=1024` on `W1` |
| `B=4, M=1536` | `1.272 ms` (`30.38 TF/s`) | `1.340 ms` (`28.84 TF/s`) | Peak `W2` throughput |
| `B=4, M=1792` | `1.467 ms` (`30.74 TF/s`) | `1.580 ms` (`28.55 TF/s`) | Peak `W1` throughput |
| `B=4, M=2048` | `1.684 ms` (`30.61 TF/s`) | `1.832 ms` (`28.13 TF/s`) | `100 MiB` scratch |
| `B=2, M=2560` | `1.083 ms` (`29.76 TF/s`) | `1.117 ms` (`28.83 TF/s`) | `<= 88 MiB` scratch |
| `B=2, M=4096` | `1.782 ms` (`28.93 TF/s`) | `1.911 ms` (`26.97 TF/s`) | `88 MiB` scratch |
| `B=1, M=8192` | `1.789 ms` (`28.81 TF/s`) | `1.826 ms` (`28.23 TF/s`) | `82 MiB` scratch |

Adaptive `(B_cap, M_cap)` keeps peak working scratch at `<= 100 MiB`, comfortably
inside the RX 6800's 128 MiB Infinity Cache, and reuses the existing 128 MiB
`nc_r2_f16` scratch (0 extra VRAM).

### 3. `O_DIRECT` Storage Stall & Background Prefetcher (`NCX_PP_BG=1`)
- Buffered page-cache reads caused severe reclaim thrashing on 31.2 GiB RAM
  (up to `18.36 s` stalls in `pp_end()` and `24.7–64.0 s` variance in `p5`).
- `NCX_DIRECT_IO=1` raised 8-thread 1.5 MiB cold reads on the 970 EVO from
  `1.65 GB/s` to `3.56 GB/s`, stabilizing `p6` at `19.46–19.51 s`.
- After `p10b` sped up GPU compute to `10.68 s`, `NCX_PP_NOCOPY=1` exposed a
  **`3.14 s` gap** (`13.82 - 10.68 s`) caused by synchronous
  `fetch_experts_batch()` running on the main thread inside `issue_stg()`
  (completely untimed by `lm-prof`).
- Moving `issue_stg()` to a 1-thread background prefetcher (`NCX_PP_BG=1`)
  dropped clean wall time from `14.58 s` to **`13.28 s` (`-1.30 s`)** and made
  the remaining `1.07 s` real NVMe/DMA wait visible in `lm-prof` as `B2_wait_cp`.

### 4. Parity & Correctness Checks (Passed)
- `WY-R2-v6` GDP scan: `cos=0.99999902`, `max_abs=0.000122`, 28 VGPRs, 0 spills.
- `MXFP4 blk32`, `Q2_K sb16`, `IQ1_M sb16`, `IQ3_XXS blk32/sb16`, `IQ2_XXS sb16`: 0 mismatches.
- `k_idx_r2_fdot2_2q` (`IDX_HEADS=4`, 32Q×64K): `cos=1.00000000`, 0 spills, **3.35×** (`5.58 → 1.67 ms`).
- `k_mqa_prefill_whole_row_r2`: `cos=1.00000000`, **1.92×** (`40.94 → 21.29 ms`).
- `p10` vs `p8` end-to-end 4096-token greedy parity (`NCX_R2_MOE_F16=1` vs `0`,
  all 28 MoE layers and all 7 codecs): **exact match (`gen: 1115 == 1115`)**.
  (Note: at `M=4096`, `p10` was `6.253 s` vs `p8` `5.975 s` due to small-`M`
  decode overhead; `p10`/`p10b` win decisively at `M=16384`.)

## Disproven / Abandoned Experiments (Do Not Retry)

- `NCX_RR_LAYERS=1` with `mmap` `HOME_PACK` decode: regressed live decode to
  `19.79 tok/s` (`p99=467.7 ms`, `max=755.4 ms`) and warm repeat to
  `13.75 tok/s` (`p90=175.8 ms`, `p99=576.0 ms`, `max=842.1 ms`, `42` spikes
  `>80 ms`), drove **`MAJFLT=204,741`** (`RSS=28.98 GiB` / `31.2 GiB`), and
  slowed `pp_end()` restore from `759 ms` to `2,029 ms`. Root cause:
  `ncx_main.cu:4424` reads `HOME_PACK` decode misses via `mmap`
  (`pack.map + x.off`), not `O_DIRECT`; scattering cold experts across all
  28 layers amplified page faults and kernel direct-reclaim stalls. Removed
  from `start.sh` and `start-lan.sh`.
- `NCX_KEEP_CACHE=1`: slowed `restore` (`638 ms → 5.36 s`) and warm wall
  (`30.13 → 46.03 s`).
- `W1 GM=16 RW=2` + W2 per-lane zero skip: regressed `B2` by `-3.1%`.
- `W1 MXFP4` 2-pass / `UNR=2,8` / `LB=4` / `RW=4`: flat at `1.94 ms`
  (`441 GB/s`, 86% of weight BW).
- `W1 MXFP4` register-resident `w_all[3][RW][8]`: regressed (`3.79 → 4.23 ms`
  RW=2, `7.47 ms` RW=1) because VGPRs jumped `57 → 110`.
- `W2 TN` FP16 GEMM: hits `rocBLAS` bug (`1.65–2.05 TF/s`); always use `NN`
  with transposed `W2_T`.
- `HIPBLAS_COMPUTE_16F` with float alpha/beta: unsupported; with `__half`
  alpha/beta, slower than `COMPUTE_32F` on `W2 NN` (`12.32` vs `23.98 TF/s`).

## Opt-in Environment Flags (`start.sh`)

```sh
export NCX_RAM_KEEP_GIB=4
export NCX_PAGEABLE_RAM_GIB=6
export NCX_PP_CHUNK=4096
export NCX_GDP_FULL_SOLVE=1
export NCX_GDP_WY_R2=1
export NCX_R2_SB=1
export NCX_R2_DSA=1
export NCX_R2_F16_GEMM=1
export NCX_R2_MOE_F16=1
export NCX_DIRECT_IO=1
export NCX_PP_BG=1
export NCX_SERVE_SUPER=1
export NCX_CPU_MAX_PINNED=10
export NCX_CPU_MAX_PAGEABLE=10
export NCX_PROMO_BUDGET=1
export NCX_CPU_ADMIT=6
```

Diagnostic flags (off by default): `NCX_LM_PROF=1`, `NCX_MIX_PROF=1`,
`NCX_MOEF16_PROF=1`, `NCX_B2_SUBPROF=1`, `NCX_DSA_SUBPROF=1`, `NCX_PP_NOCOPY=1`.

## Reproduction Command

```sh
/home/user/repos/Strata/build-nemochonk-gsq/strata-nemochonk bench \
  --model /mnt/nvme/gguf/NemoChonk-Nano-95B-A7B/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_XXS.gguf \
  --ctx 131072 --cpu-experts 8 --ram-gib 14 --vram-gib 15.3 \
  --prompts /home/user/repos/Strata/build-nemochonk-gsq/bench-prompts.json \
  --ids 16384,16384 --gen 0
```

## Recommended Sampling & Reasoning Parameters

From the official **Mistral 5 Nano Preview (`mistralai/NemoChonk-Nano-95B-A7B-Preview`)**
model card and verified against Strata's `serve/nemochonk_kind.py`:

| Parameter | Recommended | Notes |
|---|---:|---|
| `temperature` | `1.0` | Same across all `reasoning_effort` levels. `0` switches to greedy decode. |
| `top_p` | `1.0` | Keep unrestricted; filtering is done with `min_p`. |
| `min_p` | `0.005` | Pass explicitly on clients/servers that do not default to it. |
| `top_k` | `0` (off) | Not restricted by the model card. |
| `repetition_penalty` / `frequency_penalty` / `presence_penalty` | **Do not use** | Crushes structural tokens (`[INST]`, `[THINK]`, `[TOOL_CALLS]`). Strata refuses penalties with HTTP 400. |
| `reasoning_effort` | `high` (default) | Options in `chat_template.jinja`: `low`, `high`, `max` (or `none` in `strata.json` to skip thinking). |

Strata's `serve/server.py` automatically applies `temperature=1.0`, `top_p=1.0`,
and `min_p=0.005` to requests that omit sampling parameters.

### LAN Test Profile (`0.0.0.0:8080`, no API key)

- Keep `build-nemochonk-gsq/start.sh` bound to `127.0.0.1:8091` for normal use.
- For trusted-LAN testing, use `build-nemochonk-gsq/start-lan.sh`, which passes
  `--host 0.0.0.0 --port 8080 --no-api-key` with the full `p11` env flags
  (including `NCX_SERVE_SUPER=1`).
- Warning: `--host 0.0.0.0 --no-api-key` exposes the server without
  authentication; do not expose port `8080` to the public internet.

## `--serve` Fixes Found in Live Pi Agent Session

1. **Missing GPU temp / VRAM in the dashboard:**
   - `strata.json` lacked `"backend": "hip"`, and `ncx_serve.inc` hardcoded
     `backend=cuda` on its `INFO` line even on HIP builds.
   - `serve/server.py` uses `backend == "hip"` to select `_Amd(0)` (Linux
     `amdgpu` sysfs + `hwmon`) instead of `_Nvml(0)`.
   - Fixed by adding `"backend": "hip"` to `strata.json` and emitting
     `backend=hip` under `#if defined(STRATA_USE_HIP)` in `ncx_serve.inc`.
2. **~700 tok/s prefill and 4× excessive SSD reads in `--serve`:**
   - Live `engine.log` showed a `16,384`-token Pi agent prompt uploading
     **`114.55 GiB` (`45,689` expert copies)** in `26.22 s` (`625 tok/s`)
     instead of `27.56 GiB` (`10,993` copies).
   - Cause: `ncx_serve.inc` sliced prompts at `4096`-token checkpoint
     boundaries (`to4k`) and called `e.forward(4096)` 4 times, even though
     `e.pp_begin()` had already allocated a `super=16384` arena. Each call
     re-staged all off-card experts.
   - Fix: opt-in **`NCX_SERVE_SUPER=1`** in `ncx_serve.inc` calls
     `e.prefill_super()` directly with up to `std::max(e.pp_T, e.pp_super_T)`
     tokens (keeping end-of-prompt, `pre_tail`, and super-batch checkpoints).
   - Decode speed observed in the same live session: **~30 tok/s**.

## Remaining Bottlenecks & New Targets (`M=16384`, `S=4`, `--ctx 131072`)

Current `p11` baseline: **`13.28 s` clean wall (`1,233.9 tok/s`)**, **`12.52 s`
pre-restore (`1,308.6 tok/s`)**, **`10.68 s` pure GPU ceiling (`1,534.1 tok/s`,
`NCX_PP_NOCOPY=1`)**, `16.4 s` load.

| Bottleneck | Measured (`p11` / `p8`) | Root Cause | Concrete Target |
|---|---:|---|---|
| **1. GDP prefill** (`32` layers) | `3,848 ms` (`36%` of pure GPU) | `conv1d` / prep / `C=16` WY scan overhead | **`~2.5–3.0 s`** (`-0.85 to -1.35 s`) via vectorized `conv1d`, fused `D+B` concat, or `C=32` WY scan |
| **2. MoE FP16 `NN` GEMM + padding** (`28` layers) | `4,030 ms` `B2` (`~3.3 s` `w1g+w2g` vs `~1.95 s` peak) | `eff=76.0%` (`24%` padding waste) and `B=8` sub-optimal shapes for `M=320..640` | **`~2.7–3.1 s`** (`-0.9 to -1.3 s`) via tighter bucketing, preferring `B=4` where faster, and checking `W1_NN`/`W2_NN` tile cliffs |
| **3. Cold NVMe burst wait (`B2_wait_cp`)** | `1.07 s` (`lm-prof`) / `~1.84 s` (unprofiled) | `ncx_pack.cpp:855` sets uniform `p_hit = 1/NEXP` for GGUF, so `NCX_SORT_DENSITY=1` concentrates all `~5.52 GiB` of cold NVMe experts into the largest `IQ3_XXS`/`IQ3_S` layers (causing ~84 ms NVMe bursts on those layers during prefill and up to 10/10 cold misses/layer during decode) | **`~0.0–0.4 s`** (`-0.7 to -1.4 s`) via `NCX_RR_LAYERS=1` (scatters non-VRAM experts uniformly across layers and staging groups) and/or 3-deep staging |
| **4. DSA sparse attention** (`8` layers) | `1,207 ms` (`mqa=751 ms`, `idx=204 ms`, `topk=48 ms`) | `mqa` scales with context length up to 128K | **`~0.75–0.90 s`** at 16K (`-0.3 to -0.45 s`) via deeper `mqa` tiling / `f16` KV staging |
| **5. `pp_end()` restore** | `781 ms` (`1,320 ms` incl. trailing `st` sync) | Restores `1,063` borrowed hot slots (`2.11 GiB`) sequentially after `prefill_super()` | **`~300–500 ms`** (`-0.3 to -0.5 s`) by restoring only overwritten slots / overlapping last layer |
| **6. `B3` up + shared + `dffn` + `rtr`** | `~2.34 s` combined (`B3=1.31 s`, `rtr=0.54 s`, `dffn=0.48 s`) | Mostly near `rocBLAS` FP16 peak (`~24–28 TF/s`) | Low-priority (`~0.1–0.2 s` headroom) |

### Overall Targets (RX 6800, 16K prefill @ 128K ctx)
- **Next milestone (short term — `NCX_RR_LAYERS=1` + 3-deep staging + tighter MoE `B=4`):**
  - Pure GPU: **`~10.0 s` (`~1,640 tok/s`)**
  - Clean wall (incl. restore): **`~10.8–11.5 s` (`~1,425–1,515 tok/s`)**
- **Stretch target (with GDP + DSA improvements):**
  - Pure GPU: **`~8.0–8.5 s` (`~1,930–2,050 tok/s`)**
  - Clean wall (incl. restore): **`~8.8–9.5 s` (`~1,725–1,860 tok/s`)**

### Not Yet Tested / Not Run
- `NCX_SERVE_SUPER=1` single-16K-request confirmation (saw `55.13 GiB` = 2×
  batches in `27.51 s` on an unlogged-length prompt, `27.09 GiB` on 4,159 tok,
  `26.33 GiB` on 2,404 tok).
- `32K` / `64K` / `128K` full prompt scaling runs.
- CUDA and SYCL builds (all new code is guarded by `#if defined(STRATA_USE_HIP)`).

*Note:* `ram_order` in `ncx_main.cu:2800-2809` already places non-VRAM experts
ahead of VRAM-resident experts, so only `~5.52 GiB` of the `33.98 GiB` model is
cold on NVMe (`8.46` VRAM + `14.00` pinned + `6.00` pageable = `28.46 GiB`).

## Cold expert cache for CPU decode

Set `NCX_DECODE_PACK_CACHE_MIB=768` to try the cache on Linux HIP with
a GGUF model and CPU experts enabled. The value caps the slab memory in
MiB. Leave it unset or set it to zero to use the mapped pack.
On a miss, the existing pack reader fills a reusable slab with both
expert projections. CPU jobs that route to the same expert share the
slab. Reads can run in parallel using the prefill read pool.
`NCX_DIRECT_IO=1` uses direct reads when the filesystem supports them.

### RX 6800 comparison on 2026-12-24

The same local HIP build based on `01a985fa3` ran with the cache off,
on, on, then off. Each run started a fresh engine and sent four
256-token greedy requests, alternating two synthetic 4,096-token
prompts with prefix caching disabled. The prompts were the first and
second 4,096-token blocks of the second entry in
`build-nemochonk-gsq/bench-prompts.json`. All requests generated 256
tokens and reused zero prompt tokens. Runs used the 128K context,
`--ram-gib 14`, `--vram-gib 15.3`, eight CPU workers and the launch
flags listed above. Layer scattering and drafting were off.

| Run | Cache | Decode tok/s by reply | Decode tok/s overall | p99 token gap by reply (ms) | Major faults during decode |
| --- | --- | --- | ---: | --- | ---: |
| 1 | Off | 21.67 / 16.82 / 30.27 / 30.66 | 23.36 | 671 / 782 / 45 / 54 | 126,630 |
| 2 | 768 MiB | 29.52 / 29.98 / 30.80 / 29.95 | 30.06 | 58 / 44 / 45 / 47 | 0 |
| 3 | 768 MiB | 30.18 / 29.84 / 30.83 / 29.91 | 30.19 | 56 / 50 / 46 / 49 | 0 |
| 4 | Off | 12.19 / 15.14 / 29.99 / 30.54 | 18.68 | 1,332 / 878 / 50 / 55 | 173,558 |

Across both repeats, total generated tokens divided by total decode
time rose from 20.76 to 30.12 tok/s. Gaps over 80 ms fell from 68
to 9. The first decode step also restores the prefill pool, which
took about 550 ms per request in both modes. Decode-phase reads
increased from 19.45 to 27.14 GiB across eight replies. Median
reported prefill time was 5.31 s off and 5.27 s on. The cache
improved the slow replies. Warm replies reached about 30 tok/s in
both modes.

One expert per MoE layer passed a bitwise comparison of the two
weight matrices and the AVX2 output, using packed reads and the
original mapped pointers. Greedy continuations varied between
repeats even at the same cache setting. Both settings produced the
same set of continuations for each prompt across this comparison.

Two follow-up replies with `NCX_EARLY=1` and the cache enabled reached
30.13 and 29.96 tok/s. With promotion disabled, the cache-off replies
reached 12.67 and 26.98 tok/s and the cache-on replies reached 28.64 and
29.48 tok/s. Keep the existing early-launch and promotion settings for
this cache configuration.

## Reusing CPU cache slabs for VRAM promotion

A separate HIP build tried staging promotions from the CPU decode cache
when the expert's original home was on disk. A diagnostic run found nine
eligible promotions totaling 24.19 MiB across two 256-token replies.
Issuing those nine uploads took 14.75 ms, including the disk reads.
With reuse enabled, eight eligible promotions totaling 21.45 MiB
were issued in 5.96 ms across two replies.

A clean off/on/on/off run used the same two 4,096-token prompts, 128K
context and 768 MiB cache. Each engine served three 256-token replies.
For replies after the first in each process, the median rate after the
first token gap was 31.02 tok/s off and 32.24 tok/s on. The first
off run reached 32.23 and 32.29 tok/s on those replies. The slow
replies in the second off run drove the difference between medians.
Process reads totaled 20.40 GiB off and 21.27 GiB on across six
replies each. The small number of eligible uploads did not explain
the gap between runs, so the change was dropped.

### Decode profile after 512 prompt tokens

In a diagnostic 256-token decode with the 768 MiB cache, the 128K
configuration reached 31.93 tok/s at depth 512. The profiling run
used `NCX_PROF=1` and `NCX_HT=1`. The compute-stream interval
ending at expert combine took 14.31 ms/token out of a 29.62 ms/token
event timeline. This interval includes the host join on CPU experts
before combine. GDP input projection took 5.49 ms/token, and the
GPU routed W1 and W2 intervals totaled 2.67 ms/token. These event
intervals can include waits. The final host timing reported 424 µs
per MoE layer for router wait and classification, then 532 µs for
the phase containing the CPU join. These host and GPU timings overlap.

### Skipping redundant promotion scans

Promotion candidates are ranked by heat per byte. A candidate of the
same size and lower heat cannot beat the same victim once a hotter
candidate has been rejected, so a separate build skipped the second
victim search until a promotion changed the pool. A clean off/on/on/off
run sent two 256-token requests per engine using the same 4,096-token
prompts and 768 MiB cache. On the second request of each process, the
rate after the first token gap was 31.18 and 31.80 tok/s off, and 32.21
and 32.03 tok/s on. The first off run also had a 5.53 s token gap on
its first request. The warm difference was small compared with the
variation across runs, so the scan change was dropped.

Two small CPU worker trials used the same requests. With
`NCX_CPU_ITEMS=2`, the rate after the first token gap was 32.30
and 31.85 tok/s. With `NCX_CPU_SPIN_US=600`, it was 32.44 and
32.27 tok/s. Both overlapped the control runs. Across the four
trials the first token gap was 594–632 ms.

## Non-speculative Decode Roofline (RX 6800 + Ryzen 7 3700X)

Average packed expert size: `33.98 GiB / (28 × 512) = 2.43 MiB (2.545 MB)`.
Each token activates `280` experts (`712.6 MB`) plus `3.96 GiB (4.25 GB)` trunk.
At `~36%` VRAM hit rate (`strata-promo-gpu-profile.log`, `31.93 tok/s`):

| Phase | Bytes / tok | Hardware Floor | Measured (`31.93 tok/s`) |
|---|---:|---:|---:|
| Off-VRAM experts (`64%` ≈ 179) | `456.1 MB` | `10.9–13.0 ms` (`35–42 GB/s` DDR4) | `14.31 ms` (`31.9 GB/s` eff.) |
| Trunk weights (`3.96 GiB`) | `4.25 GB` | `8.30 ms` (`512 GB/s` VRAM) | `12.34 ms` |
| VRAM experts (`36%` ≈ 101) | `256.5 MB` | `0.50 ms` (`512 GB/s` VRAM) | `2.67 ms` |
| Cold NVMe (`~1.08` reads/tok) | `2.75 MB` | `0.77 ms` (`3.56 GB/s` `O_DIRECT`) | *(inside `x_combine`)* |
| **Serialized total** | — | **`~19.7–22.6 ms`** | **`29.62 ms`** |

PCIe H2D (`25.6 GB/s`) and the 8 CPU cores share the same dual-channel DDR4
memory controller on the Ryzen 7 3700X, so splitting misses over PCIe does not
add bandwidth above DDR4 peak. Realistic non-speculative ceiling on this box is
**`~36–40 tok/s`** (`25–28 ms/tok`); `30.1–31.9 tok/s` is already ~78–86% of
that ceiling.

*Comparison with earlier notes:* `NOTES_RX6800_MISTRAL.md` (2026-12-21, engine
`0.1.88`) measured `Compact.strata` at `493.7 tok/s` 16K prefill and
`39.0–47.4 tok/s` decode (median `44.95 tok/s`) with `23.23 GiB` pinned RAM.
The `69–111 tok/s` RX 6800 decode numbers in `NOTES_RX6800_GYRO.md` and
`NOTES_RX6800_NEXT_OPTIMIZATIONS.md` are for `Qwen4-35B-A3B`, not Mistral.

## DMTP-5 Speculative Decoding (`GSQ-RCO IQ3_XXS`, RX 6800, `128K` ctx)

Tested `NemoChonk-Nano-95B-A7B-DMTP5.strata` (`1.00 GiB`, downloaded from
`strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata`) with
`/tmp/strata-mistral-decode-build/strata-nemochonk spec` (`481820d88`),
`NCX_DECODE_PACK_CACHE_MIB=768`, `--ctx 131072 --cpu-experts 8 --ram-gib 14
--vram-gib 15.3`, `bench-prompts.json` prompt 0, `--gen 256`.

DMTP-5 auto-selected compact `hot-64` mode (`64/512` experts, `204 MiB`, total
VRAM delta **`370.0 MiB / 0.361 GiB`**, leaving `4,238` main hot VRAM slots).

| Settings | Plain | DMTP-5 | Speedup | `tau` | Accepted / Drafted | `draft` / `verify` | Agreement |
|---|---:|---:|---:|---:|---:|---:|---:|
| Default (`dcut=0.35`, p0, gen 128) | `28.0 t/s` | `29.8 t/s` | `×1.06` | `1.98` | `63/64` (`98.4%`) | `1.5 ms` / *(p1: `89.2 ms`)* | `128/128` |
| `DEPTH=5 DCUT=0.20` | `31.0 t/s` | `31.8 t/s` | `×1.03` | `1.99` | `127/128` (`99.2%`) | `1.3` / `58.5 ms` | `256/256` |
| `DEPTH=5 DCUT=0.05` | `31.4 t/s` | `32.0 t/s` | `×1.02` | `1.99` | `127/128` (`99.2%`) | `1.3` / `58.2 ms` | `256/256` |
| `DEPTH=2 DCUT=0` | `31.6 t/s` | `37.7 t/s` | `×1.19` | `2.87` | `166/178` (`93.3%`) | `2.0` / `69.8 ms` | `256/256` |
| **`DEPTH=3 DCUT=0`** | `31.4 t/s` | **`41.1 t/s`** | **`×1.31`** | **`3.71`** | **`187/206` (`90.8%`)** | `2.7` / `82.0 ms` | **`256/256`** |
| **`DEPTH=3 DCUT=0 NCX_SPEC_CPU=0`** | `30.3 t/s` | **`41.5 t/s`** | **`×1.37`** | **`3.71`** | **`187/206` (`90.8%`)** | `2.7` / `81.2 ms` | **`256/256`** |
| `DEPTH=4 DCUT=0` | `30.2 t/s` | `34.0 t/s` | `×1.13` | `4.13` | `194/247` (`78.5%`) | `3.3` / `111.9 ms` | `256/256` |
| `DEPTH=4 DCUT=0 NCX_SPEC_CPU=0` | `31.2 t/s` | `34.0 t/s` | `×1.09` | `4.13` | `194/247` (`78.5%`) | `3.3` / `112.0 ms` | `256/256` |
| `DEPTH=5 DCUT=0` | `31.4 t/s` | `31.4 t/s` | `×1.00` | `4.57` | `200/279` (`71.7%`) | `4.0` / `134.6 ms` | `256/256` |
| `DEPTH=5 DCUT=0 NCX_SPEC_CPU=0` | `31.3 t/s` | `31.6 t/s` | `×1.01` | `4.57` | `200/279` (`71.7%`) | `4.0` / `133.7 ms` | `256/256` |
| `DEPTH=7 DCUT=0` | `31.6 t/s` | `24.2 t/s` | `×0.77` | `5.12` | `206/347` (`59.4%`) | `5.1` / `199.1 ms` | `256/256` |
| `DEPTH=4 DCUT=0 CPX=4/4` | `13.8 t/s` | `24.9 t/s` | `×1.80` | `4.06` | `193/251` (`76.9%`) | `3.6` / `153.7 ms` | `256/256` |

**Key finding:** With any positive `NCX_DCUT` (`0.05`–`0.35`), `d_out->prob` in
`ncx_mtp_kernels.cuh:1050` (`1.0f / fmaxf(1.0f, z_tot)`) broke every cycle at
`d=1` (`drafted == cycles`), despite `99.2%` acceptance on draft 0. Setting
`NCX_MTP_DEPTH=3 NCX_DCUT=0` lifts throughput past the non-speculative DDR4
ceiling to **`41.1–41.5 tok/s` (`×1.31–1.37`)** with `100%` exact greedy
agreement. *(Note: `NCX_SPEC_CPU=0` matches `cpu_max_pinned=10` in the `spec`
CLI; it mainly governs `serve`.)*

On `bench-prompts.json` prompt 1 (cold SSD tail, `gen=128`, default `dcut`):
plain was `6.2 t/s` (`20.661 s`) and DMTP-5 was `5.5 t/s` (`23.222 s`,
`tau=1.94`, `62/66` accepted, `128/128` exact).

## Head-to-Head: `GSQ-RCO IQ3_XXS` vs `Compact.strata` (RX 6800, `128K` ctx)

Same binary (`481820d88`), same flags (`NCX_DECODE_PACK_CACHE_MIB=768`), same
prompts:

| Metric (`128K` ctx) | `GSQ-RCO IQ3_XXS` | `Compact.strata` |
|---|---:|---:|
| **16K Prefill (clean wall)** | **`13.28 s` (`1,233.9 tok/s`)** | `26.26 s` (`623.8 tok/s`) |
| **Plain decode (`gen=256`, p0)** | `30.3–31.6 tok/s` | **`32.9 tok/s`** |
| **DMTP-5 (`DEPTH=3, DCUT=0`)** | **`41.5 tok/s` (`×1.37`)** | `25.7 tok/s` (`×0.78`) |
| **DMTP-5 `tau` / acceptance** | **`3.71` (`187/206 = 90.8%`)** | `1.77` (`111/431 = 25.8%`) |
| **DMTP-5 `draft` / `verify` ms** | `2.7` / `81.2 ms` | `2.5` / `65.0 ms` |
| **Greedy match** | `256/256` (`100%`) | `256/256` (`100%`) |
| **Hot VRAM slots (w/ DMTP-5)** | **`4,238`** | `3,565` |
| **RAM used (`--ram-gib 14, pg=6`)** | `27.60 GiB` | **`21.15 GiB`** |
| **Load time** | `16.4–21.3 s` | **`14.1–14.7 s`** |

`GSQ-RCO IQ3_XXS` stays the recommended pack on RX 6800: **`1.98×` faster 16K
prefill** and **`1.61×` faster DMTP-5 decode**.

### Deployment status
- `build-nemochonk-gsq/strata-nemochonk` updated to match the pushed branch
  (with `DC_Q6_K` exact rescoring + `NCX_SERVE_SUPER=1` `mtp_live` catch-up).
- `start.sh` and `start-lan.sh` now use `NCX_DECODE_PACK_CACHE_MIB=2048` and
  leave `DMTP-5` **off** by default for real-text `--serve` workloads (see
  section below). Users running highly repetitive/templated greedy workloads
  can opt back in with `--spec 1 --dmtp5 <path>` and `NCX_SPEC_MTP=1`.

## `DC_Q6_K` Exact Rescoring Fix & `NCX_SERVE_SUPER=1` + `mtp_live`

### 1. Missing `case DC_Q6_K:` in `iq_lane_dot_sb_f32` (`ncx_iq_codec.cuh`)
- On `GSQ-RCO IQ3_XXS`, `lm_head` uses `DC_Q6_K`. `iq_lane_dot_sb_f32` had no
  `case DC_Q6_K:`, so every exact rescore in `k_mtp_proxy_head` returned
  `0.0f`, forcing raw 2-bit proxy argmax and `prob ≈ 5e-6`.
- Added `case DC_Q6_K:` matching `gguf_mixed_group<DC_Q6_K>` bit-for-bit.
- Result on `bench-prompts.json` prompt 0 (synthetic repeating sequence
  `[1,100,200..900] × 4`, `128K` ctx, `NCX_DECODE_PACK_CACHE_MIB=768`,
  `gen=256`, exact `256/256` greedy match on all):
  - `DEPTH=3, DCUT=0.25`: `44.2 t/s` (`×1.41`, `tau=3.81`, `188/195 = 96.4%`, `draft=2.7 / verify=78.0 ms`)
  - **`DEPTH=3, DCUT=0.35`**: **`44.8 t/s` (`×1.44–1.47`, `tau=3.81`, `188/192 = 97.9%`, `draft=2.7 / verify=76.7 ms`)**
  - **`DEPTH=3, DCUT=0.45`**: **`45.1 t/s` (`×1.44`, `tau=3.81`, `188/192 = 97.9%`, `draft=2.6 / verify=76.2 ms`)**
  - `DEPTH=4, DCUT=0.35`: `38.8 t/s` (`×1.23`, `tau=4.06`, `verify=95.4 ms`)
  - `DEPTH=5, DCUT=0.35`: `41.3 t/s` (`×1.33`, `tau=4.49`, `199/220 = 90.5%`, `verify=98.6 ms`)
  - `DEPTH=5, DCUT=0.50`: `40.5 t/s` (`×1.29`, `tau=4.27`, `verify=95.8 ms`)
  - `DEPTH=3, DCUT=0.35, NCX_MTP_HOT_EXPERTS=128`: `43.6 t/s` (`×1.39`, `tau=3.66`, `verify=75.7 ms`; `hot-64` wins and saves `106 MiB` VRAM)
  - **`spec2` CLI (same prompt 0)**: **`47.2 t/s` (`×1.40`, `plain=33.7 t/s`, `156/158 = 98.7%`, `T1=33.84 ms, T3=66.49 ms, T4=70.65 ms, draft=1.64 ms/cycle`, `256/256` exact)**

### 2. `NCX_SERVE_SUPER=1` with `mtp_live` (`ncx_serve.inc`)
- Previously `NCX_SERVE_SUPER=1` was disabled whenever `mtp_live` was true,
  falling back to repeated `4096`-token `e.forward()` calls (`4×` expert
  uploads).
- Removed `!mtp_live` from the `super_cap` guard and ran
  `nc_wide_read_rmsnorm` + `mtp_prefill_chunk()` on tail chunks after
  `e.prefill_super()`.
- Verified in live `--serve`: a `4,626`-token prompt uploaded `27.47 GiB`
  (`10,956` copies = `1×`) in `6.40 s` prefill (and `5,121` tokens uploaded
  `27.49 GiB` / `10,965` copies in `7.08 s` with `DMTP-5` on, `27.13 GiB` /
  `10,809` copies in `6.99 s` with `DMTP-5` off).

## Real-Text `DMTP-5` & `NCX_DECODE_PACK_CACHE_MIB=2048` Findings (RX 6800, `128K` ctx)

`bench-prompts.json` prompt 0 is a synthetic repeating sequence
(`[1,100,200..900] × 4`). Testing three real natural-language/code prompts
(`explain_quicksort`, `rust_cli`, `prose_history`, tokenized with the model's
own tokenizer) exposed two critical facts:

1. **Real-text `DMTP-5` acceptance is `25–33%` (`tau=1.57–1.79`), not `98%`**,
   and `T=2..4` verify windows activate far more cold `HOME_PACK` experts.
   - Unconditional `strata-nemochonk spec` (`768 MiB` cache, `gen=128`):
     `plain=22.3 t/s`, `dmtp5=10.8 t/s (×0.48)`, `draft=2.0 ms`, `verify=133.3 ms`,
     **`83,585 MiB` NVMe read** (`~138 MiB/tok` after load).
   - `spec2` (`768 MiB` cache, `gen=256`): `plain=26.4 t/s`, `spec=24.6 t/s (×0.93)`,
     window costs `T1=34.98 ms, T2=85.35 ms, T3=123.22 ms, T4=152.85 ms` (`Spec2`
     correctly skipped `685/727` cycles).
2. **Bumping `NCX_DECODE_PACK_CACHE_MIB` from `768` → `2048` MiB** cut real-text
   NVMe reads per token by **~8.8×** (`~138 → ~15.6 MiB/tok`) with `28.8 GiB`
   RSS (`3.8 GiB` RAM available):
   - `spec2` (`2048 MiB` cache, `gen=256`): `rust_cli` plain `26.5 → 32.3 t/s`,
     `prose_history` plain `27.8 → 32.2 t/s`, `explain_quicksort` `25.0` cold
     fill → `27.8 t/s` warm; `T1` dropped `34.98 → 29.84 ms` (`-14.7%`).
   - `4096 MiB` pushed memory pressure too close to `31.2 GiB` (`Swap: 0B`) and
     stalled on the second prompt (though warm `explain_quicksort` reached
     `30.8 t/s`). Keep **`2048 MiB`** as the safe ceiling until
     `DecodePackCache` is packed tightly / `mmap` duplication is removed.

### Live `--serve` A/B (`NCX_DECODE_PACK_CACHE_MIB=2048`, `NCX_SERVE_SUPER=1`, `128K` ctx)

| Request | `DMTP-5` ON | `DMTP-5` OFF | Result |
|---|---:|---:|---|
| `greedy_cold` (`n=250/252`) | `6.05 t/s`, `p99=2,313 ms`, `24.0 GiB` NVMe | **`8.13 t/s`**, `p99=1,998 ms`, `6.45 GiB` NVMe | `3.7×` less NVMe (cache warm-up) |
| `greedy_warm` (`n=250`) | `16.30 t/s`, `p99=154.3 ms`, `15.2 GiB` NVMe | **`30.80 t/s`**, **`p99=59.3 ms`**, **`2.03 GiB` NVMe** | **`+89%` speed, `2.6×` p99, `7.5×` less NVMe** |
| `sampled_1.0` (`n=254/249`) | `28.57 t/s`, `p99=105.1 ms`, `2.72 GiB` NVMe | **`31.86 t/s`**, **`p99=58.9 ms`**, **`1.59 GiB` NVMe** | **`+11.5%` speed, `1.8×` p99, `1.7×` less NVMe** |
| `prefill_4k_greedy` (`5,121` tok, `n=100`) | `16.73 t/s`, `p99=109.5 ms`, `14.9 GiB` NVMe (`MTP 35/59`) | **`32.04 t/s`**, **`p99=39.7 ms`**, **`9.92 GiB` NVMe** | **`+91.5%` speed, `2.8×` p99, `1.5×` less NVMe** |

With `DMTP-5` off, `strata-nemochonk` keeps `+370 MiB` VRAM (`4,402` hot slots
instead of `4,238`, `+164` experts) and avoids `mtp_kv_only` / speculative
NVMe thrashing.

### Next Optimization Priorities
1. **Tighten `DecodePackCache` & unify `fetch_expert` with it:** currently
   `DecodePackCache` allocates fixed `2.74 MiB` max-size slots (`~13%` waste),
   and `missing` overflow past `NCX_CPU_MAX_PAGEABLE=10` bypasses it with
   un-cached synchronous `O_DIRECT` reads. Also investigate the `~6.8 GiB` gap
   between explicit buffers (`22 GiB`) and measured RSS (`28.8 GiB`) — reclaiming
   `3–5 GiB` could fit nearly all `34 GiB` of experts in RAM and eliminate
   cold-request NVMe stalls permanently.
2. **Non-spec decode overhead (`~32 → ~38–40 t/s` DDR4 ceiling):** fuse `g_in`
   (`5.49 ms/tok`, `18.5%`) and remove per-layer heap `std::vector` allocations
   in host miss classification (`ncx_main.cu:4365–4410`, `115 µs/layer`).
3. **Prefill (`1,234 → ~1,400–1,534 t/s` GPU ceiling):** GDP scan (`3.85 s`),
   MoE `NN` padding (`eff=76%`), and 3-deep staging (`B2_wait_cp=1.07 s`).

## Fused 6-Way GDP `g_in` & Zero-Alloc Host Miss Classification (RX 6800, `128K` ctx)

Two changes targeting non-speculative `T=1` decode overhead:

1. **Zero-alloc, `pp.touched`-only host miss classification (`ncx_main.cu`):**
   Reuses persistent scratch vectors on `PoolPending` (`resident`, `missing`,
   `cpu_list`, `non_pinned`, `pinned_miss`, `protect`, `protect_used`) to
   eliminate 168 heap allocations per token, iterates only `pp.touched` (~10
   experts, sorted for determinism) instead of scanning all 512 experts, and
   skips `pinned_miss` sorting when `<= cpu_max_pinned`.
2. **Opt-in `NCX_GDP_IN_FUSE=1` + `NCX_HIP_M1_FAST=1` (`ncx_hip_iq.cuh`):**
   - `k_gdp_in_q8q6_bf16_m1<RW>` fuses all 6 GDP input projections (`attn_q`,
     `attn_k`, `attn_v`, `attn_gate`, `ssm_alpha`, `ssm_beta` — 100% `Q8_0` /
     `Q6_K` / `BF16` across all 32 GDP layers, `1,770 MB` total) into **one**
     kernel launch per layer (`192 → 32` launches/tok), quantizing `d_normed`
     once into `4.5 KiB` LDS with **1** `__syncthreads()` and computing the
     `N=24`/`72` BF16 rows directly without tiny `rocBLAS` launches.
   - `k_gemv_iq_hip_m1<CODE, RW, ACT, OutT>` applies the same single-barrier
     LDS quantization to all other `M=1` IQ/Q8/Q6 trunk GEMVs (`K <= 4096`).
   - `NCX_HIP_M1_RW` tunes rows per warp (`RW=2` optimal; `RW=4` regresses).

### Profiled sweep (`bench-prompts.json` p1, `512p → 256g`, `NCX_PROF=1 NCX_HT=1`, `2048 MiB` cache)

| Variant | `g_in` | `host` post-sync | `D2H+sync` | `total GPU-timed` | Decode |
|---|---:|---:|---:|---:|---:|
| Baseline (`428e3539f`) | `5.485 ms` | `118.5 µs/l` | `307.8 µs/l` | `29.842 ms` | `31.70 t/s` |
| Zero-alloc classify only | `5.506 ms` | `115.6 µs/l` | `307.1 µs/l` | `29.866 ms` | `31.67 t/s` |
| `+ NCX_GDP_IN_FUSE=1` (`RW=2`) | **`4.220 ms` (`-23.4%`)** | `107.7 µs/l` | `289.5 µs/l` | `28.900 ms` | `32.69 t/s` |
| **`+ NCX_HIP_M1_FAST=1` (`RW=2`)** | **`4.231 ms` (`-23.2%`)** | **`101.6 µs/l` (`-14.3%`)** | **`286.3 µs/l` (`-7.0%`)** | **`28.784 ms`** | **`32.80 t/s`** |
| `+ NCX_HIP_M1_FAST=1` (`RW=4`) | `4.787 ms` | `100.7 µs/l` | `305.1 µs/l` | `29.241 ms` | `32.00 t/s` |

`g_in` jumped from **`322 GB/s` → `421 GB/s`** (`82%` of RX 6800's `512 GB/s`
VRAM peak). All runs had identical `expert_hit_rate = 0.3559` and `241` SSD
reads.

### Unprofiled off/on/on/off & parity (`512p → 256g`, `128K` ctx, `2048 MiB` cache)

| Run | Mode | Decode (`256` tok) | `hit_rate` / `SSD` |
|---|---|---:|---:|
| 1 | Default | `33.41 t/s` (`7.66 s`) | `0.3567` / `244` |
| 2 | `NCX_GDP_IN_FUSE=1 NCX_HIP_M1_FAST=1` | **`34.88 t/s` (`7.34 s`)** | `0.3567` / `244` |
| 3 | `NCX_GDP_IN_FUSE=1 NCX_HIP_M1_FAST=1` | **`34.96 t/s` (`7.32 s`)** | `0.3567` / `244` |
| 4 | Default | `33.94 t/s` (`7.54 s`) | `0.3567` / `244` |

- Mean gain: **`33.67 → 34.92 tok/s` (`+1.25 tok/s`, `+3.7%`, `-1.06 ms/tok`)**.
- Greedy parity (`gen`, prompt 0, 256 tokens): **`256/256` exact match**.
- Deployed to `build-nemochonk-gsq/strata-nemochonk` and enabled in
  `start.sh` and `start-lan.sh` (default path in binary remains opt-in).

## Decode Host/NVMe Decoupling, Bit-Exact BF16 DPP GEMV, `K=12288` M=1, Exact Cache & RSS Audit (RX 6800, `128K` ctx)

### `/proc/<pid>/status` RSS Audit (`19fc34c34`, `2048 MiB` cache)
The `~5.5 GiB` gap between explicit buffers (`14.00` pinned + `6.00` pageable +
`2.00` cache = `22.00 GiB`) and `VmRSS` (`27.29 GiB`) was clean mmap page cache,
not leaked heap:
- `RssAnon`: **`22.63 GiB`** (`23,733,060 kB`)
- `RssFile`: **`4.64 GiB`** (`4,865,784 kB`, `pack.map` file cache)
- `RssShmem`: `0.01 GiB` (`11,840 kB`)

### Changes (all opt-in; default paths unchanged)
1. **Env-flag A/B sweep on `19fc34c34` (`512p → 256g`, `128K` ctx, `2048 MiB` cache, `hit=0.3559`, `ssd=241`):**
   - `base`: `34.78 t/s` | `pool_fuse=0`: `34.62 t/s` | `early=1`: **`35.06 t/s`** | `cpu_spin=600`: **`35.19 t/s`**
   - `overlap=1`: `31.93 t/s` | `overlap=1+sh_early+down_par`: `33.82 t/s` | `early=1+overlap=1+sh+down`: `34.15 t/s`
2. **Async `HOME_PACK` NVMe wait & zero-alloc host paths (`ncx_cpu_expert.{hpp,cpp}`, `ncx_main.cu`):**
   - Changed `PPReadPool::run()` completion wakeup from `notify_one()` to `notify_all()` for safe concurrent waiters.
   - Added optional `wait_ready`/`wait_ctx` hook on `NcxCpuExpertJob` (ordered after RAM-resident jobs in `submit()`). With **`NCX_ASYNC_PACK_WAIT=1`**, all 8 CPU workers immediately crunch `HOME_PINNED`/`HOME_PAGEABLE` experts instead of stalling on `HOME_PACK` NVMe reads.
   - Reused persistent `pp.all` (`phase 2`) and `pp.promo_ranked` (`enqueue_async_promos`) vectors to eliminate remaining per-layer heap allocations.
   - Profiled impact (`NCX_PROF=1 NCX_HT=1`): `D2H + sync` dropped **`291.4 → 186.6 µs/layer` (`-36.0%`)**, host post-sync dropped **`119.1 → 42.1 µs/layer` (`-64.7%`)**.
3. **Bit-exact HIP BF16 `M=1` GEMV (`nc_kernels.cu`, `NCX_HIP_BF16_M1_FAST=1`, `NCX_HIP_BF16_M1_RW=4`):**
   - Replaces 1-row/warp `__shfl_xor_sync` kernel across 124 BF16 launches/tok (`moe_router`, `moe_norm_up`, `dsa_idx`) with `RW=2/4` hoisted `A` loads and `nc_bf16_wsum_dpp` in exact `16 → 8 → 4 → 2 → 1` order (bit-identical to `warp_reduce_sum`).
4. **Single-barrier `K <= 12288` dense FFN `M=1` GEMV (`ncx_hip_iq.cuh`, `NCX_HIP_M1_K12K=1`):**
   - Templated `k_gemv_iq_hip_m1<..., MAX_K=12288>` (`13.5 KiB` LDS) for `Q6_K`/`Q8_0` (`ffn_dense`: `0.786 → 0.741 ms/tok`, `-5.7%`).
   - Also added opt-in `NCX_W1W2_SUBPROF=1` timing hook around single-pair `w1`/`w2`.
5. **Exact-size-class `DecodePackCache` & mmap RSS drop (`ncx_main.cu`):**
   - **`NCX_DECODE_PACK_CACHE_EXACT=1`**: partitions the cache budget proportionally across distinct expert byte sizes (rounded to 64 B), packing **`912` slots across `8` size classes (`2047.6 MiB`)** vs `747` fixed `2.74 MiB` slots (`+165` slots, **`+22.1%`** capacity in the same budget).
   - **`NCX_DROP_MAP_RSS=1`**: calls `madvise(pack.map, pack.size, MADV_DONTNEED)` after seeding, dropping `VmRSS` from **`27.51 → 25.47 GiB` (`-2.04 GiB`)**.

### Clean Unprofiled A/B Sweep (`512p → 256g`, `128K` ctx, `2048 MiB` cache)

| Config | Decode | `hit_rate` / `SSD` | `fetch` | `VmRSS` |
|---|---:|---:|---:|---:|
| Baseline (`19fc34c34`, zero-alloc only) | `34.94 t/s` | `0.3559` / `241` | `0.612 GiB` | `27.51 GiB` |
| `+ NCX_HIP_M1_K12K=1` | `35.10 t/s` | `0.3559` / `241` | `0.612 GiB` | `27.51 GiB` |
| `+ NCX_ASYNC_PACK_WAIT=1` | `35.13 t/s` | `0.3559` / `241` | `0.612 GiB` | `27.51 GiB` |
| `+ NCX_DECODE_PACK_CACHE_EXACT=1` | `35.03 t/s` | `0.3559` / `241` | `0.612 GiB` | `27.51 GiB` |
| `+ NCX_DROP_MAP_RSS=1` | `35.01 t/s` | `0.3559` / `241` | `0.612 GiB` | **`25.47 GiB`** |
| `+ NCX_EARLY=1 NCX_CPU_SPIN_US=600` | `35.10 t/s` | `0.3559` / `241` | `0.612 GiB` | `27.51 GiB` |
| `+ all stacked (spin=1500, pre-DPP-reorder)` | `36.27 t/s` | `0.3550` / `243` | `0.517 GiB` | `25.47 GiB` |

*(Initial `nc_bf16_wsum_dpp` used `1→2→4→8→16` order, shifting `hit_rate` `0.3559 → 0.3550`; reordered to `16→8→4→2→1` for bit-exact parity below.)*

### Final Clean `off/on/on/off` (bit-exact `16→8→4→2→1` DPP) & Greedy Parity

Stacked flags: `NCX_HIP_BF16_M1_FAST=1 NCX_HIP_BF16_M1_RW=4 NCX_HIP_M1_K12K=1 NCX_ASYNC_PACK_WAIT=1 NCX_DECODE_PACK_CACHE_EXACT=1 NCX_DROP_MAP_RSS=1 NCX_EARLY=1 NCX_CPU_SPIN_US=1500`.

| Run | Mode | Decode (`256` tok) | `hit_rate` / `SSD` | `VmRSS` |
|---|---|---:|---:|---:|
| 1 | `OFF` (`19fc34c34` flags) | `35.00 t/s` | `0.3559` / `241` | `27.51 GiB` |
| 2 | `ON` (all stacked) | **`35.81 t/s`** | `0.3559` / `241` | **`25.47 GiB`** |
| 3 | `ON` (all stacked) | **`35.92 t/s`** | `0.3559` / `241` | **`25.47 GiB`** |
| 4 | `OFF` (`19fc34c34` flags) | `34.98 t/s` | `0.3559` / `241` | `27.51 GiB` |

- Mean gain: **`34.99 → 35.87 tok/s` (`+0.88 tok/s`, `+2.5%`, `-2.04 GiB` RSS)** with identical `hit_rate=0.3559`, `ssd=241`, `fetch=0.612 GiB` (`+2.20 tok/s` / `+6.5%` vs `428e3539f`'s `33.67 t/s`).
- Greedy parity (`gen`, 256 tokens):
  - Prompt `0` (`40p → 256g`): **`256/256` exact match** (`35.1 → 35.8 tok/s`).
  - Prompt `1` (`8200p → 256g`): **`256/256` exact match** (`13.5 → 30.3 tok/s`; note `OFF` ran before `ON`, so OS page-cache warmth on the `8200p` run was not controlled across repeats).
- Not run: CUDA/SYCL builds (all new kernels/cache/mmap code guarded by `#if defined(STRATA_USE_HIP)` / `defined(__linux__)`).
- Deployed to `build-nemochonk-gsq/strata-nemochonk` and enabled in `start.sh` and `start-lan.sh`.

## `Compact.strata` Zero-NVMe Decode, Real-Text `DMTP-5`, and RDNA2 FP16 MoE Prefill (RX 6800, `128K` ctx)

With `NCX_PAGEABLE_RAM_GIB=10` and `NCX_DROP_MAP_RSS=1`, all `30.72 GiB` of
`NemoChonk-Nano-95B-A7B-Compact.strata` experts fit in VRAM + RAM (`ssd=0`,
`VmRSS=25.11–25.20 GiB`, `~6 GiB` free):

### Decode & Real-Text `DMTP-5` `spec2` (`128K` ctx, `247e1f1c7`)
- Plain `512p → 256g`:
  - `base (pg=6)`: `32.94 t/s` (`ssd=7859`, `21.69 GiB` RSS)
  - `+new flags (pg=6)`: `34.45 t/s` (`ssd=7859`, `21.69 GiB` RSS)
  - `+new flags (pg=8)`: `36.56 t/s` (`ssd=954`, `23.22 GiB` RSS)
  - `fp32 (pg=9)`: **`48.81 t/s`** (`hit=0.6195`, **`ssd=0`**, `24.12 GiB` RSS)
  - `fp32 (pg=10, max_pin=4)`: **`51.72 t/s`** (`hit=0.7594`, **`ssd=0`**, `25.11 GiB` RSS)
  - `int8 (pg=10, max_pin=4)`: **`53.53 t/s`** (`hit=0.7615`, **`ssd=0`**, `25.12 GiB` RSS)
  - GPU-only (`cpu=0, pg=10`): `40.83 t/s` (`hit=0.7326`, `ssd=0`)
- Real-text `DMTP-5` `spec2` (`explain_quicksort`, `rust_cli`, `prose_history`, `pg=10`, `ssd=0`):
  - `fp32`: **`47.1 → 52.9 t/s` (`×1.12`, `tau=1.51`)** — `explain_quicksort` `47.1 → 53.3 t/s`, `rust_cli` `47.0 → 53.6 t/s`, `prose_history` `47.8 → 47.4 t/s` (`T1=20.25, T2=28.33, T3=36.22, T4=45.19 ms`). *(Note: `NCX_SPEC_CPU=1` default diverged on 2/3 prompts; `NCX_SPEC_CPU=0` enforces GPU-only bit-identity, unmeasured.)*
  - `int8`: `49.4 → 47.9 t/s` (`×0.97`, `tau=1.06`; `plain-cycles 672/722`).

### RDNA2 Batched FP16 MoE Prefill for `.strata` (`ncx_moe_f16_r2.cuh`, `NCX_R2_MOE_F16=1`)
Added `k_dec_wT_f16_batch_strata` (`DC_MX`, `DC_S3`, `DC_E8P` with per-expert
mixed codec dispatch and `s_e8p[256]` shared LUT), plus warp-level `FWHT-128`
fused directly into `k_gather_latent_f16_strata` and
`k_act_relu2_f16_inplace_strata`. Enabled for `.strata` packs in
`prefill_super()` when all experts in the layer use `{C_MXFP4, C_S3_K, C_S2_E8P}`.

| `Compact.strata` `16K` Prefill (`128K` ctx, `pg=10`, `ssd=0`) | Wall | Speed | `restore` |
|---|---:|---:|---:|
| Default (no R2 flags) | `33.46 s` | `489.6 t/s` | `1,793 ms` |
| `+r2_f16+wy+dsa` (grouped `sdot4`) | `25.92 s` | `632.0 t/s` | `1,451 ms` |
| **`+ NCX_R2_MOE_F16=1` (batched FP16)** | **`15.43 s`** | **`1,061.9 t/s`** | `1,298 ms` |

- **`+68.0%`** vs grouped `sdot4`, **`+116.9%`** vs default (`~1,160 t/s` pre-restore).
- `[moef16-sub]` (`140` calls, `1,612` batches, `eff=75.1%`, `ovf=85`): `grp=23.8`, `w1d=133.0`, `gat=49.6`, `w1g=1554.5`, `act=129.1`, `w2d=129.7`, `w2g=1621.1`, `sct=90.2` (`sum=3,731.1 ms`).
- Greedy parity (`gen`, prompt `1`, `8200p → 64g`, `NCX_R2_MOE_F16=0` vs `1`): **`64/64` exact match** (`prefill 12.866s → 8.049s`, `decode 38.5 → 38.5 t/s`).
- Not run: CUDA/SYCL builds (all new code guarded by `#if defined(STRATA_USE_HIP)`).
- Note: `NCX_PROF=1` still slices `16K` into `4×4K` chunks instead of `prefill_super()`, so it falls back to `sdot4` (`632.8 t/s`).
- Deployed to `build-nemochonk-gsq/strata-nemochonk` with `start-compact.sh` / `strata-compact.json`.

### Preloaded `hipq::k_gemv_q8h` + Bit-Exact DPP for `Compact.strata` `S8_K` `M=1` (`NCX_HIP_Q8H_M1=1`)
Previously `launch_gemv_dm_bf16` fell through to the `sm_86` `RW=1` kernel
(`k_gemv_q8dm`) on RDNA2. Added opt-in `NCX_HIP_Q8H_M1=1` (`NCX_HIP_Q8H_RW=1|2|4`,
`NCX_HIP_Q8H_X16=1|0`) dispatching the preloaded single-barrier
`hipq::k_gemv_q8h` with bit-exact `16→8→4→2→1` DPP warp reduction
(`q8h_wsum_dpp`).

- Existing HIP trunk/expert switch sweep (`Compact.strata`, `pg=10`, `ssd=0`, `fp32`):
  - `base`: `52.70 t/s` | `LDS_TB=2 X16=1 RW=1/2`: `49.08 / 48.00 t/s` | `LDS_TB=2 X16=0 RW=1/2`: `50.78 / 47.67 t/s`
  - `W1R=2 W2P=2`: `51.26 t/s` | `W1R=4 W2P=2`: `52.65 t/s` | `W1R=8 W2P=4`: `51.69 t/s`
- Profiled (`RW=2, X16=1`): `g_in` `4.663 → 4.522 ms` (`-3.0%`), `mixer_gdp` `0.913 → 0.845 ms` (`-7.4%`), `mixer_dsa` `0.501 → 0.438 ms` (`-12.6%`), total GPU-timed `19.063 → 18.589 ms` (`-0.474 ms/tok`). *(A streaming `k_gemv_q8h_stream` prototype regressed to `50.84 t/s` and was removed.)*
- `RW` sweep (`X16=1`, DPP, `hit=0.8272`, `ssd=0`): `rw=1`: `52.79 t/s` | `rw=2`: `53.15 t/s` | **`rw=4`: `54.08 t/s`**.
- Clean unprofiled `off/on/on/off` (`NCX_HIP_Q8H_M1=1 NCX_HIP_Q8H_RW=4 NCX_HIP_Q8H_X16=1`, `hit=0.8272`, `ssd=0`, `rss=25.16 GiB`):
  - `OFF`: `52.57` / `52.66 t/s` (**mean `52.62 t/s`**)
  - `ON `: **`54.16`** / **`53.27 t/s`** (**mean `53.72 t/s`**, **`+1.10 t/s` / `+2.1%`**)
- Greedy parity (`gen`, prompt `0`, `40p → 256g`, `OFF` vs `ON RW=4`): **`256/256` exact match** (`52.7 → 54.1 t/s`).
- Deployed to `build-nemochonk-gsq/strata-nemochonk` and enabled in `start-compact.sh`.

### `Compact.strata` Live `--serve`, `DMTP-5` Follow-Up, `sm86q` 0-LDS `DC_S3`/DPP/`s_e8p`, and Tight Prefill Buckets

1. **Real-text `DMTP-5` `spec2` on `9387ad037` (`Compact.strata`, `pg=10`, `ssd=0`, `fp32`, `NCX_HIP_Q8H_M1=1`):**
   - `NCX_SPEC_CPU=1`: plain **`48.4 t/s`** (`+1.3 t/s` vs pre-`Q8H` `47.1`), `spec2` **`50.9 t/s` (`×1.05`, `tau=1.31`)** — `explain_quicksort` `48.2 → 49.0 t/s` (`256/256` identical), `rust_cli` `49.1 → 53.5 t/s`, `prose_history` `44.9 → 48.8 t/s`.
   - `NCX_SPEC_CPU=0` (GPU-only): plain `40.5 t/s`, `spec2` `41.8 t/s` (`-9.1 t/s`; `explain_quicksort` still diverged at `182/256`). Keep `NCX_SPEC_CPU=1`.
2. **Live multi-turn `--serve` check (`start-compact.sh`, `127.0.0.1:8091`, `15.3 s` load, `ssd=0`):**
   - `turn1_cold` (`14p → 86g`): **`42.4 t/s`** (`23.58 ms/tok`).
   - `turn2_code` (`24p → 129g`): **`40.4 t/s`** (`24.73 ms/tok`).
   - `turn3_long_pf` (`3,312p → 64g`): **`793.8 t/s` prefill** (`4.17 s`, `1×` upload `23.71 GiB`, `92 ms` restore), **`41.2 t/s` decode**.
3. **Kernel & prefill follow-up (`ncx_sm86_experts.cuh`, `ncx_moe_f16_r2.cuh`, `ncx_main.cu`):**
   - `sm86q::warp_sum`: bit-exact `16→8→4→2→1` DPP reduction on HIP.
   - `k_w1q` / `k_w2q`: replaced **`16 KiB` `lut[4096]`** + 16-iter `init_s3_lut()` with branchless register `v_perm_b32` (`0x07050301u`, `0xFFFDFBF9u`) for `DC_S3`, and staged `DC_E8P` table in `2 KiB` `s_e8p[256]` (net **`-14 KiB` LDS/block**).
   - `NCX_MOEF16_TIGHT=1`: finer `pick_m_r2` buckets for `b_cap=1/2/4` (skips RX 6800 `768` cliff).
   - `NCX_PP_RESTORE_FAST=1`: issues `HOME_PINNED` `cudaMemcpyAsync` immediately in `fetch_experts_batch` instead of deferring behind `HOME_PAGEABLE` staging.
4. **Verified A/B (`Compact.strata`, `pg=10`, `ssd=0`, `fp32`, `128K` ctx, `OLD 9387ad037` vs `NEW`):**
   - Decode `off/on/on/off` (`512p → 256g`, `hit=0.8272`, `ssd=0`, `rss=25.16 GiB`): `OLD` `54.19 / 54.05` (**`54.12 t/s`**, `18.574 ms/tok`) → `NEW` `54.24 / 54.19` (**`54.22 t/s`**, `18.546 ms/tok`; `x_w1` `1.753 → 1.643 ms`, `x_w2` `1.513 → 1.602 ms`).
   - `16K` prefill: `OLD` `1,063.6 t/s` (`1,305 ms` restore) → `NEW base` `1,063.9 t/s` → `+restore_fast` `1,064.4 t/s` (`1,297 ms` restore) → `+moef16_tight` **`1,069.4 t/s`** → `+both` **`1,071.2 t/s`** (`15.29 s`, `1,300 ms` restore).
   - Greedy parity (`OLD` vs `NEW + both`): prompt `0` (`40p → 256g`) **`256/256` exact match** (`54.2 → 54.1 t/s`); prompt `1` (`8200p → 64g`) **`64/64` exact match** (`prefill 8.002 → 7.978 s`, `decode 39.2 → 39.2 t/s`).
   - Not run: CUDA/SYCL builds (HIP-guarded); `Compact` vs `GSQ-RCO` qualitative grading.
   - Deployed to `build-nemochonk-gsq/strata-nemochonk` and enabled `NCX_MOEF16_TIGHT=1 NCX_PP_RESTORE_FAST=1` in `start-compact.sh`.

### `Compact.strata` `16K` Prefill Push to `1,405 tok/s` (`NCX_R2_F16_S8=1`, `NCX_GDP_WY_R2=2`, `NCX_MOEF16_SPLIT=1`, `NCX_PP_SHADOW_PACK=1`)

All flags are opt-in (default paths unchanged) and guarded for HIP (`STRATA_USE_HIP`) where applicable.

1. **`NCX_R2_F16_S8=1` (`launch_dequant_q8_f16` in `ncx_kernels.hpp`/`.cu` + `qlin()`/`qlin_act()` in `ncx_main.cu`):**
   - Coalesced `char4`→`uint2` `S8_K`→FP16 dequant with warp-level `FWHT-128` (0 LDS, 0 barriers) feeding `nc_f16w_linear` (`hipblasGemmEx` `HIP_R_16F` + FP32 acc) for `M >= 16, (K & 127) == 0`.
   - Profiled `16K` prefill delta (`NCX_LM_PROF=1 NCX_MIX_PROF=1`, `128K` ctx, `pg=10`, `ssd=0`):
     - `gdp`: `5,420.2 → 3,919.3 ms` (**`-27.7%`**), `gdp_wo`: `419.0 → 293.3 ms` (**`-30.0%`**)
     - `dsa`: `1,287.6 → 1,211.8 ms` (`-5.9%`), `dsa_wo`: `280.6 → 160.4 ms` (**`-42.8%`**)
     - `dffn`: `784.0 → 490.3 ms` (**`-37.5%`**), `B3_up+sh`: `2,015 → 1,294 ms` (**`-35.8%`**)
     - `rtr+dn`: `644.6 → 555.2 ms` (`-13.9%`), total GPU `14.95–15.03 s → 12.11 s` (`0.739 ms/tok`)
   - Clean unprofiled `off/on/on/off` (`16K`): `OFF` `15.37 / 15.40 s` (**`1,064.9 t/s`**) → `ON` `12.53 / 12.52 s` (**`1,307.8 t/s`**, **`+22.8%`** / `-2.86 s`).
   - Greedy parity: prompt `1` (`8200p → 64g`) **`64/64` exact match** (`8.38 → 7.01 s`); `real[0]` (`13p`, `<16`, decode untouched) **`96/96` exact match**; `real[1]` (`21p`) matched `11` tokens before a coherent docstring tie-break. *(Synthetic prompt `0` — 40 `<SPECIAL_*>` tokens — diverged at token 2.)*
2. **`NCX_GDP_WY_R2=2` (`ncx_gdp_prefill.cuh`):**
   - Vectorized `uint2` loads/stores for `W`, `Qeff`, `U0`, `O0` (`4×` fewer `sM`/`sG` LDS reads), early-break `j < min(jend, mc)` in `sG`, and 4× unrolled `s0` update in `k_gdp_wy_scan_c16_r2`.
   - `fast_pp` (`NCX_GDP_SUBPROF=1`, `n=160`): **`1,043.8 → 855.1 → 787.5 ms` (`-256.3 ms`, `-24.6%`)**. (`w_in` = `2,873.5 ms`, `68.3 TFLOP` = `23.8 TFLOP/s`.)
3. **`NCX_MOEF16_SPLIT=1` (`NCX_MOEF16_OVH=400 NCX_MOEF16_DEC=100`, `ncx_moe_f16_r2.cuh`):**
   - Cost-aware batch splitting, finer `M` buckets (skipping `256`/`768` cliffs), and `m_cap=11264` for `b_cap=1` (`ovf 85 → 42`).
   - Before split, `[moef16-bc=*]` showed `bc=8` at `eff=63.8%` (`989` batches, `1,324.6 ms`). With `ovh=400, dec=100`: `eff` jumped **`78.3% → 90.6%`**, `moef16-sub` dropped **`3,610.1 → 3,381.4 ms` (`-228.7 ms`)**, wall `12.34 → 12.24 s` (`1,338.1 t/s`). *(Too-aggressive `ovh=30` regressed to `12.70 s` due to `4,008` batches; `ovh=10000` / no split gave `12.34 s`.)*
4. **`NCX_PP_SHADOW_PACK=1` (`ncx_main.cu`):**
   - `[pp-restore-home]` revealed `1,079` evicted hot slots = `pin=0, pg=602 (1,305.5 MiB), pack=477 (1,055.3 MiB)` — `477` `HOME_PACK` experts were re-read from NVMe SSD during `pp_end()` (`509–510 ms` true issue).
   - Caches those `477` `HOME_PACK` experts in pageable host RAM on first eviction (`168 ms` one-time D2H, `ram_used_gib 24.48 → 25.51 GiB`), dropping `pp_end()` restore to **`346 ms` (`-163 ms`, `-32.1%`, zero NVMe reads)**.
5. **Combined `off/on/on/off` (`Compact.strata`, `128K` ctx, `pg=10`, `ssd=0`, `--ids 16384,16384`):**
   - `OFF` (`37d4004fb` flags): cold `15.40 / 15.41 s` (**`1,063.6 t/s`**), warm `15.35 / 15.38 s` (**`1,066.3 t/s`**).
   - `ON ` (all 4 flags): cold `12.17 / 12.07 s` (**`1,351.5 t/s`**, **`+27.1%`**), warm `11.67 / 11.67 s` (**`1,403.9 t/s`**, **`+31.7%`**, **`2.87×` default `489.6 t/s`**).
   - `8200p` prefill: `8.42 → 6.65 s` (`+26.6%`), restore `410 → 301 ms`.
   - Final clean rebuild (`ncx_dsa_prefill.cuh` `t16` and `nc_kernels.cu` `NCX_R2_F16_MTILE` reverted): `16K` cold `12.14 s` (`1,349.3 t/s`), warm **`11.66 s` (`1,405.2 t/s`)**; `512p → 256g` decode `53.88 t/s` (`hit=0.795`, `ssd=0`, synthetic prompt `0`).
   - Reverted/not kept: `NCX_R2_DSA=2` `t16` (`mqa 753.8 → 764.1 ms`, regressed); `NCX_R2_F16_MTILE=1` (`w_in 2,852.5 → 2,847.8 ms`, noise).
   - **Parity note:** On synthetic prompt `1` (`8200p → 64g`), `ON`, `WY_R2=2`, and `MOEF16_SPLIT=1` each matched the earlier `OFF` run (`parity_s8_0`) **`64/64`**, while the later `OFF` run and `PP_SHADOW_PACK=1` flipped at token `3`/`4` (`0x0f0f...` vs `0 0 0...`), showing an existing non-deterministic tie on synthetic prompt `1`.
   - **Not run:** CUDA/SYCL builds (HIP-guarded code); `rocBLAS` `INT8` (`HIP_R_8I`) GEMM exploration.
   - Deployed to `build-nemochonk-gsq/strata-nemochonk` and enabled in `start-compact.sh`.

### RDNA2 Native `S8_K` `v_dot4_i32_i8` (`sdot4`) GEMM (`NCX_R2_SDOT4_S8=1`, `ncx_s8_sdot4_r2.cuh`)

1. **RX 6800 (`gfx1030`) `INT8` vs `FP16` microbenchmarks (`/tmp/i8_bench.cu`, `/tmp/i8_sol.cu`, `/tmp/s8_sdot4_ablate.cu`):**
   - Raw independent ALU peak: `sdot4` **`67.2 TOPS`** vs `fdot2` **`30.2 TF/s`** (**`2.23×`**).
   - `rocBLAS` `INT8` (`HIP_R_8I → HIP_R_32I`, all `76/76` Tensile solutions on `gdp_in 4096`): capped at **`32.8 TOPS` (`13.028 ms`)** vs best `rocBLAS` `FP16` `sol=-1086328245` **`27.4 TF/s` (`15.588 ms`)** (`1.20×` only, and loses per-64 `S8_K` weight scales). Batched MoE `rocBLAS` `INT8` (`NN`) was `0.93–1.17×` (`23–34 TOPS` vs `23–30 TF/s`), so MoE stays on FP16.
   - **Custom `S8_K` tiled `sdot4` GEMM** (`BM=128, BN=64, BK=64`, 256 threads, double-buffered transposed LDS `sA[2][16][128]`/`sB[2][16][64]`, `109` VGPRs, `26,112 B` LDS, **exact per-64 weight scales**):
     - `gdp_in 4096` (`M=4096, N=16896, K=3072`): **`11.79 ms` (`36.1 TOPS`)** vs `noscale` `10.87 ms` (`39.1 TOPS`) — **`1.41×`** faster than `rocBLAS` `FP16` default (`16.60 ms`, `25.7 TF/s`) and **`1.11×`** faster than `rocBLAS` `INT8` (`13.03 ms`).
     - Also measured (`M=4096`, `bf16` out): `gdp_wo` `2.34 ms` (`33.1 TOPS`), `w1` `9.15 ms` (`33.8 TOPS`), `w2` `9.34 ms` (`33.1 TOPS`).
2. **Engine integration (`ncx_s8_sdot4_r2.cuh`, opt-in `NCX_R2_SDOT4_S8=1`):**
   - Dynamically quantizes BF16 `X[M, K]` per 64-element group (`k_quant_x_s8_per64`, fused warp `FWHT-128` + optional fused `clamped_relu2`, 0 LDS, 0 barriers) using half-warp `absmax` shuffles.
   - Preserves `w.q` / `w.sc` untouched in VRAM with **zero weight dequantization or re-quantization**. Reuses the existing `128 MiB` `nc_r2_f16_get_scratch` buffer (0 extra VRAM allocated; activates for `M >= 64, (K & 127) == 0, (N & 3) == 0`).
3. **Verified `Compact.strata` results (`128K` ctx, `pg=10`, `ssd=0`, `16K` prefill):**
   - Profiled (`NCX_LM_PROF=1 NCX_MIX_PROF=1 NCX_GDP_SUBPROF=1`):
     - `gdp w_in`: `2,873.5 → 2,003.7 ms` (**`-869.8 ms`, `-30.3%`**)
     - `gdp_wo`: `292.2 → 229.6 ms` (`-21.4%`), `dsa_wo`: `160.4 → 138.3 ms` (`-13.8%`), `dsa`: `1,210.3 → 1,158.7 ms` (`-4.3%`)
     - `dffn`: `490.5 → 372.3 ms` (`-24.1%`), `B3_up+sh`: `1,294 → 1,065 ms` (`-17.7%`)
     - Total GPU: `11.52 s → 10.21 s` (`0.623 ms/tok`), `rtr+dn`: `554.2 → 653.2 ms`
   - Clean unprofiled `off/on/on/off` (`--ids 16384,16384`):
     - `OFF` (`969150de2` flags): cold `12.02 / 12.03 s` (**`1,362.5 t/s`**), warm `11.65 / 11.68 s` (**`1,404.5 t/s`**)
     - `ON ` (`+ NCX_R2_SDOT4_S8=1`): cold `10.64 / 10.76 s` (**`1,531.2 t/s`**, **`+12.4%`**), warm `10.39 / 10.40 s` (**`1,575.9 t/s`**, **`+12.2%`**, peak `1,581.0 t/s` — **`3.22×` default `489.6 t/s`**).
4. **Real long-prompt accuracy check (`gen`, `FP16` vs `sdot4`):**
   - `prompt[0]` (`1,145` tok, quicksort summary): **`45/45` leading tokens exact match**, then `"the pivot choice is poor."` vs `"partitions are highly unbalanced."` (prefill `2.44 → 2.24 s`, `-200 ms`).
   - `prompt[1]` (`775` tok, merge sort complexity): **`16/16` leading tokens exact match**, then coherent non-repeating continuation mentioning `Timsort`.
5. **Not run:** CUDA/SYCL builds (HIP-guarded); tuning `sdot4` above `36.1 TOPS` (toward the `67.2 TOPS` raw peak); custom `sdot4` MoE kernel (`MXFP4`/`S3_K`/`E8P`).
   - Deployed to `build-nemochonk-gsq/strata-nemochonk` and enabled `NCX_R2_SDOT4_S8=1` in `start-compact.sh`.

### Decode Profile & `NCX_CPU_INT8=1` Check on `ccdf2cb49` (`Compact.strata`, `512p → 256g`, `128K` ctx, `pg=10`, `ssd=0`)

- **`NCX_CPU_INT8=1` A/B (`off/on/on/off`, unprofiled, synthetic prompt `0`, `ssd=0`):**
  - `OFF` (`fp32`): `54.06 / 53.94 t/s` (**mean `54.00 t/s`**, `hit=0.795`)
  - `ON ` (`int8`): **`55.17 / 55.10 t/s`** (**mean `55.14 t/s`**, **`+1.14 t/s` / `+2.1%`**, `hit=0.794`). *(Previously hurt `DMTP-5` acceptance, so plain decode only.)*
- **GPU-timed decode profile (`NCX_PROF=1 NCX_W1W2_SUBPROF=1`, `fp32`, `18.581 ms/tok`, `48.66 t/s` profiled):**
  - `g_in` **`4.524 ms`** (`24.3%`) — `S8_K` `k_gemv_q8h` (`RW=4`, DPP); together with `ffn_dense` (`0.971 ms`, `5.2%`), `mixer_gdp` (`0.866 ms`, `4.7%`), and `mixer_dsa` (`0.447 ms`, `2.4%`) = `6.808 ms/tok` (`36.6%`, near RX 6800 VRAM peak).
  - `x_combine` **`3.429 ms`** (`18.5%`) — waiting on CPU AVX2 misses (`~20.5%` miss rate).
  - `x_w1` **`1.604 ms`** (`8.6%`) + `x_w2` **`1.554 ms`** (`8.4%`) = `3.158 ms` (`17.0%`).
  - `moe_router` **`1.202 ms`** (`6.5%`), `x_prep` **`1.082 ms`** (`5.8%`), `dsa_idx` **`0.701 ms`** (`3.8%`), `moe_norm_up` **`0.681 ms`** (`3.7%`), `g_fused` **`0.580 ms`** (`3.1%`), `g_pre` **`0.297 ms`** (`1.6%`), `dsa_mqa` **`0.182 ms`** (`1.0%`), `pre`+`moe_experts`+`ffn_moe_rest`+`other`+`lastnorm` `0.481 ms`.
  - Pool layer step (`7,168` steps): D2H + sync wait `357.7 us`, host work after sync **`35.1 us`** (`~0.98 ms/tok` across 28 MoE layers).

### TODO — `Compact.strata` Next Steps (RX 6800 `gfx1030`)

**Prefill (`1,531 t/s` cold / `1,576 t/s` warm `16K`, `10.40s`):**
- [ ] **Tune `k_s8_gemm_128x64_r2` (`36.1 → ~48–55 TOPS`, est. `-700 to -1,000 ms`):** inspect ISA (`llvm-objdump`), fix `sB` `ds_read_b128` bank conflicts and transpose `ds_write_b32` overhead, test occupancy/tile variants.
- [ ] **Batched `sdot4` MoE (`w1g + w2g = 2,810 ms`, #1 remaining bucket, est. `-500 to -1,100 ms`):** replace FP16 batched decode+GEMM with `int8` + per-64 scale + batched `sdot4`; `2×` smaller scratch also doubles `M` capacity in `128 MiB` Infinity Cache (`ovf → 0`).
- [ ] **Investigate `rtr+dn` jump (`554 → 653 ms`) and BF16 `up`/`down`/`gate` (`~1.1 s`, est. `-250 to -400 ms`).**
- [ ] **Faster `pp_end()` restore (`346 ms → ~120 ms`) and async `pp_shadow` D2H (`168 → ~50 ms`)** — est. `-150 to -220 ms` cold/warm, zero accuracy change.
- [ ] **Live multi-turn `--serve` smoke check on `ccdf2cb49`** (verify RAM headroom `~25.5 / 31.2 GiB` and latency via `start-compact.sh`).

**Decode (`54.0 t/s` `fp32` / `55.1 t/s` `NCX_CPU_INT8=1`, `512p → 256g`, `ssd=0`):**
- [ ] **Attack `x_combine` (`3.429 ms/tok`, `18.5%` — #1 headroom):** sweep `NCX_CPU_MAX_PINNED`/`PAGEABLE`/`ADMIT`/`PROMO_BUDGET`, test SMT/thread count on Ryzen 7 3700X (8 vs 16 threads), and profile AVX2/int8 CPU expert kernel throughput.
- [ ] **Trim `pool layer step` host work (`35.1 us × 28 ≈ 0.98 ms/tok`) & `x_prep` (`1.082 ms/tok`, `5.8%`).**
- [ ] **Validate `NCX_CPU_INT8=1` quality on real-text prompts** (plain decode only; re-check `DMTP-5` separately on `ccdf2cb49`).
- [ ] **Re-sweep `NCX_HIP_Q8H_RW` (`4` vs `8`), `W1R`/`W2P`, and `g_pre`+`g_in` fusion** (`g_in` `4.524 ms`, `x_w1+x_w2` `3.158 ms`, `g_pre` `0.297 ms`).
- [ ] **Check `moe_router` (`1.202 ms`) + `moe_norm_up` (`0.681 ms`)** (`10.1%` combined BF16 `M=1` + norm/topk).

**Housekeeping:**
- [ ] Note/validate CUDA and SYCL builds (HIP-guarded paths) and run `python tools/check` before any upstream PR.

---

## Consolidated `GSQ-RCO IQ3_XXS` Summary & Milestones (merged from `NOTES_RX6800_MISTRAL5_IQ3_XXS.md`)

Model: `NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_XXS.gguf` (**34.47 GiB**, `30.49 GiB` packed experts, 40 blocks, 28 MoE x 512 experts, 32 GDP + 8 DSA layers, `H=3072`, `LAT=768`, `IDIM=4096`, `TOPK=10`, **0 embedded MTP tensors**).
- `ffn_up_exps` (28): `IQ3_S` (12), `IQ3_XXS` (10), `IQ2_S` (5), `IQ2_XS` (1) — zero `MXFP4`
- `ffn_down_exps` (28): `IQ3_XXS` (11), `IQ2_S` (8), `IQ2_XS` (6), `IQ2_XXS` (2), `IQ3_S` (1) — zero `Q2_K` / `IQ1_M`
- GDP `w_in` (32): `IQ4_XS` / `IQ3_S` / `IQ3_XXS` / `IQ2_S` / `IQ2_XS` / `Q4_K`; dense/latent/DSA `attn_q` & `attn_output`: `Q8_0`; `output.weight`: `IQ4_XS`
- Recommended launcher flags (`--ctx 131072`, `NCX_KV_TYPE=bf16`, `NCX_CPU_INT8=0`, `SDOT4=0`, `drafting=off`, `Swap: 0B`): `--ram-gib 14 --cpu-experts 8 --vram-gib 15.3`, `NCX_PAGEABLE_RAM_GIB=10`, `NCX_RAM_KEEP_GIB=4`, `NCX_DROP_MAP_RSS=1`, `NCX_DIRECT_IO=1`, `NCX_CPU_MAX_PINNED=4`, `NCX_CPU_MAX_PAGEABLE=10`, `NCX_PROMO_BUDGET=1`, `NCX_ADMIT_MARGIN=8.0`, `NCX_CPU_ADMIT=6`, `NCX_CPU_SPIN_US=1500`, `NCX_PP_CHUNK=4096`, `NCX_PP_BG=1`, `NCX_SERVE_SUPER=1`, `NCX_GDP_FULL_SOLVE=1`, `NCX_GDP_WY_R2=2`, `NCX_R2_SB=1`, `NCX_R2_DSA=1`, `NCX_R2_F16_GEMM=1`, `NCX_R2_MOE_F16=1`, `NCX_MOEF16_TIGHT=1`, `NCX_MOEF16_SPLIT=1`, `NCX_MOEF16_OVH=400`, `NCX_MOEF16_DEC=100`, `NCX_PP_RESTORE_FAST=1`, `NCX_PP_SHADOW_PACK=1`, `NCX_PP_LM_MAX=49152`, `NCX_PP_LM_FRAC=0.38`, `NCX_GDP_IN_FUSE=1`, `NCX_HIP_M1_FAST=1`, `NCX_HIP_M1_K12K=1`, `NCX_HIP_BF16_M1_FAST=1`, `NCX_HIP_BF16_M1_RW=4`, `NCX_ASYNC_PACK_WAIT=1`, `NCX_EARLY=1`.
- Official sampling: `temperature=1.0`, `top_p=1.0`, `min_p=0.005`, `top_k=0`, no penalties, `reasoning_effort=high`.

Pre-`v0.2.44` milestone progression (`IQ3_XXS`, RX 6800, `128K` ctx, lossless):

| Commit | Change | `pp` 4K | `pp` 16K | `pp` 32K | `pp` 48K | Decode (`tg`) |
|---|---|---:|---:|---:|---:|---:|
| Baseline | Stock RX 6800 defaults | — | `947.7` cold / `1,026.6` warm | — | — | `48.74 t/s` |
| `310997486` | `ncx_moe_f16_r2` 28/28, `GDP_IN_FUSE`, AVX2 `grid_indices`, opt-in `sdot4` | — | `1,399.3` (`SDOT4=0`) / `1,529.7` (`SDOT4=all`) | — | — | `52.51 t/s` |
| `b1a733f4a` | Per-size-class victim cache, `PPReadPool::is_done()`, `k_dec_iq_f16_r2<CODE>` | `944.9` | `1,398.2` | `1,454.3` | `1,409.3` (`46.4 GiB` PCIe) | `52.85 t/s` |
| `LM_MAX=49152` | Single-pass super-chunk up to 48K (`FRAC=0.38`) | `947.0` | `1,399.6` | `1,453.8` | `1,449.5` (`23.8 GiB` PCIe) | `52.97 t/s` |
| `5ebabf4ba` | `k_mqa_prefill_whole_row_r2` `tile=16` + `dsa_idx` `split-N=2` | `933.5` | `1,404.5` | `1,458.4` | `1,454.0` | `53.35 t/s` |
| `28e70794e` | Opt-in native `.gguf` MTP sidecar loader (`--dmtp5 *.gguf`) | — | — | — | — | Plain unchanged |
| `64c32d2e9` | 4-acc dense `M=1` AVX2 `IQ*` CPU decode (`maxd=0.0e+00`) + `NCX_ADMIT_MARGIN=8.0` | `930.0` | `1,402.5` | `1,458.1` | `1,455.0` | `54.99–55.42 t/s` |

Long-context needle-in-a-haystack (`64c32d2e9`, `SDOT4=0`, `BF16` KV): 16K/32K/64K PASS; 102K (`101,988` tok, cold) PASS (`1,342.0 t/s` pp, `38.1 t/s` tg); 128K (`127,468` tok, `cache_n=49,152`) PASS (`1,250.1 t/s` pp, `41.9 t/s` tg, `28 GiB` RSS / `2.8 GiB` avail, `15.29 / 15.98 GiB` VRAM).

Pre-`v0.2.44` `golden` (1,403 real prose/code/math positions, `g_unopt` teacher):
- `g_def` (`SDOT4=0`): `med_KLD=0.0015`, `p95=0.1055`, `top1=95.08%`, `top5=99.57%`, `NaN/Inf=0` (single `q0[291]` outlier is a borderline MoE router tie flipped identically by `WY_R2=2`, `R2_SB=1`, `R2_DSA=1`).
- `SDOT4=all`: degraded code NLL `+0.0611` (`2.3726 -> 2.4338`) due to per-32 `int8` activation quantization outliers; kept off.

Pre-`v0.2.44` speculative decoding (`real_prompts.json`, `gen 128`, 16 GiB RX 6800):
- GSQ `mtp-MXFP4.gguf` (`3.3G` on disk, `352 MiB` `hot=64`, `1,780 MiB` `hot=512`): `spec` `x0.80` (`22.8` vs `28.6 t/s`), `spec2` `x0.98` (`49.0` vs `49.8 t/s`, `hot=64`) / `x0.88` (`hot=512`).
- `DMTP5.strata` (`1.1G` on disk, `370 MiB` `hot=64`, `1,106 MiB` `hot=512`): `spec` `x0.85` (`24.6` vs `29.0 t/s`), `spec2` `x0.97` (`48.5` vs `49.8 t/s`, `hot=64`) / `x0.97` (`hot=512`).
- Conclusion: kept `drafting: "off"` — multi-token verify (`T2` = `1.55–1.62x` `T1`) pulls extra cold experts while stealing VRAM from the main hot pool.

Ruled-out pre-`v0.2.44` knobs: `NCX_CPU_INT8=1` (`53.45` vs `53.88` on `IQ3_XXS`), `ram15/pg9`, `NCX_PP_STAGE=128`, `NCX_PP_LM_MAX=65536` (`Swap: 0B` stall), `split-N=2` on FP32 router, `NCX_HIP_BF16_M1_RW=2`, `NCX_TOPK_WARP=1`, `--cpu-experts 12/14/16` (tied or slower than `8`), `NCX_PROMO_BUDGET=0/2`, `NCX_CPU_MAX_PINNED=0/1/2/3/5/8`, `NCX_ADMIT_MARGIN=12.0`.

Published model-card comparison: `GSQ-RCO IQ3_XXS` (`34.47 GiB`, 5-benchmark avg `85.69` vs base `85.88` = `99.8%` recovery) vs Strata `Compact` (`35.53 GiB`, Golden-36 `KLD mean=0.0418`, `top-1=94.58%`, `top-5=99.74%`).

---

## 2026-12-28 Session: Upstream `v0.2.44` Merge, `ROCm 10.2.0` & Ceiling Benchmarks (`GSQ-RCO IQ3_XXS`)

### 1. Branch cleanup & upstream `v0.2.44` merge
- Added `upstream` (`Niko1221/Strata`), fast-forwarded `main` to `464a7bde8` (`v0.2.44`, engine `0.1.96`).
- Merged `upstream/main` into `rx6800/mistral5-nano-gsq-rco` at **`9d4c32add`** (cleanly resolved 9 conflicted files in `engine/src/nemochonk/ncx/`; preserved `f32`/`f64` `d_lm_zacc` compatibility, `bg_join()` on early abort, `launch_gdp_in_hip_m1` HIP guard, and `NCX_SERVE_SUPER` opt-in).
- Created clean `rx6800/qwen4-35b-gsq-rco` off `464a7bde8` (left as-is). Archived old refs (`archive/main-0.2.31`, `archive/mistral`, `archive/mistral-gsq-rco-rx6800`).
- Upstream `v0.2.44` `Strata 28x512` routing prior (`ncx_gguf_prior.hpp`) jumped decode hit rate **`0.614 -> 0.778`**, cut decode fetch `9.44 -> 2.65 GiB`, and lifted decode **`55.4 -> 61.8–62.0 t/s`** (`ssd=0`, `4,930` hot slots).

### 2. Post-update `rocBLAS` fix: self-contained `ROCm 10.2.0` (`gfx103X-all`)
- openSUSE Tumbleweed `20261227` updated `librocblas5` to `7.14.1-1.1`, shipping only `TensileLibrary_lazy_gfx10-3-generic.dat` (broke `gfx1030` lookup and dropped 16K prefill to `497.3 t/s`).
- Installed AMD's official `therock-dist-linux-gfx103X-all-10.2.0.tar.gz` (`2.70 GiB`, native `gfx1030` Tensile library + `librocblas.so.5.8`) self-contained at `/home/user/.local/share/rocm-10.2/` (zero system package changes).
- Wired `build-nemochonk-gsq/strata.json` to `build-nemochonk-gsq-v0244/strata-nemochonk` + `lib_dirs: ["/home/user/.local/share/rocm-10.2/lib"]` + `ROCBLAS_TENSILE_LIBPATH`.

### 3. Clean `v0.2.44 + ROCm 10.2.0` baseline (lossless: `KV=bf16`, `CPU_INT8=0`, `SDOT4=0`, `drafting=off`)
- `4K` pp: **`830.9–871.6 t/s`** (`4.70–4.93s` warm, `408–414 ms` restore; `496.1 t/s` on first cold Tensile load)
- `16K` pp: **`1,295.8–1,333.7 t/s`** (`12.28–12.64s`, `939–943 ms` restore)
- `32K` pp: **`1,385.2–1,393.1 t/s`** (`23.52–23.66s`, `1,625–1,627 ms` restore)
- Decode (`128g`): **`61.82–61.99 t/s`** (`hit=0.778`, `fetched=2.65 GiB`, `ssd=0`, `VRAM 15.52 GiB`, `RAM 27.98 GiB`)
- Lossless `golden` check (`512` real tokens vs `unopt`): `NaN/Inf=0`, **`top1=97.27%`**, **`top5=100.00%`**, `KLD mean=0.002508 med=0.000583 p95=0.014226 max=0.043498` (well inside Strata's `docs/QUANTS.md` CUDA-vs-HIP same-file diff of `94.5%` top-1 / `0.038` mean KL).
- Profiles: `16K` `NCX_MOEF16_PROF=1` (140 calls, 2,456 batches, `eff=87.4%`): `w1g=1539.3 w2g=1625.0 (sum=3826.0 ms)`, `bc=8: ms=1951.6`. Decode `NCX_PROF=1` (`16.866 ms/tok` prof): `x_combine 3.899 ms` (`cpool->wait()` streaming `~133 MiB/tok` at `~34 GB/s` DDR4), `g_in 3.386 ms`, `x_w1 2.189 ms`, `x_w2 1.115 ms`.
- Upstream `PREQ=1` (`fast3k`) confirmed `+2.06 t/s` (`53.77 -> 55.83 t/s` prof); `NCX_GDP_SCAN=1` beat `=2` at 4K (`434.4` vs `395.5 t/s` on `7.14.1`).

### 4. Ceiling experiments evaluated & not kept (repo kept clean at `9d4c32add`)
All experimental edits were reverted and `build-nemochonk-gsq-v0244/strata-nemochonk` was rebuilt cleanly from `9d4c32add`:

| Experiment | 16K pp | 32K pp | Decode (128g) | Outcome / Why not kept |
|---|---:|---:|---:|---|
| `NCX_PP_NT_COPY=1` (AVX2 `_mm256_stream_si256` in `PPReadPool`) | — | — | `44.16 t/s` (`-28.6%`) | Cut 4K `restore` issue `408 -> 281 ms`, but regressed 4K pp (`4.70 -> 4.96s`) and decode (`61.82 -> 44.16 t/s`). Reverted. |
| `NCX_MOEF16_TUNED=1` (Tensile autotuner, `294/443` shapes beat default) | `1,367.1 t/s` (`+2.5%`) | `1,387.3 t/s` (`-0.4%`) | `62.18 t/s` | Real `-255 ms` MoE gain (`w2g 1625 -> 1403 ms`, `bc=8 1952 -> 1721 ms`; **note:** ROCm 10.2 returns negative Tensile indices, e.g. `-1086324782`). Marginal end-to-end gain + `~3s` cold lazy-load on 4K; reverted to keep tree clean. |
| `NCX_KV_TYPE=q8_0` (`+223` hot slots, `hit=0.794`) | `1,052.5 t/s` (`-21%`) | `1,110.1 t/s` (`-20%`) | `62.31 t/s` (`+0.5`) | Huge prefill regression for `+0.5 t/s` decode + KV quant diff risk. Kept `bf16`. |
| `NCX_R2_MOE_SDOT4=1` | `1,216.3 t/s` | `1,393.9 t/s` | `61.80 t/s` | Slower at 16K, flat at 32K, plus quant diff risk. Off. |
| `NCX_R2_SDOT4_IQ=1` alone | `1,296.8 t/s` | `1,406.7 t/s` | `61.64 t/s` | Cut 32K restore `1,625 -> 1,462 ms`; skipped to avoid quant diff risk. Off. |
| `NCX_R2_SDOT4_S8=1` alone | `1,241.0 t/s` | `1,349.3 t/s` | `61.93 t/s` | Slower alone. Off. |
| `NCX_R2_SDOT4=1` alone | `1,281.8 t/s` | `1,396.3 t/s` | `60.44 t/s` | Slight decode dip. Off. |
| `sdot4_iq + sdot4_s8 + sdot4` (`BF16` KV) | `1,388.1 t/s` | `1,486.3 t/s` | `61.77 t/s` | Fastest prefill (`+6.7%` at 32K), skipped to avoid quant diff risk. Off. |
| `sdot4_all + MOEF16_TUNED=1` (`BF16` KV) | `1,305.6 t/s` *(1.76s restore spike)* | `1,467.4 t/s` | `61.60 t/s` | Same diff-risk reason; off. |

Also note: pre-existing upstream HIP bug in `nc_unit_test.cpp` (`ncx_iq_codec.cuh` device intrinsics exposed when included from host C++); build with `--target ncx` for `strata-nemochonk`.

### 5. Final state & why stop here
- Already beating the `50 t/s` decode goal (**`61.8–62.0 t/s`**; `cpool->wait()` runs at `~80–85%` of dual-channel DDR4-3200 read BW) and near the RX 6800 prefill ceiling (**`1,334–1,393 t/s`** lossless; MoE FP16 GEMMs at `21–29 TF/s` vs `~32 TF/s` peak).
- `DMTP-5` sidecars remain on `/mnt/nvme/gguf/` (`DMTP5.strata`, `mtp-MXFP4.gguf`), kept `off` (earlier real-text acceptance `25–33%`, slower than plain decode).
- Engine code clean at `9d4c32add` on `rx6800/mistral5-nano-gsq-rco`; `python3 tools/check_no_ggml.py --sources` passed (`0 problem(s)`); `/tmp/` scratch files and `~/.cache/strata/moef16_r2_*.txt` removed.

### 6. Long-Prompt Sweep under `128K` & Serve Configuration (`v0.2.44 + ROCm 10.2.0`, lossless)
- Measured with clean `build-nemochonk-gsq-v0244/strata-nemochonk` (`--ctx 131072 --cpu-experts 8 --spec 0 --ram-gib 14 --vram-gib 15.3`, `KV=bf16`, `CPU_INT8=0`, `SDOT4=0`, `ROCm 10.2.0`, `4,930` hot slots + `128` scratch, `15.30 / 15.98 GiB` VRAM, `load 31.0s`), using 130,000 real repo tokens tokenized with `tokenizer-serve` (`NCX_BENCH_DEEP=1 --gen 64`):

| Prompt tokens | Time | Prefill speed | Restore | PCIe upload (`NCX_PP_LM_MAX=49152`) |
|---:|---:|---:|---:|---:|
| `16,384` *(cold first pass)* | `13.86s` | `1,181.8 t/s` | `931 ms` | `22.59 GiB` (`1×` pass) |
| `32,768` | `23.41s` | **`1,399.5 t/s`** | `1,613 ms` | `23.27 GiB` (`1×` pass) |
| `49,152` *(peak)* | `35.04s` | **`1,402.6 t/s`** | `2,292 ms` | `23.95 GiB` (`1×` pass) |
| `65,536` | `48.37s` | **`1,354.9 t/s`** | `1,166 ms` | `47.91 GiB` (`2×` passes) |
| `98,304` | `74.30s` | **`1,323.0 t/s`** | `2,296 ms` | `47.91 GiB` (`2×` passes) |
| `114,688` | `90.70s` | **`1,264.5 t/s`** | `1,155 ms` | `71.86 GiB` (`3×` passes) |
| **`130,000` (`~127K`)** | `103.19s` | **`1,259.8 t/s`** | `1,700 ms` | `71.86 GiB` (`3×` passes) |

- Deep decode at `130,000` tokens (`64g`): **`56.30 t/s`** (`1.14s`, `hit=0.771`, `fetched=2.24 GiB`, **`SSD reads: 0`**).
- Scaling drop from peak `48K` to `127K` is only **`-10.2%`**, driven by `1× -> 2× -> 3×` super-chunk PCIe upload passes above `NCX_PP_LM_MAX=49152`.
- **`--spec 0` serve catch:** `v0.2.44`'s routing prior raises expected hit mass to `74%` (`>= 40%` auto threshold in `ncx_main.cu:6930`), so `serve` auto-enables lossless prompt-lookup speculative decode even when `strata.json` sets `"drafting": "off"`. Explicitly added `"--spec", "0"` to `build-nemochonk-gsq/strata.json` (`args`), freeing `+4` hot slots (`4,926 -> 4,930`) and logging `serve: speculative decode off`.
- **Official sampling & agent parameters** (identical across Mistral AI model card, ISTA-DASLab `GSQ-RCO`, vLLM, and Strata): `temperature=1.0`, `top_p=1.0`, `min_p=0.005`, `top_k=0`, all penalties strictly OFF (break `[THINK]`/`[TOOL_CALLS]`), `reasoning_effort=high` default (`low` / `high` / `max`). Untracked launcher at repo root: `./run-lan.sh` (`0.0.0.0:8080`, gitignored, no API key).

### 7. Estimated Ceilings on RX 6800 (16 GiB) + Ryzen 7 3700X (31 GiB DDR4, `Swap: 0B`)

| Tier | Prefill (`32K–48K`) | Prefill (`127K`) | Decode (short / `127K`) | Trade-off |
|---|---:|---:|---:|---|
| **Current (clean `v0.2.44`, lossless)** | **`1,400–1,403 t/s`** | **`1,260 t/s`** | **`61.8–62.0 / 56.3 t/s`** | Zero extra diff, repo clean |
| **Max lossless** *(unlock `M=256` + Tensile autotuner + `k_dec_iq_f16_r2` + `Q8KBlk` cache)* | `~1,460–1,530 t/s` | `~1,310–1,370 t/s` | `~63–65 / ~58–60 t/s` | High effort for `+4–9%` pp, `+2–5%` tg |
| **Max with `sdot4` (near-lossless, opt-in)** *(custom batched `sdot4` MoE + `sdot4` trunk)* | `~1,600–1,850 t/s` | `~1,450–1,650 t/s` | `~62–65 / ~57–60 t/s` | INT8 activation quant diff (`+0.0611` code NLL on `SDOT4=all`) |
| **Hard physics roof** *(zero overhead, 100% ALU / DDR4 BW)* | `~2,400 t/s` (FP16) | `~2,100 t/s` (FP16) | `~66–72 t/s` (DDR4) | Unreachable in practice |

*(Note: `~1,460+` and `~1,600–1,850` rows are analytical estimates based on `32 TF/s` FP16 / `67.2 TOPS` raw `sdot4` and `~36–45 GB/s` DDR4 read bandwidth, not measured runs.)*
