# Mistral 5 Nano GSQ-RCO on AMD Radeon RX 6800 (`gfx1030`)

This note documents the opt-in HIP/RDNA2 optimization series for running
`NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_XXS.gguf` (39 GiB) on a single
16 GiB RX 6800 with 31.2 GiB system RAM and a 128K context (`--ctx 131072`).
Every number below comes from a log or microbenchmark run on this machine.

Branch: `mistral-gsq-rco-rx6800` (based on upstream
`b931c30634583e5db46bb8ef95433b13d588c249`). All new behaviors are behind
opt-in environment flags; the default path stays unchanged.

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

## Remaining Bottlenecks & Next Ideas

1. **GDP prefill (`3.85 s`, ~36% of pure GPU time):** largest single remaining
   compute phase (conv1d vectorization, `D`+`B` concat, or larger chunk/WY math).
2. **MoE FP16 padding & scheduling (`~3.3 s` `w1g+w2g` vs `~1.95 s` ideal):**
   `eff` is `76.0%` at 16K (`24%` padding waste); tighter bucketing or
   `B=4`-preferring selection for `M > 320` could recover ~0.4–0.7 s.
3. **Cold NVMe burst wait (`1.07–1.84 s` `B2_wait_cp`):** `h_pin` (`14 GiB`)
   duplicates `~6.42 GiB` of experts that remain resident in VRAM during prefill,
   leaving `13.98 GiB` cold on NVMe. Skipping VRAM-resident experts when
   populating `h_pin` (or using 3-deep staging) would cut cold NVMe bursts
   without raising RAM usage.
4. **DSA attention (`1.21 s`):** `mqa` (`751 ms`) and `idx` (`204 ms`) are the
   main items left; `mqa` scales with context length up to 128K.
5. **Not yet tested / not run:** `32K`/`64K`/`128K` full prompt scaling runs,
   end-to-end HTTP server verification with `p11` flags, and CUDA/SYCL builds
   (all new code is guarded by `#if defined(STRATA_USE_HIP)`).
