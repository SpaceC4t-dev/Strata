# RX 6800 (`gfx1030`) Notes: Muse-Glimmer-1.5-30B GSQ-RCO

Measured runs, custom RDNA2 kernels, and hardware ceiling findings for **Muse-Glimmer-1.5-30B-GSQ-RCO (`IQ3_XXS`)** with the **DFlash `Q4_K`** drafter on the **Radeon RX 6800 16 GB (`gfx1030`)** host. See [NOTES_RX6800_GYRO.md](NOTES_RX6800_GYRO.md) and [NOTES_RX6800_QWEN4.md](NOTES_RX6800_QWEN4.md) for the sibling notes on this machine.

The `strata-glimmer` source tree is not present on this fork's `main` branch (`1158ddfa0`). All engine changes were built and committed locally on branch `opt/rx6800-gsq` in `/mnt/nvme/strata-upstream` (grafted from upstream `v0.2.41`, commit `b931c30`). The HIP backend stays **zero-BLAS** (no hipBLAS, rocBLAS, or hipBLASLt).

---

## 1. Hardware, Build, and Model Context (2026-12-24)

- **GPU:** AMD Radeon RX 6800 16 GB (`gfx1030`, RDNA2, 60 CUs, `203 W` stock `power1_cap`, no WMMA / matrix cores).
- **Host:** AMD Ryzen 7 3700X (8 cores / 16 threads), `31 GiB` RAM, NVMe storage `/mnt/nvme`.
- **Toolchain:** HIP `7.2.53211-9999`, Clang `22.0.0.rocm` (`-DCMAKE_CXX_COMPILER=/usr/lib64/rocm/llvm/bin/clang++`). GCC 16 failed to compile `glimmer_main.cpp` against `amd_hip_bf16.h` (`__builtin_elementwise_fma` undeclared).
- **Baseline prebuilt binary:** `/mnt/nvme/strata-glimmer-rx6000/strata-glimmer` (`version 0.1.93`, commit `2881af964849`, `rocm10.1.0-x86_64`, archs `gfx1030;gfx1031;gfx1032`).
- **Optimized local binary:** `/mnt/nvme/build-glimmer-rx6800/strata-glimmer` (`Release`, `STRATA_ENABLE_HIP=ON`, `STRATA_ENABLE_CUDA=OFF`, `CMAKE_HIP_ARCHITECTURES=gfx1030`, `-O3 -march=native` / `-O3`).
- **Target model:** `/mnt/nvme/gguf/muse-glimmer/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf` (`12,627,774,976` bytes / `11.75 GiB`: `BF16` `token_embd` `2.50 GiB`, non-embedding `9.25 GiB`; `layers=52, hidden=6656, ffn=19968, heads=32, kv_heads=2, vocab=202048`).
- **Drafter:** `/mnt/nvme/gguf/muse-glimmer/dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf` (`1,883,988,992` bytes / `1.74 GiB`: `layers=5, heads=32, kv_heads=8`, `1.34 GiB` `Q4_K` + `0.40 GiB` `BF16`).
- **Default test flags:** `--kv q8_0 --kv-swa q8_0 --suffix 0`.

---

## 2. Bottlenecks Found in the Stock RDNA2 Path

1. **DFlash verify read weights up to 6× per block:** On non-WMMA GPUs, `launch_glimmer_gemv_q8_1_t` chunked `T` by 3 (`ceil(16/3)=6` weight passes for `T=16`), while `k_hip_wmma_q256` only targets RDNA3/RDNA4.
2. **Naive `R=1` multi-token GEMV (`r1_mt`) thrashed L1/L2:** Without LDS staging, it re-read `X_q8_1` per output row and repeated weight unpacks across tokens.
3. **Slow prefill path (step 4b):** Stock RDNA2 prefill dequantized weights to FP16 and called a naive scalar FP32 `64×64×16` GEMM (`k_hip_dense_tiled_gemm<1>`).
4. **Slow BF16 drafter projections:** DFlash's `225 MB` of `BF16` `conv_proj` / `selector_hidden` tensors fell through to an unvectorized path (`avg_draft` `17.24 ms`).
5. **128K `iq_repack` reserve skipped over half of the matrices:** On Linux discrete GPUs, `glimmer_hip_engine.cu` reserved `max(768 MiB, total_b / 16)` (`1,024 MiB` on 16 GiB). At 128K context this left only `111/239` matrices repacked for `--kv q8_0` (`45.11 tok/s`) and `192/239` for `--kv q4_0` (`59.49 tok/s`).
6. **`draft-k=7` silently falls back to `15`:** `glimmer_hip_engine.cu` only accepts `4`, `8`, or `15`.

---

## 3. Code Changes (`opt/rx6800-gsq` in `/mnt/nvme/strata-upstream`)

Modified `3 files (+642 / -10)` and added `2 files`:

- `engine/src/glimmer/CMakeLists.txt` (`+1`): added `hip/glimmer_rdna2_gemm.cu`.
- `engine/src/glimmer/hip/glimmer_hip_quant.cu` (`+583`):
  - Added `k_glimmer_gemv_q8_1_r1_mt` (`GLIMMER_RDNA2_VERIFY=1`) and `k_rdna2_q81_sb256_mt` (`GLIMMER_RDNA2_VERIFY=2`, default on non-WMMA GPUs via runtime `hip_compat::gcn_has_wmma(prop.gcnArchName)` check).
  - `k_rdna2_q81_sb256_mt` is a Wave32 `sdot4` multi-row verify kernel (`T=4..16`, `TC=8/16`, `R=2, WPB=8`) covering all 10 Muse-Glimmer/DFlash quant types (`Q2_K`, `Q3_K`, `Q4_K`, `IQ4_XS`, `Q8_0`, `Q2_0`, `RP_Q2`, `RP_Q3`, `RP_Q4_IQ3S`, `RP_Q4_IQ3XXS`). It stages `X_q8_1` once into bank-conflict-free `[k][jg][lane][t_sub]` LDS for `ds_read_b128` broadcasts, unpacks weights once before the token loop (`rdna2_unpack_blk32<QT>`), and precomputes `Q2_K`/`Q4_K` block sums during staging. `Q2_K` uses `ld_cs_u32` due to its `84 B/sb` 4-byte alignment.
  - Routed `Q8_0` `wkv` (`N<=512`) through `k_rdna2_q81_sb256_mt<Q8_0, 8/16, 1, 8, SWIGLU_UP>` instead of `ksplit` (`qt=8`: `72.8` -> `97.3 GB/s`).
  - Kernel resources: `V=91..122`, `SP=0`.
- `engine/src/glimmer/hip/glimmer_rdna2_gemm.cuh` (`2.8 KB`) & `glimmer_rdna2_gemm.cu` (`56 KB`):
  - `k_rdna2_dense_gemv_vec`: `uint4` (8-elem) vectorized `BF16`/`FP16` weight-once GEMV for `M<=16`, plus `k_rdna2_dense_gemm_64x64` for `M>16`.
  - `k_rdna2_quant_x_soa_i8` + 10 `k_deq_i8p16_*` kernels (`V=14..26`, `SP=0`, `Occ=16`): lossless exact `int8` unpack for `RP_Q4_IQ3S`, `RP_Q4_IQ3XXS`, `RP_Q3`, `RP_Q2`, `Q3_K`, `IQ4_XS`, `Q8_0`, `Q2_0`, and symmetric `p16` `int8` for `Q2_K`/`Q4_K`.
  - `k_rdna2_gemm_i8_bk64_sdot4`: `128×64`, `TM=8, TN=4, BK=64` for `M>=256` (`V=108..109`, `SP=0`, `LDS=14848`, `Occ=9`) and `64×64`, `TM=4, TN=4` for `M<256` (`V=61..63`, `SP=0`, `LDS=10240`, `Occ=16`). `K_GROUP=32` for `qt 52/53/23/8/42`, `K_GROUP=16` for `qt 51/50/11/10/12`, `SWZ=0`.
  - Opt-in `GLIMMER_RDNA2_PREFILL_G=64|128` (`k_quant_x_soa_i8_pg`, `k_repack_i8_p16_to_pg`, `k_rdna2_gemm_i8_pg_sdot4`). Default is `G=0` (exact `p16`/`p32`).
  - Env-gated profiler `GLIMMER_RDNA2_GEMM_PROF=1`.
- `engine/src/glimmer/hip/glimmer_hip_engine.cu` (`+68 / -10`):
  - Added `ActBufFormat::SoaI8` and dispatched `!w.has_wmma` `F16`/`BF16` GEMMs to `rdna2_gemm::gemm_f16`/`gemm_bf16`.
  - Dispatched prefill step 4b (`T>16`, `(K&255)==0`, `supports_i8p16_qtype(qt)`) using the full `w.tile_deq_pool_bytes` (`32 MiB` instead of `16 MiB` half-panel, since same-stream execution uses one panel at a time).
  - Defaulted `enable_kv_flash_fp32 = true` on non-WMMA GPUs (saved `578 ms` on `pp2048`).
  - Lowered Linux discrete-GPU `iq_repack` reserve from `max(768 MiB, total_b / 16)` (`1,024 MiB`) to `max(256 MiB, total_b / 64)` (`256 MiB`), keeping the `256 MiB` per-matrix transient floor. All `239/239` matrices now repack at 128K context for both `q8_0` and `q4_0`.

### Environment Switches

| Variable | Default (RX 6800) | Purpose |
| --- | --- | --- |
| `GLIMMER_RDNA2_VERIFY` | `2` (`0` on WMMA) | `0`=stock chunk-3, `1`=`r1_mt`, `2`=`k_rdna2_q81_sb256_mt` |
| `GLIMMER_RDNA2_PREFILL` | `1` | `0` disables `int8` `sdot4` prefill step 4b |
| `GLIMMER_RDNA2_PREFILL_G` | `0` (exact `p16`/`p32`) | Opt-in `64` or `128` coarser weight scale group (faster, lossy) |
| `GLIMMER_RDNA2_GEMM_PROF` | `0` | `1` prints `quant` / `deq` / `gemm_p32` / `gemm_p16` totals |
| `GLIMMER_KV_FLASH_FP32` | `1` (`0` on WMMA) | `0` disables FP32 flash KV prefill path |
| `GLIMMER_IQ_RESERVE_MIB` | `256` (Linux dGPU) | Override free-VRAM reserve for `iq_repack` |

---

## 4. Measured Benchmarks

### Progression at 32K Context (`Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS`, DFlash `draft-k=15`, `181 -> 128`)

| Stage | DFlash TG (tok/s) | `pp_target` (ms) | `pp_taps` (ms) | `avg_draft` (ms) | `avg_target` (ms) | `pp512` (tok/s) | `pp1024` (tok/s) | Exact ID match |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Prebuilt binary (`0.1.93`, plain `T=1`: `24.31`) | `36.64` | — (`pp181`: `4,371`) | `138.3` | `29.30` | `171.35` | `76.7` (`6.676 s`) | — | — |
| Baseline local `gfx1030` build | `36.78` | `4,133.07` | `127.83` | `28.89` | `171.13` | `71.1` (`7.204 s`) | — | ref |
| `v1b`: `r1_mt` | `47.50` | — | — | `21.90` | `132.50` | — | — | match |
| `v2`: `k_rdna2_q81_sb256_mt` | `78.97` | — | — | `17.24` | `74.62` | — | — | match |
| `v3`: `+ sdot4` `64×128` prefill + BF16 GEMV | `83.35` | `1,281.72` | `33.63` | `11.94` | `74.96` | `220` (`2.330 s`) | `244` (`4.199 s`) | match |
| `v4`: `bk64 128×64 8×4` + `64×64` (`M<256`) | `87.52` | `825.96` | `18.70` | `12.10` | `70.42` | `308` (`1.661 s`) | `345` (`2.964 s`) | match |
| `v5`: full `32 MiB` panel (`SWZ=1`) | — | — | — | — | — | `361` (`1.419 s`) | `364` (`2.817 s`) | — |
| **Final build** (`--profile-ops` on 32K) | **`83.40`** | **`701.45`** | **`13.00`** | — | — | — | — | **128/128** |

*Note:* The prebuilt binary also measured DFlash `draft-k=4` at `46.49 tok/s` and `draft-k=8` at `48.12 tok/s`. On `v3`, adding `GLIMMER_KV_FLASH_FP32=1` dropped `pp512` from `2.330 s` to `2.301 s`. On `v5`, `pp2048` dropped from `6.166 s` to `5.589 s` (`-578 ms`) with `GLIMMER_KV_FLASH_FP32=1`. The `32K` final-build run included `--profile-ops` overhead; see `128K` below for the unprofiled DFlash throughput (`87.69 tok/s`).

### Per-Quant Verify Speedup (`T=16`, baseline -> `v2` `sb256_mt`)

| Quant | Baseline (ms) | `sb256_mt` (ms) | Speedup |
| --- | ---: | ---: | ---: |
| `Q2_K` | `27.27` | `6.28` | `4.34×` |
| `Q3_K` | `22.61` | `5.95` | `3.80×` |
| `lm_head` | `9.10` | `2.77` | `3.28×` |
| `IQ4_XS` | `11.22` | `3.60` | `3.12×` |
| `Q2_0` | `3.46` | `1.43` | `2.42×` |
| `RP_Q4_IQ3XXS` | `28.73` | `12.49` | `2.30×` |
| `RP_Q4_IQ3S` | `27.86` | `12.22` | `2.28×` |
| `RP_Q2` | `8.21` | `3.95` | `2.08×` |
| `RP_Q3` | `33.55` | `16.53` | `2.03×` |

In the final build, routing `Q8_0` `wkv` (`N<=512`) to `sb256_mt` moved `qt=8` from `72.8` to `97.3 GB/s` (`1.821 ms`).

### 128K Context Profile (Final Build, Short Prompts)

| Run | Repacked | VRAM Used / Free | `pp_target` (ms) | `pp_taps` (ms) | `avg_draft` (ms) | `avg_target` (ms) | TG (tok/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DFlash `kv=q8_0` **before** reserve fix | `111/239` | — | `1,336.39` | — | — | `126.36` | `45.11` |
| **DFlash `kv=q8_0` final** (`181 -> 128`) | **`239/239`** | `14.87 / 0.56 GiB` | **`701.95`** | **`13.02`** | **`12.13`** | **`70.21`** | **`87.69`** |
| DFlash `kv=q4_0` **before** reserve fix | `192/239` | — | — | — | — | — | `59.49` |
| **DFlash `kv=q4_0` final** (`181 -> 128`, `18` rounds) | **`239/239`** | `14.46 / 0.96 GiB` | **`702.56`** | **`13.05`** | `12.85` | `74.66` | `79.91` |
| **Plain `T=1` decode** (`512 -> 32`) | `239/239` | — | `pp_s=1.3878 s` | — | — | `decode_s=1.0368 s` | **`29.90`** |

### 128K Prefill Scaling (`kv=q8_0`)

| Prompt Length | Mode | Time (s) | Throughput (tok/s) |
| ---: | --- | ---: | ---: |
| `512` | `G=0` (exact default) | `1.3841` | `369.9` |
| `1024` | `G=0` (exact default) | `2.6415` | `387.6` |
| `2048` | `G=0` (exact default) | `5.5658` | `368.0` |
| `2048` | `G=128` (opt-in, lossy) | `4.8554` | `421.8` |

`GLIMMER_RDNA2_GEMM_PROF=1` breakdown on `pp1024` (`v5`, `2,354.7 ms` GEMM path): `quant=37.9 ms (208)`, `deq=101.1 ms (988)`, `gemm_p32=1,019.8 ms (506, 24.68 TOPS)`, `gemm_p16=1,196.0 ms (482, 22.05 TOPS)`.

Greedy 32-token parity for the opt-in coarser scale groups: `G=64` matched the first 19 tokens then diverged at token 20; `G=128` diverged at token 9. The default remains `G=0`.

### Attention `kv_splits` Sweep

- At short context (`181`, DFlash `T=16`): `kv_splits=4` (`4.91 ms`) was slower than `8` (`3.84 ms`), `16` (`4.01 ms`), and `32` (`4.26 ms`).
- At 128K context / `pos=2048` (plain `T=1`): `sp=32` (`7.27 ms`) and `sp=64` (`7.29 ms`) tied; `sp=4` was `15.03 ms`.

---

## 5. Hardware Ceiling & Why Prefill Is Lower Than MoE Models

Muse-Glimmer-1.5-30B is a **dense** model (`25.17B` active params = `50.34 GOPs/tok`). On an RX 6800 (`gfx1030`), that puts a hard compute ceiling far below sparse MoE models that touch only a few billion parameters per token.

| Microbenchmark (`gfx1030`) | Measured Rate | Notes |
| --- | ---: | --- |
| Sustained `v_dot4_i32_i8` (`sdot4`) reg-only | **`58.98 TOPS`** | `1,172 tok/s` theoretical limit at `50.34 GOPs/tok` |
| `v_dot8_i32_i4` (`sdot8`) reg-only | `42.16 TOPS` | Emulated on `gfx1030` (`0.764 ms` vs `0.297 ms`) |
| Non-foldable `hfma2` FP16 reg-only | `27.02 TFLOPS` | Same harness measured `sdot4` at `54.16 TOPS` |
| `rocBLAS` Tensile `FP16 -> FP32` (`1024×19968×6656`) | `4.20 TFLOPS` | `64.84 ms` |
| `rocBLAS` Tensile `FP16 -> FP16` (`1024×19968×6656`) | `23.83 TFLOPS` | `11.42 ms` |
| `rocBLAS` Tensile `INT8 -> INT32` (`1024×19968×6656`) | `32.02 TOPS` | `8.50 ms` |
| Custom `sdot4` `p16 bk64 128×64 8×4` (short boost) | `28.01 TOPS` | Current exact `p16` kernel shape |
| Custom `sdot4` `p32 bk64 128×64 8×4` (short boost) | `30.33 TOPS` | Current exact `p32` kernel shape |
| Custom `sdot4` `p64 bk64 128×64 8×4` (short boost) | `32.97 TOPS` | Opt-in `G=64` |
| Custom `sdot4` `p128 bk128 128×128 8×4 512t` (short boost) | `34.66 TOPS` | Tested in microbench only |
| Custom `sdot4` RAW `bk64 128×128 8×8 256t` (no scales) | `42.11 TOPS` | `+31.5%` vs `rocBLAS` INT8 |

**203 W power-cap throttling explains the remaining gap between short-boost microbenchmarks and sustained `pp1024`/`pp2048`:** during `pp2048`, clocks dropped from `2,345 MHz` to `~1,975 MHz` (`-20.2%`). Scaled directly, `30.91 × 1975/2475 = 24.67 TOPS`, matching the measured `24.68 TOPS` on `gemm_p32`.

### Rejected / Reverted Approaches

- **`i4k` K-major `ds_read_b128`:** `14.20 TOPS` vs `30.92 TOPS` due to LDS bank conflicts.
- **`SWIZZLE_M=8`:** slightly slower than `SWZ=0`.
- **`v_dot8_i32_i4` (`sdot8`):** emulated on `gfx1030` and slower than `sdot4`.
- **`128×128 8×8` with `acc_f`:** VGPR pressure/spills vs `128×64 8×4`.

---

## 6. Faster prefill at 64K context

The [engine changes and command](https://github.com/SpaceC4t-dev/Strata/blob/6725f0b/docs/GLIMMER_RX6800_PREFILL.md)
are on `opt/rx6800-gsq`. The two local HTTP profiles now use optimized
engines. Both passed local completion requests with 5 and 2,121 prompt tokens.

On the same RX 6800, these runs used 65,536 context, automatic FP16 KV,
DFlash, 2,048-token chunks and 32 greedy output tokens. The fast profile
sets `GLIMMER_RDNA2_FULL_TILES=1`, `GLIMMER_RDNA2_SINGLE_EXP=1` and
`GLIMMER_RDNA2_PREFILL_G=128`. The last two can change output. The main
profile keeps the original scale groups and softmax arithmetic.

| Synthetic prompt | Previous fast build | Updated fast build | Runs per build |
| ---: | ---: | ---: | ---: |
| 2,048 tokens | 446.5 tok/s | 452.9 tok/s | 2 |
| 4,096 tokens | 407.9 tok/s | 416.2 tok/s | 1 |

The [raw results](benchmarks/rx6800-glimmer-pp.txt) label the previous
build `gated` and the update `scale`. The update computes the valid key
range once per attention tile and loads scales with consecutive lanes.
All 32 generated IDs matched within each prompt length. These runs
compare two fast builds. They do not establish parity with original scales.

### Fused G128 weight preparation

The [follow-up build](https://github.com/SpaceC4t-dev/Strata/blob/50588ca/docs/GLIMMER_RX6800_PREFILL.md)
adds `GLIMMER_RDNA2_FUSE_RP128=1` to the fast profile. Repacked weight
types 50 through 53 now skip the intermediate panel. Other types and G64
still use a separate pass.

In the [follow-up runs](benchmarks/rx6800-glimmer-fused.txt), the same
2,048-token prompt averaged 4.52335 seconds before and 4.46855 seconds
after fusion (453 to 458 tok/s, two runs per build). With profiling on,
one 512-token run per build took 1.2854 and 1.2291 seconds respectively.
The 32 greedy IDs matched for each prompt length. The standalone GPU
test also matched all four formats against the two-pass kernel.

### G128 shared-memory layout

The [experimental kernel and test](https://github.com/SpaceC4t-dev/Strata/blob/0d94f84/docs/GLIMMER_RX6800_PREFILL.md)
add `GLIMMER_RDNA2_SWIZZLE=1` to the fast profile. On the same RX 6800
with the same FP16 cache and fusion enabled, it processed 1,733 tokens
at 479 tok/s, 2,048 at 483 tok/s and 4,096 at 440 tok/s.

In the [raw output](benchmarks/rx6800-glimmer-swizzle.txt), `fuse` is the
previous fast build, `x64` tests aligned tiles and `partial` is the final
build. At 2,048 tokens two baseline runs averaged 4.47365 s and two
aligned runs averaged 4.2425 s. The final build ran once per length.
All 32 generated IDs matched at each length.

## 7. Not Tested / Limitations

- **Full 128K-filled KV cache** was not benchmarked; 128K runs measured configuration/allocation and prompts up to `2,048` tokens.
- **Other backends and GPUs** (CUDA, RDNA3, RDNA4, SYCL, Metal, multi-GPU) were not built or tested.
- **Perplexity evaluation** for opt-in `GLIMMER_RDNA2_PREFILL_G=64|128` was not run.
- **`k_gqa_flash_prefill_q8`** (still 4 rows × 8 heads FP32) was not optimized.
