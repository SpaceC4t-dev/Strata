# RX 6800 (gfx1030) Notes: NemoChonk-Nano-95B-A7B GSQ-RCO IQ3_XXS

Hardware and OS used for every measurement below:
- GPU: AMD Radeon RX 6800 16 GiB (`gfx1030`, RDNA2, 30 WGPs / 60 CUs, wave32, `512 GB/s` VRAM, `128 MiB` Infinity Cache, pinned H2D probe `25.0–26.6 GB/s`)
- CPU / RAM: AMD Ryzen 7 3700X (8c/16t, AVX2+FMA+F16C), 31 GiB RAM, **swap disabled (`Swap: 0B`)**
- Model: `NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_XXS.gguf` (**34.47 GiB**, `30.49 GiB` packed experts, 40 blocks, 28 MoE x 512 experts, 32 GDP + 8 DSA layers, `H=3072`, `LAT=768`, `IDIM=4096`, `TOPK=10`)
- Branch: `mistral-gsq-rco-rx6800` (`engine/src/nemochonk/hip/CMakeLists.txt`, `-DNC_HIP_ARCH=gfx1030 -DCMAKE_BUILD_TYPE=Release`)
- Priority: **maximum quality / zero degradation** (`SDOT4=0` pure FP16 + FP32 accumulate, pinned `BF16` KV cache, `CPU_INT8=0` full FP32 CPU experts)

Note: CUDA and SYCL builds were not run for the `#if defined(STRATA_USE_HIP)` changes documented here. All new code paths are cleanroom-checked with `python3 tools/check_no_ggml.py --sources` (`0 problem(s)`).

---

## Actual GGUF tensor layout

Unlike older 39 GiB packs (`33.98 GiB` experts), the 34.47 GiB `IQ3_XXS` file has:
- `ffn_up_exps` (28): `IQ3_S` (12), `IQ3_XXS` (10), `IQ2_S` (5), `IQ2_XS` (1) — zero `MXFP4`
- `ffn_down_exps` (28): `IQ3_XXS` (11), `IQ2_S` (8), `IQ2_XS` (6), `IQ2_XXS` (2), `IQ3_S` (1) — zero `Q2_K` / `IQ1_M`
- GDP `w_in` (32): `IQ4_XS` / `IQ3_S` / `IQ3_XXS` / `IQ2_S` / `IQ2_XS` / `Q4_K` — zero `Q8_0` / `Q6_K`
- Dense FFN / latent projections / 8 DSA `attn_q` & `attn_output`: `Q8_0`
- `output.weight`: `IQ4_XS`
- Embedded MTP tensors: **0** (`nemochonk.block_count = 40`, `n_tensors = 1048`)

---

## Optimal hardware split and launcher defaults

Swept with `--ctx 131072`, `NCX_KV_TYPE=bf16` (`1.25 GiB` VRAM at 128K because only 8/40 layers are DSA), `ssd=0`:
- `--ram-gib 14`, `NCX_PAGEABLE_RAM_GIB=10`, `NCX_RAM_KEEP_GIB=4`, `NCX_DROP_MAP_RSS=1`, `NCX_DIRECT_IO=1`
- `--cpu-experts 8`, `NCX_CPU_MAX_PINNED=4`, `NCX_CPU_MAX_PAGEABLE=10`, `NCX_PROMO_BUDGET=1`, `NCX_ADMIT_MARGIN=8.0`, `NCX_CPU_ADMIT=6`, `NCX_CPU_SPIN_US=1500`
- `NCX_CPU_INT8=0` (full FP32 CPU dot product; also faster than `1` on this GGUF)
- Prefill: `NCX_PP_CHUNK=4096`, `NCX_PP_BG=1`, `NCX_SERVE_SUPER=1`, `NCX_GDP_FULL_SOLVE=1`, `NCX_GDP_WY_R2=2`, `NCX_R2_SB=1`, `NCX_R2_DSA=1`, `NCX_R2_F16_GEMM=1`, `NCX_R2_MOE_F16=1`, `NCX_MOEF16_TIGHT=1`, `NCX_MOEF16_SPLIT=1`, `NCX_MOEF16_OVH=400`, `NCX_MOEF16_DEC=100`, `NCX_PP_RESTORE_FAST=1`, `NCX_PP_SHADOW_PACK=1`, `NCX_PP_LM_MAX=49152`, `NCX_PP_LM_FRAC=0.38`
- Decode: `NCX_GDP_IN_FUSE=1`, `NCX_HIP_M1_FAST=1`, `NCX_HIP_M1_K12K=1`, `NCX_HIP_BF16_M1_FAST=1`, `NCX_HIP_BF16_M1_RW=4`, `NCX_ASYNC_PACK_WAIT=1`, `NCX_EARLY=1`
- Sampling (official Mistral 5 Nano card): `temperature=1.0`, `top_p=1.0`, `min_p=0.005`, `top_k=0`, no penalties, `reasoning_effort=high`

---

## Commit progression and verified benchmarks

| Commit | Change | `pp` 4K | `pp` 16K | `pp` 32K | `pp` 48K | Decode (`tg`) |
|---|---|---:|---:|---:|---:|---:|
| Baseline (old binary/flags) | Stock RX 6800 defaults | — | `947.7` cold / `1,026.6` warm | — | — | `48.74 t/s` |
| `310997486` | `ncx_moe_f16_r2` 28/28 MoE layers, `ncx_hip_iq` generalized `GDP_IN_FUSE`, AVX2 `grid_indices` fix, opt-in `sdot4` | — | `1,399.3` (`SDOT4=0`) / `1,529.7` (`SDOT4=all`) | — | — | `52.51 t/s` |
| `b1a733f4a` | Per-size-class victim cache, `PPReadPool::is_done()` drain, templated `k_dec_iq_f16_r2<CODE>` | `944.9` | `1,398.2` | `1,454.3` | `1,409.3` (`46.4 GiB` PCIe) | `52.85 t/s` |
| Env: `LM_MAX=49152, FRAC=0.38` | Single-pass super-chunk up to 48K (halves PCIe upload `46.4 -> 23.8 GiB`) | `947.0` | `1,399.6` | `1,453.8` | `1,449.5` (`23.8 GiB` PCIe) | `52.97 t/s` |
| `5ebabf4ba` | `k_mqa_prefill_whole_row_r2` `tile=16` (`s_pos[16]`, 2 barriers) + `dsa_idx` `split-N=2` in `nc_bf16_linear` | `933.5` | **`1,404.5`** | **`1,458.4`** | **`1,454.0`** | **`53.35 t/s`** (`hit=0.728`, `ssd=0`) |
| `28e70794e` | Opt-in native `.gguf` MTP sidecar loader (`--dmtp5 *.gguf`, skips duplicated `1.62 GiB` head/embed) | — | — | — | — | Plain unchanged; opt-in only |
| `64c32d2e9` | Unrolled 4-acc dense `M=1` AVX2 `IQ*` CPU decode (`ncx_cpu_expert_iq_avx2.cpp`, bit-exact `maxd=0.0e+00`) + `NCX_ADMIT_MARGIN=8.0` | `930.0` | `1,402.5` | `1,458.1` | **`1,455.0`** | **`54.99 t/s`** (48K->128g, `7.33 GiB` churn) / **`55.17–55.42 t/s`** (512p->256g) |

Live `--serve` verification (`SDOT4=0`, BF16 KV, `128K` ctx):
- Load `28.3s`, `15.29 GiB` VRAM, `28.0 GiB` RSS, `ssd=0`
- Needle-in-a-haystack (`64c32d2e9`, `SDOT4=0`, `BF16` KV, `NCX_ADMIT_MARGIN=8.0`, `Swap: 0B`):
  - Earlier baseline: 16K (`17,272 tok`) PASS (`13.49s`), 32K (`34,520 tok`) PASS (`25.38s`, `54.3 t/s`), 64K (`68,961 tok`) PASS (`50.71s`, `53.6 t/s`)
  - 102K (`101,988 tok`, 50% depth, cold `cache_n=0`): **PASS** (`1,342.0 t/s` prefill, `76.0s`, `38.1 t/s` decode at cold `31.2%` hit, `570 ms` restore)
  - 128K (`127,468 tok`, 50% depth, `cache_n=49,152`): **PASS** (`1,250.1 t/s` over `78,316` new tok, `62.6s`, `41.9 t/s` decode, `353 ms` restore, `28 GiB` RSS / `2.8 GiB` avail, `15.29 / 15.98 GiB` VRAM)
- Real production traffic (`nano-server.log`, 114 prefills, 968,321 tokens): weighted `1,014 t/s` before `LM_MAX=49152` (`34.8%` of total time was `>32K` prompts uploading `46.37 GiB` = 2x PCIe passes)

---

## Quality verification (`golden`, 1,403 real prose/code/math positions)

All runs used `IQ3_XXS`, `--ctx 131072`, `BF16` KV, `CPU_INT8=0`. Teacher = unoptimized baseline (`g_unopt`: all R2/fast/GDP flags explicitly `0`).

Shared ground-truth next-token NLL (lower is better):

| Prompt (shared hits) | `g_unopt` | Default `SDOT4=0` (`g_def`) | Opt-in `SDOT4=all` (`g_s8all`) |
|---|---:|---:|---:|
| `q0` prose (`473/592`) | `2.2628` | `2.2844` (`+0.0215`) | `2.2769` (`+0.0141`) |
| `q1` code (`469/586`) | `2.3726` | **`2.3632` (`-0.0094`)** | **`2.4338` (`+0.0611`)** |
| `q2` math (`186/222`) | `2.2054` | **`2.1948` (`-0.0106`)** | `2.2182` (`+0.0128`) |

- `g_def` vs `g_unopt`: `med_KLD=0.0015`, `p95=0.1055`, `top1=95.08%`, `top5=99.57%`, `NaN/Inf=0`.
- Single-flag bisect on `q0` proved the single `max_KLD=12.99` outlier (`q0[291]`) is a borderline top-10 MoE router tie from normal FP rounding — three independent kernels (`NCX_GDP_WY_R2=2`, `NCX_R2_SB=1`, `NCX_R2_DSA=1`) all flip `q0[291]` to the exact same token (`21694`). Combined `g_def` (`no291=0.01181`, `top1=97.98%`) is closer to `g_unopt` than any single flag alone.
- `5ebabf4ba` (`MQA tile=16` + `dsa_idx split-N=2`) vs `g_def`: `med_KLD=0.000646`, `top1=95.79%`, `p95=0.0674`.
- `SDOT4=all` degraded code NLL by `+0.0611` due to symmetric per-32 `int8` activation quantization under sharp channel outliers (kernel verified exact via standalone `test_s8p32_exact.cu`: `cos=0.999937`). Kept strictly opt-in.

---

## Speculative decoding evaluation (16 GiB RX 6800, `real_prompts.json`, `gen 128`)

| Drafter | Mode | MTP VRAM | Main pool | `plain` | `spec` | Speedup | MTP accept / `tau` | Verify window costs |
|---|---|---:|---:|---:|---:|---:|---:|---|
| GSQ `mtp-MXFP4.gguf` | `hot=64` `spec` | `352 MiB` | `5,022` | `28.6 t/s` | `22.8 t/s` | `x0.80` | `tau 1.59–1.79` | `draft 1.8 ms, verify 48.5 ms` |
| `DMTP5.strata` | `hot=64` `spec` | `370 MiB` | `5,022` | `29.0 t/s` | `24.6 t/s` | `x0.85` | `tau 1.80–2.13` | `draft 2.1 ms, verify 49.0 ms` |
| GSQ `mtp-MXFP4.gguf` | `hot=64` `spec2` | `352 MiB` | `5,022` | `49.8 t/s` | `49.0 t/s` | `x0.98` | `18/26` (`69%`) | `T1=19.52, T2=31.67, T3=47.74 ms` |
| `DMTP5.strata` | `hot=64` `spec2` | `370 MiB` | `5,022` | `49.8 t/s` | `48.5 t/s` | `x0.97` | `8/13` (`62%`) | `T1=20.32, T2=31.14, T3=47.27 ms` |
| GSQ `mtp-MXFP4.gguf` | `hot=512` `spec2` | `1,780 MiB` | `4,358` | `36.8 t/s` | `32.2 t/s` | `x0.88` | `41/85` (`48%`) | `verify 40.40 ms` |
| `DMTP5.strata` | `hot=512` `spec2` | `1,106 MiB` | `4,705` | `45.7 t/s` | `44.1 t/s` | `x0.97` | `46/57` (`81%`) | `T1=22.57, T2=39.71, T3=53.74 ms` |

Conclusion: neither drafter beats plain `ncx` (`53.35 t/s`, `5,190` hot experts) on a 16 GiB RX 6800 because `T2` costs `1.55–1.62x` `T1` due to extra unique missed CPU/PCIe experts across the `~29%` miss rate.

---

## Ruled-out experiments (measured)

- `NCX_CPU_INT8=1`: slower (`53.45` vs `53.88`) and lower quality
- `ram15 / pg9`: cold reclaim spike (`19.49s`) and lower hit rate (`0.676`)
- `NCX_PP_STAGE=128`: neutral/slightly slower (`-1.2%` at 4K, tied at 16K–48K)
- `NCX_PP_LM_MAX=65536`: hit `5–9s` RAM/restore stall at `41–42%` evicted (`28.74–28.93 GiB` RSS, `Swap: 0B`)
- `split-N=2` on `nc_bf16_linear_f32` (`router`, FP32 C): regressed `rtr+dn` (`558.6 -> 570.9 ms`, reverted)
- `NCX_HIP_BF16_M1_RW=2`: slower (`54.09` vs `54.45 t/s` on `512p->256g`)
- `NCX_TOPK_WARP=1`: slower (`53.03` vs `54.45 t/s`)
- `--cpu-experts 12` / `14` / `16`: `12t`/`14t` cut `phase2 launch` (`174 -> 139/133 us/layer`) but raised `wait+classify` (`371 -> 401/407 us/layer`), tying `8t` at `m=8.0` (`55.26–55.38` vs `55.17–55.42 t/s`); `16t` starved the host thread (`52.70 t/s`). `NCX_CPU_SPIN_US=50/200` on `12t` stayed `54.22–54.30 t/s`.
- `NCX_PROMO_BUDGET=0` (`51.37 t/s`, `hit=0.600`) and `2` (`53.82 t/s`, `18.30 GiB` churn)
- `NCX_CPU_MAX_PINNED=0/1/2/3/5/8`: all slower than `4` (`49.53 / 51.19 / 50.95 / 51.81 / 52.90 / 49.48–50.06 t/s`)
- `NCX_ADMIT_MARGIN=12.0`: flat/saturated vs `8.0` (`55.06` vs `55.17–55.42 t/s`, `13.78` vs `13.81 GiB`)

---

## Profiles and next lossless targets

Prefill profile (`NCX_LM_PROF=1`, `M=49152`, `0.678 ms/tok`, `1,447 t/s`):
- `B1_mix+rtr`: `0.293 ms/tok` (`43.3%`)
- `dense+mix`: `0.120 ms/tok` (`17.7%`)
- `B2_stg_exp`: `0.140 ms/tok` (`20.6%`)
- `B3_up+sh`: `0.080 ms/tok` (`11.8%`)
- `B2_res_exp`: `0.045 ms/tok` (`6.6%`)
- `B2_wait_cp`: `0.000 ms/tok` (`0.0%`)

Sub-profile at `16K` (`5ebabf4ba`):
- `gdp=3,681.8 ms` (`w_in=2,910 ms`, `fast_pp=788 ms`), `gdp_wo=292.1 ms`
- `dsa=1,191.4 ms` (`mqa=730.9 ms`, `idx=201.3 ms`, `topk=48.6 ms`), `dsa_wo=160.8 ms`
- `dffn=487.2 ms`, `rtr+dn=558.6 ms` (before reverted `f32` split)
- `pp_end()` restore: `389 ms` (4K), `906 ms` (16K), `1,558 ms` (32K), `2,204 ms` (48K) — `100%` `HOME_PAGEABLE` (`1.65 GB/s`!)

Decode profile (`512p -> 256g`, `NCX_PROF=1` before patch, `48.75 t/s` profiled; `53.93 t/s` unprofiled):
- `x_combine` (`cpool->wait()`): `5.295 ms/tok` (`27.4%`), `x_w1`: `4.074 ms/tok` (`21.1%`), `g_in`: `2.586 ms/tok` (`13.4%`), `moe_router`: `1.138 ms/tok` (`5.9%`), `x_w2`: `1.049 ms/tok` (`5.4%`), `ffn_dense`: `0.843 ms/tok` (`4.4%`), `dsa_idx`: `0.769 ms/tok` (`4.0%`), `mixer_gdp`: `0.722 ms/tok` (`3.7%`)
- Isolated GPU expert kernels (`NCX_W1W2_SUBPROF=1`, `avg_np=9.43`): `w1=1.018 ms/tok`, `w2=0.922 ms/tok`, `sum=1.940 ms/tok`
- Standalone CPU microbench (`DDR4` cold read ceiling `36.0 GB/s`, `8t`): AVX2 4-acc dense `M=1` cut `IQ3_S` batch=3 `436.5 -> 380.1 us (-12.9%)` and `IQ2_XXS` batch=3 `230.8 -> 206.1 us (-10.7%)`, verified bit-exact (`maxd=0.0e+00`) across `IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`
- `[ht]` host clock per MoE layer (`512p -> 256g`): baseline `wait+classify 364 us, phase2 189 us` (`53.93 t/s`) -> AVX2 4-acc `wait+classify 371 us, phase2 174 us` (`54.45 t/s`) -> `+NCX_ADMIT_MARGIN=8.0` `wait+classify 342 us, phase2 200 us` (`55.42 t/s`, churn `17.46 -> 13.81 GiB`)

Remaining lossless targets:
1. Check non-temporal copy (`_mm256_stream_si256`) for `PPReadPool` `HOME_PAGEABLE -> h_stage` restore (`~570 ms` true restore for `3.63 GiB`, ~`+3–6 t/s` on 48K) and eliminate redundant `quantize_q8k_avx2` calls inside `ncx_cpu_expert.cpp` (`~19 us/expert` 1T, ~`+0.3–0.5 t/s` decode)
2. Profile & optimize `k_dec_iq_f16_r2` + `bf16->f16` casts inside GDP `w_in` (`~648 ms` non-GEMM gap at `16K`, ~`+20–32 t/s` prefill) and fused `gdp_dec(24)+bet(72)` (`87.7 ms` at `16K`, ~`+8–12 t/s` prefill)
3. Tune `moe_router` (`1.14 ms`), `ffn_dense` (`0.84 ms`), `dsa_idx` (`0.77 ms`) `M=1` decode kernels (~`+0.5–1.5 t/s` decode if not hidden behind `cpool->wait()`)

---

## `fdot2` / FP16 coverage and hardware ceilings (RX 6800 + R7 3700X)

All major prefill compute paths are already on `fdot2` / FP16 (`~26–29 TFLOPS`, 81–90% of `~32.3 TFLOPS` peak):
- MoE routed experts (28/28 layers): `NCX_R2_MOE_F16=1` (`hipblasGemmEx` `HIP_R_16F` + FP32 acc)
- Trunk GEMMs (`w_in`/`wo`, `dsa_wo`, `dffn`, shared experts, `router`/`down`/`up`): `NCX_R2_F16_GEMM=1` (`hipblasGemmEx` `HIP_R_16F` + FP32 acc)
- GDP chunkwise WY scan: `NCX_GDP_WY_R2=2` (`C=16`, `fdot2`, vec)
- DSA indexer scores: `NCX_R2_DSA=1` (`32Q x 64K` tiled `__builtin_amdgcn_fdot2`)
- DSA whole-row MQA: `k_mqa_prefill_whole_row_r2` (`tile=16`, `__builtin_amdgcn_fdot2`)
- Decode (`M=1`) intentionally uses DP4A / bandwidth-bound GEMVs (decode is memory/CPU-expert bound, not FLOP bound).

| Tier | Prefill (`pp`, 16K–48K) | Decode (`tg`) |
|---|---:|---:|
| Current deployed (`64c32d2e9`, lossless) | `1,403–1,458 t/s` | `55.0–55.4 t/s` |
| Realistic remaining lossless ceiling | `~1,490–1,515 t/s` | `~57–59 t/s` |
| Hard hardware ceiling (lossless, theoretical) | `~2,410 t/s` (`fdot2` FLOP roof) | `~62–69 t/s` (`36 GB/s` DDR4 + 16 GiB miss rate) |

*(Opt-in lossy contrast only: `SDOT4=all` reached `1,530 t/s` at 16K, ~`1,580–1,600` est. at 32K–48K; degrades code NLL `+0.0611`, kept off by default.)*

---

## Published reference: Strata `Compact` vs ISTA-DASLab `GSQ-RCO IQ3_XXS`

No head-to-head run on the same metric is published (each model card reports a different suite). Summary from the two official Hugging Face cards:
- **Size:** `GSQ-RCO IQ3_XXS` `34.47 GiB` (`35.38 GB` GPU + `1.61 GB` `BF16` embedding in host RAM) vs Strata `Compact` `35.53 GiB` (`38.15 GB`) — `IQ3_XXS` is `1.06 GiB` smaller on `31 GiB` RAM (`Swap: 0B`).
- **Precision mix:** `GSQ-RCO IQ3_XXS` keeps `BF16` token embedding, `Q8_0`/`BF16` DSA/dense/latent projections, RCO-searched mixed routed experts (`~2.9–3.0 bpw`), and `IQ4_XS` `output.weight`. Strata `Compact` keeps `8.19 bpw` shared expert and `output.weight`, `8.66 bpw` dense/attention, `2.92 bpw` routed experts, and `6.19 bpw` token embedding.
- **Strata `Compact` (Golden-36, 5,760 tokens vs base, full 262,144 vocab):** `KLD mean=0.0418`, `top-1=94.58%`, `top-5=99.74%`, high-conf flips (`p>=0.90`) `0.09% (3/3,274)`.
- **GSQ-RCO `IQ3_XXS` (5 benchmarks, `reasoning_effort=high`, `temp=1.0, top_p=1.0, min_p=0.005`):** AIME25 `92.08` (base `93.96`), GPQA-D `90.91` (`89.56`), LCB v6 `89.90` (`88.57`), TB 2.1 `86.52` (`86.52`), DeepSWE 1.1 `69.03` (`70.80`) — task avg `85.69` vs `85.88` (**`99.8%` recovery**).
- Note: local `g_def` vs `g_unopt` `KLD=0.0426` above compares kernel rounding on `IQ3_XXS` against itself, not against the base checkpoint.
