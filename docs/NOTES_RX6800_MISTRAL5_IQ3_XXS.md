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
- `--cpu-experts 8`, `NCX_CPU_MAX_PINNED=4`, `NCX_CPU_MAX_PAGEABLE=10`, `NCX_PROMO_BUDGET=1`, `NCX_CPU_ADMIT=6`, `NCX_CPU_SPIN_US=1500`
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

Live `--serve` verification (`SDOT4=0`, BF16 KV, `128K` ctx):
- Load `28.3s`, `15.29 GiB` VRAM, `28.0 GiB` RSS, `ssd=0`
- Needle-in-a-haystack: 16K (`17,272 tok`) PASS (`13.49s`), 32K (`34,520 tok`) PASS (`25.38s`, `54.3 t/s`), 64K (`68,961 tok`) PASS (`50.71s`, `53.6 t/s`)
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

Remaining lossless targets:
1. Parallelize `pp_end()` restore (`HOME_PAGEABLE` `3.63 GiB` in `2.204s` -> target `~0.3–0.5s`) and overlap `fetch_expert()` host `memcpy` in decode (`69.9 us/layer`)
2. Profile & optimize `k_dec_iq_f16_r2` inside GDP `w_in` (`~648 ms` non-GEMM gap at `16K`)
3. Tune `moe_router` (`1.15 ms`), `ffn_dense` (`0.85 ms`), `dsa_idx` (`0.77 ms`) `M=1` decode kernels and `ncx_cpu_expert_iq_avx2.cpp`
4. Verify a `128K`-token needle-in-a-haystack test
