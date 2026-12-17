# RX 6800 (`gfx1030`) Further Optimization Notes for Qwen4-35B-A3B

This note records remaining optimization opportunities for Strata on the **Radeon RX 6800 16 GB (`gfx1030`)** running **Qwen4-35B-A3B** (`q4_lite` / `Swift IQ3_XXS`). It separates measured baselines from [NOTES_RX6800_QWEN4.md](NOTES_RX6800_QWEN4.md) and **unconfirmed static analysis** from inspecting the engine sources.

**Summary:** Prompt reading (prefill) is already close to the card's power and instruction-issue ceiling (`202 W` / `203 W` power limit). **Token generation (decode) still has meaningful headroom**, primarily by cutting VRAM weight traffic (especially BF16 Hyper-Connections), enabling `sdot4`/DPP/16-lane subwarp paths that currently exclude `gfx1030`, and reducing the MTP drafter cost.

---

## 1. Current Baseline (Measured, `NOTES_RX6800_QWEN4.md`)

Hardware and build context (`build-q4lite-hc2/CMakeCache.txt`, [hip_backend.cmake](../engine/cmake/hip_backend.cmake), [NOTES_RX6800_QWEN4.md](NOTES_RX6800_QWEN4.md)):

- **GPU:** RX 6800 16 GB (`gfx1030`, 60 CU, PCIe 4.0 x16, no matrix cores, `512 GB/s` VRAM, `128 MiB` Infinity Cache).
- **Host:** Ryzen 7 3700X (no AVX-512), 31 GiB RAM, Linux 7.3.7.
- **Clocks & Power:** Prefill runs power-limited at `2181 MHz`, `202 W` (`203 W` driver max); decode runs at `2325 MHz`, `166 W`. Peaks at `2181 MHz`: FP32 `16.7 TFLOPS`, FP16 `33.5 TFLOPS`, int8 (`v_dot4_i32_i8`) `67 TOPS`.
- **CMake flags in active build:** `CMAKE_HIP_ARCHITECTURES=gfx1030`, `STRATA_HIP_WAVE32_GFX103=ON`, `STRATA_HIP_WAVE32_KERNELS=OFF`.

### Prefill (`2390–2420 tok/s` at 29–34K, `2669 tok/s` at 8K on `Swift IQ3_XXS`)

- 34K prompt GPU breakdown (`~14 s` total): experts gate/up `~4.3 s`, GDN `~3.1 s`, HC `~1.9 s`, QSA attention `~1.5 s`, QSA projections `~0.8 s`, QSA select `~0.6 s`, PLE `0.1–0.3 s`.
- GDN projections already reach `46–51 TOPS` (`69–76%` of the `67 TOPS` int8 peak); QSA attention is `~99%` FP32 VALU-issue bound; `i8b_kernel` (`177` VGPRs, `4` waves/SIMD) has an estimated `~3–6%` ceiling left from hand ISA scheduling.

### Decode (`Swift IQ3_XXS`, `10,240 / 10,240` experts resident in VRAM)

- **Headroom after window graphs:** `840 MiB` free after load, `775–781 MiB` free after window graphs (`0.00 ms` CPU/PCIe misses, `ar_on() == true`).
- **Active decode flags:** `STRATA_EXP_MODE=9`, `MAX_NTC=2` (`STRATA_DOWN_NTC2=1`), `#9510` (`STRATA_IQ_W32`), `STRATA_HC_PERSIST=1`, `STRATA_MEGAKERNEL=1`, `STRATA_LFUSE=1`, `STRATA_IQ_STAGE_GRID_MMVQ=1`, `STRATA_FUSE_HITS=1`, `STRATA_FUSE_CONVAB=1`, `STRATA_VERIFY_QDEDUP=1`, `qwen4_mtp_spec=3`.
- **Measured throughput after `MAX_NTC=2` + `#9510`:** `warmup = 85.2 tok/s`, `q1 = 84.1 tok/s` (`16.09 ms/window` GPU, `17.70 ms/window` total), `q2 = 107.0 tok/s` (`17.45 ms/window` GPU, `19.14 ms/window` total).
- **Stage breakdown (`q2`, `17.99 ms/window` GPU prior to `MAX_NTC=2` / `#9510`, plus `2.21 ms/window` host-timed `draft` at `avg T = 2.38`, `2.10 tok/window`):**
  1. **HC (`hc0` + `hc1 + router + plan`):** `1.74 + 2.63 = 4.37 ms` (`24.3%`)
  2. **MoE VRAM hits:** `4.11 ms` -> **`3.59 ms`** after `MAX_NTC=2` + `#9510`
  3. **GDN (30 layers):** `4.05 ms` (`22.5%`, mostly `q8+qkv/q-idx gemv` `3.73 ms`)
  4. **QSA (10 layers):** `2.49 ms` (`13.8%`: `q+q-idx 0.80`, `attention 0.49`, `out-proj 0.33`, `k/v+norm-rope 0.25`, `kv+idx append 0.19`, `kv-resolve 0.16`, `q8+kv-idx 0.13`, `scores+topk 0.13`, `gate 0.06`)
  5. **LM Head:** `1.25 ms` (`6.9%`)
  6. **shared + quant:** `1.13 ms` (`6.3%`)
  7. **copy + combine:** `0.27 ms` (`1.5%`)
  8. **MTP `draft` (`blk.40`):** `2.21 ms/window` (wall-clock phase outside GPU verify)

### Previously Rejected / Reverted A/B Runs on `gfx1030` (`NOTES_RX6800_QWEN4.md`)

- `STRATA_RDNA23` preset (`-7%` prompt; also [rdna23_match_props](../engine/include/strata/core/rdna23_opt.hpp#L74-L98) matches PCI IDs `0x73df` RX 6700 XT and `0x744c` RX 7900 XT, not `0x73bf` RX 6800).
- `STRATA_HC_ROUTER_FUSE=1` (`0.00 ms` net gain; `grid_sync` barriers + lower CTA parallelism cancelled saved `~2.5 us` `hipGraph` nodes).
- `STRATA_HC_Q8=1` on the 3-kernel `fused_gr_read_multi` fallback (`100.0 tok/s` vs `107.0 tok/s` with `STRATA_HC_PERSIST=1`).
- `STRATA_HIP_MMVQ_IL=1` (`q2 100.5 tok/s`).
- `STRATA_B6_MMVQ_ROWS=1 + STRATA_Q80_ROWS1=1 + STRATA_SIDE_MIXER=2` (`q2 100.6 tok/s`).
- `STRATA_SIDE_MIXER=2 + GRAPH_PRIO=1` (`-2.7 tok/s`), `STRATA_SH_STREAM=1` (neutral), `STRATA_GU_NTC2=1` (`0.0–0.2 us`, reverted).

---

## 2. Quick Wins & Existing Opt-In / Gated Paths (Unconfirmed Static Analysis)

Several paths already exist in the engine but skip `gfx1030` due to architecture whitelists or default-off environment flags. Each needs an A/B check on the `Swift IQ3_XXS` profile:

1. **Enable DPP reductions and `hip_lds_barrier()` for `gfx1030` in MoE ([iq_kernels.cu](../engine/src/kernels/cuda/iq_kernels.cu#L1050-L1054))**
   - With `STRATA_HIP_WAVE32_GFX103=ON` and `STRATA_HIP_WAVE32_KERNELS=OFF`, `STRATA_IQ_W32` is `1`, **but `STRATA_IQ_W32_DPP` and `hip_lds_barrier()` (`iq_sync_lds()`, line 1170) only enable for `__gfx1100__..__gfx1201__`**.
   - As a result, `native_down_lds_kernel` and `native_gu_fused_kernel` still use `__shfl_xor_sync` (`ds_bpermute` via LDS) on RX 6800 even though [dense_i8.cu](../engine/src/prefill/dense_i8.cu) (`quant_rows_v3`) and [qsa_decode_attn.cu](../engine/src/kernels/cuda/qsa_decode_attn.cu) (`pre75`) already use RDNA2 DPP (`update_dpp` + `permlanex16`) on `gfx1030`.
2. **Unlock `SUB16_64` in `native_gu_fused_kernel` ([iq_kernels.cu](../engine/src/kernels/cuda/iq_kernels.cu#L7216-L7247))**
   - For Qwen4 `q4_lite` (`n_embd = 2048`), `IQ3_XXS` (`Fmt<18>`) and `IQ3_S` (`Fmt<21>`) have `qk = 256, ipb = 8`, so `kitems = (2048 / 256) * 8 = 64`.
   - The 16-lane dual-row helper `row_dot2_64_sub16` (100% active lanes at `kitems = 64`, half the LDS activation reads) is gated on `SUB16_64`, which is only set when `strata::core::rdna23_active()` is true ([line 8024](../engine/src/kernels/cuda/iq_kernels.cu#L8024)). RX 6800 currently misses this path.
3. **Test `STRATA_RDNA_Q6K=1` + `STRATA_RDNA_KQ_ALL=1` ([rdna_mmvq.cu](../engine/src/kernels/cuda/rdna_mmvq.cu#L425-L465))**
   - `rdna_q6k_enabled()` disables itself on `gfx1030` (`arch_is_rdna3_or_4()` rejects RDNA2 unless explicitly forced), even though `rdna_q6k_kernel` and `rdna_kq_kernel` support `gfx1030` via `__builtin_amdgcn_sdot4` and DPP `wsum32` (no WMMA required) for `Q6_K`, `Q4_K`, `Q5_K`, `IQ3_S`, and `IQ4_XS`.
   - Add `STRATA_RDNA_KQ_ALL=1` so `rdna_kq_kernel` also runs for `ncols < 4` (typical `avg T = 2.38`). Targets `LM Head` (`1.25 ms` if `Q6_K`) and K-quant dense projections.
4. **Test `STRATA_Q6_PACKED=1` ([native_mmvq.cu](../engine/src/kernels/cuda/native_mmvq.cu#L3006), [mtp.cpp](../engine/src/core/mtp.cpp#L1272))**
   - Works on HIP (no `__HIPCC__` block). Repacks `Q6_K` heads (`lm_head`, and `dhead_` if `Q6_K`) into coalesced planes. Feasible only if the extra packed copy fits in the remaining `775–781 MiB` VRAM headroom.
5. **Opt-in decode flags not yet documented as tested on the `Swift IQ3_XXS` `ar_on()` profile:**
   - `STRATA_NORM_ROPE=1` ([native_rope.cu](../engine/src/kernels/cuda/native_rope.cu#L185)): fuses `rms_norm` + strided `q/gate` copy + `rope` in QSA.
   - `STRATA_MMVF_ROWS=1` ([native_bf16.cu](../engine/src/kernels/cuda/native_bf16.cu#L604)): multi-row BF16 GEMV for small BF16 matrices (`alpha/beta`, routers).
   - `STRATA_TSUM=1` ([native_mmvq.cu](../engine/src/kernels/cuda/native_mmvq.cu#L2960)): transposed butterfly warp-sum reduction.
   - QSA attention A/B ([qsa_decode_attn.cu](../engine/src/kernels/cuda/qsa_decode_attn.cu#L1024-L1031)): `STRATA_ATTN_PRE75=1` (`pre75_attn()` returns `daily_attn()` when unset, so it does not auto-enable on `gfx1030`), `STRATA_ATTN_V3=1` (line 548), `STRATA_ATTN_LANECELL=1` (line 239), and `STRATA_QSA_ATTN_BATCH64=1` (line 1252).
   - `STRATA_EXPDEC=1` ([iq_kernels.cu](../engine/src/kernels/cuda/iq_kernels.cu#L4817)) vs `STRATA_EXP_MODE=9`.
   - `STRATA_QFUSE=1` (avoid enabling `STRATA_QFUSE_HC=1` until `persist_kernel` handles `q8_mixed`, see below).

---

## 3. Deeper Engineering Work (Unconfirmed Static Analysis)

### A. Complete the `fused_gr.cu` WIP: `HC_PERSIST` + `Q8` (`sdot4` + `q8_mixed`)
HC is the largest decode share (`4.37 ms/window`, `~640 MB/window` in BF16). The working tree already has uncommitted edits to `hcp::persist_kernel<T, DP, Q8>` ([fused_gr.cu](../engine/src/kernels/cuda/fused_gr.cu#L7308-L7806), [fused_gr.hpp](../engine/include/strata/kernels/fused_gr.hpp)), but static inspection highlights two reasons it will underperform as written:

1. **Scalar `q8_ld16` + `q8_dot8` instead of `__builtin_amdgcn_sdot4`:** The Q8 loop currently issues 16-bit loads (`q8_ld16`) and 8 scalar `float` casts/FMAs (`q8_dot8`, bounded by `16.7 TFLOPS` FP32) instead of quantizing the normalized vector to `q8_1` in LDS and issuing 32-bit loads + `__builtin_amdgcn_sdot4` (`67 TOPS` int8, similar to `down_a8_body` in [rdna_gr.cu](../engine/src/kernels/cuda/rdna_gr.cu)).
2. **Silent fallback on `q8_mixed != nullptr` and `STRATA_HC_REQ8`:** `fused_gr_read_persist` ([line 7791–7794](../engine/src/kernels/cuda/fused_gr.cu#L7791-L7794), called from [verify.cpp](../engine/src/core/verify.cpp#L2282)) still returns `false` if `q8_mixed != nullptr` (`STRATA_QFUSE` / `STRATA_QFUSE_HC`) or `s_down != nullptr` (`STRATA_HC_REQ8`). Writing `q8_mixed` directly inside `persist_kernel` enables `HC_PERSIST=1` + `HC_Q8=1` + `STRATA_QFUSE=1` together, removing downstream `q8_1` quantization passes.

Next steps in HC:
- Benchmark `STRATA_GR_RDNA=1` + `STRATA_HC_REQ8=1` + `STRATA_GR_FUSED=1` ([rdna_gr.cu](../engine/src/kernels/cuda/rdna_gr.cu#L574-L593)) vs the fixed `sdot4` `persist_kernel`.
- Longer term: prototype **Q4_0** HC weights inside `persist_kernel` (~`4.5 bpw` vs `16 bpw` BF16), verifying output drift / KL divergence. (Per [native_dense.cpp](../engine/src/core/native_dense.cpp#L57-L95), BF16 -> Q8_0 already introduces minor near-tie token differences).

### B. Fast `Q8_0` MMVQ on `gfx1030` (`GDN 3.73 ms` + QSA Projections)
- `STRATA_Q8_PACKED=1` (`native_q8_0_sm60_pack`) is hard-disabled under HIP ([native_mmvq.cu](../engine/src/kernels/cuda/native_mmvq.cu#L3067-L3111)).
- Meanwhile, `rdna_q80_dpp_kernel` in [rdna_mmvq.cu](../engine/src/kernels/cuda/rdna_mmvq.cu) uses `sdot4` + DPP without WMMA, but is only gated for Strix Halo's `halo_q4_fast()` mode.
- Adapting `rdna_q80_dpp_kernel` (or HIP `Q8_0` plane packing if VRAM allows) for `gfx1030` directly targets `q8+qkv/q-idx gemv` (`3.73 ms` in GDN) and dense QSA projections.

### C. MTP Drafter Optimization (`2.21 ms/window`, `~11%` of Decode Wall Time)
In [mtp.cpp](../engine/src/core/mtp.cpp#L1534-L1856):
- `blk.40` (`record_front` and `record_rest`) always calls `fused_gr_read_multi` with **`bf16(...)`** HC weights (no `persist_kernel`, no `Q8`).
- `STRATA_MTP_FUSE_PICK` (`mtp_greedy_select_prob`, [line 1852](../engine/src/core/mtp.cpp#L1852)) is compiled out under HIP (`!defined(STRATA_USE_HIP)`).
- Check drafter pack settings in [qwen4_mtp_rt.py](../terminal/tools/qwen4_mtp_rt.py#L7-L22) (`--experts iq4_nl` / `q4_0`), draft vocabulary / `dhead` format (`Q4_0` or `STRATA_Q6_PACKED=1`), and whether a compatible **DFlash2** drafter ([dflash2.cpp](../engine/src/core/dflash2.cpp)) can raise mean acceptance above `avg T = 2.38`.

---

## 4. What Is Unlikely to Help (Limits & Dead Ends)

- **Small-kernel fusion with `grid_sync` without reducing VRAM bytes:** Measured `STRATA_HC_ROUTER_FUSE=1` proved `0.00 ms` net gain because `hipGraph` node transitions only cost `~2.5 us` and small activations stay hot in the `128 MiB` Infinity Cache. Focus fusions on eliminating intermediate `q8_1` writes/reads rather than merging tiny kernels across grid barriers.
- **`vhead_bitplane` ([vhead_bitplane.cu](../engine/src/kernels/cuda/vhead_bitplane.cu#L906-L926)):** NVIDIA `sm_80+` only (`mma.sync`; `current_cc()` returns `0` on HIP).
- **Large bit-exact prefill gains:** Already constrained by the `202 W` / `203 W` power limit at `2181 MHz`. Beyond undervolting the GPU (for higher clocks under the same `203 W` limit), only small ISA-scheduling gains (`~3–6%` estimate in `i8b_kernel`) or non-bit-exact arithmetic changes (such as FP16 `v_dot2_f32_f16` in GDN recurrence) remain.

---

## 5. Measured Implementation & A/B Results (`build-q4lite-hc2`, RX 6800)

Tested on `Swift-Qwen4-35B-A3B` (`trunk40-Swift-GSQ-RCO-IQ3_XXS`, `10240/10240` experts in VRAM, `ar_on() == true`) with `~/strata-rdna23-2026-12-13/quick.py` (`3x 7858-tok` prefill + `8` decode prompts). Clean baseline without `STRATA_HIP_MMVQ_IL=1` (`opt_base`): `8K prefill 2464 tok/s`, **`decode median 89.3 tok/s`** (`Q2 111 tok/s`).

### Implemented Code Changes

- **DPP reductions & `SUB16_64` on `gfx1030..gfx1032` ([iq_kernels.cu](../engine/src/kernels/cuda/iq_kernels.cu#L1050-L1054), [line 8025](../engine/src/kernels/cuda/iq_kernels.cu#L8025)):** Enabled `STRATA_IQ_W32_DPP` for `__gfx1030__..__gfx1032__` and added `STRATA_GU_SUB16=1` opt-in for `row_dot2_64_sub16`. Verified `native_expert_bench` (`0 differing`, `bitwise equal`, same output hashes) and `8/8` greedy parity vs `opt_base`.
- **`hcp::persist_kernel<T, DP, Q8>` `sdot4` + `q8_mixed` ([fused_gr.cu](../engine/src/kernels/cuda/fused_gr.cu), [fused_gr.hpp](../engine/include/strata/kernels/fused_gr.hpp#L100)):** Added LDS activation quantization (`xq`/`xd`, Stage C `u_lo.q8`), aligned 32-bit `Q8_0` loads with `__builtin_amdgcn_sdot4`, inline `q8_mixed` epilogue (`UPC == 32`), and unblocked `q8_mixed != nullptr` in `fused_gr_read_persist`. Allows `STRATA_HC_PERSIST=1` + `STRATA_QFUSE=1` with both BF16 HC (bit-exact `8/8`) and `STRATA_HC_Q8=1`.
- **`Q8_0` DPP MMVQ on `gfx1030` ([rdna_mmvq.cu](../engine/src/kernels/cuda/rdna_mmvq.cu), [native_mmvq.cu](../engine/src/kernels/cuda/native_mmvq.cu)):** Added opt-in `STRATA_RDNA_Q80_DPP=1` routing `Q8_0` MMVQ (`1 <= ncols <= 7`) to `rdna_q80_dpp_mmvq`. Cut `shared + quant` from `1.08 -> 1.02 ms/window` (`-5.6%`), with minor `sdot4`/`Q8_1` rounding differences (`0/8` vs BF16/float `Q8_0` path).
- **GDN megakernel `NCOLS` weight hoisting ([megakernel_gdn.cu](../engine/src/kernels/cuda/megakernel_gdn.cu)):** Added opt-in `STRATA_MK_HOIST=1` to hoist weight load/unpack out of the `NCOLS` loop in `gemv_256_body` for `Q4_K`/`Q5_K`/`Q6_K`/`IQ4_XS` with exact contraction order (`diff=0/24576`, `max_rel=0` across all 4 types in `/tmp/test_mk_hoist`).
- **MTP (`blk.40`) drafter on HIP ([generate.cpp](../engine/src/program/generate.cpp#L8945-L8957), [verify_kernels.cu](../engine/src/kernels/cuda/verify_kernels.cu), [mtp.hpp](../engine/include/strata/core/mtp.hpp), [mtp.cpp](../engine/src/core/mtp.cpp)):** Added `STRATA_MTP_Q4` (`all|proj|head`), `STRATA_MTP_HNORM=stream`, and `STRATA_MTP_DRAFT_VOCAB` env fallbacks (because `strata runtime` strips `--mtp-*` CLI flags when `drafting` is `off`), unblocked `mtp_greedy_select_prob_kernel` on HIP with opt-in `STRATA_MTP_FUSE_PICK=1`, and added opt-in `STRATA_MTP_HC_PERSIST=1` + `STRATA_MTP_HC_Q8=1` for `blk.40` (base verifier weights stay BF16). Tested Polish-aware `draft_vocab` subsets (`draft_vocab_latin_pl.bin`: `42,075` tok, `46.2 MiB` Q4_0; `draft_vocab_40k_pl.bin`: `34,427` tok, `37.8 MiB` Q4_0 vs `116.8 MiB` for `106,299` tok; keeps `<32k` BPE base + all `1,693` Polish diacritic tokens `<151k`), cutting per-window `draft` time from `1.59–1.86 ms` (`1.60–2.28 ms` earlier) down to `1.18–1.29 ms` at 8K without acceptance loss.
- **Verifier QFUSE + fused route/plan + `lm_head` argmax + QSA `PRE75` ([verify.cpp](../engine/src/core/verify.cpp#L2282), [verify_kernels.cu](../engine/src/kernels/cuda/verify_kernels.cu)):** Fixed `fused_gr_read_persist` return in `verify.cpp` to check `fa[0].q8_mixed != nullptr` (enabling `STRATA_QFUSE_HC=1` together with `STRATA_HC_PERSIST=1`), enabled opt-in `STRATA_HIP_ROUTE_PLAN=1` (`route_and_plan_256x8`), and allowed explicit `STRATA_MULTI_BLOCK_ARGMAX=1` + `STRATA_ARGMAX_ROWS=1` (paired with `STRATA_HEAD_MIX_MULTI=1`, `STRATA_FUSE_HEAD_GR=1`, and `STRATA_ATTN_PRE75=1`) on non-gfx906 HIP.

### A/B Progression (`quick.py`, `opt_base` = `89.3 tok/s`)

| Run label | Stack | 8K prefill (`tok/s`) | Decode median (`tok/s`) | Peak Q2/Q6 (`tok/s`) | Greedy vs `opt_base` |
| --- | --- | --- | --- | --- | --- |
| `opt_base` | BF16 HC, `HC_PERSIST=1` (no `HIP_MMVQ_IL`) | `2464` | `89.3` | `111` | `8/8` |
| `opt_norm_rope_tsum` | + `NORM_ROPE=1`, `TSUM=1` | `2588` | `90.4` | `113` | `8/8` |
| `opt_dpp_sub16` | + `IQ_W32_DPP` (`gfx1030`), `GU_SUB16=1` | — | `91.2` | `114.0` | `8/8` |
| `opt_qfuse_bf16` | + `QFUSE=1` (BF16 HC) | `2676` | `91.0` | `114.6` | `8/8` |
| `opt_hcq8_sdot4` | BF16 stack (`QFUSE=0`) + `HC_Q8=1` (`sdot4`) | — | `93.6` | `116.4` | `0/8` (Q8 tie drift) |
| `opt_step5_mtp_q4_head` | BF16 stack (`QFUSE=1`) + `MTP_Q4=head` | `2673` | `91.2` | `114` | `8/8` |
| `opt_final_exact` | `NORM_ROPE`, `TSUM`, `GU_SUB16`, `QFUSE`, `MTP_Q4=all`, `MTP_HNORM=stream`, `MTP_FUSE_PICK=1` | `2548` (max `2634`) | `93.7` | `114` | `8/8` |
| `opt_k6a_qfuse_fix` | `opt_final_exact` + `QFUSE_HC=1` (`verify.cpp` fix) | `2656` | `94.5` | `116` | `8/8` |
| `opt_k6b_mtp_persist` | `opt_k6a` + `MTP_HC_PERSIST=1` | `2662` | `95.4` | `116` | `8/8` |
| `opt_k6c_mtp_hc_q8` | `opt_k6b` + `MTP_HC_Q8=1` | `1247` (pause) | `95.8` | `120` | `8/8` |
| `opt_k7_route_plan` | `opt_k6c` + `HIP_ROUTE_PLAN=1` | `2639` | `96.6` | `121` | `8/8` |
| `opt_k8b_pre75` | `opt_k7` + `ARGMAX_ROWS`, `MULTI_BLOCK_ARGMAX`, `HEAD_MIX_MULTI`, `FUSE_HEAD_GR`, `ATTN_PRE75` | `2446` | `97.2` | `122` | `8/8` |
| `opt_k9a_mk_hoist_exact` | `opt_k8b` + bit-exact `MK_HOIST=1` | `2644` | `96.2` | `114` (`draft` pause) | `8/8` |
| `opt_k9b_dv_latin_pl` | `opt_k9a` + `draft_vocab_latin_pl.bin` (`42,075` tok, `46.2 MiB` Q4_0) | `2630` | `101.8` | **`127`** | **`8/8`** |
| `opt_k9c_dv_40k_pl` | `opt_k9a` + `draft_vocab_40k_pl.bin` (`34,427` tok, `37.8 MiB` Q4_0) | `2662` | **`102.2`** (`+14.4%`) | `124` | **`8/8`** |
| `opt_final_exact_q80` | `opt_final_exact` + `RDNA_Q80_DPP=1` | `2663` (max `2683`) | `92.2` | `113` | `0/8` |
| `opt_final_max` | `opt_final_exact` + `HC_Q8=1`, `RDNA_Q80_DPP=1`, `MK_HOIST=1` | `2623` (max `2643`) | `98.2` | `115` (`Q4/Q8 99`) | `0/8` (Q8 drift; CJK leaks) |

### Context Scaling Verification (`opt_k9c_dv_40k_pl`, `--max-context 131072 --kv int8 --kv-resident 32768`)

`quick.py` measures an `~8K` (`7,858`-tok) prompt. Direct HTTP measurement across longer contexts (two consecutive 256-token turns each, fresh prefix, `temperature=0`, thinking off):

- **~32K (`31,682` -> `31,973` tok, inside `--kv-resident 32768`):**
  - Prefill: **`2,628.1 tok/s`** (`12.06 s`).
  - Decode: **`102.9 tok/s`** (turn 1, `1.94 tok/window`) and **`102.0 tok/s`** (turn 2, cached prefix, `1.93 tok/window`); `verify 16.74–16.84 ms + draft 2.04–2.09 ms`, `scores+topk 0.66–0.68 ms`, `KV streaming` VRAM hit rate `96.32–97.49%`.
- **~96K (`94,760` -> `95,050` tok, streaming beyond `--kv-resident 32768` across `1.29 GiB` pinned RAM):**
  - Prefill: **`2,595.3 tok/s`** (`36.51 s`, `-2.5%` vs `8K`).
  - Decode: **`82.0 tok/s`** (turn 1 Polish prose, `1.54 tok/window`) and **`100.0 tok/s`** (turn 2 Python, `1.93 tok/window`); `verify 16.82–17.29 ms + draft 1.97–2.00 ms`, `scores+topk` grew to `1.23–1.27 ms` (`0.12 ms` at 8K, `0.66 ms` at 32K) while sparse `attention` stayed `0.78–0.82 ms`, `KV streaming` VRAM hit rate `91.18–93.18%` (`592.8` / `728.5 MiB` read from RAM, `kv-resolve 0.26–0.34 ms`, `0.00 ms` expert PCIe swaps).
- **`needle_bench.py` (`32k,128k` at depths `10/50/90%` on `opt_k9c_dv_40k_pl`):** **`6 of 6 found`** (`32k` `27,728–27,729` tok in `11 / 12 / 24 s`; `128k` `108,731–108,733` tok in `53 / 43 / 54 s`).

### Rejected / Harmful Flags Tested on `opt_base` (`89.3 tok/s`)

- `STRATA_RDNA_Q6K=1 + STRATA_RDNA_KQ_ALL=1`: `89.5 tok/s` median (`lm_head` slowed `1.18–1.24 -> 1.33–1.64 ms`, `Q2 111 -> 107`).
- `STRATA_Q6_PACKED=1`: `79.0 tok/s` (`+568.2 MiB` VRAM evicted experts `10240 -> 10026`, breaking `ar_on()`).
- `STRATA_MMVF_ROWS=1`: `88.5 tok/s`; `STRATA_ATTN_V3=1`: `88.2 tok/s`; `STRATA_ATTN_LANECELL=1`: `87.3 tok/s`; `STRATA_QSA_ATTN_BATCH64=1`: `88.2 tok/s`; `STRATA_EXPDEC=1`: `89.2 tok/s` (neutral vs `EXP_MODE=9`).

### Kernel Verification Run After Final Edits

- `resident_plan_parity`: `753 cases, 0 failures`, `resident_plan_parity OK`.
- `/tmp/test_route_plan`: `nt=1..4` (`--spec 3` window sizes): `id_diff=0 w_diff=0 plan_diff=0` (`nt=5,8` have `plan_diff=10,28`, unused by `spec 3`).
- `native_i8_parity`: `native_i8_parity: all ok`.
- `native_expert_bench /mnt/nvme/gguf/trunk40-Swift-GSQ-RCO-IQ3_XXS.gguf 3,15 1,2,4,8 8 hip sub16 5`: `0 differing` (`bitwise equal`).
- `/tmp/test_mk_hoist 1` (`STRATA_MK_HOIST=1` vs `/tmp/mk_hoist_ref.bin`, `T=3`, prior to `/tmp` cleanup): `Q4_K`/`Q5_K`/`Q6_K`/`IQ4_XS` all `diff=0/24576 max_rel=0`.
- `fused_gr_persist_init()` (in `q4_lite` geometry `N=2048, LR=256`): `0 timeouts, max relative difference 2.6e-07`, finite across `T=1..8`. Note: standalone `hc_persist_parity` binary hardcodes Flash-Next `N=2560, LR=320` so `dmix[2048..2559]` remains `0xff` (`NON-FINITE`), and `bf16_gemv_parity` fails pre-existing `DSM FAIL ks=4 2048x256 T=9/16`.
- `tools/settings_register.py --check` and `tools/test_settings_register`: `17/17 OK` after registering `STRATA_DOWN_NTC2` and the 9 new opt-in `STRATA_*` switches in [settings-register.json](../terminal/data/settings-register.json) and regenerating [SETTINGS.md](SETTINGS.md).
- `tools/check`: `host-typecheck` passed, `host-test` passed (`2654` passed, `0` failed, `150` Harness/Windows/browser skipped), `host-build` passed; `py-tests`/`py-serve`/`py-tools`/`py-optional`/`snapshot`/`app-gate` `NOT RUN` (no `pytest`), `cmake-cpu` `NOT RUN` (no `ninja`); `docs` passes after fixing 5 relative links in [NOTES_RX6800_QWEN4.md](NOTES_RX6800_QWEN4.md#L1373-L1385). `terminal/tools/test_setup_choices.py`: `59/59 OK`.
