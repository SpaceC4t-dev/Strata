// ncx_hip_iq.cuh - Cleanroom AMD HIP Wave32 DP4A/v_perm_b32/DPP/INT8-WMMA GGUF IQ* / Q4_K / Q8_0 / R4 Kernels.
// Included by ncx_kernels.cu on HIP after ncx_hip_iq_repack.cuh and ncx_expert_grouped.inc (inside namespace ncx).
//
// Features:
//   1. Template-specialized zero-spill dec8_i8<CODE> across all 9 GGUF IQ/K/Q8 codecs + 5 lossless R4 codecs:
//      - Uses __builtin_amdgcn_perm (v_perm_b32), 3-instr sign negation, __popc parity signs (zero ksigns LUT),
//        and native __dp4a (v_dot4_i32_iu8 on RDNA3/3.5/4, v_dot4_i32_i8 on RDNA2).
//   2. Per-32-element symmetric int8 activation quantization (2-shuffle subblock max, exact subblock alignment).
//   3. Multi-token LDS-staged trunk GEMV (k_gemv_iq_hip<CODE, MT, RW, ACT, OutT>):
//      - Decodes every superblock ONCE across M=1..8 tokens & RW=2 rows/warp; 100% bit-exact M=1 == M=2..8!
//   4. Single-pair & Deduplicated T=2..8 verify routed expert kernels (k_expert_iq_w1/w2 + dedup):
//      - Fuses act_relu2 + per-32 int8 quantize into W1 epilogue (stored in existing sc.h, 0 extra VRAM!).
//      - Bit-exact between single-pair and dedup (1..4 pairs/expert) -> 100% lossless DMTP-5 parity!
//   5. Grouped Prefill (T >= 32):
//      - RDNA4 (gfx120x) & RDNA3/3.5 (gfx11xx): Native Wave32 INT8 WMMA 16x16x16 bucketed grouped experts.
//      - RDNA2 (gfx103x): Zero-spill Wave32 sdot4 8-token grouped experts.
//   6. Fast superblock-parallel R4 -> BF16/F32 decoder (k_decode_r4_mat) for M > 8 trunk prefill.
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.
#pragma once
#if defined(STRATA_USE_HIP)

namespace hipiq {

// ---- AMD Wave32 Low-Level Helpers (0 spills across gfx103x / gfx11xx / gfx120x) ----
__device__ __forceinline__ float wsum32(float v) {
#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || \
    defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || \
    defined(__gfx1200__) || defined(__gfx1201__)
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x161, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x162, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x164, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x168, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210, 0xfedcba98, false, false));
    return v;
#else
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
#endif
}

__device__ __forceinline__ uint16_t rd16_a2(const uint8_t* p) {
    return __ldg(reinterpret_cast<const uint16_t*>(p));
}

__device__ __forceinline__ uint32_t rd32_a2(const uint8_t* p) {
#if defined(__GFX12__)
    uint32_t v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
#else
    const uint16_t* h = reinterpret_cast<const uint16_t*>(p);
    return static_cast<uint32_t>(__ldg(h)) | (static_cast<uint32_t>(__ldg(h + 1)) << 16);
#endif
}

__device__ __forceinline__ int sign_negate4(uint32_t g, uint32_t s4) {
    const uint32_t t = ((s4 & 0xFu) * 0x00204081u) & 0x01010101u;
    return static_cast<int>((g ^ (t * 0xFFu)) + t);
}

__device__ __forceinline__ int iq4nl_unpack4(uint32_t raw, bool hi) {
    const uint32_t q = hi ? (raw >> 4) : raw;
    const uint32_t sel = q & 0x07070707u;
    const uint32_t lo   = __builtin_amdgcn_perm(0xF6EADDCFu, 0xBFAD9881u, sel);
    const uint32_t hi_v = __builtin_amdgcn_perm(0x71594535u, 0x26190D01u, sel);
    return static_cast<int>(__builtin_amdgcn_perm(hi_v, lo, 0x03020100u | ((q & 0x08080808u) >> 1)));
}

__device__ __forceinline__ void r4_lut16(uint32_t raw, uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3, int& w0, int& w1) {
    const uint32_t q_e = raw;
    const uint32_t q_o = raw >> 4;
    const uint32_t se = q_e & 0x07070707u;
    const uint32_t so = q_o & 0x07070707u;
    const uint32_t el = __builtin_amdgcn_perm(t1, t0, se);
    const uint32_t ol = __builtin_amdgcn_perm(t1, t0, so);
    const uint32_t eh = __builtin_amdgcn_perm(t3, t2, se);
    const uint32_t oh = __builtin_amdgcn_perm(t3, t2, so);
    w0 = static_cast<int>(__builtin_amdgcn_perm(eh, el, 0x03020100u | ((q_e & 0x08080808u) >> 1)));
    w1 = static_cast<int>(__builtin_amdgcn_perm(oh, ol, 0x03020100u | ((q_o & 0x08080808u) >> 1)));
}

__host__ __device__ __forceinline__ int sb_bytes_all(int code) {
    if (is_r4_code(code)) return 144;
    return iq_sb_bytes(code);
}

// Compile-time specialized 8-weight decoder for lane (0..31) of one 256-weight superblock -> packed signed int8x4 (w0, w1) + wsc (+ wmin for Q4_K).
template <int CODE>
__device__ __forceinline__ void dec8_i8(const uint8_t* sb, int lane, int& w0, int& w1, float& wsc, float& wmin) {
    const int ib = lane >> 2;  // 0..7 (32-weight subblock)
    const int l  = lane & 3;   // 0..3 (8-weight group inside subblock)
    wmin = 0.0f;
    if constexpr (CODE == DC_R4_IQ3S) {
        const auto* blk = reinterpret_cast<const HipR4Block*>(sb);
        wsc = blk->d_super * static_cast<float>(blk->sc[ib]);
        r4_lut16(blk->qs[lane], 0x07050301u, 0x0F0D0B09u, 0xF9FBFDFFu, 0xF1F3F5F7u, w0, w1);
    } else if constexpr (CODE == DC_R4_IQ3XXS) {
        const auto* blk = reinterpret_cast<const HipR4Block*>(sb);
        wsc = blk->d_super * static_cast<float>(blk->sc[ib]);
        r4_lut16(blk->qs[lane], 0x0E0A0602u, 0x1F1A1612u, 0xF2F6FAFEu, 0xE1E6EAEEu, w0, w1);
    } else if constexpr (CODE == DC_R4_IQ2_32) {
        const auto* blk = reinterpret_cast<const HipR4Block*>(sb);
        wsc = blk->d_super * static_cast<float>(blk->sc[ib]);
        const uint32_t raw = blk->qs[lane];
        w0 = static_cast<int>(__builtin_amdgcn_perm(0x00002B19u, 0x08F8E7D5u, raw & 0x07070707u));
        w1 = static_cast<int>(__builtin_amdgcn_perm(0x00002B19u, 0x08F8E7D5u, (raw >> 4) & 0x07070707u));
    } else if constexpr (CODE == DC_R4_IQ2_16) {
        const auto* blk = reinterpret_cast<const HipR4Block*>(sb);
        const uint8_t scb = blk->sc[ib];
        const uint8_t s4 = (l < 2) ? (scb & 0x0Fu) : (scb >> 4);
        wsc = blk->d_super * static_cast<float>(1u + 2u * s4);
        const uint32_t raw = blk->qs[lane];
        w0 = static_cast<int>(__builtin_amdgcn_perm(0x00002B19u, 0x08F8E7D5u, raw & 0x07070707u));
        w1 = static_cast<int>(__builtin_amdgcn_perm(0x00002B19u, 0x08F8E7D5u, (raw >> 4) & 0x07070707u));
    } else if constexpr (CODE == DC_R4_IQ1_16) {
        const auto* blk = reinterpret_cast<const HipR4Block*>(sb);
        const uint8_t scb = blk->sc[ib];
        const uint8_t s3 = (l < 2) ? (scb & 0x0Fu) : (scb >> 4);
        wsc = blk->d_super * static_cast<float>(1u + 2u * s3);
        const uint32_t raw = blk->qs[lane];
        w0 = static_cast<int>(__builtin_amdgcn_perm(0x00000907u, 0x01FFF9F7u, raw & 0x07070707u));
        w1 = static_cast<int>(__builtin_amdgcn_perm(0x00000907u, 0x01FFF9F7u, (raw >> 4) & 0x07070707u));
    } else if constexpr (CODE == DC_IQ1_M) {
        const uint16_t s0 = rd16_a2(sb + 48), s1 = rd16_a2(sb + 50), s2 = rd16_a2(sb + 52), s3 = rd16_a2(sb + 54);
        const uint16_t d_bits = static_cast<uint16_t>((s0 >> 12) | ((s1 >> 8) & 0x00F0u) | ((s2 >> 4) & 0x0F00u) | (s3 & 0xF000u));
        const float d = iq_fp16(d_bits);
        const uint16_t sw = (ib < 2) ? s0 : ((ib < 4) ? s1 : ((ib < 6) ? s2 : s3));
        const int sh = 6 * (ib & 1) + (l >= 2 ? 3 : 0);
        wsc = d * static_cast<float>(2u * ((sw >> sh) & 7u) + 1u) * 0.125f;
        const uint8_t hb = __ldg(sb + 32 + ib * 2 + (l >> 1));
        const uint32_t idx = static_cast<uint32_t>(__ldg(sb + ib * 4 + l)) |
                             ((l & 1) ? ((static_cast<uint32_t>(hb) << 4) & 0x700u)
                                      : ((static_cast<uint32_t>(hb) << 8) & 0x700u));
        const bool neg = (hb & ((l & 1) ? 0x80u : 0x08u)) != 0u;
        const uint32_t g = iqtab::iq1s_grid_gpu[idx];
        const uint32_t tbl = neg ? 0x0007FFF7u : 0x000901F9u;
        w0 = static_cast<int>(__builtin_amdgcn_perm(tbl, tbl, g & 0x03030303u));
        w1 = static_cast<int>(__builtin_amdgcn_perm(tbl, tbl, (g >> 4) & 0x03030303u));
    } else if constexpr (CODE == DC_IQ2_XXS) {
        const float d = iq_fp16(rd16_a2(sb));
        const uint8_t* gidx = sb + 2 + ib * 8;
        const uint32_t aux = rd32_a2(gidx + 4);
        wsc = d * (0.5f + static_cast<float>(aux >> 28)) * 0.25f;
        const uint64_t gval = iqtab::iq2xxs_grid[__ldg(gidx + l)];
        const uint8_t sgn = r4_ksigns((aux >> (7 * l)) & 127u);
        w0 = sign_negate4(static_cast<uint32_t>(gval), sgn & 0xFu);
        w1 = sign_negate4(static_cast<uint32_t>(gval >> 32), sgn >> 4);
    } else if constexpr (CODE == DC_IQ2_XS) {
        const float d = iq_fp16(rd16_a2(sb));
        const uint8_t scb = __ldg(sb + 66 + ib);
        wsc = d * (0.5f + static_cast<float>((l < 2) ? (scb & 0x0Fu) : (scb >> 4))) * 0.25f;
        const uint16_t qw = rd16_a2(sb + 2 + lane * 2);
        const uint64_t gval = iqtab::iq2xs_grid[qw & 511u];
        const uint8_t sgn = r4_ksigns(qw >> 9);
        w0 = sign_negate4(static_cast<uint32_t>(gval), sgn & 0xFu);
        w1 = sign_negate4(static_cast<uint32_t>(gval >> 32), sgn >> 4);
    } else if constexpr (CODE == DC_IQ2_S) {
        const float d = iq_fp16(rd16_a2(sb));
        const uint8_t scb = __ldg(sb + 74 + ib);
        wsc = d * (0.5f + static_cast<float>((l < 2) ? (scb & 0x0Fu) : (scb >> 4))) * 0.25f;
        const uint32_t idx = static_cast<uint32_t>(__ldg(sb + 2 + lane)) |
                             ((static_cast<uint32_t>(__ldg(sb + 66 + ib)) << (8 - 2 * l)) & 0x300u);
        const uint64_t gval = iqtab::iq2s_grid[idx];
        const uint8_t sgn = __ldg(sb + 34 + lane);
        w0 = sign_negate4(static_cast<uint32_t>(gval), sgn & 0xFu);
        w1 = sign_negate4(static_cast<uint32_t>(gval >> 32), sgn >> 4);
    } else if constexpr (CODE == DC_IQ3_XXS) {
        const float d = iq_fp16(rd16_a2(sb));
        const uint32_t aux = rd32_a2(sb + 66 + ib * 4);
        wsc = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
        const uint8_t sgn = r4_ksigns((aux >> (7 * l)) & 127u);
        const uint32_t g0 = iqtab::iq3xxs_grid[__ldg(sb + 2 + lane * 2 + 0)];
        const uint32_t g1 = iqtab::iq3xxs_grid[__ldg(sb + 2 + lane * 2 + 1)];
        w0 = sign_negate4(g0, sgn & 0xFu);
        w1 = sign_negate4(g1, sgn >> 4);
    } else if constexpr (CODE == DC_IQ3_S) {
        const float d = iq_fp16(rd16_a2(sb));
        const uint8_t scb = __ldg(sb + 106 + (ib >> 1));
        wsc = d * static_cast<float>(1u + 2u * ((ib & 1) ? (scb >> 4) : (scb & 0x0Fu)));
        const uint8_t hb = __ldg(sb + 66 + ib);
        const uint32_t i0 = static_cast<uint32_t>(__ldg(sb + 2 + lane * 2 + 0)) | ((static_cast<uint32_t>(hb) << (8 - 2 * l)) & 256u);
        const uint32_t i1 = static_cast<uint32_t>(__ldg(sb + 2 + lane * 2 + 1)) | ((static_cast<uint32_t>(hb) << (7 - 2 * l)) & 256u);
        const uint8_t sgn = __ldg(sb + 74 + lane);
        w0 = sign_negate4(iqtab::iq3s_grid[i0], sgn & 0xFu);
        w1 = sign_negate4(iqtab::iq3s_grid[i1], sgn >> 4);
    } else if constexpr (CODE == DC_IQ4_XS) {
        const float d = iq_fp16(rd16_a2(sb));
        const uint16_t sch = rd16_a2(sb + 2);
        const uint8_t scl = __ldg(sb + 4 + (ib >> 1));
        const int ls = static_cast<int>(((scl >> (4 * (ib & 1))) & 0x0Fu) | (((sch >> (2 * ib)) & 3u) << 4));
        wsc = d * static_cast<float>(ls - 32);
        const uint8_t* qs = sb + 8 + ib * 16 + (l & 1) * 8;
        const bool hi = (l >= 2);
        w0 = iq4nl_unpack4(rd32_a2(qs + 0), hi);
        w1 = iq4nl_unpack4(rd32_a2(qs + 4), hi);
    } else if constexpr (CODE == DC_Q4_K) {
        const float d = iq_fp16(rd16_a2(sb));
        const float dmin = iq_fp16(rd16_a2(sb + 2));
        uint8_t sc = 0, mn = 0;
        iq_k4_sc_min(ib, sb + 4, sc, mn);
        wsc = d * static_cast<float>(sc);
        wmin = dmin * static_cast<float>(mn);
        const uint8_t* qs = sb + 16 + ((ib >> 1) << 5) + l * 8;
        const uint32_t r0 = rd32_a2(qs + 0);
        const uint32_t r1 = rd32_a2(qs + 4);
        w0 = static_cast<int>((ib & 1) ? ((r0 >> 4) & 0x0F0F0F0Fu) : (r0 & 0x0F0F0F0Fu));
        w1 = static_cast<int>((ib & 1) ? ((r1 >> 4) & 0x0F0F0F0Fu) : (r1 & 0x0F0F0F0Fu));
    } else if constexpr (CODE == DC_Q2_K) {
        const uint8_t scb = __ldg(sb + (lane >> 1));
        wsc = iq_fp16(rd16_a2(sb + 80)) * static_cast<float>(scb & 0x0Fu);
        wmin = iq_fp16(rd16_a2(sb + 82)) * static_cast<float>(scb >> 4);
        const uint8_t* qp = sb + 16 + ((ib >> 2) << 5) + l * 8;
        const int sh = (ib & 3) * 2;
        w0 = static_cast<int>((rd32_a2(qp + 0) >> sh) & 0x03030303u);
        w1 = static_cast<int>((rd32_a2(qp + 4) >> sh) & 0x03030303u);
    } else if constexpr (CODE == DC_Q6_K) {
        const int half = ib >> 2;
        const int plane = ib & 3;
        const int lo_sh = (plane >= 2) ? 4 : 0;
        const int hi_sh = plane * 2;
        const uint8_t* ql = sb + 64 * half + 32 * (plane & 1) + l * 8;
        const uint8_t* qh = sb + 128 + 32 * half + l * 8;
        const uint32_t u0 = ((rd32_a2(ql + 0) >> lo_sh) & 0x0F0F0F0Fu) | (((rd32_a2(qh + 0) >> hi_sh) & 0x03030303u) << 4);
        const uint32_t u1 = ((rd32_a2(ql + 4) >> lo_sh) & 0x0F0F0F0Fu) | (((rd32_a2(qh + 4) >> hi_sh) & 0x03030303u) << 4);
        w0 = static_cast<int>((u0 + 0x60606060u) ^ 0x80808080u);
        w1 = static_cast<int>((u1 + 0x60606060u) ^ 0x80808080u);
        wsc = iq_fp16(rd16_a2(sb + 208)) * static_cast<float>(static_cast<int8_t>(__ldg(sb + 192 + (lane >> 1))));
    } else if constexpr (CODE == DC_GGUF_MXFP4) {
        const uint8_t* blk = sb + ib * 17;
        const uint32_t e = __ldg(blk);
        wsc = (e >= 2u) ? __uint_as_float((e - 1u) << 23) : __uint_as_float(0x00200000u << e);
        const uint8_t* qp = blk + 1 + (l & 1) * 8;
        uint32_t r0, r1;
        __builtin_memcpy(&r0, qp, 4);
        __builtin_memcpy(&r1, qp + 4, 4);
        const uint32_t q0 = (l >= 2) ? (r0 >> 4) : r0;
        const uint32_t q1 = (l >= 2) ? (r1 >> 4) : r1;
        const uint32_t s0 = q0 & 0x07070707u;
        const uint32_t s1 = q1 & 0x07070707u;
        const uint32_t p0 = __builtin_amdgcn_perm(0x0C080604u, 0x03020100u, s0);
        const uint32_t n0 = __builtin_amdgcn_perm(0xF4F8FAFCu, 0xFDFEFF00u, s0);
        w0 = static_cast<int>(__builtin_amdgcn_perm(n0, p0, 0x03020100u | ((q0 & 0x08080808u) >> 1)));
        const uint32_t p1 = __builtin_amdgcn_perm(0x0C080604u, 0x03020100u, s1);
        const uint32_t n1 = __builtin_amdgcn_perm(0xF4F8FAFCu, 0xFDFEFF00u, s1);
        w1 = static_cast<int>(__builtin_amdgcn_perm(n1, p1, 0x03020100u | ((q1 & 0x08080808u) >> 1)));
    } else if constexpr (CODE == DC_Q8_0) {
        const uint8_t* blk = sb + ib * 34;
        wsc = iq_fp16(rd16_a2(blk));
        w0 = static_cast<int>(rd32_a2(blk + 2 + l * 8 + 0));
        w1 = static_cast<int>(rd32_a2(blk + 2 + l * 8 + 4));
    }
}

template <int CODE>
__device__ __forceinline__ float dot8_dp4a(int w0, int w1, float wsc, float wmin, int2 xq, float xsc) {
    int isum = __dp4a(w0, xq.x, 0);
    isum = __dp4a(w1, xq.y, isum);
    if constexpr (CODE == DC_Q4_K || CODE == DC_Q2_K) {
        int sa = __dp4a(0x01010101, xq.x, 0);
        sa = __dp4a(0x01010101, xq.y, sa);
        return xsc * (wsc * static_cast<float>(isum) - wmin * static_cast<float>(sa));
    } else {
        return (wsc * xsc) * static_cast<float>(isum);
    }
}

// Per-32-element symmetric int8 quantizer: 1 warp (32 lanes x 8 elems = 256 elems = 8 subblocks of 32).
// 4 consecutive lanes share one 32-element subblock -> only 2 shuffles, 0 LDS reduction!
__device__ __forceinline__ void quant8_sub32(const float (&v)[8], int2& q_out, float& sc_out) {
    float m = fmaxf(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                    fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
    sc_out = (m > 0.0f) ? (m * (1.0f / 127.0f)) : 0.0f;
    const float inv = (m > 0.0f) ? (127.0f / m) : 0.0f;
    uint32_t p0 = 0u, p1 = 0u;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int q0 = __float2int_rn(v[k] * inv);
        int q1 = __float2int_rn(v[k + 4] * inv);
        q0 = max(-127, min(127, q0));
        q1 = max(-127, min(127, q1));
        p0 |= (static_cast<uint32_t>(q0 & 0xFF) << (8 * k));
        p1 |= (static_cast<uint32_t>(q1 & 0xFF) << (8 * k));
    }
    q_out = make_int2(static_cast<int>(p0), static_cast<int>(p1));
}

// ============================================================================
// 1. Multi-Token LDS-Staged Wave32 DP4A Trunk GEMV (M = 1..8, K % 256 == 0)
//    Unified code path for MT = 1, 2, 4, 8 with RW=2 interleaved rows/warp (2x MLP):
//    Weights loaded & decoded ONCE across M tokens; 100% bit-identical M=1 == M=2..8!
// ============================================================================
template <int CODE, int MT, int RW, bool ACT, typename OutT>
__global__ void __launch_bounds__(256) k_gemv_iq_hip(
    const uint8_t* __restrict__ raw, const __nv_bfloat16* __restrict__ x,
    int M, int N, int K, float cs, OutT* __restrict__ y) {
    constexpr int SBB = iq_sb_bytes(CODE);
    // Stage 2 superblocks (512 elements) per tile -> 4.5 KiB LDS even at MT=8!
    alignas(16) __shared__ int8_t s_xq[MT][512];
    __shared__ float s_xsc[MT][16];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = (static_cast<int>(blockIdx.x) * 8 + warp) * RW;
    const int nsb = K >> 8;

    float acc[RW][MT];
    #pragma unroll
    for (int r = 0; r < RW; ++r)
        #pragma unroll
        for (int m = 0; m < MT; ++m) acc[r][m] = 0.0f;

    #pragma unroll 1
    for (int sb0 = 0; sb0 < nsb; sb0 += 2) {
        const int n_cur = (sb0 + 1 < nsb) ? 2 : 1;
        const int tot_sb = M * n_cur;
        for (int job = warp; job < tot_sb; job += 8) {
            const int m = (n_cur == 2) ? (job >> 1) : job;
            const int u = (n_cur == 2) ? (job & 1) : 0;
            const __nv_bfloat16* xm = x + static_cast<size_t>(m) * K + (sb0 + u) * 256 + lane * 8;
            float v[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float f = __bfloat162float(xm[k]);
                if constexpr (ACT) f = act_relu2(f, cs);
                v[k] = f;
            }
            int2 q2;
            float sc;
            quant8_sub32(v, q2, sc);
            *reinterpret_cast<int2*>(&s_xq[m][u * 256 + lane * 8]) = q2;
            if ((lane & 3) == 0) s_xsc[m][u * 8 + (lane >> 2)] = sc;
        }
        __syncthreads();

        if (row0 < N) {
            #pragma unroll 1
            for (int u = 0; u < n_cur; ++u) {
                const int sbi = sb0 + u;
                int w0[RW], w1[RW];
                float wsc[RW], wmin[RW];
                #pragma unroll
                for (int r = 0; r < RW; ++r) {
                    const int row = min(row0 + r, N - 1);
                    const uint8_t* sb = raw + (static_cast<size_t>(row) * static_cast<size_t>(nsb) + static_cast<size_t>(sbi)) * static_cast<size_t>(SBB);
                    dec8_i8<CODE>(sb, lane, w0[r], w1[r], wsc[r], wmin[r]);
                }
                const int sc_idx = u * 8 + (lane >> 2);
                const int x_off = u * 256 + lane * 8;
                #pragma unroll
                for (int m = 0; m < MT; ++m) {
                    if (m < M) {
                        const int2 xq = *reinterpret_cast<const int2*>(&s_xq[m][x_off]);
                        const float xs = s_xsc[m][sc_idx];
                        #pragma unroll
                        for (int r = 0; r < RW; ++r) {
                            acc[r][m] += dot8_dp4a<CODE>(w0[r], w1[r], wsc[r], wmin[r], xq, xs);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (row0 < N) {
        #pragma unroll
        for (int r = 0; r < RW; ++r) {
            if (row0 + r < N) {
                #pragma unroll
                for (int m = 0; m < MT; ++m) {
                    if (m < M) {
                        const float v = wsum32(acc[r][m]);
                        if (lane == 0) y[static_cast<size_t>(m) * N + row0 + r] = cvt_out<OutT>(v);
                    }
                }
            }
        }
    }
}

template <int CODE, int RW, bool ACT, typename OutT, int MAX_K = 4096>
__global__ void __launch_bounds__(256) k_gemv_iq_hip_m1(
    const uint8_t* __restrict__ raw, const __nv_bfloat16* __restrict__ x,
    int N, int K, float cs, OutT* __restrict__ y) {
    constexpr int SBB = iq_sb_bytes(CODE);
    alignas(16) __shared__ int8_t s_xq[MAX_K];
    __shared__ float s_xsc[MAX_K / 32];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nsb = K >> 8;

    for (int sbi = warp; sbi < nsb; sbi += 8) {
        const __nv_bfloat16* xm = x + sbi * 256 + lane * 8;
        float v[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float f = __bfloat162float(xm[k]);
            if constexpr (ACT) f = act_relu2(f, cs);
            v[k] = f;
        }
        int2 q2;
        float sc;
        quant8_sub32(v, q2, sc);
        *reinterpret_cast<int2*>(&s_xq[sbi * 256 + lane * 8]) = q2;
        if ((lane & 3) == 0) s_xsc[sbi * 8 + (lane >> 2)] = sc;
    }
    __syncthreads();

    const int row0 = (static_cast<int>(blockIdx.x) * 8 + warp) * RW;
    if (row0 >= N) return;

    float acc[RW];
    #pragma unroll
    for (int r = 0; r < RW; ++r) acc[r] = 0.0f;

    #pragma unroll 1
    for (int sbi = 0; sbi < nsb; ++sbi) {
        const int2 xq = *reinterpret_cast<const int2*>(&s_xq[sbi * 256 + lane * 8]);
        const float xs = s_xsc[sbi * 8 + (lane >> 2)];
        int w0[RW], w1[RW];
        float wsc[RW], wmin[RW];
        #pragma unroll
        for (int r = 0; r < RW; ++r) {
            const int row = min(row0 + r, N - 1);
            const uint8_t* sb = raw + (static_cast<size_t>(row) * static_cast<size_t>(nsb) + static_cast<size_t>(sbi)) * static_cast<size_t>(SBB);
            dec8_i8<CODE>(sb, lane, w0[r], w1[r], wsc[r], wmin[r]);
        }
        #pragma unroll
        for (int r = 0; r < RW; ++r) {
            acc[r] += dot8_dp4a<CODE>(w0[r], w1[r], wsc[r], wmin[r], xq, xs);
        }
    }

    #pragma unroll
    for (int r = 0; r < RW; ++r) {
        if (row0 + r < N) {
            const float v = wsum32(acc[r]);
            if (lane == 0) y[row0 + r] = cvt_out<OutT>(v);
        }
    }
}

template <int RW>
__global__ void __launch_bounds__(256) k_gdp_in_q8q6_bf16_m1(
    int c0, const uint8_t* __restrict__ r0, int n0, int g0,
    int c1, const uint8_t* __restrict__ r1, int n1, int g1,
    int c2, const uint8_t* __restrict__ r2, int n2, int g2,
    int c3, const uint8_t* __restrict__ r3, int n3, int g3,
    const __nv_bfloat16* __restrict__ wd, int nd,
    const __nv_bfloat16* __restrict__ wb, int nb,
    const __nv_bfloat16* __restrict__ x, int K, __nv_bfloat16* __restrict__ dst) {
    const int bx = static_cast<int>(blockIdx.x);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int b1 = g0;
    const int b2 = b1 + g1;
    const int b3 = b2 + g2;
    const int b4 = b3 + g3;

    if (bx >= b4) {
        const int idx = (bx - b4) * 8 + warp;
        if (idx >= nd + nb) return;
        const bool is_b = (idx >= nd);
        const int row = is_b ? (idx - nd) : idx;
        const __nv_bfloat16* wr = (is_b ? wb : wd) + static_cast<size_t>(row) * static_cast<size_t>(K);
        float acc = 0.0f;
        for (int c = lane * 4; c < K; c += 128) {
            const uint2 wv = *reinterpret_cast<const uint2*>(wr + c);
            const uint2 xv = *reinterpret_cast<const uint2*>(x + c);
            const __nv_bfloat16* wp = reinterpret_cast<const __nv_bfloat16*>(&wv);
            const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(&xv);
            acc = fmaf(__bfloat162float(wp[0]), __bfloat162float(xp[0]), acc);
            acc = fmaf(__bfloat162float(wp[1]), __bfloat162float(xp[1]), acc);
            acc = fmaf(__bfloat162float(wp[2]), __bfloat162float(xp[2]), acc);
            acc = fmaf(__bfloat162float(wp[3]), __bfloat162float(xp[3]), acc);
        }
        const float v = wsum32(acc);
        if (lane == 0) dst[n0 + n1 + n2 + n3 + idx] = __float2bfloat16_rn(v);
        return;
    }

    int code, N, y_off, local_bx;
    const uint8_t* raw;
    if (bx < b1)      { code = c0; raw = r0; N = n0; y_off = 0;            local_bx = bx; }
    else if (bx < b2) { code = c1; raw = r1; N = n1; y_off = n0;           local_bx = bx - b1; }
    else if (bx < b3) { code = c2; raw = r2; N = n2; y_off = n0 + n1;      local_bx = bx - b2; }
    else              { code = c3; raw = r3; N = n3; y_off = n0 + n1 + n2; local_bx = bx - b3; }

    alignas(16) __shared__ int8_t s_xq[4096];
    __shared__ float s_xsc[128];
    const int nsb = K >> 8;

    for (int sbi = warp; sbi < nsb; sbi += 8) {
        const __nv_bfloat16* xm = x + sbi * 256 + lane * 8;
        float v[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = __bfloat162float(xm[k]);
        int2 q2;
        float sc;
        quant8_sub32(v, q2, sc);
        *reinterpret_cast<int2*>(&s_xq[sbi * 256 + lane * 8]) = q2;
        if ((lane & 3) == 0) s_xsc[sbi * 8 + (lane >> 2)] = sc;
    }
    __syncthreads();

    const int row0 = (local_bx * 8 + warp) * RW;
    if (row0 >= N) return;

    float acc[RW];
    #pragma unroll
    for (int r = 0; r < RW; ++r) acc[r] = 0.0f;

    if (code == DC_Q8_0) {
        constexpr int SBB = iq_sb_bytes(DC_Q8_0);
        #pragma unroll 1
        for (int sbi = 0; sbi < nsb; ++sbi) {
            const int2 xq = *reinterpret_cast<const int2*>(&s_xq[sbi * 256 + lane * 8]);
            const float xs = s_xsc[sbi * 8 + (lane >> 2)];
            int w0[RW], w1[RW];
            float wsc[RW], wmin[RW];
            #pragma unroll
            for (int r = 0; r < RW; ++r) {
                const int row = min(row0 + r, N - 1);
                const uint8_t* sb = raw + (static_cast<size_t>(row) * static_cast<size_t>(nsb) + static_cast<size_t>(sbi)) * static_cast<size_t>(SBB);
                dec8_i8<DC_Q8_0>(sb, lane, w0[r], w1[r], wsc[r], wmin[r]);
            }
            #pragma unroll
            for (int r = 0; r < RW; ++r) acc[r] += dot8_dp4a<DC_Q8_0>(w0[r], w1[r], wsc[r], wmin[r], xq, xs);
        }
    } else {
        constexpr int SBB = iq_sb_bytes(DC_Q6_K);
        #pragma unroll 1
        for (int sbi = 0; sbi < nsb; ++sbi) {
            const int2 xq = *reinterpret_cast<const int2*>(&s_xq[sbi * 256 + lane * 8]);
            const float xs = s_xsc[sbi * 8 + (lane >> 2)];
            int w0[RW], w1[RW];
            float wsc[RW], wmin[RW];
            #pragma unroll
            for (int r = 0; r < RW; ++r) {
                const int row = min(row0 + r, N - 1);
                const uint8_t* sb = raw + (static_cast<size_t>(row) * static_cast<size_t>(nsb) + static_cast<size_t>(sbi)) * static_cast<size_t>(SBB);
                dec8_i8<DC_Q6_K>(sb, lane, w0[r], w1[r], wsc[r], wmin[r]);
            }
            #pragma unroll
            for (int r = 0; r < RW; ++r) acc[r] += dot8_dp4a<DC_Q6_K>(w0[r], w1[r], wsc[r], wmin[r], xq, xs);
        }
    }

    #pragma unroll
    for (int r = 0; r < RW; ++r) {
        if (row0 + r < N) {
            const float v = wsum32(acc[r]);
            if (lane == 0) dst[y_off + row0 + r] = cvt_out<__nv_bfloat16>(v);
        }
    }
}

template <int CODE, int RW>
__device__ __forceinline__ void gdp_in_run_code(
    const uint8_t* __restrict__ raw, int N, int nsb, int row0, int lane,
    const int8_t* __restrict__ s_xq, const float* __restrict__ s_xsc, float (&acc)[RW]) {
    constexpr int SBB = iq_sb_bytes(CODE);
    #pragma unroll 1
    for (int sbi = 0; sbi < nsb; ++sbi) {
        const int2 xq = *reinterpret_cast<const int2*>(&s_xq[sbi * 256 + lane * 8]);
        const float xs = s_xsc[sbi * 8 + (lane >> 2)];
        int w0[RW], w1[RW];
        float wsc[RW], wmin[RW];
        #pragma unroll
        for (int r = 0; r < RW; ++r) {
            const int row = min(row0 + r, N - 1);
            const uint8_t* sb = raw + (static_cast<size_t>(row) * static_cast<size_t>(nsb) + static_cast<size_t>(sbi)) * static_cast<size_t>(SBB);
            dec8_i8<CODE>(sb, lane, w0[r], w1[r], wsc[r], wmin[r]);
        }
        #pragma unroll
        for (int r = 0; r < RW; ++r) acc[r] += dot8_dp4a<CODE>(w0[r], w1[r], wsc[r], wmin[r], xq, xs);
    }
}

template <int RW>
__global__ void __launch_bounds__(256) k_gdp_in_iq_bf16_m1(
    int c0, const uint8_t* __restrict__ r0, int n0, int g0,
    int c1, const uint8_t* __restrict__ r1, int n1, int g1,
    int c2, const uint8_t* __restrict__ r2, int n2, int g2,
    int c3, const uint8_t* __restrict__ r3, int n3, int g3,
    const __nv_bfloat16* __restrict__ wd, int nd,
    const __nv_bfloat16* __restrict__ wb, int nb,
    const __nv_bfloat16* __restrict__ x, int K, __nv_bfloat16* __restrict__ dst) {
    const int bx = static_cast<int>(blockIdx.x);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int b1 = g0;
    const int b2 = b1 + g1;
    const int b3 = b2 + g2;
    const int b4 = b3 + g3;

    if (bx >= b4) {
        const int idx = (bx - b4) * 8 + warp;
        if (idx >= nd + nb) return;
        const bool is_b = (idx >= nd);
        const int row = is_b ? (idx - nd) : idx;
        const __nv_bfloat16* wr = (is_b ? wb : wd) + static_cast<size_t>(row) * static_cast<size_t>(K);
        float acc = 0.0f;
        for (int c = lane * 4; c < K; c += 128) {
            const uint2 wv = *reinterpret_cast<const uint2*>(wr + c);
            const uint2 xv = *reinterpret_cast<const uint2*>(x + c);
            const __nv_bfloat16* wp = reinterpret_cast<const __nv_bfloat16*>(&wv);
            const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(&xv);
            acc = fmaf(__bfloat162float(wp[0]), __bfloat162float(xp[0]), acc);
            acc = fmaf(__bfloat162float(wp[1]), __bfloat162float(xp[1]), acc);
            acc = fmaf(__bfloat162float(wp[2]), __bfloat162float(xp[2]), acc);
            acc = fmaf(__bfloat162float(wp[3]), __bfloat162float(xp[3]), acc);
        }
        const float v = wsum32(acc);
        if (lane == 0) dst[n0 + n1 + n2 + n3 + idx] = __float2bfloat16_rn(v);
        return;
    }

    int code, N, y_off, local_bx;
    const uint8_t* raw;
    if (bx < b1)      { code = c0; raw = r0; N = n0; y_off = 0;            local_bx = bx; }
    else if (bx < b2) { code = c1; raw = r1; N = n1; y_off = n0;           local_bx = bx - b1; }
    else if (bx < b3) { code = c2; raw = r2; N = n2; y_off = n0 + n1;      local_bx = bx - b2; }
    else              { code = c3; raw = r3; N = n3; y_off = n0 + n1 + n2; local_bx = bx - b3; }

    alignas(16) __shared__ int8_t s_xq[4096];
    __shared__ float s_xsc[128];
    const int nsb = K >> 8;

    for (int sbi = warp; sbi < nsb; sbi += 8) {
        const __nv_bfloat16* xm = x + sbi * 256 + lane * 8;
        float v[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = __bfloat162float(xm[k]);
        int2 q2;
        float sc;
        quant8_sub32(v, q2, sc);
        *reinterpret_cast<int2*>(&s_xq[sbi * 256 + lane * 8]) = q2;
        if ((lane & 3) == 0) s_xsc[sbi * 8 + (lane >> 2)] = sc;
    }
    __syncthreads();

    const int row0 = (local_bx * 8 + warp) * RW;
    if (row0 >= N) return;

    float acc[RW];
    #pragma unroll
    for (int r = 0; r < RW; ++r) acc[r] = 0.0f;

    switch (code) {
        case DC_IQ2_XS:  gdp_in_run_code<DC_IQ2_XS, RW>(raw, N, nsb, row0, lane, s_xq, s_xsc, acc); break;
        case DC_IQ2_S:   gdp_in_run_code<DC_IQ2_S, RW>(raw, N, nsb, row0, lane, s_xq, s_xsc, acc); break;
        case DC_IQ3_XXS: gdp_in_run_code<DC_IQ3_XXS, RW>(raw, N, nsb, row0, lane, s_xq, s_xsc, acc); break;
        case DC_IQ3_S:   gdp_in_run_code<DC_IQ3_S, RW>(raw, N, nsb, row0, lane, s_xq, s_xsc, acc); break;
        case DC_IQ4_XS:  gdp_in_run_code<DC_IQ4_XS, RW>(raw, N, nsb, row0, lane, s_xq, s_xsc, acc); break;
        case DC_Q4_K:    gdp_in_run_code<DC_Q4_K, RW>(raw, N, nsb, row0, lane, s_xq, s_xsc, acc); break;
        case DC_Q8_0:    gdp_in_run_code<DC_Q8_0, RW>(raw, N, nsb, row0, lane, s_xq, s_xsc, acc); break;
        case DC_Q6_K:    gdp_in_run_code<DC_Q6_K, RW>(raw, N, nsb, row0, lane, s_xq, s_xsc, acc); break;
        default: break;
    }

    #pragma unroll
    for (int r = 0; r < RW; ++r) {
        if (row0 + r < N) {
            const float v = wsum32(acc[r]);
            if (lane == 0) dst[y_off + row0 + r] = cvt_out<__nv_bfloat16>(v);
        }
    }
}

inline bool launch_gdp_in_hip_m1(const int codes[4], const uint8_t* const raws[4], const int ns[4],
                                 const __nv_bfloat16* w_decay, int n_decay, const __nv_bfloat16* w_beta, int n_beta,
                                 const __nv_bfloat16* x, int K, __nv_bfloat16* dst, cudaStream_t st) {
    if (K <= 0 || K > 4096 || (K & 255) != 0) return false;
    bool all_q8q6 = true;
    for (int i = 0; i < 4; ++i) {
        const int c = codes[i];
        if (c != DC_Q8_0 && c != DC_Q6_K) {
            all_q8q6 = false;
            if (c != DC_IQ2_XS && c != DC_IQ2_S && c != DC_IQ3_XXS && c != DC_IQ3_S && c != DC_IQ4_XS && c != DC_Q4_K) {
                return false;
            }
        }
    }
    static const int rw = [] {
        const char* v = std::getenv("NCX_HIP_M1_RW");
        return v ? std::atoi(v) : 2;
    }();
    const int R = (rw >= 4) ? 32 : ((rw <= 1) ? 8 : 16);
    const int g0 = (ns[0] + R - 1) / R;
    const int g1 = (ns[1] + R - 1) / R;
    const int g2 = (ns[2] + R - 1) / R;
    const int g3 = (ns[3] + R - 1) / R;
    const int gdb = (n_decay + n_beta + 7) / 8;
    const dim3 grid(static_cast<unsigned>(g0 + g1 + g2 + g3 + gdb));
    if (all_q8q6) {
        if (rw >= 4)      k_gdp_in_q8q6_bf16_m1<4><<<grid, 256, 0, st>>>(codes[0], raws[0], ns[0], g0, codes[1], raws[1], ns[1], g1, codes[2], raws[2], ns[2], g2, codes[3], raws[3], ns[3], g3, w_decay, n_decay, w_beta, n_beta, x, K, dst);
        else if (rw <= 1) k_gdp_in_q8q6_bf16_m1<1><<<grid, 256, 0, st>>>(codes[0], raws[0], ns[0], g0, codes[1], raws[1], ns[1], g1, codes[2], raws[2], ns[2], g2, codes[3], raws[3], ns[3], g3, w_decay, n_decay, w_beta, n_beta, x, K, dst);
        else              k_gdp_in_q8q6_bf16_m1<2><<<grid, 256, 0, st>>>(codes[0], raws[0], ns[0], g0, codes[1], raws[1], ns[1], g1, codes[2], raws[2], ns[2], g2, codes[3], raws[3], ns[3], g3, w_decay, n_decay, w_beta, n_beta, x, K, dst);
    } else {
        if (rw >= 4)      k_gdp_in_iq_bf16_m1<4><<<grid, 256, 0, st>>>(codes[0], raws[0], ns[0], g0, codes[1], raws[1], ns[1], g1, codes[2], raws[2], ns[2], g2, codes[3], raws[3], ns[3], g3, w_decay, n_decay, w_beta, n_beta, x, K, dst);
        else if (rw <= 1) k_gdp_in_iq_bf16_m1<1><<<grid, 256, 0, st>>>(codes[0], raws[0], ns[0], g0, codes[1], raws[1], ns[1], g1, codes[2], raws[2], ns[2], g2, codes[3], raws[3], ns[3], g3, w_decay, n_decay, w_beta, n_beta, x, K, dst);
        else              k_gdp_in_iq_bf16_m1<2><<<grid, 256, 0, st>>>(codes[0], raws[0], ns[0], g0, codes[1], raws[1], ns[1], g1, codes[2], raws[2], ns[2], g2, codes[3], raws[3], ns[3], g3, w_decay, n_decay, w_beta, n_beta, x, K, dst);
    }
    return true;
}

template <int CODE, bool ACT, typename OutT>
inline void dispatch_gemv_iq_mt(const uint8_t* raw, const __nv_bfloat16* x, int M, int N, int K, float cs, OutT* y, cudaStream_t st) {
    static const bool m1_fast = [] {
        const char* v = std::getenv("NCX_HIP_M1_FAST");
        return v && std::atoi(v) != 0;
    }();
    static const int m1_rw = [] {
        const char* v = std::getenv("NCX_HIP_M1_RW");
        return v ? std::atoi(v) : 2;
    }();
    if (m1_fast && M == 1 && K <= 4096) {
        const int rw = (m1_rw >= 4) ? 4 : ((m1_rw <= 1) ? 1 : 2);
        const dim3 grid(static_cast<unsigned>((N + 8 * rw - 1) / (8 * rw)));
        if (rw == 4)      k_gemv_iq_hip_m1<CODE, 4, ACT, OutT, 4096><<<grid, 256, 0, st>>>(raw, x, N, K, cs, y);
        else if (rw == 1) k_gemv_iq_hip_m1<CODE, 1, ACT, OutT, 4096><<<grid, 256, 0, st>>>(raw, x, N, K, cs, y);
        else              k_gemv_iq_hip_m1<CODE, 2, ACT, OutT, 4096><<<grid, 256, 0, st>>>(raw, x, N, K, cs, y);
        return;
    }
    static const bool m1_k12k = [] {
        const char* v = std::getenv("NCX_HIP_M1_K12K");
        return v && std::atoi(v) != 0;
    }();
    if (m1_k12k && M == 1 && K > 4096 && K <= 12288 && (CODE == DC_Q6_K || CODE == DC_Q8_0)) {
        const int rw = (m1_rw >= 4) ? 4 : ((m1_rw <= 1) ? 1 : 2);
        const dim3 grid(static_cast<unsigned>((N + 8 * rw - 1) / (8 * rw)));
        if (rw == 4)      k_gemv_iq_hip_m1<CODE, 4, ACT, OutT, 12288><<<grid, 256, 0, st>>>(raw, x, N, K, cs, y);
        else if (rw == 1) k_gemv_iq_hip_m1<CODE, 1, ACT, OutT, 12288><<<grid, 256, 0, st>>>(raw, x, N, K, cs, y);
        else              k_gemv_iq_hip_m1<CODE, 2, ACT, OutT, 12288><<<grid, 256, 0, st>>>(raw, x, N, K, cs, y);
        return;
    }
    constexpr int RW = 2;
    const dim3 grid(static_cast<unsigned>((N + 8 * RW - 1) / (8 * RW)));
    if (M == 1) k_gemv_iq_hip<CODE, 1, RW, ACT, OutT><<<grid, 256, 0, st>>>(raw, x, M, N, K, cs, y);
    else if (M == 2) k_gemv_iq_hip<CODE, 2, RW, ACT, OutT><<<grid, 256, 0, st>>>(raw, x, M, N, K, cs, y);
    else if (M <= 4) k_gemv_iq_hip<CODE, 4, RW, ACT, OutT><<<grid, 256, 0, st>>>(raw, x, M, N, K, cs, y);
    else k_gemv_iq_hip<CODE, 8, RW, ACT, OutT><<<grid, 256, 0, st>>>(raw, x, M, N, K, cs, y);
}

template <bool ACT, typename OutT>
inline bool launch_gemv_iq_hip(int code, const uint8_t* raw, const __nv_bfloat16* x, int M, int N, int K, float cs, OutT* y, cudaStream_t st) {
    if (M < 1 || M > 8 || (K & 255) != 0) return false;
    switch (code) {
        case DC_IQ1_M:     dispatch_gemv_iq_mt<DC_IQ1_M,     ACT, OutT>(raw, x, M, N, K, cs, y, st); return true;
        case DC_IQ2_XXS:   dispatch_gemv_iq_mt<DC_IQ2_XXS,   ACT, OutT>(raw, x, M, N, K, cs, y, st); return true;
        case DC_IQ2_XS:    dispatch_gemv_iq_mt<DC_IQ2_XS,    ACT, OutT>(raw, x, M, N, K, cs, y, st); return true;
        case DC_IQ2_S:     dispatch_gemv_iq_mt<DC_IQ2_S,     ACT, OutT>(raw, x, M, N, K, cs, y, st); return true;
        case DC_IQ3_XXS:   dispatch_gemv_iq_mt<DC_IQ3_XXS,   ACT, OutT>(raw, x, M, N, K, cs, y, st); return true;
        case DC_IQ3_S:     dispatch_gemv_iq_mt<DC_IQ3_S,     ACT, OutT>(raw, x, M, N, K, cs, y, st); return true;
        case DC_IQ4_XS:    dispatch_gemv_iq_mt<DC_IQ4_XS,    ACT, OutT>(raw, x, M, N, K, cs, y, st); return true;
        case DC_Q4_K:      dispatch_gemv_iq_mt<DC_Q4_K,      ACT, OutT>(raw, x, M, N, K, cs, y, st); return true;
        case DC_Q2_K:      dispatch_gemv_iq_mt<DC_Q2_K, ACT, OutT>(raw, x, M, N, K, cs, y, st); return true;
        case DC_Q6_K:      dispatch_gemv_iq_mt<DC_Q6_K, ACT, OutT>(raw, x, M, N, K, cs, y, st); return true;
        case DC_GGUF_MXFP4: dispatch_gemv_iq_mt<DC_GGUF_MXFP4, ACT, OutT>(raw, x, M, N, K, cs, y, st); return true;
        case DC_Q8_0:      dispatch_gemv_iq_mt<DC_Q8_0,      ACT, OutT>(raw, x, M, N, K, cs, y, st); return true;
        case DC_R4_IQ3S:   dispatch_gemv_iq_mt<DC_R4_IQ3S,   ACT, OutT>(raw, x, M, N, K, cs, y, st); return true;
        case DC_R4_IQ3XXS: dispatch_gemv_iq_mt<DC_R4_IQ3XXS, ACT, OutT>(raw, x, M, N, K, cs, y, st); return true;
        case DC_R4_IQ2_32: dispatch_gemv_iq_mt<DC_R4_IQ2_32, ACT, OutT>(raw, x, M, N, K, cs, y, st); return true;
        case DC_R4_IQ2_16: dispatch_gemv_iq_mt<DC_R4_IQ2_16, ACT, OutT>(raw, x, M, N, K, cs, y, st); return true;
        case DC_R4_IQ1_16: dispatch_gemv_iq_mt<DC_R4_IQ1_16, ACT, OutT>(raw, x, M, N, K, cs, y, st); return true;
        default: return false;
    }
}

// ============================================================================
// 2. Fast Superblock-Parallel R4 -> BF16 / F32 Decoder (for M > 8 trunk prefill)
// ============================================================================
template <int CODE, typename OutT>
__global__ void __launch_bounds__(256) k_decode_r4_mat(const uint8_t* __restrict__ src, int n_sb, OutT* __restrict__ out) {
    const int sb_idx = static_cast<int>(blockIdx.x) * 8 + (threadIdx.x >> 5);
    if (sb_idx >= n_sb) return;
    const int lane = threadIdx.x & 31;
    const uint8_t* sb = src + static_cast<size_t>(sb_idx) * 144u;
    int w0 = 0, w1 = 0;
    float wsc = 0.0f, wmin = 0.0f;
    dec8_i8<CODE>(sb, lane, w0, w1, wsc, wmin);
    OutT* dst = out + static_cast<size_t>(sb_idx) * 256u + lane * 8;
    const uint32_t mw[2] = {static_cast<uint32_t>(w0), static_cast<uint32_t>(w1)};
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int8_t q = static_cast<int8_t>((mw[k >> 2] >> (8 * (k & 3))) & 0xFFu);
        dst[k] = cvt_out<OutT>(static_cast<float>(q) * wsc);
    }
}

template <typename OutT>
inline bool launch_decode_r4(int code, const uint8_t* src, int rows, int cols, OutT* out, cudaStream_t st) {
    if (!is_r4_code(code)) return false;
    const int n_sb = static_cast<int>((static_cast<int64_t>(rows) * cols) >> 8);
    const dim3 grid(static_cast<unsigned>((n_sb + 7) / 8));
    switch (code) {
        case DC_R4_IQ3S:   k_decode_r4_mat<DC_R4_IQ3S,   OutT><<<grid, 256, 0, st>>>(src, n_sb, out); return true;
        case DC_R4_IQ3XXS: k_decode_r4_mat<DC_R4_IQ3XXS, OutT><<<grid, 256, 0, st>>>(src, n_sb, out); return true;
        case DC_R4_IQ2_32: k_decode_r4_mat<DC_R4_IQ2_32, OutT><<<grid, 256, 0, st>>>(src, n_sb, out); return true;
        case DC_R4_IQ2_16: k_decode_r4_mat<DC_R4_IQ2_16, OutT><<<grid, 256, 0, st>>>(src, n_sb, out); return true;
        case DC_R4_IQ1_16: k_decode_r4_mat<DC_R4_IQ1_16, OutT><<<grid, 256, 0, st>>>(src, n_sb, out); return true;
        default: return false;
    }
}
inline bool launch_decode_r4_bf16(int code, const uint8_t* src, int rows, int cols, __nv_bfloat16* out, cudaStream_t st) {
    return launch_decode_r4<__nv_bfloat16>(code, src, rows, cols, out, st);
}
inline bool launch_decode_r4_f32(int code, const uint8_t* src, int rows, int cols, float* out, cudaStream_t st) {
    return launch_decode_r4<float>(code, src, rows, cols, out, st);
}

// ============================================================================
// 2b. Fast Superblock-Parallel GGUF IQ/Q8_0 -> int8 + float per-32 Decoder (zero weight loss!)
//     Used by opt-in NCX_R2_SDOT4_IQ=1 on RDNA2 (gfx103x).
// ============================================================================
template <int CODE>
__global__ void __launch_bounds__(256) k_dec_iq_to_s8p32(
    const uint8_t* __restrict__ src, int n_sb, int8_t* __restrict__ wq, float* __restrict__ wsc) {
    const int sb_idx = static_cast<int>(blockIdx.x) * 8 + (threadIdx.x >> 5);
    if (sb_idx >= n_sb) return;
    const int lane = threadIdx.x & 31;
    const uint8_t* sb = src + static_cast<size_t>(sb_idx) * static_cast<size_t>(iq_sb_bytes(CODE));
    int w0 = 0, w1 = 0;
    float sc = 0.0f, mn = 0.0f;
    dec8_i8<CODE>(sb, lane, w0, w1, sc, mn);
    *reinterpret_cast<int2*>(wq + static_cast<size_t>(sb_idx) * 256u + lane * 8) = make_int2(w0, w1);
    if ((lane & 3) == 0) wsc[static_cast<size_t>(sb_idx) * 8u + (lane >> 2)] = sc;
}

inline bool is_s8p32_iq_code(int code) {
    return code == DC_Q8_0 || code == DC_IQ4_XS || code == DC_IQ3_S || code == DC_IQ3_XXS || code == DC_GGUF_MXFP4;
}

inline bool launch_decode_iq_s8p32(int code, const uint8_t* src, int rows, int cols,
                                   int8_t* wq, float* wsc, cudaStream_t st) {
    if (!is_s8p32_iq_code(code) || !src || !wq || !wsc || (cols & 255) != 0) return false;
    const int n_sb = static_cast<int>((static_cast<int64_t>(rows) * cols) >> 8);
    const dim3 grid(static_cast<unsigned>((n_sb + 7) / 8));
    switch (code) {
        case DC_Q8_0:       k_dec_iq_to_s8p32<DC_Q8_0>      <<<grid, 256, 0, st>>>(src, n_sb, wq, wsc); return true;
        case DC_IQ4_XS:     k_dec_iq_to_s8p32<DC_IQ4_XS>    <<<grid, 256, 0, st>>>(src, n_sb, wq, wsc); return true;
        case DC_IQ3_S:      k_dec_iq_to_s8p32<DC_IQ3_S>     <<<grid, 256, 0, st>>>(src, n_sb, wq, wsc); return true;
        case DC_IQ3_XXS:    k_dec_iq_to_s8p32<DC_IQ3_XXS>   <<<grid, 256, 0, st>>>(src, n_sb, wq, wsc); return true;
        case DC_GGUF_MXFP4: k_dec_iq_to_s8p32<DC_GGUF_MXFP4><<<grid, 256, 0, st>>>(src, n_sb, wq, wsc); return true;
        default: return false;
    }
}

// ============================================================================
// 2c. Fast Compile-Time-Templated GGUF IQ/K/Q8 -> FP16 Decoder (16B coalesced uint4 writes)
//     Replaces runtime-switch scalar k_decode_iq_mat<__half> for pure FP16 prefill (SDOT4=0).
// ============================================================================
template <int CODE>
__global__ void __launch_bounds__(256) k_dec_iq_f16_r2(
    const uint8_t* __restrict__ src, int n_sb, __half* __restrict__ out) {
    const int sb_idx = static_cast<int>(blockIdx.x) * 8 + (threadIdx.x >> 5);
    if (sb_idx >= n_sb) return;
    const int lane = threadIdx.x & 31;
    const uint8_t* sb = src + static_cast<size_t>(sb_idx) * static_cast<size_t>(iq_sb_bytes(CODE));
    int w0 = 0, w1 = 0;
    float wsc = 0.0f, wmin = 0.0f;
    dec8_i8<CODE>(sb, lane, w0, w1, wsc, wmin);
    const int8_t* a0 = reinterpret_cast<const int8_t*>(&w0);
    const int8_t* a1 = reinterpret_cast<const int8_t*>(&w1);
    __half h[8];
    if constexpr (CODE == DC_Q4_K || CODE == DC_Q2_K) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            h[k]     = __float2half_rn(fminf(fmaxf(fmaf(wsc, static_cast<float>(static_cast<uint8_t>(a0[k])), -wmin), -65504.0f), 65504.0f));
            h[k + 4] = __float2half_rn(fminf(fmaxf(fmaf(wsc, static_cast<float>(static_cast<uint8_t>(a1[k])), -wmin), -65504.0f), 65504.0f));
        }
    } else {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            h[k]     = __float2half_rn(fminf(fmaxf(wsc * static_cast<float>(a0[k]), -65504.0f), 65504.0f));
            h[k + 4] = __float2half_rn(fminf(fmaxf(wsc * static_cast<float>(a1[k]), -65504.0f), 65504.0f));
        }
    }
    *reinterpret_cast<uint4*>(out + static_cast<size_t>(sb_idx) * 256u + lane * 8) = *reinterpret_cast<const uint4*>(h);
}

inline bool launch_decode_iq_f16_r2(int code, const uint8_t* src, int n_sb, __half* out, cudaStream_t st) {
    if (!src || !out || n_sb <= 0) return false;
    const dim3 grid(static_cast<unsigned>((n_sb + 7) / 8));
    switch (code) {
        case DC_IQ2_XXS:    k_dec_iq_f16_r2<DC_IQ2_XXS>   <<<grid, 256, 0, st>>>(src, n_sb, out); return true;
        case DC_IQ2_XS:     k_dec_iq_f16_r2<DC_IQ2_XS>    <<<grid, 256, 0, st>>>(src, n_sb, out); return true;
        case DC_IQ2_S:      k_dec_iq_f16_r2<DC_IQ2_S>     <<<grid, 256, 0, st>>>(src, n_sb, out); return true;
        case DC_IQ3_XXS:    k_dec_iq_f16_r2<DC_IQ3_XXS>   <<<grid, 256, 0, st>>>(src, n_sb, out); return true;
        case DC_IQ3_S:      k_dec_iq_f16_r2<DC_IQ3_S>     <<<grid, 256, 0, st>>>(src, n_sb, out); return true;
        case DC_IQ4_XS:     k_dec_iq_f16_r2<DC_IQ4_XS>    <<<grid, 256, 0, st>>>(src, n_sb, out); return true;
        case DC_Q4_K:       k_dec_iq_f16_r2<DC_Q4_K>      <<<grid, 256, 0, st>>>(src, n_sb, out); return true;
        case DC_Q2_K:       k_dec_iq_f16_r2<DC_Q2_K>      <<<grid, 256, 0, st>>>(src, n_sb, out); return true;
        case DC_Q6_K:       k_dec_iq_f16_r2<DC_Q6_K>      <<<grid, 256, 0, st>>>(src, n_sb, out); return true;
        case DC_Q8_0:       k_dec_iq_f16_r2<DC_Q8_0>      <<<grid, 256, 0, st>>>(src, n_sb, out); return true;
        case DC_GGUF_MXFP4: k_dec_iq_f16_r2<DC_GGUF_MXFP4><<<grid, 256, 0, st>>>(src, n_sb, out); return true;
        default: return false;
    }
}

// ============================================================================
// 3. Wave32 DP4A Single-Pair Routed Experts (W1 with fused relu^2 + q32 epilogue, W2)
//    Stores quantized intermediate activations directly inside existing sc.h:
//      pair p slot [p*4096 floats = 16384 B]:
//        bytes [0 .. 4095]    = int8_t aq[4096]
//        bytes [4096 .. 4607] = float  asc[128] (per-32 subblock scales!)
//    Zero extra VRAM, zero extra launches, eliminates 1.15M tanhf calls/token!
// ============================================================================
__device__ __forceinline__ int8_t* hbuf_aq_ptr(float* hbuf, int p) {
    return reinterpret_cast<int8_t*>(hbuf + static_cast<size_t>(p) * 4096u);
}
__device__ __forceinline__ const int8_t* hbuf_aq_cptr(const float* hbuf, int p) {
    return reinterpret_cast<const int8_t*>(hbuf + static_cast<size_t>(p) * 4096u);
}
__device__ __forceinline__ float* hbuf_as_ptr(float* hbuf, int p) {
    return hbuf + static_cast<size_t>(p) * 4096u + 1024u;
}
__device__ __forceinline__ const float* hbuf_as_cptr(const float* hbuf, int p) {
    return hbuf + static_cast<size_t>(p) * 4096u + 1024u;
}

// Quantize 128 floats in hs[0..127] with fused act_relu2 -> 128 int8 + 4 float per-32 scales (1 warp = 32 lanes x 4 elems!)
__device__ __forceinline__ void epilogue_act_q32_128(
    const float* hs, int lane, float clamp_scale, int8_t* dst_aq128, float* dst_as4) {
    const float4 hv = *reinterpret_cast<const float4*>(hs + lane * 4);
    float v[4] = {act_relu2(hv.x, clamp_scale), act_relu2(hv.y, clamp_scale),
                  act_relu2(hv.z, clamp_scale), act_relu2(hv.w, clamp_scale)};
    // 8 consecutive lanes = 32 elements -> 3 shuffles (xor 1, 2, 4)!
    float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 4));
    const float sc = (m > 0.0f) ? (m * (1.0f / 127.0f)) : 0.0f;
    const float inv = (m > 0.0f) ? (127.0f / m) : 0.0f;
    uint32_t pk = 0u;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int q = __float2int_rn(v[k] * inv);
        q = max(-127, min(127, q));
        pk |= (static_cast<uint32_t>(q & 0xFF) << (8 * k));
    }
    *reinterpret_cast<uint32_t*>(dst_aq128 + lane * 4) = pk;
    if ((lane & 7) == 0) dst_as4[lane >> 3] = sc;
}

template <int CODE>
__global__ void __launch_bounds__(256) k_expert_iq_w1_hip(
    const ExpDesc* __restrict__ tab, const int* __restrict__ ids, const int* __restrict__ pl,
    const __nv_bfloat16* __restrict__ zb, int K10, float clamp_scale, float* __restrict__ hbuf) {
    constexpr int COLS = 768;
    constexpr int SBB = iq_sb_bytes(CODE);
    alignas(16) __shared__ int8_t s_xq[COLS];
    __shared__ float s_xsc[24];
    alignas(16) __shared__ float hs[128];

    const int p = pl ? pl[blockIdx.y] : static_cast<int>(blockIdx.y);
    const int tok = p / K10;
    const ExpDesc d = tab[ids[p]];
    if (d.base == nullptr) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int chunk = static_cast<int>(blockIdx.x);

    // 3 warps quantize the 3 superblocks (768 elems = 24 subblocks of 32)
    if (warp < 3) {
        const __nv_bfloat16* zr = zb + static_cast<size_t>(tok) * COLS + warp * 256 + lane * 8;
        float v[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = __bfloat162float(zr[k]);
        int2 q2;
        float sc;
        quant8_sub32(v, q2, sc);
        *reinterpret_cast<int2*>(&s_xq[warp * 256 + lane * 8]) = q2;
        if ((lane & 3) == 0) s_xsc[warp * 8 + (lane >> 2)] = sc;
    }
    __syncthreads();

    int2 xq[3];
    float xs[3];
    #pragma unroll
    for (int sbi = 0; sbi < 3; ++sbi) {
        xq[sbi] = *reinterpret_cast<const int2*>(&s_xq[sbi * 256 + lane * 8]);
        xs[sbi] = s_xsc[sbi * 8 + (lane >> 2)];
    }

    // Each warp owns 16 output rows (8 steps of RW=2 interleaved for 2x memory-level parallelism!)
    #pragma unroll 1
    for (int g = 0; g < 8; ++g) {
        const int r0 = chunk * 128 + warp * 16 + g * 2;
        const uint8_t* row0 = d.base + static_cast<size_t>(r0) * static_cast<size_t>(3 * SBB);
        const uint8_t* row1 = row0 + static_cast<size_t>(3 * SBB);
        float a0 = 0.0f, a1 = 0.0f;
        #pragma unroll
        for (int sbi = 0; sbi < 3; ++sbi) {
            int w0, w1;
            float wsc, wmin;
            dec8_i8<CODE>(row0 + static_cast<size_t>(sbi * SBB), lane, w0, w1, wsc, wmin);
            a0 += dot8_dp4a<CODE>(w0, w1, wsc, wmin, xq[sbi], xs[sbi]);
            dec8_i8<CODE>(row1 + static_cast<size_t>(sbi * SBB), lane, w0, w1, wsc, wmin);
            a1 += dot8_dp4a<CODE>(w0, w1, wsc, wmin, xq[sbi], xs[sbi]);
        }
        const float v0 = wsum32(a0);
        const float v1 = wsum32(a1);
        if (lane == 0) {
            hs[warp * 16 + g * 2 + 0] = v0;
            hs[warp * 16 + g * 2 + 1] = v1;
        }
    }
    __syncthreads();

    if (warp == 0) {
        epilogue_act_q32_128(hs, lane, clamp_scale, hbuf_aq_ptr(hbuf, p) + chunk * 128, hbuf_as_ptr(hbuf, p) + chunk * 4);
    }
}

template <int CODE>
__global__ void __launch_bounds__(256) k_expert_iq_w2_hip(
    const ExpDesc* __restrict__ tab, const int* __restrict__ ids, const int* __restrict__ pl,
    const float* __restrict__ hbuf, float* __restrict__ y) {
    constexpr int ROWS = 768;
    constexpr int SBB = iq_sb_bytes(CODE);
    alignas(16) __shared__ int8_t s_xq[4096];
    __shared__ float s_xsc[128];

    const int p = pl ? pl[blockIdx.y] : static_cast<int>(blockIdx.y);
    const ExpDesc d = tab[ids[p]];
    if (d.base == nullptr) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // 256 threads load 4096 int8 (1 uint4/thread) + 128 float scales -> 4.5 KiB LDS!
    const int8_t* aq = hbuf_aq_cptr(hbuf, p);
    const float* as = hbuf_as_cptr(hbuf, p);
    *reinterpret_cast<uint4*>(&s_xq[tid * 16]) = *reinterpret_cast<const uint4*>(aq + tid * 16);
    if (tid < 128) s_xsc[tid] = as[tid];
    __syncthreads();

    const uint8_t* base = d.base + d.w2off;
    const int r0 = (static_cast<int>(blockIdx.x) * 8 + warp) * 2;
    const uint8_t* row0 = base + static_cast<size_t>(r0) * static_cast<size_t>(16 * SBB);
    const uint8_t* row1 = row0 + static_cast<size_t>(16 * SBB);

    float a0 = 0.0f, a1 = 0.0f;
    #pragma unroll 1
    for (int sbi = 0; sbi < 16; ++sbi) {
        const int2 xq = *reinterpret_cast<const int2*>(&s_xq[sbi * 256 + lane * 8]);
        const float xs = s_xsc[sbi * 8 + (lane >> 2)];
        int w0, w1;
        float wsc, wmin;
        dec8_i8<CODE>(row0 + static_cast<size_t>(sbi * SBB), lane, w0, w1, wsc, wmin);
        a0 += dot8_dp4a<CODE>(w0, w1, wsc, wmin, xq, xs);
        dec8_i8<CODE>(row1 + static_cast<size_t>(sbi * SBB), lane, w0, w1, wsc, wmin);
        a1 += dot8_dp4a<CODE>(w0, w1, wsc, wmin, xq, xs);
    }
    const float v0 = wsum32(a0);
    const float v1 = wsum32(a1);
    if (lane == 0) {
        y[static_cast<size_t>(p) * ROWS + r0 + 0] = v0;
        y[static_cast<size_t>(p) * ROWS + r0 + 1] = v1;
    }
}

// ============================================================================
// 4. Deduplicated T = 2..8 Verify Routed Experts (1..4 pairs share weight loads & decode)
//    100% BIT-IDENTICAL to single-pair k_expert_iq_w1_hip / k_expert_iq_w2_hip!
// ============================================================================
template <int CODE>
__global__ void __launch_bounds__(256) k_expert_iq_w1_dedup_hip(
    const ExpDesc* __restrict__ tab, const int* __restrict__ it_exp, const int* __restrict__ it_cnt,
    const int* __restrict__ it_p, const int* __restrict__ n_it,
    const __nv_bfloat16* __restrict__ zb, int K10, float clamp_scale, float* __restrict__ hbuf) {
    constexpr int COLS = 768;
    constexpr int SBB = iq_sb_bytes(CODE);
    const int it = static_cast<int>(blockIdx.y);
    if (it >= *n_it) return;
    const ExpDesc d = tab[it_exp[it]];
    if (d.base == nullptr) return;
    const int cnt = it_cnt[it];

    alignas(16) __shared__ int8_t s_xq[4][COLS];
    __shared__ float s_xsc[4][24];
    alignas(16) __shared__ float hs[4][128];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int chunk = static_cast<int>(blockIdx.x);

    // 3 warps quantize all cnt (1..4) token latent vectors identically to single-pair W1
    if (warp < 3) {
        #pragma unroll 1
        for (int q = 0; q < cnt; ++q) {
            const int tok = it_p[it * 4 + q] / K10;
            const __nv_bfloat16* zr = zb + static_cast<size_t>(tok) * COLS + warp * 256 + lane * 8;
            float v[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) v[k] = __bfloat162float(zr[k]);
            int2 q2;
            float sc;
            quant8_sub32(v, q2, sc);
            *reinterpret_cast<int2*>(&s_xq[q][warp * 256 + lane * 8]) = q2;
            if ((lane & 3) == 0) s_xsc[q][warp * 8 + (lane >> 2)] = sc;
        }
    }
    __syncthreads();

    #pragma unroll 1
    for (int g = 0; g < 8; ++g) {
        const int r0 = chunk * 128 + warp * 16 + g * 2;
        const uint8_t* row0 = d.base + static_cast<size_t>(r0) * static_cast<size_t>(3 * SBB);
        const uint8_t* row1 = row0 + static_cast<size_t>(3 * SBB);
        float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float a1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int sbi = 0; sbi < 3; ++sbi) {
            int w00, w01, w10, w11;
            float ws0, wm0, ws1, wm1;
            dec8_i8<CODE>(row0 + static_cast<size_t>(sbi * SBB), lane, w00, w01, ws0, wm0);
            dec8_i8<CODE>(row1 + static_cast<size_t>(sbi * SBB), lane, w10, w11, ws1, wm1);
            #pragma unroll 1
            for (int q = 0; q < cnt; ++q) {
                const int2 xq = *reinterpret_cast<const int2*>(&s_xq[q][sbi * 256 + lane * 8]);
                const float xs = s_xsc[q][sbi * 8 + (lane >> 2)];
                a0[q] += dot8_dp4a<CODE>(w00, w01, ws0, wm0, xq, xs);
                a1[q] += dot8_dp4a<CODE>(w10, w11, ws1, wm1, xq, xs);
            }
        }
        #pragma unroll 1
        for (int q = 0; q < cnt; ++q) {
            const float v0 = wsum32(a0[q]);
            const float v1 = wsum32(a1[q]);
            if (lane == 0) {
                hs[q][warp * 16 + g * 2 + 0] = v0;
                hs[q][warp * 16 + g * 2 + 1] = v1;
            }
        }
    }
    __syncthreads();

    // Warps 0..cnt-1 concurrently run the exact same epilogue as single-pair W1
    if (warp < cnt) {
        const int p = it_p[it * 4 + warp];
        epilogue_act_q32_128(hs[warp], lane, clamp_scale, hbuf_aq_ptr(hbuf, p) + chunk * 128, hbuf_as_ptr(hbuf, p) + chunk * 4);
    }
}

template <int CODE>
__global__ void __launch_bounds__(256) k_expert_iq_w2_dedup_hip(
    const ExpDesc* __restrict__ tab, const int* __restrict__ it_exp, const int* __restrict__ it_cnt,
    const int* __restrict__ it_p, const int* __restrict__ n_it,
    const float* __restrict__ hbuf, float* __restrict__ y) {
    constexpr int ROWS = 768, COLS = 4096, KT = 1024;
    constexpr int SBB = iq_sb_bytes(CODE);
    const int it = static_cast<int>(blockIdx.y);
    if (it >= *n_it) return;
    const ExpDesc d = tab[it_exp[it]];
    if (d.base == nullptr) return;
    const int cnt = it_cnt[it];

    alignas(16) __shared__ int8_t s_xq[4][KT];
    __shared__ float s_xsc[4][32];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r0 = (static_cast<int>(blockIdx.x) * 8 + warp) * 2;
    const uint8_t* base = d.base + d.w2off;
    const uint8_t* row0 = base + static_cast<size_t>(r0) * static_cast<size_t>(16 * SBB);
    const uint8_t* row1 = row0 + static_cast<size_t>(16 * SBB);

    int ps[4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) ps[q] = (q < cnt) ? it_p[it * 4 + q] : 0;

    float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float a1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    #pragma unroll 1
    for (int st4 = 0; st4 < COLS / KT; ++st4) {
        const int k0 = st4 * KT;
        const int sb0 = st4 * 4;
        // 256 threads load cnt * 64 uint4 chunks (<= 256 total -> 1 load/thread!)
        if (tid < cnt * 64) {
            const int q = tid >> 6, c16 = tid & 63;
            *reinterpret_cast<uint4*>(&s_xq[q][c16 * 16]) =
                *reinterpret_cast<const uint4*>(hbuf_aq_cptr(hbuf, ps[q]) + k0 + c16 * 16);
        }
        if (tid < cnt * 32) {
            const int q = tid >> 5, s32 = tid & 31;
            s_xsc[q][s32] = hbuf_as_cptr(hbuf, ps[q])[st4 * 32 + s32];
        }
        __syncthreads();

        #pragma unroll 1
        for (int u = 0; u < 4; ++u) {
            const int sbi = sb0 + u;
            int w00, w01, w10, w11;
            float ws0, wm0, ws1, wm1;
            dec8_i8<CODE>(row0 + static_cast<size_t>(sbi * SBB), lane, w00, w01, ws0, wm0);
            dec8_i8<CODE>(row1 + static_cast<size_t>(sbi * SBB), lane, w10, w11, ws1, wm1);
            #pragma unroll 1
            for (int q = 0; q < cnt; ++q) {
                const int2 xq = *reinterpret_cast<const int2*>(&s_xq[q][u * 256 + lane * 8]);
                const float xs = s_xsc[q][u * 8 + (lane >> 2)];
                a0[q] += dot8_dp4a<CODE>(w00, w01, ws0, wm0, xq, xs);
                a1[q] += dot8_dp4a<CODE>(w10, w11, ws1, wm1, xq, xs);
            }
        }
        __syncthreads();
    }

    #pragma unroll 1
    for (int q = 0; q < cnt; ++q) {
        const float v0 = wsum32(a0[q]);
        const float v1 = wsum32(a1[q]);
        if (lane == 0) {
            y[static_cast<size_t>(ps[q]) * ROWS + r0 + 0] = v0;
            y[static_cast<size_t>(ps[q]) * ROWS + r0 + 1] = v1;
        }
    }
}

// ============================================================================
// 5. Grouped Prefill (T >= 32): Wave32 INT8 WMMA (gfx11/gfx12) & sdot4 (gfx103x)
// ============================================================================
template <int CODE>
constexpr bool is_sub16_code() {
    return CODE == DC_IQ1_M || CODE == DC_IQ2_XS || CODE == DC_IQ2_S ||
           CODE == DC_R4_IQ2_16 || CODE == DC_R4_IQ1_16;
}

#if defined(NCX_HAVE_WMMA)
template <int CODE>
__device__ __forceinline__ ncx_ifrag load_iq_ifrag(const uint8_t* sb, int sub16, int hh, float& wsc) {
    float wmin = 0.0f;
#if defined(__GFX12__)
    int w0 = 0, w1 = 0;
    dec8_i8<CODE>(sb, sub16 * 2 + hh, w0, w1, wsc, wmin);
    return ncx_i2{w0, w1};
#else
    (void)hh;
    int w0 = 0, w1 = 0, w2 = 0, w3 = 0;
    float wsc2 = 0.0f;
    dec8_i8<CODE>(sb, sub16 * 2 + 0, w0, w1, wsc, wmin);
    dec8_i8<CODE>(sb, sub16 * 2 + 1, w2, w3, wsc2, wmin);
    return ncx_i4{w0, w1, w2, w3};
#endif
}
#endif

template <int CODE, int NT_M>
__global__ void __launch_bounds__(256) k_expert_iq_w1_wmma_hip(
    const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
    const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
    const __nv_bfloat16* __restrict__ zb, int K10, float* __restrict__ h) {
#if defined(NCX_HAVE_WMMA)
    constexpr int ROWS = 4096, COLS = 768, GM = 16 * NT_M;
    constexpr int SBB = iq_sb_bytes(CODE);
    const int it = static_cast<int>(blockIdx.y);
    if (it >= *ng) return;
    alignas(16) __shared__ int8_t xs[GM * COLS];
    __shared__ float xsc[GM * (COLS / 128)];
    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    if (d.base == nullptr) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, n = lane & 15, hh = lane >> 4;

    if (warp < COLS / 128) {
        const int col0 = warp * 128 + lane * 4;
        #pragma unroll 1
        for (int q = 0; q < GM; ++q) {
            float v[4] = {0.f, 0.f, 0.f, 0.f};
            float sc = 0.f;
            uint32_t wh = 0u, wl = 0u;
            if (q < cnt) {
                const int tok = order[s0 + q] / K10;
                const __nv_bfloat16* zr = zb + static_cast<size_t>(tok) * COLS + col0;
                #pragma unroll
                for (int i = 0; i < 4; ++i) v[i] = __bfloat162float(zr[i]);
                sm86q::quant128<false>(v, sc, wh, wl);
            }
            *reinterpret_cast<uint32_t*>(xs + q * COLS + ncx_swz_u32_off(q, col0)) = wh;
            if (lane == 0) xsc[q * 6 + warp] = sc;
        }
    }
    __syncthreads();

    const int r0 = static_cast<int>(blockIdx.x) * 128 + warp * 16;
    const int row = r0 + n;
    const uint8_t* rowp = d.base + static_cast<size_t>(row) * static_cast<size_t>(3 * SBB);
    float facc[NT_M][8];
    #pragma unroll
    for (int mi = 0; mi < NT_M; ++mi)
        #pragma unroll
        for (int i = 0; i < 8; ++i) facc[mi][i] = 0.f;

    #pragma unroll 1
    for (int sbi = 0; sbi < 3; ++sbi) {
        const uint8_t* sb = rowp + static_cast<size_t>(sbi * SBB);
        if constexpr (is_sub16_code<CODE>()) {
            #pragma unroll 1
            for (int sub16 = 0; sub16 < 16; ++sub16) {
                const int k_off = sbi * 256 + sub16 * 16;
                float wsc = 0.0f;
                const ncx_ifrag b = load_iq_ifrag<CODE>(sb, sub16, hh, wsc);
                ncx_i8 itile[NT_M];
                #pragma unroll
                for (int mi = 0; mi < NT_M; ++mi) itile[mi] = {0, 0, 0, 0, 0, 0, 0, 0};
#if defined(__GFX12__)
                __builtin_amdgcn_s_setprio(1);
#endif
                #pragma unroll
                for (int mi = 0; mi < NT_M; ++mi) {
                    const ncx_ifrag a = ncx_load_a_i8_swz(xs, COLS, mi * 16 + n, k_off, hh);
                    itile[mi] = ncx_wmma_i8(a, b, itile[mi]);
                }
#if defined(__GFX12__)
                __builtin_amdgcn_s_setprio(0);
#endif
                const int ch = k_off >> 7;
                #pragma unroll
                for (int mi = 0; mi < NT_M; ++mi)
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int q = mi * 16 + ncx_tok(i, hh);
                        facc[mi][i] = fmaf(static_cast<float>(itile[mi][i]), wsc * xsc[q * 6 + ch], facc[mi][i]);
                    }
            }
        } else {
            #pragma unroll 1
            for (int ib = 0; ib < 8; ++ib) {
                ncx_i8 itile[NT_M];
                #pragma unroll
                for (int mi = 0; mi < NT_M; ++mi) itile[mi] = {0, 0, 0, 0, 0, 0, 0, 0};
                float wsc = 0.0f;
                #pragma unroll
                for (int t = 0; t < 2; ++t) {
                    const int sub16 = ib * 2 + t;
                    const int k_off = sbi * 256 + sub16 * 16;
                    const ncx_ifrag b = load_iq_ifrag<CODE>(sb, sub16, hh, wsc);
#if defined(__GFX12__)
                    __builtin_amdgcn_s_setprio(1);
#endif
                    #pragma unroll
                    for (int mi = 0; mi < NT_M; ++mi) {
                        const ncx_ifrag a = ncx_load_a_i8_swz(xs, COLS, mi * 16 + n, k_off, hh);
                        itile[mi] = ncx_wmma_i8(a, b, itile[mi]);
                    }
#if defined(__GFX12__)
                    __builtin_amdgcn_s_setprio(0);
#endif
                }
                const int ch = (sbi * 256 + ib * 32) >> 7;
                #pragma unroll
                for (int mi = 0; mi < NT_M; ++mi)
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int q = mi * 16 + ncx_tok(i, hh);
                        facc[mi][i] = fmaf(static_cast<float>(itile[mi][i]), wsc * xsc[q * 6 + ch], facc[mi][i]);
                    }
            }
        }
    }

    #pragma unroll
    for (int mi = 0; mi < NT_M; ++mi)
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m = mi * 16 + ncx_tok(i, hh);
            if (m < cnt) h[static_cast<size_t>(order[s0 + m]) * ROWS + row] = facc[mi][i];
        }
#endif
}

template <int CODE, int NT_M>
__global__ void __launch_bounds__(256) k_expert_iq_w2_wmma_hip(
    const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
    const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
    const int8_t* __restrict__ aq, const float* __restrict__ asc, float* __restrict__ y) {
#if defined(NCX_HAVE_WMMA)
    constexpr int ROWS = 768, COLS = 4096, KT = 512, GM = 16 * NT_M;
    constexpr int SBB = iq_sb_bytes(CODE);
    const int it = static_cast<int>(blockIdx.y);
    if (it >= *ng) return;
    alignas(16) __shared__ int8_t xs[GM * KT];
    __shared__ float xsc[GM * (KT / 128)];
    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    if (d.base == nullptr) return;
    const uint8_t* base = d.base + d.w2off;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, n = lane & 15, hh = lane >> 4;
    const int r0 = static_cast<int>(blockIdx.x) * 128 + warp * 16;
    const int row = r0 + n;
    const uint8_t* rowp = base + static_cast<size_t>(row) * static_cast<size_t>(16 * SBB);

    float facc[NT_M][8];
    #pragma unroll
    for (int mi = 0; mi < NT_M; ++mi)
        #pragma unroll
        for (int i = 0; i < 8; ++i) facc[mi][i] = 0.f;

    #pragma unroll 1
    for (int kt = 0; kt < COLS / KT; ++kt) {
        __syncthreads();
        for (int idx = tid; idx < GM * (KT / 16); idx += 256) {
            const int q = idx >> 5, c16 = idx & 31;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (q < cnt) v = *reinterpret_cast<const uint4*>(aq + static_cast<size_t>(order[s0 + q]) * COLS + kt * KT + c16 * 16);
#if defined(__GFX12__)
            const int c8_0 = c16 * 2, c8_1 = c16 * 2 + 1;
            *reinterpret_cast<uint2*>(xs + q * KT + ((c8_0 ^ (q & 15)) << 3)) = make_uint2(v.x, v.y);
            *reinterpret_cast<uint2*>(xs + q * KT + ((c8_1 ^ (q & 15)) << 3)) = make_uint2(v.z, v.w);
#else
            *reinterpret_cast<uint4*>(xs + q * KT + ((c16 ^ (q & 7)) << 4)) = v;
#endif
        }
        for (int idx = tid; idx < GM * 4; idx += 256) {
            const int q = idx >> 2, c4 = idx & 3;
            xsc[q * 4 + c4] = (q < cnt) ? asc[static_cast<size_t>(order[s0 + q]) * 32 + kt * 4 + c4] : 0.f;
        }
        __syncthreads();

        #pragma unroll 1
        for (int sl = 0; sl < 2; ++sl) {
            const int sbi = kt * 2 + sl;
            const uint8_t* sb = rowp + static_cast<size_t>(sbi * SBB);
            if constexpr (is_sub16_code<CODE>()) {
                #pragma unroll 1
                for (int sub16 = 0; sub16 < 16; ++sub16) {
                    const int lk_off = sl * 256 + sub16 * 16;
                    float wsc = 0.0f;
                    const ncx_ifrag b = load_iq_ifrag<CODE>(sb, sub16, hh, wsc);
                    ncx_i8 itile[NT_M];
                    #pragma unroll
                    for (int mi = 0; mi < NT_M; ++mi) itile[mi] = {0, 0, 0, 0, 0, 0, 0, 0};
#if defined(__GFX12__)
                    __builtin_amdgcn_s_setprio(1);
#endif
                    #pragma unroll
                    for (int mi = 0; mi < NT_M; ++mi) {
                        const ncx_ifrag a = ncx_load_a_i8_swz(xs, KT, mi * 16 + n, lk_off, hh);
                        itile[mi] = ncx_wmma_i8(a, b, itile[mi]);
                    }
#if defined(__GFX12__)
                    __builtin_amdgcn_s_setprio(0);
#endif
                    const int c4 = lk_off >> 7;
                    #pragma unroll
                    for (int mi = 0; mi < NT_M; ++mi)
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const int q = mi * 16 + ncx_tok(i, hh);
                            facc[mi][i] = fmaf(static_cast<float>(itile[mi][i]), wsc * xsc[q * 4 + c4], facc[mi][i]);
                        }
                }
            } else {
                #pragma unroll 1
                for (int ib = 0; ib < 8; ++ib) {
                    ncx_i8 itile[NT_M];
                    #pragma unroll
                    for (int mi = 0; mi < NT_M; ++mi) itile[mi] = {0, 0, 0, 0, 0, 0, 0, 0};
                    float wsc = 0.0f;
                    #pragma unroll
                    for (int t = 0; t < 2; ++t) {
                        const int sub16 = ib * 2 + t;
                        const int lk_off = sl * 256 + sub16 * 16;
                        const ncx_ifrag b = load_iq_ifrag<CODE>(sb, sub16, hh, wsc);
#if defined(__GFX12__)
                        __builtin_amdgcn_s_setprio(1);
#endif
                        #pragma unroll
                        for (int mi = 0; mi < NT_M; ++mi) {
                            const ncx_ifrag a = ncx_load_a_i8_swz(xs, KT, mi * 16 + n, lk_off, hh);
                            itile[mi] = ncx_wmma_i8(a, b, itile[mi]);
                        }
#if defined(__GFX12__)
                        __builtin_amdgcn_s_setprio(0);
#endif
                    }
                    const int c4 = (sl * 256 + ib * 32) >> 7;
                    #pragma unroll
                    for (int mi = 0; mi < NT_M; ++mi)
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const int q = mi * 16 + ncx_tok(i, hh);
                            facc[mi][i] = fmaf(static_cast<float>(itile[mi][i]), wsc * xsc[q * 4 + c4], facc[mi][i]);
                        }
                }
            }
        }
    }

    #pragma unroll
    for (int mi = 0; mi < NT_M; ++mi)
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m = mi * 16 + ncx_tok(i, hh);
            if (m < cnt) y[static_cast<size_t>(order[s0 + m]) * ROWS + row] = facc[mi][i];
        }
#endif
}

// RDNA2 (gfx1030/1031/1032) Zero-Spill Wave32 sdot4 8-Token Grouped Prefill for IQ* / R4
template <int CODE>
__global__ void __launch_bounds__(256, 2) k_expert_iq_w1_r2_hip(
    const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
    const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
    const __nv_bfloat16* __restrict__ zb, int K10, float* __restrict__ h) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__))
    constexpr int ROWS = 4096, COLS = 768, GM = 8, RW = 4;
    constexpr int SBB = iq_sb_bytes(CODE);
    const int it = static_cast<int>(blockIdx.y);
    if (it >= *ng) return;
    alignas(16) __shared__ int8_t xs[GM][COLS];
    __shared__ float xsc[GM][24];
    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    if (d.base == nullptr) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;

    if (warp < 3) {
        #pragma unroll 1
        for (int q = 0; q < cnt; ++q) {
            const int tok = order[s0 + q] / K10;
            const __nv_bfloat16* zr = zb + static_cast<size_t>(tok) * COLS + warp * 256 + lane * 8;
            float v[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) v[k] = __bfloat162float(zr[k]);
            int2 q2;
            float sc;
            quant8_sub32(v, q2, sc);
            *reinterpret_cast<int2*>(&xs[q][warp * 256 + lane * 8]) = q2;
            if ((lane & 3) == 0) xsc[q][warp * 8 + (lane >> 2)] = sc;
        }
    }
    __syncthreads();

    const int r0 = static_cast<int>(blockIdx.x) * (8 * RW) + warp * RW;
    float acc[RW][GM];
    #pragma unroll
    for (int j = 0; j < RW; ++j)
        #pragma unroll
        for (int q = 0; q < GM; ++q) acc[j][q] = 0.0f;

    #pragma unroll 1
    for (int sbi = 0; sbi < 3; ++sbi) {
        int w0[RW], w1[RW];
        float ws[RW], wm[RW];
        #pragma unroll
        for (int j = 0; j < RW; ++j) {
            const uint8_t* sb = d.base + (static_cast<size_t>(r0 + j) * 3u + static_cast<size_t>(sbi)) * static_cast<size_t>(SBB);
            dec8_i8<CODE>(sb, lane, w0[j], w1[j], ws[j], wm[j]);
        }
        const int sc_idx = sbi * 8 + (lane >> 2);
        #pragma unroll 1
        for (int q = 0; q < cnt; ++q) {
            const int2 xq = *reinterpret_cast<const int2*>(&xs[q][sbi * 256 + lane * 8]);
            const float xl = xsc[q][sc_idx];
            if constexpr (CODE == DC_Q4_K || CODE == DC_Q2_K) {
                int sa = __dp4a(0x01010101, xq.x, 0);
                sa = __dp4a(0x01010101, xq.y, sa);
                const float saf = static_cast<float>(sa);
                #pragma unroll
                for (int j = 0; j < RW; ++j) {
                    int isum = __dp4a(w0[j], xq.x, 0);
                    isum = __dp4a(w1[j], xq.y, isum);
                    acc[j][q] += xl * (ws[j] * static_cast<float>(isum) - wm[j] * saf);
                }
            } else {
                #pragma unroll
                for (int j = 0; j < RW; ++j) acc[j][q] += dot8_dp4a<CODE>(w0[j], w1[j], ws[j], wm[j], xq, xl);
            }
        }
    }

    #pragma unroll
    for (int j = 0; j < RW; ++j) {
        #pragma unroll 1
        for (int q = 0; q < cnt; ++q) {
            const float v = wsum32(acc[j][q]);
            if (lane == 0) h[static_cast<size_t>(order[s0 + q]) * ROWS + r0 + j] = v;
        }
    }
#endif
}

template <int CODE>
__global__ void __launch_bounds__(256, 2) k_expert_iq_w2_r2_hip(
    const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
    const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
    const int8_t* __restrict__ aq, const float* __restrict__ asc, float* __restrict__ y) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__))
    constexpr int ROWS = 768, COLS = 4096, KT = 512, GM = 8, RW = 2;
    constexpr int SBB = iq_sb_bytes(CODE);
    const int it = static_cast<int>(blockIdx.y);
    if (it >= *ng) return;
    alignas(16) __shared__ int8_t xs[GM][KT];
    __shared__ float xsc[GM][4];
    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    if (d.base == nullptr) return;
    const uint8_t* base = d.base + d.w2off;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int r0 = static_cast<int>(blockIdx.x) * (8 * RW) + warp * RW;

    float acc[RW][GM];
    #pragma unroll
    for (int j = 0; j < RW; ++j)
        #pragma unroll
        for (int q = 0; q < GM; ++q) acc[j][q] = 0.0f;

    #pragma unroll 1
    for (int kt = 0; kt < COLS / KT; ++kt) {
        if (tid < cnt * 32) {
            const int q = tid >> 5, c16 = tid & 31;
            *reinterpret_cast<uint4*>(&xs[q][c16 * 16]) =
                *reinterpret_cast<const uint4*>(aq + static_cast<size_t>(order[s0 + q]) * COLS + kt * KT + c16 * 16);
        }
        if (tid < cnt * 4) {
            const int q = tid >> 2, c4 = tid & 3;
            xsc[q][c4] = asc[static_cast<size_t>(order[s0 + q]) * 32 + kt * 4 + c4];
        }
        __syncthreads();

        #pragma unroll 1
        for (int sl = 0; sl < 2; ++sl) {
            const int sbi = kt * 2 + sl;
            int w0[RW], w1[RW];
            float ws[RW], wm[RW];
            #pragma unroll
            for (int j = 0; j < RW; ++j) {
                const uint8_t* sb = base + (static_cast<size_t>(r0 + j) * 16u + static_cast<size_t>(sbi)) * static_cast<size_t>(SBB);
                dec8_i8<CODE>(sb, lane, w0[j], w1[j], ws[j], wm[j]);
            }
            const int c4 = sl * 2 + (lane >> 4);
            #pragma unroll 1
            for (int q = 0; q < cnt; ++q) {
                const int2 xq = *reinterpret_cast<const int2*>(&xs[q][sl * 256 + lane * 8]);
                const float xl = xsc[q][c4];
                if constexpr (CODE == DC_Q4_K || CODE == DC_Q2_K) {
                    int sa = __dp4a(0x01010101, xq.x, 0);
                    sa = __dp4a(0x01010101, xq.y, sa);
                    const float saf = static_cast<float>(sa);
                    #pragma unroll
                    for (int j = 0; j < RW; ++j) {
                        int isum = __dp4a(w0[j], xq.x, 0);
                        isum = __dp4a(w1[j], xq.y, isum);
                        acc[j][q] += xl * (ws[j] * static_cast<float>(isum) - wm[j] * saf);
                    }
                } else {
                    #pragma unroll
                    for (int j = 0; j < RW; ++j) acc[j][q] += dot8_dp4a<CODE>(w0[j], w1[j], ws[j], wm[j], xq, xl);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int j = 0; j < RW; ++j) {
        #pragma unroll 1
        for (int q = 0; q < cnt; ++q) {
            const float v = wsum32(acc[j][q]);
            if (lane == 0) y[static_cast<size_t>(order[s0 + q]) * ROWS + r0 + j] = v;
        }
    }
#endif
}

// RDNA2 subblock-per-lane kernels (opt-in NCX_R2_SB=1):
//   * W1 MXFP4 (21/28 layers): 1 lane = 1 full 32-weight block (17B), RW=2 -> 1.76x faster, 0 spills.
//   * W2 Q2_K  ( 9/28 layers): 1 lane = 1 full 16-weight subblock,     RW=2 -> 1.55x faster, 0 spills.
//   * W2 IQ1_M ( 6/28 layers): 1 lane = 1 full 16-weight subblock,     RW=2 -> 1.69x faster, 0 spills.
__device__ __forceinline__ float wsum8_r2(float v) {
#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__)
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x161, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x162, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x164, 0xf, 0xf, false));
#endif
    return v;
}

__device__ __forceinline__ void mxfp4_dec8_r2(uint32_t r0, uint32_t r1, bool hi, int& w0, int& w1) {
    const uint32_t q0 = hi ? (r0 >> 4) : r0;
    const uint32_t q1 = hi ? (r1 >> 4) : r1;
    const uint32_t s0 = q0 & 0x07070707u;
    const uint32_t s1 = q1 & 0x07070707u;
    w0 = static_cast<int>(__builtin_amdgcn_perm(__builtin_amdgcn_perm(0xF4F8FAFCu, 0xFDFEFF00u, s0),
                                                __builtin_amdgcn_perm(0x0C080604u, 0x03020100u, s0),
                                                0x03020100u | ((q0 & 0x08080808u) >> 1)));
    w1 = static_cast<int>(__builtin_amdgcn_perm(__builtin_amdgcn_perm(0xF4F8FAFCu, 0xFDFEFF00u, s1),
                                                __builtin_amdgcn_perm(0x0C080604u, 0x03020100u, s1),
                                                0x03020100u | ((q1 & 0x08080808u) >> 1)));
}

__global__ void __launch_bounds__(256, 2) k_expert_iq_w1_mxfp4_r2_hip(
    const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
    const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
    const __nv_bfloat16* __restrict__ zb, int K10, float* __restrict__ h) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__))
    constexpr int ROWS = 4096, COLS = 768, GM = 8, RW = 2, SBB = 136;
    const int it = static_cast<int>(blockIdx.y);
    if (it >= *ng) return;
    alignas(16) __shared__ int8_t xs[GM][COLS];
    __shared__ float xsc[GM][24];
    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    if (d.base == nullptr) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;

    if (warp < 3) {
        #pragma unroll 1
        for (int q = 0; q < cnt; ++q) {
            const int tok = order[s0 + q] / K10;
            const __nv_bfloat16* zr = zb + static_cast<size_t>(tok) * COLS + warp * 256 + lane * 8;
            float v[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) v[k] = __bfloat162float(zr[k]);
            int2 q2;
            float sc;
            quant8_sub32(v, q2, sc);
            *reinterpret_cast<int2*>(&xs[q][warp * 256 + lane * 8]) = q2;
            if ((lane & 3) == 0) xsc[q][warp * 8 + (lane >> 2)] = sc;
        }
    }
    __syncthreads();

    const int sub = lane >> 3;  // 0..3 (4 rows/warp in parallel)
    const int bl = lane & 7;    // 0..7 (8 blocks of 32 weights = 1 superblock)
    const int r0 = static_cast<int>(blockIdx.x) * (32 * RW) + warp * (4 * RW) + sub;
    float acc[RW][GM];
    #pragma unroll
    for (int j = 0; j < RW; ++j)
        #pragma unroll
        for (int q = 0; q < GM; ++q) acc[j][q] = 0.0f;

    #pragma unroll 1
    for (int sbi = 0; sbi < 3; ++sbi) {
        int wl0[RW][2], wh0[RW][2], wl1[RW][2], wh1[RW][2];
        float ws[RW];
        #pragma unroll
        for (int j = 0; j < RW; ++j) {
            const uint8_t* blk = d.base + (static_cast<size_t>(r0 + j * 4) * 3u + static_cast<size_t>(sbi)) * SBB + bl * 17;
            const uint32_t e = __ldg(blk);
            ws[j] = (e >= 2u) ? __uint_as_float((e - 1u) << 23) : __uint_as_float(0x00200000u << e);
            uint32_t u0, u1, u2, u3;
            __builtin_memcpy(&u0, blk + 1, 4);
            __builtin_memcpy(&u1, blk + 5, 4);
            __builtin_memcpy(&u2, blk + 9, 4);
            __builtin_memcpy(&u3, blk + 13, 4);
            mxfp4_dec8_r2(u0, u1, false, wl0[j][0], wl0[j][1]);
            mxfp4_dec8_r2(u2, u3, false, wl1[j][0], wl1[j][1]);
            mxfp4_dec8_r2(u0, u1, true,  wh0[j][0], wh0[j][1]);
            mxfp4_dec8_r2(u2, u3, true,  wh1[j][0], wh1[j][1]);
        }
        const int si = sbi * 8 + bl;
        #pragma unroll 1
        for (int q = 0; q < cnt; ++q) {
            const int4 x0 = *reinterpret_cast<const int4*>(&xs[q][sbi * 256 + bl * 32 + 0]);
            const int4 x1 = *reinterpret_cast<const int4*>(&xs[q][sbi * 256 + bl * 32 + 16]);
            const float xl = xsc[q][si];
            #pragma unroll
            for (int j = 0; j < RW; ++j) {
                int isum = __dp4a(wl0[j][0], x0.x, 0);
                isum = __dp4a(wl0[j][1], x0.y, isum);
                isum = __dp4a(wl1[j][0], x0.z, isum);
                isum = __dp4a(wl1[j][1], x0.w, isum);
                isum = __dp4a(wh0[j][0], x1.x, isum);
                isum = __dp4a(wh0[j][1], x1.y, isum);
                isum = __dp4a(wh1[j][0], x1.z, isum);
                isum = __dp4a(wh1[j][1], x1.w, isum);
                acc[j][q] += (ws[j] * xl) * static_cast<float>(isum);
            }
        }
    }

    #pragma unroll
    for (int j = 0; j < RW; ++j) {
        #pragma unroll 1
        for (int q = 0; q < cnt; ++q) {
            const float v = wsum8_r2(acc[j][q]);
            if (bl == 0) h[static_cast<size_t>(order[s0 + q]) * ROWS + r0 + j * 4] = v;
        }
    }
#endif
}

__global__ void __launch_bounds__(256, 2) k_expert_iq_w2_q2k_r2_hip(
    const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
    const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
    const int8_t* __restrict__ aq, const float* __restrict__ asc, float* __restrict__ y) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__))
    constexpr int ROWS = 768, COLS = 4096, KT = 512, GM = 8, RW = 2, SBB = 84;
    const int it = static_cast<int>(blockIdx.y);
    if (it >= *ng) return;
    alignas(16) __shared__ int8_t xs[GM][KT];
    __shared__ float xsc[GM][4];
    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    if (d.base == nullptr) return;
    const uint8_t* base = d.base + d.w2off;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int sl = lane >> 4, l16 = lane & 15;
    const int group = l16 >> 3, sh = ((l16 >> 1) & 3) * 2, half_byte = (l16 & 1) * 16;
    const int r0 = static_cast<int>(blockIdx.x) * (8 * RW) + warp * RW;

    float acc[RW][GM];
    #pragma unroll
    for (int j = 0; j < RW; ++j)
        #pragma unroll
        for (int q = 0; q < GM; ++q) acc[j][q] = 0.0f;

    #pragma unroll 1
    for (int kt = 0; kt < COLS / KT; ++kt) {
        if (tid < cnt * 32) {
            const int q = tid >> 5, c16 = tid & 31;
            *reinterpret_cast<uint4*>(&xs[q][c16 * 16]) =
                *reinterpret_cast<const uint4*>(aq + static_cast<size_t>(order[s0 + q]) * COLS + kt * KT + c16 * 16);
        }
        if (tid < cnt * 4) {
            const int q = tid >> 2, c4 = tid & 3;
            xsc[q][c4] = asc[static_cast<size_t>(order[s0 + q]) * 32 + kt * 4 + c4];
        }
        __syncthreads();

        const int sbi = kt * 2 + sl;
        int w0[RW], w1[RW], w2[RW], w3[RW];
        float ws[RW], wm[RW];
        #pragma unroll
        for (int j = 0; j < RW; ++j) {
            const uint8_t* sb = base + (static_cast<size_t>(r0 + j) * 16u + static_cast<size_t>(sbi)) * SBB;
            const uint8_t scb = __ldg(sb + l16);
            ws[j] = iq_fp16(rd16_a2(sb + 80)) * static_cast<float>(scb & 0x0Fu);
            wm[j] = iq_fp16(rd16_a2(sb + 82)) * static_cast<float>(scb >> 4);
            const uint8_t* qp = sb + 16 + group * 32 + half_byte;
            w0[j] = static_cast<int>((rd32_a2(qp + 0) >> sh) & 0x03030303u);
            w1[j] = static_cast<int>((rd32_a2(qp + 4) >> sh) & 0x03030303u);
            w2[j] = static_cast<int>((rd32_a2(qp + 8) >> sh) & 0x03030303u);
            w3[j] = static_cast<int>((rd32_a2(qp + 12) >> sh) & 0x03030303u);
        }
        const int c4 = sl * 2 + group;
        #pragma unroll 1
        for (int q = 0; q < cnt; ++q) {
            const int4 xq = *reinterpret_cast<const int4*>(&xs[q][sl * 256 + l16 * 16]);
            const float xl = xsc[q][c4];
            int sa = __dp4a(0x01010101, xq.x, 0);
            sa = __dp4a(0x01010101, xq.y, sa);
            sa = __dp4a(0x01010101, xq.z, sa);
            sa = __dp4a(0x01010101, xq.w, sa);
            const float saf = static_cast<float>(sa);
            #pragma unroll
            for (int j = 0; j < RW; ++j) {
                int isum = __dp4a(w0[j], xq.x, 0);
                isum = __dp4a(w1[j], xq.y, isum);
                isum = __dp4a(w2[j], xq.z, isum);
                isum = __dp4a(w3[j], xq.w, isum);
                acc[j][q] += xl * (ws[j] * static_cast<float>(isum) - wm[j] * saf);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int j = 0; j < RW; ++j) {
        #pragma unroll 1
        for (int q = 0; q < cnt; ++q) {
            const float v = wsum32(acc[j][q]);
            if (lane == 0) y[static_cast<size_t>(order[s0 + q]) * ROWS + r0 + j] = v;
        }
    }
#endif
}

__global__ void __launch_bounds__(256, 2) k_expert_iq_w2_iq1m_r2_hip(
    const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
    const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
    const int8_t* __restrict__ aq, const float* __restrict__ asc, float* __restrict__ y) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__))
    constexpr int ROWS = 768, COLS = 4096, KT = 512, GM = 8, RW = 2, SBB = 56;
    const int it = static_cast<int>(blockIdx.y);
    if (it >= *ng) return;
    alignas(16) __shared__ int8_t xs[GM][KT];
    __shared__ float xsc[GM][4];
    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    if (d.base == nullptr) return;
    const uint8_t* base = d.base + d.w2off;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int sl = lane >> 4, l16 = lane & 15, ib = l16 >> 1, lh = l16 & 1;
    const int r0 = static_cast<int>(blockIdx.x) * (8 * RW) + warp * RW;

    float acc[RW][GM];
    #pragma unroll
    for (int j = 0; j < RW; ++j)
        #pragma unroll
        for (int q = 0; q < GM; ++q) acc[j][q] = 0.0f;

    #pragma unroll 1
    for (int kt = 0; kt < COLS / KT; ++kt) {
        if (tid < cnt * 32) {
            const int q = tid >> 5, c16 = tid & 31;
            *reinterpret_cast<uint4*>(&xs[q][c16 * 16]) =
                *reinterpret_cast<const uint4*>(aq + static_cast<size_t>(order[s0 + q]) * COLS + kt * KT + c16 * 16);
        }
        if (tid < cnt * 4) {
            const int q = tid >> 2, c4 = tid & 3;
            xsc[q][c4] = asc[static_cast<size_t>(order[s0 + q]) * 32 + kt * 4 + c4];
        }
        __syncthreads();

        const int sbi = kt * 2 + sl;
        int w0[RW], w1[RW], w2[RW], w3[RW];
        float ws[RW];
        #pragma unroll
        for (int j = 0; j < RW; ++j) {
            const uint8_t* sb = base + (static_cast<size_t>(r0 + j) * 16u + static_cast<size_t>(sbi)) * SBB;
            const uint16_t s0w = rd16_a2(sb + 48), s1w = rd16_a2(sb + 50), s2w = rd16_a2(sb + 52), s3w = rd16_a2(sb + 54);
            const uint16_t db = static_cast<uint16_t>((s0w >> 12) | ((s1w >> 8) & 0xF0u) | ((s2w >> 4) & 0xF00u) | (s3w & 0xF000u));
            const uint16_t sw = (ib < 2) ? s0w : ((ib < 4) ? s1w : ((ib < 6) ? s2w : s3w));
            ws[j] = iq_fp16(db) * static_cast<float>(2u * ((sw >> (6 * (ib & 1) + (lh ? 3 : 0))) & 7u) + 1u) * 0.125f;
            const uint8_t hb = __ldg(sb + 32 + ib * 2 + lh);
            const uint32_t i0 = static_cast<uint32_t>(__ldg(sb + ib * 4 + lh * 2 + 0)) | ((static_cast<uint32_t>(hb) << 8) & 0x700u);
            const uint32_t i1 = static_cast<uint32_t>(__ldg(sb + ib * 4 + lh * 2 + 1)) | ((static_cast<uint32_t>(hb) << 4) & 0x700u);
            const uint32_t g0 = iqtab::iq1s_grid_gpu[i0], g1 = iqtab::iq1s_grid_gpu[i1];
            const uint32_t t0 = (hb & 0x08u) ? 0x0007FFF7u : 0x000901F9u;
            const uint32_t t1 = (hb & 0x80u) ? 0x0007FFF7u : 0x000901F9u;
            w0[j] = static_cast<int>(__builtin_amdgcn_perm(t0, t0, g0 & 0x03030303u));
            w1[j] = static_cast<int>(__builtin_amdgcn_perm(t0, t0, (g0 >> 4) & 0x03030303u));
            w2[j] = static_cast<int>(__builtin_amdgcn_perm(t1, t1, g1 & 0x03030303u));
            w3[j] = static_cast<int>(__builtin_amdgcn_perm(t1, t1, (g1 >> 4) & 0x03030303u));
        }
        const int c4 = sl * 2 + (ib >> 2);
        #pragma unroll 1
        for (int q = 0; q < cnt; ++q) {
            const int4 x4 = *reinterpret_cast<const int4*>(&xs[q][sl * 256 + l16 * 16]);
            const float xl = xsc[q][c4];
            #pragma unroll
            for (int j = 0; j < RW; ++j) {
                int isum = __dp4a(w0[j], x4.x, 0);
                isum = __dp4a(w1[j], x4.y, isum);
                isum = __dp4a(w2[j], x4.z, isum);
                isum = __dp4a(w3[j], x4.w, isum);
                acc[j][q] += (ws[j] * xl) * static_cast<float>(isum);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int j = 0; j < RW; ++j) {
        #pragma unroll 1
        for (int q = 0; q < cnt; ++q) {
            const float v = wsum32(acc[j][q]);
            if (lane == 0) y[static_cast<size_t>(order[s0 + q]) * ROWS + r0 + j] = v;
        }
    }
#endif
}

__global__ void __launch_bounds__(256, 2) k_expert_iq_w1_iq3xxs_r2_hip(
    const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
    const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
    const __nv_bfloat16* __restrict__ zb, int K10, float* __restrict__ h) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__))
    constexpr int ROWS = 4096, COLS = 768, GM = 8, RW = 2, SBB = 98;
    const int it = static_cast<int>(blockIdx.y);
    if (it >= *ng) return;
    alignas(16) __shared__ int8_t xs[GM][COLS];
    __shared__ float xsc[GM][24];
    __shared__ uint32_t s_grid[256];
    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    if (d.base == nullptr) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    s_grid[tid] = iqtab::iq3xxs_grid[tid];
    if (warp < 3) {
        #pragma unroll 1
        for (int q = 0; q < cnt; ++q) {
            const int tok = order[s0 + q] / K10;
            const __nv_bfloat16* zr = zb + static_cast<size_t>(tok) * COLS + warp * 256 + lane * 8;
            float v[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) v[k] = __bfloat162float(zr[k]);
            int2 q2;
            float sc;
            quant8_sub32(v, q2, sc);
            *reinterpret_cast<int2*>(&xs[q][warp * 256 + lane * 8]) = q2;
            if ((lane & 3) == 0) xsc[q][warp * 8 + (lane >> 2)] = sc;
        }
    }
    __syncthreads();

    const int sub = lane >> 3, bl = lane & 7;
    const int r0 = static_cast<int>(blockIdx.x) * (32 * RW) + warp * (4 * RW) + sub;
    float acc[RW][GM];
    #pragma unroll
    for (int j = 0; j < RW; ++j)
        #pragma unroll
        for (int q = 0; q < GM; ++q) acc[j][q] = 0.0f;

    #pragma unroll 1
    for (int sbi = 0; sbi < 3; ++sbi) {
        int w[RW][8];
        float ws[RW];
        #pragma unroll
        for (int j = 0; j < RW; ++j) {
            const uint8_t* sb = d.base + (static_cast<size_t>(r0 + j * 4) * 3u + static_cast<size_t>(sbi)) * SBB;
            const float dm = iq_fp16(rd16_a2(sb));
            const uint32_t aux = rd32_a2(sb + 66 + bl * 4);
            ws[j] = dm * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
            const uint8_t* qp = sb + 2 + bl * 8;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint8_t sgn = r4_ksigns((aux >> (7 * k)) & 127u);
                w[j][k * 2 + 0] = sign_negate4(s_grid[__ldg(qp + k * 2 + 0)], sgn & 0xFu);
                w[j][k * 2 + 1] = sign_negate4(s_grid[__ldg(qp + k * 2 + 1)], sgn >> 4);
            }
        }
        const int si = sbi * 8 + bl;
        #pragma unroll 1
        for (int q = 0; q < cnt; ++q) {
            const int4 x0 = *reinterpret_cast<const int4*>(&xs[q][sbi * 256 + bl * 32 + 0]);
            const int4 x1 = *reinterpret_cast<const int4*>(&xs[q][sbi * 256 + bl * 32 + 16]);
            const float xl = xsc[q][si];
            #pragma unroll
            for (int j = 0; j < RW; ++j) {
                int isum = __dp4a(w[j][0], x0.x, 0);
                isum = __dp4a(w[j][1], x0.y, isum);
                isum = __dp4a(w[j][2], x0.z, isum);
                isum = __dp4a(w[j][3], x0.w, isum);
                isum = __dp4a(w[j][4], x1.x, isum);
                isum = __dp4a(w[j][5], x1.y, isum);
                isum = __dp4a(w[j][6], x1.z, isum);
                isum = __dp4a(w[j][7], x1.w, isum);
                acc[j][q] += (ws[j] * xl) * static_cast<float>(isum);
            }
        }
    }

    #pragma unroll
    for (int j = 0; j < RW; ++j) {
        #pragma unroll 1
        for (int q = 0; q < cnt; ++q) {
            const float v = wsum8_r2(acc[j][q]);
            if (bl == 0) h[static_cast<size_t>(order[s0 + q]) * ROWS + r0 + j * 4] = v;
        }
    }
#endif
}

__global__ void __launch_bounds__(256, 2) k_expert_iq_w2_iq3xxs_r2_hip(
    const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
    const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
    const int8_t* __restrict__ aq, const float* __restrict__ asc, float* __restrict__ y) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__))
    constexpr int ROWS = 768, COLS = 4096, KT = 512, GM = 8, RW = 2, SBB = 98;
    const int it = static_cast<int>(blockIdx.y);
    if (it >= *ng) return;
    alignas(16) __shared__ int8_t xs[GM][KT];
    __shared__ float xsc[GM][4];
    __shared__ uint32_t s_grid[256];
    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    if (d.base == nullptr) return;
    const uint8_t* base = d.base + d.w2off;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    s_grid[tid] = iqtab::iq3xxs_grid[tid];
    const int sl = lane >> 4, l16 = lane & 15, ib = l16 >> 1, lh = l16 & 1;
    const int r0 = static_cast<int>(blockIdx.x) * (8 * RW) + warp * RW;

    float acc[RW][GM];
    #pragma unroll
    for (int j = 0; j < RW; ++j)
        #pragma unroll
        for (int q = 0; q < GM; ++q) acc[j][q] = 0.0f;

    #pragma unroll 1
    for (int kt = 0; kt < COLS / KT; ++kt) {
        if (tid < cnt * 32) {
            const int q = tid >> 5, c16 = tid & 31;
            *reinterpret_cast<uint4*>(&xs[q][c16 * 16]) =
                *reinterpret_cast<const uint4*>(aq + static_cast<size_t>(order[s0 + q]) * COLS + kt * KT + c16 * 16);
        }
        if (tid < cnt * 4) {
            const int q = tid >> 2, c4 = tid & 3;
            xsc[q][c4] = asc[static_cast<size_t>(order[s0 + q]) * 32 + kt * 4 + c4];
        }
        __syncthreads();

        const int sbi = kt * 2 + sl;
        int w0[RW], w1[RW], w2[RW], w3[RW];
        float ws[RW];
        #pragma unroll
        for (int j = 0; j < RW; ++j) {
            const uint8_t* sb = base + (static_cast<size_t>(r0 + j) * 16u + static_cast<size_t>(sbi)) * SBB;
            const float dm = iq_fp16(rd16_a2(sb));
            const uint32_t aux = rd32_a2(sb + 66 + ib * 4);
            ws[j] = dm * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
            const uint8_t sg0 = r4_ksigns((aux >> (7 * (lh * 2 + 0))) & 127u);
            const uint8_t sg1 = r4_ksigns((aux >> (7 * (lh * 2 + 1))) & 127u);
            const uint8_t* qp = sb + 2 + l16 * 4;
            w0[j] = sign_negate4(s_grid[__ldg(qp + 0)], sg0 & 0xFu);
            w1[j] = sign_negate4(s_grid[__ldg(qp + 1)], sg0 >> 4);
            w2[j] = sign_negate4(s_grid[__ldg(qp + 2)], sg1 & 0xFu);
            w3[j] = sign_negate4(s_grid[__ldg(qp + 3)], sg1 >> 4);
        }
        const int c4 = sl * 2 + (ib >> 2);
        #pragma unroll 1
        for (int q = 0; q < cnt; ++q) {
            const int4 xq = *reinterpret_cast<const int4*>(&xs[q][sl * 256 + l16 * 16]);
            const float xl = xsc[q][c4];
            #pragma unroll
            for (int j = 0; j < RW; ++j) {
                int isum = __dp4a(w0[j], xq.x, 0);
                isum = __dp4a(w1[j], xq.y, isum);
                isum = __dp4a(w2[j], xq.z, isum);
                isum = __dp4a(w3[j], xq.w, isum);
                acc[j][q] += (ws[j] * xl) * static_cast<float>(isum);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int j = 0; j < RW; ++j) {
        #pragma unroll 1
        for (int q = 0; q < cnt; ++q) {
            const float v = wsum32(acc[j][q]);
            if (lane == 0) y[static_cast<size_t>(order[s0 + q]) * ROWS + r0 + j] = v;
        }
    }
#endif
}

__global__ void __launch_bounds__(256, 2) k_expert_iq_w2_iq2xxs_r2_hip(
    const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
    const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
    const int8_t* __restrict__ aq, const float* __restrict__ asc, float* __restrict__ y) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__))
    constexpr int ROWS = 768, COLS = 4096, KT = 512, GM = 8, RW = 2, SBB = 66;
    const int it = static_cast<int>(blockIdx.y);
    if (it >= *ng) return;
    alignas(16) __shared__ int8_t xs[GM][KT];
    __shared__ float xsc[GM][4];
    __shared__ uint64_t s_grid[256];
    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    if (d.base == nullptr) return;
    const uint8_t* base = d.base + d.w2off;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    s_grid[tid] = iqtab::iq2xxs_grid[tid];
    const int sl = lane >> 4, l16 = lane & 15, ib = l16 >> 1, lh = l16 & 1;
    const int r0 = static_cast<int>(blockIdx.x) * (8 * RW) + warp * RW;

    float acc[RW][GM];
    #pragma unroll
    for (int j = 0; j < RW; ++j)
        #pragma unroll
        for (int q = 0; q < GM; ++q) acc[j][q] = 0.0f;

    #pragma unroll 1
    for (int kt = 0; kt < COLS / KT; ++kt) {
        if (tid < cnt * 32) {
            const int q = tid >> 5, c16 = tid & 31;
            *reinterpret_cast<uint4*>(&xs[q][c16 * 16]) =
                *reinterpret_cast<const uint4*>(aq + static_cast<size_t>(order[s0 + q]) * COLS + kt * KT + c16 * 16);
        }
        if (tid < cnt * 4) {
            const int q = tid >> 2, c4 = tid & 3;
            xsc[q][c4] = asc[static_cast<size_t>(order[s0 + q]) * 32 + kt * 4 + c4];
        }
        __syncthreads();

        const int sbi = kt * 2 + sl;
        int w0[RW], w1[RW], w2[RW], w3[RW];
        float ws[RW];
        #pragma unroll
        for (int j = 0; j < RW; ++j) {
            const uint8_t* sb = base + (static_cast<size_t>(r0 + j) * 16u + static_cast<size_t>(sbi)) * SBB;
            const float dm = iq_fp16(rd16_a2(sb));
            const uint8_t* gidx = sb + 2 + ib * 8;
            const uint32_t aux = rd32_a2(gidx + 4);
            ws[j] = dm * (0.5f + static_cast<float>(aux >> 28)) * 0.25f;
            const uint64_t g0 = s_grid[__ldg(gidx + lh * 2 + 0)], g1 = s_grid[__ldg(gidx + lh * 2 + 1)];
            const uint8_t sg0 = r4_ksigns((aux >> (7 * (lh * 2 + 0))) & 127u);
            const uint8_t sg1 = r4_ksigns((aux >> (7 * (lh * 2 + 1))) & 127u);
            w0[j] = sign_negate4(static_cast<uint32_t>(g0), sg0 & 0xFu);
            w1[j] = sign_negate4(static_cast<uint32_t>(g0 >> 32), sg0 >> 4);
            w2[j] = sign_negate4(static_cast<uint32_t>(g1), sg1 & 0xFu);
            w3[j] = sign_negate4(static_cast<uint32_t>(g1 >> 32), sg1 >> 4);
        }
        const int c4 = sl * 2 + (ib >> 2);
        #pragma unroll 1
        for (int q = 0; q < cnt; ++q) {
            const int4 xq = *reinterpret_cast<const int4*>(&xs[q][sl * 256 + l16 * 16]);
            const float xl = xsc[q][c4];
            #pragma unroll
            for (int j = 0; j < RW; ++j) {
                int isum = __dp4a(w0[j], xq.x, 0);
                isum = __dp4a(w1[j], xq.y, isum);
                isum = __dp4a(w2[j], xq.z, isum);
                isum = __dp4a(w3[j], xq.w, isum);
                acc[j][q] += (ws[j] * xl) * static_cast<float>(isum);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int j = 0; j < RW; ++j) {
        #pragma unroll 1
        for (int q = 0; q < cnt; ++q) {
            const float v = wsum32(acc[j][q]);
            if (lane == 0) y[static_cast<size_t>(order[s0 + q]) * ROWS + r0 + j] = v;
        }
    }
#endif
}

// ============================================================================
// 6. Host Dispatchers (per-layer compile-time code dispatch -> 0 runtime switch in kernels!)
// ============================================================================
static int g_iq_layer_c1 = 0;
static int g_iq_layer_c2 = 0;
static int g_iq_max_exp = 512;

inline void set_layer_codes(int c1, int c2) {
    g_iq_layer_c1 = c1;
    g_iq_layer_c2 = c2;
}
inline void set_max_exp(int max_exp) {
    g_iq_max_exp = (max_exp > 0 && max_exp <= 512) ? max_exp : 512;
}

template <int CODE>
inline void launch_w1_one(const ExpDesc* tab, const int* ids, const int* pl, int np, const __nv_bfloat16* z, int K10, float cs, float* hbuf, cudaStream_t st) {
    k_expert_iq_w1_hip<CODE><<<dim3(4096 / 128, np), 256, 0, st>>>(tab, ids, pl, z, K10, cs, hbuf);
}

template <int CODE>
inline void launch_w2_one(const ExpDesc* tab, const int* ids, const int* pl, int np, const float* hbuf, float* y, cudaStream_t st) {
    k_expert_iq_w2_hip<CODE><<<dim3(768 / 16, np), 256, 0, st>>>(tab, ids, pl, hbuf, y);
}

template <int CODE>
inline void launch_w1_dedup_one(const ExpDesc* tab, int np, const __nv_bfloat16* z, int K10, float cs, float* hbuf, cudaStream_t st) {
    k_expert_iq_w1_dedup_hip<CODE><<<dim3(4096 / 128, np), 256, 0, st>>>(
        tab, hipdedup::g_vs.it_exp, hipdedup::g_vs.it_cnt, hipdedup::g_vs.it_p, hipdedup::g_vs.n_it, z, K10, cs, hbuf);
}

template <int CODE>
inline void launch_w2_dedup_one(const ExpDesc* tab, int np, const float* hbuf, float* y, cudaStream_t st) {
    k_expert_iq_w2_dedup_hip<CODE><<<dim3(768 / 16, np), 256, 0, st>>>(
        tab, hipdedup::g_vs.it_exp, hipdedup::g_vs.it_cnt, hipdedup::g_vs.it_p, hipdedup::g_vs.n_it, hbuf, y);
}

template <int CODE>
inline void launch_w1_wmma_bkt(const ExpDesc* tab, const int* order, const int* b_e, const int* b_s, const int* b_c,
                               int stride, const int* ng, int np, const __nv_bfloat16* z, int K10, float* h, cudaStream_t st) {
    const int g0 = std::min(512, np);
    const int g1 = np / 17 + 1;
    k_expert_iq_w1_wmma_hip<CODE, 1><<<dim3(4096 / 128, g0), 256, 0, st>>>(tab, order, b_e, b_s, b_c, ng + 0, z, K10, h);
    if (np > 16) k_expert_iq_w1_wmma_hip<CODE, 2><<<dim3(4096 / 128, g1), 256, 0, st>>>(tab, order, b_e + stride, b_s + stride, b_c + stride, ng + 1, z, K10, h);
}

template <int CODE>
inline void launch_w2_wmma_bkt(const ExpDesc* tab, const int* order, const int* b_e, const int* b_s, const int* b_c,
                               int stride, const int* ng, int np, const int8_t* aq, const float* as, float* y, cudaStream_t st) {
    const int g0 = std::min(512, np);
    const int g1 = np / 17 + 1;
    k_expert_iq_w2_wmma_hip<CODE, 1><<<dim3(768 / 128, g0), 256, 0, st>>>(tab, order, b_e, b_s, b_c, ng + 0, aq, as, y);
    if (np > 16) k_expert_iq_w2_wmma_hip<CODE, 2><<<dim3(768 / 128, g1), 256, 0, st>>>(tab, order, b_e + stride, b_s + stride, b_c + stride, ng + 1, aq, as, y);
}

// 2-bucket grouper for IQ* WMMA grouped prefill: bucket 0 (1..16 pairs -> NT_M=1), bucket 1 (>16 pairs split into chunks of 32 -> NT_M=2).
__global__ void k_group_pairs_iq_bkt2_hip(
    const ExpDesc* __restrict__ tab, const int* __restrict__ ids, const int* __restrict__ pl, int np,
    int* __restrict__ order, int* __restrict__ wl_e, int* __restrict__ wl_s, int* __restrict__ wl_c,
    int stride, int* __restrict__ ng2) {
    __shared__ int cnt[512], start[512], fill[512];
    const int tid = threadIdx.x;
    for (int e = tid; e < 512; e += blockDim.x) { cnt[e] = 0; fill[e] = 0; }
    __syncthreads();
    for (int i = tid; i < np; i += blockDim.x) {
        const int e = ids[pl ? pl[i] : i];
        if (tab[e].base != nullptr) atomicAdd(&cnt[e], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int s = 0, n0 = 0, n1 = 0;
        for (int e = 0; e < 512; ++e) {
            const int c = cnt[e];
            start[e] = s;
            int off = s, rem = c;
            while (rem > 16) {
                const int take = min(32, rem);
                const int idx = stride + n1++;
                wl_e[idx] = e; wl_s[idx] = off; wl_c[idx] = take;
                off += take; rem -= take;
            }
            if (rem > 0) {
                const int idx = n0++;
                wl_e[idx] = e; wl_s[idx] = off; wl_c[idx] = rem;
            }
            s += c;
        }
        ng2[0] = n0;
        ng2[1] = n1;
    }
    __syncthreads();
    for (int i = tid; i < np; i += blockDim.x) {
        const int p = pl ? pl[i] : i;
        const int e = ids[p];
        if (tab[e].base != nullptr) order[start[e] + atomicAdd(&fill[e], 1)] = p;
    }
}

#define NCX_HIPIQ_SWITCH_ALL(CODE_VAR, FN, ...)           \
    switch (CODE_VAR) {                                   \
        case DC_IQ1_M:     FN<DC_IQ1_M>(__VA_ARGS__);     break; \
        case DC_IQ2_XXS:   FN<DC_IQ2_XXS>(__VA_ARGS__);   break; \
        case DC_IQ2_XS:    FN<DC_IQ2_XS>(__VA_ARGS__);    break; \
        case DC_IQ2_S:     FN<DC_IQ2_S>(__VA_ARGS__);     break; \
        case DC_IQ3_XXS:   FN<DC_IQ3_XXS>(__VA_ARGS__);   break; \
        case DC_IQ3_S:     FN<DC_IQ3_S>(__VA_ARGS__);     break; \
        case DC_IQ4_XS:    FN<DC_IQ4_XS>(__VA_ARGS__);    break; \
        case DC_Q4_K:      FN<DC_Q4_K>(__VA_ARGS__);      break; \
        case DC_Q2_K: FN<DC_Q2_K>(__VA_ARGS__); break; \
        case DC_Q6_K: FN<DC_Q6_K>(__VA_ARGS__); break; \
        case DC_GGUF_MXFP4: FN<DC_GGUF_MXFP4>(__VA_ARGS__); break; \
        case DC_Q8_0:      FN<DC_Q8_0>(__VA_ARGS__);      break; \
        case DC_R4_IQ3S:   FN<DC_R4_IQ3S>(__VA_ARGS__);   break; \
        case DC_R4_IQ3XXS: FN<DC_R4_IQ3XXS>(__VA_ARGS__); break; \
        case DC_R4_IQ2_32: FN<DC_R4_IQ2_32>(__VA_ARGS__); break; \
        case DC_R4_IQ2_16: FN<DC_R4_IQ2_16>(__VA_ARGS__); break; \
        case DC_R4_IQ1_16: FN<DC_R4_IQ1_16>(__VA_ARGS__); break; \
        default: return false;                            \
    }

#define NCX_HIPIQ_SWITCH_NOWMMA_Q4K(CODE_VAR, FN, ...)    \
    switch (CODE_VAR) {                                   \
        case DC_IQ1_M:     FN<DC_IQ1_M>(__VA_ARGS__);     break; \
        case DC_IQ2_XXS:   FN<DC_IQ2_XXS>(__VA_ARGS__);   break; \
        case DC_IQ2_XS:    FN<DC_IQ2_XS>(__VA_ARGS__);    break; \
        case DC_IQ2_S:     FN<DC_IQ2_S>(__VA_ARGS__);     break; \
        case DC_IQ3_XXS:   FN<DC_IQ3_XXS>(__VA_ARGS__);   break; \
        case DC_IQ3_S:     FN<DC_IQ3_S>(__VA_ARGS__);     break; \
        case DC_IQ4_XS:    FN<DC_IQ4_XS>(__VA_ARGS__);    break; \
        case DC_Q8_0:      FN<DC_Q8_0>(__VA_ARGS__);      break; \
        case DC_R4_IQ3S:   FN<DC_R4_IQ3S>(__VA_ARGS__);   break; \
        case DC_R4_IQ3XXS: FN<DC_R4_IQ3XXS>(__VA_ARGS__); break; \
        case DC_R4_IQ2_32: FN<DC_R4_IQ2_32>(__VA_ARGS__); break; \
        case DC_R4_IQ2_16: FN<DC_R4_IQ2_16>(__VA_ARGS__); break; \
        case DC_R4_IQ1_16: FN<DC_R4_IQ1_16>(__VA_ARGS__); break; \
        default: return false;                            \
    }

template <int CODE>
inline void launch_w1_r2_one(const ExpDesc* tab, const int* order, const int* wl_e, const int* wl_s, const int* wl_c,
                             const int* ng, int need2, const __nv_bfloat16* z, int K10, float* h, cudaStream_t st) {
    static const bool use_sb = [] {
        const char* v = std::getenv("NCX_R2_SB");
        return v && std::atoi(v) != 0;
    }();
    if constexpr (CODE == DC_GGUF_MXFP4) {
        if (use_sb) {
            k_expert_iq_w1_mxfp4_r2_hip<<<dim3(4096 / 64, need2), 256, 0, st>>>(tab, order, wl_e, wl_s, wl_c, ng, z, K10, h);
            return;
        }
    } else if constexpr (CODE == DC_IQ3_XXS) {
        if (use_sb) {
            k_expert_iq_w1_iq3xxs_r2_hip<<<dim3(4096 / 64, need2), 256, 0, st>>>(tab, order, wl_e, wl_s, wl_c, ng, z, K10, h);
            return;
        }
    }
    k_expert_iq_w1_r2_hip<CODE><<<dim3(4096 / 32, need2), 256, 0, st>>>(tab, order, wl_e, wl_s, wl_c, ng, z, K10, h);
}

template <int CODE>
inline void launch_w2_r2_one(const ExpDesc* tab, const int* order, const int* wl_e, const int* wl_s, const int* wl_c,
                             const int* ng, int need2, const int8_t* aq, const float* as, float* y, cudaStream_t st) {
    static const bool use_sb = [] {
        const char* v = std::getenv("NCX_R2_SB");
        return v && std::atoi(v) != 0;
    }();
    if constexpr (CODE == DC_Q2_K) {
        if (use_sb) {
            k_expert_iq_w2_q2k_r2_hip<<<dim3(768 / 16, need2), 256, 0, st>>>(tab, order, wl_e, wl_s, wl_c, ng, aq, as, y);
            return;
        }
    } else if constexpr (CODE == DC_IQ1_M) {
        if (use_sb) {
            k_expert_iq_w2_iq1m_r2_hip<<<dim3(768 / 16, need2), 256, 0, st>>>(tab, order, wl_e, wl_s, wl_c, ng, aq, as, y);
            return;
        }
    } else if constexpr (CODE == DC_IQ3_XXS) {
        if (use_sb) {
            k_expert_iq_w2_iq3xxs_r2_hip<<<dim3(768 / 16, need2), 256, 0, st>>>(tab, order, wl_e, wl_s, wl_c, ng, aq, as, y);
            return;
        }
    } else if constexpr (CODE == DC_IQ2_XXS) {
        if (use_sb) {
            k_expert_iq_w2_iq2xxs_r2_hip<<<dim3(768 / 16, need2), 256, 0, st>>>(tab, order, wl_e, wl_s, wl_c, ng, aq, as, y);
            return;
        }
    }
    k_expert_iq_w2_r2_hip<CODE><<<dim3(768 / 16, need2), 256, 0, st>>>(tab, order, wl_e, wl_s, wl_c, ng, aq, as, y);
}

struct IqGrpBuf {
    int* order = nullptr;
    int* wl = nullptr;
    int* ng = nullptr;
    int cap1 = 0;
    int cap2 = 0;
};
static IqGrpBuf g_iq_grp;

inline bool try_launch_expert_pairs_iq_hip(
    const ExpDesc* tab, const int* d_ids, const int* d_pairs, int np, int K10, float clamp_scale,
    ExpertScratch& sc, cudaStream_t st, int mode, int cur_T) {
    static const int hip_iq_on = std::getenv("NCX_HIP_IQ") ? std::atoi(std::getenv("NCX_HIP_IQ")) : 1;
    if (!hip_iq_on || g_iq_layer_c1 == 0 || g_iq_layer_c2 == 0) return false;
    const int c1 = g_iq_layer_c1;
    const int c2 = g_iq_layer_c2;

    // Path A: Grouped Prefill (cur_T >= 32, full W1+W2 pass, sc.aq & sc.as available)
    static const int grp_env = std::getenv("NCX_HIP_IQ_GRP") ? std::atoi(std::getenv("NCX_HIP_IQ_GRP")) : 1;
    if (grp_env != 0 && cur_T >= 32 && mode == 0 && sc.h != nullptr && sc.aq != nullptr && sc.as != nullptr &&
        c1 != DC_Q4_K && c2 != DC_Q4_K) {
        const int gen = hip_grouped_arch_gen();
        if ((gen == 11 || gen == 12) && c1 < DC_Q2_K && c2 < DC_Q2_K) {
            auto& gs = g_iq_grp;
            const int need2 = 512 + (np + 15) / 16;
            if (np > gs.cap1) {
                if (gs.order) cudaFree(gs.order);
                gs.cap1 = std::max(np, 4096);
                if (cudaMalloc(&gs.order, static_cast<size_t>(gs.cap1) * sizeof(int)) != cudaSuccess) { (void)cudaGetLastError(); gs.cap1 = 0; }
            }
            if (need2 > gs.cap2) {
                if (gs.wl) cudaFree(gs.wl);
                gs.cap2 = std::max(need2, 2048);
                if (cudaMalloc(&gs.wl, static_cast<size_t>(gs.cap2) * 9 * sizeof(int)) != cudaSuccess) { (void)cudaGetLastError(); gs.cap2 = 0; }
            }
            if (!gs.ng) {
                if (cudaMalloc(&gs.ng, 4 * sizeof(int)) != cudaSuccess) { (void)cudaGetLastError(); gs.ng = nullptr; }
            }
            if (gs.order && gs.wl && gs.ng) {
                const int stride = gs.cap2;
                int* b_e = gs.wl;
                int* b_s = gs.wl + 3 * stride;
                int* b_c = gs.wl + 6 * stride;
                k_group_pairs_iq_bkt2_hip<<<1, 1024, 0, st>>>(tab, d_ids, d_pairs, np, gs.order, b_e, b_s, b_c, stride, gs.ng);
                NCX_HIPIQ_SWITCH_NOWMMA_Q4K(c1, launch_w1_wmma_bkt, tab, gs.order, b_e, b_s, b_c, stride, gs.ng, np, sc.z, K10, sc.h, st);
                if (g_probe) g_probe("x_w1");
                k_expert_act_q8_hip<<<dim3(4096 / 1024, np), 256, 0, st>>>(tab, d_ids, d_pairs, sc.h, clamp_scale, sc.aq, sc.as);
                NCX_HIPIQ_SWITCH_NOWMMA_Q4K(c2, launch_w2_wmma_bkt, tab, gs.order, b_e, b_s, b_c, stride, gs.ng, np, sc.aq, sc.as, sc.y, st);
                if (g_probe) g_probe("x_w2");
                return true;
            }
        } else if (gen == 10) {
            auto& gs = g_iq_grp;
            const int need2 = g_iq_max_exp + (np + 7) / 8;
            if (np > gs.cap1) {
                if (gs.order) cudaFree(gs.order);
                gs.cap1 = std::max(np, 4096);
                if (cudaMalloc(&gs.order, static_cast<size_t>(gs.cap1) * sizeof(int)) != cudaSuccess) { (void)cudaGetLastError(); gs.cap1 = 0; }
            }
            if (need2 > gs.cap2) {
                if (gs.wl) cudaFree(gs.wl);
                gs.cap2 = std::max(need2, 2048);
                if (cudaMalloc(&gs.wl, static_cast<size_t>(gs.cap2) * 9 * sizeof(int)) != cudaSuccess) { (void)cudaGetLastError(); gs.cap2 = 0; }
            }
            if (!gs.ng) {
                if (cudaMalloc(&gs.ng, 4 * sizeof(int)) != cudaSuccess) { (void)cudaGetLastError(); gs.ng = nullptr; }
            }
            if (gs.order && gs.wl && gs.ng) {
                int* wl_e = gs.wl;
                int* wl_s = gs.wl + gs.cap2;
                int* wl_c = gs.wl + 2 * gs.cap2;
                static const bool b2_prof = std::getenv("NCX_B2_SUBPROF") && std::atoi(std::getenv("NCX_B2_SUBPROF")) != 0;
                static double sp_grp = 0, sp_w1 = 0, sp_act = 0, sp_w2 = 0;
                static long sp_n = 0;
                cudaEvent_t se[5] = {};
                if (b2_prof) for (int k = 0; k < 5; ++k) (void)cudaEventCreate(&se[k]);
                if (b2_prof) (void)cudaEventRecord(se[0], st);
                k_group_pairs_t<8><<<1, 1024, 0, st>>>(tab, d_ids, d_pairs, np, gs.order, wl_e, wl_s, wl_c, gs.ng);
                if (b2_prof) (void)cudaEventRecord(se[1], st);
                NCX_HIPIQ_SWITCH_ALL(c1, launch_w1_r2_one, tab, gs.order, wl_e, wl_s, wl_c, gs.ng, need2, sc.z, K10, sc.h, st);
                if (b2_prof) (void)cudaEventRecord(se[2], st);
                if (g_probe) g_probe("x_w1");
                k_expert_act_q8_grp_hip<<<dim3(4096 / 1024, need2), 256, 0, st>>>(tab, gs.order, wl_e, wl_s, wl_c, gs.ng, sc.h, clamp_scale, sc.aq, sc.as);
                if (b2_prof) (void)cudaEventRecord(se[3], st);
                NCX_HIPIQ_SWITCH_ALL(c2, launch_w2_r2_one, tab, gs.order, wl_e, wl_s, wl_c, gs.ng, need2, sc.aq, sc.as, sc.y, st);
                if (b2_prof) {
                    (void)cudaEventRecord(se[4], st);
                    (void)cudaEventSynchronize(se[4]);
                    float m0=0, m1=0, m2=0, m3=0;
                    (void)cudaEventElapsedTime(&m0, se[0], se[1]);
                    (void)cudaEventElapsedTime(&m1, se[1], se[2]);
                    (void)cudaEventElapsedTime(&m2, se[2], se[3]);
                    (void)cudaEventElapsedTime(&m3, se[3], se[4]);
                    sp_grp += m0; sp_w1 += m1; sp_act += m2; sp_w2 += m3; ++sp_n;
                    for (int k = 0; k < 5; ++k) (void)cudaEventDestroy(se[k]);
                    if ((sp_n % 628) == 0) {
                        std::fprintf(stderr, "[b2-sub] n=%ld: grp=%.1fms w1=%.1fms act=%.1fms w2=%.1fms sum=%.1fms\n",
                                     sp_n, sp_grp, sp_w1, sp_act, sp_w2, sp_grp + sp_w1 + sp_act + sp_w2);
                        sp_grp = sp_w1 = sp_act = sp_w2 = 0;
                    }
                }
                if (g_probe) g_probe("x_w2");
                return true;
            }
        }
    }

    // Path B: Deduplicated T = 2..8 Verify (1..4 pairs sharing an expert decode weights ONCE; 100% bit-exact!)
    // Per-arch hardware A/B:
    //   - RDNA4 (R9700 gfx1201): dedup=0 wins (+6.7%, 138.7 vs 130.0 tok/s, T4 14.85 vs 16.74 ms)
    //   - RDNA3.5 (Strix Halo gfx1151): dedup=0 wins (67.7 vs 66.7 tok/s, code 88.3 vs 85.5, T4 30.29 vs 31.51 ms)
    //   - RDNA3 (RX 7900 XT gfx1100): dedup=0 wins (45.1 vs 44.9 tok/s, T4 55.84 vs 67.34 ms)
    //   - RDNA2 (RX 6700 XT gfx1031): dedup=1 wins (4.3 vs 4.2 tok/s, T4 448.2 vs 449.9 ms)
    // Default ON on RDNA2 (gen == 10), OFF on RDNA3/3.5/4 (override via NCX_HIP_IQ_DEDUP=0|1).
    static const int dedup_env = std::getenv("NCX_HIP_IQ_DEDUP") ? std::atoi(std::getenv("NCX_HIP_IQ_DEDUP")) : -1;
    const bool use_dedup = (dedup_env >= 0) ? (dedup_env != 0) : (hip_grouped_arch_gen() == 10);
    if (use_dedup && cur_T >= 2 && cur_T <= 8 && np >= 2 && np <= hipdedup::MAX_VP && hipdedup::ensure_scratch()) {
        hipdedup::k_group_verify_hip<<<1, 32, 0, st>>>(
            d_ids, d_pairs, np, hipdedup::g_vs.it_exp, hipdedup::g_vs.it_cnt, hipdedup::g_vs.it_p, hipdedup::g_vs.n_it);
        if (mode != 2) {
            NCX_HIPIQ_SWITCH_ALL(c1, launch_w1_dedup_one, tab, np, sc.z, K10, clamp_scale, sc.h, st);
        }
        if (g_probe) g_probe("x_w1");
        if (mode != 1) {
            NCX_HIPIQ_SWITCH_ALL(c2, launch_w2_dedup_one, tab, np, sc.h, sc.y, st);
        }
        if (g_probe) g_probe("x_w2");
        return true;
    }

    // Path C: Single-Pair Wave32 DP4A IQ* / R4 Experts (T=1 decode or small fallback)
    static const bool w12_prof = std::getenv("NCX_W1W2_SUBPROF") && std::atoi(std::getenv("NCX_W1W2_SUBPROF")) != 0;
    static double w12_p1 = 0, w12_p2 = 0;
    static long w12_n = 0, w12_np = 0;
    cudaEvent_t w12e[3] = {};
    if (w12_prof && cur_T == 1) {
        for (int k = 0; k < 3; ++k) (void)cudaEventCreate(&w12e[k]);
        (void)cudaEventRecord(w12e[0], st);
    }
    if (mode != 2) {
        NCX_HIPIQ_SWITCH_ALL(c1, launch_w1_one, tab, d_ids, d_pairs, np, sc.z, K10, clamp_scale, sc.h, st);
    }
    if (w12_prof && cur_T == 1) (void)cudaEventRecord(w12e[1], st);
    if (g_probe) g_probe("x_w1");
    if (mode != 1) {
        NCX_HIPIQ_SWITCH_ALL(c2, launch_w2_one, tab, d_ids, d_pairs, np, sc.h, sc.y, st);
    }
    if (w12_prof && cur_T == 1) {
        (void)cudaEventRecord(w12e[2], st);
        (void)cudaEventSynchronize(w12e[2]);
        float m1 = 0, m2 = 0;
        (void)cudaEventElapsedTime(&m1, w12e[0], w12e[1]);
        (void)cudaEventElapsedTime(&m2, w12e[1], w12e[2]);
        w12_p1 += m1; w12_p2 += m2; ++w12_n; w12_np += np;
        for (int k = 0; k < 3; ++k) (void)cudaEventDestroy(w12e[k]);
        if ((w12_n % 7168) == 0) {
            std::fprintf(stderr, "[w12-sub] n=%ld avg_np=%.2f: w1=%.3f ms/tok w2=%.3f ms/tok sum=%.3f ms/tok\n",
                         w12_n, (double)w12_np / w12_n, w12_p1 * 28.0 / w12_n, w12_p2 * 28.0 / w12_n, (w12_p1 + w12_p2) * 28.0 / w12_n);
            w12_p1 = w12_p2 = 0; w12_n = w12_np = 0;
        }
    }
    if (g_probe) g_probe("x_w2");
    return true;
}

#undef NCX_HIPIQ_SWITCH_ALL
#undef NCX_HIPIQ_SWITCH_NOWMMA_Q4K

}  // namespace hipiq
#endif  // STRATA_USE_HIP
