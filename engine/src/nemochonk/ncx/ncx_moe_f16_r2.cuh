// ncx_moe_f16_r2.cuh - Cross-chunk batched FP16 MoE prefill for RDNA2 (gfx103x), opt-in NCX_R2_MOE_F16=1.
// Reuses the existing 128 MiB RDNA2 FP16 GEMM scratch (0 extra VRAM, stays inside RX 6800 128 MiB Infinity Cache).
// Sorts active experts by pair count descending, skips empty experts, picks measured rocBLAS NN sweet-spot M
// (32/64/128/192/320/384/512/640/1024) per batch of B=8 experts, and slices any expert with >1024 pairs so
// 100% of routed pairs execute via ~24-28 TF/s FP16 NN GEMM (FP32 accumulate, W1 and W2 transposed to [K, N]).
#pragma once
#if defined(STRATA_USE_HIP)
#include "ncx_moe_sdot4_r2.cuh"

namespace r2moef16 {

constexpr int B_BATCH = 8;
constexpr int M_CAP   = 1024;
constexpr int W1_N    = 4096;
constexpr int W1_K    = 768;
constexpr int W2_N    = 768;
constexpr int W2_K    = 4096;

__device__ __forceinline__ uint16_t rd16_m(const uint8_t* p) { return __ldg(reinterpret_cast<const uint16_t*>(p)); }
__device__ __forceinline__ uint32_t rd32_m(const uint8_t* p) {
    const uint16_t* h = reinterpret_cast<const uint16_t*>(p);
    return uint32_t(__ldg(h)) | (uint32_t(__ldg(h + 1)) << 16);
}
__device__ __forceinline__ int sneg4_m(uint32_t g, uint32_t s4) {
    const uint32_t t = ((s4 & 0xFu) * 0x00204081u) & 0x01010101u;
    return int((g ^ (t * 0xFFu)) + t);
}
__device__ __forceinline__ uint8_t ksigns_m(uint32_t idx) {
    return static_cast<uint8_t>((idx & 0x7Fu) | ((__popc(idx) & 1u) << 7));
}
__device__ __forceinline__ __half f2h_cl(float v) {
    return __float2half_rn(fminf(fmaxf(v, -65504.0f), 65504.0f));
}

template <int CODE>
__device__ __forceinline__ void dec8_f16(const uint8_t* sb, int lane, __half out[8]) {
    const int ib = lane >> 2, l = lane & 3;
    if constexpr (CODE == DC_GGUF_MXFP4) {
        const uint8_t* blk = sb + ib * 17;
        const uint32_t e = __ldg(blk);
        const float d = (e >= 2u) ? __uint_as_float((e - 1u) << 23) : __uint_as_float(0x00200000u << e);
        const uint8_t* qp = blk + 1 + (l & 1) * 8;
        uint32_t r0, r1;
        __builtin_memcpy(&r0, qp, 4);
        __builtin_memcpy(&r1, qp + 4, 4);
        const uint32_t q0 = (l >= 2) ? (r0 >> 4) : r0;
        const uint32_t q1 = (l >= 2) ? (r1 >> 4) : r1;
        const uint32_t s0 = q0 & 0x07070707u, s1 = q1 & 0x07070707u;
        const int w0 = int(__builtin_amdgcn_perm(__builtin_amdgcn_perm(0xF4F8FAFCu, 0xFDFEFF00u, s0),
                                                 __builtin_amdgcn_perm(0x0C080604u, 0x03020100u, s0),
                                                 0x03020100u | ((q0 & 0x08080808u) >> 1)));
        const int w1 = int(__builtin_amdgcn_perm(__builtin_amdgcn_perm(0xF4F8FAFCu, 0xFDFEFF00u, s1),
                                                 __builtin_amdgcn_perm(0x0C080604u, 0x03020100u, s1),
                                                 0x03020100u | ((q1 & 0x08080808u) >> 1)));
        const int8_t* a0 = reinterpret_cast<const int8_t*>(&w0);
        const int8_t* a1 = reinterpret_cast<const int8_t*>(&w1);
        #pragma unroll
        for (int k = 0; k < 4; ++k) out[k]     = f2h_cl(d * float(a0[k]));
        #pragma unroll
        for (int k = 0; k < 4; ++k) out[k + 4] = f2h_cl(d * float(a1[k]));
    } else if constexpr (CODE == DC_Q2_K) {
        const uint8_t scb = __ldg(sb + (lane >> 1));
        const float dl = iq_fp16(rd16_m(sb + 80)) * float(scb & 0x0Fu);
        const float ml = iq_fp16(rd16_m(sb + 82)) * float(scb >> 4);
        const uint8_t* qp = sb + 16 + ((ib >> 2) << 5) + l * 8;
        const int sh = (ib & 3) * 2;
        const uint32_t w0 = (rd32_m(qp + 0) >> sh) & 0x03030303u;
        const uint32_t w1 = (rd32_m(qp + 4) >> sh) & 0x03030303u;
        const uint8_t* a0 = reinterpret_cast<const uint8_t*>(&w0);
        const uint8_t* a1 = reinterpret_cast<const uint8_t*>(&w1);
        #pragma unroll
        for (int k = 0; k < 4; ++k) out[k]     = f2h_cl(fmaf(dl, float(a0[k]), -ml));
        #pragma unroll
        for (int k = 0; k < 4; ++k) out[k + 4] = f2h_cl(fmaf(dl, float(a1[k]), -ml));
    } else if constexpr (CODE == DC_IQ3_XXS) {
        const float d = iq_fp16(rd16_m(sb));
        const uint32_t aux = rd32_m(sb + 66 + ib * 4);
        const float dl = d * (0.5f + float(aux >> 28)) * 0.5f;
        const uint8_t sgn = ksigns_m((aux >> (7 * l)) & 127u);
        const int w0 = sneg4_m(iqtab::iq3xxs_grid[__ldg(sb + 2 + lane * 2 + 0)], sgn & 0xFu);
        const int w1 = sneg4_m(iqtab::iq3xxs_grid[__ldg(sb + 2 + lane * 2 + 1)], sgn >> 4);
        const int8_t* a0 = reinterpret_cast<const int8_t*>(&w0);
        const int8_t* a1 = reinterpret_cast<const int8_t*>(&w1);
        #pragma unroll
        for (int k = 0; k < 4; ++k) out[k]     = f2h_cl(dl * float(a0[k]));
        #pragma unroll
        for (int k = 0; k < 4; ++k) out[k + 4] = f2h_cl(dl * float(a1[k]));
    } else if constexpr (CODE == DC_IQ3_S) {
        const float d = iq_fp16(rd16_m(sb));
        const uint8_t scb = __ldg(sb + 106 + (ib >> 1));
        const float dl = d * float(1u + 2u * ((ib & 1) ? (scb >> 4) : (scb & 0x0Fu)));
        const uint8_t hb = __ldg(sb + 66 + ib);
        const uint32_t i0 = uint32_t(__ldg(sb + 2 + lane * 2 + 0)) | ((uint32_t(hb) << (8 - 2 * l)) & 256u);
        const uint32_t i1 = uint32_t(__ldg(sb + 2 + lane * 2 + 1)) | ((uint32_t(hb) << (7 - 2 * l)) & 256u);
        const uint8_t sgn = __ldg(sb + 74 + lane);
        const int w0 = sneg4_m(iqtab::iq3s_grid[i0], sgn & 0xFu);
        const int w1 = sneg4_m(iqtab::iq3s_grid[i1], sgn >> 4);
        const int8_t* a0 = reinterpret_cast<const int8_t*>(&w0);
        const int8_t* a1 = reinterpret_cast<const int8_t*>(&w1);
        #pragma unroll
        for (int k = 0; k < 4; ++k) out[k]     = f2h_cl(dl * float(a0[k]));
        #pragma unroll
        for (int k = 0; k < 4; ++k) out[k + 4] = f2h_cl(dl * float(a1[k]));
    } else if constexpr (CODE == DC_IQ1_M) {
        const uint16_t s0 = rd16_m(sb + 48), s1 = rd16_m(sb + 50), s2 = rd16_m(sb + 52), s3 = rd16_m(sb + 54);
        const uint16_t db = uint16_t((s0 >> 12) | ((s1 >> 8) & 0xF0u) | ((s2 >> 4) & 0xF00u) | (s3 & 0xF000u));
        const uint16_t sw = (ib < 2) ? s0 : ((ib < 4) ? s1 : ((ib < 6) ? s2 : s3));
        const float dl = iq_fp16(db) * float(2u * ((sw >> (6 * (ib & 1) + (l >= 2 ? 3 : 0))) & 7u) + 1u) * 0.125f;
        const uint8_t hb = __ldg(sb + 32 + ib * 2 + (l >> 1));
        const uint32_t idx = uint32_t(__ldg(sb + ib * 4 + l)) |
                             ((l & 1) ? ((uint32_t(hb) << 4) & 0x700u) : ((uint32_t(hb) << 8) & 0x700u));
        const bool neg = (hb & ((l & 1) ? 0x80u : 0x08u)) != 0u;
        const uint32_t g = iqtab::iq1s_grid_gpu[idx];
        const uint32_t tbl = neg ? 0x0007FFF7u : 0x000901F9u;
        const int w0 = int(__builtin_amdgcn_perm(tbl, tbl, g & 0x03030303u));
        const int w1 = int(__builtin_amdgcn_perm(tbl, tbl, (g >> 4) & 0x03030303u));
        const int8_t* a0 = reinterpret_cast<const int8_t*>(&w0);
        const int8_t* a1 = reinterpret_cast<const int8_t*>(&w1);
        #pragma unroll
        for (int k = 0; k < 4; ++k) out[k]     = f2h_cl(dl * float(a0[k]));
        #pragma unroll
        for (int k = 0; k < 4; ++k) out[k + 4] = f2h_cl(dl * float(a1[k]));
    } else if constexpr (CODE == DC_IQ2_XXS) {
        const float d = iq_fp16(rd16_m(sb));
        const uint8_t* gidx = sb + 2 + ib * 8;
        const uint32_t aux = rd32_m(gidx + 4);
        const float dl = d * (0.5f + float(aux >> 28)) * 0.25f;
        const uint64_t gval = iqtab::iq2xxs_grid[__ldg(gidx + l)];
        const uint8_t sgn = ksigns_m((aux >> (7 * l)) & 127u);
        const int w0 = sneg4_m(uint32_t(gval), sgn & 0xFu);
        const int w1 = sneg4_m(uint32_t(gval >> 32), sgn >> 4);
        const int8_t* a0 = reinterpret_cast<const int8_t*>(&w0);
        const int8_t* a1 = reinterpret_cast<const int8_t*>(&w1);
        #pragma unroll
        for (int k = 0; k < 4; ++k) out[k]     = f2h_cl(dl * float(a0[k]));
        #pragma unroll
        for (int k = 0; k < 4; ++k) out[k + 4] = f2h_cl(dl * float(a1[k]));
    } else if constexpr (CODE == DC_IQ2_XS) {
        const float d = iq_fp16(rd16_m(sb));
        const uint8_t scb = __ldg(sb + 66 + ib);
        const float dl = d * (0.5f + float((l < 2) ? (scb & 0x0Fu) : (scb >> 4))) * 0.25f;
        const uint16_t qw = rd16_m(sb + 2 + l * 2 + ib * 8);
        const uint64_t gval = iqtab::iq2xs_grid[qw & 511u];
        const uint8_t sgn = ksigns_m(qw >> 9);
        const int w0 = sneg4_m(uint32_t(gval), sgn & 0xFu);
        const int w1 = sneg4_m(uint32_t(gval >> 32), sgn >> 4);
        const int8_t* a0 = reinterpret_cast<const int8_t*>(&w0);
        const int8_t* a1 = reinterpret_cast<const int8_t*>(&w1);
        #pragma unroll
        for (int k = 0; k < 4; ++k) out[k]     = f2h_cl(dl * float(a0[k]));
        #pragma unroll
        for (int k = 0; k < 4; ++k) out[k + 4] = f2h_cl(dl * float(a1[k]));
    } else if constexpr (CODE == DC_IQ2_S) {
        const float d = iq_fp16(rd16_m(sb));
        const uint8_t scb = __ldg(sb + 74 + ib);
        const float dl = d * (0.5f + float((l < 2) ? (scb & 0x0Fu) : (scb >> 4))) * 0.25f;
        const uint32_t idx = uint32_t(__ldg(sb + 2 + lane)) |
                             ((uint32_t(__ldg(sb + 66 + ib)) << (8 - 2 * l)) & 0x300u);
        const uint64_t gval = iqtab::iq2s_grid[idx];
        const uint8_t sgn = __ldg(sb + 34 + lane);
        const int w0 = sneg4_m(uint32_t(gval), sgn & 0xFu);
        const int w1 = sneg4_m(uint32_t(gval >> 32), sgn >> 4);
        const int8_t* a0 = reinterpret_cast<const int8_t*>(&w0);
        const int8_t* a1 = reinterpret_cast<const int8_t*>(&w1);
        #pragma unroll
        for (int k = 0; k < 4; ++k) out[k]     = f2h_cl(dl * float(a0[k]));
        #pragma unroll
        for (int k = 0; k < 4; ++k) out[k + 4] = f2h_cl(dl * float(a1[k]));
    } else {
        #pragma unroll
        for (int k = 0; k < 8; ++k) out[k] = __float2half_rn(0.0f);
    }
}

// Coalesced transposed decode (R_TILE=32 rows x 1 superblock=256 cols per block, 16 KiB LDS):
// 4 consecutive threads write 4 x 16 B = 64 B coalesced sectors along N (4x fewer transactions vs R_TILE=8).
//   W1 [N=4096, K=768] -> W1_T col-major [4096, 768]  (grid: 128 x 3 x nb)
//   W2 [N=768, K=4096] -> W2_T col-major [768, 4096]  (grid:  24 x 16 x nb)
template <int CODE, int N, int K, bool IS_W2>
__global__ void __launch_bounds__(256) k_dec_wT_f16_batch(
    const ExpDesc* __restrict__ tab, const int* __restrict__ e_list, int b0, int nb, __half* __restrict__ out) {
#if defined(__HIP_DEVICE_COMPILE__)
    constexpr int SB_PER_ROW = K / 256;
    constexpr int SBB = iq_sb_bytes(CODE);
    const int r0 = blockIdx.x * 32;
    const int sbi = blockIdx.y;
    const int b = blockIdx.z;
    if (b >= nb) return;
    const int e = e_list[b0 + b];
    const ExpDesc d = tab[e];
    if (d.base == nullptr) return;
    const uint8_t* base = IS_W2 ? (d.base + d.w2off) : d.base;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ __align__(16) __half sT[32][256];
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int r = it * 8 + warp;
        const uint8_t* sb = base + (static_cast<size_t>(r0 + r) * SB_PER_ROW + sbi) * SBB;
        __half h[8];
        dec8_f16<CODE>(sb, lane, h);
        *reinterpret_cast<uint4*>(&sT[r][lane * 8]) = *reinterpret_cast<const uint4*>(h);
    }
    __syncthreads();
    const int rl = (tid & 3) * 8;
    const int kl = tid >> 2;
    __half* dst_b = out + static_cast<size_t>(b) * K * N + r0 + rl;
    #pragma unroll
    for (int kg = 0; kg < 4; ++kg) {
        const int k = kg * 64 + kl;
        __half o[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) o[j] = sT[rl + j][k];
        *reinterpret_cast<uint4*>(dst_b + static_cast<size_t>(sbi * 256 + k) * N) = *reinterpret_cast<const uint4*>(o);
    }
#endif
}

// Single-pass cross-chunk grouper: builds CSR offsets for all active experts present in `tab`.
__global__ void k_group_moe_f16_r2(
    const ExpDesc* __restrict__ tab, const int* __restrict__ ids, int np,
    int* __restrict__ order, int* __restrict__ e_off, int* __restrict__ e_cnt) {
    __shared__ int cnt[512], start[512], fill[512];
    const int tid = threadIdx.x;
    for (int e = tid; e < 512; e += blockDim.x) { cnt[e] = 0; fill[e] = 0; }
    __syncthreads();
    for (int i = tid; i < np; i += blockDim.x) {
        const int e = ids[i];
        if (tab[e].base != nullptr) atomicAdd(&cnt[e], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int s = 0;
        for (int e = 0; e < 512; ++e) {
            const int c = cnt[e];
            start[e] = s;
            e_off[e] = s;
            e_cnt[e] = c;
            s += c;
        }
    }
    __syncthreads();
    for (int i = tid; i < np; i += blockDim.x) {
        const int e = ids[i];
        if (tab[e].base != nullptr) order[start[e] + atomicAdd(&fill[e], 1)] = i;
    }
}

__global__ void k_gather_latent_f16(
    const __nv_bfloat16* __restrict__ z, int K10,
    const int* __restrict__ order, const int* __restrict__ e_off, const int* __restrict__ e_cnt,
    const int* __restrict__ e_list, int b0, int nb, int s_off, int M_use, __half* __restrict__ A_f16) {
    const int b = blockIdx.z;
    const int q = blockIdx.y;
    if (b >= nb) return;
    const int e = e_list[b0 + b];
    const int rem = e_cnt[e] - s_off;
    const int cnt = rem > 0 ? min(rem, M_use) : 0;
    const int c4 = blockIdx.x * blockDim.x + threadIdx.x;
    if (c4 >= W1_K / 4) return;
    __half* dst = A_f16 + (static_cast<size_t>(b) * M_use + q) * W1_K + c4 * 4;
    if (q >= cnt) {
        *reinterpret_cast<uint2*>(dst) = make_uint2(0u, 0u);
        return;
    }
    const int tok = order[e_off[e] + s_off + q] / K10;
    const uint2 u = *reinterpret_cast<const uint2*>(z + static_cast<size_t>(tok) * W1_K + c4 * 4);
    const __nv_bfloat16* bp = reinterpret_cast<const __nv_bfloat16*>(&u);
    __half hp[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) hp[k] = f2h_cl(__bfloat162float(bp[k]));
    *reinterpret_cast<uint2*>(dst) = *reinterpret_cast<uint2*>(hp);
}

__global__ void k_act_relu2_f16_inplace(
    const int* __restrict__ e_cnt, const int* __restrict__ e_list, int b0, int nb,
    int s_off, int M_use, float clamp_scale, __half* __restrict__ H_f16) {
    const int b = blockIdx.z;
    const int q = blockIdx.y;
    if (b >= nb) return;
    const int e = e_list[b0 + b];
    const int rem = e_cnt[e] - s_off;
    const int cnt = rem > 0 ? min(rem, M_use) : 0;
    if (q >= cnt) return;
    const int c4 = blockIdx.x * blockDim.x + threadIdx.x;
    if (c4 >= W1_N / 4) return;
    __half* p = H_f16 + (static_cast<size_t>(b) * M_use + q) * W1_N + c4 * 4;
    const uint2 u = *reinterpret_cast<const uint2*>(p);
    const __half* h = reinterpret_cast<const __half*>(&u);
    __half o[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float x = __half2float(h[k]);
        const float c = clamp_scale * tanhf(x / clamp_scale);
        const float r = c > 0.0f ? c : 0.0f;
        o[k] = f2h_cl(r * r);
    }
    *reinterpret_cast<uint2*>(p) = *reinterpret_cast<uint2*>(o);
}

__global__ void k_scatter_accum_f16(
    const __half* __restrict__ Y_f16, const float* __restrict__ wts, int K10,
    const int* __restrict__ order, const int* __restrict__ e_off, const int* __restrict__ e_cnt,
    const int* __restrict__ e_list, int b0, int nb, int s_off, int M_use, float* __restrict__ z_acc) {
    const int b = blockIdx.z;
    const int q = blockIdx.y;
    if (b >= nb) return;
    const int e = e_list[b0 + b];
    const int rem = e_cnt[e] - s_off;
    const int cnt = rem > 0 ? min(rem, M_use) : 0;
    if (q >= cnt) return;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= W2_N) return;
    const int p = order[e_off[e] + s_off + q];
    const int tok = p / K10;
    const float w = wts[p];
    const float v = __half2float(Y_f16[(static_cast<size_t>(b) * M_use + q) * W2_N + c]);
    atomicAdd(&z_acc[static_cast<size_t>(tok) * W2_N + c], w * v);
}

template <int CODE>
inline void launch_dec_w1T(const ExpDesc* tab, const int* e_list, int b0, int nb, __half* W, cudaStream_t st) {
    k_dec_wT_f16_batch<CODE, W1_N, W1_K, false><<<dim3(W1_N / 32, W1_K / 256, nb), 256, 0, st>>>(tab, e_list, b0, nb, W);
}
template <int CODE>
inline void launch_dec_w2T(const ExpDesc* tab, const int* e_list, int b0, int nb, __half* W, cudaStream_t st) {
    k_dec_wT_f16_batch<CODE, W2_N, W2_K, true><<<dim3(W2_N / 32, W2_K / 256, nb), 256, 0, st>>>(tab, e_list, b0, nb, W);
}

inline int pick_m_r2(int b_cap, int c, bool split_mode = false) {
    static const bool tight = std::getenv("NCX_MOEF16_TIGHT") && std::atoi(std::getenv("NCX_MOEF16_TIGHT")) != 0;
    if (split_mode) {
        if (b_cap == 1) {
            if (c <= 4096) return (c + 255) & ~255;
            return (c + 255) & ~255;
        }
        if (b_cap == 2) {
            const int m = (c + 127) & ~127;
            return (m == 768) ? 832 : m;
        }
        if (b_cap == 4) {
            const int m = (c + 63) & ~63;
            if (m == 256) return 320;
            if (m == 768) return 832;
            return m;
        }
        // b_cap <= 8: avoid M=256 cliff on W2; fine 32/64-row steps.
        if (c <= 32)  return 32;
        if (c <= 48)  return 48;
        if (c <= 64)  return 64;
        if (c <= 96)  return 96;
        if (c <= 128) return 128;
        if (c <= 160) return 160;
        if (c <= 192) return 192;
        if (c <= 224) return 224;
        if (c <= 320) return 320;
        if (c <= 352) return 352;
        if (c <= 384) return 384;
        if (c <= 448) return 448;
        if (c <= 512) return 512;
        if (c <= 576) return 576;
        return 640;
    }
    // Measured RX 6800 gfx1030 rocBLAS NN sweet spots (avoids W2 M=256/M=768 cliffs; 320 beats 256!).
    if (b_cap == 1) {
        if (tight) {
            for (int m : {4096, 4608, 5120, 5632, 6144, 7168}) if (c <= m) return m;
            return 8192;
        }
        if (c <= 4096) return 4096;
        if (c <= 6144) return 6144;
        return 8192;
    }
    if (b_cap == 2) {
        if (tight) {
            for (int m : {2048, 2304, 2560, 2816, 3072, 3328, 3584}) if (c <= m) return m;
            return 4096;
        }
        if (c <= 2560) return 2560;
        if (c <= 3072) return 3072;
        if (c <= 3584) return 3584;
        return 4096;
    }
    if (b_cap == 4) {
        if (tight) {
            for (int m : {832, 896, 960, 1024, 1152, 1280, 1408, 1536, 1664, 1792, 1920}) if (c <= m) return m;
            return 2048;
        }
        if (c <= 1024) return 1024;
        if (c <= 1280) return 1280;
        if (c <= 1536) return 1536;
        if (c <= 1792) return 1792;
        return 2048;
    }
    if (c <= 32)  return 32;
    if (c <= 64)  return 64;
    if (c <= 128) return 128;
    if (c <= 192) return 192;
    if (c <= 320) return 320;
    if (c <= 384) return 384;
    if (c <= 512) return 512;
    return 640;
}

struct MoeF16State {
    int* order = nullptr;
    int* e_off = nullptr;
    int* e_cnt = nullptr;
    int* e_list = nullptr;
    int* h_cnt_pin = nullptr;
    int* h_act_pin = nullptr;
    cudaEvent_t ev_grp = nullptr;
    int cap_ord = 0;
};
static MoeF16State g_mf16;

inline bool switch_w1T(int code, const ExpDesc* tab, const int* e_list, int b0, int nb, __half* W, cudaStream_t st) {
    switch (code) {
        case DC_GGUF_MXFP4: launch_dec_w1T<DC_GGUF_MXFP4>(tab, e_list, b0, nb, W, st); return true;
        case DC_IQ3_XXS:    launch_dec_w1T<DC_IQ3_XXS>(tab, e_list, b0, nb, W, st); return true;
        case DC_IQ3_S:      launch_dec_w1T<DC_IQ3_S>(tab, e_list, b0, nb, W, st); return true;
        case DC_IQ2_S:      launch_dec_w1T<DC_IQ2_S>(tab, e_list, b0, nb, W, st); return true;
        case DC_IQ2_XS:     launch_dec_w1T<DC_IQ2_XS>(tab, e_list, b0, nb, W, st); return true;
        default: return false;
    }
}
inline bool switch_w2T(int code, const ExpDesc* tab, const int* e_list, int b0, int nb, __half* W, cudaStream_t st) {
    switch (code) {
        case DC_Q2_K:       launch_dec_w2T<DC_Q2_K>(tab, e_list, b0, nb, W, st); return true;
        case DC_IQ3_XXS:    launch_dec_w2T<DC_IQ3_XXS>(tab, e_list, b0, nb, W, st); return true;
        case DC_IQ3_S:      launch_dec_w2T<DC_IQ3_S>(tab, e_list, b0, nb, W, st); return true;
        case DC_IQ1_M:      launch_dec_w2T<DC_IQ1_M>(tab, e_list, b0, nb, W, st); return true;
        case DC_IQ2_XXS:    launch_dec_w2T<DC_IQ2_XXS>(tab, e_list, b0, nb, W, st); return true;
        case DC_IQ2_XS:     launch_dec_w2T<DC_IQ2_XS>(tab, e_list, b0, nb, W, st); return true;
        case DC_IQ2_S:      launch_dec_w2T<DC_IQ2_S>(tab, e_list, b0, nb, W, st); return true;
        default: return false;
    }
}

// .strata codec batch decoder (DC_MX / DC_S3 / DC_E8P), handles mixed codecs per expert with zero warp divergence.
template <int N, int K, bool IS_W2>
__global__ void __launch_bounds__(256) k_dec_wT_f16_batch_strata(
    const ExpDesc* __restrict__ tab, const int* __restrict__ e_list, int b0, int nb,
    const uint8_t* __restrict__ e8p, __half* __restrict__ out) {
#if defined(__HIP_DEVICE_COMPILE__)
    const int b = blockIdx.z;
    if (b >= nb) return;
    const int e = e_list[b0 + b];
    const ExpDesc d = tab[e];
    if (d.base == nullptr) return;
    const int code = IS_W2 ? int(d.c2) : int(d.c1);
    const uint8_t* base = IS_W2 ? (d.base + d.w2off) : d.base;
    const int r0 = blockIdx.x * 32;
    const int sbi = blockIdx.y;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

    __shared__ __align__(16) __half sT[32][256];
    __shared__ uint2 s_e8p[256];
    if (code == DC_E8P) {
        s_e8p[tid] = *reinterpret_cast<const uint2*>(e8p + tid * 8);
        __syncthreads();
    }

    if (code == DC_MX) {
        const uint8_t* sc_base = base + static_cast<size_t>(N) * (K >> 1);
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int r = it * 8 + warp;
            const int row = r0 + r;
            const uint8_t* p0 = base + static_cast<size_t>(row) * (K >> 1) + static_cast<size_t>(sbi) * 128;
            const uint8_t* sc = sc_base + static_cast<size_t>(row) * (K >> 5) + static_cast<size_t>(sbi) * 8;
            uint32_t nb4;
            __builtin_memcpy(&nb4, p0 + lane * 4, 4);
            const float m = ue8m0_f(static_cast<int>(__ldg(sc + (lane >> 2))));
            __half h[8];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t byte = (nb4 >> (8 * j)) & 0xFFu;
                h[2 * j + 0] = f2h_cl(e2m1_val(byte & 15u) * m);
                h[2 * j + 1] = f2h_cl(e2m1_val(byte >> 4) * m);
            }
            *reinterpret_cast<uint4*>(&sT[r][lane * 8]) = *reinterpret_cast<const uint4*>(h);
        }
    } else if (code == DC_S3) {
        constexpr int SB_PER_ROW = K / 256;
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int r = it * 8 + warp;
            const uint8_t* sb = base + (static_cast<size_t>(r0 + r) * SB_PER_ROW + sbi) * 102u;
            const float eff = ld_half_le(sb) * (static_cast<float>(__ldg(sb + 2 + (lane >> 3))) * (1.0f / 255.0f));
            const uint16_t lo = rd16_m(sb + 6 + 2 * lane);
            const uint32_t hi = __ldg(sb + 70 + lane);
            __half h[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const uint32_t q = ((lo >> (2 * k)) & 3u) | (((hi >> k) & 1u) << 2);
                h[k] = f2h_cl((static_cast<float>(q) - 3.5f) * eff);
            }
            *reinterpret_cast<uint4*>(&sT[r][lane * 8]) = *reinterpret_cast<const uint4*>(h);
        }
    } else {  // DC_E8P
        constexpr int SB_PER_ROW = K / 256;
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int r = it * 8 + warp;
            const uint8_t* sb = base + (static_cast<size_t>(r0 + r) * SB_PER_ROW + sbi) * 70u;
            const float eff = ld_half_le(sb) * (static_cast<float>(__ldg(sb + 2 + (lane >> 3))) * (1.0f / 255.0f));
            const uint16_t v = rd16_m(sb + 6 + 2 * lane);
            const uint2 tv = s_e8p[v & 255u];
            const uint32_t sg = v >> 8;
            const uint32_t mw[2] = {tv.x, tv.y};
            __half h[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float mag = static_cast<float>((mw[k >> 2] >> (8 * (k & 3))) & 0xFFu);
                h[k] = f2h_cl((((sg >> k) & 1u) ? -mag : mag) * eff);
            }
            *reinterpret_cast<uint4*>(&sT[r][lane * 8]) = *reinterpret_cast<const uint4*>(h);
        }
    }
    __syncthreads();
    const int rl = (tid & 3) * 8;
    const int kl = tid >> 2;
    __half* dst_b = out + static_cast<size_t>(b) * K * N + r0 + rl;
    #pragma unroll
    for (int kg = 0; kg < 4; ++kg) {
        const int k = kg * 64 + kl;
        __half o[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) o[j] = sT[rl + j][k];
        *reinterpret_cast<uint4*>(dst_b + static_cast<size_t>(sbi * 256 + k) * N) = *reinterpret_cast<const uint4*>(o);
    }
#endif
}

// Warp-level gather + optional FWHT-128 for .strata W1_K=768 (6 chunks of 128 -> warps 0..5).
__global__ void __launch_bounds__(256) k_gather_latent_f16_strata(
    const ExpDesc* __restrict__ tab, const __nv_bfloat16* __restrict__ z, int K10,
    const int* __restrict__ order, const int* __restrict__ e_off, const int* __restrict__ e_cnt,
    const int* __restrict__ e_list, int b0, int nb, int s_off, int M_use, __half* __restrict__ A_f16) {
    const int b = blockIdx.z;
    const int q = blockIdx.y;
    if (b >= nb) return;
    const int e = e_list[b0 + b];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (warp >= 6) return;
    const int rem = e_cnt[e] - s_off;
    const int cnt = rem > 0 ? min(rem, M_use) : 0;
    __half* dst = A_f16 + (static_cast<size_t>(b) * M_use + q) * W1_K + warp * 128 + lane * 4;
    if (q >= cnt) {
        *reinterpret_cast<uint2*>(dst) = make_uint2(0u, 0u);
        return;
    }
    const int tok = order[e_off[e] + s_off + q] / K10;
    const uint2 u = *reinterpret_cast<const uint2*>(z + static_cast<size_t>(tok) * W1_K + warp * 128 + lane * 4);
    const __nv_bfloat16* bp = reinterpret_cast<const __nv_bfloat16*>(&u);
    float v[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) v[k] = __bfloat162float(bp[k]);
    if (tab[e].flags & 1u) warp_fwht128(v, lane);
    __half hp[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) hp[k] = f2h_cl(v[k]);
    *reinterpret_cast<uint2*>(dst) = *reinterpret_cast<uint2*>(hp);
}

// Warp-level clamped ReLU^2 + optional FWHT-128 for .strata W1_N=4096 (32 chunks of 128 -> grid.x=4 x 8 warps).
__global__ void __launch_bounds__(256) k_act_relu2_f16_inplace_strata(
    const ExpDesc* __restrict__ tab, const int* __restrict__ e_cnt, const int* __restrict__ e_list,
    int b0, int nb, int s_off, int M_use, float clamp_scale, __half* __restrict__ H_f16) {
    const int b = blockIdx.z;
    const int q = blockIdx.y;
    if (b >= nb) return;
    const int e = e_list[b0 + b];
    const int rem = e_cnt[e] - s_off;
    const int cnt = rem > 0 ? min(rem, M_use) : 0;
    if (q >= cnt) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int ch = blockIdx.x * 8 + warp;
    __half* p = H_f16 + (static_cast<size_t>(b) * M_use + q) * W1_N + ch * 128 + lane * 4;
    const uint2 u = *reinterpret_cast<const uint2*>(p);
    const __half* h = reinterpret_cast<const __half*>(&u);
    float v[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float x = __half2float(h[k]);
        const float c = clamp_scale * tanhf(x / clamp_scale);
        const float r = c > 0.0f ? c : 0.0f;
        v[k] = r * r;
    }
    if (tab[e].flags & 2u) warp_fwht128(v, lane);
    __half o[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) o[k] = f2h_cl(v[k]);
    *reinterpret_cast<uint2*>(p) = *reinterpret_cast<uint2*>(o);
}

inline bool run_moe_f16_cross_chunk(
    void* cublas_handle, __half* scr, size_t cap_h,
    const ExpDesc* tab, int c1, int c2,
    const int* h_es, int n_es,
    const __nv_bfloat16* z_all, const int* ids_all, const float* wts_all,
    int M_tot, int K10, float clamp_scale, float* z_acc_all, cudaStream_t st,
    bool is_strata = false, const uint8_t* e8p = nullptr) {
    if (n_es <= 0) return true;
    const size_t w_need = (size_t)B_BATCH * W1_N * W1_K;
    const size_t a_need_max = (size_t)B_BATCH * M_CAP * W1_K;
    const size_t h_need_max = (size_t)B_BATCH * M_CAP * W1_N;
    if (!cublas_handle || !scr || w_need + a_need_max + h_need_max > cap_h) return false;
    if (is_strata) {
        if (!e8p) return false;
    } else if ((c1 != DC_GGUF_MXFP4 && c1 != DC_IQ3_XXS && c1 != DC_IQ3_S && c1 != DC_IQ2_S && c1 != DC_IQ2_XS) ||
               (c2 != DC_Q2_K && c2 != DC_IQ3_XXS && c2 != DC_IQ3_S && c2 != DC_IQ1_M && c2 != DC_IQ2_XXS && c2 != DC_IQ2_XS && c2 != DC_IQ2_S)) {
        return false;
    }
    const int np = M_tot * K10;
    auto& gs = g_mf16;
    if (np > gs.cap_ord) {
        if (gs.order) cudaFree(gs.order);
        gs.cap_ord = std::max(np, 163840);
        if (cudaMalloc(&gs.order, (size_t)gs.cap_ord * sizeof(int)) != cudaSuccess) { (void)cudaGetLastError(); gs.cap_ord = 0; return false; }
    }
    if (!gs.e_off) {
        if (cudaMalloc(&gs.e_off, 512 * sizeof(int)) != cudaSuccess ||
            cudaMalloc(&gs.e_cnt, 512 * sizeof(int)) != cudaSuccess ||
            cudaMalloc(&gs.e_list, 512 * sizeof(int)) != cudaSuccess ||
            cudaHostAlloc(&gs.h_cnt_pin, 512 * sizeof(int), cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc(&gs.h_act_pin, 512 * sizeof(int), cudaHostAllocDefault) != cudaSuccess ||
            cudaEventCreateWithFlags(&gs.ev_grp, cudaEventDisableTiming) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
    }

    static const bool prof = std::getenv("NCX_MOEF16_PROF") && std::atoi(std::getenv("NCX_MOEF16_PROF")) != 0;
    static double p_grp = 0, p_w1d = 0, p_gat = 0, p_w1g = 0, p_act = 0, p_w2d = 0, p_w2g = 0, p_sct = 0;
    static long p_calls = 0, p_batches = 0, p_pairs = 0, p_padded = 0, p_slices_ovf = 0;
    static long p_bc_bat[4] = {}, p_bc_pair[4] = {}, p_bc_pad[4] = {};
    static double p_bc_ms[4] = {};
    static cudaEvent_t pe[9] = {};
    if (prof && !pe[0]) for (int i = 0; i < 9; ++i) (void)cudaEventCreate(&pe[i]);
    auto ev_add = [&](int a, int b, double& acc) {
        float ms = 0.f;
        (void)cudaEventSynchronize(pe[b]);
        (void)cudaEventElapsedTime(&ms, pe[a], pe[b]);
        acc += ms;
    };

    if (prof) (void)cudaEventRecord(pe[0], st);
    k_group_moe_f16_r2<<<1, 1024, 0, st>>>(tab, ids_all, np, gs.order, gs.e_off, gs.e_cnt);
    cudaMemcpyAsync(gs.h_cnt_pin, gs.e_cnt, 512 * sizeof(int), cudaMemcpyDeviceToHost, st);
    cudaEventRecord(gs.ev_grp, st);
    cudaEventSynchronize(gs.ev_grp);
    if (prof) { (void)cudaEventRecord(pe[1], st); ev_add(0, 1, p_grp); }

    // Collect non-empty experts and sort descending by pair count (minimizes padding in each B=8 batch).
    int n_act = 0;
    for (int i = 0; i < n_es; ++i) {
        const int e = h_es[i];
        if (e >= 0 && e < 512 && gs.h_cnt_pin[e] > 0) {
            gs.h_act_pin[n_act++] = e;
            if (prof) p_pairs += gs.h_cnt_pin[e];
        }
    }
    if (n_act == 0) return true;
    std::sort(gs.h_act_pin, gs.h_act_pin + n_act, [&](int a, int b) {
        return gs.h_cnt_pin[a] > gs.h_cnt_pin[b];
    });
    cudaMemcpyAsync(gs.e_list, gs.h_act_pin, (size_t)n_act * sizeof(int), cudaMemcpyHostToDevice, st);

    __half* W_f16 = scr;
    cublasHandle_t cb = reinterpret_cast<cublasHandle_t>(cublas_handle);
    cublasSetStream(cb, st);
    const float alpha = 1.0f, beta = 0.0f;

    static const int split_mode = [] {
        const char* v = std::getenv("NCX_MOEF16_SPLIT");
        return v ? std::atoi(v) : 0;
    }();
    static const int split_dec = [] {
        const char* v = std::getenv("NCX_MOEF16_DEC");
        return v ? std::atoi(v) : 45;
    }();
    static const int split_ovh = [] {
        const char* v = std::getenv("NCX_MOEF16_OVH");
        return v ? std::atoi(v) : 30;
    }();
    static const bool use_moe_s8 = [] {
        const char* v = std::getenv("NCX_R2_MOE_SDOT4");
        return v && std::atoi(v) != 0;
    }();
    const bool w1_s8 = use_moe_s8 && !is_strata && r2moes8::is_s8p32_moe_code(c1);
    const bool w2_s8 = use_moe_s8 && !is_strata && r2moes8::is_s8p32_moe_code(c2);
    const size_t cap_b = cap_h * sizeof(__half);
    uint8_t* scr_b = reinterpret_cast<uint8_t*>(scr);
    auto fits_scr = [&](int nb, int M_use) -> bool {
        return (size_t)nb * ((size_t)W1_N * W1_K + (size_t)M_use * (W1_K + W1_N)) <= cap_h;
    };
    auto fits_s8_both = [&](int nb, int M_use) -> bool {
        const size_t w_b = (size_t)nb * ((size_t)W1_N * W1_K + (size_t)W1_N * (W1_K / 32) * 4);
        const size_t a_b = (size_t)nb * M_use * (W1_K + (W1_K / 32) * 4);
        const size_t h_b = (size_t)nb * M_use * (W1_N + (W1_N / 32) * 4);
        return w_b + a_b + h_b + 1024 <= cap_b;
    };

    for (int b0 = 0; b0 < n_act; ) {
        const int max_c = gs.h_cnt_pin[gs.h_act_pin[b0]];
        // Adaptive batch/M keeps total scratch <= 128 MiB (inside Infinity Cache).
        int b_cap = 8, m_cap = 640;
        if (w1_s8 && w2_s8) {
            if (max_c > 4096)      { b_cap = 1; m_cap = fits_s8_both(1, 16384) ? 16384 : 8192; }
            else if (max_c > 2048) { b_cap = 2; m_cap = 4096; }
            else if (max_c > 1024) { b_cap = 4; m_cap = 2048; }
            else                   { b_cap = 8; m_cap = 1024; }
        } else {
            if (max_c > 4096)      { b_cap = 1; m_cap = (split_mode && fits_scr(1, 11264)) ? 11264 : 8192; }
            else if (max_c > 2048) { b_cap = 2; m_cap = 4096; }
            else if (max_c > 640)  { b_cap = 4; m_cap = 2048; }
        }
        int nb_full = std::min(b_cap, n_act - b0);
        // Optional cost-aware batch splitting (FP16 path only; sdot4 path exits early when bm >= cnt!).
        if (!(w1_s8 && w2_s8) && split_mode && nb_full > 1 && max_c <= m_cap) {
            int best_nb = nb_full;
            double best_cpt = 1e30;
            const int lim_nb = (split_mode == 2) ? nb_full : std::min(nb_full, 8);
            int sum_c = 0;
            for (int nb_try = 1; nb_try <= lim_nb; ++nb_try) {
                sum_c += gs.h_cnt_pin[gs.h_act_pin[b0 + nb_try - 1]];
                const int m_try = pick_m_r2(b_cap, max_c, true);
                if (!fits_scr(nb_try, m_try)) break;
                const double cpt = ((double)split_ovh + (double)nb_try * ((double)split_dec + (double)m_try)) / (double)sum_c;
                if (cpt < best_cpt) { best_cpt = cpt; best_nb = nb_try; }
            }
            // Prefer splitting whenever the tail expert would waste >= 22% of the leader's M_use and splitting lowers cost-per-token.
            if (best_nb < nb_full) nb_full = best_nb;
        }
        // When split_mode is active, check if bumping down b_cap allows a smaller M_use with strictly better efficiency.
        if (split_mode && max_c <= m_cap && nb_full == 1) {
            b_cap = 1;
            m_cap = fits_scr(1, 11264) ? 11264 : 8192;
        }
        for (int s_off = 0; s_off < max_c; s_off += m_cap) {
            int nb = 0;
            while (nb < nb_full && gs.h_cnt_pin[gs.h_act_pin[b0 + nb]] > s_off) ++nb;
            if (nb <= 0) break;
            const int M_use = (w1_s8 && w2_s8)
                ? std::min(max_c - s_off, m_cap)
                : pick_m_r2(b_cap, std::min(max_c - s_off, m_cap), split_mode != 0);
            __half* A_f16 = W_f16 + (size_t)nb * W1_N * W1_K;
            __half* H_f16 = A_f16 + (size_t)nb * M_use * W1_K;
            __half* Y_f16 = A_f16;
            const int bci = (b_cap == 1) ? 0 : (b_cap == 2) ? 1 : (b_cap == 4) ? 2 : 3;
            if (prof) {
                ++p_batches;
                p_padded += (long)nb * M_use;
                ++p_bc_bat[bci];
                p_bc_pad[bci] += (long)nb * M_use;
                for (int j = 0; j < nb; ++j) {
                    const int c_rem = std::max(0, std::min(m_cap, gs.h_cnt_pin[gs.h_act_pin[b0 + j]] - s_off));
                    p_bc_pair[bci] += c_rem;
                }
                if (s_off > 0) ++p_slices_ovf;
                (void)cudaEventRecord(pe[1], st);
            }
            if (w1_s8 && w2_s8 && fits_s8_both(nb, M_use)) {
                const size_t w1q_b = (size_t)nb * W1_N * W1_K;
                const size_t w1s_b = (size_t)nb * W1_N * (W1_K / 32) * 4;
                const size_t aq_b  = (size_t)nb * M_use * W1_K;
                const size_t as_b  = (size_t)nb * M_use * (W1_K / 32) * 4;
                const size_t hq_b  = (size_t)nb * M_use * W1_N;
                int8_t* Wq = reinterpret_cast<int8_t*>(scr_b);
                float*  Ws = reinterpret_cast<float*>(scr_b + ((w1q_b + 255u) & ~255u));
                int8_t* Aq = reinterpret_cast<int8_t*>(reinterpret_cast<uint8_t*>(Ws) + ((w1s_b + 255u) & ~255u));
                float*  As = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(Aq) + ((aq_b + 255u) & ~255u));
                int8_t* Hq = reinterpret_cast<int8_t*>(reinterpret_cast<uint8_t*>(As) + ((as_b + 255u) & ~255u));
                float*  Hs = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(Hq) + ((hq_b + 255u) & ~255u));
                if (!r2moes8::switch_w_s8(c1, tab, gs.e_list, b0, nb, false, Wq, Ws, st)) return false;
                if (prof) (void)cudaEventRecord(pe[2], st);
                r2moes8::k_gather_latent_s8p32<<<dim3(M_use, nb), 96, 0, st>>>(
                    z_all, K10, gs.order, gs.e_off, gs.e_cnt, gs.e_list, b0, nb, s_off, M_use, Aq, As);
                if (prof) (void)cudaEventRecord(pe[3], st);
                r2moes8::k_moe_s8p32_w1_gemm<true><<<dim3(W1_N / 64, (M_use + 127) / 128, nb), 256, 0, st>>>(
                    Aq, As, Wq, Ws, gs.e_cnt, gs.e_list, b0, nb, s_off, M_use, clamp_scale, Hq, Hs, nullptr);
                if (prof) { (void)cudaEventRecord(pe[4], st); (void)cudaEventRecord(pe[5], st); }
                if (!r2moes8::switch_w_s8(c2, tab, gs.e_list, b0, nb, true, Wq, Ws, st)) return false;
                if (prof) (void)cudaEventRecord(pe[6], st);
                r2moes8::k_moe_s8p32_w2_gemm<<<dim3(W2_N / 64, (M_use + 127) / 128, nb), 256, 0, st>>>(
                    Hq, Hs, Wq, Ws, wts_all, K10, gs.order, gs.e_off, gs.e_cnt, gs.e_list, b0, nb, s_off, M_use, z_acc_all);
                if (prof) {
                    (void)cudaEventRecord(pe[7], st);
                    (void)cudaEventRecord(pe[8], st);
                    ev_add(1, 2, p_w1d); ev_add(2, 3, p_gat); ev_add(3, 4, p_w1g);
                    ev_add(4, 5, p_act); ev_add(5, 6, p_w2d); ev_add(6, 7, p_w2g); ev_add(7, 8, p_sct);
                    float bt = 0.f; (void)cudaEventElapsedTime(&bt, pe[1], pe[8]);
                    p_bc_ms[bci] += bt;
                }
                continue;
            }
            bool w1_done_s8 = false;
            if (w1_s8) {
                const size_t w1q_b = ((size_t)nb * W1_N * W1_K + 255u) & ~255u;
                const size_t w1s_b = ((size_t)nb * W1_N * (W1_K / 32) * 4 + 255u) & ~255u;
                const size_t aq_b  = ((size_t)nb * M_use * W1_K + 255u) & ~255u;
                const size_t as_b  = (size_t)nb * M_use * (W1_K / 32) * 4;
                const size_t h_off_b = reinterpret_cast<uint8_t*>(H_f16) - scr_b;
                if (w1q_b + w1s_b + aq_b + as_b <= h_off_b) {
                    int8_t* Wq = reinterpret_cast<int8_t*>(scr_b);
                    float*  Ws = reinterpret_cast<float*>(scr_b + w1q_b);
                    int8_t* Aq = reinterpret_cast<int8_t*>(scr_b + w1q_b + w1s_b);
                    float*  As = reinterpret_cast<float*>(scr_b + w1q_b + w1s_b + aq_b);
                    if (!r2moes8::switch_w_s8(c1, tab, gs.e_list, b0, nb, false, Wq, Ws, st)) return false;
                    if (prof) (void)cudaEventRecord(pe[2], st);
                    r2moes8::k_gather_latent_s8p32<<<dim3(M_use, nb), 96, 0, st>>>(
                        z_all, K10, gs.order, gs.e_off, gs.e_cnt, gs.e_list, b0, nb, s_off, M_use, Aq, As);
                    if (prof) (void)cudaEventRecord(pe[3], st);
                    r2moes8::k_moe_s8p32_w1_gemm<false><<<dim3(W1_N / 64, (M_use + 127) / 128, nb), 256, 0, st>>>(
                        Aq, As, Wq, Ws, gs.e_cnt, gs.e_list, b0, nb, s_off, M_use, clamp_scale, nullptr, nullptr, H_f16);
                    if (prof) { (void)cudaEventRecord(pe[4], st); (void)cudaEventRecord(pe[5], st); }
                    w1_done_s8 = true;
                }
            }
            if (!w1_done_s8) {
                if (is_strata) {
                    k_dec_wT_f16_batch_strata<W1_N, W1_K, false><<<dim3(W1_N / 32, W1_K / 256, nb), 256, 0, st>>>(tab, gs.e_list, b0, nb, e8p, W_f16);
                } else {
                    if (!switch_w1T(c1, tab, gs.e_list, b0, nb, W_f16, st)) return false;
                }
                if (prof) (void)cudaEventRecord(pe[2], st);
                if (is_strata) {
                    k_gather_latent_f16_strata<<<dim3(1, M_use, nb), 256, 0, st>>>(
                        tab, z_all, K10, gs.order, gs.e_off, gs.e_cnt, gs.e_list, b0, nb, s_off, M_use, A_f16);
                } else {
                    k_gather_latent_f16<<<dim3((W1_K / 4 + 255) / 256, M_use, nb), 256, 0, st>>>(
                        z_all, K10, gs.order, gs.e_off, gs.e_cnt, gs.e_list, b0, nb, s_off, M_use, A_f16);
                }
                if (prof) (void)cudaEventRecord(pe[3], st);
                cublasGemmStridedBatchedEx(cb, CUBLAS_OP_N, CUBLAS_OP_N, W1_N, M_use, W1_K, &alpha,
                    W_f16, CUDA_R_16F, W1_N, (long long)W1_N * W1_K,
                    A_f16, CUDA_R_16F, W1_K, (long long)M_use * W1_K,
                    &beta, H_f16, CUDA_R_16F, W1_N, (long long)M_use * W1_N,
                    nb, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                if (prof) (void)cudaEventRecord(pe[4], st);
                if (!w2_s8) {
                    if (is_strata) {
                        k_act_relu2_f16_inplace_strata<<<dim3(4, M_use, nb), 256, 0, st>>>(
                            tab, gs.e_cnt, gs.e_list, b0, nb, s_off, M_use, clamp_scale, H_f16);
                    } else {
                        k_act_relu2_f16_inplace<<<dim3((W1_N / 4 + 255) / 256, M_use, nb), 256, 0, st>>>(
                            gs.e_cnt, gs.e_list, b0, nb, s_off, M_use, clamp_scale, H_f16);
                    }
                    if (prof) (void)cudaEventRecord(pe[5], st);
                }
            }
            bool w2_done_s8 = false;
            if (w2_s8 && !w1_done_s8) {
                const size_t hq_b  = ((size_t)nb * M_use * W1_N + 255u) & ~255u;
                const size_t hs_b  = ((size_t)nb * M_use * (W1_N / 32) * 4 + 255u) & ~255u;
                const size_t w2q_b = ((size_t)nb * W2_N * W2_K + 255u) & ~255u;
                const size_t w2s_b = (size_t)nb * W2_N * (W2_K / 32) * 4;
                const size_t h_off_b = reinterpret_cast<uint8_t*>(H_f16) - scr_b;
                if (hq_b + hs_b + w2q_b + w2s_b <= h_off_b) {
                    int8_t* Hq = reinterpret_cast<int8_t*>(scr_b);
                    float*  Hs = reinterpret_cast<float*>(scr_b + hq_b);
                    int8_t* Wq = reinterpret_cast<int8_t*>(scr_b + hq_b + hs_b);
                    float*  Ws = reinterpret_cast<float*>(scr_b + hq_b + hs_b + w2q_b);
                    r2moes8::k_act_relu2_f16_to_s8p32<<<dim3(M_use, nb), 256, 0, st>>>(
                        H_f16, gs.e_cnt, gs.e_list, b0, nb, s_off, M_use, clamp_scale, Hq, Hs);
                    if (prof) (void)cudaEventRecord(pe[5], st);
                    if (!r2moes8::switch_w_s8(c2, tab, gs.e_list, b0, nb, true, Wq, Ws, st)) return false;
                    if (prof) (void)cudaEventRecord(pe[6], st);
                    r2moes8::k_moe_s8p32_w2_gemm<<<dim3(W2_N / 64, (M_use + 127) / 128, nb), 256, 0, st>>>(
                        Hq, Hs, Wq, Ws, wts_all, K10, gs.order, gs.e_off, gs.e_cnt, gs.e_list, b0, nb, s_off, M_use, z_acc_all);
                    if (prof) { (void)cudaEventRecord(pe[7], st); (void)cudaEventRecord(pe[8], st); }
                    w2_done_s8 = true;
                } else {
                    k_act_relu2_f16_inplace<<<dim3((W1_N / 4 + 255) / 256, M_use, nb), 256, 0, st>>>(
                        gs.e_cnt, gs.e_list, b0, nb, s_off, M_use, clamp_scale, H_f16);
                    if (prof) (void)cudaEventRecord(pe[5], st);
                }
            }
            if (!w2_done_s8) {
                if (is_strata) {
                    k_dec_wT_f16_batch_strata<W2_N, W2_K, true><<<dim3(W2_N / 32, W2_K / 256, nb), 256, 0, st>>>(tab, gs.e_list, b0, nb, e8p, W_f16);
                } else {
                    if (!switch_w2T(c2, tab, gs.e_list, b0, nb, W_f16, st)) return false;
                }
                if (prof) (void)cudaEventRecord(pe[6], st);
                cublasGemmStridedBatchedEx(cb, CUBLAS_OP_N, CUBLAS_OP_N, W2_N, M_use, W2_K, &alpha,
                    W_f16, CUDA_R_16F, W2_N, (long long)W2_N * W2_K,
                    H_f16, CUDA_R_16F, W2_K, (long long)M_use * W2_K,
                    &beta, Y_f16, CUDA_R_16F, W2_N, (long long)M_use * W2_N,
                    nb, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                if (prof) (void)cudaEventRecord(pe[7], st);
                k_scatter_accum_f16<<<dim3((W2_N + 255) / 256, M_use, nb), 256, 0, st>>>(
                    Y_f16, wts_all, K10, gs.order, gs.e_off, gs.e_cnt, gs.e_list, b0, nb, s_off, M_use, z_acc_all);
                if (prof) (void)cudaEventRecord(pe[8], st);
            }
            if (prof) {
                ev_add(1, 2, p_w1d); ev_add(2, 3, p_gat); ev_add(3, 4, p_w1g);
                ev_add(4, 5, p_act); ev_add(5, 6, p_w2d); ev_add(6, 7, p_w2g); ev_add(7, 8, p_sct);
                float bt = 0.f; (void)cudaEventElapsedTime(&bt, pe[1], pe[8]);
                p_bc_ms[bci] += bt;
            }
        }
        b0 += nb_full;
    }
    if (prof) {
        ++p_calls;
        if ((p_calls % 28) == 0) {
            std::fprintf(stderr,
                "[moef16-sub] calls=%ld batches=%ld ovf=%ld eff=%.1f%%: grp=%.1f w1d=%.1f gat=%.1f w1g=%.1f act=%.1f w2d=%.1f w2g=%.1f sct=%.1f (sum=%.1f ms)\n",
                p_calls, p_batches, p_slices_ovf, 100.0 * (double)p_pairs / (double)std::max<long>(1, p_padded),
                p_grp, p_w1d, p_gat, p_w1g, p_act, p_w2d, p_w2g, p_sct,
                p_grp + p_w1d + p_gat + p_w1g + p_act + p_w2d + p_w2g + p_sct);
            if (p_calls == 140) {
                const int bcs[4] = {1, 2, 4, 8};
                for (int i = 0; i < 4; ++i) {
                    std::fprintf(stderr, "  [moef16-bc=%d] bat=%ld eff=%.1f%% ms=%.1f\n",
                        bcs[i], p_bc_bat[i], 100.0 * (double)p_bc_pair[i] / (double)std::max<long>(1, p_bc_pad[i]), p_bc_ms[i]);
                }
            }
        }
    }
    return true;
}

}  // namespace r2moef16
#endif
