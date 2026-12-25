#pragma once
// Cross-chunk batched lossless per-32 sdot4 MoE prefill for RDNA2 (gfx103x), opt-in NCX_R2_MOE_SDOT4=1.
// Supports exact per-32 zero-point-free codecs (DC_IQ3_S, DC_IQ3_XXS, DC_GGUF_MXFP4) with:
//   - Zero weight transpose (coalesced row-major int8 + float/32 decode = 44% smaller than FP16)
//   - Early block exit when bm >= cnt (eliminates wasted FLOPs on small experts inside a batch!)
//   - Fused clamped relu2 + per-32 int8 quantization in W1 epilogue (via 3 wave32 shuffles, 0 LDS)
//   - Fused weighted atomicAdd scatter_accum in W2 epilogue (zero Y buffer, zero scatter launch!)
#if defined(STRATA_USE_HIP)

namespace r2moes8 {

constexpr int W1_N = 4096;
constexpr int W1_K = 768;
constexpr int W2_N = 768;
constexpr int W2_K = 4096;

inline bool is_s8p32_moe_code(int code) {
    return code == DC_IQ3_S || code == DC_IQ3_XXS || code == DC_GGUF_MXFP4;
}

__device__ __forceinline__ float act_relu2_ms8(float x, float cs) {
    const float c = cs * tanhf(x / cs);
    const float r = c > 0.0f ? c : 0.0f;
    return __fmul_rn(r, r);
}

// Coalesced non-transposed batch decoder: W[N, K] -> int8 wq[b, N, K] + float wsc[b, N, K/32].
template <int CODE, int N, int K, bool IS_W2>
__global__ void __launch_bounds__(256) k_dec_w_s8p32_batch(
    const ExpDesc* __restrict__ tab, const int* __restrict__ e_list, int b0, int nb,
    int8_t* __restrict__ wq, float* __restrict__ wsc) {
#if defined(__HIP_DEVICE_COMPILE__)
    constexpr int N_SB = (N * K) / 256;
    constexpr int SBB = iq_sb_bytes(CODE);
    const int b = blockIdx.y;
    if (b >= nb) return;
    const int sb_idx = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (sb_idx >= N_SB) return;
    const int e = e_list[b0 + b];
    const ExpDesc d = tab[e];
    if (d.base == nullptr) return;
    const uint8_t* base = IS_W2 ? (d.base + d.w2off) : d.base;
    const int lane = threadIdx.x & 31;
    const uint8_t* sb = base + static_cast<size_t>(sb_idx) * static_cast<size_t>(SBB);
    int w0 = 0, w1 = 0;
    float sc = 0.0f, mn = 0.0f;
    hipiq::dec8_i8<CODE>(sb, lane, w0, w1, sc, mn);
    const size_t q_off = (static_cast<size_t>(b) * N_SB + sb_idx) * 256u + lane * 8;
    *reinterpret_cast<int2*>(wq + q_off) = make_int2(w0, w1);
    if ((lane & 3) == 0) {
        wsc[(static_cast<size_t>(b) * N_SB + sb_idx) * 8u + (lane >> 2)] = sc;
    }
#endif
}

inline bool switch_w_s8(int code, const ExpDesc* tab, const int* e_list, int b0, int nb,
                        bool is_w2, int8_t* wq, float* wsc, cudaStream_t st) {
    if (!is_w2) {
        constexpr int nblk = ((W1_N * W1_K / 256) + 7) / 8;
        switch (code) {
            case DC_IQ3_S:      k_dec_w_s8p32_batch<DC_IQ3_S,      W1_N, W1_K, false><<<dim3(nblk, nb), 256, 0, st>>>(tab, e_list, b0, nb, wq, wsc); return true;
            case DC_IQ3_XXS:    k_dec_w_s8p32_batch<DC_IQ3_XXS,    W1_N, W1_K, false><<<dim3(nblk, nb), 256, 0, st>>>(tab, e_list, b0, nb, wq, wsc); return true;
            case DC_GGUF_MXFP4: k_dec_w_s8p32_batch<DC_GGUF_MXFP4, W1_N, W1_K, false><<<dim3(nblk, nb), 256, 0, st>>>(tab, e_list, b0, nb, wq, wsc); return true;
            default: return false;
        }
    } else {
        constexpr int nblk = ((W2_N * W2_K / 256) + 7) / 8;
        switch (code) {
            case DC_IQ3_S:      k_dec_w_s8p32_batch<DC_IQ3_S,      W2_N, W2_K, true><<<dim3(nblk, nb), 256, 0, st>>>(tab, e_list, b0, nb, wq, wsc); return true;
            case DC_IQ3_XXS:    k_dec_w_s8p32_batch<DC_IQ3_XXS,    W2_N, W2_K, true><<<dim3(nblk, nb), 256, 0, st>>>(tab, e_list, b0, nb, wq, wsc); return true;
            case DC_GGUF_MXFP4: k_dec_w_s8p32_batch<DC_GGUF_MXFP4, W2_N, W2_K, true><<<dim3(nblk, nb), 256, 0, st>>>(tab, e_list, b0, nb, wq, wsc); return true;
            default: return false;
        }
    }
}

// Gather latent BF16 rows and quantize per-32 directly to int8 + float/32.
// Grid: (M_use, nb), 96 threads (3 warps = 768 elems = 3 superblocks).
__global__ void __launch_bounds__(96) k_gather_latent_s8p32(
    const __nv_bfloat16* __restrict__ z, int K10,
    const int* __restrict__ order, const int* __restrict__ e_off, const int* __restrict__ e_cnt,
    const int* __restrict__ e_list, int b0, int nb, int s_off, int M_use,
    int8_t* __restrict__ Aq, float* __restrict__ As) {
    const int b = blockIdx.y;
    const int q = blockIdx.x;
    if (b >= nb) return;
    const int e = e_list[b0 + b];
    const int rem = e_cnt[e] - s_off;
    const int cnt = rem > 0 ? min(rem, M_use) : 0;
    if (q >= cnt) return;  // gemm checks row < cnt, zero wasted writes!
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tok = order[e_off[e] + s_off + q] / K10;
    const size_t src_off = static_cast<size_t>(tok) * W1_K + warp * 256 + lane * 8;
    const uint4 raw = *reinterpret_cast<const uint4*>(z + src_off);
    const __nv_bfloat16* bp = reinterpret_cast<const __nv_bfloat16*>(&raw);
    float v[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) v[k] = __bfloat162float(bp[k]);
    float amax = fmaxf(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                       fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    const float sc = (amax > 0.f) ? (amax * (1.0f / 127.0f)) : 0.f;
    const float inv = (amax > 0.f) ? (127.0f / amax) : 0.f;
    uint32_t p0 = 0u, p1 = 0u;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int q0 = max(-127, min(127, __float2int_rn(v[k] * inv)));
        const int q1 = max(-127, min(127, __float2int_rn(v[k + 4] * inv)));
        p0 |= (uint32_t(q0 & 0xFF) << (8 * k));
        p1 |= (uint32_t(q1 & 0xFF) << (8 * k));
    }
    const size_t row_idx = static_cast<size_t>(b) * M_use + q;
    *reinterpret_cast<uint2*>(Aq + row_idx * W1_K + warp * 256 + lane * 8) = make_uint2(p0, p1);
    if ((lane & 3) == 0) As[row_idx * (W1_K / 32) + warp * 8 + (lane >> 2)] = sc;
}

// Convert FP16 H[nb, M_use, 4096] -> fused clamped_relu2 -> per-32 int8 Hq + float Hs (for !w1_s8 && w2_s8).
__global__ void __launch_bounds__(256) k_act_relu2_f16_to_s8p32(
    const __half* __restrict__ H_f16, const int* __restrict__ e_cnt, const int* __restrict__ e_list,
    int b0, int nb, int s_off, int M_use, float clamp_scale,
    int8_t* __restrict__ Hq, float* __restrict__ Hs) {
    const int b = blockIdx.y;
    const int q = blockIdx.x;
    if (b >= nb) return;
    const int e = e_list[b0 + b];
    const int rem = e_cnt[e] - s_off;
    const int cnt = rem > 0 ? min(rem, M_use) : 0;
    if (q >= cnt) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const size_t row_idx = static_cast<size_t>(b) * M_use + q;
    const __half* src_row = H_f16 + row_idx * W1_N;
    int8_t* dst_q = Hq + row_idx * W1_N;
    float* dst_s = Hs + row_idx * (W1_N / 32);
    for (int sbi = warp; sbi < W1_N / 256; sbi += 8) {
        const uint4 raw = *reinterpret_cast<const uint4*>(src_row + sbi * 256 + lane * 8);
        const __half* hp = reinterpret_cast<const __half*>(&raw);
        float v[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = act_relu2_ms8(__half2float(hp[k]), clamp_scale);
        float amax = fmaxf(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                           fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        const float sc = (amax > 0.f) ? (amax * (1.0f / 127.0f)) : 0.f;
        const float inv = (amax > 0.f) ? (127.0f / amax) : 0.f;
        uint32_t p0 = 0u, p1 = 0u;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int q0 = max(-127, min(127, __float2int_rn(v[k] * inv)));
            const int q1 = max(-127, min(127, __float2int_rn(v[k + 4] * inv)));
            p0 |= (uint32_t(q0 & 0xFF) << (8 * k));
            p1 |= (uint32_t(q1 & 0xFF) << (8 * k));
        }
        *reinterpret_cast<uint2*>(dst_q + sbi * 256 + lane * 8) = make_uint2(p0, p1);
        if ((lane & 3) == 0) dst_s[sbi * 8 + (lane >> 2)] = sc;
    }
}

// Batched W1 per-32 sdot4 GEMM (128x64, BK=64, 256t, exact per-32, early exit bm >= cnt).
// OUT_S8=true:  fuses clamped_relu2 + per-32 int8 quant directly via 3 wave32 shuffles (tx & 7 = 32 cols!)
// OUT_S8=false: fuses clamped_relu2 and writes __half H_f16[b, q, col] directly.
template <bool OUT_S8>
__global__ void __launch_bounds__(256, 2) k_moe_s8p32_w1_gemm(
    const int8_t* __restrict__ Aq, const float* __restrict__ As,
    const int8_t* __restrict__ Wq, const float* __restrict__ Ws,
    const int* __restrict__ e_cnt, const int* __restrict__ e_list,
    int b0, int nb, int s_off, int M_use, float clamp_scale,
    int8_t* __restrict__ Hq, float* __restrict__ Hs, __half* __restrict__ H_f16) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__))
    const int b = blockIdx.z;
    if (b >= nb) return;
    const int e = e_list[b0 + b];
    const int rem = e_cnt[e] - s_off;
    const int cnt = rem > 0 ? min(rem, M_use) : 0;
    const int bm = blockIdx.y * 128;
    if (bm >= cnt) return;  // zero wasted FLOPs on padded tiles!
    const int bn = blockIdx.x * 64;

    const int tid = threadIdx.x;
    const int ty = tid >> 4;
    const int tx = tid & 15;
    constexpr int K32 = W1_K / 32;
    constexpr int K64 = W1_K / 64;
    constexpr int K4  = W1_K / 4;
    const int* A4 = reinterpret_cast<const int*>(Aq + static_cast<size_t>(b) * M_use * W1_K);
    const float* Asb = As + static_cast<size_t>(b) * M_use * K32;
    const int* B4 = reinterpret_cast<const int*>(Wq + static_cast<size_t>(b) * W1_N * W1_K);
    const float* Bsb = Ws + static_cast<size_t>(b) * W1_N * K32;

    __shared__ __align__(16) int sA[2][16][128];
    __shared__ __align__(16) int sB[2][16][64];
    __shared__ float sAs[2][2][128];
    __shared__ float sBs[2][2][64];

    auto load_tile = [&](int kb, int buf) {
        const int k4_0 = kb * 16;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = tid + p * 256;
            const int r = idx >> 2;
            const int kk4 = (idx & 3) << 2;
            int4 va = (bm + r < cnt)
                ? __ldg(reinterpret_cast<const int4*>(A4 + static_cast<size_t>(bm + r) * K4 + k4_0 + kk4))
                : make_int4(0, 0, 0, 0);
            sA[buf][kk4 + 0][r] = va.x; sA[buf][kk4 + 1][r] = va.y;
            sA[buf][kk4 + 2][r] = va.z; sA[buf][kk4 + 3][r] = va.w;
        }
        {
            const int r = tid >> 2;
            const int kk4 = (tid & 3) << 2;
            int4 vb = __ldg(reinterpret_cast<const int4*>(B4 + static_cast<size_t>(bn + r) * K4 + k4_0 + kk4));
            sB[buf][kk4 + 0][r] = vb.x; sB[buf][kk4 + 1][r] = vb.y;
            sB[buf][kk4 + 2][r] = vb.z; sB[buf][kk4 + 3][r] = vb.w;
        }
        {
            const int h = tid >> 7;
            const int r = tid & 127;
            sAs[buf][h][r] = (bm + r < cnt) ? __ldg(Asb + static_cast<size_t>(bm + r) * K32 + kb * 2 + h) : 0.f;
        }
        if (tid < 128) {
            const int h = tid >> 6;
            const int c = tid & 63;
            sBs[buf][h][c] = __ldg(Bsb + static_cast<size_t>(bn + c) * K32 + kb * 2 + h);
        }
    };

    float accf[8][4] = {};
    load_tile(0, 0);
    __syncthreads();
    for (int kb = 0; kb < K64; ++kb) {
        const int cur = kb & 1;
        if (kb + 1 < K64) load_tile(kb + 1, cur ^ 1);
        #pragma unroll 1
        for (int h = 0; h < 2; ++h) {
            int acci[8][4] = {};
            const int kk0 = h * 8;
            #pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                const int4 a0 = *reinterpret_cast<const int4*>(&sA[cur][kk0 + kk][ty * 8 + 0]);
                const int4 a1 = *reinterpret_cast<const int4*>(&sA[cur][kk0 + kk][ty * 8 + 4]);
                const int4 b0 = *reinterpret_cast<const int4*>(&sB[cur][kk0 + kk][tx * 4 + 0]);
                const int av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                const int bv[4] = {b0.x, b0.y, b0.z, b0.w};
                #pragma unroll
                for (int i = 0; i < 8; ++i)
                    #pragma unroll
                    for (int j = 0; j < 4; ++j)
                        acci[i][j] = __builtin_amdgcn_sdot4(av[i], bv[j], acci[i][j], false);
            }
            const float4 sa0 = *reinterpret_cast<const float4*>(&sAs[cur][h][ty * 8 + 0]);
            const float4 sa1 = *reinterpret_cast<const float4*>(&sAs[cur][h][ty * 8 + 4]);
            const float4 sb0 = *reinterpret_cast<const float4*>(&sBs[cur][h][tx * 4 + 0]);
            const float sa[8] = {sa0.x, sa0.y, sa0.z, sa0.w, sa1.x, sa1.y, sa1.z, sa1.w};
            const float sb[4] = {sb0.x, sb0.y, sb0.z, sb0.w};
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float r0 = float(acci[i][0]) * sb[0];
                const float r1 = float(acci[i][1]) * sb[1];
                const float r2 = float(acci[i][2]) * sb[2];
                const float r3 = float(acci[i][3]) * sb[3];
                accf[i][0] = fmaf(r0, sa[i], accf[i][0]);
                accf[i][1] = fmaf(r1, sa[i], accf[i][1]);
                accf[i][2] = fmaf(r2, sa[i], accf[i][2]);
                accf[i][3] = fmaf(r3, sa[i], accf[i][3]);
            }
        }
        __syncthreads();
    }

    const int col = bn + tx * 4;
    if constexpr (OUT_S8) {
        // Note: all 8 lanes in each (ty, tx>>3) group execute the shuffles unconditionally!
        const int sc_col = col >> 5;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = bm + ty * 8 + i;
            float v0 = act_relu2_ms8(accf[i][0], clamp_scale);
            float v1 = act_relu2_ms8(accf[i][1], clamp_scale);
            float v2 = act_relu2_ms8(accf[i][2], clamp_scale);
            float v3 = act_relu2_ms8(accf[i][3], clamp_scale);
            float amax = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));  // relu2 >= 0
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
            if (row < cnt) {
                const float sc = (amax > 0.f) ? (amax * (1.0f / 127.0f)) : 0.f;
                const float inv = (amax > 0.f) ? (127.0f / amax) : 0.f;
                const int q0 = max(0, min(127, __float2int_rn(v0 * inv)));
                const int q1 = max(0, min(127, __float2int_rn(v1 * inv)));
                const int q2 = max(0, min(127, __float2int_rn(v2 * inv)));
                const int q3 = max(0, min(127, __float2int_rn(v3 * inv)));
                const uint32_t pk = uint32_t(q0) | (uint32_t(q1) << 8) | (uint32_t(q2) << 16) | (uint32_t(q3) << 24);
                const size_t row_idx = static_cast<size_t>(b) * M_use + row;
                *reinterpret_cast<uint32_t*>(Hq + row_idx * W1_N + col) = pk;
                if ((tx & 7) == 0) Hs[row_idx * (W1_N / 32) + sc_col] = sc;
            }
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = bm + ty * 8 + i;
            if (row < cnt) {
                __half oh[4] = {
                    __float2half_rn(fminf(act_relu2_ms8(accf[i][0], clamp_scale), 65504.0f)),
                    __float2half_rn(fminf(act_relu2_ms8(accf[i][1], clamp_scale), 65504.0f)),
                    __float2half_rn(fminf(act_relu2_ms8(accf[i][2], clamp_scale), 65504.0f)),
                    __float2half_rn(fminf(act_relu2_ms8(accf[i][3], clamp_scale), 65504.0f))
                };
                *reinterpret_cast<uint2*>(H_f16 + (static_cast<size_t>(b) * M_use + row) * W1_N + col) = *reinterpret_cast<const uint2*>(oh);
            }
        }
    }
#endif
}

// Batched W2 per-32 sdot4 GEMM (128x64, BK=64, 256t, exact per-32, early exit bm >= cnt).
// Fuses weighted atomicAdd scatter directly into z_acc_all[tok, W2_N]!
__global__ void __launch_bounds__(256, 2) k_moe_s8p32_w2_gemm(
    const int8_t* __restrict__ Hq, const float* __restrict__ Hs,
    const int8_t* __restrict__ Wq, const float* __restrict__ Ws,
    const float* __restrict__ wts_all, int K10,
    const int* __restrict__ order, const int* __restrict__ e_off, const int* __restrict__ e_cnt,
    const int* __restrict__ e_list, int b0, int nb, int s_off, int M_use,
    float* __restrict__ z_acc_all) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__))
    const int b = blockIdx.z;
    if (b >= nb) return;
    const int e = e_list[b0 + b];
    const int rem = e_cnt[e] - s_off;
    const int cnt = rem > 0 ? min(rem, M_use) : 0;
    const int bm = blockIdx.y * 128;
    if (bm >= cnt) return;
    const int bn = blockIdx.x * 64;

    const int tid = threadIdx.x;
    const int ty = tid >> 4;
    const int tx = tid & 15;
    constexpr int K32 = W2_K / 32;
    constexpr int K64 = W2_K / 64;
    constexpr int K4  = W2_K / 4;
    const int* A4 = reinterpret_cast<const int*>(Hq + static_cast<size_t>(b) * M_use * W2_K);
    const float* Asb = Hs + static_cast<size_t>(b) * M_use * K32;
    const int* B4 = reinterpret_cast<const int*>(Wq + static_cast<size_t>(b) * W2_N * W2_K);
    const float* Bsb = Ws + static_cast<size_t>(b) * W2_N * K32;

    __shared__ __align__(16) int sA[2][16][128];
    __shared__ __align__(16) int sB[2][16][64];
    __shared__ float sAs[2][2][128];
    __shared__ float sBs[2][2][64];

    auto load_tile = [&](int kb, int buf) {
        const int k4_0 = kb * 16;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = tid + p * 256;
            const int r = idx >> 2;
            const int kk4 = (idx & 3) << 2;
            int4 va = (bm + r < cnt)
                ? __ldg(reinterpret_cast<const int4*>(A4 + static_cast<size_t>(bm + r) * K4 + k4_0 + kk4))
                : make_int4(0, 0, 0, 0);
            sA[buf][kk4 + 0][r] = va.x; sA[buf][kk4 + 1][r] = va.y;
            sA[buf][kk4 + 2][r] = va.z; sA[buf][kk4 + 3][r] = va.w;
        }
        {
            const int r = tid >> 2;
            const int kk4 = (tid & 3) << 2;
            int4 vb = __ldg(reinterpret_cast<const int4*>(B4 + static_cast<size_t>(bn + r) * K4 + k4_0 + kk4));
            sB[buf][kk4 + 0][r] = vb.x; sB[buf][kk4 + 1][r] = vb.y;
            sB[buf][kk4 + 2][r] = vb.z; sB[buf][kk4 + 3][r] = vb.w;
        }
        {
            const int h = tid >> 7;
            const int r = tid & 127;
            sAs[buf][h][r] = (bm + r < cnt) ? __ldg(Asb + static_cast<size_t>(bm + r) * K32 + kb * 2 + h) : 0.f;
        }
        if (tid < 128) {
            const int h = tid >> 6;
            const int c = tid & 63;
            sBs[buf][h][c] = __ldg(Bsb + static_cast<size_t>(bn + c) * K32 + kb * 2 + h);
        }
    };

    float accf[8][4] = {};
    load_tile(0, 0);
    __syncthreads();
    for (int kb = 0; kb < K64; ++kb) {
        const int cur = kb & 1;
        if (kb + 1 < K64) load_tile(kb + 1, cur ^ 1);
        #pragma unroll 1
        for (int h = 0; h < 2; ++h) {
            int acci[8][4] = {};
            const int kk0 = h * 8;
            #pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                const int4 a0 = *reinterpret_cast<const int4*>(&sA[cur][kk0 + kk][ty * 8 + 0]);
                const int4 a1 = *reinterpret_cast<const int4*>(&sA[cur][kk0 + kk][ty * 8 + 4]);
                const int4 b0 = *reinterpret_cast<const int4*>(&sB[cur][kk0 + kk][tx * 4 + 0]);
                const int av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                const int bv[4] = {b0.x, b0.y, b0.z, b0.w};
                #pragma unroll
                for (int i = 0; i < 8; ++i)
                    #pragma unroll
                    for (int j = 0; j < 4; ++j)
                        acci[i][j] = __builtin_amdgcn_sdot4(av[i], bv[j], acci[i][j], false);
            }
            const float4 sa0 = *reinterpret_cast<const float4*>(&sAs[cur][h][ty * 8 + 0]);
            const float4 sa1 = *reinterpret_cast<const float4*>(&sAs[cur][h][ty * 8 + 4]);
            const float4 sb0 = *reinterpret_cast<const float4*>(&sBs[cur][h][tx * 4 + 0]);
            const float sa[8] = {sa0.x, sa0.y, sa0.z, sa0.w, sa1.x, sa1.y, sa1.z, sa1.w};
            const float sb[4] = {sb0.x, sb0.y, sb0.z, sb0.w};
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float r0 = float(acci[i][0]) * sb[0];
                const float r1 = float(acci[i][1]) * sb[1];
                const float r2 = float(acci[i][2]) * sb[2];
                const float r3 = float(acci[i][3]) * sb[3];
                accf[i][0] = fmaf(r0, sa[i], accf[i][0]);
                accf[i][1] = fmaf(r1, sa[i], accf[i][1]);
                accf[i][2] = fmaf(r2, sa[i], accf[i][2]);
                accf[i][3] = fmaf(r3, sa[i], accf[i][3]);
            }
        }
        __syncthreads();
    }

    const int ebase = e_off[e] + s_off;
    const int col = bn + tx * 4;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int row = bm + ty * 8 + i;
        if (row < cnt) {
            const int p = order[ebase + row];
            const int tok = p / K10;
            const float w = wts_all[p];
            float* dst = z_acc_all + static_cast<size_t>(tok) * W2_N + col;
            atomicAdd(dst + 0, w * accf[i][0]);
            atomicAdd(dst + 1, w * accf[i][1]);
            atomicAdd(dst + 2, w * accf[i][2]);
            atomicAdd(dst + 3, w * accf[i][3]);
        }
    }
#endif
}

}  // namespace r2moes8
#endif
