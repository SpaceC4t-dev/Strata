#pragma once
// RDNA2 (gfx1030/1031/1032) native S8_K tiled v_dot4_i32_i8 (sdot4) GEMM.
// Opt-in via NCX_R2_SDOT4_S8=1. Preserves exact per-64 weight scales (w.q, w.sc)
// with zero weight dequantization or re-quantization; dynamically quantizes X
// per 64-element group (with warp FWHT-128 when w.fwht is set, and optional
// fused clamped relu2). Measured ~36.1 TOPS on RX 6800 (1.41x rocBLAS FP16).

#if defined(STRATA_USE_HIP)
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <cstdint>
#include <algorithm>

namespace ncx {
namespace s8r2 {

__device__ __forceinline__ void warp_fwht128_r2(float (&v)[4], int lane) {
    float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];
    v[0] = a + c; v[2] = a - c; v[1] = b + d; v[3] = b - d;
    #pragma unroll
    for (int sh = 1; sh < 32; sh <<= 1) {
        const bool up = (lane & sh) != 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float o = __shfl_xor_sync(0xffffffffu, v[i], sh);
            v[i] = up ? (o - v[i]) : (v[i] + o);
        }
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] *= 0.08838834764831845f;
}

__device__ __forceinline__ float act_relu2_r2(float x, float cs) {
    const float c = cs * tanhf(x / cs);
    const float r = c > 0.f ? c : 0.f;
    return __fmul_rn(r, r);
}

// Quantize BF16 X[M, K] -> INT8 xq[M, K] + float xs[M, K/64].
// One warp handles 128 elements (4 elements/lane); each half-warp (16 lanes) = one 64-element scale block.
template <bool DO_ACT, bool DO_FWHT>
__global__ void __launch_bounds__(256) k_quant_x_s8_per64(
    const __nv_bfloat16* __restrict__ X, int8_t* __restrict__ xq, float* __restrict__ xs,
    int M, int K, float clamp_scale) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int half = lane >> 4;
    const int hl = lane & 15;
    const int nch = K >> 7;
    const int K64 = K >> 6;
    for (int ch = warp; ch < nch; ch += 8) {
        const size_t base = (size_t)row * (size_t)K + (size_t)ch * 128 + (size_t)lane * 4;
        const uint2 raw = *reinterpret_cast<const uint2*>(X + base);
        const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&raw);
        float v[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float x = __bfloat162float(b[i]);
            if constexpr (DO_ACT) x = act_relu2_r2(x, clamp_scale);
            v[i] = x;
        }
        if constexpr (DO_FWHT) warp_fwht128_r2(v, lane);
        float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        #pragma unroll
        for (int sh = 8; sh > 0; sh >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, sh));
        }
        const float sc = (amax > 0.f) ? (amax / 127.0f) : 0.f;
        const float inv = (amax > 0.f) ? (127.0f / amax) : 0.f;
        char4 q;
        q.x = (int8_t)max(-127, min(127, __float2int_rn(v[0] * inv)));
        q.y = (int8_t)max(-127, min(127, __float2int_rn(v[1] * inv)));
        q.z = (int8_t)max(-127, min(127, __float2int_rn(v[2] * inv)));
        q.w = (int8_t)max(-127, min(127, __float2int_rn(v[3] * inv)));
        *reinterpret_cast<char4*>(xq + base) = q;
        if (hl == 0) xs[(size_t)row * (size_t)K64 + ch * 2 + half] = sc;
    }
}

// BM=128, BN=64, BK=64, 256 threads (16x16), transposed double-buffered LDS [2][16][BM/BN].
// Exact per-64 S8_K rescaling. Zero spills (109 VGPRs, 26112 B LDS on gfx1030).
__global__ void __launch_bounds__(256, 2) k_s8_gemm_128x64_r2(
    const int8_t* __restrict__ A, const float* __restrict__ As,
    const int8_t* __restrict__ B, const float* __restrict__ Bs,
    __nv_bfloat16* __restrict__ C, int M, int N, int K) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__))
    const int bm = blockIdx.y * 128;
    const int bn = blockIdx.x * 64;
    const int tid = threadIdx.x;
    const int ty = tid >> 4;   // 0..15 -> 8 rows/thread
    const int tx = tid & 15;   // 0..15 -> 4 cols/thread
    const int K64 = K >> 6;
    const int K4  = K >> 2;
    const int* A4 = reinterpret_cast<const int*>(A);
    const int* B4 = reinterpret_cast<const int*>(B);

    __shared__ __align__(16) int sA[2][16][128];
    __shared__ __align__(16) int sB[2][16][64];
    __shared__ float sAs[2][128];
    __shared__ float sBs[2][64];

    auto load_tile = [&](int kb, int buf) {
        const int k4_0 = kb * 16;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = tid + p * 256;
            const int r = idx >> 2;
            const int kk4 = (idx & 3) << 2;
            int4 va = (bm + r < M)
                ? __ldg(reinterpret_cast<const int4*>(A4 + (size_t)(bm + r) * K4 + k4_0 + kk4))
                : make_int4(0, 0, 0, 0);
            sA[buf][kk4 + 0][r] = va.x; sA[buf][kk4 + 1][r] = va.y;
            sA[buf][kk4 + 2][r] = va.z; sA[buf][kk4 + 3][r] = va.w;
        }
        {
            const int r = tid >> 2;
            const int kk4 = (tid & 3) << 2;
            int4 vb = (bn + r < N)
                ? __ldg(reinterpret_cast<const int4*>(B4 + (size_t)(bn + r) * K4 + k4_0 + kk4))
                : make_int4(0, 0, 0, 0);
            sB[buf][kk4 + 0][r] = vb.x; sB[buf][kk4 + 1][r] = vb.y;
            sB[buf][kk4 + 2][r] = vb.z; sB[buf][kk4 + 3][r] = vb.w;
        }
        if (tid < 128) sAs[buf][tid] = (bm + tid < M) ? __ldg(As + (size_t)(bm + tid) * K64 + kb) : 0.f;
        if (tid < 64)  sBs[buf][tid] = (bn + tid < N) ? __ldg(Bs + (size_t)(bn + tid) * K64 + kb) : 0.f;
    };

    float accf[8][4] = {};
    load_tile(0, 0);
    __syncthreads();
    for (int kb = 0; kb < K64; ++kb) {
        const int cur = kb & 1;
        if (kb + 1 < K64) load_tile(kb + 1, cur ^ 1);
        int acci[8][4] = {};
        #pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            const int4 a0 = *reinterpret_cast<const int4*>(&sA[cur][kk][ty * 8 + 0]);
            const int4 a1 = *reinterpret_cast<const int4*>(&sA[cur][kk][ty * 8 + 4]);
            const int4 b0 = *reinterpret_cast<const int4*>(&sB[cur][kk][tx * 4 + 0]);
            const int av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            const int bv[4] = {b0.x, b0.y, b0.z, b0.w};
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    acci[i][j] = __builtin_amdgcn_sdot4(av[i], bv[j], acci[i][j], false);
        }
        const float4 sa0 = *reinterpret_cast<const float4*>(&sAs[cur][ty * 8 + 0]);
        const float4 sa1 = *reinterpret_cast<const float4*>(&sAs[cur][ty * 8 + 4]);
        const float4 sb0 = *reinterpret_cast<const float4*>(&sBs[cur][tx * 4 + 0]);
        const float sa[8] = {sa0.x, sa0.y, sa0.z, sa0.w, sa1.x, sa1.y, sa1.z, sa1.w};
        const float sb[4] = {sb0.x, sb0.y, sb0.z, sb0.w};
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                accf[i][j] = fmaf((float)acci[i][j], sa[i] * sb[j], accf[i][j]);
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int row = bm + ty * 8 + i;
        if (row < M) {
            const int col = bn + tx * 4;
            if (col + 3 < N) {
                __nv_bfloat16 ob[4] = {
                    __float2bfloat16_rn(accf[i][0]), __float2bfloat16_rn(accf[i][1]),
                    __float2bfloat16_rn(accf[i][2]), __float2bfloat16_rn(accf[i][3])
                };
                *reinterpret_cast<uint2*>(C + (size_t)row * N + col) = *reinterpret_cast<const uint2*>(ob);
            }
        }
    }
#endif
}

inline bool launch_s8_sdot4_gemm_bf16_impl(
    const int8_t* wq, const float* wsc, const __nv_bfloat16* x,
    int M, int N, int K, bool fwht, bool act, float clamp_scale,
    __nv_bfloat16* y, void* scr, size_t scr_bytes, cudaStream_t st) {
    if (!wq || !wsc || !x || !y || !scr || M < 64 || (K & 127) != 0 || (N & 3) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(x) & 7u) != 0u || (reinterpret_cast<uintptr_t>(y) & 7u) != 0u) return false;
    const size_t xq_bytes = ((size_t)M * (size_t)K + 255u) & ~255u;
    const size_t xs_bytes = (size_t)M * (size_t)(K >> 6) * sizeof(float);
    if (xq_bytes + xs_bytes > scr_bytes) return false;

    int8_t* xq = reinterpret_cast<int8_t*>(scr);
    float* xs = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(scr) + xq_bytes);

    if (act) {
        if (fwht) k_quant_x_s8_per64<true,  true> <<<M, 256, 0, st>>>(x, xq, xs, M, K, clamp_scale);
        else      k_quant_x_s8_per64<true,  false><<<M, 256, 0, st>>>(x, xq, xs, M, K, clamp_scale);
    } else {
        if (fwht) k_quant_x_s8_per64<false, true> <<<M, 256, 0, st>>>(x, xq, xs, M, K, clamp_scale);
        else      k_quant_x_s8_per64<false, false><<<M, 256, 0, st>>>(x, xq, xs, M, K, clamp_scale);
    }
    dim3 grid((N + 63) / 64, (M + 127) / 128);
    k_s8_gemm_128x64_r2<<<grid, 256, 0, st>>>(xq, xs, wq, wsc, y, M, N, K);
    static const bool reported = (std::fprintf(stderr, "[ncx] RDNA2 S8_K sdot4 GEMM active (128x64, per-64 exact)\n"), true);
    (void)reported;
    return true;
}

}  // namespace s8r2
}  // namespace ncx
#endif
