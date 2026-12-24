// engine/src/glimmer/hip/glimmer_rdna2_gemm.cu
// Cleanroom native AMD RDNA2 (gfx103x) Wave32 sdot4 INT8 prefill GEMM & vectorized BF16/FP16 GEMV/GEMM.
// Zero hipBLAS / rocBLAS / hipBLASLt.

#include "glimmer_rdna2_gemm.cuh"
#include <algorithm>
#include <cmath>
#include <type_traits>
#include <cstdio>
#include <cstdlib>

namespace strata::glimmer::rdna2_gemm {
namespace {

struct GemmProf {
    bool enabled = false;
    hipEvent_t e0 = nullptr, e1 = nullptr;
    double quant_ms = 0, deq_ms = 0, gemm_p32_ms = 0, gemm_p16_ms = 0;
    double gemm_p32_ops = 0, gemm_p16_ops = 0;
    double deq_qt_ms[64] = {};
    int deq_qt_calls[64] = {};
    int quant_calls = 0, deq_calls = 0, gemm_p32_calls = 0, gemm_p16_calls = 0;
    double shape_ms[4] = {};   // 0=smallN<=1024, 1=medN<=4096, 2=ffn_dn(N=6656,K>=16384), 3=largeN>=16384, else=wo
    double shape_ops[4] = {};
    int shape_calls[4] = {};
    ~GemmProf() {
        if (!enabled) return;
        std::fprintf(stderr,
            "[RDNA2_PROF] quant=%.1fms(%d) deq=%.1fms(%d) gemm_p32=%.1fms(%d,%.2fT) gemm_p16=%.1fms(%d,%.2fT) total=%.1fms\n",
            quant_ms, quant_calls, deq_ms, deq_calls,
            gemm_p32_ms, gemm_p32_calls, gemm_p32_ops / (std::max(gemm_p32_ms, 1e-6) * 1e9),
            gemm_p16_ms, gemm_p16_calls, gemm_p16_ops / (std::max(gemm_p16_ms, 1e-6) * 1e9),
            quant_ms + deq_ms + gemm_p32_ms + gemm_p16_ms);
        const char* snames[4] = {"N<=1024", "N<=4096", "K>=16K", "N>=6656"};
        for (int i = 0; i < 4; ++i) {
            if (shape_calls[i]) {
                std::fprintf(stderr, "[RDNA2_PROF]   shape=%-8s calls=%3d ms=%7.1f TOPS=%.2f\n",
                    snames[i], shape_calls[i], shape_ms[i], shape_ops[i] / (std::max(shape_ms[i], 1e-6) * 1e9));
            }
        }
        for (int q = 0; q < 64; ++q) {
            if (deq_qt_calls[q]) {
                std::fprintf(stderr, "[RDNA2_PROF]   deq qt=%2d calls=%3d ms=%6.1f\n", q, deq_qt_calls[q], deq_qt_ms[q]);
            }
        }
    }
};

GemmProf& gprof() {
    static GemmProf p = []() {
        GemmProf x;
        const char* e = std::getenv("GLIMMER_RDNA2_GEMM_PROF");
        if (e && std::atoi(e) != 0) {
            x.enabled = true;
            (void)hipEventCreate(&x.e0);
            (void)hipEventCreate(&x.e1);
        }
        return x;
    }();
    return p;
}

__device__ __forceinline__ int rdna2_sdot4(int a, int b, int c) {
#if GLIMMER_HIP_IS_GFX103 && __has_builtin(__builtin_amdgcn_sdot4)
    return __builtin_amdgcn_sdot4(a, b, c, false);
#elif (GLIMMER_HIP_IS_GFX11 || GLIMMER_HIP_IS_GFX12) && __has_builtin(__builtin_amdgcn_sudot4)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#else
    return hip_dev::dp4a(a, b, c);
#endif
}

__device__ __forceinline__ uint32_t ld_u32_a2(const uint8_t* p) {
    if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u) {
        return __ldg(reinterpret_cast<const uint32_t*>(p));
    }
    const uint32_t lo = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(p)));
    const uint32_t hi = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(p + 2)));
    return lo | (hi << 16);
}

__device__ __forceinline__ float ld_f16_f32(const uint8_t* p) {
    const uint16_t u = __ldg(reinterpret_cast<const uint16_t*>(p));
    return __half2float(__ushort_as_half(u));
}

__device__ __forceinline__ uint32_t unpack_iq4nl_4(uint32_t raw, bool hi) {
    const uint32_t q = hi ? (raw >> 4) : raw;
    const uint32_t sel = q & 0x07070707u;
    const uint32_t lo   = __builtin_amdgcn_perm(0xF6EADDCFu, 0xBFAD9881u, sel);
    const uint32_t hi_v = __builtin_amdgcn_perm(0x71594535u, 0x26190D01u, sel);
    return __builtin_amdgcn_perm(hi_v, lo, 0x03020100u | ((q & 0x08080808u) >> 1));
}

__device__ __forceinline__ uint32_t unpack_q2_0_4(uint8_t b) {
    const uint32_t sel = (static_cast<uint32_t>(b) & 0x03u) |
                         ((static_cast<uint32_t>(b >> 2) & 0x03u) << 8) |
                         ((static_cast<uint32_t>(b >> 4) & 0x03u) << 16) |
                         ((static_cast<uint32_t>(b >> 6) & 0x03u) << 24);
    return __builtin_amdgcn_perm(0x020100FFu, 0x020100FFu, sel);
}

__device__ __forceinline__ float bf16_to_f32(uint16_t u) {
    return __uint_as_float(static_cast<uint32_t>(u) << 16);
}

// ============================================================================
// 1. Vectorized BF16 / FP16 Weight-Once GEMV (M <= 16) & Fast Tiled GEMM (M > 16)
// ============================================================================

template <bool IsBF16, int MMAX, int R = 2>
__global__ void __launch_bounds__(256)
k_rdna2_dense_gemv_vec(const uint16_t* __restrict__ A,
                       const uint16_t* __restrict__ B,
                       float* __restrict__ C,
                       int M, int N, int K, int ldc, float alpha) {
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row0 = (static_cast<int>(blockIdx.x) * 8 + wave) * R;
    if (row0 >= N) return;

    float acc[R][MMAX];
    #pragma unroll
    for (int r = 0; r < R; ++r)
        #pragma unroll
        for (int m = 0; m < MMAX; ++m) acc[r][m] = 0.0f;

    const int K8 = K >> 3;
    const uint4* B_ptr[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const int rr = (row0 + r < N) ? (row0 + r) : (N - 1);
        B_ptr[r] = reinterpret_cast<const uint4*>(B + static_cast<size_t>(rr) * K);
    }

    for (int k8 = lane; k8 < K8; k8 += 32) {
        float wf[R][8];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint4 v = __ldg(B_ptr[r] + k8);
            const uint16_t* u = reinterpret_cast<const uint16_t*>(&v);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                wf[r][i] = IsBF16 ? bf16_to_f32(u[i]) : __half2float(__ushort_as_half(u[i]));
            }
        }
        #pragma unroll
        for (int m = 0; m < MMAX; ++m) {
            if (m < M) {
                const uint4 xv = __ldg(reinterpret_cast<const uint4*>(A + static_cast<size_t>(m) * K) + k8);
                const uint16_t* xu = reinterpret_cast<const uint16_t*>(&xv);
                float xf[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    xf[i] = IsBF16 ? bf16_to_f32(xu[i]) : __half2float(__ushort_as_half(xu[i]));
                }
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    float s = acc[r][m];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) s = fmaf(wf[r][i], xf[i], s);
                    acc[r][m] = s;
                }
            }
        }
    }

    // Handle tail K % 8 if any
    const int k_tail = K8 * 8 + lane;
    if (k_tail < K) {
        float wf[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const int rr = (row0 + r < N) ? (row0 + r) : (N - 1);
            const uint16_t u = __ldg(B + static_cast<size_t>(rr) * K + k_tail);
            wf[r] = IsBF16 ? bf16_to_f32(u) : __half2float(__ushort_as_half(u));
        }
        #pragma unroll
        for (int m = 0; m < MMAX; ++m) {
            if (m < M) {
                const uint16_t xu = __ldg(A + static_cast<size_t>(m) * K + k_tail);
                const float xf = IsBF16 ? bf16_to_f32(xu) : __half2float(__ushort_as_half(xu));
                #pragma unroll
                for (int r = 0; r < R; ++r) acc[r][m] = fmaf(wf[r], xf, acc[r][m]);
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = row0 + r;
        if (row < N) {
            #pragma unroll
            for (int m = 0; m < MMAX; ++m) {
                if (m < M) {
                    const float s = hip_dev::wsum32(acc[r][m]);
                    if (lane == 0) C[static_cast<size_t>(m) * ldc + row] = alpha * s;
                }
            }
        }
    }
}

// Fast BF16/FP16 tiled GEMM for M > 16 (BM=64, BN=64, BK=16, 4x4 reg tile, float4 LDS).
template <bool IsBF16>
__global__ void __launch_bounds__(256)
k_rdna2_dense_gemm_64x64(const uint16_t* __restrict__ A,
                         const uint16_t* __restrict__ B,
                         float* __restrict__ C,
                         int M, int N, int K, int ldc, float alpha) {
    constexpr int BM = 64, BN = 64, BK = 16;
    __shared__ alignas(16) float sA[BK][BM + 4];
    __shared__ alignas(16) float sB[BK][BN + 4];

    const int tid = static_cast<int>(threadIdx.x);
    const int ty  = tid >> 4;
    const int tx  = tid & 15;
    const int bm  = static_cast<int>(blockIdx.y) * BM;
    const int bn  = static_cast<int>(blockIdx.x) * BN;

    float acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

    // 256 threads load 64x16 = 1024 elems => 4 elems per thread (row = tid>>2, col4 = (tid&3)*4).
    const int lr = tid >> 2;
    const int lc = (tid & 3) * 4;
    const int gm = bm + lr;
    const int gn = bn + lr;
    const bool a_ok = (gm < M);
    const bool b_ok = (gn < N);

    for (int k0 = 0; k0 < K; k0 += BK) {
        const int gk = k0 + lc;
        if (a_ok && gk + 3 < K) {
            const uint2 v = __ldg(reinterpret_cast<const uint2*>(A + static_cast<size_t>(gm) * K + gk));
            const uint16_t* u = reinterpret_cast<const uint16_t*>(&v);
            #pragma unroll
            for (int c = 0; c < 4; ++c)
                sA[lc + c][lr] = IsBF16 ? bf16_to_f32(u[c]) : __half2float(__ushort_as_half(u[c]));
        } else {
            #pragma unroll
            for (int c = 0; c < 4; ++c)
                sA[lc + c][lr] = (a_ok && gk + c < K)
                    ? (IsBF16 ? bf16_to_f32(__ldg(A + static_cast<size_t>(gm) * K + gk + c))
                              : __half2float(__ushort_as_half(__ldg(A + static_cast<size_t>(gm) * K + gk + c))))
                    : 0.0f;
        }
        if (b_ok && gk + 3 < K) {
            const uint2 v = __ldg(reinterpret_cast<const uint2*>(B + static_cast<size_t>(gn) * K + gk));
            const uint16_t* u = reinterpret_cast<const uint16_t*>(&v);
            #pragma unroll
            for (int c = 0; c < 4; ++c)
                sB[lc + c][lr] = IsBF16 ? bf16_to_f32(u[c]) : __half2float(__ushort_as_half(u[c]));
        } else {
            #pragma unroll
            for (int c = 0; c < 4; ++c)
                sB[lc + c][lr] = (b_ok && gk + c < K)
                    ? (IsBF16 ? bf16_to_f32(__ldg(B + static_cast<size_t>(gn) * K + gk + c))
                              : __half2float(__ushort_as_half(__ldg(B + static_cast<size_t>(gn) * K + gk + c))))
                    : 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            const float4 av = *reinterpret_cast<const float4*>(&sA[kk][ty * 4]);
            const float4 bv = *reinterpret_cast<const float4*>(&sB[kk][tx * 4]);
            const float aa[4] = { av.x, av.y, av.z, av.w };
            const float bb[4] = { bv.x, bv.y, bv.z, bv.w };
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[i][j] = fmaf(aa[i], bb[j], acc[i][j]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int om = bm + ty * 4 + i;
        if (om < M) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int on = bn + tx * 4 + j;
                if (on < N) C[static_cast<size_t>(om) * ldc + on] = alpha * acc[i][j];
            }
        }
    }
}

// ============================================================================
// 2. RDNA2 INT8 sdot4 Prefill Pipeline (SOA X[T,K] + SOA W_panel[N_tile,K])
// ============================================================================

__global__ void __launch_bounds__(256)
k_rdna2_quant_x_soa_i8(const float* __restrict__ x,
                       int8_t* __restrict__ xq,
                       float* __restrict__ dx,
                       int T, int K) {
    const int nb32 = K >> 5;
    const int blk_idx = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (blk_idx >= T * nb32) return;
    const int t = blk_idx / nb32;
    const int b = blk_idx - t * nb32;
    const size_t base = static_cast<size_t>(t) * K + static_cast<size_t>(b) * 32u + lane;
    const float v = __ldg(x + base);
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor(amax, off, 32));
    }
    const float d = amax * (1.0f / 127.0f);
    const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * id);
    q = max(-127, min(127, q));
    xq[base] = static_cast<int8_t>(q);
    if (lane == 0) dx[static_cast<size_t>(t) * nb32 + b] = d;
}

// Symmetric p16 quantization of 16 float values held across 16 lanes (sub-warp 16) -> int8 + half scale.
__device__ __forceinline__ void store_f16_p16(int8_t* dst_q, __half* dst_s, float v, int l16, int s_idx) {
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 16));
    const float d = amax * (1.0f / 127.0f);
    const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * id);
    q = max(-127, min(127, q));
    dst_q[l16] = static_cast<int8_t>(q);
    if (l16 == 0) dst_s[s_idx] = __float2half_rn(d);
}

// Each half-wave owns 128 weights. Round the original scale to FP16
// exactly as the separate unpack and repack passes do.
__device__ __forceinline__ int2 repack_rp128(int2 packed, float dl, __half* ws, int64_t sb, int lane) {
    const float scale = __half2float(__float2half_rn(dl));
    float values[8];
    float peak = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        values[i] = static_cast<float>(reinterpret_cast<const int8_t*>(&packed)[i]) * scale;
        peak = fmaxf(peak, fabsf(values[i]));
    }
    #pragma unroll
    for (int off = 8; off; off >>= 1)
        peak = fmaxf(peak, __shfl_xor(peak, off, 16));
    const float inv = peak > 0.0f ? 127.0f / peak : 0.0f;
    int2 result;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int q = __float2int_rn(values[i] * inv);
        reinterpret_cast<int8_t*>(&result)[i] = static_cast<int8_t>(max(-127, min(127, q)));
    }
    if ((lane & 15) == 0) ws[sb * 16 + (lane >> 4) * 8] = __float2half_rn(peak * (1.0f / 127.0f));
    return result;
}

// Direct exact p16 unpackers: ZERO rounding loss for RP_Q4_*, RP_Q3, RP_Q2, Q3_K, IQ4_XS, Q8_0, Q2_0!
template <bool Fuse>
__global__ void __launch_bounds__(128)
k_deq_i8p16_rp_q4_iq3s(const uint8_t* __restrict__ src, int8_t* __restrict__ wq, __half* __restrict__ ws,
                       int row0, int n_rows, int K) {
    const int nsb = K >> 8;
    const int64_t sb_global = static_cast<int64_t>(blockIdx.x) * 4 + (static_cast<int64_t>(threadIdx.x) >> 5);
    if (sb_global >= static_cast<int64_t>(n_rows) * nsb) return;
    const int r = static_cast<int>(sb_global / nsb);
    const int sb = static_cast<int>(sb_global - static_cast<int64_t>(r) * nsb);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int ib = lane >> 2;
    const int l = lane & 3;
    const int hi_nib = l >> 1;
    const int sub8 = l & 1;

    const uint8_t* p = src + (static_cast<size_t>(row0 + r) * nsb + sb) * 136u;
    const float d = ld_f16_f32(p + 132u);
    const uint32_t sc8 = __ldg(reinterpret_cast<const uint32_t*>(p + 128u));
    const float dl = d * static_cast<float>(1 + 2 * static_cast<int>((sc8 >> (4 * ib)) & 0x0Fu));
    const uint8_t* qp = p + ib * 16 + sub8 * 8;
    const uint32_t u0 = __ldg(reinterpret_cast<const uint32_t*>(qp + 0));
    const uint32_t u1 = __ldg(reinterpret_cast<const uint32_t*>(qp + 4));
    const uint32_t rsh = hi_nib ? 4u : 0u;
    const int w0 = hip_dev::vsub4(static_cast<int>(((u0 >> rsh) & 0x0F0F0F0Fu) << 1), 0x0F0F0F0F);
    const int w1 = hip_dev::vsub4(static_cast<int>(((u1 >> rsh) & 0x0F0F0F0Fu) << 1), 0x0F0F0F0F);

    int8_t* out = wq + sb_global * 256 + ib * 32 + hi_nib * 16 + sub8 * 8;
    if constexpr (Fuse) {
        const int2 q128 = repack_rp128(make_int2(w0, w1), dl, ws, sb_global, lane);
        *reinterpret_cast<int*>(out) = q128.x;
        *reinterpret_cast<int*>(out + 4) = q128.y;
    } else {
        *reinterpret_cast<int*>(out + 0) = w0;
        *reinterpret_cast<int*>(out + 4) = w1;
        if (sub8 == 0) ws[sb_global * 16 + ib * 2 + hi_nib] = __float2half_rn(dl);
    }
}

template <bool Fuse>
__global__ void __launch_bounds__(128)
k_deq_i8p16_rp_q4_iq3xxs(const uint8_t* __restrict__ src, int8_t* __restrict__ wq, __half* __restrict__ ws,
                         int row0, int n_rows, int K) {
    const int nsb = K >> 8;
    const int64_t sb_global = static_cast<int64_t>(blockIdx.x) * 4 + (static_cast<int64_t>(threadIdx.x) >> 5);
    if (sb_global >= static_cast<int64_t>(n_rows) * nsb) return;
    const int r = static_cast<int>(sb_global / nsb);
    const int sb = static_cast<int>(sb_global - static_cast<int64_t>(r) * nsb);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int ib = lane >> 2;
    const int l = lane & 3;

    const uint8_t* p = src + (static_cast<size_t>(row0 + r) * nsb + sb) * 136u;
    const float d = ld_f16_f32(p + 132u);
    const uint32_t sc8 = __ldg(reinterpret_cast<const uint32_t*>(p + 128u));
    const float dl = d * (0.5f + static_cast<float>((sc8 >> (4 * ib)) & 0x0Fu));
    const uint32_t q = __ldg(reinterpret_cast<const uint32_t*>(p + ib * 16 + l * 4));
    const int2 v = hip_dev::iq3xxs_lut16(q);
    int8_t* out = wq + sb_global * 256 + ib * 32;
    if constexpr (Fuse) {
        const int2 q128 = repack_rp128(v, dl, ws, sb_global, lane);
        *reinterpret_cast<int*>(out + l * 4) = q128.x;
        *reinterpret_cast<int*>(out + 16 + l * 4) = q128.y;
    } else {
        *reinterpret_cast<int*>(out + l * 4) = v.x;
        *reinterpret_cast<int*>(out + 16 + l * 4) = v.y;
        if (l == 0) {
            const __half dh = __float2half_rn(dl);
            ws[sb_global * 16 + ib * 2 + 0] = dh;
            ws[sb_global * 16 + ib * 2 + 1] = dh;
        }
    }
}

template <bool Fuse>
__global__ void __launch_bounds__(128)
k_deq_i8p16_rp_q3(const uint8_t* __restrict__ src, int8_t* __restrict__ wq, __half* __restrict__ ws,
                  int row0, int n_rows, int K) {
    const int nsb = K >> 8;
    const int64_t sb_global = static_cast<int64_t>(blockIdx.x) * 4 + (static_cast<int64_t>(threadIdx.x) >> 5);
    if (sb_global >= static_cast<int64_t>(n_rows) * nsb) return;
    const int r = static_cast<int>(sb_global / nsb);
    const int sb = static_cast<int>(sb_global - static_cast<int64_t>(r) * nsb);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int ib = lane >> 2;
    const int l = lane & 3;

    const uint8_t* p = src + (static_cast<size_t>(row0 + r) * nsb + sb) * 108u;
    const float d = ld_f16_f32(p + 104u);
    const uint8_t scb = __ldg(p + 96u + ib);
    const float dl = d * (0.125f + 0.25f * static_cast<float>((l >= 2) ? (scb >> 4) : (scb & 0x0Fu)));
    const uint32_t u0 = ld_u32_a2(p + ib * 12 + 0);
    const uint32_t u1 = ld_u32_a2(p + ib * 12 + 4);
    const uint32_t u2 = ld_u32_a2(p + ib * 12 + 8);
    int w0, w1;
    if (l == 0) {
        w0 = hip_dev::rp_q3_unpack4(u0 & 0x07070707u);
        w1 = hip_dev::rp_q3_unpack4((u0 >> 3) & 0x07070707u);
    } else if (l == 1) {
        w0 = hip_dev::rp_q3_unpack4(u1 & 0x07070707u);
        w1 = hip_dev::rp_q3_unpack4((u1 >> 3) & 0x07070707u);
    } else if (l == 2) {
        w0 = hip_dev::rp_q3_unpack4(u2 & 0x07070707u);
        w1 = hip_dev::rp_q3_unpack4((u2 >> 3) & 0x07070707u);
    } else {
        w0 = hip_dev::rp_q3_unpack4(((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u));
        w1 = hip_dev::rp_q3_unpack4(((u2 >> 6) & 0x03030303u) | ((u1 >> 5) & 0x04040404u));
    }
    int8_t* out = wq + sb_global * 256 + ib * 32 + l * 8;
    if constexpr (Fuse) {
        const int2 q128 = repack_rp128(make_int2(w0, w1), dl, ws, sb_global, lane);
        *reinterpret_cast<int*>(out) = q128.x;
        *reinterpret_cast<int*>(out + 4) = q128.y;
    } else {
        *reinterpret_cast<int*>(out + 0) = w0;
        *reinterpret_cast<int*>(out + 4) = w1;
        if (l == 0 || l == 2) ws[sb_global * 16 + ib * 2 + (l >> 1)] = __float2half_rn(dl);
    }
}

template <bool Fuse>
__global__ void __launch_bounds__(128)
k_deq_i8p16_rp_q2(const uint8_t* __restrict__ src, int8_t* __restrict__ wq, __half* __restrict__ ws,
                  int row0, int n_rows, int K) {
    const int nsb = K >> 8;
    const int64_t sb_global = static_cast<int64_t>(blockIdx.x) * 4 + (static_cast<int64_t>(threadIdx.x) >> 5);
    if (sb_global >= static_cast<int64_t>(n_rows) * nsb) return;
    const int r = static_cast<int>(sb_global / nsb);
    const int sb = static_cast<int>(sb_global - static_cast<int64_t>(r) * nsb);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int ib = lane >> 2;
    const int l = lane & 3;

    const uint8_t* p = src + (static_cast<size_t>(row0 + r) * nsb + sb) * 80u;
    const float d = ld_f16_f32(p + 76u) * 0.125f;
    const uint8_t scb = __ldg(p + 68u + ib);
    const float dl = d * static_cast<float>(2 * ((l >= 2) ? (scb >> 4) : (scb & 0x0Fu)) + 1);
    const uint32_t dmask = ld_u32_a2(p + 64u);
    const bool neg = ((dmask >> (ib * 4 + l)) & 1u) != 0u;
    const int w0 = hip_dev::rp_q2_unpack4(__ldg(p + ib * 8 + l * 2 + 0), neg);
    const int w1 = hip_dev::rp_q2_unpack4(__ldg(p + ib * 8 + l * 2 + 1), neg);
    int8_t* out = wq + sb_global * 256 + ib * 32 + l * 8;
    if constexpr (Fuse) {
        const int2 q128 = repack_rp128(make_int2(w0, w1), dl, ws, sb_global, lane);
        *reinterpret_cast<int*>(out) = q128.x;
        *reinterpret_cast<int*>(out + 4) = q128.y;
    } else {
        *reinterpret_cast<int*>(out + 0) = w0;
        *reinterpret_cast<int*>(out + 4) = w1;
        if (l == 0 || l == 2) ws[sb_global * 16 + ib * 2 + (l >> 1)] = __float2half_rn(dl);
    }
}

__global__ void __launch_bounds__(128)
k_deq_i8p16_iq4xs(const uint8_t* __restrict__ src, int8_t* __restrict__ wq, __half* __restrict__ ws,
                  int row0, int n_rows, int K) {
    const int nsb = K >> 8;
    const int64_t sb_global = static_cast<int64_t>(blockIdx.x) * 4 + (static_cast<int64_t>(threadIdx.x) >> 5);
    if (sb_global >= static_cast<int64_t>(n_rows) * nsb) return;
    const int r = static_cast<int>(sb_global / nsb);
    const int sb = static_cast<int>(sb_global - static_cast<int64_t>(r) * nsb);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int ib = lane >> 2;
    const int l = lane & 3;

    const uint8_t* p = src + (static_cast<size_t>(row0 + r) * nsb + sb) * 136u;
    const uint32_t h0 = __ldg(reinterpret_cast<const uint32_t*>(p + 0u));
    const uint32_t sl = __ldg(reinterpret_cast<const uint32_t*>(p + 4u));
    const float d = __half2float(__ushort_as_half(static_cast<uint16_t>(h0 & 0xFFFFu)));
    const uint32_t sh = h0 >> 16;
    const int ls = static_cast<int>(((sl >> (4 * ib)) & 15u) | (((sh >> (2 * ib)) & 3u) << 4));
    const float dl = d * static_cast<float>(ls - 32);
    const uint32_t q = __ldg(reinterpret_cast<const uint32_t*>(p + 8u + ib * 16 + l * 4));
    int8_t* out = wq + sb_global * 256 + ib * 32;
    *reinterpret_cast<uint32_t*>(out + l * 4) = unpack_iq4nl_4(q, false);
    *reinterpret_cast<uint32_t*>(out + 16 + l * 4) = unpack_iq4nl_4(q, true);
    if (l == 0) {
        const __half dh = __float2half_rn(dl);
        ws[sb_global * 16 + ib * 2 + 0] = dh;
        ws[sb_global * 16 + ib * 2 + 1] = dh;
    }
}

__global__ void __launch_bounds__(128)
k_deq_i8p16_q3k(const uint8_t* __restrict__ src, int8_t* __restrict__ wq, __half* __restrict__ ws,
                int row0, int n_rows, int K) {
    const int nsb = K >> 8;
    const int64_t sb_global = static_cast<int64_t>(blockIdx.x) * 4 + (static_cast<int64_t>(threadIdx.x) >> 5);
    if (sb_global >= static_cast<int64_t>(n_rows) * nsb) return;
    const int r = static_cast<int>(sb_global / nsb);
    const int sb = static_cast<int>(sb_global - static_cast<int64_t>(r) * nsb);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int sub = lane >> 4;
    const int l16 = lane & 15;

    const uint8_t* p = src + (static_cast<size_t>(row0 + r) * nsb + sb) * 110u;
    const float d = ld_f16_f32(p + 108u);
    const uint8_t hm = __ldg(p + lane);
    #pragma unroll
    for (int n = 0; n < 2; ++n) {
        const uint8_t qb = __ldg(p + 32 + 32 * n + lane);
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int lo = (qb >> (2 * s)) & 3;
            const int hb = (hm >> (4 * n + s)) & 1;
            const int q = hb ? lo : (lo - 4);
            wq[sb_global * 256 + 128 * n + 32 * s + lane] = static_cast<int8_t>(q);
            if (l16 == 0) {
                const int t = 8 * n + 2 * s + sub;
                const uint8_t sb_lo = __ldg(p + 96 + (t & 7));
                const uint8_t sb_hi = __ldg(p + 104 + (t & 3));
                const int lo4 = (t < 8) ? (sb_lo & 15) : (sb_lo >> 4);
                const int hi2 = (sb_hi >> (2 * (t >> 2))) & 3;
                ws[sb_global * 16 + t] = __float2half_rn(d * static_cast<float>((lo4 | (hi2 << 4)) - 32));
            }
        }
    }
}

__global__ void __launch_bounds__(128)
k_deq_i8p16_q2k(const uint8_t* __restrict__ src, int8_t* __restrict__ wq, __half* __restrict__ ws,
                int row0, int n_rows, int K) {
    const int nsb = K >> 8;
    const int64_t sb_global = static_cast<int64_t>(blockIdx.x) * 4 + (static_cast<int64_t>(threadIdx.x) >> 5);
    if (sb_global >= static_cast<int64_t>(n_rows) * nsb) return;
    const int r = static_cast<int>(sb_global / nsb);
    const int sb = static_cast<int>(sb_global - static_cast<int64_t>(r) * nsb);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int sub = lane >> 4;
    const int l16 = lane & 15;

    const uint8_t* p = src + (static_cast<size_t>(row0 + r) * nsb + sb) * 84u;
    const uint32_t dm_u = __ldg(reinterpret_cast<const uint32_t*>(p + 80u));
    const float d    = __half2float(__ushort_as_half(static_cast<uint16_t>(dm_u & 0xFFFFu)));
    const float dmin = __half2float(__ushort_as_half(static_cast<uint16_t>(dm_u >> 16)));
    #pragma unroll
    for (int n = 0; n < 2; ++n) {
        const uint8_t qb = __ldg(p + 16 + 32 * n + lane);
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int t = 8 * n + 2 * s + sub;
            const uint8_t sc = __ldg(p + t);
            const float dl = d * static_cast<float>(sc & 15u);
            const float ml = dmin * static_cast<float>(sc >> 4);
            const int q = (qb >> (2 * s)) & 3;
            const float vf = fmaf(dl, static_cast<float>(q), -ml);
            store_f16_p16(wq + sb_global * 256 + t * 16, ws, vf, l16, static_cast<int>(sb_global * 16 + t));
        }
    }
}

__global__ void __launch_bounds__(128)
k_deq_i8p16_q4k(const uint8_t* __restrict__ src, int8_t* __restrict__ wq, __half* __restrict__ ws,
                int row0, int n_rows, int K) {
    const int nsb = K >> 8;
    const int64_t sb_global = static_cast<int64_t>(blockIdx.x) * 4 + (static_cast<int64_t>(threadIdx.x) >> 5);
    if (sb_global >= static_cast<int64_t>(n_rows) * nsb) return;
    const int r = static_cast<int>(sb_global / nsb);
    const int sb = static_cast<int>(sb_global - static_cast<int64_t>(r) * nsb);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int sub = lane >> 4;
    const int l16 = lane & 15;

    const uint8_t* p = src + (static_cast<size_t>(row0 + r) * nsb + sb) * 144u;
    const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(p));
    const float d    = __half2float(__ushort_as_half(static_cast<uint16_t>(hdr.x & 0xFFFFu)));
    const float dmin = __half2float(__ushort_as_half(static_cast<uint16_t>(hdr.x >> 16)));
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const uint32_t sh = static_cast<uint32_t>(g & 1) * 16u;
        const bool hi = (g >= 2);
        const uint32_t a0 = hdr.y >> sh, a1 = hdr.z >> sh, a2 = hdr.w >> sh;
        const uint32_t scp = hi ? ((a2 & 0x0F0Fu) | (((a0 >> 6) & 0x0303u) << 4)) : (a0 & 0x3F3Fu);
        const uint32_t mnp = hi ? (((a2 >> 4) & 0x0F0Fu) | (((a1 >> 6) & 0x0303u) << 4)) : (a1 & 0x3F3Fu);
        const float d0 = d * static_cast<float>(scp & 0xFFu), n0 = dmin * static_cast<float>(mnp & 0xFFu);
        const float d1 = d * static_cast<float>((scp >> 8) & 0xFFu), n1 = dmin * static_cast<float>((mnp >> 8) & 0xFFu);
        const uint8_t v = __ldg(p + 16 + 32 * g + lane);
        const int t0 = 4 * g + sub;
        const int t1 = 4 * g + 2 + sub;
        store_f16_p16(wq + sb_global * 256 + t0 * 16, ws, fmaf(d0, static_cast<float>(v & 15u), -n0), l16, static_cast<int>(sb_global * 16 + t0));
        store_f16_p16(wq + sb_global * 256 + t1 * 16, ws, fmaf(d1, static_cast<float>(v >> 4), -n1), l16, static_cast<int>(sb_global * 16 + t1));
    }
}

__global__ void __launch_bounds__(128)
k_deq_i8p16_q8_0(const uint8_t* __restrict__ src, int8_t* __restrict__ wq, __half* __restrict__ ws,
                 int row0, int n_rows, int K) {
    const int nb = K >> 5;
    const int64_t b_global = static_cast<int64_t>(blockIdx.x) * 4 + (static_cast<int64_t>(threadIdx.x) >> 5);
    if (b_global >= static_cast<int64_t>(n_rows) * nb) return;
    const int r = static_cast<int>(b_global / nb);
    const int b = static_cast<int>(b_global - static_cast<int64_t>(r) * nb);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const uint8_t* p = src + (static_cast<size_t>(row0 + r) * nb + b) * 34u;
    wq[b_global * 32 + lane] = static_cast<int8_t>(__ldg(p + 2 + lane));
    if (lane == 0) {
        const __half dh = __ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(p)));
        ws[b_global * 2 + 0] = dh;
        ws[b_global * 2 + 1] = dh;
    }
}

__global__ void __launch_bounds__(128)
k_deq_i8p16_q2_0(const uint8_t* __restrict__ src, int8_t* __restrict__ wq, __half* __restrict__ ws,
                 int row0, int n_rows, int K) {
    const int nb64 = K >> 6;
    const int64_t b_global = static_cast<int64_t>(blockIdx.x) * 4 + (static_cast<int64_t>(threadIdx.x) >> 5);
    if (b_global >= static_cast<int64_t>(n_rows) * nb64) return;
    const int r = static_cast<int>(b_global / nb64);
    const int b = static_cast<int>(b_global - static_cast<int64_t>(r) * nb64);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const uint8_t* p = src + (static_cast<size_t>(row0 + r) * nb64 + b) * 18u;
    if (lane < 16) {
        const uint8_t qb = __ldg(p + 2 + lane);
        *reinterpret_cast<uint32_t*>(wq + b_global * 64 + lane * 4) = unpack_q2_0_4(qb);
    }
    if (lane == 0) {
        const __half dh = __ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(p)));
        ws[b_global * 4 + 0] = dh;
        ws[b_global * 4 + 1] = dh;
        ws[b_global * 4 + 2] = dh;
        ws[b_global * 4 + 3] = dh;
    }
}

// Fast BK=64 / BK=128 sdot4 GEMM for arbitrary group scale G in {16, 32, 64, 128}.
// Wait: for G=16/32 uses existing exact p16 layout; for G=64/128 uses pG layout (1 half scale per G elems).
template <int BM, int BN, int TM, int TN, int NTHREADS, int BK, int K_GROUP, bool Full = false, bool Swizzle = false>
__global__ void __launch_bounds__(NTHREADS)
k_rdna2_gemm_i8_pg_sdot4(const int8_t* __restrict__ Xq,
                         const float* __restrict__ Dx,
                         const int8_t* __restrict__ Wq,
                         const __half* __restrict__ Ws,
                         float* __restrict__ C,
                         int M, int N, int K, int ldc, float alpha) {
    static_assert((BM / TM) * (BN / TN) == NTHREADS, "Thread count mismatch");
    // Eight lanes write one 128-byte row. Spread the eight int4 stores
    // over distinct LDS banks, then undo the permutation on vector reads.
    static_assert(!Swizzle || (BK == 128 && BM % 32 == 0 && BN % 32 == 0));
    constexpr int TX = BN / TN;
    constexpr int BK_I32 = BK / 4;
    constexpr int I4_ROW = BK / 16;
    constexpr int NQ = BK / K_GROUP;
    constexpr int KS = K_GROUP / 4;
    __shared__ alignas(16) int sA[BK_I32][BM + 4];
    __shared__ alignas(16) int sB[BK_I32][BN + 4];
    __shared__ float sDx[NQ][BM];
    __shared__ float sDb[NQ][BN];

    const int tid = static_cast<int>(threadIdx.x);
    const int ty  = tid / TX;
    const int tx  = tid - ty * TX;
    const int bm  = static_cast<int>(blockIdx.y) * BM;
    const int bn  = static_cast<int>(blockIdx.x) * BN;

    const int K_i32 = K >> 2;
    const int nb_g  = K / K_GROUP;
    const int n_kb  = K / BK;
    const int* Xq32 = reinterpret_cast<const int*>(Xq);
    const int* Wq32 = reinterpret_cast<const int*>(Wq);

    float acc_f[TM][TN];
    #pragma unroll
    for (int i = 0; i < TM; ++i)
        #pragma unroll
        for (int j = 0; j < TN; ++j) acc_f[i][j] = 0.0f;

    for (int kb = 0; kb < n_kb; ++kb) {
        const int k0 = kb * BK_I32;
        // A complete tile has one scale per row. Use consecutive lanes
        // instead of one active lane per eight weight loads.
        if constexpr (Full || Swizzle) {
            static_assert(NQ == 1 && NTHREADS >= BM && NTHREADS >= BN);
            if (tid < BM) sDx[0][tid] = __ldg(Dx + static_cast<size_t>(Full ? bm + tid : min(bm + tid, M - 1)) * nb_g + kb);
            if (tid < BN) {
                const size_t offset = static_cast<size_t>(Full ? bn + tid : min(bn + tid, N - 1)) * (K >> 4) + kb * (K_GROUP / 16);
                sDb[0][tid] = __half2float(__ldg(Ws + offset));
            }
        }
        #pragma unroll
        for (int idx = tid; idx < BM * I4_ROW; idx += NTHREADS) {
            const int r = idx / I4_ROW;
            const int kh = idx - r * I4_ROW;
            const int row = Swizzle ? r ^ (kh * 4) : r;
            const int gm = Swizzle && !Full ? min(bm + r, M - 1) : bm + r;
            int4 v = {0, 0, 0, 0};
            if (Swizzle || Full || gm < M) v = __ldg(reinterpret_cast<const int4*>(Xq32 + static_cast<size_t>(gm) * K_i32 + k0 + kh * 4));
            sA[kh * 4 + 0][row] = v.x; sA[kh * 4 + 1][row] = v.y;
            sA[kh * 4 + 2][row] = v.z; sA[kh * 4 + 3][row] = v.w;
            if (!Full && !Swizzle && kh < NQ) sDx[kh][r] = (gm < M) ? __ldg(Dx + static_cast<size_t>(gm) * nb_g + kb * NQ + kh) : 0.0f;
        }
        #pragma unroll
        for (int idx = tid; idx < BN * I4_ROW; idx += NTHREADS) {
            const int r = idx / I4_ROW;
            const int kh = idx - r * I4_ROW;
            const int row = Swizzle ? r ^ (kh * 4) : r;
            const int gn = Swizzle && !Full ? min(bn + r, N - 1) : bn + r;
            int4 v = {0, 0, 0, 0};
            if (Swizzle || Full || gn < N) v = __ldg(reinterpret_cast<const int4*>(Wq32 + static_cast<size_t>(gn) * K_i32 + k0 + kh * 4));
            sB[kh * 4 + 0][row] = v.x; sB[kh * 4 + 1][row] = v.y;
            sB[kh * 4 + 2][row] = v.z; sB[kh * 4 + 3][row] = v.w;
            if (!Full && !Swizzle && kh < NQ) sDb[kh][r] = (gn < N) ? __half2float(__ldg(Ws + static_cast<size_t>(gn) * (K >> 4) + (kb * NQ + kh) * (K_GROUP / 16))) : 0.0f;
        }
        __syncthreads();

        #pragma unroll 1
        for (int q = 0; q < NQ; ++q) {
            int ai[TM][TN];
            #pragma unroll
            for (int i = 0; i < TM; ++i)
                #pragma unroll
                for (int j = 0; j < TN; ++j) ai[i][j] = 0;
            #pragma unroll
            for (int ks = 0; ks < KS; ++ks) {
                const int kk = q * KS + ks;
                const int row_mask = Swizzle ? (kk / 4) * 4 : 0;
                int a[TM], b[TN];
                #pragma unroll
                for (int i = 0; i < TM; i += 4) {
                    const int4 av = *reinterpret_cast<const int4*>(&sA[kk][(ty * TM + i) ^ row_mask]);
                    a[i+0]=av.x; a[i+1]=av.y; a[i+2]=av.z; a[i+3]=av.w;
                }
                #pragma unroll
                for (int j = 0; j < TN; j += 4) {
                    const int4 bv = *reinterpret_cast<const int4*>(&sB[kk][(tx * TN + j) ^ row_mask]);
                    b[j+0]=bv.x; b[j+1]=bv.y; b[j+2]=bv.z; b[j+3]=bv.w;
                }
                #pragma unroll
                for (int i = 0; i < TM; ++i)
                    #pragma unroll
                    for (int j = 0; j < TN; ++j)
                        ai[i][j] = rdna2_sdot4(a[i], b[j], ai[i][j]);
            }
            float da[TM], db[TN];
            #pragma unroll
            for (int i = 0; i < TM; ++i) da[i] = sDx[q][ty * TM + i];
            #pragma unroll
            for (int j = 0; j < TN; ++j) db[j] = sDb[q][tx * TN + j];
            #pragma unroll
            for (int i = 0; i < TM; ++i) {
                const float dai = da[i];
                #pragma unroll
                for (int j = 0; j < TN; ++j)
                    acc_f[i][j] = fmaf(static_cast<float>(ai[i][j]), dai * db[j], acc_f[i][j]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int om = bm + ty * TM + i;
        if (Full || om < M) {
            #pragma unroll
            for (int j = 0; j < TN; ++j) {
                const int on = bn + tx * TN + j;
                if (Full || on < N) C[static_cast<size_t>(om) * ldc + on] = alpha * acc_f[i][j];
            }
        }
    }
}

// Re-scales SOA p16 int8 buffer in-place to pG (G=64 or 128) for fast high-TOPS sdot4 prefill.
// 1 wave per row-chunk of G elems -> super cheap, preserves exact dynamic range per group.
template <int G>
__global__ void __launch_bounds__(256)
k_repack_i8_p16_to_pg(int8_t* __restrict__ wq, __half* __restrict__ ws,
                      int n_rows, int K) {
    static_assert(G == 64 || G == 128, "G must be 64 or 128");
    constexpr int P16_PER_G = G / 16;
    const int ng = K / G;
    const int64_t total_g = static_cast<int64_t>(n_rows) * ng;
    const int warps = static_cast<int>(blockDim.x >> 5);
    const int wid = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int64_t g_idx = static_cast<int64_t>(blockIdx.x) * warps + wid;
    if (g_idx >= total_g) return;

    // K is divisible by G. A lane owns one aligned word and one scale.
    constexpr int EPT = G / 32;
    using Word = std::conditional_t<G == 128, char4, char2>;
    const size_t offset = static_cast<size_t>(g_idx) * G + lane * EPT;
    auto* word = reinterpret_cast<Word*>(wq + offset);
    const Word packed = *word;
    const float scale = __half2float(ws[offset / 16]);
    float vals[EPT];
    float amax = 0.0f;
    #pragma unroll
    for (int e = 0; e < EPT; ++e) {
        vals[e] = static_cast<float>(reinterpret_cast<const int8_t*>(&packed)[e]) * scale;
        amax = fmaxf(amax, fabsf(vals[e]));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
    const float d = amax * (1.0f / 127.0f);
    const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
    Word result;
    #pragma unroll
    for (int e = 0; e < EPT; ++e) {
        const int q = __float2int_rn(vals[e] * id);
        reinterpret_cast<int8_t*>(&result)[e] = static_cast<int8_t>(max(-127, min(127, q)));
    }
    *word = result;
    if (lane == 0) ws[g_idx * P16_PER_G] = __float2half_rn(d);
}

template <int G>
__global__ void __launch_bounds__(256)
k_quant_x_soa_i8_pg(const float* __restrict__ x, int8_t* __restrict__ xq, float* __restrict__ dx,
                    int T, int K) {
    static_assert(G == 64 || G == 128, "G must be 64 or 128");
    constexpr int EPT = G / 32;
    const int ng = K / G;
    const int blk_idx = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (blk_idx >= T * ng) return;
    const int t = blk_idx / ng;
    const int g = blk_idx - t * ng;
    const size_t base = static_cast<size_t>(t) * K + static_cast<size_t>(g) * G;
    float vals[EPT];
    float amax = 0.0f;
    #pragma unroll
    for (int e = 0; e < EPT; ++e) {
        const float v = __ldg(x + base + lane + e * 32);
        vals[e] = v;
        amax = fmaxf(amax, fabsf(v));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
    const float d = amax * (1.0f / 127.0f);
    const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
    #pragma unroll
    for (int e = 0; e < EPT; ++e) {
        int q = __float2int_rn(vals[e] * id);
        q = max(-127, min(127, q));
        xq[base + lane + e * 32] = static_cast<int8_t>(q);
    }
    if (lane == 0) dx[static_cast<size_t>(t) * ng + g] = d;
}

inline int prefill_group_mode() noexcept {
    static const int g = []() {
        const char* e = std::getenv("GLIMMER_RDNA2_PREFILL_G");
        if (e && *e) {
            const int v = std::atoi(e);
            if (v == 64 || v == 128) return v;
        }
        return 0; // 0 = exact p16/p32 default
    }();
    return g;
}

// ============================================================================
// High-Throughput RDNA2 sdot4 Tiled GEMM: BM x BN x BK=64 (measured 25.9-29.5 TOPS on RX 6800!)
//   A: int8_t xq[M, K], float dx[M, K/32]
//   B: int8_t wq[N, K], half  ws[N, K/16]
//   C: float  y[M, ldc]
//   K_GROUP = 32 (exact for RP_Q4_*, IQ4_XS, Q8_0, Q2_0) or 16 (exact for RP_Q3, RP_Q2, Q3_K, Q2_K, Q4_K)
// ============================================================================
template <int BM, int BN, int TM, int TN, int K_GROUP, bool Full = false>
__global__ void __launch_bounds__(256)
k_rdna2_gemm_i8_bk64_sdot4(const int8_t* __restrict__ Xq,
                           const float* __restrict__ Dx,
                           const int8_t* __restrict__ Wq,
                           const __half* __restrict__ Ws,
                           float* __restrict__ C,
                           int M, int N, int K, int ldc, float alpha) {
    static_assert((BM / TM) * (BN / TN) == 256, "Must have 256 threads per CTA");
    constexpr int TX = BN / TN;
    constexpr int BK_I32 = 16;  // 64 int8 = 16 int32 per K step
    constexpr int A_PAD = BM + 4;
    constexpr int B_PAD = BN + 4;

    __shared__ alignas(16) int sA[BK_I32][A_PAD];
    __shared__ alignas(16) int sB[BK_I32][B_PAD];
    __shared__ float sDx[2][BM];
    __shared__ float sDb[4][BN];

    const int tid = static_cast<int>(threadIdx.x);
    const int ty  = tid / TX;
    const int tx  = tid - ty * TX;
    const int bm  = static_cast<int>(blockIdx.y) * BM;
    const int bn  = static_cast<int>(blockIdx.x) * BN;

    const int K_i32 = K >> 2;
    const int nb32  = K >> 5;
    const int nb16  = K >> 4;
    const int n_k64 = K >> 6;
    const int* Xq32 = reinterpret_cast<const int*>(Xq);
    const int* Wq32 = reinterpret_cast<const int*>(Wq);

    float acc_f[TM][TN];
    #pragma unroll
    for (int i = 0; i < TM; ++i)
        #pragma unroll
        for (int j = 0; j < TN; ++j) acc_f[i][j] = 0.0f;

    // Each row needs 16 int32 = 4 int4 loads (kh = 0..3).
    constexpr int A_I4 = BM * 4;
    constexpr int B_I4 = BN * 4;

    for (int k64 = 0; k64 < n_k64; ++k64) {
        const int k0_i32 = k64 * BK_I32;

        #pragma unroll
        for (int idx = tid; idx < A_I4; idx += 256) {
            const int r = idx >> 2;
            const int kh = idx & 3;
            const int gm = bm + r;
            int4 v = {0, 0, 0, 0};
            if (Full || gm < M) {
                v = __ldg(reinterpret_cast<const int4*>(Xq32 + static_cast<size_t>(gm) * K_i32 + k0_i32 + kh * 4));
            }
            sA[kh * 4 + 0][r] = v.x;
            sA[kh * 4 + 1][r] = v.y;
            sA[kh * 4 + 2][r] = v.z;
            sA[kh * 4 + 3][r] = v.w;
            if ((kh & 1) == 0) {
                sDx[kh >> 1][r] = (Full || gm < M) ? __ldg(Dx + static_cast<size_t>(gm) * nb32 + k64 * 2 + (kh >> 1)) : 0.0f;
            }
        }

        #pragma unroll
        for (int idx = tid; idx < B_I4; idx += 256) {
            const int r = idx >> 2;
            const int kh = idx & 3;
            const int gn = bn + r;
            int4 v = {0, 0, 0, 0};
            if (Full || gn < N) {
                v = __ldg(reinterpret_cast<const int4*>(Wq32 + static_cast<size_t>(gn) * K_i32 + k0_i32 + kh * 4));
            }
            sB[kh * 4 + 0][r] = v.x;
            sB[kh * 4 + 1][r] = v.y;
            sB[kh * 4 + 2][r] = v.z;
            sB[kh * 4 + 3][r] = v.w;
            if (kh == 0) {
                if (Full || gn < N) {
                    const __half2 h0 = __ldg(reinterpret_cast<const __half2*>(Ws + static_cast<size_t>(gn) * nb16 + k64 * 4 + 0));
                    const __half2 h1 = __ldg(reinterpret_cast<const __half2*>(Ws + static_cast<size_t>(gn) * nb16 + k64 * 4 + 2));
                    sDb[0][r] = __low2float(h0);
                    sDb[1][r] = __high2float(h0);
                    sDb[2][r] = __low2float(h1);
                    sDb[3][r] = __high2float(h1);
                } else {
                    sDb[0][r] = sDb[1][r] = sDb[2][r] = sDb[3][r] = 0.0f;
                }
            }
        }
        __syncthreads();

        if constexpr (K_GROUP == 32) {
            #pragma clang loop unroll_count(Full ? 64 / K_GROUP : 1)
            for (int q = 0; q < 2; ++q) {
                int acc_i[TM][TN];
                #pragma unroll
                for (int i = 0; i < TM; ++i)
                    #pragma unroll
                    for (int j = 0; j < TN; ++j) acc_i[i][j] = 0;

                #pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    const int kk = q * 8 + ks;
                    int a[TM], b[TN];
                    #pragma unroll
                    for (int i = 0; i < TM; i += 4) {
                        const int4 av = *reinterpret_cast<const int4*>(&sA[kk][ty * TM + i]);
                        a[i + 0] = av.x; a[i + 1] = av.y; a[i + 2] = av.z; a[i + 3] = av.w;
                    }
                    #pragma unroll
                    for (int j = 0; j < TN; j += 4) {
                        const int4 bv = *reinterpret_cast<const int4*>(&sB[kk][tx * TN + j]);
                        b[j + 0] = bv.x; b[j + 1] = bv.y; b[j + 2] = bv.z; b[j + 3] = bv.w;
                    }
                    #pragma unroll
                    for (int i = 0; i < TM; ++i)
                        #pragma unroll
                        for (int j = 0; j < TN; ++j)
                            acc_i[i][j] = rdna2_sdot4(a[i], b[j], acc_i[i][j]);
                }

                float da[TM], db[TN];
                #pragma unroll
                for (int i = 0; i < TM; ++i) da[i] = sDx[q][ty * TM + i];
                #pragma unroll
                for (int j = 0; j < TN; ++j) db[j] = sDb[q * 2][tx * TN + j];
                #pragma unroll
                for (int i = 0; i < TM; ++i) {
                    const float dai = da[i];
                    #pragma unroll
                    for (int j = 0; j < TN; ++j) {
                        acc_f[i][j] = fmaf(static_cast<float>(acc_i[i][j]), dai * db[j], acc_f[i][j]);
                    }
                }
            }
        } else {
            #pragma clang loop unroll_count(Full ? 64 / K_GROUP : 1)
            for (int q = 0; q < 4; ++q) {
                int acc_i[TM][TN];
                #pragma unroll
                for (int i = 0; i < TM; ++i)
                    #pragma unroll
                    for (int j = 0; j < TN; ++j) acc_i[i][j] = 0;

                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int kk = q * 4 + ks;
                    int a[TM], b[TN];
                    #pragma unroll
                    for (int i = 0; i < TM; i += 4) {
                        const int4 av = *reinterpret_cast<const int4*>(&sA[kk][ty * TM + i]);
                        a[i + 0] = av.x; a[i + 1] = av.y; a[i + 2] = av.z; a[i + 3] = av.w;
                    }
                    #pragma unroll
                    for (int j = 0; j < TN; j += 4) {
                        const int4 bv = *reinterpret_cast<const int4*>(&sB[kk][tx * TN + j]);
                        b[j + 0] = bv.x; b[j + 1] = bv.y; b[j + 2] = bv.z; b[j + 3] = bv.w;
                    }
                    #pragma unroll
                    for (int i = 0; i < TM; ++i)
                        #pragma unroll
                        for (int j = 0; j < TN; ++j)
                            acc_i[i][j] = rdna2_sdot4(a[i], b[j], acc_i[i][j]);
                }

                float da[TM], db[TN];
                #pragma unroll
                for (int i = 0; i < TM; ++i) da[i] = sDx[q >> 1][ty * TM + i];
                #pragma unroll
                for (int j = 0; j < TN; ++j) db[j] = sDb[q][tx * TN + j];
                #pragma unroll
                for (int i = 0; i < TM; ++i) {
                    const float dai = da[i];
                    #pragma unroll
                    for (int j = 0; j < TN; ++j) {
                        acc_f[i][j] = fmaf(static_cast<float>(acc_i[i][j]), dai * db[j], acc_f[i][j]);
                    }
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int om = bm + ty * TM + i;
        if (Full || om < M) {
            #pragma unroll
            for (int j = 0; j < TN; ++j) {
                const int on = bn + tx * TN + j;
                if (Full || on < N) {
                    C[static_cast<size_t>(om) * ldc + on] = alpha * acc_f[i][j];
                }
            }
        }
    }
}

}  // namespace

// ============================================================================
// Public Launchers
// ============================================================================

bool gemm_bf16(const __hip_bfloat16* A, const __hip_bfloat16* B, float* C,
               int M, int N, int K, int ldc, float alpha, hipStream_t stream) {
    if (!A || !B || !C || M <= 0 || N <= 0 || K <= 0) return false;
    const auto* a16 = reinterpret_cast<const uint16_t*>(A);
    const auto* b16 = reinterpret_cast<const uint16_t*>(B);
    if (M <= 4) {
        k_rdna2_dense_gemv_vec<true, 4, 2><<<static_cast<unsigned>((N + 15) / 16), 256, 0, stream>>>(a16, b16, C, M, N, K, ldc, alpha);
    } else if (M <= 8) {
        k_rdna2_dense_gemv_vec<true, 8, 2><<<static_cast<unsigned>((N + 15) / 16), 256, 0, stream>>>(a16, b16, C, M, N, K, ldc, alpha);
    } else if (M <= 16) {
        k_rdna2_dense_gemv_vec<true, 16, 1><<<static_cast<unsigned>((N + 7) / 8), 256, 0, stream>>>(a16, b16, C, M, N, K, ldc, alpha);
    } else {
        const dim3 grid(static_cast<unsigned>((N + 63) / 64), static_cast<unsigned>((M + 63) / 64));
        k_rdna2_dense_gemm_64x64<true><<<grid, 256, 0, stream>>>(a16, b16, C, M, N, K, ldc, alpha);
    }
    return hipGetLastError() == hipSuccess;
}

bool gemm_f16(const __half* A, const __half* B, float* C,
              int M, int N, int K, int ldc, float alpha, hipStream_t stream) {
    if (!A || !B || !C || M <= 0 || N <= 0 || K <= 0) return false;
    const auto* a16 = reinterpret_cast<const uint16_t*>(A);
    const auto* b16 = reinterpret_cast<const uint16_t*>(B);
    if (M <= 4) {
        k_rdna2_dense_gemv_vec<false, 4, 2><<<static_cast<unsigned>((N + 15) / 16), 256, 0, stream>>>(a16, b16, C, M, N, K, ldc, alpha);
    } else if (M <= 8) {
        k_rdna2_dense_gemv_vec<false, 8, 2><<<static_cast<unsigned>((N + 15) / 16), 256, 0, stream>>>(a16, b16, C, M, N, K, ldc, alpha);
    } else if (M <= 16) {
        k_rdna2_dense_gemv_vec<false, 16, 1><<<static_cast<unsigned>((N + 7) / 8), 256, 0, stream>>>(a16, b16, C, M, N, K, ldc, alpha);
    } else {
        const dim3 grid(static_cast<unsigned>((N + 63) / 64), static_cast<unsigned>((M + 63) / 64));
        k_rdna2_dense_gemm_64x64<false><<<grid, 256, 0, stream>>>(a16, b16, C, M, N, K, ldc, alpha);
    }
    return hipGetLastError() == hipSuccess;
}

bool supports_i8p16_qtype(int qtype) noexcept {
    switch (qtype) {
        case 8: case 10: case 11: case 12: case 23:
        case 42: case 50: case 51: case 52: case 53:
            return true;
        default:
            return false;
    }
}

void quantize_x_soa_i8(const float* x_f32, uint8_t* dst_buf, int T, int K, hipStream_t stream) {
    if (!x_f32 || !dst_buf || T <= 0 || K <= 0 || (K & 31) != 0) return;
    auto& pr = gprof();
    if (pr.enabled) (void)hipEventRecord(pr.e0, stream);
    const size_t q_bytes = (static_cast<size_t>(T) * static_cast<size_t>(K) + 255u) & ~size_t(255u);
    auto* xq = reinterpret_cast<int8_t*>(dst_buf);
    auto* dx = reinterpret_cast<float*>(dst_buf + q_bytes);
    const int gmode = prefill_group_mode();
    if (gmode == 64 && (K & 63) == 0) {
        const int ng = T * (K >> 6);
        k_quant_x_soa_i8_pg<64><<<static_cast<unsigned>((ng + 7) / 8), 256, 0, stream>>>(x_f32, xq, dx, T, K);
    } else if (gmode == 128 && (K & 127) == 0) {
        const int ng = T * (K >> 7);
        k_quant_x_soa_i8_pg<128><<<static_cast<unsigned>((ng + 7) / 8), 256, 0, stream>>>(x_f32, xq, dx, T, K);
    } else {
        const int n_blks = T * (K >> 5);
        k_rdna2_quant_x_soa_i8<<<static_cast<unsigned>((n_blks + 7) / 8), 256, 0, stream>>>(x_f32, xq, dx, T, K);
    }
    if (pr.enabled) {
        (void)hipEventRecord(pr.e1, stream);
        (void)hipEventSynchronize(pr.e1);
        float ms = 0; (void)hipEventElapsedTime(&ms, pr.e0, pr.e1);
        pr.quant_ms += ms; pr.quant_calls++;
    }
}

bool dequant_tile_i8p16(int qtype, const void* W, uint8_t* panel_buf,
                        int row0, int n_rows, int K, hipStream_t stream) {
    if (!W || !panel_buf || row0 < 0 || n_rows <= 0 || K <= 0 || (K & 255) != 0) return false;
    auto& pr = gprof();
    if (pr.enabled) (void)hipEventRecord(pr.e0, stream);
    const size_t q_bytes = (static_cast<size_t>(n_rows) * static_cast<size_t>(K) + 255u) & ~size_t(255u);
    auto* src = static_cast<const uint8_t*>(W);
    auto* wq  = reinterpret_cast<int8_t*>(panel_buf);
    auto* ws  = reinterpret_cast<__half*>(panel_buf + q_bytes);
    const int64_t nsb_tot = static_cast<int64_t>(n_rows) * (K >> 8);
    const unsigned g_sb = static_cast<unsigned>((nsb_tot + 3) / 4);
    static const bool fuse_rp = [] {
        const char* value = std::getenv("GLIMMER_RDNA2_FUSE_RP128");
        return value && std::atoi(value) == 1;
    }();
    const int gmode = prefill_group_mode();
    const bool fuse = fuse_rp && gmode == 128 && qtype >= 50 && qtype <= 53;
    switch (qtype) {
        case 52:
            if (fuse) k_deq_i8p16_rp_q4_iq3s<true><<<g_sb, 128, 0, stream>>>(src, wq, ws, row0, n_rows, K);
            else k_deq_i8p16_rp_q4_iq3s<false><<<g_sb, 128, 0, stream>>>(src, wq, ws, row0, n_rows, K);
            break;
        case 53:
            if (fuse) k_deq_i8p16_rp_q4_iq3xxs<true><<<g_sb, 128, 0, stream>>>(src, wq, ws, row0, n_rows, K);
            else k_deq_i8p16_rp_q4_iq3xxs<false><<<g_sb, 128, 0, stream>>>(src, wq, ws, row0, n_rows, K);
            break;
        case 51:
            if (fuse) k_deq_i8p16_rp_q3<true><<<g_sb, 128, 0, stream>>>(src, wq, ws, row0, n_rows, K);
            else k_deq_i8p16_rp_q3<false><<<g_sb, 128, 0, stream>>>(src, wq, ws, row0, n_rows, K);
            break;
        case 50:
            if (fuse) k_deq_i8p16_rp_q2<true><<<g_sb, 128, 0, stream>>>(src, wq, ws, row0, n_rows, K);
            else k_deq_i8p16_rp_q2<false><<<g_sb, 128, 0, stream>>>(src, wq, ws, row0, n_rows, K);
            break;
        case 23: k_deq_i8p16_iq4xs<<<g_sb, 128, 0, stream>>>(src, wq, ws, row0, n_rows, K); break;
        case 11: k_deq_i8p16_q3k<<<g_sb, 128, 0, stream>>>(src, wq, ws, row0, n_rows, K); break;
        case 10: k_deq_i8p16_q2k<<<g_sb, 128, 0, stream>>>(src, wq, ws, row0, n_rows, K); break;
        case 12: k_deq_i8p16_q4k<<<g_sb, 128, 0, stream>>>(src, wq, ws, row0, n_rows, K); break;
        case 8: {
            const int64_t nb_tot = static_cast<int64_t>(n_rows) * (K >> 5);
            k_deq_i8p16_q8_0<<<static_cast<unsigned>((nb_tot + 3) / 4), 128, 0, stream>>>(src, wq, ws, row0, n_rows, K);
            break;
        }
        case 42: {
            const int64_t nb_tot = static_cast<int64_t>(n_rows) * (K >> 6);
            k_deq_i8p16_q2_0<<<static_cast<unsigned>((nb_tot + 3) / 4), 128, 0, stream>>>(src, wq, ws, row0, n_rows, K);
            break;
        }
        default:
            return false;
    }
    if (gmode == 64 && (K & 63) == 0) {
        const int64_t total_g = static_cast<int64_t>(n_rows) * (K >> 6);
        k_repack_i8_p16_to_pg<64><<<static_cast<unsigned>((total_g + 7) / 8), 256, 0, stream>>>(wq, ws, n_rows, K);
    } else if (!fuse && gmode == 128 && (K & 127) == 0) {
        const int64_t total_g = static_cast<int64_t>(n_rows) * (K >> 7);
        k_repack_i8_p16_to_pg<128><<<static_cast<unsigned>((total_g + 7) / 8), 256, 0, stream>>>(wq, ws, n_rows, K);
    }
    if (pr.enabled) {
        (void)hipEventRecord(pr.e1, stream);
        (void)hipEventSynchronize(pr.e1);
        float ms = 0; (void)hipEventElapsedTime(&ms, pr.e0, pr.e1);
        pr.deq_ms += ms; pr.deq_calls++;
        if (qtype >= 0 && qtype < 64) { pr.deq_qt_ms[qtype] += ms; pr.deq_qt_calls[qtype]++; }
    }
    return hipGetLastError() == hipSuccess;
}

bool gemm_i8p16_sdot4(const uint8_t* x_soa_buf, const uint8_t* w_panel_buf,
                      float* C, int M, int N_tile, int K, int ldc,
                      float alpha, hipStream_t stream, bool is_p32) {
    if (!x_soa_buf || !w_panel_buf || !C || M <= 0 || N_tile <= 0 || K <= 0 || (K & 63) != 0) return false;
    auto& pr = gprof();
    if (pr.enabled) (void)hipEventRecord(pr.e0, stream);
    const size_t xq_bytes = (static_cast<size_t>(M) * static_cast<size_t>(K) + 255u) & ~size_t(255u);
    const size_t wq_bytes = (static_cast<size_t>(N_tile) * static_cast<size_t>(K) + 255u) & ~size_t(255u);
    const auto* xq = reinterpret_cast<const int8_t*>(x_soa_buf);
    const auto* dx = reinterpret_cast<const float*>(x_soa_buf + xq_bytes);
    const auto* wq = reinterpret_cast<const int8_t*>(w_panel_buf);
    const auto* ws = reinterpret_cast<const __half*>(w_panel_buf + wq_bytes);

    static const bool full_tiles = [] {
        const char* value = std::getenv("GLIMMER_RDNA2_FULL_TILES");
        return value && std::atoi(value) == 1;
    }();
    const int gmode = prefill_group_mode();
    if (gmode == 64 && (K & 63) == 0) {
        const dim3 grid(static_cast<unsigned>((N_tile + 63) / 64), static_cast<unsigned>((M + 127) / 128));
        k_rdna2_gemm_i8_pg_sdot4<128, 64, 8, 4, 256, 64, 64><<<grid, 256, 0, stream>>>(xq, dx, wq, ws, C, M, N_tile, K, ldc, alpha);
    } else if (gmode == 128 && (K & 127) == 0) {
        const dim3 grid(static_cast<unsigned>((N_tile + 127) / 128), static_cast<unsigned>((M + 127) / 128));
        static const bool swizzle = [] {
            const char* value = std::getenv("GLIMMER_RDNA2_SWIZZLE");
            return value && std::atoi(value) == 1;
        }();
        if (swizzle && full_tiles && M % 128 == 0 && N_tile % 64 == 0) {
            const dim3 tiles(N_tile / 64, M / 128);
            k_rdna2_gemm_i8_pg_sdot4<128, 64, 8, 4, 256, 128, 128, true, true>
                <<<tiles, 256, 0, stream>>>(xq, dx, wq, ws, C, M, N_tile, K, ldc, alpha);
        } else if (swizzle && M >= 128) {
            const dim3 tiles((N_tile + 63) / 64, (M + 127) / 128);
            k_rdna2_gemm_i8_pg_sdot4<128, 64, 8, 4, 256, 128, 128, false, true>
                <<<tiles, 256, 0, stream>>>(xq, dx, wq, ws, C, M, N_tile, K, ldc, alpha);
        } else if (full_tiles && M % 128 == 0 && N_tile % 128 == 0) {
            k_rdna2_gemm_i8_pg_sdot4<128, 128, 8, 4, 512, 128, 128, true><<<grid, 512, 0, stream>>>(xq, dx, wq, ws, C, M, N_tile, K, ldc, alpha);
        } else {
            k_rdna2_gemm_i8_pg_sdot4<128, 128, 8, 4, 512, 128, 128><<<grid, 512, 0, stream>>>(xq, dx, wq, ws, C, M, N_tile, K, ldc, alpha);
        }
    } else if (M >= 256) {
        const dim3 grid(static_cast<unsigned>((N_tile + 63) / 64), static_cast<unsigned>((M + 127) / 128));
        // A complete tile needs no load or store guards. Keep the checked
        // path for the last prompt chunk and non-aligned weight panels.
        if (full_tiles && (M % 128) == 0 && (N_tile % 64) == 0) {
            if (is_p32) k_rdna2_gemm_i8_bk64_sdot4<128, 64, 8, 4, 32, true><<<grid, 256, 0, stream>>>(xq, dx, wq, ws, C, M, N_tile, K, ldc, alpha);
            else        k_rdna2_gemm_i8_bk64_sdot4<128, 64, 8, 4, 16, true><<<grid, 256, 0, stream>>>(xq, dx, wq, ws, C, M, N_tile, K, ldc, alpha);
        } else {
            if (is_p32) k_rdna2_gemm_i8_bk64_sdot4<128, 64, 8, 4, 32><<<grid, 256, 0, stream>>>(xq, dx, wq, ws, C, M, N_tile, K, ldc, alpha);
            else        k_rdna2_gemm_i8_bk64_sdot4<128, 64, 8, 4, 16><<<grid, 256, 0, stream>>>(xq, dx, wq, ws, C, M, N_tile, K, ldc, alpha);
        }
    } else {
        const dim3 grid(static_cast<unsigned>((N_tile + 63) / 64), static_cast<unsigned>((M + 63) / 64));
        if (is_p32) k_rdna2_gemm_i8_bk64_sdot4<64, 64, 4, 4, 32><<<grid, 256, 0, stream>>>(xq, dx, wq, ws, C, M, N_tile, K, ldc, alpha);
        else        k_rdna2_gemm_i8_bk64_sdot4<64, 64, 4, 4, 16><<<grid, 256, 0, stream>>>(xq, dx, wq, ws, C, M, N_tile, K, ldc, alpha);
    }
    if (pr.enabled) {
        (void)hipEventRecord(pr.e1, stream);
        (void)hipEventSynchronize(pr.e1);
        float ms = 0; (void)hipEventElapsedTime(&ms, pr.e0, pr.e1);
        const double ops = 2.0 * static_cast<double>(M) * static_cast<double>(N_tile) * static_cast<double>(K);
        if (is_p32) { pr.gemm_p32_ms += ms; pr.gemm_p32_ops += ops; pr.gemm_p32_calls++; }
        else        { pr.gemm_p16_ms += ms; pr.gemm_p16_ops += ops; pr.gemm_p16_calls++; }
        int si = (ldc <= 1024) ? 0 : (ldc <= 4096) ? 1 : (K >= 16384) ? 2 : 3;
        pr.shape_ms[si] += ms; pr.shape_ops[si] += ops; pr.shape_calls[si]++;
    }
    return hipGetLastError() == hipSuccess;
}

}  // namespace strata::glimmer::rdna2_gemm
