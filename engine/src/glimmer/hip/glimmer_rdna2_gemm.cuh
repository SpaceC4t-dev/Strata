#pragma once
// engine/src/glimmer/hip/glimmer_rdna2_gemm.cuh
// Cleanroom native AMD RDNA2 (gfx103x) Wave32 sdot4 INT8 prefill GEMM & vectorized BF16/FP16 GEMV/GEMM.
// Zero hipBLAS / rocBLAS / hipBLASLt.

#include "glimmer_hip_compat.hpp"
#include <cstddef>
#include <cstdint>

namespace strata::glimmer::rdna2_gemm {

// Fast vectorized BF16/FP16 matmul for RDNA2 (M <= 16 weight-once GEMV; M > 16 tiled GEMM).
bool gemm_bf16(const __hip_bfloat16* A, const __hip_bfloat16* B, float* C,
               int M, int N, int K, int ldc, float alpha, hipStream_t stream);

bool gemm_f16(const __half* A, const __half* B, float* C,
              int M, int N, int K, int ldc, float alpha, hipStream_t stream);

// True if quantized prefill GEMM supports qtype natively via exact/p16 INT8 sdot4.
bool supports_i8p16_qtype(int qtype) noexcept;

// Quantizes FP32 activations [T, K] into SOA int8_t[T*K] + float[T*(K/32)] inside dst_buf.
// Requires dst_buf >= T * K + T * (K / 32) * 4 (+ 256 B alignment pad).
void quantize_x_soa_i8(const float* x_f32, uint8_t* dst_buf, int T, int K, hipStream_t stream);

// Dequantizes rows [row0, row0 + n_rows) of quantized weight W into SOA int8_t + half/32-or-16 scales inside panel_buf.
// Layout in panel_buf: int8_t wq[n_rows * K] (256-aligned) followed by half ws[n_rows * (K / 16)].
// Returns false if qtype unsupported or K % 256 != 0.
bool dequant_tile_i8p16(int qtype, const void* W, uint8_t* panel_buf,
                        int row0, int n_rows, int K, hipStream_t stream);

// Computes C[M, N_tile] = alpha * (Xq @ Wq^T) with per-32 X scales and per-16/32 W scales via RDNA2 sdot4.
// Pass is_p32=true for formats with one scale per >=32 elements (RP_Q4_*, IQ4_XS, Q8_0, Q2_0) -> faster!
bool gemm_i8p16_sdot4(const uint8_t* x_soa_buf, const uint8_t* w_panel_buf,
                      float* C, int M, int N_tile, int K, int ldc,
                      float alpha, hipStream_t stream, bool is_p32 = false);

// Exact bytes required in panel_buf for n_rows of width K (aligned to 256 B).
inline size_t i8p16_panel_bytes(int n_rows, int K) noexcept {
    const size_t q_bytes = (static_cast<size_t>(n_rows) * static_cast<size_t>(K) + 255u) & ~size_t(255u);
    const size_t s_bytes = static_cast<size_t>(n_rows) * static_cast<size_t>(K >> 4) * sizeof(uint16_t);
    return q_bytes + s_bytes;
}

inline int i8p16_max_tile_rows(size_t panel_cap_bytes, int K) noexcept {
    if (K <= 0 || (K & 255) != 0) return 0;
    const size_t per_row = static_cast<size_t>(K) + static_cast<size_t>(K >> 4) * sizeof(uint16_t);
    int rows = static_cast<int>((panel_cap_bytes > 256u ? (panel_cap_bytes - 256u) : 0u) / per_row);
    if (rows >= 128) rows &= ~127;
    else if (rows >= 64) rows &= ~63;
    else if (rows >= 16) rows &= ~15;
    return rows;
}

}  // namespace strata::glimmer::rdna2_gemm
