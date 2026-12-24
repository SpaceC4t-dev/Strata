// Standalone Wave32 test for full and guarded G128 prefill tiles.
#include "../hip/glimmer_rdna2_gemm.cu"
#include <cstring>
#include <random>
#include <vector>

using namespace strata::glimmer::rdna2_gemm;

#define CHECK(call) do { if ((call) != hipSuccess) return 2; } while (0)

template<bool Full>
int compare(int m, int n, int k) {
    std::mt19937 rng(234);
    const int ld = n + 64;
    const size_t bytes = size_t(m + 1) * ld * sizeof(float);
    int8_t *x, *w;
    float *dx, *out;
    __half* ws;
    CHECK(hipMallocManaged(&x, m*k));
    CHECK(hipMallocManaged(&w, n*k));
    CHECK(hipMallocManaged(&dx, m*k/128*sizeof(float)));
    CHECK(hipMallocManaged(&ws, n*k/16*sizeof(__half)));
    CHECK(hipMallocManaged(&out, bytes));
    for (int i = 0; i < m*k; ++i) x[i] = int(rng()%255) - 127;
    for (int i = 0; i < n*k; ++i) w[i] = int(rng()%255) - 127;
    for (int i = 0; i < m*k/128; ++i) dx[i] = float(rng()%1000)/10000;
    for (int i = 0; i < n*k/16; ++i) ws[i] = __float2half(float(rng()%1000)/10000);

    // Check padding, the extra row, and all valid outputs against the guarded path.
    std::vector<float> ref(bytes/sizeof(float));
    CHECK(hipMemset(out, 0, bytes));
    k_rdna2_gemm_i8_pg_sdot4<128, 128, 8, 4, 512, 128, 128>
        <<<dim3((n+127)/128, (m+127)/128), 512>>>(x, dx, w, ws, out, m, n, k, ld, 0.7f);
    CHECK(hipDeviceSynchronize());
    std::memcpy(ref.data(), out, bytes);
    CHECK(hipMemset(out, 0, bytes));
    k_rdna2_gemm_i8_pg_sdot4<128, 64, 8, 4, 256, 128, 128, Full, true>
        <<<dim3((n+63)/64, (m+127)/128), 256>>>(x, dx, w, ws, out, m, n, k, ld, 0.7f);
    CHECK(hipDeviceSynchronize());
    const bool match = std::memcmp(ref.data(), out, bytes) == 0;
    std::printf("M=%d N=%d K=%d %s\n", m, n, k, match ? "matched" : "mismatch");
    CHECK(hipFree(x));
    CHECK(hipFree(w));
    CHECK(hipFree(dx));
    CHECK(hipFree(ws));
    CHECK(hipFree(out));
    return match ? 0 : 1;
}

int main() {
    return compare<true>(384, 256, 6656) || compare<true>(128, 64, 19968) ||
           compare<false>(373, 223, 6656) || compare<false>(129, 1, 256);
}
