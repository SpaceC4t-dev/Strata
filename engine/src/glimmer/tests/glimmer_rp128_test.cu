// Standalone HIP regression test. Compare all bytes read by the grouped GEMM.
#include "../hip/glimmer_rdna2_gemm.cu"
#include <random>
#include <cstring>
using namespace strata::glimmer::rdna2_gemm;
#define CHECK(call) do { if ((call) != hipSuccess) return 2; } while (0)
template<int Size, int ScaleOffset>
int check() {
    constexpr int rows = 17, K = 6656, blocks = rows * (K / 256);
    constexpr int bytes = rows * K;
    uint8_t* src;
    int8_t *a, *b;
    __half *da, *db;
    CHECK(hipMallocManaged(&src, (rows+1)*(K/256)*Size));
    CHECK(hipMallocManaged(&a, bytes));
    CHECK(hipMallocManaged(&b, bytes));
    CHECK(hipMallocManaged(&da, bytes/8));
    CHECK(hipMallocManaged(&db, bytes/8));
    std::mt19937 rng(456);
    for (int i=0; i<(rows+1)*(K/256); ++i) {
        auto* p = src + i*Size;
        for (int j=0; j<Size; ++j) p[j] = rng();
        *reinterpret_cast<__half*>(p + ScaleOffset) = __float2half(i%17 ? (int(rng()%2048)-1024)*0.0001f : 0.0f);
    }
#define RUN(fn) do { \
    fn<false><<<(blocks+3)/4,128>>>(src,a,da,1,rows,K); \
    k_repack_i8_p16_to_pg<128><<<(blocks+3)/4,256>>>(a,da,rows,K); \
    fn<true><<<(blocks+3)/4,128>>>(src,b,db,1,rows,K); \
    CHECK(hipDeviceSynchronize()); \
    if (memcmp(a,b,bytes)) return 3; \
    for (int i=0; i<bytes/16; i+=8) if (memcmp(da+i,db+i,2)) return 4; \
    puts(#fn " matched"); \
} while(0)
    if constexpr(Size==136) {
        RUN(k_deq_i8p16_rp_q4_iq3s);
        RUN(k_deq_i8p16_rp_q4_iq3xxs);
    } else if constexpr(Size==108) RUN(k_deq_i8p16_rp_q3);
    else RUN(k_deq_i8p16_rp_q2);
    CHECK(hipFree(src));
    CHECK(hipFree(a));
    CHECK(hipFree(b));
    CHECK(hipFree(da));
    CHECK(hipFree(db));
    return 0;
}
int main() { return check<136,132>() || check<108,104>() || check<80,76>(); }
