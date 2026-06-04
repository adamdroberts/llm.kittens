/*
bench_prelu.cu — speed comparison for the PReLU forward activation.

Compares three implementations of the same op (out = x>0 ? x : a_c * x, with a
learnable per-channel slope a_c) at the GPT-2 d12 MLP shape:

    baseline   llmc/activations.cuh        act_prelu_forward     (Packed128, 8 bf16/thread)
    tk_scalar  llmc/tk/elementwise_sm120   launch_prelu          (scalar, 1 bf16/thread)
    tk_packed  (defined here)              prelu_packed_forward  (bf16_2 x4, 128-bit/thread)

PReLU forward is a pure streaming elementwise op: it reads N bf16, writes N bf16,
and reads a tiny C-wide slope vector — so it is HBM-bandwidth bound. The benchmark
prints achieved bandwidth so you can see each variant against the card's roofline.

Build:  make bench_prelu DEVICE_ARCH=SM120
Run:    ./bench_prelu              (optionally LLMK_BENCH_REPEATS=N)
*/
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

cudaDeviceProp deviceProp;

#include "llmc/activations.cuh"          // baseline: act_prelu_forward (Packed128)
#include "llmc/tk/elementwise_sm120.cuh" // TK: llmk::elementwise_sm120::launch_prelu (scalar)

// ----------------------------------------------------------------------------
// tk_packed: a vectorised PReLU forward. 8 bf16 per thread via a 128-bit load,
// processed as 4x bf16_2 (kittens' packed bf16 type). This is what an
// efficiency-tuned TK elementwise kernel does; it is the apples-to-apples
// counterpart to the Packed128 baseline.

__global__ void prelu_packed_kernel(__nv_bfloat16* out, const __nv_bfloat16* x,
                                    const __nv_bfloat16* slope, int C, int N) {
    int base = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (base >= N) return;
    // 8 contiguous elements start at a multiple of 8, and C % 8 == 0, so all 8
    // land in channels [c0, c0+8) with no wrap — read the slope window directly.
    int c0 = base % C;
    const float4* xv = reinterpret_cast<const float4*>(x + base);
    float4 packed = *xv;
    __nv_bfloat16 e[8];
    memcpy(e, &packed, sizeof(packed));
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float xi = __bfloat162float(e[k]);
        float a  = __bfloat162float(slope[c0 + k]);
        e[k] = __float2bfloat16(xi > 0.f ? xi : a * xi);
    }
    memcpy(&packed, e, sizeof(packed));
    *reinterpret_cast<float4*>(out + base) = packed;
}
void prelu_packed_forward(__nv_bfloat16* out, const __nv_bfloat16* x,
                          const __nv_bfloat16* slope, int N, int C, cudaStream_t stream) {
    const int block_size = 512;
    int threads = N / 8;
    prelu_packed_kernel<<<CEIL_DIV(threads, block_size), block_size, 0, stream>>>(out, x, slope, C, N);
    cudaCheck(cudaGetLastError());
}

// ----------------------------------------------------------------------------
// Harness

#define CK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); \
    exit(1); } } while (0)

static int bench_repeats() {
    const char* env = getenv("LLMK_BENCH_REPEATS");
    int r = env ? atoi(env) : 50;
    return r > 0 ? r : 50;
}

template <typename Fn>
static float median_us(cudaEvent_t start, cudaEvent_t stop, int iters_per_sample, Fn&& fn) {
    std::vector<float> s;
    int reps = bench_repeats();
    for (int r = 0; r < reps; ++r) {
        CK(cudaEventRecord(start));
        for (int i = 0; i < iters_per_sample; ++i) fn();
        CK(cudaEventRecord(stop));
        CK(cudaEventSynchronize(stop));
        float ms = 0; CK(cudaEventElapsedTime(&ms, start, stop));
        s.push_back(ms * 1000.0f / iters_per_sample); // us per launch
    }
    std::sort(s.begin(), s.end());
    return s[s.size() / 2];
}

static float xorshift01(uint32_t& st) {
    st ^= st << 13; st ^= st >> 17; st ^= st << 5;
    return (st >> 8) * (1.0f / 16777216.0f); // [0,1)
}

int main() {
    int dev = 0; CK(cudaGetDevice(&dev));
    CK(cudaGetDeviceProperties(&deviceProp, dev));
    // memoryClockRate was removed from cudaDeviceProp in CUDA 13; query attributes.
    int mem_khz = 0, bus_bits = 0;
    cudaDeviceGetAttribute(&mem_khz, cudaDevAttrMemoryClockRate, dev);
    cudaDeviceGetAttribute(&bus_bits, cudaDevAttrGlobalMemoryBusWidth, dev);
    double peak_bw = (mem_khz > 0 && bus_bits > 0)
                   ? 2.0 * (mem_khz * 1e3) * (bus_bits / 8) / 1e9 : 1792.0; // GB/s (5090 nominal fallback)
    printf("GPU: %s  (peak HBM ~%.0f GB/s)\n\n", deviceProp.name, peak_bw);

    // GPT-2 d12 MLP activation shape: [B*T, 4C]
    const int BT = 64 * 1024;      // tokens per micro-batch
    const int C  = 4 * 768;        // hidden width 4C = 3072 (per-channel slope length)
    const long N = (long)BT * C;   // 201,326,592 elements
    const size_t bytes = (size_t)N * sizeof(__nv_bfloat16);
    const double traffic_gb = 2.0 * bytes / 1e9; // read x + write out

    printf("shape: B*T=%d  4C=%d  N=%ld  (%.0f MB/buffer, %.2f GB traffic/launch)\n\n",
           BT, C, N, bytes / 1e6, traffic_gb);

    // Host data: x in [-3,3] so both PReLU branches are exercised; slope ~0.25 (He init).
    std::vector<__nv_bfloat16> h_x(N), h_slope(C);
    uint32_t st = 0x12345678u;
    for (long i = 0; i < N; ++i) h_x[i] = __float2bfloat16((xorshift01(st) - 0.5f) * 6.0f);
    for (int c = 0; c < C; ++c)  h_slope[c] = __float2bfloat16(0.1f + 0.3f * xorshift01(st));

    __nv_bfloat16 *d_x, *d_out, *d_slope;
    CK(cudaMalloc(&d_x, bytes));
    CK(cudaMalloc(&d_out, bytes));
    CK(cudaMalloc(&d_slope, (size_t)C * sizeof(__nv_bfloat16)));
    CK(cudaMemcpy(d_x, h_x.data(), bytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_slope, h_slope.data(), (size_t)C * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    cudaEvent_t start, stop;
    CK(cudaEventCreate(&start)); CK(cudaEventCreate(&stop));

    auto run_baseline  = [](__nv_bfloat16* o, const __nv_bfloat16* x, const __nv_bfloat16* s, long n, int c){ act_prelu_forward(o, x, s, (int)n, c, 0); };
    auto run_tk_scalar = [](__nv_bfloat16* o, const __nv_bfloat16* x, const __nv_bfloat16* s, long n, int c){ llmk::elementwise_sm120::launch_prelu(o, x, s, (int)n, c, 0); };
    auto run_tk_packed = [](__nv_bfloat16* o, const __nv_bfloat16* x, const __nv_bfloat16* s, long n, int c){ prelu_packed_forward(o, x, s, (int)n, c, 0); };

    struct Row { const char* name; std::function<void()> fn; };
    std::vector<Row> rows = {
        {"baseline (Packed128)", [&]{ run_baseline(d_out, d_x, d_slope, N, C); }},
        {"tk_scalar (repo TK)",  [&]{ run_tk_scalar(d_out, d_x, d_slope, N, C); }},
        {"tk_packed (bf16_2x4)", [&]{ run_tk_packed(d_out, d_x, d_slope, N, C); }},
    };

    // Correctness: max abs diff vs CPU reference (checked on a strided subset for speed).
    auto verify = [&](std::function<void()> launch) -> double {
        CK(cudaMemset(d_out, 0, bytes));
        launch(); CK(cudaDeviceSynchronize());
        std::vector<__nv_bfloat16> h_out(N);
        CK(cudaMemcpy(h_out.data(), d_out, bytes, cudaMemcpyDeviceToHost));
        double m = 0.0;
        for (long i = 0; i < N; i += 97) { // stride to keep the check fast
            float xi = __bfloat162float(h_x[i]);
            float a  = __bfloat162float(h_slope[i % C]);
            float ref = xi > 0.f ? xi : a * xi;
            m = std::max(m, (double)std::fabs(__bfloat162float(h_out[i]) - ref));
        }
        return m;
    };

    printf("%-24s %10s %12s %10s  %s\n", "variant", "us/launch", "GB/s", "%peak", "max|err|");
    printf("--------------------------------------------------------------------------\n");
    float base_us = 0;
    for (size_t i = 0; i < rows.size(); ++i) {
        double err = verify(rows[i].fn);
        for (int w = 0; w < 10; ++w) rows[i].fn(); // warmup
        CK(cudaDeviceSynchronize());
        float us = median_us(start, stop, 20, rows[i].fn);
        double gbs = traffic_gb / (us * 1e-6);
        if (i == 0) base_us = us;
        printf("%-24s %10.1f %12.0f %9.1f%%  %.2e", rows[i].name, us, gbs, 100.0 * gbs / peak_bw, err);
        if (i == 0) printf("   (baseline)\n");
        else        printf("   %.2fx vs baseline\n", base_us / us);
    }

    CK(cudaFree(d_x)); CK(cudaFree(d_out)); CK(cudaFree(d_slope));
    return 0;
}
