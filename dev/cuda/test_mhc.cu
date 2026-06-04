/*
test_mhc.cu — smoke test for the DeepSeek-V4 Manifold-Constrained Hyper-Connection
residual forward/backward (llmc/mhc.cuh).

Runs the kernels over a small [B,T,C] bf16 tensor with an fp32 per-channel
beta_logit and compares forward (y), d_residual, d_delta, and d_beta_logit against
independent CPU references that reproduce neuralfn ManifoldHyperConnectionStage.

Build via the Makefile target:

    make test_mhc
*/
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <cstring>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

cudaDeviceProp deviceProp;

#include "llmc/mhc.cuh"

static float bf16_to_float(__nv_bfloat16 x) { return __bfloat162float(x); }
static __nv_bfloat16 float_to_bf16(float x) { return __float2bfloat16(x); }

static void fill_random_bf16(std::vector<__nv_bfloat16>& h, uint64_t seed, float lo, float hi) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    for (auto& v : h) v = float_to_bf16(dist(rng));
}

static void fill_random_f32(std::vector<float>& h, uint64_t seed, float lo, float hi) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    for (auto& v : h) v = dist(rng);
}

static double cpu_beta(double logit) { return 1.0 / (1.0 + std::exp(-logit)); }
static double cpu_alpha(double beta) { return std::sqrt(std::max(1.0 - beta * beta, 0.0)); }

static double max_abs_diff_bf16_float(const std::vector<__nv_bfloat16>& actual,
                                      const std::vector<float>& expected) {
    double max_diff = 0.0;
    for (size_t i = 0; i < actual.size(); ++i) {
        double diff = std::abs((double)bf16_to_float(actual[i]) - (double)expected[i]);
        max_diff = std::max(max_diff, diff);
    }
    return max_diff;
}

int main() {
    constexpr int B = 4, T = 64, C = 128;
    constexpr int N = B * T * C;  // 32768, divisible by block_size*x128::size (2048)
    size_t bytes = (size_t)N * sizeof(__nv_bfloat16);
    size_t cbytes = (size_t)C * sizeof(float);

    cudaCheck(cudaSetDevice(0));
    cudaCheck(cudaGetDeviceProperties(&deviceProp, 0));
    printf("Device: %s (sm_%d%d)\n", deviceProp.name, deviceProp.major, deviceProp.minor);
    const bool blackwell = deviceProp.major == 10 && (deviceProp.minor == 0 || deviceProp.minor == 3);
    const bool rtx5090 = deviceProp.major == 12 && deviceProp.minor == 0
        && std::strstr(deviceProp.name, "RTX 5090") != nullptr;
    if (deviceProp.major != 9 && !blackwell && !rtx5090) {
        printf("warning: this plain CUDA smoke test is validated for H100 and Blackwell targets; continuing anyway\n");
    }
    printf("Shape: B=%d T=%d C=%d (N=%d)\n", B, T, C, N);

    std::vector<__nv_bfloat16> h_residual(N), h_delta(N), h_dout(N);
    std::vector<float> h_beta_logit(C);
    fill_random_bf16(h_residual, 123, -1.0f, 1.0f);
    fill_random_bf16(h_delta, 456, -1.0f, 1.0f);
    fill_random_bf16(h_dout, 789, -0.5f, 0.5f);
    fill_random_f32(h_beta_logit, 321, -2.0f, 2.0f);  // beta in [0.119, 0.881], alpha well > 0

    // ---- CPU references (accumulate parameter grad in double) ----
    std::vector<float> ref_out(N), ref_dresidual(N), ref_ddelta(N);
    std::vector<double> ref_dbeta_acc(C, 0.0);
    for (int i = 0; i < N; ++i) {
        int c = i % C;
        double beta = cpu_beta((double)h_beta_logit[c]);
        double alpha = cpu_alpha(beta);
        double r = (double)bf16_to_float(h_residual[i]);
        double d = (double)bf16_to_float(h_delta[i]);
        double g = (double)bf16_to_float(h_dout[i]);
        ref_out[i] = (float)(alpha * r + beta * d);
        ref_dresidual[i] = (float)(alpha * g);
        ref_ddelta[i] = (float)(beta * g);
        double dy_dbeta = (-beta / alpha) * r + d;
        ref_dbeta_acc[c] += g * dy_dbeta * (beta * (1.0 - beta));
    }
    std::vector<float> ref_dbeta_logit(C);
    for (int c = 0; c < C; ++c) ref_dbeta_logit[c] = (float)ref_dbeta_acc[c];

    // ---- device buffers ----
    __nv_bfloat16 *d_residual, *d_delta, *d_dout, *d_out, *d_dresidual, *d_ddelta;
    float *d_beta_logit, *d_dbeta_logit;
    cudaCheck(cudaMalloc(&d_residual, bytes));
    cudaCheck(cudaMalloc(&d_delta, bytes));
    cudaCheck(cudaMalloc(&d_dout, bytes));
    cudaCheck(cudaMalloc(&d_out, bytes));
    cudaCheck(cudaMalloc(&d_dresidual, bytes));
    cudaCheck(cudaMalloc(&d_ddelta, bytes));
    cudaCheck(cudaMalloc(&d_beta_logit, cbytes));
    cudaCheck(cudaMalloc(&d_dbeta_logit, cbytes));

    cudaCheck(cudaMemcpy(d_residual, h_residual.data(), bytes, cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(d_delta, h_delta.data(), bytes, cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(d_dout, h_dout.data(), bytes, cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(d_beta_logit, h_beta_logit.data(), cbytes, cudaMemcpyHostToDevice));
    cudaCheck(cudaMemset(d_out, 0, bytes));
    cudaCheck(cudaMemset(d_dresidual, 0, bytes));
    cudaCheck(cudaMemset(d_ddelta, 0, bytes));
    cudaCheck(cudaMemset(d_dbeta_logit, 0, cbytes));  // backward accumulates into this

    mhc_forward(d_out, d_residual, d_delta, d_beta_logit, N, C, 0);
    mhc_backward(d_dresidual, d_ddelta, d_dbeta_logit, d_dout, d_residual, d_delta, d_beta_logit, N, C, 0);
    cudaCheck(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> h_out(N), h_dresidual(N), h_ddelta(N);
    std::vector<float> h_dbeta_logit(C);
    cudaCheck(cudaMemcpy(h_out.data(), d_out, bytes, cudaMemcpyDeviceToHost));
    cudaCheck(cudaMemcpy(h_dresidual.data(), d_dresidual, bytes, cudaMemcpyDeviceToHost));
    cudaCheck(cudaMemcpy(h_ddelta.data(), d_ddelta, bytes, cudaMemcpyDeviceToHost));
    cudaCheck(cudaMemcpy(h_dbeta_logit.data(), d_dbeta_logit, cbytes, cudaMemcpyDeviceToHost));

    double out_diff = max_abs_diff_bf16_float(h_out, ref_out);
    double dres_diff = max_abs_diff_bf16_float(h_dresidual, ref_dresidual);
    double ddel_diff = max_abs_diff_bf16_float(h_ddelta, ref_ddelta);
    // d_beta_logit is a sum over B*T terms; compare with a relative+absolute tolerance.
    double dbeta_rel = 0.0;
    for (int c = 0; c < C; ++c) {
        double denom = std::max(1.0, std::abs((double)ref_dbeta_logit[c]));
        dbeta_rel = std::max(dbeta_rel, std::abs((double)h_dbeta_logit[c] - (double)ref_dbeta_logit[c]) / denom);
    }

    double tol = 0.02;          // bf16 elementwise tolerance (matches test_swiglu)
    double dbeta_tol = 0.05;    // relative tol for the reduced parameter gradient
    printf("forward       max abs diff = %.6f (tol %.3f) %s\n", out_diff, tol, out_diff <= tol ? "PASS" : "FAIL");
    printf("d_residual    max abs diff = %.6f (tol %.3f) %s\n", dres_diff, tol, dres_diff <= tol ? "PASS" : "FAIL");
    printf("d_delta       max abs diff = %.6f (tol %.3f) %s\n", ddel_diff, tol, ddel_diff <= tol ? "PASS" : "FAIL");
    printf("d_beta_logit  max rel diff = %.6f (tol %.3f) %s\n", dbeta_rel, dbeta_tol, dbeta_rel <= dbeta_tol ? "PASS" : "FAIL");

    cudaCheck(cudaFree(d_residual));
    cudaCheck(cudaFree(d_delta));
    cudaCheck(cudaFree(d_dout));
    cudaCheck(cudaFree(d_out));
    cudaCheck(cudaFree(d_dresidual));
    cudaCheck(cudaFree(d_ddelta));
    cudaCheck(cudaFree(d_beta_logit));
    cudaCheck(cudaFree(d_dbeta_logit));

    bool ok = out_diff <= tol && dres_diff <= tol && ddel_diff <= tol && dbeta_rel <= dbeta_tol;
    if (ok) printf("test_mhc smoke OK\n");
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
