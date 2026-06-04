/*
Manifold-Constrained Hyper-Connection (MHC) residual, DeepSeek-V4.

Single-stream, non-expansive residual mix that replaces a plain residual add at
each block residual site (attn_add / mlp_add):

    beta  = sigmoid(beta_logit)                  // per-channel, in (0, 1)
    alpha = sqrt(clamp(1 - beta^2, min=0))       // per-channel
    y[b,t,c] = alpha[c] * residual[b,t,c] + beta[c] * delta[b,t,c]

The coefficient pair (alpha, beta) = (sqrt(1 - b^2), b) has unit L2 norm, so the
per-step spectral gain is bounded by 1 — the single-stream analog of the
Birkhoff / Sinkhorn doubly-stochastic constraint mHC places on the full
parallel-stream mixing matrix (the full matrix version is a documented follow-up).
The lone learnable parameter is `beta_logit` (fp32, per-channel, shape [C]); it
inits small (beta_init=0.1 -> logit = log(b/(1-b))) so the block starts near a
plain residual. This mirrors neuralfn ManifoldHyperConnectionStage.forward.

Backward, given dy = dL/dy:
    d_residual = alpha * dy
    d_delta    = beta  * dy
    d_beta_logit[c] = sum_{b,t} dy * dy/dbeta * dbeta/dlogit
        dy/dbeta      = (-beta/alpha) * residual + delta   (since dalpha/dbeta = -beta/alpha)
        dbeta/dlogit  = beta * (1 - beta)                  (sigmoid')
    => d_beta_logit[c] = sum_{b,t} dy * ((-beta/alpha)*residual + delta) * beta*(1-beta)

Like SwiGLU this is bandwidth-bound elementwise work (plus a tiny per-channel
reduction for the parameter gradient), so the v1 implementation is plain CUDA
rather than a ThunderKittens wrapper. The per-channel coefficients are recomputed
from beta_logit inside each thread (C is small; this avoids extra scratch); the
parameter gradient is accumulated channel-wise via float atomics.
*/
#include <assert.h>

#include "cuda_common.h"
#include "cuda_utils.cuh"

// ----------------------------------------------------------------------------
// CUDA kernels

__device__ inline float mhc_beta(float beta_logit) {
    return 1.0f / (1.0f + expf(-beta_logit));
}

__device__ inline float mhc_alpha(float beta) {
    return sqrtf(fmaxf(1.0f - beta * beta, 0.0f));
}

// y = alpha[c]*residual + beta[c]*delta, channel c = (flat index) % C.
// Layout is row-major [B,T,C]; a 128-bit chunk spans x128::size consecutive
// channels and never wraps because C % x128::size == 0 (asserted in launcher).
__global__ void mhc_forward_kernel(floatX* out, const floatX* residual, const floatX* delta,
                                   const float* beta_logit, int C) {
    int idx = (blockIdx.x * blockDim.x + threadIdx.x) * x128::size;
    int ch0 = idx % C;

    x128 packed_out;
    x128 packed_residual = load128cs(residual + idx);
    x128 packed_delta = load128cs(delta + idx);
    for (int k = 0; k < x128::size; ++k) {
        float beta = mhc_beta(beta_logit[ch0 + k]);
        float alpha = mhc_alpha(beta);
        packed_out[k] = (floatX)(alpha * (float)packed_residual[k] + beta * (float)packed_delta[k]);
    }
    store128(out + idx, packed_out);
}

// d_residual = alpha*dy, d_delta = beta*dy, and accumulate the per-channel
// parameter gradient d_beta_logit via float atomics. `d_beta_logit` (size C,
// fp32) MUST be zeroed by the caller before launch.
__global__ void mhc_backward_kernel(floatX* d_residual, floatX* d_delta, float* d_beta_logit,
                                    const floatX* dout, const floatX* residual, const floatX* delta,
                                    const float* beta_logit, int C) {
    int idx = (blockIdx.x * blockDim.x + threadIdx.x) * x128::size;
    int ch0 = idx % C;

    x128 packed_dresidual;
    x128 packed_ddelta;
    x128 packed_dout = load128cs(dout + idx);
    x128 packed_residual = load128cs(residual + idx);
    x128 packed_delta = load128cs(delta + idx);
    for (int k = 0; k < x128::size; ++k) {
        float beta = mhc_beta(beta_logit[ch0 + k]);
        float alpha = mhc_alpha(beta);
        float alpha_safe = fmaxf(alpha, 1e-12f);  // beta in (0,1) keeps alpha>0; guard degenerate inputs
        float g = (float)packed_dout[k];
        packed_dresidual[k] = (floatX)(alpha * g);
        packed_ddelta[k] = (floatX)(beta * g);

        float sigmoid_grad = beta * (1.0f - beta);  // dbeta/dlogit
        float dy_dbeta = (-beta / alpha_safe) * (float)packed_residual[k] + (float)packed_delta[k];
        atomicAdd(&d_beta_logit[ch0 + k], g * dy_dbeta * sigmoid_grad);
    }
    store128(d_residual + idx, packed_dresidual);
    store128(d_delta + idx, packed_ddelta);
}

// ----------------------------------------------------------------------------
// kernel launchers

// N = B*T*C total elements; C = channel (last) dim. Requires C % x128::size == 0
// and N % (block_size * x128::size) == 0 (pad like the other elementwise kernels).
void mhc_forward(floatX* out, const floatX* residual, const floatX* delta,
                 const float* beta_logit, int N, int C, cudaStream_t stream) {
    NVTX_RANGE_FN();
    const int block_size = 256;
    assert(C % x128::size == 0);
    assert(N % (block_size * x128::size) == 0);
    const int grid_size = CEIL_DIV(N, block_size * x128::size);
    mhc_forward_kernel<<<grid_size, block_size, 0, stream>>>(out, residual, delta, beta_logit, C);
    cudaCheck(cudaGetLastError());
}

// d_beta_logit (size C, fp32) must be zeroed by the caller before this call.
void mhc_backward(floatX* d_residual, floatX* d_delta, float* d_beta_logit,
                  const floatX* dout, const floatX* residual, const floatX* delta,
                  const float* beta_logit, int N, int C, cudaStream_t stream) {
    NVTX_RANGE_FN();
    const int block_size = 256;
    assert(C % x128::size == 0);
    assert(N % (block_size * x128::size) == 0);
    const int grid_size = CEIL_DIV(N, block_size * x128::size);
    mhc_backward_kernel<<<grid_size, block_size, 0, stream>>>(
        d_residual, d_delta, d_beta_logit, dout, residual, delta, beta_logit, C);
    cudaCheck(cudaGetLastError());
}
