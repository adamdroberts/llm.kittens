/*
SD-SwiGLU: the SD-PReLU function of the gate, times a separate up projection.
  z = W_gate x; u = W_up x + b_up
  q = a + (1-a)*sigmoid(b*z); m = z*q; h = m*u; out = W_down h + b_down
The multiplier m = z*(a + (1-a)*sigmoid(b*z)) is SD-PReLU applied to z. At a=0,
b=1 it is silu(z), so the unit is SwiGLU; `a` adds a PReLU-like slope a*z on the
negative side and `b` sets how sharply the gate switches. m is unbounded and takes
the sign of z, so h can flip u's sign. sd_glu.cuh is the variant whose multiplier
is the gate q alone.
Shares SD-PReLU's two raw scalars, bounded materialization and depth initialization.
*/
#pragma once
#include "sd_glu.cuh"

constexpr int SD_SWIGLU_ABI = 2;

namespace llmk_act {

// m(z) = z*q(z) and its partials, built from the SD-GLU gate q and its partials.
// Like the gate, this differentiates the actual numerical clamp on b*z.
__device__ inline SDGLUGate act_sdswiglu_mult(float z, float a, float b) {
    const SDGLUGate q = act_sdglu_gate(z, a, b);
    return {z * q.value, q.value + z * q.dz, z * q.da, z * q.db};
}

} // namespace llmk_act

__global__ void sdswiglu_forward_kernel(floatX* out, const floatX* gate,
                                        const floatX* up, const floatX* theta,
                                        float a_max, float b_min, int n_packs) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n_packs) return;
    float a, b;
    llmk_act::act_sdprelu_materialize((float)theta[0], (float)theta[1], a_max, b_min, &a, &b);
    const int i = p * x128::size;
    const x128 zs = load128cs(gate + i), us = load128cs(up + i);
    x128 result;
    for (int k = 0; k < x128::size; ++k) {
        result[k] = (floatX)(llmk_act::act_sdswiglu_mult((float)zs[k], a, b).value * (float)us[k]);
    }
    store128(out + i, result);
}

inline void sdswiglu_forward(floatX* out, const floatX* gate, const floatX* up,
                            const floatX* theta, float a_max, float b_min,
                            int N, cudaStream_t stream) {
    NVTX_RANGE_FN();
    assert(N > 0 && N % x128::size == 0);
    const int block_size = 256, n_packs = N / x128::size;
    sdswiglu_forward_kernel<<<CEIL_DIV(n_packs, block_size), block_size, 0, stream>>>(
        out, gate, up, theta, a_max, b_min, n_packs);
    cudaCheck(cudaGetLastError());
}

// Fused input gradients and FP32 reduction of the two shared parameter gradients.
// Both inputs are read before either output is written. All block threads reach
// both reductions, including threads outside the final vector pack.
__global__ void sdswiglu_backward_kernel(floatX* dgate, floatX* dup, float* g_raw,
                                         const floatX* dout, const floatX* gate,
                                         const floatX* up, const floatX* theta,
                                         float a_max, float b_min, int n_packs) {
    float a, b;
    llmk_act::act_sdprelu_materialize((float)theta[0], (float)theta[1], a_max, b_min, &a, &b);
    float ga = 0.0f, gb = 0.0f;
    for (int p = blockIdx.x * blockDim.x + threadIdx.x; p < n_packs; p += blockDim.x * gridDim.x) {
        const int i = p * x128::size;
        const x128 zs = load128cs(gate + i), us = load128cs(up + i), gs = load128cs(dout + i);
        x128 dz, du;
        for (int k = 0; k < x128::size; ++k) {
            const auto m = llmk_act::act_sdswiglu_mult((float)zs[k], a, b);
            const float go = (float)gs[k], gu = go * (float)us[k];
            dz[k] = (floatX)(gu * m.dz);
            du[k] = (floatX)(go * m.value);
            ga += gu * m.da;
            gb += gu * m.db;
        }
        store128(dgate + i, dz);
        store128(dup + i, du);
    }
    ga = blockReduce<warpReduceSum>(ga, true);
    gb = blockReduce<warpReduceSum>(gb, true);
    if (threadIdx.x == 0) {
        atomicAdd(g_raw, ga);
        atomicAdd(g_raw + 1, gb);
    }
}

// The chain from (a, b) to (theta_a, theta_b) is the one SD-GLU uses, so the
// finalizing kernel is shared (sdglu_finalize_param_grad_kernel in sd_glu.cuh).
inline void sdswiglu_backward(floatX* dgate, floatX* dup, floatX* dtheta,
                             const floatX* dout, const floatX* gate, const floatX* up,
                             const floatX* theta, float a_max, float b_min, int N,
                             int accumulate, int per_layer, float* g_raw, cudaStream_t stream) {
    NVTX_RANGE_FN();
    assert(N > 0 && N % x128::size == 0 && per_layer >= 2);
    const int block_size = 256, n_packs = N / x128::size;
    const int grid_size = min(CEIL_DIV(n_packs, block_size), 1024);
    cudaCheck(cudaMemsetAsync(g_raw, 0, 2 * sizeof(float), stream));
    sdswiglu_backward_kernel<<<grid_size, block_size, 0, stream>>>(
        dgate, dup, g_raw, dout, gate, up, theta, a_max, b_min, n_packs);
    sdglu_finalize_param_grad_kernel<<<1, 1, 0, stream>>>(
        dtheta, g_raw, theta, a_max, b_min, accumulate, per_layer);
    cudaCheck(cudaGetLastError());
}
