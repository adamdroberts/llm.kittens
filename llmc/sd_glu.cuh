/*
SD-GLU: a sigmoid gate with a learned floor on a separate up projection.
  z = W_gate x; u = W_up x + b_up
  q = a + (1-a)*sigmoid(b*z); h = q*u; out = W_down h + b_down
The multiplier is the gate q alone (no z factor), as in the sigmoid GLU: q is in
[a,1], so h preserves u's sign and a*|u| <= |h| <= |u|. sd_swiglu.cuh is the
variant whose multiplier is z*q.
Shares SD-PReLU's two raw scalars, bounded materialization and depth initialization.
*/
#pragma once
#include "activations.cuh"

constexpr int SD_GLU_ABI = 1;

namespace llmk_act {

struct SDGLUGate {
    float value, dz, da, db;
};

__device__ inline SDGLUGate act_sdglu_gate(float z, float a, float b) {
    const float t = b * z;
    const float s = act_sdprelu_sigmoid(t);
    // Differentiate the actual numerical clamp; tails have constant sigmoid.
    const float ds = (t > -20.0f && t < 20.0f) ? s * (1.0f - s) : 0.0f;
    return {a + (1.0f - a) * s, (1.0f - a) * b * ds,
            1.0f - s, (1.0f - a) * z * ds};
}

__device__ inline void act_sdglu_theta_partials(float theta_a, float theta_b,
                                                 float a, float a_max,
                                                 float* da, float* db) {
    *da = (theta_a > -20.0f && theta_a < 20.0f) ? a * (1.0f - a / a_max) : 0.0f;
    // The derivative of the stable, unclipped softplus used to materialize b.
    const float e = expf(-fabsf(theta_b));
    *db = theta_b >= 0.0f ? 1.0f / (1.0f + e) : e / (1.0f + e);
}

} // namespace llmk_act

__global__ void sdglu_forward_kernel(floatX* out, const floatX* gate,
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
        result[k] = (floatX)(llmk_act::act_sdglu_gate((float)zs[k], a, b).value * (float)us[k]);
    }
    store128(out + i, result);
}

inline void sdglu_forward(floatX* out, const floatX* gate, const floatX* up,
                            const floatX* theta, float a_max, float b_min,
                            int N, cudaStream_t stream) {
    NVTX_RANGE_FN();
    assert(N > 0 && N % x128::size == 0);
    const int block_size = 256, n_packs = N / x128::size;
    sdglu_forward_kernel<<<CEIL_DIV(n_packs, block_size), block_size, 0, stream>>>(
        out, gate, up, theta, a_max, b_min, n_packs);
    cudaCheck(cudaGetLastError());
}

// Fused input gradients and FP32 reduction of the two shared parameter gradients.
// Both inputs are read before either output is written. All block threads reach
// both reductions, including threads outside the final vector pack.
__global__ void sdglu_backward_kernel(floatX* dgate, floatX* dup, float* g_raw,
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
            const auto q = llmk_act::act_sdglu_gate((float)zs[k], a, b);
            const float go = (float)gs[k], gu = go * (float)us[k];
            dz[k] = (floatX)(gu * q.dz);
            du[k] = (floatX)(go * q.value);
            ga += gu * q.da;
            gb += gu * q.db;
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

__global__ void sdglu_finalize_param_grad_kernel(floatX* dtheta, const float* g_raw,
                                                    const floatX* theta, float a_max,
                                                    float b_min, int accumulate, int per_layer) {
    float a, b, da, db;
    llmk_act::act_sdprelu_materialize((float)theta[0], (float)theta[1], a_max, b_min, &a, &b);
    llmk_act::act_sdglu_theta_partials((float)theta[0], (float)theta[1], a, a_max, &da, &db);
    dtheta[0] = (floatX)((accumulate ? (float)dtheta[0] : 0.0f) + g_raw[0] * da);
    dtheta[1] = (floatX)((accumulate ? (float)dtheta[1] : 0.0f) + g_raw[1] * db);
    for (int j = 2; j < per_layer; ++j) dtheta[j] = (floatX)0.0f;
}

inline void sdglu_backward(floatX* dgate, floatX* dup, floatX* dtheta,
                             const floatX* dout, const floatX* gate, const floatX* up,
                             const floatX* theta, float a_max, float b_min, int N,
                             int accumulate, int per_layer, float* g_raw, cudaStream_t stream) {
    NVTX_RANGE_FN();
    assert(N > 0 && N % x128::size == 0 && per_layer >= 2);
    const int block_size = 256, n_packs = N / x128::size;
    const int grid_size = min(CEIL_DIV(n_packs, block_size), 1024);
    cudaCheck(cudaMemsetAsync(g_raw, 0, 2 * sizeof(float), stream));
    sdglu_backward_kernel<<<grid_size, block_size, 0, stream>>>(
        dgate, dup, g_raw, dout, gate, up, theta, a_max, b_min, n_packs);
    sdglu_finalize_param_grad_kernel<<<1, 1, 0, stream>>>(
        dtheta, g_raw, theta, a_max, b_min, accumulate, per_layer);
    cudaCheck(cudaGetLastError());
}
