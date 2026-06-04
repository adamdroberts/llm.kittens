/*
activation_select.cuh — runtime-selectable MLP activation for the GPT-2 trainer.

Lets a run choose its MLP nonlinearity (the `-af` flag in train_gpt2.cu):

  pointwise (single up-proj C->4C, act on 4C, down-proj 4C->C):
    gelu      classic (tanh-approx) GeLU            -> gelu.cuh
    relu      ReLU                                  -> activations.cuh (act_relu_*)
    silu      SiLU / Swish  x*sigmoid(x)            -> activations.cuh (act_silu_*)
    relu2     squared ReLU  relu(x)^2               -> activations.cuh (act_relu2_*)
    ensemble  mean(gelu, relu, silu)/3              -> fused kernels below

  gated (up-proj C->4C AND gate-proj C->4C, hidden = act_g(gate)*up [4C], down-proj 4C->C):
    swiglu    silu(gate) * up                       -> swiglu.cuh (swiglu_*)
    geglu     gelu(gate) * up                       -> swiglu.cuh (geglu_*)

  parametric (pointwise shape, but with a learnable per-channel parameter):
    prelu     x if x>0 else a*x, a learned per hidden channel (init 0.25)
              -> activations.cuh (act_prelu_*); adds a per-layer slope weight fcpreluw.
              Excluded from MoA (not weight-preserving). Handled specially in the MLP
              (needs the slope vector + a second backward producing the slope gradient).

  moa         Mixture of Activations: every K steps the trainer probes each
              pointwise candidate's loss on the current batch and trains with the
              best. MoA only mixes the WEIGHT-PRESERVING pointwise activations
              (gelu/relu/silu/relu2) — they all share the same fcw/fcprojw, so MoA
              needs no extra weights and runs at full pointwise training speed.
              Gated swiglu/geglu are excluded from MoA (they'd need a gate weight).
              `moa` is a *mode* resolved to one concrete activation per K-step window;
              the dispatchers below always receive a concrete activation.

The gated path uses hidden = 4C (Llama-3 style) so the down-projection stays 4C->C,
identical to the pointwise path — every standalone activation shares fcw (up) and
fcprojw (down); gated ones additionally use a per-layer gate weight (fcgatew, C->4C).
MoA, however, mixes ONLY the four pointwise activations (gelu/relu/silu/relu2), which
need no gate weight at all — so MoA never allocates fcgatew and stays pointwise-fast.

Pointwise activations are elementwise over N = B*T*4C and share gelu's buffer
semantics (read pre-activation `inp`, write post-activation `out`; backward reads
`inp` and the incoming gradient in `d_in_out`). Gated activations take separate
gate/up buffers (see gated_forward/backward).
*/
#pragma once
#include <string.h>
#include <ctype.h>
#include "cuda_common.h"
#include "cuda_utils.cuh"
#include "gelu.cuh"        // gelu_forward / gelu_backward_inplace (+ inline GELU math)
#include "activations.cuh" // act_relu_*, act_silu_*, act_relu2_*, namespace llmk_act
#include "swiglu.cuh"      // swiglu_*, geglu_* gated kernels

// ----------------------------------------------------------------------------
// Activation selector + string parsing

typedef enum {
    ACTIVATION_GELU     = 0, // default, matches the historical hardcoded behavior
    ACTIVATION_RELU     = 1,
    ACTIVATION_SILU     = 2, // pointwise SiLU/Swish
    ACTIVATION_RELU2    = 3, // pointwise squared ReLU
    ACTIVATION_SWIGLU   = 4, // gated: silu(gate)*up
    ACTIVATION_GEGLU    = 5, // gated: gelu(gate)*up
    ACTIVATION_ENSEMBLE = 6, // pointwise mean(gelu, relu, silu)
    ACTIVATION_MOA      = 7, // mixture-of-activations selection mode (resolved per window)
    ACTIVATION_PRELU    = 8, // Parametric ReLU: learnable per-channel negative slope
} ActivationType;

// The candidate set probed by MoA, in a stable order. ONLY the pointwise
// activations that share the SAME MLP weights (up-proj fcw, down-proj fcprojw) are
// included. Gated swiglu/geglu need an extra gate projection (different weights),
// so they are intentionally excluded from MoA: this keeps MoA weight-preserving and
// at full pointwise training speed (no gate weight in the optimizer, no gated
// two-projection MLP). swiglu/geglu remain available as standalone -af choices.
static const ActivationType MOA_CANDIDATES[] = {
    ACTIVATION_GELU, ACTIVATION_RELU, ACTIVATION_SILU, ACTIVATION_RELU2,
};
static const int MOA_NUM_CANDIDATES = 4;

// Gated activations need a separate gate projection (fcgatew).
inline int activation_is_gated(ActivationType t) {
    return (t == ACTIVATION_SWIGLU || t == ACTIVATION_GEGLU);
}
inline int activation_is_moa(ActivationType t) { return t == ACTIVATION_MOA; }
// PReLU is parametric: it needs a learnable per-channel slope weight (fcpreluw).
inline int activation_is_prelu(ActivationType t) { return t == ACTIVATION_PRELU; }

// True if a configured mode needs the gate projection weight allocated. Only gated
// standalone activations do — MoA probes only weight-preserving pointwise
// activations, so it does NOT allocate the gate (keeps the model at pointwise size).
inline int activation_mode_needs_gate(ActivationType t) {
    return activation_is_gated(t);
}
// True if a configured mode needs the PReLU slope weight allocated.
inline int activation_mode_needs_prelu(ActivationType t) {
    return activation_is_prelu(t);
}

// Returns 1 and sets *out on success, 0 if the string is not a known activation.
// Case-insensitive; accepts a few aliases (moa/MoA, relu2/relu_sq).
inline int activation_type_from_string(const char* s, ActivationType* out) {
    char buf[32];
    size_t n = strlen(s);
    if (n >= sizeof(buf)) return 0;
    for (size_t i = 0; i < n; i++) buf[i] = (char)tolower((unsigned char)s[i]);
    buf[n] = '\0';
    if      (strcmp(buf, "gelu")     == 0) { *out = ACTIVATION_GELU;     return 1; }
    else if (strcmp(buf, "relu")     == 0) { *out = ACTIVATION_RELU;     return 1; }
    else if (strcmp(buf, "silu")     == 0 ||
             strcmp(buf, "swish")    == 0) { *out = ACTIVATION_SILU;     return 1; }
    else if (strcmp(buf, "relu2")    == 0 ||
             strcmp(buf, "relu_sq")  == 0 ||
             strcmp(buf, "relusq")   == 0) { *out = ACTIVATION_RELU2;    return 1; }
    else if (strcmp(buf, "swiglu")   == 0) { *out = ACTIVATION_SWIGLU;   return 1; }
    else if (strcmp(buf, "geglu")    == 0) { *out = ACTIVATION_GEGLU;    return 1; }
    else if (strcmp(buf, "ensemble") == 0) { *out = ACTIVATION_ENSEMBLE; return 1; }
    else if (strcmp(buf, "moa")      == 0) { *out = ACTIVATION_MOA;      return 1; }
    else if (strcmp(buf, "prelu")    == 0) { *out = ACTIVATION_PRELU;    return 1; }
    return 0;
}

inline const char* activation_type_to_string(ActivationType t) {
    switch (t) {
        case ACTIVATION_GELU:     return "gelu";
        case ACTIVATION_RELU:     return "relu";
        case ACTIVATION_SILU:     return "silu";
        case ACTIVATION_RELU2:    return "relu2";
        case ACTIVATION_SWIGLU:   return "swiglu";
        case ACTIVATION_GEGLU:    return "geglu";
        case ACTIVATION_ENSEMBLE: return "ensemble";
        case ACTIVATION_MOA:      return "moa";
        case ACTIVATION_PRELU:    return "prelu";
        default:                  return "unknown";
    }
}

// ----------------------------------------------------------------------------
// Device-side GELU helpers for the fused ensemble kernel.
//
// gelu.cuh bakes the GELU math directly into its kernels (no reusable device
// function), so we replicate it here. Keep these bit-identical to gelu.cuh
// (gelu_forward_kernel2 / gelu_backward_inplace_kernel) so `ensemble` matches a
// standalone GELU pass. 0.7978845608028654f == sqrtf(2/M_PI) == GELU_SCALING_FACTOR.

namespace llmk_act_ensemble {

__device__ __forceinline__ float gelu_fwd(float x) {
    const float s = 0.7978845608028654f;
    float cube = 0.044715f * x * x * x;
    return 0.5f * x * (1.0f + tanhf(s * (x + cube)));
}

__device__ __forceinline__ float gelu_grad(float x) {
    const float s = 0.7978845608028654f;
    float cube = 0.044715f * x * x * x;
    float tanh_arg = s * (x + cube);
    float tanh_out = tanhf(tanh_arg);
    float coshf_out = coshf(tanh_arg);
    float sech_out = 1.0f / (coshf_out * coshf_out);
    return 0.5f * (1.0f + tanh_out) + x * 0.5f * sech_out * s * (1.0f + 3.0f * 0.044715f * x * x);
}

} // namespace llmk_act_ensemble

// ----------------------------------------------------------------------------
// Fused ensemble kernels: out = (gelu(x)+relu(x)+silu(x))/3 and its derivative.
// Single load of x (and dout for backward); no extra B*T*4C scratch.

__global__ void ensemble_forward_kernel(floatX* out, const floatX* inp) {
    int idx = (blockIdx.x * blockDim.x + threadIdx.x) * x128::size;
    x128 packed_out;
    x128 packed_inp = load128cs(inp + idx); // load and do not keep in cache
    for (int k = 0; k < packed_inp.size; ++k) {
        float xi = (float)packed_inp[k];
        float g = llmk_act_ensemble::gelu_fwd(xi);
        float r = llmk_act::act_relu_fwd(xi);
        float s = llmk_act::act_silu_fwd(xi);
        packed_out[k] = (floatX)((g + r + s) * (1.0f / 3.0f));
    }
    store128(out + idx, packed_out);
}

void ensemble_forward(floatX* out, const floatX* inp, int N, cudaStream_t stream) {
    NVTX_RANGE_FN();
    const int block_size = 512;
    assert(N % (block_size * x128::size) == 0);
    const int grid_size = CEIL_DIV(N, block_size * x128::size);
    ensemble_forward_kernel<<<grid_size, block_size, 0, stream>>>(out, inp);
    cudaCheck(cudaGetLastError());
}

__global__ void ensemble_backward_inplace_kernel(floatX* d_in_out, const floatX* inp) {
    int idx = (blockIdx.x * blockDim.x + threadIdx.x) * x128::size;
    x128 packed_dinp;
    x128 packed_inp  = load128cs(inp + idx);
    x128 packed_dout = load128(d_in_out + idx);
    for (int k = 0; k < packed_inp.size; ++k) {
        float xi = (float)packed_inp[k];
        float gg = llmk_act_ensemble::gelu_grad(xi);
        float rg = llmk_act::act_relu_grad(xi);
        float sg = llmk_act::act_silu_grad(xi);
        float grad = (gg + rg + sg) * (1.0f / 3.0f);
        packed_dinp[k] = (floatX)(grad * (float)packed_dout[k]);
    }
    store128(d_in_out + idx, packed_dinp);
}

void ensemble_backward_inplace(floatX* d_in_out, const floatX* inp, int N, cudaStream_t stream) {
    NVTX_RANGE_FN();
    const int block_size = 128;
    assert(N % (block_size * x128::size) == 0);
    const int grid_size = CEIL_DIV(N, block_size * x128::size);
    ensemble_backward_inplace_kernel<<<grid_size, block_size, 0, stream>>>(d_in_out, inp);
    cudaCheck(cudaGetLastError());
}

// ----------------------------------------------------------------------------
// Pointwise dispatchers. Buffer semantics are identical to gelu_forward/
// backward_inplace, so pointwise call sites swap the direct gelu call for these.
// `type` must be a pointwise activation (gated ones go through gated_* below).

inline void activation_forward(ActivationType type, floatX* out, const floatX* inp,
                               int N, cudaStream_t stream) {
    switch (type) {
        case ACTIVATION_GELU:     gelu_forward(out, inp, N, stream);      break;
        case ACTIVATION_RELU:     act_relu_forward(out, inp, N, stream);  break;
        case ACTIVATION_SILU:     act_silu_forward(out, inp, N, stream);  break;
        case ACTIVATION_RELU2:    act_relu2_forward(out, inp, N, stream); break;
        case ACTIVATION_ENSEMBLE: ensemble_forward(out, inp, N, stream);  break;
        default: assert(0 && "activation_forward called with a non-pointwise activation"); break;
    }
}

inline void activation_backward_inplace(ActivationType type, floatX* d_in_out,
                                        const floatX* inp, int N, cudaStream_t stream) {
    switch (type) {
        case ACTIVATION_GELU:     gelu_backward_inplace(d_in_out, inp, N, stream);      break;
        case ACTIVATION_RELU:     act_relu_backward_inplace(d_in_out, inp, N, stream);  break;
        case ACTIVATION_SILU:     act_silu_backward_inplace(d_in_out, inp, N, stream);  break;
        case ACTIVATION_RELU2:    act_relu2_backward_inplace(d_in_out, inp, N, stream); break;
        case ACTIVATION_ENSEMBLE: ensemble_backward_inplace(d_in_out, inp, N, stream);  break;
        default: assert(0 && "activation_backward_inplace called with a non-pointwise activation"); break;
    }
}

// ----------------------------------------------------------------------------
// Gated dispatchers. out = act_g(gate) * up; backward splits grad to dgate/dup.

inline void gated_forward(ActivationType type, floatX* out, const floatX* gate,
                          const floatX* up, int N, cudaStream_t stream) {
    switch (type) {
        case ACTIVATION_SWIGLU: swiglu_forward(out, gate, up, N, stream); break;
        case ACTIVATION_GEGLU:  geglu_forward(out, gate, up, N, stream);  break;
        default: assert(0 && "gated_forward called with a non-gated activation"); break;
    }
}

inline void gated_backward(ActivationType type, floatX* dgate, floatX* dup,
                           const floatX* dout, const floatX* gate, const floatX* up,
                           int N, cudaStream_t stream) {
    switch (type) {
        case ACTIVATION_SWIGLU: swiglu_backward(dgate, dup, dout, gate, up, N, stream); break;
        case ACTIVATION_GEGLU:  geglu_backward(dgate, dup, dout, gate, up, N, stream);  break;
        default: assert(0 && "gated_backward called with a non-gated activation"); break;
    }
}
