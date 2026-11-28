# SD-SwiGLU

SD-SwiGLU multiplies a separate up projection by the **SD-PReLU function of the
gate**. Select it in the native llm.kittens trainer with `-af sd-swiglu`.

```text
z = W_gate x
u = W_up x + b_up
a = 0.30 * sigmoid(theta_a)
b = 0.50 + softplus(theta_b)
q = a + (1 - a) * sigmoid(b * z)
m = z * q
h = m * u
out = W_down h + b_down
```

The multiplier `m = z * (a + (1 - a) * sigmoid(b * z))` is SD-PReLU applied to
the gate pre-activation. At `a = 0, b = 1` it is `silu(z)`, so the unit is
SwiGLU (`silu(gate) * up`). `a` sets the slope of the multiplier for very
negative `z` (`m ≈ a * z`), and `b` sets how sharply the gate switches.

`m` takes the sign of `z` and is not bounded: `h` can flip the sign of `u` and
exceed it in magnitude, with `abs(m) <= abs(z)` in real arithmetic. `m` is
zero at `z = 0`. For `a` below about 0.0908 the multiplier is not monotone in
`z`: it dips on the negative side, as SiLU does. The native sigmoid clamps its
argument to `[-20, 20]` for numerical stability, and backward differentiates
that clamp.

[SD-GLU](SD-GLU.md) is the sibling unit whose multiplier is the gate `q` alone,
which keeps the multiplier in `[a, 1]`.

| | SD-GLU | SD-SwiGLU |
|---|---|---|
| Multiplier on `u` | `q` | `z * q` |
| Range of the multiplier | `[a, 1]` | unbounded; sign of `z` |
| At `a = 0, b = 1` | sigmoid GLU, `sigmoid(z) * u` | SwiGLU, `silu(z) * u` |
| At `z = 0` | `h = (1 + a)/2 * u` | `h = 0` |
| Sign of `h` | sign of `u` | sign of `z * u` |

## Gradients

With `s = sigmoid(b * z)` and `s' = s * (1 - s)` (zero where the clamp is
active):

```text
dh/dz = u * (q + z * (1 - a) * b * s')
dh/du = z * q
dh/da = u * z * (1 - s)
dh/db = u * (1 - a) * z^2 * s'
da/dtheta_a = a * (1 - a / 0.30)
db/dtheta_b = sigmoid(theta_b)
```

The scalar gradients are summed over every token and hidden channel of the
block in FP32 before the chain to `theta_a` and `theta_b` is applied.

## Parameters and layout

Each block learns two raw scalars, `theta_a` and `theta_b`, shared by all its
hidden channels and tokens. They reuse SD-PReLU's parameterization and depth
initialization: `a = 0.10`, and `b = exp(0.50 * layer / (layers - 1))`, with
`b = 1` for a single block. The scalar tensor stores 64 slots per block for the
existing 128-byte alignment; only its first two slots are active, and the
remaining slots stay zero.

The implementation uses llm.kittens' existing gated MLP width, `4C`, and three
matrix multiplications. The gate projection has no bias; the up and down
projections retain the trainer's existing biases. Compared with the pointwise
SD-PReLU MLP, each block adds `4C * C` gate weights. With d36, C=1280 and the
current GPT-2 vocabulary/position layout, that is **1,010,022,144 stored
parameters**, versus 774,092,544 for SD-PReLU.

SD-SwiGLU and SD-GLU share one parameter layout, so the checkpoint size check
cannot tell them apart. A checkpoint must be loaded with the flag it was trained
with: an SD-GLU checkpoint loaded with `-af sd-swiglu` is accepted and computes
a different function.

The native implementation supports forward, backward, both projection
gradients, both scalar gradients, accumulation and recomputation levels 0–2.
The activation has enum value 11 (`ACTIVATION_SDSWIGLU`); MoA's candidate list
does not include it. `sdswiglu`, `sd_swiglu` and case variants are accepted by
the native parser. The `train-sm120.sh` wrapper accepts
`--activation sd-swiglu`.

## Build and test in llm.kittens

Rebuild `train_gpt2cu` with the checkout's normal CUDA/Torch build environment,
then select `-af sd-swiglu`. A host-only capability check is:

```bash
./train_gpt2cu -e gpt2:d6 -af sd-swiglu -x 0
```

It reports `activation=sd-swiglu sd_swiglu_abi=2 sd_glu_abi=1`. `SD_SWIGLU_ABI`
is 2 for this multiplier; a consumer that pins `sd_swiglu_abi=1` is expecting a
different function and should not run against this build.

A BF16 CUDA test is provided as a separate target:

```bash
make test_sd_swiglu PRECISION=BF16
./test_sd_swiglu
```

The test compares native forward, both input gradients and both scalar gradients
with independent double-precision host references. It covers the sign and
magnitude of the multiplier, the SwiGLU limit, saturated tails, partial blocks,
accumulation and padding, and one buffer larger than the backward kernel's
1024-block grid cap, so the capped grid-stride reduction used at training shapes
is exercised. Explicit device buffers total about 30 MiB; it does not train a
model.

Verified on an RTX 5090 (SM120 build): `test_sd_swiglu` and `test_sd_glu` pass;
an 80-step `gpt2:d6` TinyStories run gives identical losses at recomputation
levels 0, 1 and 2; and after 300 steps both learned scalars have moved from
their initial values in every layer. Training quality and throughput at scale
are unmeasured.
