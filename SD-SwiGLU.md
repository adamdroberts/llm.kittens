# SD-SwiGLU

SD-SwiGLU uses the **positive multiplier** from SD-PReLU to gate a separate up
projection. Select it in the native llm.kittens trainer with `-af sd-swiglu`.

```text
z = W_gate x
u = W_up x
a = 0.30 * sigmoid(theta_a)
b = 0.50 + softplus(theta_b)
q = a + (1 - a) * sigmoid(b * z)
h = q * u
out = W_down h
```

There is no extra `z` factor in `q`. The multiplier lies in `[a, 1]`, so `h`
preserves the sign of `u`, with `a * abs(u) <= abs(h) <= abs(u)` in real
arithmetic. The leak is `a * u`. These bounds apply before the down projection;
`W_down` can mix signs. The native sigmoid clamps its argument to `[-20, 20]`
for numerical stability, and backward differentiates that clamp.

Each block learns two raw scalars, `theta_a` and `theta_b`, shared by all its
hidden channels and tokens. They reuse SD-PReLU's parameterization and depth
initialization: `a = 0.10`, and `b = exp(0.50 * layer / (layers - 1))`, with
`b = 1` for a single block. Both scalars receive gradients through the gate.
The scalar tensor stores 64 slots per block for the existing 128-byte alignment;
only its first two slots are active, and the remaining slots stay zero.

The implementation uses llm.kittens' existing gated MLP width, `4C`, and three
matrix multiplications. The gate projection has no bias; the up and down
projections retain the trainer's existing biases. Compared with its pointwise
SD-PReLU MLP, each block adds `4C * C` gate weights. With d36, C=1280 and the
current GPT-2 vocabulary/position layout, that is **1,010,022,144 stored
parameters**, versus 774,092,544 for SD-PReLU. This is a different model layout;
an existing SD-PReLU checkpoint cannot be resumed by changing its activation
flag.

The native implementation supports forward, backward, both projection
gradients, both scalar gradients, accumulation and recomputation levels 0–2.
The activation has its own enum value (10); existing activation IDs and MoA's
candidate list are preserved. `sdswiglu`, `sd_swiglu` and case variants are
accepted by the native parser. The `train-sm120.sh` wrapper accepts
`--activation sd-swiglu` after rebuilding its trainer.

## Build and test in llm.kittens

Rebuild `train_gpt2cu` with the checkout's normal CUDA/Torch build environment,
then select `-af sd-swiglu`. A host-only capability check is:

```bash
./train_gpt2cu -e gpt2:d6 -af sd-swiglu -x 0
```

It reports `activation=sd-swiglu sd_swiglu_abi=1`. A bounded BF16 CUDA test is
provided as a separate target:

```bash
make test_sd_swiglu PRECISION=BF16
./test_sd_swiglu
```

The test compares native forward, both input gradients and both scalar gradients
with independent double-precision host references. It covers signed and zero up
values, gate bounds, saturated tails, partial blocks, accumulation and padding.
Explicit device buffers total less than 0.4 MiB; it does not train a model.

The matching parly-llm feature build uses
`prepare-hansard-trainer.sh --sd-swiglu --padding-mask`. Its synthetic d6 tests
passed on RTX 5090 at recomputation levels 0, 1 and 2, including both learned
scalars, FP32 microbatch accumulation, a finite optimizer update and CPU
checkpoint loading. Checkpoints after the update were identical across all
three recomputation modes. Training quality and throughput are unmeasured.
