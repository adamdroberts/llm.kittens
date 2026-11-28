# MLP activations (`-af`)

The GPT-2 / GPT-3 trainer (`train_gpt2cu`) chooses its MLP nonlinearity at
launch with `-af <name>`. This page lists every mode, and documents in detail
the ones that are **not standard published activations**: `sd-prelu`,
`sd-glu`, `sd-swiglu`, `ensemble`, and `moa`.

Source of truth: [`llmc/activation_select.cuh`](../llmc/activation_select.cuh)
(enum, parser, dispatch), [`llmc/activations.cuh`](../llmc/activations.cuh)
(pointwise and parametric kernels), [`llmc/sd_glu.cuh`](../llmc/sd_glu.cuh),
[`llmc/sd_swiglu.cuh`](../llmc/sd_swiglu.cuh),
[`llmc/swiglu.cuh`](../llmc/swiglu.cuh), [`llmc/gelu.cuh`](../llmc/gelu.cuh),
and the MLP section of `gpt2_forward` / `gpt2_backward_and_reduce` in
[`train_gpt2.cu`](../train_gpt2.cu).

`train_llama3cu` does not take `-af`; it always uses SwiGLU.

## All modes

| `-af` value | Enum (`ActivationType`) | Shape | Standard? | Extra parameters per layer |
|---|---|---|---|---|
| `gelu` (default) | `ACTIVATION_GELU = 0` | pointwise | standard (tanh-approximate GELU) | none |
| `relu` | `ACTIVATION_RELU = 1` | pointwise | standard | none |
| `silu` | `ACTIVATION_SILU = 2` | pointwise | standard (SiLU / Swish) | none |
| `relu2` | `ACTIVATION_RELU2 = 3` | pointwise | standard (squared ReLU, `relu(x)^2`) | none |
| `swiglu` | `ACTIVATION_SWIGLU = 4` | gated | standard (`silu(gate) * up`) | gate projection `4C × C` |
| `geglu` | `ACTIVATION_GEGLU = 5` | gated | standard (`gelu(gate) * up`) | gate projection `4C × C` |
| `ensemble` | `ACTIVATION_ENSEMBLE = 6` | pointwise | **project-specific** | none |
| `moa` | `ACTIVATION_MOA = 7` | pointwise (mode) | **project-specific** | none |
| `prelu` | `ACTIVATION_PRELU = 8` | parametric | standard (PReLU, per-channel slope) | slope vector `4C` |
| `sd-prelu` | `ACTIVATION_SDPRELU = 9` | parametric | **project-specific** | 2 scalars (stored in a 64-slot block) |
| `sd-glu` | `ACTIVATION_SDGLU = 10` | gated + parametric | **project-specific** | gate projection `4C × C` + 2 scalars (64-slot block) |
| `sd-swiglu` | `ACTIVATION_SDSWIGLU = 11` | gated + parametric | **project-specific** | gate projection `4C × C` + 2 scalars (64-slot block) |

The parser is case-insensitive and accepts these aliases:
`swish` → `silu`, `relu_sq` / `relusq` → `relu2`, `sdprelu` / `dtsgprelu` →
`sd-prelu`, `sdglu` / `sd_glu` → `sd-glu`, `sdswiglu` / `sd_swiglu` →
`sd-swiglu`. An unknown name prints the usage text and exits.

## The three MLP shapes

`C` is the model width; the hidden width is always `4C`, so the down-projection
`fcprojw` (`4C → C`) is shared by every mode.

```mermaid
flowchart LR
    subgraph Pointwise["pointwise: gelu, relu, silu, relu2, ensemble, moa"]
        P0["ln2 output"] --> P1["fcw: C to 4C, bias"]
        P1 --> P2["activation, elementwise"]
        P2 --> P3["fcprojw: 4C to C, bias"]
    end
    subgraph Parametric["parametric: prelu, sd-prelu"]
        Q0["ln2 output"] --> Q1["fcw: C to 4C, bias"]
        Q1 --> Q2["activation with learned fcpreluw"]
        Q2 --> Q3["fcprojw: 4C to C, bias"]
    end
    subgraph Gated["gated: swiglu, geglu, sd-glu, sd-swiglu"]
        G0["ln2 output"] --> G1["fcw up: C to 4C, bias"]
        G0 --> G2["fcgatew gate: C to 4C, no bias"]
        G2 --> G3["gate function"]
        G1 --> G4["multiply"]
        G3 --> G4
        G4 --> G5["fcprojw: 4C to C, bias"]
    end
```

## Project-specific activations

### `sd-prelu` — Semantic-gated, Depth-tempered PReLU

Design rationale: [`../DTSG-PReLU.md`](../DTSG-PReLU.md).

```text
a   = 0.30 * sigmoid(theta_a)          a in [0, 0.30)
b   = 0.50 + softplus(theta_b)         b in (0.50, inf)
phi(x) = x * (a + (1 - a) * sigmoid(b * x))
```

- A smooth bridge between two standard activations: as `b → ∞` it approaches
  PReLU `max(x, a*x)`; at `a = 0, b = 1` it is SiLU.
- `a` sets how much negative input survives; `b` sets how sharply the gate
  switches.
- **Learned parameters:** two raw scalars per layer, `theta_a` and `theta_b`,
  shared by every hidden channel and token of that layer.
- **Initialization** (random-init path in `train_gpt2.cu`, used when the
  model is built from a descriptor): `a = 0.10` in every layer; `b` is
  *depth-tempered*,
  `b_l = 1.0 * exp(0.50 * l / (L - 1))` for layer `l` of `L`
  (`b = 1.0` when `L = 1`), so deeper layers start with sharper gates.
- **Numerics:** the sigmoid argument is clamped to `[-20, 20]`.
- **Kernels** (plain CUDA, in `activations.cuh`): `act_sdprelu_forward`,
  `act_sdprelu_backward_input`, `act_sdprelu_param_grad_accum` (an fp32
  reduction of `d/da`, `d/db` followed by the chain to `theta`).

Constants in `activation_select.cuh`:

| Constant | Value | Meaning |
|---|---|---|
| `SDPRELU_ALPHA_MAX` | `0.30` | upper bound of `a` |
| `SDPRELU_BETA_MIN` | `0.50` | lower bound of `b` |
| `SDPRELU_ALPHA_INIT` | `0.10` | initial `a` |
| `SDPRELU_BETA_INIT` | `1.00` | initial `b` at layer 0 |
| `SDPRELU_DEPTH_RHO` | `0.50` | depth-tempering exponent |
| `SDPRELU_NUM_PARAMS` | `2` | active scalars per layer |
| `SDPRELU_PARAMS_PER_LAYER` | `64` | stored slots per layer |

Each layer stores 64 slots because every per-layer parameter slice must stay
128-byte aligned (64 bf16 values = 128 bytes). Only slots 0 and 1 are active;
slots 2–63 are initialized to zero and always receive a zero gradient.

### `sd-glu` — sigmoid GLU gate with a learned floor

Design note: [`../SD-GLU.md`](../SD-GLU.md).

```text
z = W_gate x            (fcgatew, no bias)
u = W_up x + b_up       (fcw, fcb)
q = a + (1 - a) * sigmoid(b * z)
h = q * u
out = W_down h + b_down (fcprojw, fcprojb)
```

- `a` and `b` are the same two bounded, depth-initialized scalars as
  `sd-prelu`, stored in the same 64-slot block.
- The multiplier is the gate `q` alone, as in the sigmoid GLU
  (`sigmoid(gate) * up`): there is no `z` factor. `q` lies in `[a, 1]`, so `h`
  keeps the sign of `u` and `a*|u| <= |h| <= |u|`.
- Both scalars receive gradients through the gate.
- **Kernels** (plain CUDA, in `sd_glu.cuh`): `sdglu_forward`,
  `sdglu_backward` (writes `dgate`, `dup`, and the two scalar gradients).
- `SD_GLU_ABI = 1`.

### `sd-swiglu` — SD-PReLU of the gate, times a separate up projection

Design note: [`../SD-SwiGLU.md`](../SD-SwiGLU.md).

```text
z = W_gate x            (fcgatew, no bias)
u = W_up x + b_up       (fcw, fcb)
q = a + (1 - a) * sigmoid(b * z)
m = z * q               (= sd-prelu(z))
h = m * u
out = W_down h + b_down (fcprojw, fcprojb)
```

- `a` and `b` are the same two bounded, depth-initialized scalars as
  `sd-prelu`, stored in the same 64-slot block.
- The multiplier is `m = z * (a + (1 - a) * sigmoid(b * z))`, the SD-PReLU
  function of the gate pre-activation. At `a = 0, b = 1` it is `silu(z)`, so
  the unit is SwiGLU.
- `m` takes the sign of `z` and is unbounded, so `h` can flip the sign of `u`
  and exceed it in magnitude; `|m| <= |z|`. `a` is the slope of `m` for very
  negative `z` (`m ≈ a*z`).
- Both scalars receive gradients through the multiplier.
- **Kernels** (plain CUDA, in `sd_swiglu.cuh`): `sdswiglu_forward`,
  `sdswiglu_backward` (writes `dgate`, `dup`, and the two scalar gradients).
  They build on the gate and the scalar-gradient finalizer in `sd_glu.cuh`.
- `SD_SWIGLU_ABI = 2`. A dry run prints both ABI values:

  ```bash
  ./train_gpt2cu -e gpt2:d6 -af sd-swiglu -x 0
  # ... GPT dry run: activation=sd-swiglu sd_swiglu_abi=2 sd_glu_abi=1
  ```

`sd-glu` and `sd-swiglu` side by side:

| | `sd-glu` | `sd-swiglu` |
|---|---|---|
| Multiplier on `u` | `q` | `z * q` |
| Range of the multiplier | `[a, 1]` | unbounded; sign of `z` |
| At `a = 0, b = 1` | sigmoid GLU, `sigmoid(z) * u` | SwiGLU, `silu(z) * u` |
| At `z = 0` | `h = (1 + a)/2 * u` | `h = 0` |
| Sign of `h` | sign of `u` | sign of `z * u` |
| Parameter layout | identical | identical |

### `ensemble` — mean of three activations

```text
out = (gelu(x) + relu(x) + silu(x)) / 3
```

One fused kernel pair in `activation_select.cuh` (`ensemble_forward`,
`ensemble_backward_inplace`); the derivative is the mean of the three
derivatives. No extra parameters and no extra scratch. The GELU term is
bit-identical to `gelu.cuh`.

### `moa` — Mixture of Activations

`moa` is a training *mode*, not a function. Every `-ak <K>` steps (default 50)
the trainer:

1. loads the next training batch;
2. runs a forward + loss on that batch once per candidate — `gelu`, `relu`,
   `silu`, `relu2` (`MOA_CANDIDATES`);
3. commits the candidate with the lowest loss as `model.active_activation`
   until the next probe, and prints
   `MoA step <n>: selected <name> (probe loss <x>)`;
4. reuses the probed batch as micro-step 0 of that training step.

```mermaid
flowchart TD
    S["training step"] --> C{"step is a multiple of K?"}
    C -->|no| T["train with current active_activation"]
    C -->|yes| L["load next batch"]
    L --> P["forward + loss with gelu, relu, silu, relu2"]
    P --> B["active_activation = lowest loss"]
    B --> T
    T --> S
```

Only the four weight-preserving pointwise candidates are mixed, so `moa`
allocates no gate projection and no parametric tensor: the model has the same
parameters and layout as a plain pointwise run. `prelu`, `sd-prelu` and the
gated modes are never candidates. `-ak` values below 1 are treated as 1.

## Parameter layout and checkpoints

`train_gpt2.cu` holds 18 parameter tensors (`NUM_PARAMETER_TENSORS`). Two exist
only for some modes and are zero-sized otherwise:

| Index | Tensor | Size | Allocated for | Weight decay |
|---|---|---|---|---|
| 14 | `fcgatew` | `L × 4C × C` | `swiglu`, `geglu`, `sd-glu`, `sd-swiglu` | yes |
| 15 | `fcpreluw` | `L × 4C` | `prelu` (per-channel slope, init `0.25`) | no |
| 15 | `fcpreluw` | `L × 64` | `sd-prelu`, `sd-glu`, `sd-swiglu` (`[theta_a, theta_b]` + padding) | no |

Consequences:

- **The activation is not stored in the checkpoint header.** Loading or
  resuming a `.bin` requires the same `-af` that wrote it; the loader checks
  the payload size against the tensor sizes implied by `-af`.
- Gated modes are larger models. Per layer they add `4C × C` gate weights; at
  `d36`, `C = 1280` that is 1,010,022,144 stored parameters for `sd-glu` or
  `sd-swiglu` versus 774,092,544 for `sd-prelu` (figures from `SD-GLU.md`).
- A checkpoint cannot be moved between layouts by changing the flag
  (for example `sd-prelu` → `sd-swiglu`).
- `sd-glu` and `sd-swiglu` share one layout, so the size check cannot tell
  them apart: the loader accepts either flag for either checkpoint, but the
  two compute different functions. Always load with the flag the checkpoint
  was trained with.
- `moa`, `ensemble`, `gelu`, `relu`, `silu` and `relu2` all share one layout,
  so their checkpoints are interchangeable.
- [`sample_gpt2.py`](../sample_gpt2.py) loads the standard pointwise layout
  into `train_gpt2.GPT`; it does not read `fcgatew` or `fcpreluw`.

## Interaction with other flags

| Flag | Interaction |
|---|---|
| `-ge` (GELU fusion) | Applies only while the active activation is `gelu`. Every other mode runs the matmul and the activation as separate kernels. |
| `-r` (recompute) | All modes support `0`, `1`, `2`. Gated modes always recompute the gate pre-activation in backward (it is single-buffered). |
| `-z` / multi-GPU | Gate, slope and SD scalar gradients are reduced across ranks alongside the other per-layer gradients. |
| `-x 0` (dry run) | Validates the checkpoint payload for the chosen `-af` and prints `activation=<name> sd_swiglu_abi=<n> sd_glu_abi=<n>`. |

## Kernel stack per GPU target

Every activation kernel on this page is a plain CUDA elementwise kernel and is
identical on `SM90`, `SM100`, `SM103` and `SM120`. The one exception is `gelu`
with `-ge 1`, where the activation runs inside the GEMM epilogue
(TK on SM90 and SM120 pure-TK, cuBLASLt on SM120 default). See
[gpu-targets.md](gpu-targets.md).

## Running

Directly:

```bash
./train_gpt2cu -i <train.bin> -j <val.bin> -e d12 -af sd-prelu
./train_gpt2cu -i <train.bin> -j <val.bin> -e d12 -af moa -ak 25
```

Through the SM120 TinyStories wrapper [`../train-sm120.sh`](../train-sm120.sh):

```bash
./train-sm120.sh --activation sd-swiglu
./train-sm120.sh --activation sd-glu
./train-sm120.sh --activation moa --moa-interval 25
```

The wrapper lower-cases the name, validates it against the twelve modes, and
forwards `-af` (plus `-ak` for `moa`).

## Tests and benches

| Target | Covers |
|---|---|
| `make test_sd_glu` → `./test_sd_glu` | SD-GLU forward, `dgate`, `dup`, and both scalar gradients against double-precision host references: signed and zero `up`, gate bounds, saturated tails, partial blocks, accumulation, padding. Under 0.4 MiB of device memory. |
| `make test_sd_swiglu` → `./test_sd_swiglu` | SD-SwiGLU forward, `dgate`, `dup`, and both scalar gradients against double-precision host references: sign and magnitude of the `z`-factor multiplier, the SwiGLU limit (`a ≈ 0`, `b ≈ 1`), saturated tails, partial blocks, accumulation, padding, and one size above the backward kernel's 1024-block grid cap. About 30 MiB of device memory. |
| `make test_swiglu` → `./test_swiglu` | SwiGLU forward and backward |
| `make test_gelu` → `./test_gelu` | GELU forward and backward |
| `make bench_prelu DEVICE_ARCH=SM120` → `./bench_prelu` | PReLU forward throughput: the `activations.cuh` kernel against two ThunderKittens elementwise variants |

`relu`, `silu`, `relu2`, `ensemble`, `prelu`, `sd-prelu` and `moa` have no
dedicated smoke target.

## Not an activation: MHC

[`llmc/mhc.cuh`](../llmc/mhc.cuh) implements the Manifold-Constrained
Hyper-Connection residual mix
(`y = sqrt(1 - beta^2) * residual + beta * delta`, `beta = sigmoid(beta_logit)`
per channel). It replaces a residual add rather than an activation, has its own
smoke target (`make test_mhc`), and is not wired into either trainer. See
[kernel-reference.md](kernel-reference.md#extension-kernels-not-wired-into-a-trainer).
