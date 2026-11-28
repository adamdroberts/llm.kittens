# GPU targets and kernel mix

Exactly which implementation runs for every operator, per GPU build target.
"Kernel mix" means the combination of kernel stacks a binary ends up with:

- **TK** — ThunderKittens tile kernels in [`llmc/tk/`](../llmc/tk/)
- **cuBLASLt** — `cublasLtMatmul` with epilogues
- **cuBLAS** — `cublasGemmEx`
- **CUDA** — hand-written `__global__` kernels in [`llmc/*.cuh`](../llmc/)
- **CUDA runtime** — `cudaMemsetAsync` / `cudaMemcpyAsync`
- **LibTorch** — Torch C++ tensor ops over trainer-owned memory
  ([`llmc/libtorch_memory.cpp`](../llmc/libtorch_memory.cpp))

The mix is decided at **compile time** by `DEVICE_ARCH` and a small set of
Makefile variables. Nothing is selected by probing the GPU at runtime; a few
paths additionally gate on tensor shape at runtime (noted per row).

Related pages: [kernel-reference.md](kernel-reference.md) for signatures and
shape constraints, [build-and-run.md](build-and-run.md) for the toolchain,
[sm120-rtx5090-baseline.md](sm120-rtx5090-baseline.md) for recorded RTX 5090
timings, [activations.md](activations.md) for the `-af` activation modes.

## Targets

`DEVICE_ARCH` is a `make` variable ([`Makefile`](../Makefile)). It sets one
ThunderKittens architecture macro and one `-gencode` pair.

| `DEVICE_ARCH` | Macro | `-gencode` | Hardware | Role |
|---|---|---|---|---|
| `SM90` (default) | `KITTENS_SM90` | `compute_90a` / `sm_90a` | H100 | Optimized TK target (WGMMA + TMA) |
| `SM100` | `KITTENS_SM100` | `compute_100a` / `sm_100a` | Datacenter Blackwell (B200/GB200 class) | Correctness build |
| `SM103` | `KITTENS_SM103` | `compute_103a` / `sm_103a` | Datacenter Blackwell (B200/GB200 class) | Correctness build |
| `SM120` | `KITTENS_SM120` | `compute_120a` / `sm_120a` | RTX 50-series (tuned on RTX 5090) | Optimized mixed-stack target |

[`llmc/tk/tk_common.cuh`](../llmc/tk/tk_common.cuh) fails the build with
`#error` if none of the four macros is defined. Every target is BF16-only
(`-DENABLE_BF16`), C++20, and includes `$(TK_ROOT)/include` and
`$(TK_ROOT)/prototype`.

`SM120` has two GEMM variants, selected by `SM120_USE_CUBLASLT_GEMM`:

| Variant | Build | GEMM stack |
|---|---|---|
| SM120 default | `make train_gpt2cu DEVICE_ARCH=SM120` | cuBLASLt + cuBLAS |
| SM120 pure-TK | `make train_gpt2cu DEVICE_ARCH=SM120 SM120_USE_CUBLASLT_GEMM=0` | TK (`gemm_sm120.cuh`) |

## Dispatch at a glance

```mermaid
flowchart TD
    A["make DEVICE_ARCH=..."] --> B{DEVICE_ARCH}
    B -->|SM90| H[KITTENS_SM90]
    B -->|"SM100 / SM103"| D["KITTENS_SM100 / KITTENS_SM103"]
    B -->|SM120| R[KITTENS_SM120]

    H --> H1["GEMM: TK WGMMA gemm_h100"]
    H --> H2["Attention: TK attention_h100"]
    H --> H3["LayerNorm fwd: TK layernorm_tk"]
    H --> H4["RoPE + GQA: TK rope_tk, attention_gqa_h100"]

    D --> D1["GEMM: CUDA correctness kernels"]
    D --> D2["Attention: CUDA recompute kernels"]
    D --> D3["LayerNorm, RoPE, GQA: CUDA"]

    R --> RG{SM120_USE_CUBLASLT_GEMM}
    RG -->|"1 (default)"| R1["GEMM: cuBLASLt epilogues + cuBLAS GemmEx"]
    RG -->|"0"| R2["GEMM: TK gemm_sm120 warp-scope MMA"]
    R --> R3["Attention: TK attention_sm120 packed QKV"]
    R --> R4["LayerNorm: CUDA"]
    R --> R5["Residual-gradient zero: LibTorch C++"]

    H --> X["Everything else: CUDA, same source on every target"]
    D --> X
    R --> X
```

## GPT-2 / GPT-3 trainer (`train_gpt2cu`)

Rows follow the order operators fire in one training step
(`gpt2_forward` → `gpt2_backward_and_reduce` → `gpt2_update` in
[`train_gpt2.cu`](../train_gpt2.cu)).

### Kernel mix matrix

| Operator | SM90 (H100) | SM100 / SM103 | SM120 default | SM120 pure-TK |
|---|---|---|---|---|
| Token + position embedding fwd/bwd | CUDA | CUDA | CUDA | CUDA |
| LayerNorm forward | **TK** `layernorm_tk` | CUDA | CUDA | CUDA |
| Fused residual + LayerNorm forward | **TK** `layernorm_tk` | CUDA | CUDA | CUDA |
| QKV / attn-proj / MLP-down / LM-head matmul forward | **TK** `gemm_h100` + CUDA `add_bias` | CUDA `matmul_forward_cuda_kernel` | **cuBLASLt** (`BIAS` epilogue) | **TK** `gemm_sm120` (bias fused in kernel) |
| MLP up-projection + GELU | **TK** GEMM + CUDA bias + CUDA GELU; `-ge 1` uses the TK bias+GELU epilogue | CUDA matmul + CUDA GELU | **cuBLASLt** `GELU_AUX_BIAS` epilogue | **TK** `*_nt_bias_gelu` epilogue |
| Attention forward | CUDA permute → **TK** `attention_h100` → CUDA unpermute | CUDA `attention_forward_cuda_kernel` | **TK** `attention_sm120` packed-QKV | **TK** `attention_sm120` packed-QKV |
| Cross-entropy + softmax + dlogits | CUDA (256-thread block) | CUDA (256-thread block) | CUDA two-pass (1024-thread block) | CUDA two-pass (1024-thread block) |
| Gradient zero (once per step) | CUDA runtime | CUDA runtime | CUDA runtime | CUDA runtime |
| Residual-gradient zero (every micro-step) | CUDA runtime | CUDA runtime | **LibTorch** `zero_()` | **LibTorch** `zero_()` |
| Matmul backward, dInput | **TK** `A*B` | CUDA `matmul_backward_dinp_kernel` | **cuBLASLt**; `DGELU` epilogue on MLP-down; **cuBLAS** for `OC >= 8192` | **TK** `A*B`; dGELU fused on MLP-down |
| Matmul backward, dWeight | **TK** `A^T*B` | CUDA `matmul_backward_dweight_kernel` | **cuBLAS** `cublasGemmEx` (cuBLASLt for other shapes) | **TK** `A^T*B`, 8-way split-K + CUDA reduce |
| Matmul backward, dBias | CUDA | CUDA | CUDA (512-thread block) | CUDA (512-thread block) |
| GELU backward | CUDA | CUDA | inside the cuBLASLt `DGELU` epilogue | inside the TK dGELU GEMM |
| Attention backward | **TK** `attention_h100` (CUDA glue) | CUDA recompute kernels | CUDA prep kernel → **TK** packed-QKV backward | CUDA prep kernel → **TK** packed-QKV backward |
| LayerNorm backward | CUDA (`kittens::warp::sum` reductions) | CUDA | CUDA | CUDA |
| Gradient norm | CUDA | CUDA | CUDA | CUDA |
| AdamW | CUDA, FP32 master weights on | CUDA, FP32 master weights on | CUDA, FP32 master weights off | CUDA, FP32 master weights off |
| Multi-GPU reduce | NCCL when built with `MULTI_GPU` | NCCL when built with `MULTI_GPU` | NCCL when built with `MULTI_GPU` | NCCL when built with `MULTI_GPU` |

Non-GELU activations (`-af relu`, `silu`, `prelu`, `sd-prelu`, `swiglu`, …)
are plain CUDA elementwise kernels on **every** target and never use a GEMM
epilogue; see [activations.md](activations.md).

### SM90 — H100

Source of truth: `#if defined(KITTENS_SM90)` blocks in
[`llmc/matmul.cuh`](../llmc/matmul.cuh), [`llmc/attention.cuh`](../llmc/attention.cuh),
[`llmc/layernorm.cuh`](../llmc/layernorm.cuh).

| Stack | Operators |
|---|---|
| TK | GEMM forward / dInput / dWeight ([`tk/gemm_h100.cuh`](../llmc/tk/gemm_h100.cuh)); MHA forward + backward ([`tk/attention_h100.cuh`](../llmc/tk/attention_h100.cuh)); LayerNorm forward + fused-residual forward ([`tk/layernorm_tk.cuh`](../llmc/tk/layernorm_tk.cuh)) |
| CUDA | embedding, bias add, bias gradient, GELU, QKV permute/unpermute, LayerNorm backward, classifier, gradient norm, AdamW |
| CUDA runtime | gradient and residual-gradient zeroing |
| cuBLAS / cuBLASLt / LibTorch | not linked |

Runtime shape gates:

- **GEMM** uses TK when `B*T % 128 == 0`, `C % 64 == 0`, `OC % 128 == 0`.
  `OC % 256 == 0` selects `matmul_default_*`; otherwise `matmul_small_n_*`
  (the GPT-2 LM head, `OC = 50304`). Forward `assert`s the constraints.
  Backward shapes that fail them use the slow CUDA dInput / dWeight kernels.
- **dWeight** writes straight into the gradient tensor on the first micro-step.
  On later micro-steps the TK product lands in `matmul_scratch` and a CUDA add
  kernel accumulates it.
- **Attention forward** runs TK directly when `T % 192 == 0`; other lengths are
  padded into scratch, run through TK at the padded length, and unpadded.
- **Attention backward** uses TK when `head_dim` is 64 or 128 and
  `T % 256 == 0`; other shapes use the CUDA recompute kernels
  (`attention_backward_dq_kernel`, `attention_backward_dk_dv_kernel`).
- **LayerNorm forward** uses TK for `C` in `{768, 1024, 1280, 1600, 2048, 4096}`;
  other widths use the CUDA kernel.
- **GELU fusion** is off unless `-ge 1` is passed. Backward dGELU is never
  fused on SM90.

### SM100 / SM103 — datacenter Blackwell

Neither `KITTENS_SM100` nor `KITTENS_SM103` enables a TK GEMM, attention,
LayerNorm, RoPE, or GQA wrapper, so `LLMK_USE_TK_GEMM`, `LLMK_USE_TK_MHA`,
`LLMK_USE_TK_MHA_BWD`, `LLMK_USE_TK_LAYERNORM`, `LLMK_USE_TK_ROPE` and
`LLMK_USE_TK_GQA` are all `0`. The two targets compile the same source and
differ only in `-gencode`.

| Stack | Operators |
|---|---|
| TK | none in the GPT-2 trainer (TK headers are still included for types) |
| CUDA | everything: `matmul_forward_cuda_kernel`, `matmul_forward_gelu_cuda_kernel`, `matmul_backward_dinp_kernel`, `matmul_backward_dweight_kernel`, `attention_forward_cuda_kernel`, the attention recompute backward kernels, LayerNorm, GELU, classifier, AdamW |
| CUDA runtime | gradient and residual-gradient zeroing |
| cuBLAS / cuBLASLt / LibTorch | not linked |

These GEMM and attention kernels are per-element correctness loops, not tuned
kernels. `-ge 1` has no effect here: `matmul_forward_gelu_supported()` returns
false, so the trainer always calls the matmul and GELU separately.

### SM120 default — RTX 50-series, cuBLASLt GEMM

Build:

```bash
make train_gpt2cu DEVICE_ARCH=SM120
```

Effective Makefile defaults: `SM120_USE_CUBLASLT_GEMM=1`,
`SM120_FAST_TRAINER=1`, `SM120_USE_LIBTORCH_DRESIDUAL_ZERO=1`,
`SM120_USE_LIBTORCH_GRAD_ZERO=0`, `SM120_USE_CUDA_KERNEL_GRAD_ZERO=0`.

| Stack | Operators |
|---|---|
| cuBLASLt | all forward matmuls; dInput matmuls; LM-head dWeight |
| cuBLAS | dWeight for the four block matmuls; LM-head dInput |
| TK | attention forward + backward ([`tk/attention_sm120.cuh`](../llmc/tk/attention_sm120.cuh)) |
| CUDA | embedding, LayerNorm fwd/bwd, bias gradient, attention backward prep, classifier, gradient norm, AdamW, non-GELU activations |
| LibTorch | residual-gradient zero (`at::Tensor::zero_()` on a `from_blob` view) |
| CUDA runtime | gradient zero (`cudaMemsetAsync`) |

Linked libraries: `-lcublasLt -lcublas`, plus
`-ltorch -ltorch_cpu -ltorch_cuda -lc10 -lc10_cuda` and
`build/libtorch_memory.o`. **The build needs a Python with PyTorch
importable** (`PYTHON_BIN`, default `python3`): the Makefile asks
`torch.utils.cpp_extension` for include and library paths.

GEMM routing in [`llmc/matmul.cuh`](../llmc/matmul.cuh), for GPT-2 `d12`
(`C = 768`, padded vocab `50304`):

| Matmul | `C → OC` | Forward | dInput | dWeight |
|---|---|---|---|---|
| QKV | `768 → 2304` | cuBLASLt `BIAS` | cuBLASLt | cuBLAS `cublasGemmEx` |
| Attention projection | `768 → 768` | cuBLASLt `BIAS` | cuBLASLt | cuBLAS `cublasGemmEx` |
| MLP up (`fc`) | `768 → 3072` | cuBLASLt `GELU_AUX_BIAS` | cuBLASLt | cuBLAS `cublasGemmEx` |
| MLP down (`fcproj`) | `3072 → 768` | cuBLASLt `BIAS` | cuBLASLt `DGELU` | cuBLAS `cublasGemmEx` |
| LM head | `768 → 50304` | cuBLASLt (no epilogue) | cuBLAS `cublasGemmEx` | cuBLASLt |

The rules behind that table:

- **Forward** always uses `llmk::cublaslt_sm120::matmul`. The epilogue is
  `BIAS` when a bias is passed, `GELU_AUX_BIAS` for `matmul_forward_gelu`, and
  `DEFAULT` otherwise.
- **dInput** uses cuBLAS when `OC >= 8192` and dGELU is not fused; otherwise
  cuBLASLt, with the `DGELU` epilogue when dGELU is fused.
- **dWeight** uses cuBLAS when `OC < 8192` and `C` is `768` or `3072`;
  otherwise cuBLASLt. The width test is literal, so GPT-2 sizes other than
  `d12` route their block dWeight matmuls through cuBLASLt.
- Compute type is `CUBLAS_COMPUTE_32F` over `CUDA_R_16BF` matrices. cuBLASLt
  picks, from up to 8 heuristic results, the algorithm with the fewest waves.
  The workspace is 128 MiB (`LLMK_SM120_CUBLASLT_WORKSPACE_MB`).
- GELU fusion (`-ge`) defaults to `1` and applies only to `-af gelu`.

Attention uses the packed-QKV fast path
(`LLMK_GPT2_USE_SM120_PACKED_QKV_ATTENTION`): the QKV matmul writes straight
into the saved activation slot, `attention_forward_packed_qkv` reads packed
Q/K/V and writes `(B, T, C)`, and `attention_backward_packed_qkv` writes packed
gradients. No permute/unpermute kernels run. Forward tiles are 32 rows,
backward tiles 16 rows; `T` must be a multiple of 32. Head dims 64 and 128 are
supported in both directions. `train_gpt2.cu` refuses to compile for SM120
without TK attention (`#error`).

`SM120_FAST_TRAINER=1` also defines `LLMK_SM120_DPREP_WARPS=3`,
`LLMK_SM120_MEMORY_BLOCK_SIZE=1024`, and
`LLMK_SM120_LAYERNORM_BWD_BLOCKS_PER_SM=1`.

### SM120 pure-TK

Build:

```bash
make train_gpt2cu DEVICE_ARCH=SM120 SM120_USE_CUBLASLT_GEMM=0
```

Everything outside GEMM matches the SM120 default, including the LibTorch
residual-gradient zero (it follows `SM120_FAST_TRAINER`, not the GEMM flag).
cuBLAS and cuBLASLt are not linked.

GEMM goes through [`tk/gemm_sm120.cuh`](../llmc/tk/gemm_sm120.cuh) — warp-scope
`mma.sync` with `cp.async` loads (no WGMMA, no TMA). Tile choice per call:

| Condition (first match wins) | Forward alias family | Tile (M×N) |
|---|---|---|
| `N >= 8192` and `N % 128 == 0` | `matmul_huge_n_*` | 128×128 |
| `N % 96 == 0` (`LLMK_SM120_FORWARD_N96=1`) | `matmul_n96_*` | 128×96 |
| `M % 256 == 0` and `N % 64 == 0` | `matmul_wide_*` | 256×64 |
| `N % 256 == 0` | `matmul_default_*` | 128×64 |
| otherwise (`N % 128 == 0`) | `matmul_small_n_*` | 128×64 |

- Bias is added inside the GEMM kernel (`*_nt_bias`, `LLMK_SM120_FUSE_BIAS=1`).
- MLP up-projection uses `*_nt_bias_gelu` (`LLMK_SM120_FUSE_GELU=1`, `-ge 1`).
- dInput uses the same families without the 96-wide tile
  (`LLMK_SM120_BACKWARD_N96=0`); MLP-down dInput fuses dGELU
  (`LLMK_SM120_FUSE_DGELU=1`).
- dWeight runs as up to 8 split-K partial GEMMs on separate non-blocking
  streams (`LLMK_SM120_DWEIGHT_SPLIT_K=8`,
  `LLMK_SM120_DWEIGHT_SPLIT_K_STREAMS=1`), reduced by the CUDA kernel
  `matmul_reduce_bf16_partials_kernel`.

## Llama-3 trainer (`train_llama3cu`)

| Operator | SM90 (H100) | SM100 / SM103 | SM120 |
|---|---|---|---|
| Token embedding | CUDA | CUDA | CUDA |
| RMSNorm forward | **TK** `rmsnorm_tk` | **TK** `rmsnorm_tk` | **TK** `rmsnorm_tk` |
| RMSNorm backward | CUDA | CUDA | CUDA |
| Matmuls (QKV, attn-proj, gate, up, down, LM head) | **TK** `gemm_h100` | CUDA correctness kernels | see the note below |
| RoPE | **TK** `rope_tk` | CUDA `rope_cuda_kernel` | CUDA `rope_cuda_kernel` |
| GQA attention forward / backward | **TK** `attention_gqa_h100` for supported shapes | CUDA baseline | CUDA baseline |
| SwiGLU | CUDA | CUDA | CUDA |
| Classifier, gradient norm, AdamW | CUDA | CUDA | CUDA |

RMSNorm is the one TK wrapper compiled on every target
([`llmc/rmsnorm.cuh`](../llmc/rmsnorm.cuh) includes
[`tk/rmsnorm_tk.cuh`](../llmc/tk/rmsnorm_tk.cuh) unconditionally); it covers
`C` in `{768, 1024, 1280, 1600, 2048, 4096}` and falls back to CUDA otherwise.

**SM120 note.** `train_llama3.cu` shares [`llmc/matmul.cuh`](../llmc/matmul.cuh)
but does not call `llmk::cublaslt_sm120::init()`; only `train_gpt2.cu`, the
matmul benches, and `test_matmul` do. With the SM120 default
(`SM120_USE_CUBLASLT_GEMM=1`) the cuBLASLt handle is therefore never created
for the Llama trainer. Build the Llama trainer for SM120 with
`SM120_USE_CUBLASLT_GEMM=0` so its matmuls dispatch to the TK SM120 GEMM
(shapes must satisfy the `gemm_sm120` tile constraints). This note comes from
reading the source; the Llama trainer has no recorded SM120 run.

## Build variables that change the mix

| Make variable | Default | Defines | Effect |
|---|---|---|---|
| `DEVICE_ARCH` | `SM90` | `KITTENS_SM90` / `SM100` / `SM103` / `SM120` | Selects the column in the tables above |
| `SM120_USE_CUBLASLT_GEMM` | `1` | `LLMK_SM120_USE_CUBLASLT_GEMM` | cuBLASLt/cuBLAS GEMM instead of TK GEMM; links `-lcublasLt -lcublas` |
| `SM120_FAST_TRAINER` | `1` | `LLMK_SM120_DPREP_WARPS=3`, `LLMK_SM120_MEMORY_BLOCK_SIZE=1024`, `LLMK_SM120_LAYERNORM_BWD_BLOCKS_PER_SM=1` | Tuned launch geometry; also the default for the LibTorch residual-gradient zero |
| `SM120_USE_LIBTORCH_DRESIDUAL_ZERO` | `$(SM120_FAST_TRAINER)` | `LLMK_SM120_USE_LIBTORCH_DRESIDUAL_ZERO`, `LLMK_SM120_USE_LIBTORCH_MEMORY` | Residual-gradient zero through LibTorch; links LibTorch |
| `SM120_USE_LIBTORCH_MEMORY` | `0` | — | Default for `SM120_USE_LIBTORCH_GRAD_ZERO` |
| `SM120_USE_LIBTORCH_GRAD_ZERO` | `$(SM120_USE_LIBTORCH_MEMORY)` | `LLMK_SM120_USE_LIBTORCH_GRAD_ZERO`, `LLMK_SM120_USE_LIBTORCH_MEMORY` | Parameter-gradient zero through LibTorch |
| `SM120_USE_CUDA_KERNEL_GRAD_ZERO` | `0` | `LLMK_SM120_USE_CUDA_KERNEL_GRAD_ZERO` | Parameter-gradient zero through the CUDA kernel `memory_zero_floatx` |
| `PYTHON_BIN` | `python3` | — | Python used to locate LibTorch headers and libraries |
| `EXTRA_NVCC_FLAGS` | empty | anything | Pass any `-DLLMK_*` knob below |

The `SM120_*` variables are read only when `DEVICE_ARCH=SM120`.

Macro-only knobs (pass with `EXTRA_NVCC_FLAGS="-D..."`):

| Macro | Target | Effect |
|---|---|---|
| `LLMK_DISABLE_TK_GEMM` | SM90, SM120 pure-TK | Compile out TK GEMM; matmuls use the CUDA correctness kernels |
| `LLMK_DISABLE_TK_MHA` | SM90 | Compile out TK attention; use the CUDA kernels. On SM120 this trips the trainer `#error` |
| `LLMK_DISABLE_TK_MHA_BWD` | SM90, SM120 | Keep TK forward, use CUDA recompute backward; on SM120 this also disables the packed-QKV path |
| `LLMK_SM120_ATOMIC_DQ` | SM120 | TK backward with a float dQ accumulator and the permuted layout; disables the packed-QKV path |
| `LLMK_SM120_CACHE_CUBLASLT_PLANS` | SM120 default | Cache cuBLASLt descriptors, layouts and algorithm per shape instead of building them per call |
| `LLMK_SM120_CUBLASLT_HEURISTIC_INDEX=<n>` / `LLMK_SM120_CUBLASLT_SELECT_MAX_WAVES` | SM120 default | Override the cuBLASLt algorithm choice |
| `LLMK_SM120_USE_TK_FUSED_DGELU_DINP` | SM120 default | Route the fused-dGELU MLP-down dInput through TK instead of cuBLASLt |
| `LLMK_SM120_USE_CUBLAS_DINP_QKV` / `_ATTPROJ` / `_FC` / `_FCPROJ` | SM120 default | Route that dInput shape through cuBLAS instead of cuBLASLt |
| `LLMK_SM120_DISABLE_CUBLAS_BACKWARD_GEMM` | SM120 default | Send every backward GEMM through cuBLASLt |
| `LLMK_SM120_USE_CUDA_KERNEL_DRESIDUAL_ZERO` | SM120 | Residual-gradient zero through `memory_zero_floatx` (when the LibTorch route is off) |
| `LLMK_SM120_PRECOMPUTE_GRAD_SCALE_ADAMW` / `LLMK_SM120_DEVICE_GRAD_SCALE_ADAMW` | SM120 | Keep the gradient-clip scale on the device for AdamW |
| `LLMK_SM120_ATTN_FWD_BLOCK`, `LLMK_SM120_ATTN_BWD_BLOCK`, `LLMK_SM120_ATTN_BLOCK` | SM120 | Attention tile rows (16, 32 or 64) |
| `LLMK_SM120_FORCE_DEFAULT_TILE`, `LLMK_SM120_FORWARD_N96`, `LLMK_SM120_BACKWARD_N96`, `LLMK_SM120_HUGE_N_THRESHOLD`, `LLMK_SM120_FUSE_BIAS`, `LLMK_SM120_FUSE_GELU`, `LLMK_SM120_FUSE_DGELU`, `LLMK_SM120_DWEIGHT_SPLIT_K` | SM120 pure-TK | TK GEMM tile selection, fusion and split-K |

## Confirming what a binary uses

`make` prints the chosen architecture and optional routes:

```
NVCC arch        : sm_120a
→ SM120 LibTorch memory route enabled
```

The trainer prints the runtime-visible choices in its startup table:

| Row | Values |
|---|---|
| `use_master_weights` | `enabled` / `disabled` (SM120 default: `disabled`; override with `-w 1`) |
| `gelu_fusion` | `0` / `1` (SM120 default: `1`; override with `-ge`) |
| `activation` | the `-af` mode |
| `grad_zero_backend` | `CUDA runtime`, `CUDA kernel`, or `Torch C++` |
| `dresidual_zero_backend` | `CUDA runtime`, `CUDA kernel`, or `Torch C++` |
| `grad_scale_backend` | `host scalar`, `device AdamW scalar`, or `precomputed device AdamW scalar` |

The GEMM and attention stacks are not printed; they follow from the build
command and the tables on this page. For per-kernel timing of each stack on
SM120, build the benches: `bench_sm120_matmul`,
`bench_sm120_cublaslt_epilogue_algos`, `bench_sm120_attention`,
`bench_sm120_layernorm`, `bench_sm120_runtime`.

## Kernels that are not part of any trainer mix

[`llmc/`](../llmc/) and [`llmc/tk/`](../llmc/tk/) also hold the NeuralFn
coverage kernels (`*_ext.cuh`, `moe.cuh`, `sampling.cuh`, `tk/*_sm120.cuh`, …)
and [`llmc/mhc.cuh`](../llmc/mhc.cuh). No trainer includes them, so they do not
affect the mix on any target. They are listed in
[kernel-reference.md](kernel-reference.md#extension-kernels-not-wired-into-a-trainer).
