#!/usr/bin/env bash
set -euo pipefail

export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-1}"

# Optional MLP activation selector, forwarded to train_gpt2cu.
#   --activation gelu|relu|silu|relu2|prelu|sd-prelu|sd-glu|sd-swiglu|swiglu|geglu|ensemble|moa   (default: gelu)
#   --moa-interval N   (default: 50; only used with --activation moa)
# swiglu/geglu/sd-glu/sd-swiglu are gated (larger model); ensemble = mean(gelu,relu,silu);
# moa = Mixture of Activations (probe gelu/relu/silu/relu2 every N steps, train the best;
#       weight-preserving, so same model size/speed as a pointwise run).
ACTIVATION="gelu"
MOA_INTERVAL="50"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --activation) ACTIVATION="$2"; shift 2 ;;
    --activation=*) ACTIVATION="${1#*=}"; shift ;;
    --moa-interval) MOA_INTERVAL="$2"; shift 2 ;;
    --moa-interval=*) MOA_INTERVAL="${1#*=}"; shift ;;
    *) echo "Unknown arg: $1 (use --activation gelu|relu|silu|relu2|prelu|sd-prelu|sd-glu|sd-swiglu|swiglu|geglu|ensemble|moa [--moa-interval N])" >&2; exit 1 ;;
  esac
done
# normalize case so e.g. --activation SD-PReLU works (the -af parser is case-insensitive too)
ACTIVATION="${ACTIVATION,,}"
case "$ACTIVATION" in
  gelu|relu|silu|relu2|prelu|sd-prelu|sd-glu|sd-swiglu|swiglu|geglu|ensemble|moa) ;;
  *) echo "Invalid --activation '$ACTIVATION' (gelu|relu|silu|relu2|prelu|sd-prelu|sd-glu|sd-swiglu|swiglu|geglu|ensemble|moa)" >&2; exit 1 ;;
esac
ACT_ARGS=(-af "$ACTIVATION")
if [[ "$ACTIVATION" == "moa" ]]; then ACT_ARGS+=(-ak "$MOA_INTERVAL"); fi

./train_gpt2cu \
    -i "dev/data/tinystories/TinyStories_train.bin" \
    -j "dev/data/tinystories/TinyStories_val.bin" \
    -o "log124M/5090_S" \
    -v 250 -s 20000 -g 144 \
    -h 0 \
    -b 64 -t 1024 -d 524288 \
    -r 0 \
    -z 1 \
    -c 0.1 \
    -l 0.0006  -q 0.0 -u 60 -n 200 \
    -y 0  \
    -e "d12" \
    "${ACT_ARGS[@]}" \
    -x 20000
