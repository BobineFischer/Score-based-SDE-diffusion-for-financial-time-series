#!/usr/bin/env bash
# Reproduces every figure and result in the paper.
# Approximate CPU time: expA ~1 min; each expB training run ~70 min (4 configurations).
set -euo pipefail
cd "$(dirname "$0")"
THREADS=${THREADS:-4}
ITERS=${ITERS:-6000}

# Experiment A: scalar VP-SDE model (provided checkpoint)
python experiments/expA.py

# Experiment B: diffusion on GARCH windows, with / without STFT loss
python experiments/expB.py 0   0 "$ITERS" dsm    "$THREADS"
python experiments/expB.py 0.2 0 "$ITERS" stft02 "$THREADS"
python experiments/expB.py 1   0 "$ITERS" stft1  "$THREADS"
SIGMAX=0.2 python experiments/expB.py 1 0 "$ITERS" stft1low "$THREADS"

python experiments/evalB.py dsm stft02 stft1 stft1low
python experiments/shrink.py
python experiments/figshrink.py
echo "Done: see results/ and figures/."
