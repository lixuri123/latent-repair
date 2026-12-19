#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="${1:-GPU-aed0ebaa-0611-ae2a-2f83-5903df0ba745}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
python_bin=/data_sdd/lekang/envs/saelens/bin/python
mkdir -p runs/pilot
exec 9>runs/pilot/lock
flock -n 9 || exit 2
exec >> runs/pilot/run.log 2>&1
trap 'echo "exit=$?"' EXIT
date -Is
"$python_bin" -u run.py
"$python_bin" -u controls.py
"$python_bin" -u internal.py
"$python_bin" -u analyze.py
"$python_bin" -u report.py
