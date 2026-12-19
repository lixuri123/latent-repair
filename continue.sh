#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=GPU-aed0ebaa-0611-ae2a-2f83-5903df0ba745
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
exec 9>runs/pilot/lock
flock -w 600 9
test -f runs/pilot/gpu_done.json
exec >> runs/pilot/run.log 2>&1
trap 'echo "controls_exit=$?"' EXIT
/data_sdd/lekang/envs/saelens/bin/python -u controls.py
