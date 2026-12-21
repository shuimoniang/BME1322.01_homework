#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
source activate.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
CUDA_VISIBLE_DEVICES=6 ../architecture-replay/.runtime/env/bin/python m2/bio.py
bash m2/run.sh
python m2/numeric.py
bash m2/finish.sh
