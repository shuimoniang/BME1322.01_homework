#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
source activate.sh
python m2/evaluate.py | tee m2/metrics.log
python m2/check.py | tee m2/check.log
sha256sum m2/*.py m2/*.sh m2/manifest.json m2/numeric.csv m2/inputs.json m2/paths.csv m2/results/*.csv replay/.runtime/phase11/features.npz SkinGuard/scripts/film4/{observations,embed4,upgrade}.py SkinGuard/knowledge_lab_20261217/{lookup.py,conditions.psv,contrasts.psv,sources.json} ../architecture-replay/scripts/v6_mm_input.py >m2/SHA256SUMS
