set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
source activate.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2
py=~/miniconda3/envs/vlm/bin/python
python m2/prepare.py
CUDA_VISIBLE_DEVICES=0 "$py" m2/infer.py pilot >m2/pilot.log 2>&1
python m2/gate.py
pids=()
for i in 0 1 2 3 4; do
 CUDA_VISIBLE_DEVICES=$i "$py" m2/infer.py full "$i" 5 >m2/gpu$i.log 2>&1 &
 pids+=($!)
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
(( failed == 0 ))
"$py" m2/infer.py verify
