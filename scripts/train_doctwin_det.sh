#!/usr/bin/env bash
# Train DocTwin-Det with the paper's settings (configs/doctwin_det.json), one run per seed, then score it.
#
#   python3 train/build_manifest_v2.py            # once: DocTwin-Train -> train/v2/{train,val}.json
#   SEEDS="0 1 2" GPUS="0 1 2" bash scripts/train_doctwin_det.sh
#
# Each seed trains on its own GPU and writes train/runs/t1_flux_s<seed>/best.pth, then
# eval/baselines/run_doctwin_det.py scores it on DocTwin-Bench (output_core/results_t1_flux_s<seed>.json)
# and, if AIForge-Doc is set up, on its clean pairs (output_aiforge/).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
SEEDS=(${SEEDS:-0 1 2})
GPUS=(${GPUS:-0 1 2})
mkdir -p logs

cmd_for() {   # cmd_for <seed> <gpu>: train/train.py with every setting from the config
  python3 - "$1" "$2" <<'PY'
import json, shlex, sys
seed, gpu = sys.argv[1], sys.argv[2]
cfg = json.load(open("configs/doctwin_det.json"))
cfg.update({"seed": int(seed), "gpu": gpu, "out": f"train/runs/t1_flux_s{seed}", "resume": False})
args = ["python3", "train/train.py"]
for k, v in cfg.items():
    if v is None or k == "resume":
        continue
    if k == "seg_on_fakes_only":
        if v is False:
            args.append("--seg-on-all")
        continue
    if isinstance(v, bool):
        if v:
            args.append("--" + k.replace("_", "-"))
        continue
    args += ["--" + k.replace("_", "-"), str(v)]
print(shlex.join(args))
PY
}

pids=()
for i in "${!SEEDS[@]}"; do
  s=${SEEDS[$i]}; g=${GPUS[$((i % ${#GPUS[@]}))]}
  c=$(cmd_for "$s" "$g")
  echo "$c"
  bash -c "$c" > "logs/train_t1_flux_s$s.log" 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done

for i in "${!SEEDS[@]}"; do
  s=${SEEDS[$i]}; g=${GPUS[$((i % ${#GPUS[@]}))]}
  CUDA_VISIBLE_DEVICES=$g python3 eval/baselines/run_doctwin_det.py --ckpt "train/runs/t1_flux_s$s/best.pth" \
      --tag "t1_flux_s$s" --outputs output_core --ids eval/core_entries.txt --gpu 0
  if [ -d doctwin_data/aiforge_v1 ]; then
    CUDA_VISIBLE_DEVICES=$g python3 eval/baselines/run_doctwin_det.py --ckpt "train/runs/t1_flux_s$s/best.pth" \
        --tag "t1_flux_s$s" --eval-dir eval_aiforge --outputs output_aiforge --ids eval_aiforge/exact_ids.txt \
        --data-root doctwin_data/aiforge_v1 --gpu 0
  fi
done
