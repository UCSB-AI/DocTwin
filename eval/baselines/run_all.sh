#!/usr/bin/env bash
# Run detectors over the scoring table, sharded over GPUS; called by scripts/eval.sh.
#
#   bash eval/baselines/run_all.sh univfd trufor dtd adcdnet daf   # vision detectors
#   bash eval/baselines/run_all.sh doctwin_det                     # DocTwin-Det (DOCTWIN_DET_CKPT)
#   bash eval/baselines/run_all.sh sida fakeshield                 # open forensic MLLMs
#   bash eval/baselines/run_all.sh mllm                            # API MLLMs (MLLM_MODELS)
#   bash eval/baselines/run_all.sh openmllm                        # local MLLMs via vLLM (OPEN_MLLMS)
#   bash eval/baselines/run_all.sh score                           # one table
#
# Upstream code goes in eval/baselines/repos/<name> (see the README, Baselines). DRY=1 prints commands.
set -uo pipefail

[ "${KEEP_LD:-0}" = "1" ] || export LD_LIBRARY_PATH=

EVAL_DIR=${EVAL_DIR:-eval}
OUTPUTS=${OUTPUTS:-outputs}
if [ -z "${GPUS:-}" ] && command -v nvidia-smi >/dev/null 2>&1; then
  GPUS=$(nvidia-smi --query-gpu=index --format=csv,noheader | paste -sd, -)
fi
GPUS=${GPUS:-0}
IDS=${IDS:-}
LIMIT=${LIMIT:-0}
DRY=${DRY:-0}
BL=${BL:-eval/baselines/repos}
LOGS=${LOGS:-logs/baselines}
mkdir -p "$LOGS" "$OUTPUTS"

IFS=',' read -r -a GPU_ARR <<< "$GPUS"
SHARDS_PER_GPU=${SHARDS_PER_GPU:-1}
NSHARD=$(( ${#GPU_ARR[@]} * SHARDS_PER_GPU ))
if [ "$SHARDS_PER_GPU" -gt 1 ] && [ -z "${OMP_NUM_THREADS:-}" ]; then
  NCPU=$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 8)
  export OMP_NUM_THREADS=$(( NCPU / NSHARD > 0 ? NCPU / NSHARD : 1 ))
  export MKL_NUM_THREADS=$OMP_NUM_THREADS
  echo "  $NSHARD workers ($SHARDS_PER_GPU per GPU), $OMP_NUM_THREADS CPU threads each"
fi
COMMON=(--eval-dir "$EVAL_DIR" --outputs "$OUTPUTS")
[ -n "$IDS" ] && COMMON+=(--ids "$IDS")
[ "$LIMIT" != "0" ] && COMMON+=(--limit "$LIMIT")

run() {
  local tag=$1 env=$2 script=$3; shift 3
  local override; override=$(eval "echo \${ENV_${tag}:-}")
  [ -n "$override" ] && env="$override"
  local extra; extra=$(eval "echo \${ARGS_${tag}:-}")
  echo "############ $tag  (env=$env, ${NSHARD} shard(s) over GPUs $GPUS)"
  local pids=() i
  for ((i = 0; i < NSHARD; i++)); do
    local dev="${GPU_ARR[$((i % ${#GPU_ARR[@]}))]}"
    local cmd=(env "CUDA_VISIBLE_DEVICES=$dev" python3 "$script" "${COMMON[@]}" --tag "$tag"
               --gpu 0
               --num-shards "$NSHARD" --shard "$i" "$@" ${extra})
    if [ "$env" != "-" ]; then
      if command -v conda >/dev/null 2>&1 \
         && conda env list 2>/dev/null | grep -qE "^${env}[[:space:]]"; then
        cmd=(conda run --no-capture-output -n "$env" "${cmd[@]}")
      else
        echo "  ~ conda env '$env' not found — using the active interpreter for $tag"
      fi
    fi
    if [ "$DRY" = "1" ]; then printf '  %q' "${cmd[@]}"; echo; continue; fi
    "${cmd[@]}" > "$LOGS/$tag-shard$i.log" 2>&1 &
    pids+=($!)
  done
  [ "$DRY" = "1" ] && return 0
  local bad=0
  for p in "${pids[@]}"; do wait "$p" || bad=1; done
  [ "$bad" = "1" ] && echo "  ⚠️  a shard exited non-zero — see $LOGS/$tag-shard*.log"
  local o
  for o in ${OUT_TAGS:-$tag}; do
    [ "$NSHARD" -gt 1 ] && python3 eval/runner_lib.py --merge "$OUTPUTS/results_$o.json" \
        --num-shards "$NSHARD" | tail -5
    python3 eval/runner_lib.py --validate "$OUTPUTS/results_$o.json" --eval-dir "$EVAL_DIR" \
        | tail -12
  done
}

TARGETS=${*:-all}
want() {
  case " $TARGETS " in *" $1 "*) return 0 ;; esac
  [ "$TARGETS" = "all" ]
}

want univfd  && run univfd  univfd  eval/baselines/run_univfd.py \
    --ckpt "$BL/UniversalFakeDetect/pretrained_weights/fc_weights.pth" --batch-size 32
want trufor  && run trufor  trufor  eval/baselines/run_trufor.py \
    --ckpt "$BL/TruFor/weights/trufor.pth.tar"
want dtd     && run dtd     dtd     eval/baselines/run_dtd.py \
    --ckpt "$BL/DocTamper/models/dtd.pth"
want adcdnet && run adcdnet adcdnet eval/baselines/run_adcdnet.py \
    --ckpt "$BL/ADCD-Net/ADCD-Net_exp_data/ADCDNet.pth" \
    --docres "$BL/ADCD-Net/ADCD-Net_exp_data/docres.pkl" \
    --qt-path "$BL/DocTamper/qt_table.pk"
want daf     && run daf     daf     eval/baselines/run_daf.py \
    --ckpt "$BL/OSTF/pths/dfpn/xanytext.pth"
case " $TARGETS " in *" doctwin_det "*) true ;; *) false ;; esac && run doctwin_det - eval/baselines/run_doctwin_det.py \
    --ckpt "${DOCTWIN_DET_CKPT:-checkpoints/doctwin-det/seed0/best.pth}" --batch-size 8

case " $TARGETS " in *" sida "*) true ;; *) false ;; esac && OUT_TAGS="sida_detect sida_locate" \
    run sida sida eval/baselines/run_sida.py --version "${SIDA_WEIGHTS:-saberzl/SIDA-7B}"

if case " $TARGETS " in *" fakeshield "*) true ;; *) false ;; esac; then
  FS_W=(); [ -n "${FAKESHIELD_WEIGHTS:-}" ] && FS_W=(--weights "$FAKESHIELD_WEIGHTS")
  OUT_TAGS="fakeshield_detect" run fakeshield_dte fs-dte eval/baselines/run_fakeshield.py \
      --stage dte ${FS_W[@]+"${FS_W[@]}"}
  OUT_TAGS="fakeshield_locate" run fakeshield_mflm fs-mflm eval/baselines/run_fakeshield.py \
      --stage mflm ${FS_W[@]+"${FS_W[@]}"}
fi

MLLM_MODELS=${MLLM_MODELS:-"claude-opus-5 claude-sonnet-5"}
MLLM_TASKS=${MLLM_TASKS:-"detect locate"}
MLLM_ARGS=${MLLM_ARGS:-}
if want mllm; then
  for m in $MLLM_MODELS; do
    for t in $MLLM_TASKS; do
      if [ "$DRY" = "1" ]; then
        echo "  python3 eval/baselines/run_mllm.py ${COMMON[*]} --model $m --task $t --concurrency 8 $MLLM_ARGS"
        continue
      fi
      python3 eval/baselines/run_mllm.py "${COMMON[@]}" --model "$m" --task "$t" \
          --concurrency 8 $MLLM_ARGS 2>&1 | tee "$LOGS/mllm-$m-$t.log" | tail -16
    done
  done
fi

OPEN_MLLMS=${OPEN_MLLMS:-"qwen2.5-vl-7b"}
TEXTSHIELD_DIR=${TEXTSHIELD_DIR:-eval/baselines/repos/TextShield-R1}
VLLM=${VLLM:-vllm}
VLLM_PORT=${VLLM_PORT:-8012}
VLLM_ARGS=${VLLM_ARGS:-"--max-model-len 16384 --gpu-memory-utilization 0.5 --limit-mm-per-prompt {\"image\":1}"}
if want openmllm; then
  if [ "$DRY" != "1" ] && ! command -v "$VLLM" >/dev/null 2>&1; then
    echo "  ✗ no vllm at '$VLLM'. Install it in its own env (pip install vllm) and pass"
    echo "    VLLM=/path/to/env/bin/vllm — it need not be the env this script runs in."
    exit 1
  fi
  for m in $OPEN_MLLMS; do
    extra_vllm=""
    case "$m" in
      textshield-r1)
        hf=$TEXTSHIELD_DIR
        [ -f "$hf/config.json" ] || { echo "  ✗ $m: no model in $hf (Baidu link in the TextShield README)"; continue; }
        extra_vllm='--mm-processor-kwargs {"max_pixels":12845056} --max-model-len 32768'
        ;;
      *)
        hf=$(python3 - "$m" <<'PY2'
import ast, sys
tree = ast.parse(open("eval/baselines/run_mllm.py").read())
presets = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
               and getattr(n.targets[0], "id", "") == "PRESETS")
p = presets.get(sys.argv[1])
sys.exit(1) if not p or p[0] != "local" else print(p[1])
PY2
) || { echo "  ✗ $m is not a local preset in run_mllm.py"; continue; }
        ;;
    esac
    ndp=$(awk -F, '{print NF}' <<< "$GPUS")
    conc=${OPEN_CONC:-$((16 * ndp))}
    echo "############ $m  (vLLM $hf on GPUs $GPUS, port $VLLM_PORT, log $LOGS/vllm-$m.log)"
    if [ "$DRY" = "1" ]; then
      echo "  CUDA_VISIBLE_DEVICES=$GPUS $VLLM serve $hf --port $VLLM_PORT --data-parallel-size $ndp $VLLM_ARGS $extra_vllm"
      if [ "$m" = textshield-r1 ]; then
        echo "  python3 eval/baselines/run_textshield.py ${COMMON[*]} --model-id $hf --concurrency $conc"
      else
        for t in $MLLM_TASKS; do echo "  python3 eval/baselines/run_mllm.py ${COMMON[*]} --model $m --task $t --concurrency $conc"; done
      fi
      continue
    fi
    vbin=$(dirname "$(command -v "$VLLM")")
    PATH="$vbin:$PATH" CUDA_VISIBLE_DEVICES=$GPUS $VLLM serve "$hf" --port "$VLLM_PORT" \
        --data-parallel-size "$ndp" $VLLM_ARGS $extra_vllm > "$LOGS/vllm-$m.log" 2>&1 &
    vpid=$!
    up=0
    for i in $(seq 1 180); do
      curl -sf "http://localhost:$VLLM_PORT/v1/models" >/dev/null && { up=1; break; }
      kill -0 $vpid 2>/dev/null || break
      sleep 10
    done
    if [ "$up" != "1" ]; then
      echo "  ✗ vLLM did not come up — see $LOGS/vllm-$m.log"; kill $vpid 2>/dev/null; continue
    fi
    if [ "$m" = textshield-r1 ]; then
      MLLM_BASE_URL="http://localhost:$VLLM_PORT/v1" python3 eval/baselines/run_textshield.py \
          "${COMMON[@]}" --model-id "$hf" --concurrency "$conc" 2>&1 | tee "$LOGS/mllm-$m.log" | tail -16
    else
      for t in $MLLM_TASKS; do
        MLLM_BASE_URL="http://localhost:$VLLM_PORT/v1" python3 eval/baselines/run_mllm.py "${COMMON[@]}" \
            --model "$m" --task "$t" --concurrency "$conc" 2>&1 | tee "$LOGS/mllm-$m-$t.log" | tail -16
      done
    fi
    kill $vpid 2>/dev/null
    for i in $(seq 1 30); do kill -0 $vpid 2>/dev/null || break; sleep 1; done
    if kill -0 $vpid 2>/dev/null; then
      pkill -9 -P $vpid 2>/dev/null; kill -9 $vpid 2>/dev/null
    fi
    wait $vpid 2>/dev/null
  done
fi

if [ "$DRY" != "1" ] && want score; then
  echo; echo "############ scoring everything that finished"
  shopt -s nullglob
  files=("$OUTPUTS"/results_*.json)
  keep=()
  for f in "${files[@]}"; do
    case "$f" in *_localization.json|*_sweep.json|*_meta.json|*_errors.json|*_mcq.json) ;;
      *) keep+=("$f") ;; esac
  done
  sc=(--eval-dir "$EVAL_DIR"); [ -n "$IDS" ] && sc+=(--ids "$IDS")
  [ ${#keep[@]} -gt 0 ] && python3 eval/metrics.py "${keep[@]}" "${sc[@]}" --compare \
      --strata source_dataset,value_type,mask_area_bin,script,ladder_rung \
      --save "$OUTPUTS/summary.json"
  echo
  echo "Reading rules, in order:"
  echo "  1. every cell is read against its FLOOR row — at or below it is not forgery detection"
  echo "  2. the headline is the MACRO average over cells; the micro figure is composition-dependent"
  echo "  3. no localization number at a bare threshold — report the frontier and the GATED block"
  echo "  4. any MLLM number comes with its parse-failure rate; >2% and metrics.py refuses it"
fi
