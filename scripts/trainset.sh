#!/usr/bin/env bash
# Build DocTwin-Train in doctwin_data/train_v1/, stage by stage. Each stage resumes, and none
# writes into the test tree (doctwin_data/real/).
#
#   bash scripts/trainset.sh acquire     # download DocILE train+val (DOCILE_TOKEN), CORD, XFUND, WildReceipt
#   bash scripts/trainset.sh ingest      # rasterise pages, assign ids
#   bash scripts/trainset.sh dedup       # drop pages that duplicate a test page, and blank pages
#   bash scripts/trainset.sh splits      # train / val
#   bash scripts/trainset.sh ocr         # Tesseract word and line geometry
#   bash scripts/trainset.sh structure   # fields and value types: Qwen3-VL-8B served by vLLM
#   bash scripts/trainset.sh donors      # donor pools, one per split
#   bash scripts/trainset.sh plans       # family A (one field) and family B (several fields)
#   bash scripts/trainset.sh render      # GEN=flux2-klein, SETTINGS="F2 F3 F1"
#   bash scripts/trainset.sh negatives   # F1's resized twins (CPU)
#   bash scripts/trainset.sh status      # page and render counts
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export LD_LIBRARY_PATH=

ROOT=${ROOT:-doctwin_data/train_v1}
TEST=${TEST:-doctwin_data/real}
DATA=${DATA:-data}
CORPORA=${CORPORA:-docile,cord,xfund,wildreceipt}
STRUCT_MODEL=${STRUCT_MODEL:-Qwen/Qwen3-VL-8B-Instruct}
STRUCT_GPUS=${STRUCT_GPUS:-0}
STRUCT_PORT=${STRUCT_PORT:-8011}
STRUCT_WORKERS=${STRUCT_WORKERS:-64}
STRUCT_ARGS=${STRUCT_ARGS:-}
VLLM=${VLLM:-vllm}
GEN=${GEN:-flux2-klein}
GPU_GROUPS=${GPU_GROUPS:-"0 1"}
SETTINGS=${SETTINGS:-"F2 F3 F1"}
REGEN_PX=${REGEN_PX:-1024}
XFUND_LANGS="de es fr it ja pt zh"
TESSDATA=${TESSDATA:-$DATA/tessdata}
TESS_LANGS="eng osd deu spa fra ita por ind"
OCR_WORKERS=${OCR_WORKERS:-$(nproc 2>/dev/null || echo 8)}
IDS=$ROOT/splits/trainval.ids

die() { printf '\033[31m✗ %s\033[0m\n' "$*"; exit 1; }
say() { printf '\n\033[1m── %s\033[0m\n' "$*"; }
need_ids() {
  [ -f "$ROOT/splits/trainval.json" ] || die "no $ROOT/splits/trainval.json — run: bash scripts/trainset.sh splits"
  python3 -c "import json,sys; print('\n'.join(json.load(open(sys.argv[1]))['ids']))" \
      "$ROOT/splits/trainval.json" > "$IDS"
}

stage=${1:-}
case "$stage" in
acquire)
  say "DocILE annotated train+val -> $DATA/docile (needs DOCILE_TOKEN from the DocILE access form)"
  if [ -f "$DATA/docile/train.json" ] && [ -f "$DATA/docile/val.json" ]; then
    echo "  already there"
  else
    [ -n "${DOCILE_TOKEN:-}" ] || die "export DOCILE_TOKEN=... (https://docile.rossum.ai/ → request access)"
    curl -fsSL https://raw.githubusercontent.com/rossumai/docile/main/download_dataset.sh -o /tmp/docile_dl.sh \
      || die "could not fetch DocILE's download_dataset.sh"
    bash /tmp/docile_dl.sh "$DOCILE_TOKEN" annotated-trainval "$DATA/docile" --unzip \
      || die "DocILE download failed"
  fi

  say "CORD-v2 train + validation -> $DATA/cord-v2-trainval"
  python3 - "$DATA/cord-v2-trainval" <<'EOF' || die "CORD download failed (pip install huggingface_hub)"
import sys
from huggingface_hub import snapshot_download
p = snapshot_download("naver-clova-ix/cord-v2", repo_type="dataset", local_dir=sys.argv[1],
                      allow_patterns=["data/train-*", "data/validation-*"])
print("  ", p)
EOF

  say "XFUND train ($XFUND_LANGS) -> $DATA/xfund"
  mkdir -p "$DATA/xfund/images"
  for l in $XFUND_LANGS; do
    [ -f "$DATA/xfund/$l.train.json" ] && { echo "  $l: already there"; continue; }
    curl -fsSL "https://github.com/doc-analysis/XFUND/releases/download/v1.0/$l.train.json" \
      -o "$DATA/xfund/$l.train.json" || die "XFUND $l.train.json"
    curl -fsSL "https://github.com/doc-analysis/XFUND/releases/download/v1.0/$l.train.zip" \
      -o "/tmp/xfund-$l.train.zip" || die "XFUND $l.train.zip"
    unzip -q -o -j "/tmp/xfund-$l.train.zip" -d "$DATA/xfund/images" && rm -f "/tmp/xfund-$l.train.zip"
    echo "  $l: ok"
  done

  say "Tesseract language packs -> $TESSDATA (no root needed)"
  mkdir -p "$TESSDATA"
  for l in $TESS_LANGS; do
    [ -s "$TESSDATA/$l.traineddata" ] && continue
    curl -fsSL "https://github.com/tesseract-ocr/tessdata_fast/raw/main/$l.traineddata" \
      -o "$TESSDATA/$l.traineddata" || die "tessdata $l"
  done
  echo "  $(ls "$TESSDATA" | wc -l) packs"

  say "WildReceipt train (already part of the WildReceipt download)"
  [ -f "$DATA/wildreceipt/train.txt" ] && echo "  ok" || echo "  ⚠️  $DATA/wildreceipt/train.txt missing"
  ;;

ingest)
  python3 data/build_real_corpus.py --split train --data-root "$DATA" --out "$ROOT" \
      --corpora "$CORPORA" --dpi 300 ;;

dedup)
  python3 pipeline/dedup_train.py --train "$ROOT" --test "$TEST" ;;

splits)
  python3 pipeline/build_splits.py --out "$ROOT" --mode train && need_ids
  echo "  $(wc -l < "$IDS") pages -> $IDS" ;;

ocr)
  need_ids
  command -v tesseract >/dev/null || die "no tesseract binary (conda install -c conda-forge tesseract)"
  python3 -c "import pytesseract" 2>/dev/null || die "pip install pytesseract"
  [ -d "$TESSDATA" ] && export TESSDATA_PREFIX=$TESSDATA
  tesseract --list-langs 2>/dev/null | tail -n +2 | tr '\n' ' ' | sed 's/^/  language packs: /'; echo
  OMP_THREAD_LIMIT=1 python3 pipeline/run_textract.py --engine tesseract --out "$ROOT" \
      --data-root "$DATA" --ids "@$IDS" --workers "$OCR_WORKERS" --yes ;;

structure)
  need_ids
  if [ "$STRUCT_MODEL" = claude ]; then
    LLM_ARGS=($STRUCT_ARGS)
  else
    LLM_ARGS=(--provider local --model "$STRUCT_MODEL" --base-url "http://localhost:$STRUCT_PORT/v1"
              --workers "$STRUCT_WORKERS" $STRUCT_ARGS)
  fi
  if [ "${2:-}" != "--go" ]; then
    python3 pipeline/run_structure.py --out "$ROOT" --ids "@$IDS" "${LLM_ARGS[@]}" --dry-run
    echo; echo "dry run only. To run: bash scripts/trainset.sh structure --go"
    exit 0
  fi
  if [ "$STRUCT_MODEL" != claude ]; then
    mkdir -p logs
    NDP=$(echo "$STRUCT_GPUS" | tr ',' '\n' | wc -l)
    say "vLLM: $STRUCT_MODEL on GPU(s) $STRUCT_GPUS, port $STRUCT_PORT (log: logs/vllm-structure.log)"
    VBIN=$(dirname "$(command -v "$VLLM" || echo "$VLLM")")
    PATH="$VBIN:$PATH" CUDA_VISIBLE_DEVICES=$STRUCT_GPUS "$VLLM" serve "$STRUCT_MODEL" --port "$STRUCT_PORT" \
        --data-parallel-size "$NDP" --max-model-len 32768 --gpu-memory-utilization 0.85 \
        > logs/vllm-structure.log 2>&1 &
    VPID=$!
    trap 'kill $VPID 2>/dev/null; wait $VPID 2>/dev/null' EXIT
    for i in $(seq 1 180); do
      curl -sf "http://localhost:$STRUCT_PORT/v1/models" >/dev/null && break
      kill -0 $VPID 2>/dev/null || die "vLLM exited — see logs/vllm-structure.log"
      sleep 10
    done
    curl -sf "http://localhost:$STRUCT_PORT/v1/models" >/dev/null || die "vLLM not up after 30 min"
    echo "  server ready"
  fi
  python3 pipeline/run_structure.py --out "$ROOT" --ids "@$IDS" "${LLM_ARGS[@]}" --yes ;;

donors)
  python3 pipeline/build_donors.py --out "$ROOT" --split train || exit 1
  python3 pipeline/build_donors.py --out "$ROOT" --split val ;;

plans)
  python3 pipeline/build_edit_plans.py --out "$ROOT" --split trainval --donor-pools train,val || exit 1
  python3 pipeline/build_edit_plans.py --out "$ROOT" --split trainval --donor-pools train,val --multi ;;

render)
  need_ids
  case "$GEN" in qwen-image-edit) EXTRA=(--offload none) ;; *) EXTRA=() ;; esac
  spec_for() { case "$1" in F2) echo "splice A" ;; F1) echo "regen A" ;; F3) echo "splice B" ;; esac; }
  NW=$(echo $GPU_GROUPS | wc -w)
  SETS=$ROOT/runsets/$GEN; LOGS=logs/train-$GEN; mkdir -p "$SETS" "$LOGS"
  awk -v n="$NW" -v d="$SETS" '{ print > (d "/ids-g" (NR-1)%n ".txt") }' "$IDS"
  P=(); w=0
  for grp in $GPU_GROUPS; do
    (
      export CUDA_VISIBLE_DEVICES=$grp
      for s in $SETTINGS; do
        set -- $(spec_for "$s")
        echo "=== $GEN w$w gpus$grp · $s · $(wc -l < "$SETS/ids-g$w.txt") pages ($(date +%H:%M)) ==="
        python3 pipeline/run_edits.py --out "$ROOT" --fakes "$ROOT/fakes" --split trainval \
            --model "$GEN" ${EXTRA[@]+"${EXTRA[@]}"} --mode "$1" --family "$2" \
            --ocr tesseract --regen-px "$REGEN_PX" \
            --shard "train-$GEN-$s-g$w.jsonl" --ids "@$SETS/ids-g$w.txt" --yes
      done
    ) > "$LOGS/w$w.log" 2>&1 &
    P+=($!); echo "  w$w -> gpus $grp, log $LOGS/w$w.log"
    w=$((w+1))
  done
  echo "  monitor: tail -f $LOGS/w0.log | tr '\\r' '\\n'"
  for p in "${P[@]}"; do wait "$p" || true; done ;;

negatives)
  need_ids
  python3 pipeline/build_resampled_negatives.py --out "$ROOT" --fakes "$ROOT/fakes" \
      --regen-px "$REGEN_PX" --ids "@$IDS" ;;

status)
  python3 - "$ROOT" <<'EOF'
import collections, json, sys
from pathlib import Path
root = Path(sys.argv[1])
def rows(p):
    if not p.is_file():
        return []
    out = []
    for ln in p.open():
        try:
            out.append(json.loads(ln))
        except json.JSONDecodeError:
            pass
    return out
base = rows(root / "base.jsonl")
print(f"ingested: {len(base)} pages  " + str(dict(collections.Counter(r['source_dataset'] for r in base))))
drop = rows(root / "retired" / "dedup.jsonl")
print(f"dropped by dedup: {len(drop)}  " + str(dict(collections.Counter(r['reason'] for r in drop))))
for s in ("train", "val"):
    p = root / "splits" / f"{s}.json"
    if p.is_file():
        d = json.loads(p.read_text()); print(f"{s}: {d['n']}  {d['n_by_corpus']}")
ocr = rows(root / "enrich" / "textract" / "shard-00.jsonl")
print(f"OCR ok: {len({r['doctwin_id'] for r in ocr if r.get('status') == 'ok'})}")
for f in ("family_a", "family_b"):
    print(f"plans {f}: {len(rows(root / 'edit_plans' / f'{f}.jsonl'))}")
last = {}
for f in sorted((root / "fakes" / "renders").glob("*.jsonl")):
    for r in rows(f):
        last[(r.get("generator"), r.get("setting"), r.get("doctwin_id"))] = r
tab = collections.defaultdict(collections.Counter)
for (g, s, _), r in last.items():
    tab[(g, s)]["attempted"] += 1
    tab[(g, s)]["pass"] += r.get("status") == "ok" and not r.get("qc_failed")
for (g, s), c in sorted(tab.items()):
    print(f"renders {g} {s}: pass {c['pass']} / attempted {c['attempted']}")
EOF
  ;;

*)
  sed -n '2,16p' "$0"; exit 1 ;;
esac
