#!/usr/bin/env bash
# Rebuild the DocILE part of DocTwin from your own DocILE download. DocILE's terms do not cover
# redistributing its pages, so the released archives hold DocILE plans, masks and labels but no
# DocILE pixels. This script rasterises the pages and re-renders the same frozen plans (same field,
# value, prompt and seed) with the same generators.
#
#   export DOCILE_TOKEN=...                      # from https://docile.rossum.ai (access request form)
#   bash scripts/regen_docile.sh download        # DocILE test + annotated train/val -> data/docile
#   bash scripts/regen_docile.sh bench           # DocTwin-Bench: pages, both generators, F1 negatives
#   bash scripts/regen_docile.sh train           # DocTwin-Train: pages, FLUX.2-klein, F1 negatives
#
#   GPU_GROUPS="0 1" (one render worker per entry)   REGEN_PX=1024 (must stay 1024)
#
# Generation is seeded, but GPU kernels are not bit-exact across hardware and library versions, so a
# regenerated forgery matches the released plan and mask but not necessarily the paper's pixels.
# Scores on DocILE cells can therefore differ slightly from the paper.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export LD_LIBRARY_PATH=

GPU_GROUPS=${GPU_GROUPS:-"0"}
REGEN_PX=${REGEN_PX:-1024}
LOGS=logs/regen-docile
mkdir -p "$LOGS"

die() { printf '\033[31m✗ %s\033[0m\n' "$*" >&2; exit 1; }
say() { printf '\n\033[1m── %s\033[0m\n' "$*"; }
spec_for() { case "$1" in F2) echo "splice A" ;; F1) echo "regen A" ;; F3) echo "splice B" ;; esac; }

# Write one id list per (generator, setting) for the DocILE forgeries of a released table.
id_lists() {
  python3 - "$1" "$LOGS/$1" <<'PY'
import collections, json, sys
from pathlib import Path
which, out = sys.argv[1], Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
lists = collections.defaultdict(set)
if which == "bench":
    keep = set(Path("eval/core_entries.txt").read_text().split())
    for r in json.load(open("eval/test.json")):
        if r["id"] in keep and r["source_dataset"] == "docile" and r["role"] == "fake":
            lists[(r["generator"], r["setting"])].add(r["doctwin_id"])
else:
    for split in ("train", "val"):
        for e in json.load(open(f"train/v2/{split}.json")):
            if e["source_dataset"] != "docile":
                continue
            for k in ("fake_single", "fake_multi"):
                if e.get(k):
                    lists[(e[k]["generator"], e[k]["setting"])].add(e["doctwin_id"])
for (gen, s), ids in sorted(lists.items()):
    (out / f"{gen}-{s}.txt").write_text("\n".join(sorted(ids)) + "\n")
    print(f"  {gen:16s} {s}: {len(ids)} pages")
f1 = sorted({i for (g, s), ids in lists.items() if s == "F1" for i in ids})
(out / "F1-pages.txt").write_text("\n".join(f1) + "\n")
PY
}

render_lists() {   # $1 = tree, $2 = fakes dir, $3 = split, $4 = list dir, $5 = shard prefix
  local tree=$1 fakes=$2 split=$3 dir=$4 prefix=$5
  local P=() w=0 f
  for grp in $GPU_GROUPS; do
    (
      export CUDA_VISIBLE_DEVICES=$grp
      for f in "$dir"/*-F[123].txt; do
        local base; base=$(basename "$f" .txt)
        local gen=${base%-F*} s=${base##*-}
        local ids="$dir/$base.g$w.txt"
        awk -v n="$(echo $GPU_GROUPS | wc -w)" -v w="$w" '(NR-1)%n==w' "$f" > "$ids"
        [ -s "$ids" ] || continue
        set -- $(spec_for "$s")
        local extra=(); [ "$gen" = qwen-image-edit ] && extra=(--offload none)
        echo "=== $gen $s · $(wc -l < "$ids") pages"
        python3 pipeline/run_edits.py --out "$tree" --fakes "$fakes" --split "$split" \
            --model "$gen" ${extra[@]+"${extra[@]}"} --mode "$1" --family "$2" \
            --ocr tesseract --regen-px "$REGEN_PX" \
            --shard "$prefix-$gen-$s-g$w.jsonl" --ids "@$ids" --yes
      done
    ) > "$LOGS/$prefix-w$w.log" 2>&1 &
    P+=($!); echo "  worker $w -> GPU $grp, log $LOGS/$prefix-w$w.log"
    w=$((w + 1))
  done
  for p in "${P[@]}"; do wait "$p" || true; done
}

case "${1:-}" in
download)
  [ -n "${DOCILE_TOKEN:-}" ] || die "export DOCILE_TOKEN=... (https://docile.rossum.ai)"
  mkdir -p data/docile "$LOGS/dl"
  curl -fsSL https://raw.githubusercontent.com/rossumai/docile/main/download_dataset.sh \
      -o "$LOGS/dl/download_dataset.sh" || die "could not fetch DocILE's download script"
  for part in test annotated-trainval; do
    bash "$LOGS/dl/download_dataset.sh" "$DOCILE_TOKEN" "$part" data/docile --unzip || die "DocILE $part"
  done ;;
bench)
  [ -f eval/test.json ] || die "eval/test.json missing: bash scripts/setup_data.sh bench"
  say "1/3 pages"
  python3 scripts/rasterize_pages.py --tree doctwin_data/real --corpora docile || die "pages"
  say "2/3 forgeries (FLUX.2-klein and Qwen-Image-Edit)"
  id_lists bench
  render_lists doctwin_data/real doctwin_data/fakes test "$LOGS/bench" regen-docile
  say "3/3 F1 negatives"
  python3 pipeline/build_resampled_negatives.py --out doctwin_data/real --fakes doctwin_data/fakes \
      --regen-px "$REGEN_PX" --ids "@$LOGS/bench/F1-pages.txt" ;;
train)
  [ -f train/v2/train.json ] || die "train/v2/train.json missing: bash scripts/setup_data.sh train"
  say "1/3 pages"
  python3 scripts/rasterize_pages.py --tree doctwin_data/train_v1 --corpora docile || die "pages"
  say "2/3 forgeries (FLUX.2-klein)"
  id_lists train
  render_lists doctwin_data/train_v1 doctwin_data/train_v1/fakes trainval "$LOGS/train" regen-docile-train
  say "3/3 F1 negatives"
  python3 pipeline/build_resampled_negatives.py --out doctwin_data/train_v1 \
      --fakes doctwin_data/train_v1/fakes --regen-px "$REGEN_PX" --ids "@$LOGS/train/F1-pages.txt" ;;
*)
  sed -n '2,15p' "$0"; exit 1 ;;
esac
