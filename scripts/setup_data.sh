#!/usr/bin/env bash
# Download DocTwin from Hugging Face into the paths the code expects, and verify every file.
#
#   bash scripts/setup_data.sh bench      # DocTwin-Bench: scoring table, ground truth, plans, images
#   bash scripts/setup_data.sh train      # DocTwin-Train: plans, manifests, images
#   bash scripts/setup_data.sh aiforge    # originals for the AIForge-Doc clean pairs (+ how to get AIForge-Doc)
#   bash scripts/setup_data.sh models     # DocTwin-Det (3 seeds) and the Qwen3-VL-8B + DocTwin LoRA adapter
#   MERGED=1 bash scripts/setup_data.sh models   # also the merged Qwen3-VL-8B + DocTwin weights (16 GB, for vllm serve)
#   bash scripts/setup_data.sh all
#
# Downloads go to downloads/ and are unpacked in the repo root. DocILE pages are not redistributed:
# after `bench` or `train`, run scripts/regen_docile.sh to rebuild them from your own DocILE copy.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

HF_REPO=${HF_REPO:-rippleripple/DocTwin}
BASE="https://huggingface.co/datasets/$HF_REPO/resolve/main"
DL=downloads
CORPORA="cord ghega sroie wildreceipt xfund"
mkdir -p "$DL"

say() { printf '\n\033[1m── %s\033[0m\n' "$*"; }

fetch() {   # fetch <path in the HF repo>; skipped if already downloaded and verified
  local rel=$1 dst="$DL/$1"
  mkdir -p "$(dirname "$dst")"
  [ -f "$DL/SHA256SUMS" ] || curl -fL --retry 3 -o "$DL/SHA256SUMS" "$BASE/SHA256SUMS"
  local want; want=$(awk -v f="$rel" '$2 == f {print $1}' "$DL/SHA256SUMS")
  [ -n "$want" ] || { echo "  $rel is not in SHA256SUMS"; return 1; }
  if [ -f "$dst" ] && [ "$(shasum -a 256 "$dst" | cut -d' ' -f1)" = "$want" ]; then
    echo "  ✓ $rel (cached)"; return 0
  fi
  curl -fL --retry 3 -o "$dst" "$BASE/$rel"
  [ "$(shasum -a 256 "$dst" | cut -d' ' -f1)" = "$want" ] || { echo "  ✗ checksum mismatch: $rel"; return 1; }
  echo "  ✓ $rel"
}

unpack() { tar -xf "$DL/$1"; }

bench() {
  say "DocTwin-Bench"
  fetch bench/meta.tar.gz && unpack bench/meta.tar.gz
  for c in $CORPORA; do fetch "bench/images-$c.tar" && unpack "bench/images-$c.tar"; done
  echo "  DocILE pages: bash scripts/regen_docile.sh download && bash scripts/regen_docile.sh bench"
}

train() {
  say "DocTwin-Train"
  fetch train/meta.tar.gz && unpack train/meta.tar.gz
  for c in $CORPORA; do
    if awk -v f="train/images-$c.tar" '$2 == f {found=1} END {exit !found}' "$DL/SHA256SUMS"; then
      fetch "train/images-$c.tar" && unpack "train/images-$c.tar"
    fi
  done
  echo "  DocILE pages: bash scripts/regen_docile.sh download && bash scripts/regen_docile.sh train"
}

aiforge() {
  say "AIForge-Doc clean pairs"
  fetch aiforge/recovered.tar && unpack aiforge/recovered.tar
  echo "  Also download AIForge-Doc itself into doctwin_data/aiforge_v1:"
  echo "    hf download Scam-AI/AIForge-Doc-v1 --repo-type dataset --local-dir doctwin_data/aiforge_v1"
}

models() {
  say "models"
  local i f
  for i in 0 1 2; do
    for f in best.pth config.json; do
      fetch "models/doctwin-det/seed$i/$f"
      mkdir -p "checkpoints/doctwin-det/seed$i"
      cp "$DL/models/doctwin-det/seed$i/$f" "checkpoints/doctwin-det/seed$i/$f"
    done
  done
  local pat='^models/qwen3-vl-8b-doctwin/adapter/'
  [ "${MERGED:-0}" = "1" ] && pat='^models/qwen3-vl-8b-doctwin/'
  for f in $(awk -v p="$pat" '$2 ~ p {print $2}' "$DL/SHA256SUMS"); do
    fetch "$f"
    mkdir -p "checkpoints/$(dirname "${f#models/}")"
    cp "$DL/$f" "checkpoints/${f#models/}"
  done
  echo "  -> checkpoints/doctwin-det/seed{0,1,2}/best.pth, checkpoints/qwen3-vl-8b-doctwin/"
}

case "${1:-}" in
  bench) bench ;;
  train) train ;;
  aiforge) aiforge ;;
  models) [ -f "$DL/SHA256SUMS" ] || curl -fL --retry 3 -o "$DL/SHA256SUMS" "$BASE/SHA256SUMS"; models ;;
  all) bench; train; aiforge; models ;;
  *) sed -n '2,12p' "$0"; exit 1 ;;
esac
