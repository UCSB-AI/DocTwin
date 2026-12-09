#!/usr/bin/env python3
"""Rebuild page images from your own copy of a source corpus, using the page index shipped with the data.

Each record of `<tree>/base.jsonl` names its source file, page and DPI, and the SHA-256 of both the
source file and the page image. This script re-renders the pages of the chosen corpora with the same
tool and checks them against those hashes. Use it for corpora whose pages are not redistributed (DocILE).

    python3 scripts/rasterize_pages.py --tree doctwin_data/real --corpora docile
    python3 scripts/rasterize_pages.py --tree doctwin_data/train_v1 --corpora docile --workers 16
    python3 scripts/rasterize_pages.py --tree doctwin_data/real --corpora docile --check   # hashes only

The source path in each record is relative to the repo root (e.g. data/docile/pdfs/<doc>.pdf), so
download the corpus into data/ first. A page whose PNG hash differs (another poppler version) is
still written; the forgeries are rendered from it, so it is the page they are twins of.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def render(rec: dict, tree: Path, check: bool) -> str:
    src = REPO / rec["source_media"]["path"]
    dst = tree / rec["image"]["path"]
    if not src.is_file():
        return "missing_source"
    if sha256(src) != rec["source_media"]["sha256"]:
        return "source_differs"
    if dst.is_file() and sha256(dst) == rec["image"]["sha256"]:
        return "ok_existing"
    if check:
        return "not_built"
    kind = rec["source_media"]["kind"]
    if kind != "pdf" or (rec.get("render") or {}).get("method") != "pdftoppm":
        return "unsupported"
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        stem = Path(td) / "page"
        page = str(rec["source_media"]["page_1based"])
        subprocess.run(["pdftoppm", "-png", "-r", str(rec["render"]["dpi"]), "-f", page, "-l", page,
                        "-singlefile", str(src), str(stem)], check=True, capture_output=True)
        Path(f"{stem}.png").replace(dst)
    return "ok" if sha256(dst) == rec["image"]["sha256"] else "written_hash_differs"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tree", required=True, help="doctwin_data/real (DocTwin-Bench) or doctwin_data/train_v1")
    ap.add_argument("--corpora", default="docile")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--check", action="store_true", help="verify hashes, write nothing")
    a = ap.parse_args()
    tree = REPO / a.tree
    want = set(a.corpora.split(","))
    recs = [json.loads(l) for l in open(tree / "base.jsonl") if l.strip()]
    recs = [r for r in recs if r["source_dataset"] in want]
    if not recs:
        sys.exit(f"no pages of {sorted(want)} in {tree}/base.jsonl")
    with ThreadPoolExecutor(a.workers) as ex:
        res = list(ex.map(lambda r: render(r, tree, a.check), recs))
    counts: dict[str, int] = {}
    for r in res:
        counts[r] = counts.get(r, 0) + 1
    print(f"{len(recs)} pages of {', '.join(sorted(want))} under {a.tree}: "
          + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    bad = counts.get("missing_source", 0) + counts.get("source_differs", 0)
    if bad:
        print("  missing_source / source_differs: download the corpus into data/ exactly as released")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
