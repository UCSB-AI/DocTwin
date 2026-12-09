#!/usr/bin/env python3
"""Drop training pages that duplicate a test page (SHA-256 or perceptual hash), plus blank pages.

    python3 pipeline/dedup_train.py --train doctwin_data/train_v1 --test doctwin_data/real
    python3 pipeline/dedup_train.py --train doctwin_data/train_v1 --test doctwin_data/real --report
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path


def read_base(root: Path) -> list[dict]:
    p = root / "base.jsonl"
    if not p.is_file():
        sys.exit(f"no {p}")
    return [json.loads(ln) for ln in p.open() if ln.strip()]


def phash_int(r: dict) -> int | None:
    h = (r.get("phash") or {}).get("hex")
    return int(h, 16) if h else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", default="doctwin_data/train_v1")
    ap.add_argument("--test", default="doctwin_data/real")
    ap.add_argument("--max-hamming", type=int, default=10)
    ap.add_argument("--report", action="store_true", help="print the existing result; write nothing")
    a = ap.parse_args()
    train_root, test_root = Path(a.train), Path(a.test)
    out_drop = train_root / "retired" / "dedup.jsonl"
    out_prox = train_root / "enrich" / "test_proximity.jsonl"

    if a.report:
        rows = [json.loads(ln) for ln in out_drop.open()] if out_drop.is_file() else []
        print(f"{out_drop}: {len(rows)} dropped — "
              + ", ".join(f"{k} {v}" for k, v in collections.Counter(r["reason"] for r in rows).items()))
        return 0

    train, test = read_base(train_root), read_base(test_root)
    by_sha = {}
    test_hash = []
    for r in test:
        if r.get("image"):
            by_sha[r["image"]["sha256"]] = r["doctwin_id"]
        h = phash_int(r)
        if h is not None:
            test_hash.append((h, r["doctwin_id"]))
    print(f"test corpus: {len(test)} pages ({len(test_hash)} with a phash)")

    drops, prox = [], []
    for r in train:
        did = r["doctwin_id"]
        if r.get("status") != "ok" or not r.get("image"):
            drops.append({"doctwin_id": did, "reason": "not_rendered"})
            continue
        if "blank_page" in (r.get("warnings") or []):
            drops.append({"doctwin_id": did, "reason": "blank_page"})
            continue
        sha_hit = by_sha.get(r["image"]["sha256"])
        h = phash_int(r)
        best_d, best_id = None, None
        if h is not None:
            for th, tid in test_hash:
                d = (h ^ th).bit_count()
                if best_d is None or d < best_d:
                    best_d, best_id = d, tid
        prox.append({"doctwin_id": did, "source_dataset": r["source_dataset"],
                     "nearest_test": best_id, "hamming": best_d})
        if sha_hit:
            drops.append({"doctwin_id": did, "reason": "identical_to_test", "test_id": sha_hit})
        elif best_d is not None and best_d <= a.max_hamming:
            drops.append({"doctwin_id": did, "reason": "near_duplicate_of_test",
                          "test_id": best_id, "hamming": best_d})

    out_drop.parent.mkdir(parents=True, exist_ok=True)
    out_prox.parent.mkdir(parents=True, exist_ok=True)
    out_drop.write_text("".join(json.dumps(d) + "\n" for d in drops))
    out_prox.write_text("".join(json.dumps(p) + "\n" for p in prox))

    corpus = {r["doctwin_id"]: r["source_dataset"] for r in train}
    print(f"training corpus: {len(train)} pages, {len(drops)} dropped -> {out_drop}")
    tab = collections.Counter((corpus[d["doctwin_id"]], d["reason"]) for d in drops)
    for (c, why), n in sorted(tab.items()):
        print(f"  {c:<12} {why:<24} {n}")
    kept = collections.Counter(corpus[r["doctwin_id"]] for r in train) - \
        collections.Counter(corpus[d["doctwin_id"]] for d in drops)
    print("kept: " + ", ".join(f"{c} {n}" for c, n in sorted(kept.items())) + f"  (total {sum(kept.values())})")
    near = [p for p in prox if p["hamming"] is not None and p["hamming"] <= 2 * a.max_hamming]
    print(f"{len(near)} kept-or-dropped pages within {2 * a.max_hamming} bits of a test page "
          f"(see {out_prox.name} to report results without them)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
