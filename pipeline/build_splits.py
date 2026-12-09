#!/usr/bin/env python3
"""Stage 3: record the split of every page (inherited from each corpus, never re-cut).

    python3 pipeline/build_splits.py --out doctwin_data/real                    # test tree
    python3 pipeline/build_splits.py --out doctwin_data/train_v1 --mode train   # training tree
    python3 pipeline/build_splits.py --out doctwin_data/real --verify
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

SPLIT = "test"
SCHEMA = "splits-v1"


OK_SOURCE_SPLITS = {"test", "val"}


def ids_sha256(ids: list[str]) -> str:
    """Order-sensitive digest of the id list — the thing that must never change."""
    h = hashlib.sha256()
    for i in ids:
        h.update(i.encode()); h.update(b"\n")
    return h.hexdigest()


def read_base(out: Path) -> list[dict]:
    p = out / "base.jsonl"
    if not p.is_file():
        sys.exit(f"no base.jsonl at {p} — run data/build_real_corpus.py first")
    recs = [json.loads(ln) for ln in p.open() if ln.strip()]
    seen = Counter(r["doctwin_id"] for r in recs)
    dupes = [k for k, n in seen.items() if n > 1]
    if dupes:
        sys.exit(f"base.jsonl has {len(dupes)} duplicate doctwin_id(s): {dupes[:5]}")
    bad = sorted({r.get("source_split") for r in recs} - OK_SOURCE_SPLITS)
    if bad:
        sys.exit(f"refusing to write: source_split values outside {sorted(OK_SOURCE_SPLITS)}: {bad}\n"
                 "an upstream *train* page in our test set is a leakage bug, not a split decision")
    return recs


def build(recs: list[dict]) -> dict:
    ids = sorted(r["doctwin_id"] for r in recs)
    by_corpus = Counter(r["source_dataset"] for r in recs)
    by_source_split = Counter(f'{r["source_dataset"]}:{r["source_split"]}' for r in recs)
    return {
        "schema": SCHEMA,
        "split": SPLIT,
        "n": len(ids),
        "derivation": "inherited from each corpus's upstream split (S-20); no page assigned by us",
        "n_by_corpus": dict(sorted(by_corpus.items())),
        "n_by_source_split": dict(sorted(by_source_split.items())),
        "ids_sha256": ids_sha256(ids),
        "ids": ids,
    }


VAL_FRAC = 0.10
NEAR = 10
INHERITED_VAL = {("docile", "val"), ("cord", "dev")}


def _near_dup_groups(recs: list[dict]) -> dict[str, str]:
    """doctwin_id -> group key: the upstream group_id, merged across near-duplicate pages."""
    parent = {r["doctwin_id"]: r["doctwin_id"] for r in recs}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    first = {}
    for r in recs:
        g = r.get("group_id") or r["doctwin_id"]
        if g in first:
            parent[find(r["doctwin_id"])] = find(first[g])
        else:
            first[g] = r["doctwin_id"]
    hashed = [(int(r["phash"]["hex"], 16), r["doctwin_id"])
              for r in recs if (r.get("phash") or {}).get("hex")]
    for i in range(len(hashed)):
        hi, di = hashed[i]
        for hj, dj in hashed[i + 1:]:
            if (hi ^ hj).bit_count() <= NEAR:
                parent[find(di)] = find(dj)
    return {d: find(d) for d in parent}


def build_train(out: Path) -> dict[str, dict]:
    recs = [json.loads(ln) for ln in (out / "base.jsonl").open() if ln.strip()]
    if any(not r["doctwin_id"].startswith("tr_") for r in recs):
        sys.exit("--mode train expects a training tree (tr_ ids); this looks like the test corpus")
    drop_p = out / "retired" / "dedup.jsonl"
    if not drop_p.is_file():
        sys.exit(f"no {drop_p} — run pipeline/dedup_train.py first (it removes test duplicates)")
    dropped = {json.loads(ln)["doctwin_id"] for ln in drop_p.open() if ln.strip()}
    recs = [r for r in recs if r["doctwin_id"] not in dropped]
    group = _near_dup_groups(recs)
    side = {}
    for r in recs:
        c, up = r["source_dataset"], r["source_split"]
        if (c, up) in INHERITED_VAL:
            side[r["doctwin_id"]] = "val"
        elif c in ("docile", "cord"):
            side[r["doctwin_id"]] = "train"
        else:
            h = int(hashlib.sha256(group[r["doctwin_id"]].encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
            side[r["doctwin_id"]] = "val" if h < VAL_FRAC else "train"

    val_groups = {group[d] for d, sd in side.items() if sd == "val"}
    moved = 0
    for d in side:
        if side[d] == "train" and group[d] in val_groups:
            side[d] = "val"
            moved += 1
    corpus = {r["doctwin_id"]: r["source_dataset"] for r in recs}
    out_sets = {}
    for name, keep in (("train", {"train"}), ("val", {"val"}), ("trainval", {"train", "val"})):
        ids = sorted(d for d, sd in side.items() if sd in keep)
        out_sets[name] = {
            "schema": SCHEMA, "split": name, "n": len(ids),
            "derivation": ("DocILE val and CORD dev inherited; XFUND/WildReceipt: "
                           f"{VAL_FRAC:.0%} of near-duplicate groups (phash <= {NEAR}) by sha256; "
                           f"test duplicates removed by dedup_train.py ({len(dropped)} pages); "
                           f"{moved} train page(s) moved to val with their group"),
            "n_by_corpus": dict(sorted(Counter(corpus[d] for d in ids).items())),
            "ids_sha256": ids_sha256(ids), "ids": ids,
        }
    return out_sets


def main_train(out: Path, verify: bool) -> None:
    fresh = build_train(out)
    for name, blob in fresh.items():
        path = out / "splits" / f"{name}.json"
        if path.is_file():
            old = json.loads(path.read_text())
            if old.get("ids_sha256") == blob["ids_sha256"]:
                print(f"✅ {path}: {blob['n']} pages, unchanged")
                continue
            sys.exit(f"❌ {path} exists with a different selection ({old.get('n')} vs {blob['n']}). "
                     "Write-once: plans and renders key off it. Delete it deliberately to re-cut.")
        if verify:
            sys.exit(f"--verify but {path} does not exist")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(blob, indent=1) + "\n")
        print(f"wrote {path}: {blob['n']} pages  {blob['n_by_corpus']}")
    print(f"\n{fresh['trainval']['derivation']}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="doctwin_data/real", help="corpus root holding base.jsonl")
    ap.add_argument("--verify", action="store_true",
                    help="check the existing file against base.jsonl and exit; never write")
    ap.add_argument("--mode", default="test", choices=("test", "train"),
                    help="`train`: the training tree — writes splits/{train,val,trainval}.json")
    args = ap.parse_args()
    if args.mode == "train":
        main_train(Path(args.out), args.verify)
        return

    out = Path(args.out)
    fresh = build(read_base(out))
    path = out / "splits" / f"{SPLIT}.json"

    if path.is_file():
        old = json.loads(path.read_text())
        same = old.get("ids_sha256") == fresh["ids_sha256"]
        print(f"{path} exists: {old.get('n')} ids, sha {str(old.get('ids_sha256'))[:12]}")
        if same:
            print(f"✅ matches base.jsonl ({fresh['n']} pages) — nothing to do")
            return
        o, n = set(old.get("ids") or []), set(fresh["ids"])
        print(f"❌ MISMATCH — base.jsonl has {fresh['n']} pages, sha {fresh['ids_sha256'][:12]}")
        print(f"   only in {path.name}: {sorted(o - n)[:10]}{' …' if len(o - n) > 10 else ''}  ({len(o - n)})")
        print(f"   only in base.jsonl : {sorted(n - o)[:10]}{' …' if len(n - o) > 10 else ''}  ({len(n - o)})")
        print("\nThis file is write-once. Do not edit it to match. Either the corpus changed after\n"
              "the split was fixed (then the *corpus* is wrong), or pages were legitimately added\n"
              "(then they need their own file and a recorded reason).")
        sys.exit(1)

    if args.verify:
        sys.exit(f"--verify but {path} does not exist")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(fresh, indent=1) + "\n")
    print(f"wrote {path}")
    print(f"  {fresh['n']} pages → {SPLIT}, sha {fresh['ids_sha256'][:12]}")
    for k, v in fresh["n_by_corpus"].items():
        print(f"    {k:<12} {v:>5}")
    print("  upstream splits:", fresh["n_by_source_split"])
    print("\n⚠️  write-once from here. Every later artifact keys off these ids.")


if __name__ == "__main__":
    main()
