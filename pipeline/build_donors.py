#!/usr/bin/env python3
"""Stage 4: the donor pool. Collects field values by type and format, so a replacement
value comes from the same field of another document in the same split.

    python3 pipeline/build_donors.py --out doctwin_data/real
    python3 pipeline/build_donors.py --out doctwin_data/real --report
"""

from __future__ import annotations

import argparse
import collections
import gzip
import json
import re
import sys
from pathlib import Path

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(it, **kw):
        return it

POOL_VERSION = "donors-v1"


DOC_TYPE_MERGE = {
    "order": "purchase_order",
    "order_worksheet": "purchase_order",
    "order_confirmation": "purchase_order",
    "order_confirmatio": "purchase_order",
}


MIN_LEN = 1
MAX_LEN = 120


def sig(s: str) -> str:
    """Character-class signature: digits → 9, upper → A, lower → a, everything else kept."""
    out = []
    for ch in s:
        out.append("9" if ch.isdigit() else "A" if ch.isupper()
                   else "a" if ch.islower() else ch)
    return "".join(out)


def sig_loose(s: str) -> str:
    """Signature with runs collapsed: `99/99/9999` → `9/9/9`. Groups format families."""
    return re.sub(r"(.)\1+", r"\1", sig(s))


SPLIT = {"name": "test"}


def load_pages(out: Path) -> dict[str, str]:
    """doctwin_id → source_dataset, restricted to the ids in splits/<split>.json."""
    sp = out / "splits" / f"{SPLIT['name']}.json"
    if not sp.is_file():
        sys.exit(f"no {sp} — run pipeline/build_splits.py first; the split is the authority "
                 "on which pages exist")
    ids = set(json.load(sp.open())["ids"])
    pages = {}
    for ln in (out / "base.jsonl").open():
        r = json.loads(ln)
        if r["doctwin_id"] in ids:
            pages[r["doctwin_id"]] = r["source_dataset"]
    missing = ids - set(pages)
    if missing:
        sys.exit(f"{len(missing)} id(s) in the split are absent from base.jsonl: "
                 f"{sorted(missing)[:5]} — the two disagree, fix that before building a pool")
    return pages


def harvest(out: Path, pages: dict[str, str]) -> list[dict]:
    """One row per grounded field value, with its bucket coordinates."""
    kvdir = out / "enrich" / "structure" / "kv"
    rows, skipped = [], collections.Counter()
    for did in tqdm(sorted(pages), desc="reading sidecars", unit="page"):
        p = kvdir / f"{did}.json.gz"
        if not p.is_file():
            skipped["no_sidecar"] += 1
            continue
        with gzip.open(p, "rt") as fh:
            d = json.load(fh)
        lang = d["doc"]["language_primary"] or "und"
        dtype = DOC_TYPE_MERGE.get(d["doc"]["type"], d["doc"]["type"])
        for f in d["fields"]:
            if not f["grounded"]:
                skipped["ungrounded"] += 1
                continue
            v = (f["value_text"] or "").strip()
            if not (MIN_LEN <= len(v) <= MAX_LEN):
                skipped["length"] += 1
                continue
            rows.append({"did": did, "corpus": pages[did], "vt": f["value_type"],
                         "lang": lang, "dtype": dtype, "v": v,
                         "rel": f["forgery_relevance"]})
    if skipped:
        print(f"  skipped: {dict(skipped)}")
    return rows


def build(rows: list[dict]) -> list[dict]:
    """Aggregate into buckets at all three rungs of the ladder."""
    RUNGS = [
        ("vt_lang_dtype", lambda r: (r["vt"], r["lang"], r["dtype"])),
        ("vt_lang", lambda r: (r["vt"], r["lang"])),
        ("vt", lambda r: (r["vt"],)),
    ]
    buckets = []
    for rung, keyfn in RUNGS:
        agg: dict[tuple, dict[str, set]] = collections.defaultdict(
            lambda: collections.defaultdict(set))
        for r in rows:
            agg[keyfn(r)][r["v"]].add(r["did"])
        for key, values in agg.items():
            vals = []
            for v, dids in sorted(values.items()):
                vals.append({"v": v, "sig": sig(v), "sig_loose": sig_loose(v),
                             "len": len(v), "n_pages": len(dids),
                             "pages": sorted(dids)})
            dist = collections.Counter(x["sig_loose"] for x in vals)
            buckets.append({
                "rung": rung,
                "key": list(key),
                "n_values": len(vals),
                "n_occurrences": sum(x["n_pages"] for x in vals),


                "sig_dist": dict(dist.most_common(24)),
                "values": vals,
            })
    return buckets


def report(buckets: list[dict], rows: list[dict]) -> None:
    print(f"\n{len(rows)} grounded values, {len({r['v'] for r in rows})} distinct")
    by_rung = collections.defaultdict(list)
    for b in buckets:
        by_rung[b["rung"]].append(b)
    for rung in ("vt_lang_dtype", "vt_lang", "vt"):
        bs = by_rung[rung]
        idx = {tuple(b["key"]): b["n_values"] for b in bs}
        keyfn = {"vt_lang_dtype": lambda r: (r["vt"], r["lang"], r["dtype"]),
                 "vt_lang": lambda r: (r["vt"], r["lang"]),
                 "vt": lambda r: (r["vt"],)}[rung]
        thin = sum(1 for r in rows if idx[keyfn(r)] < 10)
        sizes = sorted(b["n_values"] for b in bs)
        print(f"  {rung:<16} {len(bs):>4} buckets   "
              f"values p10={sizes[len(sizes) // 10]:<5} p50={sizes[len(sizes) // 2]:<5} "
              f"max={sizes[-1]:<6} fields in a <10-donor bucket {100 * thin / len(rows):.1f}%")

    print("\n  value_type          values   occurrences   distinct sig_loose")
    for vt, bs in sorted(((tuple(b["key"])[0], b) for b in by_rung["vt"]), key=lambda x: -x[1]["n_values"]):
        print(f"  {vt:<18} {bs['n_values']:>7} {bs['n_occurrences']:>13}   "
              f"{len(bs['sig_dist'])}+")


def explain(buckets: list[dict], key: list[str]) -> None:
    rung = {1: "vt", 2: "vt_lang", 3: "vt_lang_dtype"}[len(key)]
    hit = next((b for b in buckets if b["rung"] == rung and b["key"] == key), None)
    if not hit:
        sys.exit(f"no bucket {key} at rung {rung}")
    print(f"bucket {key} ({rung}): {hit['n_values']} values, "
          f"{hit['n_occurrences']} occurrences")
    print("  top format families:")
    for s, n in list(hit["sig_dist"].items())[:10]:
        print(f"    {s:<24} {n}")
    print("  sample values:")
    for v in hit["values"][:12]:
        print(f"    {v['v']!r:<40} sig={v['sig']:<24} pages={v['n_pages']}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="doctwin_data/real",
                    help="corpus root, relative to the current directory")
    ap.add_argument("--report", action="store_true", help="read an existing pool and describe it")
    ap.add_argument("--explain", nargs="+", metavar="KEY",
                    help="describe one bucket: value_type [language [doc_type]]")
    ap.add_argument("--split", default="test",
                    help="splits/<name>.json whose pages donate values: `test`, or `trainval` in the "
                         "training tree (so training donors never come from test pages)")
    args = ap.parse_args()
    SPLIT["name"] = args.split

    out = Path(args.out)


    pool_path = out / "donors" / ("pool.jsonl.gz" if args.split == "test"
                                  else f"pool-{args.split}.jsonl.gz")

    if args.report or args.explain:
        if not pool_path.is_file():
            sys.exit(f"no {pool_path} — build it first")
        with gzip.open(pool_path, "rt") as fh:
            head = json.loads(fh.readline())
            buckets = [json.loads(ln) for ln in fh if ln.strip()]
        print(f"{pool_path}  {head['version']}  built from {head['n_pages']} pages")
        if args.explain:
            explain(buckets, args.explain)
        else:
            rows = harvest(out, load_pages(out))
            report(buckets, rows)
        return

    pages = load_pages(out)
    print(f"{len(pages)} pages in the split")
    rows = harvest(out, pages)
    buckets = build(rows)
    if not buckets:
        sys.exit(f"no donor values harvested from {out}/enrich/structure — run the OCR and structure "
                 f"stages first")
    report(buckets, rows)

    pool_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(pool_path, "wt") as fh:
        fh.write(json.dumps({
            "version": POOL_VERSION,
            "split": args.split,
            "n_pages": len(pages),
            "n_values": len(rows),
            "n_distinct": len({r["v"] for r in rows}),
            "n_buckets": len(buckets),
            "doc_type_merge": DOC_TYPE_MERGE,
            "rungs": ["vt_lang_dtype", "vt_lang", "vt"],
            "note": "disjointness is a property of a draw, not of this pool — the planner must "
                    "reject a donor equal to the target string or occurring on the target page",
        }) + "\n")
        for b in buckets:
            fh.write(json.dumps(b, ensure_ascii=False) + "\n")
    print(f"\nwrote {pool_path}  ({pool_path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
