#!/usr/bin/env python3
"""DocTwin-Train renders -> the paired manifest `train/train.py` reads.

F2 and F3 forgeries are paired with their source page, F1 with the resized source page.
Only renders that passed the OCR check are used.

    python3 train/build_manifest_v2.py                     # FLUX, F1+F2+F3 -> train/v2/
"""

import argparse
import collections
import glob
import json
import sys
from pathlib import Path


def xyxy_to_xywh(b):
    x0, y0, x1, y1 = b
    return [x0, y0, x1 - x0, y1 - y0]


def _cache_one(job):
    src, dst, n = job
    if dst.is_file():
        return 0
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    dst.parent.mkdir(parents=True, exist_ok=True)
    img = Image.open(src).convert("RGB").resize((n, n), Image.BILINEAR)
    tmp = dst.with_name(dst.name + ".tmp")
    img.save(tmp, format="PNG", compress_level=1)
    tmp.replace(dst)
    return 1


def load_jsonl(paths):
    for p in paths:
        with open(p) as f:
            for ln in f:
                ln = ln.strip()
                if ln:
                    yield json.loads(ln)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="doctwin_data/train_v1")
    ap.add_argument("--gens", default="flux2-klein", help="comma list of generator names")
    ap.add_argument("--settings", default="F1,F2,F3")
    ap.add_argument("--include-qc-failed", action="store_true")
    ap.add_argument("--f1-real", choices=["negative", "source"], default="negative")
    ap.add_argument("--max-test-phash", type=int, default=None,
                    help="drop pages whose nearest test page is within this phash distance "
                         "(enrich/test_proximity.jsonl); default keeps all")
    ap.add_argument("--out", default="train/v2")
    ap.add_argument("--cache-size", type=int, default=0,
                    help="also write images squashed to NxN under <root>/cache<N>/ (see docstring)")
    ap.add_argument("--workers", type=int, default=16, help="processes for --cache-size")
    ap.add_argument("--skip-missing", action="store_true",
                    help="drop entries whose images are not on disk (e.g. DocILE before scripts/regen_docile.sh)")
    a = ap.parse_args()

    root = Path(a.root)
    gens = a.gens.split(",")
    settings = set(a.settings.split(","))
    keep_status = {"ok", "qc_failed"} if a.include_qc_failed else {"ok"}

    base = {r["doctwin_id"]: r for r in load_jsonl([root / "base.jsonl"])}
    split_ids = {s: set(json.load(open(root / "splits" / f"{s}.json"))["ids"]) for s in ("train", "val")}

    drop_near = set()
    if a.max_test_phash is not None:
        for r in load_jsonl([root / "enrich" / "test_proximity.jsonl"]):
            d = r.get("hamming")
            if d is not None and d <= a.max_test_phash:
                drop_near.add(r["doctwin_id"])

    negs = {}
    for r in load_jsonl(sorted(glob.glob(str(root / "fakes" / "negatives" / "*.jsonl")))):
        if r.get("status") == "ok":
            negs[r["doctwin_id"]] = r


    renders = collections.defaultdict(dict)
    stats = collections.Counter()
    for gen in gens:
        files = sorted(glob.glob(str(root / "fakes" / "renders" / f"train-{gen}-F*-g*.jsonl")))
        if not files:
            sys.exit(f"no render records for generator {gen!r} under {root}/fakes/renders")
        for r in load_jsonl(files):
            s = r.get("setting")
            if s not in settings:
                continue
            stats[f"{gen}:{s}:{r['status']}"] += 1
            if r["status"] in keep_status and r.get("path"):
                renders[(gen, r["doctwin_id"])][s] = r

    def fake(r, gen):
        return {"path": f"fakes/{r['path']}",
                "tampered_bboxes": [xyxy_to_xywh(b) for b in r["tampered_bboxes"]],
                "generator": gen, "setting": r["setting"], "status": r["status"],
                "n_edits": r.get("n_edits")}

    out = {"train": [], "val": []}
    for (gen, did), by in sorted(renders.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        split = "train" if did in split_ids["train"] else "val" if did in split_ids["val"] else None
        if split is None:
            stats["skip:not_in_split"] += 1
            continue
        if did in drop_near:
            stats["skip:near_test"] += 1
            continue
        real = base[did]["image"]["path"]
        if "F2" in by or "F3" in by:
            e = {"id": f"{did}:{gen}:A", "doctwin_id": did, "split": split,
                 "source_dataset": base[did]["source_dataset"], "real": real,
                 "fake_single": fake(by["F2"], gen) if "F2" in by else None,
                 "fake_multi": fake(by["F3"], gen) if "F3" in by else None}
            out[split].append(e)
        if "F1" in by:
            r = by["F1"]
            if a.f1_real == "source":
                twin = real
            else:
                n = negs.get(did)
                if n is None:
                    stats["skip:F1_no_negative"] += 1
                    continue
                if r.get("regen_model_px") and n.get("model_px") \
                        and list(n["model_px"]) != list(r["regen_model_px"]):
                    stats["skip:F1_negative_px_mismatch"] += 1
                    continue
                twin = f"fakes/{n['path']}"
            out[split].append({"id": f"{did}:{gen}:F1", "doctwin_id": did, "split": split,
                               "source_dataset": base[did]["source_dataset"], "real": twin,
                               "real_kind": "source" if twin == real else "matched_negative",
                               "fake_single": fake(r, gen), "fake_multi": None})

    if a.skip_missing:
        for split, rows in out.items():
            keep = []
            for e in rows:
                paths = [e["real"]] + [e[k]["path"] for k in ("fake_single", "fake_multi") if e.get(k)]
                if all((root / q).is_file() for q in paths):
                    keep.append(e)
                else:
                    stats[f"skip:missing_image:{e['source_dataset']}"] += 1
            out[split] = keep

    if a.cache_size:
        n = a.cache_size
        cdir = f"cache{n}"
        jobs = {}

        def to_cache(rel, did):
            jobs[rel] = (root / rel, root / cdir / rel, n)
            return f"{cdir}/{rel}"

        for rows in out.values():
            for e in rows:
                W, H = base[e["doctwin_id"]]["image"]["w"], base[e["doctwin_id"]]["image"]["h"]
                sx, sy = n / W, n / H
                e["real"] = to_cache(e["real"], e["doctwin_id"])
                for k in ("fake_single", "fake_multi"):
                    if e[k]:
                        e[k]["path"] = to_cache(e[k]["path"], e["doctwin_id"])
                        e[k]["tampered_bboxes"] = [[round(x * sx, 2), round(y * sy, 2),
                                                    round(w * sx, 2), round(h * sy, 2)]
                                                   for x, y, w, h in e[k]["tampered_bboxes"]]
                e["cache"] = {"size": n, "orig_wh": [W, H]}
        from multiprocessing import Pool
        try:
            from tqdm import tqdm
        except ImportError:
            def tqdm(it, **kw):
                return it
        with Pool(a.workers) as pool:
            wrote = sum(tqdm(pool.imap_unordered(_cache_one, list(jobs.values()), chunksize=16),
                             total=len(jobs), unit="img", desc=f"cache{n}"))
        stats[f"cache{n}:written"] = wrote
        stats[f"cache{n}:images"] = len(jobs)

    od = Path(a.out)
    od.mkdir(parents=True, exist_ok=True)
    summary = {"args": vars(a), "render_status": dict(sorted(stats.items()))}
    for split, rows in out.items():
        json.dump(rows, open(od / f"{split}.json", "w"))
        c = collections.Counter()
        for e in rows:
            for k in ("fake_single", "fake_multi"):
                if e[k]:
                    c[e[k]["setting"]] += 1
        summary[split] = {"entries": len(rows), "fakes_by_setting": dict(sorted(c.items())),
                          "pages": len({e["doctwin_id"] for e in rows})}
    json.dump(summary, open(od / "summary.json", "w"), indent=2)
    print(json.dumps(summary, indent=2))
    if a.f1_real == "negative" and "F1" in settings and stats["skip:F1_no_negative"]:
        print(f"⚠️  {stats['skip:F1_no_negative']} F1 renders skipped: no matched negative yet "
              f"(bash scripts/setup_data.sh train)", file=sys.stderr)


if __name__ == "__main__":
    main()
