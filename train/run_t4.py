#!/usr/bin/env python3
"""Dataset vs. dataset at equal size: DocTwin-Det trained on AIForge-Doc-train, on an
equal-size DocTwin-Train sample, and on both; each scored on DocTwin-Bench and AIForge-Doc.

    python3 train/run_t4.py all --gpus 0,1,2
    python3 train/run_t4.py all --dry-run          # print every command
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_t5 as t5

REPO = t5.REPO
SEED = t5.SEED
VARIANTS = ["t4_aiforge", "t4_doctwin", "t4_both"]
AF_ROOT = "doctwin_data/aiforge_v1"
AF_TABLE = "train/aiforge_train"


def fakes_of(e: dict, edit_type: str) -> int:
    types = ["single", "multi"] if edit_type == "both" else [edit_type]
    return sum(1 for t in types if e.get(f"fake_{t}"))


def do_import(force: bool):
    if (REPO / AF_TABLE / "test.json").is_file() and not force:
        print(f"skip import: {AF_TABLE}/test.json exists (--force to redo)")
        return
    if not t5.DRY and not (REPO / AF_ROOT / "TrainingSet/images").is_dir():
        sys.exit(f"{AF_ROOT}/TrainingSet/images missing: download AIForge-Doc-v1 TrainingSet first")
    t5.sh([sys.executable, "eval/build_aiforge.py", "--root", AF_ROOT, "--split", "training", "--out", AF_TABLE],
          REPO / "train/outputs/t4_import.log")
    if not t5.DRY:
        print((REPO / "train/outputs/t4_import.log").read_text()[-3000:])


def aiforge_test_hashes(workers: int) -> list[int]:
    """phash of every AIForge-Doc test page (fakes, authentic, recovered) in eval_aiforge/test.json."""
    sys.path.insert(0, str(REPO / "eval"))
    from build_aiforge import _thumb
    from multiprocessing import Pool
    rows = json.load(open(REPO / "eval_aiforge/test.json"))
    jobs = [(r["id"], REPO / AF_ROOT / r["path"], True) for r in rows]
    with Pool(workers) as pool:
        return [int(ph, 16) for _, _, _, ph in pool.imap_unordered(_thumb, jobs, chunksize=8)]


def build_manifests(cfg: dict, n_want: int, max_ham: int, workers: int):
    edit_type = cfg.get("edit_type", "single")
    data_root = REPO / cfg["data_root"]
    t1 = json.load(open(REPO / cfg["train_json"]))
    t1_val = json.load(open(REPO / cfg["val_json"]))
    cache = int(str(t1[0]["real"]).split("/")[0].removeprefix("cache")) if str(t1[0]["real"]).startswith("cache") else 0
    if edit_type not in ("single", "both"):
        sys.exit(f"T1 edit_type {edit_type!r}: AIForge forgeries are single-field, T4 expects single or both")


    tab = json.load(open(REPO / AF_TABLE / "test.json"))
    neg = {r["doctwin_id"]: r for r in tab if r["role"] == "negative"}
    fakes = [r for r in tab if r["role"] == "fake"]
    af_test = aiforge_test_hashes(workers)

    def near(r):
        if r.get("hamming_test") is not None and r["hamming_test"] <= max_ham:
            return "near DocTwin-test"
        h = int(r["phash"], 16)
        if any((h ^ x).bit_count() <= max_ham for x in af_test):
            return "near AIForge-test"
        return None

    stats = collections.Counter(f"pair_kind:{r['pair_kind']}" for r in fakes)
    pairs = []
    for r in fakes:
        n = neg.get(r["doctwin_id"]) if r.get("twin_id") else None
        if n is None:
            stats["drop:no genuine page"] += 1
            continue
        why = near(r) or near(n)
        if why:
            stats[f"drop:{why}"] += 1
            continue
        pairs.append((r, n))
    stats["kept"] = len(pairs)


    pages = sorted({n["doctwin_id"] for _, n in pairs})
    rng = random.Random(SEED)
    rng.shuffle(pages)
    val_pages = set(pages[: max(1, len(pages) // 10)])
    af_train = [p for p in pairs if p[1]["doctwin_id"] not in val_pages]
    af_val = [p for p in pairs if p[1]["doctwin_id"] in val_pages]
    n = min(n_want, len(af_train))
    print("AIForge-train: " + json.dumps(dict(sorted(stats.items()))))
    print(f"AIForge-train pairs: {len(af_train)} train / {len(af_val)} val -> N = {n} pairs per run")


    cache_jobs = {}

    def place(rel: str, wh) -> tuple[str, float, float]:
        src = REPO / AF_ROOT / rel
        if cache:
            dst_rel = f"cache{cache}/aiforge_v1/{rel}"
            cache_jobs[dst_rel] = (src, data_root / dst_rel, cache)
            return dst_rel, cache / wh[0], cache / wh[1]
        return os.path.relpath(src, data_root), 1.0, 1.0

    def af_entry(fr, nr):
        fpath, sx, sy = place(fr["path"], fr["page_px"])
        npath, _, _ = place(nr["path"], nr["page_px"])
        e = {"id": f"{fr['id']}:A", "doctwin_id": nr["doctwin_id"], "split": "train",
             "source_dataset": fr["source_dataset"].lower(), "real": npath, "pair_kind": fr["pair_kind"],
             "fake_single": {"path": fpath, "generator": fr["generator"], "setting": "F2", "status": "ok",
                             "n_edits": 1, "tampered_bboxes": [[round(x * sx, 2), round(y * sy, 2),
                                                                round(w * sx, 2), round(h * sy, 2)]
                                                               for x, y, w, h in fr["tampered_bboxes"]]},
             "fake_multi": None}
        if cache:
            e["cache"] = {"size": cache, "orig_wh": fr["page_px"]}
        return e

    rng = random.Random(SEED)
    af_tr_entries = [af_entry(*p) for p in sorted(af_train, key=lambda p: p[0]["id"])]
    af_val_entries = [af_entry(*p) for p in af_val]
    rng.shuffle(af_tr_entries)


    by_page = collections.defaultdict(list)
    for e in t1:
        by_page[e["doctwin_id"]].append(e)
    order = sorted(by_page)
    rng.shuffle(order)

    def doctwin_n(k: int) -> list[dict]:
        out, got = [], 0
        for p in order:
            if got >= k:
                break
            out += by_page[p]
            got += sum(fakes_of(e, edit_type) for e in by_page[p])
        return out

    sets = {
        "t4_aiforge": (af_tr_entries[:n], af_val_entries),
        "t4_doctwin": (doctwin_n(n), t1_val),
        "t4_both": (af_tr_entries[: n // 2] + doctwin_n(n - n // 2), af_val_entries + t1_val),
    }
    if t5.DRY:
        print(f"(dry run) would write train/v2_t4_*/(train,val).json with N = {n}")
        return
    if cache_jobs:
        sys.path.insert(0, str(REPO / "train"))
        from build_manifest_v2 import _cache_one
        from multiprocessing import Pool
        with Pool(workers) as pool:
            wrote = sum(pool.imap_unordered(_cache_one, list(cache_jobs.values()), chunksize=16))
        print(f"cache{cache}: {wrote} AIForge images written ({len(cache_jobs)} used)")
    for v, (tr, va) in sets.items():
        t5.write_manifest(f"train/v2_{v}", tr, note=f"T4 {v}: N = {n} pairs (edit_type {edit_type})")
        json.dump(va, open(REPO / f"train/v2_{v}/val.json", "w"))
        nf = sum(fakes_of(e, edit_type) for e in tr)
        src = collections.Counter("aiforge" if "aiforge" in e["id"] or e["id"].startswith("af") else "doctwin"
                                  for e in tr)
        print(f"  {v}: {nf} training pairs ({dict(src)} entries), {len(va)} val entries")
    json.dump({"N": n, "aiforge_train": dict(stats), "aiforge_val_pairs": len(af_val),
               "max_hamming": max_ham, "edit_type": edit_type},
              open(REPO / "train/outputs/t4_data.json", "w"), indent=1)


def train(cfg: dict, only: list[str], gpus: list[str], force: bool):
    jobs = []
    for v in only:
        tag = f"{v}_s{SEED}"
        if (REPO / f"train/runs/{tag}/best.pth").is_file() and not force:
            print(f"skip train {tag}: best.pth exists (--force to redo)")
            continue
        if not t5.DRY and not (REPO / f"train/v2_{v}/train.json").is_file():
            sys.exit(f"train/v2_{v}/train.json missing: run the manifests stage first")
        cfg_v = {**cfg, "val_json": f"train/v2_{v}/val.json"}
        jobs.append((tag, t5.train_cmd(cfg_v, v, "{gpu}"), REPO / f"train/runs/log_{tag}.txt"))
    t5.run_parallel(jobs, gpus)


def score(name: str, tags: list[str]) -> dict:
    edir, outs, ids, _ = t5.EVALS[name]
    files = [f"{outs}/results_{t}.json" for t in tags if (REPO / outs / f"results_{t}.json").is_file()]
    if not files:
        return {}
    out = REPO / f"train/outputs/t4_summary_{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()
    t5.sh([sys.executable, "eval/metrics.py", *files, "--eval-dir", edir, "--ids", ids, "--compare",
           "--save", str(out)], REPO / f"train/outputs/t4_score_{name}.log")
    if t5.DRY:
        return {}
    return json.load(open(out)) if out.exists() else {}


def report(only: list[str]):
    tags = ["t1_flux_s0"] + [f"{v}_s{SEED}" for v in only]
    core, af = score("core", tags), score("aiforge", tags)
    if t5.DRY:
        return

    def macro(S, t):
        e = S.get(t)
        return e["macro"]["auc_mean"] if e and e.get("macro") else None

    def gen(S, t, g):
        e = S.get(t)
        v = [c["auc"] for k, c in (e or {}).get("cells", {}).items() if k.endswith(g) and c.get("auc") is not None]
        return sum(v) / len(v) if v else None

    rows = [{"tag": t, "core_macro": macro(core, t), "core FLUX": gen(core, t, "flux2-klein"),
             "core Qwen (held out)": gen(core, t, "qwen-image-edit"),
             "aiforge_macro": macro(af, t), "aiforge Gemini": gen(af, t, "aiforge-gemini"),
             "aiforge Ideogram": gen(af, t, "aiforge-ideogram")} for t in tags]
    json.dump(rows, open(REPO / "train/outputs/t4_report.json", "w"), indent=1)
    cols = list(rows[0])
    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        md.append("| " + " | ".join(f"{r[c]:.3f}" if isinstance(r[c], float) else str(r[c]) for c in cols) + " |")
    md += ["", "Same detector and settings, N training pairs each (train/outputs/t4_data.json).",
           "t1_flux_s0 trains on all of DocTwin-train (much larger): a reference, not part of the comparison.",
           "Each training set is in-distribution for one test set: read the cross cells (AIForge-trained on core, "
           "DocTwin-trained on AIForge-Doc) as the transfer result."]
    (REPO / "train/outputs/t4_report.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["import", "manifests", "train", "eval", "report", "all"])
    ap.add_argument("--gpus", default="0", help="comma list; one training run / eval job per GPU at a time")
    ap.add_argument("--only", default="", help=f"comma list of variants (default all: {','.join(VARIANTS)})")
    ap.add_argument("--n", type=int, default=3000, help="training pairs per run (capped by AIForge-train)")
    ap.add_argument("--max-hamming", type=int, default=10)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--force", action="store_true", help="redo import / training / eval even if outputs exist")
    ap.add_argument("--dry-run", action="store_true", help="print the commands, run nothing")
    a = ap.parse_args()
    t5.DRY = a.dry_run
    os.chdir(REPO)
    only = [v for v in (a.only.split(",") if a.only else VARIANTS) if v]
    bad = [v for v in only if v not in VARIANTS]
    if bad:
        sys.exit(f"unknown variant(s) {bad}; choose from {VARIANTS}")
    gpus = a.gpus.split(",")
    cfg = t5.t1_config()
    print(f"T1 settings ({t5.T1_CONFIG}): " + json.dumps({k: cfg[k] for k in sorted(cfg)}))
    if a.stage in ("import", "all"):
        do_import(a.force)
    if a.stage in ("manifests", "all"):
        build_manifests(cfg, a.n, a.max_hamming, a.workers)
    if a.stage in ("train", "all"):
        train(cfg, only, gpus, a.force)
    if a.stage in ("eval", "all"):
        t5.evaluate(only, gpus, a.force, trained_on=lambda v: {
            "t4_aiforge": "AIForge-Doc-v1 TrainingSet (gemini + ideogram), N pairs",
            "t4_doctwin": "train_v1/flux2-klein/F1+F2+F3, N pairs",
            "t4_both": "AIForge-Doc-v1 TrainingSet + train_v1/flux2-klein, N/2 + N/2 pairs"}[v])
    if a.stage in ("report", "all"):
        report(only)


if __name__ == "__main__":
    main()
