#!/usr/bin/env python3
"""Leave one corpus out: DocTwin-Det trained without one source corpus, every run at the
same number of pages, plus a control drawn from all four.

    python3 train/run_t6.py all --gpus 0,1,2,3
    python3 train/run_t6.py report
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
CORPORA = ["docile", "cord", "wildreceipt", "xfund"]
VARIANTS = [f"t6_no_{c}" for c in CORPORA] + ["t6_all"]


def corpus_of(variant: str) -> str | None:
    return variant.removeprefix("t6_no_") if variant.startswith("t6_no_") else None


def build_manifests(cfg: dict, only: list[str]):
    t1 = json.load(open(REPO / cfg["train_json"]))
    val = json.load(open(REPO / cfg["val_json"]))
    found = sorted({e["source_dataset"] for e in t1})
    if found != sorted(CORPORA):
        sys.exit(f"T1's training corpora are {found}; T6 expects {sorted(CORPORA)}. Update CORPORA.")

    pages = collections.defaultdict(set)
    for e in t1:
        pages[e["source_dataset"]].add(e["doctwin_id"])
    n_pages = min(sum(len(pages[c]) for c in CORPORA if c != held) for held in CORPORA)
    print("T1 training pages per corpus: " + json.dumps({c: len(pages[c]) for c in CORPORA})
          + f" -> every T6 run trains on {n_pages} pages")

    for v in only:
        held = corpus_of(v)
        pool = sorted(p for c in CORPORA if c != held for p in pages[c])
        keep = set(random.Random(SEED).sample(pool, n_pages))
        rows = [e for e in t1 if e["doctwin_id"] in keep]
        vrows = [e for e in val if e["source_dataset"] != held]
        note = (f"T1 manifest without {held}, {n_pages} pages" if held
                else f"control: {n_pages} pages from all corpora")
        if t5.DRY:
            print(f"(dry run) would write train/v2_{v}/train.json + val.json: {note}")
            continue
        t5.write_manifest(f"train/v2_{v}", rows, note=note)
        json.dump(vrows, open(REPO / f"train/v2_{v}/val.json", "w"))
        by_c = collections.Counter(e["source_dataset"] for e in rows)
        print(f"  {v}: train entries by corpus {dict(by_c)}, val entries {len(vrows)} (of {len(val)})")
        if held:
            assert held not in by_c and all(e["source_dataset"] != held for e in vrows)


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
    out = REPO / f"train/outputs/t6_summary_{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()
    t5.sh([sys.executable, "eval/metrics.py", *files, "--eval-dir", edir, "--ids", ids, "--compare",
           "--strata", "source_dataset", "--save", str(out)], REPO / f"train/outputs/t6_score_{name}.log")
    if t5.DRY:
        return {}
    return json.load(open(out)) if out.exists() else {}


def report(only: list[str]):
    tags = ["t1_flux_s0"] + [f"{v}_s{SEED}" for v in only]
    core, af = score("core", tags), score("aiforge", tags)
    if t5.DRY:
        return

    def strat(S, t, c):
        b = ((S.get(t) or {}).get("strata") or {}).get("source_dataset", {}).get(c) or {}
        return b.get("auc")

    def macro(S, t):
        e = S.get(t)
        return e["macro"]["auc_mean"] if e and e.get("macro") else None

    test_corpora = CORPORA + ["sroie", "ghega"]
    rows = []
    for t in tags:
        r = {"tag": t, "core_macro": macro(core, t)}
        r.update({f"core {c}": strat(core, t, c) for c in test_corpora})
        r["aiforge_macro"] = macro(af, t)
        r.update({f"aiforge {c}": strat(af, t, c) for c in ("cord", "wildreceipt", "xfund", "sroie")})
        rows.append(r)


    ctrl = f"t6_all_s{SEED}"
    head = []
    for c in CORPORA:
        lo = f"t6_no_{c}_s{SEED}"
        seen, unseen = strat(core, ctrl, c), strat(core, lo, c)
        head.append({"corpus": c, "AUC seen (t6_all)": seen, "AUC unseen (t6_no_c)": unseen,
                     "drop": (seen - unseen) if seen is not None and unseen is not None else None})
    json.dump({"per_run": rows, "seen_vs_unseen": head}, open(REPO / "train/outputs/t6_report.json", "w"), indent=1)

    def table(rs):
        cols = list(dict.fromkeys(k for r in rs for k in r))
        md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        for r in rs:
            md.append("| " + " | ".join(f"{r.get(c):.3f}" if isinstance(r.get(c), float) else str(r.get(c, ""))
                                        for c in cols) + " |")
        return md

    md = ["## Seen vs unseen corpus (core, same training size)", *table(head), "",
          "## Every run (core per-corpus AUC pools all scopes and generators, twin-matched)", *table(rows), "",
          "t1_flux_s0 trains on all pages (3x the T6 size); compare T6 runs with t6_all, not with T1.",
          "SROIE and Ghega are unseen for every run. AIForge corpora are small (XFUND n≈18): read them as rough."]
    (REPO / "train/outputs/t6_report.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print("\nwrote train/outputs/t6_report.{json,md}; scores in train/outputs/t6_summary_{core,aiforge}.json")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["manifests", "train", "eval", "report", "all"])
    ap.add_argument("--gpus", default="0", help="comma list; one training run / eval job per GPU at a time")
    ap.add_argument("--only", default="", help=f"comma list of variants (default all: {','.join(VARIANTS)})")
    ap.add_argument("--force", action="store_true", help="redo training / eval even if outputs exist")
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
    if a.stage in ("manifests", "all"):
        build_manifests(cfg, only)
    if a.stage in ("train", "all"):
        train(cfg, only, gpus, a.force)
    if a.stage in ("eval", "all"):
        t5.evaluate(only, gpus, a.force)
    if a.stage in ("report", "all"):
        report(only)


if __name__ == "__main__":
    main()
