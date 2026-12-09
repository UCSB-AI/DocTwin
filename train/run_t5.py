#!/usr/bin/env python3
"""Recipe switches: DocTwin-Det retrained with one part of the recipe turned off
(matched F1 negatives, the OCR check, twin pairing). Settings come from `configs/doctwin_det.json`.

    python3 train/run_t5.py all --gpus 0,1,2,3
    python3 train/run_t5.py report
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import random
import shlex
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
T1_CONFIG = REPO / "configs/doctwin_det.json"
T1_SEEDS = ["t1_flux_s0", "t1_flux_s1", "t1_flux_s2"]
VARIANTS = ["t5a_negsource", "t5b_qcoff", "t5c_twin_half", "t5c_otherpage"]
SEED = 0
DRY = False


def sh(cmd: list[str], log: Path | None = None, wait: bool = True):
    """Run a command from the repo root. With wait=False, return the Popen (output to `log`)."""
    print("$ " + " ".join(shlex.quote(c) for c in cmd) + (f"  > {log}" if log else ""), flush=True)
    if DRY:
        return None
    out = None
    if log:
        log.parent.mkdir(parents=True, exist_ok=True)
        out = open(log, "w")
    if not wait:
        return subprocess.Popen(cmd, cwd=REPO, stdout=out, stderr=subprocess.STDOUT)
    subprocess.run(cmd, cwd=REPO, check=True, stdout=out, stderr=subprocess.STDOUT if out else None)
    return None


def t1_config() -> dict:
    """DocTwin-Det's training settings; every ablation copies them and changes one thing."""
    return json.load(open(T1_CONFIG))


def kind(entry: dict) -> str:
    return "F1" if entry["id"].endswith(":F1") else "A"


def build_manifests(cfg: dict, only: list[str]):
    t1_train = REPO / cfg["train_json"]
    data_root = cfg["data_root"]
    cache = 0
    t1 = json.load(open(t1_train))
    if t1 and str(t1[0]["real"]).startswith("cache"):
        cache = int(str(t1[0]["real"]).split("/")[0].removeprefix("cache"))

    base_args = ["--root", data_root, "--cache-size", str(cache)] if cache else ["--root", data_root]
    summ = t1_train.parent / "summary.json"
    if summ.is_file():
        ba = json.load(open(summ)).get("args", {})
        base_args = ["--root", ba.get("root", data_root), "--gens", ba.get("gens", "flux2-klein"),
                     "--settings", ba.get("settings", "F1,F2,F3")]
        if ba.get("max_test_phash") is not None:
            base_args += ["--max-test-phash", str(ba["max_test_phash"])]
        if ba.get("cache_size"):
            base_args += ["--cache-size", str(ba["cache_size"])]
        for flag in ("include_qc_failed",):
            if ba.get(flag):
                sys.exit(f"T1's manifest was built with --{flag.replace('_', '-')}; T5 assumes it was not")
        if ba.get("f1_real", "negative") != "negative":
            sys.exit("T1's manifest was not built with matched F1 negatives; T5 assumes it was")
    else:
        print(f"⚠️ {summ} not found: rebuilding with builder defaults + cache {cache or 'none'}")
    print(f"T1 manifest {t1_train}: {len(t1)} entries "
          f"({collections.Counter(kind(e) for e in t1)}), data root {data_root}, cache {cache or 'none'}")

    if "t5a_negsource" in only:
        sh([sys.executable, "train/build_manifest_v2.py", *base_args, "--f1-real", "source",
            "--out", "train/v2_t5a_negsource"])

    if "t5b_qcoff" in only:
        sh([sys.executable, "train/build_manifest_v2.py", *base_args, "--include-qc-failed",
            "--out", "train/v2_t5b_qcoff_full"])
        if not DRY:
            full = json.load(open(REPO / "train/v2_t5b_qcoff_full/train.json"))
            want = collections.Counter(kind(e) for e in t1)
            rng = random.Random(SEED)
            out = []
            for k, n in want.items():
                pool = sorted((e for e in full if kind(e) == k), key=lambda e: e["id"])
                if len(pool) < n:
                    sys.exit(f"qc-off manifest has only {len(pool)} {k} entries, T1 has {n}")
                out += rng.sample(pool, n)
            write_manifest("train/v2_t5b_qcoff", out, note="qc-off, subsampled to T1's entry count per kind")

    if any(v.startswith("t5c") for v in only) and not DRY:
        pages = sorted({e["doctwin_id"] for e in t1})
        rng = random.Random(SEED)
        rng.shuffle(pages)
        half_a = set(pages[: len(pages) // 2])
        a_entries = [e for e in t1 if e["doctwin_id"] in half_a]
        b_entries = [e for e in t1 if e["doctwin_id"] not in half_a]
        write_manifest("train/v2_t5c_twin_half", a_entries, note="T1 manifest, page half A")
        other = []
        short = collections.Counter()
        for k in ("A", "F1"):
            need = [e for e in a_entries if kind(e) == k]
            donors = sorted({e["real"] for e in b_entries if kind(e) == k})
            rng.shuffle(donors)
            for i, e in enumerate(need):
                if i >= len(donors):
                    short[k] += 1
                d = donors[i % len(donors)]
                other.append({**e, "real": d, "real_from_other_page": True})
        if short:
            print(f"⚠️ fewer half-B negatives than half-A entries ({dict(short)}): some negatives are reused, "
                  "so the 'other page' run has slightly fewer distinct negatives than its control")
        write_manifest("train/v2_t5c_otherpage", other, note="half-A forgeries, negatives from half-B pages")
        overlap = {e["doctwin_id"] for e in a_entries} & {e["doctwin_id"] for e in b_entries}
        assert not overlap
    elif any(v.startswith("t5c") for v in only):
        print("(dry run) would write train/v2_t5c_twin_half and train/v2_t5c_otherpage from the T1 manifest")


def write_manifest(out: str, rows: list[dict], note: str):
    od = REPO / out
    od.mkdir(parents=True, exist_ok=True)
    json.dump(rows, open(od / "train.json", "w"))
    fakes = collections.Counter()
    for e in rows:
        for k in ("fake_single", "fake_multi"):
            if e.get(k):
                fakes[e[k]["setting"] + ("/qc_failed" if e[k].get("status") == "qc_failed" else "")] += 1
    s = {"note": note, "entries": len(rows), "pages": len({e["doctwin_id"] for e in rows}),
         "negatives": len({e["real"] for e in rows}), "fakes_by_setting": dict(sorted(fakes.items())),
         "entries_by_kind": dict(collections.Counter(kind(e) for e in rows))}
    json.dump(s, open(od / "summary.json", "w"), indent=2)
    print(f"wrote {out}/train.json: {json.dumps(s)}")


def train_cmd(cfg: dict, variant: str, gpu: str) -> list[str]:
    tag = f"{variant}_s{SEED}"
    override = {"train_json": f"train/v2_{variant}/train.json", "out": f"train/runs/{tag}",
                "gpu": gpu, "seed": SEED, "resume": False, "limit": None}
    c = {**cfg, **override}
    cmd = [sys.executable, "train/train.py"]
    for k, v in c.items():
        if v is None or k in ("resume",):
            continue
        if k == "seg_on_fakes_only":
            if v is False:
                cmd.append("--seg-on-all")
            continue
        if isinstance(v, bool):
            if v:
                cmd.append("--" + k.replace("_", "-"))
            continue
        cmd += ["--" + k.replace("_", "-"), str(v)]
    return cmd


def run_parallel(jobs: list[tuple[str, list[str], Path]], gpus: list[str]):
    """jobs: (name, cmd-with-GPU-placeholder '{gpu}', log). One job per GPU at a time."""
    free, running = list(gpus), []
    queue = list(jobs)
    while queue or running:
        while queue and free:
            name, cmd, log = queue.pop(0)
            g = free.pop(0)
            p = sh([c.replace("{gpu}", g) for c in cmd], log, wait=False)
            running.append((name, g, p, log))
        if DRY:
            running.clear(); free = list(gpus); continue
        time.sleep(20)
        for item in list(running):
            name, g, p, log = item
            if p.poll() is not None:
                running.remove(item); free.append(g)
                print(f"{'✓' if p.returncode == 0 else '✗ FAILED'} {name} (GPU {g}, exit {p.returncode}, log {log})",
                      flush=True)


def train(cfg: dict, only: list[str], gpus: list[str], force: bool):
    jobs = []
    for v in only:
        tag = f"{v}_s{SEED}"
        if (REPO / f"train/runs/{tag}/best.pth").is_file() and not force:
            print(f"skip train {tag}: best.pth exists (--force to redo)")
            continue
        if not DRY and not (REPO / f"train/v2_{v}/train.json").is_file():
            sys.exit(f"train/v2_{v}/train.json missing: run the manifests stage first")
        jobs.append((tag, train_cmd(cfg, v, "{gpu}"), REPO / f"train/runs/log_{tag}.txt"))
    run_parallel(jobs, gpus)


EVALS = {
    "core": ("eval", "output_core", "eval/core_entries.txt", None),
    "aiforge": ("eval_aiforge", "output_aiforge", "eval_aiforge/exact_ids.txt", "doctwin_data/aiforge_v1"),
}


def evaluate(only: list[str], gpus: list[str], force: bool, trained_on=None):
    """trained_on: variant -> label recorded on every result row (default: T1's data + the variant)."""
    jobs = []
    for v in only:
        tag = f"{v}_s{SEED}"
        ckpt = REPO / f"train/runs/{tag}/best.pth"
        if not ckpt.is_file() and not DRY:
            print(f"✗ skip eval {tag}: {ckpt} missing (did training finish? see train/runs/log_{tag}.txt)")
            continue
        for name, (edir, outs, ids, root) in EVALS.items():
            if (REPO / outs / f"results_{tag}.json").is_file() and not force:
                print(f"skip eval {tag} on {name}: results exist (--force to redo)")
                continue
            cmd = [sys.executable, "eval/baselines/run_doctwin_det.py", "--ckpt", str(ckpt.relative_to(REPO)),
                   "--tag", tag, "--gpu", "{gpu}", "--eval-dir", edir, "--outputs", outs, "--ids", ids,
                   "--trained-on", trained_on(v) if trained_on else f"train_v1/flux2-klein/F1+F2+F3 ({v})"]
            if root:
                cmd += ["--data-root", root]
            jobs.append((f"{tag}@{name}", cmd, REPO / f"logs/eval/{tag}_{name}.log"))
    run_parallel(jobs, gpus)


def score(name: str, tags: list[str]) -> dict:
    edir, outs, ids, _ = EVALS[name]
    files = [f"{outs}/results_{t}.json" for t in tags if (REPO / outs / f"results_{t}.json").is_file()]
    if not files:
        return {}
    out = REPO / f"train/outputs/t5_summary_{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()
    sh([sys.executable, "eval/metrics.py", *files, "--eval-dir", edir, "--ids", ids, "--compare",
        "--save", str(out)], REPO / f"train/outputs/t5_score_{name}.log")
    if DRY:
        return {}
    return json.load(open(out)) if out.exists() else {}


def flag_rates(tag: str) -> dict:
    """Share of genuine pages flagged at the model's 0.5 threshold, by kind of genuine page (core)."""
    f = REPO / "output_core" / f"results_{tag}.json"
    if not f.is_file():
        return {}
    ids = set((REPO / "eval/core_entries.txt").read_text().split())
    c = collections.defaultdict(lambda: [0, 0])
    for r in json.load(open(f)):
        if r["id"] in ids and r.get("role") == "negative" and r.get("score") is not None:
            k = "resized genuine" if "@resample" in r["id"] else "untouched genuine"
            c[k][0] += r["score"] > 0.5
            c[k][1] += 1
    return {k: round(a / n, 4) for k, (a, n) in c.items() if n}


def report(only: list[str]):
    tags = T1_SEEDS + [f"{v}_s{SEED}" for v in only]
    core, af = score("core", tags), score("aiforge", tags)
    if DRY:
        return
    def macro(S, t):
        e = S.get(t)
        return e["macro"]["auc_mean"] if e and e.get("macro") else None

    def cells(S, t, gen):
        e = S.get(t)
        if not e:
            return None
        v = [c["auc"] for k, c in e["cells"].items() if k.endswith(gen) and c.get("auc") is not None]
        return sum(v) / len(v) if v else None

    rows = []
    for t in tags:
        rows.append({"tag": t, "core_macro": macro(core, t),
                     "core_seen_FLUX": cells(core, t, "flux2-klein"),
                     "core_heldout_Qwen": cells(core, t, "qwen-image-edit"),
                     "core_F1_Qwen": (core.get(t) or {}).get("cells", {}).get("F1/qwen-image-edit", {}).get("auc"),
                     "aiforge_macro": macro(af, t), **{f"flagged {k}": v for k, v in flag_rates(t).items()}})
    json.dump(rows, open(REPO / "train/outputs/t5_report.json", "w"), indent=1)
    cols = list(dict.fromkeys(k for r in rows for k in r))
    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        md.append("| " + " | ".join(f"{r.get(c):.3f}" if isinstance(r.get(c), float) else str(r.get(c, "")) for c in cols) + " |")
    md.append("\nRead t5a/t5b against T1 (same size); t5c_otherpage against t5c_twin_half (half the pages each).")
    md.append("Prediction for t5a (matched negatives off): it flags far more *resized* genuine pages than T1.")
    (REPO / "train/outputs/t5_report.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print("\nwrote train/outputs/t5_report.{json,md}; scores in train/outputs/t5_summary_{core,aiforge}.json")


def main():
    global DRY
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["manifests", "train", "eval", "report", "all"])
    ap.add_argument("--gpus", default="0", help="comma list; one training run / eval job per GPU at a time")
    ap.add_argument("--only", default="", help=f"comma list of variants (default all: {','.join(VARIANTS)})")
    ap.add_argument("--force", action="store_true", help="redo training / eval even if outputs exist")
    ap.add_argument("--dry-run", action="store_true", help="print the commands, run nothing")
    a = ap.parse_args()
    DRY = a.dry_run
    os.chdir(REPO)
    only = [v for v in (a.only.split(",") if a.only else VARIANTS) if v]
    bad = [v for v in only if v not in VARIANTS]
    if bad:
        sys.exit(f"unknown variant(s) {bad}; choose from {VARIANTS}")
    gpus = a.gpus.split(",")
    cfg = t1_config()
    print(f"T1 settings ({T1_CONFIG}): " + json.dumps({k: cfg[k] for k in sorted(cfg)}))
    if a.stage in ("manifests", "all"):
        build_manifests(cfg, only)
    if a.stage in ("train", "all"):
        train(cfg, only, gpus, a.force)
    if a.stage in ("eval", "all"):
        evaluate(only, gpus, a.force)
    if a.stage in ("report", "all"):
        report(only)


if __name__ == "__main__":
    main()
