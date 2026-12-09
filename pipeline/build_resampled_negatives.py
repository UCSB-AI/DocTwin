#!/usr/bin/env python3
"""F1's matched negative: each real page put through the same resize round trip as F1, with no generator.

Without it, F1 could be detected from the resize alone.

    python3 pipeline/build_resampled_negatives.py --regen-px 1024
    python3 pipeline/build_resampled_negatives.py --report
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import sys
from pathlib import Path

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(it, **kw):
        return it

STAGE = "resampled_negative"


STAGE_VERSION = "build_resampled_negatives.py/1.1"


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(ln) for ln in p.open() if ln.strip()] if p.is_file() else []


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


SIZE_MULTIPLE = 16


def model_px_for(w: int, h: int, cap: int) -> tuple[int, int]:
    """The size `run_edits.render_page` actually feeds the model in `--mode regen`."""
    sc = min(1.0, cap / max(w, h))
    m = SIZE_MULTIPLE
    return (max(m, int(w * sc) // m * m), max(m, int(h * sc) // m * m))


def fingerprint_of(stage_version: str, cap: int, model_px, src_sha) -> str:
    """The one definition. Resume and write both call it, so they cannot drift apart."""
    return hashlib.sha256(
        f"{stage_version}|{cap}|{list(model_px)}|{src_sha}".encode()).hexdigest()


def resample(img, cap: int, model_px=None):
    """The round trip `run_edits.render_page` performs in `--mode regen`, minus the model."""
    from PIL import Image
    w, h = img.size
    tw, th = tuple(model_px) if model_px else model_px_for(w, h, cap)
    if (tw, th) == (w, h):
        return img.copy(), 1.0
    small = img.resize((tw, th), Image.LANCZOS)
    return small.resize((w, h), Image.LANCZOS), round(tw / w, 4)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="doctwin_data/real", help="real corpus root (read)")
    ap.add_argument("--fakes", default="doctwin_data/fakes", help="where negatives are written")
    ap.add_argument("--regen-px", type=int, default=1024,
                    help="MUST match the --regen-px the F1 renders used, or the negative is not "
                         "matched and the control is void")
    ap.add_argument("--ids", help="comma-separated doctwin_ids, or @file")
    ap.add_argument("--shard", default="shard-00.jsonl")
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None

    out, fakes = Path(a.out), Path(a.fakes)
    tag = f"resample{a.regen_px}"
    dest = fakes / "negatives" / tag
    shard = fakes / "negatives" / f"{tag}-{a.shard}"
    rows = {r["doctwin_id"]: r for r in read_jsonl(shard)}

    if a.report:
        if not rows:
            return print("no rows yet") or 0
        st = collections.Counter(r["status"] for r in rows.values())
        print(f"{len(rows)} negatives [{tag}]: " + ", ".join(f"{k} {v}" for k, v in st.items()))
        sc = {r.get("resample_scale") for r in rows.values()}
        print(f"  scales: {sorted(x for x in sc if x)}")
        by = collections.Counter(r["source_dataset"] for r in rows.values())
        print("  by corpus: " + ", ".join(f"{k} {v}" for k, v in sorted(by.items())))
        return 0

    base = {r["doctwin_id"]: r for r in read_jsonl(out / "base.jsonl")}
    ids = sorted(base)
    if a.ids:
        want = set(Path(a.ids[1:]).read_text().split() if a.ids.startswith("@")
                   else a.ids.split(","))
        ids = [i for i in ids if i in want]

    if a.verify:
        bad = collections.Counter()
        for did in tqdm(ids, unit="pg"):
            r = rows.get(did)
            if not r or r["status"] != "ok":
                bad["missing"] += 1
                continue
            fp = fakes / r["path"]
            if not fp.is_file():
                bad["file_missing"] += 1
                continue
            real = Image.open(out / base[did]["image"]["path"])
            neg = Image.open(fp)
            if real.size != neg.size:
                bad["size_mismatch"] += 1


            import numpy as np
            again, _ = resample(real.convert("RGB"), a.regen_px)
            if float(np.abs(np.asarray(again, dtype=float)
                            - np.asarray(neg.convert("RGB"), dtype=float)).max()) > 0:
                bad["not_reproducible"] += 1
        print(f"verified {len(ids)} pages against {tag}")
        if bad:
            for k, v in bad.most_common():
                print(f"  ❌ {k}: {v}")
            return 1
        print("  ✅ every negative exists, matches its real page's size, and re-derives bit-exactly")
        return 0

    dest.mkdir(parents=True, exist_ok=True)
    shard.parent.mkdir(parents=True, exist_ok=True)


    logged: dict[str, list] = {}
    rdir = fakes / "renders"
    if rdir.is_dir():
        for f in sorted(rdir.glob("*.jsonl")):
            for r in read_jsonl(f):
                if r.get("setting") == "F1" and r.get("regen_model_px"):
                    logged[r["doctwin_id"]] = r["regen_model_px"]
    if logged:
        print(f"read regen_model_px for {len(logged)} pages from {rdir} — negatives are built to the "
              f"geometry each F1 render actually used")
    else:
        print(f"⚠️  no F1 render rows under {rdir}: falling back to the cap formula. If the renderer's "
              f"snapping rule ever differs, these are not matched negatives")

    todo, reasons = [], collections.Counter()
    for did in ids:
        src = out / base[did]["image"]["path"]
        if not src.is_file():
            continue
        r = rows.get(did)
        if a.redo or not r or r["status"] != "ok":
            todo.append(did)
            reasons["missing_or_failed" if not a.redo else "redo"] += 1
            continue


        want_px = logged.get(did)
        if want_px is None:
            b = base[did]
            want_px = model_px_for(b["image"]["w"], b["image"]["h"], a.regen_px)
        want_fp = fingerprint_of(STAGE_VERSION, a.regen_px, want_px,
                                 base[did]["image"].get("sha256"))
        if (r.get("_prov") or {}).get("fingerprint") != want_fp:
            todo.append(did)
            reasons["stale_fingerprint"] += 1
    print(f"{len(ids) - len(todo)} already current, {len(todo)} to write → {dest}"
          + (f"   ({', '.join(f'{k} {v}' for k, v in reasons.most_common())})" if todo else ""))
    if not todo:
        return 0

    n_ok = 0
    with shard.open("a") as fh:
        for did in tqdm(todo, unit="pg"):
            b = base[did]
            src = out / b["image"]["path"]
            row = {"stage": STAGE, "stage_version": STAGE_VERSION, "doctwin_id": did,
                   "source_dataset": b["source_dataset"], "negative_kind": tag,
                   "regen_px": a.regen_px, "status": "ok", "warnings": []}
            try:
                real = Image.open(src).convert("RGB")
                want = logged.get(did)
                neg, scale = resample(real, a.regen_px, model_px=want)
                row["model_px"] = list(want) if want else list(
                    model_px_for(real.width, real.height, a.regen_px))
                row["model_px_source"] = "render_log" if want else "cap_formula"
                if want and tuple(want) != model_px_for(real.width, real.height, a.regen_px):


                    row["warnings"].append("model_px_differs_from_formula")
                rel = f"negatives/{tag}/{did}.png"
                neg.save(fakes / rel)
                if scale == 1.0:


                    row["warnings"].append("no_resample_page_under_cap")
                row.update({"path": rel, "resample_scale": scale,
                            "image": {"w": neg.width, "h": neg.height,
                                      "sha256": sha256_file(fakes / rel)},
                            "_prov": {"src_sha256": b["image"].get("sha256"),
                                      "fingerprint": fingerprint_of(
                                          STAGE_VERSION, a.regen_px, row["model_px"],
                                          b["image"].get("sha256"))}})
                n_ok += 1
            except Exception as exc:
                row["status"] = "error"
                row["error"] = f"{type(exc).__name__}: {exc}"[:300]
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {n_ok}/{len(todo)} negatives to {dest}")
    print(f"⚠️  --regen-px {a.regen_px} must equal the F1 renders' --regen-px, or these are not "
          f"matched negatives and the control is void")
    return 0


if __name__ == "__main__":
    sys.exit(main())
