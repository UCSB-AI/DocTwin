#!/usr/bin/env python3
"""The AIForge-Doc outside test: its test split, each forgery paired with its own original.

Input: `hf download Scam-AI/AIForge-Doc-v1 --repo-type dataset` under --root. Writes
`eval_aiforge/` (scoring table, ground truth, id lists; `exact_ids.txt` is the clean subset).

    python3 eval/build_aiforge.py
    python3 eval/metrics.py output_aiforge/results_<tag>.json --eval-dir eval_aiforge --ids eval_aiforge/exact_ids.txt
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

THUMB = 64
GEN = {"gemini-nano": "aiforge-gemini", "qwen-inpaint": "aiforge-ideogram"}


def load_jsonl(p):
    with open(p) as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def _thumb(job):
    """-> (key, grey thumbnail float32 THUMBxTHUMB, (w, h), phash hex or None)."""
    key, path, want_phash = job
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    im = Image.open(path)
    g = im.convert("L")
    t = np.asarray(g.resize((THUMB, THUMB), Image.BILINEAR), dtype=np.float32)
    ph = None
    if want_phash:
        import imagehash
        ph = str(imagehash.phash(g, hash_size=16))
    return key, t, im.size, ph


def _mask_info(job):
    """-> (new_id, dilated-mask thumbnail (bool), boxes xywh, mask px, box px, (w, h))."""
    nid, path = job
    from PIL import Image, ImageFilter
    m = Image.open(path).convert("L")
    a = np.asarray(m) > 127
    boxes = []
    try:
        from scipy import ndimage
        lab, _ = ndimage.label(a)
        for sl in ndimage.find_objects(lab):
            if sl is None:
                continue
            y, x = sl[0].start, sl[1].start
            boxes.append([int(x), int(y), int(sl[1].stop - x), int(sl[0].stop - y)])
    except ImportError:
        ys, xs = np.nonzero(a)
        if len(xs):
            boxes.append([int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1),
                          int(ys.max() - ys.min() + 1)])
    box_px = sum(w * h for _, _, w, h in boxes)
    dil = m.filter(ImageFilter.MaxFilter(9)).resize((THUMB, THUMB), Image.BILINEAR)
    return nid, np.asarray(dil) > 0, boxes, int(a.sum()), int(box_px), m.size


def _full_check(job):
    """Full-res outside-mask comparison of a pair: (new_id, same_size, mae_out, identical_share_out)."""
    nid, fake_p, auth_p, mask_p = job
    from PIL import Image, ImageFilter
    f = Image.open(fake_p).convert("RGB")
    r = Image.open(auth_p).convert("RGB")
    if f.size != r.size:
        return nid, False, None, None
    m = Image.open(mask_p).convert("L").filter(ImageFilter.MaxFilter(9))
    out = np.asarray(m) == 0
    d = np.abs(np.asarray(f, dtype=np.int16) - np.asarray(r, dtype=np.int16)).max(axis=2)
    if not out.any():
        return nid, True, None, None
    return nid, True, round(float(d[out].mean()), 3), round(float((d[out] == 0).mean()), 4)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="doctwin_data/aiforge_v1")
    ap.add_argument("--split", default="testing", choices=["testing", "training"])
    ap.add_argument("--out", default="eval_aiforge")
    ap.add_argument("--train-base", default="doctwin_data/train_v1/base.jsonl")
    ap.add_argument("--test-base", default="doctwin_data/real/base.jsonl")
    ap.add_argument("--core-meta", default="eval/test_meta.json", help="for mask_area_bin_edges")
    ap.add_argument("--max-hamming", type=int, default=10)
    ap.add_argument("--pair-max", type=float, default=6.0,
                    help="max mean |grey diff| (0-255) outside the mask, thumbnail scale, to accept a twin")
    ap.add_argument("--pair-margin", type=float, default=0.5,
                    help="best must be <= this fraction of the runner-up")
    ap.add_argument("--seed", type=int, default=0, help="corpus-twin assignment order")
    ap.add_argument("--raw-root", default="data", help="raw source corpora, searched for the forgeries' originals")
    ap.add_argument("--raw-max-mae", type=float, default=1.0,
                    help="max mean |diff| outside the mask for a recovered raw original to count as the twin")
    ap.add_argument("--recover-all", action="store_true",
                    help="(training split) search originals for EVERY non-exact fake, not only the ones clear of "
                         "DocTwin-train, and also among DocTwin-train's own page images (--train-base), which "
                         "cover CORD. Default on for --split training.")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    if a.split == "training":
        a.recover_all = True

    from multiprocessing import Pool
    try:
        from tqdm import tqdm
    except ImportError:
        def tqdm(it, **kw):
            return it

    root = Path(a.root)
    sdir = "TestingSet" if a.split == "testing" else "TrainingSet"
    meta_rows = [r for r in load_jsonl(root / "metadata.jsonl") if r["split"] == a.split]
    auth_files = sorted((root / sdir / "authentic").glob("*.png")) if (root / sdir / "authentic").is_dir() else []
    if not auth_files and a.split == "training":
        print(f"⚠️  no {root / sdir / 'authentic'}: twins come only from recovered originals")
    elif not auth_files:
        sys.exit(f"no authentic pages under {root / sdir / 'authentic'} — this split cannot be scored "
                 f"for detection (no negatives)")
    print(f"{len(meta_rows)} fakes, {len(auth_files)} authentic pages ({sdir})")

    with Pool(a.workers) as pool:
        jobs = [(f"A:{p.stem}", p, True) for p in auth_files] + \
               [(f"F:{r['new_id']}", root / r["image"], True) for r in meta_rows]
        th = {k: (t, sz, ph) for k, t, sz, ph in tqdm(pool.imap_unordered(_thumb, jobs, chunksize=8),
                                                       total=len(jobs), desc="thumbs")}
        mk = {nid: rest for nid, *rest in tqdm(
            pool.imap_unordered(_mask_info, [(r["new_id"], root / r["mask"]) for r in meta_rows], chunksize=8),
            total=len(meta_rows), desc="masks")}


    def corpus_of(stem):
        return stem.rsplit("_", 1)[0].lower()

    auth_by_corpus = collections.defaultdict(list)
    for p in auth_files:
        auth_by_corpus[corpus_of(p.stem)].append(p.stem)
    print("authentic by filename prefix: " + ", ".join(f"{c} {len(v)}" for c, v in sorted(auth_by_corpus.items())))
    print("fakes by corpus: " + ", ".join(f"{c} {n}" for c, n in sorted(collections.Counter(
        r["source_dataset"].lower() for r in meta_rows).items())))
    A = {p.stem: th[f"A:{p.stem}"][0] for p in auth_files}

    meta_by_id_pre = {r["new_id"]: r for r in meta_rows}
    twin, near = {}, {}
    for r in meta_rows:
        nid = r["new_id"]
        cands = auth_by_corpus.get(r["source_dataset"].lower())
        if not cands:
            continue
        ft = th[f"F:{nid}"][0]
        keep = ~mk[nid][0]
        if keep.sum() < 0.5 * keep.size:
            keep = np.ones_like(keep)
        d = np.abs(np.stack([A[s] for s in cands]) - ft[None])[:, keep].mean(axis=1)
        o = np.argsort(d)
        best = float(d[o[0]])
        second = float(d[o[1]]) if len(o) > 1 else float("inf")
        near[nid] = {"nearest": cands[o[0]], "d_best": round(best, 3),
                     "d_second": None if second == float("inf") else round(second, 3)}
        if best <= a.pair_max and best <= a.pair_margin * second:
            twin[nid] = {"kind": "exact", "auth": cands[o[0]], **near[nid]}

    used_exact = {t["auth"] for t in twin.values()}
    rng = np.random.default_rng(a.seed)
    pools = {c: [s for s in v if s not in used_exact] or list(v) for c, v in auth_by_corpus.items()}
    for c in pools:
        rng.shuffle(pools[c])
    cursor = collections.Counter()
    for r in meta_rows:
        nid = r["new_id"]
        if nid in twin:
            continue
        c = r["source_dataset"].lower()
        if c in pools:
            s = pools[c][cursor[c] % len(pools[c])]
            cursor[c] += 1
            twin[nid] = {"kind": "corpus", "auth": s, **near.get(nid, {})}
        else:
            twin[nid] = {"kind": "none", "auth": None}
    kinds = collections.Counter(t["kind"] for t in twin.values())
    print("twins: " + ", ".join(f"{k} {n}" for k, n in sorted(kinds.items())))

    with Pool(a.workers) as pool:
        jobs = [(nid, root / sdir / "images" / f"{nid}.png", root / sdir / "authentic" / f"{t['auth']}.png",
                 root / sdir / "masks" / f"{nid}.png") for nid, t in twin.items() if t["kind"] == "exact"]
        for nid, same, mae, ident in tqdm(pool.imap_unordered(_full_check, jobs, chunksize=4),
                                          total=len(jobs), desc="full-res check"):
            twin[nid].update(same_size=same, mae_outside=mae, identical_outside=ident)


    def base_hashes(p):
        out = []
        if not Path(p).is_file():
            print(f"⚠️  {p} missing — overlap with it NOT checked")
            return out
        for r in load_jsonl(p):
            h = (r.get("phash") or {}).get("hex")
            if h:
                out.append((int(h, 16), r["doctwin_id"]))
        return out

    tr, te = base_hashes(a.train_base), base_hashes(a.test_base)

    def nearest(hexstr):
        h = int(hexstr, 16)
        rec = {}
        for name, pool_h in (("train", tr), ("test", te)):
            if pool_h:
                dmin, did = min(((h ^ x).bit_count(), d) for x, d in pool_h)
                rec[f"nearest_{name}"], rec[f"hamming_{name}"] = did, dmin
        return rec

    ov = {k: nearest(v[2]) for k, v in th.items()}

    def near_train(key):
        hd = ov[key].get("hamming_train")
        return hd is not None and hd <= a.max_hamming


    RAW_GLOBS = {"sroie": ["SROIE2019/*/img/*.jpg", "SROIE2019/*/img/*.png"],
                 "wildreceipt": ["wildreceipt/**/*.jpeg", "wildreceipt/**/*.jpg", "wildreceipt/**/*.png"],
                 "xfund": ["xfund/images/*.jpg", "xfund/images/*.png"]}


    dt_pages = collections.defaultdict(list)
    if a.recover_all and Path(a.train_base).is_file():
        tb_root = Path(a.train_base).parent
        for b in load_jsonl(a.train_base):
            h, im = (b.get("phash") or {}).get("hex"), b.get("image") or {}
            if h and im.get("path") and im.get("w"):
                dt_pages[b["source_dataset"].lower()].append(
                    (int(h, 16), str(tb_root / im["path"]), (im["w"], im["h"])))
        print("DocTwin-train pages searched as originals: "
              + ", ".join(f"{c} {len(v)}" for c, v in sorted(dt_pages.items())))
    want = [r for r in meta_rows if twin[r["new_id"]]["kind"] != "exact"
            and (a.recover_all or not near_train(f"F:{r['new_id']}"))
            and (r["source_dataset"].lower() in RAW_GLOBS or r["source_dataset"].lower() in dt_pages)]
    raw_root = Path(a.raw_root)
    recovered = 0
    if want and (raw_root.is_dir() or dt_pages):
        need = sorted({r["source_dataset"].lower() for r in want})
        raw = {c: sorted({p for g in RAW_GLOBS.get(c, []) for p in raw_root.glob(g)}) if raw_root.is_dir() else []
               for c in need}
        print("raw originals searched: " + ", ".join(f"{c} {len(v)}" for c, v in raw.items()))
        with Pool(a.workers) as pool:
            jobs = [(f"R:{c}:{p}", p, True) for c, v in raw.items() for p in v]
            rh = {k: (sz, ph) for k, _, sz, ph in tqdm(pool.imap_unordered(_thumb, jobs, chunksize=8),
                                                        total=len(jobs), desc="raw phash")}
        for c, v in dt_pages.items():
            for h, path, sz in v:
                rh[f"R:{c}:{path}"] = (sz, f"{h:x}".zfill(64))
        by_c = collections.defaultdict(list)
        for k, (sz, ph) in rh.items():
            _, c, path = k.split(":", 2)
            by_c[c].append((int(ph, 16), path, sz))
        checks = []
        for r in want:
            nid = r["new_id"]
            fh = int(th[f"F:{nid}"][2], 16)
            fsz = th[f"F:{nid}"][1]
            cands = sorted(((fh ^ x).bit_count(), path) for x, path, sz in by_c[r["source_dataset"].lower()]
                           if tuple(sz) == tuple(fsz))
            for dist, path in cands[:3 + 2 * bool(dt_pages)]:
                checks.append((nid, root / r["image"], Path(path), root / r["mask"]))
        print(f"raw pixel check: {len(checks)} candidate originals")
        best, keyed = {}, {}
        with Pool(a.workers) as pool:
            for (nid, fp, path, mp), out in zip(checks, pool.map(_full_check, checks, chunksize=2)):
                keyed[(nid, str(path))] = out
        for (nid, path), (_, same, mae, ident) in keyed.items():
            if same and mae is not None and mae <= a.raw_max_mae:
                if nid not in best or mae < best[nid][1]:
                    best[nid] = (path, mae, ident)
        from PIL import Image
        rec_dir = root / sdir / "recovered"
        rec_dir.mkdir(parents=True, exist_ok=True)
        for nid, (path, mae, ident) in best.items():
            c = meta_by_id_pre[nid]["source_dataset"].lower()
            from_dt = str(path).startswith(str(Path(a.train_base).parent))

            name = f"{c}_doctwin-{Path(path).stem.replace('_', '-')}" if from_dt else f"{c}_{Path(path).stem}"
            dst = rec_dir / f"{name}.png"
            if not dst.is_file():
                Image.open(path).convert("RGB").save(dst, format="PNG")
            key = f"R:{name}"
            th[key] = (None, th[f"F:{nid}"][1], rh[f"R:{c}:{path}"][1])
            ov[key] = nearest(th[key][2])
            twin[nid] = {"kind": "raw", "auth": None, "neg_key": key, "neg_name": name,
                         "raw_from": "doctwin" if from_dt else "corpus",
                         "neg_path": f"{sdir}/recovered/{name}.png", "raw_source": str(path),
                         "mae_outside": mae, "identical_outside": ident, "same_size": True}
            recovered += 1
        print(f"recovered {recovered} / {len(want)} clean non-exact fakes' originals from {raw_root}")
    elif want:
        print(f"⚠️  {raw_root} missing — raw originals not searched")
    kinds = collections.Counter(t["kind"] for t in twin.values())
    print("twins after recovery: " + ", ".join(f"{k} {n}" for k, n in sorted(kinds.items())))


    edges = json.load(open(a.core_meta)).get("mask_area_bin_edges") if Path(a.core_meta).is_file() else None

    def area_bin(frac):
        return None if not edges else int(np.searchsorted(edges, frac, side="right"))

    rows, gt_items, problems, clean, exact_ids = [], [], [], [], []
    meta_by_id = {r["new_id"]: r for r in meta_rows}
    neg_done = set()
    for nid in sorted(twin):
        t = twin[nid]
        r = meta_by_id[nid]
        s = t["auth"]
        if t["kind"] == "raw":
            nkey, npath, nname = t["neg_key"], t["neg_path"], t["neg_name"]
        elif s is not None:
            nkey, npath, nname = f"A:{s}", f"{sdir}/authentic/{s}.png", s
        else:
            nkey = npath = nname = None
        did = {"exact": f"af_{s}", "raw": f"afr_{nname}"}.get(t["kind"], f"afc_{nid}")
        bg = f"auth_{nname}" if nname else did
        leak = near_train(f"F:{nid}") or (nkey is not None and near_train(nkey))
        if nkey is not None and did not in neg_done:
            neg_done.add(did)
            w, h = th[nkey][1]
            rows.append({"id": f"{did}@orig", "doctwin_id": did, "path": npath,
                         "label": 0, "role": "negative", "setting": "R", "edit_type": None, "generator": None,
                         "generator_family": None, "neg_pool": "orig", "twin_id": None,
                         "tampered_bboxes": [], "tampered_bboxes_xyxy": [], "mask": None, "boot_group": bg,
                         "source_dataset": corpus_of(nname), "source_split": f"aiforge-{a.split}", "group_id": bg,
                         "page_px": [w, h], "page_min_side": min(w, h), "mask_area_bin": None,
                         "pair_kind": t["kind"], "aiforge_authentic": nname, "phash": th[nkey][2], **ov[nkey]})
            if not leak:
                clean.append(f"{did}@orig")
                if t["kind"] in ("exact", "raw"):
                    exact_ids.append(f"{did}@orig")
        _, boxes, mpx, bpx, (w, h) = mk[nid]
        fw, fh = th[f"F:{nid}"][1]
        if (fw, fh) != (w, h):
            problems.append(f"{nid}: image {fw}x{fh} vs mask {w}x{h}")
        gen = GEN.get(r["assigned_tool"], r["assigned_tool"])
        fid = f"{did}@{gen}/AF{nid}"
        rows.append({"id": fid, "doctwin_id": did, "path": r["image"], "mask": r["mask"],
                     "label": 1, "role": "fake", "setting": "F2", "edit_type": "F2",
                     "generator": gen, "generator_family": "aiforge",
                     "neg_pool": "orig", "twin_id": f"{did}@orig" if nkey else None,
                     "regen_full_page": t["kind"] not in ("exact", "raw"),
                     "pair_kind": t["kind"],
                     "tampered_bboxes": boxes,
                     "tampered_bboxes_xyxy": [[x, y, x + bw, y + bh] for x, y, bw, bh in boxes],
                     "boot_group": bg, "group_id": bg,
                     "source_dataset": r["source_dataset"], "source_split": f"aiforge-{a.split}",
                     "page_px": [fw, fh], "page_min_side": min(fw, fh),
                     "mask_area_bin": area_bin(mpx / max(1, fw * fh)),
                     "edit_plan_id": f"epA_af{nid}", "plan_family": "A", "plan_n_edits": 1,
                     "doc_type": r["doc_type"], "doc_language": r["language"],
                     "field_name": r["field_name"], "original_value": r["original_value"],
                     "forged_value": r["forged_value"], "phash": th[f"F:{nid}"][2], **ov[f"F:{nid}"],
                     "aiforge": {"new_id": nid, "spec_id": r["spec_id"], "tool": r["assigned_tool"],
                                 "mask_px": mpx, "box_px": bpx, "twin": t}})
        if not leak:
            clean.append(fid)
            if t["kind"] in ("exact", "raw"):
                exact_ids.append(fid)
        gt_items.append({"edit_plan_id": f"epA_af{nid}", "doctwin_id": did, "prompt_id": "binary-v1",
                         "question": f"This is a scanned {r['doc_type']}. Has any text field in it been "
                                     f"digitally altered by an image editor?",
                         "answer_fake": "yes", "answer_real": "no", "doc_type": r["doc_type"]})

    od = Path(a.out)
    (od / "gt").mkdir(parents=True, exist_ok=True)
    json.dump(rows, open(od / "test.json", "w"))
    with open(od / "gt" / "vqa_binary.jsonl", "w") as f:
        for it in gt_items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    (od / "all_ids.txt").write_text("\n".join(e["id"] for e in rows) + "\n")
    (od / "clean_ids.txt").write_text("\n".join(clean) + "\n")
    (od / "exact_ids.txt").write_text("\n".join(exact_ids) + "\n")
    with open(od / "pairing.jsonl", "w") as f:
        for nid, t in sorted(twin.items()):
            f.write(json.dumps({"new_id": nid, **t}) + "\n")

    fakes = [e for e in rows if e["role"] == "fake"]
    ex = [e["aiforge"]["twin"] for e in fakes if e["pair_kind"] in ("exact", "raw")]

    def q(v, p):
        v = [x for x in v if x is not None]
        return round(float(np.percentile(v, p)), 4) if v else None

    size_by_corpus = {}
    for c in sorted({e["source_dataset"] for e in rows}):
        fs = [e["page_px"] for e in fakes if e["source_dataset"] == c]
        ns = [e["page_px"] for e in rows if e["role"] == "negative" and e["source_dataset"] == c]
        size_by_corpus[c] = {"fake_wh_p50": [int(np.median([x[0] for x in fs])), int(np.median([x[1] for x in fs]))] if fs else None,
                             "auth_wh_p50": [int(np.median([x[0] for x in ns])), int(np.median([x[1] for x in ns]))] if ns else None,
                             "fake_sizes": len({tuple(x) for x in fs}), "auth_sizes": len({tuple(x) for x in ns})}
    leak_fakes = [e for e in fakes if e["id"] not in set(clean)]
    summary = {
        "data_root": str(root), "source": "Scam-AI/AIForge-Doc-v1", "split": a.split,
        "n_entries": len(rows), "n_negative": len(rows) - len(fakes), "n_fake": len(fakes),
        "neg_pools": ["orig"], "pool_for_setting": {"F2": "orig"},
        "mask_area_bin_edges": edges, "bbox_format": "tampered_bboxes = xywh (mask components)",
        "problems": problems,
        "pair_kind": dict(kinds),
        "raw_recovered": recovered,
        "pair_kind_by_corpus": {c: dict(collections.Counter(e["pair_kind"] for e in fakes if e["source_dataset"] == c))
                                for c in sorted({e["source_dataset"] for e in fakes})},
        "exact_pairs": {"same_size_share": round(float(np.mean([t.get("same_size", False) for t in ex])), 4) if ex else None,
                        "mae_outside_mask_p50": q([t.get("mae_outside") for t in ex], 50),
                        "mae_outside_mask_p90": q([t.get("mae_outside") for t in ex], 90),
                        "identical_outside_mask_p50": q([t.get("identical_outside") for t in ex], 50)},
        "page_size_by_corpus": size_by_corpus,
        "by_generator": dict(collections.Counter(e["generator"] for e in fakes)),
        "by_corpus": dict(collections.Counter(e["source_dataset"] for e in fakes)),
        "overlap_with_doctwin_train": {
            "max_hamming": a.max_hamming,
            "fakes_near_train": sum(1 for e in fakes if near_train(f"F:{e['aiforge']['new_id']}")),
            "authentic_near_train": sum(1 for s in A if near_train(f"A:{s}")),
            "authentic_near_test": sum(1 for s in A if (ov[f"A:{s}"].get("hamming_test") or 99) <= a.max_hamming),
            "fakes_near_train_by_corpus": dict(collections.Counter(
                e["source_dataset"] for e in fakes if near_train(f"F:{e['aiforge']['new_id']}"))),
            "excluded_fakes_by_corpus": dict(collections.Counter(e["source_dataset"] for e in leak_fakes)),
            "clean_rows": len(clean), "clean_fakes": len(fakes) - len(leak_fakes),
            "clean_fakes_scorable": sum(1 for e in fakes if e not in leak_fakes and e["pair_kind"] != "none"),
            "clean_fakes_by_kind": dict(collections.Counter(e["pair_kind"] for e in fakes if e not in leak_fakes)),
            "clean_fakes_by_corpus": dict(collections.Counter(e["source_dataset"] for e in fakes if e not in leak_fakes)),
            "exact_clean_fakes": sum(1 for i in exact_ids if "/AF" in i)},
    }
    json.dump(summary, open(od / "test_meta.json", "w"), indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != "mask_area_bin_edges"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
