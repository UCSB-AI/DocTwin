#!/usr/bin/env python3
"""The runner contract every detector writes against: sharding, resume, merging,
output validation, and the shared result format that `eval/metrics.py` scores.

    python3 eval/runner_lib.py --validate outputs/results_dtd.json
    python3 eval/runner_lib.py --merge outputs/results_dtd.json --num-shards 8
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import platform
import random
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


CONTRACT_VERSION = "runner-v2"


SWEEP_THRESHOLDS = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9,
                    0.95, 0.99, 0.999, 0.9999)

SCORE_VARIANTS = ("max", "mean", "topk_mean", "logit_topk")
TOPK_FRAC = 1e-3
PARSE_OK = "ok"


def load_table(eval_dir: str = "eval", data_root: str | None = None, quiet: bool = False):
    """-> (rows, meta, root). `root` is what every row's `path` is relative to."""
    d = Path(eval_dir)
    tp = d / "test.json"
    if not tp.is_file():
        sys.exit(f"{tp} missing — run eval/build_eval_manifest.py first")
    rows = json.loads(tp.read_text())
    if isinstance(rows, dict):
        rows = rows["entries"]
    mp = d / "test_meta.json"
    meta = json.loads(mp.read_text()) if mp.is_file() else {}
    if meta.get("problems") and not quiet:
        print(f"⚠️  the manifest recorded {len(meta['problems'])} problems — "
              f"`build_eval_manifest.py --report` before trusting any number off this run")
    root = Path(data_root or meta.get("data_root") or ".")
    return rows, meta, root


def resolve_path(root: Path, row: dict) -> Path:
    return root / row["path"]


def page_shape(row: dict) -> tuple[int, int]:
    """(H, W) — note `page_px` is [w, h] in the manifest, and getting this backwards silently transposes every GT mask on a non-square page."""
    w, h = row["page_px"]
    return int(h), int(w)


def select(rows: list[dict], *, shard: int = 0, num_shards: int = 1, limit: int = 0,
           ids_file: str | None = None, per_class: int = 0, settings: str = "",
           roles: str = "", generators: str = "", seed: int = 0) -> list[dict]:
    """The one place a run's image set is chosen. Every filter is deterministic."""
    out = rows
    if ids_file:
        keep = {ln.strip() for ln in Path(ids_file).read_text().splitlines() if ln.strip()}
        out = [r for r in out if r["id"] in keep or r["doctwin_id"] in keep]
    if settings:
        want = {s.strip() for s in settings.split(",") if s.strip()}


        out = [r for r in out if r["setting"] in want]
    if roles:
        want = {s.strip() for s in roles.split(",") if s.strip()}
        out = [r for r in out if r["role"] in want]
    if generators:
        want = {s.strip() for s in generators.split(",") if s.strip()}
        out = [r for r in out if (r.get("generator") in want) or r["role"] == "negative"]
    if per_class:
        rng = random.Random(seed)
        buckets: dict[str, list[dict]] = collections.defaultdict(list)
        for r in out:
            if r["role"] != "negative":
                buckets[r["setting"]].append(r)
        picked = []
        for _k, v in sorted(buckets.items()):
            v = sorted(v, key=lambda r: r["id"])
            picked += v if len(v) <= per_class else rng.sample(v, per_class)


        out = sorted(picked, key=lambda r: r["id"])
    if num_shards > 1:
        out = out[shard::num_shards]
    if limit and len(out) > limit:


        fakes = sorted((r for r in out if r["role"] != "negative"), key=lambda r: r["id"])
        if fakes:
            step = max(1, len(fakes) // limit)
            out = fakes[::step][:limit]
        else:
            out = out[:limit]
    return ensure_twins(rows, out)


def ensure_twins(all_rows: list[dict], sel: list[dict]) -> list[dict]:
    """Add back any negative a selected fake is scored against."""
    have = {r["id"] for r in sel}
    by_id = {r["id"]: r for r in all_rows}
    add = []
    for r in sel:
        t = r.get("twin_id")
        if t and t not in have and t in by_id:
            add.append(by_id[t])
            have.add(t)
    return sorted(sel + add, key=lambda r: r["id"])


def gt_mask_from_bboxes(bboxes_xywh, shape: tuple[int, int]) -> np.ndarray:
    """Binary GT from **xywh** boxes — `tampered_bboxes`, the runner-facing key."""
    H, W = shape
    m = np.zeros((H, W), dtype=bool)
    for b in bboxes_xywh or []:
        x, y, w, h = (int(round(v)) for v in b)
        if w <= 0 or h <= 0:
            continue
        m[max(0, y):min(H, y + h), max(0, x):min(W, x + w)] = True
    return m


def rasterize_boxes(boxes_xyxy, probs, shape: tuple[int, int], thr: float) -> np.ndarray:
    """For box-output models (DAF): predicted boxes above `thr` become the predicted mask."""
    H, W = shape
    m = np.zeros((H, W), dtype=bool)
    for (x0, y0, x1, y1), p in zip(boxes_xyxy or [], probs or []):
        if p is None or p <= thr:
            continue
        xa, ya = max(0, int(round(x0))), max(0, int(round(y0)))
        xb, yb = min(W, int(round(x1))), min(H, int(round(y1)))
        if xb > xa and yb > ya:
            m[ya:yb, xa:xb] = True
    return m


def box_prob_map(boxes_xyxy, probs, shape: tuple[int, int]) -> np.ndarray:
    """For box-output models (DAF): each pixel takes the highest P(tampered) of the boxes covering it, 0 elsewhere. Only used to answer the region items, the same way a segmenter's map does."""
    H, W = shape
    m = np.zeros((H, W), dtype=np.float32)
    for (x0, y0, x1, y1), p in zip(boxes_xyxy or [], probs or []):
        if p is None:
            continue
        xa, ya = max(0, int(round(x0))), max(0, int(round(y0)))
        xb, yb = min(W, int(round(x1))), min(H, int(round(y1)))
        if xb > xa and yb > ya:
            np.maximum(m[ya:yb, xa:xb], float(p), out=m[ya:yb, xa:xb])
    return m


def counts(pred: np.ndarray, gt: np.ndarray) -> dict:
    """The 6-key `pixel_counts` record. Deliberately re-implemented here instead of imported from `eval/metrics.py`: metrics needs sklearn, and several baselines live in pinned conda envs (mmcv 2.0, paddle, timm 0.4.12) where adding a dependency to import six lines is a real risk. Semantics are identical — `metrics.pixel_counts` is the authority and this must match it."""
    tp = int(np.count_nonzero(pred & gt))
    pp = int(np.count_nonzero(pred))
    gp = int(np.count_nonzero(gt))
    return {"tp": tp, "fp": pp - tp, "fn": gp - tp,
            "gt_pos": gp, "pred_pos": pp, "total_px": int(pred.size)}


def counts_from_prob(prob: np.ndarray, gt: np.ndarray, thresholds) -> dict[float, dict]:
    """All swept thresholds from one map, exactly (no quantization)."""
    pg = prob[gt]
    pb = prob[~gt]
    total = int(prob.size)
    gp = int(pg.size)
    out = {}
    for t in thresholds:
        tp = int(np.count_nonzero(pg > t))
        fp = int(np.count_nonzero(pb > t))
        out[float(t)] = {"tp": tp, "fp": fp, "fn": gp - tp,
                         "gt_pos": gp, "pred_pos": tp + fp, "total_px": total}
    return out


def score_variants(prob: np.ndarray, topk_frac: float = TOPK_FRAC) -> dict:
    """Four poolings of a dense map into one float. All recorded; one becomes `score`."""
    flat = np.asarray(prob, dtype=np.float64).ravel()
    k = max(1, int(round(topk_frac * flat.size)))
    top = np.partition(flat, flat.size - k)[flat.size - k:] if k < flat.size else flat
    p = np.clip(top, 1e-6, 1 - 1e-6)
    lg = float(np.mean(np.log(p / (1 - p))))
    return {"max": float(flat.max()), "mean": float(flat.mean()),
            "topk_mean": float(top.mean()), "logit_topk": float(1 / (1 + np.exp(-lg)))}


def load_mcq_items(gt_dir: str = "eval/gt") -> dict:
    """`edit_plan_id -> {none_id, answer_fake, answer_real, options: [(id, xyxy_px)]}`."""
    p = Path(gt_dir) / "vqa_mcq.jsonl"
    if not p.is_file():
        return {}
    out = {}
    for ln in p.open():
        if not ln.strip():
            continue
        r = json.loads(ln)
        W, H = None, None
        opts = []
        for o in r["options"]:
            if o.get("role") == "none":
                continue
            if o.get("xyxy_px"):
                opts.append((o["id"], [float(v) for v in o["xyxy_px"]]))
            elif o.get("xyxy_norm"):
                opts.append((o["id"], list(o["xyxy_norm"])))
        out[r["edit_plan_id"]] = {"none_id": r["none_id"], "answer_fake": r["answer_fake"],
                                  "answer_real": r["answer_real"], "options": opts,
                                  "flags": r.get("flags") or []}
        _ = (W, H)
    return out


def mcq_vote(prob: np.ndarray, row: dict, item: dict, none_thr: float = 0.5):
    """-> (chosen option id, {id: mean prob}). `none` wins when the best candidate is below `none_thr`."""
    H, W = page_shape(row)
    means = {}
    for oid, box in item["options"]:
        x0, y0, x1, y1 = box
        if max(box) <= 1.0:
            x0, y0, x1, y1 = x0 * W, y0 * H, x1 * W, y1 * H
        xa, ya = max(0, int(x0)), max(0, int(y0))
        xb, yb = min(W, int(round(x1))), min(H, int(round(y1)))
        if xb <= xa or yb <= ya:
            continue
        means[oid] = float(prob[ya:yb, xa:xb].mean())
    if not means:
        return item["none_id"], {}
    best = max(means, key=means.get)
    return (best if means[best] >= none_thr else item["none_id"]), means


def load_loc_items(gt_dir: str = "eval/gt") -> dict:
    """Eval v2 localization items (`vqa_loc.jsonl`): `edit_plan_id -> item`, options as (id, box)."""
    p = Path(gt_dir) / "vqa_loc.jsonl"
    if not p.is_file():
        return {}
    out = {}
    for ln in p.open():
        if not ln.strip():
            continue
        r = json.loads(ln)
        opts = []
        for o in r["options"]:
            if o.get("xyxy_px"):
                opts.append((o["id"], [float(v) for v in o["xyxy_px"]]))
            elif o.get("xyxy_norm"):
                opts.append((o["id"], list(o["xyxy_norm"])))
        out[r["edit_plan_id"]] = {"none_id": None, "answer": r["answer"], "k": r["k"],
                                  "settings": r.get("settings") or [], "options": opts,
                                  "flags": r.get("flags") or [],
                                  "value_type": (r.get("asked_about") or {}).get("value_type")}
    return out


def region_fields(prob: np.ndarray, row: dict, item: dict, break_ties: bool = False) -> dict:
    """A dense map's answer to a localization item, as the result-row fields metrics.py reads."""
    pick, means = mcq_vote(prob, row, item, none_thr=float("-inf"))
    flags = list(item["flags"])
    if break_ties and means:
        top = max(means.values())
        tied = sorted(k for k, v in means.items() if v == top)
        if len(tied) > 1:
            h = int(hashlib.sha256(str(row.get("id")).encode()).hexdigest()[:8], 16)
            pick = tied[h % len(tied)]
            flags.append("tie")
    return {"region_pick": pick, "region_gt": item["answer"], "region_correct": pick == item["answer"],
            "region_k": item["k"], "region_flags": flags,
            "region_value_type": item.get("value_type"),
            "region_means": {k: round(v, 5) for k, v in means.items()}}


def _wilson(k: int, n: int, z: float = 1.96) -> list[float] | None:
    if not n:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 4), round(c + h, 4)]


def region_block(rows: list[dict]) -> dict:
    """Region accuracy over result rows carrying `region_correct`. Shared by both model families."""
    rs = [r for r in rows if r.get("region_correct") is not None]
    if not rs:
        return {}
    head = [r for r in rs if r.get("region_k") == 4]

    def acc(sel):
        n = len(sel)
        k = sum(1 for r in sel if r["region_correct"])
        return {"accuracy": round(k / n, 4) if n else None, "n": n, "ci95": _wilson(k, n)}

    def by(key):
        groups = collections.defaultdict(list)
        for r in head:
            groups[r.get(key)].append(r)
        return {str(g): acc(v) for g, v in sorted(groups.items(), key=lambda x: str(x[0]))}

    clean = [r for r in head if "text_channel_open" not in (r.get("region_flags") or [])]
    leaky = [r for r in head if "text_channel_open" in (r.get("region_flags") or [])]
    ties = [r for r in head if "tie" in (r.get("region_flags") or [])]
    return {
        "chance": 0.25,

        "tie_frac": round(len(ties) / len(head), 4) if head and ties else None,
        "headline": acc(head),
        "clean": acc(clean),
        "text_channel_open": acc(leaky),
        "all_k": acc(rs),
        "n_excluded_k_lt_4": len(rs) - len(head),
        "by_setting": by("setting"),
        "by_generator": by("generator"),
        "by_corpus": by("source_dataset"),
        "by_value_type": by("region_value_type"),
    }


def upsample_to_page(prob: np.ndarray, row: dict) -> np.ndarray:
    """Bilinear-resize a reduced-resolution map back to page size."""
    H, W = page_shape(row)
    if prob.shape == (H, W):
        return prob
    from PIL import Image
    return np.asarray(Image.fromarray(np.asarray(prob, dtype=np.float32), mode="F")
                      .resize((W, H), Image.BILINEAR), dtype=np.float32)


def sha256_file(p: Path, cap: int = 1 << 30) -> str | None:
    """sha256 of a weight file, so "which checkpoint produced this number" is answerable later."""
    try:
        h = hashlib.sha256()
        with open(p, "rb") as f:
            read = 0
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
                read += len(chunk)
                if read >= cap:
                    break
        return h.hexdigest()
    except OSError:
        return None


def git_rev(path: Path | None) -> str | None:
    """HEAD of an upstream baseline checkout. Step 13: *record upstream commit hashes*. A baseline number without the commit that produced it is not reproducible, and these repos move."""
    if path is None or not Path(path).exists():
        return None
    try:
        return subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"],
                              capture_output=True, text=True, timeout=10).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def env_fingerprint() -> dict:
    def ver(mod):
        try:
            return __import__(mod).__version__
        except Exception:
            return None
    return {"python": platform.python_version(), "platform": platform.platform(),
            "numpy": ver("numpy"), "torch": ver("torch"), "PIL": ver("PIL"),
            "timm": ver("timm"), "transformers": ver("transformers")}


class Results:
    """Accumulates one baseline's output and writes the contract."""

    @staticmethod
    def _gt_sha(eval_dir) -> str | None:
        p = Path(eval_dir) / "test_meta.json"
        try:
            return json.loads(p.read_text()).get("gt_sha256")
        except (OSError, json.JSONDecodeError):
            return None

    def __init__(self, tag: str, rows: list[dict], args, *, root: Path,
                 upstream: Path | None = None, weights=(), outputs: str = "outputs",
                 thresholds=SWEEP_THRESHOLDS, primary_thr: float = 0.5,
                 image_score: str = "max", localizes: bool = True, extra_meta: dict | None = None,
                 shard: int = 0, num_shards: int = 1, flush_every: int = 200):
        if image_score not in SCORE_VARIANTS:
            sys.exit(f"--image-score must be one of {SCORE_VARIANTS}")
        self.tag, self.rows, self.root = tag, rows, Path(root)
        self.args = args
        self.localizes = localizes
        self.thresholds = tuple(sorted(float(t) for t in thresholds))
        self.primary_thr = float(primary_thr)
        self.image_score = image_score
        self.flush_every = flush_every
        self.shard, self.num_shards = shard, num_shards
        self.outdir = Path(outputs)
        self.outdir.mkdir(parents=True, exist_ok=True)

        self.scored: dict[str, dict] = {}
        self.loc: dict[str, dict] = {}
        self.sweep: dict[float, dict[str, dict]] = {t: {} for t in self.thresholds}
        self.errors: list[dict] = []
        self.t0 = time.time()
        self._since_flush = 0


        self._loc_items: dict | None = None
        self._loc_gt_dir = str(getattr(args, "gt_dir", None) or "eval/gt")

        gt_sha = self._gt_sha(getattr(args, "eval_dir", "eval"))
        self.meta = {
            "contract_version": CONTRACT_VERSION,
            "tag": tag,
            "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "n_selected": len(rows),
            "image_score": image_score,
            "score_variants": list(SCORE_VARIANTS),
            "primary_thr": self.primary_thr,
            "sweep_thresholds": list(self.thresholds),
            "localizes": bool(localizes),
            "gt_convention": "tampered_bboxes (xywh), value box, page coordinates",
            "cudnn_disabled": bool(getattr(args, "no_cudnn", False)) if args is not None else False,


            "gt_sha256": gt_sha,
            "data_root": str(root),
            "upstream_repo": str(upstream) if upstream else None,
            "upstream_commit": git_rev(upstream),
            "weights": [{"path": str(w), "sha256": sha256_file(Path(w)),
                         "bytes": (Path(w).stat().st_size if Path(w).exists() else None)}
                        for w in weights if w],
            "env": env_fingerprint(),
            "args": {k: (str(v) if isinstance(v, Path) else v)
                     for k, v in vars(args).items()} if args is not None else {},
            "ids_sha256": hashlib.sha256(
                "\n".join(sorted(r["id"] for r in rows)).encode()).hexdigest(),
            "doctwin_commit": git_rev(Path(__file__).resolve().parents[1]),
            **(extra_meta or {}),
        }


    def _p(self, suffix: str = "") -> Path:
        shard = f"_shard{self.shard}" if self.num_shards > 1 else ""
        return self.outdir / f"results_{self.tag}{suffix}{shard}.json"

    def path(self, row: dict) -> Path:
        return resolve_path(self.root, row)


    def todo(self) -> list[dict]:
        """Rows still needing a score. Resume reads the shard's own results file, so an interrupted 8-way run restarts each shard where it stopped rather than from the top."""
        p = self._p()
        done: set[str] = set()
        if p.is_file():
            try:
                prev = json.loads(p.read_text())
                done = {r["id"] for r in prev if "score" in r}
                self.scored = {r["id"]: r for r in prev if "score" in r}
            except (json.JSONDecodeError, OSError, KeyError):
                done = set()
        lp = self._p("_localization")
        if lp.is_file():
            try:
                self.loc = {r["id"]: r for r in json.loads(lp.read_text())}
            except (json.JSONDecodeError, OSError):
                pass
        sp = self._p("_sweep")
        if sp.is_file():
            try:
                raw = json.loads(sp.read_text())
                for t, recs in raw.items():
                    self.sweep.setdefault(float(t), {}).update({r["id"]: r for r in recs})
            except (json.JSONDecodeError, OSError):
                pass


        if self.num_shards > 1:
            mp = self.outdir / f"results_{self.tag}.json"
            if mp.is_file():
                try:
                    merged_done = {r["id"] for r in json.loads(mp.read_text()) if "score" in r}
                    done |= merged_done
                except (json.JSONDecodeError, OSError, KeyError):
                    pass
        todo = [r for r in self.rows if r["id"] not in done]
        print(f"[{self.tag}] {len(self.rows)} selected, {len(done)} already scored, "
              f"{len(todo)} to run" + (f"  (shard {self.shard}/{self.num_shards})"
                                       if self.num_shards > 1 else ""))
        return todo


    def add(self, row: dict, *, score: float | None = None, prob: np.ndarray | None = None,
            mask: np.ndarray | None = None, boxes=None, box_probs=None,
            variants: dict | None = None, parse_status: str = PARSE_OK,
            extra: dict | None = None) -> None:
        """Record one image. Exactly one of `score` / `prob` must be given."""
        if score is None and prob is None:
            raise ValueError("add() needs score= or prob= (or both, for a cls+seg model)")
        H, W = page_shape(row)
        gt = gt_mask_from_bboxes(row.get("tampered_bboxes"), (H, W))

        if prob is not None:
            prob = np.asarray(prob, dtype=np.float32)
            if prob.shape != (H, W):


                raise ValueError(
                    f"{row['id']}: map {prob.shape} != page {(H, W)} — call "
                    f"runner_lib.upsample_to_page(prob, row) before add()")
            v = dict(variants) if variants else score_variants(prob)
            if score is None:
                if self.image_score not in v:
                    raise ValueError(f"{row['id']}: no `{self.image_score}` in the score variants "
                                     f"{sorted(v)} and no explicit score=")
                score = v[self.image_score]
            for t, rec in counts_from_prob(prob, gt, self.thresholds).items():
                self.sweep[t][row["id"]] = {"id": row["id"], "edit_type": row.get("edit_type"),
                                            **rec}
            primary = counts(prob > self.primary_thr, gt)
        else:
            v = variants or {}
            if mask is not None:
                m = np.asarray(mask, dtype=bool)
                if m.shape != (H, W):
                    raise ValueError(f"{row['id']}: mask {m.shape} != page {(H, W)}")
                primary = counts(m, gt)
            elif boxes is not None:
                for t in self.thresholds:
                    self.sweep[t][row["id"]] = {
                        "id": row["id"], "edit_type": row.get("edit_type"),
                        **counts(rasterize_boxes(boxes, box_probs, (H, W), t), gt)}
                primary = counts(rasterize_boxes(boxes, box_probs, (H, W), self.primary_thr), gt)
            else:
                primary = None

        rec = {**row, "score": float(score), "parse_status": parse_status}
        if v:
            rec["score_variants"] = {k: float(x) for k, x in v.items()}
        from_boxes = prob is None and mask is None and boxes is not None
        if (prob is not None or from_boxes) and row.get("role") != "negative" \
                and row.get("edit_plan_id"):
            if self._loc_items is None:
                self._loc_items = load_loc_items(self._loc_gt_dir)
                self.meta["region_items"] = (f"{self._loc_gt_dir}/vqa_loc.jsonl"
                                             if self._loc_items else None)
            item = self._loc_items.get(row["edit_plan_id"])
            if item and row.get("setting") in item["settings"]:
                rmap = box_prob_map(boxes, box_probs, (H, W)) if from_boxes else prob
                rec.update(region_fields(rmap, row, item, break_ties=from_boxes))
        if extra:
            rec.update(extra)
        self.scored[row["id"]] = rec
        if primary is not None and self.localizes:
            self.loc[row["id"]] = {"id": row["id"], "edit_type": row.get("edit_type"),
                                   "thr": self.primary_thr, **primary}
        self._since_flush += 1
        if self._since_flush >= self.flush_every:
            self.write()

    def error(self, row: dict, exc, kind: str | None = None) -> None:
        """A failed image is an ERROR ROW, never a score."""
        self.errors.append({
            "id": row["id"], "path": row["path"], "role": row.get("role"),
            "setting": row.get("setting"), "generator": row.get("generator"),
            "kind": kind or type(exc).__name__, "detail": str(exc)[:300],
        })


    def write(self) -> None:
        self._since_flush = 0
        self._p().write_text(json.dumps(list(self.scored.values()), indent=1) + "\n")
        if self.localizes and self.loc:
            self._p("_localization").write_text(
                json.dumps(list(self.loc.values()), indent=1) + "\n")
        if self.localizes and any(self.sweep.values()):
            self._p("_sweep").write_text(json.dumps(
                {f"{t:.6g}": list(v.values()) for t, v in sorted(self.sweep.items()) if v},
                indent=1) + "\n")
        if self.errors:
            self._p("_errors").write_text(json.dumps(self.errors, indent=1) + "\n")
        elif self._p("_errors").is_file():
            self._p("_errors").unlink()
        self.meta.update({
            "n_scored": len(self.scored), "n_errors": len(self.errors),
            "elapsed_s": round(time.time() - self.t0, 1),
            "error_kinds": dict(collections.Counter(e["kind"] for e in self.errors)),
        })
        self._p("_meta").write_text(json.dumps(self.meta, indent=1) + "\n")

    def close(self) -> int:
        self.write()
        n_sel, n_ok, n_err = len(self.rows), len(self.scored), len(self.errors)
        print(f"\n[{self.tag}] wrote {self._p().name}"
              + (f", {self._p('_localization').name}, {self._p('_sweep').name}"
                 if self.localizes and self.loc else "")
              + (f", {self._p('_errors').name}" if self.errors else ""))
        print(f"[{self.tag}] scored {n_ok}/{n_sel}   errors {n_err}   "
              f"{time.time() - self.t0:.0f}s   image_score={self.image_score}")
        if self.errors:
            top = collections.Counter(e["kind"] for e in self.errors).most_common(5)
            print(f"[{self.tag}] ⚠️  error kinds: " + ", ".join(f"{k}×{v}" for k, v in top))
            print(f"[{self.tag}]     these rows are EXCLUDED, not defaulted — "
                  f"metrics.py will print the shortfall")
        cells = collections.Counter(
            f"{r['setting']}/{r.get('generator')}" for r in self.scored.values())
        print(f"[{self.tag}] per cell: " + "  ".join(f"{k}:{v}" for k, v in sorted(cells.items())))


        if self.meta.get("task") != "locate" and \
                not any(r["role"] == "negative" for r in self.scored.values()):
            print(f"[{self.tag}] ⚠️  no NEGATIVES scored — every cell will come out ONE_CLASS. "
                  f"The negative pools are part of the run, not a separate job.")
        return 0 if n_ok else 1


def merge(base: Path, num_shards: int, prune: bool = True) -> int:
    """Fold `results_<tag>_shard*.json` (+ localization, sweep, errors) into unsharded files."""
    shard_files: list[Path] = []
    complete = True

    def parts(suffix, required=False):
        nonlocal complete
        out = []
        for s in range(num_shards):
            p = base.with_name(f"{base.stem}{suffix}_shard{s}{base.suffix}")
            if p.is_file():
                out.append(p)
                shard_files.append(p)
            elif required:
                complete = False


                print(f"  ⚠️  missing {p.name}")
        return out

    def existing(suffix):
        """The already-merged companion file, so a later incremental run ADDS to it rather than replacing it (resume skips rows the merged file holds — see Results.todo)."""
        p = base.with_name(f"{base.stem}{suffix}{base.suffix}")
        try:
            return json.loads(p.read_text()) if p.is_file() else None
        except (json.JSONDecodeError, OSError):
            return None

    by_id: dict[str, dict] = {}
    for p in parts("", required=True):
        for r in json.loads(p.read_text()):
            by_id[r["id"]] = r


    if not by_id:
        existing = 0
        if base.is_file():
            try:
                existing = len(json.loads(base.read_text()))
            except (json.JSONDecodeError, OSError):
                existing = -1
        print(f"⛔ REFUSING to write {base.name}: no shard file yielded a single row.")
        if existing:
            print(f"   {base.name} already holds {existing} row(s) — most likely this tag was merged "
                  f"before and\n   its shards were pruned, which is the normal finished state. Nothing "
                  f"to do; score it directly.")
        else:
            print(f"   and {base.name} is empty or absent, so there is nothing to recover here — the "
                  f"shards\n   are gone. Re-run the arm.")
        return 1
    n_new = len(by_id)
    prior = {r["id"]: r for r in (existing("") or []) if "id" in r}
    merged = {**prior, **by_id}
    base.write_text(json.dumps(list(merged.values()), indent=1) + "\n")
    print(f"merged -> {base} ({len(merged)} rows: {n_new} from shards"
          + (f", {len(merged) - n_new} already merged before" if prior else "") + ")")

    for suffix in ("_localization", "_errors"):
        rows: dict[str, dict] = {}
        for r in existing(suffix) or []:
            rows[r.get("id")] = r
        for p in parts(suffix):
            for r in json.loads(p.read_text()):
                rows[r.get("id")] = r
        if suffix == "_errors":

            rows = {k: v for k, v in rows.items() if k not in merged or "score" not in merged[k]}
        if rows:
            t = base.with_name(f"{base.stem}{suffix}{base.suffix}")
            t.write_text(json.dumps(list(rows.values()), indent=1) + "\n")
            print(f"merged -> {t} ({len(rows)} rows)")

    sweep: dict[str, dict[str, dict]] = {}
    for t, recs in (existing("_sweep") or {}).items():
        sweep.setdefault(t, {}).update({r["id"]: r for r in recs})
    for p in parts("_sweep"):
        for t, recs in json.loads(p.read_text()).items():
            sweep.setdefault(t, {}).update({r["id"]: r for r in recs})
    if sweep:
        t = base.with_name(f"{base.stem}_sweep{base.suffix}")
        t.write_text(json.dumps({k: list(v.values()) for k, v in sweep.items()}, indent=1) + "\n")
        print(f"merged -> {t} ({len(sweep)} thresholds x "
              f"{max(len(v) for v in sweep.values())} images)")

    metas = [json.loads(p.read_text()) for p in parts("_meta")]
    if metas:
        m = dict(metas[0])
        m.update({"n_shards": num_shards,
                  "n_scored": len(merged),
                  "n_scored_this_run": sum(x.get("n_scored", 0) for x in metas),
                  "n_errors": sum(x.get("n_errors", 0) for x in metas),
                  "elapsed_s_max": max(x.get("elapsed_s", 0) for x in metas),
                  "shard_ids_sha256": [x.get("ids_sha256") for x in metas]})
        t = base.with_name(f"{base.stem}_meta{base.suffix}")
        t.write_text(json.dumps(m, indent=1) + "\n")
        print(f"merged -> {t}")


    if prune and shard_files:
        if not complete:
            print("  ⚠️  not pruning: a shard's results file was missing, and resume reads the shard "
                  "files — deleting them would restart that shard from zero")
        else:
            freed = 0
            for q in shard_files:
                try:
                    freed += q.stat().st_size
                    q.unlink()
                except OSError:
                    pass
            print(f"  pruned {len(shard_files)} shard file(s), {freed / 1048576:.1f} MB — the merged files "
                  f"above are what metrics.py reads")
    return 0


def tidy(outputs: str, eval_dir: str, apply: bool = False) -> int:
    """Say what is in `outputs/`, what is load-bearing, and what is safe to delete."""
    out = Path(outputs)
    if not out.is_dir():
        sys.exit(f"{out} does not exist")
    KEEP = ("_localization", "_sweep", "_errors", "_meta", "_mcq", "_restoration")
    files = sorted(out.glob("results_*.json"))
    shards, orphan_shards, arms = [], [], collections.defaultdict(dict)
    for f in files:
        m = re.match(r"results_(.+?)(_localization|_sweep|_errors|_meta|_mcq)?(_shard\d+)?$", f.stem)
        if not m:
            continue
        tag, suffix, shard = m.group(1), m.group(2) or "", m.group(3)
        if shard:
            merged = f.with_name(f"results_{tag}{suffix}{f.suffix}")
            (shards if merged.is_file() else orphan_shards).append((f, merged))
        else:
            arms[tag][suffix or "results"] = f

    def mb(paths):
        return sum(p.stat().st_size for p in paths) / 1048576

    print(f"\n{out}  —  {len(files)} files, {mb(files):.1f} MB\n")
    print(f"  {'arm':<26}{'rows':>8}{'MB':>8}   files present")
    for tag, got in sorted(arms.items()):
        r = got.get("results")
        n = "?"
        if r:
            try:
                n = len(json.loads(r.read_text()))
            except (json.JSONDecodeError, OSError):
                n = "BAD"
        missing = [k for k in ("results", "_localization", "_sweep", "_meta") if k not in got]
        print(f"  {tag:<26}{str(n):>8}{mb(got.values()):>8.1f}   "
              + ", ".join(sorted(k.lstrip('_') or 'results' for k in got))
              + (f"   ⚠️ no {', '.join(x.lstrip('_') for x in missing)}" if missing else ""))

    if shards:
        print(f"\n  scaffolding — {len(shards)} shard file(s), {mb([f for f, _ in shards]):.1f} MB, "
              f"each with its merged counterpart on disk")
    if orphan_shards:
        print(f"\n  ⛔ {len(orphan_shards)} shard file(s) have NO merged counterpart "
              f"({mb([f for f, _ in orphan_shards]):.1f} MB). KEPT: resume reads them, and merging "
              f"is what makes them redundant. Run `--merge` on those tags first.")
    if not shards:
        print("\n  nothing to prune.")
        return 0
    if not apply:
        print("\n  (dry run — add --apply to delete the scaffolding above)")
        return 0
    freed = 0
    for f, _ in shards:
        freed += f.stat().st_size
        f.unlink()
    print(f"\n  deleted {len(shards)} file(s), freed {freed / 1048576:.1f} MB")
    _ = eval_dir
    return 0


def validate(results: Path, eval_dir: str = "eval", gt_dir: str = "eval/gt",
             strict: bool = False) -> int:
    """Check a results file against the contract BEFORE it becomes a number in a table."""
    rows = json.loads(results.read_text())
    table, meta, _root = load_table(eval_dir)
    by_id = {r["id"]: r for r in table}
    mp = results.with_name(f"{results.stem}_meta{results.suffix}")
    rmeta = json.loads(mp.read_text()) if mp.is_file() else {}
    bad: collections.Counter = collections.Counter()
    detail: list[str] = []

    def fail(kind, msg):
        bad[kind] += 1
        if len(detail) < 25:
            detail.append(f"[{kind}] {msg}")

    seen: set[str] = set()
    scores: list[float] = []
    for r in rows:
        rid = r.get("id")
        if rid in seen:
            fail("duplicate_id", rid)
        seen.add(rid)
        if rid not in by_id:
            fail("id_not_in_table", f"{rid} — results built against a different manifest?")
        s = r.get("score")
        if s is None or not isinstance(s, (int, float)) or not np.isfinite(s):
            fail("score_not_finite", f"{rid} score={s!r}")
            continue
        scores.append(float(s))
        if r.get("parse_status", PARSE_OK) != PARSE_OK:
            fail("parse_status_not_ok", f"{rid} {r.get('parse_status')}")


    sides = collections.Counter(r.get("input_max_side") for r in rows if "input_max_side" in r)
    if len(sides) > 1:
        fail("mixed_input_resolution",
             f"rows were scored at DIFFERENT input sizes {dict(sides)} — some downscaled by an OOM "
             f"retry. For a resampling-sensitive model that is two measurements in one cell; re-run "
             f"with one uniform --max-side, or with the GPU free so nothing is retried")
    n_retried = sum(1 for r in rows if r.get("oom_retried"))
    if n_retried:
        fail("oom_retried_rows",
             f"{n_retried} of {len(rows)} rows were retried after a CUDA OOM and are not comparable "
             f"pixel-for-pixel with the rest")

    n_neg = sum(1 for r in rows if r.get("role") == "negative")
    if not n_neg:
        fail("no_negatives", "no label-0 rows scored ⇒ every cell is ONE_CLASS")
    if scores and np.mean(np.array(scores) > 0.9999) > 0.5:
        share = 100 * np.mean(np.array(scores) > 0.9999)

        repoolable = any(r.get("score_variants") for r in rows)
        if repoolable:
            how = ("this arm pools a dense map, so re-pool in logit space: "
                   "`runner_lib.py --rescore --variant logit_topk`")
        else:
            how = ("⚠️ this arm emits ONE score with no dense map, so there is nothing to re-pool — "
                   "the saturation is in the model's own head, most likely because document scans are "
                   "far outside what it was trained on. Not a harness bug. AUC is still computable, "
                   "but ties dominate the top of the ranking, so TPR@FPR at 1% and anything else at "
                   "the low-FPR end is unreliable and `metrics.py` will flag the cell SATURATED. "
                   "Report it as a property of the baseline, and check mean_score_real vs "
                   "mean_score_fake before reading the AUC")
        fail("saturated", f"{share:.0f}% of scores > 0.9999 — {how}")
    missing = [i for i in by_id if i not in seen]


    lp = results.with_name(f"{results.stem}_localization{results.suffix}")
    loc = {r["id"]: r for r in json.loads(lp.read_text())} if lp.is_file() else {}
    gtmasks = Path(gt_dir) / "masks"
    checked_png = 0
    for rid, rec in loc.items():
        row = by_id.get(rid)
        if row is None:
            fail("loc_id_not_in_table", rid)
            continue
        for k in ("tp", "fp", "fn", "gt_pos", "pred_pos", "total_px"):
            if k not in rec:
                fail("loc_missing_key", f"{rid} missing {k}")
        H, W = page_shape(row)
        if rec.get("total_px") not in (H * W, None):
            fail("loc_wrong_total_px",
                 f"{rid} total_px {rec.get('total_px')} != page {H * W} — the map was scored at the "
                 f"wrong resolution, so every pixel metric on this row is wrong")
        want = int(np.count_nonzero(gt_mask_from_bboxes(row.get("tampered_bboxes"), (H, W))))
        if rec.get("gt_pos") != want:
            fail("gt_pos_mismatch",
                 f"{rid} gt_pos {rec.get('gt_pos')} but `tampered_bboxes` rasterizes to {want} — "
                 f"boxes must be xyxy, not xywh")
        if rec.get("tp", 0) > rec.get("gt_pos", 0) or rec.get("tp", 0) > rec.get("pred_pos", 0):
            fail("loc_counts_impossible", f"{rid} {rec}")


        epid = row.get("edit_plan_id")
        if epid and checked_png < 50 and (gtmasks / f"{epid}.png").is_file():
            try:
                from PIL import Image
                png = np.asarray(Image.open(gtmasks / f"{epid}.png").convert("L")) > 0
                if int(png.sum()) != want:


                    fail("gt_png_mismatch",
                         f"{rid} GT png has {int(png.sum())} px, table bboxes give {want} "
                         f"({100 * (want - int(png.sum())) / max(1, want):+.1f}%)")
                checked_png += 1
            except Exception as exc:
                fail("gt_png_unreadable", f"{epid}: {exc}")
    if loc and not any(by_id.get(i, {}).get("role") == "negative" for i in loc):
        fail("loc_no_negatives",
             "localization records cover no negatives ⇒ no L3 false-alarm view and no pixel ROC")


    sp = results.with_name(f"{results.stem}_sweep{results.suffix}")
    if sp.is_file():
        sweep = {float(t): {r["id"]: r for r in recs}
                 for t, recs in json.loads(sp.read_text()).items()}
        thrs = sorted(sweep)
        if len(thrs) < 4:
            fail("sweep_too_short", f"{len(thrs)} thresholds — localization needs a threshold sweep, not a point")
        if max(thrs) < 0.99:
            fail("sweep_not_dense_near_1",
                 f"max threshold {max(thrs)} — the interesting image-FPR range is 1e-4..1e-2, so "
                 f"the pixel ROC will come out PARTIAL_SWEEP")
        common = set.intersection(*[set(sweep[t]) for t in thrs]) if thrs else set()
        for rid in list(common)[:2000]:
            pp = [sweep[t][rid]["pred_pos"] for t in thrs]
            if any(b > a + 1 for a, b in zip(pp, pp[1:])):
                fail("sweep_not_monotone",
                     f"{rid} pred_pos rises with the threshold — the map is inverted, or it is not "
                     f"a probability")
    elif loc and rmeta.get("sweeps", True):


        fail("sweep_missing",
             "localization without a sweep. a single-threshold localization number is never a headline")

    if not mp.is_file():
        fail("meta_missing", "no _meta.json ⇒ no upstream commit, no weight sha, not reproducible")
    else:


        if rmeta.get("cudnn_disabled"):
            print("  ℹ️  this arm ran with --no-cudnn (torch native kernels). Legitimate, but every "
                  "row must\n      come from the same setting — state it beside the number.")
        if rmeta.get("expects_weights", True):
            for k in ("upstream_commit", "weights"):
                if not rmeta.get(k):
                    fail("provenance_incomplete", f"_meta.json has no {k}")

    print(f"\n{results.name}: {len(rows)} scored rows, {len(loc)} localization records, "
          f"{n_neg} negatives, table has {len(by_id)}")
    if missing:
        print(f"  {len(missing)} table rows unscored (e.g. {missing[:3]}) — metrics.py EXCLUDES "
              f"them; finish the run or the cells are partial")
    if bad:
        hard = {k: v for k, v in bad.items() if k not in ("provenance_incomplete",)}
        print("\n❌ validate FAILED" if hard or strict else "\n⚠️  validate: advisory only")
        for k, v in bad.most_common():
            print(f"   {k:<26} {v}")
        for d in detail:
            print(f"     {d}")
        return 1 if (hard or strict) else 0
    print("✅ contract clean — safe to hand to eval/metrics.py")
    return 0


def rescore(results: Path, variant: str, tag: str | None = None) -> int:
    """Swap `score` for another recorded pooling of the same map. No re-inference."""
    rows = json.loads(results.read_text())
    out, miss = [], 0
    for r in rows:
        v = (r.get("score_variants") or {}).get(variant)
        if v is None:
            miss += 1
            continue
        out.append({**r, "score": float(v), "score_pooling": variant})
    if not out:
        sys.exit(f"no row carries score_variants[{variant!r}] — this runner emitted a single score "
                 f"(a model with no dense map has nothing to re-pool)")
    tag = tag or f"{results.stem.replace('results_', '')}_{variant}"
    p = results.with_name(f"results_{tag}.json")
    p.write_text(json.dumps(out, indent=1) + "\n")
    for suffix in ("_localization", "_sweep"):
        src = results.with_name(f"{results.stem}{suffix}{results.suffix}")
        if src.is_file():
            dst = p.with_name(f"{p.stem}{suffix}{p.suffix}")
            dst.write_text(src.read_text())
    print(f"wrote {p} ({len(out)} rows, score = {variant}"
          + (f", {miss} rows had no such variant" if miss else "") + ")")
    print("  localization/sweep files copied unchanged — re-pooling changes the DETECTION score "
          "only,\n  and the mask threshold is untouched, so the loc frontier is the same curve")
    return 0


def write_subset(eval_dir: str, out: Path, per_class: int, seed: int, settings: str) -> int:
    """Freeze an image subset so every model is scored on identical pixels."""
    rows, _meta, _root = load_table(eval_dir)
    sel = select(rows, per_class=per_class, seed=seed, settings=settings)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(r["id"] for r in sel) + "\n")
    c = collections.Counter(r["setting"] for r in sel)
    print(f"wrote {out}  ({len(sel)} ids)  sha "
          f"{hashlib.sha256(out.read_bytes()).hexdigest()[:12]}")
    print("  per setting: " + "  ".join(f"{k}:{v}" for k, v in sorted(c.items())))
    print("  ⚠️  pass this file as --ids to EVERY model being compared, and note that a subset "
          "shrinks\n      each cell's n, so `metrics.py`'s CIs widen accordingly")
    return 0


def load_only_report(tag: str, model=None, extra: dict | None = None, smoke=None) -> int:
    """Print what an arm's environment actually resolved to, then exit 0 without scoring."""
    import platform
    print(f"\n[{tag}] LOAD-ONLY — nothing was scored")
    print(f"  python      {platform.python_version()}  ({sys.executable})")
    try:
        import torch
        cuda = (f"cuda {torch.version.cuda}, {torch.cuda.device_count()} device(s), "
                f"available={torch.cuda.is_available()}") if hasattr(torch, "version") else "?"
        print(f"  torch       {torch.__version__}   {cuda}")
        if torch.cuda.is_available():
            print(f"  gpu0        {torch.cuda.get_device_name(0)}")
    except Exception as exc:
        print(f"  torch       ⚠️  {type(exc).__name__}: {exc}")
    for mod in ("timm", "mmcv", "mmengine", "mmdet", "mmseg", "paddle", "jpegio", "ftfy", "cv2"):
        try:
            m = __import__(mod)
            print(f"  {mod:<11} {getattr(m, '__version__', '(no __version__)')}")
        except Exception:
            pass


    try:
        import torch
        if torch.cuda.is_available():


            import glob as _glob
            import os as _os
            with torch.no_grad():
                prev = torch.backends.cudnn.benchmark
                torch.backends.cudnn.benchmark = True
                x = torch.zeros(1, 3, 512, 512, device="cuda")
                y = torch.nn.Conv2d(3, 64, 7, stride=2, padding=3).cuda()(x)
                y = torch.nn.Conv2d(64, 64, 3, padding=1).cuda()(y)
                torch.nn.Conv2d(64, 256, 1).cuda()(y)
                torch.cuda.synchronize()
                torch.backends.cudnn.benchmark = prev
            print(f"  cudnn       {torch.backends.cudnn.version()}  "
                  f"enabled={torch.backends.cudnn.enabled}  ✅ 512x512 stem + 3x3 + 1x1 ran on the GPU")

            try:


                import nvidia.cudnn as _c
                d = _os.path.join(list(_c.__path__)[0], "lib")
                libs = sorted(_os.path.basename(f)
                              for f in _glob.glob(_os.path.join(d, "libcudnn*.so*")))
                print(f"              cudnn libs: {len(libs)} in {d}")
                if len(libs) < 6:
                    print(f"              ⚠️  only {len(libs)} — cuDNN 9 ships ~8 (engines_precompiled, "
                          f"engines_runtime_compiled,\n                  heuristic, graph, ops, adv, "
                          f"cnn). A partial set is what raises SUBLIBRARY_LOADING_FAILED\n"
                          f"                  on a real conv while a tiny one passes: {libs}")
            except Exception as exc:
                print(f"              (could not inspect the cudnn wheel: {type(exc).__name__}: {exc})")
    except Exception as exc:


        print(f"  cudnn       ⚠️  {type(exc).__name__}: {str(exc)[:170]}")
        print("              This arm BUILDS but a REALISTIC GPU conv raises (512x512 stem, the shape"
              "\n              the arms actually use). Arms that convolve (dtd,"
              "\n              adcdnet, trufor, daf) will fail EVERY image this way; arms that do not"
              "\n              (univfd, dire) may still complete. Fix before trusting either:"
              "\n                • `LD_LIBRARY_PATH= ` so torch uses its bundled nvidia/* libs"
              "\n                • or install the cuDNN the wheel wants — the message above names both"
              "\n                  the compiled-against and the found version")
    if model is not None:
        try:
            n = sum(p.numel() for p in model.parameters())
            dev = next(model.parameters()).device
            print(f"  model       {type(model).__name__}  {n / 1e6:.1f}M params  on {dev}")
        except Exception as exc:
            print(f"  model       built, but could not introspect: {type(exc).__name__}: {exc}")
    for k, v in (extra or {}).items():
        print(f"  {k:<11} {v}")


    if smoke is not None:
        try:
            smoke()
            print(f"  smoke       ✅ one real forward pass through {type(model).__name__ if model else 'the model'}")
        except Exception as exc:
            print(f"  smoke       ❌ {type(exc).__name__}: {str(exc)[:200]}")
            print(f"              The model builds but cannot RUN. Every image would fail exactly this "
                  f"way, so\n              this arm is not ready — fix the environment before spending "
                  f"GPU hours on it.")
            return 3
    print(f"  ✅ [{tag}] environment OK — imports, weights, device and one forward pass all resolved")
    return 0


def base_parser(tag: str, description: str) -> argparse.ArgumentParser:
    """The flags every runner shares, so `--ids` means the same thing in all of them."""
    ap = argparse.ArgumentParser(description=description,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-dir", default="eval")
    ap.add_argument("--outputs", default="outputs")
    ap.add_argument("--tag", default=tag)
    ap.add_argument("--data-root", default=None, help="override test_meta.json's recorded root")
    ap.add_argument("--gpu", default="0", help="cuda id, or -1 for cpu")
    ap.add_argument("--ids", default=None, help="file of entry or page ids — the SAME file for "
                                                "every model being compared")
    ap.add_argument("--settings", default="", help="restrict to settings, e.g. F2,F3. Each selected "
                                                   "fake's own twin is added back, so the negative "
                                                   "pool follows the fakes; name a negative setting "
                                                   "(R, R:resample1024) to score it on its own")
    ap.add_argument("--generators", default="", help="restrict to generators")
    ap.add_argument("--roles", default="", help="restrict to roles: fake,negative,control")
    ap.add_argument("--per-class", type=int, default=0, help="balanced subset: N per setting")
    ap.add_argument("--limit", type=int, default=0, help="cap images (smoke test)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--merge", action="store_true", help="merge this tag's shards and exit")
    ap.add_argument("--thr", type=float, default=0.5,
                    help="primary mask threshold for the _localization file. The FRONTIER is what "
                         "gets reported; this is only the single-threshold companion")
    ap.add_argument("--image-score", default="max", choices=SCORE_VARIANTS,
                    help="which pooling of the dense map becomes `score`. Default max = "
                         "DocTamper-lineage convention; all variants are recorded either way")
    ap.add_argument("--no-cudnn", action="store_true",
                    help="run with cuDNN disabled (torch's native kernels instead). Slower, and the "
                         "numerics differ in the last bits — but it is an implementation detail, not a "
                         "different model, and it unblocks a host whose cuDNN sublibraries will not "
                         "load. Recorded in _meta.json as cudnn_disabled so a run is identifiable")
    ap.add_argument("--no-localization", action="store_true",
                    help="skip mask scoring (detection only, much faster)")
    ap.add_argument("--load-only", action="store_true",
                    help="build the model, print the environment, score NOTHING, exit. This is the "
                         "arm's environment test: it exercises every import, every weight load and "
                         "the CUDA context in seconds instead of failing an hour into a real run")
    return ap


def setup(a, *, localizes: bool = True) -> tuple[list[dict], Path, dict]:
    """Resolve the table + selection for a runner. Returns (rows, root, meta)."""
    if getattr(a, "load_only", False):


        a.limit = 1


    rows, meta, root = load_table(a.eval_dir, a.data_root, quiet=getattr(a, "load_only", False))
    sel = select(rows, shard=a.shard, num_shards=a.num_shards, limit=a.limit, ids_file=a.ids,
                 per_class=a.per_class, settings=a.settings, roles=a.roles,
                 generators=a.generators, seed=a.seed)
    if not sel:
        sys.exit("selection is empty — check --ids / --settings / --limit")
    if getattr(a, "no_cudnn", False):
        try:
            import torch
            torch.backends.cudnn.enabled = False
            print("⚠️  cuDNN DISABLED (--no-cudnn): torch's native kernels. Slower, and the last bits "
                  "of the\n    numerics differ from a cuDNN run — fine within one arm, but do not mix "
                  "cuDNN and non-cuDNN\n    rows in one results file, for the same reason a mixed "
                  "input resolution is not one measurement.")
        except ImportError:
            pass
    if localizes and not a.no_localization:
        n_neg = sum(1 for r in sel if r["role"] == "negative")
        if not n_neg:
            print("⚠️  the selection contains no negatives; L3 and the pixel ROC need them")
    return sel, root, meta


def device_of(a) -> str:
    return "cpu" if str(a.gpu).strip() in ("-1", "cpu", "") else f"cuda:{str(a.gpu).split(',')[0]}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--validate", type=Path, help="check a results file against the contract")
    ap.add_argument("--merge", type=Path, help="merge shards of this results file")
    ap.add_argument("--no-prune", action="store_true",
                    help="with --merge, keep the per-shard files after a complete merge")
    ap.add_argument("--tidy", action="store_true",
                    help="inventory outputs/: what is load-bearing, what is scaffolding")
    ap.add_argument("--outputs", default="outputs")
    ap.add_argument("--apply", action="store_true", help="with --tidy, actually delete")
    ap.add_argument("--num-shards", type=int, default=8)
    ap.add_argument("--rescore", type=Path, help="rewrite `score` from a recorded variant")
    ap.add_argument("--variant", default="logit_topk", choices=SCORE_VARIANTS)
    ap.add_argument("--out-tag", default=None)
    ap.add_argument("--subset", action="store_true", help="freeze a balanced id subset")
    ap.add_argument("--per-class", type=int, default=300)
    ap.add_argument("--settings", default="")
    ap.add_argument("--out", type=Path, default=Path("eval/subsets/balanced.txt"))
    ap.add_argument("--eval-dir", default="eval")
    ap.add_argument("--gt-dir", default="eval/gt")
    ap.add_argument("--strict", action="store_true", help="advisory findings fail too")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    if a.validate:
        return validate(a.validate, a.eval_dir, a.gt_dir, a.strict)
    if a.merge:
        return merge(a.merge, a.num_shards, prune=not a.no_prune)
    if a.tidy:
        return tidy(a.outputs, a.eval_dir, a.apply)
    if a.rescore:
        return rescore(a.rescore, a.variant, a.out_tag)
    if a.subset:
        return write_subset(a.eval_dir, a.out, a.per_class, a.seed, a.settings)
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
