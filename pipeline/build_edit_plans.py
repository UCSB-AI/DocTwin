#!/usr/bin/env python3
"""Stage 5a: plan family A, one scripted single-field edit per page (rendered as F1 and F2).

Deterministic and seeded. Writes `edit_plans/family_a.jsonl`.

    python3 pipeline/build_edit_plans.py --out doctwin_data/real
    python3 pipeline/build_edit_plans.py --out doctwin_data/real --report
    python3 pipeline/build_edit_plans.py --out doctwin_data/real --show dt_000927
"""

from __future__ import annotations

import argparse
import collections
import datetime
import gzip
import hashlib
import json
import random
import re
import sys
from pathlib import Path

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(it, **kw):
        return it

PLAN_VERSION = "edit-plan-v1"
FAMILY = "A"

H_FLOOR = 12.0
H_FLOOR_RELAXED = 9.0


WINDOWS = (768, 1024)
REGEN_MIN_SIDE = 768
CONF_FLOOR = 0.80
POLY_SKEW_TOL = 0.004


STRUCTURED = ("amount", "number", "date", "time", "id_code", "phone")
UNSTRUCTURED = ("name", "address", "text")
NEVER = ("narrative",)
TIER = {**{t: 0 for t in STRUCTURED}, **{t: 1 for t in UNSTRUCTURED}}


def sig(s: str) -> str:
    return "".join("9" if c.isdigit() else "A" if c.isupper() else "a" if c.islower() else c
                   for c in s)


def sig_loose(s: str) -> str:
    return re.sub(r"(.)\1+", r"\1", sig(s))


def seed_for(did: str) -> int:
    """Per-page seed derived from the id, so a re-run reproduces every draw exactly and a partial run can be resumed without changing what earlier pages got."""
    return int(hashlib.sha256(f"{PLAN_VERSION}:{FAMILY}:{did}".encode()).hexdigest()[:16], 16)


def load_pool(out: Path, name: str | None = None):
    p = out / "donors" / ("pool.jsonl.gz" if name is None else f"pool-{name}.jsonl.gz")
    if not p.is_file():
        sys.exit(f"no {p} — run pipeline/build_donors.py first")
    with gzip.open(p, "rt") as fh:
        head = json.loads(fh.readline())
        idx = {}
        for ln in fh:
            b = json.loads(ln)
            by_sig, by_loose = collections.defaultdict(list), collections.defaultdict(list)
            for v in b["values"]:
                by_sig[v["sig"]].append(v)
                by_loose[v["sig_loose"]].append(v)
            idx[(b["rung"], tuple(b["key"]))] = (by_sig, by_loose, b["sig_dist"])
    return head, idx


SPLIT = {"name": "test"}


def load_split(out: Path) -> list[str]:
    sp = out / "splits" / f"{SPLIT['name']}.json"
    if not sp.is_file():
        sys.exit(f"no {sp} — run pipeline/build_splits.py first")
    return json.load(sp.open())["ids"]


def load_ocr_paths(out: Path) -> dict[str, str]:
    """Last row wins — the stage-3 shard is append-only."""
    paths = {}
    for ln in (out / "enrich" / "textract" / "shard-00.jsonl").open():
        d = json.loads(ln)
        if d.get("status") == "ok":
            paths[d["doctwin_id"]] = d["ocr"]["path"]
    return paths


def box_geometry(xyxy_norm: list, W: int, H: int, poly: list | None = None) -> dict:
    x0, y0, x1, y1 = xyxy_norm
    w_px, h_px = (x1 - x0) * W, (y1 - y0) * H
    poly = poly or []


    skew = 0.0
    if len(poly) == 4:
        skew = max(abs(poly[0][1] - poly[1][1]), abs(poly[2][1] - poly[3][1]),
                   abs(poly[0][0] - poly[3][0]), abs(poly[1][0] - poly[2][0]))
    return {"xyxy_norm": [x0, y0, x1, y1],
            "xyxy_px": [round(x0 * W, 1), round(y0 * H, 1), round(x1 * W, 1), round(y1 * H, 1)],
            "w_px": round(w_px, 1), "h_px": round(h_px, 1),
            "aspect": round(w_px / h_px, 2) if h_px else None,
            "skew_norm": round(skew, 5),
            "area_px": round(w_px * h_px, 1),
            "area_frac": round((w_px * h_px) / (W * H), 6)}


def eligible_scopes(mask: dict, W: int, H: int) -> tuple[list[str], list[str], int | None]:
    """Which renders this target supports, why any is excluded, and the splice window it needs."""
    scopes, why = [], []
    win = next((w for w in WINDOWS if mask["w_px"] <= w and mask["h_px"] <= w), None)
    if win:
        scopes.append("splice")
    else:
        why.append(f"splice_excluded:mask_{int(mask['w_px'])}x{int(mask['h_px'])}px_"
                   f"exceeds_{max(WINDOWS)}")
    if min(W, H) >= REGEN_MIN_SIDE:
        scopes.append("regen")
    else:
        why.append(f"regen_excluded:page_min_side_{min(W, H)}px_below_{REGEN_MIN_SIDE}")
    return scopes, why, win


def synthesise(vt: str, value: str, rng: random.Random) -> str | None:
    """Same signature, different digits. Only ever used for a STRUCTURED type: there is no honest way to invent a company name from a format, so unstructured targets are skipped instead of synthesised. Every attempt is checked by `plausible`, which is what stops a randomised date from coming out as `8/78/1019`."""
    for _ in range(MAX_TRIES):
        out, i = [], 0
        while i < len(value):
            if value[i].isdigit():
                j = i
                while j < len(value) and value[j].isdigit():
                    j += 1
                n = j - i

                digits = [str(rng.randint(1, 9))] + [str(rng.randint(0, 9)) for _ in range(n - 1)] \
                    if n > 1 else [str(rng.randint(0, 9))]
                out.append("".join(digits))
                i = j
            else:
                out.append(value[i]); i += 1
        cand = "".join(out)
        if cand != value and plausible(vt, value, cand):
            return cand
    return None


LEN_BAND = 0.25
MAX_TRIES = 40

DATE_FMTS = ("%d/%m/%Y", "%m/%d/%Y", "%Y/%m/%d", "%d/%m/%y", "%m/%d/%y", "%y/%m/%d",
             "%d-%m-%Y", "%m-%d-%Y", "%Y-%m-%d", "%d-%m-%y", "%m-%d-%y",
             "%d.%m.%Y", "%m.%d.%Y", "%Y.%m.%d", "%d.%m.%y", "%m.%d.%y",
             "%d %b %Y", "%b %d, %Y", "%B %d, %Y", "%d %B %Y", "%b-%Y", "%b/%y",
             "%d/%m", "%m/%d", "%d-%m", "%m-%d")
DATE_TOKEN = re.compile(r"\d{1,4}[/.\-]\d{1,2}(?:[/.\-]\d{2,4})?")


def date_formats(tok: str) -> set[str]:
    """Every format the token is a *valid* date under. Empty means it is not a date at all — or, for something shaped like one, that it is impossible."""
    ok = set()
    for f in DATE_FMTS:
        try:
            datetime.datetime.strptime(tok, f)
            ok.add(f)
        except ValueError:
            pass
    return ok


def plausible(vt: str, old: str, new: str) -> bool:
    """Reject a formally-matching donor that a human would spot instantly."""
    if vt == "date":
        o, n = DATE_TOKEN.findall(old), DATE_TOKEN.findall(new)
        if len(o) != len(n):
            return False
        for a, b in zip(o, n):
            fa = date_formats(a)
            if fa and not (fa & date_formats(b)):
                return False
    if vt in ("amount", "number"):
        if re.search(r"[1-9]", old) and not re.search(r"[1-9]", new):
            return False
    return True


def draw_donor(vt: str, lang: str, dtype: str, value: str, did: str, idx, rng: random.Random,
               page_values: set[str]):
    """Exact signature, then loose, then a length band, then synthesis."""
    s, sl = sig(value), sig_loose(value)
    rungs = [("vt_lang_dtype", (vt, lang, dtype)), ("vt_lang", (vt, lang)), ("vt", (vt,))]
    legal = lambda v: v["v"] not in page_values and did not in v["pages"]

    def take(cands, how, rung):
        """First *plausible* legal candidate, in a seeded random order. Sampling without replacement rather than one blind pick: a bucket often holds a valid donor right next to an impossible one, and rejecting the bucket over its first draw would push the plan down a rung for no reason."""
        rng.shuffle(cands)
        for v in cands[:MAX_TRIES]:
            if plausible(vt, value, v["v"]):
                return v["v"], {"source": f"{how}@{rung}", "sig": v["sig"],
                                "donor_n_pages": v["n_pages"]}
        return None

    for how, table_i in (("exact_sig", 0), ("loose_sig", 1)):
        want = s if table_i == 0 else sl
        for rung, key in rungs:
            entry = idx.get((rung, key))
            if not entry:
                continue
            hit = take([v for v in entry[table_i].get(want, []) if legal(v)], how, rung)
            if hit:
                return hit
    if vt in STRUCTURED:
        for _ in range(MAX_TRIES):
            cand = synthesise(vt, value, rng)
            if cand and cand not in page_values:
                return cand, {"source": "synthesised", "sig": sig(cand), "donor_n_pages": 0}
            if not cand:
                break
    else:
        lo, hi = len(value) * (1 - LEN_BAND), len(value) * (1 + LEN_BAND)
        for rung, key in rungs:
            entry = idx.get((rung, key))
            if not entry:
                continue
            hit = take([v for vs in entry[0].values() for v in vs
                        if lo <= v["len"] <= hi and legal(v)], "len_band", rung)
            if hit:
                return hit
    return None, None


LADDER = [
    ("primary",   dict(rel=("high",), grounding=("exact",), h=H_FLOOR, coref_ok=False, conf=True)),
    ("coref_ok",  dict(rel=("high",), grounding=("exact",), h=H_FLOOR, coref_ok=True,  conf=True)),
    ("h9",        dict(rel=("high",), grounding=("exact",), h=H_FLOOR_RELAXED, coref_ok=True, conf=True)),
    ("medium",    dict(rel=("high", "medium"), grounding=("exact",), h=H_FLOOR_RELAXED, coref_ok=True, conf=True)),
    ("any",       dict(rel=("high", "medium", "low"), grounding=("exact", "substring", "whole_line"),
                       h=0.0, coref_ok=True, conf=False)),
]


def type_order(rng: random.Random) -> dict[str, int]:
    """A per-page priority over value types: structured tier first, shuffled within each tier."""
    s, u = list(STRUCTURED), list(UNSTRUCTURED)
    rng.shuffle(s); rng.shuffle(u)
    return {t: i for i, t in enumerate(s + u)}


def candidates(kvd: dict, lines: list, rung_name: str, rule: dict,
               torder: dict[str, int]) -> list[tuple]:
    """Fields passing one ladder rung, ranked best-first."""
    coref = set()
    for g in kvd["coref_groups"]:
        coref.update(g)
    W, H = kvd["raster_px"]
    out = []
    for i, f in enumerate(kvd["fields"]):
        if not f["grounded"] or f["value_type"] in NEVER:
            continue
        if f["forgery_relevance"] not in rule["rel"] or f["grounding"] not in rule["grounding"]:
            continue
        if (f.get("h_px") or 0) < rule["h"]:
            continue
        if not rule["coref_ok"] and i in coref:
            continue
        j = f["line"]
        if not (0 <= j < len(lines)):
            continue
        ctx = box_geometry(lines[j]["xyxy_norm"], W, H, lines[j].get("poly"))
        mask = box_geometry(f["xyxy_norm"], W, H)
        conf = f.get("conf_min")

        if rule["conf"] and conf is not None and conf < CONF_FLOOR:
            continue
        if rule["conf"] and ctx["skew_norm"] > POLY_SKEW_TOL:
            continue


        mask["headroom_px"] = round(max(0.0, (lines[j]["xyxy_norm"][2] - f["xyxy_norm"][2]) * W), 1)
        geo = {"mask": mask, "context": ctx}
        scopes, _, win = eligible_scopes(mask, W, H)
        if "splice" not in scopes and rung_name != LADDER[-1][0]:
            continue


        out.append((0 if "splice" in scopes else 1, win or 10 ** 6,
                    TIER.get(f["value_type"], 9), torder.get(f["value_type"], 99),
                    -(f.get("h_px") or 0), i, f, geo))
    out.sort(key=lambda t: t[:6])
    return out


def plan_page(did: str, kvd: dict, lines: list, idx, warn: list) -> dict | None:
    rng = random.Random(seed_for(did))
    torder = type_order(rng)
    W, H = kvd["raster_px"]
    lang = kvd["doc"]["language_primary"] or "und"
    dtype = kvd["doc"]["type"]

    page_values = {(f["value_text"] or "").strip() for f in kvd["fields"] if f["grounded"]}
    for rung_name, rule in LADDER:
        for *_, i, f, geo in candidates(kvd, lines, rung_name, rule, torder):
            value = (f["value_text"] or "").strip()
            if not value:
                continue
            new, donor = draw_donor(f["value_type"], lang, dtype, value, did, idx, rng,
                                    page_values)
            if new is None:
                continue
            mask, ctx = geo["mask"], geo["context"]
            scopes, excl, win = eligible_scopes(mask, W, H)
            notes = list(warn) + excl
            grow = len(new) - len(value)
            if grow > 0 and mask["headroom_px"] < grow * mask["h_px"] * 0.5:
                notes.append(f"tight_reflow:+{grow}ch_into_{mask['headroom_px']:.0f}px")
            conf = f.get("conf_min")
            if conf is not None and conf < CONF_FLOOR:


                notes.append(f"low_ocr_conf:{conf:.2f}")
            if donor["source"].startswith("len_band"):
                notes.append("weak_donor:length_band_only")
            if rung_name != "primary":
                notes.append(f"ladder_rung:{rung_name}")
            return {
                "plan_version": PLAN_VERSION,
                "edit_plan_id": f"epA_{did}",
                "doctwin_id": did,
                "family": FAMILY,
                "plan_method": "script",
                "n_edits": 1,
                "seed": seed_for(did),
                "ladder_rung": rung_name,
                "doc": {"type": dtype, "language_primary": lang},
                "edits": [{
                    "field_idx": i,
                    "key": f["key"],
                    "value_type": f["value_type"],
                    "forgery_relevance": f["forgery_relevance"],
                    "old_value": value,
                    "new_value": new,
                    "donor": donor,
                    "value_span": {"line": f["line"], "word_idx": f["word_idx"]},
                    "conf_min": f.get("conf_min"),
                    "glyph_h_px": f.get("h_px"),
                }],


                "edit_region": {"role": "mask", "line": f["line"], **mask},
                "context_region": {"role": "conditioning", "line": f["line"], **ctx},
                "mask_area_px": mask["area_px"],
                "mask_area_frac": mask["area_frac"],
                "eligible_scopes": scopes,
                "geometry": {"page_px": [W, H], "window_px": win,
                             "window_escalated": bool(win and win != WINDOWS[0]),
                             "context_fits_window": bool(win and ctx["w_px"] <= win)},
                "warnings": notes,
            }
    return None


MULTI_K = (2, 3, 4)
MULTI_RUNG = "medium"


def _overlaps(a: list, b: list) -> bool:
    return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])


def plan_page_multi(did: str, kvd: dict, lines: list, idx, warn: list) -> dict | None:
    """Family B by script (training set only): 2–4 random fields, each given a random donor value."""
    rng = random.Random(int(hashlib.sha256(f"{PLAN_VERSION}:B-script:{did}".encode())
                            .hexdigest()[:16], 16))
    k = rng.choice(MULTI_K)
    W, H = kvd["raster_px"]
    lang = kvd["doc"]["language_primary"] or "und"
    dtype = kvd["doc"]["type"]
    page_values = {(f["value_text"] or "").strip() for f in kvd["fields"] if f["grounded"]}
    rule = dict(LADDER)[MULTI_RUNG]
    cands = [c for c in candidates(kvd, lines, MULTI_RUNG, rule, type_order(rng)) if c[0] == 0]
    rng.shuffle(cands)
    edits, notes, taken = [], list(warn), []
    for *_, i, f, geo in cands:
        if len(edits) == k:
            break
        value = (f["value_text"] or "").strip()
        mask, ctx = geo["mask"], geo["context"]
        if not value or any(_overlaps(mask["xyxy_norm"], t) for t in taken):
            continue
        used = page_values | {e["new_value"] for e in edits}
        new, donor = draw_donor(f["value_type"], lang, dtype, value, did, idx, rng, used)
        if new is None:
            continue
        _, _, win = eligible_scopes(mask, W, H)
        taken.append(mask["xyxy_norm"])
        edits.append({
            "field_idx": i, "key": f["key"], "value_type": f["value_type"],
            "forgery_relevance": f["forgery_relevance"],
            "old_value": value, "new_value": new, "donor": donor,
            "value_span": {"line": f["line"], "word_idx": f["word_idx"]},
            "conf_min": f.get("conf_min"), "glyph_h_px": f.get("h_px"),
            "mask": {"line": f["line"], **mask}, "context": {"line": f["line"], **ctx},
            "window_px": win,
        })
        if donor["source"].startswith("len_band"):
            notes.append(f"weak_donor:{i}")
    if len(edits) < 2:
        return None
    if len(edits) < k:
        notes.append(f"fewer_edits_than_drawn:{len(edits)}<{k}")
    edits.sort(key=lambda e: e["field_idx"])
    mask_px = sum(e["mask"]["area_px"] for e in edits)
    return {
        "plan_version": PLAN_VERSION,
        "edit_plan_id": f"epB_{did}",
        "doctwin_id": did,
        "family": "B",
        "plan_method": "script",
        "n_edits": len(edits),
        "seed": seed_for(did),
        "doc": {"type": dtype, "language_primary": lang},
        "edits": edits,
        "field_groups": [],
        "n_relations_verified": 0,
        "n_relations_verified_any": 0,
        "mask_area_px": round(mask_px, 1),
        "mask_area_frac": round(mask_px / (W * H), 6),
        "eligible_scopes": ["splice"],
        "geometry": {"page_px": [W, H], "window_px": max(e["window_px"] for e in edits)},
        "warnings": notes + ["script_multi_field"],
    }


def describe_multi(plans: list[dict], n_pages: int) -> None:
    print(f"\n{len(plans)} scripted multi-field plans for {n_pages} pages")
    print("  n_edits:", dict(sorted(collections.Counter(p["n_edits"] for p in plans).items())))
    print("  value_type:", dict(collections.Counter(
        e["value_type"] for p in plans for e in p["edits"]).most_common()))
    print("  donor source:", dict(collections.Counter(
        e["donor"]["source"].split("@")[0] for p in plans for e in p["edits"])))
    ar = sorted(p["mask_area_frac"] for p in plans) or [0]
    print(f"  mask_area_frac: p50={ar[len(ar)//2]*100:.3f}% p95={ar[int(.95*len(ar))]*100:.3f}%")


def verify(out: Path, plans: list[dict]) -> int:
    """Re-check every invariant against the sidecars, independently of how the plans were made."""
    ids = set(load_split(out))
    bad = collections.Counter()
    seen = set()
    for p in plans:
        did = p["doctwin_id"]
        e = p["edits"][0]
        if did in seen:
            bad["duplicate_page"] += 1
        seen.add(did)
        if did not in ids:
            bad["page_not_in_split"] += 1
        if p["edit_plan_id"] != f"epA_{did}":
            bad["plan_id_mismatch"] += 1
        if e["old_value"] == e["new_value"]:
            bad["no_op_edit"] += 1
        if not plausible(e["value_type"], e["old_value"], e["new_value"]):
            bad["implausible_value"] += 1
        if e["value_type"] in NEVER:
            bad["forbidden_value_type"] += 1
        if not p["eligible_scopes"]:
            bad["no_renderable_scope"] += 1
        if "splice" not in p["eligible_scopes"]:
            bad["unpairable_no_splice"] += 1
        with gzip.open(out / "enrich" / "structure" / "kv" / f"{did}.json.gz", "rt") as fh:
            kvd = json.load(fh)

        if e["new_value"] in {(f["value_text"] or "").strip()
                              for f in kvd["fields"] if f["grounded"]}:
            bad["s21_donor_on_target_page"] += 1
        f = kvd["fields"][e["field_idx"]]
        if (f["value_text"] or "").strip() != e["old_value"]:
            bad["field_idx_drift"] += 1
        W, H = kvd["raster_px"]
        m = p["edit_region"]
        if m["xyxy_norm"] != f["xyxy_norm"]:
            bad["mask_is_not_value_box"] += 1
        if not (0 <= m["xyxy_norm"][0] < m["xyxy_norm"][2] <= 1.0001
                and 0 <= m["xyxy_norm"][1] < m["xyxy_norm"][3] <= 1.0001):
            bad["mask_out_of_page"] += 1
        if p["geometry"]["page_px"] != [W, H]:
            bad["page_px_mismatch"] += 1
        if "regen" in p["eligible_scopes"] and min(W, H) < REGEN_MIN_SIDE:
            bad["regen_below_min_side"] += 1
    if len(seen) != len(ids):
        bad["pages_without_a_plan"] = len(ids - seen)
    print(f"verified {len(plans)} plans against the sidecars")
    if bad:
        for k, v in bad.most_common():
            print(f"  ❌ {k}: {v}")
        return 1
    print("  ✅ every invariant holds: coverage, ids, disjointness, plausibility, "
          "mask == value box, scope feasibility")
    return 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="doctwin_data/real")
    ap.add_argument("--report", action="store_true", help="describe an existing plan file")
    ap.add_argument("--verify", action="store_true",
                    help="re-check every invariant against the sidecars; exits non-zero on failure")
    ap.add_argument("--show", metavar="ID", help="print one page's plan")
    ap.add_argument("--limit", type=int, help="plan only the first N pages (smoke test)")
    ap.add_argument("--split", default="test",
                    help="splits/<name>.json to plan for: `test`, or `trainval` in the training tree")
    ap.add_argument("--donor-pools", default=None,
                    help="e.g. `train,val`: each page draws donors only from donors/pool-<its split>"
                         ".jsonl.gz. Default: the single donors/pool.jsonl.gz (test corpus)")
    ap.add_argument("--multi", action="store_true",
                    help="write scripted multi-field plans (2–4 random fields, random donors, no "
                         "consistency) to family_b.jsonl instead of family A. Training set only.")
    args = ap.parse_args()
    SPLIT["name"] = args.split

    out = Path(args.out)
    dest = out / "edit_plans" / ("family_b.jsonl" if args.multi else "family_a.jsonl")
    if args.multi:
        if args.split == "test":
            sys.exit("--multi is for the training tree: the test set's F3 plans are LLM-authored")
        if dest.is_file() and any('"plan_method": "llm"' in ln for ln in dest.open()):
            sys.exit(f"{dest} holds LLM plans; refusing to overwrite them with scripted ones")

    if args.verify:
        if not dest.is_file():
            sys.exit(f"no {dest} — build it first")
        sys.exit(verify(out, [json.loads(ln) for ln in dest.open() if ln.strip()]))

    if args.report or args.show:
        if not dest.is_file():
            sys.exit(f"no {dest} — build it first")
        plans = [json.loads(ln) for ln in dest.open() if ln.strip()]
        if args.show:
            hit = next((p for p in plans if p["doctwin_id"] == args.show), None)
            print(json.dumps(hit, indent=1, ensure_ascii=False) if hit
                  else f"{args.show} has no plan")
            return
        describe(plans, out)
        return

    ids = load_split(out)
    if args.limit:
        ids = ids[:args.limit]


    pool_of, pools = {}, {}
    if args.donor_pools:
        for name in [x.strip() for x in args.donor_pools.split(",") if x.strip()]:
            spf = out / "splits" / f"{name}.json"
            if not spf.is_file():
                sys.exit(f"no {spf}")
            for d in json.load(spf.open())["ids"]:
                pool_of[d] = name
            pools[name] = load_pool(out, name)[1]
            print(f"donor pool {name}: {len(pools[name])} buckets")
        orphan = [d for d in ids if d not in pool_of]
        if orphan:
            sys.exit(f"{len(orphan)} page(s) in no --donor-pools split, e.g. {orphan[:3]}")
    else:
        pools[None] = load_pool(out)[1]
    ocr_paths = load_ocr_paths(out)
    kvdir = out / "enrich" / "structure" / "kv"

    plans, failed = [], []
    for did in tqdm(ids, desc="planning", unit="page"):
        warn = []
        kvp = kvdir / f"{did}.json.gz"
        if not kvp.is_file() or did not in ocr_paths:
            failed.append((did, "missing_sidecar")); continue
        with gzip.open(kvp, "rt") as fh:
            kvd = json.load(fh)
        with gzip.open(out / ocr_paths[did], "rt") as fh:
            lines = json.load(fh)["lines"]
        pool = pool_of.get(did)
        p = (plan_page_multi if args.multi else plan_page)(did, kvd, lines, pools[pool], warn)
        if p is not None and pool is not None:
            p["donor_pool"] = pool
        if p is None:
            failed.append((did, "no_viable_target"))
        else:
            plans.append(p)

    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w") as fh:
        for p in plans:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"\nwrote {dest}  ({len(plans)} plans)")
    if failed:
        print(f"⚠️  {len(failed)} page(s) with no plan: "
              f"{dict(collections.Counter(w for _, w in failed))}, e.g. {failed[:5]}")
    if args.multi:
        describe_multi(plans, len(ids))
        return
    describe(plans, out)


def describe(plans: list[dict], out: Path) -> None:
    corpus = {}
    for ln in (out / "base.jsonl").open():
        r = json.loads(ln); corpus[r["doctwin_id"]] = r["source_dataset"]
    print(f"\n{len(plans)} plans")
    print("  ladder rung:", dict(collections.Counter(p["ladder_rung"] for p in plans)))
    print("  donor source:", dict(collections.Counter(
        p["edits"][0]["donor"]["source"].split("@")[0] for p in plans)))
    print("  donor bucket rung:", dict(collections.Counter(
        p["edits"][0]["donor"]["source"].partition("@")[2] or "—" for p in plans)))
    warn = collections.Counter(w.split(":")[0] for p in plans for w in p["warnings"])
    print("  warnings:", dict(warn) or "none")
    print("  value_type:", dict(collections.Counter(
        p["edits"][0]["value_type"] for p in plans).most_common()))
    print("  eligible_scopes:", dict(collections.Counter(
        ",".join(p["eligible_scopes"]) for p in plans)))
    print("  splice window:", dict(collections.Counter(
        p["geometry"]["window_px"] for p in plans)),
        "| context fits:", sum(p["geometry"]["context_fits_window"] for p in plans))
    ar = sorted(p["mask_area_frac"] for p in plans)
    print(f"  mask_area_frac: p05={ar[len(ar)//20]*100:.3f}% p50={ar[len(ar)//2]*100:.3f}% "
          f"p95={ar[int(.95*len(ar))]*100:.3f}%")
    print("\n  corpus       plans   regen-eligible   mask p50 (% page)   rung!=primary")
    by = collections.defaultdict(list)
    for p in plans:
        by[corpus.get(p["doctwin_id"], "?")].append(p)
    for c, ps in sorted(by.items()):
        reg = sum(1 for p in ps if "regen" in p["eligible_scopes"])
        m = sorted(p["mask_area_frac"] for p in ps)
        nonp = sum(1 for p in ps if p["ladder_rung"] != "primary")
        print(f"  {c:<12}{len(ps):>6}{reg:>14}   {m[len(m)//2]*100:>14.3f}%{nonp:>14}")


if __name__ == "__main__":
    main()
