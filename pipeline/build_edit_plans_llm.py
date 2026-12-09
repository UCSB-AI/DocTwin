#!/usr/bin/env python3
"""Stage 5b: plan family B, a coupled multi-field edit per page (rendered as F3).

An LLM picks fields whose values must stay consistent (a line amount, the subtotal, the tax,
the total), writes new values, and the plan is verified before it is kept. Writes
`edit_plans/family_b.jsonl`; resumable.

    python3 pipeline/build_edit_plans_llm.py --per-corpus 5 --dry-run   # show the prompt
    python3 pipeline/build_edit_plans_llm.py --yes --workers 8
    python3 pipeline/build_edit_plans_llm.py --provider anthropic --yes  # ANTHROPIC_API_KEY
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import gzip
import hashlib
import json
import os
import random
import re
import shutil
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_edit_plans import (
    CONF_FLOOR, NEVER, POLY_SKEW_TOL, SPLIT, WINDOWS, box_geometry, load_split, plausible, seed_for,
)

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(it, **kw):
        return it

STAGE = "edit_plans_llm"
STAGE_VERSION = "build_edit_plans_llm.py/1.0"
PLAN_VERSION = "edit-plan-v1"
FAMILY = "B"
USD_IN, USD_OUT = 15.0, 75.0

MIN_EDITS, MAX_EDITS = 2, 4


MAX_FIELDS_SHOWN = 140
NUM_TOL_ABS, NUM_TOL_REL = 0.02, 0.005


MAX_TRANSIENT_TRIES = 14
MAX_PARSE_TRIES = 4
BACKOFF_CAP = 45.0

RELATIONS = ("sum", "product", "percent", "equal", "date_order")

SYSTEM = """\
You plan document forgeries for a detection benchmark. You are given the key/value fields \
already extracted from one page, each with an index, and you choose a small set of them to \
alter so that the altered page remains internally consistent.

The point is coherence. A forger who changes a line-item amount and leaves the total alone has \
produced a document that fails its own arithmetic. Your job is to change a value AND every \
other value that must follow from it.

Reply with a single JSON object, no prose and no markdown fence:

{"edits": [{"idx": <int>, "old_value": "<verbatim copy of the field's value>", \
"new_value": "<the replacement>"}, ...],
 "relations": [{"kind": "sum|product|percent|equal|date_order", "target": <idx>, \
"parts": [<idx>, ...], "note": "<short>"}, ...],
 "rationale": "<one sentence: what a forger gains by this>"}

Rules:
- Choose between 2 and 4 edits. Fewer than 2 is not a valid answer.
- `idx` must be an index from the field list given to you. Never invent one.
- `old_value` must be copied character-for-character from that field. It is checked.
- `new_value` must keep the original's format exactly: same currency symbol, same thousands and \
decimal separators, same date order and padding, same number of digits where the format is \
fixed. `1,191.00` may become `9,040.00`; it may not become `9040`.
- Keep values possible. A month is 1-12. A quantity of 0 is not a forgery anyone attempts.
- `relations` must state the arithmetic or logical links you preserved, over the indices you \
edited plus any indices you relied on. They are evaluated numerically, so only claim what is \
true both before and after your change.
    * `sum`     — target == the sum of parts (a total over its line items)
    * `product` — target == parts[0] * parts[1] (quantity x unit price)
    * `percent` — target == parts[0] * rate, where parts[1] is the rate field if there is one \
(tax on a subtotal)
    * `equal`   — target and parts hold the same value (the same figure printed twice)
    * `date_order` — target's date falls on or after parts[0]'s date (due after issue)
- **Every field carrying the same figure must change together.** If a total appears five times \
on a receipt, changing four of them leaves a visible contradiction. The repeated-value groups \
are listed for you. If propagating a change would need more than 4 edits, choose a different \
field whose propagation fits.
- If the page has no arithmetic to preserve, pick fields that are linked by meaning instead — \
the same figure repeated, a date and its derived date — and say so with `equal` or `date_order`.
- Prefer amounts, dates, identifiers and quantities. Never choose a long free-text paragraph.
"""


NUM_CLEAN = re.compile(r"[^\d,.\-]")
CURRENCY_WORD = re.compile(r"[A-Za-z]+\.?")


def to_num(s: str) -> float | None:
    """Parse a printed amount, guessing the decimal separator from where it sits."""


    t = NUM_CLEAN.sub("", CURRENCY_WORD.sub(" ", s or "")).strip()
    if not t or t in "-.,":
        return None


    neg = (t.startswith("-") or t.endswith("-")
           or ("(" in (s or "") and ")" in (s or "")))
    t = t.strip("-")
    last_dot, last_com = t.rfind("."), t.rfind(",")
    if last_dot >= 0 and last_com >= 0:

        dec, thou = (".", ",") if last_dot > last_com else (",", ".")
    elif last_com >= 0:

        dec, thou = ((",", ".") if len(t) - last_com - 1 in (1, 2) else (".", ","))
    elif last_dot >= 0:


        dec, thou = ((".", ",") if len(t) - last_dot - 1 in (1, 2) else (",", "."))
    else:
        dec, thou = ".", ","
    t = t.replace(thou, "").replace(dec, ".")
    try:
        v = float(t)
    except ValueError:
        return None
    return -v if neg else v


def close(a: float, b: float) -> bool:
    return abs(a - b) <= max(NUM_TOL_ABS, NUM_TOL_REL * max(abs(a), abs(b)))


MONTHS = {m: i for i, m in enumerate(
    ("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"), 1)}


MONTH_WORD = re.compile(
    r"\b(JAN|JANUARY|FEB|FEBRUARY|MAR|MARCH|APR|APRIL|MAY|JUN|JUNE|JUL|JULY|AUG|AUGUST"
    r"|SEP|SEPT|SEPTEMBER|OCT|OCTOBER|NOV|NOVEMBER|DEC|DECEMBER)\b")

ORDINAL = re.compile(r"(?<=\d)(ST|ND|RD|TH)\b")


def to_date(s: str):
    """Parse a printed date, numeric or month-name, or return None."""
    import datetime
    t = (s or "").strip()
    if not t:
        return None

    u = ORDINAL.sub("", t.upper()).replace(" OF ", " ")
    u = re.sub(r"[,.]", " ", u)
    m = MONTH_WORD.search(re.sub(r"\s+", " ", u))
    if m:
        mon = MONTHS[m.group(1)[:3]]
        nums = [int(n) for n in re.findall(r"\d{1,4}", u)]
        year = next((n for n in nums if n > 31), None)
        if year is None and nums:
            year = 2000 + nums[-1] if nums[-1] <= 68 else 1900 + nums[-1]
        day = next((n for n in nums if 1 <= n <= 31 and n != year), 1)
        if year:
            try:
                return datetime.datetime(year, mon, day)
            except ValueError:
                return None

    from build_edit_plans import DATE_TOKEN, date_formats
    for tok in DATE_TOKEN.findall(t):
        for f in sorted(date_formats(tok)):
            try:
                return datetime.datetime.strptime(tok, f)
            except ValueError:
                pass
    return None


def check_relation(rel: dict, values: dict[int, str]) -> bool | None:
    """Evaluate one claimed relation over a mapping of field index -> value string."""
    kind, tgt, parts = rel.get("kind"), rel.get("target"), rel.get("parts") or []
    if kind not in RELATIONS or tgt not in values:
        return None
    if kind == "equal":
        got = [values[p] for p in parts if p in values]
        if not got:
            return None
        tn, gn = to_num(values[tgt]), [to_num(g) for g in got]
        if tn is not None and all(g is not None for g in gn):
            return all(close(tn, g) for g in gn)


        td, gd = to_date(values[tgt]), [to_date(g) for g in got]
        if td is not None and all(g is not None for g in gd):
            return all(td == g for g in gd)
        return all(values[tgt].strip() == g.strip() for g in got)
    if kind == "date_order":
        a = to_date(values[tgt])
        bs = [to_date(values[p]) for p in parts if p in values]
        bs = [b for b in bs if b]
        if not a or not bs:
            return None
        return all(a >= b for b in bs)
    nums = [to_num(values[p]) for p in parts if p in values]
    t = to_num(values[tgt])
    if t is None or not nums or any(n is None for n in nums):
        return None
    if kind == "sum":
        return close(t, sum(nums))
    if kind == "product":
        if len(nums) < 2:
            return None
        p = 1.0
        for n in nums:
            p *= n
        return close(t, p)
    if kind == "percent":
        if len(nums) == 1:
            return None
        base, rate = nums[0], nums[1]
        r = rate / 100.0 if abs(rate) > 1 else rate
        return close(t, base * r)
    return None


PRESETS = {
    "claude-opus-5":     "us.anthropic.claude-opus-5",
    "claude-sonnet-5":   "us.anthropic.claude-sonnet-5",
    "claude-fable-5":    "us.anthropic.claude-fable-5",
    "claude-opus-4.8":   "us.anthropic.claude-opus-4-8",
    "claude-sonnet-4.5": "us.anthropic.claude-sonnet-4-5-v1:0",
}
TRANSIENT = ("Throttling", "TooManyRequests", "RateLimit", "Timeout", "ServiceUnavailable",
             "ModelError", "Internal", "Overloaded", "APIConnection", "APIStatus",
             "BadGateway", "Unavailable")


FATAL = ("NoCredentials", "CredentialsError", "ExpiredToken", "InvalidClientTokenId",
         "UnrecognizedClient", "AccessDenied", "AccessDeniedException", "UnauthorizedOperation",
         "ValidationException", "ResourceNotFound", "AuthenticationError", "PermissionError",
         "EndpointConnectionError")


class Fatal(RuntimeError):
    """A misconfiguration that every remaining page would hit identically."""


def is_transient(exc: Exception) -> bool:
    blob = f"{type(exc).__name__}: {exc}"
    return any(k in blob for k in TRANSIENT)


def is_fatal(exc: Exception) -> bool:
    blob = f"{type(exc).__name__}: {exc}"
    return not is_transient(exc) and any(k in blob for k in FATAL)


class Model:
    def __init__(self, provider: str, model: str, region: str,
                 temperature: float | None, max_tokens: int, profile: str | None = None):
        self.provider, self.region = provider, region
        self.temperature, self.max_tokens = temperature, max_tokens
        self.model = PRESETS.get(model, model) if provider == "bedrock" else model
        if provider == "bedrock":
            import boto3
            from botocore.config import Config
            cfg = Config(region_name=region, retries={"max_attempts": 0},
                         read_timeout=180, connect_timeout=10)
            sess = boto3.Session(profile_name=profile) if profile else boto3.Session()
            self.client = sess.client("bedrock-runtime", config=cfg)
        else:
            try:
                import anthropic
            except ImportError:
                sys.exit("pip install anthropic, or drop --provider anthropic to use Bedrock")
            if not os.environ.get("ANTHROPIC_API_KEY"):
                sys.exit("ANTHROPIC_API_KEY is not set. Bedrock is the default and uses the "
                         "standard AWS credential chain — just omit --provider.")
            self.client = anthropic.Anthropic()

    def __call__(self, system: str, user: str) -> tuple[str, dict]:
        if self.provider == "anthropic":
            kw = {} if self.temperature is None else {"temperature": self.temperature}
            r = self.client.messages.create(
                model=self.model, max_tokens=self.max_tokens, system=system,
                messages=[{"role": "user", "content": user}], **kw)
            text = "".join(b.text for b in r.content if b.type == "text")
            meta = {"in": r.usage.input_tokens, "out": r.usage.output_tokens,
                    "stop_reason": r.stop_reason}
        else:
            body = {"anthropic_version": "bedrock-2023-05-31", "max_tokens": self.max_tokens,
                    "system": system, "messages": [{"role": "user", "content": user}]}
            if self.temperature is not None:
                body["temperature"] = self.temperature
            r = self.client.invoke_model(modelId=self.model, body=json.dumps(body))
            p = json.loads(r["body"].read())
            u = p.get("usage") or {}
            text = "".join(b.get("text", "") for b in p.get("content", []))
            meta = {"in": u.get("input_tokens"), "out": u.get("output_tokens"),
                    "stop_reason": p.get("stop_reason")}
        if not text.strip():
            raise RuntimeError(f"EmptyContentError: stop_reason={meta['stop_reason']!r}, "
                               f"usage={meta} — reasoning models spend max_tokens on hidden "
                               f"reasoning: raise --max-tokens above {self.max_tokens}.")
        return text, meta


FENCE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$")


def parse_json(text: str) -> dict:
    t = FENCE.sub("", text.strip())
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        a, b = t.find("{"), t.rfind("}")
        if a >= 0 and b > a:
            return json.loads(t[a:b + 1])
        raise


def read_jsonl(p: Path) -> list[dict]:
    if not p.is_file():
        return []
    with p.open() as fh:
        return [json.loads(ln) for ln in fh if ln.strip()]


def canonical_sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def offer(kvd: dict) -> tuple[list[int], str]:
    """The field menu. Returns the indices offered and the rendered text."""
    idxs, rows = [], []
    for i, f in enumerate(kvd["fields"]):
        if not f["grounded"] or f["value_type"] in NEVER:
            continue
        idxs.append(i)
        rows.append(f'{i}\t{f["value_type"]}\t{f["key"]}\t{f["value_text"]}')
    if len(idxs) > MAX_FIELDS_SHOWN:


        h = MAX_FIELDS_SHOWN // 2
        cut = len(idxs) - MAX_FIELDS_SHOWN
        rows = rows[:h] + [f'... {cut} field(s) omitted ...'] + rows[len(rows) - (MAX_FIELDS_SHOWN - h):]
        idxs = idxs[:h] + idxs[len(idxs) - (MAX_FIELDS_SHOWN - h):]
    d = kvd["doc"]
    head = (f'document: {d["type"]} | language: {d["language_primary"] or "?"}\n'
            f'{d["description"][:200]}\n\n'
            f'fields (index, type, key, value):\n')
    coref = kvd.get("coref_groups") or []
    tail = (f'\n\nvalues repeated on this page (same figure, several fields): {coref}'
            if coref else "")
    return idxs, head + "\n".join(rows) + tail


def build_plan(did: str, kvd: dict, lines: list, obj: dict) -> dict:
    """Turn a model reply into a checked plan. Never trusts an index or an echo."""
    W, H = kvd["raster_px"]
    fields = kvd["fields"]
    drop = collections.Counter()
    edits, notes = [], []

    for e in (obj.get("edits") or [])[:MAX_EDITS]:
        try:
            i = int(e["idx"])
        except (KeyError, TypeError, ValueError):
            drop["bad_idx"] += 1
            continue
        if not 0 <= i < len(fields):
            drop["idx_out_of_range"] += 1
            continue
        f = fields[i]
        old = (f["value_text"] or "").strip()
        new = str(e.get("new_value") or "").strip()
        if not f["grounded"] or f["value_type"] in NEVER:
            drop["ungroundable_field"] += 1
            continue


        if str(e.get("old_value") or "").strip() != old:
            drop["old_value_echo_mismatch"] += 1
            continue
        if not new or new == old:
            drop["no_op"] += 1
            continue
        if not plausible(f["value_type"], old, new):
            drop["implausible"] += 1
            continue
        j = f["line"]
        if not 0 <= j < len(lines):
            drop["line_out_of_range"] += 1
            continue
        ctx = box_geometry(lines[j]["xyxy_norm"], W, H, lines[j].get("poly"))
        mask = box_geometry(f["xyxy_norm"], W, H)
        win = next((w for w in WINDOWS if mask["w_px"] <= w and mask["h_px"] <= w), None)
        if win is None:
            drop["mask_exceeds_window"] += 1
            continue


        if ctx["skew_norm"] > POLY_SKEW_TOL:
            notes.append(f"off_axis_line:{i}:{ctx['skew_norm']:.4f}")
        edits.append({
            "field_idx": i, "key": f["key"], "value_type": f["value_type"],
            "forgery_relevance": f["forgery_relevance"],
            "old_value": old, "new_value": new,
            "donor": {"source": "llm", "sig": None, "donor_n_pages": 0},
            "value_span": {"line": f["line"], "word_idx": f["word_idx"]},
            "conf_min": f.get("conf_min"), "glyph_h_px": f.get("h_px"),
            "mask": {"line": f["line"], **mask}, "context": {"line": f["line"], **ctx},
            "window_px": win,
        })
        conf = f.get("conf_min")
        if conf is not None and conf < CONF_FLOOR:
            notes.append(f"low_ocr_conf:{i}:{conf:.2f}")


    page = {i: (f["value_text"] or "").strip()
            for i, f in enumerate(fields) if f["grounded"]}
    after = dict(page)
    for e in edits:
        after[e["field_idx"]] = e["new_value"]
    edited = {e["field_idx"] for e in edits}
    rels, verified, verified_any = [], 0, 0
    for rel in (obj.get("relations") or [])[:12]:
        before, aft = check_relation(rel, page), check_relation(rel, after)


        touches = bool(edited & ({rel.get("target")} | set(rel.get("parts") or [])))
        if before is None or aft is None:
            state = "unverifiable"
        elif before and aft:
            state = "verified" if touches else "verified_untouched"
            verified_any += 1
            verified += bool(touches)
        elif before and not aft:
            state = "broken"
        else:
            state = "did_not_hold_before"
        rels.append({"kind": rel.get("kind"), "target": rel.get("target"),
                     "parts": rel.get("parts"), "note": str(rel.get("note") or "")[:120],
                     "held_before": before, "holds_after": aft, "state": state,
                     "touches_edit": touches})
    if any(r["state"] == "broken" for r in rels):
        notes.append("relation_broken")


    covered = set()
    for r in rels:
        if r["holds_after"]:
            covered |= {r["target"]} | set(r["parts"] or [])
    stranded = []
    for grp in (kvd.get("coref_groups") or []):
        hit = [i for i in grp if i in edited]
        if not hit:
            continue
        for i in grp:
            if i in edited or i not in page or i in covered:
                continue
            old_of_hit = {e["old_value"] for e in edits if e["field_idx"] in hit}
            if page[i] in old_of_hit:
                stranded.append(i)
    if stranded:
        notes.append(f"coref_stranded:{','.join(map(str, sorted(set(stranded))))}")
    if verified == 0:


        notes.append("no_verified_relation")

    mask_px = sum(e["mask"]["area_px"] for e in edits)
    return {
        "plan_version": PLAN_VERSION,
        "edit_plan_id": f"epB_{did}",
        "doctwin_id": did,
        "family": FAMILY,
        "plan_method": "llm",
        "n_edits": len(edits),
        "seed": seed_for(did),
        "doc": {"type": kvd["doc"]["type"],
                "language_primary": kvd["doc"]["language_primary"] or "und"},
        "edits": edits,


        "field_groups": rels,


        "n_relations_verified": verified,
        "n_relations_verified_any": verified_any,
        "coref_stranded": sorted(set(stranded)),
        "rationale": str(obj.get("rationale") or "")[:300],
        "mask_area_px": round(mask_px, 1),
        "mask_area_frac": round(mask_px / (W * H), 6),
        "eligible_scopes": ["splice"],
        "geometry": {"page_px": [W, H],
                     "window_px": max((e["window_px"] for e in edits), default=None)},
        "dropped": dict(drop),
        "warnings": notes,
    }


def process(did: str, ctx: dict) -> dict:
    row = {"doctwin_id": did, "source_dataset": ctx["corpus"].get(did), "status": "ok",
           "warnings": [], "_prov": ctx["prov"](did)}
    with gzip.open(ctx["out"] / "enrich" / "structure" / "kv" / f"{did}.json.gz", "rt") as fh:
        kvd = json.load(fh)
    with gzip.open(ctx["out"] / ctx["ocr"][did], "rt") as fh:
        lines = json.load(fh)["lines"]

    idxs, menu = offer(kvd)
    if len(idxs) < MIN_EDITS:
        row["status"] = "skipped"
        row["warnings"].append(f"only_{len(idxs)}_editable_fields")
        return row


    obj, usage, nudge, delay = None, {}, "", 2.0
    n_transient = n_parse = 0
    while True:
        try:
            raw, usage = ctx["model"](SYSTEM, menu + nudge)
            obj = parse_json(raw)
            if len(obj.get("edits") or []) < MIN_EDITS:
                raise ValueError(f"TooFewEdits: {len(obj.get('edits') or [])}")
            break
        except Exception as exc:
            if is_fatal(exc):
                raise Fatal(f"{type(exc).__name__}: {exc}") from exc
            if is_transient(exc):
                n_transient += 1
                if n_transient >= MAX_TRANSIENT_TRIES:
                    row["status"] = "error"
                    row["error"] = (f"throttled out after {n_transient} attempts: "
                                    f"{type(exc).__name__}: {exc}")[:300]
                    return row
                row["warnings"].append("transient_retry")


                time.sleep(delay * (0.5 + random.random()))
                delay = min(delay * 2, BACKOFF_CAP)
            else:
                n_parse += 1
                if n_parse >= MAX_PARSE_TRIES:
                    row["status"] = "error"
                    row["error"] = f"{type(exc).__name__}: {exc}"[:300]
                    return row
                row["warnings"].append(f"retry:{type(exc).__name__}")
                nudge = ("\n\nYour previous reply was rejected. Reply with the JSON object only "
                         "— no prose, no markdown fence — and include at least 2 edits, each "
                         "with an `idx` from the list above and `old_value` copied "
                         "character-for-character.")
                time.sleep(1)

    plan = build_plan(did, kvd, lines, obj)
    row["warnings"] += plan["warnings"]
    if plan["n_edits"] < MIN_EDITS:


        row["status"] = "insufficient"
        row["fallback"] = "family_a_single"
        row["dropped"] = plan["dropped"]
        row["plan"] = plan
    else:
        row["plan"] = plan
    row["api"] = {"model": ctx["model"].model, "in_tokens": usage.get("in"),
                  "out_tokens": usage.get("out"), "stop_reason": usage.get("stop_reason")}
    if usage.get("stop_reason") == "max_tokens":
        row["warnings"].append("output_truncated")
    return row


def collect(out: Path, shard: str = "shard-00.jsonl") -> list[dict]:
    """Latest row per page wins, as in stages 3 and 4."""
    rows = {}
    for r in read_jsonl(out / "edit_plans" / shard):
        rows[r["doctwin_id"]] = r
    return list(rows.values())


def emit(out: Path, shard: str = "shard-00.jsonl") -> int:
    """Write `family_b.jsonl` from the shard — the shard is the log, this is the artifact."""
    if shard != "shard-00.jsonl":
        print(f"not emitting family_b.jsonl from a non-canonical shard ({shard}) — "
              f"use --report to read this arm")
        return 0
    rows = [r for r in collect(out, shard) if r["status"] == "ok" and r.get("plan")]
    dest = out / "edit_plans" / "family_b.jsonl"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w") as fh:
        for r in sorted(rows, key=lambda r: r["doctwin_id"]):
            fh.write(json.dumps(r["plan"], ensure_ascii=False) + "\n")
    print(f"wrote {dest}  ({len(rows)} plans)")
    return len(rows)


def rescore(out: Path, shard_name: str, apply: bool) -> None:
    """Re-evaluate every stored relation against the sidecars, with today's parsers. No API calls."""
    shard = out / "edit_plans" / shard_name
    if not shard.is_file():
        sys.exit(f"no {shard}")


    rows = [json.loads(ln) for ln in shard.open() if ln.strip()]
    latest = {r["doctwin_id"]: id(r) for r in rows}
    moved, delta = collections.Counter(), 0
    n_coh_before = n_coh_after = 0
    n_ok = 0
    for r in rows:
        if r.get("status") != "ok":
            continue
        counts = latest[r["doctwin_id"]] == id(r)
        n_ok += counts
        p = r["plan"]
        with gzip.open(out / "enrich" / "structure" / "kv"
                       / f"{p['doctwin_id']}.json.gz", "rt") as fh:
            kvd = json.load(fh)
        page = {i: (f["value_text"] or "").strip()
                for i, f in enumerate(kvd["fields"]) if f["grounded"]}
        after = dict(page)
        for e in p["edits"]:
            after[e["field_idx"]] = e["new_value"]
        edited = {e["field_idx"] for e in p["edits"]}
        was_coh = bool(strict_verified(p)) and not p.get("coref_stranded")
        n_coh_before += was_coh and counts
        verified = verified_any = 0
        for g in p["field_groups"]:
            before, aft = check_relation(g, page), check_relation(g, after)
            touches = bool(edited & ({g.get("target")} | set(g.get("parts") or [])))
            if before is None or aft is None:
                st = "unverifiable"
            elif before and aft:
                st = "verified" if touches else "verified_untouched"
                verified_any += 1
                verified += bool(touches)
            elif before and not aft:
                st = "broken"
            else:
                st = "did_not_hold_before"
            if st != g["state"] and counts:
                moved[f"{g['state']} -> {st}"] += 1
            g.update(held_before=before, holds_after=aft, state=st, touches_edit=touches)
        delta += (verified - p["n_relations_verified"]) * counts
        p["n_relations_verified"] = verified
        p["n_relations_verified_any"] = verified_any
        covered = set()
        for g in p["field_groups"]:
            if g["holds_after"]:
                covered |= {g["target"]} | set(g["parts"] or [])
        strand = set()
        for grp in (kvd.get("coref_groups") or []):
            hit = [i for i in grp if i in edited]
            if not hit:
                continue
            olds = {e["old_value"] for e in p["edits"] if e["field_idx"] in hit}
            strand |= {i for i in grp if i not in edited and i in page
                       and i not in covered and page[i] in olds}
        p["coref_stranded"] = sorted(strand)


        w = [x for x in p.get("warnings", [])
             if not x.startswith(("no_verified_relation", "relation_broken", "coref_stranded"))]
        if any(g["state"] == "broken" for g in p["field_groups"]):
            w.append("relation_broken")
        if strand:
            w.append("coref_stranded:" + ",".join(map(str, sorted(strand))))
        if not verified:
            w.append("no_verified_relation")
        p["warnings"] = w


        rw = [x for x in r.get("warnings", [])
              if not x.startswith(("no_verified_relation", "relation_broken", "coref_stranded"))]
        r["warnings"] = rw + [x for x in w if x.startswith(
            ("no_verified_relation", "relation_broken", "coref_stranded"))]
        n_coh_after += (bool(strict_verified(p)) and not p.get("coref_stranded")) and counts
    ok = n_ok
    print(f"{shard.name}: {ok} ok plans re-scored against the sidecars, no API calls")
    for k, v in moved.most_common():
        print(f"  {k}: {v}")
    print(f"\n  verified relations: {delta:+d}")
    print(f"  coherent plans: {n_coh_before} -> {n_coh_after} of {ok} "
          f"({100 * n_coh_before / ok:.1f}% -> {100 * n_coh_after / ok:.1f}%)")
    if not apply:
        print("\ndry run — nothing written. Re-run with --apply to rewrite the shard.")
        return
    shutil.copy2(shard, shard.with_suffix(shard.suffix + ".pre_rescore"))
    shard.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(f"\nrewrote {shard} (previous copy at {shard.name}.pre_rescore)")


def strict_verified(plan: dict) -> int:
    """Relations that hold after the edit AND constrain an edited field, recomputed from `field_groups` rather than read from the stored scalar."""
    return sum(1 for g in plan.get("field_groups") or []
               if g.get("state") in ("verified", "verified_untouched") and g.get("touches_edit"))


def report(out: Path, shard: str = "shard-00.jsonl") -> int:
    rows = collect(out, shard)
    if not rows:
        print("no rows yet")
        return 0
    st = collections.Counter(r["status"] for r in rows)
    print(f"{len(rows)} rows: " + ", ".join(f"{k} {v}" for k, v in st.most_common()))
    plans = [r["plan"] for r in rows if r["status"] == "ok" and r.get("plan")]
    if not plans:
        return 0
    tin = sum((r.get("api") or {}).get("in_tokens") or 0 for r in rows)
    tout = sum((r.get("api") or {}).get("out_tokens") or 0 for r in rows)
    print(f"  tokens: {tin:,} in + {tout:,} out "
          f"≈ ${tin / 1e6 * USD_IN + tout / 1e6 * USD_OUT:.2f} at Opus rates "
          f"(≈ ${tin / 1e6 * 3 + tout / 1e6 * 15:.2f} at Sonnet rates)")
    print(f"  n_edits: {dict(sorted(collections.Counter(p['n_edits'] for p in plans).items()))}")
    print("  value_type:", dict(collections.Counter(
        e["value_type"] for p in plans for e in p["edits"]).most_common()))


    sv = {p["edit_plan_id"]: strict_verified(p) for p in plans}
    vr = collections.Counter(sv[p["edit_plan_id"]] for p in plans)
    coh = sum(1 for p in plans if sv[p["edit_plan_id"]] > 0)
    strand = sum(1 for p in plans if p.get("coref_stranded"))
    clean = sum(1 for p in plans
                if sv[p["edit_plan_id"]] > 0 and not p.get("coref_stranded"))
    print(f"\n  ⚠️  relations verified per plan: {dict(sorted(vr.items()))}")
    print(f"      {coh} of {len(plans)} plans ({100 * coh / len(plans):.1f}%) preserve at least "
          f"one relation that provably held before the edit.")
    print(f"      {strand} plan(s) strand a repeated value — a field still printing the old "
          f"figure.")
    print(f"      ⇒ {clean} ({100 * clean / len(plans):.1f}%) are coherent on both counts. "
          f"The rest are multi-field\n        but leave a contradiction, i.e. F2 with more "
          f"fields. This fraction bounds the F2-vs-F3\n        effect size: an incoherent F3 "
          f"plan cannot exhibit a coupled edit, so report\n        the gap on this "
          f"subset or report it conditioned on coherence — never pooled and unlabelled.")
    rs = collections.Counter(g["state"] for p in plans for g in p["field_groups"])
    print(f"  relation states: {dict(rs.most_common())}")
    kinds = collections.Counter(g["kind"] for p in plans for g in p["field_groups"]
                                if g["state"] == "verified" and g.get("touches_edit"))
    print(f"  verified by kind: {dict(kinds.most_common())}")
    touch = sum(1 for p in plans for g in p["field_groups"]
                if g["state"] == "verified_untouched")
    if touch:
        pad = sum(1 for p in plans if not strict_verified(p)
                  and any(g.get("state") == "verified_untouched"
                          or (g.get("state") == "verified" and not g.get("touches_edit"))
                          for g in p["field_groups"]))
        print(f"  ⚠️  {touch} relation(s) hold but touch no edited field — true about the page, "
              f"they did not constrain\n      the plan, and so are NOT counted as coherence. "
              f"{pad} plan(s) would have looked coherent on the\n      loose count and are not.")
    dr = collections.Counter()
    for r in rows:
        dr.update(r.get("plan", {}).get("dropped") or {})
    print(f"  dropped edits: {dict(dr.most_common())}")
    warn = collections.Counter(w.split(":")[0] for r in rows for w in r["warnings"])
    print(f"  warnings: {dict(warn.most_common())}")
    a = sorted(p["mask_area_frac"] for p in plans)
    print(f"  mask_area_frac (union of all edits): p05={a[len(a)//20]*100:.3f}% "
          f"p50={a[len(a)//2]*100:.3f}% p95={a[int(.95*len(a))]*100:.3f}%")
    by = collections.defaultdict(list)
    for r in rows:
        if r["status"] == "ok" and r.get("plan"):
            by[r.get("source_dataset") or "?"].append(r["plan"])
    print("\n  corpus       plans   mean n_edits   % coherent")
    for c, ps in sorted(by.items()):
        n = sum(p["n_edits"] for p in ps) / len(ps)
        k = 100 * sum(1 for p in ps if strict_verified(p)
                      and not p.get("coref_stranded")) / len(ps)
        print(f"  {c:<12}{len(ps):>6}{n:>14.2f}{k:>13.1f}%")
    print("  (% coherent is the both-counts figure: a verified relation and nothing stranded.)")
    return 0


def verify(out: Path, shard: str = "shard-00.jsonl", allow_partial: bool = False) -> int:
    """Re-check the plans against the sidecars. Reads the artifact for the canonical shard and the shard itself for a bake-off arm — an arm is precisely what you want to verify *before* committing to a full run, and it deliberately never emits an artifact to verify."""
    if shard == "shard-00.jsonl":
        dest = out / "edit_plans" / "family_b.jsonl"
        if not dest.is_file():
            sys.exit(f"no {dest} — build it first")
        plans = [json.loads(ln) for ln in dest.open() if ln.strip()]
    else:
        plans = [r["plan"] for r in collect(out, shard)
                 if r["status"] == "ok" and r.get("plan")]
        if not plans:
            sys.exit(f"no ok plans in {shard}")
        print(f"verifying the {shard} arm directly (no artifact is emitted for an arm)")
    split = set(load_split(out))
    bad, seen = collections.Counter(), set()
    for p in plans:
        did = p["doctwin_id"]
        if did in seen:
            bad["duplicate_page"] += 1
        seen.add(did)
        if did not in split:
            bad["page_not_in_split"] += 1
        if p["edit_plan_id"] != f"epB_{did}":
            bad["plan_id_mismatch"] += 1
        if not MIN_EDITS <= p["n_edits"] <= MAX_EDITS:
            bad["n_edits_out_of_range"] += 1
        if p["eligible_scopes"] != ["splice"]:
            bad["scope_not_splice_only"] += 1
        if len({e["field_idx"] for e in p["edits"]}) != len(p["edits"]):
            bad["duplicate_field_edited"] += 1
        with gzip.open(out / "enrich" / "structure" / "kv" / f"{did}.json.gz", "rt") as fh:
            kvd = json.load(fh)
        for e in p["edits"]:
            f = kvd["fields"][e["field_idx"]]
            if (f["value_text"] or "").strip() != e["old_value"]:
                bad["old_value_drift"] += 1
            if e["mask"]["xyxy_norm"] != f["xyxy_norm"]:
                bad["mask_is_not_value_box"] += 1
            if e["old_value"] == e["new_value"]:
                bad["no_op_edit"] += 1
            if not plausible(e["value_type"], e["old_value"], e["new_value"]):
                bad["implausible_value"] += 1


        page = {i: (f["value_text"] or "").strip()
                for i, f in enumerate(kvd["fields"]) if f["grounded"]}
        after = dict(page)
        for e in p["edits"]:
            after[e["field_idx"]] = e["new_value"]
        edits_idx = {e["field_idx"] for e in p["edits"]}
        recomputed = sum(1 for g in p["field_groups"]
                         if check_relation(g, page) and check_relation(g, after)
                         and (edits_idx & ({g.get("target")} | set(g.get("parts") or []))))
        if recomputed != p["n_relations_verified"]:
            bad["relation_verdict_not_reproducible"] += 1
        edited = {e["field_idx"] for e in p["edits"]}
        covered = set()
        for g in p["field_groups"]:
            if check_relation(g, after):
                covered |= {g["target"]} | set(g["parts"] or [])
        strand = set()
        for grp in (kvd.get("coref_groups") or []):
            hit = [i for i in grp if i in edited]
            if not hit:
                continue
            olds = {e["old_value"] for e in p["edits"] if e["field_idx"] in hit}
            strand |= {i for i in grp
                       if i not in edited and i in page and i not in covered
                       and page[i] in olds}
        if sorted(strand) != p.get("coref_stranded", []):
            bad["coref_stranded_not_reproducible"] += 1
    print(f"verified {len(plans)} family-B plans against the sidecars")


    absent = sorted(split - seen)
    if absent:
        print(f"  ⚠️  coverage: {len(absent)} of {len(split)} pages in the split have no "
              f"family-B plan")
        corpus = {}
        for ln in (out / "base.jsonl").open():
            r = json.loads(ln)
            corpus[r["doctwin_id"]] = r.get("source_dataset")
        by = collections.Counter(corpus.get(i) for i in absent)
        print("      by corpus: " + ", ".join(f"{k} {v}" for k, v in by.most_common()))
        print(f"      e.g. {', '.join(absent[:8])}{' …' if len(absent) > 8 else ''}")
        print("      each is `error` (a re-run re-calls it by default) or `insufficient` "
              "(<2 feasible edits ⇒ no F3 for that page). --report on the shard says which.")
        if not allow_partial:
            print("      pass --allow-partial to accept a partial F3 cell deliberately")
    if bad:
        for k, v in bad.most_common():
            print(f"  ❌ {k}: {v}")
        return 1
    if absent and not allow_partial:
        return 1
    print("  ✅ ids, edit counts, echoes, masks, plausibility and every relation verdict "
          "reproduce from the sidecars")
    if absent:
        print(f"  ✅ partial F3 cell accepted: {len(plans)} of {len(split)} pages")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="doctwin_data/real")
    ap.add_argument("--split", default="test",
                    help="splits/<name>.json to plan for: `test`, or `trainval` in the training tree")
    ap.add_argument("--shard", default="shard-00.jsonl",
                    help="resume/append log. Give a bake-off arm its own shard "
                         "(e.g. bakeoff-opus.jsonl) so arms do not overwrite each "
                         "other; only shard-00.jsonl emits family_b.jsonl")
    ap.add_argument("--provider", choices=["bedrock", "anthropic"], default="bedrock")
    ap.add_argument("--model", default="claude-opus-5",
                    help=f"preset or raw id; presets: {', '.join(PRESETS)}")
    ap.add_argument("--region", default=os.environ.get("AWS_REGION", "us-west-2"))
    ap.add_argument("--profile", default=os.environ.get("AWS_PROFILE"),
                    help="AWS profile for Bedrock; stage 4 ran under a Bedrock-scoped role, "
                         "so name it here rather than relying on the ambient environment")


    ap.add_argument("--max-tokens", type=int, default=12000)
    ap.add_argument("--temperature", type=float, default=None,
                    help="only sent when given; the reasoning models reject it")
    ap.add_argument("--corpora", help="comma-separated source_dataset filter")
    ap.add_argument("--ids", help="comma-separated doctwin_ids, or @file")
    ap.add_argument("--per-corpus", type=int, help="N strided pages from each corpus")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--redo", action="store_true", help="re-call pages that have a row (re-pays)")


    ap.add_argument("--keep-errors", action="store_true",
                    help="leave errored pages alone instead of re-calling them")
    ap.add_argument("--retry-errors", action="store_true",
                    help=argparse.SUPPRESS)
    ap.add_argument("--dry-run", action="store_true", help="print one prompt, call nothing")
    ap.add_argument("--rescore", action="store_true",
                    help="re-evaluate stored relations with the current parsers; no API calls")
    ap.add_argument("--apply", action="store_true",
                    help="with --rescore, rewrite the shard (default is a dry run)")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--allow-partial", action="store_true",
                    help="with --verify, accept a family-B cell that covers fewer pages than the "
                         "split (the gap is always printed either way)")
    ap.add_argument("--emit", action="store_true",
                    help="rewrite family_b.jsonl from the shard without calling anything")
    ap.add_argument("--yes", action="store_true", help="required for more than 100 pages")
    args = ap.parse_args()
    SPLIT["name"] = args.split

    out = Path(args.out)
    if args.rescore:
        rescore(out, args.shard, args.apply)
        return
    if args.report:
        return report(out, args.shard)
    if args.verify:
        return verify(out, args.shard, args.allow_partial)
    if args.emit:
        emit(out, args.shard)
        return 0

    ids = load_split(out)


    sp_path = out / "splits" / f"{SPLIT['name']}.json"
    sp = json.load(sp_path.open())
    print(f"split {sp_path}: n={sp['n']} sha {sp['ids_sha256'][:12]}"
          f"   ⇠ must match the host you consider authoritative")
    corpus = {}
    for ln in (out / "base.jsonl").open():
        r = json.loads(ln)
        corpus[r["doctwin_id"]] = r["source_dataset"]
    ocr = {}
    for r in read_jsonl(out / "enrich" / "textract" / "shard-00.jsonl"):
        if r.get("status") == "ok":
            ocr[r["doctwin_id"]] = r["ocr"]["path"]
    kvdir = out / "enrich" / "structure" / "kv"
    recs = [d for d in ids if d in ocr and (kvdir / f"{d}.json.gz").is_file()]
    print(f"{len(ids)} pages in the split, {len(recs)} with OCR and a structure sidecar")

    if args.corpora:
        want = {s.strip() for s in args.corpora.split(",")}
        recs = [d for d in recs if corpus.get(d) in want]
    if args.ids:
        spec = args.ids
        if spec.startswith("@"):
            spec = Path(spec[1:]).read_text()
        want = {s.strip() for s in spec.replace("\n", ",").split(",") if s.strip()}
        recs = [d for d in recs if d in want]
    if args.per_corpus:
        by = collections.defaultdict(list)
        for d in recs:
            by[corpus.get(d)].append(d)
        picked = []
        for c in sorted(by, key=str):
            g = by[c]
            step = max(1, len(g) // args.per_corpus)
            picked += g[::step][:args.per_corpus]
        recs = sorted(picked)
        print(f"--per-corpus {args.per_corpus}: {len(recs)} pages")
    if args.limit:
        recs = recs[:args.limit]

    params = {"system_sha": canonical_sha(SYSTEM), "model": PRESETS.get(args.model, args.model),
              "provider": args.provider, "temperature": args.temperature,
              "min_edits": MIN_EDITS, "max_edits": MAX_EDITS,
              "max_fields_shown": MAX_FIELDS_SHOWN}
    params_sha = canonical_sha(params)
    kv_sha = {}

    def prov(did: str) -> dict:


        sha = kv_sha.get(did, "")
        fp = hashlib.sha256("|".join([STAGE, STAGE_VERSION, params_sha, sha]).encode()).hexdigest()
        return {"stage": STAGE, "stage_version": STAGE_VERSION, "params_sha256": params_sha,
                "structure_sha256": sha or None, "fingerprint": fp}

    for r in read_jsonl(out / "enrich" / "structure" / "shard-00.jsonl"):
        if r.get("status") == "ok":
            kv_sha[r["doctwin_id"]] = r["structure"]["sha256"]

    shard = out / "edit_plans" / args.shard
    prior = {r["doctwin_id"]: r for r in read_jsonl(shard)}
    todo = []
    for d in recs:
        p = prior.get(d)
        if p and not args.redo:
            fresh = (p.get("_prov") or {}).get("fingerprint") == prov(d)["fingerprint"]
            if fresh and (p["status"] in ("ok", "skipped") or args.keep_errors):
                continue
        todo.append(d)


    est_in = len(todo) * 1750


    est_out = len(todo) * (1650 if "opus" in args.model else 2450)
    usd_in, usd_out = (USD_IN, USD_OUT) if "opus" in args.model else (3.0, 15.0)
    print(f"{len(recs) - len(todo)} already current, {len(todo)} to call "
          f"(≈{est_in:,} in + ≈{est_out:,} out ≈ "
          f"${est_in / 1e6 * usd_in + est_out / 1e6 * usd_out:.2f} at {args.model} rates)")

    if args.dry_run:
        if todo:
            d = todo[0]
            with gzip.open(kvdir / f"{d}.json.gz", "rt") as fh:
                kvd = json.load(fh)
            idxs, menu = offer(kvd)


            print(f"\n--- prompt for {d} ({corpus.get(d)}), {len(idxs)} fields offered, "
                  f"{len(menu)} chars ---\n{menu}")
        print("\ndry run, nothing called")
        return 0
    if not todo:
        emit(out, args.shard)
        return report(out, args.shard)
    if len(todo) > 100 and not args.yes:
        print(f"\nRefusing to send {len(todo)} pages without --yes. These pages are "
              f"licence-restricted and PII-unaudited (`pii.audited: false`); sending their "
              f"field values to a third-party API is a data-transfer decision, not a build "
              f"step. Run --per-corpus 5 on two models first and compare --report.",
              file=sys.stderr)
        return 3

    ctx = {"out": out, "ocr": ocr, "corpus": corpus, "prov": prov,
           "model": Model(args.provider, args.model, args.region,
                          args.temperature, args.max_tokens, args.profile)}
    print(f"{args.provider}: {ctx['model'].model}"
          + (f" in {args.region}" if args.provider == "bedrock" else "")
          + (f" via profile {args.profile}" if args.profile else ""))
    lock = threading.Lock()
    shard.parent.mkdir(parents=True, exist_ok=True)
    done = errs = coh = nplan = tin = tout = 0
    fatal = None
    with shard.open("a") as fh, cf.ThreadPoolExecutor(args.workers) as pool:
        futs = {pool.submit(process, d, ctx): d for d in todo}
        bar = tqdm(cf.as_completed(futs), total=len(futs), unit="pg", desc=f"planB/{args.model}",
                   smoothing=0.05, dynamic_ncols=True)
        for fut in bar:
            d = futs[fut]
            try:
                row = fut.result()
            except Fatal as exc:


                fatal = str(exc)
                for f in futs:
                    f.cancel()
                continue
            except cf.CancelledError:


                continue
            except Exception as exc:
                row = {"doctwin_id": d, "source_dataset": corpus.get(d), "status": "error",
                       "error": f"{type(exc).__name__}: {exc}"[:300], "warnings": []}
            with lock:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()
            done += 1
            errs += row["status"] == "error"
            if row["status"] == "ok" and row.get("plan"):
                nplan += 1
                coh += (row["plan"]["n_relations_verified"] > 0
                        and not row["plan"]["coref_stranded"])
            tin += (row.get("api") or {}).get("in_tokens") or 0
            tout += (row.get("api") or {}).get("out_tokens") or 0


            bar.set_postfix(err=errs, coh=f"{100 * coh / max(nplan, 1):.0f}%",
                            usd=f"{tin / 1e6 * usd_in + tout / 1e6 * usd_out:.2f}",
                            refresh=False)
        bar.close()

    if fatal:
        print(f"\n❌ aborted after {done} page(s): {fatal}\n\n"
              f"   This is a configuration failure, not a page failure — nothing was retried "
              f"per page.\n"
              f"   Bedrock reads the standard AWS credential chain. Either export a profile\n"
              f"   (AWS_PROFILE=... with bedrock:InvokeModel in {args.region}),\n"
              f"   or use --provider anthropic with ANTHROPIC_API_KEY.\n"
              f"   Rows already written are resumable: re-run the same command and it picks up.",
              file=sys.stderr)
        return 4

    print(f"\nwrote {done} rows to {shard.relative_to(out)}")
    emit(out, args.shard)
    return report(out, args.shard)


if __name__ == "__main__":
    sys.exit(main())
