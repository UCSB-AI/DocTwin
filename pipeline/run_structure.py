#!/usr/bin/env python3
"""Stage 2: turn OCR lines into editable fields (key, value, value type, geometry),
plus the page language and document type. One model call per page.

    python3 pipeline/run_structure.py --per-corpus 6 --dry-run      # show the prompt
    python3 pipeline/run_structure.py --yes --workers 8
    python3 pipeline/run_structure.py --provider local --base-url http://localhost:8011/v1 \
        --model Qwen/Qwen3-VL-8B-Instruct --yes                      # open model via vLLM
    python3 pipeline/run_structure.py --report
"""


from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import gzip
import hashlib
import json
import os
import re
import sys
import threading
import time
import unicodedata
from pathlib import Path

from tqdm import tqdm


USD_IN, USD_OUT = 15.0, 75.0

STAGE = "structure"
STAGE_VERSION = "run_structure.py/1.0"


VALUE_TYPES = ["text", "name", "date", "time", "amount", "number",
               "id_code", "address", "phone", "narrative"]

MAX_LINES = 400
MAX_OUT_TOKENS = 4096


IMAGE_LONG_SIDE = {"off": None, "1024": 1024, "1568": 1568}


SYSTEM = """You read OCR output from a scanned business document and return its structure as JSON.

You are given the document's text as numbered lines, in reading order. Lines may contain OCR
errors, and a single line often holds several logical items (a label and its value, or several
table cells). Work only from what is present; never invent a value that is not in the text.

Return ONE JSON object, no prose, no markdown fence, with exactly these keys:

{
  "doc_type": "<one lowercase slug: invoice | receipt | purchase_order | datasheet | patent |
                form | letter | statement | report | certificate | other>",
  "doc_description": "<one sentence, under 30 words: what this document is, who issued it,
                       what it is for. This is used to find similar documents, so name the
                       industry and the document's purpose.>",
  "language": ["<ISO 639-1 code of the dominant language>", "<any secondary code>"],
  "fields": [
    {
      "key": "<snake_case canonical field name, e.g. total_amount, invoice_date, vendor_name>",
      "key_text": "<the label as printed, or null if the value has no printed label>",
      "value_text": "<the value EXACTLY as it appears in the OCR text, character for
                      character, including any OCR errors. Do not normalize, reformat,
                      correct, or translate it.>",
      "value_line": <the integer id of the line the value appears on>,
      "value_type": "<one of: text name date time amount number id_code address phone narrative>",
      "forgery_relevance": "<high | medium | low>"
    }
  ],
  "coref_groups": [[<field index>, <field index>, ...]]
}

Rules:
- `value_text` must be copyable from the line you cite. If a value spans two lines, emit two
  fields and put them in the same coref group. If you cannot cite it verbatim, omit the field.
- If a page image is provided, use it to understand LAYOUT — which column a number sits in,
  which label a value belongs to, what is a table cell versus a heading. The image is how you
  decide what a value MEANS. But `value_text` is always copied from the OCR line, character for
  character, even where the OCR disagrees with the image. Never correct the OCR from the image:
  the OCR string is what will be matched against the page, and a corrected string cannot be.
- Extract every value that carries meaning: parties, dates, identifiers, money, quantities,
  addresses, line items. Skip pure boilerplate, page furniture, and column headers with no value.
- `forgery_relevance` is high if changing this value would change what the document proves
  (an amount, a date, a party, an identifier) — the fields a fraudster would target.
- `coref_groups` lists indices into `fields` whose values are the same real-world quantity
  appearing more than once. Omit the key entirely if there are none.
- `language` is the language of the document's own text, not of these instructions."""


def build_user_prompt(lines: list[dict], joiner: str) -> tuple[str, bool]:
    """Numbered lines, one per row. Returns (prompt, truncated)."""
    truncated = len(lines) > MAX_LINES
    shown = lines[:MAX_LINES]
    body = "\n".join(f"{i}\t{ln['text']}" for i, ln in enumerate(shown) if ln["text"].strip())
    note = ("\n\n[document truncated: showing the first "
            f"{MAX_LINES} of {len(lines)} lines]" if truncated else "")
    return f"<document_ocr>\n{body}{note}\n</document_ocr>", truncated


def load_image_b64(path: Path, long_side: int) -> tuple[str, list[int]]:
    """Downscale to `long_side` and return (base64 PNG, [w, h])."""
    import base64
    import io

    from PIL import Image

    with Image.open(path) as im:
        im = im.convert("RGB")
        w, h = im.size
        if max(w, h) > long_side:
            s = long_side / max(w, h)
            im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="PNG", optimize=True)
        return base64.b64encode(buf.getvalue()).decode(), list(im.size)


WS = re.compile(r"\s+")


def norm(s: str) -> str:
    """Fold whitespace and unicode width so an echo can match the OCR it came from."""
    return WS.sub(" ", unicodedata.normalize("NFKC", s)).strip()


def resolve_span(value: str, line: dict, words: list[dict],
                 joiner: str) -> tuple[list[float] | None, list[int], str]:
    """Find the OCR word run inside `line` whose text is `value`."""
    want = norm(value)
    if not want:
        return None, [], "empty"
    idxs = line.get("word_idx") or []
    if not idxs:
        return None, [], "no_words_on_line"
    toks = [norm(words[i]["text"]) for i in idxs]


    for a in range(len(toks)):
        acc = []
        for b in range(a, len(toks)):
            acc.append(toks[b])
            joined = joiner.join(acc)
            if joined == want:
                return union_xyxy(words, idxs[a:b + 1]), idxs[a:b + 1], "exact"
            if len(joined) > len(want) + 8:
                break


    spans, pos = [], 0
    flat = joiner.join(toks)
    for t in toks:
        spans.append((pos, pos + len(t)))
        pos += len(t) + len(joiner)
    at = flat.find(want)
    if at >= 0:
        end = at + len(want)
        hit = [idxs[k] for k, (s, e) in enumerate(spans) if e > at and s < end]
        if hit:
            return union_xyxy(words, hit), hit, "substring"


    if want and (want in flat or flat in want) and abs(len(want) - len(flat)) <= 4:
        return union_xyxy(words, idxs), list(idxs), "whole_line"
    return None, [], "no_match"


def union_xyxy(words: list[dict], idxs: list[int]) -> list[float]:
    b = [words[i]["xyxy_norm"] for i in idxs]
    return [round(min(x[0] for x in b), 6), round(min(x[1] for x in b), 6),
            round(max(x[2] for x in b), 6), round(max(x[3] for x in b), 6)]


RANGES = [("latin", 0x0041, 0x024F), ("greek", 0x0370, 0x03FF), ("cyrillic", 0x0400, 0x04FF),
          ("hebrew", 0x0590, 0x05FF), ("arabic", 0x0600, 0x06FF),
          ("devanagari", 0x0900, 0x097F), ("thai", 0x0E00, 0x0E7F),
          ("hangul", 0xAC00, 0xD7AF), ("kana", 0x3040, 0x30FF),
          ("han", 0x4E00, 0x9FFF), ("han", 0x3400, 0x4DBF)]


def scripts_of(text: str) -> dict[str, float]:
    counts: collections.Counter = collections.Counter()
    for ch in text:
        cp = ord(ch)
        if ch.isspace() or unicodedata.category(ch).startswith(("P", "N", "S", "Z")):
            continue
        for name, lo, hi in RANGES:
            if lo <= cp <= hi:
                counts[name] += 1
                break
    tot = sum(counts.values())
    if not tot:
        return {}
    return {k: round(v / tot, 4) for k, v in counts.most_common()}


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


def is_transient(exc: Exception) -> bool:
    blob = f"{type(exc).__name__}: {exc}"
    return any(k in blob for k in TRANSIENT)


class Model:
    """Bedrock `invoke_model` by default; the Anthropic API only if asked for."""

    def __init__(self, provider: str, model: str, region: str,
                 temperature: float | None, max_tokens: int, base_url: str | None = None):
        self.provider, self.region = provider, region
        self.temperature, self.max_tokens = temperature, max_tokens
        self.model = PRESETS.get(model, model) if provider == "bedrock" else model
        if provider == "local":

            try:
                import openai
            except ImportError:
                sys.exit("pip install openai (the client for the local vLLM server)")
            self.client = openai.OpenAI(base_url=base_url, api_key="local", max_retries=0,
                                        timeout=600)
            self.version = f"openai-compatible {base_url}"
        elif provider == "bedrock":
            import boto3
            from botocore.config import Config


            cfg = Config(region_name=region, retries={"max_attempts": 0},
                         read_timeout=180, connect_timeout=10)
            self.client = boto3.client("bedrock-runtime", config=cfg)
            self.version = f"bedrock {region}"
        else:
            try:
                import anthropic
            except ImportError:
                sys.exit("pip install anthropic, or drop --provider anthropic to use Bedrock")
            if not os.environ.get("ANTHROPIC_API_KEY"):
                sys.exit("ANTHROPIC_API_KEY is not set. Bedrock is the default provider and "
                         "uses the standard AWS credential chain — just omit --provider.")
            self.client = anthropic.Anthropic()
            self.version = f"anthropic-sdk {anthropic.__version__}"

    def __call__(self, system: str, content: list[dict]) -> tuple[str, dict]:
        """`content` is a Messages-API content-block list — image block first, then text."""
        if self.provider == "local":
            parts = []
            for b in content:
                if b["type"] == "image":
                    s = b["source"]
                    parts.append({"type": "image_url", "image_url": {
                        "url": f"data:{s['media_type']};base64,{s['data']}"}})
                else:
                    parts.append({"type": "text", "text": b["text"]})
            kw = {} if self.temperature is None else {"temperature": self.temperature}
            r = self.client.chat.completions.create(
                model=self.model, max_tokens=self.max_tokens,
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content": parts}],


                response_format={"type": "json_object"},
                extra_body={"chat_template_kwargs": {"enable_thinking": False}}, **kw)
            c = r.choices[0]
            text = re.sub(r"(?s)<think>.*?</think>", "", c.message.content or "")
            meta = {"in": r.usage.prompt_tokens if r.usage else None,
                    "out": r.usage.completion_tokens if r.usage else None,
                    "stop_reason": "max_tokens" if c.finish_reason == "length" else c.finish_reason}
        elif self.provider == "anthropic":
            kw = {} if self.temperature is None else {"temperature": self.temperature}
            r = self.client.messages.create(
                model=self.model, max_tokens=self.max_tokens, system=system,
                messages=[{"role": "user", "content": content}], **kw)
            text = "".join(b.text for b in r.content if b.type == "text")
            meta = {"in": r.usage.input_tokens, "out": r.usage.output_tokens,
                    "stop_reason": r.stop_reason}
        else:
            body = {"anthropic_version": "bedrock-2023-05-31",
                    "max_tokens": self.max_tokens, "system": system,
                    "messages": [{"role": "user", "content": content}]}
            if self.temperature is not None:
                body["temperature"] = self.temperature
            r = self.client.invoke_model(modelId=self.model, body=json.dumps(body))
            p = json.loads(r["body"].read())
            u = p.get("usage") or {}
            text = "".join(b.get("text", "") for b in p.get("content", []))
            meta = {"in": u.get("input_tokens"), "out": u.get("output_tokens"),
                    "stop_reason": p.get("stop_reason")}

        if not text.strip():
            raise RuntimeError(
                f"EmptyContentError: stop_reason={meta['stop_reason']!r}, usage={meta} — no "
                f"text returned. Reasoning models spend max_tokens on hidden reasoning: raise "
                f"--max-tokens above {self.max_tokens}.")
        return text, meta

    @staticmethod
    def list_models(region: str) -> int:
        import boto3
        c = boto3.client("bedrock", region_name=region)
        print(f"# Anthropic foundation models in {region}:")
        for m in c.list_foundation_models(byProvider="anthropic")["modelSummaries"]:
            print(f"  {m['modelId']}")
        try:
            print("\n# Inference profiles (anthropic) — these are what invoke_model wants:")
            for p in c.list_inference_profiles(maxResults=1000)["inferenceProfileSummaries"]:
                pid = p.get("inferenceProfileId", "")
                if "anthropic" in pid.lower() or "claude" in pid.lower():
                    print(f"  {pid}")
        except Exception as e:
            print(f"  (could not list inference profiles: {e})")
        return 0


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


def read_gz(p: Path) -> dict:
    with gzip.open(p, "rt") as fh:
        return json.load(fh)


def write_gz(p: Path, obj) -> str:
    """Gzipped JSON, written atomically. Returns the sha256 of the *uncompressed* bytes, matching stage 3's convention so the two sidecar shas are comparable."""
    raw = json.dumps(obj, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".tmp-{os.getpid()}-{p.name}")
    with gzip.open(tmp, "wb", compresslevel=6) as fh:
        fh.write(raw)
    os.replace(tmp, p)
    return hashlib.sha256(raw).hexdigest()


def canonical_sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def process(rec: dict, ocr_row: dict, ctx: dict) -> dict:
    did = rec["doctwin_id"]
    row = {"doctwin_id": did, "source_dataset": rec["source_dataset"],
           "status": "ok", "warnings": [], "_prov": ctx["prov"](ocr_row)}

    side = read_gz(ctx["out"] / ocr_row["ocr"]["path"])
    words, lines = side["words"], side["lines"]


    joiner = "" if ocr_row["ocr"].get("token_unit") == "glyph" else " "

    if not lines:
        row["status"] = "skipped"
        row["warnings"].append("no_lines")
        return row

    user, truncated = build_user_prompt(lines, joiner)
    if truncated:
        row["warnings"].append("truncated_input")

    text = " ".join(ln["text"] for ln in lines)
    row["script_mix"] = scripts_of(text)


    blocks: list[dict] = []
    img_px = None
    long_side = ctx["image_long_side"]
    if long_side:
        src = ctx["out"] / "images" / Path(rec["image"]["path"]).name
        if src.is_file():
            b64, img_px = load_image_b64(src, long_side)
            blocks.append({"type": "image",
                           "source": {"type": "base64", "media_type": "image/png",
                                      "data": b64}})
        else:
            row["warnings"].append("image_missing")


    obj, usage, nudge, delay = None, {}, "", 2.0
    for attempt in range(6):
        try:
            raw, usage = ctx["model"](
                SYSTEM, blocks + [{"type": "text", "text": user + nudge}])
            obj = parse_json(raw)
            break
        except Exception as exc:
            if attempt == 5:
                row["status"] = "error"
                row["error"] = f"{type(exc).__name__}: {exc}"[:300]
                return row
            if is_transient(exc):
                row["warnings"].append("transient_retry")
                time.sleep(delay)
                delay = min(delay * 2, 30)
            else:
                row["warnings"].append(f"parse_retry:{type(exc).__name__}")
                nudge = ("\n\nYour previous reply was not a single parseable JSON object. "
                         "Reply with the JSON object only — no prose, no markdown fence, no "
                         "commentary. Emit fewer fields if needed to finish it.")
                time.sleep(1)
    if usage.get("stop_reason") == "max_tokens":


        row["warnings"].append("output_truncated")


    fields, how, remap = [], collections.Counter(), {}
    for src_i, f in enumerate(obj.get("fields") or []):
        try:
            li = int(f["value_line"])
        except (KeyError, TypeError, ValueError):
            how["bad_line_ref"] += 1
            continue
        if not 0 <= li < len(lines):
            how["line_out_of_range"] += 1
            continue
        remap[src_i] = len(fields)
        bbox, widx, rule = resolve_span(str(f.get("value_text", "")), lines[li], words, joiner)
        how[rule] += 1
        vt = f.get("value_type")
        entry = {
            "key": str(f.get("key") or "")[:64],
            "key_text": f.get("key_text"),
            "value_text": f.get("value_text"),
            "value_type": vt if vt in VALUE_TYPES else "text",
            "forgery_relevance": f.get("forgery_relevance")
                                 if f.get("forgery_relevance") in ("high", "medium", "low")
                                 else "low",
            "line": li,
            "word_idx": widx,
            "xyxy_norm": bbox,
            "grounded": bbox is not None,
            "grounding": rule,
        }
        if bbox:


            hs = [words[i]["h_norm"] for i in widx]
            entry["h_px"] = round(sum(hs) / len(hs) * side["raster_px"][1], 2)
            entry["conf_min"] = min((words[i]["conf"] for i in widx
                                     if words[i]["conf"] is not None), default=None)
        fields.append(entry)

    langs = [str(x) for x in (obj.get("language") or []) if x][:3]
    doc = {
        "type": str(obj.get("doc_type") or "other")[:40],
        "description": str(obj.get("doc_description") or "")[:300],
        "language": langs,
        "language_primary": langs[0] if langs else None,
        "script_mix": row.pop("script_mix"),
    }


    dom = next(iter(doc["script_mix"]), None)
    if dom in ("han", "kana", "hangul") and doc["language_primary"] in (
            "en", "de", "fr", "it", "es", "pt", "nl", "id", "ms"):
        row["warnings"].append(f"language_script_mismatch:{doc['language_primary']}/{dom}")


    coref = []
    for g in obj.get("coref_groups") or []:
        if not isinstance(g, list):
            continue
        m = [remap[i] for i in g
             if isinstance(i, int) and i in remap and fields[remap[i]]["grounded"]]
        if len(m) > 1:
            coref.append(sorted(set(m)))

    grounded = [f for f in fields if f["grounded"]]
    high = [f for f in grounded if f["forgery_relevance"] == "high"]
    if not grounded:
        row["warnings"].append("no_grounded_fields")

    rel = f"enrich/{STAGE}/kv/{did}.json.gz"
    sha = write_gz(ctx["out"] / rel, {
        "doctwin_id": did,
        "space": "normalized_visual",
        "bbox_format": "xyxy_norm",
        "raster_px": side["raster_px"],
        "ocr_sha256": ocr_row["ocr"]["sha256"],
        "doc": doc,
        "fields": fields,
        "coref_groups": coref,
    })
    row["structure"] = {
        "path": rel, "sha256": sha,
        "doc_type": doc["type"], "language_primary": doc["language_primary"],
        "n_fields": len(fields), "n_grounded": len(grounded), "n_high": len(high),
        "n_coref": len(coref), "grounding": dict(how),
        "n_lines_seen": min(len(lines), MAX_LINES),
    }
    row["api"] = {"model": ctx["model"].model, "in_tokens": usage.get("in"),
                  "out_tokens": usage.get("out"), "stop_reason": usage.get("stop_reason"),
                  "image_px": img_px}
    return row


def report(out: Path) -> int:
    rows = {r["doctwin_id"]: r for r in read_jsonl(out / f"enrich/{STAGE}/shard-00.jsonl")}
    rows = list(rows.values())
    if not rows:
        print("no rows yet")
        return 0
    ok = [r for r in rows if r["status"] == "ok"]
    print(f"{len(rows)} rows, {len(ok)} ok, "
          f"{sum(1 for r in rows if r['status'] == 'error')} error, "
          f"{sum(1 for r in rows if r['status'] == 'skipped')} skipped\n")


    print(f"{'corpus':12s} {'pages':>6s} {'fields/pg':>9s} {'grounded%':>9s} "
          f"{'high/pg':>8s} {'exact%':>7s} {'0-field':>7s}")
    for c in sorted({r["source_dataset"] for r in ok}):
        sub = [r for r in ok if r["source_dataset"] == c]
        nf = sum(r["structure"]["n_fields"] for r in sub)
        ng = sum(r["structure"]["n_grounded"] for r in sub)
        nh = sum(r["structure"]["n_high"] for r in sub)
        ex = sum(r["structure"]["grounding"].get("exact", 0) for r in sub)
        zero = sum(1 for r in sub if r["structure"]["n_grounded"] == 0)
        print(f"{c:12s} {len(sub):6d} {nf / len(sub):9.1f} "
              f"{100 * ng / max(nf, 1):8.1f}% {nh / len(sub):8.1f} "
              f"{100 * ex / max(nf, 1):6.1f}% {zero:7d}")

    print("\ngrounding rules fired:", dict(sum(
        (collections.Counter(r["structure"]["grounding"]) for r in ok),
        collections.Counter())))
    print("\ndoc_type x corpus (top 8 types):")
    tt = collections.Counter(r["structure"]["doc_type"] for r in ok)
    for t, n in tt.most_common(8):
        by = collections.Counter(r["source_dataset"] for r in ok
                                 if r["structure"]["doc_type"] == t)
        print(f"  {t:16s} {n:5d}  {dict(by)}")
    print("\nlanguage x corpus:")
    for c in sorted({r["source_dataset"] for r in ok}):
        by = collections.Counter(r["structure"]["language_primary"]
                                 for r in ok if r["source_dataset"] == c)
        print(f"  {c:12s} {dict(by.most_common(8))}")

    warn = collections.Counter(w.split(":")[0] for r in rows for w in r.get("warnings", []))
    if warn:
        print("\nwarnings:", dict(warn))
    tin = sum((r.get("api") or {}).get("in_tokens") or 0 for r in ok)
    tout = sum((r.get("api") or {}).get("out_tokens") or 0 for r in ok)
    print(f"\ntokens: {tin:,} in / {tout:,} out")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="doctwin_data/real")
    ap.add_argument("--provider", choices=["bedrock", "anthropic", "local"], default="bedrock",
                    help="bedrock uses the standard AWS credential chain (env, ~/.aws, "
                         "instance role) — the same one stage 3 used for Textract. `local`: an "
                         "open-weight model behind an OpenAI-compatible server (--base-url)")
    ap.add_argument("--base-url", default="http://localhost:8000/v1",
                    help="--provider local: the vLLM server's /v1 endpoint")
    ap.add_argument("--model", default="claude-opus-5",
                    help=f"preset short name ({', '.join(PRESETS)}) or a full inference-profile "
                         f"id. Ids drift; --list-models re-checks them")
    ap.add_argument("--region", default=os.environ.get("AWS_REGION", "us-west-2"),
                    help="bedrock region; defaults to $AWS_REGION then us-west-2")
    ap.add_argument("--max-tokens", type=int, default=8000,
                    help="output budget. Opus 5 and Fable 5 spend it on hidden reasoning "
                         "before emitting anything, so a budget sized for the JSON alone "
                         "returns stop_reason=max_tokens and no text")
    ap.add_argument("--temperature", type=float, default=None,
                    help="only sent if given — Opus 4.8 and the reasoning models reject it. "
                         "Reproducibility comes from the pinned prompt + model + OCR sha")
    ap.add_argument("--list-models", action="store_true",
                    help="print the Anthropic model ids and inference profiles in --region")
    ap.add_argument("--image", choices=list(IMAGE_LONG_SIDE), default="1024",
                    help="page image long side, px, sent with the OCR. `off` is text-only, "
                         "which cannot resolve table columns; 1024 costs ~1,050 tokens/page")
    ap.add_argument("--corpora", help="comma-separated source_dataset filter")
    ap.add_argument("--ids", help="comma-separated doctwin_ids, or @file")
    ap.add_argument("--per-corpus", type=int, help="N strided pages from each corpus")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=8,
                    help="parallel Bedrock requests. The ceiling is the account's TPM/RPM quota, "
                         "not the CPU: if the bar's rate stops improving while transient_retry "
                         "warnings climb, raising this makes the run slower")
    ap.add_argument("--redo", action="store_true", help="re-call pages that have a row (re-pays)")
    ap.add_argument("--retry-errors", action="store_true")
    ap.add_argument("--dry-run", action="store_true",
                    help="select pages, print one full prompt and the token estimate, call nothing")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--yes", action="store_true",
                    help="required for more than 100 pages")
    args = ap.parse_args()

    out = Path(args.out)
    global USD_IN, USD_OUT
    if args.provider == "local":
        USD_IN = USD_OUT = 0.0
    if args.list_models:
        return Model.list_models(args.region)
    if args.report:
        return report(out)

    base = {r["doctwin_id"]: r for r in read_jsonl(out / "base.jsonl")}
    ocr = {}
    for r in read_jsonl(out / "enrich/textract/shard-00.jsonl"):
        ocr[r["doctwin_id"]] = r
    recs = [base[d] for d in sorted(base)
            if d in ocr and ocr[d]["status"] == "ok" and ocr[d]["ocr"]["n_words"] > 0]
    print(f"{len(base)} pages in base, {len(recs)} with usable OCR")

    if args.corpora:
        want = {s.strip() for s in args.corpora.split(",")}
        recs = [r for r in recs if r["source_dataset"] in want]
    if args.ids:
        spec = args.ids
        if spec.startswith("@"):
            spec = Path(spec[1:]).read_text()
        want = {s.strip() for s in spec.replace("\n", ",").split(",") if s.strip()}
        recs = [r for r in recs if r["doctwin_id"] in want]
    if args.per_corpus:
        by: dict[str, list] = collections.defaultdict(list)
        for r in recs:
            by[r["source_dataset"]].append(r)
        picked = []
        for c in sorted(by):
            g = by[c]
            step = max(1, len(g) // args.per_corpus)
            picked += g[::step][: args.per_corpus]
        recs = sorted(picked, key=lambda r: r["doctwin_id"])
        print(f"--per-corpus {args.per_corpus}: {len(recs)} pages")
    if args.limit:
        recs = recs[: args.limit]

    long_side = IMAGE_LONG_SIDE[args.image]
    params = {"system_sha": canonical_sha(SYSTEM),
              "model": PRESETS.get(args.model, args.model),
              "provider": args.provider, "temperature": args.temperature,
              "max_lines": MAX_LINES, "value_types": VALUE_TYPES,
              "image_long_side": long_side}
    params_sha = canonical_sha(params)

    def prov(ocr_row: dict) -> dict:


        img_sha = (base[ocr_row["doctwin_id"]].get("image") or {}).get("sha256", "") \
            if long_side else ""
        fp = hashlib.sha256("|".join([STAGE, STAGE_VERSION, params_sha,
                                      ocr_row["ocr"]["sha256"], img_sha]).encode()).hexdigest()
        return {"stage": STAGE, "stage_version": STAGE_VERSION, "params_sha256": params_sha,
                "ocr_sha256": ocr_row["ocr"]["sha256"],
                "image_sha256": img_sha or None, "fingerprint": fp}

    shard = out / f"enrich/{STAGE}/shard-00.jsonl"
    prior = {r["doctwin_id"]: r for r in read_jsonl(shard)}
    todo = []
    for r in recs:
        p = prior.get(r["doctwin_id"])
        if p and not args.redo:
            fresh = (p.get("_prov") or {}).get("fingerprint") == prov(ocr[r["doctwin_id"]])["fingerprint"]
            if fresh and (p["status"] == "ok" or not args.retry_errors):
                continue
        todo.append(r)

    est_txt = sum(ocr[r["doctwin_id"]]["ocr"]["n_words"] * 2 + 900 for r in todo)

    est_img = len(todo) * round(long_side * long_side * 0.75 / 750) if long_side else 0
    est_out = len(todo) * 400
    print(f"{len(recs) - len(todo)} already current, {len(todo)} to call "
          f"(≈{est_txt:,} text + ≈{est_img:,} image input tokens, ≈{est_out:,} output "
          f"≈ ${(est_txt + est_img) / 1e6 * USD_IN + est_out / 1e6 * USD_OUT:.2f} at Opus rates)")
    if long_side:
        print(f"--image {args.image}: page images downscaled to {long_side}px long side")


    missing = [r["doctwin_id"] for r in todo
               if not (out / ocr[r["doctwin_id"]]["ocr"]["path"]).is_file()]
    if missing:
        print(f"\n{len(missing)} of {len(todo)} pages have no OCR sidecar on this machine "
              f"(e.g. {ocr[missing[0]]['ocr']['path']}).\n"
              f"enrich/textract/words/ has to be present — this stage indexes into it by "
              f"word position, so it cannot work from the shard summary alone.",
              file=sys.stderr)
        if len(missing) == len(todo):
            return 4
        print(f"continuing with the {len(todo) - len(missing)} that are present",
              file=sys.stderr)
        gone = set(missing)
        todo = [r for r in todo if r["doctwin_id"] not in gone]

    if long_side:
        no_png = [r["doctwin_id"] for r in todo
                  if not (out / "images" / Path((r.get("image") or {}).get("path", "x")).name
                          ).is_file()]
        if no_png:
            print(f"\n{len(no_png)} of {len(todo)} pages have no PNG on this machine. They "
                  f"would silently fall back to text-only, which cannot resolve table "
                  f"columns — so the run would be a mix of two conditions. Sync "
                  f"images/, or pass --image off to make text-only the deliberate choice.",
                  file=sys.stderr)
            if not args.yes:
                return 5

    if args.dry_run:
        if todo:
            d = todo[0]["doctwin_id"]
            side = read_gz(out / ocr[d]["ocr"]["path"])
            joiner = "" if ocr[d]["ocr"].get("token_unit") == "glyph" else " "
            u, _ = build_user_prompt(side["lines"], joiner)
            print(f"\n--- prompt for {d} ({todo[0]['source_dataset']}) ---\n{u[:2500]}")
        print("\ndry run, nothing called")
        return 0
    if not todo:
        return 0
    if len(todo) > 100 and not args.yes:
        print(f"\nRefusing to send {len(todo)} pages without --yes. These pages are "
              f"licence-restricted and PII-unaudited (`pii.audited: false`); sending their "
              f"full text to a third-party API is a data-transfer decision, not a build "
              f"step. Run --per-corpus 6 first.", file=sys.stderr)
        return 3

    ctx = {"out": out, "prov": prov, "image_long_side": long_side,
           "model": Model(args.provider, args.model, args.region,
                          args.temperature, args.max_tokens, args.base_url)}
    print(f"{args.provider}: {ctx['model'].model}"
          + (f" in {args.region}" if args.provider == "bedrock" else "")
          + (f" at {args.base_url}" if args.provider == "local" else ""))
    lock = threading.Lock()
    shard.parent.mkdir(parents=True, exist_ok=True)
    done = errs = tin = tout = 0
    with shard.open("a") as fh, cf.ThreadPoolExecutor(args.workers) as pool:
        futs = {pool.submit(process, r, ocr[r["doctwin_id"]], ctx): r for r in todo}


        bar = tqdm(cf.as_completed(futs), total=len(futs), unit="pg",
                   desc=f"{args.image if long_side else 'text'}/{args.model}",
                   smoothing=0.05, dynamic_ncols=True)
        for fut in bar:
            r = futs[fut]
            try:
                row = fut.result()
            except Exception as exc:
                row = {"doctwin_id": r["doctwin_id"],
                       "source_dataset": r["source_dataset"], "status": "error",
                       "error": f"{type(exc).__name__}: {exc}"[:300], "warnings": []}
            with lock:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()
            done += 1
            errs += row["status"] == "error"
            tin += (row.get("api") or {}).get("in_tokens") or 0
            tout += (row.get("api") or {}).get("out_tokens") or 0


            bar.set_postfix(err=errs, ktok=f"{(tin + tout) // 1000}k",
                            usd=f"{tin / 1e6 * USD_IN + tout / 1e6 * USD_OUT:.2f}",
                            refresh=False)
        bar.close()

    print(f"\nwrote {done} rows to {shard.relative_to(out)}")
    return report(out)


if __name__ == "__main__":
    sys.exit(main())
