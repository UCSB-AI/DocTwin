#!/usr/bin/env python3
"""Stage 1: OCR every page (word and line geometry).

`--engine textract` calls Amazon Textract `DetectDocumentText` (used for the test set);
`--engine tesseract` runs locally (used for the training set). XFUND's Chinese and Japanese
pages use the corpus's own boxes. Writes `enrich/textract/shard-NN.jsonl`.

    python3 pipeline/run_textract.py --out doctwin_data/real --pilot --dry-run
    python3 pipeline/run_textract.py --out doctwin_data/real --yes
    python3 pipeline/run_textract.py --out doctwin_data/train_v1 --engine tesseract --yes
    python3 pipeline/run_textract.py --out doctwin_data/real --report
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import math
import os
import statistics
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

STAGE = "textract"
STAGE_VERSION = "run_textract.py/1.0"


MAX_API_BYTES = 9_500_000
TEXT_HEAD_CHARS = 400


USD_PER_1K_PAGES = 1.50

RETRYABLE = ("ThrottlingException", "ProvisionedThroughputExceededException",
             "InternalServerError", "ServiceUnavailable", "RequestTimeout")
MAX_RETRIES = 6
BACKOFF_BASE = 0.8


PILOT_PLAN = {
    "docile": {"key": lambda r: "cont" if r["page_idx"] else "first",
               "quota": {"first": 8, "cont": 4}},
    "sroie": {"key": lambda r: "all", "quota": {"all": 6}},
    "wildreceipt": {"key": lambda r: "all", "quota": {"all": 8}},
    "cord": {"key": lambda r: "all", "quota": {"all": 5}},


    "ghega": {"key": lambda r: f"{(r['native'] or {}).get('group')}:"
                               f"{(r['native'] or {}).get('language_hint')}",
              "quota": "2_each"},

    "xfund": {"key": lambda r: (r["native"] or {}).get("lang") or "?",
              "quota": "2_each"},
}


PILOT_ALWAYS = ["dt_001306", "dt_002254"]


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def canonical_sha(obj) -> str:
    return sha256_bytes(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode())


def read_jsonl(path: Path):
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue
    return


def write_gz_json(path: Path, obj) -> tuple[int, str]:
    """Write gzipped JSON atomically. Returns (bytes, sha256) of the *uncompressed* JSON."""
    raw = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".tmp-{os.getpid()}-{path.name}")
    with gzip.open(tmp, "wb", compresslevel=6) as fh:
        fh.write(raw)
    os.replace(tmp, path)
    return len(raw), sha256_bytes(raw)


def pctl(vals: list[float], q: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    i = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return s[i]


def stride(seq: list, k: int) -> list:
    """k evenly spaced elements, deterministic and order-preserving."""
    if k <= 0 or not seq:
        return []
    if k >= len(seq):
        return list(seq)
    step = len(seq) / k
    return [seq[min(len(seq) - 1, int(i * step))] for i in range(k)]


def canon_poly(points: list[tuple[float, float]]) -> list[list[float]]:
    """Reorder a quad to start at the top-left vertex and run clockwise."""
    pts = [(float(x), float(y)) for x, y in points]
    if len(pts) != 4:

        xs = [p[0] for p in pts] or [0.0]
        ys = [p[1] for p in pts] or [0.0]
        x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
        pts = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    cx = sum(p[0] for p in pts) / 4.0
    cy = sum(p[1] for p in pts) / 4.0
    pts.sort(key=lambda p: math.atan2(p[1] - cy, p[0] - cx))
    start = min(range(4), key=lambda i: pts[i][0] + pts[i][1])
    pts = pts[start:] + pts[:start]
    return [[round(x, 6), round(y, 6)] for x, y in pts]


def poly_xyxy(poly: list[list[float]]) -> list[float]:
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    return [round(min(xs), 6), round(min(ys), 6), round(max(xs), 6), round(max(ys), 6)]


def poly_height_norm(poly: list[list[float]]) -> float:
    """Mean of the two vertical edges — the glyph height, not the bounding-box height."""
    (x0, y0), (x1, y1), (x2, y2), (x3, y3) = poly
    left = math.dist((x0, y0), (x3, y3))
    right = math.dist((x1, y1), (x2, y2))
    return (left + right) / 2.0


_LOCAL = threading.local()


def client(region: str):
    """One boto3 client per thread. Clients are thread-safe to *use* but not to build."""
    c = getattr(_LOCAL, "textract", None)
    if c is None:
        import boto3
        from botocore.config import Config
        cfg = Config(retries={"max_attempts": 3, "mode": "adaptive"},
                     connect_timeout=10, read_timeout=90)
        c = boto3.client("textract", region_name=region, config=cfg)
        _LOCAL.textract = c
    return c


def api_bytes(img_path: Path) -> tuple[bytes, dict]:
    """Page bytes for the API, downscaled only if the 10 MB sync cap demands it."""
    raw = img_path.read_bytes()
    info = {"submitted_bytes": len(raw), "downscaled": False, "scale": 1.0}
    if len(raw) <= MAX_API_BYTES:
        return raw, info
    from PIL import Image
    im = Image.open(io.BytesIO(raw))
    im.load()
    scale = math.sqrt(MAX_API_BYTES / len(raw)) * 0.95
    for _ in range(4):
        w = max(1, int(im.width * scale))
        h = max(1, int(im.height * scale))
        buf = io.BytesIO()
        im.resize((w, h), Image.LANCZOS).save(buf, format="PNG", optimize=True)
        if buf.tell() <= MAX_API_BYTES:
            info.update(downscaled=True, scale=round(scale, 4),
                        submitted_bytes=buf.tell(), submitted_wh=[w, h])
            return buf.getvalue(), info
        scale *= 0.8
    raise RuntimeError(f"cannot get {img_path.name} under {MAX_API_BYTES} bytes")


def detect(region: str, payload: bytes) -> tuple[dict, int, float]:
    """DetectDocumentText with explicit backoff. Returns (response, retries, latency_ms)."""
    c = client(region)
    t0 = time.time()
    last = None
    for attempt in range(MAX_RETRIES):
        try:
            resp = c.detect_document_text(Document={"Bytes": payload})
            resp.pop("ResponseMetadata", None)
            return resp, attempt, round((time.time() - t0) * 1000, 1)
        except Exception as exc:
            err = getattr(exc, "response", None) or {}
            name = (err.get("Error") or {}).get("Code") or type(exc).__name__
            last = exc
            if name not in RETRYABLE or attempt == MAX_RETRIES - 1:
                raise


            time.sleep(BACKOFF_BASE * (2 ** attempt))
    raise last


def parse_textract(resp: dict) -> dict:
    """Textract blocks -> the canonical word/line sidecar plus its summary."""
    blocks = resp.get("Blocks", [])
    by_id = {b["Id"]: b for b in blocks}

    words, word_index = [], {}
    for b in blocks:
        if b.get("BlockType") != "WORD":
            continue
        poly = _geom_poly(b)
        word_index[b["Id"]] = len(words)
        words.append({
            "text": b.get("Text", ""),
            "conf": round(float(b.get("Confidence", 0.0)) / 100.0, 4),
            "poly": poly,
            "xyxy_norm": poly_xyxy(poly),
            "h_norm": round(poly_height_norm(poly), 6),
            "type": (b.get("TextType") or "PRINTED").lower(),
            "line": None,
        })

    lines = []
    for b in blocks:
        if b.get("BlockType") != "LINE":
            continue
        child = []
        for rel in b.get("Relationships") or []:
            if rel.get("Type") == "CHILD":
                for cid in rel.get("Ids", []):
                    if by_id.get(cid, {}).get("BlockType") == "WORD" and cid in word_index:
                        child.append(word_index[cid])
        li = len(lines)
        for wi in child:
            words[wi]["line"] = li
        poly = _geom_poly(b)
        lines.append({
            "text": b.get("Text", ""),
            "conf": round(float(b.get("Confidence", 0.0)) / 100.0, 4),
            "poly": poly,
            "xyxy_norm": poly_xyxy(poly),
            "h_norm": round(poly_height_norm(poly), 6),
            "word_idx": child,
        })


    head = " ".join(l["text"] for l in lines)[:TEXT_HEAD_CHARS]
    return {"words": words, "lines": lines, "text_head": head,
            "api_pages": sum(1 for b in blocks if b.get("BlockType") == "PAGE")}


def _geom_poly(b: dict) -> list[list[float]]:
    """The block's polygon, falling back to its axis-aligned box if one is missing."""
    poly = (b.get("Geometry") or {}).get("Polygon")
    if poly:
        return canon_poly([(p["X"], p["Y"]) for p in poly])
    bb = (b.get("Geometry") or {}).get("BoundingBox") or {}
    x0 = float(bb.get("Left", 0.0)); y0 = float(bb.get("Top", 0.0))
    x1 = x0 + float(bb.get("Width", 0.0)); y1 = y0 + float(bb.get("Height", 0.0))
    return canon_poly([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])


TESS_LANG = {"en": "eng", "de": "deu", "es": "spa", "fr": "fra", "it": "ita", "pt": "por",
             "ja": "jpn", "zh": "chi_sim", "id": "ind", "sl": "slv"}
_TESS_HAVE = {}


def tess_lang(rec: dict) -> str:
    """Tesseract language for a page: the corpus-declared language when its pack is installed, always with English as a second model (receipts and forms mix the two)."""
    import pytesseract
    if "have" not in _TESS_HAVE:
        _TESS_HAVE["have"] = set(pytesseract.get_languages(config=""))
    have = _TESS_HAVE["have"]
    lang = (rec.get("native") or {}).get("lang")
    if not lang:
        lg = rec.get("language") or {}
        codes = lg.get("codes") if isinstance(lg, dict) else None
        lang = (codes or [None])[0]
    want = [TESS_LANG.get(lang or "en", "eng"), "eng"]
    use = [w for i, w in enumerate(want) if w in have and w not in want[:i]]
    return "+".join(use) or "eng"


def parse_tesseract(img_path: Path, lang: str) -> dict:
    import pytesseract
    from PIL import Image
    im = Image.open(img_path)
    W, H = im.size
    d = pytesseract.image_to_data(im, lang=lang, config="--psm 3",
                                  output_type=pytesseract.Output.DICT)
    words, lines, line_of = [], [], {}
    for i in range(len(d["text"])):
        txt = (d["text"][i] or "").strip()
        conf = float(d["conf"][i])
        if d["level"][i] != 5 or not txt or conf < 0:
            continue
        x, y, w, h = d["left"][i], d["top"][i], d["width"][i], d["height"][i]
        poly = canon_poly([(x / W, y / H), ((x + w) / W, y / H),
                           ((x + w) / W, (y + h) / H), (x / W, (y + h) / H)])
        key = (d["block_num"][i], d["par_num"][i], d["line_num"][i])
        if key not in line_of:
            line_of[key] = len(lines)
            lines.append({"word_idx": [], "_box": [x, y, x + w, y + h], "_conf": []})
        li = line_of[key]
        L = lines[li]
        L["word_idx"].append(len(words))
        L["_box"] = [min(L["_box"][0], x), min(L["_box"][1], y),
                     max(L["_box"][2], x + w), max(L["_box"][3], y + h)]
        L["_conf"].append(conf / 100.0)
        words.append({"text": txt, "conf": round(conf / 100.0, 4), "poly": poly,
                      "xyxy_norm": poly_xyxy(poly), "h_norm": round(poly_height_norm(poly), 6),
                      "type": "printed", "line": li})
    for L in lines:
        x0, y0, x1, y1 = L.pop("_box")
        confs = L.pop("_conf")
        poly = canon_poly([(x0 / W, y0 / H), (x1 / W, y0 / H), (x1 / W, y1 / H), (x0 / W, y1 / H)])
        L.update(text=" ".join(words[i]["text"] for i in L["word_idx"]),
                 conf=round(sum(confs) / len(confs), 4), poly=poly, xyxy_norm=poly_xyxy(poly),
                 h_norm=round(poly_height_norm(poly), 6))
    lines = [{k: L[k] for k in ("text", "conf", "poly", "xyxy_norm", "h_norm", "word_idx")}
             for L in lines]
    head = " ".join(l["text"] for l in lines)[:TEXT_HEAD_CHARS]
    return {"words": words, "lines": lines, "text_head": head, "api_pages": 1}


def parse_bundled_xfund(rec: dict, data_root: Path) -> dict:
    """Geometry for the 100 CJK pages from XFUND's own annotation."""
    nat = rec.get("native") or {}
    js = _resolve(nat.get("json_path"), data_root)
    if js is None:
        raise FileNotFoundError(f"xfund json not found: {nat.get('json_path')}")
    doc = json.loads(js.read_text())["documents"][int(nat["doc_index"])]

    W = float(rec["image"]["w"])
    H = float(rec["image"]["h"])
    dw, dh = nat.get("declared_w"), nat.get("declared_h")
    frame_ok = not (dw and dh) or (int(dw), int(dh)) == (int(W), int(H))

    words, lines, granularity = [], [], "entity"
    for ent in doc.get("document") or []:
        ent_words = ent.get("words") or []
        idxs = []
        if ent_words:
            granularity = "word"
            for w in ent_words:
                bx = w.get("box")
                if not bx or len(bx) != 4:
                    continue
                idxs.append(len(words))
                words.append(_rect_word(w.get("text", ""), bx, W, H))
        elif ent.get("box"):
            idxs.append(len(words))
            words.append(_rect_word(ent.get("text", ""), ent["box"], W, H))
        if ent.get("box"):
            poly = _rect_poly(ent["box"], W, H)
            for i in idxs:
                words[i]["line"] = len(lines)
            lines.append({"text": ent.get("text", ""), "conf": None, "poly": poly,
                          "xyxy_norm": poly_xyxy(poly),
                          "h_norm": round(poly_height_norm(poly), 6),
                          "word_idx": idxs, "label": ent.get("label")})

    head = " ".join(l["text"] for l in lines)[:TEXT_HEAD_CHARS]
    return {"words": words, "lines": lines, "text_head": head, "api_pages": 1,
            "native_granularity": granularity, "frame_ok": frame_ok}


def _rect_poly(box, W, H) -> list[list[float]]:
    x0, y0, x1, y1 = [float(v) for v in box]
    return canon_poly([(x0 / W, y0 / H), (x1 / W, y0 / H),
                       (x1 / W, y1 / H), (x0 / W, y1 / H)])


def _rect_word(text, box, W, H) -> dict:
    poly = _rect_poly(box, W, H)
    return {"text": text, "conf": None, "poly": poly, "xyxy_norm": poly_xyxy(poly),
            "h_norm": round(poly_height_norm(poly), 6), "type": "unknown", "line": None}


def _resolve(p: str | None, data_root: Path) -> Path | None:
    """Paths in base.jsonl were recorded on the build host. Try them, then re-base."""
    if not p:
        return None
    cand = Path(p)
    if cand.exists():
        return cand
    parts = cand.parts
    for i, part in enumerate(parts):
        if part in ("xfund", "docile", "ghega-dataset", "wildreceipt", "SROIE2019"):
            alt = data_root.joinpath(*parts[i:])
            if alt.exists():
                return alt
    return None


def summarise(parsed: dict, rec: dict) -> dict:
    words = parsed["words"]
    confs = [w["conf"] for w in words if w["conf"] is not None]
    hs = [w["h_norm"] for w in words]
    H = float(rec["image"]["h"])
    hp50 = pctl(hs, 0.50)


    tok = pctl([len(w["text"]) for w in words], 0.50)
    return {
        "n_words": len(words),
        "token_unit": None if not words else ("glyph" if tok <= 1 else "word"),
        "median_token_chars": tok,
        "n_lines": len(parsed["lines"]),
        "n_handwriting": sum(1 for w in words if w["type"] == "handwriting"),
        "conf_mean": round(statistics.fmean(confs), 4) if confs else None,
        "conf_p50": round(pctl(confs, 0.50), 4) if confs else None,
        "conf_p05": round(pctl(confs, 0.05), 4) if confs else None,


        "text_h_p50_norm": round(hp50, 6) if hp50 is not None else None,
        "text_h_p50_px": round(hp50 * H, 2) if hp50 is not None else None,
        "text_h_p10_px": round(pctl(hs, 0.10) * H, 2) if hs else None,
        "line_h_p50_px": round(pctl([l["h_norm"] for l in parsed["lines"]], 0.50) * H, 2)
                         if parsed["lines"] else None,
        "text_head": parsed["text_head"],
    }


def prov(tool: str, tool_version: str, params_sha: str, input_sha: str) -> dict:
    fp = sha256_bytes("|".join([STAGE, STAGE_VERSION, tool, tool_version,
                                params_sha, input_sha]).encode())
    return {"stage": STAGE, "stage_version": STAGE_VERSION, "tool": tool,
            "tool_version": tool_version, "params_sha256": params_sha,
            "input_sha256": input_sha, "fingerprint": fp}


def process(rec: dict, ctx: dict) -> dict:
    """One page -> one enrichment row. Never raises; failures are recorded, not dropped."""
    did = rec["doctwin_id"]
    mode = ctx["mode_for"](rec)
    tool, tool_version = ctx["tool_for"](mode)
    row = {
        "doctwin_id": did,
        "source_dataset": rec["source_dataset"],
        "ocr": None,
        "api": None,
        "status": "ok",
        "warnings": [],
        "_prov": prov(tool, tool_version, ctx["params_sha"], rec["image"]["sha256"]),
    }

    try:
        if mode == "bundled_xfund":
            parsed = parse_bundled_xfund(rec, ctx["data_root"])
            source, comparable = "bundled_xfund", False
            api_info = None
            payload_ref = None
            if not parsed.pop("frame_ok", True):
                row["warnings"].append("native_box_frame_mismatch")
            granularity = parsed.pop("native_granularity", "entity")
        elif mode == "tesseract":
            lang = tess_lang(rec)
            parsed = parse_tesseract(ctx["out"] / rec["image"]["path"], lang)
            source, comparable, granularity = "ours:tesseract", True, "word"
            api_info, payload_ref = {"lang": lang}, None
        else:
            img = ctx["out"] / rec["image"]["path"]
            payload, api_info = api_bytes(img)
            resp, retries, ms = detect(ctx["region"], payload)
            parsed = parse_textract(resp)
            blob = json.dumps(resp, ensure_ascii=False, separators=(",", ":")).encode()
            psha = sha256_bytes(blob)
            ppath = ctx["out"] / "payloads" / f"{psha}.json.gz"
            if not ppath.exists():
                write_gz_json(ppath, resp)
            payload_ref = {"path": f"payloads/{psha}.json.gz", "sha256": psha}
            api_info.update(retries=retries, latency_ms=ms,
                            api_version=ctx["api_version"])
            source = "ours:textract-detect"
            comparable = True
            granularity = "word"
            if parsed["api_pages"] > 1:
                row["warnings"].append("multi_page_api_response")

        rel = f"enrich/{STAGE}/words/{did}.json.gz"
        sidecar = {
            "doctwin_id": did,
            "space": "normalized_visual",
            "bbox_format": "poly4_norm+xyxy_norm",
            "raster_px": [rec["image"]["w"], rec["image"]["h"]],
            "source": source,
            "words": parsed["words"],
            "lines": parsed["lines"],
        }
        _, ssha = write_gz_json(ctx["out"] / rel, sidecar)

        row["ocr"] = {
            "source": source,
            "engine": tool,
            "space": "normalized_visual",
            "bbox_format": "poly4_norm+xyxy_norm",
            "box_granularity": granularity,


            "geometry_comparable": comparable,
            "raster_px": [rec["image"]["w"], rec["image"]["h"]],
            "path": rel,
            "sha256": ssha,
            "raw_payload": payload_ref,
            **summarise(parsed, rec),
        }
        row["api"] = api_info
        if row["ocr"]["n_words"] == 0:

            row["warnings"].append("no_words_detected")

    except Exception as exc:
        row["status"] = "error"
        row["warnings"].append(f"ocr_failed:{type(exc).__name__}")
        row["error"] = str(exc)[:500]
    return row


def load_base(out: Path) -> list[dict]:
    path = out / "base.jsonl"
    if not path.exists():


        for alt in (out / "real" / "base.jsonl", out.parent / "base.jsonl"):
            if alt.exists():
                raise SystemExit(f"no base.jsonl at {path}, but there is one at {alt} "
                                 f"— pass --out {alt.parent}")
        raise SystemExit(f"no base.jsonl at {path} — run data/build_real_corpus.py first")
    recs = [r for r in read_jsonl(path)]
    ok = [r for r in recs if r.get("status") == "ok" and r.get("image")]
    print(f"base.jsonl: {len(recs)} records, {len(ok)} with an image")
    return ok


def pick_pilot(recs: list[dict]) -> list[dict]:
    by_id = {r["doctwin_id"]: r for r in recs}
    chosen: dict[str, dict] = {i: by_id[i] for i in PILOT_ALWAYS if i in by_id}
    for corpus, plan in PILOT_PLAN.items():
        pool = defaultdict(list)
        for r in recs:
            if r["source_dataset"] == corpus:
                pool[plan["key"](r)].append(r)
        for k in sorted(pool):
            group = sorted(pool[k], key=lambda r: r["doctwin_id"])
            n = 2 if plan["quota"] == "2_each" else plan["quota"].get(k, 0)
            for r in stride(group, n):
                chosen.setdefault(r["doctwin_id"], r)
    return [chosen[k] for k in sorted(chosen)]


def existing_rows(out: Path) -> dict[str, dict]:
    """All rows from all shards. Later rows win, so a retry supersedes its failure."""
    rows: dict[str, dict] = {}
    d = out / "enrich" / STAGE
    if d.exists():
        for shard in sorted(d.glob("shard-*.jsonl")):
            for r in read_jsonl(shard):
                rows[r["doctwin_id"]] = r
    return rows


def report(out: Path) -> int:
    rows = existing_rows(out)
    if not rows:
        print("nothing to report — no rows under enrich/textract/")
        return 1
    base = {r["doctwin_id"]: r for r in read_jsonl(out / "base.jsonl")}

    def cell(r):
        b = base.get(r["doctwin_id"], {})
        ds = r.get("source_dataset") or b.get("source_dataset") or "?"
        nat = b.get("native") or {}
        if ds == "xfund":
            return f"xfund:{nat.get('lang')}"
        if ds == "ghega":
            return f"ghega:{nat.get('group')}:{nat.get('language_hint')}"
        return ds

    def num(v, w, dec=3):
        return f"{'—':>{w}}" if v is None else f"{v:>{w}.{dec}f}"

    groups = defaultdict(list)
    for r in rows.values():
        groups[cell(r)].append(r)

    print(f"\n{'=' * 108}\n  STAGE 3 — TEXTRACT OCR  ({len(rows)} pages)\n{'=' * 108}")
    print(f"  {'stratum':<26}{'n':>4}{'err':>5}{'0-word':>8}{'tok/pg':>8}{'unit':>7}"
          f"{'conf p50':>10}{'conf p05':>10}{'text_h px':>11}{'hand %':>8}{'cmp':>6}")
    print("  " + "-" * 104)
    for k in sorted(groups):
        rs = groups[k]
        ok = [r for r in rs if r["status"] == "ok" and r.get("ocr")]
        err = len(rs) - len(ok)
        if not ok:
            print(f"  {k:<26}{len(rs):>4}{err:>5}{'—':>8}")
            continue
        nw = [r["ocr"]["n_words"] for r in ok]
        c50 = [r["ocr"]["conf_p50"] for r in ok if r["ocr"]["conf_p50"] is not None]
        c05 = [r["ocr"]["conf_p05"] for r in ok if r["ocr"]["conf_p05"] is not None]
        th = [r["ocr"]["text_h_p50_px"] for r in ok if r["ocr"]["text_h_p50_px"]]
        hand = sum(r["ocr"]["n_handwriting"] for r in ok)
        units = {r["ocr"].get("token_unit") for r in ok} - {None}
        cmp_ = "yes" if all(r["ocr"]["geometry_comparable"] for r in ok) else "NO"
        print(f"  {k:<26}{len(rs):>4}{err:>5}{sum(1 for v in nw if v == 0):>8}"
              f"{statistics.median(nw):>8.0f}"
              f"{('/'.join(sorted(units)) or '—'):>7}"
              f"{num(statistics.median(c50) if c50 else None, 10)}"
              f"{num(statistics.median(c05) if c05 else None, 10)}"
              f"{num(statistics.median(th) if th else None, 11, 1)}"
              f"{(100.0 * hand / max(1, sum(nw))):>8.1f}{cmp_:>6}")
    print("  " + "-" * 104)

    errs = [r for r in rows.values() if r["status"] != "ok"]
    warn = defaultdict(int)
    for r in rows.values():
        for w in r.get("warnings") or []:
            warn[w.split(":")[0]] += 1
    print(f"\n  errors: {len(errs)}")
    for r in errs[:15]:
        print(f"    {r['doctwin_id']}  {r.get('warnings')}  {str(r.get('error'))[:90]}")
    print(f"  warnings: {dict(sorted(warn.items()))}" if warn else "  warnings: none")


    ratios = defaultdict(list)
    for r in rows.values():
        if r["status"] != "ok":
            continue
        nat = (base.get(r["doctwin_id"], {}).get("native") or {})
        native_n = nat.get("n_entities") or nat.get("n_annotations")


        if native_n and r["ocr"].get("token_unit") == "word":
            ratios[r["source_dataset"]].append(r["ocr"]["n_words"] / native_n)
    if ratios:
        print("\n  textract words / native spans (coverage proxy, not CER; word-tokenised "
              "pages only):")
        for k in sorted(ratios):
            print(f"    {k:<22} median {statistics.median(ratios[k]):.2f}  "
                  f"n={len(ratios[k])}")

    hp = [r["ocr"]["text_h_p50_px"] for r in rows.values()
          if r["status"] == "ok" and r["ocr"].get("text_h_p50_px")]
    if hp:
        print("\n  text_h_p50_px distribution over all measured pages:")
        for q in (0.05, 0.25, 0.50, 0.75, 0.95):
            print(f"    p{int(q * 100):<3} {pctl(hp, q):>8.1f}")
        for t in (20, 25, 28, 30):
            print(f"    would pass at {t} px: {sum(1 for v in hp if v >= t)}/{len(hp)}")
    print(f"{'=' * 108}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="doctwin_data/real",
                    help="corpus root — the one holding base.jsonl and images/")
    ap.add_argument("--data-root", default="data",
                    help="source corpora root, needed only by the CJK fallback")
    ap.add_argument("--region", default=os.environ.get("AWS_REGION")
                    or os.environ.get("AWS_DEFAULT_REGION") or "us-east-1")
    ap.add_argument("--corpora", default=None,
                    help="comma-separated subset of source_dataset values")
    ap.add_argument("--ids", default=None, help="comma-separated doctwin_ids, or @file")
    ap.add_argument("--pilot", action="store_true",
                    help="the ~60-page stratified pilot: every corpus, all 7 XFUND "
                         "languages, a Slovenian Ghega slice, and both blank pages")
    ap.add_argument("--per-corpus", type=int, default=None,
                    help="N pages from each source_dataset, evenly spaced across that "
                         "corpus's id range — a smoke test that touches all six")
    ap.add_argument("--limit", type=int, default=None,
                    help="global cap applied last: the first N by doctwin_id, which on the "
                         "unfiltered corpus means N pages of docile and nothing else")
    ap.add_argument("--cjk", choices=["bundled", "textract", "skip"], default="bundled",
                    help="what to do with XFUND's 100 ja/zh pages. bundled = "
                         "written; textract = call the API anyway, which is how you measure "
                         "whether the exception is needed; skip = leave them with no OCR")
    ap.add_argument("--engine", choices=["textract", "tesseract"], default="textract",
                    help="`tesseract`: local, free, no credentials — the training set's OCR. Writes "
                         "the same sidecar format to the same place (enrich/textract/)")
    ap.add_argument("--workers", type=int, default=8,
                    help="concurrent API calls; the default sync quota is ~10 TPS/region")
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--redo", action="store_true",
                    help="re-OCR pages that already have a matching row (re-pays)")
    ap.add_argument("--retry-errors", action="store_true",
                    help="re-attempt only the pages whose last row was status=error")
    ap.add_argument("--dry-run", action="store_true",
                    help="select pages, print the cost estimate, call nothing")
    ap.add_argument("--report", action="store_true", help="summarise existing rows and exit")
    ap.add_argument("--yes", action="store_true",
                    help="required to actually spend money on more than 100 pages")
    args = ap.parse_args()

    out = Path(args.out)
    if args.report:
        return report(out)

    recs = load_base(out)
    if args.pilot:
        recs = pick_pilot(recs)
        print(f"pilot: {len(recs)} pages")
    if args.corpora:
        want = {s.strip() for s in args.corpora.split(",")}
        recs = [r for r in recs if r["source_dataset"] in want]
    if args.ids:
        spec = args.ids
        if spec.startswith("@"):
            spec = Path(spec[1:]).read_text()
        want = {s.strip() for s in spec.replace("\n", ",").split(",") if s.strip()}
        recs = [r for r in recs if r["doctwin_id"] in want]
    recs.sort(key=lambda r: r["doctwin_id"])
    if args.per_corpus:
        by_corpus: dict[str, list] = defaultdict(list)
        for r in recs:
            by_corpus[r["source_dataset"]].append(r)


        recs = sorted((r for c in sorted(by_corpus) for r in stride(by_corpus[c],
                                                                   args.per_corpus)),
                      key=lambda r: r["doctwin_id"])
        print(f"--per-corpus {args.per_corpus}: {len(recs)} pages "
              f"over {len(by_corpus)} corpora")
    if args.num_shards > 1:
        recs = recs[args.shard::args.num_shards]
        print(f"shard {args.shard}/{args.num_shards}: {len(recs)} pages")
    if args.limit:
        recs = recs[: args.limit]


    def mode_for(rec: dict) -> str:
        if rec["source_dataset"] == "xfund" and \
                (rec.get("native") or {}).get("textract_supported") is False:
            return "bundled_xfund" if args.cjk == "bundled" else args.engine
        return args.engine

    if args.cjk == "skip":
        drop = {r["doctwin_id"] for r in recs if r["source_dataset"] == "xfund"
                and (r.get("native") or {}).get("textract_supported") is False}
        if drop:
            recs = [r for r in recs if r["doctwin_id"] not in drop]
            print(f"--cjk skip: leaving {len(drop)} ja/zh pages with no OCR at all "
                  f"(no n_words, so stage 4 cannot gate them and they cannot be split)")


    if args.engine == "tesseract":
        try:
            import pytesseract
            tess_v = str(pytesseract.get_tesseract_version())
        except Exception as exc:
            print(f"--engine tesseract needs pytesseract + the tesseract binary: {exc}", file=sys.stderr)
            return 2
    else:
        tess_v = None
    needs_api = any(mode_for(r) == "textract" for r in recs)
    api_version, botocore_v = "unknown", "unavailable"
    if needs_api and not args.dry_run:
        try:
            import botocore
            botocore_v = botocore.__version__
            api_version = client(args.region).meta.service_model.api_version
        except ImportError:
            print("boto3/botocore are required", file=sys.stderr)
            return 2
        except Exception as exc:
            print(f"cannot build a Textract client for {args.region}: {exc}",
                  file=sys.stderr)
            return 2

    params = {"api": "DetectDocumentText" if args.engine == "textract" else "tesseract:psm3",
              "region": args.region,
              "max_api_bytes": MAX_API_BYTES, "vertex_order": "topleft_clockwise",
              "space": "normalized_visual", "cjk": args.cjk}
    params_sha = canonical_sha(params)

    def tool_for(mode: str) -> tuple[str, str]:
        if mode == "bundled_xfund":
            return "bundled_xfund:words", "xfund-annotation"
        if mode == "tesseract":
            return "tesseract:image_to_data", f"tesseract {tess_v}"
        return ("textract:DetectDocumentText",
                f"textract-{api_version} via botocore {botocore_v}")

    ctx = {"out": out, "region": args.region, "data_root": Path(args.data_root),
           "params_sha": params_sha, "api_version": api_version,
           "mode_for": mode_for, "tool_for": tool_for}


    prior = existing_rows(out)
    todo = []
    for r in recs:
        p = prior.get(r["doctwin_id"])
        if p and not args.redo:
            fp_now = prov(*tool_for(mode_for(r)), params_sha, r["image"]["sha256"])["fingerprint"]
            fresh = (p.get("_prov") or {}).get("fingerprint") == fp_now
            if p["status"] == "ok" and fresh:
                continue
            if p["status"] != "ok" and fresh and not args.retry_errors:
                continue
        todo.append(r)

    billable = sum(1 for r in todo if mode_for(r) == "textract")
    print(f"{len(recs) - len(todo)} already have a current row, {len(todo)} to do "
          f"({billable} billable API calls, ≈ ${billable * USD_PER_1K_PAGES / 1000:.2f})")
    if args.dry_run:
        for r in todo[:10]:
            print(f"  {r['doctwin_id']}  {r['source_dataset']:<12} {mode_for(r)}")
        if len(todo) > 10:
            print(f"  … and {len(todo) - 10} more")
        print("dry run, nothing called")
        return 0
    if not todo:
        return 0
    if billable > 100 and not args.yes:
        print(f"\nRefusing to send {billable} pages to Textract without --yes.\n"
              "These pages are licence-restricted and PII-unaudited (`pii.audited: false` on "
              "all of them):\nsending them to a third-party API is a data-transfer decision, "
              "not a build step. Run --pilot first.", file=sys.stderr)
        return 3

    shard_path = out / "enrich" / STAGE / f"shard-{args.shard:02d}.jsonl"
    shard_path.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    lock = threading.Lock()
    counts = {"ok": 0, "error": 0}
    with open(shard_path, "a") as fh:
        def run(rec):
            row = process(rec, ctx)
            with lock:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()
                counts[row["status"]] += 1
                n = counts["ok"] + counts["error"]
                if n % 25 == 0 or n == len(todo):
                    rate = n / max(1e-9, time.time() - t0)
                    print(f"  {n}/{len(todo)}  ok={counts['ok']} err={counts['error']}  "
                          f"{rate:.1f} pg/s", flush=True)
            return row

        if args.workers > 1:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                list(pool.map(run, todo))
        else:
            for r in todo:
                run(r)

    print(f"\ndone in {time.time() - t0:.1f}s  ok={counts['ok']} error={counts['error']}")
    print(f"rows     -> {shard_path}")
    print(f"sidecars -> {out / 'enrich' / STAGE / 'words'}")
    print(f"payloads -> {out / 'payloads'}")
    print(f"next     -> python3 {sys.argv[0]} --out {out} --report")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
