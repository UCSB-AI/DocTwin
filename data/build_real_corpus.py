#!/usr/bin/env python3
"""Build the unified corpus of real pages from the six source datasets.

Rasterises every page, assigns a `doctwin_id`, and writes `base.jsonl` plus `images/`.

    python3 data/build_real_corpus.py --data-root data --out doctwin_data/real --dpi 300
    python3 data/build_real_corpus.py --data-root data --out doctwin_data/train_v1 --split train
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

META_VERSION = "real-v1"
BUILDER = "build_real_corpus.py/1.0"


CORPUS_ORDER = ["docile", "sroie", "wildreceipt", "cord", "ghega", "xfund"]


LICENSE = {
    "docile": {"url": "https://docile.rossum.ai/"},
    "sroie": {"url": "https://rrc.cvc.uab.es/?ch=13"},
    "wildreceipt": {"url": "https://download.openmmlab.com/mmocr/data/wildreceipt.tar"},
    "cord": {"url": "https://github.com/clovaai/cord"},
    "ghega": {"url": "https://github.com/machinelearning-uniud/ghega-dataset"},
    "xfund": {"url": "https://github.com/doc-analysis/XFUND"},
}


PII = {
    "docile": {"expected": True, "kind": "public_record"},
    "sroie": {"expected": True, "kind": "commercial_receipt"},
    "wildreceipt": {"expected": True, "kind": "commercial_receipt"},
    "cord": {"expected": True, "kind": "commercial_receipt"},
    "ghega": {"expected": True, "kind": "patent_public_record"},
    "xfund": {"expected": True, "kind": "filled_form"},
}


LANGUAGE_ASSUMED = {
    "docile": ["en"],
    "sroie": ["en", "ms"],
    "wildreceipt": ["en"],
    "cord": ["id"],
}


GHEGA_LANG_HINT = {
    "espacenet-ch": None, "espacenet-de": "de", "espacenet-en": "en",
    "espacenet-fr": "fr", "espacenet-nv": None, "slovenia": "sl",
    "spagna": "es", "usa-1980": "en", "wipo-de": "de", "wipo-en": "en",
}

THUMB = 256
PHASH_SIZE = 16


def sha256_file(path: Path, _cache={}, _lock=threading.Lock()) -> str:
    key = str(path)
    with _lock:
        hit = _cache.get(key)
    if hit:
        return hit
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    val = h.hexdigest()
    with _lock:
        _cache[key] = val
    return val


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def tool_version(cmd: list[str]) -> str | None:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
        return ((out.stdout or "") + (out.stderr or "")).strip().splitlines()[0]
    except Exception:
        return None


class Item:
    """One page of one source corpus, fully identified before anything is rendered."""

    __slots__ = ("source_id", "group_id", "dataset", "split", "doc_id", "page_idx",
                 "n_pages", "media_kind", "media_path", "page_1based", "native",
                 "warnings", "language", "doctwin_id")

    def __init__(self, source_id, group_id, dataset, split, doc_id, page_idx, n_pages,
                 media_kind, media_path, page_1based=None, native=None, warnings=None,
                 language=None):
        self.source_id = source_id
        self.group_id = group_id
        self.dataset = dataset
        self.split = split
        self.doc_id = doc_id
        self.page_idx = page_idx
        self.n_pages = n_pages
        self.media_kind = media_kind
        self.media_path = media_path
        self.page_1based = page_1based
        self.native = native or {}
        self.warnings = warnings or []
        self.language = language
        self.doctwin_id = None


def _lang(dataset, codes=None, source=None):
    if codes is not None:
        return {"codes": codes, "source": source, "confidence": None}
    if dataset in LANGUAGE_ASSUMED:
        return {"codes": LANGUAGE_ASSUMED[dataset], "source": "corpus_assumed",
                "confidence": None}
    return {"codes": None, "source": None, "confidence": None}


def enum_docile(root: Path) -> list[Item]:
    base = root / "docile"
    doc_ids = sorted(json.loads((base / "test.json").read_text()))
    items = []
    for doc_id in doc_ids:
        ann_path = base / "annotations" / f"{doc_id}.json"
        pdf_path = base / "pdfs" / f"{doc_id}.pdf"
        warn = []
        n_pages, sizes = 1, None
        if ann_path.exists():
            meta = json.loads(ann_path.read_text()).get("metadata", {})
            n_pages = int(meta.get("page_count", 1))
            sizes = meta.get("page_sizes_at_200dpi")
        else:
            warn.append("annotation_file_missing")
        if not pdf_path.exists():
            warn.append("source_media_missing")
        ocr_path = base / "ocr" / f"{doc_id}.json"
        for p in range(n_pages):
            items.append(Item(
                source_id=f"docile_{doc_id}_p{p:02d}",
                group_id=f"docile_{doc_id}",
                dataset="docile", split="test", doc_id=doc_id,
                page_idx=p, n_pages=n_pages,
                media_kind="pdf", media_path=pdf_path, page_1based=p + 1,
                native={
                    "annotation_path": str(ann_path) if ann_path.exists() else None,
                    "bundled_ocr_path": str(ocr_path) if ocr_path.exists() else None,
                    "page_size_at_200dpi": (sizes[p] if sizes and p < len(sizes) else None),

                    "field_labels_present": False,
                },
                warnings=list(warn), language=_lang("docile"),
            ))
    return items


def enum_sroie(root: Path) -> list[Item]:
    base = root / "SROIE2019" / "test"
    items = []
    for img in sorted((base / "img").glob("*.jpg")):
        stem = img.stem
        box = base / "box" / f"{stem}.txt"
        ent = base / "entities" / f"{stem}.txt"
        warn = []
        if not box.exists():
            warn.append("native_boxes_missing")
        if not ent.exists():
            warn.append("native_entities_missing")
        items.append(Item(
            source_id=f"sroie_test_{stem}",
            group_id=f"sroie_test_{stem}",
            dataset="sroie", split="test", doc_id=stem,
            page_idx=0, n_pages=1,
            media_kind="image", media_path=img,
            native={
                "box_path": str(box) if box.exists() else None,
                "entities_path": str(ent) if ent.exists() else None,

                "entities_have_geometry": False,
            },
            warnings=warn, language=_lang("sroie"),
        ))
    return items


def enum_wildreceipt(root: Path) -> list[Item]:
    base = root / "wildreceipt"
    items = []
    with open(base / "test.txt") as fh:
        rows = [(n, json.loads(line)) for n, line in enumerate(fh) if line.strip()]
    for line_no, row in rows:
        rel = row["file_name"]
        stem = rel.rsplit("/", 1)[-1].rsplit(".", 1)[0]
        img = base / rel
        warn = [] if img.exists() else ["source_media_missing"]
        items.append(Item(
            source_id=f"wildreceipt_test_{stem}",
            group_id=f"wildreceipt_test_{stem}",
            dataset="wildreceipt", split="test", doc_id=stem,
            page_idx=0, n_pages=1,
            media_kind="image", media_path=img,
            native={
                "annotation_file": str(base / "test.txt"),
                "annotation_line_no": line_no,
                "file_name": rel,
                "declared_w": row.get("width"), "declared_h": row.get("height"),
                "n_annotations": len(row.get("annotations") or []),


                "text_space_stripped": True,
            },
            warnings=warn, language=_lang("wildreceipt"),
        ))
    items.sort(key=lambda i: i.source_id)
    return items


_CORD_LOCK = threading.Lock()
_CORD_TABLE = {}


def _cord_table(path: Path):

    with _CORD_LOCK:
        key = str(path)
        if key not in _CORD_TABLE:
            import pyarrow.parquet as pq
            _CORD_TABLE[key] = pq.read_table(key)
        return _CORD_TABLE[key]


def enum_cord(root: Path) -> list[Item]:
    import pyarrow.parquet as pq
    path = root / "cord-v2"
    pf = pq.ParquetFile(str(path))
    n_rows = pf.metadata.num_rows
    gt = pq.read_table(str(path), columns=["ground_truth"])["ground_truth"].to_pylist()
    file_sha = sha256_file(path)
    items = []
    for i in range(n_rows):
        split, warn = None, []
        try:
            split = (json.loads(gt[i]).get("meta") or {}).get("split")
        except Exception:
            warn.append("native_annotation_unparsed")
        if split != "test":
            warn.append(f"unexpected_source_split:{split}")
        items.append(Item(
            source_id=f"cord_test_{i:04d}",
            group_id=f"cord_test_{i:04d}",
            dataset="cord", split="test", doc_id=f"{i:04d}",
            page_idx=0, n_pages=1,
            media_kind="parquet_bytes", media_path=path, page_1based=None,
            native={
                "parquet_path": str(path), "parquet_sha256": file_sha, "row_idx": i,


                "row_index_is_only_key": True,
                "native_split": split,

                "has_is_key_flag": True,
            },
            warnings=warn, language=_lang("cord"),
        ))
    return items


def enum_ghega(root: Path) -> list[Item]:
    base = root / "ghega-dataset"
    items = []


    for png in sorted(base.glob("*/*/*.in.000.png")):
        collection = png.parent.name
        group = png.parent.parent.name
        stem = png.name[: -len(".in.000.png")]
        blocks = png.parent / f"{stem}.blocks.csv"
        gtruth = png.parent / f"{stem}.groundtruth.csv"
        warn = []
        if not gtruth.exists():
            warn.append("native_groundtruth_missing")
        if blocks.exists() and blocks.stat().st_size == 0:
            warn.append("native_blocks_empty")
        items.append(Item(
            source_id=f"ghega_{group}_{collection}_{stem}",
            group_id=f"ghega_{group}_{collection}_{stem}",
            dataset="ghega", split="test", doc_id=stem,
            page_idx=0, n_pages=1,
            media_kind="image", media_path=png,
            native={
                "group": group, "collection": collection,
                "blocks_path": str(blocks) if blocks.exists() else None,
                "groundtruth_path": str(gtruth) if gtruth.exists() else None,
                "out_variant_path": str(png.parent / f"{stem}.out.000.png"),


                "coord_unit": "inch", "dpi_assumed": 300,

                "label_vocabulary": group,
                "language_hint": GHEGA_LANG_HINT.get(collection, "en" if group == "datasheets" else None),

                "upstream_split": None,
            },
            warnings=warn, language=_lang("ghega"),
        ))
    return items


def enum_xfund(root: Path) -> list[Item]:
    base = root / "xfund"
    items = []
    for js in sorted(base.glob("*.val.json")):
        blob = json.loads(js.read_text())
        lang = blob.get("lang") or js.name.split(".")[0]
        for di, doc in enumerate(blob.get("documents") or []):
            fname = (doc.get("img") or {}).get("fname")
            img = base / "images" / fname if fname else None
            stem = Path(fname).stem if fname else f"{lang}_val_{di}"
            warn = []
            if img is None or not img.exists():
                warn.append("source_media_missing")
            ents = doc.get("document") or []
            items.append(Item(
                source_id=f"xfund_{stem}",
                group_id=f"xfund_{stem}",
                dataset="xfund",


                split="test", doc_id=stem,
                page_idx=0, n_pages=1,
                media_kind="image", media_path=img,
                native={
                    "json_path": str(js), "doc_index": di,
                    "upstream_split": "val",
                    "id": doc.get("id"), "uid": doc.get("uid"),
                    "declared_w": (doc.get("img") or {}).get("width"),
                    "declared_h": (doc.get("img") or {}).get("height"),
                    "n_entities": len(ents),


                    "has_linking": True, "box_granularity": "entity",
                    "lang": lang,


                    "textract_supported": lang not in ("ja", "zh"),
                },
                warnings=warn,
                language=_lang("xfund", [lang], "corpus_declared"),
            ))
    items.sort(key=lambda i: i.source_id)
    return items


def enum_docile_train(root: Path) -> list[Item]:
    base = root / "docile"
    items = []
    for up in ("train", "val"):
        idx = base / f"{up}.json"
        if not idx.is_file():
            sys.exit(f"no {idx} — download DocILE annotated-trainval (`bash trainset.sh acquire`)")
        for doc_id in sorted(json.loads(idx.read_text())):
            ann_path = base / "annotations" / f"{doc_id}.json"
            pdf_path = base / "pdfs" / f"{doc_id}.pdf"
            warn, meta = [], {}
            if ann_path.exists():
                meta = json.loads(ann_path.read_text()).get("metadata", {})
            else:
                warn.append("annotation_file_missing")
            if not pdf_path.exists():
                warn.append("source_media_missing")
            n_pages = int(meta.get("page_count", 1))
            sizes = meta.get("page_sizes_at_200dpi")
            ocr_path = base / "ocr" / f"{doc_id}.json"
            for p in range(n_pages):
                items.append(Item(
                    source_id=f"docile_{doc_id}_p{p:02d}",
                    group_id=f"docile_{doc_id}",
                    dataset="docile", split=up, doc_id=doc_id,
                    page_idx=p, n_pages=n_pages,
                    media_kind="pdf", media_path=pdf_path, page_1based=p + 1,
                    native={
                        "annotation_path": str(ann_path) if ann_path.exists() else None,
                        "bundled_ocr_path": str(ocr_path) if ocr_path.exists() else None,
                        "page_size_at_200dpi": (sizes[p] if sizes and p < len(sizes) else None),

                        "field_labels_present": True,


                        "cluster_id": meta.get("cluster_id"),
                        "document_type": meta.get("document_type"),
                    },
                    warnings=list(warn), language=_lang("docile"),
                ))
    return items


def enum_wildreceipt_train(root: Path) -> list[Item]:
    base = root / "wildreceipt"
    items = []
    with open(base / "train.txt") as fh:
        rows = [(n, json.loads(line)) for n, line in enumerate(fh) if line.strip()]
    for line_no, row in rows:
        rel = row["file_name"]
        stem = rel.rsplit("/", 1)[-1].rsplit(".", 1)[0]
        img = base / rel
        items.append(Item(
            source_id=f"wildreceipt_train_{stem}",
            group_id=f"wildreceipt_train_{stem}",
            dataset="wildreceipt", split="train", doc_id=stem,
            page_idx=0, n_pages=1,
            media_kind="image", media_path=img,
            native={
                "annotation_file": str(base / "train.txt"),
                "annotation_line_no": line_no,
                "file_name": rel,
                "declared_w": row.get("width"), "declared_h": row.get("height"),
                "n_annotations": len(row.get("annotations") or []),
                "text_space_stripped": True,
            },
            warnings=[] if img.exists() else ["source_media_missing"],
            language=_lang("wildreceipt"),
        ))
    items.sort(key=lambda i: i.source_id)
    return items


def enum_cord_train(root: Path) -> list[Item]:
    """HF naver-clova-ix/cord-v2 Parquet shards under data/cord-v2-trainval/ (train + validation)."""
    import pyarrow.parquet as pq
    base = root / "cord-v2-trainval"
    files = sorted(base.glob("**/train-*.parquet")) + sorted(base.glob("**/validation-*.parquet"))
    if not files:
        sys.exit(f"no train-*/validation-*.parquet under {base} — `bash trainset.sh acquire` fetches them")
    items = []
    for path in files:
        up = "train" if path.name.startswith("train-") else "dev"
        gt = pq.read_table(str(path), columns=["ground_truth"])["ground_truth"].to_pylist()
        file_sha = sha256_file(path)
        for i, g in enumerate(gt):
            warn, native_split = [], None
            try:
                native_split = (json.loads(g).get("meta") or {}).get("split")
            except Exception:
                warn.append("native_annotation_unparsed")
            if native_split not in (None, up, "validation"):
                warn.append(f"unexpected_source_split:{native_split}")
            key = f"{up}_{path.stem.split('-')[1]}_{i:04d}"
            items.append(Item(
                source_id=f"cord_{key}", group_id=f"cord_{key}",
                dataset="cord", split=up, doc_id=key,
                page_idx=0, n_pages=1,
                media_kind="parquet_bytes", media_path=path, page_1based=None,
                native={"parquet_path": str(path), "parquet_sha256": file_sha, "row_idx": i,
                        "row_index_is_only_key": True, "native_split": native_split,
                        "has_is_key_flag": True},
                warnings=warn, language=_lang("cord"),
            ))
    return items


def enum_xfund_train(root: Path) -> list[Item]:
    base = root / "xfund"
    items = []
    files = sorted(base.glob("*.train.json"))
    if not files:
        sys.exit(f"no *.train.json under {base} — `bash trainset.sh acquire` fetches them")
    for js in files:
        blob = json.loads(js.read_text())
        lang = blob.get("lang") or js.name.split(".")[0]
        for di, doc in enumerate(blob.get("documents") or []):
            fname = (doc.get("img") or {}).get("fname")
            img = base / "images" / fname if fname else None
            stem = Path(fname).stem if fname else f"{lang}_train_{di}"
            items.append(Item(
                source_id=f"xfund_{stem}", group_id=f"xfund_{stem}",
                dataset="xfund", split="train", doc_id=stem,
                page_idx=0, n_pages=1,
                media_kind="image", media_path=img,
                native={
                    "json_path": str(js), "doc_index": di, "upstream_split": "train",
                    "id": doc.get("id"), "uid": doc.get("uid"),
                    "declared_w": (doc.get("img") or {}).get("width"),
                    "declared_h": (doc.get("img") or {}).get("height"),
                    "n_entities": len(doc.get("document") or []),
                    "has_linking": True, "box_granularity": "entity", "lang": lang,
                    "textract_supported": lang not in ("ja", "zh"),
                },
                warnings=[] if img is not None and img.exists() else ["source_media_missing"],
                language=_lang("xfund", [lang], "corpus_declared"),
            ))
    items.sort(key=lambda i: i.source_id)
    return items


TRAIN_ENUMERATORS = {
    "docile": enum_docile_train, "wildreceipt": enum_wildreceipt_train,
    "cord": enum_cord_train, "xfund": enum_xfund_train,
}


ENUMERATORS = {
    "docile": enum_docile, "sroie": enum_sroie, "wildreceipt": enum_wildreceipt,
    "cord": enum_cord, "ghega": enum_ghega, "xfund": enum_xfund,
}


def load_ledger(path: Path) -> tuple[dict[str, str], int]:
    """Return {source_id: doctwin_id} and the highest ordinal already handed out."""
    mapping, high = {}, 0
    if not path.exists():
        return mapping, high
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            mapping[row["source_id"]] = row["doctwin_id"]
            high = max(high, int(row["doctwin_id"].split("_")[-1]))
    return mapping, high


def append_ledger(path: Path, rows: list[dict]) -> None:
    new = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["doctwin_id", "source_dataset",
                                           "source_split", "source_id"])
        if new:
            w.writeheader()
        w.writerows(rows)


class RenderInterrupted(RuntimeError):
    """The renderer was killed by a signal — a fact about the run, not about the document."""


def _pdf_page_to_png(pdf: Path, page_1based: int, dpi: int, dest: Path) -> None:
    """One page, one PNG. -singlefile makes the output name exact instead of zero-padded."""
    prefix = dest.with_suffix("")
    cmd = ["pdftoppm", "-png", "-r", str(dpi), "-f", str(page_1based),
           "-l", str(page_1based), "-singlefile", str(pdf), str(prefix)]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if res.returncode < 0:
        raise RenderInterrupted(f"pdftoppm killed by signal {-res.returncode}")
    if res.returncode != 0 or not dest.exists():
        raise RuntimeError(f"pdftoppm rc={res.returncode}: {(res.stderr or '').strip()[:300]}")


def _open_normalised(fh_or_path):
    """Open a raster, apply EXIF orientation, and return (image, exif_orientation, mode_in)."""
    from PIL import Image, ImageOps
    im = Image.open(fh_or_path)
    im.load()
    mode_in = im.mode
    orient = None
    try:
        exif = im.getexif()
        orient = exif.get(274) if exif else None
    except Exception:
        orient = None
    fixed = ImageOps.exif_transpose(im)
    return fixed, orient, mode_in


def _raster_stats(im):
    import numpy as np
    import imagehash
    grey = im.convert("L")
    thumb = grey.resize((THUMB, THUMB))
    arr = np.asarray(thumb, dtype="float32")
    ph = imagehash.phash(grey, hash_size=PHASH_SIZE)
    return {"mean": round(float(arr.mean()), 4), "std": round(float(arr.std()), 4),
            "thumb": THUMB}, str(ph)


def process(item: Item, out: Path, dpi: int, tools: dict, overwrite: bool) -> dict:
    from PIL import Image

    img_rel = f"images/{item.doctwin_id}.png"
    dest = out / img_rel
    warnings = list(item.warnings)
    rec = {
        "meta_version": META_VERSION,
        "doctwin_id": item.doctwin_id,
        "source_id": item.source_id,
        "group_id": item.group_id,
        "source_dataset": item.dataset,
        "source_split": item.split,
        "source_doc_id": item.doc_id,
        "page_idx": item.page_idx,
        "n_pages": item.n_pages,
        "image": None,
        "source_media": None,
        "render": None,
        "phash": None,
        "gray": None,
        "language": item.language,
        "native": dict(item.native, corpus=item.dataset),
        "license": {"name": None, "url": LICENSE[item.dataset]["url"],
                    "redistributable": None, "tier": None,
                    "note": "see the corpus's own terms"},
        "pii": dict(PII[item.dataset], audited=False),
        "status": "ok",
        "warnings": warnings,
    }

    src = item.media_path
    if src is None or not Path(src).exists():
        rec["status"] = "error"
        if "source_media_missing" not in warnings:
            warnings.append("source_media_missing")
        return rec

    src = Path(src)
    rec["source_media"] = {
        "kind": item.media_kind,
        "path": str(src),
        "page_1based": item.page_1based,
        "format": src.suffix.lower().lstrip(".") or "parquet",
        "bytes": src.stat().st_size,
        "sha256": sha256_file(src) if item.media_kind != "parquet_bytes"
                  else item.native.get("parquet_sha256"),
    }

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".tmp-{item.doctwin_id}.png")
    tmp_render = dest.with_name(f".render-{item.doctwin_id}.png")

    try:
        if item.media_kind == "pdf":
            _pdf_page_to_png(src, item.page_1based, dpi, tmp_render)
            im, orient, mode_in = _open_normalised(tmp_render)
            method, render_dpi = "pdftoppm", dpi
            tool = tools.get("pdftoppm")
            resampled = False
        else:
            if item.media_kind == "parquet_bytes":
                tbl = _cord_table(src)
                blob = tbl["image"][item.native["row_idx"]].as_py()["bytes"]
                rec["native"]["image_bytes_sha256"] = sha256_bytes(blob)
                im, orient, mode_in = _open_normalised(io.BytesIO(blob))
                method, tool = "decode_parquet_bytes", tools.get("pillow")
            else:
                im, orient, mode_in = _open_normalised(src)
                method, tool = "transcode", tools.get("pillow")

            render_dpi = None
            resampled = False

        if im.mode != "RGB":
            im = im.convert("RGB")
        im.save(tmp, format="PNG", optimize=False)

        gray, phash_hex = _raster_stats(im)
        w, h = im.size
        os.replace(tmp, dest)

        rec["image"] = {
            "path": img_rel, "w": w, "h": h, "min_side": min(w, h), "mode": "RGB",
            "bytes": dest.stat().st_size, "sha256": sha256_file(dest),
        }
        rec["render"] = {
            "method": method, "dpi": render_dpi, "tool": tool,
            "mode_original": mode_in,
            "exif_orientation": orient,
            "exif_applied": bool(orient) and orient != 1,
            "resampled": resampled,
        }
        rec["phash"] = {"hex": phash_hex, "size": PHASH_SIZE, "dpi": render_dpi}
        rec["gray"] = gray

        dw = item.native.get("declared_w")
        dh = item.native.get("declared_h")
        if dw and dh and (int(dw), int(dh)) != (w, h):
            warnings.append(f"declared_size_mismatch:{dw}x{dh}")
        if gray["std"] == 0.0:
            warnings.append("blank_page")

    except RenderInterrupted as exc:
        rec["status"] = "error"
        warnings.append("render_interrupted")
        rec["native"]["error"] = str(exc)[:500]
    except Exception as exc:
        rec["status"] = "error"
        warnings.append(f"render_failed:{type(exc).__name__}")
        rec["native"]["error"] = str(exc)[:500]
    finally:
        for scratch in (tmp, tmp_render):
            if scratch.exists():
                try:
                    scratch.unlink()
                except OSError:
                    pass

    return rec


def read_shard(path: Path) -> dict[str, dict]:
    done = {}
    if path.exists():
        with open(path) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                done[r["source_id"]] = r
    return done


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default="data", help="directory holding the six corpora")
    ap.add_argument("--out", default="doctwin_data/real", help="output root")
    ap.add_argument("--split", default="test", choices=("test", "train"),
                    help="`train` ingests the upstream train/val halves (DocILE, CORD, XFUND, "
                         "WildReceipt) into a separate tree, e.g. --out doctwin_data/train_v1, with "
                         "`tr_` ids. Default `test` is the frozen test corpus")
    ap.add_argument("--dpi", type=int, default=300, help="PDF render DPI (DocILE only)")
    ap.add_argument("--corpora", default=",".join(CORPUS_ORDER),
                    help="comma-separated subset, in any order (processing order is fixed)")
    ap.add_argument("--limit-per-corpus", type=int, default=None)
    ap.add_argument("--workers", type=int, default=8,
                    help="raster threads; ids are assigned before rendering so this is safe")
    ap.add_argument("--overwrite", action="store_true",
                    help="re-render every page, including ones that already have an image")
    ap.add_argument("--retry-errors", action="store_true",
                    help="re-attempt only the pages whose last record was status=error; "
                         "leaves successful pages untouched. This is what you want after an "
                         "interrupted run — --overwrite would redo all 2,850")
    ap.add_argument("--dry-run", action="store_true",
                    help="enumerate and assign ids, write nothing")
    args = ap.parse_args()

    root = Path(args.data_root)
    out = Path(args.out)
    enumerators = TRAIN_ENUMERATORS if args.split == "train" else ENUMERATORS
    id_prefix = "tr" if args.split == "train" else "dt"
    if args.split == "train" and out.resolve() == Path("doctwin_data/real").resolve():
        print("--split train must not write into the test tree; use --out doctwin_data/train_v1",
              file=sys.stderr)
        return 2
    asked = {s.strip() for s in args.corpora.split(",")}
    if args.split == "train":
        skipped = sorted(asked - set(TRAIN_ENUMERATORS))
        if skipped:
            print(f"--split train: skipping {', '.join(skipped)} (no train split used: SROIE "
                  f"is test-only, Ghega has none)")
    want = [c for c in CORPUS_ORDER if c in asked and c in enumerators]
    if not want:
        print("no known corpora selected", file=sys.stderr)
        return 2

    tools = {
        "pdftoppm": tool_version(["pdftoppm", "-v"]),
        "pillow": None,
    }
    try:
        import PIL
        tools["pillow"] = f"Pillow {PIL.__version__}"
    except ImportError:
        print("Pillow is required", file=sys.stderr)
        return 2
    if "docile" in want and not tools["pdftoppm"]:
        print("pdftoppm not found on PATH; required for DocILE", file=sys.stderr)
        return 2

    t_start = time.time()
    ledger_path = out / "ids.csv"
    ledger, high = load_ledger(ledger_path)
    print(f"ledger: {len(ledger)} existing ids, high water mark {high}")

    summary = {}
    for corpus in want:
        t0 = time.time()
        print(f"\n=== {corpus} ===", flush=True)
        items = enumerators[corpus](root)
        if args.limit_per_corpus:
            items = items[: args.limit_per_corpus]
        print(f"enumerated {len(items)} pages")


        fresh = []
        for it in items:
            if it.source_id in ledger:
                it.doctwin_id = ledger[it.source_id]
            else:
                high += 1
                it.doctwin_id = f"{id_prefix}_{high:06d}"
                ledger[it.source_id] = it.doctwin_id
                fresh.append({"doctwin_id": it.doctwin_id, "source_dataset": it.dataset,
                              "source_split": it.split, "source_id": it.source_id})
        if args.dry_run:
            span = (f"{items[0].doctwin_id} … {items[-1].doctwin_id}" if items else "none")
            print(f"dry-run: would assign {len(fresh)} new ids ({span})")
            summary[corpus] = {"enumerated": len(items), "new_ids": len(fresh)}
            continue
        if fresh:
            append_ledger(ledger_path, fresh)
            print(f"assigned {len(fresh)} new ids")

        shard = out / "base" / f"{corpus}.jsonl"
        shard.parent.mkdir(parents=True, exist_ok=True)
        done = read_shard(shard)
        todo = []
        for it in items:
            prev = done.get(it.source_id)
            if prev and not args.overwrite:
                img_ok = prev.get("image") and (out / prev["image"]["path"]).exists()
                if img_ok:
                    continue


                if prev.get("status") == "error" and not args.retry_errors:
                    continue
            todo.append(it)
        print(f"{len(items) - len(todo)} already done, {len(todo)} to process")

        lock = threading.Lock()
        counts = {"ok": 0, "error": 0}
        with open(shard, "a") as fh:
            def run(it):
                rec = process(it, out, args.dpi, tools, args.overwrite)
                with lock:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    counts[rec["status"]] += 1
                    n = counts["ok"] + counts["error"]
                    if n % 100 == 0 or n == len(todo):
                        print(f"  {n}/{len(todo)}  ok={counts['ok']} err={counts['error']}",
                              flush=True)
                return rec

            if args.workers > 1:
                with ThreadPoolExecutor(max_workers=args.workers) as pool:
                    list(pool.map(run, todo))
            else:
                for it in todo:
                    run(it)

        final = read_shard(shard)
        summary[corpus] = {
            "enumerated": len(items),
            "records": len(final),
            "ok": sum(1 for r in final.values() if r["status"] == "ok"),
            "error": sum(1 for r in final.values() if r["status"] == "error"),
            "warned": sum(1 for r in final.values() if r["warnings"]),
            "seconds": round(time.time() - t0, 1),
        }
        print(f"{corpus}: {summary[corpus]}")

    if args.dry_run:
        print("\ndry run, nothing written")
        print(json.dumps(summary, indent=2))
        return 0


    all_recs = []
    warn_tally: dict[str, int] = {}
    for corpus in CORPUS_ORDER:
        shard = out / "base" / f"{corpus}.jsonl"
        if not shard.exists():
            continue
        for r in read_shard(shard).values():
            all_recs.append(r)
            for w in r["warnings"]:
                key = w.split(":")[0]
                warn_tally[key] = warn_tally.get(key, 0) + 1
    all_recs.sort(key=lambda r: r["doctwin_id"])
    base_path = out / "base.jsonl"
    tmp = base_path.with_suffix(".jsonl.tmp")
    with open(tmp, "w") as fh:
        for r in all_recs:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, base_path)

    manifest = {
        "meta_version": META_VERSION,
        "builder": BUILDER,
        "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "data_root": str(root.resolve()),
        "out": str(out.resolve()),
        "render_dpi": args.dpi,
        "phash": {"size": PHASH_SIZE, "hamming_threshold": 10},
        "tools": tools,
        "python": sys.version.split()[0],
        "corpora_processed": want,
        "corpus_order": CORPUS_ORDER,
        "per_corpus": summary,
        "totals": {
            "records": len(all_recs),
            "ok": sum(1 for r in all_recs if r["status"] == "ok"),
            "error": sum(1 for r in all_recs if r["status"] == "error"),
            "images_bytes": sum((r["image"] or {}).get("bytes", 0) for r in all_recs),
        },
        "warning_tally": warn_tally,
        "wall_seconds": round(time.time() - t_start, 1),
    }
    (out / "build_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    print("\n=== done ===")
    print(json.dumps(manifest["totals"], indent=2))
    print("warnings:", json.dumps(warn_tally, indent=2) if warn_tally else "none")
    print(f"base metadata -> {base_path}")
    print(f"images        -> {out / 'images'}")
    print(f"id ledger     -> {ledger_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
