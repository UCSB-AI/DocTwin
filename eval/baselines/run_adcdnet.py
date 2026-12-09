#!/usr/bin/env python3
"""ADCD-Net (ICCV 2025): DCT, DocRes and an OCR-prototype branch. Localization.

    python3 eval/baselines/run_adcdnet.py --outputs output_core --ids eval/core_entries.txt --gpu 0
"""

from __future__ import annotations

import os
import pickle
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import runner_lib as R

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(it, **kw):
        return it

Image.MAX_IMAGE_PIXELS = None
REPOS = Path(__file__).resolve().parent / "repos"
ADCD_DIR = REPOS / "ADCD-Net"
ADCD_WEIGHTS = ADCD_DIR / "ADCD-Net_exp_data"


QT_TABLE = REPOS / "DocTamper" / "qt_table.pk"
TILE = 512
JPEG_Q = 100
IMAGENET_MEAN = (0.485, 0.455, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def load_model(ckpt: Path, docres: Path, qt_path: Path, device: str, repo: Path):
    a_repo_hint = repo
    """The repo's model/ds read a module-level `cfg`; set it before importing the model."""
    sys.path.insert(0, str(repo))
    import cfg as cfgmod
    cfgmod.docres_ckpt_path = str(docres)
    cfgmod.ckpt = str(ckpt)
    cfgmod.qt_path = str(qt_path)
    cfgmod.mode = "val"
    from model.model import ADCDNet
    model = ADCDNet()
    state = torch.load(str(ckpt), map_location="cpu")
    state = state.get("model", state) if isinstance(state, dict) else state
    state = {k[7:] if k.startswith("module.") else k: v for k, v in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=False)


    critical = [k for k in missing if k.split(".")[0] in ("output", "cdm", "head", "classifier")]
    if critical:
        sys.exit(
            f"❌ {ckpt.name} does not match this model's graph: {len(missing)} missing / "
            f"{len(unexpected)} unexpected tensors, and the missing ones include the PREDICTION "
            f"layer: {critical[:6]}\n"
            f"   Those weights are therefore randomly initialised, so every score this arm produced "
            f"would be noise from an untrained head — and nothing downstream could tell.\n"
            f"   Fix the pairing, do not pass this: upstream ships more than one config, so either\n"
            f"     • point --ckpt at the checkpoint matching {a_repo_hint}'s default cfg, or\n"
            f"     • build the model with the cfg that checkpoint was trained under.\n"
            f"   Unexpected tensors offered instead: {list(unexpected)[:6]}")
    if missing or unexpected:
        print(f"  load_state_dict(strict=False): {len(missing)} missing, {len(unexpected)} unexpected "
              f"— none in the prediction layers, so this is upstream's training/inference delta")
    return model.eval().to(device)


def warm_up_jpeg2dct():
    """Force `jpeg2dct` to bind its libjpeg BEFORE PaddleOCR loads a different one."""
    import io
    import tempfile
    from jpeg2dct.numpy import load as dct_load
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=True) as tmp:
        Image.new("L", (16, 16), 128).save(tmp.name, "JPEG", quality=JPEG_Q)
        try:
            dct_load(tmp.name, normalized=False)
        except Exception as exc:
            sys.exit(f"❌ jpeg2dct cannot decode even a 16x16 JPEG: {type(exc).__name__}: {exc}\n"
                     f"   It is built against a different libjpeg than this env loads. Rebuild it "
                     f"against the env's:\n"
                     f"     pip uninstall -y jpeg2dct && pip install --no-binary :all: --no-cache-dir "
                     f"jpeg2dct\n"
                     f"   or give it the ABI it wants: conda install -c conda-forge libjpeg-turbo")
    _ = io


def load_qt100(qt_path: Path) -> torch.Tensor:
    with open(qt_path, "rb") as f:
        return torch.LongTensor(pickle.load(f)[100])


class OCR:
    """PaddleOCR text-region mask, matching the repo's `seg_char.py` (PP-OCRv5_server_det)."""

    def __init__(self):
        os.environ.setdefault("FLAGS_use_mkldnn", "0")
        os.environ.setdefault("FLAGS_enable_pir_api", "0")
        from paddleocr import TextDetection
        try:
            self.model = TextDetection(model_name="PP-OCRv5_server_det", enable_mkldnn=False)
        except TypeError:
            self.model = TextDetection(model_name="PP-OCRv5_server_det")

    def mask(self, rgb_np: np.ndarray) -> np.ndarray:
        import cv2
        res = self.model.predict(input=rgb_np[:, :, ::-1], batch_size=1)[0]
        m = np.zeros(rgb_np.shape[:2], dtype=np.uint8)
        for poly, sc in zip(res["dt_polys"], res["dt_scores"]):
            if sc > 0.5:
                cv2.fillPoly(m, [np.asarray(poly).astype(np.int32)], 1)
        return m


def jpeg_dct(gray_tile: Image.Image):
    """Q=100 JPEG -> (rgb PIL, dct HxW int) via jpeg2dct, matching the repo's multi_jpeg."""
    from jpeg2dct.numpy import load as dct_load
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=True) as tmp:
        gray_tile.convert("L").save(tmp.name, "JPEG", quality=JPEG_Q)
        rgb = Image.open(tmp.name).convert("RGB")
        dct_y, _, _ = dct_load(tmp.name, normalized=False)
    rows, cols, _ = dct_y.shape


    dct = (dct_y.reshape(rows, cols, 8, 8).transpose(0, 2, 1, 3)
           .reshape(8 * rows, 8 * cols).astype(np.int32))
    return rgb, dct


def to_img_tensor(rgb_np: np.ndarray) -> torch.Tensor:
    arr = rgb_np.astype(np.float32) / 255.0
    arr = (arr - np.array(IMAGENET_MEAN)) / np.array(IMAGENET_STD)
    return torch.from_numpy(arr.transpose(2, 0, 1)).float()


@torch.no_grad()
def predict_tile(model, rgb_tile, ocr_tile, qt, device) -> np.ndarray:
    rgb_jpeg, dct = jpeg_dct(Image.fromarray(rgb_tile))
    rgb_np = np.array(rgb_jpeg)
    H, W = rgb_np.shape[:2]
    logits = model(
        to_img_tensor(rgb_np).unsqueeze(0).to(device),
        torch.from_numpy(np.clip(np.abs(dct), 0, 20)).long().unsqueeze(0).to(device),
        qt.unsqueeze(0).to(device),
        torch.zeros((1, 1, H, W), dtype=torch.long, device=device),
        torch.from_numpy(ocr_tile).long().unsqueeze(0).unsqueeze(0).to(device),
        is_train=False)[0]
    return torch.softmax(logits.float(), dim=1)[0, 1].cpu().numpy()


def predict_map(model, ocr: OCR, path: Path, qt, device):
    """-> (page-resolution P(tamper), the full-page OCR mask). OCR runs once on the whole image."""
    img = Image.open(path).convert("RGB")
    W, H = img.size
    full = np.array(img)
    ocr_full = ocr.mask(full)
    padH, padW = (TILE - H % TILE) % TILE, (TILE - W % TILE) % TILE
    if padH or padW:
        cimg = np.full((H + padH, W + padW, 3), 255, np.uint8)
        cimg[:H, :W] = full
        cocr = np.zeros((H + padH, W + padW), np.uint8)
        cocr[:H, :W] = ocr_full
    else:
        cimg, cocr = full, ocr_full
    PH, PW = cimg.shape[:2]
    prob = np.zeros((PH, PW), dtype=np.float32)
    for ty in range(0, PH, TILE):
        for tx in range(0, PW, TILE):
            prob[ty:ty + TILE, tx:tx + TILE] = predict_tile(
                model, cimg[ty:ty + TILE, tx:tx + TILE],
                cocr[ty:ty + TILE, tx:tx + TILE], qt, device)
    return prob[:H, :W], ocr_full


def ocr_coverage(ocr_mask: np.ndarray, row: dict) -> tuple[float, bool | None]:
    """(share of the page PaddleOCR called text, did it cover our edited region)."""
    frac = float(ocr_mask.mean())
    if row["role"] == "negative":
        return frac, None
    hit = False
    for x, y, w, h in row.get("tampered_bboxes") or []:
        sub = ocr_mask[max(0, y):y + h, max(0, x):x + w]
        if sub.size and sub.mean() > 0.1:
            hit = True
    return frac, hit


def main() -> int:
    ap = R.base_parser("adcdnet", __doc__)
    ap.add_argument("--ckpt", type=Path, default=ADCD_WEIGHTS / "ADCDNet.pth")
    ap.add_argument("--docres", type=Path, default=ADCD_WEIGHTS / "docres.pkl",
                    help="DocRes backbone, loaded inside the ADCDNet constructor")
    ap.add_argument("--qt-path", type=Path, default=QT_TABLE)
    ap.add_argument("--repo", type=Path, default=ADCD_DIR)
    a = ap.parse_args()

    if a.merge:
        return R.merge(Path(a.outputs) / f"results_{a.tag}.json", a.num_shards)

    rows, root, _ = R.setup(a)
    device = R.device_of(a)

    warm_up_jpeg2dct()
    model = load_model(a.ckpt, a.docres, a.qt_path, device, a.repo)
    if a.load_only:
        return R.load_only_report(a.tag, model, {"ckpt": a.ckpt,
                                  "docres": a.docres, "qt_path": a.qt_path})
    qt = load_qt100(a.qt_path)
    ocr = OCR()

    res = R.Results(a.tag, rows, a, root=root, outputs=a.outputs, primary_thr=a.thr,
                    image_score=a.image_score, localizes=not a.no_localization,
                    shard=a.shard, num_shards=a.num_shards, upstream=a.repo,
                    weights=[a.ckpt, a.docres],
                    extra_meta={"detection_native": False, "family": "dct_ocr_prototype", "emits_mask": True,
                                "detection_head": f"pooled from the map ({a.image_score})",
                                "jpeg_q": JPEG_Q, "tile": TILE,
                                "ocr_front_end": "PaddleOCR PP-OCRv5_server_det (the baseline's "
                                                 "own, NOT our enrich/textract boxes)"})
    hits = []
    for row in tqdm(res.todo(), desc=a.tag, unit="img"):
        try:
            prob, ocr_mask = predict_map(model, ocr, res.path(row), qt, device)
        except Exception as exc:
            res.error(row, exc)
            continue
        frac, hit = ocr_coverage(ocr_mask, row)
        if hit is not None:
            hits.append(hit)
        res.add(row, prob=prob, extra={"ocr_frac": round(frac, 5), "edit_in_ocr": hit})
    if hits:
        res.meta["edit_in_ocr_frac"] = round(float(np.mean(hits)), 4)
        print(f"[{a.tag}] PaddleOCR covered the edited region on {100 * np.mean(hits):.1f}% of "
              f"fakes — a ceiling on what the OCR-prototype branch could contribute")
    return res.close()


if __name__ == "__main__":
    sys.exit(main())
