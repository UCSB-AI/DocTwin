#!/usr/bin/env python3
"""DTD (DocTamper, CVPR 2023): RGB and JPEG-DCT tampered-text localization.

    python3 eval/baselines/run_dtd.py --outputs output_core --ids eval/core_entries.txt --gpu 0
"""

from __future__ import annotations

import os
import pickle
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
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
DOCTAMPER_DIR = REPOS / "DocTamper"
TILE = 512
JPEG_Q = 75
IMAGENET_MEAN = (0.485, 0.455, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _patch_torch_load():
    """DTD's constructor loads pickled `nn.Module` objects; torch>=2.6 rejects them by default. These are the trusted released weights, so force full unpickling for this process."""
    orig = torch.load

    def load(*args, **kw):
        kw.setdefault("weights_only", False)
        return orig(*args, **kw)
    torch.load = load


def load_model(ckpt: Path, models_dir: Path, device: str):
    _patch_torch_load()
    cwd = os.getcwd()
    sys.path.insert(0, str(models_dir))
    os.chdir(models_dir)
    try:


        import importlib
        import __main__
        for name in ("swins", "fph", "dtd"):
            mod = importlib.import_module(name)
            for k in dir(mod):
                if not k.startswith("__") and not hasattr(__main__, k):
                    setattr(__main__, k, getattr(mod, k))
        from dtd import seg_dtd
        model = seg_dtd("", 2)
        ckpt_obj = torch.load(str(ckpt), map_location="cpu")
        state = ckpt_obj.get("state_dict", ckpt_obj)
        state = {k[7:] if k.startswith("module.") else k: v for k, v in state.items()}
        model.load_state_dict(state)
        model.eval().to(device)


        if not hasattr(torch.nn.GELU, "approximate"):
            torch.nn.GELU.approximate = "none"
    finally:
        os.chdir(cwd)
    return model


def load_qtable(doctamper_dir: Path, device: str) -> torch.Tensor:
    with open(doctamper_dir / "qt_table.pk", "rb") as f:
        return torch.LongTensor(pickle.load(f)[JPEG_Q]).to(device)


def jpeg_dct_and_rgb(gray_tile: Image.Image):
    import jpegio
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=True) as tmp:
        gray_tile.save(tmp.name, "JPEG", quality=JPEG_Q)
        jpg = jpegio.read(tmp.name)
        dct = np.clip(np.abs(jpg.coef_arrays[0].copy()), 0, 20)
        rgb = Image.open(tmp.name).convert("RGB")
    arr = np.asarray(rgb).astype(np.float32) / 255.0
    arr = (arr - np.array(IMAGENET_MEAN)) / np.array(IMAGENET_STD)
    return torch.from_numpy(arr.transpose(2, 0, 1)).float(), dct


@torch.no_grad()
def predict_map(model, path: Path, qtb: torch.Tensor, device: str) -> np.ndarray:
    """Page-resolution P(tamper) map by non-overlapping 512 tiling. Padding is cropped off."""
    img = Image.open(path).convert("L")
    W, H = img.size
    padH, padW = (TILE - H % TILE) % TILE, (TILE - W % TILE) % TILE
    if padH or padW:
        canvas = Image.new("L", (W + padW, H + padH), 255)
        canvas.paste(img, (0, 0))
        img = canvas
    PW, PH = img.size
    prob = np.zeros((PH, PW), dtype=np.float32)
    for ty in range(0, PH, TILE):
        for tx in range(0, PW, TILE):
            rgb_t, dct = jpeg_dct_and_rgb(img.crop((tx, ty, tx + TILE, ty + TILE)))
            pred = model(rgb_t.unsqueeze(0).to(device),
                         torch.from_numpy(dct).unsqueeze(0).to(device),
                         qtb.unsqueeze(0).unsqueeze(0).to(device))
            prob[ty:ty + TILE, tx:tx + TILE] = \
                F.softmax(pred.float(), dim=1)[0, 1].cpu().numpy()
    return prob[:H, :W]


def main() -> int:
    ap = R.base_parser("dtd", __doc__)
    ap.add_argument("--repo", type=Path, default=DOCTAMPER_DIR)
    ap.add_argument("--ckpt", type=Path, default=DOCTAMPER_DIR / "models" / "dtd.pth")
    a = ap.parse_args()

    if a.merge:
        return R.merge(Path(a.outputs) / f"results_{a.tag}.json", a.num_shards)
    ckpt = a.ckpt.resolve()
    if not ckpt.is_file():
        sys.exit(f"missing {ckpt} — dtd.pth plus vph_imagenet.pt / swin_imagenet.pt in "
                 f"{a.repo / 'models'} (see the README, Baselines)")

    rows, root, _ = R.setup(a)
    root = root.resolve()
    device = R.device_of(a)
    model = load_model(ckpt, (a.repo / "models").resolve(), device)


    qtb = load_qtable(a.repo.resolve(), device)

    if a.load_only:


        def smoke():
            import tempfile
            with tempfile.NamedTemporaryFile(suffix=".png", delete=True) as t:
                Image.new("L", (TILE, TILE), 220).save(t.name)
                predict_map(model, Path(t.name), qtb, device)
        return R.load_only_report(a.tag, model, {"ckpt": ckpt, "repo": a.repo}, smoke=smoke)

    res = R.Results(a.tag, rows, a, root=root, outputs=a.outputs, primary_thr=a.thr,
                    image_score=a.image_score, localizes=not a.no_localization,
                    shard=a.shard, num_shards=a.num_shards, upstream=a.repo, weights=[ckpt],
                    extra_meta={"detection_native": False, "family": "dct_segmentation", "emits_mask": True,
                                "detection_head": f"pooled from the map ({a.image_score})",
                                "jpeg_q": JPEG_Q, "tile": TILE,
                                "preprocessing": "grayscale -> JPEG Q75 -> DCT, 512 tiling, "
                                                 "no resize"})
    for row in tqdm(res.todo(), desc=a.tag, unit="img"):
        try:
            prob = predict_map(model, res.path(row), qtb, device)
        except Exception as exc:
            res.error(row, exc)
            continue
        res.add(row, prob=prob)
    return res.close()


if __name__ == "__main__":
    sys.exit(main())
