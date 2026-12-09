#!/usr/bin/env python3
"""UnivFD (CVPR 2023): CLIP ViT-L/14 features and a linear probe. Detection only.

    python3 eval/baselines/run_univfd.py --outputs output_core --ids eval/core_entries.txt --gpu 0
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import runner_lib as R

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(it, **kw):
        return it

Image.MAX_IMAGE_PIXELS = None
REPOS = Path(__file__).resolve().parent / "repos"
UNIVFD_DIR = REPOS / "UniversalFakeDetect"
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def load_model(ckpt: Path, device: str, repo: Path):
    sys.path.insert(0, str(repo))
    from models import get_model
    model = get_model("CLIP:ViT-L/14")
    model.fc.load_state_dict(torch.load(ckpt, map_location="cpu"))
    return model.eval().to(device)


def transform(size: int):
    """UnivFD's published eval transform, verbatim."""
    return transforms.Compose([
        transforms.Resize(size),
        transforms.CenterCrop(size),
        transforms.ToTensor(),
        transforms.Normalize(mean=CLIP_MEAN, std=CLIP_STD),
    ])


def edit_visible(row: dict, size: int) -> bool | None:
    """Does any tampered box survive `Resize(short=size) + CenterCrop(size)`?"""
    if row["role"] == "negative":
        return None
    W, H = row["page_px"]
    s = size / min(W, H)
    cw, ch = W * s, H * s
    x0, y0 = (cw - size) / 2, (ch - size) / 2
    for x, y, w, h in row.get("tampered_bboxes") or []:
        bx0, by0, bx1, by1 = x * s, y * s, (x + w) * s, (y + h) * s
        if bx1 > x0 and bx0 < x0 + size and by1 > y0 and by0 < y0 + size:
            return True
    return False


def main() -> int:
    ap = R.base_parser("univfd", __doc__)
    ap.add_argument("--ckpt", type=Path,
                    default=UNIVFD_DIR / "pretrained_weights" / "fc_weights.pth")
    ap.add_argument("--repo", type=Path, default=UNIVFD_DIR)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--size", type=int, default=224,
                    help="⚠️ an experimental variable, not a constant — see the docstring")
    a = ap.parse_args()

    if a.merge:
        return R.merge(Path(a.outputs) / f"results_{a.tag}.json", a.num_shards)
    if not a.ckpt.is_file():
        sys.exit(f"missing {a.ckpt} — UnivFD's fc_weights.pth (see the README, Baselines)")

    rows, root, _ = R.setup(a, localizes=False)
    device = R.device_of(a)
    model = load_model(a.ckpt, device, a.repo)
    if a.load_only:
        return R.load_only_report(a.tag, model, {"ckpt": a.ckpt, "repo": a.repo})
    tf = transform(a.size)

    res = R.Results(a.tag, rows, a, root=root, outputs=a.outputs, localizes=False,
                    image_score=a.image_score, shard=a.shard, num_shards=a.num_shards,
                    upstream=a.repo, weights=[a.ckpt],
                    extra_meta={"detection_native": True, "family": "clip_linear_probe", "input_size": a.size,
                                "emits_mask": False,
                                "preprocessing": f"Resize({a.size})+CenterCrop({a.size})"})
    todo = res.todo()
    vis = []
    for i in tqdm(range(0, len(todo), a.batch_size), desc=a.tag, unit="batch"):
        batch = todo[i:i + a.batch_size]
        tens, keep = [], []
        for row in batch:
            try:
                tens.append(tf(Image.open(res.path(row)).convert("RGB")))
                keep.append(row)
            except Exception as exc:


                res.error(row, exc, kind="image_load")
        if not tens:
            continue
        with torch.no_grad():
            probs = model(torch.stack(tens).to(device)).sigmoid().flatten().cpu().numpy()
        for row, p in zip(keep, np.atleast_1d(probs)):
            v = edit_visible(row, a.size)
            if v is not None:
                vis.append(v)
            res.add(row, score=float(p), extra={"edit_inside_crop": v})
    if vis:
        res.meta["edit_inside_crop_frac"] = round(float(np.mean(vis)), 4)
        print(f"[{a.tag}] the edited region survives the center crop on "
              f"{100 * np.mean(vis):.1f}% of fakes — a ceiling on what this recipe could detect")
    return res.close()


if __name__ == "__main__":
    sys.exit(main())
