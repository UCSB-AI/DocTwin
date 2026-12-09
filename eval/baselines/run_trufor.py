#!/usr/bin/env python3
"""TruFor (CVPR 2023): RGB and Noiseprint++ fusion. Detection and localization.

    python3 eval/baselines/run_trufor.py --outputs output_core --ids eval/core_entries.txt --gpu 0
"""

from __future__ import annotations

import sys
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
TRUFOR_DIR = REPOS / "TruFor"
TRUFOR_SRC = TRUFOR_DIR / "test_docker" / "src"


def build_config(ckpt: Path, src: Path):
    """Merge TruFor's yacs config from an ABSOLUTE yaml path, so the run is cwd-independent."""
    sys.path.insert(0, str(src))
    from config import _C as config
    config.defrost()
    config.merge_from_file(str(src / "trufor.yaml"))
    config.merge_from_list(["TEST.MODEL_FILE", str(ckpt)])
    config.freeze()
    return config


def load_model(config, device: str):
    if config.MODEL.NAME != "detconfcmx":
        raise NotImplementedError(f"unsupported MODEL.NAME: {config.MODEL.NAME}")
    from models.cmx.builder_np_conf import myEncoderDecoder as confcmx
    model = confcmx(cfg=config)


    ckpt = torch.load(config.TEST.MODEL_FILE, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.eval().to(device)


def load_rgb(path: Path, max_side: int | None):
    img = Image.open(path).convert("RGB")
    if max_side and max(img.size) > max_side:
        s = max_side / max(img.size)
        img = img.resize((round(img.size[0] * s), round(img.size[1] * s)), Image.BICUBIC)
    arr = np.array(img).transpose(2, 0, 1)
    return torch.tensor(arr, dtype=torch.float).unsqueeze(0) / 256.0


@torch.no_grad()
def score_image(model, rgb: torch.Tensor, device: str, page_hw):
    H, W = page_hw
    pred, _conf, det, _npp = model(rgb.to(device))
    score = float(torch.sigmoid(det).item())
    prob = F.softmax(pred, dim=1)[:, 1:2]
    prob = F.interpolate(prob, size=(H, W), mode="bilinear", align_corners=False)
    return score, prob[0, 0].float().cpu().numpy()


def main() -> int:
    ap = R.base_parser("trufor", __doc__)
    ap.add_argument("--ckpt", type=Path, default=TRUFOR_DIR / "weights" / "trufor.pth.tar")
    ap.add_argument("--src", type=Path, default=TRUFOR_SRC)
    ap.add_argument("--repo", type=Path, default=TRUFOR_DIR)
    ap.add_argument("--max-side", type=int, default=None,
                    help="⚠️ leave unset. Noiseprint++ is resampling-sensitive; this is an OOM "
                         "escape, and it must be the same for every row if used at all")
    ap.add_argument("--oom-max-side", type=int, default=None,
                    help="⚠️ OPT-IN. Retry an OOM image once at this size. Off by default because a "
                         "cell containing some rows at native resolution and some downscaled is TWO "
                         "measurements under one label, and Noiseprint++ is resampling-sensitive — a "
                         "missing row is more honest than a degraded one. Prefer a uniform "
                         "`--max-side` for every row, or free the GPU")
    a = ap.parse_args()

    if a.merge:
        return R.merge(Path(a.outputs) / f"results_{a.tag}.json", a.num_shards)
    if not a.ckpt.is_file():
        sys.exit(f"missing {a.ckpt} — TruFor_weights.zip (see the README, Baselines)")

    rows, root, _ = R.setup(a)
    device = R.device_of(a)
    model = load_model(build_config(a.ckpt.resolve(), a.src.resolve()), device)
    if a.load_only:
        return R.load_only_report(a.tag, model, {"ckpt": a.ckpt, "src": a.src})

    res = R.Results(a.tag, rows, a, root=root, outputs=a.outputs, primary_thr=a.thr,
                    image_score=a.image_score, localizes=not a.no_localization,
                    shard=a.shard, num_shards=a.num_shards, upstream=a.repo, weights=[a.ckpt],
                    extra_meta={"detection_native": True, "family": "rgb_noiseprint_fusion", "emits_mask": True,
                                "detection_head": "sigmoid(det logit) — native, not pooled from "
                                                  "the map",
                                "input_max_side": a.max_side})
    n_oom = 0
    for row in tqdm(res.todo(), desc=a.tag, unit="img"):
        side, retried = a.max_side, False
        try:
            try:
                score, prob = score_image(model, load_rgb(res.path(row), side), device,
                                          R.page_shape(row))
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                n_oom += 1
                if not a.oom_max_side:


                    raise
                side, retried = a.oom_max_side, True
                score, prob = score_image(model, load_rgb(res.path(row), side), device,
                                          R.page_shape(row))
        except Exception as exc:
            res.error(row, exc, kind=("cuda_oom" if isinstance(exc, torch.cuda.OutOfMemoryError)
                                      else None))
            continue


        res.add(row, score=score, prob=None if a.no_localization else prob,
                variants={**({} if a.no_localization else R.score_variants(prob)),
                          "det_head": score},
                extra={"input_max_side": side, "oom_retried": retried})
    if n_oom and a.oom_max_side:
        print(f"[{a.tag}] ⚠️  {n_oom} of {len(res.scored)} images retried at --oom-max-side "
              f"{a.oom_max_side}. Those rows carry `oom_retried: true` and are a DIFFERENT "
              f"measurement\n           from the rest of the cell — Noiseprint++ is "
              f"resampling-sensitive. Either free the GPU\n           (run this arm alone) or set one "
              f"uniform --max-side for every row.")
    elif n_oom:
        print(f"[{a.tag}] ⚠️  {n_oom} images OOMed and were recorded as ERRORS, not downscaled. "
              f"Free the GPU\n           (`nvidia-smi` — this arm needs ~25 GB for a 2550x3300 page) "
              f"or pass a uniform --max-side.")
    return res.close()


if __name__ == "__main__":
    sys.exit(main())
