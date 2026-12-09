#!/usr/bin/env python3
"""DAF / OSTF (AAAI 2025): open-set tampered-text detection with box output.

    python3 eval/baselines/run_daf.py --outputs output_core --ids eval/core_entries.txt --gpu 0
"""

from __future__ import annotations

import sys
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
OSTF_DIR = REPOS / "OSTF"
OSTF_CKPT = OSTF_DIR / "pths" / "dfpn" / "xanytext.pth"
DEFAULT_CONFIG = OSTF_DIR / "configs" / "fasterrcnn_xanytext.py"


def build_model(config_file: Path, ckpt: Path, device: str, repo: Path):
    sys.path.insert(0, str(repo))
    from mmengine.config import Config
    from mmengine.registry import init_default_scope
    from mmdet.registry import MODELS
    cfg = Config.fromfile(str(config_file))
    init_default_scope(cfg.get("default_scope", "mmdet"))
    cfg.model.pop("pretrained", None)
    cfg.model.train_cfg = None
    model = MODELS.build(cfg.model)


    ck = torch.load(str(ckpt), map_location="cpu", weights_only=False)
    sd = ck.get("state_dict", ck)
    sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"  checkpoint: {len(sd)} tensors, {len(missing)} missing, {len(unexpected)} unexpected"
          + (f"  e.g. missing {missing[:3]}" if missing else ""))
    model.eval().to(device)
    return model, model.data_preprocessor, cfg


def build_test_pipeline(cfg):
    from mmengine.registry import init_default_scope
    from mmcv.transforms import Compose
    init_default_scope("mmdet")
    return Compose(cfg.test_pipeline)


@torch.no_grad()
def predict_boxes(model, preproc, pipeline, path: Path):
    """-> (boxes Nx4 xyxy in ORIGINAL page coords, P(tampered) per box)."""
    data = pipeline({"img_path": str(path), "img_id": 0})
    data["inputs"] = [data["inputs"]]
    data["data_samples"] = [data["data_samples"]]
    data = preproc(data, training=False)


    boxes, tamp = model.predict(data["inputs"], data["data_samples"], rescale=True)[0]
    if boxes is None or len(boxes) == 0:
        return np.zeros((0, 4), np.float32), np.zeros((0,), np.float32)
    boxes = boxes.detach().cpu().numpy()
    tamp = tamp.detach().cpu().numpy()
    return boxes, (tamp[:, 1] if tamp.ndim == 2 else tamp)


def main() -> int:
    ap = R.base_parser("daf", __doc__)
    ap.add_argument("--ckpt", type=Path, default=OSTF_CKPT,
                    help="DAF dfpn checkpoint (xanytext.pth, 853 MB)")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--repo", type=Path, default=OSTF_DIR)
    a = ap.parse_args()

    if a.merge:
        return R.merge(Path(a.outputs) / f"results_{a.tag}.json", a.num_shards)

    rows, root, _ = R.setup(a)
    device = R.device_of(a)
    model, preproc, cfg = build_model(a.config, a.ckpt, device, a.repo)
    if a.load_only:
        return R.load_only_report(a.tag, model, {"ckpt": a.ckpt,
                                  "config": a.config})
    pipeline = build_test_pipeline(cfg)

    res = R.Results(a.tag, rows, a, root=root, outputs=a.outputs, primary_thr=a.thr,
                    image_score=a.image_score, localizes=not a.no_localization,
                    shard=a.shard, num_shards=a.num_shards, upstream=a.repo, weights=[a.ckpt],
                    extra_meta={"detection_native": True, "family": "box_detector", "emits_mask": True,
                                "arm": a.config.name,
                                "detection_head": "max over boxes of P(tampered); 0.0 when the RPN "
                                                  "proposed nothing (a recall miss, not a verdict)",
                                "mask": "union of predicted boxes above the swept threshold"})
    empty = 0
    for row in tqdm(res.todo(), desc=a.tag, unit="img"):
        try:
            boxes, probs = predict_boxes(model, preproc, pipeline, res.path(row))
        except Exception as exc:
            res.error(row, exc)
            continue
        empty += int(len(boxes) == 0)
        res.add(row, score=float(probs.max()) if len(probs) else 0.0,
                boxes=None if a.no_localization else boxes.tolist(),
                box_probs=None if a.no_localization else probs.tolist(),
                extra={"n_boxes": int(len(boxes)),
                       "n_boxes_over_thr": int(np.count_nonzero(probs > a.thr))})
    if empty:
        res.meta["frac_no_boxes"] = round(empty / max(1, len(res.scored)), 4)
        print(f"[{a.tag}] ⚠️  {empty} images got NO boxes at all ({100 * empty / max(1, len(res.scored)):.1f}%) "
              f"and scored 0.0. That is a proposal failure, not a genuine-page verdict — "
              f"report it beside the AUC")
    return res.close()


if __name__ == "__main__":
    sys.exit(main())
