#!/usr/bin/env python3
"""DocTwin-Det: our EfficientNet-B0 detector with a joint detection and segmentation head.

    python3 eval/baselines/run_doctwin_det.py --ckpt checkpoints/doctwin-det/seed0/best.pth \
        --tag t1_flux_s0 --outputs output_core --ids eval/core_entries.txt --gpu 0
"""

from __future__ import annotations

import os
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
TRAIN_DIR = Path("train")


DEFAULT_CKPT = Path(os.environ.get("DOCTWIN_DET_CKPT")
                    or Path("checkpoints") / "doctwin-det" / "seed0" / "best.pth")
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


TRAINED_ON = "train_v1/flux2-klein/F1+F2+F3"


def load_model(ckpt: Path, device: str, train_dir: Path):
    """Build the head the checkpoint says it is, and load it strictly."""
    sys.path.insert(0, str(train_dir.resolve()))
    from model import (DocTwinJoint, DocTwinSegmenter, DocTwinClassifier,
                       DocTwinBoxer, DocTwinMultiBoxer)
    blob = torch.load(ckpt, map_location="cpu", weights_only=False)
    args = blob.get("args") or {}
    head = args.get("head", "joint")
    if head not in ("joint", "seg"):
        sys.exit(f"❌ this runner scores detection AND localization, so it needs a `joint` or `seg` "
                 f"head; {ckpt.name} is `{head}`. The box heads localize "
                 f"worse and a cls head emits no mask at all.")
    cls = {"joint": DocTwinJoint, "seg": DocTwinSegmenter, "cls": DocTwinClassifier,
           "box": DocTwinBoxer, "multibox": DocTwinMultiBoxer}[head]


    kw = {k: args[k] for k in ("dec_dim", "drop_rate") if args.get(k) is not None}
    model = cls(backbone=args.get("backbone", "efficientnet_b0"), pretrained=False, **kw)
    model.load_state_dict(blob["model"])
    model.eval().to(device)
    return model, {"head": head, "img_size": int(args.get("img_size", 512)),
                   "resize_mode": args.get("resize_mode", "squash"),
                   "backbone": args.get("backbone", "efficientnet_b0"),
                   "seg_w": args.get("seg_w"), "epoch": blob.get("epoch"),
                   "regime": args.get("regime"), "train_limit": args.get("limit"),

                   "seg_on_fakes_only": args.get("seg_on_fakes_only"),
                   "val_auc": blob.get("val_auc"), "val_dice": blob.get("val_dice")}


def preprocess(path: Path, size: int, mode: str) -> torch.Tensor:
    """The checkpoint's own transform. `squash` = independent x/y scale into a square."""
    img = Image.open(path).convert("RGB")
    if mode == "letterbox":
        w, h = img.size
        s = size / max(w, h)
        img2 = img.resize((max(1, int(w * s)), max(1, int(h * s))), Image.BILINEAR)
        canvas = Image.new("RGB", (size, size), (0, 0, 0))
        canvas.paste(img2, ((size - img2.width) // 2, (size - img2.height) // 2))
        img = canvas
    else:
        img = img.resize((size, size), Image.BILINEAR)
    x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)
    return (x - torch.tensor(IMAGENET_MEAN)[:, None, None]) / torch.tensor(IMAGENET_STD)[:, None, None]


@torch.no_grad()
def predict(model, batch: torch.Tensor, head: str, page_hw_list, device: str):
    """-> [(score, prob_map_at_page_resolution), ...] for a batch."""
    out = model(batch.to(device))
    if head == "joint":
        cls_logits, seg_logits = out
        scores = torch.sigmoid(cls_logits).float().cpu().numpy().reshape(-1)
    else:
        seg_logits = out if not isinstance(out, tuple) else out[0]
        scores = torch.sigmoid(seg_logits).flatten(1).max(1).values.float().cpu().numpy()
    probs = torch.sigmoid(seg_logits.float())
    maps = []
    for i, (H, W) in enumerate(page_hw_list):


        m = F.interpolate(probs[i:i + 1], size=(H, W), mode="bilinear", align_corners=False)
        maps.append(m[0, 0].cpu().numpy())
    return list(zip(scores.tolist(), maps))


def main() -> int:
    ap = R.base_parser("doctwin_det", __doc__)
    ap.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT,
                    help="a `joint` or `seg` checkpoint (default: the released DocTwin-Det, seed 0)")
    ap.add_argument("--train-dir", type=Path, default=TRAIN_DIR,
                    help="where model.py lives")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--trained-on", default=TRAINED_ON,
                    help="training data, recorded in every row's meta")
    a = ap.parse_args()
    trained_on = a.trained_on

    if a.merge:
        return R.merge(Path(a.outputs) / f"results_{a.tag}.json", a.num_shards)
    if not a.ckpt.is_file():


        runs = a.train_dir / "runs"
        found = sorted(p.parent.name for p in runs.glob("*/best.pth")) if runs.is_dir() else []
        print(f"✗ missing {a.ckpt}", file=sys.stderr)
        if found:
            print(f"  {len(found)} checkpoint(s) under {runs}: {', '.join(found[:8])}"
                  f"{' …' if len(found) > 8 else ''}\n"
                  f"  → point at one: --ckpt {runs}/<run>/best.pth   (or DOCTWIN_DET_CKPT=…)\n"
                  f"  ⚠️  only a `joint` or `seg` head will run.",
                  file=sys.stderr)
        elif runs.is_dir():


            print(f"  {runs} exists but holds no best.pth. Download the released weights:\n"
                  f"      bash scripts/setup_data.sh models\n"
                  f"  or point at your own: DOCTWIN_DET_CKPT=/abs/path/best.pth",
                  file=sys.stderr)
        elif not a.train_dir.is_dir():
            print(f"  {a.train_dir}/ does not exist. Either you are not in the repo root (the default\n"
                  f"  path is relative).\n"
                  f"      cd {Path(__file__).resolve().parents[2]} && …    # then re-run\n"
                  f"  or: --train-dir /abs/path/to/train --ckpt /abs/path/to/best.pth",
                  file=sys.stderr)
        else:
            print(f"  {runs} does not exist, though {a.train_dir}/ does — the run directories were not "
                  f"copied.", file=sys.stderr)
        return 2

    device = R.device_of(a)
    model, meta = load_model(a.ckpt, device, a.train_dir)
    size, mode, head = meta["img_size"], meta["resize_mode"], meta["head"]

    if a.load_only:
        def smoke():
            x = torch.zeros(1, 3, size, size)
            predict(model, x, head, [(size, size)], device)
        return R.load_only_report(a.tag, model, {"ckpt": a.ckpt, **meta}, smoke=smoke)

    rows, root, _ = R.setup(a)
    res = R.Results(a.tag, rows, a, root=root, outputs=a.outputs, primary_thr=a.thr,
                    image_score=a.image_score, localizes=not a.no_localization,
                    shard=a.shard, num_shards=a.num_shards, upstream=a.train_dir, weights=[a.ckpt],
                    extra_meta={


                        "detection_native": head == "joint",
                        "family": "ours_joint", "emits_mask": True,
                        "detection_head": ("sigmoid(cls_logit) — the model's own head"
                                           if head == "joint" else
                                           "max over the map (a seg head has no cls output)"),
                        "preprocessing": f"{mode} to {size}x{size}, ImageNet norm — the CHECKPOINT's, "
                                         f"read from its own args",
                        "map_upsampled_from": size,

                        "trained_on": trained_on,
                        "zero_shot": False,
                        "train_regime": meta.get("regime"),


                        "seg_on_fakes_only": meta.get("seg_on_fakes_only"),
                        "ckpt_val_auc": meta.get("val_auc"), "ckpt_val_dice": meta.get("val_dice"),
                        "ckpt_epoch": meta.get("epoch"), "seg_w": meta.get("seg_w"),
                    })
    print(f"[{a.tag}] {head} head · {meta['backbone']} · {mode} {size}px · "
          f"ckpt epoch {meta.get('epoch')} (val AUC {meta.get('val_auc'):.4f})")
    print(f"[{a.tag}] ⛔ NOT zero-shot: trained on {trained_on}. FLUX.2-klein cells are "
          f"seen-generator numbers.")

    todo = res.todo()


    bar = tqdm(total=len(todo), desc=a.tag, unit="img")
    for i in range(0, len(todo), a.batch_size):
        chunk = todo[i:i + a.batch_size]
        bar.update(len(chunk))
        tens, keep, hw = [], [], []
        for row in chunk:
            try:
                tens.append(preprocess(res.path(row), size, mode))
                keep.append(row)
                hw.append(R.page_shape(row))
            except Exception as exc:
                res.error(row, exc, kind="image_load")
        if not tens:
            continue
        try:
            got = predict(model, torch.stack(tens), head, hw, device)
        except Exception as exc:
            for row in keep:
                res.error(row, exc, kind=("cuda_oom" if isinstance(
                    exc, torch.cuda.OutOfMemoryError) else None))
            continue
        for row, (score, prob) in zip(keep, got):
            res.add(row, score=float(score),
                    prob=None if a.no_localization else prob,
                    variants={**({} if a.no_localization else R.score_variants(prob)),
                              "cls_head": float(score)})
    bar.close()
    return res.close()


if __name__ == "__main__":
    sys.exit(main())
