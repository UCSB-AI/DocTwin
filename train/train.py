"""Train DocTwin-Det. The paper's settings are in `configs/doctwin_det.json`.

    python3 train/train.py --train-json train/v2/train.json --val-json train/v2/val.json \
        --backbone efficientnet_b0 --head joint --seg-w 2 --img-size 512 --resize-mode squash \
        --epochs 40 --patience 10 --seed 0 --gpu 0 --out train/runs/t1_flux_s0
"""
import os
import sys
import json
import time
import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
from dataset import (
    UnpairedDataset, PairedDataset, paired_collate,
    UnpairedSegDataset, PairedSegDataset, paired_seg_collate,
    UnpairedBoxDataset, UnpairedMultiBoxDataset,
    UnpairedTiledDataset, PairedTiledDataset,
    UnpairedSegTiledDataset, PairedSegTiledDataset, ValTiledDataset,
)
from model import (
    DocTwinClassifier, DocTwinSegmenter, DocTwinJoint, DocTwinBoxer,
    DocTwinMultiBoxer, SegLoss, JointLoss, BoxLoss, MultiBoxLoss, box_iou_giou,
)


def set_seed(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


class LiveLogger:
    """Thin wrapper over TensorBoard / W&B for live metrics. Degrades to a no-op (with a warning) if the requested backend isn't installed, so a missing dep never blocks training. Always logs to log.json regardless."""

    def __init__(self, backend, out_dir, run_name, config, project):
        self.backend = backend
        self.tb = None
        self.wandb = None
        if backend == "tensorboard":
            try:
                from torch.utils.tensorboard import SummaryWriter
                self.tb = SummaryWriter(log_dir=str(out_dir / "tb"))
            except Exception as e:
                print(f"  [logger] tensorboard unavailable ({e}); metrics still in log.json")
                self.backend = "none"
        elif backend == "wandb":
            try:
                import wandb
                self.wandb = wandb
                wandb.init(project=project, name=run_name, config=config,
                           dir=str(out_dir))
            except Exception as e:
                print(f"  [logger] wandb unavailable ({e}); metrics still in log.json")
                self.backend = "none"

    def log(self, metrics: dict, step: int):
        if self.tb is not None:
            for k, v in metrics.items():
                self.tb.add_scalar(k, v, step)
        elif self.wandb is not None:
            self.wandb.log(metrics, step=step)

    def close(self):
        if self.tb is not None:
            self.tb.close()
        elif self.wandb is not None:
            self.wandb.finish()


def needs_masks(head):
    """seg and joint both consume GT masks -> both use the _SegBase datasets (which yield img+mask+label). cls uses the label-only datasets."""
    return head in ("seg", "joint")


def make_train_loader(args):
    common = dict(data_root=args.data_root, edit_type=args.edit_type,
                  img_size=args.img_size, train=True, limit=args.limit)
    seg = needs_masks(args.head)
    tiled = args.tile > 0
    if args.head in ("box", "multibox"):
        common.update(resize_mode=args.resize_mode)
        if args.drop_reals:
            common.update(drop_reals=True)
        if args.head == "multibox":
            ds = UnpairedMultiBoxDataset(args.train_json, max_boxes=args.max_boxes,
                                         **common)
        else:
            ds = UnpairedBoxDataset(args.train_json, **common)
        loader = DataLoader(ds, batch_size=args.bs, shuffle=True,
                            num_workers=args.workers, drop_last=True,
                            pin_memory=True)
        return ds, loader
    if args.drop_reals:
        if args.regime == "paired":
            raise SystemExit(
                "--drop-reals is incompatible with --regime paired: the paired "
                "datasets are built out of (real, fake) twins, so dropping reals "
                "leaves nothing to pair. Use --regime unpaired.")
        if tiled:
            raise SystemExit(
                "--drop-reals is only implemented for whole-image (--tile 0). The "
                "tiled datasets already source negatives from real tiles only; use "
                "--neg-ratio 0 there instead.")
        common.update(drop_reals=True)
    if tiled:
        common.update(tile=args.tile, neg_ratio=args.neg_ratio,
                      min_px=args.min_tile_px, seed=args.seed)
    else:
        common.update(resize_mode=args.resize_mode)
    if args.regime == "paired":
        if tiled:
            Cls = PairedSegTiledDataset if seg else PairedTiledDataset
        else:
            Cls = PairedSegDataset if seg else PairedDataset
        ds = Cls(args.train_json, **common)

        loader = DataLoader(ds, batch_size=args.bs // 2, shuffle=True,
                            num_workers=args.workers,
                            collate_fn=paired_seg_collate if seg else paired_collate,
                            drop_last=True, pin_memory=True)
    else:
        if tiled:
            Cls = UnpairedSegTiledDataset if seg else UnpairedTiledDataset
        else:
            Cls = UnpairedSegDataset if seg else UnpairedDataset
        ds = Cls(args.train_json, **common)
        loader = DataLoader(ds, batch_size=args.bs, shuffle=True,
                            num_workers=args.workers, drop_last=True, pin_memory=True)
    return ds, loader


@torch.no_grad()
def _hungarian_iou_match(pred, gt):
    """Match K predicted boxes to G GT boxes by MAX IoU (Hungarian). Used for the val metric only -- the training loss matches on its own L1+GIoU cost. Slot order is arbitrary by construction, so a fixed-order comparison would report near-zero IoU for a perfectly good prediction."""
    from scipy.optimize import linear_sum_assignment
    K, G = pred.shape[0], gt.shape[0]
    p = pred.unsqueeze(1).expand(K, G, 4).reshape(-1, 4)
    t = gt.unsqueeze(0).expand(K, G, 4).reshape(-1, 4)
    iou, _ = box_iou_giou(p, t)
    pi, gi = linear_sum_assignment((-iou).view(K, G).float().cpu().numpy())
    return list(pi), list(gi)


@torch.no_grad()
def evaluate_auc(model, loader, device, head="cls"):
    """Val AUC over a flat loader, plus a localization metric on the fakes."""
    model.eval()
    ys, ps, dices = [], [], []
    for batch in loader:
        if head == "multibox":
            imgs, gt_boxes, n_boxes, labels = batch
            cls_logits, boxes, obj = model(imgs.to(device))
            scores = torch.sigmoid(cls_logits.float())


            for i in range(len(labels)):
                if labels[i] <= 0.5:
                    continue
                n = int(n_boxes[i])
                if n == 0:
                    continue
                gt = gt_boxes[i, :n].to(device).float()
                pi, gi = _hungarian_iou_match(boxes[i].float(), gt)
                iou, _ = box_iou_giou(boxes[i][pi].float(), gt[gi])
                dices.append(float(iou.mean()))
        elif head == "box":
            imgs, gt_boxes, labels = batch
            cls_logits, boxes = model(imgs.to(device))
            scores = torch.sigmoid(cls_logits.float())
            is_fake = labels.to(device) > 0.5
            if is_fake.any():
                iou, _ = box_iou_giou(boxes[is_fake].float(),
                                      gt_boxes.to(device)[is_fake].float())
                dices.extend(iou.cpu().numpy().tolist())
        elif head in ("seg", "joint"):
            imgs, masks, labels = batch
            out = model(imgs.to(device))
            seg_logits = out[1] if head == "joint" else out
            prob = torch.sigmoid(seg_logits.float())
            if head == "joint":
                scores = torch.sigmoid(out[0].float())
            else:
                scores = prob.flatten(1).max(dim=1).values

            masks = masks.to(device)
            is_fake = labels.to(device) > 0.5
            if is_fake.any():
                p = prob[is_fake].flatten(1)
                t = masks[is_fake].flatten(1).float()
                inter = (p * t).sum(1)
                d = (2 * inter + 1.0) / (p.sum(1) + t.sum(1) + 1.0)
                dices.extend(d.cpu().numpy().tolist())
        else:
            imgs, labels = batch
            scores = torch.sigmoid(model(imgs.to(device)))
        ps.extend(scores.cpu().numpy().tolist())
        ys.extend(labels.numpy().tolist())
    ys, ps = np.array(ys), np.array(ps)
    dice = float(np.mean(dices)) if dices else float("nan")
    if len(np.unique(ys)) < 2:
        return float("nan"), dice
    bad = ~np.isfinite(ps)
    if bad.any():
        print(f"  ⚠️  {int(bad.sum())}/{len(ps)} val scores are NaN/inf — the model has diverged")
        return float("nan"), dice
    return float(roc_auc_score(ys, ps)), dice


@torch.no_grad()
def evaluate_auc_tiled(model, loader, n_images, image_labels, device, head="cls"):
    """Val AUC under tiling: score each tile, aggregate max over tiles per image (image_idx comes from the loader), then AUC on image-level scores. Matches how eval_model.py aggregates tiles at test time."""
    model.eval()
    img_scores = np.zeros(n_images, dtype=np.float32)
    for imgs, img_idx, _ in loader:
        out = model(imgs.to(device))
        if head == "joint":

            tile_scores = torch.sigmoid(out[0].float())
        elif head == "seg":
            tile_scores = torch.sigmoid(out.float()).flatten(1).max(dim=1).values
        else:
            tile_scores = torch.sigmoid(out)
        tile_scores = tile_scores.cpu().numpy()
        idx = img_idx.numpy()
        np.maximum.at(img_scores, idx, tile_scores)
    ys = np.array(image_labels)
    if len(np.unique(ys)) < 2:
        return float("nan")
    return float(roc_auc_score(ys, img_scores))


def main():
    p = argparse.ArgumentParser(description="Train DocTwin-Det")
    p.add_argument("--train-json", default="train/train.json")
    p.add_argument("--val-json", default="train/val.json")
    p.add_argument("--data-root", default=".", help="root that manifest paths resolve against")
    p.add_argument("--regime", choices=["unpaired", "paired"], default="unpaired")
    p.add_argument("--head", choices=["cls", "seg", "joint", "box", "multibox"],
                   default="cls",
                   help="cls: image-level BCE on binary labels. seg: FPN decoder "
                        "supervised by GT bbox-masks (BCE+Dice); image score = max "
                        "over map. joint: shared backbone + BOTH heads, "
                        "loss = cls_w*BCE + seg_w*SegLoss; image score = cls head. "
                        "box: cls logit + ONE regressed bbox (5 targets/sample, "
                        "L1+GIoU) -- the SPARSE-supervision ablation of joint; "
                        "SINGLE-EDIT ONLY (on multi its target is the union of "
                        "the real boxes, which caps pixel-IoU at ~0.09 here). "
                        "multibox: K slots + objectness, Hungarian-matched -- the "
                        "multi-field-capable sparse head.")
    p.add_argument("--max-boxes", type=int, default=12,
                   help="multibox: number of box slots K (and the GT padding "
                        "width). Corpus max is 10 boxes/sample, so 12 has "
                        "headroom; GT beyond K is dropped with a warning.")
    p.add_argument("--obj-w", type=float, default=1.0,
                   help="multibox: weight on the per-slot objectness BCE. This is "
                        "what lets the model use only as many slots as there are "
                        "edits, and the only box term reals contribute to.")
    p.add_argument("--l1-w", type=float, default=5.0,
                   help="box head: weight on the normalized-coord L1 term.")
    p.add_argument("--giou-w", type=float, default=2.0,
                   help="box head: weight on the (1-GIoU) term. GIoU not plain "
                        "IoU: IoU has zero gradient for non-overlapping boxes, "
                        "which is the normal state early in training.")
    p.add_argument("--cls-w", type=float, default=1.0,
                   help="joint head: weight on the image-level BCE term.")
    p.add_argument("--seg-w", type=float, default=1.0,
                   help="joint head: weight on the pixel SegLoss term. This is THE "
                        "knob of the joint experiment -- sweep it (0 recovers a "
                        "cls-only model that still carries an untrained decoder).")
    p.add_argument("--seg-on-fakes-only", dest="seg_on_fakes_only",
                   action="store_true", default=True,
                   help="joint head (DEFAULT): apply the seg term to FORGED images "
                        "only -- 'classify the real, classify+localize the forged'.")
    p.add_argument("--seg-on-all", dest="seg_on_fakes_only", action="store_false",
                   help="joint head: also supervise the map on genuine pages "
                        "(all-zero masks). Teaches the map to stay silent on reals, "
                        "which is what suppresses localization false alarms.")
    p.add_argument("--pos-weight", type=float, default=0.0,
                   help="seg/joint: pos_weight on the pixel BCE. 0 = off. A "
                        "single-field edit is ~0.05%% of the pixels in a batch, so "
                        "raise this (tens-to-hundreds) if the map collapses to zero.")
    p.add_argument("--drop-reals", action="store_true",
                   help="train on FORGED images only (localization-expert arm: a "
                        "separate cls model gates, so the seg model never sees a "
                        "genuine page). unpaired + whole-image only; forces "
                        "--select dice since val AUC is undefined on one class.")
    p.add_argument("--select", choices=["auc", "dice", "iou"], default="auc",
                   help="metric that picks best.pth. auc = val image-level AUC "
                        "(default). dice = val mean soft-Dice on forged images "
                        "(seg/joint). iou = val mean box IoU on forged images "
                        "(box head). Use dice/iou for localization-first "
                        "selection or with --drop-reals.")
    p.add_argument("--edit-type", choices=["single", "multi", "both"], default="single")
    p.add_argument("--limit", type=int, default=None, help="cap training PAIRS (scaling study)")
    p.add_argument("--backbone", default="efficientnet_b0")
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--tile", type=int, default=0,
                   help="TILE size in NATIVE pixels (DTD-style). 0 = whole-image "
                        "resize (legacy). >0 cuts each scan into TILExTILE tiles "
                        "at native res, each resized to --img-size for the "
                        "backbone; image score = max over tiles. Set --tile 512 "
                        "--img-size 512 to feed tiles at native res (like DTD).")
    p.add_argument("--resize-mode", choices=["squash", "letterbox"], default="squash",
                   help="whole-image (--tile 0) only. squash: T.Resize to a square "
                        "(legacy, distorts aspect). letterbox: aspect-preserving "
                        "long-side resize + white pad. Ignored when tiling.")
    p.add_argument("--neg-ratio", type=float, default=1.0,
                   help="tiled train: #negative (pristine) tiles kept per positive "
                        "(tampered) tile. Balances the tile-level set.")
    p.add_argument("--min-tile-px", type=int, default=64,
                   help="tiled train: min tampered pixels for a tile to count as "
                        "positive (smaller overlaps are treated as negative).")
    p.add_argument("--epochs", type=int, default=20,
                   help="max epochs (upper bound; early stopping may halt sooner)")
    p.add_argument("--patience", type=int, default=0,
                   help="early stopping: stop if val AUC hasn't improved by "
                        ">--min-delta for this many consecutive epochs. 0 = off "
                        "(run all --epochs). LR still cosine-annealed over --epochs.")
    p.add_argument("--min-delta", type=float, default=1e-4,
                   help="min val-AUC gain to count as an improvement (ignores noise).")
    p.add_argument("--bs", type=int, default=32, help="batch size (effective; paired uses bs/2 pairs)")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--amp", choices=["bf16", "fp16", "none"], default="bf16",
                   help="mixed precision. bf16 (default, used in the paper) has fp32's range "
                        "and needs no loss scaler; fp16 can overflow on this data")
    p.add_argument("--resume", action="store_true",
                   help="continue from <out>/last.pth (written every epoch) if it exists: model, "
                        "optimizer, LR schedule, early-stop state and log. Without it, start fresh")
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="train/runs/exp", help="output dir for ckpt + log")
    p.add_argument("--logger", choices=["none", "tensorboard", "wandb"], default="tensorboard",
                   help="live metrics: tensorboard (local, no account) or wandb (cloud). "
                        "Per-step train loss + per-epoch val AUC. Falls back to none if unavailable.")
    p.add_argument("--log-every", type=int, default=20, help="log train loss every N steps")
    p.add_argument("--project", default="doctwin", help="wandb project name")
    args = p.parse_args()

    if args.drop_reals and args.select == "auc":


        loc = "iou" if args.head == "box" else "dice"
        print(f"[cfg] --drop-reals: val AUC is not a meaningful selection signal "
              f"for a fakes-only model; forcing --select {loc}.")
        args.select = loc
    if args.head in ("box", "multibox"):
        if args.select == "dice":
            raise SystemExit(f"--head {args.head} has no pixel map; use --select iou.")
        if args.tile > 0:
            raise SystemExit(
                f"--head {args.head} does not support tiling: a per-tile box "
                "regressor would need per-tile GT boxes and a cross-tile merge "
                "policy, neither of which exists. Run whole-image (--tile 0).")
        if args.resize_mode != "squash":
            raise SystemExit(
                f"--head {args.head} requires --resize-mode squash (normalized "
                "box coords are invariant under squash, not letterbox).")
        if args.regime == "paired":
            raise SystemExit(
                f"--head {args.head} has no paired dataset. Use --regime unpaired.")
        if args.head == "box" and args.edit_type != "single":


            print(f"[cfg] ⚠️  --head box with --edit-type {args.edit_type}: the "
                  "single-box target becomes the UNION of the real boxes, which "
                  "on this corpus inflates target area ~11x and caps pixel-IoU at "
                  "a median of 0.09. Use --head multibox for multi, or "
                  "--edit-type single for a fair box-vs-mask comparison.")
    elif args.select == "iou":
        raise SystemExit("--select iou is for --head box|multibox; "
                         "use dice for seg/joint.")
    if args.select == "dice" and args.head == "cls":
        raise SystemExit("--select dice needs a mask head (--head seg|joint).")
    if args.select == "dice" and args.tile > 0:


        raise SystemExit(
            "--select dice is not supported with --tile > 0 (tiled val computes "
            "image-level AUC only, no masks). Use --select auc, or run this arm "
            "whole-image.")

    set_seed(args.seed)
    device = f"cuda:{args.gpu}" if args.gpu >= 0 and torch.cuda.is_available() else "cpu"
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    json.dump(vars(args), open(out / "config.json", "w"), indent=2)


    seg = needs_masks(args.head)
    tiled = args.tile > 0
    train_ds, train_loader = make_train_loader(args)


    if tiled:
        val_ds = ValTiledDataset(args.val_json, data_root=args.data_root,
                                 edit_type=args.edit_type, tile=args.tile,
                                 img_size=args.img_size, limit=None,
                                 min_px=args.min_tile_px, seed=args.seed)
    elif args.head in ("box", "multibox"):


        _VB = UnpairedMultiBoxDataset if args.head == "multibox" else UnpairedBoxDataset
        _vkw = dict(max_boxes=args.max_boxes) if args.head == "multibox" else {}
        val_ds = _VB(args.val_json, data_root=args.data_root,
                     edit_type=args.edit_type, img_size=args.img_size,
                     train=False, limit=None, resize_mode=args.resize_mode, **_vkw)
    else:
        ValDS = UnpairedSegDataset if seg else UnpairedDataset
        val_ds = ValDS(args.val_json, data_root=args.data_root,
                       edit_type=args.edit_type, img_size=args.img_size,
                       train=False, limit=None, resize_mode=args.resize_mode)
    val_loader = DataLoader(val_ds, batch_size=args.bs, shuffle=False,
                            num_workers=args.workers, pin_memory=True)
    n_val = val_ds.n_images if tiled else len(val_ds)
    print(f"[{args.head}/{args.regime}/{args.edit_type}] train items/pairs={len(train_ds)} "
          f"(limit={args.limit}, tile={args.tile}) | val images={n_val}"
          + (f" ({len(val_ds)} tiles)" if tiled else ""))


    if args.head == "multibox":
        model = DocTwinMultiBoxer(args.backbone, num_slots=args.max_boxes).to(device)
        criterion = MultiBoxLoss(cls_w=args.cls_w, l1_w=args.l1_w,
                                 giou_w=args.giou_w, obj_w=args.obj_w).to(device)
    elif args.head == "box":
        model = DocTwinBoxer(args.backbone).to(device)
        criterion = BoxLoss(cls_w=args.cls_w, l1_w=args.l1_w,
                            giou_w=args.giou_w).to(device)
    elif args.head == "joint":
        model = DocTwinJoint(args.backbone).to(device)
        criterion = JointLoss(cls_w=args.cls_w, seg_w=args.seg_w,
                              fakes_only=args.seg_on_fakes_only,
                              pos_weight=args.pos_weight).to(device)
    elif args.head == "seg":
        model = DocTwinSegmenter(args.backbone).to(device)
        criterion = SegLoss(pos_weight=args.pos_weight).to(device)
    else:
        model = DocTwinClassifier(args.backbone).to(device)
        criterion = nn.BCEWithLogitsLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(args.amp)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp == "fp16")
    n_skipped = 0
    bad_run = 0

    logger = LiveLogger(args.logger, out, Path(args.out).name, vars(args), args.project)

    best_sel, best_auc, best_dice, best_ep = -1.0, float("nan"), float("nan"), -1
    since_improve = 0
    stopped_early = False
    log = []
    gstep = 0
    start_ep = 0
    last_path = out / "last.pth"
    if args.resume and last_path.is_file():
        ck = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
        best_sel, best_auc, best_dice, best_ep = ck["best"]
        since_improve, log, n_skipped, gstep = ck["since_improve"], ck["log"], ck["n_skipped"], ck["gstep"]
        start_ep = ck["epoch"] + 1
        print(f"[resume] from {last_path}: continuing at ep{start_ep} "
              f"(best {args.select}={best_sel:.4f} @ ep{best_ep})")
    elif args.resume:
        print(f"[resume] no {last_path} yet — starting fresh")
    for ep in range(start_ep, args.epochs):
        model.train()
        t0 = time.time()
        losses = []
        pbar = tqdm(train_loader, desc=f"ep{ep} [{args.head}/{args.regime}]", leave=False)
        for batch in pbar:
            parts = {}
            if args.head == "multibox":
                imgs, gt_boxes, n_boxes, labels = batch
                imgs, gt_boxes = imgs.to(device), gt_boxes.to(device)
                labels = labels.float().to(device)
            elif args.head == "box":
                imgs, gt_boxes, labels = batch
                imgs, gt_boxes = imgs.to(device), gt_boxes.to(device)
                labels = labels.float().to(device)
            elif args.head == "joint":
                imgs, masks, labels = batch
                imgs, masks = imgs.to(device), masks.to(device)
                labels = labels.float().to(device)
            elif seg:
                imgs, masks, _ = batch
                imgs, masks = imgs.to(device), masks.to(device)
            else:
                imgs, labels = batch
                imgs, labels = imgs.to(device), labels.float().to(device)
            opt.zero_grad()
            with torch.amp.autocast("cuda", dtype=amp_dtype or torch.float16,
                                    enabled=amp_dtype is not None):
                if args.head == "multibox":
                    cls_logits, boxes, obj = model(imgs)
                    loss, l_cls, l_box, l_obj = criterion(
                        cls_logits, boxes, obj, labels, gt_boxes, n_boxes)
                    parts = {"train/loss_cls": l_cls.item(),
                             "train/loss_box": l_box.item(),
                             "train/loss_obj": l_obj.item()}
                elif args.head == "box":
                    cls_logits, boxes = model(imgs)
                    loss, l_cls, l_box = criterion(cls_logits, boxes, labels, gt_boxes)
                    parts = {"train/loss_cls": l_cls.item(),
                             "train/loss_box": l_box.item()}
                elif args.head == "joint":
                    cls_logits, seg_logits = model(imgs)
                    loss, l_cls, l_seg = criterion(cls_logits, seg_logits, labels, masks)
                    parts = {"train/loss_cls": l_cls.item(),
                             "train/loss_seg": l_seg.item()}
                else:
                    logits = model(imgs)
                    loss = criterion(logits, masks if seg else labels)
            if not torch.isfinite(loss):


                n_skipped += 1
                bad_run += 1
                if bad_run >= 50:
                    raise SystemExit(f"50 non-finite losses in a row at ep{ep} — diverged. "
                                     f"best.pth (ep{best_ep}) is intact.")
                continue
            bad_run = 0
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
            losses.append(loss.item())
            gstep += 1
            if gstep % args.log_every == 0:
                pbar.set_postfix(loss=f"{loss.item():.4f}")
                logger.log({"train/loss": loss.item(),
                            "train/lr": sched.get_last_lr()[0], **parts}, gstep)
        sched.step()

        dice = float("nan")
        if tiled:
            auc = evaluate_auc_tiled(model, val_loader, val_ds.n_images,
                                     val_ds.image_labels, device, head=args.head)
        else:
            auc, dice = evaluate_auc(model, val_loader, device, head=args.head)

        loc_key = "val_iou" if args.head in ("box", "multibox") else "val_dice"
        if n_skipped:
            print(f"  ⚠️  {n_skipped} non-finite-loss step(s) skipped so far")
        nonfinite = [k for k, v in model.state_dict().items()
                     if v.is_floating_point() and not torch.isfinite(v).all()]
        if nonfinite:
            json.dump(log, open(out / "log.json", "w"), indent=2)
            raise SystemExit(f"non-finite weights/BN stats after ep{ep} ({nonfinite[:3]} …). "
                             f"best.pth (ep{best_ep}) is intact.")
        rec = {"epoch": ep, "train_loss": float(np.mean(losses)) if losses else float("nan"),
               "skipped_steps": n_skipped,
               "val_auc": auc, loc_key: dice, "sec": round(time.time() - t0, 1)}
        log.append(rec)
        logger.log({"val/auc": auc, f"val/{loc_key[4:]}": dice,
                    "train/epoch_loss": rec["train_loss"]}, gstep)
        print(f"  ep{ep}: loss={rec['train_loss']:.4f} val_auc={auc:.4f}"
              + (f" {loc_key}={dice:.4f}" if dice == dice else "")
              + f" ({rec['sec']}s)")


        sel = dice if args.select in ("dice", "iou") else auc
        improved = sel == sel and sel > best_sel + args.min_delta
        if improved:
            best_sel, best_auc, best_dice, best_ep = sel, auc, dice, ep
            since_improve = 0
            torch.save({"model": model.state_dict(), "args": vars(args),
                        "epoch": ep, "val_auc": auc, loc_key: dice}, out / "best.pth")
        else:
            since_improve += 1
        json.dump(log, open(out / "log.json", "w"), indent=2)


        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "scaler": scaler.state_dict(), "epoch": ep,
                    "best": (best_sel, best_auc, best_dice, best_ep),
                    "since_improve": since_improve, "log": log, "n_skipped": n_skipped,
                    "gstep": gstep, "args": vars(args)}, out / "last.pth.tmp")
        (out / "last.pth.tmp").replace(last_path)

        if args.patience > 0 and since_improve >= args.patience:
            stopped_early = True
            print(f"  early stop @ ep{ep}: no val-{args.select} gain >{args.min_delta} "
                  f"for {args.patience} epochs (best {best_sel:.4f} @ ep{best_ep})")
            break

    logger.log({"val/best_auc": best_auc}, gstep)
    logger.close()
    tag = "STOPPED EARLY" if stopped_early else "DONE"
    _loc_name = "iou" if args.head in ("box", "multibox") else "dice"
    print(f"{tag}. best val {args.select}={best_sel:.4f} @ ep{best_ep} "
          f"(auc={best_auc:.4f} {_loc_name}={best_dice:.4f}) -> {out/'best.pth'}")


if __name__ == "__main__":
    main()
