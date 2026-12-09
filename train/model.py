"""DocTwin-Det models: a timm backbone (EfficientNet-B0 in the paper) with a detection
head, a segmentation decoder, or both (`DocTwinJoint`, used in the paper).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


class DocTwinClassifier(nn.Module):
    def __init__(self, backbone="efficientnet_b0", pretrained=True, drop_rate=0.2):
        super().__init__()

        self.backbone = timm.create_model(
            backbone, pretrained=pretrained, num_classes=0, drop_rate=drop_rate)
        feat_dim = self.backbone.num_features
        self.head = nn.Linear(feat_dim, 1)

    def forward(self, x):
        feats = self.backbone(x)
        return self.head(feats).squeeze(-1)

    @torch.no_grad()
    def score(self, x):
        """P(fake) for eval — matches the baselines' 'score' field."""
        return torch.sigmoid(self.forward(x))


class FPNDecoder(nn.Module):
    """Light top-down FPN over multi-scale backbone features -> 1-channel map."""

    def __init__(self, in_dims, dim=128):
        super().__init__()
        self.laterals = nn.ModuleList([nn.Conv2d(c, dim, 1) for c in in_dims])
        self.smooth = nn.ModuleList(
            [nn.Conv2d(dim, dim, 3, padding=1) for _ in in_dims])
        self.head = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1), nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True), nn.Conv2d(dim, 1, 1))

    def forward(self, feats):


        feats = feats[::-1]
        laterals = self.laterals[::-1]
        smooth = self.smooth[::-1]
        x = laterals[0](feats[0])
        for lat, sm, f in zip(laterals[1:], smooth[1:], feats[1:]):
            x = F.interpolate(x, size=f.shape[2:], mode="bilinear",
                              align_corners=False)
            x = sm(x + lat(f))
        return self.head(x)


class DocTwinSegmenter(nn.Module):
    """Backbone + FPN seg head. Dense tamper map; image score = pooled map."""

    def __init__(self, backbone="efficientnet_b0", pretrained=True, dec_dim=128):
        super().__init__()
        self.backbone = timm.create_model(
            backbone, pretrained=pretrained, features_only=True)
        in_dims = [f["num_chs"] for f in self.backbone.feature_info]
        self.decoder = FPNDecoder(in_dims, dim=dec_dim)

    def forward(self, x):
        feats = self.backbone(x)
        logits = self.decoder(feats)
        return F.interpolate(logits, size=x.shape[2:], mode="bilinear",
                             align_corners=False)

    @torch.no_grad()
    def score(self, x):
        """Image-level P(fake) = max tamper-prob over the map."""
        prob = torch.sigmoid(self.forward(x))
        return prob.flatten(1).max(dim=1).values


class DocTwinJoint(nn.Module):
    """One backbone, TWO heads: image-level cls logit + dense tamper map."""

    def __init__(self, backbone="efficientnet_b0", pretrained=True, dec_dim=128,
                 drop_rate=0.2):
        super().__init__()
        self.backbone = timm.create_model(
            backbone, pretrained=pretrained, features_only=True)
        in_dims = [f["num_chs"] for f in self.backbone.feature_info]
        self.decoder = FPNDecoder(in_dims, dim=dec_dim)
        self.drop = nn.Dropout(drop_rate)
        self.cls_head = nn.Linear(in_dims[-1], 1)

    def forward(self, x):
        feats = self.backbone(x)
        seg = F.interpolate(self.decoder(feats), size=x.shape[2:],
                            mode="bilinear", align_corners=False)
        pooled = F.adaptive_avg_pool2d(feats[-1], 1).flatten(1)
        cls = self.cls_head(self.drop(pooled)).squeeze(-1)
        return cls, seg

    @torch.no_grad()
    def score(self, x):
        """P(fake) from the cls head (NOT max-over-map) -- comparable to cls runs."""
        return torch.sigmoid(self.forward(x)[0])

    @torch.no_grad()
    def score_seg(self, x):
        """P(fake) the seg way (max over map), for the head-agreement analysis."""
        return torch.sigmoid(self.forward(x)[1]).flatten(1).max(dim=1).values


class DocTwinBoxer(nn.Module):
    """cls logit + ONE normalized bbox: 5 supervision targets per sample."""

    def __init__(self, backbone="efficientnet_b0", pretrained=True,
                 drop_rate=0.2, box_dim=64, box_pool=8, box_hidden=256):
        super().__init__()
        self.backbone = timm.create_model(
            backbone, pretrained=pretrained, features_only=True)
        chs = [f["num_chs"] for f in self.backbone.feature_info]
        self.drop = nn.Dropout(drop_rate)
        self.cls_head = nn.Linear(chs[-1], 1)
        self._bi = -2 if len(chs) >= 2 else -1
        self.box_pool = box_pool
        self.box_reduce = nn.Sequential(
            nn.Conv2d(chs[self._bi], box_dim, 3, padding=1),
            nn.BatchNorm2d(box_dim), nn.ReLU(inplace=True),
        )
        self.box_mlp = nn.Sequential(
            nn.Linear(box_dim * box_pool * box_pool, box_hidden),
            nn.ReLU(inplace=True), nn.Linear(box_hidden, 4),
        )

    def forward(self, x):
        feats = self.backbone(x)
        pooled = F.adaptive_avg_pool2d(feats[-1], 1).flatten(1)
        cls = self.cls_head(self.drop(pooled)).squeeze(-1)
        b = self.box_reduce(feats[self._bi])
        b = F.adaptive_avg_pool2d(b, self.box_pool).flatten(1)
        box = torch.sigmoid(self.box_mlp(b))
        return cls, box

    @torch.no_grad()
    def score(self, x):
        """P(fake) from the cls head -- comparable to DocTwinClassifier."""
        return torch.sigmoid(self.forward(x)[0])


class DocTwinMultiBoxer(nn.Module):
    """cls logit + K box SLOTS, each with its own objectness logit (DETR-lite)."""

    def __init__(self, backbone="efficientnet_b0", pretrained=True, num_slots=12,
                 drop_rate=0.2, box_dim=64, box_pool=8, box_hidden=256):
        super().__init__()
        self.backbone = timm.create_model(
            backbone, pretrained=pretrained, features_only=True)
        chs = [f["num_chs"] for f in self.backbone.feature_info]
        self.num_slots = num_slots
        self.drop = nn.Dropout(drop_rate)
        self.cls_head = nn.Linear(chs[-1], 1)
        self._bi = -2 if len(chs) >= 2 else -1
        self.box_pool = box_pool
        self.box_reduce = nn.Sequential(
            nn.Conv2d(chs[self._bi], box_dim, 3, padding=1),
            nn.BatchNorm2d(box_dim), nn.ReLU(inplace=True),
        )
        self.box_mlp = nn.Sequential(
            nn.Linear(box_dim * box_pool * box_pool, box_hidden),
            nn.ReLU(inplace=True), nn.Linear(box_hidden, num_slots * 5),
        )

    def forward(self, x):
        feats = self.backbone(x)
        pooled = F.adaptive_avg_pool2d(feats[-1], 1).flatten(1)
        cls = self.cls_head(self.drop(pooled)).squeeze(-1)
        b = self.box_reduce(feats[self._bi])
        b = F.adaptive_avg_pool2d(b, self.box_pool).flatten(1)
        out = self.box_mlp(b).view(-1, self.num_slots, 5)
        boxes = torch.sigmoid(out[..., :4])
        obj = out[..., 4]
        return cls, boxes, obj

    @torch.no_grad()
    def score(self, x):
        """P(fake) from the cls head -- comparable to DocTwinClassifier."""
        return torch.sigmoid(self.forward(x)[0])


class MultiBoxLoss(nn.Module):
    """Hungarian-matched set loss over K slots."""

    def __init__(self, cls_w=1.0, l1_w=5.0, giou_w=2.0, obj_w=1.0):
        super().__init__()
        self.cls_w, self.l1_w, self.giou_w, self.obj_w = cls_w, l1_w, giou_w, obj_w
        self.cls = nn.BCEWithLogitsLoss()

    @torch.no_grad()
    def _match(self, pred, gt):
        """Hungarian assignment for ONE sample. pred (K,4), gt (G,4) -> (pi, gi)."""
        from scipy.optimize import linear_sum_assignment
        K, G = pred.shape[0], gt.shape[0]
        p = pred.unsqueeze(1).expand(K, G, 4).reshape(-1, 4)
        t = gt.unsqueeze(0).expand(K, G, 4).reshape(-1, 4)
        l1 = (p - t).abs().sum(-1)
        _, giou = box_iou_giou(p, t)
        cost = (self.l1_w * l1 + self.giou_w * (1 - giou)).view(K, G)
        pi, gi = linear_sum_assignment(cost.float().cpu().numpy())
        return list(pi), list(gi)

    def forward(self, cls_logits, boxes, obj_logits, labels, gt_boxes, gt_counts):
        """gt_boxes (B,M,4) zero-padded, gt_counts (B,) real box count per sample."""
        l_cls = self.cls(cls_logits, labels.float())
        B, K, _ = boxes.shape
        obj_tgt = torch.zeros_like(obj_logits)
        box_terms = []
        for i in range(B):
            n = int(gt_counts[i].item())
            if labels[i] <= 0.5 or n == 0:
                continue
            gt = gt_boxes[i, :n].float()
            pi, gi = self._match(boxes[i].detach().float(), gt)
            obj_tgt[i, pi] = 1.0
            p, t = boxes[i][pi].float(), gt[gi]
            l1 = (p - t).abs().sum(-1).mean()
            _, giou = box_iou_giou(p, t)
            box_terms.append(self.l1_w * l1 + self.giou_w * (1 - giou).mean())
        l_box = (torch.stack(box_terms).mean() if box_terms
                 else boxes.sum() * 0.0)
        l_obj = F.binary_cross_entropy_with_logits(obj_logits, obj_tgt)
        total = self.cls_w * l_cls + l_box + self.obj_w * l_obj
        return total, l_cls.detach(), l_box.detach(), l_obj.detach()


def _cxcywh_to_xyxy(b):
    cx, cy, w, h = b.unbind(-1)
    return torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dim=-1)


def box_iou_giou(pred, target, eps=1e-7):
    """IoU and GIoU between two (...,4) cxcywh box tensors. Returns (iou, giou)."""
    p, t = _cxcywh_to_xyxy(pred), _cxcywh_to_xyxy(target)
    lt = torch.max(p[..., :2], t[..., :2])
    rb = torch.min(p[..., 2:], t[..., 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[..., 0] * wh[..., 1]
    ap = (p[..., 2] - p[..., 0]).clamp(min=0) * (p[..., 3] - p[..., 1]).clamp(min=0)
    at = (t[..., 2] - t[..., 0]).clamp(min=0) * (t[..., 3] - t[..., 1]).clamp(min=0)
    union = ap + at - inter
    iou = inter / (union + eps)
    lt_c = torch.min(p[..., :2], t[..., :2])
    rb_c = torch.max(p[..., 2:], t[..., 2:])
    whc = (rb_c - lt_c).clamp(min=0)
    area_c = whc[..., 0] * whc[..., 1]
    return iou, iou - (area_c - union) / (area_c + eps)


class BoxLoss(nn.Module):
    """cls_w*BCE(label) + on FAKES ONLY: l1_w*L1(box) + giou_w*(1-GIoU)."""

    def __init__(self, cls_w=1.0, l1_w=5.0, giou_w=2.0):
        super().__init__()
        self.cls_w, self.l1_w, self.giou_w = cls_w, l1_w, giou_w
        self.cls = nn.BCEWithLogitsLoss()

    def forward(self, cls_logits, boxes, labels, gt_boxes):
        l_cls = self.cls(cls_logits, labels.float())
        keep = labels > 0.5
        if keep.any():
            p, t = boxes[keep].float(), gt_boxes[keep].float()
            l1 = F.l1_loss(p, t)
            _, giou = box_iou_giou(p, t)
            l_box = self.l1_w * l1 + self.giou_w * (1 - giou).mean()
        else:
            l_box = boxes.sum() * 0.0
        return self.cls_w * l_cls + l_box, l_cls.detach(), l_box.detach()


def dice_loss(logits, target, eps=1.0):
    """Soft Dice on sigmoid(logits) vs binary target, mean over batch."""
    prob = torch.sigmoid(logits.float()).flatten(1)
    t = target.flatten(1).float()
    inter = (prob * t).sum(1)
    return 1 - ((2 * inter + eps) / (prob.sum(1) + t.sum(1) + eps)).mean()


class SegLoss(nn.Module):
    """BCE + Dice on the pixel map. BCE handles the real images (all-zero masks) gracefully; Dice keeps the tiny tampered regions from being drowned by the background class imbalance."""

    def __init__(self, bce_w=1.0, dice_w=1.0, pos_weight=0.0):
        super().__init__()
        self.bce_w, self.dice_w = bce_w, dice_w

        if pos_weight and pos_weight > 0:
            self.register_buffer("pos_weight", torch.tensor(float(pos_weight)))
        else:
            self.pos_weight = None

    def forward(self, logits, mask):
        bce = F.binary_cross_entropy_with_logits(
            logits, mask.float(), pos_weight=self.pos_weight)
        return self.bce_w * bce + self.dice_w * dice_loss(logits, mask)


class JointLoss(nn.Module):
    """L = cls_w * BCE(cls) + seg_w * SegLoss(map), the seg term optionally restricted to FORGED images only."""

    def __init__(self, cls_w=1.0, seg_w=1.0, fakes_only=True,
                 bce_w=1.0, dice_w=1.0, pos_weight=0.0):
        super().__init__()
        self.cls_w, self.seg_w, self.fakes_only = cls_w, seg_w, fakes_only
        self.seg = SegLoss(bce_w=bce_w, dice_w=dice_w, pos_weight=pos_weight)
        self.cls = nn.BCEWithLogitsLoss()

    def forward(self, cls_logits, seg_logits, labels, masks):
        l_cls = self.cls(cls_logits, labels.float())
        if self.fakes_only:
            keep = labels > 0.5
            if keep.any():
                l_seg = self.seg(seg_logits[keep], masks[keep])
            else:
                l_seg = seg_logits.sum() * 0.0
        else:
            l_seg = self.seg(seg_logits, masks)
        total = self.cls_w * l_cls + self.seg_w * l_seg

        return total, l_cls.detach(), l_seg.detach()
