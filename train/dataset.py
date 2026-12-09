"""Training datasets: twin pairs (a forgery and its genuine twin) or independent samples,
with masks for the segmentation head.
"""
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
import torchvision.transforms as T


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def letterbox_resize(img, size, fill=(255, 255, 255), resample=Image.BILINEAR):
    """Aspect-preserving resize: scale the long side to `size`, then pad (white for RGB, 0 for masks) to a `size`x`size` square. Returns (canvas, scale, pad_x, pad_y) so callers can map coordinates (GT bboxes / masks) into the same frame."""
    W, H = img.size
    scale = size / max(W, H)
    nw, nh = max(1, round(W * scale)), max(1, round(H * scale))
    resized = img.resize((nw, nh), resample)
    canvas = Image.new(img.mode, (size, size), fill)
    pad_x, pad_y = (size - nw) // 2, (size - nh) // 2
    canvas.paste(resized, (pad_x, pad_y))
    return canvas, scale, pad_x, pad_y


class _Letterbox:
    """Callable torchvision-style transform wrapping letterbox_resize (RGB)."""

    def __init__(self, size):
        self.size = size

    def __call__(self, img):
        return letterbox_resize(img, self.size)[0]


def build_transform(img_size: int, train: bool, resize_mode="squash"):
    """Resize + normalize. Light aug for train (flips only — tampering is orientation-agnostic; avoid color jitter that could mask edit artifacts)."""
    aug = []
    if train:
        aug = [T.RandomHorizontalFlip(0.5), T.RandomVerticalFlip(0.1)]
    resize = _Letterbox(img_size) if resize_mode == "letterbox" \
        else T.Resize((img_size, img_size))
    return T.Compose([
        resize,
        *aug,
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def _load_manifest(manifest_path, edit_type, limit=None):
    """Return list of pair dicts that have the requested fake type available."""
    manifest = json.load(open(manifest_path))
    types = ["single", "multi"] if edit_type == "both" else [edit_type]

    pairs = []
    for m in manifest:
        avail = [t for t in types if m.get(f"fake_{t}")]
        if avail:
            pairs.append(m)
    pairs.sort(key=lambda m: m["id"])
    if limit is not None:
        pairs = pairs[:limit]
    return pairs, types


class UnpairedDataset(Dataset):
    """Flat (image, label) dataset — real and fake as independent samples."""

    def __init__(self, manifest_path, data_root, edit_type="single",
                 img_size=224, train=True, limit=None, resize_mode="squash"):
        self.data_root = Path(data_root)
        self.tf = build_transform(img_size, train, resize_mode)
        pairs, types = _load_manifest(manifest_path, edit_type, limit)

        self.items = []
        seen_real = set()
        for m in pairs:
            if m["real"] not in seen_real:
                self.items.append((m["real"], 0))
                seen_real.add(m["real"])
            for t in types:
                fk = m.get(f"fake_{t}")
                if fk:
                    self.items.append((fk["path"], 1))
        random.shuffle(self.items)

    def __len__(self):
        return len(self.items)

    def _load(self, rel_path):
        img = Image.open(self.data_root / rel_path).convert("RGB")
        return self.tf(img)

    def __getitem__(self, idx):
        rel, label = self.items[idx]
        return self._load(rel), label


class PairedDataset(Dataset):
    """Twin-pair dataset — item i is one (real, fake) pair."""

    def __init__(self, manifest_path, data_root, edit_type="single",
                 img_size=224, train=True, limit=None, resize_mode="squash"):
        self.data_root = Path(data_root)
        self.tf = build_transform(img_size, train, resize_mode)
        pairs, types = _load_manifest(manifest_path, edit_type, limit)

        self.pairs = []
        for m in pairs:
            for t in types:
                if m.get(f"fake_{t}"):
                    self.pairs.append((m["real"], m[f"fake_{t}"]["path"]))

    def __len__(self):
        return len(self.pairs)

    def _load(self, rel_path):
        img = Image.open(self.data_root / rel_path).convert("RGB")
        return self.tf(img)

    def __getitem__(self, idx):
        real_rel, fake_rel = self.pairs[idx]
        return self._load(real_rel), self._load(fake_rel)


def paired_collate(batch):
    """Interleave (real, fake) pairs into one (2B, ...) batch + labels."""
    reals = torch.stack([b[0] for b in batch])
    fakes = torch.stack([b[1] for b in batch])
    imgs = torch.cat([reals, fakes], dim=0)
    labels = torch.cat([torch.zeros(len(reals)), torch.ones(len(fakes))]).long()
    return imgs, labels


def _bbox_mask(bboxes, size_wh):
    """Binary PIL mask (mode L, 0/255) from [x,y,w,h] boxes at original size."""
    W, H = size_wh
    m = Image.new("L", (W, H), 0)
    from PIL import ImageDraw
    draw = ImageDraw.Draw(m)
    for x, y, w, h in bboxes:
        draw.rectangle([x, y, x + w - 1, y + h - 1], fill=255)
    return m


def _union_box_norm(bboxes, size_wh):
    """UNION of [x,y,w,h] boxes -> (cx,cy,w,h) normalized to [0,1] by W,H."""
    W, H = size_wh
    if not bboxes:
        return [0.0, 0.0, 0.0, 0.0]
    x0 = min(b[0] for b in bboxes)
    y0 = min(b[1] for b in bboxes)
    x1 = max(b[0] + b[2] for b in bboxes)
    y1 = max(b[1] + b[3] for b in bboxes)
    cx, cy = (x0 + x1) / 2 / W, (y0 + y1) / 2 / H
    bw, bh = (x1 - x0) / W, (y1 - y0) / H
    clamp = lambda v: float(min(max(v, 0.0), 1.0))
    return [clamp(cx), clamp(cy), clamp(bw), clamp(bh)]


class _SegBase(Dataset):
    """Shared image+mask loading/aug for the seg datasets."""

    def __init__(self, data_root, img_size, train, resize_mode="squash"):
        self.data_root = Path(data_root)
        self.img_size = img_size
        self.train = train
        self.resize_mode = resize_mode
        self.norm = T.Normalize(IMAGENET_MEAN, IMAGENET_STD)

    def _load_pair(self, rel_path, bboxes):
        img = Image.open(self.data_root / rel_path).convert("RGB")
        mask = _bbox_mask(bboxes, img.size)
        if self.resize_mode == "letterbox":


            img, _, _, _ = letterbox_resize(img, self.img_size)
            mask, _, _, _ = letterbox_resize(mask, self.img_size, fill=0,
                                             resample=Image.NEAREST)
        else:
            img = img.resize((self.img_size, self.img_size), Image.BILINEAR)
            mask = mask.resize((self.img_size, self.img_size), Image.NEAREST)
        if self.train:
            if random.random() < 0.5:
                img = img.transpose(Image.FLIP_LEFT_RIGHT)
                mask = mask.transpose(Image.FLIP_LEFT_RIGHT)
            if random.random() < 0.1:
                img = img.transpose(Image.FLIP_TOP_BOTTOM)
                mask = mask.transpose(Image.FLIP_TOP_BOTTOM)
        img_t = self.norm(T.functional.to_tensor(img))
        mask_t = (T.functional.to_tensor(mask) > 0.5).float()
        return img_t, mask_t


def _boxes_norm(bboxes, size_wh):
    """ALL [x,y,w,h] boxes -> list of (cx,cy,w,h) normalized to [0,1]. No union, so multi-field edits keep their individual regions (cf. _union_box_norm, whose union caps multi pixel-IoU at a median of 0.09 on this corpus)."""
    W, H = size_wh
    out = []
    clamp = lambda v: float(min(max(v, 0.0), 1.0))
    for x, y, w, h in bboxes:
        out.append([clamp((x + w / 2) / W), clamp((y + h / 2) / H),
                    clamp(w / W), clamp(h / H)])
    return out


class UnpairedMultiBoxDataset(Dataset):
    """Flat (image, boxes[M,4], n_boxes, label) for --head multibox."""

    _warned = False

    def __init__(self, manifest_path, data_root, edit_type="single",
                 img_size=224, train=True, limit=None, resize_mode="squash",
                 drop_reals=False, max_boxes=12):
        if resize_mode != "squash":
            raise ValueError("UnpairedMultiBoxDataset supports squash only.")
        self.data_root = Path(data_root)
        self.img_size = img_size
        self.train = train
        self.max_boxes = max_boxes
        self.norm = T.Normalize(IMAGENET_MEAN, IMAGENET_STD)
        pairs, types = _load_manifest(manifest_path, edit_type, limit)
        self.items = []
        seen_real = set()
        for m in pairs:
            if not drop_reals and m["real"] not in seen_real:
                self.items.append((m["real"], [], 0))
                seen_real.add(m["real"])
            for t in types:
                fk = m.get(f"fake_{t}")
                if fk:
                    self.items.append((fk["path"], fk.get("tampered_bboxes", []), 1))
        random.shuffle(self.items)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        rel, bboxes, label = self.items[idx]
        img = Image.open(self.data_root / rel).convert("RGB")
        boxes = _boxes_norm(bboxes, img.size)
        if len(boxes) > self.max_boxes:
            if not UnpairedMultiBoxDataset._warned:
                print(f"[data] WARNING: a sample has {len(boxes)} boxes > "
                      f"max_boxes={self.max_boxes}; extra GT boxes are DROPPED "
                      f"(recall will be understated). Raise --max-boxes.")
                UnpairedMultiBoxDataset._warned = True
            boxes = boxes[:self.max_boxes]
        img = img.resize((self.img_size, self.img_size), Image.BILINEAR)
        if self.train:
            if random.random() < 0.5:
                img = img.transpose(Image.FLIP_LEFT_RIGHT)
                for b in boxes:
                    b[0] = 1.0 - b[0]
            if random.random() < 0.1:
                img = img.transpose(Image.FLIP_TOP_BOTTOM)
                for b in boxes:
                    b[1] = 1.0 - b[1]
        padded = torch.zeros(self.max_boxes, 4, dtype=torch.float32)
        if boxes:
            padded[:len(boxes)] = torch.tensor(boxes, dtype=torch.float32)
        img_t = self.norm(T.functional.to_tensor(img))
        return img_t, padded, len(boxes), label


class UnpairedBoxDataset(Dataset):
    """Flat (image, box, label) for the box-regression head (--head box)."""

    def __init__(self, manifest_path, data_root, edit_type="single",
                 img_size=224, train=True, limit=None, resize_mode="squash",
                 drop_reals=False):
        if resize_mode != "squash":
            raise ValueError(
                "UnpairedBoxDataset supports --resize-mode squash only: "
                "normalized box coords are invariant under squash but not under "
                "letterbox (which adds a pad offset).")
        self.data_root = Path(data_root)
        self.img_size = img_size
        self.train = train
        self.norm = T.Normalize(IMAGENET_MEAN, IMAGENET_STD)
        pairs, types = _load_manifest(manifest_path, edit_type, limit)
        self.items = []
        seen_real = set()
        for m in pairs:
            if not drop_reals and m["real"] not in seen_real:
                self.items.append((m["real"], [], 0))
                seen_real.add(m["real"])
            for t in types:
                fk = m.get(f"fake_{t}")
                if fk:
                    self.items.append((fk["path"], fk.get("tampered_bboxes", []), 1))
        random.shuffle(self.items)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        rel, bboxes, label = self.items[idx]
        img = Image.open(self.data_root / rel).convert("RGB")
        box = _union_box_norm(bboxes, img.size)
        img = img.resize((self.img_size, self.img_size), Image.BILINEAR)
        if self.train:


            has_box = box[2] > 0 or box[3] > 0
            if random.random() < 0.5:
                img = img.transpose(Image.FLIP_LEFT_RIGHT)
                if has_box:
                    box[0] = 1.0 - box[0]
            if random.random() < 0.1:
                img = img.transpose(Image.FLIP_TOP_BOTTOM)
                if has_box:
                    box[1] = 1.0 - box[1]
        img_t = self.norm(T.functional.to_tensor(img))
        return img_t, torch.tensor(box, dtype=torch.float32), label


class UnpairedSegDataset(_SegBase):
    """Flat (image, mask, label): real -> zero mask/0, fake -> bbox mask/1."""

    def __init__(self, manifest_path, data_root, edit_type="single",
                 img_size=224, train=True, limit=None, resize_mode="squash",
                 drop_reals=False):
        """drop_reals: emit ONLY forged images. For a localization-only model that never sees a genuine page in training. Note the resulting set has a single class -> val AUC is undefined (NaN) and model selection must use a mask metric instead."""
        super().__init__(data_root, img_size, train, resize_mode)
        pairs, types = _load_manifest(manifest_path, edit_type, limit)
        self.items = []
        seen_real = set()
        for m in pairs:
            if not drop_reals and m["real"] not in seen_real:
                self.items.append((m["real"], [], 0))
                seen_real.add(m["real"])
            for t in types:
                fk = m.get(f"fake_{t}")
                if fk:
                    self.items.append((fk["path"], fk.get("tampered_bboxes", []), 1))
        random.shuffle(self.items)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        rel, bboxes, label = self.items[idx]
        img, mask = self._load_pair(rel, bboxes)
        return img, mask, label


class PairedSegDataset(_SegBase):
    """Twin pairs for the seg model: returns (real_img, zero_mask, fake_img, fake_mask). Collate interleaves like paired_collate."""

    def __init__(self, manifest_path, data_root, edit_type="single",
                 img_size=224, train=True, limit=None, resize_mode="squash"):
        super().__init__(data_root, img_size, train, resize_mode)
        pairs, types = _load_manifest(manifest_path, edit_type, limit)
        self.pairs = []
        for m in pairs:
            for t in types:
                fk = m.get(f"fake_{t}")
                if fk:
                    self.pairs.append((m["real"], fk["path"], fk.get("tampered_bboxes", [])))

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        real_rel, fake_rel, bboxes = self.pairs[idx]
        r_img, r_mask = self._load_pair(real_rel, [])
        f_img, f_mask = self._load_pair(fake_rel, bboxes)
        return r_img, r_mask, f_img, f_mask


def paired_seg_collate(batch):
    """(2B,3,H,W) imgs, (2B,1,H,W) masks, (2B,) labels — reals then fakes."""
    r_imgs = torch.stack([b[0] for b in batch])
    r_masks = torch.stack([b[1] for b in batch])
    f_imgs = torch.stack([b[2] for b in batch])
    f_masks = torch.stack([b[3] for b in batch])
    imgs = torch.cat([r_imgs, f_imgs])
    masks = torch.cat([r_masks, f_masks])
    labels = torch.cat([torch.zeros(len(r_imgs)), torch.ones(len(f_imgs))]).long()
    return imgs, masks, labels


class TestDataset(Dataset):
    """Flat test manifest (eval/test.json): {id, path, label, edit_type, ...}."""

    def __init__(self, test_json, data_root, img_size=224, resize_mode="squash"):
        self.data = json.load(open(test_json))
        self.data_root = Path(data_root)
        self.img_size = img_size
        self.resize_mode = resize_mode
        self.tf = build_transform(img_size, train=False, resize_mode=resize_mode)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        e = self.data[idx]
        img = Image.open(self.data_root / e["path"]).convert("RGB")
        return self.tf(img), idx


from tiling import tile_grid, tile_tampered_px, tile_mask


def _img_size_wh(path):
    """(W, H) from a PNG header without decoding pixels."""
    with Image.open(path) as im:
        return im.size


def _image_tiles(W, H, tile, bboxes, min_px):
    """Split a WxH image's tile grid into (positive, negative) tile origins. Positive = a tile whose tampered-pixel count >= min_px."""
    coords, _ = tile_grid(W, H, tile)
    pos, neg = [], []
    for (tx, ty) in coords:
        if bboxes and tile_tampered_px(tx, ty, tile, bboxes) >= min_px:
            pos.append((tx, ty))
        else:
            neg.append((tx, ty))
    return pos, neg


def _crop_tile(img, tx, ty, tile):
    """Crop a TILE x TILE region at (tx, ty), padding (white) past the edge so boundary tiles are always full-size — matches tile_grid's padded canvas."""
    return img.crop((tx, ty, tx + tile, ty + tile))


class _TiledBase(Dataset):
    """Shared tile plumbing: resolves the (positive/negative) tile inventory over the limited pair set, and loads a single tile (crop -> resize img_size)."""

    def __init__(self, manifest_path, data_root, edit_type, tile, img_size,
                 train, limit, neg_ratio, min_px, seed):
        self.data_root = Path(data_root)
        self.tile = tile
        self.img_size = img_size
        self.train = train
        self.min_px = min_px
        self.norm = T.Normalize(IMAGENET_MEAN, IMAGENET_STD)
        self.pairs, self.types = _load_manifest(manifest_path, edit_type, limit)
        self._rng = random.Random(seed)


    def _load_tile(self, rel_path, tx, ty):
        img = Image.open(self.data_root / rel_path).convert("RGB")
        tile = _crop_tile(img, tx, ty, self.tile)
        if self.img_size != self.tile:
            tile = tile.resize((self.img_size, self.img_size), Image.BILINEAR)
        return tile

    def _load_tile_mask(self, tx, ty, bboxes):
        m = tile_mask(tx, ty, self.tile, bboxes)
        if self.img_size != self.tile:
            m = m.resize((self.img_size, self.img_size), Image.NEAREST)
        return m

    def _finalize_cls(self, tile):
        if self.train:
            if self._rng.random() < 0.5:
                tile = tile.transpose(Image.FLIP_LEFT_RIGHT)
            if self._rng.random() < 0.1:
                tile = tile.transpose(Image.FLIP_TOP_BOTTOM)
        return self.norm(T.functional.to_tensor(tile))

    def _finalize_seg(self, tile, mask):
        if self.train:
            if self._rng.random() < 0.5:
                tile = tile.transpose(Image.FLIP_LEFT_RIGHT)
                mask = mask.transpose(Image.FLIP_LEFT_RIGHT)
            if self._rng.random() < 0.1:
                tile = tile.transpose(Image.FLIP_TOP_BOTTOM)
                mask = mask.transpose(Image.FLIP_TOP_BOTTOM)
        img_t = self.norm(T.functional.to_tensor(tile))
        mask_t = (T.functional.to_tensor(mask) > 0.5).float()
        return img_t, mask_t


class UnpairedTiledDataset(_TiledBase):
    """Flat (tile, label) — positive tiles from fakes vs sampled real tiles."""

    def __init__(self, manifest_path, data_root, edit_type="single", tile=512,
                 img_size=224, train=True, limit=None, neg_ratio=1.0,
                 min_px=64, seed=42):
        super().__init__(manifest_path, data_root, edit_type, tile, img_size,
                         train, limit, neg_ratio, min_px, seed)
        pos, neg_pool = [], []
        seen_real = set()
        for m in self.pairs:
            W, H = _img_size_wh(self.data_root / m["real"])
            if m["real"] not in seen_real:
                _, rneg = _image_tiles(W, H, tile, [], min_px)
                neg_pool.extend((m["real"], tx, ty) for tx, ty in rneg)
                seen_real.add(m["real"])
            for t in self.types:
                fk = m.get(f"fake_{t}")
                if not fk:
                    continue
                bb = fk.get("tampered_bboxes", [])
                fpos, _ = _image_tiles(W, H, tile, bb, min_px)
                pos.extend((fk["path"], tx, ty, bb) for tx, ty in fpos)

        self._rng.shuffle(neg_pool)
        n_neg = int(len(pos) * neg_ratio)
        neg = neg_pool[:n_neg]
        self.items = ([(p, tx, ty, 1) for p, tx, ty, _ in pos]
                      + [(p, tx, ty, 0) for p, tx, ty in neg])
        self._rng.shuffle(self.items)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, tx, ty, label = self.items[idx]
        return self._finalize_cls(self._load_tile(path, tx, ty)), label


class PairedTiledDataset(_TiledBase):
    """Twin tile pairs — each positive fake tile beside the SAME-location real tile (identical except inside the edit). Returns (real_tile, fake_tile)."""

    def __init__(self, manifest_path, data_root, edit_type="single", tile=512,
                 img_size=224, train=True, limit=None, neg_ratio=1.0,
                 min_px=64, seed=42):
        super().__init__(manifest_path, data_root, edit_type, tile, img_size,
                         train, limit, neg_ratio, min_px, seed)
        self.tiles = []
        for m in self.pairs:
            W, H = _img_size_wh(self.data_root / m["real"])
            for t in self.types:
                fk = m.get(f"fake_{t}")
                if not fk:
                    continue
                fpos, _ = _image_tiles(W, H, tile, fk.get("tampered_bboxes", []), min_px)
                self.tiles.extend((m["real"], fk["path"], tx, ty) for tx, ty in fpos)

    def __len__(self):
        return len(self.tiles)

    def __getitem__(self, idx):
        real_path, fake_path, tx, ty = self.tiles[idx]
        return (self._finalize_cls(self._load_tile(real_path, tx, ty)),
                self._finalize_cls(self._load_tile(fake_path, tx, ty)))


class UnpairedSegTiledDataset(_TiledBase):
    """Flat (tile, tile_mask, label) — seg variant of UnpairedTiledDataset."""

    def __init__(self, manifest_path, data_root, edit_type="single", tile=512,
                 img_size=224, train=True, limit=None, neg_ratio=1.0,
                 min_px=64, seed=42):
        super().__init__(manifest_path, data_root, edit_type, tile, img_size,
                         train, limit, neg_ratio, min_px, seed)
        pos, neg_pool = [], []
        seen_real = set()
        for m in self.pairs:
            W, H = _img_size_wh(self.data_root / m["real"])
            if m["real"] not in seen_real:
                _, rneg = _image_tiles(W, H, tile, [], min_px)
                neg_pool.extend((m["real"], tx, ty) for tx, ty in rneg)
                seen_real.add(m["real"])
            for t in self.types:
                fk = m.get(f"fake_{t}")
                if not fk:
                    continue
                bb = fk.get("tampered_bboxes", [])
                fpos, _ = _image_tiles(W, H, tile, bb, min_px)
                pos.extend((fk["path"], tx, ty, bb) for tx, ty in fpos)
        self._rng.shuffle(neg_pool)
        neg = neg_pool[:int(len(pos) * neg_ratio)]
        self.items = ([(p, tx, ty, bb, 1) for p, tx, ty, bb in pos]
                      + [(p, tx, ty, [], 0) for p, tx, ty in neg])
        self._rng.shuffle(self.items)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, tx, ty, bb, label = self.items[idx]
        img_t, mask_t = self._finalize_seg(self._load_tile(path, tx, ty),
                                           self._load_tile_mask(tx, ty, bb))
        return img_t, mask_t, label


class PairedSegTiledDataset(_TiledBase):
    """Twin tile pairs with masks: (real_tile, zero_mask, fake_tile, fake_mask)."""

    def __init__(self, manifest_path, data_root, edit_type="single", tile=512,
                 img_size=224, train=True, limit=None, neg_ratio=1.0,
                 min_px=64, seed=42):
        super().__init__(manifest_path, data_root, edit_type, tile, img_size,
                         train, limit, neg_ratio, min_px, seed)
        self.tiles = []
        for m in self.pairs:
            W, H = _img_size_wh(self.data_root / m["real"])
            for t in self.types:
                fk = m.get(f"fake_{t}")
                if not fk:
                    continue
                bb = fk.get("tampered_bboxes", [])
                fpos, _ = _image_tiles(W, H, tile, bb, min_px)
                self.tiles.extend((m["real"], fk["path"], tx, ty, bb) for tx, ty in fpos)

    def __len__(self):
        return len(self.tiles)

    def __getitem__(self, idx):
        real_path, fake_path, tx, ty, bb = self.tiles[idx]
        r_img, r_mask = self._finalize_seg(self._load_tile(real_path, tx, ty),
                                           self._load_tile_mask(tx, ty, []))
        f_img, f_mask = self._finalize_seg(self._load_tile(fake_path, tx, ty),
                                           self._load_tile_mask(tx, ty, bb))
        return r_img, r_mask, f_img, f_mask


class ValTiledDataset(_TiledBase):
    """Per-tile view of a PAIRED manifest for image-level val AUC under tiling."""

    def __init__(self, manifest_path, data_root, edit_type="single", tile=512,
                 img_size=224, limit=None, min_px=64, seed=42):
        super().__init__(manifest_path, data_root, edit_type, tile, img_size,
                         False, limit, 1.0, min_px, seed)
        self.images = []
        seen_real = set()
        for m in self.pairs:
            if m["real"] not in seen_real:
                self.images.append((m["real"], 0))
                seen_real.add(m["real"])
            for t in self.types:
                fk = m.get(f"fake_{t}")
                if fk:
                    self.images.append((fk["path"], 1))
        self.tiles = []
        for img_idx, (path, label) in enumerate(self.images):
            W, H = _img_size_wh(self.data_root / path)
            coords, _ = tile_grid(W, H, tile)
            self.tiles.extend((path, tx, ty, img_idx, label) for tx, ty in coords)

    @property
    def n_images(self):
        return len(self.images)

    @property
    def image_labels(self):
        return [lbl for _, lbl in self.images]

    def __len__(self):
        return len(self.tiles)

    def __getitem__(self, idx):
        path, tx, ty, img_idx, label = self.tiles[idx]
        return self._finalize_cls(self._load_tile(path, tx, ty)), img_idx, label


class TiledTestDataset(Dataset):
    """Per-tile view of the flat test manifest (eval/test.json) for tiled eval."""

    def __init__(self, test_json, data_root, tile=512, img_size=224, min_px=64):
        self.data = json.load(open(test_json))
        self.data_root = Path(data_root)
        self.tile = tile
        self.img_size = img_size
        self.norm = T.Normalize(IMAGENET_MEAN, IMAGENET_STD)
        self.tiles = []
        self.sizes = []
        for img_idx, e in enumerate(self.data):
            W, H = _img_size_wh(self.data_root / e["path"])
            self.sizes.append((W, H))
            coords, _ = tile_grid(W, H, tile)
            self.tiles.extend((img_idx, tx, ty) for tx, ty in coords)

    def __len__(self):
        return len(self.tiles)

    def __getitem__(self, idx):
        img_idx, tx, ty = self.tiles[idx]
        img = Image.open(self.data_root / self.data[img_idx]["path"]).convert("RGB")
        tile = _crop_tile(img, tx, ty, self.tile)
        if self.img_size != self.tile:
            tile = tile.resize((self.img_size, self.img_size), Image.BILINEAR)
        return self.norm(T.functional.to_tensor(tile)), img_idx, tx, ty
