#!/usr/bin/env python3
"""Stage 6: render forgeries from the frozen plans with one generator.

Writes the forged page, its mask and an OCR read-back verdict per plan, and appends one row
per render to `<fakes>/renders/<shard>.jsonl`. Settings: F1 = `--mode regen --family A`,
F2 = `--mode splice --family A`, F3 = `--mode splice --family B`.

    python3 pipeline/run_edits.py --model flux2-klein --mode splice --family A --ocr tesseract --yes
    python3 pipeline/run_edits.py --model qwen-image-edit --mode splice --family B --ocr tesseract --yes
    python3 pipeline/run_edits.py --model flux2-klein --mode regen --family A --regen-px 1024 --yes
    python3 pipeline/run_edits.py --report
"""

from __future__ import annotations

import argparse
import collections
import difflib
import hashlib
import json
import math
import os
import re
import shutil
import tempfile
import sys
import time
from pathlib import Path

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(it, **kw):
        return it

STAGE = "edits"
STAGE_VERSION = "run_edits.py/1.0"
RENDER_VERSION = "render-v1"


SETTING = {
    ("A", "splice"):  "F2",
    ("A", "regen"):   "F1",
    ("B", "splice"):  "F3",
}


INK_MIN_RATIO = 0.25
EDGE_MIN_RATIO = 0.40
OCR_MIN_RATIO = 0.85
OCR_PAD_PX = 6
DESCENDER_RING_PX = 2
MAX_RETRIES = 3


GENERATORS_DIR = Path(os.environ.get("DOCTWIN_GENERATORS", "generators"))


class Adapter:
    """A generator. Takes a PIL crop, a prompt and a seed; returns a PIL crop the same size."""
    name = "abstract"
    family = "abstract"
    model_id = None


    local_dir = None
    accepts_mask = False
    size_multiple = 16
    params: dict = {}

    def __init__(self, args):
        self.args = args
        self.pipe = None

    @property
    def local_weights(self) -> Path | None:
        """The pre-downloaded weights directory for this adapter, if it is on this host."""
        if getattr(self.args, "no_local_weights", False) or not self.local_dir:
            return None
        d = Path(getattr(self.args, "generators_dir", None) or GENERATORS_DIR) / self.local_dir
        if not d.is_dir():
            return None
        has_index = any((d / f).is_file() for f in
                        ("model_index.json", "config.json", "configuration.json")) \
            or any(d.glob("*.safetensors")) or any(d.glob("*/*.safetensors"))
        return d if has_index else None

    @property
    def load_from(self) -> str:
        """Where the weights are read from. Resolution order, first hit wins:"""
        override = getattr(self.args, "model_path", None)
        if override:
            return override
        local = self.local_weights
        return str(local) if local else self.model_id

    @property
    def loads_locally(self) -> bool:
        """True when `load_from` is a directory on this host, so `from_pretrained` can be told `local_files_only=True` and the load cannot reach the network at all."""
        return bool(self.load_from) and Path(self.load_from).is_dir()

    def hf_kwargs(self) -> dict:
        """`from_pretrained` kwargs that pin the load to disk. Empty when resolving a hub id, because `local_files_only=True` there would fail rather than fall back."""
        return {"local_files_only": True} if self.loads_locally else {}

    def load(self):
        raise NotImplementedError

    def place(self, pipe):
        """Put a diffusers pipeline on the device(s), per `--offload` / `--device-map`."""
        off = getattr(self.args, "offload", "none")
        if getattr(self.args, "device_map", None):
            return
        if off == "model":
            pipe.enable_model_cpu_offload()
        elif off == "sequential":
            pipe.enable_sequential_cpu_offload()
        else:
            pipe.to("cuda")

    def edit(self, crop, prompt, seed, mask=None):
        raise NotImplementedError

    def prompt_for(self, old, new, value_type):
        return (f'Replace the text with: "{new}". '
                f'Match the original font, size, weight, and colour exactly. '
                f'Keep the same text alignment and baseline position. '
                f'Keep the background colour, texture, and any form lines exactly the same. '
                f'Only change the text content, nothing else.')

    def fingerprint(self) -> str:
        return json.dumps({"name": self.name, "model_id": self.model_id,
                           "params": self.params}, sort_keys=True)


class DiffusersImg2Img(Adapter):
    """Shared body for the diffusers-backed generators. They differ in id, params and prompt."""
    pipeline_cls = "AutoPipelineForImage2Image"

    def load(self):
        import torch
        import diffusers
        cls = getattr(diffusers, self.pipeline_cls)
        dtype = torch.bfloat16 if self.params.get("dtype", "bfloat16") == "bfloat16" \
            else torch.float16
        kw = {"dtype": dtype, **self.hf_kwargs()}
        if getattr(self.args, "device_map", None):
            kw["device_map"] = self.args.device_map
        self.pipe = cls.from_pretrained(self.load_from, **kw)
        self.place(self.pipe)
        self.pipe.set_progress_bar_config(disable=True)
        self._torch = torch

    def edit(self, crop, prompt, seed, mask=None):
        g = self._torch.Generator("cuda").manual_seed(seed % (2 ** 63))
        kw = dict(image=crop, prompt=prompt, generator=g,
                  num_inference_steps=self.params["num_inference_steps"],
                  guidance_scale=self.params["guidance_scale"])
        if mask is not None and self.accepts_mask:
            kw["mask_image"] = mask
        return self.pipe(**kw).images[0]


class Flux2Klein(DiffusersImg2Img):
    """FLUX.2-klein, the training generator: 4 steps, guidance 1.0, bf16 (upstream defaults, not tuned)."""
    name = "flux2-klein"
    family = "open-diffusion"
    model_id = "black-forest-labs/FLUX.2-klein-9B"
    local_dir = "FLUX.2-klein-9B"
    accepts_mask = False
    params = {"num_inference_steps": 4, "guidance_scale": 1.0, "dtype": "bfloat16"}


class HiDreamO1(Adapter):
    """HiDream-O1 (not used in the paper). An instruction editor without a mask input; the plan's rectangle is pasted back regardless."""
    name = "hidream-o1"
    family = "open-diffusion"
    model_id = "HiDream-ai/HiDream-O1-Image"
    local_dir = "HiDream-O1-Image"
    accepts_mask = False
    params = {"model_type": "full", "num_inference_steps": 50, "guidance_scale": 5.0,
              "shift": 3.0, "scheduler_name": "default", "keep_original_aspect": True,
              "dtype": "bfloat16"}

    def load(self):
        import torch
        repo = getattr(self.args, "generator_repo", None)
        if not repo:


            local = self.local_weights
            if local and (local / "models" / "pipeline.py").is_file():
                repo = str(local)
        if not repo or not Path(repo, "models", "pipeline.py").is_file():
            sys.exit("hidream-o1 needs --generator-repo /path/to/HiDream-O1-Image-checkout "
                     "(the one containing models/pipeline.py). The weights alone are not enough: "
                     "generate_image() and Qwen3VLForConditionalGeneration live in the repo.")
        sys.path.insert(0, str(repo))
        from transformers import AutoProcessor
        from models.qwen3_vl_transformers import Qwen3VLForConditionalGeneration
        from models.pipeline import generate_image, DEFAULT_TIMESTEPS
        self._gen, self._default_timesteps = generate_image, DEFAULT_TIMESTEPS
        hf = self.hf_kwargs()
        self.processor = AutoProcessor.from_pretrained(self.load_from, **hf)
        self.pipe = Qwen3VLForConditionalGeneration.from_pretrained(
            self.load_from, torch_dtype=torch.bfloat16, device_map="cuda", **hf).eval()

        tok = self.processor if not hasattr(self.processor, "tokenizer") else self.processor.tokenizer
        for a, v in (("boi_token", "<|boi_token|>"), ("bor_token", "<|bor_token|>"),
                     ("eor_token", "<|eor_token|>"), ("bot_token", "<|bot_token|>"),
                     ("tms_token", "<|tms_token|>")):
            setattr(tok, a, v)
        self._torch = torch
        self._tmp = Path(tempfile.mkdtemp(prefix="hidream-ref-")) / "ref.png"

    def prompt_for(self, old, new, value_type):
        return (f'Change the text "{old}" to "{new}". '
                f'Keep everything else in the image exactly as it is — same font, same size, '
                f'same colour, same position, same background.')

    def edit(self, crop, prompt, seed, mask=None):
        p = self.params
        crop.save(self._tmp)
        kw = dict(model=self.pipe, processor=self.processor, prompt=prompt,
                  ref_image_paths=[str(self._tmp)], height=crop.height, width=crop.width,
                  num_inference_steps=p["num_inference_steps"],
                  guidance_scale=p["guidance_scale"], shift=p["shift"],
                  scheduler_name=p["scheduler_name"], seed=seed % (2 ** 31),
                  keep_original_aspect=p["keep_original_aspect"], layout_bboxes=None,
                  timesteps_list=None)
        if p["model_type"] == "dev":

            kw.update(num_inference_steps=28, guidance_scale=0.0, shift=1.0,
                      scheduler_name="flow_match", timesteps_list=self._default_timesteps)
        with self._torch.inference_mode():
            return self._gen(**kw)


class QwenImageEdit(Adapter):
    """Qwen-Image-Edit (2511), the held-out generator. It takes no mask and may change pixels anywhere, so splice mode always pastes the plan's rectangle back."""
    name = "qwen-image-edit"
    family = "mllm-native"
    model_id = "Qwen/Qwen-Image-Edit-2511"
    local_dir = "Qwen-Image-Edit-2511"
    accepts_mask = False


    params = {"num_inference_steps": 40, "true_cfg_scale": 4.0, "guidance_scale": 1.0,
              "negative_prompt": " ", "dtype": "bfloat16"}

    def load(self):
        import torch
        from diffusers import QwenImageEditPlusPipeline
        dm = getattr(self.args, "device_map", None)
        kw = {"dtype": torch.bfloat16, **self.hf_kwargs()}
        if dm == "shard-transformer":


            from diffusers import QwenImageTransformer2DModel
            reserve = int(getattr(self.args, "reserve_gib", 6) or 6)
            n = torch.cuda.device_count()
            budget = {i: f"{max(1, int(torch.cuda.get_device_properties(i).total_memory / 2**30) - reserve)}GiB"
                      for i in range(n)}
            print(f"  sharding transformer layers across {n} device(s), "
                  f"reserving {reserve} GiB each: {budget}")
            kw["transformer"] = QwenImageTransformer2DModel.from_pretrained(
                self.load_from, subfolder="transformer", dtype=torch.bfloat16,
                device_map="auto", max_memory=budget, **self.hf_kwargs())
            kw["device_map"] = "balanced"
        elif dm:
            kw["device_map"] = dm
        self.pipe = QwenImageEditPlusPipeline.from_pretrained(self.load_from, **kw)
        self.place(self.pipe)
        self.pipe.set_progress_bar_config(disable=True)
        self._torch = torch

    def prompt_for(self, old, new, value_type):
        return (f'Change the text "{old}" to "{new}". '
                f'Keep everything else in the image exactly as it is — same font, same size, '
                f'same colour, same position, same background.')

    def edit(self, crop, prompt, seed, mask=None):
        t = self._torch
        g = t.Generator("cuda").manual_seed(seed % (2 ** 63))
        p = self.params
        with t.inference_mode():
            return self.pipe(image=[crop], prompt=prompt, generator=g,
                             negative_prompt=p["negative_prompt"],
                             true_cfg_scale=p["true_cfg_scale"],
                             guidance_scale=p["guidance_scale"],
                             num_inference_steps=p["num_inference_steps"],
                             num_images_per_prompt=1).images[0]


class HunyuanImage3(Adapter):
    """HunyuanImage-3.0-Instruct (not used in the paper), 80B MoE, autoregressive + a diffusion decoder."""
    name = "hunyuan-image-3"
    family = "autoregressive"
    model_id = "tencent/HunyuanImage-3.0-Instruct"
    local_dir = "HunyuanImage-3.0-Instruct"
    accepts_mask = False
    size_multiple = 16
    params = {"diff_infer_steps": 50, "bot_task": "image", "use_system_prompt": "en_unified",
              "moe_impl": "eager", "attn_implementation": "sdpa", "dtype": "auto"}

    def load(self):
        import torch
        from transformers import AutoModelForCausalLM
        self._torch = torch
        p = self.params


        self.pipe = AutoModelForCausalLM.from_pretrained(
            self.load_from, attn_implementation=p["attn_implementation"], trust_remote_code=True,
            torch_dtype=p["dtype"], device_map="auto", moe_impl=p["moe_impl"],
            moe_drop_tokens=True, **self.hf_kwargs())
        self.pipe.load_tokenizer(self.load_from)

    def prompt_for(self, old, new, value_type):
        return (f'Change the text "{old}" to "{new}". '
                f'Keep everything else in the image exactly as it is — same font, same size, '
                f'same colour, same position, same background.')

    def edit(self, crop, prompt, seed, mask=None):
        p = self.params
        out = self.pipe.generate_image(
            prompt=prompt, image=[crop], seed=seed % (2 ** 31), image_size="auto",
            use_system_prompt=p["use_system_prompt"], bot_task=p["bot_task"],
            infer_align_image_size=True, diff_infer_steps=p["diff_infer_steps"], verbose=0)

        samples = out[1] if isinstance(out, tuple) else out
        return samples[0]


class ClassicalRerender(Adapter):
    """Classical font re-rendering, no generator (not used in the paper); the only adapter that runs without a GPU."""
    name = "classical-rerender"
    family = "classical"
    model_id = None
    accepts_mask = True
    params = {"method": "font_rerender", "font_match": "auto:crude"}

    FONT_CANDIDATES = (
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    )

    def load(self):
        from PIL import ImageFont
        path = self.args.font or next((p for p in self.FONT_CANDIDATES if Path(p).is_file()), None)
        if not path:
            sys.exit("classical-rerender needs a TrueType font: pass --font /path/to/font.ttf "
                     f"(tried {', '.join(self.FONT_CANDIDATES)})")
        self._font_path = path
        self._ImageFont = ImageFont
        self.params = {**self.params, "font": Path(path).name}

    def prompt_for(self, old, new, value_type):
        return f"font_rerender:{new}"

    def edit(self, crop, prompt, seed, mask=None):
        """Repaint the mask band with the background colour, then draw the new value into it."""
        from PIL import Image, ImageDraw
        new = prompt.split(":", 1)[1]
        out = crop.copy()
        if mask is None:
            return out
        x0, y0, x1, y1 = mask
        band = crop.crop((x0, y0, x1, y1))
        bg = _edge_colour(band)
        ink = _ink_colour(band, bg)
        d = ImageDraw.Draw(out)
        d.rectangle([x0, y0, x1 - 1, y1 - 1], fill=bg)


        size = max(6, int((y1 - y0) * 0.82))
        for _ in range(24):
            font = self._ImageFont.truetype(self._font_path, size)
            l, t, r, b = d.textbbox((0, 0), new, font=font)
            if (r - l) <= (x1 - x0) or size <= 6:
                break
            size = int(size * 0.92)
        font = self._ImageFont.truetype(self._font_path, size)
        l, t, r, b = d.textbbox((0, 0), new, font=font)
        d.text((x0 - l, y0 + ((y1 - y0) - (b - t)) // 2 - t), new, font=font, fill=ink)
        return out


ADAPTERS = {c.name: c for c in (Flux2Klein, HiDreamO1, QwenImageEdit, HunyuanImage3,
                                ClassicalRerender)}


def _edge_colour(img) -> tuple:
    """Background colour from the border, ignoring dark (text) pixels. Classical and generative renders pad against the same estimate."""
    import numpy as np
    a = np.asarray(img.convert("RGB"))
    if a.size == 0:
        return (255, 255, 255)
    edge = np.concatenate([a[0, :], a[-1, :], a[:, 0], a[:, -1]], axis=0)
    light = edge[edge.mean(axis=1) > 128]
    src = light if len(light) > 5 else edge
    return tuple(int(v) for v in np.median(src, axis=0))


def _ink_colour(img, bg) -> tuple:
    """Darkest decile of the band — the text colour, not pure black: form fields are often navy or grey, and drawing true black over grey print is visible at a glance."""
    import numpy as np
    a = np.asarray(img.convert("RGB")).reshape(-1, 3)
    if a.size == 0:
        return (0, 0, 0)
    dark = a[a.mean(axis=1) <= np.percentile(a.mean(axis=1), 10)]
    return tuple(int(v) for v in np.median(dark if len(dark) else a, axis=0))


def _ink_frac(img) -> float:
    import numpy as np
    a = np.asarray(img.convert("L"), dtype=float)
    return float((a < 128).mean()) if a.size else 0.0


def _edge_energy(img) -> float:
    """Mean absolute gradient. A smear or a blur drops this sharply while ink fraction can survive, so the two checks fail on different breakages and both are worth having."""
    import numpy as np
    a = np.asarray(img.convert("L"), dtype=float)
    if a.shape[0] < 2 or a.shape[1] < 2:
        return 0.0
    return float(np.abs(np.diff(a, axis=0)).mean() + np.abs(np.diff(a, axis=1)).mean())


def _identical(a, b, boxes) -> bool:
    """Are two page images equal everywhere outside `boxes`? Compared on bytes, not on a perceptual distance: the invariant claimed in the manifest is bit-identity, so anything short of that is a different, weaker claim."""
    import numpy as np
    x, y = np.asarray(a), np.asarray(b)
    if x.shape != y.shape:
        return False
    diff = np.any(x != y, axis=2) if x.ndim == 3 else (x != y)
    for (x0, y0, x1, y1) in boxes:
        diff[y0:y1, x0:x1] = False
    return not bool(diff.any())


def norm_box(xyxy_px, page_w, page_h) -> tuple[int, int, int, int]:
    """Round a float value box outward to whole pixels, clamped to the page."""
    x0, y0, x1, y1 = xyxy_px
    return (max(0, int(math.floor(x0))), max(0, int(math.floor(y0))),
            min(page_w, int(math.ceil(x1))), min(page_h, int(math.ceil(y1))))


def normalise(plan: dict, page_w: int, page_h: int) -> list[dict]:
    """Flatten either plan family into one list of edit regions."""
    out = []
    for i, e in enumerate(plan["edits"]):
        if plan["family"] == "A":
            mask, ctx = plan["edit_region"], plan["context_region"]
            win = plan["geometry"]["window_px"]
        else:
            mask, ctx = e["mask"], e["context"]
            win = e.get("window_px") or plan["geometry"]["window_px"]
        out.append({
            "field_idx": e["field_idx"], "key": e["key"], "value_type": e["value_type"],
            "forgery_relevance": e.get("forgery_relevance"),
            "old_value": e["old_value"], "new_value": e["new_value"],
            "glyph_h_px": e.get("glyph_h_px"), "conf_min": e.get("conf_min"),
            "mask_px": norm_box(mask["xyxy_px"], page_w, page_h),
            "context_px": norm_box(ctx["xyxy_px"], page_w, page_h),
            "skew_norm": mask.get("skew_norm", 0.0), "window_px": win,
            "plan_order": i,
        })
    return sorted(out, key=lambda r: r["field_idx"])


def window_for(mask_px, page_w, page_h, win) -> tuple[int, int, int, int]:
    """A square `win`-sided crop centred on the mask, slid inside the page rather than clipped."""
    cx, cy = (mask_px[0] + mask_px[2]) / 2, (mask_px[1] + mask_px[3]) / 2
    w = min(win, page_w)
    h = min(win, page_h)
    x0 = int(round(min(max(0, cx - w / 2), page_w - w)))
    y0 = int(round(min(max(0, cy - h / 2), page_h - h)))
    return (x0, y0, x0 + w, y0 + h)


def prepare_crop(work, mask_px, window_px, m, policy, min_crop, max_aspect, cap_px):
    """Build the image handed to the generator, and the recipe for putting it back."""
    from PIL import Image
    x0, y0, x1, y1 = (int(round(v)) for v in mask_px)
    if policy == "tight-upscale":
        win = (x0, y0, max(x0 + 1, x1), max(y0 + 1, y1))
    else:
        win = window_for(mask_px, work.width, work.height, window_px)
    crop = work.crop(win)
    cw, ch = crop.size
    mw_, mh_ = max(1, x1 - x0), max(1, y1 - y0)

    if policy == "window":
        s = 1.0
    elif policy == "window-upscale":
        s = max(1.0, min_crop / min(mw_, mh_))
    else:
        s = max(1.0, min_crop / max(1, min(cw, ch)))
    capped = False
    if max(cw, ch) * s > cap_px:
        s, capped = cap_px / max(cw, ch), True

    tw, th = max(1, int(round(cw * s))), max(1, int(round(ch * s)))
    body = crop if (tw, th) == (cw, ch) else crop.resize((tw, th), Image.LANCZOS)


    px = py = 0
    if policy == "tight-upscale" and max_aspect:
        if tw > th * max_aspect:
            py = math.ceil(tw / max_aspect) - th
        elif th > tw * max_aspect:
            px = math.ceil(th / max_aspect) - tw
    if px or py:
        canvas = Image.new("RGB", (tw + px, th + py), _edge_colour(crop))
        canvas.paste(body.convert("RGB"), (px // 2, py // 2))
        body, ox, oy = canvas, px // 2, py // 2
    else:
        ox = oy = 0


    fw, fh = (math.ceil(body.width / m) * m or m), (math.ceil(body.height / m) * m or m)
    if (fw, fh) != body.size:
        pad = Image.new("RGB", (fw, fh), _edge_colour(crop))
        pad.paste(body.convert("RGB"), (0, 0))
        body = pad
    return body, {"win": win, "inner": (ox, oy, tw, th), "crop_px": [cw, ch],
                  "model_px": [body.width, body.height], "crop_scale": round(s, 4),
                  "policy": policy, "capped": capped}


def restore_band(edited, info, mask_px):
    """Invert `prepare_crop`: undo padding and scaling, then return the mask rectangle's pixels."""
    from PIL import Image
    ox, oy, tw, th = info["inner"]
    cw, ch = info["crop_px"]
    body = edited.crop((ox, oy, ox + tw, oy + th))
    if body.size != (cw, ch):
        body = body.resize((cw, ch), Image.LANCZOS)
    wx0, wy0 = info["win"][0], info["win"][1]
    x0, y0, x1, y1 = (int(round(v)) for v in mask_px)
    return body.crop((x0 - wx0, y0 - wy0, x1 - wx0, y1 - wy0))


def seed_for(plan_seed: int, field_idx: int, attempt: int) -> int:
    """Deterministic per-edit seed."""
    h = hashlib.sha256(f"{plan_seed}|{field_idx}|{attempt}".encode()).digest()
    return int.from_bytes(h[:8], "big")


class OCR:
    """Optional local OCR for the read-back check."""

    def __init__(self, which: str):
        self.engine, self._t = None, None
        if which == "none":
            return
        try:
            import pytesseract
            pytesseract.get_tesseract_version()
            self._t, self.engine = pytesseract, "tesseract"
        except Exception:
            if which == "tesseract":
                sys.exit("--ocr tesseract requested but pytesseract/tesseract is unavailable")

    def read(self, img) -> str | None:
        if not self.engine:
            return None
        try:
            return self._t.image_to_string(img, config="--psm 7").strip()
        except Exception:
            return None


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "")).strip().casefold()


def ocr_ratio(got: str, want: str) -> float:
    return difflib.SequenceMatcher(None, _norm_text(got), _norm_text(want)).ratio()


def qc(real, fake, regions, mode, ocr, ocr_engine) -> tuple[list[str], list[str], list[dict]]:
    """Pass/fail checks over one finished page. Returns (failures, warnings, per-edit detail)."""
    import numpy as np
    fails, warns, detail = [], [], []
    boxes = [r["mask_px"] for r in regions]

    if mode != "regen" and not _identical(real, fake, boxes):


        fails.append("outside_mask_not_identical")

    for r in regions:
        x0, y0, x1, y1 = r["mask_px"]
        rb, fb = real.crop((x0, y0, x1, y1)), fake.crop((x0, y0, x1, y1))
        d = {"field_idx": r["field_idx"], "key": r["key"], "new_value": r["new_value"]}
        d["changed"] = bool(np.any(np.asarray(rb) != np.asarray(fb)))
        if not d["changed"]:
            fails.append(f"mask_unchanged:{r['field_idx']}")

        ir, ifk = _ink_frac(rb), _ink_frac(fb)
        d["ink_frac"], d["ink_frac_real"] = round(ifk, 4), round(ir, 4)
        if ir > 0 and ifk < INK_MIN_RATIO * ir:
            fails.append(f"blank:{r['field_idx']}")

        er, ef = _edge_energy(rb), _edge_energy(fb)
        d["edge_energy"], d["edge_energy_real"] = round(ef, 2), round(er, 2)
        if er > 0 and ef < EDGE_MIN_RATIO * er:
            fails.append(f"smear:{r['field_idx']}")


        if DESCENDER_RING_PX and (y1 - y0) > 2 * DESCENDER_RING_PX:
            k = DESCENDER_RING_PX
            rr = _ink_frac(rb.crop((0, (y1 - y0) - k, x1 - x0, y1 - y0)))
            fr = _ink_frac(fb.crop((0, (y1 - y0) - k, x1 - x0, y1 - y0)))
            if fr > max(0.02, 2 * rr):
                warns.append(f"descender_clipped:{r['field_idx']}")
                d["descender_ring"] = [round(rr, 4), round(fr, 4)]

        if ocr_engine:


            p = OCR_PAD_PX
            crop = fake.crop((max(0, x0 - p), max(0, y0 - p),
                              min(fake.width, x1 + p), min(fake.height, y1 + p)))
            got = ocr.read(crop)
            want = r["new_value"]
            d["ocr_readback"] = got
            d["ocr_ratio"] = round(ocr_ratio(got or "", want), 3)
            d["ocr_verified"] = d["ocr_ratio"] >= OCR_MIN_RATIO
            if not d["ocr_verified"]:
                fails.append(f"ocr_mismatch:{r['field_idx']}")
        else:
            d["ocr_readback"], d["ocr_ratio"], d["ocr_verified"] = None, None, None
        detail.append(d)
    return fails, warns, detail


def render_page(real, plan, regions, adapter, mode, attempt, regen_px=1024,
                crop_policy="window", min_crop=64, max_aspect=7, cap_px=1536):
    """Produce one fake page. Returns (fake, per-edit render notes)."""
    from PIL import Image
    notes = []

    if mode == "regen":


        vals = "; ".join(f'"{r["old_value"]}" becomes "{r["new_value"]}"' for r in regions)
        prompt = (f"A scan of a {plan['doc'].get('type') or 'document'}. Reproduce this page "
                  f"exactly, with these changes: {vals}. Keep the layout, fonts, paper texture "
                  f"and every other value identical.")
        sd = seed_for(plan["seed"], -1, attempt)
        w, h = real.size
        m = adapter.size_multiple


        s = min(1.0, regen_px / max(w, h))
        tw, th = max(m, int(w * s) // m * m), max(m, int(h * s) // m * m)
        fit = real if (tw, th) == (w, h) else real.resize((tw, th), Image.LANCZOS)
        out = adapter.edit(fit, prompt, sd, None)
        notes.append({"field_idx": -1, "seed": sd, "prompt": prompt,
                      "window_px": [0, 0, w, h], "model_px": list(fit.size),
                      "regen_scale": round(tw / w, 4)})
        return out.resize((w, h), Image.LANCZOS).convert(real.mode), notes


    work = real.copy()
    for r in regions:
        target = r["new_value"]


        fit, info = prepare_crop(work, r["mask_px"], r["window_px"], adapter.size_multiple,
                                 crop_policy, min_crop, max_aspect, cap_px)
        wx0, wy0, wx1, wy1 = info["win"]
        ox, oy, tw, th = info["inner"]
        cw, ch = info["crop_px"]


        local_fit = (int(ox + (r["mask_px"][0] - wx0) * tw / cw),
                     int(oy + (r["mask_px"][1] - wy0) * th / ch),
                     int(math.ceil(ox + (r["mask_px"][2] - wx0) * tw / cw)),
                     int(math.ceil(oy + (r["mask_px"][3] - wy0) * th / ch)))
        prompt = adapter.prompt_for(r["old_value"], target, r["value_type"])
        sd = seed_for(plan["seed"], r["field_idx"], attempt)
        edited = adapter.edit(fit, prompt, sd, local_fit if adapter.accepts_mask else None)
        out_mismatch = None
        if edited.size != fit.size:


            out_mismatch = [list(edited.size), list(fit.size)]
            edited = edited.resize(fit.size, Image.LANCZOS)
        band = restore_band(edited.convert("RGB"), info, r["mask_px"]).convert(work.mode)
        work.paste(band, (int(round(r["mask_px"][0])), int(round(r["mask_px"][1]))))
        notes.append({"field_idx": r["field_idx"], "seed": sd, "prompt": prompt,
                      "window_px": [wx0, wy0, wx1, wy1], "model_px": info["model_px"],
                      "crop_policy": crop_policy, "crop_scale": info["crop_scale"],
                      "crop_px": info["crop_px"],
                      "mask_px": list(r["mask_px"])})
        if info["capped"]:
            notes[-1]["crop_capped"] = True
        if out_mismatch:
            notes[-1]["model_out_px"] = out_mismatch[0]
            notes[-1]["size_out_mismatch"] = True
    return work, notes


def mask_png(size, boxes):
    """Page-sized binary mask: the union of the rounded mask rectangles. Stored rather than re-derived from bboxes at load time (`SCHEMA.md` §2), which is what leaves room for non-rectangular ground truth later without a schema change."""
    from PIL import Image, ImageDraw
    m = Image.new("L", size, 0)
    d = ImageDraw.Draw(m)
    for (x0, y0, x1, y1) in boxes:
        d.rectangle([x0, y0, x1 - 1, y1 - 1], fill=255)
    return m


def read_jsonl(p: Path) -> list[dict]:
    """Every parseable row. A line cut off by a killed job (e.g. a SLURM time limit) is skipped with a warning instead of crashing the reader — the rest of the log is still the record."""
    if not p.is_file():
        return []
    out, bad = [], 0
    for ln in p.open():
        if not ln.strip():
            continue
        try:
            out.append(json.loads(ln))
        except json.JSONDecodeError:
            bad += 1
    if bad:
        print(f"⚠️  {p.name}: skipped {bad} unparseable line(s) (a run killed mid-write?)", file=sys.stderr)
    return out


def collect(shard: Path) -> list[dict]:
    """Latest row per (plan, generator, setting) wins — the log is append-only."""
    rows = {}
    for r in read_jsonl(shard):
        rows[(r["edit_plan_id"], r["generator"], r["setting"])] = r
    return list(rows.values())


SPLIT = {"name": "test"}


def load_split(out: Path) -> list[str]:
    sp = out / "splits" / f"{SPLIT['name']}.json"
    if not sp.is_file():
        sys.exit(f"no {sp} — run pipeline/build_splits.py first")
    d = json.load(sp.open())
    print(f"split {sp}: n={d['n']} sha {d['ids_sha256'][:12]}"
          f"   ⇠ must match the host you consider authoritative")
    return d["ids"]


def load_plans(out: Path, family: str, override: str | None = None) -> list[dict]:
    """Plans for one family, from the canonical file or from `--plans`."""
    f = Path(override) if override else out / "edit_plans" / f"family_{family.lower()}.jsonl"
    if not f.is_file():
        sys.exit(f"no {f} — build family {family} first "
                 f"({'build_edit_plans.py' if family == 'A' else 'build_edit_plans_llm.py --emit'})"
                 f"{'' if override else ', or point --plans at a planner shard'}")
    latest, order = {}, []
    for r in read_jsonl(f):
        p = r.get("plan") if isinstance(r.get("plan"), dict) else r
        if not p or not p.get("edits"):
            continue
        if r is not p and r.get("status") not in (None, "ok"):
            continue
        k = p.get("edit_plan_id") or p["doctwin_id"]
        if k not in latest:
            order.append(k)
        latest[k] = p
    plans = [latest[k] for k in order]
    wrong = [p["edit_plan_id"] for p in plans if p.get("family") != family]
    if wrong:
        sys.exit(f"{f} holds family {plans[0].get('family')!r} plans but --family {family} was "
                 f"asked for ({len(wrong)} rows, e.g. {wrong[0]}). The setting label is derived "
                 f"from the family, so rendering these would mislabel the output.")
    if override:
        print(f"plans from {f} ({len(plans)} family-{family}) — NOT the emitted file, so the "
              f"planner's --verify pass has not run over these")
    return plans


def _fail_reason(entry: str) -> str:
    """`a0:ocr_mismatch:7` -> `ocr_mismatch`. Shared with pipeline/render_matrix.py."""
    parts = entry.split(":")
    return parts[1] if len(parts) > 1 else parts[0]


def report(rows, setting, generator) -> int:
    if not rows:
        print("no rows yet")
        return 0
    st = collections.Counter(r["status"] for r in rows)
    print(f"{len(rows)} renders [{generator} / {setting}]: "
          + ", ".join(f"{k} {v}" for k, v in st.most_common()))


    errs = collections.Counter(r["error"] for r in rows if r.get("error"))
    if errs:
        print(f"  ⚠️  {sum(errs.values())} render(s) raised — exceptions, not QC failures:")
        for msg, n in errs.most_common(3):
            print(f"      [{n}x] {msg}")
    ok = [r for r in rows if r["status"] == "ok"]
    if not ok:
        return 0


    print(f"  QC accepted {len(ok)}/{len(rows)} ({100 * len(ok) / len(rows):.1f}%)")
    att = collections.Counter(r["attempts"] for r in rows)
    print(f"  attempts: {dict(sorted(att.items()))}")


    fr = collections.Counter(_fail_reason(f) for r in rows for f in r.get("qc_failed") or [])
    if fr:
        print(f"  QC failure reasons (all attempts): {dict(fr.most_common())}")
        print(f"    ⚠️  a page that eventually passed has its earlier failures cleared, so this "
              f"counts permanent failures only; `attempts` above carries the retried successes")
    wr = collections.Counter(w.split(":")[0] for r in rows for w in r.get("warnings") or [])
    if wr:
        print(f"  warnings: {dict(wr.most_common())}")


    allv = [d for r in rows for d in r.get("edits") or [] if d.get("ocr_verified") is not None]
    if allv:
        ov = sorted(d["ocr_ratio"] for d in allv if d.get("ocr_ratio") is not None)
        v = sum(1 for d in allv if d["ocr_verified"])
        print(f"  OCR read-back, all renders: {v}/{len(allv)} edits verified "
              f"({100 * v / len(allv):.1f}%), ratio "
              f"p05={ov[len(ov) // 20]:.2f} p50={ov[len(ov) // 2]:.2f}")
        okv = [d for r in ok for d in r.get("edits") or [] if d.get("ocr_verified") is not None]
        if okv and len(okv) != len(allv):
            print(f"    (accepted renders only: {sum(1 for d in okv if d['ocr_verified'])}"
                  f"/{len(okv)} — 100% by construction, kept as an assert)")
    else:
        print("  ⚠️  no OCR read-back on this run — every `ocr_verified` is null, so these "
              "renders are not OCR-verified")
    sec = [r["seconds"] for r in rows if r.get("seconds")]
    if sec:
        sec.sort()
        print(f"  seconds/page: p50={sec[len(sec) // 2]:.2f} p95={sec[int(.95 * len(sec)) - 1]:.2f}"
              f"   total {sum(sec) / 3600:.2f} h")
    print("\n  corpus       renders   accepted   mean attempts")
    byc = collections.defaultdict(list)
    for r in rows:
        byc[r["source_dataset"]].append(r)
    for c in sorted(byc):
        rs = byc[c]
        a = sum(1 for x in rs if x["status"] == "ok")
        print(f"  {c:<12} {len(rs):>8} {100 * a / len(rs):>9.1f}% "
              f"{sum(x['attempts'] for x in rs) / len(rs):>15.2f}")
    return 0


def verify(out: Path, fakes: Path, rows, plans_by_id) -> int:
    """Re-check finished renders against the real pages and the plans — `SCHEMA.md` §2's CI invariants, run over pixels rather than asserted at write time."""
    from PIL import Image
    import numpy as np
    base = {r["doctwin_id"]: r for r in read_jsonl(out / "base.jsonl")}
    bad, n = collections.Counter(), 0
    for r in tqdm([x for x in rows if x["status"] == "ok"], desc="verifying", unit="render"):
        p = plans_by_id.get(r["edit_plan_id"])
        if not p:
            bad["plan_missing"] += 1
            continue
        fp = fakes / r["path"]
        if not fp.is_file():
            bad["fake_png_missing"] += 1
            continue
        real = Image.open(out / base[r["doctwin_id"]]["image"]["path"]).convert("RGB")
        fake = Image.open(fp).convert("RGB")
        n += 1
        if fake.size != real.size:
            bad["size_mismatch"] += 1
        boxes = [tuple(e["bbox"]) for e in r["edits"]]

        if sorted(map(list, boxes)) != sorted(r["tampered_bboxes"]):
            bad["tampered_bboxes_not_union_of_edits"] += 1

        want = {e["field_idx"]: e for e in normalise(p, real.width, real.height)}
        for e in r["edits"]:
            w = want.get(e["field_idx"])
            if not w:
                bad["edit_not_in_plan"] += 1
            elif list(w["mask_px"]) != list(e["bbox"]):
                bad["bbox_differs_from_plan"] += 1
            elif w["new_value"] != e["new_value"]:
                bad["new_value_differs_from_plan"] += 1
        if r["mode"] == "regen":
            if not r.get("regen_full_page"):
                bad["regen_not_flagged"] += 1
        elif not _identical(real, fake, boxes):
            bad["outside_mask_not_identical"] += 1
        mp = fakes / r["mask"]
        if not mp.is_file():
            bad["mask_png_missing"] += 1
        elif r["mode"] != "regen":
            m = np.asarray(Image.open(mp).convert("L")) > 127
            want_m = np.asarray(mask_png(real.size, boxes).convert("L")) > 127
            if not np.array_equal(m, want_m):
                bad["mask_png_not_union_of_bboxes"] += 1
    print(f"verified {n} renders against the real pages and the plans")
    if bad:
        for k, v in bad.most_common():
            print(f"  ❌ {k}: {v}")
        return 1
    print("  ✅ sizes, bboxes, values, mask PNGs and bit-identity outside the mask all reproduce")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="doctwin_data/real", help="real corpus root (read)")
    ap.add_argument("--split", default="test",
                    help="splits/<name>.json: `test`, or `trainval` in the training tree")
    ap.add_argument("--fakes", default=None,
                    help="fake corpus root (write); default <out>/../fakes")
    ap.add_argument("--model", required=True, choices=sorted(ADAPTERS),
                    help="which generator renders the plan")
    ap.add_argument("--mode", required=True, choices=["splice", "regen"],
                    help="splice = localized edits, pixels outside the mask restored; "
                         "regen = whole-page redraw, no pristine twin")
    ap.add_argument("--family", default="A", choices=["A", "B"],
                    help="plan family to replay: A = script single-field, B = LLM multi-field")
    ap.add_argument("--shard", default="shard-00.jsonl")
    ap.add_argument("--plans", help="read plans from this file instead of "
                                    "edit_plans/family_<f>.jsonl; a planner shard is accepted")
    ap.add_argument("--regen-px", type=int, default=1024,
                    help="long-side cap for --mode regen; the page is downscaled to this, "
                         "regenerated, and resampled back (recorded as regen_scale)")

    ap.add_argument("--crop-policy", default="tight-upscale",
                    choices=["window", "tight-upscale", "window-upscale"],
                    help="what the generator is shown. tight-upscale (default, used in the paper) = "
                         "the value box alone, upscaled to a >=64px short side and padded to "
                         "aspect <=7. window = 768px context at native resolution; "
                         "window-upscale = context window upscaled until the mask short side "
                         "reaches --min-crop-px. "
                         "The policy is part of the render fingerprint, so changing it re-renders")
    ap.add_argument("--min-crop-px", type=int, default=64,
                    help="upscale target short side")
    ap.add_argument("--max-aspect", type=int, default=7,
                    help="aspect cap for tight-upscale padding; 0 disables padding")
    ap.add_argument("--crop-cap-px", type=int, default=1536,
                    help="hard cap on the model input's long side, so an upscale cannot OOM")
    ap.add_argument("--offload", default="none", choices=["none", "model", "sequential"],
                    help="how to fit a pipeline that does not fit one GPU. model = "
                         "enable_model_cpu_offload (keeps one worker per GPU); sequential = lowest memory, much slower. Does NOT change the output "
                         "pixels, so it is not part of the render fingerprint")
    ap.add_argument("--device-map",
                    help="place ONE pipeline across GPUs. `balanced` assigns whole components, which "
                         "is not enough when a single component exceeds one card (Qwen's transformer "
                         "is 38.1 GiB on a 40 GB card); `shard-transformer` additionally splits the "
                         "transformer's layers with a model-level device_map. Either way the worker "
                         "owns every visible card, so N-way parallelism collapses to one job")
    ap.add_argument("--reserve-gib", type=int, default=6,
                    help="with --device-map shard-transformer, GiB left free per card for "
                         "activations. Too small and the first transient allocation OOMs anyway")
    ap.add_argument("--generator-repo",
                    help="upstream code checkout for generators whose pipeline lives in a repo "
                         "rather than in the weights (hidream-o1 needs models/pipeline.py)")
    ap.add_argument("--generators-dir", default=str(GENERATORS_DIR),
                    help=f"where the pre-downloaded weights live, one directory per model "
                         f"(default {GENERATORS_DIR}/, or $DOCTWIN_GENERATORS). This is the DEFAULT "
                         f"source: each adapter looks for `<dir>/<its local_dir>` and loads with "
                         f"local_files_only, so a run cannot re-download or pick up a hub-side "
                         f"revision change mid-round")
    ap.add_argument("--no-local-weights", action="store_true",
                    help="ignore --generators-dir and resolve the hub id through the HF cache. "
                         "⚠️ that contacts the hub on every load and downloads on a cold cache")
    ap.add_argument("--model-path",
                    help="override the weights directory for THIS model, when it is not under "
                         "--generators-dir. `model_id` in the log stays the canonical hub id, so "
                         "provenance does not become host-specific")
    ap.add_argument("--ocr", default="auto", choices=["auto", "tesseract", "none"])
    ap.add_argument("--font", help="TrueType font for classical-rerender")
    ap.add_argument("--max-retries", type=int, default=MAX_RETRIES,
                    help="fresh-seed retries after a QC failure")
    ap.add_argument("--corpora", help="comma-separated source_dataset filter")
    ap.add_argument("--ids", help="comma-separated doctwin_ids, or @file")
    ap.add_argument("--per-corpus", type=int, help="N strided pages from each corpus")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--redo", action="store_true", help="re-render pages that have a row")
    ap.add_argument("--keep-failed", action="store_true",
                    help="do not retry rows that ended qc_failed/error (default retries them)")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the crop plan and prompts for one page; loads no model")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--yes", action="store_true", help="required for more than 100 pages")
    args = ap.parse_args()
    SPLIT["name"] = args.split

    out = Path(args.out)
    fakes = Path(args.fakes) if args.fakes else out.parent / "fakes"
    setting = SETTING.get((args.family, args.mode))
    if not setting:
        sys.exit(f"family {args.family} cannot render as --mode {args.mode}. "
                 f"Valid: {', '.join(f'{k[0]}+{k[1]}' for k in SETTING)}. "
                 f"Family B is splice-only by design: F3 is a *localized* coherent edit, "
                 f"and its plans carry eligible_scopes == ['splice'].")
    if args.model == "classical-rerender" and args.mode == "regen":
        sys.exit("classical-rerender cannot do --mode regen: font re-rendering repaints a band, it "
                 "does not synthesize a page. There is no classical F1, and pretending otherwise "
                 "would put a near-copy of the real page in the F1 cell.")
    shard = fakes / "renders" / args.shard
    rows_all = collect(shard)
    rows_this = [r for r in rows_all if r["generator"] == args.model and r["setting"] == setting]

    if args.report:
        return report(rows_this, setting, args.model)

    plans = load_plans(out, args.family, args.plans)
    plans_by_id = {p["edit_plan_id"]: p for p in plans}
    if args.verify:
        return verify(out, fakes, rows_this, plans_by_id)

    split = set(load_split(out))
    base = {r["doctwin_id"]: r for r in read_jsonl(out / "base.jsonl")}
    plans = [p for p in plans if p["doctwin_id"] in split]
    print(f"{len(plans)} family-{args.family} plans in the split")


    skipped_scope = []
    if args.mode == "regen":
        keep = [p for p in plans if "regen" in p["eligible_scopes"]]
        skipped_scope = [p["doctwin_id"] for p in plans if "regen" not in p["eligible_scopes"]]
        print(f"  regen-eligible: {len(keep)}; {len(skipped_scope)} splice-only "
              f"(page min side < 768 px)")
        plans = keep

    if args.corpora:
        want = set(args.corpora.split(","))
        plans = [p for p in plans if base[p["doctwin_id"]]["source_dataset"] in want]
    if args.ids:
        raw = args.ids
        ids = set(Path(raw[1:]).read_text().split()) if raw.startswith("@") \
            else set(raw.split(","))
        plans = [p for p in plans if p["doctwin_id"] in ids]
    if args.per_corpus:
        byc = collections.defaultdict(list)
        for p in sorted(plans, key=lambda x: x["doctwin_id"]):
            byc[base[p["doctwin_id"]]["source_dataset"]].append(p)
        pick = []
        for c in sorted(byc):
            ps = byc[c]
            step = max(1, len(ps) // args.per_corpus)
            pick += ps[::step][:args.per_corpus]
        plans = pick
        print(f"--per-corpus {args.per_corpus}: {len(plans)} pages")
    if args.limit:
        plans = plans[:args.limit]

    adapter = ADAPTERS[args.model](args)
    params_sha = hashlib.sha256("|".join([
        RENDER_VERSION, args.mode, setting, adapter.fingerprint(),
        str(args.max_retries), args.ocr,
        str(args.regen_px) if args.mode == "regen" else "",


        "" if args.mode == "regen" else
        f"{args.crop_policy}/{args.min_crop_px}/{args.max_aspect}/{args.crop_cap_px}",
    ]).encode()).hexdigest()[:16]

    def prov(plan):


        psha = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
        fp = hashlib.sha256("|".join([STAGE, STAGE_VERSION, params_sha, psha]).encode()).hexdigest()
        return {"stage": STAGE, "stage_version": STAGE_VERSION, "render_version": RENDER_VERSION,
                "params_sha256": params_sha, "plan_sha256": psha, "fingerprint": fp}

    prior = {r["edit_plan_id"]: r for r in rows_this}
    todo = []
    for p in plans:
        r = prior.get(p["edit_plan_id"])
        if r and not args.redo:
            fresh = (r.get("_prov") or {}).get("fingerprint") == prov(p)["fingerprint"]
            if fresh and (r["status"] in ("ok", "skipped") or args.keep_failed):
                continue
        todo.append(p)
    n_edits = sum(len(p["edits"]) for p in todo)
    print(f"{len(plans) - len(todo)} already current, {len(todo)} to render "
          f"({n_edits} edits, {n_edits / max(1, len(todo)):.2f}/page) "
          f"→ {fakes / args.model / setting}")

    if args.dry_run:
        if todo:
            p = todo[0]
            b = base[p["doctwin_id"]]
            regions = normalise(p, b["image"]["w"], b["image"]["h"])
            print(f"\n--- {p['doctwin_id']} [{b['source_dataset']}] {p['edit_plan_id']} "
                  f"family {p['family']} → {setting} via {args.model} ---")
            print(f"page {b['image']['w']}x{b['image']['h']}  seed {p['seed']}")
            for r in regions:
                w = window_for(r["mask_px"], b["image"]["w"], b["image"]["h"], r["window_px"])
                print(f"  [{r['field_idx']:>3}] {r['key'][:28]:<28} {r['value_type']:<8} "
                      f"{r['old_value']!r} -> {r['new_value']!r}")
                print(f"        mask {r['mask_px']}  window {w}  "
                      f"seed {seed_for(p['seed'], r['field_idx'], 0)}")
                print(f"        prompt: {adapter.prompt_for(r['old_value'], r['new_value'], r['value_type'])[:150]}")
        print("\ndry run, no model loaded, nothing written")
        return 0
    if not todo:
        return report(rows_this, setting, args.model)
    if len(todo) > 100 and not args.yes:
        print(f"\nRefusing to render {len(todo)} pages without --yes. This is GPU-hours and disk, "
              f"and `--mode regen` in particular redraws whole pages. Run --per-corpus 5 first, "
              f"then --report and --verify.", file=sys.stderr)
        return 3

    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    ocr = OCR(args.ocr)
    if not ocr.engine:
        print("⚠️  no OCR engine — `ocr_verified` will be null on every render, so this "
              "run is not OCR-verified (install pytesseract + tesseract)")


    src = ("no model" if not adapter.load_from
           else "--model-path" if getattr(args, "model_path", None)
           else "local" if adapter.loads_locally else "HUB/cache")
    print(f"loading {args.model} ({adapter.load_from or 'no model'} — {src}) …")
    if adapter.model_id and not adapter.loads_locally and not getattr(args, "model_path", None):
        want = Path(args.generators_dir) / (adapter.local_dir or "")
        print(f"  ⚠️  {want} is not a weights directory, so this resolves `{adapter.model_id}` "
              f"through the HF cache — it will DOWNLOAD if the cache is cold, and a hub-side "
              f"revision change would swap the weights mid-round. "
              f"`huggingface-cli download {adapter.model_id} --local-dir {want}` fixes it.")
    adapter.load()

    shard.parent.mkdir(parents=True, exist_ok=True)
    dest = fakes / args.model / setting
    mdest = fakes / "masks" / args.model / setting
    dest.mkdir(parents=True, exist_ok=True)
    mdest.mkdir(parents=True, exist_ok=True)


    if shard.is_file() and shard.stat().st_size:
        raw = shard.read_bytes()
        if not raw.endswith(b"\n"):
            keep = raw[:raw.rfind(b"\n") + 1]
            shard.write_bytes(keep)
            print(f"  ⚠️  {shard.name}: dropped a cut-off last line ({len(raw) - len(keep)} bytes) "
                  f"before resuming")
    fh = shard.open("a")
    bar = tqdm(todo, desc=f"{args.model}/{setting}", unit="pg")
    n_ok = n_fail = n_att = 0
    for p in bar:
        did = p["doctwin_id"]
        b = base[did]
        row = {"render_version": RENDER_VERSION, "edit_plan_id": p["edit_plan_id"],
               "doctwin_id": did, "source_dataset": b["source_dataset"],
               "generator": args.model, "generator_family": adapter.family,
               "model_id": adapter.model_id, "setting": setting, "mode": args.mode,
               "family": p["family"], "plan_method": p["plan_method"],
               "edit_mode": "regen" if args.mode == "regen" else "splice",
               "content_altered": True,
               "status": "ok", "attempts": 0, "warnings": [], "qc_failed": [],
               "_prov": prov(p)}
        t0 = time.time()
        try:
            real = Image.open(out / b["image"]["path"]).convert("RGB")
            if real.size != tuple(p["geometry"]["page_px"]):


                raise ValueError(f"page size {real.size} != plan geometry "
                                 f"{tuple(p['geometry']['page_px'])}")
            regions = normalise(p, real.width, real.height)
            fake, notes, fails, warns, detail = None, [], ["not_attempted"], [], []
            for attempt in range(args.max_retries + 1):
                row["attempts"] = attempt + 1
                n_att += 1
                fake, notes = render_page(real, p, regions, adapter, args.mode, attempt,
                                           args.regen_px, args.crop_policy,
                                           args.min_crop_px, args.max_aspect, args.crop_cap_px)
                fails, warns, detail = qc(real, fake, regions, args.mode, ocr, ocr.engine)
                row["qc_failed"] += [f"a{attempt}:{f}" for f in fails]
                if not fails:
                    break
            rel = f"{args.model}/{setting}/{did}.png"
            mrel = f"masks/{args.model}/{setting}/{did}.png"
            fake.save(fakes / rel)
            mask_png(real.size, [r["mask_px"] for r in regions]).save(fakes / mrel)
            boxes = [list(r["mask_px"]) for r in regions]


            nby = {n["field_idx"]: n for n in notes}
            row.update({
                "path": rel, "mask": mrel, "seed": p["seed"],
                "tampered_bboxes": boxes,
                "regen_full_page": args.mode == "regen",
                "regen_model_px": nby.get(-1, {}).get("model_px"),
                "regen_scale": nby.get(-1, {}).get("regen_scale"),
                "n_edits": len(regions),
                "crop_policy": None if args.mode == "regen" else args.crop_policy,
                "edits": [{**d, "bbox": list(r["mask_px"]), "old_value": r["old_value"],
                           "value_type": r["value_type"],
                           "forgery_relevance": r["forgery_relevance"],
                           "seed": nby.get(r["field_idx"], nby.get(-1, {})).get("seed"),
                           "window_px": nby.get(r["field_idx"], nby.get(-1, {})).get("window_px"),
                           "model_px": nby.get(r["field_idx"], {}).get("model_px"),
                           "model_out_px": nby.get(r["field_idx"], {}).get("model_out_px"),
                           "crop_scale": nby.get(r["field_idx"], {}).get("crop_scale")}
                          for r, d in zip(regions, detail)],
                "prompts": [n["prompt"] for n in notes],
                "warnings": warns + ([f"size_out_mismatch:{n['model_out_px']}"
                                      for n in notes if n.get("size_out_mismatch")]),
                "seconds": round(time.time() - t0, 2),
                "ocr_engine": ocr.engine,
            })
            if fails:
                row["status"] = "qc_failed"
                n_fail += 1
            else:
                row["qc_failed"] = []
                n_ok += 1
        except KeyboardInterrupt:
            raise
        except Exception as exc:
            row["status"] = "error"
            row["error"] = f"{type(exc).__name__}: {exc}"[:300]
            row["seconds"] = round(time.time() - t0, 2)
            n_fail += 1
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        fh.flush()
        done = n_ok + n_fail
        bar.set_postfix_str(f"ok={n_ok}, fail={n_fail}, "
                            f"acc={100 * n_ok / max(1, done):.0f}%, "
                            f"retry={n_att / max(1, done):.2f}x")
    fh.close()


    rc = report([r for r in collect(shard)
                 if r["generator"] == args.model and r["setting"] == setting],
                setting, args.model)


    if n_ok == 0 and (n_fail or n_att):
        print(f"\n⚠️  nothing rendered: {n_fail} attempt(s), 0 accepted. Exiting non-zero.",
              file=sys.stderr)
        return 4
    return rc


if __name__ == "__main__":
    sys.exit(main())
