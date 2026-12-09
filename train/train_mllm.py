#!/usr/bin/env python3
"""LoRA fine-tuning of Qwen3-VL-8B on `train/build_mllm_sft.py` data (rank 32, alpha 64,
all linear layers including the vision tower). The loss is on the answer only.

    torchrun --nproc_per_node 4 train/train_mllm.py --bs 1 --grad-accum 4 \
        --out train/runs/t3_qwen3vl8b_4gpu --merge
"""

import argparse
import datetime
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path

import torch
from PIL import Image

Image.MAX_IMAGE_PIXELS = None


def read_jsonl(p, limit=0):
    rows = []
    with open(p) as f:
        for ln in f:
            if ln.strip():
                rows.append(json.loads(ln))
                if limit and len(rows) >= limit:
                    break
    return rows


def messages(r, with_answer):
    m = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": r["prompt"]}]}]
    if with_answer:
        m.append({"role": "assistant", "content": [{"type": "text", "text": r["answer"]}]})
    return m


class Collate:
    """processor call per batch; labels = -100 everywhere except the assistant's answer tokens."""

    def __init__(self, processor, root):
        self.p, self.root = processor, Path(root)
        tok = processor.tokenizer
        self.im_start = tok.convert_tokens_to_ids("<|im_start|>")
        self.pad = tok.pad_token_id

        self.hdr_len = len(tok("<|im_start|>assistant\n", add_special_tokens=False)["input_ids"])

    def __call__(self, rows):
        texts = [self.p.apply_chat_template(messages(r, True), tokenize=False) for r in rows]
        imgs = [Image.open(self.root / r["image"]).convert("RGB") for r in rows]
        b = self.p(text=texts, images=imgs, return_tensors="pt", padding=True)
        labels = b["input_ids"].clone()
        for i in range(labels.shape[0]):
            ids = b["input_ids"][i]
            starts = (ids == self.im_start).nonzero().flatten()
            a0 = int(starts[-1]) + self.hdr_len
            labels[i, :a0] = -100
        labels[b["attention_mask"] == 0] = -100
        b["labels"] = labels
        return b


@torch.no_grad()
def evaluate(model, processor, rows, root, device, max_new_tokens=96):
    """Greedy generation on val rows -> detect accuracy and locate accuracy, parsed like the eval."""
    model.eval()
    hit = {"detect": [0, 0], "locate": [0, 0]}
    bad = 0
    for r in rows:
        text = processor.apply_chat_template(messages(r, False), tokenize=False, add_generation_prompt=True)
        img = Image.open(Path(root) / r["image"]).convert("RGB")
        b = processor(text=[text], images=[img], return_tensors="pt").to(device)
        out = model.generate(**b, max_new_tokens=max_new_tokens, do_sample=False)
        reply = processor.batch_decode(out[:, b["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        gold = json.loads(r["answer"])
        m = re.search(r"\{.*\}", reply, re.DOTALL)
        try:
            got = json.loads(m.group(0)) if m else {}
        except json.JSONDecodeError:
            got = {}
        k = "altered" if r["task"] == "detect" else "region"
        if k not in got:
            bad += 1
        hit[r["task"]][0] += int(str(got.get(k, "")).strip().lower() == str(gold[k]).lower())
        hit[r["task"]][1] += 1
    model.train()
    res = {f"val_{t}_acc": (h / n if n else float("nan")) for t, (h, n) in hit.items()}
    res["val_unparseable"] = bad
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--data", default="train/mllm_sft/train.jsonl")
    ap.add_argument("--val", default="train/mllm_sft/val.jsonl")
    ap.add_argument("--root", default="doctwin_data/train_v1", help="image paths resolve against this")
    ap.add_argument("--out", default="train/runs/t3_qwen3vl8b")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-steps", type=int, default=0, help="stop after N optimizer steps (smoke)")
    ap.add_argument("--bs", type=int, default=4, help="per-step micro batch")
    ap.add_argument("--grad-accum", type=int, default=4, help="effective batch = bs * grad_accum")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=float, default=0.03, help="fraction of steps")
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--grad-ckpt", action="store_true", help="gradient checkpointing (less memory, slower)")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--eval-n", type=int, default=200, help="val samples generated at each eval")
    ap.add_argument("--eval-every", type=int, default=500, help="optimizer steps")
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--limit", type=int, default=0, help="cap training rows")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--merge", action="store_true", help="also write <out>/merged for vllm serve")
    ap.add_argument("--find-unused", action="store_true",
                    help="multi-GPU only: set if DDP complains that some parameters received no gradient")
    a = ap.parse_args()

    from transformers import AutoProcessor, AutoModelForImageTextToText, get_cosine_schedule_with_warmup
    from peft import LoraConfig, get_peft_model

    import torch.distributed as dist
    local_rank = int(os.environ.get("LOCAL_RANK", -1))
    ddp = local_rank >= 0
    if ddp:
        torch.cuda.set_device(local_rank)

        dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=60))
    world = dist.get_world_size() if ddp else 1
    rank = dist.get_rank() if ddp else 0
    main_proc = rank == 0
    device = f"cuda:{local_rank}" if ddp else "cuda"
    log_print = print if main_proc else (lambda *x, **k: None)

    random.seed(a.seed)
    torch.manual_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if main_proc:
        json.dump({**vars(a), "world_size": world, "effective_batch": a.bs * a.grad_accum * world},
                  open(out / "config.json", "w"), indent=2)

    processor = AutoProcessor.from_pretrained(a.model)
    processor.tokenizer.padding_side = "right"
    try:
        model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16,
                                                            attn_implementation="sdpa")
    except TypeError:
        model = AutoModelForImageTextToText.from_pretrained(a.model, torch_dtype=torch.bfloat16,
                                                            attn_implementation="sdpa")
    model.to(device)
    if a.grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        r=a.lora_r, lora_alpha=a.lora_alpha, lora_dropout=a.lora_dropout,
        target_modules="all-linear", task_type="CAUSAL_LM"))
    if main_proc:
        model.print_trainable_parameters()
    core = model
    if ddp:
        from torch.nn.parallel import DistributedDataParallel as DDP
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=a.find_unused)

    train_rows = read_jsonl(a.data, a.limit)
    val_rows = read_jsonl(a.val)
    random.Random(a.seed).shuffle(val_rows)
    val_rows = val_rows[:a.eval_n]
    sampler = (torch.utils.data.distributed.DistributedSampler(train_rows, shuffle=True, seed=a.seed)
               if ddp else None)
    loader = torch.utils.data.DataLoader(train_rows, batch_size=a.bs, shuffle=sampler is None,
                                         sampler=sampler, num_workers=a.workers,
                                         collate_fn=Collate(processor, a.root),
                                         drop_last=True, persistent_workers=a.workers > 0)
    steps_per_epoch = len(loader) // a.grad_accum
    total = a.max_steps or max(1, int(math.ceil(steps_per_epoch * a.epochs)))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    sched = get_cosine_schedule_with_warmup(opt, int(total * a.warmup), total)
    log_print(f"[t3] {len(train_rows)} train rows, {len(val_rows)} val rows for generation eval; "
              f"{total} optimizer steps (bs {a.bs} x accum {a.grad_accum} x {world} GPU(s) = "
              f"{a.bs * a.grad_accum * world} per step)", flush=True)

    log = []
    step, micro, t0 = 0, 0, time.time()
    run_loss, run_n = 0.0, 0
    model.train()
    done = False
    import contextlib
    epoch = 0
    while not done:
        if sampler is not None:
            sampler.set_epoch(epoch)
        epoch += 1
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            last_micro = (micro + 1) % a.grad_accum == 0

            sync = model.no_sync() if (ddp and not last_micro) else contextlib.nullcontext()
            with sync:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = model(**batch).loss / a.grad_accum
                ok = torch.isfinite(loss).float()
                if ddp:
                    dist.all_reduce(ok, op=dist.ReduceOp.MIN)
                if ok.item() < 1:
                    log_print(f"  ⚠️  non-finite loss at step {step}; accumulation window skipped",
                              flush=True)
                    opt.zero_grad(set_to_none=True)
                    micro = 0
                    continue
                loss.backward()
            run_loss += loss.item() * a.grad_accum
            run_n += 1
            micro += 1
            if micro % a.grad_accum:
                continue
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 10 == 0 and main_proc:
                el = time.time() - t0
                print(f"  step {step}/{total} loss {run_loss / run_n:.4f} lr {sched.get_last_lr()[0]:.2e} "
                      f"({el / step:.2f}s/step, eta {el / step * (total - step) / 60:.0f} min)", flush=True)
                log.append({"step": step, "loss": run_loss / run_n})
                run_loss, run_n = 0.0, 0
            if (step % a.eval_every == 0 or step == total) and main_proc:
                ev = evaluate(core, processor, val_rows, a.root, device)
                print(f"  [eval @ {step}] {ev}", flush=True)
                log.append({"step": step, **ev})
            if (step % a.save_every == 0 or step == total) and main_proc:
                core.save_pretrained(out / "adapter")
                json.dump(log, open(out / "log.json", "w"), indent=2)
            if step >= total:
                done = True
                break

    if ddp:
        dist.barrier()
    if not main_proc:
        dist.destroy_process_group()
        return
    core.save_pretrained(out / "adapter")
    processor.save_pretrained(out / "adapter")
    json.dump(log, open(out / "log.json", "w"), indent=2)
    print(f"[t3] adapter -> {out / 'adapter'}", flush=True)
    if a.merge:
        merged = core.merge_and_unload()
        merged.save_pretrained(out / "merged", safe_serialization=True)
        processor.save_pretrained(out / "merged")
        print(f"[t3] merged model -> {out / 'merged'}  (vllm serve {out / 'merged'})", flush=True)
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
