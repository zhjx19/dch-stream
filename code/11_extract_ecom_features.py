"""R001 - cache frozen Chinese-CLIP features for ECom-Stream-CN.

Same contract as `06_extract_features.py` (frozen teacher, cached once, reused by
every downstream run), but for the Chinese tower:

    data/processed/bench/ecom/feat_chineseclip_image.npy
    data/processed/bench/ecom/feat_chineseclip_text_<field>.npy   (one per text field)

Three text fields are cached so the planned text-granularity ablation is a cache
lookup rather than a re-encode:
    cn_name        authentic RPC product name   (terse, brand-bearing, hardest)
    caption_clean  faithful VLM description     (easy upper bound)
    title_seller   persona-seeded seller copy   (noisy, realistic)

Loading notes (both verified by experiment, see PIPELINE_RUNBOOK):
  * HF_HUB_OFFLINE must be on from the start: this network cannot reach
    huggingface.co and an online lookup hangs rather than failing.
  * `BertTokenizer(vocab_file=...)` silently produces a broken tokenizer here
    (vocab_size 5, everything [UNK]); `from_pretrained(..., local_files_only=True)`
    reads vocab.txt correctly even though the repo has no tokenizer_config.json.
  * `ChineseCLIPProcessor.from_pretrained` hangs for the same missing file, so the
    image processor is built explicitly (resize 224, **no center crop**, CLIP stats).

Images come from RPC's `train2019` studio shots and are large (2592x1944), so JPEG
decoding - not the GPU - is the bottleneck; DataLoader workers hide it.

Usage
-----
    python code/11_extract_ecom_features.py --limit 32          # smoke
    python code/11_extract_ecom_features.py                     # full
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import common as C

BENCH = C.PROCESSED / "bench" / "ecom"      # overridden by --bench
ENC_DIR = C.MODELS / "chinese-clip-vit-base-patch16"
FIELDS = ("cn_name", "caption_clean", "title_seller")


def _embeds(out):
    return out.pooler_output if hasattr(out, "pooler_output") else out


def load_encoder():
    import torch
    from transformers import ChineseCLIPModel, CLIPImageProcessor, BertTokenizer

    if not ENC_DIR.exists():
        raise SystemExit(f"encoder not found: {ENC_DIR}")
    model = ChineseCLIPModel.from_pretrained(str(ENC_DIR), local_files_only=True)
    tokenizer = BertTokenizer.from_pretrained(str(ENC_DIR), local_files_only=True)
    image_processor = CLIPImageProcessor(
        do_resize=True, size={"height": 224, "width": 224}, do_center_crop=False,
        do_normalize=True,
        image_mean=[0.48145466, 0.4578275, 0.40821073],
        image_std=[0.26862954, 0.26130258, 0.27577711], resample=3,
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.eval().to(device).half() if device == "cuda" else model.eval().to(device)
    return model, tokenizer, image_processor, device


class _RpcImages:
    """Module-level for DataLoader worker pickling."""

    def __init__(self, images: list[str], root: Path, image_processor):
        self.images = images
        self.root = root
        self.ip = image_processor

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, i: int):
        from PIL import Image
        try:
            img = Image.open(self.root / self.images[i]).convert("RGB")
            px = self.ip(images=img, return_tensors="pt")["pixel_values"][0]
        except Exception:                                     # noqa: BLE001
            px = None
        return i, px


def _collate(batch):
    import torch

    all_idx = [b[0] for b in batch]
    good = [(i, px) for i, px in batch if px is not None]
    if not good:
        return all_idx, [], None
    return all_idx, [i for i, _ in good], torch.stack([px for _, px in good])


def embed_images(model, image_processor, device, images, batch_size, workers, limit):
    import torch
    from torch.utils.data import DataLoader

    if limit:
        images = images[:limit]
    n = len(images)
    ds = _RpcImages(images, C.ROOT, image_processor)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers,
                    collate_fn=_collate, prefetch_factor=4 if workers else None,
                    persistent_workers=bool(workers))
    out = np.empty((n, 512), dtype=np.float16)
    failed: list[int] = []
    seen = 0
    t0 = time.time()
    with torch.no_grad():
        for all_idx, good_idx, px in dl:
            failed.extend(sorted(set(all_idx) - set(good_idx)))
            if px is None:
                continue
            px = px.to(device, non_blocking=True)
            if device == "cuda":
                px = px.half()
            with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
                feat = _embeds(model.get_image_features(pixel_values=px))
            out[good_idx] = feat.float().cpu().numpy().astype(np.float16)
            seen += len(good_idx)
            if (seen // batch_size) % 20 == 0:
                C.log(f"ecom image {seen}/{n}  {seen/max(time.time()-t0,1e-9):.0f} img/s "
                      f"failed={len(failed)}")
    if failed:
        C.log(f"WARNING {len(failed)} images failed to decode; rows left as zeros")
    return out


def embed_texts(model, tokenizer, device, texts, batch_size):
    import torch

    n = len(texts)
    out = np.empty((n, 512), dtype=np.float16)
    t0 = time.time()
    with torch.no_grad():
        for s in range(0, n, batch_size):
            e = min(s + batch_size, n)
            enc = tokenizer([t or "" for t in texts[s:e]], return_tensors="pt",
                            padding=True, truncation=True, max_length=64)
            enc = {k: v.to(device) for k, v in enc.items()
                   if k in ("input_ids", "attention_mask", "token_type_ids")}
            with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
                feat = _embeds(model.get_text_features(**enc))
            out[s:e] = feat.float().cpu().numpy().astype(np.float16)
            if (s // batch_size) % 20 == 0:
                C.log(f"ecom text {e}/{n}  {e/max(time.time()-t0,1e-9):.0f} txt/s")
    return out


def main() -> int:
    global BENCH
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default="ecom",
                    help="benchmark subdir under data/processed/bench (ecom | ecom_di)")
    ap.add_argument("--modality", choices=["image", "text", "all"], default="all")
    ap.add_argument("--image-batch", type=int, default=128)
    ap.add_argument("--text-batch", type=int, default=512)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    C.set_utf8_stdout()
    BENCH = C.PROCESSED / "bench" / args.bench
    if not BENCH.exists():
        raise SystemExit(f"benchmark dir not found: {BENCH}")

    rows = [json.loads(l) for l in
            (BENCH / "texts.jsonl").read_text(encoding="utf-8").splitlines()]
    images = [r["image"] for r in rows]
    C.log(f"ecom: {len(rows)} items")

    jobs = (("image", "text") if args.modality == "all" else (args.modality,))
    need_enc = [j for j in jobs
                if args.force or not (BENCH / (
                    "feat_chineseclip_image.npy" if j == "image"
                    else "feat_chineseclip_text_cn_name.npy")).exists()]
    if not need_enc:
        C.log("all requested caches exist (use --force to redo)")
        return 0

    model, tokenizer, image_processor, device = load_encoder()
    C.log(f"chinese-clip on {device}")

    if "image" in jobs:
        f = BENCH / "feat_chineseclip_image.npy"
        if args.force or not f.exists():
            feat = embed_images(model, image_processor, device, images,
                                args.image_batch, args.workers, args.limit)
            np.save(f, feat)
            C.log(f"wrote {f.name} {feat.shape}")

    if "text" in jobs:
        for field in FIELDS:
            f = BENCH / f"feat_chineseclip_text_{field}.npy"
            if f.exists() and not args.force:
                C.log(f"SKIP {f.name} (exists)")
                continue
            texts = [r.get(field) or "" for r in rows]
            if args.limit:
                texts = texts[:args.limit]
            feat = embed_texts(model, tokenizer, device, texts, args.text_batch)
            np.save(f, feat)
            C.log(f"wrote {f.name} {feat.shape}")

    (BENCH / "features_meta.json").write_text(json.dumps({
        "encoder": "chinese-clip-vit-base-patch16 (AI-ModelScope)",
        "dim": 512, "dtype": "float16",
        "image_transform": "resize 224 (no center crop) + CLIP normalise",
        "text_fields": list(FIELDS), "limit": args.limit,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
