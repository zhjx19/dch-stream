"""R001/R010 - cache frozen CLIP features for the external benchmarks.

The method thesis rests on the teacher being frozen and its features being
computed exactly once, then reused by every downstream run (static hashing,
class-incremental, domain-incremental). So this writes two .npy caches per
dataset and never recomputes if the cache exists (unless --force).

Caches (float16):
    data/processed/bench/<dataset>/feat_<encoder>_image.npy
    data/processed/bench/<dataset>/feat_<encoder>_text.npy

Performance notes (measured on the RTX 3070 Ti Laptop, batch 256):
    h5py read one batch at a time ....... 353 img/s   <- was the bottleneck
    float32 normalise on the CPU ........ 348 img/s   <- was the bottleneck
    CLIP ViT-B/16 forward ............... 537 img/s
So MIR images are read into RAM once and normalised on the GPU instead; COCO
images are JPEG-decoded by DataLoader workers. That moves the pipeline from
~67 img/s (CPU-bound, naive) to the forward-pass rate.

MIRFLICKR-25K images come straight out of `FLICKR-25K_DCMH.mat` and are already
224x224 - exactly CLIP's input size - so they only get normalised; running the
eval transform would resize/crop an already-square image (a no-op that just
costs CPU). COCO images go through the standard CLIP eval transform.

Everything is offline: HF_HUB_OFFLINE is forced on because huggingface.co is
unreachable here and an online lookup would hang.

Usage
-----
    python code/06_extract_features.py --dataset mir  --limit 16      # smoke
    python code/06_extract_features.py --dataset all                 # full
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

BENCH = C.PROCESSED / "bench"
CLIP_DIR = C.MODELS / "clip-vit-base-patch16"
COCO_RAW = C.RAW / "COCO_2014" / "raw"
MIR_MAT = C.RAW / "MIR-FLICKR25K" / "FLICKR-25K_DCMH.mat"

CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073]
CLIP_STD = [0.26862954, 0.26130258, 0.27577711]


def _embeds(out):
    """transformers >=5 returns BaseModelOutputWithPooling from get_*_features.

    `pooler_output` is the projected (512-d) embedding; older versions returned
    the tensor directly, so accept both.
    """
    return out.pooler_output if hasattr(out, "pooler_output") else out


def load_encoder(model_dir: Path):
    import torch
    from transformers import CLIPModel, CLIPProcessor

    if not model_dir.exists():
        raise SystemExit(f"encoder not found: {model_dir}")
    model = CLIPModel.from_pretrained(str(model_dir), local_files_only=True)
    processor = CLIPProcessor.from_pretrained(str(model_dir), local_files_only=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.eval().to(device)
    mean = torch.tensor(CLIP_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(CLIP_STD, device=device).view(1, 3, 1, 1)
    return model, processor, device, mean, std


def _to_gpu_normalised(arr_u8: np.ndarray, device, mean, std):
    """(b,3,224,224) uint8 -> (b,3,224,224) fp16, normalised. Done on the GPU."""
    import torch

    x = torch.from_numpy(np.ascontiguousarray(arr_u8)).to(device, non_blocking=True)
    x = x.float().div_(255.0)
    x = (x - mean) / std
    return x.half()


def embed_mir_images(model, device, mean, std, batch_size: int,
                     limit: int | None) -> np.ndarray:
    import h5py
    import torch

    with h5py.File(MIR_MAT, "r") as f:
        n = int(f["IAll"].shape[0])
        if limit:
            n = min(n, limit)
        C.log(f"mir: loading {n} images into RAM ({n*3*224*224/1024**3:.2f} GB)")
        data = f["IAll"][:n]                       # one sequential read, ~353 img/s

    out = np.empty((n, 512), dtype=np.float16)
    t0 = time.time()
    with torch.no_grad():
        for s in range(0, n, batch_size):
            e = min(s + batch_size, n)
            x = _to_gpu_normalised(data[s:e], device, mean, std)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
                feat = _embeds(model.get_image_features(pixel_values=x))
            out[s:e] = feat.float().cpu().numpy().astype(np.float16)
            if (s // batch_size) % 20 == 0:
                rate = e / max(time.time() - t0, 1e-9)
                C.log(f"mir image {e}/{n}  {rate:.0f} img/s")
    return out


class _CocoImages:
    """Decodable image dataset for DataLoader workers (module-level for pickling)."""

    def __init__(self, keys: list[str], root: Path, image_processor):
        self.keys = keys
        self.root = root
        self.ip = image_processor
        self.failed: list[str] = []

    def __len__(self) -> int:
        return len(self.keys)

    def __getitem__(self, i: int):
        from PIL import Image
        split, iid = self.keys[i].split("/")
        # COCO files are named COCO_train2014_000000391895.jpg, not 391895.jpg
        p = self.root / split / f"COCO_{split}_{int(iid):012d}.jpg"
        try:
            img = Image.open(p).convert("RGB")
            px = self.ip(images=img, return_tensors="pt")["pixel_values"][0]
        except Exception:                                   # noqa: BLE001
            px = None
        if px is None:
            return i, None
        return i, px


def _collate(batch):
    """Keep the index of every item so failures can be reported, not misaligned."""
    import torch

    all_idx = [b[0] for b in batch]
    good = [(i, px) for i, px in batch if px is not None]
    if not good:
        return all_idx, [], None
    return all_idx, [i for i, _ in good], torch.stack([px for _, px in good])


def embed_coco_images(model, processor, device, split_json: Path,
                      batch_size: int, limit: int | None, workers: int) -> np.ndarray:
    import torch
    from torch.utils.data import DataLoader

    keys = json.loads(split_json.read_text(encoding="utf-8"))["keys"]
    if limit:
        keys = keys[:limit]
    n = len(keys)
    ds = _CocoImages(keys, COCO_RAW, processor.image_processor)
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
            px = px.to(device, non_blocking=True).half()
            with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
                feat = _embeds(model.get_image_features(pixel_values=px))
            out[good_idx] = feat.float().cpu().numpy().astype(np.float16)
            seen += len(good_idx)
            if (seen // batch_size) % 20 == 0:
                rate = seen / max(time.time() - t0, 1e-9)
                C.log(f"coco image {seen}/{n}  {rate:.0f} img/s  failed={len(failed)}")
    if failed:
        C.log(f"WARNING {len(failed)} COCO images failed to decode; rows left as zeros")
        (BENCH / "coco" / "failed_images.json").write_text(
            json.dumps(failed), encoding="utf-8")
    return out


def embed_texts(model, processor, device, texts: list[str],
                batch_size: int) -> np.ndarray:
    import torch

    n = len(texts)
    out = np.empty((n, 512), dtype=np.float16)
    t0 = time.time()
    with torch.no_grad():
        for s in range(0, n, batch_size):
            e = min(s + batch_size, n)
            # MIR tag strings can be long; CLIP truncates at 77 tokens.
            enc = processor(text=texts[s:e], return_tensors="pt",
                            padding=True, truncation=True, max_length=77).to(device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
                feat = _embeds(model.get_text_features(**enc))
            out[s:e] = feat.float().cpu().numpy().astype(np.float16)
            if (s // batch_size) % 20 == 0:
                rate = e / max(time.time() - t0, 1e-9)
                C.log(f"text {e}/{n}  {rate:.0f} txt/s")
    return out


def run_dataset(name: str, enc, args) -> None:
    model, processor, device, mean, std = enc
    d = BENCH / name
    if not (d / "split.json").exists():
        raise SystemExit(f"{d}/split.json missing; run code/04_bench_data.py first")
    texts = [json.loads(l)["text"] for l in
             (d / "texts.jsonl").read_text(encoding="utf-8").splitlines()]
    if args.limit:
        texts = texts[:args.limit]

    for mod in (("image", "text") if args.modality == "all" else (args.modality,)):
        out = d / f"feat_clip_vitb16_{mod}.npy"
        if out.exists() and not args.force:
            C.log(f"SKIP {out.name} (exists, use --force to redo)")
            continue
        if mod == "text":
            feat = embed_texts(model, processor, device, texts, args.text_batch_size)
        elif name == "mir":
            feat = embed_mir_images(model, device, mean, std, args.batch_size, args.limit)
        else:
            feat = embed_coco_images(model, processor, device, d / "split.json",
                                     args.batch_size, args.limit, args.workers)
        np.save(out, feat)
        C.log(f"wrote {out.name} {feat.shape} {feat.dtype}")

    meta = {
        "encoder": "clip-vit-base-patch16 (openai-mirror, HF format)",
        "dim": 512,
        "dtype": "float16",
        "image_transform": ("identity + normalise (already 224x224)" if name == "mir"
                            else "CLIPProcessor eval transform (resize 224 + center crop)"),
        "limit": args.limit,
    }
    (d / "features_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["mir", "coco", "all"], default="all")
    ap.add_argument("--modality", choices=["image", "text", "all"], default="all")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--text-batch-size", type=int, default=512)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=None,
                    help="use only the first N items (smoke test)")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    C.set_utf8_stdout()
    enc = load_encoder(CLIP_DIR)
    C.log(f"encoder on {enc[2]}; batch={args.batch_size} text_batch={args.text_batch_size} "
          f"workers={args.workers} limit={args.limit}")
    for name in (["mir", "coco"] if args.dataset == "all" else [args.dataset]):
        run_dataset(name, enc, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
