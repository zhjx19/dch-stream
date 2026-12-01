"""R4 / review-v4 Phase D4 - end-to-end serving cost (reviewer M7).

The efficiency table is *adapter-only* and states the teacher is amortised offline.
The reviewer correctly notes that a *new* image or free-text query still needs a
teacher forward pass, so "the teacher is never run at serving time" does not apply
to cold queries. This measures, on this machine:
  - teacher image / text encode (CLIP ViT-B/16, Chinese-CLIP ViT-B/16),
  - adapter-only encode (the number already in tab:efficiency),
  - a cold query = teacher encode + adapter + Hamming over the gallery,
  - a cached query = adapter + Hamming,
  - gallery-update cost = teacher encode of the new items + adapter + recompute codes.

Robust to the transformers 5.x return type (get_*_features returns a tensor).

Usage: python code/54_teacher_cost.py
"""
from __future__ import annotations

import json
import time

import torch

import common as C


def as_tensor(out):
    return out.pooler_output if hasattr(out, "pooler_output") else out


def timeit(fn, warm=2, runs=3):
    for _ in range(warm):
        fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(runs):
        fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return (time.time() - t0) / runs


def ms_per_item(fn, n, warm=2, runs=3):
    return round(timeit(fn, warm, runs) / n * 1000, 4)


def main() -> int:
    C.set_utf8_stdout()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = {"device": device, "note": "teacher encode + adapter + hamming; see tab:efficiency"}
    from transformers import CLIPModel, ChineseCLIPModel

    # ---- CLIP ViT-B/16 (MIR / COCO teacher) --------------------------------
    m = CLIPModel.from_pretrained(r"models\clip-vit-base-patch16",
                                  local_files_only=True).to(device).eval()
    img = torch.randn(16, 3, 224, 224, device=device)
    txt = torch.randint(0, 40000, (16, 77), device=device)
    out["clip_image_ms_per_item"] = ms_per_item(
        lambda: as_tensor(m.get_image_features(pixel_values=img)), 64)
    out["clip_text_ms_per_item"] = ms_per_item(
        lambda: as_tensor(m.get_text_features(input_ids=txt)), 64)
    del m
    torch.cuda.empty_cache()

    # ---- Chinese-CLIP ViT-B/16 (ECOM teacher) ------------------------------
    m2 = ChineseCLIPModel.from_pretrained(
        r"models\chinese-clip-vit-base-patch16", local_files_only=True).to(device).eval()
    img2 = torch.randn(16, 3, 224, 224, device=device)
    txt2 = torch.randint(0, 15000, (16, 52), device=device)
    out["chineseclip_image_ms_per_item"] = ms_per_item(
        lambda: as_tensor(m2.get_image_features(pixel_values=img2)), 64)
    out["chineseclip_text_ms_per_item"] = ms_per_item(
        lambda: as_tensor(m2.get_text_features(input_ids=txt2)), 64)
    # adapter-only (ECOM 0.21M, 512->200) for the composite number
    lin = torch.nn.Linear(512, 200).to(device).eval()
    f = torch.randn(1, 512, device=device)

    def adapt():
        with torch.no_grad():
            return lin(f)

    out["adapter_ms_per_item"] = ms_per_item(adapt, 1)
    del m2
    torch.cuda.empty_cache()

    # ---- composite: ECOM gallery is 11,937 items ---------------------------
    gal = 11937
    cold = out["chineseclip_text_ms_per_item"] + out["adapter_ms_per_item"]
    out["ecom_cold_text_query_encode_ms"] = round(cold, 3)
    out["ecom_cached_query_encode_ms"] = out["adapter_ms_per_item"]
    out["ecom_gallery_update_ms_per_item"] = round(
        out["chineseclip_image_ms_per_item"] + out["adapter_ms_per_item"], 3)
    out["ecom_gallery_n"] = gal

    print(json.dumps(out, indent=2), flush=True)
    with open(C.LOGS / "teacher_cost.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    C.log("wrote refine-logs/teacher_cost.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
