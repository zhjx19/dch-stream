"""Annotate product images with Chinese text using a local Qwen2.5-VL model.

Two design decisions that matter for the benchmark
--------------------------------------------------
1. Two text fields per image. If the text modality is generated *from* the image,
   image-text retrieval becomes trivially easy and the benchmark is worthless.
   Real e-commerce titles are written independently by sellers: noisy, incomplete,
   marketing-flavoured. So each image yields

       caption_clean : faithful, attribute-complete description   (easy text)
       title_seller  : seller-style title, deliberately noisy      (hard text)

2. Greedy decoding + style seeding. Sampling at temperature 0.7 made the same image
   yield different brands on different runs (observed: "Fempro" vs "Jolly Rancher"
   for one image), which is unusable as dataset ground truth. We therefore decode
   greedily for factual stability and obtain text diversity by injecting a randomly
   chosen seller persona into the prompt. Diversity without instability.

Usage
-----
    python code/02_caption_qwen.py --limit 8 --dry-run
    python code/02_caption_qwen.py --limit 8
    python code/02_caption_qwen.py --batch-size 48 --max-pixels 65536

Resumable: items already in data/interim/captions.jsonl are skipped and results are
flushed per batch, so an interrupted run resumes instead of restarting.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import time
from pathlib import Path
from typing import Any

import common as C

STYLES = [
    "促销冲量风：突出低价、包邮、限时。",
    "高端质感风：强调品质、工艺、格调，不用促销词。",
    "极简风：只写品名和最关键的一个属性，不超过18字。",
    "直播带货风：口语化、有呼唤感，带感叹和语气词。",
    "批发货源风：强调规格、起订量、性价比。",
    "礼品场景风：强调送礼、包装、心意。",
    "实用主义风：强调功能、用途、适用人群。",
    "文艺风：用词偏文艺、有画面感，不写参数。",
]

PROMPT_TMPL = """你是电商商品数据标注员。请仔细观察这张商品图片，然后严格按下面的 JSON 格式输出，不要输出任何其他内容。

{{
  "title_seller": "商品标题，15-30字。风格要求：{style} 允许省略部分属性，严禁编造品牌名",
  "caption_clean": "客观描述图片中可见的商品，40-90字，必须包含颜色、材质、形状/外形，以及包装上可见的文字（若无可写'无'）",
  "attributes": {{
    "category": "商品类别，如饮料/零食/日用品/服饰/药品/文具/化妆品/生鲜",
    "color": ["可见的主色"],
    "material": "可见材质，如塑料/玻璃/纸盒/金属/织物",
    "shape": "外形，如瓶装/罐装/袋装/盒装/管状/散装",
    "package_text": "包装或标签上可见的文字，若无可写'无'",
    "usage_scene": "推测使用场景，如家庭常备/户外/办公室/送礼"
  }}
}}

要求：
1. 只写图片里看得见的内容，看不清的写'不确定'，不要编造。
2. caption_clean 要像客观记录，不同图片用不同句式。
3. title_seller 要符合上面指定的风格。
4. 只输出 JSON，不要加 ```json 标记，不要加解释。"""

JSON_BLOCK = re.compile(r"\{.*\}", re.DOTALL)
TITLE_LEAK = re.compile(r"^\s*(?:[\u4e00-\u9fff]{2,8}风\s*[：:]|[A-Za-z ]{0,12}[:：])\s*")
REQUIRED_TOP = ("title_seller", "caption_clean", "attributes")


def clean_title(title: str) -> str:
    """The model sometimes echoes the persona label back into the title."""
    t = str(title).strip().strip('"').strip("'")
    prev = None
    while prev != t:
        prev = t
        t = TITLE_LEAK.sub("", t).strip()
    return t


def quality_ok(title: str, caption: str, attrs: dict) -> tuple[bool, str]:
    """Reject obvious annotation failures so they do not become dataset label noise."""
    if len(caption) < 20:
        return False, "caption_too_short"
    if len(title) < 6:
        return False, "title_too_short"
    if not attrs.get("category") or str(attrs["category"]).strip() in {"不确定", "未知", "无"}:
        return False, "no_category"
    colors = attrs.get("color") or []
    if isinstance(colors, str):
        colors = [colors]
    if not any(str(c).strip() not in {"", "不确定", "无", "None"} for c in colors):
        return False, "no_color"
    return True, ""


def style_for(item_id: str) -> str:
    """Deterministic persona per item, so resumed runs stay consistent."""
    return STYLES[int(item_id[:8], 16) % len(STYLES)]


def build_prompt(item_id: str) -> str:
    return PROMPT_TMPL.format(style=style_for(item_id))


def parse_model_output(raw: str) -> dict[str, Any] | None:
    """Tolerant JSON extraction: small models often wrap output in prose or fences."""
    if not raw:
        return None
    cleaned = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.MULTILINE).strip()
    for candidate in (cleaned, *(m.group(0) for m in JSON_BLOCK.finditer(cleaned))):
        try:
            obj = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and all(k in obj for k in REQUIRED_TOP):
            if not isinstance(obj.get("attributes"), dict):
                obj["attributes"] = {}
            return obj
    return None


ATTR_LIST_FIELDS = ("color", "material", "shape")
ATTR_STR_FIELDS = ("category", "package_text", "usage_scene")


def _as_list(v: Any) -> list[str]:
    if v is None:
        return ["不确定"]
    if isinstance(v, (list, tuple)):
        parts = [str(x).strip() for x in v]
    else:
        parts = [s.strip() for s in re.split(r"[,，、;；/|]", str(v))]
    parts = [p for p in parts if p and p not in {"无", "None"}]
    return parts or ["不确定"]


def _as_str(v: Any) -> str:
    if v is None:
        return "不确定"
    if isinstance(v, (list, tuple)):
        return "、".join(str(x).strip() for x in v if str(x).strip()) or "不确定"
    return str(v).strip() or "不确定"


def normalise_attrs(attrs: dict) -> dict:
    """Force one type per field.

    Without this the model returns `material` as a string on some rows and a list on
    others, which pyarrow refuses to serialise ('cannot mix list and non-list values').
    Downstream filtering is also much easier when the type is fixed.

    Note this is applied on load in 03_build_stream.py as well, so datasets built from
    older annotation files still normalise correctly.
    """
    attrs = attrs or {}
    out: dict[str, Any] = {}
    for k, v in attrs.items():
        out[k] = _as_list(v) if k in ATTR_LIST_FIELDS else _as_str(v)
    for k in ATTR_LIST_FIELDS:
        out.setdefault(k, ["不确定"])
    for k in ATTR_STR_FIELDS:
        out.setdefault(k, "不确定")
    return out


def list_items(limit: int | None, seed: int, splits: list[str] | None = None,
               per_sku: int | None = None) -> list[dict]:
    """RPC-aware item list, optionally balanced to `per_sku` images per product SKU.

    Balanced sampling matters because streaming tasks are defined over SKUs: without
    a cap, a few popular SKUs dominate and the class-incremental protocol is skewed.
    """
    import rpc_index

    items: list[dict] = []
    for it in rpc_index.iter_items(tuple(splits) if splits else rpc_index.SPLITS):
        items.append({
            "item_id": it["item_id"],
            "source": it["source"],
            "image": it["image"],
            "split": it["split"],
            "sku_id": it["sku_id"],
            "sku_name": it["sku_name"],
            "cn_name": it["cn_name"],
            "cn_category": it["cn_category"],
            "supercategory": it["supercategory"],
            "barcode": it.get("barcode"),
            "n_products": it["n_products"],
            "width": it.get("width"),
            "height": it.get("height"),
            "level": it.get("level", ""),
        })
    if not items:
        raise SystemExit("no items indexed; did the RPC extraction finish?")

    rng = random.Random(seed)
    if per_sku:
        by_sku: dict[int, list[dict]] = {}
        for it in items:
            by_sku.setdefault(it["sku_id"], []).append(it)
        items = []
        for sku in sorted(by_sku):
            pool = by_sku[sku]
            rng.shuffle(pool)
            items.extend(pool[:per_sku])
    rng.shuffle(items)
    if limit is not None:
        items = items[:limit]
    return items


def build_model(model_dir: Path, load_in_4bit: bool):
    import torch
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

    if not (model_dir / "config.json").exists():
        raise SystemExit(f"model not found at {model_dir}; finish the ModelScope download first")

    quant = None
    if load_in_4bit:
        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        str(model_dir),
        quantization_config=quant,
        dtype=torch.bfloat16,
        device_map="cuda:0" if torch.cuda.is_available() else "cpu",
        attn_implementation="sdpa",
    )
    model.eval()
    processor = AutoProcessor.from_pretrained(str(model_dir))
    processor.tokenizer.padding_side = "left"
    return model, processor


def run_batch(model, processor, paths: list[Path], prompts: list[str], max_pixels: int,
              max_new_tokens: int, temperature: float, top_p: float) -> list[str]:
    import torch
    from qwen_vl_utils import process_vision_info

    messages_all = [[{
        "role": "user",
        "content": [
            {"type": "image", "image": str(p), "max_pixels": max_pixels},
            {"type": "text", "text": prompt},
        ],
    }] for p, prompt in zip(paths, prompts)]

    texts = [processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
             for m in messages_all]
    image_inputs, video_inputs = process_vision_info(messages_all)
    inputs = processor(text=texts, images=image_inputs, videos=video_inputs,
                       padding=True, return_tensors="pt").to(model.device)

    gen_kwargs = dict(max_new_tokens=max_new_tokens)
    if temperature > 0:
        gen_kwargs.update(do_sample=True, temperature=temperature, top_p=top_p)
    else:
        gen_kwargs.update(do_sample=False)
    with torch.inference_mode():
        gen = model.generate(**inputs, **gen_kwargs)
    trimmed = gen[:, inputs["input_ids"].shape[1]:]
    return processor.batch_decode(trimmed, skip_special_tokens=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--per-sku", type=int, default=None,
                    help="cap images per product SKU for a balanced class distribution")
    ap.add_argument("--splits", nargs="*", default=None,
                    help="subset of train2019 val2019 test2019 (default: all)")
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--max-pixels", type=int, default=256 * 256)
    ap.add_argument("--max-new-tokens", type=int, default=224)
    ap.add_argument("--temperature", type=float, default=0.0,
                    help="0 = greedy (default). Sampling was shown to make facts unstable.")
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-4bit", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", type=Path, default=C.CAPTIONS_JSONL)
    ap.add_argument("--reject-out", type=Path, default=C.INTERIM / "rejects.jsonl")
    args = ap.parse_args()

    C.set_utf8_stdout()
    done = C.read_done_ids(args.out)
    pool = list_items(args.limit, args.seed, args.splits, args.per_sku)
    items = [it for it in pool if it["item_id"] not in done]
    C.log(f"candidates={len(items)} already_done={len(done)} out={args.out}")
    if not items:
        C.log("nothing to do")
        return 0

    model, processor = build_model(C.QWEN_DIR, load_in_4bit=not args.no_4bit)
    try:
        import torch
        C.log(f"model loaded | VRAM {torch.cuda.memory_allocated()/1e9:.2f} GB | "
              f"4bit={not args.no_4bit} | batch={args.batch_size} | temp={args.temperature}")
    except Exception:
        pass

    bs = args.batch_size
    written = parsed = failed = rejected = 0
    rejects: list[dict] = []
    t0 = time.time()
    idx = 0
    while idx < len(items):
        chunk = items[idx:idx + bs]
        paths = [C.ROOT / it["image"] for it in chunk]
        prompts = [build_prompt(it["item_id"]) for it in chunk]
        try:
            raws = run_batch(model, processor, paths, prompts, args.max_pixels,
                             args.max_new_tokens, args.temperature, args.top_p)
        except Exception as exc:  # noqa: BLE001
            if bs > 1 and "out of memory" in str(exc).lower():
                bs = max(1, bs // 2)
                C.log(f"OOM -> batch_size={bs}")
                continue
            C.log(f"batch failed ({type(exc).__name__}: {str(exc)[:120]}); skipping")
            failed += len(chunk)
            idx += len(chunk)
            continue

        rows = []
        for it, raw in zip(chunk, raws):
            if args.dry_run:
                print("=" * 90)
                print("IMAGE:", it["image"], "| style:", style_for(it["item_id"]))
                print(raw.strip()[:900])
                parsed += 1
                continue
            obj = parse_model_output(raw)
            if obj is None:
                failed += 1
                C.log(f"unparsable output for {it['item_id']}")
                continue
            title = clean_title(obj["title_seller"])
            caption = str(obj["caption_clean"]).strip()
            attrs = normalise_attrs(obj["attributes"])
            ok, reason = quality_ok(title, caption, attrs)
            if not ok:
                rejected += 1
                rejects.append({**it, "reason": reason, "raw": raw[:500]})
                continue
            rows.append({
                **it,
                "title_seller": title,
                "caption_clean": caption,
                "attributes": attrs,
                "title_style": style_for(it["item_id"]),
                "vlm_model": C.QWEN_DIR.name,
                "vlm_quant": "bf16" if args.no_4bit else "nf4-4bit",
                "prompt_version": "v2-greedy-styled",
            })
            parsed += 1
        if rejects and not args.dry_run:
            C.write_jsonl(args.reject_out, rejects, append=True)
            rejects.clear()
        if rows and not args.dry_run:
            written += C.write_jsonl(args.out, rows, append=True)

        idx += len(chunk)
        el = time.time() - t0
        rate = parsed / el if el > 0 else 0.0
        eta = (len(items) - idx) / rate / 60 if rate > 0 else float("inf")
        C.log(f"{idx}/{len(items)} written={written} rejected={rejected} failed={failed} "
              f"{rate:.2f} img/s eta={eta:.1f} min")

    C.log(f"DONE written={written} rejected={rejected} failed={failed} "
          f"in {(time.time()-t0)/60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
