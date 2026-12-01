"""R010 companion - the honest ceiling for frozen CLIP on each benchmark.

Gate G3 asks whether frozen CLIP + a light adapter can reach static-hashing SOTA.
Comparing directly against DCMH's paper numbers is not a like-for-like test: DCMH
trains a CNN end to end and feeds the *text tower* a 1386-d bag-of-words, whereas
here the text tower is a frozen CLIP encoder reading a tag/caption string. The
retrieval metric, however, scores label overlap - so the number that actually
bounds this pipeline is:

    a linear probe from the frozen CLIP features into label space, then binarise

That is the strongest thing a *light adapter on frozen features* can be, so it is
the fair bar for G3. Three references are reported per dataset and direction:

    clip-raw   : CLIP features, cosine, no training  -> the no-learning floor
    probe-cts  : probe probabilities, cosine         -> adapter ceiling, no binarisation
    probe-bin  : probe binarised, Hamming            -> adapter ceiling WITH binarisation

If `probe-bin` is close to `probe-cts` and clearly above `clip-raw`, the frozen
backbone carries enough label signal and the hash head just has to learn a
label-space projection. If `probe-bin` is itself low, the benchmark's text side
cannot support the label metric and G3 must be judged elsewhere.

Usage
-----
    python code/09_ceiling_probe.py --dataset mir
    python code/09_ceiling_probe.py --dataset coco
"""
from __future__ import annotations

import argparse
import json
from importlib import import_module

import numpy as np

import common as C

BENCH = C.PROCESSED / "bench"
RESULTS = C.LOGS / "ceiling_probe.json"


def train_probe(x_np, y_np, tr, epochs=300, lr=1e-3, wd=1e-4):
    import torch
    import torch.nn as nn

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.tensor(x_np, device=dev)
    y = torch.tensor(y_np, device=dev)
    w = nn.Linear(x.shape[1], y.shape[1]).to(dev)
    opt = torch.optim.AdamW(w.parameters(), lr=lr, weight_decay=wd)
    tri = torch.tensor(tr, device=dev)
    for _ in range(epochs):
        perm = tri[torch.randperm(len(tri), device=dev)]
        for s in range(0, len(perm), 512):
            b = perm[s:s + 512]
            opt.zero_grad()
            nn.functional.binary_cross_entropy_with_logits(w(x[b]), y[b]).backward()
            opt.step()
    with torch.no_grad():
        return torch.sigmoid(w(x)).cpu().numpy()


def cosine_map(a, b, q, db, labels, batch=256):
    metrics = import_module("05_metrics")
    an = a / np.linalg.norm(a, axis=1, keepdims=True).clip(1e-8)
    bn = b / np.linalg.norm(b, axis=1, keepdims=True).clip(1e-8)
    lab = labels > 0
    aps = np.empty(len(q))
    for s in range(0, len(q), batch):
        e = min(s + batch, len(q))
        sim = an[q[s:e]] @ bn[db].T
        for i in range(e - s):
            aps[s + i] = metrics.average_precision(
                np.argsort(-sim[i], kind="stable"), (lab[q[s + i]] @ lab[db].T) > 0)
    return float(np.nanmean(aps))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["mir", "coco", "all"], default="mir")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=300)
    args = ap.parse_args()
    C.set_utf8_stdout()

    metrics = import_module("05_metrics")
    rows = []
    for name in (["mir", "coco"] if args.dataset == "all" else [args.dataset]):
        d = BENCH / name
        vi = np.load(d / "feat_clip_vitb16_image.npy").astype(np.float32)
        vt = np.load(d / "feat_clip_vitb16_text.npy").astype(np.float32)
        labels = np.load(d / "labels.npy")
        split = json.loads((d / "split.json").read_text(encoding="utf-8"))
        tr = np.array(split["train"], dtype=np.int64)
        q = np.array(split["query"], dtype=np.int64)
        db = np.array(split["database"], dtype=np.int64)

        C.log(f"{name}: training probes (image, text) ...")
        pv = train_probe(vi, labels.astype(np.float32), tr, args.epochs)
        pt = train_probe(vt, labels.astype(np.float32), tr, args.epochs)
        hv, ht = (pv > 0.5).astype(np.uint8), (pt > 0.5).astype(np.uint8)

        row = {"dataset": name, "n_query": len(q), "n_db": len(db),
               "n_classes": int(labels.shape[1])}
        for tag, a, b in (("clip-raw", vi, vt), ("probe-cts", pv, pt)):
            C.log(f"{name}: scoring {tag} ...")
            row[f"{tag}_I2T"] = round(cosine_map(a, b, q, db, labels, args.batch), 4)
            row[f"{tag}_T2I"] = round(cosine_map(b, a, q, db, labels, args.batch), 4)
        C.log(f"{name}: scoring probe-bin (Hamming) ...")
        r = metrics.map_at_all(hv[q], labels[q], ht[db], labels[db], batch=args.batch)
        row["probe-bin_I2T"] = round(r["map"], 4)
        r = metrics.map_at_all(ht[q], labels[q], hv[db], labels[db], batch=args.batch)
        row["probe-bin_T2I"] = round(r["map"], 4)

        C.log(f"{name}: " + json.dumps(row, ensure_ascii=False))
        rows.append(row)

    RESULTS.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    C.log(f"wrote {RESULTS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
