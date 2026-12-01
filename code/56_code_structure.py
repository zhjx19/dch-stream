"""R4 / review-v4 Phase D2c - code structure / bit-usage check.

The reweighted pair loss recovers mAP (D2), so the natural reviewer question is
whether the resulting *code* is still a usable hash: does it use its bits, or
does it collapse same-class items onto near-identical codes (which would raise
mAP while destroying the compact-index property)?

For a set of exported codes this reports:
  - positive bits per item (distribution, mean, active-bit count),
  - number of distinct codes and the share of items on the modal code,
  - mean intra-class Hamming distance and inter-class Hamming distance,
  - the ratio inter/intra (a collapsed code has inter ~ 0).

Compares the published class code (BCE) against the reweighted pair-loss codes.

Usage: python code/56_code_structure.py
"""
from __future__ import annotations

import glob
import json
from collections import Counter
from pathlib import Path

import numpy as np

import common as C

CODES = C.PROCESSED / "tie_codes"
R4 = C.LOGS / "r4_codes"


def hamming(a: np.ndarray, b: np.ndarray) -> int:
    return int(((a != b).sum()))


def analyse(path: str) -> dict:
    z = np.load(path)
    hv, labels = z["hv"], z["labels"]
    n, K = hv.shape
    B = (hv > 0).astype(np.int8)                      # 0/1 code
    pos = B.sum(1)
    keys = ["".join(map(str, row)) for row in B]
    cnt = Counter(keys)
    modal = cnt.most_common(1)[0][1] / n
    primary = labels.argmax(1)
    # intra/inter class distance on a sample of queries vs gallery
    q = np.array(z["q"]); db = np.array(z["db"])
    rng = np.random.default_rng(0)
    qs = q[rng.choice(len(q), size=min(800, len(q)), replace=False)]
    intra, inter = [], []
    for i in qs:
        same = db[primary[db] == primary[i]]
        diff = db[primary[db] != primary[i]]
        if len(same):
            j = same[rng.integers(len(same))]
            intra.append(hamming(hv[i], hv[j]))
        if len(diff):
            j = diff[rng.integers(len(diff))]
            inter.append(hamming(hv[i], hv[j]))
    return {
        "file": Path(path).name, "n": n, "K": K,
        "active_bits": int((pos > 0).sum() if False else (B.sum(0) > 0).sum()),
        "mean_pos_bits": round(float(pos.mean()), 2),
        "pos_bits_dist": {int(k): int(v) for k, v in sorted(Counter(pos.tolist()).items())},
        "zero_pos_share": round(float((pos == 0).mean()), 4),
        "distinct_codes": len(cnt),
        "modal_code_share": round(modal, 4),
        "mean_intra_hamming": round(float(np.mean(intra)), 2) if intra else None,
        "mean_inter_hamming": round(float(np.mean(inter)), 2) if inter else None,
        "inter_over_intra": round(float(np.mean(inter) / max(np.mean(intra), 1e-9)), 3)
                            if intra and inter else None,
    }


def main() -> int:
    C.set_utf8_stdout()
    paths = sorted(glob.glob(str(CODES / "ecom_k10_seed*.npz"))) + \
        sorted(glob.glob(str(R4 / "pairpos*_seed*.npz")))
    if not paths:
        C.log("no code files found (run the sweep first)"); return 0
    out = [analyse(p) for p in paths]
    for r in out:
        C.log(json.dumps(r, ensure_ascii=False))
    with open(C.LOGS / "code_structure.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    C.log("wrote refine-logs/code_structure.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
