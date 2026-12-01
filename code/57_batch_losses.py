"""R4 / review-v4 item 2 - actual per-term loss values on one real batch.

The reviewer asks for concrete numbers for each term so the method is
implementable and the ablations are interpretable. This builds the published
adapters, trains briefly on task 0 with the published objective, and reports the
decomposition (pair vv/tt/vt, semantic BCE, balance, quantisation) on a fixed
batch, at initialisation and after training. Writes refine-logs/batch_losses.json.

Usage: python code/57_batch_losses.py
"""
from __future__ import annotations

import json
from importlib import import_module

import numpy as np
import torch
import torch.nn.functional as F

import common as C


def build(ds, d_in, bits, n_classes):
    sh = import_module("07_static_hash")
    if ds == "ecom":                       # class code: K = |C|, no W
        av = torch.nn.Linear(d_in, bits)
        at = torch.nn.Linear(d_in, bits)
        return av, at, None, None
    av = sh.build_adapter(d_in, 2048, bits)
    at = sh.build_adapter(d_in, 2048, bits)
    return av, at, torch.nn.Linear(bits, n_classes), torch.nn.Linear(bits, n_classes)


def decompose(args):
    av, at, wv, wt, vi_b, vt_b, y_b = args
    with torch.no_grad():
        hv, ht = torch.tanh(av(vi_b)), torch.tanh(at(vt_b))
        bits = hv.shape[1]
        if wv is not None:                 # multi-label: BCE through the head W
            l_sem = (F.binary_cross_entropy_with_logits(wv(hv), y_b) +
                     F.binary_cross_entropy_with_logits(wt(ht), y_b)).item()
        else:
            l_sem = (F.binary_cross_entropy_with_logits(hv, y_b) +
                     F.binary_cross_entropy_with_logits(ht, y_b)).item()
        S = ((y_b @ y_b.t()) > 0).float() * 2.0 - 1.0
        vv = (hv @ hv.t() / bits - S).pow(2).mean().item()
        tt = (ht @ ht.t() / bits - S).pow(2).mean().item()
        vt = (hv @ ht.t() / bits - S).pow(2).mean().item()
        n = hv.shape[0]
        pos = float((((y_b @ y_b.t()) > 0).float().sum() - n) / (n * (n - 1)))
        h = torch.cat([hv, ht], 0)
        l_bal = (h.mean(0).pow(2).mean() +
                 ((h.t() @ h) / h.shape[0] - torch.eye(bits)).pow(2).mean()).item()
        l_quant = ((av(vi_b).abs() - 1).abs().mean() +
                   (at(vt_b).abs() - 1).abs().mean()).item()
    return {"L_pair_vv": round(vv, 4), "L_pair_tt": round(tt, 4),
            "L_pair_vt": round(vt, 4), "L_pair_total": round(vv + tt + vt, 4),
            "L_sem": round(l_sem / 2, 4), "L_bal": round(l_bal, 4),
            "L_quant": round(l_quant, 4), "pos_pair_frac": round(pos, 4)}


def run(ds, bits, n_tasks, tf):
    sh = import_module("07_static_hash")
    cont = import_module("13_continual")
    enc = "chineseclip" if ds == "ecom" else "clip_vitb16"
    vi, vt, labels, split = sh.load_bench(ds, enc, tf)
    tr = np.array(split["train"]); primary = labels.argmax(1)
    tasks = cont.build_ci_classes(labels, n_tasks, 0)
    idx = np.array([i for i in tr if primary[i] in set(tasks[0])])
    rng = np.random.default_rng(0)
    idx = idx[rng.permutation(len(idx))[:512]]
    vi_b = torch.from_numpy(vi[idx]); vt_b = torch.from_numpy(vt[idx])
    y_b = torch.from_numpy(labels[idx])
    n_classes = labels.shape[1]
    av, at, wv, wt = build(ds, vi.shape[1], bits, n_classes)
    params = list(av.parameters()) + list(at.parameters())
    if wv is not None:
        params += list(wv.parameters()) + list(wt.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)
    is_pair = ds != "ecom"
    out = {"dataset": ds, "bits": bits, "batch": len(idx),
           "published_objective": "pair + BCE" if is_pair else "BCE only"}
    out["at_init"] = decompose([av, at, wv, wt, vi_b, vt_b, y_b])
    for _ in range(300):
        hv, ht = torch.tanh(av(vi_b)), torch.tanh(at(vt_b))
        loss = torch.zeros(())
        if is_pair:
            S = ((y_b @ y_b.t()) > 0).float() * 2.0 - 1.0
            loss = loss + ((hv @ hv.t() / bits - S).pow(2).mean() +
                           (ht @ ht.t() / bits - S).pow(2).mean() +
                           (hv @ ht.t() / bits - S).pow(2).mean())
        if wv is not None:
            loss = loss + (F.binary_cross_entropy_with_logits(wv(hv), y_b) +
                           F.binary_cross_entropy_with_logits(wt(ht), y_b))
        else:
            loss = loss + (F.binary_cross_entropy_with_logits(hv, y_b) +
                           F.binary_cross_entropy_with_logits(ht, y_b))
        opt.zero_grad(); loss.backward(); opt.step()
    out["after_300_steps"] = decompose([av, at, wv, wt, vi_b, vt_b, y_b])
    return out


def main() -> int:
    C.set_utf8_stdout()
    res = [run("mir", 64, 6, None), run("ecom", 200, 20, "cn_name")]
    for r in res:
        C.log(json.dumps(r, ensure_ascii=False))
    with open(C.LOGS / "batch_losses.json", "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2)
    C.log("wrote refine-logs/batch_losses.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
