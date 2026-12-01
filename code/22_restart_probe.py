"""M4(c) - restart-effect probe for the "streaming > static joint" anomaly.

Hypothesis: the CI schedule trains T optimisation episodes whose data
distribution restarts each task, so the streaming result may partly reflect a
restart regularisation effect rather than prototype replay itself.

Probe: task-local models with prototype replay. Each CI task trains a *fresh*
adapter on its own data + prototypes of previously seen classes (no sequential
weight carry-over). Every class is then scored by the model trained when the
class was current. If this matches the sequential `ours` number, the gain over
static joint is explained by restarts + replay; if it falls short, weight
carry-over contributes beyond replay.

Usage: python code/22_restart_probe.py --dataset coco --bits 128 --seeds 0 1 2
Writes: refine-logs/restart_probe.jsonl
"""
from __future__ import annotations

import argparse
import json
import time
from importlib import import_module

import numpy as np

import common as C

RESULTS = C.LOGS / "restart_probe.jsonl"


def train_task(args, sh, cont, torch, F, rng, device, VI, VT, Y, vi, vt, primary,
               tr, classes, protos_v, protos_t, n_classes):
    idx = np.array([i for i in tr if primary[i] in set(classes)])
    bits = args.bits
    if args.hash_head == "logits":
        av = torch.nn.Linear(VI.shape[1], bits).to(device)
        at = torch.nn.Linear(VT.shape[1], bits).to(device)
        clv = clt = None
    else:
        av = sh.build_adapter(VI.shape[1], args.hidden, bits).to(device)
        at = sh.build_adapter(VT.shape[1], args.hidden, bits).to(device)
        clv = torch.nn.Linear(bits, n_classes).to(device)
        clt = torch.nn.Linear(bits, n_classes).to(device)
    params = list(av.parameters()) + list(at.parameters())
    if clv is not None:
        params += list(clv.parameters()) + list(clt.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)
    n = len(idx)
    for _ep in range(args.epochs):
        perm = rng.permutation(n)
        for s in range(0, n, args.batch):
            bi = torch.from_numpy(idx[perm[s:s + args.batch]]).to(device)
            iv, tv, y = VI[bi], VT[bi], Y[bi]
            if protos_v and args.replay_ratio > 0:
                n_rep = max(1, int(len(bi) * args.replay_ratio))
                keys = np.array(sorted(protos_v))
                rc = rng.choice(keys, size=n_rep, replace=True)
                if args.replay_dist in ("multi", "samples"):
                    pv = np.stack([
                        protos_v[int(c)][int(rng.integers(len(protos_v[int(c)])))]
                        for c in rc]).astype(np.float32)
                    pt = np.stack([
                        protos_t[int(c)][int(rng.integers(len(protos_t[int(c)])))]
                        for c in rc]).astype(np.float32)
                else:
                    pv = np.stack([protos_v[int(c)] for c in rc]).astype(np.float32)
                    pt = np.stack([protos_t[int(c)] for c in rc]).astype(np.float32)
                py = np.zeros((n_rep, n_classes), dtype=np.float32)
                py[np.arange(n_rep), rc.astype(int)] = 1.0
                iv = torch.cat([iv, torch.from_numpy(pv).to(device)], 0)
                tv = torch.cat([tv, torch.from_numpy(pt).to(device)], 0)
                y = torch.cat([y, torch.from_numpy(py).to(device)], 0)
            uv, ut = av(iv), at(tv)
            hv_, ht_ = torch.tanh(uv), torch.tanh(ut)
            loss = torch.zeros((), device=device)
            if args.lam_rank > 0:
                same = ((y @ y.t()) > 0).float()
                S = same * 2.0 - 1.0
                loss = loss + args.lam_rank * (
                    (hv_ @ hv_.t() / bits - S).pow(2).mean() +
                    (ht_ @ ht_.t() / bits - S).pow(2).mean() +
                    (hv_ @ ht_.t() / bits - S).pow(2).mean())
            if args.hash_head == "logits":
                loss = loss + (F.binary_cross_entropy_with_logits(uv, y) +
                               F.binary_cross_entropy_with_logits(ut, y))
            else:
                loss = loss + (F.binary_cross_entropy_with_logits(clv(hv_), y) +
                               F.binary_cross_entropy_with_logits(clt(ht_), y))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    av.eval(); at.eval()
    with torch.no_grad():
        cv = torch.sign(torch.tanh(av(VI))).cpu().numpy()
        ct = torch.sign(torch.tanh(at(VT))).cpu().numpy()
    for c in classes:
        sel = idx[primary[idx] == c]
        if not len(sel):
            continue
        if args.replay_dist == "samples":
            m = min(args.n_proto, len(sel))
            pick = rng.choice(len(sel), size=m, replace=False)
            protos_v[int(c)] = vi[sel[pick]]
            protos_t[int(c)] = vt[sel[pick]]
        elif args.replay_dist == "multi":
            protos_v[int(c)] = cont.kmeans(vi[sel], args.n_proto, rng)
            protos_t[int(c)] = cont.kmeans(vt[sel], args.n_proto, rng)
        else:
            protos_v[int(c)] = vi[sel].mean(axis=0)
            protos_t[int(c)] = vt[sel].mean(axis=0)
    return cv, ct



def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="coco")
    ap.add_argument("--bits", type=int, default=128)
    ap.add_argument("--n-tasks", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--hidden", type=int, default=2048)
    ap.add_argument("--replay-ratio", type=float, default=2.0)
    ap.add_argument("--text-field", default=None)
    ap.add_argument("--hash-head", choices=["mlp", "logits"], default="mlp")
    ap.add_argument("--lam-rank", type=float, default=1.0)
    ap.add_argument("--replay-dist", choices=["none", "multi", "samples"], default="none",
                    help="multi = k-means centroids per class (TER-multi); "
                         "samples = raw per-sample features capped at --n-proto "
                         "per class, i.e. the same bytes as the k=n_proto bank")
    ap.add_argument("--n-proto", type=int, default=10)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()

    C.set_utf8_stdout()
    import torch
    import torch.nn.functional as F

    sh = import_module("07_static_hash")
    cont = import_module("13_continual")
    metrics = import_module("05_metrics")

    enc = "chineseclip" if args.dataset.startswith("ecom") else "clip_vitb16"
    vi, vt, labels, split = sh.load_bench(args.dataset, enc, args.text_field)
    q = np.array(split["query"]); db = np.array(split["database"])
    tr = np.array(split["train"])
    primary = labels.argmax(axis=1)
    n_classes = labels.shape[1]
    if args.hash_head == "logits":
        args.bits = n_classes
    device = "cuda" if torch.cuda.is_available() else "cpu"
    VI = torch.from_numpy(vi).to(device)
    VT = torch.from_numpy(vt).to(device)
    Y = torch.from_numpy(labels).to(device)

    for seed in args.seeds:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        tasks = cont.build_ci_classes(labels, args.n_tasks, seed)
        t0 = time.time()
        codes_v, codes_t = {}, {}
        protos_v: dict[int, np.ndarray] = {}
        protos_t: dict[int, np.ndarray] = {}
        for t, classes in enumerate(tasks):
            codes_v[t], codes_t[t] = train_task(
                args, sh, cont, torch, F, rng, device, VI, VT, Y, vi, vt,
                primary, tr, classes, protos_v, protos_t, n_classes)
            C.log(f"  restart probe seed {seed} task {t} done "
                  f"({(time.time()-t0)/60:.1f} min)")
        aps = []
        for t, classes in enumerate(tasks):
            sel_q = np.array([i for i in q if primary[i] in set(classes)])
            sel_d = np.array([i for i in db if primary[i] in set(classes)])
            if len(sel_q) == 0 or len(sel_d) == 0:
                continue
            r = metrics.map_at_all(codes_v[t][sel_q], labels[sel_q],
                                   codes_t[t][sel_d], labels[sel_d])
            r2 = metrics.map_at_all(codes_t[t][sel_q], labels[sel_q],
                                    codes_v[t][sel_d], labels[sel_d])
            aps.append(float((r["map"] + r2["map"]) / 2))
        def n_lin(a, b):
            return a * b + b
        if args.hash_head == "logits":
            p_per = vi.shape[1] * args.bits + vt.shape[1] * args.bits
        else:
            p_per = 2 * (n_lin(vi.shape[1], args.hidden) +
                         n_lin(args.hidden, args.bits)) + \
                2 * n_lin(args.bits, n_classes)
        rec = {"dataset": args.dataset, "bits": args.bits, "seed": seed,
               "protocol": "task_expert", "text_field": args.text_field,
               "hash_head": args.hash_head, "lam_rank": args.lam_rank,
               "epochs_per_task": args.epochs, "replay_ratio": args.replay_ratio,
               "replay_dist": args.replay_dist, "n_proto": args.n_proto,
               "n_models": len(tasks),
               "params_per_model_m": round(p_per / 1e6, 3),
               "params_total_m": round(p_per * len(tasks) / 1e6, 2),
               "avg_map_tasklocal_replay": round(float(np.mean(aps)), 4),
               "per_task_map": [round(a, 4) for a in aps],
               "minutes": round((time.time() - t0) / 60, 1)}
        C.log(json.dumps(rec, ensure_ascii=False))
        with RESULTS.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
