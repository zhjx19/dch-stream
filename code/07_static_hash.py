"""R010 - the go/no-go gate (G3): is frozen CLIP + a light hash adapter enough?

This is the single most important experiment in the pipeline. The proposal's
whole claim is that you can freeze a large pretrained encoder and only train a
tiny hash adapter. If frozen CLIP features cannot support competitive cross-modal
hashing, the method design has to change - so this is decided *before* any
continual-learning machinery is built.

Static (joint) training, i.e. the oracle setting with no incremental aspect:

    teacher      : frozen CLIP ViT-B/16 image/text features (already cached)
    student      : two 2-layer MLPs (512 -> hidden -> K), tanh output
    losses       : L_rank (listwise ranking distillation) + L_sem (supervised CE)
                   + L_quant (push |h| -> 1) + L_bal (bit balance + decorrelation)
    evaluation   : mAP@all, I->T and T->I, at K in {16, 32, 64}
    reference    : DCMH (CVPR 2017) on MIRFLICKR-25K with CNN-F features
                   16/32/64-bit ~ 0.783 / 0.790 / 0.793

Pass condition (gate G3): reach or beat the static-hashing SOTA ballpark. A
frozen-CLIP adapter sitting >= 5 mAP above DCMH means the backbone is fine and
the remainder of the plan is worth building. Falling short triggers the backup
options in EXPERIMENT_PLAN.md (LoRA on the last visual block, or switching the
main protocol to domain-incremental).

Usage
-----
    python code/07_static_hash.py --dataset mir --bits 16 32 64 --epochs 100
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

import common as C

BENCH = C.PROCESSED / "bench"
RESULTS = C.LOGS / "r010_static.jsonl"


def load_bench(name: str, encoder: str = "clip_vitb16", text_field: str | None = None):
    """Load cached frozen-teacher features.

    Encoders differ per dataset: `clip_vitb16` for MIR/COCO (English) and
    `chineseclip` for ECom-Stream-CN. ECOM also has three text fields, so the
    cache name carries the field.
    """
    d = BENCH / name
    vi = np.load(d / f"feat_{encoder}_image.npy").astype(np.float32)
    tf = text_field or ("cn_name" if encoder == "chineseclip" else None)
    cands = [d / f"feat_{encoder}_text_{tf}.npy"] if tf else []
    cands.append(d / f"feat_{encoder}_text.npy")
    txt_path = next((c for c in cands if c.exists()), None)
    if txt_path is None:
        raise SystemExit(f"no text cache for {name}/{encoder}; tried {[c.name for c in cands]}")
    vt = np.load(txt_path).astype(np.float32)
    labels = np.load(d / "labels.npy").astype(np.float32)
    split = json.loads((d / "split.json").read_text(encoding="utf-8"))
    return vi, vt, labels, split


def l2norm(x):
    import torch
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def build_adapter(d_in: int, hidden: int, bits: int):
    import torch.nn as nn
    return nn.Sequential(
        nn.Linear(d_in, hidden), nn.ReLU(inplace=True),
        nn.Linear(hidden, bits),
    )


def train_one(dataset: str, bits: int, args) -> dict:
    import torch
    import torch.nn.functional as F

    from importlib import import_module
    metrics = import_module("05_metrics")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    vi, vt, labels, split = load_bench(dataset, args.encoder, args.text_field)
    tr = np.array(split["train"], dtype=np.int64)
    q = np.array(split["query"], dtype=np.int64)
    db = np.array(split["database"], dtype=np.int64)

    VI = torch.from_numpy(vi).to(device)
    VT = torch.from_numpy(vt).to(device)
    Y = torch.from_numpy(labels).to(device)

    # optional label hierarchy (ECOM: 200 SKUs in 17 supercategories)
    sup = None
    sup_path = BENCH / dataset / "sku_supercategory.npy"
    if args.hier_alpha > 0 and sup_path.exists():
        sup = torch.from_numpy(np.load(sup_path).astype(np.int64)).to(device)
        C.log(f"  hierarchy on: {int(sup.max())+1} supercategories, alpha={args.hier_alpha}")

    av = build_adapter(vi.shape[1], args.hidden, bits).to(device)
    at = build_adapter(vt.shape[1], args.hidden, bits).to(device)
    # a shared linear classifier per modality acts as the supervised semantic head
    cls_v = torch.nn.Linear(bits, labels.shape[1]).to(device)
    cls_t = torch.nn.Linear(bits, labels.shape[1]).to(device)

    if args.hash_head == "logits":
        # Class code: one hash bit per class, exactly like probe+sign. Only valid
        # when classes are known and (near) single-label, e.g. ECOM's 200 SKUs,
        # where an arbitrary K-bit code is far less information-efficient (ECOM
        # ceiling: 200-bit class code 0.80 I2T vs 0.32 for a 1024-bit arbitrary code).
        bits = labels.shape[1]
        av = torch.nn.Linear(vi.shape[1], bits).to(device)
        at = torch.nn.Linear(vt.shape[1], bits).to(device)
        cls_v = cls_t = None
        C.log(f"  hash_head=logits -> code length forced to n_classes={bits}")

    params = list(av.parameters()) + list(at.parameters())
    if cls_v is not None:
        params += list(cls_v.parameters()) + list(cls_t.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.wd)

    # Optional class-prototype replay for the *static* baseline. This is a
    # localisation experiment: the CI streaming result beats joint training on
    # MIR/COCO, and the 3-seed numbers suggest the class-incremental schedule is
    # itself harmful (static 0.690 -> seqft 0.659) while replay is strongly
    # beneficial (0.659 -> 0.807). If joint training + prototypes also reaches
    # ~0.80, the effect is the replay regulariser, not the curriculum.
    protos_v = protos_t = None
    if args.proto_replay > 0:
        ncls = labels.shape[1]
        protos_v = np.zeros((ncls, vi.shape[1]), dtype=np.float32)
        protos_t = np.zeros((ncls, vt.shape[1]), dtype=np.float32)
        have = np.zeros(ncls, dtype=bool)
        tri = np.array(split["train"], dtype=np.int64)
        for c in range(ncls):
            sel = tri[labels[tri, c] > 0]
            if len(sel):
                protos_v[c] = vi[sel].mean(axis=0)
                protos_t[c] = vt[sel].mean(axis=0)
                have[c] = True
        C.log(f"  proto-replay on (ratio {args.proto_replay}), "
              f"{int(have.sum())}/{ncls} classes have prototypes")
        proto_idx = np.where(have)[0]

    n_tr = len(tr)
    steps = 0
    t0 = time.time()
    for epoch in range(args.epochs):
        perm = np.random.permutation(n_tr)
        av.train(); at.train()
        for s in range(0, n_tr, args.batch):
            idx = tr[perm[s:s + args.batch]]
            if len(idx) < 4:
                continue
            bi = torch.from_numpy(idx).to(device)
            iv, tv, y = VI[bi], VT[bi], Y[bi]
            if protos_v is not None:
                n_rep = max(1, int(len(bi) * args.proto_replay))
                rc = np.random.choice(proto_idx, size=n_rep, replace=True)
                py = np.zeros((n_rep, labels.shape[1]), dtype=np.float32)
                py[np.arange(n_rep), rc] = 1.0
                iv = torch.cat([iv, torch.from_numpy(protos_v[rc]).to(device)], 0)
                tv = torch.cat([tv, torch.from_numpy(protos_t[rc]).to(device)], 0)
                y = torch.cat([y, torch.from_numpy(py).to(device)], 0)

            uv, ut = av(iv), at(tv)
            hv, ht = torch.tanh(uv), torch.tanh(ut)

            # ranking / similarity-preservation term.
            #   kl : distil a teacher similarity matrix through a softmax
            #   mse: DCMH-style || h_v h_t^T / K - S ||^2 with S in {-1,+1}
            #        - this optimises the retrieval objective directly and is
            #          what makes the codes actually encode label structure.
            if args.rank_loss == "mse":
                same = ((y @ y.t()) > 0).float()
                if sup is not None:
                    # soft target: same class > same supercategory > unrelated
                    si = sup[y.argmax(dim=1)]
                    same_sup = (si[:, None] == si[None, :]).float()
                    S = torch.where(same > 0, torch.ones_like(same),
                                    torch.where(same_sup > 0,
                                                torch.full_like(same, args.hier_alpha),
                                                -torch.ones_like(same)))
                else:
                    # `pm1`: unrelated pairs are pushed to -1 (opposite codes).
                    # `01` : unrelated pairs are only pushed to 0 (orthogonal codes).
                    # In {-1,+1}^K there are at most K+1 mutually orthogonal vectors
                    # but only 2 mutually opposite ones, so for a 200-class
                    # single-label problem the 0/1 target is far easier to satisfy.
                    S = same * 2.0 - 1.0 if args.sim_target == "pm1" else same
                l_rank = ((hv @ hv.t() / bits - S).pow(2).mean() +
                          (ht @ ht.t() / bits - S).pow(2).mean() +
                          (hv @ ht.t() / bits - S).pow(2).mean())
            else:
                if args.rank_teacher == "label":
                    st = ((y @ y.t()) > 0).float()
                else:
                    st = l2norm(iv) @ l2norm(tv).t()
                ss = l2norm(hv) @ l2norm(ht).t()
                l_rank = F.kl_div(F.log_softmax(ss / args.tau, dim=1),
                                  F.softmax(st / args.tau, dim=1),
                                  reduction="batchmean") * (args.tau ** 2)

            # semantic head. Multi-label (MIR/COCO) -> BCE; single-label with many
            # classes (ECOM, 200 SKUs) -> softmax CE. This matters: the pair loss
            # demands ~orthogonal codes per class, which only works when the label
            # similarity matrix is dense (multi-label). For sparse single-label
            # problems the class-discriminative CE head is what shapes the codes.
            if cls_v is None:
                # logits head: uv/ut already are the per-class logits
                if args.sem_loss == "ce":
                    yc = y.argmax(dim=1)
                    l_sem = F.cross_entropy(uv, yc) + F.cross_entropy(ut, yc)
                else:
                    l_sem = (F.binary_cross_entropy_with_logits(uv, y) +
                             F.binary_cross_entropy_with_logits(ut, y))
            elif args.sem_loss == "ce":
                yc = y.argmax(dim=1)
                l_sem = F.cross_entropy(cls_v(hv), yc) + F.cross_entropy(cls_t(ht), yc)
            else:
                l_sem = (F.binary_cross_entropy_with_logits(cls_v(hv), y) +
                         F.binary_cross_entropy_with_logits(cls_t(ht), y))

            l_quant = ((uv.abs() - 1).abs().mean() + (ut.abs() - 1).abs().mean())

            h = torch.cat([hv, ht], dim=0)
            l_bal = h.mean(dim=0).pow(2).mean() + \
                ((h.t() @ h) / h.shape[0] - torch.eye(bits, device=device)).pow(2).mean()

            loss = args.lam_rank * l_rank + args.lam_sem * l_sem + \
                args.lam_quant * l_quant + args.lam_bal * l_bal
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            steps += 1

    # ---- encode everything with sign() and evaluate ----
    av.eval(); at.eval()
    with torch.no_grad():
        hv = torch.sign(torch.tanh(av(VI))).cpu().numpy()
        ht = torch.sign(torch.tanh(at(VT))).cpu().numpy()

    res = {"dataset": dataset, "encoder": args.encoder,
           "text_field": args.text_field, "bits": bits, "seed": args.seed,
           "train_seconds": round(time.time() - t0, 1),
           "n_train": int(n_tr), "epochs": args.epochs, "hidden": args.hidden,
           "batch": args.batch, "lr": args.lr, "wd": args.wd,
           "lam_rank": args.lam_rank, "lam_sem": args.lam_sem,
           "lam_quant": args.lam_quant, "lam_bal": args.lam_bal,
           "tau": args.tau, "rank_loss": args.rank_loss, "sem_loss": args.sem_loss, "proto_replay": args.proto_replay}
    for direction, qc, dc in (("I2T", hv[q], ht[db]), ("T2I", ht[q], hv[db])):
        r = metrics.map_at_all(qc, labels[q], dc, labels[db])
        res[direction] = round(r["map"], 4)
        C.log(f"  {dataset} {bits}bit {direction}: mAP@all = {r['map']:.4f}")
    res["mean"] = round((res["I2T"] + res["T2I"]) / 2, 4)

    # how many hash bits actually vary? a collapsed code wastes capacity
    res["active_bits"] = int((hv.std(axis=0) > 0).sum())
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="mir")
    ap.add_argument("--encoder", default="clip_vitb16",
                    choices=["clip_vitb16", "chineseclip"])
    ap.add_argument("--text-field", default=None,
                    help="ECOM text granularity: cn_name | caption_clean | title_seller")
    ap.add_argument("--bits", type=int, nargs="+", default=[16, 32, 64])
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--tau", type=float, default=0.07)
    ap.add_argument("--lam-sem", type=float, default=1.0)
    ap.add_argument("--lam-rank", type=float, default=1.0)
    ap.add_argument("--lam-quant", type=float, default=0.1)
    ap.add_argument("--lam-bal", type=float, default=0.1)
    ap.add_argument("--rank-loss", choices=["kl", "mse"], default="kl")
    ap.add_argument("--sem-loss", choices=["bce", "ce"], default="bce")
    ap.add_argument("--hier-alpha", type=float, default=0.0,
                    help="target similarity for same-supercategory pairs (ECOM); 0 disables")
    ap.add_argument("--proto-replay", type=float, default=0.0,
                    help="static baseline: mix class prototypes into each batch (ratio)")
    ap.add_argument("--sim-target", choices=["pm1", "01"], default="pm1",
                    help="target for unrelated pairs: -1 (opposite) or 0 (orthogonal)")
    ap.add_argument("--hash-head", choices=["mlp", "logits"], default="mlp",
                    help="logits = one code bit per class (class code, ECOM-style)")
    ap.add_argument("--rank-teacher", choices=["clip", "label"], default="clip")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    C.set_utf8_stdout()
    rows = []
    for bits in args.bits:
        C.log(f"R010 static hash | {args.dataset} | {bits} bits | epochs={args.epochs}")
        rows.append(train_one(args.dataset, bits, args))
    # append, so a sweep keeps every configuration instead of overwriting
    with RESULTS.open("a", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    C.log(f"appended {len(rows)} row(s) to {RESULTS}")
    for r in rows:
        print(json.dumps(r, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

