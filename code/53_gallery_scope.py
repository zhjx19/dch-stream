"""R4 / review-v4 Phase D3 - quantify the gallery-scope effect.

The reviewer (M5/M3) worries that if the gallery grows with the task, the CI
forgetting metric mixes model forgetting with a changing candidate set. In the
published protocol the CI gallery is already *task-local* (query and gallery are
restricted to the task's own classes) and the DI gallery is a *fixed* studio
catalogue, so no growth occurs -- but this is stated nowhere. This script
quantifies the effect on the exact exported ECOM codes: same codes, scored under
(a) the published task-local gallery, (b) a global gallery (all gallery items,
so every task is scored against classes it never trained on), and (c) a fully
global retrieval (all queries x all gallery).

Usage: python code/53_gallery_scope.py
"""
from __future__ import annotations

import glob
import json
from importlib import import_module

import numpy as np

import common as C

CODES = C.PROCESSED / "tie_codes"
RESULTS = C.LOGS / "gallery_scope.jsonl"


def main() -> int:
    C.set_utf8_stdout()
    cont = import_module("13_continual")
    metrics = import_module("05_metrics")

    def pair_map(qv, ql, qt, dv, dl, dt):
        # I2T: image query -> text gallery; T2I: text query -> image gallery
        r = metrics.map_at_all(qv, ql, dt, dl)
        r2 = metrics.map_at_all(qt, ql, dv, dl)
        return float((r["map"] + r2["map"]) / 2)

    out = {}
    for pat in ["ecom_k10_seed*.npz", "ecom_seed*.npz", "ecom_er_seed*.npz"]:
        per = []
        for path in sorted(glob.glob(str(CODES / pat))):
            z = np.load(path)
            hv, ht, labels, q, db = z["hv"], z["ht"], z["labels"], z["q"], z["db"]
            primary = labels.argmax(1)
            seed = int(path.split("seed")[-1].split(".")[0])
            tasks = cont.build_ci_classes(labels, 20, seed)
            loc, glob_g = [], []
            for cl in tasks:
                s = set(cl)
                qi = np.array([i for i, p in enumerate(q) if primary[p] in s])
                di_loc = np.array([i for i, p in enumerate(db) if primary[p] in s])
                if len(qi) == 0 or len(di_loc) == 0:
                    continue
                # task-local gallery
                loc.append(pair_map(hv[q][qi], labels[q][qi], ht[q][qi],
                                    hv[db][di_loc], labels[db][di_loc], ht[db][di_loc]))
                # global gallery (all gallery items, incl. unseen classes)
                glob_g.append(pair_map(hv[q][qi], labels[q][qi], ht[q][qi],
                                       hv[db], labels[db], ht[db]))
            full = pair_map(hv[q], labels[q], ht[q], hv[db], labels[db], ht[db])
            per.append({"seed": seed, "task_local": round(float(np.mean(loc)), 4),
                        "global_gallery": round(float(np.mean(glob_g)), 4),
                        "fully_global": round(float(full), 4)})
        name = pat.split("_seed")[0]
        out[name] = {"per_seed": per,
                     "task_local": round(float(np.mean([x["task_local"] for x in per])), 4),
                     "global_gallery": round(float(np.mean([x["global_gallery"] for x in per])), 4),
                     "fully_global": round(float(np.mean([x["fully_global"] for x in per])), 4)}
        C.log(f"{name}: task_local {out[name]['task_local']} | "
              f"global_gallery {out[name]['global_gallery']} | fully_global {out[name]['fully_global']}")

    with RESULTS.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(out, ensure_ascii=False) + "\n")
    C.log(f"appended to {RESULTS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
