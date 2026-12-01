"""Extract the COCO 2014 archives downloaded from ModelScope.

Kept separate from the split builder so a multi-minute extraction can run in the
background (all logs redirected) without blocking anything else.

Usage:
    python code/03b_extract_coco.py
"""
from __future__ import annotations

import time
import zipfile

import common as C

RAW = C.RAW / "COCO_2014" / "raw"
ARCHIVES = ["annotations_trainval2014.zip", "val2014.zip", "train2014.zip"]


def main() -> int:
    C.set_utf8_stdout()
    for name in ARCHIVES:
        zp = RAW / name
        if not zp.exists():
            C.log(f"MISSING {zp}")
            return 1
        with zipfile.ZipFile(zp) as z:
            members = z.namelist()
        # already extracted? (skip the two dir entries)
        root_name = members[0].rstrip("/")
        if root_name and not root_name.endswith("/") and (RAW / root_name).exists():
            C.log(f"SKIP {name} (already extracted)")
            continue
        if (RAW / members[0]).exists():
            C.log(f"SKIP {name} (already extracted)")
            continue
        t0 = time.time()
        C.log(f"extracting {name} ({len(members)} members, {zp.stat().st_size/1024**3:.2f} GB)")
        with zipfile.ZipFile(zp) as z:
            z.extractall(RAW)
        C.log(f"done {name} in {(time.time()-t0)/60:.1f} min")
    C.log("COCO extraction complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
