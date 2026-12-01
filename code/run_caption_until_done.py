"""Run the annotation job to completion, surviving CUDA OOM crashes.

Why this exists
---------------
A bitsandbytes CUDA OOM kills the process outright ("Error out of memory at line 93
in bitsandbytes csrc/ops.cu") rather than raising a catchable Python exception, so
in-process error handling cannot recover. At batch 48 the peak was 5.1 GB of 8 GB on
a laptop GPU whose display also consumes VRAM, and long generations pushed it over.

Mitigations applied here:
  * smaller batch (32 -> ~4.2 GB peak, measured)
  * PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True to cut fragmentation
  * a supervisor loop that restarts the worker; because 02_caption_qwen.py is
    resumable, a restart costs only the work in flight
  * a progress guard that gives up if two consecutive attempts add nothing, instead
    of restarting forever

Usage:
    python code/run_caption_until_done.py --per-sku 100
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import common as C


def caption_count(path: Path) -> int:
    if not path.exists():
        return 0
    try:
        with path.open("rb") as fh:
            return sum(1 for _ in fh)
    except OSError:
        return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-sku", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-pixels", type=int, default=256 * 256)
    ap.add_argument("--max-new-tokens", type=int, default=224)
    ap.add_argument("--splits", nargs="*", default=None)
    ap.add_argument("--target", type=int, default=None,
                    help="stop once this many captions exist (default: per_sku * 200)")
    ap.add_argument("--max-attempts", type=int, default=60)
    ap.add_argument("--stall-limit", type=int, default=2)
    args = ap.parse_args()

    C.set_utf8_stdout()
    env = dict(os.environ)
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["TRANSFORMERS_VERBOSITY"] = "error"
    env["PYTHONIOENCODING"] = "utf-8"

    worker = C.ROOT / "code" / "02_caption_qwen.py"
    cmd = [sys.executable, str(worker),
           "--per-sku", str(args.per_sku),
           "--batch-size", str(args.batch_size),
           "--max-pixels", str(args.max_pixels),
           "--max-new-tokens", str(args.max_new_tokens)]
    if args.splits:
        cmd += ["--splits", *args.splits]

    target = args.target or args.per_sku * 200
    C.log(f"supervisor start | target={target} captions | cmd={' '.join(cmd[1:])}")

    stalls = 0
    prev = caption_count(C.CAPTIONS_JSONL)
    for attempt in range(1, args.max_attempts + 1):
        if prev >= target:
            C.log(f"target reached ({prev} >= {target}); stopping")
            return 0
        C.log(f"--- attempt {attempt} | have {prev} captions | {time.strftime('%H:%M:%S')}")
        t0 = time.time()
        proc = subprocess.run(cmd, cwd=str(C.ROOT), env=env)
        now = caption_count(C.CAPTIONS_JSONL)
        gained = now - prev
        C.log(f"--- attempt {attempt} exit={proc.returncode} gained={gained} "
              f"total={now} in {(time.time()-t0)/60:.1f} min")

        if proc.returncode == 0 and gained == 0:
            C.log("worker reported clean exit with no progress -> done")
            return 0
        if gained == 0:
            stalls += 1
            if stalls >= args.stall_limit:
                C.log(f"no progress in {stalls} attempts; giving up")
                return 2
        else:
            stalls = 0
        prev = now
        time.sleep(15)

    C.log("max attempts reached")
    return 3


if __name__ == "__main__":
    raise SystemExit(main())
