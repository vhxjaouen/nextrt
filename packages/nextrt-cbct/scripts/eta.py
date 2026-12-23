#!/usr/bin/env python3
"""Estimated time to the next validation cycle for each run.

``log.jsonl`` records ``t`` as cumulative run time, so the s/step rate has to be
taken from two step records inside the same epoch (a naive t/step ratio is wrong
after the first cycle).
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timedelta

DEFAULT_ROOT = "/home/vincent/DATA/nextrt_runs"
DEFAULT_RUNS = ["nafnet2d_lska_abth", "rrdb2d_lska_v2_abth"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--run", action="append", default=None)
    ap.add_argument("--steps", type=int, default=2500, help="steps per val cycle")
    ap.add_argument("--cycles", type=int, default=2,
                    help="how many cycles ahead to project")
    args = ap.parse_args(argv)

    for i, name in enumerate(args.run or DEFAULT_RUNS):
        p = os.path.join(args.root, name, "log.jsonl")
        if not os.path.exists(p):
            print(f"GPU{i} {name}: no log")
            continue
        st = [json.loads(l) for l in open(p) if l.strip()]
        st = [r for r in st if r.get("kind") == "step"]
        if not st:
            print(f"GPU{i} {name}: no step records yet")
            continue
        last = st[-1]
        prev = [r for r in st
                if r["epoch"] == last["epoch"] and r["step"] < last["step"]]
        avg = ((last["t"] - prev[-1]["t"]) / max(last["step"] - prev[-1]["step"], 1)
               if prev else last["t"] / max(last["step"], 1))
        t_last = datetime.fromtimestamp(os.path.getmtime(p))
        now = datetime.now()
        print(f"GPU{i} {name}: ep{last['epoch']} {last['step']}/{args.steps} "
              f"@ {avg:.3f} s/step")
        eta = t_last + timedelta(seconds=(args.steps - last["step"]) * avg)
        for c in range(args.cycles):
            print(f"   ep{last['epoch'] + c} val ~ {eta:%H:%M} "
                  f"(in {(eta - now).total_seconds() / 60:.0f} min)")
            eta += timedelta(seconds=args.steps * avg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
