#!/usr/bin/env python3
"""Status board for the NextRT training runs.

Usage::

    python scripts/monitor_runs.py                 # default: the AB+TH pair
    python scripts/monitor_runs.py --run NAME ...   # explicit run dirs
    python scripts/monitor_runs.py --root DIR

Reads ``<root>/<run>/log.jsonl`` only, so it never touches the GPUs.
Everything it prints is derived from the logged records; nothing is inferred.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

DEFAULT_ROOT = "/home/vincent/DATA/nextrt_runs"
DEFAULT_ACTIVE = [
    ("GPU0", "nafnet3d_softwin_abthhn", "3D Hypothesis A: Soft-Window [-200,300]HU + Charb1x1 + EMA"),
    ("GPU1", "nafnet3d_cap29_abthhn", "3D CAPACITY probe: middle 4->12, 29.06M (warm=ctrl ep8 44.29)"),
]
REFERENCE = [
    ("GPU1", "nafnet3d_triplet_abthhn", "3D Hypothesis B CONTROL: Triplet + EMA (best ep8 44.29 HU)"),
    ("GPU1", "nafnet3d_sobel_abthhn", "3D-Sharp Sobel=5000 parent (best ep36 45.83 HU)"),
    ("GPU0", "nafnet2d59_sobel_abthhn", "2.5D-9 Sobel=5000 (best ep43 44.58 HU)"),
    ("GPU0", "nafnet2d59_sharp_abthhn", "2.5D-9 NGF-weighted (best ep39 44.72 HU)"),
    ("GPU1", "nafnet3d_sharp_gan_abthhn", "3D-Sharp NGF-weighted (best ep43 48.33 HU)"),
]
VJ = {
    20: dict(mae=61.36, psnr=31.88, ssim=0.894, desc="AB 59.6, TH 63.1"),
    30: dict(mae=70.29, psnr=30.90, ssim=0.885, desc="AB 59.6, TH 63.1, HN 88.1"),
}


def gpu_state():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,"
                              "temperature.gpu", "--format=csv,noheader"],
            text=True, timeout=10)
        return [l.strip() for l in out.strip().splitlines()]
    except Exception as e:  # noqa: BLE001
        return [f"nvidia-smi unavailable: {e}"]


def load(root, name):
    p = os.path.join(root, name, "log.jsonl")
    if not os.path.exists(p):
        return None, 0.0
    rows = [json.loads(l) for l in open(p) if l.strip()]
    age = time.time() - os.path.getmtime(p)
    return ([r for r in rows if r.get("kind") == "train"],
            [r for r in rows if r.get("kind") == "step"]), age


def fmt_row(r):
    ab, th, hn = r.get("val_AB_mae_hu"), r.get("val_TH_mae_hu"), r.get("val_HN_mae_hu")
    if ab is not None and th is not None and hn is not None:
        per = f"{ab:5.1f} / {th:5.1f} / {hn:5.1f}"
    elif ab is not None and th is not None:
        per = f"{ab:5.1f} / {th:5.1f} /     -"
    else:
        per = "    -   "
    mae = r.get("val_mae_hu", float("nan"))
    n = r.get("val_n_subjects", 20)
    vj_ref = VJ.get(n, VJ[20])["mae"]
    delta = f"{mae - vj_ref:+6.1f}" if mae == mae else "     -"
    return (f"   {r['epoch']:2d} | {r.get('sec', 0):9.0f} | {r.get('g', 0):8.1f} | "
            f"{r.get('d', 0):5.3f} | {mae:10.1f} | {delta} | "
            f"{r.get('val_psnr_hu', float('nan')):6.2f} | {r.get('val_ssim', float('nan')):.3f} | "
            f"{per} | {n}")


def report(root, tag, name, arch, live=True):
    got, age = load(root, name)
    print(f"\n{tag}  {name}  [{arch}]")
    if got is None:
        print("   no log yet")
        return
    tr, st = got
    vs = [r for r in tr if "val_mae_hu" in r]
    print(f"   cycles done: {len(tr)}   val rows: {len(vs)}")
    if vs:
        n_sub = vs[-1].get("val_n_subjects", 20)
        vj = VJ.get(n_sub, VJ[20])
        print(f"   VJ016 on these same {n_sub} volumes: "
              f"MAE {vj['mae']:.2f} HU  ({vj['desc']})")
        print("   ep |  sec/cyc  |     G    |   D   | val MAE-HU |  dVJ016 |  PSNR  |  SSIM  | AB / TH / HN       | n")
        for r in vs:
            print(fmt_row(r))
        b = min(vs, key=lambda r: r["val_mae_hu"])
        print(f"   best: ep{b['epoch']} {b['val_mae_hu']:.1f} HU "
              f"({b['val_mae_hu'] - vj['mae']:+.1f} vs VJ016) "
              f"{b.get('val_psnr_hu', float('nan')):.2f} dB / "
              f"{b.get('val_ssim', float('nan')):.3f}")
    if st:
        last = st[-1]
        prev = [r for r in st if r["epoch"] == last["epoch"] and r["step"] < last["step"]]
        if prev:
            avg = (last["t"] - prev[-1]["t"]) / max(last["step"] - prev[-1]["step"], 1)
        else:
            avg = last["t"] / max(last["step"], 1)
        cfg_p = os.path.join(root, name, "config.yaml")
        cyc_steps = 2500
        if os.path.exists(cfg_p):
            for line in open(cfg_p):
                if "max_steps_per_epoch:" in line:
                    try:
                        cyc_steps = int(line.split(":", 1)[1].strip()) or 2500
                    except ValueError:
                        pass
        eta = (cyc_steps - last["step"]) * avg / 60.0
        flag = "   ** STALE **" if live and age > 900 else ""
        print(f"   now: ep{last['epoch']} step {last['step']}/{cyc_steps} ({avg:.3f} s/step, "
              f"~{eta:.0f} min to next val)  G={last.get('g', 0):.0f}  "
              f"log_age={age / 60:.1f} min{flag}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--run", action="append", default=None,
                    help="run dir name to show as active (repeatable)")
    ap.add_argument("--no-reference", action="store_true",
                    help="suppress the old 4-volume-val runs (they are not "
                         "comparable to the current 20-volume numbers)")
    args = ap.parse_args(argv)

    print(f"time: {time.strftime('%Y-%m-%d %H:%M:%S')}   root: {args.root}")
    for g in gpu_state():
        print(f"  {g}")
    active = ([(f"GPU{i}", n, "") for i, n in enumerate(args.run)]
              if args.run else DEFAULT_ACTIVE)
    for tag, name, arch in active:
        report(args.root, tag, name, arch)
    if not args.no_reference:
        print("\n--- reference (previous 4-volume-val runs) ---")
        for tag, name, arch in REFERENCE:
            report(args.root, tag, name, arch, live=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
