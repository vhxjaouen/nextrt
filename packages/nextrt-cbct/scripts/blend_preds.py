"""Fit and score a convex blend (ensemble) of dumped CBCT->CT predictions.

Works on the ``<out>/<name>/<uid>.npy`` trees written by ``dump_preds.py``.

Two jobs:
  * ``--fit``    : find the weights that minimise masked MAE on a split. The
                   search runs on cached error vectors, so it is cheap.
  * ``--weights``: score an explicit weight vector with full metrics (MAE,
                   PSNR, SSIM per anatomy, plus through-plane edge coherence).

The protocol that matters: fit on ``val``, then score the SAME weights on
``test``. ``test`` has never been used for any decision in this project, so it
is the only honest read on whether the blend generalises.

Example::

    python scripts/blend_preds.py --out /home/vincent/DATA/nextrt_ens \
        --split val --members softwin_ep6,triplet_ep8,2d59_ep43 --fit
    python scripts/blend_preds.py --out /home/vincent/DATA/nextrt_ens \
        --split test --members softwin_ep6,triplet_ep8,2d59_ep43 --weights .4,.4,.2
"""

from __future__ import annotations

import argparse
import itertools
import json
import os

import numpy as np


def _cache_path(out, split, members):
    key = "-".join(members)
    return os.path.join(out, f"_err_{split}_{key}.npz")


def load_errors(out, split, members, index_path, anat=None):
    """Return (E, uids, shapes) with E of shape (n_members, n_masked_voxels)."""
    cp = _cache_path(out, split, members)
    if os.path.isfile(cp):
        z = np.load(cp, allow_pickle=False)
        if "E" in z:
            return z["E"], list(z["uids"]), None

    from nextrt.cbct.data.dataset import VolumeReader

    index = json.load(open(index_path))
    recs = [r for r in index["subjects"].values() if r.get("split") == split]
    recs.sort(key=lambda r: r["uid"])
    per_member = []
    for name in members:
        d = os.path.join(out, name)
        if not os.path.isdir(d):
            raise SystemExit(f"missing member dir: {d}")
        per_member.append(d)

    uids, chunks = [], [[] for _ in members]
    no_mask, no_pred = [], []
    for rec in recs:
        uid = rec["uid"]
        files = [os.path.join(d, f"{uid}.npy") for d in per_member]
        if not all(os.path.isfile(f) for f in files):
            no_pred.append(uid)
            continue
        reader = VolumeReader(rec)
        mask = reader.mask()
        if mask is None:
            no_mask.append(uid)
            continue
        ref = reader.hu(reader.tgt())
        ok = True
        errs = []
        for f in files:
            p = np.load(f).astype(np.float32)
            if p.shape != ref.shape:
                ok = False
                break
            errs.append((p - ref)[mask])
        if not ok:
            continue
        for i, e in enumerate(errs):
            chunks[i].append(e)
        uids.append(uid)
    E = np.stack([np.concatenate(c) for c in chunks]) if uids else np.zeros((len(members), 0))
    if no_mask:
        print(f"   WARNING: {len(no_mask)} volumes have NO cached body mask and were "
              f"skipped (e.g. {no_mask[:3]}). MAE over air is meaningless - fix the "
              f"cache before trusting any number here.")
    if no_pred:
        print(f"   note: {len(no_pred)} volumes have no prediction dump yet")
    np.savez(cp, E=E, uids=np.array(uids))
    print(f"cached error vectors -> {cp}  ({E.shape[0]} members x {E.shape[1]:,} voxels)")
    return E, uids, None


def mae_of(E, w):
    return float(np.abs(w @ E).mean())


def fit_weights(E, step=0.05, passes=4):
    """Coordinate descent over the simplex, minimising masked MAE."""
    k = E.shape[0]
    w = np.full(k, 1.0 / k)
    best = mae_of(E, w)
    grid = np.arange(0.0, 1.0001, step)
    for _ in range(passes):
        improved = False
        for i in range(k):
            for v in grid:
                if v == w[i]:
                    continue
                rest = 1.0 - v
                s = w.sum() - w[i]
                if s <= 0:
                    continue
                cand = w.copy()
                cand[i] = v
                for j in range(k):
                    if j != i:
                        cand[j] = w[j] * rest / s
                m = mae_of(E, cand)
                if m < best - 1e-6:
                    best, w, improved = m, cand, True
        if not improved:
            break
    return w, best


def score(out, split, members, w, index_path, split_name=None, coherence=True):
    from nextrt.cbct.data.dataset import VolumeReader
    from nextrt.cbct.metrics import volume_metrics, z_edge_coherence

    index = json.load(open(index_path))
    recs = {r["uid"]: r for r in index["subjects"].values()
            if r.get("split") == split}
    per_anat: dict = {}
    zc = []
    used = 0
    no_mask = []
    for uid in sorted(recs):
        files = [os.path.join(out, m, f"{uid}.npy") for m in members]
        if not all(os.path.isfile(f) for f in files):
            continue
        rec = recs[uid]
        reader = VolumeReader(rec)
        mask = reader.mask()
        if mask is None:
            # Scoring over the whole volume (mostly air) silently deflates MAE
            # by ~15 HU. Never do it.
            no_mask.append(uid)
            continue
        ref = reader.hu(reader.tgt())
        preds = [np.load(f).astype(np.float32) for f in files]
        if any(p.shape != ref.shape for p in preds):
            continue
        blend = np.zeros_like(ref, dtype=np.float32)
        for wi, p in zip(w, preds):
            blend += wi * p
        m = volume_metrics(blend, ref, mask)
        per_anat.setdefault(rec["anatomy"], []).append(m)
        if coherence:
            try:
                zc.append(z_edge_coherence(blend, ref, mask))
            except Exception:  # noqa: BLE001
                pass
        used += 1
    if not used:
        return None
    if no_mask:
        raise SystemExit(f"{len(no_mask)} volumes in split '{split}' have no cached "
                         f"body mask (e.g. {no_mask[:3]}); refusing to score over air.")
    allm = [m for v in per_anat.values() for m in v]
    out_d = {
        "split": split_name or split,
        "members": members,
        "weights": [float(x) for x in w],
        "n": used,
        "mae_hu": float(np.mean([m.mae_hu for m in allm])),
        "psnr_hu": float(np.mean([m.psnr_hu for m in allm])),
        "ssim": float(np.mean([m.ssim for m in allm])),
        "per_anatomy": {a: {"mae_hu": float(np.mean([m.mae_hu for m in v])),
                            "psnr_hu": float(np.mean([m.psnr_hu for m in v])),
                            "ssim": float(np.mean([m.ssim for m in v]))}
                        for a, v in per_anat.items()},
    }
    if zc:
        for k in zc[0]:
            vals = [z[k] for z in zc if k in z]
            if vals and isinstance(vals[0], (int, float)):
                out_d[k] = float(np.mean(vals))
    return out_d


def _fmt(d):
    if d is None:
        return "   (no predictions found)\n"
    pa = "  ".join(f"{a}={v['mae_hu']:.1f}" for a, v in sorted(
        d.get("per_anatomy", {}).items()))
    extra = ""
    if "z_grad_ratio" in d:
        extra = f"  zgrad_ratio={d['z_grad_ratio']:.3f}"
    return (f"   MAE={d['mae_hu']:6.2f} HU  PSNR={d['psnr_hu']:6.2f} dB  "
            f"SSIM={d['ssim']:.4f}  n={d['n']}  [{pa}]{extra}\n"
            f"   weights={[round(x, 3) for x in d['weights']]}\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--members", required=True, help="comma-separated member names")
    ap.add_argument("--weights", default="", help="comma-separated, sums to 1")
    ap.add_argument("--fit", action="store_true")
    ap.add_argument("--test-split", default="", help="score fitted weights here too")
    ap.add_argument("--index", default="/home/vincent/DATA/nextrt_cache/index.json")
    ap.add_argument("--json-out", default="")
    args = ap.parse_args(argv)

    members = [m.strip() for m in args.members.split(",") if m.strip()]
    report = []

    print(f"=== single members on {args.split} ===")
    E, uids, _ = load_errors(args.out, args.split, members, args.index)
    if E.shape[1] == 0:
        raise SystemExit("no complete volumes found")
    k = len(members)
    for i, name in enumerate(members):
        w = np.zeros(k)
        w[i] = 1.0
        d = score(args.out, args.split, members, w, args.index)
        if d:
            print(f" {name}")
            print(_fmt(d))
            report.append({"label": f"{name} (solo)", **d})

    w = None
    if args.fit:
        print(f"=== fitting on {args.split} (masked MAE, coordinate descent) ===")
        # seed with the best solo member
        solos = [mae_of(E, np.eye(k)[i]) for i in range(k)]
        w0 = np.eye(k)[int(np.argmin(solos))]
        w, mae = fit_weights(E, step=0.05)
        if mae_of(E, w0) < mae:
            w, mae = w0, mae_of(E, w0)
        print(f"   best weights {[round(float(x), 3) for x in w]}  "
              f"-> {mae:.3f} HU (best solo {min(solos):.3f})")
    if args.weights:
        vals = [float(x) for x in args.weights.split(",")]
        if len(vals) != k:
            raise SystemExit(f"--weights needs {k} values")
        s = sum(vals)
        w = np.array([v / s for v in vals])

    if w is not None:
        print(f"=== blend on {args.split} ===")
        d = score(args.out, args.split, members, w, args.index)
        print(_fmt(d))
        if d:
            report.append({"label": f"blend@{args.split}", **d})
        if args.test_split:
            print(f"=== same weights, held-out {args.test_split} ===")
            d2 = score(args.out, args.test_split, members, w, args.index)
            print(_fmt(d2))
            if d2:
                report.append({"label": f"blend@{args.test_split}", **d2})
            for i, name in enumerate(members):
                wi = np.zeros(k)
                wi[i] = 1.0
                ds = score(args.out, args.test_split, members, wi, args.index)
                if ds:
                    print(f" {name} (solo, {args.test_split})")
                    print(_fmt(ds))
                    report.append({"label": f"{name} solo@{args.test_split}", **ds})
    if args.json_out:
        json.dump(report, open(args.json_out, "w"), indent=1)
        print(f"wrote {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
