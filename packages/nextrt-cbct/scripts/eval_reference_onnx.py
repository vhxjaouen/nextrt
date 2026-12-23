"""Score an external ONNX model (e.g. VJ016 ``cbct2ct.onnx``) with NextRT metrics.

Uses exactly the same inference path as training-time validation
(``predict_volume_2d``: 256x256 Gaussian sliding windows, overlap 0.25) and the
same HU-space masked metrics, so the numbers are directly comparable to a run's
``val_*`` / ``bench_*`` log entries.

Example::

    python scripts/eval_reference_onnx.py \
        -c configs/rrdb2d_abth_nongf.yaml \
        --onnx /path/to/cbct2ct.onnx \
        --out results/vj016_val20_abth.json

Scores belong in ``results/`` inside the repo (committed), never in a temp dir.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

from nextrt.cbct.config import Config
from nextrt.cbct.data.dataset import VolumeReader
from nextrt.cbct.data.prepare import load_index
from nextrt.cbct.metrics import format_result, volume_metrics
from nextrt.cbct.validate import predict_volume_2d


class OnnxModule(torch.nn.Module):
    """Thin torch wrapper so ``predict_volume_2d`` can drive an ORT session."""

    def __init__(self, path: str, providers=None):
        super().__init__()
        import onnxruntime as ort

        self.sess = ort.InferenceSession(
            path, providers=providers or ort.get_available_providers())
        self.inp = self.sess.get_inputs()[0]
        self.ort_in = self.inp.name
        active = self.sess.get_providers()
        print(f"onnx: {os.path.basename(path)}  providers={active}")

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.sess.run(None, {self.ort_in: x.detach().cpu().numpy().astype(np.float32)})[0]
        return torch.from_numpy(np.asarray(y))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", required=True)
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--anatomies", default="", help="comma list; default = config")
    ap.add_argument("--limit", type=int, default=0, help="cap subjects per anatomy")
    ap.add_argument("--out", default="")
    ap.add_argument("--providers", default="", help="comma list, e.g. CPUExecutionProvider")
    ap.add_argument("--backend", default="torch", choices=("torch", "ort"),
                    help="torch: import the ONNX initializers into the native "
                         "module and run on the GPU (fast); ort: ONNX Runtime")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--patch", type=int, default=256)
    ap.add_argument("--overlap", type=float, default=0.25)
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args(argv)

    cfg = Config.from_yaml(args.config)
    index = load_index(cfg)
    anatomies = (tuple(a.strip() for a in args.anatomies.split(",") if a.strip())
                 or cfg.data.anatomies)
    providers = ([p.strip() for p in args.providers.split(",") if p.strip()]
                 or None)

    recs = [r for r in index["subjects"].values()
            if r.get("split") == args.split and r.get("anatomy") in anatomies]
    recs.sort(key=lambda r: (r["anatomy"], r["uid"]))
    if args.limit:
        kept, per = [], {}
        for r in recs:
            n = per.get(r["anatomy"], 0)
            if n < args.limit:
                kept.append(r)
                per[r["anatomy"]] = n + 1
        recs = kept
    print(f"scoring {len(recs)} {args.split} volumes "
          f"({', '.join(sorted({r['anatomy'] for r in recs}))})")

    if args.backend == "torch":
        from nextrt.cbct.models.onnx_import import load_generator_from_onnx
        from nextrt.cbct.utils import resolve_device

        device = resolve_device(args.device)
        model = load_generator_from_onnx(cfg, args.onnx).to(device).eval()
        print(f"onnx: {os.path.basename(args.onnx)} imported into torch "
              f"({sum(p.numel() for p in model.parameters()) / 1e6:.2f} M params, "
              f"device={device})")
    else:
        device = torch.device("cpu")
        model = OnnxModule(args.onnx, providers)
    rows, t0 = [], time.time()
    for i, rec in enumerate(recs, 1):
        rdr = VolumeReader(rec)
        t1 = time.time()
        pred = predict_volume_2d(model, rdr.src(), device, batch_slices=args.batch,
                                 progress=False, patch=args.patch,
                                 overlap=args.overlap, sliding_window=True)
        m = volume_metrics(rdr.hu(np.clip(pred, -1.0, 1.0)), rdr.hu(rdr.tgt()),
                           rdr.mask())
        print(f"[{i}/{len(recs)}] {format_result(rec['uid'], m)}  "
              f"({time.time() - t1:.0f}s)", flush=True)
        rows.append({"uid": rec["uid"], "anatomy": rec["anatomy"],
                     **{k: float(getattr(m, k)) for k in ("mae_hu", "psnr_hu", "ssim")}})

    def mean_of(sel):
        if not sel:
            return None
        return {k: float(np.mean([r[k] for r in sel]))
                for k in ("mae_hu", "psnr_hu", "ssim")}

    per_anat = {a: mean_of([r for r in rows if r["anatomy"] == a])
                for a in sorted({r["anatomy"] for r in rows})}
    bench = [r for r in rows if r["uid"] in set(cfg.data.benchmark_subjects)]
    result = {
        "onnx": os.path.abspath(args.onnx),
        "backend": args.backend,
        "providers": (model.sess.get_providers()
                      if args.backend == "ort" else []),
        "split": args.split, "anatomies": list(anatomies),
        "patch": args.patch, "overlap": args.overlap,
        "n_subjects": len(rows),
        "overall": mean_of(rows),
        "per_anatomy": per_anat,
        "benchmark": {**({"n": len(bench)} if bench else {}),
                      **(mean_of(bench) or {})},
        "subjects": rows,
        "seconds": round(time.time() - t0, 1),
    }
    print("\n=== summary ===")
    for a, m in per_anat.items():
        print(f"  {a}: MAE={m['mae_hu']:.2f} HU  PSNR={m['psnr_hu']:.2f} dB  "
              f"SSIM={m['ssim']:.3f}")
    ov = result["overall"]
    print(f"  ALL({len(rows)}): MAE={ov['mae_hu']:.2f} HU  "
          f"PSNR={ov['psnr_hu']:.2f} dB  SSIM={ov['ssim']:.3f}")
    if bench:
        b = result["benchmark"]
        print(f"  benchmark({len(bench)}): MAE={b['mae_hu']:.2f} HU  "
              f"PSNR={b['psnr_hu']:.2f} dB  SSIM={b['ssim']:.3f}")

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as fh:
            json.dump(result, fh, indent=1)
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
