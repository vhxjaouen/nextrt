"""Render side-by-side PNG montages so prediction quality can be judged by eye.

No matplotlib/PIL dependency: PNG is written with zlib directly (8-bit grey).

Each PNG is one patient, with rows = [CBCT, ground-truth CT, <model>...] and
columns = [axial, coronal, sagittal]. Coronal/sagittal panels are scaled along Z
by the slice-spacing ratio (3 mm / 1 mm) so anatomy is not squashed - this is the
view where slice-to-slice consistency is actually visible.

Usage::

    python scripts/preview_predictions.py --n 5 \
        --model 2d5_ngf:configs/nafnet2d59_sharp_abthhn.yaml:/path/best.pt \
        --model 2d5_sobel:configs/nafnet2d59_sobel_abthhn.yaml:/path/best.pt
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import zlib

import numpy as np
import torch

from nextrt.cbct.config import Config
from nextrt.cbct.data.dataset import VolumeReader
from nextrt.cbct.data.prepare import load_index
from nextrt.cbct.models.registry import build_generator, is_3d_model
from nextrt.cbct.utils import resolve_device
from nextrt.cbct.validate import (predict_volume_2d, predict_volume_2d5,
                             predict_volume_3d)

WIN_LO, WIN_HI = -200.0, 300.0      # soft-tissue window


def write_png_gray(path: str, img: np.ndarray) -> None:
    """8-bit greyscale PNG from a uint8 (H, W) array."""
    h, w = img.shape
    raw = b"".join(b"\x00" + img[r].tobytes() for r in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0)
    with open(path, "wb") as fh:
        fh.write(b"\x89PNG\r\n\x1a\n")
        fh.write(chunk(b"IHDR", ihdr))
        fh.write(chunk(b"IDAT", zlib.compress(raw, 6)))
        fh.write(chunk(b"IEND", b""))


def to_u8(vol_hu: np.ndarray) -> np.ndarray:
    x = (vol_hu.astype(np.float32) - WIN_LO) / (WIN_HI - WIN_LO)
    return (np.clip(x, 0.0, 1.0) * 255.0).astype(np.uint8)


def scale_z(img: np.ndarray, ratio: float) -> np.ndarray:
    """Repeat rows so a (z, s) plane keeps physical aspect."""
    if ratio <= 1.01:
        return img
    reps = int(round(ratio))
    return np.repeat(img, reps, axis=0)


def pad_to(imgs: list, height: int) -> list:
    out = []
    for im in imgs:
        if im.shape[0] < height:
            im = np.pad(im, ((0, height - im.shape[0]), (0, 0)), mode="constant")
        out.append(im)
    return out


def montage(panels: list, sep: int = 3) -> np.ndarray:
    """panels: list of rows, each a list of (H, W) uint8 arrays."""
    rows = []
    for row in panels:
        h = max(p.shape[0] for p in row)
        row = pad_to(row, h)
        rows.append(np.concatenate([np.pad(p, ((0, 0), (0, sep)), constant_values=255)
                                    for p in row], axis=1))
    width = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((0, 0), (0, width - r.shape[1])), constant_values=255)
            for r in rows]
    out = rows[0]
    for r in rows[1:]:
        out = np.concatenate([out, np.full((sep, width), 255, np.uint8), r], axis=0)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True,
                    help="name:config:ckpt")
    ap.add_argument("--n", type=int, default=5, help="volumes per anatomy")
    ap.add_argument("--anatomies", default="AB,TH")
    ap.add_argument("--split", default="val")
    ap.add_argument("--out", default="/home/vincent/DATA/nextrt_preview")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)

    index = load_index(Config.from_yaml(args.model[0].split(":")[1]))
    device = resolve_device(args.device)
    anats = [a.strip() for a in args.anatomies.split(",") if a.strip()]
    recs = []
    for a in anats:
        pool = sorted([r for r in index["subjects"].values()
                       if r.get("split") == args.split and r.get("anatomy") == a],
                      key=lambda r: r["uid"])
        recs.extend(pool[: args.n])
    print(f"{len(recs)} volumes: "
          + ", ".join(f"{a}x{sum(1 for r in recs if r['anatomy'] == a)}" for a in anats))

    models = []
    for spec in args.model:
        name, cfg_p, ck_p = spec.split(":")
        cfg = Config.from_yaml(cfg_p)
        gen = build_generator(cfg)
        ck = torch.load(ck_p, map_location="cpu", weights_only=False)
        gen.load_state_dict(ck["gen"])
        gen.to(device).eval()
        three_d = is_3d_model(cfg)
        n2d5 = (cfg.model.in_channels if (not three_d and cfg.model.in_channels > 1
                                         and cfg.model.in_channels % 2 == 1) else 0)
        models.append((name, cfg, gen, three_d, n2d5))
        print(f"  {name}: {cfg.model.name} epoch={ck.get('epoch')} "
              f"{'3D' if three_d else f'2.5D({n2d5})' if n2d5 else '2D'}")

    os.makedirs(args.out, exist_ok=True)
    readme = ["Row order per PNG: CBCT, ground-truth CT, " +
              ", ".join(m[0] for m in models),
              f"Columns: axial (middle body slice), coronal, sagittal.",
              f"Window: [{WIN_LO:.0f}, {WIN_HI:.0f}] HU. Coronal/sagittal rows are "
              f"Z-scaled by the 3mm/1mm spacing ratio.", ""]
    written = []
    for rec in recs:
        rdr = VolumeReader(rec)
        src = rdr.src()
        ref = rdr.hu(rdr.tgt())
        mask = rdr.mask()
        rec_z = rec.get("spacing") or [1.0, 1.0, 3.0]
        zr = float(rec_z[2]) / max(float(rec_z[0]), 1e-6)

        panels = []
        # pick views from the ground truth's body extent
        body = mask if mask is not None else (ref > -500)
        zc = int(np.argmax(body.sum(axis=(1, 2))))
        yc = int(np.argmax(body.sum(axis=(0, 2))))
        xc = int(np.argmax(body.sum(axis=(0, 1))))

        def views(vol_hu):
            axial = to_u8(vol_hu[zc])
            cor = scale_z(to_u8(vol_hu[:, yc, :]), zr)
            sag = scale_z(to_u8(vol_hu[:, :, xc]), zr)
            return [axial, cor, sag]

        panels[0] = views(rdr.hu(src))
        panels.append(views(ref))
        for name, cfg, gen, three_d, n2d5 in models:
            if three_d:
                pred = predict_volume_3d(gen, src, device, patch=cfg.train.patch,
                                         patch_z=cfg.model.patch_z, batch_slabs=2)
            elif n2d5:
                pred = predict_volume_2d5(gen, src, device, n_slices=n2d5,
                                          batch_slices=8, patch=cfg.train.patch)
            else:
                pred = predict_volume_2d(gen, src, device, batch_slices=16,
                                         patch=cfg.train.patch)
            panels.append(views(rdr.hu(np.clip(pred, -1.0, 1.0))))
            print(f"  {rec['uid']} {name} done", flush=True)

        img = montage(panels)
        p = os.path.join(args.out, f"cmp_{rec['uid']}.png")
        write_png_gray(p, img)
        written.append(p)
        print(f"  wrote {p} {img.shape}", flush=True)

    with open(os.path.join(args.out, "README.txt"), "w") as fh:
        fh.write("\n".join(readme) + "\nfiles: " + ", ".join(
            os.path.basename(p) for p in written) + "\n")
    print(f"\n{len(written)} montages in {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
