"""Diagnose the leaderboard 69.3 HU score by decomposing:
  1. Out-of-domain HN error (on the 10 held-out HN val volumes).
  2. Target-definition offset on AB+TH+HN: official `ct.nii.gz` (what the
     SynthRAD2025 leaderboard server scores against) vs `ct_pTVreg_v2.nii.gz`
     (what our models and VJ016 were trained/validated on).
"""
import json
import os
import nibabel as nib
import numpy as np
import torch

from nextrt.cbct.config import Config
from nextrt.cbct.data.dataset import VolumeReader
from nextrt.cbct.data.prepare import _to_zyx
from nextrt.cbct.metrics import volume_metrics
from nextrt.cbct.models.onnx_import import load_generator_from_onnx
from nextrt.cbct.models.registry import build_generator
from nextrt.cbct.validate import predict_volume_2d, predict_volume_3d

RAW_ROOT = "/home/jet/pCloudDrive/DATASETS/PUBLIC/SynthRAD2025/DATASET/synthRAD2025_Task2_Train/Task2"


def load_official_ct_hu(rec):
    anat = rec["anatomy"]
    subj = rec["uid"].split("_", 1)[1]
    p = os.path.join(RAW_ROOT, anat, subj, "ct.nii.gz")
    arr_xyz = np.asanyarray(nib.load(p).dataobj, dtype=np.float32)
    return _to_zyx(arr_xyz)


def main():
    idx = json.load(open("/home/jet/DATA/nextrt_cache/index.json"))
    device = torch.device("cuda")

    cfg_vj = Config.from_yaml("configs/rrdb2d_abth_nongf.yaml")
    vj = load_generator_from_onnx(
        cfg_vj, "/home/jet/GITHUB/latimsnap/Submodules/cbctdenoise/specs/cbct2ct.onnx"
    ).to(device).eval()

    cfg_2d = Config.from_yaml("/home/jet/DATA/nextrt_runs/nafnet2d_lska_abth/config.yaml")
    g2d = build_generator(cfg_2d).to(device).eval()
    g2d.load_state_dict(
        torch.load("/home/jet/DATA/nextrt_runs/nafnet2d_lska_abth/best.pt",
                   map_location="cpu", weights_only=False)["gen"])

    cfg_3d = Config.from_yaml("/home/jet/DATA/nextrt_runs/nafnet3d_lska_abth/config.yaml")
    g3d = build_generator(cfg_3d).to(device).eval()
    g3d.load_state_dict(
        torch.load("/home/jet/DATA/nextrt_runs/nafnet3d_lska_abth/best.pt",
                   map_location="cpu", weights_only=False)["gen"])

    val_recs = sorted(
        [r for r in idx["subjects"].values() if r["split"] == "val"],
        key=lambda r: (r["anatomy"], r["uid"]))

    by_anat = {}
    for r in val_recs:
        rdr = VolumeReader(r)
        src = rdr.src()
        ref_ptv = rdr.hu(rdr.tgt())
        ref_off = load_official_ct_hu(r)
        mask = rdr.mask()

        p_vj = rdr.hu(np.clip(
            predict_volume_2d(vj, src, device, batch_slices=16, patch=256), -1, 1))
        p_2d = rdr.hu(np.clip(
            predict_volume_2d(g2d, src, device, batch_slices=16, patch=256), -1, 1))
        p_3d = rdr.hu(np.clip(
            predict_volume_3d(g3d, src, device, patch=256, patch_z=16, batch_slabs=4), -1, 1))

        row = {
            "uid": r["uid"],
            "vj_ptv": volume_metrics(p_vj, ref_ptv, mask).mae_hu,
            "2d_ptv": volume_metrics(p_2d, ref_ptv, mask).mae_hu,
            "3d_ptv": volume_metrics(p_3d, ref_ptv, mask).mae_hu,
            "vj_off": volume_metrics(p_vj, ref_off, mask).mae_hu,
            "2d_off": volume_metrics(p_2d, ref_off, mask).mae_hu,
            "3d_off": volume_metrics(p_3d, ref_off, mask).mae_hu,
            "ptv_vs_off": volume_metrics(ref_ptv, ref_off, mask).mae_hu,
        }
        by_anat.setdefault(r["anatomy"], []).append(row)
        print(f"  {r['uid']:12s} | vs pTVreg_v2: VJ={row['vj_ptv']:5.1f} 2D={row['2d_ptv']:5.1f} 3D={row['3d_ptv']:5.1f}"
              f" | vs official ct.nii.gz: VJ={row['vj_off']:5.1f} 2D={row['2d_off']:5.1f} 3D={row['3d_off']:5.1f}"
              f" (|pTV-off|={row['ptv_vs_off']:5.1f})", flush=True)

    print("\n=== SUMMARY ACROSS 30 HELD-OUT VAL VOLUMES (10 AB + 10 TH + 10 HN) ===")
    all_rows = []
    for anat in ("AB", "TH", "HN"):
        rows = by_anat[anat]
        all_rows.extend(rows)
        print(f"  {anat} (n={len(rows)}):")
        print(f"    vs pTVreg_v2 (our target)   : VJ016={np.mean([x['vj_ptv'] for x in rows]):5.2f} | "
              f"NAFNet2D={np.mean([x['2d_ptv'] for x in rows]):5.2f} | "
              f"NAFNet3D={np.mean([x['3d_ptv'] for x in rows]):5.2f}")
        print(f"    vs official ct (leaderboard): VJ016={np.mean([x['vj_off'] for x in rows]):5.2f} | "
              f"NAFNet2D={np.mean([x['2d_off'] for x in rows]):5.2f} | "
              f"NAFNet3D={np.mean([x['3d_off'] for x in rows]):5.2f}  "
              f"(|pTVreg_v2 - official ct| = {np.mean([x['ptv_vs_off'] for x in rows]):5.2f} HU)")

    print("\n  OVERALL 30 VOLUMES (AB + TH + HN):")
    print(f"    vs pTVreg_v2 (our target)   : VJ016={np.mean([x['vj_ptv'] for x in all_rows]):5.2f} | "
          f"NAFNet2D={np.mean([x['2d_ptv'] for x in all_rows]):5.2f} | "
          f"NAFNet3D={np.mean([x['3d_ptv'] for x in all_rows]):5.2f}")
    print(f"    vs official ct (leaderboard): VJ016={np.mean([x['vj_off'] for x in all_rows]):5.2f} | "
          f"NAFNet2D={np.mean([x['2d_off'] for x in all_rows]):5.2f} | "
          f"NAFNet3D={np.mean([x['3d_off'] for x in all_rows]):5.2f}")

    json.dump({"by_anatomy": by_anat}, open("results/val30_ptv_vs_official_ct.json", "w"), indent=2)


if __name__ == "__main__":
    main()
