"""Mask out background (`mask <= 0` -> `-1000` HU), rewrite sCT `.mha` files as
compressed `int16`, and build the submission zip.

Because SynthRAD2025 evaluates strictly inside `mask.mha` and background air is
constant `-1000` HU, zeroing the background noise outside `mask.mha` shrinks the
deflate-compressed `.mha` files ~3x while leaving every evaluated inside-mask
voxel untouched.
"""
import glob
import os
import sys
import zipfile

import numpy as np
import SimpleITK as sitk

DEFAULT_INPUT_ROOT = "/home/vincent/DATA/PUBLIC/SynthRAD2025/Task2"


def main():
    sct_dir = sys.argv[1]
    zip_path = sys.argv[2]
    input_root = sys.argv[3] if len(sys.argv) > 3 else DEFAULT_INPUT_ROOT

    files = sorted(glob.glob(os.path.join(sct_dir, "*.mha")))
    print(f"{len(files)} files in {sct_dir} (mask root: {input_root})")
    total = 0
    masked_count = 0
    for i, p in enumerate(files, 1):
        base = os.path.basename(p)
        patient = base[len("sct_"):-len(".mha")] if base.startswith("sct_") else base[:-4]
        img = sitk.ReadImage(p)
        a = np.rint(sitk.GetArrayFromImage(img)).astype(np.int16)

        mask_matches = glob.glob(os.path.join(input_root, "*", patient, "mask.mha"))
        if mask_matches:
            m_img = sitk.ReadImage(mask_matches[0])
            m_arr = sitk.GetArrayFromImage(m_img)
            if m_arr.shape == a.shape:
                a[m_arr <= 0] = -1000
                masked_count += 1

        out = sitk.GetImageFromArray(a)
        out.CopyInformation(img)
        sitk.WriteImage(out, p, useCompression=True)
        total += os.path.getsize(p)
        if i % 25 == 0 or i == len(files):
            print(f"  {i}/{len(files)} (masked={masked_count})  {total / 1e6:.0f} MB total",
                  flush=True)

    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in files:
            zf.write(p, arcname=os.path.basename(p))
    print(f"zip: {zip_path}  {os.path.getsize(zip_path) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
