import glob
import json
import os
import zipfile

import numpy as np
import SimpleITK as sitk

SUB = "/home/vincent/DATA/nextrt_submissions"
IN_ROOT = "/home/vincent/DATA/PUBLIC/SynthRAD2025/Task2"

expected = {}
for anat in ("AB", "TH", "HN"):
    for p in sorted(glob.glob(os.path.join(IN_ROOT, anat, "*", "cbct.mha"))):
        expected[os.path.basename(os.path.dirname(p))] = anat
print("expected patients: {} ({})".format(
    len(expected),
    ", ".join("{}x{}".format(a, sum(1 for v in expected.values() if v == a))
              for a in ("AB", "TH", "HN"))))

for run in ("nafnet2d_lska_ep61", "nafnet3d_lska_ep49"):
    zp = os.path.join(SUB, run + ".zip")
    zf = zipfile.ZipFile(zp)
    names = zf.namelist()
    bad = zf.testzip()
    stems = {n[4:-4] for n in names if n.startswith("sct_") and n.endswith(".mha")}
    missing = sorted(set(expected) - stems)
    extra = sorted(stems - set(expected))
    print("\n{}.zip  {:.0f} MB".format(run, os.path.getsize(zp) / 1e6))
    print("  entries={}  sct_*.mha={}  corrupt={}  missing={}  extra={}  {}".format(
        len(names), len(stems), bad, len(missing), len(extra),
        "OK" if not bad and not missing and not extra else "PROBLEM"))

    meta_p = os.path.join(SUB, run, "submission_meta.json")
    if os.path.exists(meta_p):
        meta = json.load(open(meta_p))
        per = {}
        for r in meta["patients"]:
            per.setdefault(r["anatomy"], []).append(r["mae_vs_cbct_hu"])
        print("  ckpt=ep{} model={} n={} ({:.0f} min)".format(
            meta["ckpt_epoch"], meta["model"], meta["n_patients"],
            meta["seconds"] / 60))
        print("  mean|pred-CBCT| by anatomy: " + "  ".join(
            "{}={:.1f}".format(a, np.mean(v)) for a, v in sorted(per.items())))

    # spot-check 3 decoded files against their input geometry
    for name in sorted(stems)[:3]:
        p = os.path.join(SUB, run, "sct", "sct_{}.mha".format(name))
        src = glob.glob(os.path.join(IN_ROOT, "*", name, "cbct.mha"))[0]
        out, ref = sitk.ReadImage(p), sitk.ReadImage(src)
        a = sitk.GetArrayFromImage(out)
        same = (out.GetSize() == ref.GetSize()
                and np.allclose(out.GetSpacing(), ref.GetSpacing())
                and np.allclose(out.GetOrigin(), ref.GetOrigin())
                and np.allclose(out.GetDirection(), ref.GetDirection()))
        print("    {}: geom={} {} HU[{:.0f},{:.0f}]".format(
            name, same, out.GetPixelIDTypeAsString(), a.min(), a.max()))
