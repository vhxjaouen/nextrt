import json
import sys

ROOT = "/home/vincent/DATA/nextrt_runs"
VJ = {20: 61.36, 30: 70.29}
RUNS = sys.argv[1:] or ["nafnet3d_softwin_abthhn", "nafnet3d_cap29_abthhn"]

for name in RUNS:
    rows = [json.loads(l) for l in
            open(f"{ROOT}/{name}/log.jsonl") if l.strip()]
    tr = [r for r in rows if r.get("kind") == "train" and "val_mae_hu" in r]
    if not tr:
        print(f"=== {name}: no val rows")
        continue
    print(f"=== {name}: {len(tr)} val rows")
    for r in tr[-8:]:
        n = r.get("val_n_subjects", 20)
        vj = VJ.get(n, 61.36)
        hn = r.get("val_HN_mae_hu")
        hn_str = f" HN={hn:5.1f}" if hn is not None else ""
        print("  ep{:3d} G={:7.1f} val={:6.2f} ({:+6.2f}) psnr={:6.2f} "
              "ssim={:.4f} AB={:5.1f} TH={:5.1f}{}".format(
                  r["epoch"], r["g"], r["val_mae_hu"],
                  r["val_mae_hu"] - vj, r["val_psnr_hu"], r["val_ssim"],
                  r["val_AB_mae_hu"], r["val_TH_mae_hu"], hn_str))
    b = min(tr, key=lambda r: r["val_mae_hu"])
    n = b.get("val_n_subjects", 20)
    vj = VJ.get(n, 61.36)
    hn = b.get("val_HN_mae_hu")
    hn_str = f" HN={hn:.1f}" if hn is not None else ""
    print("  BEST ep{} {:.2f} HU ({:+.2f}) psnr={:.2f} ssim={:.4f} "
          "AB={:.1f} TH={:.1f}{}".format(
              b["epoch"], b["val_mae_hu"], b["val_mae_hu"] - vj,
              b["val_psnr_hu"], b["val_ssim"],
              b["val_AB_mae_hu"], b["val_TH_mae_hu"], hn_str))
    print()
