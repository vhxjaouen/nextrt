# `nextrt-smore`

**NextRT-SMORE** is a fast, physically aligned medical image & segmentation self-super-resolution package built for single-patient scans (MRI, CT, CBCT) with zero-retraining cross-domain inference support:

* **Default Fast Production Sweet Spot (~5 min on RTX 5090):**
  2-stage live-cascade **`NAFNet`** (`w=48`, `enc=(2,2,4)`, `mid=4`, `dec=(2,2,2)`, `patch=48`), automatic **ESPRESO** PSF estimation, **`Kornia L1-MS-SSIM (α=0.84) + 0.5·Sobel + 0.5·FFT`**, **2-iteration `iSMORE`** (`96k → 64k` patches), **5-step Back-Projection Data Consistency (`A(x)=y`)**, `4`-angle in-plane augmentation, and `4`-angle Fourier Burst Accumulation (`FBA`).
* **Reusable Saved Weights & Zero-Retraining Inference (~5 s per new scan):**
  Every run saves self-describing checkpoints (`AA_best_weights.pt`, `SR_best_weights.pt`, `blur_kernel.npy`) into `<out-dir>/weights` (or a custom `--weight-dir`). Apply trained weights directly to new scans or entire folders with `nextrt-smore-infer` without retraining — supporting arbitrary new shapes, orientations, and slice separations.
* **Exact Physical Alignment:** Origin-corrected NIfTI affines (`update_affine`), unified center-aligned resampling, corrected voxel-space blur FWHM (`fwhm_mm_to_voxels`), and reversible normalization with optional CT HU clipping (`--clip-min -1000 --clip-max 3000`).
* **Joint Image + Label Super-Resolution:** Non-contiguous label remapping, class-balanced foreground + gradient sampling, `WeightedCE + GDice`, and continuous **soft-probability propagation** through `AA → SR → channel-wise FBA`.
* **Optional Modules:** `--preset quality` (`NAFNet w=64, p=64, 192k→128k`), NGF edge alignment (`--lambda-ngf`), Task-Specific MDF (`--use-mdf --mdf-mode {sisr, smore_sr, singan}`), Dual-Domain Forward-Physics Cycle (`--lambda-tp-cons`, `--lambda-tp-s2`), thin-slice support volumes (`--support-fpath`, `--in-slices`), and `--backbone {nafnet, edsr, wdsr}`.

## Installation

```bash
pip install -e /home/vincent/GITHUB/nextrt-smore
```

## Recommended Production Commands (also shown in `nextrt-smore --help`)

### 1. Default Fast Production Sweet Spot (~5 min)
```bash
nextrt-smore \
  --in-fpath scan.nii.gz \
  --out-dir ./out_fast \
  --clamp-floor 0.0 \
  --gpu-id 0
```
*(Saves reusable weights automatically to `./out_fast/weights/`, or pass `--weight-dir ./my_weights`.)*

### 2. Fast Production + NGF Contrast-Invariant Edge Alignment Loss (~5 min)
```bash
nextrt-smore \
  --in-fpath scan.nii.gz \
  --out-dir ./out_fast_ngf \
  --lambda-ngf 0.25 --alpha-ngf 0.015 --ngf-variant standard \
  --clamp-floor 0.0 \
  --gpu-id 0
```

### 3. Fast Production + NGF + Joint Image & Label Super-Resolution (~6 min)
```bash
nextrt-smore \
  --in-fpath scan.nii.gz \
  --in-lbl mask.nii.gz \
  --out-dir ./out_fast_joint_ngf \
  --lambda-ngf 0.25 --alpha-ngf 0.015 --ngf-variant standard \
  --clamp-floor 0.0 \
  --gpu-id 0
```

### 4. Zero-Retraining Inference / Cross-Domain Generalization (~5 s per scan)

Apply saved weights to a **single new scan** (with fast scan-adaptive Back-Projection DC):
```bash
nextrt-smore-infer \
  --in-fpath new_patient.nii.gz \
  --weight-dir ./out_fast/weights \
  --out-dir ./preds_cross_domain \
  --clamp-floor 0.0 \
  --gpu-id 0
```

Apply saved weights to an **entire folder of new NIfTI scans**:
```bash
nextrt-smore-infer \
  --in-fpath ./new_cohort_niftis/ \
  --weight-dir ./out_fast/weights \
  --out-dir ./cohort_preds \
  --clamp-floor 0.0 \
  --gpu-id 0
```

Evaluate **raw network generalization without Back-Projection DC** (`--dc-iters 0`), or reuse the exact saved training PSF (`--psf-mode saved`), or run via the main CLI (`nextrt-smore --infer-only --weight-dir ...`):
```bash
nextrt-smore-infer \
  --in-fpath new_patient.nii.gz \
  --weight-dir ./out_fast/weights \
  --out-fpath ./pred_raw_no_dc.nii.gz \
  --dc-iters 0 \
  --gpu-id 0
```

### Extra Options
* **Max single-patient quality (~17 min):** add `--preset quality` (`NAFNet w=64, p=64, 192k → 128k`).
* **CT HU windowing:** add `--clip-min -1000 --clip-max 3000`.
* **Task-Specific MDF (Mustafa et al., WACV 2022):** add `--use-mdf --mdf-mode sisr --lambda-mdf 1.0 --lambda-l1 0.5 --lambda-l1-mssim 0 --lambda-sobel 0 --lambda-fft 0`.
* **Thin-slice support volume(s):** add `--support-fpath hr_ref.nii.gz` (repeatable, optional `--in-slices 5`).
