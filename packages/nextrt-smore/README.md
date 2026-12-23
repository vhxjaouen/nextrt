# `nextrt-smore`

**NextRT-SMORE** is a physically aligned, single-scan self-super-resolution (SSR) and joint label enhancement package for anisotropic medical imaging (MRI, CT, CBCT). It trains directly on the high-resolution in-plane slices of the input volume (no external training dataset required), while also supporting **zero-retraining cross-domain inference** and **LaTIM-SNAP GUI deployment**.

---

## Preset Guide (Speed vs. Reconstruction Gain)

Measured on controlled 4× anisotropic T1w brain MRI (`160×192×48 → 160×192×192`, `1.2 mm` isotropic ground truth; cubic B-spline baseline = `28.52 dB` FG PSNR / `0.8704` through-plane SSIM) on an NVIDIA RTX 5090:

| Preset | Architecture & Pipeline | Patch Budget | Time (RTX 5090) | Gain vs. Cubic | FG PSNR | TP SSIM | Best Use Case |
|---|---|---|---:|---:|---:|---:|---|
| **`eclare_nafnet`** | 1-stage LR `ECLARENAFNet w=48` (`enc=(2,), mid=4`), `L1+Sobel`, `FBA2`, `DC5` | `192k` (`p_lr=16`, 1 iter) | **~36 s** | `+1.98 dB` | `30.49 dB` | `0.9043` | Fastest triage / quick preview |
| **`eclare`** | Faithful `ECLARE WDSR-B 16×256` (LR-grid), `L1+Sobel`, `FBA2`, `DC5` | `256k` (`p_lr=12`, 1 iter) | **~50 s** | `+2.17 dB` | `30.68 dB` | `0.9051` | Authentic `sremedios/ECLARE` LR-grid baseline |
| **`turbo`** | 1-stage HR `NAFNet w=32`, `L1-MS-SSIM+Sobel+FFT`, `iSMORE×3`, `FBA4`, `DC5` | `48k → 32k×2` (`p=48`, 3 iters) | **~98 s** | **`+2.86 dB`** | **`31.37 dB`** | **`0.9128`** | Best speed-to-quality sweet spot (~1.5 min) |
| **`fast`** *(default)* | 1-stage HR `NAFNet w=64` (`enc=(2,2,4,6)`), `iSMORE×3`, `FBA4`, `DC5` | `64k → 48k×2` (`p=64`, 3 iters) | **~5 min** | **`+3.15 dB`** | **`31.66 dB`** | **`0.9162`** | Production default + fast single-model inference (~2.5 s/scan) |
| **`quality`** | 1-stage HR `NAFNet w=64` (`enc=(2,2,4,6)`), `iSMORE×3`, `FBA4`, `DC5` | `128k → 96k×2` (`p=64`, 3 iters) | **~9.5 min** | **`~+3.5 dB`** | **`~32.0 dB`** | **`~0.919`** | Maximum single-patient fidelity |

*(Optional external thin-slice support volumes with 2.5D 5-slice slabs reach `~33.1 dB` / `+4.6 dB` over cubic when an isotropic reference cohort is available.)*

---

## Core Design Principles

1. **Why 1-Stage HR `NAFNet` + 3-Iteration `iSMORE` Outperforms 2-Stage `AA → SR` at Matched Compute:**
   * Classical SMORE uses two separate networks (`AA` anti-aliasing + `SR` deblurring) trained on original thick axial slices. Because original axial slices suffer from through-plane partial-volume averaging, the training target distribution has slightly higher partial-volume blur than true isotropic anatomy.
   * **Iterative SMORE (`iSMORE × 3`)** feeds the previous iteration's super-resolved (thinned) volume back as the source of in-plane training targets while always inferring on the **original measured anisotropic scan**. Using a single high-capacity multi-scale **`NAFNet`** (`LayerNorm2d + SimpleGate + Simplified Channel Attention`) in HR space puts 100% of the compute budget into wider receptive fields (`w=64, p=64`) and 3 iterative thinning rounds — surpassing 2-stage cascades on PSNR, SSIM, MAE, and through-plane gradient recovery in the same 5-minute budget while cutting inference time in half (`1` network instead of `2`).
   * Explicit 2-stage `--pipeline aa_sr` and classic `--backbone {edsr, wdsr}` remain fully available.

2. **Exact Forward-Physics Alignment & Post-Hoc Back-Projection Data Consistency (`A(x) = y`):**
   * **Center-aligned resampling (`resize_torch` / `resize_numpy`):** Voxel centers lie at `0..N-1` with FOV boundaries at `[-0.5, N-0.5]`. Output NIfTI affines are origin-corrected (`update_affine`) so physical FOV centers match to `< 1e-5 mm` across arbitrary rational factors and oblique orientations.
   * **Automatic PSF estimation (`--psf-mode espreso`):** Estimates the true 1D slice-selection profile directly from the scan's in-plane vs. through-plane patch statistics (or accepts physical `rf-pulse-slr`, `gaussian`, or a `.npy` kernel), with extended-patch interior cropping to eliminate convolution border artifacts.
   * **Post-hoc Iterative Back-Projection DC (`--dc-iters 5`):** Enforces exact 3D measurement consistency $A(\hat{x}) = y$ after full-volume multi-angle FBA inference. Performing DC post-hoc avoids patch-boundary mismatch and leaves training gradients completely focused on reconstructing the high-frequency nullspace $\ker(A)$.

3. **Multi-Scale Spectral + Edge Composite Loss (`Kornia L1-MS-SSIM + 0.5·Sobel + 0.5·FFT`):**
   * Combines structural fidelity (`L1-MS-SSIM`, $\alpha = 0.84$), spatial edge sharpness (`Sobel`), and 2D log-magnitude Fourier spectrum supervision (`FFT`) to recover attenuated mid/high through-plane spatial frequencies without hallucination.
   * Optional contrast-invariant **Normalized Gradient Fields (`--lambda-ngf 0.25`)** and **Task-Specific Multi-Scale Discriminator Feature Loss (`--use-mdf --mdf-mode {sisr, smore_sr}`)** are also integrated.

4. **Compact NIfTI Storage Without Precision Loss (`--output-dtype match`):**
   * Saving super-resolved medical scans as raw unrounded `float32` injects incompressible low-order IEEE-754 mantissa noise into `.nii.gz` files, inflating disk usage by `3–4×` beyond the actual slice increase.
   * With `--output-dtype match` (default): integer sources (`int16`/`uint16`/`int32`) preserve their exact integer dtype (`scl_slope=1, scl_inter=0`), and fractional `float32` sources use standard NIfTI **scaled `int16`** (`scl_slope/scl_inter`, full 16-bit uniform precision, `0.00000 dB` PSNR loss). Output `.nii.gz` size scales strictly proportionally to the slice upsampling factor. Pass `--output-dtype float32` to force unscaled 32-bit floats.

5. **Why HR-Grid Weights Generalize Across Domains (Zero-Retraining Inference):**
   * Because HR-grid `NAFNet` operates on pre-interpolated through-plane slices without scale-locked pixel-shuffle layers, trained checkpoints (`SR_best_weights.pt` + `blur_kernel.npy`) transfer directly to new patients with **arbitrary shapes, orientations (`lr_axis`), and slice separations** in ~2.5–5 s/scan, paired with scan-adaptive Back-Projection DC (`--psf-mode gaussian`) or pure raw evaluation (`--dc-iters 0`).

6. **Joint Image & Label Super-Resolution:**
   * Remaps arbitrary non-contiguous integer labels, samples class-balanced foreground patches, degrades one-hot memberships on the exact image coordinate grid, trains with `WeightedCE + GDice`, and propagates continuous **soft probabilities** through multi-angle **channel-wise FBA** before final `argmax`.

---

## CLI Usage

All commands work via `nextrt smore <subcommand>` or direct aliases (`nextrt-smore`, `nextrt-smore-infer`, `nextrt-smore-export`).

### Single-Patient Self-Super-Resolution
```bash
# Default production sweet spot (~5 min, +3.15 dB, compact int16 .nii.gz)
nextrt smore run --in-fpath scan.nii.gz --out-dir ./out_fast --clamp-floor 0.0

# Turbo mode (~98 s, +2.86 dB) — add --sharper for crisper edges (FWHM cap 1.90, Sobel/FFT/NGF boost, FBA p=2)
nextrt smore run --preset turbo --sharper --in-fpath scan.nii.gz --out-dir ./out_turbo --clamp-floor 0.0

# Sub-minute ECLARE-NAFNet (~36 s, +1.98 dB) or faithful ECLARE WDSR-B (~50 s, +2.17 dB)
nextrt smore run --preset eclare_nafnet --in-fpath scan.nii.gz --out-dir ./out_en --clamp-floor 0.0
nextrt smore run --preset eclare        --in-fpath scan.nii.gz --out-dir ./out_eclare --clamp-floor 0.0

# CT HU windowing + Joint image & segmentation super-resolution
nextrt smore run \
  --in-fpath ct.nii.gz --in-lbl organs.nii.gz \
  --out-dir ./out_ct_joint \
  --clip-min -1000 --clip-max 3000 \
  --lambda-ngf 0.25 --alpha-ngf 0.015
```

### Zero-Retraining Inference & Cross-Domain Generalization (~2.5–5 s/scan)
```bash
# Single new scan with scan-adaptive Back-Projection DC
nextrt smore infer \
  --in-fpath new_patient.nii.gz \
  --weight-dir ./out_fast/weights \
  --out-dir ./preds_cross_domain \
  --clamp-floor 0.0

# Batch-infer an entire folder of NIfTI volumes (or disable DC with --dc-iters 0)
nextrt smore infer \
  --in-fpath ./cohort_niftis/ \
  --weight-dir ./out_fast/weights \
  --out-dir ./cohort_preds \
  --clamp-floor 0.0
```

### Export as a LaTIM-SNAP Model Card
```bash
nextrt smore export \
  --weight-dir ./out_fast/weights \
  --id smore_abdo_mri_nafnet \
  --name "Abdominal MRI SR (NextRT-SMORE)" \
  --out-dir ./latimsnap_models \
  --copy-weights
```
