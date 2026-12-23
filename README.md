# NextRT

**NextRT** is a modular deep learning suite for **radiotherapy (RT) medical imaging** developed at LaTIM, designed to work both from the command line and as the deep learning backend for the **[LaTIM-SNAP](https://github.com/vhxjaouen/latimsnap)** 3D clinical GUI.

---

## Ecosystem Overview

```text
vhxjaouen/nextrt  (this Python workspace monorepo)
├── packages/nextrt-core     Unified `nextrt` CLI router + LaTIM-SNAP model-card JSON schema
├── packages/nextrt-cbct     CBCT -> CT image synthesis (SynthRAD2025, 2D RRDB / P3D, ONNX export)
└── packages/nextrt-smore    Through-plane Self-Super-Resolution & Joint Label Enhancement
                             (2-stage NAFNet/EDSR, ESPRESO PSF, Back-Projection DC, zero-retrain inference)

        │  produces self-describing Model Cards (.json) + ONNX / PyTorch weights
        ▼
vhxjaouen/latimsnap  (companion C++ Qt6/VTK/ITK desktop GUI + FastAPI I2I server on :8912)
```

| Component | Import Namespace | Role | Standalone Install |
|---|---|---|---|
| **`nextrt-core`** | `nextrt.core` | Unified `nextrt` CLI + model card specs | `packages/nextrt-core` |
| **`nextrt-cbct`** | `nextrt.cbct` | Supervised CBCT → CT synthesis & ONNX export | `packages/nextrt-cbct` |
| **`nextrt-smore`** | `nextrt.smore` | MRI/CT/CBCT through-plane SR, joint labels & zero-retraining inference | `packages/nextrt-smore` |
| **[`latimsnap`](https://github.com/vhxjaouen/latimsnap)** | *(separate repo)* | Desktop GUI & HTTP I2I server consuming NextRT models | See `latimsnap` repo |

---

## Installation From Scratch

`nextrt` targets **Python 3.10–3.13** (recommended: **Python 3.12** via [`uv`](https://docs.astral.sh/uv/)).

### Option A — One-Shot Setup Script (Recommended)

```bash
git clone git@github.com:vhxjaouen/nextrt.git
cd nextrt

# RTX 5090 / Blackwell (CUDA 13.0 / sm_120):
bash setup_env.sh

# RTX 3090 / 4090 / Ampere / Ada (CUDA 12.4):
bash setup_env.sh --cuda cu124

# CPU-only:
bash setup_env.sh --cpu

source .venv/bin/activate
nextrt info
```

### Option B — Manual Installation (Full Suite or Single Package)

```bash
git clone git@github.com:vhxjaouen/nextrt.git
cd nextrt
uv venv --python 3.12 .venv
source .venv/bin/activate

# 1. Install PyTorch matching your GPU (cu130 for RTX 5090, cu124 for RTX 3090/4090, or cpu)
uv pip install torch --index-url https://download.pytorch.org/whl/cu130

# 2a. Install the FULL NextRT suite (core + cbct + smore + ONNX export + pytest):
uv pip install -e packages/nextrt-core \
               -e "packages/nextrt-cbct[export,dev]" \
               -e "packages/nextrt-smore[dev]" \
               -e ".[all,export,dev]"

# 2b. OR install ONLY one sub-package (e.g. nextrt-smore only):
uv pip install -e packages/nextrt-core -e packages/nextrt-smore
```

Verify your installation and GPU detection:
```bash
nextrt info
```

---

## Command-Line Tools

All packages are accessible through the unified **`nextrt`** CLI as well as direct standalone aliases:

| Unified Command | Direct Alias | Purpose |
|---|---|---|
| `nextrt info` | — | Show installed packages, versions, Python & CUDA/GPU status |
| `nextrt cbct <cmd>` | `nextrt-cbct <cmd>` | CBCT → CT synthesis (`manifest`, `prepare`, `train`, `validate`, `train-ae`, `eval-ae`, `export`, `benchmark`) |
| `nextrt smore run` | `nextrt-smore` | End-to-end single-patient self-super-resolution (saves reusable weights) |
| `nextrt smore infer` | `nextrt-smore-infer` | Zero-retraining inference on new scan(s) or folders using saved weights |
| `nextrt smore train` | `nextrt-smore-train` | Train SMORE weights only |
| `nextrt smore export` | `nextrt-smore-export` | Export saved SMORE weights + LaTIM-SNAP model card JSON |
| `nextrt smore mdf` | `nextrt-smore-mdf` | Train standalone task-specific MDF discriminators |

---

## Quickstart — `nextrt-smore` (Through-Plane Super-Resolution)

### Speed / Quality Presets (4× T1w MRI gain vs. cubic `28.52 dB` on RTX 5090)

| Preset | Architecture & Pipeline | Time | Gain vs. Cubic | FG PSNR | TP SSIM |
|---|---|---:|---:|---:|---:|
| **`eclare_nafnet`** | 1-stage LR `ECLARENAFNet w=48`, `L1+Sobel`, `FBA2`, `DC5` | **~36 s** | `+1.98 dB` | `30.49 dB` | `0.9043` |
| **`eclare`** | Faithful `ECLARE WDSR-B 16×256` (LR-grid), `L1+Sobel`, `FBA2`, `DC5` | **~50 s** | `+2.17 dB` | `30.68 dB` | `0.9051` |
| **`turbo`** | 1-stage HR `NAFNet w=32, p=48`, `iSMORE×3`, `FBA4`, `DC5` | **~98 s** | **`+2.86 dB`** | **`31.37 dB`** | **`0.9128`** |
| **`fast`** *(default)* | 1-stage HR `NAFNet w=64, p=64`, `iSMORE×3`, `FBA4`, `DC5` | **~5 min** | **`+3.15 dB`** | **`31.66 dB`** | **`0.9162`** |
| **`quality`** | 1-stage HR `NAFNet w=64, p=64`, `128k→96k×2`, `iSMORE×3`, `FBA4`, `DC5` | **~9.5 min** | **`~+3.5 dB`** | **`~32.0 dB`** | **`~0.919`** |

All presets use `--output-dtype match` by default (exact source integer dtype or 16-bit NIfTI scaled `int16` with `0.000 dB` loss) so `.nii.gz` output size scales strictly proportionally to extra slices. See [`packages/nextrt-smore/README.md`](packages/nextrt-smore/README.md) for the underlying physics, architecture rationale, and advanced options.

### 1. Default Production Sweet Spot (~5 min, +3.15 dB)
```bash
nextrt smore run \
  --in-fpath scan.nii.gz \
  --out-dir ./out_fast \
  --clamp-floor 0.0 \
  --gpu-id 0
```
*(Automatically saves reusable weights to `./out_fast/weights/`, or pass `--weight-dir ./my_weights`.)*

### 2. Turbo ~98 s Mode (+2.86 dB, best speed/quality ratio)
```bash
nextrt smore run \
  --preset turbo \
  --in-fpath scan.nii.gz \
  --out-dir ./out_turbo \
  --clamp-floor 0.0 \
  --gpu-id 0
```

### 3. Joint Image & Label Super-Resolution + NGF Edge Alignment (~6 min)
```bash
nextrt smore run \
  --in-fpath scan.nii.gz \
  --in-lbl mask.nii.gz \
  --out-dir ./out_fast_joint \
  --lambda-ngf 0.25 --alpha-ngf 0.015 --ngf-variant standard \
  --clamp-floor 0.0 \
  --gpu-id 0
```

### 4. Zero-Retraining Inference / Cross-Domain Generalization (~2.5–5 s/scan)
Apply saved weights directly to any new scan (arbitrary shape, `lr_axis`, or slice separation) or an entire folder of NIfTIs:
```bash
# Single new scan (with fast scan-adaptive Back-Projection DC):
nextrt smore infer \
  --in-fpath new_patient.nii.gz \
  --weight-dir ./out_fast/weights \
  --out-dir ./preds_cross_domain \
  --clamp-floor 0.0 \
  --gpu-id 0

# Pure raw network generalization test (disable Back-Projection DC):
nextrt smore infer \
  --in-fpath new_patient.nii.gz \
  --weight-dir ./out_fast/weights \
  --out-fpath ./pred_raw_no_dc.nii.gz \
  --dc-iters 0 \
  --gpu-id 0

# Batch-infer a full directory of NIfTI volumes:
nextrt smore infer \
  --in-fpath ./new_cohort_niftis/ \
  --weight-dir ./out_fast/weights \
  --out-dir ./cohort_preds \
  --clamp-floor 0.0 \
  --gpu-id 0
```

### 5. Export SMORE Weights as a LaTIM-SNAP Model Card
```bash
nextrt smore export \
  --weight-dir ./out_fast/weights \
  --id smore_abdo_mri_nafnet \
  --name "Abdominal MRI SR (NAFNet)" \
  --out-dir ./latimsnap_models \
  --copy-weights
```

*(Extra options: `--sharper` for crisper through-plane restoration [raises ESPRESO FWHM cap `1.65→1.90`, boosts Sobel/FFT/NGF, magnitude-weighted FBA `p=2`]; `--clip-min -1000 --clip-max 3000` for CT HU windowing; `--output-dtype float32` for unscaled 32-bit floats; `--support-fpath hr_ref.nii.gz --in-slices 5` for 2.5D hybrid support-volume SR.)*

---

## Quickstart — `nextrt-cbct` (CBCT → CT Synthesis)

Config-driven SynthRAD2025 Task 2 training (2D RRDB / planned anisotropic P3D), HU-space evaluation, and single-file ONNX export for LaTIM-SNAP:

```bash
CFG=packages/nextrt-cbct/configs/rrdb2d_abthhn.yaml

# 1. Freeze patient-level split
nextrt cbct manifest -c "$CFG"

# 2. Build local float16 mmap cache from raw NIfTIs
nextrt cbct prepare -c "$CFG" --workers 8

# 3. Benchmark throughput & VRAM on your GPU
nextrt cbct benchmark -c "$CFG" --batch-size 16

# 4. Train (smoke-test first with packages/nextrt-cbct/configs/smoke.yaml)
nextrt cbct train -c "$CFG"

# 5. Evaluate checkpoint in physical HU space on held-out test split
nextrt cbct validate -c "$CFG" --ckpt runs/rrdb2d_abthhn/best.pt --split test

# 6. Export single-file ONNX + LaTIM-SNAP model card JSON
nextrt cbct export -c "$CFG" --ckpt runs/rrdb2d_abthhn/best.pt --id cbct2ct_rrdb --spec
```

See [`packages/nextrt-cbct/README.md`](packages/nextrt-cbct/README.md) for full dataset contract and recipe benchmarks.

---

## Integration with LaTIM-SNAP & Model Zoo

Pretrained model weights are **never committed to Git**; they are stored externally (e.g. `pcloud:models/NextRT/`):
```text
pcloud:models/NextRT/
├── cbct_to_ct/        # .onnx + .json specs exported by `nextrt cbct export --spec`
└── smore/             # .json + weight bundles exported by `nextrt smore export --copy-weights`
```

To use exported models in **[LaTIM-SNAP](https://github.com/vhxjaouen/latimsnap)**:
1. Copy exported `.json` + `.onnx` (for CBCT→CT) or `.json` + weight directory (for SMORE) into `latimsnap/Python/latimsnap_i2i/latimsnap_i2i/models/`.
2. For `nextrt-smore` models, install `nextrt-smore` into `latimsnap/.venv/`:
   ```bash
   uv pip install --python ~/GITHUB/latimsnap/.venv/bin/python \
     -e ~/GITHUB/nextrt/packages/nextrt-core \
     -e ~/GITHUB/nextrt/packages/nextrt-smore
   ```
3. Start the LaTIM-SNAP I2I server (`./run-i2i-server.sh` or via **Deep Learning ▸ Local server**) and run from **Tools ▸ Image-to-Image…**.

See [`docs/architecture.md`](docs/architecture.md) for the full contract between `nextrt` and `latimsnap`.

---

## Running Tests

Run the full workspace test suite (`nextrt-core` + `nextrt-cbct` + `nextrt-smore`):

```bash
pytest -v
```

Or test a single package:
```bash
pytest packages/nextrt-core/tests -v
pytest packages/nextrt-cbct/tests -v
pytest packages/nextrt-smore/tests -v
```

## License

`GPL-3.0-or-later` (aligned across `nextrt` and `latimsnap`).
