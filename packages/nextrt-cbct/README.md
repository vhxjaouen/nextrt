# NextRT-CBCT

Clean, config-driven training for **CBCT → CT** synthesis (SynthRAD2025 Task 2),
factorized out of the research notebooks. Phase 1 implements the **2D RRDB**
(NEC objective); phase 2 adds an anisotropic **3D RRDB (P3D)**.

This is a standalone research package. It does not depend on, or get imported
by, any application: it produces weights and an ONNX artifact plus a model card.

---

## Quickstart

```bash
cd ~/GITHUB/NextRT-CBCT
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev,export]"

# 1. freeze the patient-level split
.venv/bin/python -m nextrt.cli manifest -c configs/rrdb2d_abthhn.yaml

# 2. one-off preprocessing: NIfTI -> float16 [-1,1] volumes on LOCAL disk
.venv/bin/python -m nextrt.cli prepare  -c configs/rrdb2d_abthhn.yaml --workers 8

# 3. train  (smoke-test first with configs/smoke.yaml)
.venv/bin/python -m nextrt.cli train    -c configs/rrdb2d_abthhn.yaml

# 4. score a checkpoint in HU space, on the held-out split
.venv/bin/python -m nextrt.cli validate -c configs/rrdb2d_abthhn.yaml \
    --ckpt runs/rrdb2d_abthhn/best.pt --split test

# 5. export
.venv/bin/python -m nextrt.cli export   -c configs/rrdb2d_abthhn.yaml \
    --ckpt runs/rrdb2d_abthhn/best.pt --id cbct2ct_rrdb --spec
```

Everything is defined by one YAML: it is copied into the run directory
(`runs/<experiment>/config.yaml`) together with `ENV` (torch/CUDA/GPU/git SHA),
so any result can be traced back to its exact configuration.

## Data contract

SynthRAD2025 Task 2, `--data.root` containing `{AB,TH,HN}/<subject>/`:

| file | role |
|---|---|
| `cbct.nii.gz` | source |
| `ct_pTVreg_v2.nii.gz` | **target** — the deformably registered CT, already voxel-aligned to the CBCT |
| `mask.nii.gz` | body mask, used for masked metrics and to drop empty slices |

Verified on disk: AB 311 · TH 322 · HN 326 subjects, all **1×1×3 mm³**,
≈310×310×80–88. 2023 data and MRI→CT are deliberately out of scope for now.

**Normalization** is fixed across the project: `clip(HU, -1000, 3000) → [-1, 1]`
(equivalent to MONAI `ScaleIntensityRanged(..., b_min=-1, b_max=1, clip=True)`).
The cache stores the mapping **unclipped** so evaluation can recover true HU
outside the window; clipping is applied at sample time.

## Layout

```
nextrt/
  config.py            typed dataclasses <-> YAML (unknown keys fail loudly)
  data/manifest.py     patient-level seeded split, written once, versioned
  data/prepare.py      NIfTI -> float16 (Z,Y,X) volumes + geometry + body fraction
  data/dataset.py      memmap slice reader, aligned random crops, flips
  models/rrdb2d.py     RRDB generator (checkpoint-compatible with the research .h5)
  models/discs.py      multiscale PatchGAN
  losses.py            NGF / GF / Sobel / L1 / MS-SSIM / PatchGAN + weighting
  metrics.py           masked MAE-HU, PSNR-HU, SSIM
  train.py             bf16, EMA, warmup, cosine LR, resume, JSONL log
  validate.py          whole-volume inference -> HU metrics (+ optional NIfTI dump)
  export.py            checkpoint -> ONNX (dynamic N,H,W) + model card JSON
configs/               smoke · probe_overfit · rrdb2d_abthhn
tests/                 36 tests: models, losses, data, config/CLI, e2e pipeline
```

## Design decisions (and why they differ from the notebooks)

* **Precomputed cache, one file per subject.** `prepare` normalizes once and
  stores `float16` `(Z, Y, X)` arrays, so a training slice is a single
  contiguous, seek-free `mmap` read. ~68 MB/subject, ≈65 GB for all 959. It is
  written to local disk only — never onto the pCloud FUSE mount.
* **Metrics in HU, masked.** The notebooks scored `uint8` renderings (with a
  `data_range` of 255 vs 256 mixed in). Here predictions are denormalized to HU
  first: **MAE is literally "HU error"** and PSNR uses the 4000 HU window span,
  so numbers are comparable across runs and against the literature.
* **EMA of the generator**, bf16 autocast, channels_last, gradient
  checkpointing, cosine LR and resume — plumbing the notebooks never had.
  Validation always runs on the EMA weights.
* **Autoencoding warmup** (train the identity map with L1 only, GAN/NGF off for
  the first `warmup_epochs`) to stabilize the GAN+NGF start.
* **No kornia / MONAI / monai-generative dependency.** The gradient operator,
  the edge losses and the patch-adversarial loss are small and inlined (and
  unit-tested), which removes the main source of environment pain.

### Two behaviours of the legacy objective worth knowing

* `NGF = mean(1 - ½·cos²)` is **polarity invariant** and its minimum is **0.5,
  not 0**. With `lambda_ngf = 100` a *perfect* prediction still reports ≈50, so
  the logged NGF term is not a zero-based loss and must not be compared to L1.
  It is pinned by `tests/test_losses.py::test_ngf_is_polarity_invariant_with_a_half_floor`.
* MS-SSIM here is the **canonical Wang et al.** formulation (5 scales, 11×11
  gaussian, σ=1.5). The research code used `kornia.losses.MS_SSIMLoss`, whose
  default window/weightings differ slightly, so loss curves are not
  bit-identical to the notebooks' (HU metrics remain comparable).

## Measured throughput (RTX 3090, 24 GB, shared with the desktop)

full RRDB (fc 64, 9 blocks, 2.84 M params), patch 256², bf16, G+D step:

| batch | channels_last | grad ckpt | ms/step | img/s | peak VRAM |
|---|---|---|---|---|---|
| 8 | no | no | 462 | 17.3 | 18.5 GB |
| 8 | yes | no | 366 | 21.9 | 18.5 GB |
| 8 | yes | yes | 478 | 16.7 | **2.9 GB** |
| 24 | yes | yes | 1483 | 16.2 | 8.7 GB |

Throughput saturates at ≈16 img/s (bandwidth-bound), so the default is
`batch 16 + checkpoint_blocks + channels_last`: large batch, ~6 GB headroom.
At ≈81 500 trainable slices per epoch that is **≈85 min/epoch** here; expect a
few times faster on the 5090.

Re-measure on your GPU with:
```bash
.venv/bin/python -m nextrt.cli benchmark -c configs/rrdb2d_abthhn.yaml --batch-size 16
```

## Recipe status (2026-12-03)

Probe comparison on 8 real AB subjects, 40 epochs, after a 2-epoch identity
warmup (L1 vs SOURCE, GAN off, D frozen). All share the same cache/patch/batch.

| probe config | objective after warmup | best val MAE-HU | same-box SSIM | verdict |
|---|---|---|---|---|
| `probe_l1gan` | **L1 + GAN** | **102.8** (ep10, 28.3 dB) | 0.72 | ✅ stable backbone |
| `probe_ganngf` | GAN + NGF(src,gen) only | 158 (ep5) → 308–370 | 0.59 → drifts | ❌ NGF can't anchor intensity |
| `probe_l1gan_ngf` | L1 + GAN + NGF(10) | 104.7 (ep40, 27.6 dB) | 0.73 | ✅ but NGF adds nothing over L1 |

**Decision (data-backed): 2D RRDB = warmup → L1(100) + GAN(1).** NGF and
MS-SSIM are shelved: NGF is scale-invariant and without an L1 anchor the HU
level floats (MAE 158→308 over 25 epochs); with the L1 anchor it ties L1+GAN
but adds no SSIM/edge benefit on these subjects.

## 5090 run (recommended)

```bash
bash setup_5090.sh
.venv/bin/python -m nextrt.cli benchmark -c configs/rrdb2d_abthhn.yaml --batch-size 16   # ~1 min
# 2D RRDB full run (L1+GAN+warmup, AB+TH+HN, ~955 subjects):
.venv/bin/python -m nextrt.cli train -c configs/rrdb2d_abthhn.yaml
```

Cache (46 GB, built on the dev box) is not portable — on the 5090 run
`nextrt prepare -c configs/rrdb2d_abthhn.yaml` once from the raw NIfTI root
(raw data travels; the float16 cache is rebuilt locally).

## Phase 2 (planned): anisotropic 3D RRDB

SynthRAD2025 is 1×1×3 mm³, so cubic patches waste depth compute. Planned:
`rrdb3d` with **P3D / (2+1)D factorized blocks** (3×3×1 spatial + 1×1×3 depth),
anisotropic patches ≈128×128×16, 3D multiscale PatchGAN, 3D NGF/MS-SSIM, and a
`benchmark` gate that must report a config fitting the GPU before any long run.

## Tests

```bash
.venv/bin/python -m pytest tests -q      # 39 passed
```

### Perceptual-loss result (RTX 5090, AB-8, 40 ep)

| recipe | best MAE-HU | best PSNR |
|---|---|---|
| L1 + GAN (baseline) | 113.4 | 27.8 dB |
| L1 + GAN + CTAE-perceptual (bounded L1 on AE features) | **98.3** | **28.3 dB** |

The CT-domain autoencoder is the SAME RRDB generator backbone pretrained to
reconstruct CT (`nextrt train-ae`); its frozen `forward_features` ([conv_in,
trunk, conv_trunk]) drive the perceptual term. Normalization is per-channel
RMS tied to the map's scale (min 1e-4) + shared between the two maps; the first
version divided by mean(|x|).clamp(1e-8) and blew up to ~1e6, which masked
(but did not invert) the effect. Loss magnitudes are now O(1-5).
