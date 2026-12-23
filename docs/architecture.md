# NextRT Ecosystem Architecture

## 1. Repository Boundaries

The NextRT ecosystem intentionally separates **Python ML/physics algorithms** from the **C++ desktop GUI**:

| Repository | Language / Stack | Responsibility |
|---|---|---|
| **`vhxjaouen/nextrt`** *(this repo)* | Python 3.10–3.13 (`uv` workspace), PyTorch | Modular RT imaging packages (`nextrt-core`, `nextrt-cbct`, `nextrt-smore`), training, zero-retraining inference, CLI tools, and LaTIM-SNAP model card export. |
| **`vhxjaouen/latimsnap`** *(companion repo)* | C++ (Qt6 / VTK / ITK-SNAP fork) + `latimsnap_i2i` FastAPI server | Interactive 3D clinical visualization, segmentation, and GUI front-end communicating with local/remote deep learning models over HTTP (`127.0.0.1:8912`). |

Keeping `latimsnap` in its own repository avoids coupling multi-GB C++/Docker GUI builds with fast Python research iteration.

---

## 2. PEP 420 Namespace Workspace (`nextrt.*`)

All packages inside `packages/` share the implicit PEP 420 namespace `nextrt` (no `__init__.py` in `src/nextrt/`):

* **`nextrt-core`** (`import nextrt.core`): unified `nextrt` CLI router (`nextrt cbct ...`, `nextrt smore ...`, `nextrt info`) and canonical JSON model card writers (`write_onnx_i2i_spec`, `write_smore_spec`).
* **`nextrt-cbct`** (`import nextrt.cbct`): supervised CBCT → CT synthesis (SynthRAD2025, 2D RRDB / future P3D, HU metrics, ONNX export).
* **`nextrt-smore`** (`import nextrt.smore`): self-supervised through-plane super-resolution (`NAFNet`/`EDSR`/`WDSR`, ESPRESO PSF, Back-Projection DC, joint label enhancement, zero-retraining inference, task-specific MDF).

Each package can be installed standalone (`pip install -e packages/nextrt-smore`) or together in a single shared environment.

---

## 3. Contract Between `nextrt` and `latim-snap`

Models produced by `nextrt` integrate into `latimsnap_i2i` via self-describing **Model Card JSON** files (`schema_version: "nextrt.spec/v1"`):

| Package | `framework` | Geometry | Runtime in `latimsnap_i2i` |
|---|---|---|---|
| `nextrt-cbct` | `"onnx"` | Same grid (`changes_geometry: false`) | `onnxruntime-gpu` per-slice pass (~seconds); no PyTorch required at inference time. |
| `nextrt-smore` | `"nextrt_smore"` | Isotropic HR (`changes_geometry: true`, updated spacing & origin-corrected affine) | Calls `nextrt.smore.run_inference(...)` for pretrained zero-retraining SR (~5 s) or `nextrt.smore.run_pipeline(...)` via async job polling (`jobs.py`) for patient-specific self-training (~5 min). |

### Model Zoo Layout (Offsite / pCloud — Never in Git)
```text
pcloud:models/NextRT/
├── cbct_to_ct/        # <id>.onnx + <id>.json model cards + source .pt/.h5 checkpoints
└── smore/             # <id>.json + <id>/{AA_best_weights.pt, SR_best_weights.pt, blur_kernel.npy}
```
