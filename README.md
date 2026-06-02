# malware-research

Machine learning experiments for **Android malware detection**, including training an XGBoost classifier on high-dimensional feature vectors and exporting it to **ONNX** for on-device inference with [ONNX Runtime](https://onnxruntime.ai/) on Android.

## XGBoost training and ONNX export pipeline

The end-to-end workflow is implemented in [`train_and_export_onnx.py`](train_and_export_onnx.py). It loads a NumPy archive, trains a binary classifier, evaluates on a held-out validation set, converts the model to ONNX, and verifies that ONNX Runtime predictions match the original XGBoost model.

### Prerequisites

- Python 3.10+ (3.13 tested with project `.venv`)
- Dataset file: `mh2500.npz` in the project root (not committed; see [Data files](#data-files))

Install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install numpy xgboost scikit-learn skl2onnx onnxmltools onnx onnxruntime
```

| Package | Role |
|---------|------|
| `numpy` | Load `.npz` features and labels |
| `xgboost` | Train `XGBClassifier` |
| `scikit-learn` | Stratified train/validation split and metrics |
| `skl2onnx` + `onnxmltools` | ONNX conversion (`convert_xgboost` registered via `update_registered_converter`) |
| `onnx` | Model validation after export |
| `onnxruntime` | Sanity-check inference on exported ONNX |

### Dataset format (`mh2500_rp.npz`)

The script expects a NumPy archive with:

| Key | Shape | Description |
|-----|-------|-------------|
| `features` | `(n_samples, 10000)` | Feature matrix (cast to `float32` internally) |
| `label` | `(n_samples,)` | Binary labels: `0` = benign, `1` = malware |

Example layout: **101,934** samples × **10,000** features. Place the file at:

```text
ThesisML/mh2500.npz
```

(Paths are configured at the top of `train_and_export_onnx.py`.)

### Pipeline steps

```mermaid
flowchart LR
  A[mh2500.npz] --> B[Load features + labels]
  B --> C[80/20 stratified split]
  C --> D[Train XGBClassifier]
  D --> E[Validation metrics]
  D --> F[ONNX export]
  F --> G[mh2500_xgboost.onnx]
  G --> H[ONNX Runtime sanity check]
  D --> H
```

1. **Load data** — `np.load(..., allow_pickle=True)`; `features` → `float32`, `label` flattened.
2. **Split** — `train_test_split(..., test_size=0.2, stratify=y, random_state=42)`.
3. **Train** — `XGBClassifier` with:
   - `n_estimators=100`, `max_depth=6`, `learning_rate=0.1`
   - `tree_method='hist'`, `objective='binary:logistic'`
4. **Evaluate** — Validation accuracy and `classification_report` (Benign / Malware).
5. **Export ONNX** — Input: `FloatTensorType([None, 10000])` named `input`; opsets `ai.onnx` **15** and `ai.onnx.ml` **3**; `zipmap=False` for simpler mobile tensors.
6. **Verify** — Compare labels (and probabilities) from ONNX Runtime vs XGBoost on the first 5 validation rows.

### Run the pipeline

From the repository root:

```bash
source .venv/bin/activate
PYTHONUNBUFFERED=1 python train_and_export_onnx.py
```

**Outputs**

| File | Description |
|------|-------------|
| `mh2500_xgboost.onnx` | Deployable model for Android ONNX Runtime |

Console output is labeled `[1/5]` … `[5/5]` for each stage. Full training on ~102k × 10k features can take several minutes depending on hardware.

### Android deployment

- Ship `mh2500_xgboost.onnx` in app assets.
- Run inference with ONNX Runtime Mobile; feed a **`float32`** tensor of shape `[batch, 10000]`.
- ONNX graph I/O (after export):
  - **Input:** `input` — `tensor(float)`, shape `[None, 10000]`
  - **Outputs:** `label` (`int64`), `probabilities` (`float32`, shape `[None, 2]`)

Ensure on-device feature extraction produces the same 10,000-dimensional vector ordering used during training.

### Project layout (pipeline-related)

| Path | Tracked in git | Notes |
|------|----------------|-------|
| `train_and_export_onnx.py` | Yes | Training + export script |
| `mh2500.npz` | No | Large dataset (gitignored) |
| `mh2500_xgboost.onnx` | No | Trained model artifact (gitignored) |
| `xgboost.py` | Yes | Legacy ONNX **validation** script (see naming note below) |

### Data files

Large binaries are excluded via [`.gitignore`](.gitignore). Obtain or generate `mh2500.npz` locally; do not commit datasets or exported models.

### Known issue: `xgboost.py` filename

A local script named `xgboost.py` shadows the real **xgboost** Python package when the project directory is on `import` path. `train_and_export_onnx.py` works around this with a dedicated import helper. For other scripts, rename `xgboost.py` (e.g. `validate_onnx.py`) or run from a directory that is not on `sys.path`.

### Related scripts

- **`xgboost.py`** — Loads a CSV validation set and runs inference against an existing ONNX model (different dataset/feature count than the mh2500 pipeline).
- **`npz_to_csv.py`**, **`thesis.py`**, **`test.py`** — Other experiments; not part of the mh2500 ONNX export flow.
