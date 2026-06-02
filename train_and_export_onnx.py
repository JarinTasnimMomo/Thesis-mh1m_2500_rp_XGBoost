#!/usr/bin/env python3
"""
Train an XGBoost malware classifier on mh2500.npz and export to ONNX for Android (ONNX Runtime).

Dependencies (install if missing):
    pip install numpy xgboost skl2onnx onnxmltools onnx onnxruntime scikit-learn

    onnxmltools provides convert_xgboost, registered with skl2onnx via update_registered_converter.

Note: A local file named xgboost.py in this directory shadows the real xgboost package.
      This script imports xgboost via importlib while excluding this directory from sys.path.
      Consider renaming xgboost.py to avoid conflicts with other scripts.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent


def _import_xgboost():
    """Import the real xgboost package (not ./xgboost.py in this folder)."""
    sys.modules.pop("xgboost", None)
    original_path = sys.path.copy()
    sys.path = [
        p
        for p in sys.path
        if Path(p or ".").resolve() != _SCRIPT_DIR
    ]
    try:
        return importlib.import_module("xgboost")
    finally:
        sys.path = original_path


xgb = _import_xgboost()
XGBClassifier = xgb.XGBClassifier

import numpy as np
import onnxruntime as ort
from onnx import checker as onnx_checker
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from skl2onnx import convert_sklearn, update_registered_converter
from skl2onnx.common.data_types import FloatTensorType
from skl2onnx.common.shape_calculator import calculate_linear_classifier_output_shapes

from onnxmltools.convert.xgboost.operator_converters.XGBoost import convert_xgboost

# ---------------------------------------------------------------------------
# Paths & hyperparameters
# ---------------------------------------------------------------------------
NPZ_PATH = Path("/Users/jarintasnim/Documents/ThesisML/mh2500.npz")
ONNX_PATH = Path("/Users/jarintasnim/Documents/ThesisML/mh2500_xgboost.onnx")
N_FEATURES = 10_000
RANDOM_STATE = 42
SANITY_CHECK_ROWS = 5


def register_xgboost_converter() -> None:
    """Register onnxmltools' convert_xgboost with skl2onnx (required for XGBClassifier)."""
    update_registered_converter(
        XGBClassifier,
        "XGBoostXGBClassifier",
        calculate_linear_classifier_output_shapes,
        convert_xgboost,
        options={"nocl": [True, False], "zipmap": [True, False, "columns"]},
    )


def load_dataset(npz_path: Path) -> tuple[np.ndarray, np.ndarray]:
    print(f"[1/5] Loading dataset from {npz_path} ...", flush=True)
    if not npz_path.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {npz_path}\n"
            "Place mh2500.npz at that path (features + label keys)."
        )

    archive = np.load(npz_path, allow_pickle=True)
    if "features" not in archive or "label" not in archive:
        raise KeyError(
            f"Expected keys 'features' and 'label'; found {archive.files}"
        )

    X = np.asarray(archive["features"], dtype=np.float32)
    y = np.asarray(archive["label"]).ravel()

    print(f"      features shape: {X.shape}, dtype: {X.dtype}")
    print(f"      label shape:    {y.shape}, dtype: {y.dtype}")
    print(f"      class counts:   {dict(zip(*np.unique(y, return_counts=True)))}")

    if X.ndim != 2 or X.shape[1] != N_FEATURES:
        raise ValueError(
            f"Expected features with shape (n_samples, {N_FEATURES}); got {X.shape}"
        )
    if X.shape[0] != y.shape[0]:
        raise ValueError(
            f"Feature/label row mismatch: {X.shape[0]} vs {y.shape[0]}"
        )

    return X, y


def train_and_evaluate(
    X: np.ndarray, y: np.ndarray
) -> tuple[xgb.XGBClassifier, np.ndarray, np.ndarray]:
    print("[2/5] Stratified 80/20 train/validation split ...", flush=True)
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    print(f"      train: {X_train.shape[0]:,} samples | val: {X_val.shape[0]:,} samples")

    print("[3/5] Training XGBoost classifier ...", flush=True)
    model = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        tree_method="hist",
        objective="binary:logistic",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        eval_metric="logloss",
    )
    model.fit(X_train, y_train)

    print("[3/5] Validation metrics ...")
    y_pred = model.predict(X_val)
    val_accuracy = accuracy_score(y_val, y_pred)
    print(f"\nValidation accuracy: {val_accuracy:.4f}\n")
    print("Classification report (validation set):")
    print(
        classification_report(
            y_val,
            y_pred,
            target_names=["Benign", "Malware"],
            digits=4,
        )
    )

    return model, X_val, y_val


def export_to_onnx(model: xgb.XGBClassifier, onnx_path: Path) -> None:
    print("[4/5] Converting XGBoost model to ONNX (skl2onnx + convert_xgboost) ...")
    register_xgboost_converter()

    initial_type = [("input", FloatTensorType([None, N_FEATURES]))]
    # Opset 15+ for ONNX Runtime on mobile; cap ai.onnx.ml for skl2onnx compatibility
    target_opset = {"": 15, "ai.onnx.ml": 3}

    onnx_model = convert_sklearn(
        model,
        initial_types=initial_type,
        target_opset=target_opset,
        options={id(model): {"zipmap": False}},
    )

    onnx_checker.check_model(onnx_model)
    onnx_path.write_bytes(onnx_model.SerializeToString())
    print(f"      Saved ONNX model to {onnx_path}")
    print(f"      ONNX opsets: {[(op.domain or 'ai.onnx', op.version) for op in onnx_model.opset_import]}")


def verify_onnx_matches_xgboost(
    model: xgb.XGBClassifier,
    X_val: np.ndarray,
    onnx_path: Path,
    n_rows: int = SANITY_CHECK_ROWS,
) -> None:
    print(f"[5/5] Sanity check: ONNX Runtime vs XGBoost ({n_rows} validation rows) ...")

    session = ort.InferenceSession(
        str(onnx_path),
        providers=["CPUExecutionProvider"],
    )
    input_name = session.get_inputs()[0].name
    output_names = [o.name for o in session.get_outputs()]
    print(f"      ONNX input:  {input_name}")
    print(f"      ONNX outputs: {output_names}")

    X_sample = np.ascontiguousarray(X_val[:n_rows], dtype=np.float32)
    xgb_labels = model.predict(X_sample)
    xgb_proba = model.predict_proba(X_sample)

    onnx_outputs = session.run(output_names, {input_name: X_sample})
    outputs_by_name = dict(zip(output_names, onnx_outputs))

    if "label" not in outputs_by_name:
        raise KeyError(f"ONNX model has no 'label' output; got {output_names}")

    onnx_labels = outputs_by_name["label"].astype(xgb_labels.dtype)
    labels_match = np.array_equal(xgb_labels, onnx_labels)

    proba_match = True
    if "probabilities" in outputs_by_name:
        onnx_proba = outputs_by_name["probabilities"]
        proba_match = np.allclose(xgb_proba, onnx_proba, rtol=1e-5, atol=1e-5)

    print(f"      XGBoost labels:  {xgb_labels}")
    print(f"      ONNX labels:     {onnx_labels}")
    print(f"      Labels match:    {labels_match}")
    if "probabilities" in outputs_by_name:
        print(f"      Probabilities match: {proba_match}")

    if not labels_match:
        raise RuntimeError("ONNX label predictions differ from XGBoost — export failed verification.")

    print(f"      Verified ONNX model written to {onnx_path}")


def main() -> None:
    print("=" * 72)
    print("MH2500 XGBoost training + ONNX export pipeline")
    print("=" * 72)

    X, y = load_dataset(NPZ_PATH)
    model, X_val, _y_val = train_and_evaluate(X, y)
    export_to_onnx(model, ONNX_PATH)
    verify_onnx_matches_xgboost(model, X_val, ONNX_PATH)

    print("=" * 72)
    print("Pipeline completed successfully.")
    print("=" * 72)


if __name__ == "__main__":
    main()
