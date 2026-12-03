import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score

from data_loader import load_all_flights, process_flight

MODEL_PATH = "saved_model.joblib"


def compute_detection_delay(timestamps, y_true, y_pred, inference_latency_sec=None):
    """Seconds from fault onset to detection, optionally including model inference time."""
    true_idx = np.where(y_true == 1)[0]
    if len(true_idx) == 0:
        return None  # Completely normal flight

    fault_start = timestamps[true_idx[0]]
    flagged_after = np.where((y_pred == 1) & (timestamps >= fault_start))[0]
    if len(flagged_after) == 0:
        return None  # Missed fault
    detection_idx = flagged_after[0]
    delay = timestamps[detection_idx] - fault_start
    if inference_latency_sec is not None:
        delay += inference_latency_sec[detection_idx]
    return float(delay)

def assign_severity(scores, anomalies, threshold):
    """Grades each timestamp as Normal, Low, Medium, or Critical."""
    severities = []
    for flag, s in zip(anomalies, scores):
        if flag == 0:
            severities.append("Normal")
        elif s < threshold + 0.15:
            severities.append("Low")
        elif s < threshold + 0.35:
            severities.append("Medium")
        else:
            severities.append("Critical")
    return severities

def train_and_save_model(folder_pattern="ML-E1_flight_data/ML-E1_flight_data/flights/*.csv"):
    """Trains RF and IsolationForest on flight-level split, prints metrics, and saves best model."""
    flights = load_all_flights(folder_pattern=folder_pattern)
    if len(flights) == 0:
        raise FileNotFoundError(f"No flight CSVs found at: {folder_pattern}")

    # Interleaved flight-level split (~80% train, ~20% validation)
    train_flights = [f for i, f in enumerate(flights) if i % 5 != 4]
    val_flights = [f for i, f in enumerate(flights) if i % 5 == 4]

    X_train = pd.concat([f["X"] for f in train_flights], ignore_index=True)
    y_train = np.concatenate([f["y"] for f in train_flights])
    X_val = pd.concat([f["X"] for f in val_flights], ignore_index=True)
    y_val = np.concatenate([f["y"] for f in val_flights])

    # --- Model 1: Supervised RandomForestClassifier ---
    rf = RandomForestClassifier(
        n_estimators=120,
        max_depth=12,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)
    rf_val_scores = rf.predict_proba(X_val)[:, 1]

    # Tune threshold on validation flights for highest F1
    best_thresh, best_rf_f1 = 0.5, -1.0
    for t in np.arange(0.20, 0.85, 0.05):
        preds = (rf_val_scores >= t).astype(int)
        score = f1_score(y_val, preds, zero_division=0)
        if score > best_rf_f1:
            best_rf_f1 = score
            best_thresh = float(round(t, 2))

    rf_val_preds = (rf_val_scores >= best_thresh).astype(int)
    rf_prec = precision_score(y_val, rf_val_preds, zero_division=0)
    rf_rec = recall_score(y_val, rf_val_preds, zero_division=0)

    # --- Model 2: Unsupervised IsolationForest (trained on normal rows only) ---
    X_train_normal = X_train[y_train == 0]
    iso = IsolationForest(n_estimators=100, contamination=0.10, random_state=42, n_jobs=-1)
    iso.fit(X_train_normal)
    iso_val_preds = (iso.predict(X_val) == -1).astype(int)
    iso_prec = precision_score(y_val, iso_val_preds, zero_division=0)
    iso_rec = recall_score(y_val, iso_val_preds, zero_division=0)
    iso_f1 = f1_score(y_val, iso_val_preds, zero_division=0)

    # Compute average detection delay for RF across validation flights
    delays = []
    for f in val_flights:
        f_scores = rf.predict_proba(f["X"])[:, 1]
        f_preds = (f_scores >= best_thresh).astype(int)
        d = compute_detection_delay(f["timestamps"], f["y"], f_preds)
        if d is not None:
            delays.append(d)
    avg_delay = float(np.mean(delays)) if delays else 0.0

    print("=== Validation Results (Copy these to README.md) ===")
    print(f"Train flights: {len(train_flights)} | Val flights: {len(val_flights)}")
    print(f"RandomForest    -> Precision: {rf_prec:.3f} | Recall: {rf_rec:.3f} | F1: {best_rf_f1:.3f} | Thresh: {best_thresh} | Avg Delay: {avg_delay:.2f}s")
    print(f"IsolationForest -> Precision: {iso_prec:.3f} | Recall: {iso_rec:.3f} | F1: {iso_f1:.3f}")

    # Save RandomForest bundle (compressed so it stays small for GitHub)
    bundle = {
        "model": rf,
        "model_name": "RandomForestClassifier",
        "threshold": best_thresh,
        "feature_cols": list(X_train.columns),
        "val_metrics": {
            "precision": round(float(rf_prec), 4),
            "recall": round(float(rf_rec), 4),
            "f1": round(float(best_rf_f1), 4),
            "avg_delay_sec": round(avg_delay, 2),
            "iso_f1": round(float(iso_f1), 4),
        },
    }
    joblib.dump(bundle, MODEL_PATH, compress=3)
    print(f"Saved trained model to {MODEL_PATH}")
    return bundle


def load_saved_model(model_path=MODEL_PATH):
    """Loads the pre-trained model bundle."""
    return joblib.load(model_path)