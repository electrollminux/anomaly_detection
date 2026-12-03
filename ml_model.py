import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score

from data_loader import load_all_flights, process_flight

MODEL_PATH = "saved_model.joblib"


def compute_detection_delay(timestamps, y_true, y_pred):
    """Seconds between first true fault timestamp and first predicted anomaly after it."""
    true_idx = np.where(y_true == 1)[0]
    if len(true_idx) == 0:
        return None  # Completely normal flight

    fault_start = timestamps[true_idx[0]]
    flagged_after = np.where((y_pred == 1) & (timestamps >= fault_start))[0]
    if len(flagged_after) == 0:
        return None  # Missed fault
    return float(timestamps[flagged_after[0]] - fault_start)
