import glob
import numpy as np
import pandas as pd


def process_flight(file_or_path, window=20):
    """Cleans one flight CSV (handles text/garbage, infs, NaNs) and adds rolling features."""
    df = pd.read_csv(file_or_path)
    df.columns = df.columns.str.strip()

    # Clean timestamp without dropping rows
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_numeric(df["timestamp"], errors="coerce")
        df["timestamp"] = df["timestamp"].replace([np.inf, -np.inf], np.nan)
        df["timestamp"] = df["timestamp"].interpolate(method="linear").ffill().bfill().fillna(0.0)
        timestamps = df["timestamp"].values
    else:
        timestamps = np.arange(len(df), dtype=float)
        df["timestamp"] = timestamps

    # Clean label column if present (training/validation CSVs)
    if "is_anomaly" in df.columns:
        y = pd.to_numeric(df["is_anomaly"], errors="coerce").fillna(0).astype(int).values
    else:
        y = None

    cols_to_drop = [c for c in ["timestamp", "is_anomaly"] if c in df.columns]
    sensor_df = df.drop(columns=cols_to_drop).copy()

    # Force every sensor column to numeric: strings/symbols/garbage -> NaN
    for col in sensor_df.columns:
        sensor_df[col] = pd.to_numeric(sensor_df[col], errors="coerce")

    # Replace inf / -inf with NaN, then patch gaps without dropping rows
    sensor_df = sensor_df.replace([np.inf, -np.inf], np.nan)
    sensor_df = sensor_df.interpolate(method="linear").ffill().bfill().fillna(0.0)

    # Return cleaned sensor values in clean_df so plotter.py and live stream won't crash on text
    clean_df = df.copy()
    for col in sensor_df.columns:
        clean_df[col] = sensor_df[col]

    # 2-second rolling window (data is 10 Hz -> 0.1s per row)
    X = sensor_df.copy()
    for col in sensor_df.columns:
        X[f"{col}_roll_mean"] = sensor_df[col].rolling(window=window, min_periods=1).mean()
        X[f"{col}_roll_std"] = sensor_df[col].rolling(window=window, min_periods=1).std().fillna(0.0)

    return X, y, timestamps, clean_df


def load_all_flights(folder_pattern="ML-E1_flight_data/ML-E1_flight_data/flights/*.csv", window=20):
    """Loads all flights as a list of dicts for flight-level train/val splitting."""
    files = sorted(glob.glob(folder_pattern))
    flights = []
    for path in files:
        X, y, timestamps, raw_df = process_flight(path, window=window)
        flights.append({
            "path": path,
            "X": X,
            "y": y,
            "timestamps": timestamps,
            "raw_df": raw_df,
        })
    return flights