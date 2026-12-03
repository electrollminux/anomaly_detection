import glob
import pandas as pd

def process_flight(file_or_path, window=20):
    """Cleans one flight CSV (path or Streamlit UploadedFile) and adds rolling features."""
    df = pd.read_csv(file_or_path)

    timestamps = df["timestamp"].values
    y = df["is_anomaly"].values if "is_anomaly" in df.columns else None

    cols_to_drop = [c for c in ["timestamp", "is_anomaly"] if c in df.columns]
    sensor_df = df.drop(columns=cols_to_drop)

    # Fill missing readings without deleting rows
    sensor_df = sensor_df.interpolate(method="linear").ffill().bfill()

    # 2-second rolling window (data is 10 Hz -> 0.1s per row)
    X = sensor_df.copy()
    for col in sensor_df.columns:
        X[f"{col}_roll_mean"] = sensor_df[col].rolling(window=window, min_periods=1).mean()
        X[f"{col}_roll_std"] = sensor_df[col].rolling(window=window, min_periods=1).std().fillna(0)

    return X, y, timestamps, df


def load_all_flights(folder_pattern="ML-E1_flight_data/ML-E1_flight_data/flights/*.csv", window=20):
    """Loads all 36 flights as a list of dicts for flight-level train/val splitting."""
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


    