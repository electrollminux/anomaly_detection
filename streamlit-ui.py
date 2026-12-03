import os
import time
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import f1_score, precision_score, recall_score
from ml_model import (
    MODEL_PATH,
    compute_detection_delay,
    iter_predict_flight,
    load_saved_model,
    train_and_save_model,
)
#from plotter import plot_anomaly_score, plot_sensor_anomalies


st.set_page_config(page_title = "Project Agamotto | ML-E1 Anomaly Detector", page_icon = "✈", layout = "wide")
st.title("UAV Flight Sensor Anomaly Detector (ML-E1)")
st.caption("Team: NAND_OF_YOUR_BUSINESS - Aeroverse Project Agamotto 2026")

train_and_save_model()

if not os.path.exists(MODEL_PATH):
    st.error(f"Model file {MODEL_PATH} not found. Run 'python ml_model.py' to train and save the model first.")
    st.stop()

bundle = load_saved_model(MODEL_PATH)
val_metrics = bundle["val_metrics"]

with st.sidebar:
    st.header("Model Info")
    st.write(f"**Model:** {bundle['model_name']}")
    st.write(f"**Val F1:** {val_metrics['f1']:.3f}")
    st.write(f"**Val Precision / Recall:** {val_metrics['precision']:.3f} / {val_metrics['recall']:.3f}")
    st.write(f"**Avg Val Telemetry Delay:** {val_metrics['avg_delay_sec']:.2f} s")
    st.write(f"**Baseline IsoForest F1:** {val_metrics['iso_f1']:.3f}")

    st.divider()
    use_custom = st.checkbox("Override threshold manually", value=False)
    threshold = (
        st.slider("Anomaly Threshold", 0.05, 0.95, float(bundle["threshold"]), 0.05)
        if use_custom
        else float(bundle["threshold"])
    )

uploaded_file = st.file_uploader("Upload Flight Telemetry CSV", type=["csv"])

if uploaded_file is None:
    st.info("Upload a flight CSV file starting with `timestamp` to begin live replay.")
    st.stop()

replay_batch_size = st.slider("Rows per live replay window", 1, 50, 10)
replay_pause = st.slider(
    "Pause between replay windows (seconds)", 0.0, 0.5, 0.05, step=0.05
)
st.caption(
    "Each window is scored in arrival order. The live alert reports fault-to-detection "
    "time, including the measured model-scoring time."
)

if not st.button("Start live replay", type="primary"):
    st.info("Start the replay to stream uploaded telemetry through the detector.")
    st.stop()

progress = st.progress(0)
live_metrics = st.columns(4)
alert_slot = st.empty()
results_parts = []
details_parts = []
raw_parts = []
labels_parts = []
inference_latency_parts = []
total_rows = 0
received_rows = 0
live_anomaly_count = 0
first_alert_ts = None
fault_start_ts = None

try:
    for (
        results_chunk,
        details_chunk,
        raw_chunk,
        labels_chunk,
        total_rows,
        inference_latency_sec,
    ) in iter_predict_flight(
        uploaded_file,
        model_path=MODEL_PATH,
        custom_threshold=threshold,
        batch_size=replay_batch_size,
    ):
        results_parts.append(results_chunk)
        details_parts.append(details_chunk)
        raw_parts.append(raw_chunk)
        inference_latency_parts.append(
            np.full(len(results_chunk), inference_latency_sec, dtype=float)
        )
        if labels_chunk is not None:
            labels_parts.append(labels_chunk)

        received_rows += len(results_chunk)
        live_anomaly_count += int(results_chunk["anomaly"].sum())
        for row_position, (_, row) in enumerate(results_chunk.iterrows()):
            if (
                labels_chunk is not None
                and labels_chunk[row_position] == 1
                and fault_start_ts is None
            ):
                fault_start_ts = float(row["timestamp"])
            if row["anomaly"] == 1 and first_alert_ts is None:
                first_alert_ts = float(row["timestamp"])
                if fault_start_ts is not None and first_alert_ts >= fault_start_ts:
                    telemetry_delay = first_alert_ts - fault_start_ts
                    total_delay = telemetry_delay + inference_latency_sec
                    delay_text = (
                        f"Detection delay: {total_delay:.3f} s "
                        f"({telemetry_delay:.3f} s telemetry + "
                        f"{inference_latency_sec * 1000:.1f} ms model scoring)"
                    )
                elif labels_chunk is None:
                    delay_text = (
                        f"Model scoring time: {inference_latency_sec * 1000:.1f} ms; "
                        "detection delay needs ground-truth labels."
                    )
                else:
                    delay_text = "Detection delay pending the labeled fault onset."
                alert_slot.error(
                    f"LIVE ANOMALY ALERT at {first_alert_ts:.1f} s "
                    f"(score {row['score']:.3f}). {delay_text}"
                )

        live_metrics[0].metric("Rows received", f"{received_rows} / {total_rows}")
        live_metrics[1].metric("Alerts", live_anomaly_count)
        live_metrics[2].metric(
            "First alert", f"{first_alert_ts:.1f} s" if first_alert_ts is not None else "None"
        )
        live_metrics[3].metric("Latest score", f"{results_chunk['score'].iloc[-1]:.3f}")
        progress.progress(received_rows / total_rows)
        if replay_pause and received_rows < total_rows:
            time.sleep(replay_pause)
except Exception as exc:
    st.error(f"Could not process CSV: {exc}")
    st.stop()

if not results_parts:
    st.error("The uploaded CSV contains no flight rows.")
    st.stop()

results_df = pd.concat(results_parts, ignore_index=True)
details_df = pd.concat(details_parts, ignore_index=True)
raw_df = pd.concat(raw_parts, ignore_index=True)
y_true = np.concatenate(labels_parts) if labels_parts else None
inference_latency_sec = np.concatenate(inference_latency_parts)

anom_count = int(results_df["anomaly"].sum())
anom_pct = (anom_count / len(results_df)) * 100
first_anom_ts = (
    f"{results_df.loc[results_df['anomaly'] == 1, 'timestamp'].iloc[0]:.1f} s"
    if anom_count > 0
    else "None"
)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Timesteps", len(results_df))
c2.metric("Flagged Anomalies", f"{anom_count} ({anom_pct:.1f}%)")
c3.metric("First Fault Detected At", first_anom_ts)
c4.metric("Max Anomaly Score", f"{results_df['score'].max():.3f}")

if first_alert_ts is not None:
    if y_true is None:
        alert_slot.error(
            f"LIVE ANOMALY ALERT at {first_alert_ts:.1f} s. "
            f"Detection delay is unavailable without ground-truth labels. "
            f"Model scoring time: "
            f"{inference_latency_sec[np.flatnonzero(results_df['anomaly'].to_numpy() == 1)[0]] * 1000:.3f} ms."
        )
    else:
        delay = compute_detection_delay(
            results_df["timestamp"].to_numpy(),
            y_true,
            results_df["anomaly"].to_numpy(),
            inference_latency_sec=inference_latency_sec,
        )
        telemetry_delay = compute_detection_delay(
            results_df["timestamp"].to_numpy(), y_true, results_df["anomaly"].to_numpy()
        )
        if delay is None:
            alert_slot.error(
                f"LIVE ANOMALY ALERT at {first_alert_ts:.1f} s. "
                "No detection occurred at or after the labeled fault onset."
            )
        else:
            scoring_delay = delay - telemetry_delay
            alert_slot.error(
                f"LIVE ANOMALY ALERT at {first_alert_ts:.1f} s. "
                f"Detection delay: {delay:.6f} s "
                f"({telemetry_delay:.3f} s telemetry + "
                f"{scoring_delay * 1000:.1f} ms model scoring)."
            )

if y_true is not None:
    st.subheader("Validation Metrics (Ground Truth Detected in CSV)")
    p = precision_score(y_true, results_df["anomaly"], zero_division=0)
    r = recall_score(y_true, results_df["anomaly"], zero_division=0)
    f1 = f1_score(y_true, results_df["anomaly"], zero_division=0)
    delay = compute_detection_delay(
        results_df["timestamp"].to_numpy(),
        y_true,
        results_df["anomaly"].to_numpy(),
        inference_latency_sec=inference_latency_sec,
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Precision", f"{p:.3f}")
    m2.metric("Recall", f"{r:.3f}")
    m3.metric("F1 Score", f"{f1:.3f}")
    m4.metric("Detection Delay", f"{delay:.6f} s" if delay is not None else "N/A")

st.subheader("Severity Breakdown")
sev_counts = details_df["severity"].value_counts().reindex(
    ["Normal", "Low", "Medium", "Critical"], fill_value=0
)
st.bar_chart(sev_counts)

st.subheader("Predictions Output (Exact Required Format)")
st.dataframe(results_df.head(20), use_container_width=True)
output_name = uploaded_file.name.replace(".csv", "_predictions.csv")
csv_bytes = results_df.to_csv(index=False).encode("utf-8")
st.download_button(
    label="Download Predictions CSV (timestamp, anomaly, score)",
    data=csv_bytes,
    file_name=output_name,
    mime="text/csv",
)
