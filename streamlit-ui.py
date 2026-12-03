import os
import streamlit as st
from sklearn.metrics import f1_score, precision_score, recall_score
from ml_model import MODEL_PATH, compute_detection_delay, load_saved_model, predict_flight, train_and_save_model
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
    st.write(f"**Avg Val Delay:** {val_metrics['avg_delay_sec']:.2f} s")
    st.write(f"**Baseline IsoForest F1:** {val_metrics['iso_f1']:.3f}")

    st.divider()
    use_custom = st.checkbox("Override threshold manually", value=False)
    threshold = (
        st.slider("Anomaly Threshold", 0.05, 0.95, float(bundle["threshold"]), 0.05)
        if use_custom
        else float(bundle["threshold"])
    )


uploaded_file = st.file_uploader("Upload Flight Telemetry CSV", type=["csv"])

if uploaded_file is not None:
    try:
        results_df, details_df, raw_df, y_true, _ = predict_flight(
            uploaded_file, model_path=MODEL_PATH, custom_threshold=threshold
        )
    except Exception as exc:
        st.error(f"Could not process CSV: {exc}")
        st.stop()

    total_rows = len(results_df)
    anom_count = int(results_df["anomaly"].sum())
    anom_pct = (anom_count / total_rows) * 100 if total_rows else 0.0
    first_anom_ts = (
        f"{results_df.loc[results_df['anomaly'] == 1, 'timestamp'].iloc[0]:.1f} s"
        if anom_count > 0
        else "None"
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Timesteps", total_rows)
    c2.metric("Flagged Anomalies", f"{anom_count} ({anom_pct:.1f}%)")
    c3.metric("First Fault Detected At", first_anom_ts)
    c4.metric("Max Anomaly Score", f"{results_df['score'].max():.3f}")

    if y_true is not None:
        st.subheader("Validation Metrics (Ground Truth Detected in CSV)")
        p = precision_score(y_true, results_df["anomaly"], zero_division=0)
        r = recall_score(y_true, results_df["anomaly"], zero_division=0)
        f1 = f1_score(y_true, results_df["anomaly"], zero_division=0)
        delay = compute_detection_delay(results_df["timestamp"].values, y_true, results_df["anomaly"].values)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Precision", f"{p:.3f}")
        m2.metric("Recall", f"{r:.3f}")
        m3.metric("F1 Score", f"{f1:.3f}")
        m4.metric("Detection Delay", f"{delay:.2f} s" if delay is not None else "N/A")
