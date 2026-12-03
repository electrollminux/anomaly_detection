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




