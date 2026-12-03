import matplotlib.pyplot as plt
import numpy as np
def plot_sensor_anomalies(raw_df, results_df, selected_sensors=None):
    """Plots selected flight sensors over time with detected anomalies highlighted in red."""
    all_sensors = [c for c in raw_df.columns if c not in ("timestamp", "is_anomaly")]
    if not selected_sensors:
        selected_sensors = all_sensors[:4]

    n = len(selected_sensors)
    fig, axes = plt.subplots(n, 1, figsize=(11, 2.8 * n), sharex=True)
    if n == 1:
        axes = [axes]

    ts = raw_df["timestamp"].values
    anom_mask = results_df["anomaly"].values == 1

    for ax, col in zip(axes, selected_sensors):
        ax.plot(ts, raw_df[col].values, color="#1f77b4", linewidth=1.3, label=col)

        if np.any(anom_mask):
            ax.scatter(
                ts[anom_mask],
                raw_df[col].values[anom_mask],
                color="#d62728",
                s=14,
                zorder=5,
                label="Flagged Anomaly",
            )
            # Lightly shade anomaly regions
            ax.fill_between(
                ts,
                raw_df[col].min(),
                raw_df[col].max(),
                where=anom_mask,
                color="#d62728",
                alpha=0.12,
            )

        ax.set_ylabel(col)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(loc="upper right", fontsize=8)

    axes[0].set_title("UAV Flight Telemetry — Detected Anomalies")
    axes[-1].set_xlabel("Timestamp (seconds)")
    fig.tight_layout()
    return fig
def plot_anomaly_score(results_df, threshold):
    """Plots continuous anomaly score over time with the decision threshold line."""
    fig, ax = plt.subplots(figsize=(11, 3.2))
    ts = results_df["timestamp"].values
    scores = results_df["score"].values
    anom_mask = results_df["anomaly"].values == 1

    ax.plot(ts, scores, color="#2ca02c", linewidth=1.4, label="Anomaly Score")
    ax.axhline(threshold, color="#ff7f0e", linestyle="--", linewidth=1.5, label=f"Threshold ({threshold:.2f})")
    ax.fill_between(ts, threshold, scores, where=anom_mask, color="#d62728", alpha=0.25, label="Alert Zone")

    ax.set_title("Anomaly Score Timeline")
    ax.set_xlabel("Timestamp (seconds)")
    ax.set_ylabel("Score (0 to 1)")
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    return fig