import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from ml_model import iter_predict_flight
from ml_model import compute_detection_delay


class RecordingModel:
    def __init__(self):
        self.inputs = []

    def predict_proba(self, features):
        self.inputs.append(features.copy())
        scores = (features["altitude"] >= 10).astype(float).to_numpy()
        return np.column_stack((1 - scores, scores))


class StreamingPredictionTests(unittest.TestCase):
    def test_batches_are_causal_and_match_row_by_row_replay(self):
        raw_df = pd.DataFrame({
            "timestamp": [0.0, 0.1, 0.2],
            "altitude": [np.nan, 10.0, 20.0],
            "roll": [1.0, 2.0, 3.0],
            "is_anomaly": [0, 0, 1],
        })
        feature_cols = [
            "altitude",
            "roll",
            "altitude_roll_mean",
            "altitude_roll_std",
            "roll_roll_mean",
            "roll_roll_std",
        ]
        model = RecordingModel()
        bundle = {"model": model, "threshold": 0.5, "feature_cols": feature_cols}

        with tempfile.TemporaryDirectory() as temp_dir:
            csv_path = Path(temp_dir) / "flight.csv"
            raw_df.to_csv(csv_path, index=False)
            with patch("ml_model.load_saved_model", return_value=bundle):
                row_batches = list(iter_predict_flight(csv_path, batch_size=1))
                row_results = pd.concat([batch[0] for batch in row_batches], ignore_index=True)
                row_features = pd.concat(model.inputs, ignore_index=True)

                model.inputs.clear()
                window_batches = list(iter_predict_flight(csv_path, batch_size=3))
                window_results = pd.concat([batch[0] for batch in window_batches], ignore_index=True)
                window_features = pd.concat(model.inputs, ignore_index=True)

        pd.testing.assert_frame_equal(row_results, window_results)
        pd.testing.assert_frame_equal(row_features, window_features)
        self.assertEqual(row_features["altitude"].tolist(), [0.0, 10.0, 20.0])
        self.assertEqual(row_features["altitude_roll_mean"].tolist(), [0.0, 5.0, 10.0])
        self.assertEqual(row_results["anomaly"].tolist(), [0, 1, 1])
        self.assertEqual(row_batches[0][3].tolist(), [0])
        self.assertEqual(row_batches[-1][4], 3)
        self.assertGreaterEqual(row_batches[0][5], 0)

    def test_rejects_non_positive_batch_sizes(self):
        with self.assertRaisesRegex(ValueError, "batch_size must be at least 1"):
            list(iter_predict_flight("unused.csv", batch_size=0))

    def test_detection_delay_includes_measured_inference_time(self):
        delay = compute_detection_delay(
            np.array([4.0, 4.1, 4.2]),
            np.array([0, 1, 1]),
            np.array([0, 0, 1]),
            inference_latency_sec=np.array([0.001, 0.004, 0.003]),
        )

        self.assertAlmostEqual(delay, 0.103)


if __name__ == "__main__":
    unittest.main()
