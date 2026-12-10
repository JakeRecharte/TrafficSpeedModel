#!/usr/bin/env python3
"""Baseline 3: per-sensor random forest.

For each of the 207 sensors independently, fits a random forest that
maps the 12 history steps to the 12 future steps for that sensor:

    Y[:, :, sensor] = RandomForestRegressor().fit(X[:, :, sensor], Y[:, :, sensor])

Run:
    python baselines/baseline_3_random_forest.py

The base version of this model will take a while to generate, and is fairly RAM intensive.
It is recommended to run it with the -s/--store flag, which will generate a models/ directory
and save each sensor's model there as it generates them, then loads them into memory when
it runs predictions.
"""
from __future__ import annotations

import gc
import argparse

import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from joblib import load, dump

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from starter_code.load_data import load_split  # noqa: E402
from starter_code.evaluate_validation import evaluate_predictions  # noqa: E402
from starter_code.create_submission import build_submission  # noqa: E402

parser = argparse.ArgumentParser(description="Set flags via CLI.")
parser.add_argument(
    "-s", "--store",
    action="store_true",
    help="Enable model storage"
)
args = parser.parse_args()
store_models = args.store

model_dir = Path('models')
if store_models:
    model_dir.mkdir(parents=True, exist_ok=True)

def fit_per_sensor_models(X_train: np.ndarray, Y_train: np.ndarray, valid_mask: np.ndarray):
    """X_train, Y_train: [num_samples, 12, num_sensors]. Returns one fitted model per sensor.

    Rows where `valid_mask[:, s]` is False overlapped a long missing-data gap
    for that sensor (X/Y contain NaN there) and are excluded from that
    sensor's training set.
    """
    num_sensors = X_train.shape[2]
    for s in range(num_sensors):
        rows = valid_mask[:, s]
        model = RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            max_features="sqrt",
            min_samples_leaf=2,
            n_jobs=-1,
            random_state=42)
        model.fit(X_train[rows, :, s], Y_train[rows, :, s])
        dump(model, model_dir / f"sensor_{s}.joblib", compress=3)
        del model
        gc.collect()
        print("Finished sensor ", s)


def predict_per_sensor(X: np.ndarray) -> np.ndarray:
    """Predicts for every row.

    Rows whose input overlapped a long gap are filled with 0.0 purely so
    `.predict()` (which rejects NaN) doesn't raise; those specific
    predictions are never used, since sample_submission.csv never asks for
    an excluded (sample, sensor) pair.
    """
    num_samples, _, num_sensors = X.shape
    forecast_horizon = 12
    preds = np.empty((num_samples, forecast_horizon, num_sensors), dtype=np.float32)
    X_safe = np.nan_to_num(X, nan=0.0)
    for s in range(X.shape[2]):
        model = load(model_dir/f"sensor_{s}.joblib")
        preds[:, :, s] = model.predict(X_safe[:, :, s])
        del model
    return preds


def main() -> None:
    print("Baseline 3: Per-sensor Random Forest\n")

    train = load_split("train")
    #fit_per_sensor_models(train["X"], train["Y"], train["valid_mask"])
    print(f"Fitted independent random forest models (one per sensor).")

    val = load_split("validation")
    val_pred = predict_per_sensor(val["X"])
    print("\nValidation performance:")
    evaluate_predictions(val_pred)

    test = load_split("test_features")
    test_pred = predict_per_sensor(test["X"])
    build_submission(test_pred, out_path="baseline_3_submission.csv")


if __name__ == "__main__":
    main()
