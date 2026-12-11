#!/usr/bin/env python3
"""Baseline 3: per-sensor random forest.

For each of the 207 sensors independently, fits a random forest that
maps the 12 history steps to the 12 future steps for that sensor:

    Y[:, :, sensor] = RandomForestRegressor().fit(X[:, :, sensor], Y[:, :, sensor])

Run:
    python baselines/baseline_3_random_forest.py

Each sensor's model predicts validation and test right after it is fit and
is then discarded, so memory stays low. Pass -s/--store to also save every
model to models/baseline_3_random_forest/.

Outputs:
    outputs/baseline_3_random_forest/rf_val_pred.npy  (428, 12, 207) in mph
    baseline_3_submission.csv
"""
from __future__ import annotations

import gc
import argparse

import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from joblib import dump

# All paths are built from this file's location, so the script works no
# matter which folder it is run from.
REPO_ROOT = Path(__file__).resolve().parent.parent
model_dir = REPO_ROOT / 'models' / 'baseline_3_random_forest'
OUTPUT_DIR = REPO_ROOT / 'outputs' / 'baseline_3_random_forest'

# Lets Python find starter_code/; must run before the imports below.
sys.path.insert(0, str(REPO_ROOT))
from starter_code.load_data import load_split  # noqa: E402
from starter_code.evaluate_validation import evaluate_predictions  # noqa: E402
from starter_code.create_submission import build_submission  # noqa: E402

def time_features(timestamps: np.ndarray) -> np.ndarray:
    """[num_samples, 3]: time of day as sin/cos, plus a weekend flag.

    `timestamps` is the time of the last input step (same as working.ipynb).
    sin/cos make 11:55 pm and 12:00 am end up next to each other.
    """
    day = timestamps.astype("datetime64[D]").astype(int)
    minutes = timestamps.astype("datetime64[m]").astype(int)
    angle = 2 * np.pi * minutes /1440
    weekday = (day.astype(int) + 3) % 7
    weekend = (weekday >=5).astype(np.float32)
    return np.stack([np.sin(angle), np.cos(angle), weekend], axis=1).astype(np.float32)

def build_features(X_s: np.ndarray, time_feats: np.ndarray) -> np.ndarray:
    """Feature matrix for one sensor.

    X_s: [num_samples, 12] that sensor's past speeds. Returns [num_samples, 29]:
    12 past speeds, 11 changes between consecutive readings, rolling means over
    the last 15 / 30 / 60 minutes, and the 3 time features.
    """
    diffs = np.diff(X_s, axis=1)
    rolling = np.column_stack([X_s[:, -3:].mean(axis=1),
                               X_s[:, -6:].mean(axis=1),
                               X_s.mean(axis=1)])
    return np.hstack([X_s, diffs, rolling, time_feats])
def fit_and_predict(X_train: np.ndarray, Y_train: np.ndarray, valid_mask: np.ndarray,
                    X_val: np.ndarray, X_test: np.ndarray,
                    train_time: np.ndarray, val_time: np.ndarray, test_time: np.ndarray,
                    store_models: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Fits one random forest per sensor and predicts validation and test with it.

    X_train, Y_train: [num_samples, 12, num_sensors]. Rows where
    `valid_mask[:, s]` is False overlapped a long missing-data gap for that
    sensor and are excluded from that sensor's training set.

    X_val, X_test must already have NaNs filled (see fill_missing).
    Each model is used right away and then thrown out, so memory stays low.
    If `store_models` is True, each sensor's model is also saved to `model_dir`.
    """
    if store_models:
        model_dir.mkdir(parents=True, exist_ok=True)
    num_sensors = X_train.shape[2]
    forecast_horizon = Y_train.shape[1]
    val_pred = np.empty((X_val.shape[0], forecast_horizon, num_sensors), dtype=np.float32)
    test_pred = np.empty((X_test.shape[0], forecast_horizon, num_sensors), dtype=np.float32)

    for s in range(num_sensors):
        rows = valid_mask[:, s]
        model = RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            max_features="sqrt",
            min_samples_leaf=2,
            n_jobs=-1,
            random_state=42
        )
        model.fit(build_features(X_train[rows, :, s], train_time[rows]), Y_train[rows, :, s])
        val_pred[:, :, s] = model.predict(build_features(X_val[:, :, s], val_time))
        test_pred[:, :, s] = model.predict(build_features(X_test[:, :, s], test_time))
        if store_models:
            dump(model, model_dir/f"sensor_{s}.joblib", compress=3)
        del model
        gc.collect()
        print(f"Fitted sensor {s+1}/{num_sensors}.")
    return val_pred, test_pred


def fill_missing(X: np.ndarray, sensor_mean: np.ndarray) -> np.ndarray:
    """Replaces NaN inputs with that sensor's training-average speed (not 0 mph,
    which would look like a traffic jam). Same approach as working.ipynb."""
    return np.where(np.isnan(X), sensor_mean, X)


def main() -> None:
    # Parsed here (not at the top of the file) so that importing this module,
    # e.g. from the notebook, doesn't try to read command-line flags.
    parser = argparse.ArgumentParser(description="Per-sensor random forest baseline.")
    parser.add_argument(
        "-s", "--store",
        action="store_true",
        help=f"Save each sensor's fitted model to {model_dir}"
    )
    args = parser.parse_args()

    print("Baseline 3: Per-sensor Random Forest\n")

    train = load_split("train")
    val = load_split("validation")
    test = load_split("test_features")

    # Each sensor's average speed over its valid training inputs.
    train_mask = np.repeat(train["valid_mask"][:, None, :], train["X"].shape[1], axis=1)
    sensor_mean = np.nanmean(np.where(train_mask, train["X"], np.nan), axis=(0, 1))

    val_pred, test_pred = fit_and_predict(
        train["X"], train["Y"], train["valid_mask"],
        fill_missing(val["X"], sensor_mean), fill_missing(test["X"], sensor_mean),
        time_features(train["timestamps"]), time_features(val["timestamps"]),
        time_features(test["timestamps"]),
        store_models=args.store)
    print("Fitted independent random forest models (one per sensor).")

    # Keep predictions inside the observed speed range.
    val_pred = np.clip(val_pred, 0, 70)
    test_pred = np.clip(test_pred, 0, 70)

    print("\nValidation performance:")
    evaluate_predictions(val_pred)

    # MAE at the horizons promised in the proposal (5 / 15 / 30 / 60 min).
    for h, minutes in [(0, 5), (2, 15), (5, 30), (11, 60)]:
        err = np.abs(val_pred[:, h, :] - val["Y"][:, h, :])[val["valid_mask"]]
        print(f"    MAE @ {minutes:2d} min: {err.mean():.4f}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    np.save(OUTPUT_DIR / "rf_val_pred.npy", val_pred)
    build_submission(test_pred, out_path=REPO_ROOT / "baseline_3_submission.csv")


if __name__ == "__main__":
    main()
