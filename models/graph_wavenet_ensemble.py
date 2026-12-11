#!/usr/bin/env python3
"""Tier 3: seed ensemble of the Graph WaveNet model.

Trains the same architecture with several random seeds and averages the
per-seed mph predictions (averaging reduces variance). Reuses the building
blocks from models/graph_wavenet.py so there is a single source of truth for
the model, data pipeline and prediction/denormalization.

Run (after training a single model works):
    python models/graph_wavenet_ensemble.py

Outputs:
    outputs/graph_wavenet/gwn_ensemble_val_pred.npy   (428, 12, 207) mph
    graph_wavenet_ensemble_submission.csv
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "models"))

import graph_wavenet as gwn  # noqa: E402  (reuse the single-model building blocks)
from starter_code.load_data import load_split  # noqa: E402
from starter_code.evaluate_validation import evaluate_predictions  # noqa: E402
from starter_code.create_submission import build_submission  # noqa: E402


# --- Config: KEEP IN SYNC with graph_wavenet.main(). After Tier 2b (distance
# graph) lands, update MODEL_KWARGS to match the new constructor. ---
SEEDS = (21, 22, 23)
BATCH_SIZE = 32
LR = 3e-3
EPOCHS = 50
PATIENCE = 6
MODEL_KWARGS = dict(
    num_sensors=207,
    in_channels=4,          # 1 speed + 3 time features
    hidden_dim=32,
    skip_dim=64,
    end_dim=128,
    out_steps=12,
    kernel_size=2,
    dilations=(1, 2, 4, 8),
    emb_dim=10,
)


def official_mae(val_pred: np.ndarray, val: dict) -> float:
    """Masked MAE in mph, identical to evaluate_predictions' masking."""
    expanded = np.repeat(val["valid_mask"][:, None, :], val_pred.shape[1], axis=1)
    return float(np.abs(val_pred - val["Y"])[expanded].mean())


def train_one(seed, train_loader, val, test, means, stds, device, a_dist):
    """Train one model with the given seed; return (val_pred, test_pred, best_mae)
    in mph, from the best (lowest val MAE) epoch."""
    torch.manual_seed(seed)

    model = gwn.GraphWaveNet(**MODEL_KWARGS, a_dist=a_dist).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    best_mae = float("inf")
    best_state = None
    no_improve = 0

    for epoch in range(1, EPOCHS + 1):
        gwn.run_epoch(
            model, train_loader, optimizer=optimizer, device=device,
            description=f"seed {seed} epoch {epoch}/{EPOCHS}",
        )
        val_pred = gwn.predict_test(model, val, BATCH_SIZE, device, means, stds)
        mae = official_mae(val_pred, val)

        if mae < best_mae:
            best_mae = mae
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
            print(f"  seed {seed}: new best epoch {epoch}, val MAE {mae:.4f} mph")
        else:
            no_improve += 1

        if no_improve >= PATIENCE:
            print(f"  seed {seed}: early stopping at epoch {epoch}")
            break

    model.load_state_dict(best_state)
    val_pred = gwn.predict_test(model, val, BATCH_SIZE, device, means, stds)
    test_pred = gwn.predict_test(model, test, BATCH_SIZE, device, means, stds)
    return val_pred, test_pred, best_mae


def main() -> None:
    print("Tier 3: Graph WaveNet seed ensemble\n")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device {device}")

    train = load_split("train")
    val = load_split("validation")
    test = load_split("test_features")

    means, stds = gwn.calculate_normalization_stats(train["X"])
    train_loader = gwn.make_loader(
        train, BATCH_SIZE, shuffle=True, means=means, stds=stds
    )
    a_dist = torch.from_numpy(
        gwn.build_distance_adjacency(REPO_ROOT / "data" / "sensor_metadata.csv")
    )

    val_preds, test_preds = [], []
    for seed in SEEDS:
        print(f"\n=== Training seed {seed} ===")
        vp, tp, best_mae = train_one(
            seed, train_loader, val, test, means, stds, device, a_dist
        )
        print(f"  seed {seed} best single-model val MAE: {best_mae:.4f} mph")
        val_preds.append(vp)
        test_preds.append(tp)

    # Average the mph predictions across seeds.
    ens_val = np.mean(val_preds, axis=0).astype(np.float32)
    ens_test = np.mean(test_preds, axis=0).astype(np.float32)

    print("\nEnsemble validation performance (official scorer):")
    evaluate_predictions(ens_val)
    for h, minutes in [(0, 5), (2, 15), (5, 30), (11, 60)]:
        err = np.abs(ens_val[:, h, :] - val["Y"][:, h, :])[val["valid_mask"]]
        print(f"    MAE @ {minutes:2d} min: {err.mean():.4f}")

    gwn.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    np.save(gwn.OUTPUT_DIR / "gwn_ensemble_val_pred.npy", ens_val)

    build_submission(
        ens_test,
        out_path=REPO_ROOT / "graph_wavenet_ensemble_submission.csv",
    )
    print("Submission created: graph_wavenet_ensemble_submission.csv")


if __name__ == "__main__":
    main()
