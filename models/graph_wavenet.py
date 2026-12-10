#!/usr/bin/env python3
"""Graph WaveNet for Deep Spatial-Temporal Graph Modeling,
as proposed by Wu et al.(2019).

Run:
    python models/graph_wavenet.py
"""
from __future__ import annotations

import gc
import argparse

import sys
from pathlib import Path
from joblib import load, dump

import torch
import torch.nn as nn
import torch.nn.functional as F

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

class GatedTCNBlock(nn.Module):
    """Temporal Convolutional Network(TCN) inspired by Google's WaveNet.

    Uses "stacked dilated causal convolutions to capture temporal dependencies."
    Stacked as in multiple layers, dilated as it skips steps at higher layers to
    retain knowledge of long stretches of time, and causal because it works like GPT's
    causal context (only able to utilize information at or before its point in time).

    The "Gated" part is from how the tanh activation function is multiplied against the
    sigmoid activation, as the sigmoid controls how much new information from tanh is
    passed forward.
    """
    def __init__(self, channels, kernel_size=2, dilation=1):
        super().__init__()
        self.filter_conv = nn.Conv2d(
            in_channels=channels,
            out_channels=channels,
            kernel_size=(1, kernel_size),
            dilation=(1, dilation),
            )
        
        self.gate_conv = nn.Conv2d(
            in_channels=channels,
            out_channels=channels,
            kernel_size=(1, kernel_size),
            dilation=(1, dilation),
            )

    def forward(self, x):
        filt = torch.tanh(self.filter_conv(x))
        gate = torch.sigmoid(self.gate_conv(x))
        return filt * gate


class SpatialGCNBlock(nn.Module):
    """Spatial Graph Convolutional Layer

    Where the TCN handles the temporal aspect of the data, this GCN handles the
    spacial component, and shares that information between "connected" sensors.

    The implementation of Graph WaveNet by Wu et al. uses Einstein summation (torch.einsum)
    which handles the multi-dimensional matrix multiplicaiton.
    """
    def __init__(self, channels, num_sensors, emb_dim=4):
        super().__init__()
        self.nodeVec1 = nn.Parameter(torch.rand(num_sensors, emb_dim))
        self.nodeVec2 = nn.Parameter(torch.rand(emb_dim, num_sensors))

        self.mlp = nn.Conv2d(channels * 2, channels, kernel_size=(1,1))

    def _propagate(self, x, adj):
        return torch.einsum("ncvt,wv->ncwt", x, adj).contiguous()

    def forward(self, x, fixed_adj):
        adp_adj = F.softmax(F.relu(self.nodeVec1 @ self.nodeVec2), dim=1)
        h_fixed = self._propagate(x, fixed_adj)
        h_adp = self._propagate(x, adp_adj)
        combined = torch.cat([h_fixed, h_adp], dim=1)
        return self.mlp(combined)


class GraphWaveNet(nn.Module):
    def __init__(
            self,
            num_sensors: int,
            in_channels: int = 2,
            hidden_dim: int = 16,
            skip_dim: int = 32,
            end_dim: int = 64,
            out_steps: int = 12,
            kernel_size: int = 2,
            dilations: tuple[int, ...] = (1,2),
            emb_dim: int = 4,
            ):
        super().__init__()
        self.num_sensors = num_sensors
        self.out_steps = out_steps

        # Project raw sensor channels up to hidden_dim
        self.start_conv = nn.Conv2d(in_channels, hidden_dim, kernel_size=(1,1))

        # Stack spatial-temporal layers with increasing dilation
        self.tcn_blocks = nn.ModuleList()
        self.gcn_blocks = nn.ModuleList()
        self.skip_convs = nn.ModuleList()

        for f in dilations:
            self.tcn_blocks.append(GatedTCNBlock(hidden_dim, kernel_size=kernel_size, dilation=d))
            self.gcn_blocks.append(SpatialGCNBlock(hidden_dim, num_sensors=num_sensors, emb_dim=emb_dum))
            self.skip_convs.append(nn.Conv2d(hidden_dim, skip_dim, kernel_size=(1,1)))

        # Output head
        self.end_conv_1 = nn.Conv2d(skip_dim, end_dim, kernel_size=(1,1))
        self.end_conv_2 = nn.Conv2d(end_dim, out_steps, kernel_size=(1,1))

    def forward(self, x: torch.Tensor, fixed_adj: torch.Tensor) -> torch.Tensor:
        h = self.start_conv(x)
        skip_sum = None

        for tcn, gcn, skip_conv in zip(self.tcn_blocks, self.gcn_blocks, self.skip_convs):
            residual = h

            # time filtering
            h = tcn(h)
            t_new = h.size(-1)

            # skip connection
            skip_feat = skip_conv(h)
            if skip_sum is None:
                skip_sum = skip_feat
            else:
                skip_sum = skip_sump[:, :, :, -t_new:] + skip_feat

            h = gcn(h, fixed_adj)

            h = h + residual[:, :, :, -t_new:]

        # output head
        # collapses remaining time steps into out_steps predictions per sensor
        out = F.relu(skip_sum)
        out = F.relu(self.end_conv_1(out))
        out = self.end_conv_2(out)

        return out[:, :, :, -1:]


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
    print("Improved Model: Graph WaveNet\n")

    torch.manual_seed(21)
    batch_size = 4
    num_sensors = 6
    in_channels = 2
    seq_len = 12
    out_steps = 12
    hidden_dim = 16

    #train = load_split("train")
    #fit_per_sensor_models(train["X"], train["Y"], train["valid_mask"])
    #print(f"Fitted independent random forest models (one per sensor).")
    x = torch.randn(batch_size, in_channels, num_sensors, seq_len)
    target = torch.randn(batch_size, out_steps, num_sensors, 1)
    fixed_adj = torch.eye(num_sensors)

    model = GraphWaveNet(
            num_sensors=num_sensors,
            in_channels=in_channels,
            hidden_dim=hidden_dim,
            skip_dim=32,
            end_dim=64,
            out_steps=out_steps,
            kernel_size=2,
            dilations=(1,2),
            emb_dim=4,
            )

    #val = load_split("validation")
    #val_pred = predict_per_sensor(val["X"])
    #print("\nValidation performance:")
    #evaluate_predictions(val_pred)
    pred = model(x, fixed_adj)
    loss = F.l1_loss(pred, target)
    loss.backward()

    #test = load_split("test_features")
    #test_pred = predict_per_sensor(test["X"])
    #build_submission(test_pred, out_path="baseline_3_submission.csv")


if __name__ == "__main__":
    main()
