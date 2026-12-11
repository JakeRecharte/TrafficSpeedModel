#!/usr/bin/env python3
"""Graph WaveNet for Deep Spatial-Temporal Graph Modeling,
as proposed by Wu et al.(2019).

Run:
    python models/graph_wavenet.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from tqdm.auto import tqdm

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from starter_code.load_data import load_split  # noqa: E402
from starter_code.evaluate_validation import evaluate_predictions  # noqa: E402
from starter_code.create_submission import build_submission  # noqa: E402

# All paths are built from files location so script works regardless of current working directory
REPO_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = REPO_ROOT / 'models'
OUTPUT_DIR = REPO_ROOT / 'outputs'/ 'graph_wavenet'


def calculate_normalization_stats(train_x):
    """Per-sensor mean and std over the training inputs (NaNs ignored)."""
    means = np.nanmean(train_x, axis=(0, 1))
    stds = np.nanstd(train_x, axis=(0, 1))
    stds = np.maximum(stds, 1e-3)
    return means.astype(np.float32), stds.astype(np.float32)


def normalize_array(values, means, stds):
    """Per-sensor z-score. NaN -> 0, which equals the sensor mean once
    normalized -- this is the mean-fill fix, so a fake 0 mph 'jam' is never
    fed to the graph."""
    values = (values - means) / stds
    return np.nan_to_num(values, nan=0.0).astype(np.float32)


def time_channels(timestamps: np.ndarray) -> np.ndarray:
    """Per-input-step time features: [n, 3, 12] = (tod_sin, tod_cos, weekend).

    `timestamps` is the datetime of the LAST input step. The 12 input steps are
    5 min apart, so step k has minute-of-day = last_minute + 5*(k-11), matching
    the notebook's `step_min = minutes + 5*arange(-11, 1)`. sin/cos make 23:55
    and 00:00 adjacent; the weekend flag is constant across the 12 steps.
    """
    minute_of_day = timestamps.astype("datetime64[m]").astype(np.int64) % 1440
    step_min = minute_of_day[:, None] + 5 * np.arange(-11, 1)[None, :]  # [n, 12]
    angle = 2 * np.pi * step_min / 1440.0
    tod_sin = np.sin(angle)
    tod_cos = np.cos(angle)

    day = timestamps.astype("datetime64[D]").astype(np.int64)
    weekday = (day + 3) % 7  # 1970-01-01 was a Thursday -> Monday == 0
    weekend = (weekday >= 5).astype(np.float32)[:, None] * np.ones(
        (1, step_min.shape[1]), np.float32
    )

    feats = np.stack([tod_sin, tod_cos, weekend], axis=1)  # [n, 3, 12]
    return feats.astype(np.float32)


def build_input_tensor(split, means, stds) -> torch.Tensor:
    """Model input [n, 1 + 3, num_sensors, 12]: the normalized speed channel
    plus the 3 time-feature channels broadcast across all sensors."""
    X = normalize_array(split["X"], means, stds)                      # [n, 12, S]
    X = torch.from_numpy(X).float().unsqueeze(1).permute(0, 1, 3, 2)  # [n, 1, S, 12]

    num_sensors = X.shape[2]
    tc = torch.from_numpy(time_channels(split["timestamps"]))         # [n, 3, 12]
    tc = tc[:, :, None, :].expand(-1, -1, num_sensors, -1)            # [n, 3, S, 12]

    return torch.cat([X, tc], dim=1)                                  # [n, 4, S, 12]


def build_distance_adjacency(metadata_csv, threshold: float = 0.1) -> np.ndarray:
    """Row-normalized distance graph A_dist [S, S] from sensor lat/lon.

    w_ij = exp(-(d_ij / sigma)^2), sigma = std of the pairwise haversine
    distances; weights below `threshold` are zeroed, then each row is
    normalized to sum to 1. A_dist[w, v] is the weight flowing from v into w,
    matching the einsum convention in SpatialGCNBlock._propagate.
    """
    import pandas as pd

    meta = pd.read_csv(metadata_csv)
    lat = np.radians(meta["latitude"].to_numpy(np.float64))
    lon = np.radians(meta["longitude"].to_numpy(np.float64))

    dlat = lat[:, None] - lat[None, :]
    dlon = lon[:, None] - lon[None, :]
    a = (np.sin(dlat / 2) ** 2
         + np.cos(lat[:, None]) * np.cos(lat[None, :]) * np.sin(dlon / 2) ** 2)
    dist = 2 * 6371.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))  # km, [S, S]

    off_diag = ~np.eye(dist.shape[0], dtype=bool)
    sigma = dist[off_diag].std()

    w = np.exp(-((dist / sigma) ** 2))
    w[w < threshold] = 0.0
    w = w / w.sum(axis=1, keepdims=True)  # self-weight (=1) is always kept, so no zero rows
    return w.astype(np.float32)


def make_loader(split, batch_size, shuffle, means, stds):
    """DataLoader yielding (input, normalized target, mask) batches.

    The per-sample valid_mask [n, S] is broadcast to the target's
    [n, 12, S, 1] shape so masked_mae can drop missing (sample, sensor) pairs.
    """
    X = build_input_tensor(split, means, stds)
    Y = normalize_array(split["Y"], means, stds)
    Y = torch.from_numpy(Y).float().unsqueeze(-1)

    mask = torch.from_numpy(split["valid_mask"]).bool()
    mask = mask[:, None, :, None].expand_as(Y)

    dataset = TensorDataset(X, Y, mask)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def masked_mae(pred, target, mask):
    """Mean absolute error over the entries where `mask` is True (the training
    loss). Raises if a batch has no valid targets."""
    errors = torch.abs(pred - target)
    valid_errors = errors[mask]

    if valid_errors.numel() == 0:
        raise ValueError("Batch contains no valid target values.")

    return valid_errors.mean()


def run_epoch(model, loader, optimizer=None, device="cpu", description=""):
    """Run one pass over `loader`, returning the value-weighted mean masked MAE.

    Passing an `optimizer` puts the model in train mode and does the
    backward/clip/step; leaving it None runs a no-grad evaluation pass.
    """
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    total_values = 0

    progress = tqdm(loader, desc=description, leave=False)

    for x, y, mask in progress:
        x = x.to(device)
        y = y.to(device)
        mask = mask.to(device)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            pred = model(x)
            loss = masked_mae(pred, y, mask)

            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()

        count = mask.sum().item()
        total_loss += loss.item() * count
        total_values += count

        progress.set_postfix(loss=f"{loss.item():.4f}")

    return total_loss / total_values


def predict_test(model, test_split, batch_size, device, means, stds):
    """Predict for a split and return speeds in mph, [n, 12, num_sensors].

    Builds the input tensor, runs the model batched with no gradients, then
    denormalizes and clips to the observed 0-70 mph range.
    """
    X = build_input_tensor(test_split, means, stds)

    loader = DataLoader(
        TensorDataset(X),
        batch_size=batch_size,
        shuffle=False,
        pin_memory=(device.type == "cuda"),
    )

    predictions = []
    model.eval()

    with torch.inference_mode():
        for (x,) in tqdm(loader, desc="Predicting", leave=False):
            x = x.to(device, non_blocking=True)

            pred = model(x)

            # Pred output: [batch, 12, sensors, 1]
            # Convert to: [batch, 12, sensors]
            pred = pred.squeeze(-1).cpu().numpy()
            predictions.append(pred)

    pred = np.concatenate(predictions, axis=0)
    # Convert back to mph, then clip to the observed speed range (0-70 mph).
    pred = pred * stds + means
    pred = np.clip(pred, 0.0, 70.0)
    return pred.astype(np.float32)


@torch.no_grad()
def evaluate_metrics(model, dataloader, device):
    """Compute MAE, RMSE and MAPE over the masked entries of `dataloader`.

    Values are accumulated across batches so the result matches scoring over
    the whole split at once. MAPE skips near-zero targets, where it is
    undefined. Operates in normalized units (whatever the loader yields).
    """
    model.eval()

    absolute_sum = 0.0
    squared_sum = 0.0
    value_count = 0

    mape_sum = 0.0
    mape_count = 0

    for x, target, mask in tqdm(
        dataloader,
        desc="Evaluating",
        leave=False,
    ):
        x = x.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)

        pred = model(x)
        error = pred - target

        valid_error = error[mask]
        valid_target = target[mask]

        absolute_sum += valid_error.abs().sum().item()
        squared_sum += (valid_error ** 2).sum().item()
        value_count += valid_error.numel()

        # MAPE is undefined when the target is zero
        nonzero = valid_target.abs() > 1e-8

        if nonzero.any():
            percentage_error = (
                valid_error[nonzero].abs()
                / valid_target[nonzero].abs()
            )

            mape_sum += percentage_error.sum().item()
            mape_count += nonzero.sum().item()

    mae = absolute_sum / value_count
    rmse = (squared_sum / value_count) ** 0.5

    mape = (
        100.0 * mape_sum / mape_count
        if mape_count > 0
        else float("nan")
    )

    return {
        "mae": mae,
        "rmse": rmse,
        "mape": mape,
    }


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

        self.left_padding = (kernel_size - 1) * dilation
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
        # must be padded because convolutions shrink the dimensions
        x = F.pad(x, (self.left_padding, 0, 0, 0))
        filt = torch.tanh(self.filter_conv(x))
        gate = torch.sigmoid(self.gate_conv(x))
        return filt * gate


class SpatialGCNBlock(nn.Module):
    """Spatial Graph Convolutional Layer

    Where the TCN handles the temporal aspect of the data, this GCN handles the
    spacial component, and shares that information between "connected" sensors.

    It diffuses over two graphs and sums the result: a fixed distance graph
    A_dist (built from sensor lat/lon, passed in and held as a buffer) and a
    learned adaptive graph softmax(relu(nodeVec1 @ nodeVec2)). The fixed graph
    injects road-network proximity the model can't see from speeds alone,
    while the adaptive graph learns connections not explained by distance. A
    1x1 conv (self.mlp) then mixes the diffused channels.

    The implementation of Graph WaveNet by Wu et al. uses Einstein summation (torch.einsum)
    which handles the multi-dimensional matrix multiplicaiton.
    """
    def __init__(self, channels, num_sensors, emb_dim=4, a_dist=None):
        super().__init__()
        self.num_sensors = num_sensors

        # learned node embeddings used to construct a A_adaptive
        self.nodeVec1 = nn.Parameter(torch.rand(num_sensors, emb_dim) * 0.1)
        self.nodeVec2 = nn.Parameter(torch.rand(emb_dim, num_sensors) * 0.1)

        # Fixed, row-normalized distance graph (not learned); moves with .to()
        # and is saved in the state_dict via register_buffer.
        if a_dist is None:
            a_dist = torch.zeros(num_sensors, num_sensors)
        self.register_buffer("A_dist", a_dist)

        self.mlp = nn.Conv2d(in_channels=channels, out_channels=channels, kernel_size=(1,1))

    def _propagate(self, x, adj):
        return torch.einsum("ncvt,wv->ncwt", x, adj).contiguous()

    def forward(self, x):
        # Diffuse over both the fixed distance graph and the learned adaptive
        # graph, then mix with a 1x1 conv (Wu et al. 2019).
        adp_adj = F.softmax(F.relu(self.nodeVec1 @ self.nodeVec2), dim=1)
        prop = self._propagate(x, self.A_dist) + self._propagate(x, adp_adj)
        return self.mlp(prop)


class GraphWaveNet(nn.Module):
    """Full Graph WaveNet: stacked spatial-temporal layers over all sensors.

    A 1x1 start conv lifts the input channels to hidden_dim. Then for each
    dilation it applies a gated TCN (time) and a spatial GCN (sensors) with a
    residual connection, while a per-layer skip connection accumulates into a
    skip sum. A two-layer 1x1 output head turns that into `out_steps`
    predictions per sensor. Input is [n, in_channels, num_sensors, 12];
    output is [n, out_steps, num_sensors, 1].
    """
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
            a_dist=None,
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
            self.tcn_blocks.append(GatedTCNBlock(hidden_dim, kernel_size=kernel_size, dilation=f))
            self.gcn_blocks.append(SpatialGCNBlock(hidden_dim, num_sensors=num_sensors, emb_dim=emb_dim, a_dist=a_dist))
            self.skip_convs.append(nn.Conv2d(hidden_dim, skip_dim, kernel_size=(1,1)))

        # Output head
        self.end_conv_1 = nn.Conv2d(skip_dim, end_dim, kernel_size=(1,1))
        self.end_conv_2 = nn.Conv2d(end_dim, out_steps, kernel_size=(1,1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Each TCN shrinks the time dimension, so skip features and residuals
        # are sliced to the latest t_new steps (-t_new:) before being added,
        # keeping the time axes aligned. The head then reads the final step.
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
                skip_sum = skip_sum[:, :, :, -t_new:] + skip_feat

            h = gcn(h)

            h = h + residual[:, :, :, -t_new:]

        # output head
        # collapses remaining time steps into out_steps predictions per sensor
        out = F.relu(skip_sum)
        out = F.relu(self.end_conv_1(out))
        out = self.end_conv_2(out)

        return out[:, :, :, -1:]


def main() -> None:
    print("Improved Model: Graph WaveNet\n")

    torch.manual_seed(21)
    batch_size = 32
    seq_len = 12
    num_sensors = 207
    in_channels = 4  # 1 speed + 3 time features (tod sin/cos, weekend)
    hidden_dim = 32
    skip_dim = 64
    end_dim = 128
    out_steps = 12
    kernel_size = 2
    emb_dim = 10

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device {device}")

    epochs = 50
    alpha = 3e-3
    epochs_wo_improvement = 0
    early_stopping_patience = 6

    train = load_split("train")
    val = load_split("validation")

    # Per-sensor normalization stats, computed from the training inputs only.
    means, stds = calculate_normalization_stats(train["X"])

    train_loader = make_loader(train, batch_size, shuffle=True, means=means, stds=stds)

    # Fixed distance graph from sensor coordinates, shared by all GCN blocks.
    a_dist = torch.from_numpy(
        build_distance_adjacency(REPO_ROOT / "data" / "sensor_metadata.csv")
    )

    model = GraphWaveNet(
            num_sensors=num_sensors,
            in_channels=in_channels,
            hidden_dim=hidden_dim,
            skip_dim=skip_dim,
            end_dim=end_dim,
            out_steps=out_steps,
            kernel_size=kernel_size,
            dilations=(1,2,4,8),
            emb_dim=emb_dim,
            a_dist=a_dist,
            ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=alpha)
    best_val_loss = float("inf")

    for epoch in range(1, epochs + 1):
        train_loss = run_epoch(
                model,
                train_loader,
                optimizer=optimizer,
                device=device,
                description=f"Epoch {epoch}/{epochs} [train]",
                )
        # Validate on the official masked MAE in mph (predict_test denormalizes
        # and clips), so model selection matches the reported metric and the
        # GRU teammate's approach.
        val_pred = predict_test(model, val, batch_size, device, means, stds)
        expanded_mask = np.repeat(
            val["valid_mask"][:, None, :], val_pred.shape[1], axis=1
        )
        val_mae = float(np.abs(val_pred - val["Y"])[expanded_mask].mean())

        if val_mae < best_val_loss:
            best_val_loss = val_mae

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "MAE": val_mae,
                    "means": means,
                    "stds": stds,
                },
                MODEL_DIR / "graph_wavenet_best.pt",
            )

            print(
                f"\nNew best model found! "
                f"Epoch {epoch}, validation MAE {val_mae:.4f} mph "
                f"(saved graph_wavenet_best.pt)\n"
            )
            epochs_wo_improvement = 0
        else:
            epochs_wo_improvement += 1

        if epochs_wo_improvement >= early_stopping_patience:
            print(f"Early stopping at epoch {epoch}.")
            break


    best_path = MODEL_DIR / "graph_wavenet_best.pt"

    # weights_only=False: this checkpoint is written by this script and holds
    # the means/stds numpy arrays, which the default (weights_only=True) in
    # torch>=2.6 refuses to unpickle.
    checkpoint = torch.load(
            best_path,
            map_location=device,
            weights_only=False,
            )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)

    # Validation Metrics

    val_pred = predict_test(
        model=model,
        test_split=val,
        batch_size=32,
        device=device,
        means=means,
        stds=stds,
    )

    print("\nValidation performance(official metrics):")
    evaluate_predictions(val_pred)
    for h, minutes in [(0, 5), (2, 15), (5, 30), (11, 60)]:
        err = np.abs(val_pred[:, h, :] - val["Y"][:, h, :])[val["valid_mask"]]
        print(f"    MAE @ {minutes:2d} min: {err.mean():.4f}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    np.save(OUTPUT_DIR / "gwn_val_pred.npy", val_pred)

    test = load_split("test_features")
    
    test_pred = predict_test(
        model=model,
        test_split=test,
        batch_size=32,
        device=device,
        means=means,
        stds=stds,
    )
    build_submission(
        test_pred,
        out_path=REPO_ROOT / "graph_wavenet_submission.csv"
    )

    print("Submission created: graph_wavenet_submission.csv")


if __name__ == "__main__":
    main()
