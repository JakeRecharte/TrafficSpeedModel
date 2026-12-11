#!/usr/bin/env python3
"""GRU decoder-encoder deep learning model.

Run:
    python models/gru_encoder_decoder.py
"""

from __future__ import annotations

import argparse
import copy
import io
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from starter_code.load_data import load_split
from starter_code.evaluate_validation import evaluate_predictions
from starter_code.create_submission import build_submission


class GRUEncoderDecoder(nn.Module):
    """
    A neural network utilizing Gated Recurrent Units(GRUs) to map inputs to outputs.
    Encoding reads the input and updates a hidden state at each step.
    Decoding starts with the hidden state and generates ouput tokens.
    """
    def __init__(
        self,
        num_sensors: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        forecast_horizon: int = 12,
        dropout: float = 0.2,
    ):
        super().__init__()

        self.num_sensors = num_sensors
        self.forecast_horizon = forecast_horizon

        self.encoder = nn.GRU(
            input_size=num_sensors,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        self.decoder = nn.GRU(
            input_size=num_sensors,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        self.output_layer = nn.Linear(hidden_size, num_sensors)

    def forward(
        self,
        x: torch.Tensor,
        y: torch.Tensor | None = None,
        teacher_forcing_ratio: float = 0.0,
    ) -> torch.Tensor:
        """Encode the input sequence, then decode `forecast_horizon` steps.

        The encoder reads all 12 history steps and returns its final hidden
        state. The decoder is seeded with the last observed step and predicts
        one step at a time, feeding each prediction back in as the next input.
        During training, with probability `teacher_forcing_ratio`, the true
        value `y` is fed instead of the prediction (teacher forcing). Returns
        [batch, forecast_horizon, num_sensors].
        """

        _, hidden = self.encoder(x)

        decoder_input = x[:, -1:, :]

        preds = []

        for step in range(self.forecast_horizon):
            decoder_output, hidden = self.decoder(
                decoder_input,
                hidden,
            )

            pred = self.output_layer(
                decoder_output[:, -1, :]
            )

            preds.append(pred.unsqueeze(1))

            use_teacher_forcing = (
                y is not None
                and torch.rand(1).item() < teacher_forcing_ratio
            )

            if use_teacher_forcing:
                decoder_input = y[:, step:step + 1, :]
            else:
                decoder_input = pred.unsqueeze(1)

        return torch.cat(preds, dim=1)


def masked_mae(
    pred: torch.Tensor,
    y: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    """Mean absolute error over valid entries only.

    `valid_mask` is [batch, num_sensors]; it is broadcast across the forecast
    horizon so that (sample, sensor) pairs flagged as missing are dropped from
    the loss.
    """

    mask = valid_mask.unsqueeze(1).expand_as(y)

    error = torch.abs(pred - y)

    return error[mask].mean()


def calculate_normalization_stats(train_x: np.ndarray):
    """Per-sensor mean and std over the training inputs (NaNs ignored).

    std is floored at 1e-3 so a sensor with (near) constant speed never causes
    a divide-by-zero during normalization.
    """

    means = np.nanmean(train_x, axis=(0, 1))
    stds = np.nanstd(train_x, axis=(0, 1))

    stds = np.maximum(stds, 1e-3)

    return (
        means.astype(np.float32),
        stds.astype(np.float32),
    )


def normalize_array(
    values: np.ndarray,
    means: np.ndarray,
    stds: np.ndarray,
):
    """Per-sensor z-score. NaN -> 0, which equals the sensor mean once
    normalized, so missing readings are not mistaken for a 0 mph jam."""
    values = (values - means) / stds
    return np.nan_to_num(values, nan=0.0).astype(np.float32)


@torch.no_grad()
def predict(
        model: nn.Module,
        x: np.ndarray,
        means: np.ndarray,
        stds: np.ndarray,
        device: torch.device,
        batch_size: int = 256,
        ) -> np.ndarray:
    """Predict in mph for raw inputs `x` [num_samples, 12, num_sensors].

    Normalizes the inputs, runs the model in batches with teacher forcing off,
    then denormalizes the predictions back to mph and clips negative speeds to
    0. Returns [num_samples, forecast_horizon, num_sensors].
    """

    x_normalized = normalize_array(x, means, stds)

    loader = DataLoader(
        torch.from_numpy(x_normalized),
        batch_size=batch_size,
        shuffle=False,
    )

    model.eval()
    pred = []

    for batch_x in loader:
        batch_x = batch_x.to(device)

        batch_pred = model(
            batch_x,
            y=None,
            teacher_forcing_ratio=0.0,
        )

        pred.append(
            batch_pred.cpu().numpy()
        )

    pred = np.concatenate(pred, axis=0)

    # Convert predictions back to mph
    pred = pred * stds + means

    # Speeds should not be negative
    pred = np.maximum(pred, 0.0)

    return pred.astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--output", default="gru_submission.csv")
    args = parser.parse_args()

    torch.manual_seed(21)
    np.random.seed(21)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Using device: {device}")

    train = load_split("train")
    validation = load_split("validation")
    test = load_split("test_features")

    x_train = train["X"]
    y_train = train["Y"]
    train_valid_mask = train["valid_mask"]

    x_validation = validation["X"]
    y_validation = validation["Y"]

    num_sensors = x_train.shape[2]
    input_steps = x_train.shape[1]
    forecast_horizon = y_train.shape[1]

    print(f"Training X shape:     {x_train.shape}")
    print(f"Training Y shape:     {y_train.shape}")
    print(f"Validation X shape:   {x_validation.shape}")
    print(f"Test X shape:         {test['X'].shape}")

    # Normalize
    means, stds = calculate_normalization_stats(x_train)

    x_train_norm = normalize_array(x_train, means, stds)
    y_train_norm = normalize_array(y_train, means, stds)

    x_validation_norm = normalize_array(
        x_validation,
        means,
        stds,
    )

    y_validation_norm = normalize_array(
        y_validation,
        means,
        stds,
    )

    train_dataset = TensorDataset(
        torch.from_numpy(x_train_norm),
        torch.from_numpy(y_train_norm),
        torch.from_numpy(train_valid_mask.astype(bool)),
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        pin_memory=(device.type == "cuda"),
    )

    model = GRUEncoderDecoder(
        num_sensors=num_sensors,
        hidden_size=args.hidden_size,
        num_layers=args.layers,
        forecast_horizon=forecast_horizon,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=1e-5,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=4,
    )

    best_validation_mae = float("inf")
    best_validation_metrics = None
    best_state = None

    for epoch in range(args.epochs):
        model.train()

        total_train_loss = 0.0
        total_samples = 0

        # Slowly reduce teacher forcing over training.
        teacher_forcing_ratio = max(
            0.1,
            0.7 * (1.0 - epoch / args.epochs),
        )

        for batch_x, batch_y, batch_mask in train_loader:
            batch_x = batch_x.to(device, non_blocking=True)
            batch_y = batch_y.to(device, non_blocking=True)
            batch_mask = batch_mask.to(device, non_blocking=True)

            optimizer.zero_grad()

            pred = model(
                x=batch_x,
                y=batch_y,
                teacher_forcing_ratio=teacher_forcing_ratio,
            )

            loss = masked_mae(
                pred,
                batch_y,
                batch_mask,
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0,
            )

            optimizer.step()

            total_train_loss += loss.item() * batch_x.size(0)
            total_samples += batch_x.size(0)

        train_mae_normalized = total_train_loss / total_samples

        validation_predictions = predict(
            model=model,
            x=x_validation,
            means=means,
            stds=stds,
            device=device,
        )

        # Keep the helper's normal output suppressed during training so that
        # metrics are printed only when a new best model is found.
        with redirect_stdout(io.StringIO()):
            validation_metrics = evaluate_predictions(
                validation_predictions
            )

        validation_mae = validation_metrics["MAE"]

        scheduler.step(validation_mae)

        if validation_mae < best_validation_mae:
            best_validation_mae = validation_mae
            best_validation_metrics = validation_metrics.copy()
            best_state = copy.deepcopy(model.state_dict())

            print(
                f"New best model at epoch {epoch + 1}: "
                f"MAE={validation_metrics['MAE']:.4f}, "
                f"RMSE={validation_metrics['RMSE']:.4f}, "
                f"MAPE={validation_metrics['MAPE']:.4f}%"
            )

            torch.save(
                {
                    "model_state": best_state,
                    "means": means,
                    "stds": stds,
                    "validation_metrics": validation_metrics,
                },
                "best_gru_encoder_decoder.pt",
            )

            print("Best model saved.")

    # Restore best model
    if best_state is not None:
        model.load_state_dict(best_state)

    if best_validation_metrics is not None:
        print("\nFinal best validation metrics:")
        print(f"MAE : {best_validation_metrics['MAE']:.4f}")
        print(f"RMSE: {best_validation_metrics['RMSE']:.4f}")
        print(f"MAPE: {best_validation_metrics['MAPE']:.4f}%")

    test_predictions = predict(
        model=model,
        x=test["X"],
        means=means,
        stds=stds,
        device=device,
    )

    print(f"Full test prediction shape: {test_predictions.shape}")

    submission = build_submission(
        test_predictions,
        out_path=args.output,
    )

    print(f"Created submission with {len(submission)} rows.")


if __name__ == "__main__":
    main()
