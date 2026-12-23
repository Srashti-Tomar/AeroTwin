
"""Train an actual physics-informed temperature model for AeroTwin."""

import csv
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from app.models import TemperatureMLP, heat_equation_physics_loss



MAX_EPOCHS = 100
BATCH_SIZE = 512
COLLOCATION_BATCH_SIZE = 128
LEARNING_RATE = 1e-3
PATIENCE = 15
ALPHA = 0.1

LAMBDA_PDE = 0.1
LAMBDA_INITIAL = 0.1
LAMBDA_BOUNDARY = 0.1


APP_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = APP_DIR / "data"
COLLOCATION_DIR = DATA_DIR / "collocation_samples"
ARTIFACT_DIR = APP_DIR.parent / "artifacts" / "pinn"

SEED = 42
FEATURE_COLUMNS = ["x", "y", "z", "t"]


def load_csv_tensors(path, target=False):
    """Load coordinate or supervised dataset CSV as float32 tensors."""
    values = pd.read_csv(path).to_numpy(dtype=np.float32)

    if target:
        return (
            torch.from_numpy(values[:, :4]),
            torch.from_numpy(values[:, 4:5]),
        )

    return torch.from_numpy(values)


def sample_rows(data, count):
    """Sample rows with replacement from a tensor."""
    indices = torch.randint(0, len(data), (count,))
    return data[indices]


def initial_temperature(inputs):
    """Analytical initial condition at t=0."""
    x = inputs[:, 0:1]
    y = inputs[:, 1:2]
    z = inputs[:, 2:3]

    return (
        torch.sin(torch.pi * x)
        * torch.sin(torch.pi * y)
        * torch.sin(torch.pi * z)
    )


def evaluate(model, features, targets):
    """Calculate supervised MSE, MAE and RMSE."""
    model.eval()

    with torch.no_grad():
        predictions = model(features)
        errors = predictions - targets

        mse = torch.mean(errors.square()).item()
        mae = torch.mean(errors.abs()).item()

    return {
        "mse": mse,
        "mae": mae,
        "rmse": mse ** 0.5,
    }


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(min(4, torch.get_num_threads()))

    device = torch.device("cpu")
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    # Supervised dataset.
    train_x, train_y = load_csv_tensors(
        DATA_DIR / "splits" / "train.csv", target=True
    )
    validation_x, validation_y = load_csv_tensors(
        DATA_DIR / "splits" / "validation.csv", target=True
    )
    test_x, test_y = load_csv_tensors(
        DATA_DIR / "splits" / "test.csv", target=True
    )

    # Physics collocation datasets.
    interior = load_csv_tensors(COLLOCATION_DIR / "interior.csv")
    initial = load_csv_tensors(COLLOCATION_DIR / "initial.csv")
    boundary = load_csv_tensors(COLLOCATION_DIR / "boundary.csv")

    model = TemperatureMLP().to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=LEARNING_RATE
    )
    data_loss_function = nn.MSELoss()

    best_validation_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    history = []

    checkpoint_path = ARTIFACT_DIR / "best_pinn_model.pt"

    print("AeroTwin Physics-Informed Neural Network training")
    print(f"Device: {device}")
    print(f"Training samples: {len(train_x)}")
    print(f"Interior points: {len(interior)}")
    print(f"Initial points: {len(initial)}")
    print(f"Boundary points: {len(boundary)}")

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()

        permutation = torch.randperm(len(train_x))

        totals = {
            "data": 0.0,
            "pde": 0.0,
            "initial": 0.0,
            "boundary": 0.0,
            "total": 0.0,
        }

        batches = 0

        for start in range(0, len(train_x), BATCH_SIZE):
            indices = permutation[start:start + BATCH_SIZE]

            data_x = train_x[indices].to(device)
            data_y = train_y[indices].to(device)

            interior_batch = sample_rows(
                interior, COLLOCATION_BATCH_SIZE
            ).to(device)

            initial_batch = sample_rows(
                initial, COLLOCATION_BATCH_SIZE
            ).to(device)

            boundary_batch = sample_rows(
                boundary, COLLOCATION_BATCH_SIZE
            ).to(device)

            optimizer.zero_grad()

            # 1. Supervised data loss.
            predictions = model(data_x)
            data_loss = data_loss_function(predictions, data_y)

            # 2. Physics loss: 3D transient heat equation.
            pde_loss = heat_equation_physics_loss(
                model, interior_batch, alpha=ALPHA
            )

            # 3. Initial condition loss.
            initial_predictions = model(initial_batch)
            initial_targets = initial_temperature(initial_batch)

            initial_loss = data_loss_function(
                initial_predictions, initial_targets
            )

            # 4. Zero-temperature boundary condition loss.
            boundary_predictions = model(boundary_batch)
            boundary_targets = torch.zeros_like(boundary_predictions)

            boundary_loss = data_loss_function(
                boundary_predictions, boundary_targets
            )

            # Combined PINN objective.
            total_loss = (
                data_loss
                + LAMBDA_PDE * pde_loss
                + LAMBDA_INITIAL * initial_loss
                + LAMBDA_BOUNDARY * boundary_loss
            )

            total_loss.backward()
            optimizer.step()

            totals["data"] += data_loss.item()
            totals["pde"] += pde_loss.item()
            totals["initial"] += initial_loss.item()
            totals["boundary"] += boundary_loss.item()
            totals["total"] += total_loss.item()
            batches += 1

        epoch_losses = {
            name: value / batches
            for name, value in totals.items()
        }

        validation_metrics = evaluate(
            model, validation_x, validation_y
        )
        validation_loss = validation_metrics["mse"]

        row = {
            "epoch": epoch,
            **{f"{name}_loss": value
               for name, value in epoch_losses.items()},
            "validation_mse": validation_loss,
            "validation_mae": validation_metrics["mae"],
            "validation_rmse": validation_metrics["rmse"],
        }
        history.append(row)

        print(
            f"Epoch {epoch:02d}/{MAX_EPOCHS} | "
            f"Total: {epoch_losses['total']:.6f} | "
            f"Data: {epoch_losses['data']:.6f} | "
            f"PDE: {epoch_losses['pde']:.6f} | "
            f"IC: {epoch_losses['initial']:.6f} | "
            f"BC: {epoch_losses['boundary']:.6f} | "
            f"Val MSE: {validation_loss:.6f}"
        )

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            best_epoch = epoch

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": best_epoch,
                    "validation_loss": best_validation_loss,
                    "feature_columns": FEATURE_COLUMNS,
                    "target_column": "T",
                    "alpha": ALPHA,
                    "loss_weights": {
                        "pde": LAMBDA_PDE,
                        "initial": LAMBDA_INITIAL,
                        "boundary": LAMBDA_BOUNDARY,
                    },
                    "config": {
                        "seed": SEED,
                        "maximum_epochs": MAX_EPOCHS,
                        "batch_size": BATCH_SIZE,
                        "collocation_batch_size": COLLOCATION_BATCH_SIZE,
                        "learning_rate": LEARNING_RATE,
                    },
                },
                checkpoint_path,
            )

        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= PATIENCE:
            print(f"Early stopping at epoch {epoch}.")
            break
    # Evaluate the best validation checkpoint on the test split.
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )
    model.load_state_dict(checkpoint["model_state_dict"])

    test_metrics = evaluate(model, test_x, test_y)

    # Save training history.
    with (ARTIFACT_DIR / "training_history.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file, fieldnames=history[0].keys()
        )
        writer.writeheader()
        writer.writerows(history)

    metrics = {
        "model": "TemperatureMLP PINN",
        "device": "CPU",
        "dataset": "synthetic analytical heat-equation benchmark",
        "best_epoch": best_epoch,
        "best_validation_mse": best_validation_loss,
        "test_metrics": test_metrics,
        "physics": {
            "equation": "T_t = alpha * (T_xx + T_yy + T_zz)",
            "alpha": ALPHA,
            "initial_condition": (
                "sin(pi*x) * sin(pi*y) * sin(pi*z)"
            ),
            "boundary_condition": "T = 0 on all six faces",
        },
        "loss_weights": {
            "data": 1.0,
            "pde": LAMBDA_PDE,
            "initial": LAMBDA_INITIAL,
            "boundary": LAMBDA_BOUNDARY,
        },
    }

    (ARTIFACT_DIR / "metrics.json").write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )

    print("\nPINN training complete.")
    print(f"Best epoch: {best_epoch}")
    print(f"Best validation MSE: {best_validation_loss:.8f}")
    print(f"Test MAE: {test_metrics['mae']:.8f}")
    print(f"Test RMSE: {test_metrics['rmse']:.8f}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Artifacts: {ARTIFACT_DIR}")


if __name__ == "__main__":
    main()
