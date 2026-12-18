
"""Train a small CPU-only data baseline for AeroTwin."""

import csv
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from app.models import TemperatureMLP


# Reproducible, laptop-friendly configuration.
SEED = 42
BATCH_SIZE = 512
MAX_EPOCHS = 100
LEARNING_RATE = 1e-3
PATIENCE = 12

APP_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = APP_DIR / "data"
ARTIFACT_DIR = APP_DIR.parent / "artifacts" / "baseline"

FEATURE_COLUMNS = ["x", "y", "z", "t"]
TARGET_COLUMN = "T"


def load_split(filename: str) -> TensorDataset:
    """Load one CSV split as float32 PyTorch tensors."""
    path = DATA_DIR / "splits" / filename
    values = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float32)

    features = torch.from_numpy(values[:, :4])
    targets = torch.from_numpy(values[:, 4:5])

    return TensorDataset(features, targets)


def evaluate(model, loader, loss_function):
    """Calculate mean MSE, MAE and RMSE for a data split."""
    model.eval()
    total_squared_error = 0.0
    total_absolute_error = 0.0
    total_samples = 0

    with torch.no_grad():
        for features, targets in loader:
            predictions = model(features)
            errors = predictions - targets

            total_squared_error += torch.sum(errors ** 2).item()
            total_absolute_error += torch.sum(torch.abs(errors)).item()
            total_samples += targets.numel()

    mse = total_squared_error / total_samples
    mae = total_absolute_error / total_samples
    rmse = mse ** 0.5

    return {"mse": mse, "mae": mae, "rmse": rmse}


def main():
    """Train, validate, test and save the baseline model."""
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(min(4, torch.get_num_threads()))

    device = torch.device("cpu")
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    train_dataset = load_split("train.csv")
    validation_dataset = load_split("validation.csv")
    test_dataset = load_split("test.csv")

    generator = torch.Generator().manual_seed(SEED)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
        num_workers=0,
    )
    validation_loader = DataLoader(
        validation_dataset, batch_size=BATCH_SIZE, shuffle=False
    )
    test_loader = DataLoader(
        test_dataset, batch_size=BATCH_SIZE, shuffle=False
    )

    model = TemperatureMLP().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_function = nn.MSELoss()

    best_validation_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    history = []

    checkpoint_path = ARTIFACT_DIR / "best_model.pt"

    print("AeroTwin data-only baseline training")
    print(f"Device: {device}")
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(validation_dataset)}")
    print(f"Test samples: {len(test_dataset)}")

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        running_loss = 0.0
        sample_count = 0

        for features, targets in train_loader:
            features = features.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            predictions = model(features)
            loss = loss_function(predictions, targets)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * targets.size(0)
            sample_count += targets.size(0)

        train_loss = running_loss / sample_count
        validation_metrics = evaluate(
            model, validation_loader, loss_function
        )
        validation_loss = validation_metrics["mse"]

        history.append({
            "epoch": epoch,
            "training_loss": train_loss,
            "validation_loss": validation_loss,
            "validation_mae": validation_metrics["mae"],
            "validation_rmse": validation_metrics["rmse"],
        })

        print(
            f"Epoch {epoch:03d}/{MAX_EPOCHS} | "
            f"train MSE: {train_loss:.8f} | "
            f"validation MSE: {validation_loss:.8f}"
        )

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            best_epoch = epoch
            epochs_without_improvement = 0

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": best_epoch,
                    "validation_loss": best_validation_loss,
                    "feature_columns": FEATURE_COLUMNS,
                    "target_column": TARGET_COLUMN,
                    "config": {
                        "seed": SEED,
                        "batch_size": BATCH_SIZE,
                        "learning_rate": LEARNING_RATE,
                        "max_epochs": MAX_EPOCHS,
                    },
                },
                checkpoint_path,
            )
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= PATIENCE:
            print(f"Early stopping at epoch {epoch}.")
            break

    # Restore the best validation checkpoint before final testing.
    checkpoint = torch.load(
        checkpoint_path, map_location=device, weights_only=True
    )
    model.load_state_dict(checkpoint["model_state_dict"])

    test_metrics = evaluate(model, test_loader, loss_function)

    history_path = ARTIFACT_DIR / "training_history.csv"
    with history_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)

    metrics = {
        "model": "TemperatureMLP",
        "device": "CPU",
        "dataset": "synthetic analytical heat-equation benchmark",
        "training_samples": len(train_dataset),
        "validation_samples": len(validation_dataset),
        "test_samples": len(test_dataset),
        "best_epoch": best_epoch,
        "best_validation_mse": best_validation_loss,
        "test_metrics": test_metrics,
        "training_config": {
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "maximum_epochs": MAX_EPOCHS,
            "early_stopping_patience": PATIENCE,
            "seed": SEED,
        },
    }

    metrics_path = ARTIFACT_DIR / "metrics.json"
    metrics_path.write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )

    epochs = [row["epoch"] for row in history]
    train_losses = [row["training_loss"] for row in history]
    validation_losses = [row["validation_loss"] for row in history]

    plt.figure(figsize=(9, 5))
    plt.plot(epochs, train_losses, label="Training MSE")
    plt.plot(epochs, validation_losses, label="Validation MSE")
    plt.xlabel("Epoch")
    plt.ylabel("Mean Squared Error")
    plt.title("AeroTwin Data-only Baseline Training")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(ARTIFACT_DIR / "loss_curve.png", dpi=150)
    plt.close()

    print("\nTraining complete.")
    print(f"Best epoch: {best_epoch}")
    print(f"Best validation MSE: {best_validation_loss:.8f}")
    print(f"Test MAE: {test_metrics['mae']:.8f}")
    print(f"Test RMSE: {test_metrics['rmse']:.8f}")
    print(f"Artifacts saved in: {ARTIFACT_DIR}")


if __name__ == "__main__":
    main()
