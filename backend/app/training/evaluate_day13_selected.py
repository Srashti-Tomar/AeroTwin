"""Evaluate selected Day 13 Experiment A on the held-out test split."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from app.models import TemperatureMLP


ALPHA = 0.1
FEATURE_COLUMNS = ["x", "y", "z", "t"]
TARGET_COLUMN = "T"

APP_DIR = Path(__file__).resolve().parents[1]
BACKEND_DIR = APP_DIR.parent
TEST_DATA_PATH = APP_DIR / "data" / "splits" / "test.csv"
CHECKPOINT_PATH = (
    BACKEND_DIR
    / "artifacts"
    / "day13_experiments"
    / "experiment_A"
    / "best_model.pt"
)
OUTPUT_DIR = (
    BACKEND_DIR
    / "artifacts"
    / "day13_experiments"
    / "final_test_evaluation"
)
OUTPUT_PATH = OUTPUT_DIR / "metrics.json"


def load_selected_model() -> tuple[TemperatureMLP, dict]:
    """Load only Experiment A's best checkpoint on CPU."""
    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(
            f"Selected Experiment A checkpoint was not found: {CHECKPOINT_PATH}"
        )

    try:
        checkpoint = torch.load(
            CHECKPOINT_PATH,
            map_location="cpu",
            weights_only=True,
        )
    except (OSError, RuntimeError, ValueError) as error:
        raise ValueError(
            f"Could not load the selected Experiment A checkpoint: {error}"
        ) from error

    if not isinstance(checkpoint, dict):
        raise ValueError("Experiment A checkpoint must contain a dictionary.")
    if checkpoint.get("experiment") != "A":
        raise ValueError("The selected checkpoint is not marked as Experiment A.")
    if "model_state_dict" not in checkpoint:
        raise ValueError("Experiment A checkpoint has no model_state_dict.")
    if "epoch" not in checkpoint:
        raise ValueError("Experiment A checkpoint has no best epoch.")

    model = TemperatureMLP().cpu()
    try:
        model.load_state_dict(checkpoint["model_state_dict"])
    except (RuntimeError, TypeError) as error:
        raise ValueError(
            f"Experiment A checkpoint does not match TemperatureMLP: {error}"
        ) from error

    model.eval()
    return model, checkpoint


def load_test_data() -> tuple[torch.Tensor, torch.Tensor]:
    """Load only the held-out test split and validate its expected columns."""
    if not TEST_DATA_PATH.is_file():
        raise FileNotFoundError(f"Held-out test split was not found: {TEST_DATA_PATH}")

    test_frame = pd.read_csv(TEST_DATA_PATH)
    required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing_columns = [
        column for column in required_columns if column not in test_frame.columns
    ]
    if missing_columns:
        raise ValueError(
            "Held-out test CSV is missing required columns: "
            + ", ".join(missing_columns)
        )
    if test_frame.empty:
        raise ValueError("Held-out test split contains no samples.")

    feature_values = test_frame[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    target_values = test_frame[[TARGET_COLUMN]].to_numpy(dtype=np.float32)
    if not np.isfinite(feature_values).all() or not np.isfinite(target_values).all():
        raise ValueError("Held-out test split contains non-finite values.")

    return torch.from_numpy(feature_values), torch.from_numpy(target_values)


def calculate_test_metrics(
    model: TemperatureMLP,
    features: torch.Tensor,
    targets: torch.Tensor,
) -> dict[str, float]:
    """Calculate test MSE, MAE, and RMSE on CPU."""
    if features.shape[0] == 0 or targets.shape[0] == 0:
        raise ValueError("Test metrics require at least one sample.")
    if features.shape[0] != targets.shape[0]:
        raise ValueError("Test feature and target sample counts do not match.")

    model.eval()
    with torch.no_grad():
        errors = model(features) - targets
        mse = torch.mean(errors.square()).item()
        mae = torch.mean(errors.abs()).item()

    return {"mse": mse, "mae": mae, "rmse": mse**0.5}


def main() -> None:
    """Evaluate Experiment A once and create a new final report safely."""
    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing final evaluation: {OUTPUT_DIR}"
        )

    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device("cpu")

    model, checkpoint = load_selected_model()
    test_features, test_targets = load_test_data()
    test_metrics = calculate_test_metrics(model, test_features, test_targets)

    report = {
        "model": "TemperatureMLP PINN",
        "experiment": "Day 13 Experiment A",
        "experiment_id": "A",
        "checkpoint_path": CHECKPOINT_PATH.relative_to(BACKEND_DIR).as_posix(),
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "dataset_description": (
            "Synthetic analytical heat-equation benchmark; held-out test split."
        ),
        "test_sample_count": int(test_features.shape[0]),
        "alpha": ALPHA,
        "device": str(device).upper(),
        "test_metrics": test_metrics,
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)
    try:
        with OUTPUT_PATH.open("x", encoding="utf-8") as file:
            json.dump(report, file, indent=2)
            file.write("\n")
    except FileExistsError as error:
        raise FileExistsError(
            f"Refusing to overwrite existing final evaluation report: {OUTPUT_PATH}"
        ) from error

    print("Day 13 Experiment A final held-out test evaluation complete.")
    print(f"Test metrics: {test_metrics}")
    print(f"Saved: {OUTPUT_PATH}")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, FileExistsError, ValueError, RuntimeError, OSError) as error:
        raise SystemExit(f"Final Experiment A evaluation stopped: {error}") from error
