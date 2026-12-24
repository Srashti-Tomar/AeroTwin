"""Compare the saved baseline and PINN against AeroTwin's exact solution."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch

from app.models import TemperatureMLP, heat_equation_physics_loss


ALPHA = 0.1
SEED = 2026
PDE_POINT_COUNT = 2000
FEATURE_COLUMNS = ["x", "y", "z", "t"]

APP_DIR = Path(__file__).resolve().parents[1]
BACKEND_DIR = APP_DIR.parent
DATA_PATH = APP_DIR / "data" / "splits" / "test.csv"
BASELINE_CHECKPOINT_PATH = (
    BACKEND_DIR / "artifacts" / "baseline" / "best_model.pt"
)
PINN_CHECKPOINT_PATH = (
    BACKEND_DIR / "artifacts" / "pinn" / "best_pinn_model.pt"
)
OUTPUT_DIR = BACKEND_DIR / "artifacts" / "comparison"


def analytical_temperature(inputs: torch.Tensor) -> torch.Tensor:
    """Return the exact heat-equation solution for x, y, z, t rows."""
    if inputs.ndim != 2 or inputs.shape[1] != 4:
        raise ValueError("Expected a 2D tensor with columns x, y, z, t.")

    x, y, z, t = inputs.split(1, dim=1)
    decay = torch.exp(-3 * ALPHA * torch.pi**2 * t)

    return (
        decay
        * torch.sin(torch.pi * x)
        * torch.sin(torch.pi * y)
        * torch.sin(torch.pi * z)
    )


def calculate_metrics(
    predictions: torch.Tensor,
    targets: torch.Tensor,
) -> dict[str, float]:
    """Calculate element-wise MSE, MAE, and RMSE for matching tensors."""
    if predictions.shape != targets.shape:
        raise ValueError("Predictions and targets must have the same shape.")
    if predictions.numel() == 0:
        raise ValueError("Predictions and targets must not be empty.")

    errors = predictions - targets
    mse = torch.mean(errors.square()).item()

    return {
        "mse": mse,
        "mae": torch.mean(errors.abs()).item(),
        "rmse": mse**0.5,
    }


def load_model(checkpoint_path: Path) -> tuple[TemperatureMLP, dict]:
    """Load a saved TemperatureMLP checkpoint on CPU without changing it."""
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )
    model = TemperatureMLP().cpu()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


def save_error_comparison(
    baseline_errors: torch.Tensor,
    pinn_errors: torch.Tensor,
    baseline_pde_mse: float,
    pinn_pde_mse: float,
    output_path: Path,
) -> None:
    """Save test absolute-error distributions and PDE residual comparison."""
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    axes[0].boxplot(
        [baseline_errors.abs().flatten().numpy(), pinn_errors.abs().flatten().numpy()],
        tick_labels=["Baseline", "PINN"],
        showfliers=False,
    )
    axes[0].set_title("Absolute error on held-out test samples")
    axes[0].set_ylabel("Absolute temperature error")
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].bar(
        ["Baseline", "PINN"],
        [baseline_pde_mse, pinn_pde_mse],
        color=["#4472C4", "#ED7D31"],
    )
    axes[1].set_title("PDE residual MSE on shared interior points")
    axes[1].set_ylabel("Mean squared residual")
    axes[1].grid(axis="y", alpha=0.3)

    figure.suptitle("AeroTwin model comparison vs analytical solution")
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def main() -> None:
    """Evaluate both saved models and write comparison artifacts."""
    torch.set_num_threads(min(4, torch.get_num_threads()))

    # The test CSV includes its original target, but targets are recomputed
    # from coordinates here so this comparison is independent of that column.
    test_frame = pd.read_csv(DATA_PATH)
    test_inputs = torch.tensor(
        test_frame[FEATURE_COLUMNS].to_numpy(),
        dtype=torch.float32,
        device="cpu",
    )
    analytical_targets = analytical_temperature(test_inputs)

    baseline_model, baseline_checkpoint = load_model(
        BASELINE_CHECKPOINT_PATH
    )
    pinn_model, pinn_checkpoint = load_model(PINN_CHECKPOINT_PATH)

    with torch.no_grad():
        baseline_predictions = baseline_model(test_inputs)
        pinn_predictions = pinn_model(test_inputs)

    baseline_errors = baseline_predictions - analytical_targets
    pinn_errors = pinn_predictions - analytical_targets
    baseline_metrics = calculate_metrics(
        baseline_predictions, analytical_targets
    )
    pinn_metrics = calculate_metrics(pinn_predictions, analytical_targets)

    # Generate once and pass the exact same points to both PDE evaluations.
    generator = torch.Generator(device="cpu").manual_seed(SEED)
    interior_points = torch.rand(
        PDE_POINT_COUNT,
        4,
        generator=generator,
        dtype=torch.float32,
        device="cpu",
    )
    baseline_pde_mse = heat_equation_physics_loss(
        baseline_model, interior_points, alpha=ALPHA
    ).item()
    pinn_pde_mse = heat_equation_physics_loss(
        pinn_model, interior_points, alpha=ALPHA
    ).item()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    predictions_frame = test_frame[FEATURE_COLUMNS].copy()
    predictions_frame["analytical_temperature"] = (
        analytical_targets.squeeze(1).numpy()
    )
    predictions_frame["baseline_prediction"] = (
        baseline_predictions.squeeze(1).numpy()
    )
    predictions_frame["baseline_error"] = baseline_errors.squeeze(1).numpy()
    predictions_frame["pinn_prediction"] = pinn_predictions.squeeze(1).numpy()
    predictions_frame["pinn_error"] = pinn_errors.squeeze(1).numpy()
    predictions_frame.to_csv(OUTPUT_DIR / "predictions.csv", index=False)

    metrics = {
        "dataset": "synthetic analytical heat-equation benchmark",
        "reference": "analytical solution computed from x, y, z, t",
        "device": "CPU",
        "alpha": ALPHA,
        "test_samples": len(test_inputs),
        "pde_evaluation": {
            "point_count": PDE_POINT_COUNT,
            "seed": SEED,
            "points_shared_by_models": True,
        },
        "models": {
            "baseline": {
                "checkpoint": BASELINE_CHECKPOINT_PATH.relative_to(BACKEND_DIR).as_posix(),
                "checkpoint_epoch": baseline_checkpoint.get("epoch"),
                "test_metrics": baseline_metrics,
                "pde_residual_mse": baseline_pde_mse,
            },
            "pinn": {
                "checkpoint": PINN_CHECKPOINT_PATH.relative_to(BACKEND_DIR).as_posix(),
                "checkpoint_epoch": pinn_checkpoint.get("epoch"),
                "test_metrics": pinn_metrics,
                "pde_residual_mse": pinn_pde_mse,
            },
        },
    }
    (OUTPUT_DIR / "metrics.json").write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )

    save_error_comparison(
        baseline_errors,
        pinn_errors,
        baseline_pde_mse,
        pinn_pde_mse,
        OUTPUT_DIR / "error_comparison.png",
    )

    print("AeroTwin comparison complete.")
    print(f"Baseline test metrics: {baseline_metrics}")
    print(f"PINN test metrics: {pinn_metrics}")
    print(f"Baseline PDE residual MSE: {baseline_pde_mse:.8f}")
    print(f"PINN PDE residual MSE: {pinn_pde_mse:.8f}")
    print(f"Artifacts saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
