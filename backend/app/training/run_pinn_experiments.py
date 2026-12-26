"""Run controlled PINN loss-weight experiments without test-set leakage.

The test split is intentionally never loaded by this script. It is reserved
for a separate final evaluation after a configuration is selected by
validation MSE.
"""

import csv
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from app.models import TemperatureMLP, heat_equation_physics_loss


SEED = 42
ALPHA = 0.1
LEARNING_RATE = 0.001
BATCH_SIZE = 512
COLLOCATION_BATCH_SIZE = 128
MAX_EPOCHS = 100
PATIENCE = 15

EVALUATION_SEED = 2026
PDE_EVALUATION_COUNT = 2000
INITIAL_EVALUATION_COUNT = 2000
BOUNDARY_POINTS_PER_FACE = 333
PDE_EVALUATION_CHUNK_SIZE = 256

EXPERIMENTS = [
    {"name": "A", "pde": 0.01, "initial": 0.01, "boundary": 0.01},
    {"name": "B", "pde": 0.03, "initial": 0.03, "boundary": 0.03},
    {"name": "C", "pde": 0.05, "initial": 0.05, "boundary": 0.05},
]

APP_DIR = Path(__file__).resolve().parents[1]
BACKEND_DIR = APP_DIR.parent
DATA_DIR = APP_DIR / "data"
COLLOCATION_DIR = DATA_DIR / "collocation_samples"
OUTPUT_DIR = BACKEND_DIR / "artifacts" / "day13_experiments"


def set_deterministic_seed(seed: int) -> None:
    """Reset random number generators before each independent experiment."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_supervised_split(path: Path) -> tuple[torch.Tensor, torch.Tensor]:
    """Load and validate an x, y, z, t, T dataset CSV as CPU tensors."""
    values = pd.read_csv(path).to_numpy(dtype=np.float32)
    if values.ndim != 2 or values.shape[1] != 5:
        raise ValueError(f"Expected five columns (x, y, z, t, T) in {path}.")
    if not np.isfinite(values).all():
        raise ValueError(f"Non-finite training values found in {path}.")

    return torch.from_numpy(values[:, :4]), torch.from_numpy(values[:, 4:5])


def load_collocation_points(path: Path) -> torch.Tensor:
    """Load and validate an x, y, z, t collocation CSV as CPU tensors."""
    values = pd.read_csv(path).to_numpy(dtype=np.float32)
    if values.ndim != 2 or values.shape[1] != 4:
        raise ValueError(f"Expected four coordinate columns in {path}.")
    if not np.isfinite(values).all():
        raise ValueError(f"Non-finite collocation values found in {path}.")

    return torch.from_numpy(values)


def sample_rows(points: torch.Tensor, count: int) -> torch.Tensor:
    """Draw collocation rows with replacement, matching the PINN trainer."""
    if len(points) == 0:
        raise ValueError("Cannot sample from an empty collocation dataset.")
    indices = torch.randint(0, len(points), (count,))
    return points[indices]


def initial_temperature(inputs: torch.Tensor) -> torch.Tensor:
    """Return the analytical temperature at t=0."""
    x = inputs[:, 0:1]
    y = inputs[:, 1:2]
    z = inputs[:, 2:3]
    return (
        torch.sin(torch.pi * x)
        * torch.sin(torch.pi * y)
        * torch.sin(torch.pi * z)
    )


def evaluate_supervised(
    model: TemperatureMLP,
    features: torch.Tensor,
    targets: torch.Tensor,
) -> dict[str, float]:
    """Calculate validation MSE, MAE, and RMSE without parameter gradients."""
    model.eval()
    with torch.no_grad():
        errors = model(features) - targets
        mse = torch.mean(errors.square()).item()
        mae = torch.mean(errors.abs()).item()

    return {"mse": mse, "mae": mae, "rmse": mse**0.5}


def make_fixed_evaluation_points() -> tuple[dict[str, torch.Tensor], dict]:
    """Generate one fixed CPU point set shared by every experiment."""
    generator = torch.Generator(device="cpu").manual_seed(EVALUATION_SEED)
    epsilon = 1e-6

    pde_points = torch.rand(
        PDE_EVALUATION_COUNT,
        4,
        generator=generator,
        dtype=torch.float32,
    )
    pde_points = epsilon + (1.0 - 2.0 * epsilon) * pde_points

    xyz = torch.rand(
        INITIAL_EVALUATION_COUNT,
        3,
        generator=generator,
        dtype=torch.float32,
    )
    initial_points = torch.cat(
        [xyz, torch.zeros(INITIAL_EVALUATION_COUNT, 1)],
        dim=1,
    )

    boundary_faces = []
    for axis in range(3):
        for face_value in (0.0, 1.0):
            face_points = torch.rand(
                BOUNDARY_POINTS_PER_FACE,
                4,
                generator=generator,
                dtype=torch.float32,
            )
            face_points[:, axis] = face_value
            face_points[0, 3] = 0.0
            face_points[1, 3] = 1.0
            boundary_faces.append(face_points)
    boundary_points = torch.cat(boundary_faces, dim=0)

    points = {
        "pde": pde_points,
        "initial": initial_points,
        "boundary": boundary_points,
    }
    point_info = {
        "generation_seed": EVALUATION_SEED,
        "counts": {
            "pde_residual": len(pde_points),
            "initial_condition": len(initial_points),
            "boundary_condition": len(boundary_points),
            "boundary_per_face": BOUNDARY_POINTS_PER_FACE,
        },
        "pde_sampling": "uniform CPU points scaled strictly inside (0, 1)",
        "initial_sampling": "uniform x, y, z with t fixed to 0",
        "boundary_sampling": (
            "uniform samples on all six faces, including t=0 and t=1"
        ),
    }
    return points, point_info


def evaluate_physics(
    model: TemperatureMLP,
    points: dict[str, torch.Tensor],
) -> dict[str, float]:
    """Measure physics metrics on fixed evaluation points."""
    model.eval()
    residual_square_sum = 0.0
    pde_points = points["pde"]

    # The shared residual loss is evaluated in chunks to limit CPU memory.
    for start in range(0, len(pde_points), PDE_EVALUATION_CHUNK_SIZE):
        batch = pde_points[start : start + PDE_EVALUATION_CHUNK_SIZE]
        batch_mse = heat_equation_physics_loss(model, batch, alpha=ALPHA)
        residual_square_sum += batch_mse.item() * len(batch)
    pde_mse = residual_square_sum / len(pde_points)

    with torch.no_grad():
        initial_predictions = model(points["initial"])
        initial_targets = initial_temperature(points["initial"])
        initial_mse = torch.mean(
            (initial_predictions - initial_targets).square()
        ).item()

        boundary_predictions = model(points["boundary"])
        boundary_mse = torch.mean(boundary_predictions.square()).item()

    return {
        "pde_residual_mse": pde_mse,
        "initial_condition_mse": initial_mse,
        "boundary_condition_mse": boundary_mse,
    }


def save_new_checkpoint(path: Path, checkpoint: dict) -> None:
    """Save a checkpoint only if its destination does not already exist."""
    with path.open("xb") as file:
        torch.save(checkpoint, file)


def run_experiment(
    experiment: dict,
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    validation_x: torch.Tensor,
    validation_y: torch.Tensor,
    interior: torch.Tensor,
    initial: torch.Tensor,
    boundary: torch.Tensor,
    fixed_evaluation_points: dict[str, torch.Tensor],
    evaluation_point_info: dict,
) -> dict:
    """Train one independent configuration and save its best validation run."""
    set_deterministic_seed(SEED)
    model = TemperatureMLP().cpu()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    mse_loss = nn.MSELoss()

    loss_weights = {
        "data": 1.0,
        "pde": experiment["pde"],
        "initial": experiment["initial"],
        "boundary": experiment["boundary"],
    }
    run_dir = OUTPUT_DIR / f"experiment_{experiment['name']}"
    run_dir.mkdir()

    best_validation_mse = float("inf")
    best_validation_metrics = None
    best_component_losses = None
    best_state_dict = None
    best_epoch = 0
    epochs_without_improvement = 0
    history = []

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        permutation = torch.randperm(len(train_x))
        totals = {"data": 0.0, "pde": 0.0, "initial": 0.0, "boundary": 0.0, "total": 0.0}
        batches = 0

        for start in range(0, len(train_x), BATCH_SIZE):
            indices = permutation[start : start + BATCH_SIZE]
            data_x = train_x[indices]
            data_y = train_y[indices]
            interior_batch = sample_rows(interior, COLLOCATION_BATCH_SIZE)
            initial_batch = sample_rows(initial, COLLOCATION_BATCH_SIZE)
            boundary_batch = sample_rows(boundary, COLLOCATION_BATCH_SIZE)

            optimizer.zero_grad()

            data_loss = mse_loss(model(data_x), data_y)
            pde_loss = heat_equation_physics_loss(
                model,
                interior_batch,
                alpha=ALPHA,
            )
            initial_loss = mse_loss(
                model(initial_batch),
                initial_temperature(initial_batch),
            )
            boundary_predictions = model(boundary_batch)
            boundary_loss = mse_loss(
                boundary_predictions,
                torch.zeros_like(boundary_predictions),
            )
            total_loss = (
                loss_weights["data"] * data_loss
                + loss_weights["pde"] * pde_loss
                + loss_weights["initial"] * initial_loss
                + loss_weights["boundary"] * boundary_loss
            )

            total_loss.backward()
            optimizer.step()

            totals["data"] += data_loss.item()
            totals["pde"] += pde_loss.item()
            totals["initial"] += initial_loss.item()
            totals["boundary"] += boundary_loss.item()
            totals["total"] += total_loss.item()
            batches += 1

        epoch_losses = {name: value / batches for name, value in totals.items()}
        validation_metrics = evaluate_supervised(
            model,
            validation_x,
            validation_y,
        )
        history_row = {
            "epoch": epoch,
            **{f"{name}_loss": value for name, value in epoch_losses.items()},
            "validation_mse": validation_metrics["mse"],
            "validation_mae": validation_metrics["mae"],
            "validation_rmse": validation_metrics["rmse"],
        }
        history.append(history_row)

        if validation_metrics["mse"] < best_validation_mse:
            best_validation_mse = validation_metrics["mse"]
            best_validation_metrics = validation_metrics
            best_component_losses = dict(epoch_losses)
            best_epoch = epoch
            best_state_dict = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        print(
            f"Experiment {experiment['name']} | "
            f"epoch {epoch:03d}/{MAX_EPOCHS} | "
            f"validation MSE {validation_metrics['mse']:.8f} | "
            f"wait {epochs_without_improvement}/{PATIENCE}"
        )

        if epochs_without_improvement >= PATIENCE:
            print(f"Experiment {experiment['name']} early-stopped at epoch {epoch}.")
            break

    if best_state_dict is None or best_validation_metrics is None:
        raise RuntimeError(f"Experiment {experiment['name']} did not produce a best model.")

    model.load_state_dict(best_state_dict)
    model.eval()
    physics_metrics = evaluate_physics(model, fixed_evaluation_points)
    training_config = {
        "seed": SEED,
        "device": "CPU",
        "learning_rate": LEARNING_RATE,
        "batch_size": BATCH_SIZE,
        "collocation_batch_size": COLLOCATION_BATCH_SIZE,
        "maximum_epochs": MAX_EPOCHS,
        "early_stopping_patience": PATIENCE,
        "alpha": ALPHA,
    }

    checkpoint_path = run_dir / "best_model.pt"
    save_new_checkpoint(
        checkpoint_path,
        {
            "model_state_dict": best_state_dict,
            "experiment": experiment["name"],
            "epoch": best_epoch,
            "validation_metrics": best_validation_metrics,
            "component_losses_at_best_epoch": best_component_losses,
            "loss_weights": loss_weights,
            "training_config": training_config,
        },
    )

    history_path = run_dir / "training_history.csv"
    with history_path.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)

    result = {
        "experiment": experiment["name"],
        "checkpoint_path": checkpoint_path.relative_to(BACKEND_DIR).as_posix(),
        "best_epoch": best_epoch,
        "validation_metrics": best_validation_metrics,
        "component_losses_at_best_epoch": best_component_losses,
        "loss_weights": loss_weights,
        "training_configuration": training_config,
        "physics_metrics": physics_metrics,
        "physics_evaluation": evaluation_point_info,
        "training_history_path": history_path.relative_to(BACKEND_DIR).as_posix(),
    }
    metrics_path = run_dir / "metrics.json"
    with metrics_path.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2)
        file.write("\n")

    return result


def main() -> None:
    """Run all three controlled experiments and compare validation results."""
    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing experiment artifacts: {OUTPUT_DIR}"
        )

    source_paths = [
        DATA_DIR / "splits" / "train.csv",
        DATA_DIR / "splits" / "validation.csv",
        COLLOCATION_DIR / "interior.csv",
        COLLOCATION_DIR / "initial.csv",
        COLLOCATION_DIR / "boundary.csv",
    ]
    missing_paths = [path for path in source_paths if not path.is_file()]
    if missing_paths:
        missing = ", ".join(str(path) for path in missing_paths)
        raise FileNotFoundError(f"Required experiment input files are missing: {missing}")

    torch.set_num_threads(min(4, torch.get_num_threads()))
    train_x, train_y = load_supervised_split(source_paths[0])
    validation_x, validation_y = load_supervised_split(source_paths[1])
    interior = load_collocation_points(source_paths[2])
    initial = load_collocation_points(source_paths[3])
    boundary = load_collocation_points(source_paths[4])
    if min(len(train_x), len(validation_x), len(interior), len(initial), len(boundary)) == 0:
        raise ValueError("Training, validation, and collocation inputs must not be empty.")

    fixed_points, evaluation_point_info = make_fixed_evaluation_points()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)
    print("AeroTwin Day 13 controlled PINN loss-weight experiments")
    print("Device: CPU; test split is not loaded or evaluated.")

    results = []
    for experiment in EXPERIMENTS:
        results.append(
            run_experiment(
                experiment,
                train_x,
                train_y,
                validation_x,
                validation_y,
                interior,
                initial,
                boundary,
                fixed_points,
                evaluation_point_info,
            )
        )

    best_result = min(
        results,
        key=lambda result: result["validation_metrics"]["mse"],
    )
    comparison = {
        "selection_metric": "validation_metrics.mse",
        "best_validation_configuration": best_result["experiment"],
        "test_split_status": (
            "Not loaded or evaluated; reserved for separate final evaluation "
            "after configuration selection."
        ),
        "evaluation_point_generation_seed": EVALUATION_SEED,
        "experiments": results,
    }
    with (OUTPUT_DIR / "comparison.json").open("x", encoding="utf-8") as file:
        json.dump(comparison, file, indent=2)
        file.write("\n")

    comparison_csv_path = OUTPUT_DIR / "comparison.csv"
    columns = [
        "experiment",
        "best_epoch",
        "data_weight",
        "pde_weight",
        "initial_weight",
        "boundary_weight",
        "validation_mse",
        "validation_mae",
        "validation_rmse",
        "data_loss_at_best_epoch",
        "pde_loss_at_best_epoch",
        "initial_loss_at_best_epoch",
        "boundary_loss_at_best_epoch",
        "pde_residual_mse",
        "initial_condition_mse",
        "boundary_condition_mse",
        "pde_evaluation_count",
        "initial_evaluation_count",
        "boundary_evaluation_count",
        "evaluation_point_generation_seed",
    ]
    with comparison_csv_path.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for result in results:
            writer.writerow(
                {
                    "experiment": result["experiment"],
                    "best_epoch": result["best_epoch"],
                    "data_weight": result["loss_weights"]["data"],
                    "pde_weight": result["loss_weights"]["pde"],
                    "initial_weight": result["loss_weights"]["initial"],
                    "boundary_weight": result["loss_weights"]["boundary"],
                    "validation_mse": result["validation_metrics"]["mse"],
                    "validation_mae": result["validation_metrics"]["mae"],
                    "validation_rmse": result["validation_metrics"]["rmse"],
                    "data_loss_at_best_epoch": result[
                        "component_losses_at_best_epoch"
                    ]["data"],
                    "pde_loss_at_best_epoch": result[
                        "component_losses_at_best_epoch"
                    ]["pde"],
                    "initial_loss_at_best_epoch": result[
                        "component_losses_at_best_epoch"
                    ]["initial"],
                    "boundary_loss_at_best_epoch": result[
                        "component_losses_at_best_epoch"
                    ]["boundary"],
                    "pde_residual_mse": result["physics_metrics"][
                        "pde_residual_mse"
                    ],
                    "initial_condition_mse": result["physics_metrics"][
                        "initial_condition_mse"
                    ],
                    "boundary_condition_mse": result["physics_metrics"][
                        "boundary_condition_mse"
                    ],
                    "pde_evaluation_count": result["physics_evaluation"][
                        "counts"
                    ]["pde_residual"],
                    "initial_evaluation_count": result["physics_evaluation"][
                        "counts"
                    ]["initial_condition"],
                    "boundary_evaluation_count": result["physics_evaluation"][
                        "counts"
                    ]["boundary_condition"],
                    "evaluation_point_generation_seed": EVALUATION_SEED,
                }
            )

    print(f"Best validation configuration: {best_result['experiment']}")
    print(f"Comparison saved under: {OUTPUT_DIR}")
    print("The held-out test split remains untouched for final evaluation.")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, FileExistsError, ValueError, RuntimeError, OSError) as error:
        raise SystemExit(f"Day 13 experiments stopped: {error}") from error
