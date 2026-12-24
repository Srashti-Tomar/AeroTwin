"""Run a dense, deterministic physics audit of saved AeroTwin models."""

import csv
import json
import struct
import zlib
from pathlib import Path

import torch

from app.models import TemperatureMLP, heat_equation_residual


ALPHA = 0.1
GRID_RESOLUTION = (21, 21, 21, 11)
INITIAL_SPATIAL_RESOLUTION = 21
BOUNDARY_SPATIAL_RESOLUTION = 21
BOUNDARY_TIME_RESOLUTION = 11
PDE_CHUNK_SIZE = 512

APP_DIR = Path(__file__).resolve().parents[1]
BACKEND_DIR = APP_DIR.parent
BASELINE_CHECKPOINT_PATH = (
    BACKEND_DIR / "artifacts" / "baseline" / "best_model.pt"
)
PINN_CHECKPOINT_PATH = (
    BACKEND_DIR / "artifacts" / "pinn" / "best_pinn_model.pt"
)
OUTPUT_DIR = BACKEND_DIR / "artifacts" / "physics_audit"


def make_structured_grid(
    resolution: tuple[int, int, int, int] = GRID_RESOLUTION,
) -> torch.Tensor:
    """Build a CPU Cartesian product grid strictly inside x, y, z, and t."""
    if len(resolution) != 4 or any(count < 1 for count in resolution):
        raise ValueError("Grid resolution must contain four positive counts.")

    axes = [
        torch.linspace(0.0, 1.0, steps=count + 2, dtype=torch.float32)[1:-1]
        for count in resolution
    ]
    mesh = torch.meshgrid(*axes, indexing="ij")

    return torch.stack([coordinate.reshape(-1) for coordinate in mesh], dim=1)


def make_initial_points(
    spatial_resolution: int = INITIAL_SPATIAL_RESOLUTION,
) -> torch.Tensor:
    """Build a structured spatial grid with time fixed at the initial instant."""
    if spatial_resolution < 1:
        raise ValueError("Spatial resolution must be positive.")

    spatial_axis = torch.linspace(
        0.0,
        1.0,
        steps=spatial_resolution,
        dtype=torch.float32,
    )
    x, y, z = torch.meshgrid(
        spatial_axis,
        spatial_axis,
        spatial_axis,
        indexing="ij",
    )
    time = torch.zeros_like(x)

    return torch.stack(
        [x.reshape(-1), y.reshape(-1), z.reshape(-1), time.reshape(-1)],
        dim=1,
    )


def initial_condition_targets(points: torch.Tensor) -> torch.Tensor:
    """Return sin(pi*x) sin(pi*y) sin(pi*z) for coordinate rows."""
    if points.ndim != 2 or points.shape[1] != 4:
        raise ValueError("Expected a 2D tensor with columns x, y, z, t.")

    x, y, z = points[:, 0:1], points[:, 1:2], points[:, 2:3]
    return (
        torch.sin(torch.pi * x)
        * torch.sin(torch.pi * y)
        * torch.sin(torch.pi * z)
    )


def make_boundary_points(
    spatial_resolution: int = BOUNDARY_SPATIAL_RESOLUTION,
    time_resolution: int = BOUNDARY_TIME_RESOLUTION,
) -> torch.Tensor:
    """Build samples on all six faces, including the full time interval."""
    if spatial_resolution < 1 or time_resolution < 1:
        raise ValueError("Spatial and time resolutions must be positive.")

    spatial_axis = torch.linspace(
        0.0,
        1.0,
        steps=spatial_resolution,
        dtype=torch.float32,
    )
    time_axis = torch.linspace(
        0.0,
        1.0,
        steps=time_resolution,
        dtype=torch.float32,
    )
    first, second, time = torch.meshgrid(
        spatial_axis,
        spatial_axis,
        time_axis,
        indexing="ij",
    )
    fixed_zero = torch.zeros_like(first)
    fixed_one = torch.ones_like(first)

    faces = []
    for fixed in (fixed_zero, fixed_one):
        faces.append(torch.stack([fixed, first, second, time], dim=-1))
        faces.append(torch.stack([first, fixed, second, time], dim=-1))
        faces.append(torch.stack([first, second, fixed, time], dim=-1))

    all_face_points = torch.cat(
        [face.reshape(-1, 4) for face in faces],
        dim=0,
    )
    return torch.unique(all_face_points, dim=0)


def mean_squared_error(
    predictions: torch.Tensor,
    targets: torch.Tensor,
) -> float:
    """Calculate a validated scalar mean squared error."""
    if predictions.shape != targets.shape:
        raise ValueError("Predictions and targets must have the same shape.")
    if predictions.numel() == 0:
        raise ValueError("Predictions and targets must not be empty.")

    return torch.mean((predictions - targets).square()).item()


def chunked_pde_residual_mse(
    model: torch.nn.Module,
    points: torch.Tensor,
    chunk_size: int = PDE_CHUNK_SIZE,
    alpha: float = ALPHA,
) -> float:
    """Calculate residual MSE in chunks to bound CPU autograd memory use."""
    if points.ndim != 2 or points.shape[1] != 4:
        raise ValueError("Expected a 2D tensor with columns x, y, z, t.")
    if points.shape[0] == 0:
        raise ValueError("PDE evaluation points must not be empty.")
    if chunk_size < 1:
        raise ValueError("Chunk size must be positive.")

    squared_residual_sum = 0.0
    point_count = points.shape[0]

    for start in range(0, point_count, chunk_size):
        batch = points[start : start + chunk_size].to(
            device="cpu",
            dtype=torch.float32,
        )
        residual = heat_equation_residual(model, batch, alpha=alpha)
        squared_residual_sum += residual.square().sum().item()

    return squared_residual_sum / point_count


def load_model(checkpoint_path: Path) -> tuple[TemperatureMLP, dict]:
    """Load a saved TemperatureMLP checkpoint on CPU without changing it."""
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError(
            f"Checkpoint format is not the expected state-dict format: {checkpoint_path}"
        )

    model = TemperatureMLP().cpu()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


def evaluate_model(
    model: torch.nn.Module,
    grid_points: torch.Tensor,
    initial_points: torch.Tensor,
    boundary_points: torch.Tensor,
    chunk_size: int = PDE_CHUNK_SIZE,
) -> dict[str, float]:
    """Measure PDE, initial-condition, and boundary-condition MSE values."""
    pde_mse = chunked_pde_residual_mse(
        model,
        grid_points,
        chunk_size=chunk_size,
        alpha=ALPHA,
    )

    model.eval()
    with torch.no_grad():
        initial_predictions = model(initial_points)
        initial_targets = initial_condition_targets(initial_points)
        boundary_predictions = model(boundary_points)

    return {
        "pde_residual_mse": pde_mse,
        "initial_condition_mse": mean_squared_error(
            initial_predictions,
            initial_targets,
        ),
        "boundary_condition_mse": mean_squared_error(
            boundary_predictions,
            torch.zeros_like(boundary_predictions),
        ),
    }


def save_comparison_plot(
    baseline_metrics: dict[str, float],
    pinn_metrics: dict[str, float],
    output_path: Path,
) -> None:
    """Write a readable dependency-free PNG comparison chart."""
    metric_labels = [
        ("pde_residual_mse", "PDE"),
        ("initial_condition_mse", "INITIAL"),
        ("boundary_condition_mse", "BOUNDARY"),
    ]
    width, height = 1200, 520
    background = (255, 255, 255)
    pixels = bytearray(background * width * height)

    font = {
        "A": ("01110", "10001", "10001", "11111", "10001", "10001", "10001"),
        "B": ("11110", "10001", "10001", "11110", "10001", "10001", "11110"),
        "C": ("01111", "10000", "10000", "10000", "10000", "10000", "01111"),
        "D": ("11110", "10001", "10001", "10001", "10001", "10001", "11110"),
        "E": ("11111", "10000", "10000", "11110", "10000", "10000", "11111"),
        "H": ("10001", "10001", "10001", "11111", "10001", "10001", "10001"),
        "I": ("11111", "00100", "00100", "00100", "00100", "00100", "11111"),
        "L": ("10000", "10000", "10000", "10000", "10000", "10000", "11111"),
        "N": ("10001", "11001", "11001", "10101", "10011", "10011", "10001"),
        "O": ("01110", "10001", "10001", "10001", "10001", "10001", "01110"),
        "P": ("11110", "10001", "10001", "11110", "10000", "10000", "10000"),
        "R": ("11110", "10001", "10001", "11110", "10100", "10010", "10001"),
        "S": ("01111", "10000", "10000", "01110", "00001", "00001", "11110"),
        "T": ("11111", "00100", "00100", "00100", "00100", "00100", "00100"),
        "U": ("10001", "10001", "10001", "10001", "10001", "10001", "01110"),
        "Y": ("10001", "10001", "01010", "00100", "00100", "00100", "00100"),
        " ": ("00000", "00000", "00000", "00000", "00000", "00000", "00000"),
    }

    def paint_pixel(x: int, y: int, color: tuple[int, int, int]) -> None:
        if 0 <= x < width and 0 <= y < height:
            offset = (y * width + x) * 3
            pixels[offset : offset + 3] = bytes(color)

    def draw_rect(
        left: int,
        top: int,
        right: int,
        bottom: int,
        color: tuple[int, int, int],
    ) -> None:
        for y in range(max(0, top), min(height, bottom)):
            for x in range(max(0, left), min(width, right)):
                paint_pixel(x, y, color)

    def draw_text(
        text: str,
        left: int,
        top: int,
        color: tuple[int, int, int],
        scale: int = 3,
    ) -> None:
        cursor = left
        for character in text:
            pattern = font[character]
            for row, bits in enumerate(pattern):
                for column, bit in enumerate(bits):
                    if bit == "1":
                        draw_rect(
                            cursor + column * scale,
                            top + row * scale,
                            cursor + (column + 1) * scale,
                            top + (row + 1) * scale,
                            color,
                        )
            cursor += 6 * scale

    def png_chunk(chunk_type: bytes, data: bytes) -> bytes:
        content = chunk_type + data
        return (
            struct.pack(">I", len(data))
            + content
            + struct.pack(">I", zlib.crc32(content) & 0xFFFFFFFF)
        )

    dark = (37, 48, 64)
    grid = (224, 229, 235)
    baseline_color = (68, 114, 196)
    pinn_color = (237, 125, 49)
    draw_text("PHYSICS AUDIT", 480, 28, dark, scale=4)

    panel_width = 370
    for panel_index, (metric_key, label) in enumerate(metric_labels):
        panel_left = 30 + panel_index * 390
        draw_text(label, panel_left + 90, 90, dark, scale=3)

        baseline_value = max(0.0, baseline_metrics[metric_key])
        pinn_value = max(0.0, pinn_metrics[metric_key])
        maximum = max(baseline_value, pinn_value, 1e-12)
        chart_top, chart_bottom = 150, 410
        chart_height = chart_bottom - chart_top
        for tick in range(5):
            y = chart_bottom - (chart_height * tick // 4)
            draw_rect(panel_left + 25, y, panel_left + panel_width - 15, y + 2, grid)

        draw_rect(panel_left + 25, chart_top, panel_left + 27, chart_bottom, dark)
        draw_rect(panel_left + 25, chart_bottom, panel_left + panel_width - 15, chart_bottom + 2, dark)

        baseline_height = max(2, int(chart_height * baseline_value / maximum))
        pinn_height = max(2, int(chart_height * pinn_value / maximum))
        draw_rect(
            panel_left + 75,
            chart_bottom - baseline_height,
            panel_left + 155,
            chart_bottom,
            baseline_color,
        )
        draw_rect(
            panel_left + 205,
            chart_bottom - pinn_height,
            panel_left + 285,
            chart_bottom,
            pinn_color,
        )
        draw_text("BASE", panel_left + 82, 435, dark, scale=2)
        draw_text("PINN", panel_left + 213, 435, dark, scale=2)

    raw_rows = b"".join(
        b"\x00" + pixels[row * width * 3 : (row + 1) * width * 3]
        for row in range(height)
    )
    png_data = (
        b"\x89PNG\r\n\x1a\n"
        + png_chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + png_chunk(b"IDAT", zlib.compress(raw_rows, level=6))
        + png_chunk(b"IEND", b"")
    )
    output_path.write_bytes(png_data)


def main() -> None:
    """Evaluate both saved models on shared deterministic structured points."""
    torch.set_num_threads(min(4, torch.get_num_threads()))

    grid_points = make_structured_grid()
    initial_points = make_initial_points()
    boundary_points = make_boundary_points()

    baseline_model, baseline_checkpoint = load_model(
        BASELINE_CHECKPOINT_PATH
    )
    pinn_model, pinn_checkpoint = load_model(PINN_CHECKPOINT_PATH)

    baseline_metrics = evaluate_model(
        baseline_model,
        grid_points,
        initial_points,
        boundary_points,
    )
    pinn_metrics = evaluate_model(
        pinn_model,
        grid_points,
        initial_points,
        boundary_points,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    grid_descriptions = {
        "pde_residual_mse": "x".join(str(value) for value in GRID_RESOLUTION),
        "initial_condition_mse": (
            f"{INITIAL_SPATIAL_RESOLUTION}x{INITIAL_SPATIAL_RESOLUTION}x"
            f"{INITIAL_SPATIAL_RESOLUTION} at t=0"
        ),
        "boundary_condition_mse": (
            f"{BOUNDARY_SPATIAL_RESOLUTION}x{BOUNDARY_SPATIAL_RESOLUTION}x"
            f"{BOUNDARY_TIME_RESOLUTION} per face"
        ),
    }
    counts = {
        "pde_residual": len(grid_points),
        "initial_condition": len(initial_points),
        "boundary_condition": len(boundary_points),
    }

    csv_path = OUTPUT_DIR / "audit_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "metric",
                "baseline_mse",
                "pinn_mse",
                "sample_count",
                "grid_resolution",
            ],
        )
        writer.writeheader()
        for metric, sample_key in (
            ("pde_residual_mse", "pde_residual"),
            ("initial_condition_mse", "initial_condition"),
            ("boundary_condition_mse", "boundary_condition"),
        ):
            writer.writerow(
                {
                    "metric": metric,
                    "baseline_mse": baseline_metrics[metric],
                    "pinn_mse": pinn_metrics[metric],
                    "sample_count": counts[sample_key],
                    "grid_resolution": grid_descriptions[metric],
                }
            )

    metrics_report = {
        "dataset": "synthetic analytical heat-equation benchmark",
        "evaluation_method": {
            "description": (
                "Evaluation grids are independently generated deterministic "
                "Cartesian products, not sampled from training or held-out "
                "CSV rows. PDE residuals use the shared "
                "heat_equation_residual implementation in chunks."
            ),
            "grid_source": (
                "Independently generated; no training or held-out CSV rows "
                "are read or sampled."
            ),
            "device": "CPU",
            "alpha": ALPHA,
            "pde_grid_sampling": (
                "For each axis, use linspace(0, 1, resolution + 2)[1:-1] "
                "to exclude both endpoints."
            ),
            "grid_resolution": {
                "x": GRID_RESOLUTION[0],
                "y": GRID_RESOLUTION[1],
                "z": GRID_RESOLUTION[2],
                "t": GRID_RESOLUTION[3],
            },
            "initial_condition_grid_resolution": {
                "x": INITIAL_SPATIAL_RESOLUTION,
                "y": INITIAL_SPATIAL_RESOLUTION,
                "z": INITIAL_SPATIAL_RESOLUTION,
                "t": 1,
            },
            "boundary_condition_grid_resolution_per_face": {
                "spatial_axis_1": BOUNDARY_SPATIAL_RESOLUTION,
                "spatial_axis_2": BOUNDARY_SPATIAL_RESOLUTION,
                "t": BOUNDARY_TIME_RESOLUTION,
            },
            "pde_chunk_size": PDE_CHUNK_SIZE,
            "sample_counts": counts,
            "boundary_points_deduplicated": True,
            "boundary_faces": ["x=0", "x=1", "y=0", "y=1", "z=0", "z=1"],
        },
        "models": {
            "baseline": {
                "checkpoint_path": BASELINE_CHECKPOINT_PATH.relative_to(BACKEND_DIR).as_posix(),
                "checkpoint_epoch": baseline_checkpoint.get("epoch"),
                **baseline_metrics,
            },
            "pinn": {
                "checkpoint_path": PINN_CHECKPOINT_PATH.relative_to(BACKEND_DIR).as_posix(),
                "checkpoint_epoch": pinn_checkpoint.get("epoch"),
                **pinn_metrics,
            },
        },
    }
    metrics_path = OUTPUT_DIR / "metrics.json"
    metrics_path.write_text(
        json.dumps(metrics_report, indent=2),
        encoding="utf-8",
    )

    plot_path = OUTPUT_DIR / "physics_audit.png"
    save_comparison_plot(baseline_metrics, pinn_metrics, plot_path)

    print("AeroTwin dense physics audit complete.")
    print(f"Baseline metrics: {baseline_metrics}")
    print(f"PINN metrics: {pinn_metrics}")
    print(f"Artifacts saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
