"""Validate the synthetic analytical dataset and write a readable report."""

import csv
import sys
from collections import Counter
from pathlib import Path

import numpy as np


EXPECTED_ROWS = 20_000
RANDOM_SEED = 42
ALPHA = 0.1
COLUMNS = ("x", "y", "z", "t", "T")
SPLIT_COUNTS = {"train.csv": 14_000, "validation.csv": 3_000, "test.csv": 3_000}

DATA_DIRECTORY = Path(__file__).resolve().parent
DATASET_PATH = DATA_DIRECTORY / "dataset.csv"
SPLITS_DIRECTORY = DATA_DIRECTORY / "splits"
REPORT_PATH = DATA_DIRECTORY / "validation_report.txt"


def read_csv(path: Path) -> tuple[list[str], list[list[str]]]:
    """Read a CSV file while preserving its raw cell values for comparisons."""
    with path.open("r", newline="", encoding="utf-8") as csv_file:
        reader = csv.reader(csv_file)
        headers = next(reader, [])
        return headers, list(reader)


def parse_rows(rows: list[list[str]]) -> tuple[np.ndarray, list[str]]:
    """Convert CSV values to numbers and retain clear parse-error details."""
    parsed: list[list[float]] = []
    errors: list[str] = []
    for row_number, row in enumerate(rows, start=2):
        if len(row) != len(COLUMNS):
            errors.append(f"row {row_number} has {len(row)} fields, expected 5")
            continue
        try:
            parsed.append([float(value) for value in row])
        except ValueError as error:
            errors.append(f"row {row_number} contains a non-numeric value ({error})")
    return np.asarray(parsed, dtype=float).reshape((-1, len(COLUMNS))), errors


def main() -> int:
    checks: list[tuple[str, bool, str]] = []
    dataset_values = np.empty((0, len(COLUMNS)), dtype=float)
    dataset_rows: list[list[str]] = []
    split_count_checks: list[str] = []
    equation_check_added = False

    try:
        headers, dataset_rows = read_csv(DATASET_PATH)
        checks.append(("Expected column names and order", headers == list(COLUMNS), f"Found {headers}"))
        dataset_values, parse_errors = parse_rows(dataset_rows)
        checks.append(("All dataset rows contain five numeric values", not parse_errors, "; ".join(parse_errors[:5]) or "All rows parsed"))
        checks.append(("Exactly 20,000 data rows", len(dataset_rows) == EXPECTED_ROWS, f"Found {len(dataset_rows)} rows"))

        missing_count = sum(value == "" for row in dataset_rows for value in row)
        checks.append(("No missing values", missing_count == 0, f"Found {missing_count} empty cells"))

        parsed_tuples = [tuple(row) for row in dataset_values.tolist()]
        duplicate_count = len(parsed_tuples) - len(set(parsed_tuples))
        checks.append(("No duplicate dataset rows", duplicate_count == 0, f"Found {duplicate_count} duplicate rows"))

        finite = bool(np.isfinite(dataset_values).all()) if dataset_values.size else False
        checks.append(("All dataset values are finite", finite, "All parsed values are finite" if finite else "One or more values are non-finite or there are no parsed values"))

        coordinates_valid = bool(np.isfinite(dataset_values[:, :4]).all() and ((dataset_values[:, :4] >= 0.0) & (dataset_values[:, :4] <= 1.0)).all()) if dataset_values.size else False
        checks.append(("x, y, z, and t are within [0, 1]", coordinates_valid, "All coordinates and times are in range" if coordinates_valid else "A coordinate/time is non-finite or outside [0, 1]"))

        temperatures = dataset_values[:, 4] if dataset_values.size else np.asarray([])
        temperature_valid = bool(np.isfinite(temperatures).all() and ((temperatures >= 0.0) & (temperatures <= 1.0)).all()) if temperatures.size else False
        checks.append(("Temperature is finite and within [0, 1]", temperature_valid, "All temperatures are in range" if temperature_valid else "A temperature is non-finite or outside [0, 1]"))

        # Recompute the analytical reference independently for every numeric row.
        finite_rows = np.isfinite(dataset_values).all(axis=1)
        mismatch_count = len(parse_errors) + int(np.count_nonzero(~finite_rows))
        if finite_rows.any():
            finite_values = dataset_values[finite_rows]
            x, y, z, time = finite_values[:, 0], finite_values[:, 1], finite_values[:, 2], finite_values[:, 3]
            expected_temperature = (
                np.exp(-3.0 * ALPHA * np.pi**2 * time)
                * np.sin(np.pi * x)
                * np.sin(np.pi * y)
                * np.sin(np.pi * z)
            )
            matches_equation = np.isclose(
                finite_values[:, 4], expected_temperature, rtol=1e-9, atol=1e-12
            )
            mismatch_count += int(np.count_nonzero(~matches_equation))
        equation_valid = mismatch_count == 0 and len(dataset_values) == EXPECTED_ROWS
        equation_detail = f"{mismatch_count} mismatched rows using rtol=1e-9 and atol=1e-12"
        if len(dataset_values) != EXPECTED_ROWS:
            equation_detail += f"; equation verified for {len(dataset_values)} numeric rows, expected {EXPECTED_ROWS}"
        checks.append(("Temperature matches analytical heat equation", equation_valid, equation_detail))
        equation_check_added = True

        split_rows_by_file: dict[str, list[list[str]]] = {}
        split_values_by_file: dict[str, np.ndarray] = {}
        split_file_checks: list[str] = []
        split_parse_errors: list[str] = []
        for filename, expected_count in SPLIT_COUNTS.items():
            split_path = SPLITS_DIRECTORY / filename
            if not split_path.is_file():
                split_file_checks.append(f"{filename} is missing")
                split_count_checks.append(f"{filename}: missing (expected {expected_count})")
                checks.extend(
                    [
                        (f"{filename}: expected columns and order", False, "File is missing"),
                        (f"{filename}: all values numeric and finite", False, "File is missing"),
                        (f"{filename}: x, y, z, and t are within [0, 1]", False, "File is missing"),
                        (f"{filename}: temperature is within [0, 1]", False, "File is missing"),
                    ]
                )
                continue
            try:
                split_headers, split_rows = read_csv(split_path)
            except (OSError, csv.Error, UnicodeDecodeError, StopIteration) as error:
                detail = f"Unable to read file: {error}"
                split_file_checks.append(f"{filename}: {detail}")
                split_count_checks.append(f"{filename}: unreadable (expected {expected_count})")
                checks.extend(
                    [
                        (f"{filename}: expected columns and order", False, detail),
                        (f"{filename}: all values numeric and finite", False, detail),
                        (f"{filename}: x, y, z, and t are within [0, 1]", False, detail),
                        (f"{filename}: temperature is within [0, 1]", False, detail),
                    ]
                )
                continue
            split_rows_by_file[filename] = split_rows
            values, errors = parse_rows(split_rows)
            split_values_by_file[filename] = values
            schema_valid = split_headers == list(COLUMNS)
            checks.append(
                (
                    f"{filename}: expected columns and order",
                    schema_valid,
                    f"Found {split_headers}" if not schema_valid else "Expected columns are present in order",
                )
            )
            if not schema_valid:
                split_file_checks.append(f"{filename} has columns {split_headers}, expected {list(COLUMNS)}")
            if errors:
                split_parse_errors.extend(f"{filename}: {error}" for error in errors[:3])

            values_finite = bool(values.size and np.isfinite(values).all())
            values_numeric_and_finite = not errors and values.shape[0] == len(split_rows) and values_finite
            numeric_detail_parts = []
            if errors:
                numeric_detail_parts.extend(errors[:3])
            if values.size and not values_finite:
                numeric_detail_parts.append("one or more values are non-finite")
            if not split_rows:
                numeric_detail_parts.append("file contains no data rows")
            checks.append(
                (
                    f"{filename}: all values numeric and finite",
                    values_numeric_and_finite,
                    "; ".join(numeric_detail_parts) or "All values are numeric and finite",
                )
            )

            coordinates_in_range = (
                not errors
                and values.size > 0
                and np.isfinite(values[:, :4]).all()
                and ((values[:, :4] >= 0.0) & (values[:, :4] <= 1.0)).all()
            )
            checks.append(
                (
                    f"{filename}: x, y, z, and t are within [0, 1]",
                    bool(coordinates_in_range),
                    "All coordinates and times are in range" if coordinates_in_range else "A coordinate/time is missing, non-numeric, non-finite, or outside [0, 1]",
                )
            )

            split_temperatures = values[:, 4] if values.size else np.asarray([])
            temperatures_in_range = (
                not errors
                and bool(split_temperatures.size)
                and np.isfinite(split_temperatures).all()
                and ((split_temperatures >= 0.0) & (split_temperatures <= 1.0)).all()
            )
            checks.append(
                (
                    f"{filename}: temperature is within [0, 1]",
                    bool(temperatures_in_range),
                    "All temperatures are finite and in range" if temperatures_in_range else "A temperature is missing, non-numeric, non-finite, or outside [0, 1]",
                )
            )
            split_count_checks.append(f"{filename}: {len(split_rows)} (expected {expected_count})")

        split_files_valid = not split_file_checks and not split_parse_errors and len(split_rows_by_file) == len(SPLIT_COUNTS)
        checks.append(("Split files exist and preserve the five-column schema", split_files_valid, "; ".join(split_file_checks + split_parse_errors) or "All three split files exist and use the expected schema"))

        counts_valid = all(len(split_rows_by_file.get(name, [])) == expected for name, expected in SPLIT_COUNTS.items())
        split_total = sum(len(rows) for rows in split_rows_by_file.values())
        checks.append(("Split row counts are 14,000 / 3,000 / 3,000", counts_valid, "; ".join(split_count_checks)))
        checks.append(("Split counts add to 20,000", split_total == EXPECTED_ROWS, f"Combined split count is {split_total}"))

        split_sets = {name: set(map(tuple, values.tolist())) for name, values in split_values_by_file.items()}
        overlaps: list[str] = []
        split_names = list(SPLIT_COUNTS)
        for index, first_name in enumerate(split_names):
            for second_name in split_names[index + 1 :]:
                overlap = split_sets.get(first_name, set()) & split_sets.get(second_name, set())
                if overlap:
                    overlaps.append(f"{first_name} and {second_name}: {len(overlap)} shared rows")
        checks.append(("Splits contain no overlapping samples", not overlaps and len(split_sets) == 3, "; ".join(overlaps) or "No sample appears in more than one split"))

        main_counter = Counter(map(tuple, dataset_values.tolist()))
        combined_counter: Counter[tuple[float, ...]] = Counter()
        for values in split_values_by_file.values():
            combined_counter.update(map(tuple, values.tolist()))
        partition_valid = combined_counter == main_counter and sum(combined_counter.values()) == EXPECTED_ROWS
        checks.append(("Splits partition the dataset without omissions or additions", partition_valid, "Combined split samples exactly match the source dataset" if partition_valid else "Split samples differ from the source dataset"))

    except (OSError, csv.Error, UnicodeDecodeError, StopIteration) as error:
        checks.append(("Dataset and splits are readable", False, str(error)))
        if not equation_check_added:
            checks.append(("Temperature matches analytical heat equation", False, f"Unable to verify equation: {error}"))

    passed = all(ok for _, ok, _ in checks)
    report_lines = [
        "AeroTwin Synthetic Analytical Heat-Equation Dataset Validation",
        "Dataset name: AeroTwin normalized 3D transient heat-equation benchmark",
        "Dataset source: Self-generated synthetic analytical data; not real turbine sensor measurements.",
        f"Number of samples: {len(dataset_rows)}",
        f"Random seed: {RANDOM_SEED} (generation and split)",
        f"Analytical equation: T(x,y,z,t) = exp(-3 alpha pi^2 t) sin(pi x) sin(pi y) sin(pi z)",
        f"Alpha: {ALPHA}",
        "Units/normalization: x, y, z, t, and T are dimensionless; x,y,z,t in [0,1].",
        "Benchmark: normalized mathematical cube, not turbine-blade geometry; homogeneous/isotropic material, constant diffusivity, no internal heat generation, zero Dirichlet boundaries.",
        "",
        "Validation checks:",
    ]
    report_lines.extend(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}" for name, ok, detail in checks)
    report_lines.extend(["", "Split counts:"])
    report_lines.extend(f"- {detail}" for detail in split_count_checks or ["Split count details unavailable"])
    report_lines.append(f"Overall status: {'PASS' if passed else 'FAIL'}")
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(REPORT_PATH.read_text(encoding="utf-8"))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
