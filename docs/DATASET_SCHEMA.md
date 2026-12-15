# AeroTwin – Analytical Reference Solution and Dataset Schema

## 1. Purpose

This document defines the analytical reference solution and synthetic dataset structure for the initial 3D thermal benchmark of AeroTwin.

The dataset will be generated using a known mathematical solution of the three-dimensional heat equation.

All generated values will be labelled as synthetic benchmark data, not real turbine sensor measurements.

## 2. Governing Equation

We use the three-dimensional transient heat equation:

\[
\frac{\partial T}{\partial t}
=
\alpha\left(
\frac{\partial^2 T}{\partial x^2}
+
\frac{\partial^2 T}{\partial y^2}
+
\frac{\partial^2 T}{\partial z^2}
\right)
\]

Assumptions:
- Homogeneous and isotropic material.
- Constant thermal diffusivity.
- Conduction only.
- No internal heat generation.
- Zero temperature on all six boundaries.

## 3. Normalized Domain

| Variable | Range | Unit |
|---|---|---|
| x | 0 to 1 | Dimensionless |
| y | 0 to 1 | Dimensionless |
| z | 0 to 1 | Dimensionless |
| t | 0 to 1 | Dimensionless |
| T | Calculated value | Dimensionless |

Thermal diffusivity parameter:

\[
\alpha=0.1
\]

This is a dimensionless benchmark parameter for our normalized mathematical problem, not a measured material property.

## 4. Analytical Reference Solution

The analytical temperature solution is:

\[
T(x,y,z,t)=
e^{-3\alpha\pi^2t}
\sin(\pi x)\sin(\pi y)\sin(\pi z)
\]

Using the selected value of alpha:

\[
\boxed{
T(x,y,z,t)=
e^{-0.3\pi^2t}
\sin(\pi x)\sin(\pi y)\sin(\pi z)
}
\]

This formula calculates the reference temperature at any valid coordinate and normalized time.

## 5. Initial and Boundary Conditions

Initial condition:

\[
T(x,y,z,0)=
\sin(\pi x)\sin(\pi y)\sin(\pi z)
\]

Boundary conditions:

\[
T=0
\]

On all six faces:

- x = 0 and x = 1
- y = 0 and y = 1
- z = 0 and z = 1

## 6. Synthetic Dataset Schema

The dataset will contain five columns:

| Column | Description | Unit |
|---|---|---|
| x | X spatial coordinate | Dimensionless |
| y | Y spatial coordinate | Dimensionless |
| z | Z spatial coordinate | Dimensionless |
| t | Normalized time | Dimensionless |
| T | Reference temperature | Dimensionless |

Example CSV structure:

```csv
x,y,z,t,T
0.25,0.30,0.40,0.00,<calculated_value>
```

The actual temperature values will be calculated programmatically using Python and NumPy.

## 7. Data Source and Generation Method

Data source: Self-generated synthetic data.

Generation method:
1. Generate spatial coordinates x, y and z within [0, 1].
2. Generate normalized time values within [0, 1].
3. Evaluate the analytical reference solution.
4. Store the coordinates, time and corresponding temperature in CSV format.

The generation script and dataset will be created on Day 4.

No real turbine sensor data is assumed or claimed.

## 8. Dataset Separation Plan

The initial dataset will use the following split:

| Dataset | Percentage | Purpose |
|---|---:|---|
| Training | 70% | Train the neural network |
| Validation | 15% | Monitor performance during training |
| Testing | 15% | Evaluate performance on unseen samples |

A fixed random seed of 42 will be used to make the split reproducible.

The testing data will remain separate from model training and validation.

## 9. Important Distinction

The labelled synthetic dataset contains coordinate, time and reference temperature values.

PINN collocation points will be generated separately later. These points will be used to evaluate the governing heat equation and will not require labelled temperature observations.

## 10. Scope and Limitations

- The dataset represents a simplified normalized heat-diffusion problem.
- Temperature values are dimensionless.
- The dataset is synthetic, not real turbine sensor data.
- The normalized cube is a mathematical benchmark, not the actual turbine-blade geometry.
- The reference solution is used for baseline training and evaluation.