# AeroTwin – Problem Definition

## 1. Project Overview

AeroTwin is a Physics-Informed Neural Network (PINN)-based thermal Digital Twin project.

The project aims to predict and visualize temperature distribution over a simplified 3D turbine blade using deep learning and the mathematical laws of heat transfer.

## 2. Problem Statement

Turbine blades operate under high-temperature conditions. Understanding how temperature changes across different positions and over time is important for studying their thermal behaviour.

AeroTwin aims to develop a neural network that predicts temperature at a given spatial position and time while following the governing heat equation.

## 3. Model Input and Output

The model will receive four inputs:

- x: Normalized spatial coordinate along the X-axis (dimensionless).
- y: Normalized spatial coordinate along the Y-axis (dimensionless).
- z: Normalized spatial coordinate along the Z-axis (dimensionless).
- t: Normalized time (dimensionless).

The model will predict:

- T: Normalized temperature (dimensionless).

The first experiment uses normalized coordinates and temperature.
These values do not represent metres, seconds or degrees Celsius.

In simple terms:

(x, y, z, t) → Neural Network → T

## 4. Governing Physics Equation

We use the transient three-dimensional heat equation:

ρcp (∂T/∂t) = k∇²T + Q

For constant material properties and no internal heat generation:

∂T/∂t = α(∂²T/∂x² + ∂²T/∂y² + ∂²T/∂z²)

Where:

- T = Temperature
- t = Time
- k = Thermal conductivity
- ρ = Material density
- cp = Specific heat capacity
- α = Thermal diffusivity
- Q = Internal heat generation
- ∇²T = Laplacian of temperature

Thermal diffusivity is defined as:

α = k / (ρcp)

## 5. Initial Mathematical Setup

For the first experiment, we use a normalized 3D domain:

- 0 ≤ x ≤ 1
- 0 ≤ y ≤ 1
- 0 ≤ z ≤ 1
- 0 ≤ t ≤ 1
- α = 0.1

These are simplified benchmark values, not measured turbine operating conditions.

## 6. Assumptions of the Mathematical Model

The initial benchmark uses the following assumptions:

1. The material is homogeneous and isotropic.
2. Thermal properties remain constant throughout the domain.
3. Heat transfer occurs through conduction only.
4. There is no internal heat generation (Q = 0).
5. The domain is a normalized cube rather than an actual turbine blade.
6. The initial and boundary conditions are mathematically prescribed.
7. The model represents a simplified heat-diffusion benchmark, not real turbine operating conditions.

## 7. First Verified Experiment: 3D

We will use the normalized 3D heat equation for our first verified mathematical experiment.

The reason is that the project ultimately aims to predict temperature using three spatial coordinates (x, y, z) and time (t).

A 2D experiment will not be developed as a separate initial model.

We will begin with a small and computationally manageable 3D dataset and increase complexity gradually.

## 8. Synthetic Dataset Strategy

Since a ready-made turbine thermal dataset has not been provided, we will generate our own synthetic temperature dataset using a known analytical solution of the heat equation.

The dataset will be generated programmatically using Python and NumPy.

The dataset will contain:

- x: X-coordinate
- y: Y-coordinate
- z: Z-coordinate
- t: Time
- temperature: Corresponding temperature value

The dataset will be divided into training, validation and testing sets.

All generated data will be clearly identified as synthetic benchmark data, not real turbine sensor measurements.

## 9. Analytical Reference Solution

We use the following analytical solution:

T(x,y,z,t) = exp(-3απ²t) sin(πx) sin(πy) sin(πz)

This solution satisfies the three-dimensional heat equation for the selected constant thermal diffusivity and zero internal heat generation.

It will provide reference temperature values for training and evaluating the neural network.

## 10. Initial and Boundary Conditions

Initial condition:

T(x,y,z,0) = sin(πx) sin(πy) sin(πz)

Boundary condition:

T = 0 on all six boundaries of the normalized cube:

- x = 0 and x = 1
- y = 0 and y = 1
- z = 0 and z = 1

These conditions define the simplified mathematical benchmark.

## 11. Geometry Approach

The initial mathematical benchmark will use a normalized cube to verify the heat equation independently of the turbine geometry.

For visualization, we will develop a simplified parametric turbine-blade-like mesh using Three.js.

The first geometry will be created programmatically rather than depending on an unverified external 3D asset.

The predicted temperature field will later be mapped onto the 3D mesh for visualization.

The normalized cube benchmark and the turbine-blade visualization geometry are separate representations in the initial implementation. The cube solution will not be presented as a validated thermal simulation of the actual blade geometry.

## 12. Technology Stack

### Scientific Machine Learning

- Python
- PyTorch
- DeepXDE
- NumPy
- Matplotlib

### Backend

- FastAPI

### Frontend and Visualization

- React.js
- Three.js
- React Three Fiber
- Drei
- Plotly.js

## 13. Expected Outcome

The expected outcome is a working PINN-based thermal prediction prototype that:

1. Predicts temperature from spatial coordinates and time.
2. Learns from synthetic reference temperature data.
3. Uses physics-based loss to enforce the heat equation.
4. Evaluates predictions in regions without observed training data.
5. Measures prediction errors and physics residuals.
6. Visualizes predicted temperature distribution using a heatmap on a simplified 3D turbine-blade mesh.

## 14. Scope and Limitations

The initial implementation uses a simplified normalized heat-diffusion problem.

It does not initially represent:

- Real turbine operating conditions.
- Airflow or aerodynamic pressure.
- Complex fluid-solid heat transfer.
- Actual turbine material properties.
- A validated industrial CFD simulation.

The initial model is a mathematical benchmark, not a complete industrial turbine simulation.

More advanced features, including inverse thermal parameter estimation, mock sensor data integration and time-dependent visualization, will be developed in later project weeks.