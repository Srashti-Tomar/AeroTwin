# AeroTwin – Physics-Informed Thermal Digital Twin

AeroTwin is a prototype for predicting and visualizing temperature distributions using neural networks and the governing laws of heat transfer.

The project explores Physics-Informed Neural Networks (PINNs) for a simplified three-dimensional thermal diffusion problem and visualizes temperature predictions on a programmatically generated turbine-blade-like geometry.

> **Current scope:** This implementation uses a synthetic analytical heat-equation benchmark. It does not use real turbine sensor measurements or represent a validated industrial turbine simulation.

## 1. Project Objectives

- Predict temperature from spatial coordinates and time.
- Compare a data-only neural network baseline with a physics-informed neural network.
- Incorporate the governing heat equation into model training.
- Evaluate prediction errors and physics residuals.
- Visualize temperature distributions on a simplified 3D blade geometry.
- Investigate the effect of different physics-loss weights.

## 2. Mathematical Problem Definition

The project uses the three-dimensional transient heat equation:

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

Where:

- \(T\): Temperature
- \(t\): Normalized time
- \(x,y,z\): Normalized spatial coordinates
- \(\alpha\): Thermal diffusivity parameter

### Benchmark assumptions

- Normalized spatial domain: \(x,y,z\in[0,1]\)
- Normalized time: \(t\in[0,1]\)
- Thermal diffusivity: \(\alpha=0.1\)
- Homogeneous and isotropic material
- Constant thermal properties
- Conduction only
- No internal heat generation (\(Q=0\))
- Zero-temperature boundary conditions on all six faces

### Analytical reference solution

\[
T(x,y,z,t)=
e^{-3\alpha\pi^2t}
\sin(\pi x)\sin(\pi y)\sin(\pi z)
\]

Initial condition:

\[
T(x,y,z,0)=
\sin(\pi x)\sin(\pi y)\sin(\pi z)
\]

Boundary condition:

\[
T=0
\]

on all six faces of the normalized cube.

These assumptions define a mathematical benchmark, not measured turbine operating conditions.

## 3. Synthetic Dataset

The dataset is generated programmatically using Python and NumPy from the analytical reference solution.

| Property | Value |
|---|---|
| Total samples | 20,000 |
| Training samples | 14,000 |
| Validation samples | 3,000 |
| Testing samples | 3,000 |
| Random seed | 42 |
| Input features | x, y, z, t |
| Target | T |

All coordinates and temperature values are dimensionless.

The dataset is synthetic and must not be interpreted as real turbine sensor data.

Physics collocation points are generated separately for evaluating the PDE, initial condition, and boundary condition.

## 4. Neural Network Architecture

The project uses a fully connected TemperatureMLP.

- Input layer: 4 features (x, y, z, t)
- Hidden layers: 64, 64, 64 neurons
- Activation: Tanh
- Output layer: 1 temperature value

### Data-only baseline

The baseline is trained using supervised mean squared error:

\[
L_{\text{data}}=MSE(T_{\text{pred}},T_{\text{reference}})
\]

### Physics-Informed Neural Network

The PINN combines supervised data loss with physical constraints:

\[
L =
L_{\text{data}}
+\lambda_f L_{\text{PDE}}
+\lambda_i L_{\text{initial}}
+\lambda_b L_{\text{boundary}}
\]

The PDE residual is:

\[
f =
T_t-\alpha(T_{xx}+T_{yy}+T_{zz})
\]

The physics residual is calculated using PyTorch automatic differentiation.

The initial-condition loss enforces the analytical initial temperature field, while the boundary loss enforces zero temperature on all six faces.

## 5. Training and Experiments

Training is performed on CPU using PyTorch and Adam optimization.

The project includes:

- Data-only baseline training.
- Original PINN training.
- Physics residual evaluation.
- Dense physics audit.
- Baseline-versus-PINN comparison.
- Controlled PINN loss-weight experiments.

### Controlled experiments

Three experiments were conducted with a fixed data-loss weight of 1.0.

| Experiment | PDE weight | Initial weight | Boundary weight |
|---|---:|---:|---:|
| A | 0.01 | 0.01 | 0.01 |
| B | 0.03 | 0.03 | 0.03 |
| C | 0.05 | 0.05 | 0.05 |

The experiments use the same dataset, seed, CPU configuration, training settings, and fixed physics evaluation points.

The selected experiment is chosen using validation MSE. The held-out test split is evaluated separately after selection.

## 6. Model Evaluation Results

The following results were obtained from the synthetic benchmark.

| Model | Test MSE | Test MAE | Test RMSE |
|---|---:|---:|---:|
| Data-only baseline | 0.00024993 | 0.0108322 | 0.0158092 |
| Original PINN | 0.00109526 | 0.0202458 | 0.0330947 |
| Selected experiment A | 0.00027054 | 0.0104165 | 0.0164482 |

### Interpretation

- The data-only baseline achieved the lowest test MSE and RMSE.
- The selected experiment A improved predictive performance compared with the original PINN.
- Experiment A achieved a slightly lower test MAE than the baseline, but its MSE and RMSE remained higher.
- The controlled experiments demonstrate that physics-loss weights affect the balance between predictive accuracy and physical consistency.

The results do not establish that the PINN outperforms the data-only baseline on every metric.

## 7. Physics Audit

The project includes a dense physics audit to evaluate model behavior beyond the original randomly generated supervised dataset.

The audit evaluates:

- Interior PDE residuals.
- Initial-condition error.
- Boundary-condition error.

The dense PDE audit uses a Cartesian evaluation grid rather than relying only on the training samples.

The project also saves comparison metrics, prediction data, and audit visualizations.

These evaluations measure consistency with the selected mathematical benchmark, not real-world turbine accuracy.

## 8. Frontend Visualization

The frontend is built using React, Vite, Three.js, React Three Fiber, and Drei.

### 3D blade visualization

- Programmatically generated simplified blade-like geometry.
- Temperature values mapped onto mesh vertices.
- Trilinear interpolation of the saved 3D temperature volume.
- Temperature-based vertex coloring.
- Interactive camera controls.

### 2D temperature field

The `TemperatureFieldPanel` component displays a two-dimensional temperature heatmap using a fixed spatial slice and normalized time.

The frontend uses generated JSON temperature-field data and a saved model temperature-volume file.

**Important:** The current visualization consumes saved prediction/reference data. It is not yet connected to a live neural-network inference endpoint.

## 9. Technology Stack

### Machine Learning and Scientific Computing
- Python 3.12
- PyTorch
- DeepXDE
- NumPy
- SciPy
- Pandas
- Matplotlib

### Backend
- FastAPI
- Uvicorn
- Pydantic

### Frontend
- React
- Vite
- Three.js
- React Three Fiber
- Drei
- Plotly.js

### Testing
- Pytest
- ESLint
- Vite production build

The main PINN implementation uses PyTorch autograd. DeepXDE is also included and verified through a separate PDE smoke test.

## 10. Project Structure

```text
AeroTwin/
│
├── backend/
│   ├── app/
│   │   ├── data/
│   │   │   ├── generate_dataset.py
│   │   │   ├── validate_dataset.py
│   │   │   ├── sample_collocation_points.py
│   │   │   └── splits/
│   │   │
│   │   ├── models/
│   │   │   ├── temperature_mlp.py
│   │   │   └── physics.py
│   │   │
│   │   ├── training/
│   │   │   ├── train_baseline.py
│   │   │   ├── train_pinn.py
│   │   │   ├── run_pinn_experiments.py
│   │   │   ├── evaluate_day13_selected.py
│   │   │   ├── compare_models.py
│   │   │   └── dense_physics_audit.py
│   │   │
│   │   └── main.py
│   │
│   ├── artifacts/
│   │   ├── baseline/
│   │   ├── pinn/
│   │   ├── comparison/
│   │   ├── physics_audit/
│   │   └── day13_experiments/
│   │
│   └── requirements.txt
│
├── frontend/
│   ├── public/
│   │   └── data/
│   │
│   ├── src/
│   │   ├── components/
│   │   ├── utils/
│   │   ├── App.jsx
│   │   └── main.jsx
│   │
│   └── package.json
│
├── docs/
│   ├── PROBLEM_DEFINITION.md
│   ├── DATASET_SCHEMA.md
│   └── DAY8_SETUP_AND_DATA_CONTRACT.md
│
└── README.md
```

## 11. Installation and Execution

### Prerequisites

- Python 3.12
- Node.js and npm
- Git

### Backend setup

From the project root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
```

Set the DeepXDE backend:

```powershell
$env:DDE_BACKEND = "pytorch"
```

Start the FastAPI backend:




```powershell
Push-Location backend
..\.venv\Scripts\python.exe -m uvicorn app.main:app --reload
```

The backend currently exposes:

- `GET /` – Basic project status.
- `GET /health` – Health check.

API documentation is available at:

`http://127.0.0.1:8000/docs`

### Frontend setup

Open another PowerShell terminal:

```powershell
cd frontend
npm install
npm run dev
```

Open the local Vite URL printed in the terminal.

### Backend tests

From the project root:

```powershell
Push-Location backend
..\.venv\Scripts\python.exe -m pytest tests -q
Pop-Location
```

### Frontend checks

From the project root:

```powershell
cd frontend
npm run lint
npm run build
```

## 12. Current Development Status

### Implemented

- [x] Mathematical problem definition.
- [x] Analytical 3D heat-equation benchmark.
- [x] Synthetic dataset generation and validation.
- [x] Train, validation, and test splits.
- [x] TemperatureMLP baseline.
- [x] PyTorch PINN implementation.
- [x] Automatic differentiation-based physics loss.
- [x] Initial and boundary condition losses.
- [x] Collocation point generation.
- [x] Controlled PINN loss-weight experiments.
- [x] Held-out test evaluation.
- [x] Dense physics audit.
- [x] Baseline and PINN comparison.
- [x] 3D temperature visualization.
- [x] 2D temperature field visualization.
- [x] Backend and frontend test/build checks.

### Future development

- [ ] Live frontend-to-backend model inference.
- [ ] Real or validated turbine thermal data integration.
- [ ] Mock sensor integration.
- [ ] Inverse thermal parameter estimation.
- [ ] Time-dependent interactive visualization.
- [ ] GPU-based training.
- [ ] CFD benchmark comparison.
- [ ] Physically calibrated turbine geometry and material properties.

## 13. Limitations

The current prototype is a simplified mathematical demonstration.

It does not yet include:

- Real turbine sensor observations.
- Actual turbine material properties.
- Realistic airflow or aerodynamic pressure.
- Complex fluid-solid heat transfer.
- Validated industrial CFD results.
- A physically calibrated turbine geometry.

The normalized cube is the mathematical domain, while the blade-like mesh is a separate visualization geometry. Mapping the temperature volume onto that mesh is illustrative and should not be interpreted as a validated solution of heat transfer inside an actual turbine blade.

## 14. Project Status

AeroTwin has progressed from mathematical problem definition and synthetic dataset generation to baseline training, PINN training, controlled experiments, physics evaluation, and temperature visualization.

The current milestone establishes a reproducible CPU-based thermal prediction prototype and provides a foundation for future sensor integration, inverse estimation, and more realistic thermal modeling.
