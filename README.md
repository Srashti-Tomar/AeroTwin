# AeroTwin – Physics-Informed Neural Networks

AeroTwin is an AI-powered thermal digital twin project that explores Physics-Informed Neural Networks (PINNs) for predicting temperature distribution in turbine blade geometries.

## Project Objective

Develop a physics-informed machine learning system that combines available sensor observations with governing heat-transfer equations to predict temperature distributions, including regions where sensor measurements are unavailable.

## Core Features

- Physics-Informed Neural Network (PINN) for thermal prediction.
- Heat equation-based physics loss.
- Sensor data integration and preprocessing.
- Temperature distribution visualization.
- 3D turbine blade visualization.
- Inverse estimation of thermal conductivity.
- Interactive simulation dashboard.
- Backend APIs for model predictions.

## Technology Stack

### Machine Learning and Backend
- Python
- PyTorch
- NumPy
- SciPy
- Pandas
- FastAPI

### Frontend and Visualization
- React
- Vite
- Three.js
- React Three Fiber
- Plotly

## Project Structure

- backend/ – Python backend and PINN implementation.
- frontend/ – React dashboard.
- data/ – Dataset storage.
- geometry/ – Turbine geometry assets.
- documentation/ – Project documentation.
- experiments/ – Model experiments.
- tests/ – Automated tests.

## Current Development Status

- [x] Python environment setup.
- [x] PyTorch installation.
- [x] React and Vite setup.
- [x] 3D visualization dependencies installed.
- [x] Plotting dependencies installed.
- [x] Git repository initialized.
- [ ] Backend API development.
- [ ] PINN implementation.
- [ ] Thermal simulation.
- [ ] 3D temperature visualization.
- [ ] Inverse parameter estimation.

## Getting Started

### Backend

Activate the Python virtual environment and install the backend dependencies from requirements.txt.

### Frontend

Navigate to the frontend directory and run:

npm install
npm run dev

## Project Status

Currently under active development.
