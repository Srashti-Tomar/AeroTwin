
import os

# Select the backend before importing DeepXDE.
os.environ.setdefault("DDE_BACKEND", "pytorch")

import deepxde as dde
import numpy as np


def pde(x, y):
    """One-dimensional Laplace equation: d²u/dx² = 0."""
    return dde.grad.hessian(y, x)


def left_boundary(x, on_boundary):
    return on_boundary and np.isclose(x[0], 0.0)


def right_boundary(x, on_boundary):
    return on_boundary and np.isclose(x[0], 1.0)


def main():
    print("DeepXDE version:", dde.__version__)
    print("Selected backend:", dde.backend.backend_name)

    if dde.backend.backend_name != "pytorch":
        raise RuntimeError("DeepXDE is not using the PyTorch backend.")

    geometry = dde.geometry.Interval(0, 1)

    boundary_conditions = [
        dde.icbc.DirichletBC(geometry, lambda x: 0.0, left_boundary),
        dde.icbc.DirichletBC(geometry, lambda x: 1.0, right_boundary),
    ]

    data = dde.data.PDE(
        geometry,
        pde,
        boundary_conditions,
        num_domain=32,
        num_boundary=2,
        num_test=50,
    )

    network = dde.nn.FNN([1, 20, 20, 1], "tanh", "Glorot normal")
    model = dde.Model(data, network)

    model.compile("adam", lr=0.001)
    loss_history, train_state = model.train(
        iterations=500,
        display_every=250,
    )

    losses = np.asarray(loss_history.loss_train, dtype=float)

    if not np.isfinite(losses).all():
        raise RuntimeError("Training produced non-finite loss values.")

    prediction = model.predict(np.array([[0.0], [0.5], [1.0]]))

    print("\nSmoke test passed!")
    print("Final training losses:", losses[-1])
    print("Predictions at x = 0, 0.5, 1:")
    print(prediction.reshape(-1))


if __name__ == "__main__":
    main()
