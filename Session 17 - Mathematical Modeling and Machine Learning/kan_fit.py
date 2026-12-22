#!/usr/bin/env -S uv run
"""kan_fit.py — Learn a sphere field or a two-input function using PyKAN."""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import torch
from kan import KAN, create_dataset


def sphere(points: torch.Tensor) -> torch.Tensor:
    """Return signed field labels throughout the cube around the unit sphere."""
    return points.square().sum(dim=1, keepdim=True) - 1


def composed_function(points: torch.Tensor) -> torch.Tensor:
    """Compose two inner edges (sine and square) with an exponential outer edge."""
    x, y = points[:, [0]], points[:, [1]]
    return torch.exp(torch.sin(torch.pi * x) + y.square())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--composition", action="store_true", help="fit exp(sin(πx)+y²)"
    )
    parser.add_argument(
        "--symbolic", action="store_true", help="fit candidate formulas"
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)

    if args.composition:
        target, size, limit, seed = composed_function, 2, 1.0, 3
    else:
        target, size, limit, seed = sphere, 3, 1.5, 42
    data = create_dataset(
        target,
        n_var=size,
        ranges=[-limit, limit],
        train_num=2000,
        test_num=1000,
        seed=42,
    )
    model = KAN(width=[size, 1, 1], grid=5, k=3, seed=seed, auto_save=False)
    model.fit(data, opt="LBFGS", steps=100, update_grid=True, log=25)

    # The unseen points test the full field, including values away from zero
    with torch.no_grad():
        prediction = model(data["test_input"])
        error = prediction - data["test_label"]
        print(f"Held-out field RMSE: {error.square().mean().sqrt().item():.4e}")
        print(f"Maximum field error: {error.abs().max().item():.4e}")

    fig, (values, section) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    actual = data["test_label"].numpy().ravel()
    values.scatter(actual, prediction.numpy().ravel(), s=6, alpha=0.45)
    values.plot([actual.min(), actual.max()], [actual.min(), actual.max()], "k--")
    values.set(
        xlabel="Target value", ylabel="PyKAN prediction", title="Held-out samples"
    )

    axis = torch.linspace(-limit, limit, 121)
    x, y = torch.meshgrid(axis, axis, indexing="xy")
    if args.composition:
        inputs = torch.stack([x.ravel(), y.ravel()], dim=1)
    else:
        inputs = torch.stack([x.ravel(), y.ravel(), torch.zeros(x.numel())], dim=1)
    with torch.no_grad():
        field = model(inputs).reshape(x.shape).numpy()
    if args.composition:
        heatmap = section.contourf(x.numpy(), y.numpy(), field, levels=20)
        fig.colorbar(heatmap, ax=section, label="Predicted value")
        section.set_title("Learned two-input function")
    else:
        section.contour(x.numpy(), y.numpy(), field, levels=[0], colors="tab:blue")
        angle = np.linspace(0, 2 * np.pi, 361)
        section.plot(np.cos(angle), np.sin(angle), "k--", label="Exact unit circle")
        section.plot([], [], color="tab:blue", label="Learned zero contour")
        section.legend()
        section.set_title("Equatorial slice (z = 0)")
    section.set(xlabel="x", ylabel="y", aspect="equal")

    if args.symbolic:
        # Use training activations to propose a formula, then test it on unseen points
        with torch.no_grad():
            model(data["train_input"][:200])
            model.auto_symbolic(lib=["x", "x^2", "sin", "exp"], weight_simple=0.1)
            result = model.symbolic_formula(var=["x", "y", "z"][:size])
            # PyKAN returns None when an activation has no symbolic form
            if result is None:
                raise RuntimeError("PyKAN could not build a symbolic formula")
            formulas, _ = result
            print("Candidate symbolic expression (rounded):", formulas[0].evalf(4))
            symbolic_error = model(data["test_input"]) - data["test_label"]
            print(
                f"Symbolic field RMSE: {symbolic_error.square().mean().sqrt().item():.4e}"
            )
    plt.show()


if __name__ == "__main__":
    main()
