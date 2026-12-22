#!/usr/bin/env -S uv run
"""torch_oscillator.py — Train a PyKAN oscillator with PyTorch autograd."""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import torch
from kan import KAN
from scipy.integrate import solve_ivp


def displacement(
    model: KAN, time: torch.Tensor, end_time: float, initial_x: float
) -> torch.Tensor:
    """Impose the initial displacement and zero initial slope on every trial."""
    scaled_time = 2 * time / end_time - 1
    envelope = 1 - torch.exp(-(time**2))
    return initial_x + envelope * model(scaled_time)


def derivative(value: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
    """Differentiate each independent prediction with respect to its own time."""
    return torch.autograd.grad(value.sum(), time, create_graph=True)[0]


def residual(
    model: KAN, time: torch.Tensor, mu: float, end_time: float, initial_x: float
) -> torch.Tensor:
    """Evaluate the equation of motion using two automatic derivatives."""
    x = displacement(model, time, end_time, initial_x)
    velocity = derivative(x, time)
    acceleration = derivative(velocity, time)
    return acceleration - mu * (1 - x**2) * velocity + x


def train(mu: float, end_time: float, initial_x: float) -> KAN:
    """Fit cubic spline edges using time samples and the differential equation."""
    model = KAN(width=[1, 8, 1], grid=12, k=3, seed=42, auto_save=False)
    model.speed()
    time_grid = torch.linspace(0, end_time, 129).reshape(-1, 1)
    adam = torch.optim.Adam(model.parameters(), lr=0.008)

    # Learn the motion near its initial state before extending the time window
    for fraction in (0.25, 0.5, 0.75, 1.0):
        time = (fraction * time_grid).requires_grad_()
        for _ in range(200):
            adam.zero_grad()
            time.grad = None
            loss = residual(model, time, mu, end_time, initial_x).square().mean()
            loss.backward()
            adam.step()
        print(
            f"Adam through t = {fraction * end_time:.2f}, residual MSE = {loss.item():.4e}"
        )

    time = time_grid.requires_grad_()
    optimizer = torch.optim.LBFGS(
        model.parameters(), max_iter=250, line_search_fn="strong_wolfe"
    )

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        time.grad = None
        loss = residual(model, time, mu, end_time, initial_x).square().mean()
        loss.backward()
        return loss

    optimizer.step(closure)
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--harmonic", action="store_true", help="train with μ = 0")
    args = parser.parse_args()

    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    if args.harmonic:
        mu, end_time, initial_x = 0.0, 2 * np.pi, 1.0
    else:
        mu, end_time, initial_x = 1.0, 7.0, 2.0
    model = train(mu, end_time, initial_x)

    time = torch.linspace(0, end_time, 1001).reshape(-1, 1).requires_grad_()
    x = displacement(model, time, end_time, initial_x)
    velocity = derivative(x, time)
    t = time.detach().numpy().ravel()
    position = x.detach().numpy().ravel()
    speed = velocity.detach().numpy().ravel()
    if args.harmonic:
        reference_x, reference_v = np.cos(t), -np.sin(t)
        reference_name = "Exact harmonic solution"
    else:

        def motion(t: float, state: np.ndarray) -> tuple[float, float]:
            x, v = state
            return v, mu * (1 - x**2) * v - x

        solution = solve_ivp(
            motion, (0, end_time), (initial_x, 0.0), t_eval=t, rtol=1e-10, atol=1e-12
        )
        if not solution.success:
            raise RuntimeError(solution.message)
        reference_x, reference_v = solution.y
        reference_name = "RK45 reference"

    midpoints = (torch.arange(128) + 0.5) * end_time / 128
    check_time = midpoints.reshape(-1, 1).requires_grad_()
    check = residual(model, check_time, mu, end_time, initial_x)
    error = position - reference_x
    print(f"Initial position and velocity: {position[0]:.6f}, {speed[0]:.6f}")
    print(f"Midpoint residual RMS: {check.square().mean().sqrt().item():.4e}")
    print(f"Displacement RMSE: {np.sqrt(np.mean(error**2)):.4e}")
    print(f"Maximum displacement error: {np.max(np.abs(error)):.4e}")

    fig, (history, phase) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    fig.suptitle(f"Physics-informed PyKAN oscillator (μ = {mu:g})")
    history.plot(t, reference_x, label=reference_name)
    history.plot(t, position, "--", label="PyKAN")
    history.set(xlabel="Time", ylabel="Displacement")
    phase.plot(reference_x, reference_v, label=reference_name)
    phase.plot(position, speed, "--", label="PyKAN")
    phase.set(xlabel="Displacement", ylabel="Velocity")
    history.legend()
    phase.legend()
    plt.show()


if __name__ == "__main__":
    main()
