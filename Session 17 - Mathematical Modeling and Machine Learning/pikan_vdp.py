#!/usr/bin/env -S uv run
"""pikan_vdp.py

Learn a van der Pol trajectory from its equation of motion. Two trainable
univariate edges in series form a [1, 1, 1] physics-informed KAN (PIKAN).
The inner edge changes the time scale. The outer edge is a cubic B-spline.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import BSpline
from scipy.optimize import least_squares

MU = 1.0
END_TIME = 7.0
INITIAL_POSITION = 2.0
DEGREE = 3
INTERVALS = 40


def trajectory(
    parameters: np.ndarray, time: np.ndarray, knots: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate displacement, velocity and acceleration through both edges."""
    # Edge 1 maps the time interval onto [0, 1]. Its slope stays positive
    s = time / END_TIME
    a = parameters[0]
    u = s + a * s * (1 - s)
    du_dt = (1 + a * (1 - 2 * s)) / END_TIME
    d2u_dt2 = -2 * a / END_TIME**2

    # Edge 2 starts at x(0) with zero slope when its first two controls agree
    controls = np.r_[INITIAL_POSITION, INITIAL_POSITION, parameters[1:]]
    spline = BSpline(knots, controls, DEGREE, extrapolate=False)
    position = spline(u)
    slope = spline(u, nu=1)
    velocity = slope * du_dt
    acceleration = spline(u, nu=2) * du_dt**2 + slope * d2u_dt2
    return position, velocity, acceleration


def residual(parameters: np.ndarray, time: np.ndarray, knots: np.ndarray) -> np.ndarray:
    """Return the imbalance in the van der Pol equation at each sampled time."""
    x, velocity, acceleration = trajectory(parameters, time, knots)
    return acceleration - MU * (1 - x**2) * velocity + x


def train() -> tuple[np.ndarray, np.ndarray]:
    """Fit both edges using collocation times and the equation of motion."""
    breaks = np.linspace(0, 1, INTERVALS + 1)
    # Four copies of each endpoint clamp the cubic spline
    knots = np.r_[np.zeros(DEGREE), breaks, np.ones(DEGREE)]
    count = len(knots) - DEGREE - 1
    times = np.linspace(0, END_TIME, 4 * INTERVALS + 1)

    # Start from an oscillatory guess suggested by the undamped equation
    guess_times = np.linspace(0, END_TIME, count)
    guess = np.r_[0.0, INITIAL_POSITION * np.cos(guess_times[2:])]
    lower = np.full_like(guess, -np.inf)
    upper = np.full_like(guess, np.inf)
    lower[0], upper[0] = -0.75, 0.75

    fit = least_squares(residual, guess, args=(times, knots), bounds=(lower, upper))
    if not fit.success:
        raise RuntimeError(f"PIKAN training failed: {fit.message}")

    initial_rms = np.sqrt(np.mean(residual(guess, times, knots) ** 2))
    final_rms = np.sqrt(np.mean(fit.fun**2))
    print(f"Collocation times: {len(times)}, trainable parameters: {len(guess)}")
    print(f"Training residual RMS: {initial_rms:.4e} -> {final_rms:.4e}")
    print(f"Learned inner-edge parameter a: {fit.x[0]:.5f}")
    return fit.x, knots


def equations_of_motion(time: float, state: np.ndarray) -> tuple[float, float]:
    """Return the two first-order derivatives for the independent RK45 solution."""
    x, velocity = state
    return velocity, MU * (1 - x**2) * velocity - x


def main() -> None:
    parameters, knots = train()
    # Midpoints between training times test the residual away from the fit points
    step = END_TIME / (4 * INTERVALS)
    midpoints = (np.arange(4 * INTERVALS) + 0.5) * step
    check = residual(parameters, midpoints, knots)
    print(f"Midpoint residual RMS: {np.sqrt(np.mean(check**2)):.4e}")

    time = np.linspace(0, END_TIME, 1001)
    x, velocity, _ = trajectory(parameters, time, knots)
    reference = solve_ivp(
        equations_of_motion,
        (0, END_TIME),
        (INITIAL_POSITION, 0.0),
        t_eval=time,
        method="RK45",
        rtol=1e-10,
        atol=1e-12,
    )
    if not reference.success:
        raise RuntimeError(reference.message)
    x_ref, velocity_ref = reference.y
    error = x - x_ref
    print(f"PIKAN initial position: {x[0]:.6f}, velocity: {velocity[0]:.6f}")
    print(f"Displacement RMSE: {np.sqrt(np.mean(error**2)):.4e}")
    print(f"Maximum displacement error: {np.max(np.abs(error)):.4e}")

    fig, (ax, phase) = plt.subplots(
        1, 2, num=Path(__file__).name, figsize=(10, 4), layout="constrained"
    )
    fig.suptitle(f"Van der Pol oscillator (μ = {MU:g})")
    ax.plot(time, x_ref, label="RK45 reference")
    ax.plot(time, x, "--", label="PIKAN")
    ax.set(xlabel="Time", ylabel="Displacement", title="Displacement over time")
    ax.legend()
    phase.plot(x_ref, velocity_ref, label="RK45 reference")
    phase.plot(x, velocity, "--", label="PIKAN")
    phase.plot(x[0], velocity[0], "ko", label="Initial state")
    phase.set(xlabel="Displacement", ylabel="Velocity", title="Phase portrait")
    phase.legend()
    plt.show()


if __name__ == "__main__":
    main()
