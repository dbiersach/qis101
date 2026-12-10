#!/usr/bin/env -S uv run
"""newton_raphson.py"""

import timeit
from collections.abc import Callable

import numpy as np

type Function = Callable[[float], float]

iterations = 30


def bisection(x: float) -> float:
    """Approximate a nonnegative square root using a fixed number of bisections."""
    if not np.isfinite(x) or x < 0:
        raise ValueError("Expected a finite nonnegative number")
    if x == 0:
        return 0.0
    low, high = 0.0, max(1.0, x)
    est = (low + high) / 2
    for _ in range(iterations):
        if est < x / est:
            low = est
        else:
            high = est
        est = (low + high) / 2
    return est


def newton_raphson(f: Function, df: Function, x0: float) -> float:
    """Take a fixed number of Newton steps with a nonzero derivative at each step."""
    est = x0
    for _ in range(iterations):
        est = est - f(est) / df(est)
    return est


def main():
    x = 1234567890123456.5

    r0 = np.sqrt(x)
    r1 = bisection(x)
    r2 = newton_raphson(lambda v: v**2 - x, lambda v: 2 * v, x / 2)

    print(f"            Iterations = {iterations}")
    print(f"                     x = {x:.1f}")
    print(f"       NumPy reference = {r0:.12f}")
    print(f"     Bisection sqrt(x) = {r1:.12f}")
    print(f"Newton-Raphson sqrt(x) = {r2:.12f}")

    # Time each method
    trials = 100
    t_bisection = timeit.timeit(lambda: bisection(x), number=trials)
    t_newton = timeit.timeit(
        lambda: newton_raphson(lambda v: v**2 - x, lambda v: 2 * v, x / 2),
        number=trials,
    )
    print(f"     Bisection ({trials} calls): {t_bisection:.4f} seconds")
    print(f"Newton-Raphson ({trials} calls): {t_newton:.4f} seconds")


if __name__ == "__main__":
    main()
