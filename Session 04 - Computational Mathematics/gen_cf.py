#!/usr/bin/env -S uv run
"""Compare three polynomial generalized continued fractions for pi."""

from pathlib import Path

import matplotlib.pyplot as plt
from flint import arb, ctx, fmpq
from matplotlib.ticker import MaxNLocator
from rich import box
from rich.console import Console
from rich.table import Table

DECIMAL_DIGITS = 80
TARGET_ERROR = "1e-18"
COMPARISON_DEPTH = 24
MAX_ITERATIONS = 1_000_000
type Coefficients = tuple[int | fmpq, int, int, int, int, int, int]

# Each line of a rich Box is a template for one horizontal rule of the
# table. Its four characters are the left edge, the fill repeated across
# each column, the crossing at each column divider, and the right edge.
# This box draws a heavy rule under the header and a thin rule between
# rows, with no outer border and no vertical lines
HEAVY_HEAD_THIN_ROWS = box.Box(
    "    \n"  # top edge
    "    \n"  # header row
    " ━━ \n"  # rule below the header
    "    \n"  # body row
    " ── \n"  # rule between body rows
    " ━━ \n"  # rule above the footer
    "    \n"  # footer row
    "    \n"  # bottom edge
)


def decode_cf(
    form: Coefficients,
    target_value: arb,
    target_error: str = TARGET_ERROR,
    depth: int | None = None,
    log_errors: list[float] | None = None,
) -> tuple[arb, int, arb]:
    """Return (h/k estimate, iteration count, absolute error).

    By default, stop at the first absolute error below target_error.
    An explicit depth selects that convergent for a fixed-depth comparison.
    Depth zero is the leading term a0.
    If supplied, log_errors collects log10 of each absolute error from depth 1.
    """
    last_depth = MAX_ITERATIONS if depth is None else depth
    if not 0 <= last_depth <= MAX_ITERATIONS:
        raise ValueError(f"Depth must be between 0 and {MAX_ITERATIONS:,}")

    a0, b0, A, B, C, D, E = form
    with ctx.workdps(max(DECIMAL_DIGITS, ctx.dps)):
        tolerance = arb(target_error)
        if not tolerance.is_finite() or not tolerance > 0:
            raise ValueError("Target error must be positive and finite")

        h_prev, h = arb(1), arb(fmpq(a0.numerator, a0.denominator))
        k_prev, k = arb(0), arb(1)
        numerator = b0

        for n in range(last_depth + 1):
            if n > 0:
                denominator = D * n + E
                h_prev, h = h, denominator * h + numerator * h_prev
                k_prev, k = k, denominator * k + numerator * k_prev
                numerator = (A * n + B) * n + C

            # A zero denominator can be followed by a finite convergent
            if not k.is_zero():
                estimate = h / k
                error = abs(estimate - target_value)
                if log_errors is not None and n > 0:
                    if not error > 0:
                        raise ArithmeticError(
                            "More precision is needed to plot the error."
                        )
                    # A float cannot hold an error below about 1e-308, so take
                    # log10 while the error is still an arb, at 20 digits, and
                    # convert only the result to a float for the plot
                    with ctx.workdps(20):
                        log_errors.append(float(error.log_base(10)))
                if depth is None:
                    if error < tolerance:
                        return estimate, n, error
                    if not error >= tolerance:
                        raise ArithmeticError(
                            "Increase the precision of the target value and the calculation "
                            "to distinguish the error from the tolerance."
                        )
                elif n == depth or numerator == 0:
                    return estimate, n, error
            elif log_errors is not None:
                log_errors.append(float("nan"))

            if numerator == 0:
                break

    if depth is not None:
        raise ZeroDivisionError("The requested convergent has a zero denominator")
    raise ValueError(
        f"Absolute error did not fall below {target_error} within {MAX_ITERATIONS:,} iterations."
    )


def new_results_table(title: str) -> Table:
    """Return an empty table with one column for each reported quantity."""
    table = Table(
        title=title,
        box=HEAVY_HEAD_THIN_ROWS,
        show_lines=True,
        border_style="white",
        title_justify="left",
    )
    table.add_column("GCF")
    table.add_column("Depth", justify="right")
    table.add_column("Estimated pi")
    table.add_column("Absolute error", justify="right")
    return table


def add_result_row(
    table: Table, name: str, depth: int, estimate: arb, error: arb
) -> None:
    """Add one fraction's depth, estimate of pi, and absolute error to table."""
    table.add_row(
        name,
        f"{depth:,}",
        estimate.str(28, radius=False),
        error.str(10, radius=False),
    )


def main() -> None:
    examples: list[tuple[str, Coefficients]] = [
        ("Euler", (3, 1, 4, 4, 1, 0, 6)),
        ("Biersach", (2, 8, 4, 8, 0, 4, 2)),
        ("Integral-based", (fmpq(64, 21), 32, 1225, 9800, 0, 70, 245)),
    ]
    console = Console()
    with ctx.workdps(DECIMAL_DIGITS):
        console.print(f"Pi = {arb.pi().str(28, radius=False)}")
    console.print()

    # Pass 1: find how deep each fraction must go to fall below TARGET_ERROR
    with ctx.workdps(DECIMAL_DIGITS):
        pi = arb.pi()
        table = new_results_table(
            f"First depth with absolute error below {TARGET_ERROR}"
        )
        for name, form in examples:
            try:
                estimate, depth, error = decode_cf(form, pi, TARGET_ERROR)
            except (ValueError, ArithmeticError) as exc:
                table.add_row(name, "-", str(exc), "")
                continue
            add_result_row(table, name, depth, estimate, error)
        console.print(table)

    # Pass 2: stop every fraction at the same depth and record the error
    # after each step, so the plot compares them over identical depths
    plot_data: dict[str, list[float]] = {}
    # Deeper fractions have smaller errors, so use more digits than the depth
    # to keep the error from rounding to zero
    comparison_digits = max(DECIMAL_DIGITS, COMPARISON_DEPTH + 20)
    with ctx.workdps(comparison_digits):
        pi = arb.pi()
        table = new_results_table(f"Absolute error at depth {COMPARISON_DEPTH}")
        for name, form in examples:
            log_errors: list[float] = []
            try:
                estimate, depth, error = decode_cf(
                    form, pi, TARGET_ERROR, COMPARISON_DEPTH, log_errors
                )
            except (ValueError, ArithmeticError) as exc:
                table.add_row(name, "-", str(exc), "")
                continue
            add_result_row(table, name, depth, estimate, error)
            plot_data[name] = log_errors
        console.print(table)

    if plot_data:
        plt.figure(Path(__file__).name)
        for name, log_errors_by_depth in plot_data.items():
            depths = range(1, len(log_errors_by_depth) + 1)
            plt.plot(depths, log_errors_by_depth, ".-", label=name)
        plt.title(r"Generalized Continued Fractions for $\pi$")
        plt.xlabel("Depth")
        plt.ylabel("Absolute Error (Log Scale)")
        plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True))
        plt.gca().yaxis.set_major_locator(MaxNLocator(integer=True))
        plt.gca().yaxis.set_major_formatter(r"$10^{{{x:g}}}$")
        plt.legend(loc="best")
        plt.grid(True)
        plt.show()


if __name__ == "__main__":
    main()
