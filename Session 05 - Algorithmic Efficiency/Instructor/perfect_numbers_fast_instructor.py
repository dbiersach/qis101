#!/usr/bin/env -S uv run
"""perfect_numbers_fast_instructor.py"""

import time

import numpy as np
from tqdm import tqdm


def is_perfect(n: int) -> bool:
    """Return whether the positive proper divisors of n sum to n."""
    if n < 2:
        return False
    x = np.arange(1, n)
    factors = x[np.where(n % x == 0)]
    return bool(np.sum(factors) == n)


def perfect_numbers_slow(limit: int) -> list[int]:
    """Test every candidate divisor to find perfect numbers below limit."""
    found = []
    # The upper bound is exclusive
    for n in tqdm(range(2, limit), desc="Slow method"):
        if is_perfect(n):
            found.append(n)
    return found


def perfect_numbers_fast(limit: int) -> list[int]:
    """Pair divisors to find perfect numbers below limit."""
    found = []
    for n in tqdm(range(2, limit), desc="Fast method"):
        # Test possible divisors through the integer square root
        divisors = np.arange(2, int(np.sqrt(n)) + 1)
        # The Boolean mask keeps the candidates that divide n evenly
        divisors = divisors[n % divisors == 0]
        # Each small divisor determines a partner on the other side of the square root
        pairs = n // divisors
        # Include 1 and count the square root of a perfect square only once
        all_factors = np.unique(np.concatenate([[1], divisors, pairs]))
        # The proper divisors of a perfect number add up to the number itself
        if np.sum(all_factors) == n:
            found.append(n)
    return found


def main():
    limit = 100_000
    print(f"Finding perfect numbers below {limit:,}:")

    start_time = time.perf_counter()
    found = perfect_numbers_slow(limit)
    elapsed_time_slow = time.perf_counter() - start_time
    print(f"{found}")
    print(f"Slow method run time (sec): {elapsed_time_slow:.3f}")

    start_time = time.perf_counter()
    found = perfect_numbers_fast(limit)
    elapsed_time_fast = time.perf_counter() - start_time
    print(f"{found}")
    print(f"Fast method run time (sec): {elapsed_time_fast:.3f}")


if __name__ == "__main__":
    main()
