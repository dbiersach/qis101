#!/usr/bin/env -S uv run
"""dealer_fast.py"""

import time

import numpy as np
from numpy.typing import NDArray

# fmt: off
suits = ["Clubs", "Diamonds", "Hearts", "Spades"]

ranks = ["Deuce", "Three", "Four", "Five", "Six", "Seven",
         "Eight", "Nine", "Ten", "Jack", "Queen", "King", "Ace"]
# fmt: on


def init_deck() -> NDArray[np.int_]:
    """Shuffle the deck by drawing from the remaining positions."""
    deck = np.arange(52)
    for pos in range(51):
        new_pos = np.random.randint(pos, 52)
        deck[pos], deck[new_pos] = deck[new_pos], deck[pos]
    return deck


def print_deck(deck: NDArray[np.int_]) -> None:
    """Display the position, rank and suit of each card."""
    for card_pos in range(52):
        card_num = deck[card_pos]
        suit_num = card_num // 13
        rank_num = card_num % 13
        card_name = f"{ranks[rank_num]} of {suits[suit_num]}"
        print(f"The card in position {card_pos} is the {card_name}")


def main():
    np.random.seed(2016)
    total_deals = 10_000
    deck = None

    start_time = time.perf_counter()
    for _ in range(total_deals):
        deck = init_deck()
    elapsed_time = time.perf_counter() - start_time

    print_deck(deck)

    print(f"Total deals: {total_deals:,}")
    print(f"Total run time (sec): {elapsed_time:.3f}")


if __name__ == "__main__":
    main()
