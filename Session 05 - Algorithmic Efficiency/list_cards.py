#!/usr/bin/env -S uv run
"""list_cards.py"""

import numpy as np
from numpy.typing import NDArray

# fmt: off
suits = ["Clubs", "Diamonds", "Hearts", "Spades"]

ranks = ["Deuce", "Three", "Four", "Five", "Six", "Seven",
         "Eight", "Nine", "Ten", "Jack", "Queen", "King", "Ace"]
# fmt: on


def init_deck() -> NDArray[np.int_]:
    """Return the card numbers in suit and rank order."""
    return np.arange(52)


def print_deck(deck: NDArray[np.int_]) -> None:
    """Display the position, rank and suit of each card."""
    for card_pos in range(52):
        card_num = deck[card_pos]
        suit_num = card_num // 13
        rank_num = card_num % 13
        card_name = f"{ranks[rank_num]} of {suits[suit_num]}"
        print(f"The card in position {card_pos} is the {card_name}")


def main():
    deck = init_deck()
    print_deck(deck)


if __name__ == "__main__":
    main()
