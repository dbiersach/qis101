#!/usr/bin/env -S uv run
"""Compare wash and riffle shuffles by scoring the hands they deal."""

import random

import numpy as np


def deal_cards(deck):
    hands = np.zeros((4, 4, 13), dtype=int)  # 4 hands, 4 suits, 13 ranks
    for card_pos, card_num in enumerate(deck):
        hand_num = card_pos % 4
        suit_num = card_num // 13
        rank_num = card_num % 13
        hands[hand_num][suit_num][rank_num] = 1
    return hands


def score_deal(hands):
    """Measure how evenly suits and ranks are distributed among four hands."""
    score = 0.0
    for player in range(4):
        # Ideally each player should have 3.25 cards of each suit
        for suit in range(4):
            score += (np.sum(hands[player][suit]) - 3.25) ** 2
        # Ideally each player should have one card of each rank
        for rank in range(13):
            rank_count = np.sum(hands[player, :, rank])
            score += (rank_count - 1) ** 2
    return score


def wash_shuffle(deck):
    for card_pos, card_num in enumerate(deck):
        new_card_pos = random.randint(0, 51)
        deck[card_pos] = deck[new_card_pos]
        deck[new_card_pos] = card_num
    return deck


def riffle_shuffle(deck):
    # Cut the deck into two equal piles
    left_pile, right_pile = list(deck[:26]), list(deck[26:])
    # Flip a coin to choose which half deals the first chunk
    if random.choice((False, True)):
        left_pile, right_pile = right_pile, left_pile
    new_deck = []
    while left_pile or right_pile:
        # Riffle in a set of cards from the LEFT pile
        chunk = random.randint(1, 4)  # Take from 1 to 4 cards inclusive
        new_deck.extend(left_pile[:chunk])
        left_pile = left_pile[chunk:]  # Remove this chunk from the LEFT pile
        # Riffle in a set of cards from the RIGHT pile
        chunk = random.randint(1, 4)  # Take from 1 to 4 cards inclusive
        new_deck.extend(right_pile[:chunk])
        right_pile = right_pile[chunk:]  # Remove this chunk from the RIGHT pile
    return np.array(new_deck, dtype=int)


def score_shuffle(shuffle_func, num_deals=10_000):
    """Apply the supplied shuffle repeatedly and average the hand-balance scores."""
    total_score = 0.0
    deck = np.arange(52)
    for _ in range(num_deals):
        deck = shuffle_func(deck)
        total_score += score_deal(deal_cards(deck))
    return total_score / num_deals


def uniform_mean_score():
    # A hand contains 13 draws without replacement from 52 cards
    correction = (52 - 13) / (52 - 1)
    suit_probability = 13 / 52
    rank_probability = 4 / 52
    suit_variance = 13 * suit_probability * (1 - suit_probability) * correction
    rank_variance = 13 * rank_probability * (1 - rank_probability) * correction
    # Each squared deviation is measured from its expected count
    return 4 * (4 * suit_variance + 13 * rank_variance)


def compare_top_cards(num_shuffles):
    deck = np.arange(52)
    uniform_deck = list(range(52))
    original_top = deck[0]
    riffle_matches = 0
    uniform_matches = 0
    for _ in range(num_shuffles):
        deck = riffle_shuffle(deck)
        random.shuffle(uniform_deck)
        if deck[0] == original_top:
            riffle_matches += 1
        if uniform_deck[0] == original_top:
            uniform_matches += 1
    print(f"Times the original card was on top during {num_shuffles:,} shuffles:")
    print(f"  Riffle shuffle:    {riffle_matches:,} of {num_shuffles:,}")
    print(f"  Uniform shuffle:   {uniform_matches:,} of {num_shuffles:,} (chance 1/52)")


def main():
    random.seed(2016)
    print(f"Wash Shuffle Avg. Score   = {score_shuffle(wash_shuffle)}")
    print(f"Riffle Shuffle Avg. Score = {score_shuffle(riffle_shuffle)}")
    sorted_hands = deal_cards(np.arange(52))
    print(f"Sorted deck balance score = {score_deal(sorted_hands):.0f}")
    print(f"Uniform shuffle expected balance score = {uniform_mean_score():.2f}")
    compare_top_cards(10_000)


if __name__ == "__main__":
    main()
