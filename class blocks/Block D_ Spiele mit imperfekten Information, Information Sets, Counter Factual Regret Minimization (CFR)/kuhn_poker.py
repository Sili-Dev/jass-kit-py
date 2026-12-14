"""Kuhn poker - game definition for the CFR exercise (DL4G, Exercise 5).

This file is PROVIDED. You do not need to change anything in it. Its job is to
give you a correct, tested game so that the exercise is about counterfactual
regret minimization and not about getting poker payoffs right.

--------------------------------------------------------------------------
The game
--------------------------------------------------------------------------
Kuhn poker is about the smallest poker worth studying:

  * a deck of three cards - Jack, Queen, King (0, 1, 2)
  * two players, each antes 1 chip, each is dealt one card
  * player 0 acts first and may  check ('c')  or  bet ('b', one chip)

      history      what happened                       result
      ---------    ---------------------------------   -----------------------
      "cc"         both checked                        showdown for 1 chip
      "cbc"        p0 checked, p1 bet, p0 folded       p1 wins 1 chip
      "cbb"        p0 checked, p1 bet, p0 called       showdown for 2 chips
      "bc"         p0 bet, p1 folded                   p0 wins 1 chip
      "bb"         p0 bet, p1 called                   showdown for 2 chips

At a showdown the higher card wins.

Note that the two actions mean slightly different things depending on whether
a bet is already on the table. With nothing to call, 'c' is a check and 'b'
opens a bet. Facing a bet, 'c' is a fold and 'b' is a call. That is why the
history "cbc" ends with player 0 giving up rather than checking again. The
encoding matches the game tree shown in the lecture.

--------------------------------------------------------------------------
Information sets
--------------------------------------------------------------------------
A player never sees the opponent's card, so what they actually know is their
own card plus the betting history. That pair is the *information set*, and it
is the thing CFR keeps regrets for. Kuhn poker has 12 of them.

--------------------------------------------------------------------------
Conventions used here
--------------------------------------------------------------------------
`cards` is a sequence where cards[0] is player 0's card and cards[1] is
player 1's card.

`terminal_utility(cards, history)` returns the payoff **for the player whose
turn it would be at `history`** - i.e. for `current_player(history)`. This is
the convention used in Neller & Lanctot's CFR tutorial, and it is what makes
the recursive `cfr(...)` function come out clean: at every level you negate
the value returned by the level below.

(The tutorial writes the checking action as 'p' for pass. We use 'c' for
check throughout, to match the lecture slides.)
"""

from __future__ import annotations

import itertools
import random
from typing import Dict, List, Sequence

# --------------------------------------------------------------------------
# Basic constants
# --------------------------------------------------------------------------

CHECK = 0          # also means FOLD when facing a bet
BET = 1            # also means CALL when facing a bet
ACTIONS = ["c", "b"]
NUM_ACTIONS = 2

CARDS = [0, 1, 2]
CARD_NAMES = {0: "J", 1: "Q", 2: "K"}

#: Value of the game to player 0 under optimal play. Useful as a check:
#: player 0 is at a structural disadvantage and loses 1/18 of a chip per hand.
GAME_VALUE_PLAYER_0 = -1.0 / 18.0

TERMINAL_HISTORIES = ("cc", "cbc", "cbb", "bc", "bb")


# --------------------------------------------------------------------------
# Game mechanics
# --------------------------------------------------------------------------

def deal(rng: random.Random | None = None) -> List[int]:
    """Shuffle the three-card deck and return it.

    Element 0 is player 0's card, element 1 is player 1's card. The third
    card is not used but is returned so the deck stays a permutation.
    """
    deck = list(CARDS)
    (rng or random).shuffle(deck)
    return deck


def current_player(history: str) -> int:
    """Whose turn it is at `history`. Player 0 moves first."""
    return len(history) % 2


def is_terminal(history: str) -> bool:
    """True if the hand is over at `history`."""
    return history in TERMINAL_HISTORIES


def legal_actions(history: str) -> List[int]:
    """Kuhn poker always offers exactly the two actions."""
    return [CHECK, BET]


def terminal_utility(cards: Sequence[int], history: str) -> int:
    """Payoff at a terminal history, for the player to move at `history`.

    See the module docstring for why the payoff is expressed from that
    player's point of view rather than always from player 0's.
    """
    if not is_terminal(history):
        raise ValueError(f"history {history!r} is not terminal")

    player = current_player(history)
    opponent = 1 - player
    player_wins_showdown = cards[player] > cards[opponent]

    if history == "cc":                       # both checked, showdown for 1
        return 1 if player_wins_showdown else -1
    if history in ("cbc", "bc"):              # the opponent just folded
        return 1
    # "cbb" or "bb": a bet was called, showdown for 2
    return 2 if player_wins_showdown else -2


def information_set(card: int, history: str) -> str:
    """The key CFR stores regrets against, e.g. "Q:cb"."""
    return f"{CARD_NAMES[card]}:{history}"


def all_information_sets() -> List[str]:
    """Every information set in the game, in a stable order.

    There are 12: three cards times the four non-terminal histories at which
    a player is to move ("", "c", "b", "cb").
    """
    histories = ["", "c", "b", "cb"]
    return [information_set(c, h) for c in CARDS for h in histories]


# --------------------------------------------------------------------------
# Reference equilibrium, for checking your answer
# --------------------------------------------------------------------------
#
# Kuhn poker has a *family* of equilibria for player 0, parameterised by
# alpha in [0, 1/3]:
#
#     J:""   bet with probability alpha
#     K:""   bet with probability 3 * alpha
#     Q:"cb" call with probability alpha + 1/3
#     Q:""   always check;  J:"cb" always fold;  K:"cb" always call
#
# so player 0's strategy is NOT unique and your run may land anywhere in that
# family. Player 1's strategy, however, IS unique - which makes it the right
# thing to check your implementation against.

PLAYER_1_EQUILIBRIUM: Dict[str, float] = {
    # information set -> probability of BET (or CALL, when facing a bet)
    "J:c": 1.0 / 3.0,   # bluff a third of the time when checked to
    "J:b": 0.0,         # always fold the worst card to a bet
    "Q:c": 0.0,         # never bet the middle card when checked to
    "Q:b": 1.0 / 3.0,   # call a third of the time
    "K:c": 1.0,         # always bet the best card
    "K:b": 1.0,         # always call with the best card
}


def check_player_1_strategy(strategy: Dict[str, Sequence[float]],
                            tolerance: float = 0.02) -> None:
    """Print how close a computed average strategy is to the known solution.

    `strategy` maps an information set key to a probability distribution over
    ACTIONS, i.e. [P(check), P(bet)].
    """
    _check_shape(strategy)
    print(f"{'infoset':<10}{'your P(bet)':>13}{'expected':>11}{'':>4}")
    worst = 0.0
    for key, expected in PLAYER_1_EQUILIBRIUM.items():
        if key not in strategy:
            print(f"{key:<10}{'missing':>13}{expected:>11.3f}   ?")
            continue
        got = strategy[key][BET]
        diff = abs(got - expected)
        worst = max(worst, diff)
        mark = "ok" if diff <= tolerance else "off"
        print(f"{key:<10}{got:>13.3f}{expected:>11.3f}   {mark}")
    print(f"\nlargest deviation: {worst:.4f} (tolerance {tolerance})")


# --------------------------------------------------------------------------
# Exploitability, provided so you can measure convergence
# --------------------------------------------------------------------------
#
# Computing a best response is a separate piece of work from CFR itself, so
# it is given to you here. Exploitability is how much a perfect opponent
# would win against your strategy, averaged over both seats. It goes to zero
# as the average strategy approaches equilibrium, which makes it the natural
# thing to plot against the iteration count.

def _infosets_of(player: int) -> List[str]:
    """The six information sets at which `player` moves."""
    histories = ["", "cb"] if player == 0 else ["c", "b"]
    return [information_set(c, h) for c in CARDS for h in histories]


def _expected_value_p0(strategies: Dict[int, Dict[str, Sequence[float]]]) -> float:
    """Expected value to player 0 when both sides play the given strategies."""
    total = 0.0
    for cards in itertools.permutations(CARDS, 2):
        total += _ev(cards, "", strategies)
    return total / 6.0


def _ev(cards: Sequence[int], history: str,
        strategies: Dict[int, Dict[str, Sequence[float]]]) -> float:
    """Value of `history` to the player to move there."""
    if is_terminal(history):
        return terminal_utility(cards, history)
    player = current_player(history)
    probs = strategies[player].get(information_set(cards[player], history),
                                   [0.5, 0.5])
    # the child's value is from the opponent's point of view, hence the sign flip
    return sum(probs[i] * -_ev(cards, history + ACTIONS[i], strategies)
               for i in range(NUM_ACTIONS))


def _best_response_value(strategy: Dict[str, Sequence[float]],
                         br_player: int) -> float:
    """Best value `br_player` can obtain against `strategy`.

    A best response has to commit to one action per *information set* - the
    responder cannot see the opponent's card either. Kuhn poker is small
    enough that we simply enumerate all 2^6 = 64 pure strategies and take the
    best, which avoids any subtlety about how to aggregate across deals.
    """
    keys = _infosets_of(br_player)
    opponent = 1 - br_player
    best = float("-inf")

    for mask in range(1 << len(keys)):
        pure = {k: ([0.0, 1.0] if (mask >> i) & 1 else [1.0, 0.0])
                for i, k in enumerate(keys)}
        strategies = {br_player: pure, opponent: strategy}
        value_p0 = _expected_value_p0(strategies)
        value = value_p0 if br_player == 0 else -value_p0
        best = max(best, value)

    return best


def _check_shape(strategy: Dict[str, Sequence[float]]) -> None:
    """Fail early, and in your own code, if a strategy is the wrong shape.

    Without this, a malformed strategy first goes wrong deep inside _ev - in
    THIS file, which you did not write - as an `IndexError: tuple index out of
    range`, several frames away from the actual mistake. The most common cause
    is a stray comma at the end of a return statement:

        return self.strategy_sum / np.sum(self.strategy_sum),   # <- returns a 1-tuple

    which silently turns every strategy into a one-element tuple.
    """
    for key, probs in strategy.items():
        try:
            n = len(probs)
        except TypeError:
            raise TypeError(
                f"strategy[{key!r}] is {type(probs).__name__}, not a sequence of "
                f"{NUM_ACTIONS} probabilities. Got: {probs!r}") from None
        if n != NUM_ACTIONS:
            raise ValueError(
                f"strategy[{key!r}] has {n} entries, expected {NUM_ACTIONS} "
                f"(one probability per action). Got: {probs!r}\n"
                f"If that looks like a tuple wrapped around your array, check "
                f"for a trailing comma at the end of a return statement.")


def exploitability(strategy: Dict[str, Sequence[float]]) -> float:
    """How much a perfect opponent beats `strategy` for, per hand.

    Zero means the strategy is an exact equilibrium; the further above zero,
    the more there is to exploit. Pass the *average* strategy from CFR, not
    the current one - it is the average that converges.
    """
    _check_shape(strategy)
    return (_best_response_value(strategy, 0)
            + _best_response_value(strategy, 1)) / 2.0


# --------------------------------------------------------------------------
# Self-check
# --------------------------------------------------------------------------

if __name__ == "__main__":
    print("information sets:", len(all_information_sets()))
    for key in all_information_sets():
        print("   ", key)

    print("\nterminal utilities (cards = [K, J], player 0 holds K):")
    for h in TERMINAL_HISTORIES:
        print(f"    {h:<5} -> {terminal_utility([2, 0], h):+d} "
              f"for player {current_player(h)}")

    uniform = {k: [0.5, 0.5] for k in all_information_sets()}
    print(f"\nexploitability of the uniform-random strategy: "
          f"{exploitability(uniform):.4f}")
