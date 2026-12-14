"""
Monte Carlo Trump Selection using Common Random Numbers (CRN) on the fast bitboard simulator.

Evaluates each candidate trump (0..5) and PUSH (when forehand) by dealing the unseen 27 cards
to the other 3 players and playing out the round with fast_heuristic_rollout.
Using the exact same sampled hands for all candidate trumps cancels deal variance dramatically.
"""
import random
import time
from typing import Optional

import numpy as np

from jass.agents.agent_rule_based_schieber import evaluate_trumps, PUSH_THRESHOLD
from jass.agents.mcts.fast_sim import (
    ALL_CARDS_MASK,
    FastState,
    fast_heuristic_rollout,
    mask_to_cards,
    one_hot_to_mask,
)
from jass.agents.trump.trump_model import TrumpModel
from jass.game.const import PUSH
from jass.game.game_observation import GameObservation


class MonteCarloTrumpSelector:
    """
    Selects trump (or PUSH when forehand) by simulating expected team points via fast heuristic rollouts
    with common random numbers across all candidate trumps.
    """

    def __init__(
        self,
        samples: int = 40,
        time_budget: Optional[float] = None,
        rollout_epsilon: float = 0.05,
        partner_trump_model: Optional[TrumpModel] = None,
        seed: Optional[int] = None,
    ):
        self._samples = samples
        self._time_budget = time_budget
        self._rollout_epsilon = rollout_epsilon
        self._partner_trump_model = partner_trump_model
        self._rng = random.Random(seed)

    def _partner_choose_trump(self, partner_mask: int) -> int:
        """Predict what trump the partner will choose after a push."""
        hand_arr = np.zeros(36, dtype=np.int32)
        m = partner_mask
        while m:
            lsb = m & -m
            hand_arr[lsb.bit_length() - 1] = 1
            m ^= lsb
        if self._partner_trump_model is not None:
            from jass.agents.trump.features import trump_features, class_to_action
            feats = trump_features(hand_arr, can_push=False, feature_set=self._partner_trump_model.feature_set)
            logits = self._partner_trump_model.logits(feats)
            return class_to_action(int(np.argmax(logits)))
        scores = evaluate_trumps(hand_arr)
        return int(np.argmax(scores))

    def action_trump(self, obs: GameObservation) -> int:
        player = int(obs.player)
        can_push = (obs.forehand == -1)
        own_mask = one_hot_to_mask(obs.hand)
        unseen = mask_to_cards(ALL_CARDS_MASK ^ own_mask)
        other_players = [p for p in range(4) if p != player]
        partner = player ^ 2
        own_team = player & 1
        # In Schieber, forehand (next_player[dealer]) always leads trick 0
        forehand_player = (int(obs.dealer) - 1) & 3

        # Always evaluate all 6 trumps (0..5); also evaluate PUSH (index 6) if forehand
        nr_actions = 7 if can_push else 6
        totals = [0.0] * nr_actions
        rng = self._rng
        eps = self._rollout_epsilon

        deadline = (time.perf_counter() + self._time_budget) if self._time_budget is not None else None
        max_samples = self._samples if self._time_budget is None else 200
        count = 0

        while count < max_samples:
            rng.shuffle(unseen)
            hands = [0, 0, 0, 0]
            hands[player] = own_mask
            idx = 0
            for p in other_players:
                h = 0
                for _ in range(9):
                    h |= 1 << unseen[idx]
                    idx += 1
                hands[p] = h

            h0, h1, h2, h3 = hands
            # Evaluate each of the 6 trumps on this exact same deal
            for t in range(6):
                st = FastState(
                    h0=h0, h1=h1, h2=h2, h3=h3,
                    trump=t, declared_trump=player,
                    player=forehand_player, first_player=forehand_player,
                    t0=-1, t1=-1, t2=-1, nr_in_trick=0, nr_tricks=0,
                    p0=0, p1=0, played_mask=0,
                )
                p0, p1 = fast_heuristic_rollout(st, rng, epsilon=eps)
                totals[t] += p1 if own_team else p0

            if can_push:
                partner_trump = self._partner_choose_trump(hands[partner])
                st = FastState(
                    h0=h0, h1=h1, h2=h2, h3=h3,
                    trump=partner_trump, declared_trump=partner,
                    player=forehand_player, first_player=forehand_player,
                    t0=-1, t1=-1, t2=-1, nr_in_trick=0, nr_tricks=0,
                    p0=0, p1=0, played_mask=0,
                )
                p0, p1 = fast_heuristic_rollout(st, rng, epsilon=eps)
                totals[6] += p1 if own_team else p0

            count += 1
            if deadline is not None and time.perf_counter() >= deadline:
                break

        best_idx = max(range(nr_actions), key=lambda i: totals[i])
        return PUSH if best_idx == 6 else best_idx
