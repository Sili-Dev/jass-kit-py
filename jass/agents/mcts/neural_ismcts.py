"""
Deep Learning Augmented Information Set MCTS (Exercise 12 / Block K + Block D).

Combines:
1. Single-Observer ISMCTS (avoiding strategy fusion via N_avail counts).
2. AlphaZero-style PUCT selection guided by the trained neural Policy head P(s, a).
3. AlphaGo-style hybrid leaf evaluation: (1 - lambda) * V_theta(s) + lambda * z_rollout,
   blending the trained Value head with fast bitboard heuristic rollouts.
4. Exact Alpha-Beta endgame solver with transposition table once `obs.nr_tricks >= endgame_tricks`
   (default `6` = last 3 tricks / <= 12 cards; service uses `5` = last 4 tricks / <= 16 cards).
5. Optional trained neural trump selection (e.g. `models/trump_v2.npz`) or Monte Carlo Trump Selection
   with Common Random Numbers.
"""
import logging
import math
import random
import time
from typing import Callable, Dict, Optional, Tuple

import numpy as np

from jass.agents.agent import Agent
from jass.agents.agent_rule_based_schieber import AgentRuleBasedSchieber
from jass.agents.mcts.fast_sim import (
    FastState,
    endgame_action_values,
    fast_heuristic_rollout,
)
from jass.agents.mcts.ismcts import Determinizer, TOTAL_POINTS
from jass.agents.mcts.sampling import known_voids
from jass.agents.play.belief_model import BeliefModel
from jass.agents.play.play_model import PlayModel
from jass.agents.trump.trump_model import TrumpModel
from jass.game.game_observation import GameObservation
from jass.game.rule_schieber import RuleSchieber


class NeuralISNode:
    """Node in the Neural-Augmented ISMCTS tree storing PUCT stats and policy priors."""
    __slots__ = ('parent', 'card', 'player', 'prior', 'children', 'priors', 'n', 'avail', 'w0', 'w1')

    def __init__(self, parent: Optional['NeuralISNode'], card: int, player: int, prior: float = 1.0):
        self.parent = parent
        self.card = card
        self.player = player
        self.prior = prior
        self.children: Dict[int, 'NeuralISNode'] = {}
        self.priors: Optional[np.ndarray] = None
        self.n: int = 0
        self.avail: int = 1
        self.w0: float = 0.0
        self.w1: float = 0.0


def _voids_array_to_mask(voids: np.ndarray) -> int:
    mask = 0
    for p in range(4):
        for s in range(4):
            if voids[p, s]:
                mask |= 1 << (p * 4 + s)
    return mask


class AgentNeuralISMCTS(Agent):
    """
    Neural-augmented Single-Observer ISMCTS agent (Exercise 12).
    Uses PUCT with neural policy priors and hybrid value-network + heuristic-rollout evaluation.
    """

    def __init__(
        self,
        play_model: Optional[PlayModel] = None,
        time_budget: float = 1.0,
        iterations: Optional[int] = None,
        c_puct: float = 1.6,
        rollout_weight: float = 0.25,
        rollout_epsilon: float = 0.15,
        endgame_tricks: int = 6,
        endgame_samples: int = 40,
        seed: Optional[int] = None,
        trump_model: Optional[TrumpModel] = None,
        belief_model: Optional[TrumpModel] = None,
        belief_beta: float = 0.6,
        card_belief_model: Optional[BeliefModel] = None,
        card_belief_beta: float = 0.7,
        trump_selector: Optional[Callable[[GameObservation], int]] = None,
    ):
        self._logger = logging.getLogger(__name__)
        self._rule = RuleSchieber()
        self._play_model = play_model if play_model is not None else PlayModel.load()
        self._time_budget = time_budget
        self._iterations = iterations
        self._c_puct = c_puct
        self._rollout_weight = rollout_weight
        self._rollout_epsilon = rollout_epsilon
        self._endgame_tricks = endgame_tricks
        self._endgame_samples = endgame_samples
        self._rng = random.Random(seed)
        self._rule_based = AgentRuleBasedSchieber()
        self._trump_model = trump_model
        self._belief_model = belief_model
        self._belief_beta = belief_beta
        self._card_belief_model = card_belief_model
        self._card_belief_beta = card_belief_beta
        self._trump_selector = trump_selector

    def action_trump(self, obs: GameObservation) -> int:
        if self._trump_selector is not None:
            try:
                return int(self._trump_selector(obs))
            except Exception:
                self._logger.warning('Custom trump selector failed, falling back', exc_info=True)
        if self._trump_model is not None:
            try:
                return self._trump_model.action_trump(obs)
            except Exception:
                self._logger.warning('Trump model failed, falling back to rule based', exc_info=True)
        return self._rule_based.action_trump(obs)

    def action_play_card(self, obs: GameObservation) -> int:
        valid = np.flatnonzero(self._rule.get_valid_cards_from_obs(obs))
        if len(valid) == 1:
            return int(valid[0])

        try:
            if obs.nr_tricks >= self._endgame_tricks:
                return self._search_endgame(obs)
            return self._search_neural_ismcts(obs)
        except Exception:
            self._logger.warning('Neural ISMCTS failed, playing rule based card', exc_info=True)
            return self._rule_based.action_play_card(obs)

    def _make_determinizer(self, obs: GameObservation) -> Determinizer:
        pool_size = 128 if self._iterations is not None else 256
        return Determinizer(
            obs,
            belief_model=self._belief_model,
            belief_pool_size=pool_size,
            belief_beta=self._belief_beta,
            card_belief_model=self._card_belief_model,
            card_belief_beta=self._card_belief_beta,
        )

    def _search_endgame(self, obs: GameObservation) -> int:
        det = self._make_determinizer(obs)
        deadline = time.perf_counter() + self._time_budget
        max_samples = self._endgame_samples if self._iterations is not None else 200
        if not det.unseen_cards:
            max_samples = 1

        totals: Dict[int, float] = {}
        count = 0
        while count < max_samples:
            state = det.sample(self._rng)
            vals = endgame_action_values(state)
            for c, v in vals.items():
                totals[c] = totals.get(c, 0.0) + v
            count += 1
            if self._iterations is None and time.perf_counter() >= deadline:
                break

        return min(totals, key=lambda c: (-totals[c], c))

    def _search_neural_ismcts(self, obs: GameObservation) -> int:
        det = self._make_determinizer(obs)
        voids_mask = _voids_array_to_mask(known_voids(obs))
        fh_flag = 1.0 if obs.forehand == 1 else 0.0

        root = NeuralISNode(None, -1, det.player, prior=1.0)
        root_probs, _ = self._play_model.predict_obs(obs)
        root.priors = root_probs

        c_puct = self._c_puct
        lam = self._rollout_weight
        eps = self._rollout_epsilon
        rng = self._rng
        model = self._play_model

        deadline = time.perf_counter() + self._time_budget
        max_iters = self._iterations
        iters = 0

        while iters == 0 or (
            (max_iters is None or iters < max_iters)
            and (max_iters is not None or time.perf_counter() < deadline)
        ):
            state = det.sample(rng)
            node = root
            leaf_val_est: Optional[Tuple[float, float]] = None

            # 1. Selection & Expansion (True AlphaZero IS-PUCT with First-Play Urgency)
            while state.nr_tricks < 9:
                legal_mask = state.valid_cards_mask()
                children = node.children
                priors = node.priors
                node_team = node.player & 1

                # First-Play Urgency: slightly pessimistic relative to parent mean Q
                if node.n > 0:
                    parent_q = (node.w1 if node_team else node.w0) / node.n
                    fpu = max(0.0, parent_q - 0.1)
                else:
                    fpu = 0.5

                # Increment availability on all existing legal children & pick best legal card by IS-PUCT
                best_card = -1
                best_child: Optional[NeuralISNode] = None
                best_score = -1e9
                sqrt_parent = math.sqrt(node.n + 1)

                m = legal_mask
                while m:
                    lsb = m & -m
                    card = lsb.bit_length() - 1
                    m ^= lsb
                    ch = children.get(card)
                    if ch is not None:
                        ch.avail += 1
                        q = (ch.w1 if node_team else ch.w0) / ch.n
                        u = c_puct * ch.prior * math.sqrt(ch.avail) / (1.0 + ch.n)
                        score = q + u
                    else:
                        p_val = float(priors[card]) if priors is not None else 0.25
                        score = fpu + c_puct * p_val * sqrt_parent
                    if score > best_score:
                        best_score = score
                        best_card = card
                        best_child = ch

                if best_child is None:
                    # Expand the selected unvisited legal move
                    p_val = float(priors[best_card]) if priors is not None else 0.25
                    state.play_card(best_card)
                    child = NeuralISNode(node, best_card, state.player, prior=max(p_val, 1e-4))
                    children[best_card] = child
                    node = child
                    if state.nr_tricks < 9:
                        c_probs, v_cur = model.predict_fast_state(
                            state, voids_mask=voids_mask, forehand_declared=fh_flag
                        )
                        node.priors = c_probs
                        if state.player & 1:
                            leaf_val_est = (1.0 - v_cur, v_cur)
                        else:
                            leaf_val_est = (v_cur, 1.0 - v_cur)
                    break

                state.play_card(best_card)
                node = best_child

            # 2. Evaluation: blend neural value estimate with fast heuristic rollout
            if state.nr_tricks == 9:
                r0 = state.p0 / TOTAL_POINTS
                r1 = state.p1 / TOTAL_POINTS
            elif lam <= 0.0 and leaf_val_est is not None:
                r0, r1 = leaf_val_est
            else:
                p0, p1 = fast_heuristic_rollout(state, rng, epsilon=eps)
                z0 = p0 / TOTAL_POINTS
                z1 = p1 / TOTAL_POINTS
                if leaf_val_est is not None and lam < 1.0:
                    r0 = (1.0 - lam) * leaf_val_est[0] + lam * z0
                    r1 = (1.0 - lam) * leaf_val_est[1] + lam * z1
                else:
                    r0, r1 = z0, z1

            # 3. Backpropagation
            while node is not None:
                node.n += 1
                node.w0 += r0
                node.w1 += r1
                node = node.parent

            iters += 1

        if not root.children:
            return self._rule_based.action_play_card(obs)
        return min(root.children, key=lambda c: (-root.children[c].n, c))
