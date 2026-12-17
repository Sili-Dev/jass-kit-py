"""
Information Set Monte Carlo Tree Search (SO-ISMCTS) for Jass Schieber (Block D / Exercise 4).

Key improvements over plain determinization MCTS:
1. Single-Observer ISMCTS (Cowling et al.): searches a single shared tree across all determinizations
   using availability counts N_avail(child), avoiding strategy fusion.
2. Belief-weighted determinization: either via the Card-Location Belief Network (`models/belief.npz`)
   or by scoring sampled hidden hands under a trained `TrumpModel` (e.g. `models/trump_v2.npz`).
3. Fast 36-bit bitboard simulation (FastState): ~10-20x faster than GameSim + copy.deepcopy.
4. Fast heuristic rollouts: realistic Jass tactics (schmieren, pulling trumps, cashing masters,
   cheap winning/discarding) with small epsilon exploration instead of noisy random playouts.
5. Exact Alpha-Beta endgame solver with transposition table once `obs.nr_tricks >= endgame_tricks`
   (default `6` = last 3 tricks / <= 12 cards; service uses `5` = last 4 tricks / <= 16 cards).
"""
import bisect
import logging
import math
import random
import time
from typing import Callable, Dict, List, Optional

import numpy as np

from jass.agents.agent import Agent
from jass.agents.agent_rule_based_schieber import AgentRuleBasedSchieber
from jass.agents.mcts.fast_sim import (
    ALL_CARDS_MASK,
    CARD_SUIT,
    FastState,
    endgame_action_values,
    fast_heuristic_rollout,
    fast_random_rollout,
    mask_to_cards,
    one_hot_to_mask,
)
from jass.agents.mcts.sampling import cards_left_per_player, known_voids
from jass.agents.play.belief_model import BeliefModel
from jass.agents.trump.features import FOREHAND_INDEX, NR_FEATURES, PUSH_CLASS, encode_hands
from jass.agents.trump.trump_model import TrumpModel
from jass.game.const import DJ, color_offset
from jass.game.game_observation import GameObservation
from jass.game.rule_schieber import RuleSchieber

TOTAL_POINTS = 157.0


def _mask_to_one_hot_row(mask: int, row: np.ndarray) -> None:
    """Fill row[:36] with 1.0 for every bit set in mask."""
    m = mask
    while m:
        lsb = m & -m
        row[lsb.bit_length() - 1] = 1.0
        m ^= lsb


class Determinizer:
    """
    Precomputed determinization sampler for a single GameObservation.
    Computes voids, per-player played cards, unseen cards, and hand sizes once, then samples
    consistent FastStates.

    Supports two belief modes:
      1. `card_belief_model` (BeliefModel): predicts P(player p holds card c | full play history + trump)
         in ~0.1 ms once per move and weights every card assignment by `free[p] * P(p, c)^beta`.
      2. `belief_model` (TrumpModel): pre-samples a pool of void-consistent deals and weights them by
         P(observed trump / push | reconstructed initial hands) when `card_belief_model` is not given.
    """
    __slots__ = (
        'player', 'own_hand', 'trump', 'declared_trump', 'dealer', 'forehand', 'first_player',
        't0', 't1', 't2', 'nr_in_trick', 'nr_tricks', 'p0', 'p1', 'played_mask',
        'played_by', 'unseen_cards', 'slots', 'allowed_players',
        '_card_weights',
        '_belief_model', '_belief_pool_size', '_belief_beta',
        '_pool_hands', '_pool_cdf',
    )

    def __init__(
        self,
        obs: GameObservation,
        belief_model: Optional[TrumpModel] = None,
        belief_pool_size: int = 128,
        belief_beta: float = 0.6,
        card_belief_model: Optional[BeliefModel] = None,
        card_belief_beta: float = 0.7,
    ):
        self.player = int(obs.player)
        self.own_hand = one_hot_to_mask(obs.hand)
        self.trump = int(obs.trump)
        self.declared_trump = int(obs.declared_trump)
        self.dealer = int(obs.dealer)
        self.forehand = int(obs.forehand)
        self.nr_tricks = int(obs.nr_tricks)
        self.nr_in_trick = int(obs.nr_cards_in_trick)
        self.p0 = int(obs.points[0])
        self.p1 = int(obs.points[1])

        if self.nr_tricks < 9:
            fp = int(obs.trick_first_player[self.nr_tricks])
            self.first_player = fp if fp >= 0 else self.player
            ct = obs.current_trick
            self.t0 = int(ct[0]) if self.nr_in_trick > 0 else -1
            self.t1 = int(ct[1]) if self.nr_in_trick > 1 else -1
            self.t2 = int(ct[2]) if self.nr_in_trick > 2 else -1
        else:
            self.first_player = -1
            self.t0 = self.t1 = self.t2 = -1

        played_mask = 0
        played_by = [0, 0, 0, 0]
        for i in range(min(self.nr_tricks + 1, 9)):
            fp = int(obs.trick_first_player[i])
            row = obs.tricks[i]
            for j in range(4):
                c = int(row[j])
                if c < 0:
                    break
                bit = 1 << c
                played_mask |= bit
                if fp >= 0:
                    played_by[(fp - j) & 3] |= bit
        self.played_mask = played_mask
        self.played_by = played_by

        unseen_mask = ALL_CARDS_MASK ^ self.played_mask ^ self.own_hand
        self.unseen_cards = mask_to_cards(unseen_mask)

        slots_arr = cards_left_per_player(obs)
        slots_arr[self.player] = 0
        self.slots = [int(slots_arr[p]) for p in range(4)]

        voids = known_voids(obs)
        other_players = [p for p in range(4) if p != self.player and self.slots[p] > 0]
        trump_jack = (int(color_offset[self.trump]) + DJ) if self.trump < 4 else -1

        allowed_players: Dict[int, List[int]] = {}
        for c in self.unseen_cards:
            suit = CARD_SUIT[c]
            if c == trump_jack:
                allowed_players[c] = list(other_players)
            else:
                allowed_players[c] = [p for p in other_players if not voids[p, suit]]
        self.allowed_players = allowed_players

        self._card_weights: Optional[List[List[float]]] = None
        if card_belief_model is not None and self.unseen_cards:
            probs = card_belief_model.predict_obs(obs)  # (4, 36)
            probs = np.power(np.maximum(probs, 1e-3), card_belief_beta)
            self._card_weights = probs.tolist()

        # Only use the TrumpModel pool if no full card_belief_model is provided
        self._belief_model = belief_model if self._card_weights is None else None
        self._belief_pool_size = belief_pool_size
        self._belief_beta = belief_beta
        self._pool_hands: Optional[List[List[int]]] = None
        self._pool_cdf: Optional[List[float]] = None

    def _raw_deal(self, rng: random.Random, max_attempts: int = 30) -> List[int]:
        """Draw one void-consistent deal of 4 hand bitmasks (optionally weighted by card beliefs)."""
        hands = [0, 0, 0, 0]
        hands[self.player] = self.own_hand
        unseen = self.unseen_cards
        if not unseen:
            return hands

        slots = self.slots
        allowed = self.allowed_players
        cw = self._card_weights

        for _ in range(max_attempts):
            free = list(slots)
            deal = [0, 0, 0, 0]
            order = list(unseen)
            rng.shuffle(order)
            order.sort(key=lambda c: len(allowed[c]))
            ok = True
            for c in order:
                opts = [p for p in allowed[c] if free[p] > 0]
                if not opts:
                    ok = False
                    break
                if len(opts) == 1:
                    chosen = opts[0]
                elif cw is not None:
                    w0 = free[opts[0]] * cw[opts[0]][c]
                    if len(opts) == 2:
                        w1 = free[opts[1]] * cw[opts[1]][c]
                        chosen = opts[0] if rng.random() * (w0 + w1) < w0 else opts[1]
                    else:
                        w1 = free[opts[1]] * cw[opts[1]][c]
                        w2 = free[opts[2]] * cw[opts[2]][c]
                        r = rng.random() * (w0 + w1 + w2)
                        chosen = opts[0] if r < w0 else (opts[1] if r < w0 + w1 else opts[2])
                else:
                    total_free = sum(free[p] for p in opts)
                    r = rng.randrange(total_free)
                    chosen = opts[-1]
                    for p in opts:
                        r -= free[p]
                        if r < 0:
                            chosen = p
                            break
                deal[chosen] |= 1 << c
                free[chosen] -= 1
            if ok:
                for p in range(4):
                    hands[p] |= deal[p]
                return hands

        # Fallback ignoring voids
        order = list(unseen)
        rng.shuffle(order)
        idx = 0
        for p in range(4):
            cnt = slots[p]
            for _ in range(cnt):
                hands[p] |= 1 << order[idx]
                idx += 1
        return hands

    def _init_belief_pool(self, rng: random.Random) -> None:
        """
        Pre-sample a pool of void-consistent deals and compute belief weights using the
        TrumpModel's likelihood of the observed trump declaration (and forehand push, if any).
        """
        model = self._belief_model
        if model is None or not self.unseen_cards or self.trump < 0 or self.trump > 5:
            return

        decl = self.declared_trump
        fh_player = (self.dealer - 1) & 3 if self.dealer >= 0 else -1
        use_decl = (0 <= decl < 4 and decl != self.player)
        use_push = (self.forehand == 0 and 0 <= fh_player < 4 and fh_player != self.player)
        if not use_decl and not use_push:
            return

        k = self._belief_pool_size
        pool = [self._raw_deal(rng) for _ in range(k)]
        weights = np.ones(k, dtype=np.float64)
        played_by = self.played_by

        if use_decl:
            cards_batch = np.zeros((k, NR_FEATURES), dtype=np.float32)
            can_push_decl = 1.0 if self.forehand == 1 else 0.0
            cards_batch[:, FOREHAND_INDEX] = can_push_decl
            pl_decl = played_by[decl]
            for i, h in enumerate(pool):
                _mask_to_one_hot_row(h[decl] | pl_decl, cards_batch[i])
            feats = encode_hands(cards_batch, model.feature_set)
            probs = model.probabilities(feats)[:, self.trump]
            weights *= np.maximum(probs, 1e-4)

        if use_push:
            cards_batch = np.zeros((k, NR_FEATURES), dtype=np.float32)
            cards_batch[:, FOREHAND_INDEX] = 1.0
            pl_fh = played_by[fh_player]
            for i, h in enumerate(pool):
                _mask_to_one_hot_row(h[fh_player] | pl_fh, cards_batch[i])
            feats = encode_hands(cards_batch, model.feature_set)
            probs = model.probabilities(feats)[:, PUSH_CLASS]
            weights *= np.maximum(probs, 1e-4)

        # Temperature softening preserves diversity while favoring trump-consistent hands
        if self._belief_beta != 1.0:
            weights = np.power(weights, self._belief_beta)
        total = float(weights.sum())
        if total > 0.0 and math.isfinite(total):
            cdf = np.cumsum(weights / total)
            cdf[-1] = 1.0
            self._pool_hands = pool
            self._pool_cdf = cdf.tolist()

    def sample(self, rng: random.Random, max_attempts: int = 30) -> FastState:
        """Sample a consistent FastState respecting card counts, voids, and (optionally) trump beliefs."""
        if self._belief_model is not None and self._pool_hands is None and self.unseen_cards:
            self._init_belief_pool(rng)

        if self._pool_hands is not None and self._pool_cdf is not None:
            idx = bisect.bisect_left(self._pool_cdf, rng.random())
            if idx >= len(self._pool_hands):
                idx = len(self._pool_hands) - 1
            return self._make_state(self._pool_hands[idx])

        return self._make_state(self._raw_deal(rng, max_attempts=max_attempts))

    def _make_state(self, hands: List[int]) -> FastState:
        pl = self.played_by
        return FastState(
            h0=hands[0], h1=hands[1], h2=hands[2], h3=hands[3],
            trump=self.trump,
            declared_trump=self.declared_trump,
            player=self.player,
            first_player=self.first_player,
            t0=self.t0, t1=self.t1, t2=self.t2,
            nr_in_trick=self.nr_in_trick,
            nr_tricks=self.nr_tricks,
            p0=self.p0, p1=self.p1,
            played_mask=self.played_mask,
            pl0=pl[0], pl1=pl[1], pl2=pl[2], pl3=pl[3],
        )


class ISNode:
    """Node in the Single-Observer ISMCTS tree."""
    __slots__ = ('parent', 'card', 'player', 'children', 'n', 'avail', 'w0', 'w1')

    def __init__(self, parent: Optional['ISNode'], card: int, player: int):
        self.parent = parent
        self.card = card
        self.player = player
        self.children: Dict[int, 'ISNode'] = {}
        self.n: int = 0
        self.avail: int = 1
        self.w0: float = 0.0
        self.w1: float = 0.0


class AgentISMCTS(Agent):
    """
    Single-Observer Information Set MCTS agent with fast bitboard heuristic rollouts,
    optional belief-weighted determinization, and exact alpha-beta endgame solving (last 3 tricks).
    """
    def __init__(
        self,
        time_budget: float = 1.0,
        iterations: Optional[int] = None,
        c: float = 0.7,
        rollout_epsilon: float = 0.15,
        use_heuristic_rollout: bool = True,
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
        self._time_budget = time_budget
        self._iterations = iterations
        self._c = c
        self._rollout_epsilon = rollout_epsilon
        self._use_heuristic_rollout = use_heuristic_rollout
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
            return self._search_ismcts(obs)
        except Exception:
            self._logger.warning('ISMCTS failed, playing rule based card', exc_info=True)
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
        """Exact alpha-beta minimax averaged over sampled determinizations for the last <= 3 tricks."""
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

    def _search_ismcts(self, obs: GameObservation) -> int:
        det = self._make_determinizer(obs)
        root = ISNode(None, -1, det.player)
        c_exp = self._c
        rng = self._rng
        use_heur = self._use_heuristic_rollout
        eps = self._rollout_epsilon

        deadline = time.perf_counter() + self._time_budget
        max_iters = self._iterations
        iters = 0

        while iters == 0 or (
            (max_iters is None or iters < max_iters)
            and (max_iters is not None or time.perf_counter() < deadline)
        ):
            state = det.sample(rng)
            node = root

            # 1. Selection
            while state.nr_tricks < 9:
                legal_mask = state.valid_cards_mask()
                children = node.children
                untried_mask = legal_mask
                if children:
                    m = legal_mask
                    while m:
                        lsb = m & -m
                        card = lsb.bit_length() - 1
                        m ^= lsb
                        if card in children:
                            untried_mask ^= lsb

                if untried_mask:
                    # 2. Expansion: pick a random untried legal card
                    cnt = untried_mask.bit_count()
                    if cnt == 1:
                        card = untried_mask.bit_length() - 1
                    else:
                        k = rng.randrange(cnt)
                        m = untried_mask
                        while k:
                            m &= m - 1
                            k -= 1
                        card = (m & -m).bit_length() - 1
                    state.play_card(card)
                    child = ISNode(node, card, state.player)
                    children[card] = child
                    node = child
                    break

                # All legal moves are expanded: UCB1-IS selection over legal children
                node_team = node.player & 1
                best_child = None
                best_score = -1.0
                m = legal_mask
                while m:
                    lsb = m & -m
                    card = lsb.bit_length() - 1
                    m ^= lsb
                    ch = children[card]
                    ch.avail += 1
                    w = ch.w1 if node_team else ch.w0
                    score = (w / ch.n) + c_exp * math.sqrt(math.log(ch.avail) / ch.n)
                    if score > best_score:
                        best_score = score
                        best_child = ch
                state.play_card(best_child.card)
                node = best_child

            # 3. Simulation
            if state.nr_tricks < 9:
                if use_heur:
                    p0, p1 = fast_heuristic_rollout(state, rng, epsilon=eps)
                else:
                    p0, p1 = fast_random_rollout(state, rng)
            else:
                p0, p1 = state.p0, state.p1

            r0 = p0 / TOTAL_POINTS
            r1 = p1 / TOTAL_POINTS

            # 4. Backpropagation
            while node is not None:
                node.n += 1
                node.w0 += r0
                node.w1 += r1
                node = node.parent

            iters += 1

        if not root.children:
            return self._rule_based.action_play_card(obs)
        return min(root.children, key=lambda c: (-root.children[c].n, c))
