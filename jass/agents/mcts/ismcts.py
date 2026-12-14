"""
Information Set Monte Carlo Tree Search (SO-ISMCTS) for Jass Schieber (Block D / Exercise 4).

Key improvements over plain determinization MCTS:
1. Single-Observer ISMCTS (Cowling et al.): searches a single shared tree across all determinizations
   using availability counts N_avail(child), avoiding strategy fusion.
2. Fast 36-bit bitboard simulation (FastState): ~10-20x faster than GameSim + copy.deepcopy.
3. Fast heuristic rollouts: realistic Jass tactics (schmieren, pulling trumps, cashing masters,
   cheap winning/discarding) with small epsilon exploration instead of noisy random playouts.
4. Exact Alpha-Beta endgame solver when <= 3 tricks (12 cards) remain.
5. Precomputed determinization context (voids, unseen cards, slots computed once per move).
"""
import logging
import math
import random
import time
from typing import Callable, Dict, List, Optional, Tuple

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
from jass.agents.trump.trump_model import TrumpModel
from jass.game.const import DJ, color_offset
from jass.game.game_observation import GameObservation
from jass.game.rule_schieber import RuleSchieber

TOTAL_POINTS = 157.0


class Determinizer:
    """
    Precomputed determinization sampler for a single GameObservation.
    Computes voids, unseen cards, and hand sizes once, then samples consistent FastStates in ~20 us.
    """
    __slots__ = (
        'player', 'own_hand', 'trump', 'declared_trump', 'first_player',
        't0', 't1', 't2', 'nr_in_trick', 'nr_tricks', 'p0', 'p1', 'played_mask',
        'unseen_cards', 'slots', 'allowed_players',
    )

    def __init__(self, obs: GameObservation):
        self.player = int(obs.player)
        self.own_hand = one_hot_to_mask(obs.hand)
        self.trump = int(obs.trump)
        self.declared_trump = int(obs.declared_trump)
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
        for i in range(self.nr_tricks + 1):
            if i >= 9:
                break
            row = obs.tricks[i]
            for j in range(4):
                c = int(row[j])
                if c < 0:
                    break
                played_mask |= 1 << c
        self.played_mask = played_mask

        unseen_mask = ALL_CARDS_MASK ^ self.played_mask ^ self.own_hand
        self.unseen_cards = mask_to_cards(unseen_mask)

        slots_arr = cards_left_per_player(obs)
        slots_arr[self.player] = 0
        self.slots = [int(slots_arr[p]) for p in range(4)]

        voids = known_voids(obs)
        other_players = [p for p in range(4) if p != self.player and self.slots[p] > 0]
        trump_jack = (int(color_offset[self.trump]) + DJ) if self.trump < 4 else -1

        # For each unseen card, list the players allowed to hold it
        allowed_players: Dict[int, List[int]] = {}
        for c in self.unseen_cards:
            suit = CARD_SUIT[c]
            if c == trump_jack:
                allowed_players[c] = list(other_players)
            else:
                allowed_players[c] = [p for p in other_players if not voids[p, suit]]
        self.allowed_players = allowed_players

    def sample(self, rng: random.Random, max_attempts: int = 30) -> FastState:
        """Sample a consistent FastState respecting card counts and known voids."""
        hands = [0, 0, 0, 0]
        hands[self.player] = self.own_hand
        unseen = self.unseen_cards

        if not unseen:
            return self._make_state(hands)

        # Fast path when all cards have the same allowed players (no voids yet)
        slots = self.slots
        allowed = self.allowed_players

        for _ in range(max_attempts):
            free = list(slots)
            deal = [0, 0, 0, 0]
            # Sort cards by number of allowed players (most constrained first) with random tie-break
            order = list(unseen)
            rng.shuffle(order)
            order.sort(key=lambda c: len(allowed[c]))
            ok = True
            for c in order:
                opts = [p for p in allowed[c] if free[p] > 0]
                if not opts:
                    ok = False
                    break
                # Weight by remaining free slots so marginal distribution is closer to uniform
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
                return self._make_state(hands)

        # Fallback ignoring voids
        order = list(unseen)
        rng.shuffle(order)
        idx = 0
        for p in range(4):
            cnt = slots[p]
            for _ in range(cnt):
                hands[p] |= 1 << order[idx]
                idx += 1
        return self._make_state(hands)

    def _make_state(self, hands: List[int]) -> FastState:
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
    Single-Observer Information Set MCTS agent with fast bitboard heuristic rollouts
    and exact alpha-beta endgame solving (last 3 tricks).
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

    def _search_endgame(self, obs: GameObservation) -> int:
        """Exact alpha-beta minimax averaged over sampled determinizations for the last <= 3 tricks."""
        det = Determinizer(obs)
        deadline = time.perf_counter() + self._time_budget
        max_samples = self._endgame_samples if self._iterations is not None else 200
        # If there are no hidden cards (last trick or 0 unseen), 1 sample is exact!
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

        # Pick card with highest average exact minimax points
        return min(totals, key=lambda c: (-totals[c], c))

    def _search_ismcts(self, obs: GameObservation) -> int:
        det = Determinizer(obs)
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
                # Find legal cards not yet expanded in this node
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

        # Pick child with most visits (robust child)
        if not root.children:
            return self._rule_based.action_play_card(obs)
        return min(root.children, key=lambda c: (-root.children[c].n, c))
