"""
Fast bitboard simulator for Jass Schieber.

Represents each player's hand as a 36-bit integer bitmask (bit c = 1 << c for card c in 0..35).
Matches RuleSchieber and GameSim exactly, while being ~20-40x faster for MCTS, ISMCTS, heuristic rollouts,
and exact endgame alpha-beta search.
"""
import random
from typing import List, Optional, Tuple

import numpy as np

from jass.game.const import (
    J_offset,
    OBE_ABE,
    UNE_UFE,
    card_values as _NP_CARD_VALUES,
    higher_trump as _NP_HIGHER_TRUMP,
    lower_trump as _NP_LOWER_TRUMP,
)
from jass.game.game_state import GameState

# Bitmasks for the 4 suits (9 cards each)
SUIT_MASK: Tuple[int, int, int, int] = (
    0x1FF,
    0x1FF << 9,
    0x1FF << 18,
    0x1FF << 27,
)
ALL_CARDS_MASK: int = (1 << 36) - 1

# Suit (0..3) and offset (0..8) for each card 0..35
CARD_SUIT: Tuple[int, ...] = tuple(c // 9 for c in range(36))
CARD_OFFSET: Tuple[int, ...] = tuple(c % 9 for c in range(36))

# Bit of the trump jack for each suit trump 0..3
TRUMP_JACK_BIT: Tuple[int, int, int, int] = tuple(1 << (t * 9 + J_offset) for t in range(4))

# Trump rank by offset: J(3)>9(5)>A(0)>K(1)>Q(2)>10(4)>8(6)>7(7)>6(8)
TRUMP_RANK: Tuple[int, ...] = (6, 5, 4, 8, 3, 7, 2, 1, 0)

# Bitmasks of strictly higher / lower-or-equal trumps for each card c in 0..35
HIGHER_TRUMP_MASK: Tuple[int, ...] = tuple(
    sum(1 << j for j in range(36) if _NP_HIGHER_TRUMP[c, j]) for c in range(36)
)
LOWER_TRUMP_MASK: Tuple[int, ...] = tuple(
    sum(1 << j for j in range(36) if _NP_LOWER_TRUMP[c, j]) for c in range(36)
)

# Card point values: CARD_POINTS[trump][card]
CARD_POINTS: Tuple[Tuple[int, ...], ...] = tuple(
    tuple(int(_NP_CARD_VALUES[t, c]) for c in range(36)) for t in range(6)
)

# Card strength in a trick: STRENGTH[trump][lead_suit][card]
def _build_strength_table() -> Tuple[Tuple[Tuple[int, ...], ...], ...]:
    table = []
    for trump in range(6):
        by_lead = []
        for lead in range(4):
            row = []
            for card in range(36):
                suit = card // 9
                offset = card % 9
                if trump < 4 and suit == trump:
                    row.append(20 + TRUMP_RANK[offset])
                elif suit == lead:
                    row.append(10 + (offset if trump == UNE_UFE else 8 - offset))
                else:
                    row.append(0)
            by_lead.append(tuple(row))
        table.append(tuple(by_lead))
    return tuple(table)


STRENGTH: Tuple[Tuple[Tuple[int, ...], ...], ...] = _build_strength_table()

# Bitmask of cards in the same suit that beat card c under a given trump mode:
# HIGHER_SAME_SUIT[trump][card]
def _build_higher_same_suit() -> Tuple[Tuple[int, ...], ...]:
    table = []
    for trump in range(6):
        row = []
        for card in range(36):
            suit = card // 9
            s_card = STRENGTH[trump][suit][card]
            mask = 0
            base = suit * 9
            for other in range(base, base + 9):
                if STRENGTH[trump][suit][other] > s_card:
                    mask |= 1 << other
            row.append(mask)
        table.append(tuple(row))
    return tuple(table)


HIGHER_SAME_SUIT: Tuple[Tuple[int, ...], ...] = _build_higher_same_suit()

# Static card play priority scores for fast heuristic rollouts:
# - DISCARD_COST[trump][card]: lower is better to discard
# - SCHMIER_SCORE[trump][card]: higher is better to give to partner
def _build_heuristic_tables():
    discard_cost = []
    schmier_score = []
    for trump in range(6):
        dc = []
        ss = []
        for card in range(36):
            suit = card // 9
            offset = card % 9
            pts = CARD_POINTS[trump][card]
            is_trump = trump < 4 and suit == trump
            strength = STRENGTH[trump][suit][card]
            if is_trump:
                trump_cost = 2 if TRUMP_RANK[offset] >= 7 else 1
            else:
                trump_cost = 0
            # lower discard_cost -> prefer to discard
            dc.append((1000 if is_trump else 0) + pts * 20 + strength)
            # higher schmier_score -> prefer to smear to partner
            ss.append(-trump_cost * 1000 + pts * 20 - strength)
        discard_cost.append(tuple(dc))
        schmier_score.append(tuple(ss))
    return tuple(discard_cost), tuple(schmier_score)


DISCARD_COST, SCHMIER_SCORE = _build_heuristic_tables()


def mask_to_cards(mask: int) -> List[int]:
    """Return sorted list of card indices set in bitmask."""
    cards = []
    while mask:
        lsb = mask & -mask
        cards.append(lsb.bit_length() - 1)
        mask ^= lsb
    return cards


def one_hot_to_mask(hand: np.ndarray) -> int:
    """Convert a 36-element one-hot hand array to a 36-bit integer mask."""
    mask = 0
    for c in np.flatnonzero(hand):
        mask |= 1 << int(c)
    return mask


class FastState:
    """
    Lightweight mutable bitboard state for Schieber card play.

    Copying is a single __slots__ object allocation of ~14 ints, ~500x faster than copy.deepcopy(GameState).
    """
    __slots__ = (
        'h0', 'h1', 'h2', 'h3',
        'trump', 'declared_trump', 'player', 'first_player',
        't0', 't1', 't2',
        'nr_in_trick', 'nr_tricks',
        'p0', 'p1', 'played_mask',
        'pl0', 'pl1', 'pl2', 'pl3',
    )

    def __init__(
        self,
        h0: int, h1: int, h2: int, h3: int,
        trump: int, declared_trump: int, player: int, first_player: int,
        t0: int, t1: int, t2: int,
        nr_in_trick: int, nr_tricks: int,
        p0: int, p1: int, played_mask: int,
        pl0: int = 0, pl1: int = 0, pl2: int = 0, pl3: int = 0,
    ):
        self.h0 = h0
        self.h1 = h1
        self.h2 = h2
        self.h3 = h3
        self.trump = trump
        self.declared_trump = declared_trump
        self.player = player
        self.first_player = first_player
        self.t0 = t0
        self.t1 = t1
        self.t2 = t2
        self.nr_in_trick = nr_in_trick
        self.nr_tricks = nr_tricks
        self.p0 = p0
        self.p1 = p1
        self.played_mask = played_mask
        self.pl0 = pl0
        self.pl1 = pl1
        self.pl2 = pl2
        self.pl3 = pl3

    @classmethod
    def from_game_state(cls, state: GameState) -> 'FastState':
        """Create a FastState from a jass GameState (must be in card-play phase, trump >= 0)."""
        h0 = one_hot_to_mask(state.hands[0])
        h1 = one_hot_to_mask(state.hands[1])
        h2 = one_hot_to_mask(state.hands[2])
        h3 = one_hot_to_mask(state.hands[3])
        played_mask = ALL_CARDS_MASK ^ (h0 | h1 | h2 | h3)

        nr_tricks = int(state.nr_tricks)
        nr_in_trick = int(state.nr_cards_in_trick)
        pl = [0, 0, 0, 0]
        for i in range(min(nr_tricks + 1, 9)):
            fp = int(state.trick_first_player[i])
            if fp < 0:
                continue
            row = state.tricks[i]
            for j in range(4):
                c = int(row[j])
                if c < 0:
                    break
                pl[(fp - j) & 3] |= 1 << c

        if nr_tricks < 9:
            first_player = int(state.trick_first_player[nr_tricks])
            if first_player < 0:
                first_player = int(state.player)
            ct = state.current_trick
            t0 = int(ct[0]) if nr_in_trick > 0 else -1
            t1 = int(ct[1]) if nr_in_trick > 1 else -1
            t2 = int(ct[2]) if nr_in_trick > 2 else -1
        else:
            first_player = -1
            t0 = t1 = t2 = -1

        return cls(
            h0=h0, h1=h1, h2=h2, h3=h3,
            trump=int(state.trump),
            declared_trump=int(state.declared_trump),
            player=int(state.player),
            first_player=first_player,
            t0=t0, t1=t1, t2=t2,
            nr_in_trick=nr_in_trick,
            nr_tricks=nr_tricks,
            p0=int(state.points[0]),
            p1=int(state.points[1]),
            played_mask=played_mask,
            pl0=pl[0], pl1=pl[1], pl2=pl[2], pl3=pl[3],
        )

    def copy(self) -> 'FastState':
        return FastState(
            self.h0, self.h1, self.h2, self.h3,
            self.trump, self.declared_trump, self.player, self.first_player,
            self.t0, self.t1, self.t2,
            self.nr_in_trick, self.nr_tricks,
            self.p0, self.p1, self.played_mask,
            self.pl0, self.pl1, self.pl2, self.pl3,
        )

    def hand_of(self, p: int) -> int:
        if p == 0:
            return self.h0
        if p == 1:
            return self.h1
        if p == 2:
            return self.h2
        return self.h3

    def played_of(self, p: int) -> int:
        if p == 0:
            return self.pl0
        if p == 1:
            return self.pl1
        if p == 2:
            return self.pl2
        return self.pl3

    def is_done(self) -> bool:
        return self.nr_tricks == 9

    def valid_cards_mask(self) -> int:
        """Bitmask of valid cards for the current player, matching RuleSchieber.get_valid_cards exactly."""
        p = self.player
        hand = self.h0 if p == 0 else (self.h1 if p == 1 else (self.h2 if p == 2 else self.h3))
        move_nr = self.nr_in_trick
        if move_nr == 0:
            return hand

        lead_suit = self.t0 // 9
        suit_cards = hand & SUIT_MASK[lead_suit]
        trump = self.trump

        if trump >= 4:
            return suit_cards if suit_cards else hand

        trump_cards = hand & SUIT_MASK[trump]
        if lead_suit == trump:
            if trump_cards == 0 or trump_cards == TRUMP_JACK_BIT[trump]:
                return hand
            return trump_cards

        # lead_suit != trump: check if any trump was played by player 1 or 2 in trick
        lowest_trump = -1
        if move_nr > 1:
            t1 = self.t1
            if t1 // 9 == trump:
                lowest_trump = t1
            if move_nr == 3:
                t2 = self.t2
                if t2 // 9 == trump:
                    if lowest_trump < 0 or lowest_trump < t2:
                        lowest_trump = t2

        if lowest_trump < 0:
            if suit_cards:
                return suit_cards | trump_cards
            return hand

        # Somebody played a trump
        if trump_cards == hand:
            return hand
        higher = trump_cards & HIGHER_TRUMP_MASK[lowest_trump]
        if suit_cards:
            return suit_cards | higher
        return hand & ~(trump_cards & LOWER_TRUMP_MASK[lowest_trump])

    def play_card(self, card: int) -> None:
        """Play a valid card and advance state in place."""
        bit = 1 << card
        p = self.player
        if p == 0:
            self.h0 ^= bit
            self.pl0 |= bit
        elif p == 1:
            self.h1 ^= bit
            self.pl1 |= bit
        elif p == 2:
            self.h2 ^= bit
            self.pl2 |= bit
        else:
            self.h3 ^= bit
            self.pl3 |= bit
        self.played_mask |= bit

        n = self.nr_in_trick
        if n == 0:
            self.first_player = p
            self.t0 = card
            self.nr_in_trick = 1
            self.player = (p - 1) & 3
        elif n == 1:
            self.t1 = card
            self.nr_in_trick = 2
            self.player = (p - 1) & 3
        elif n == 2:
            self.t2 = card
            self.nr_in_trick = 3
            self.player = (p - 1) & 3
        else:
            # Trick complete
            c0 = self.t0
            c1 = self.t1
            c2 = self.t2
            c3 = card
            trump = self.trump
            st = STRENGTH[trump][c0 // 9]
            s0 = st[c0]
            s1 = st[c1]
            s2 = st[c2]
            s3 = st[c3]
            best_s = s0
            w = 0
            if s1 > best_s:
                best_s = s1
                w = 1
            if s2 > best_s:
                best_s = s2
                w = 2
            if s3 > best_s:
                w = 3
            winner = (self.first_player - w) & 3
            cv = CARD_POINTS[trump]
            pts = cv[c0] + cv[c1] + cv[c2] + cv[c3]
            nt = self.nr_tricks + 1
            if nt == 9:
                pts += 5
            if winner & 1:
                self.p1 += pts
            else:
                self.p0 += pts
            self.nr_tricks = nt
            self.nr_in_trick = 0
            self.t0 = -1
            self.t1 = -1
            self.t2 = -1
            if nt < 9:
                self.first_player = winner
                self.player = winner
            else:
                self.player = -1
                self.first_player = -1


def fast_random_rollout(state: FastState, rng: random.Random) -> Tuple[int, int]:
    """Play random valid cards until end of round and return (p0, p1)."""
    while state.nr_tricks < 9:
        mask = state.valid_cards_mask()
        # Pick random set bit
        count = mask.bit_count()
        if count == 1:
            card = mask.bit_length() - 1
        else:
            k = rng.randrange(count)
            m = mask
            while k:
                m &= m - 1
                k -= 1
            card = (m & -m).bit_length() - 1
        state.play_card(card)
    return state.p0, state.p1


def fast_heuristic_card(state: FastState) -> int:
    """
    Fast rule-of-thumb card selection on FastState for realistic, low-variance MCTS rollouts.
    Uses only bitmask operations and precomputed tables (~2 microseconds per call).
    """
    mask = state.valid_cards_mask()
    if mask & (mask - 1) == 0:
        return mask.bit_length() - 1

    trump = state.trump
    unseen = ALL_CARDS_MASK ^ state.played_mask
    # Remove own hand from unseen to check if opponents/partner have higher cards
    own_hand = state.hand_of(state.player)
    others_cards = unseen ^ own_hand
    higher_table = HIGHER_SAME_SUIT[trump]
    dc = DISCARD_COST[trump]
    cv = CARD_POINTS[trump]

    if state.nr_in_trick == 0:
        # Leading a trick
        # 1. If our team declared suit trump and others still hold trumps, lead highest trump if it is master
        if trump < 4 and ((state.declared_trump & 1) == (state.player & 1)):
            trump_suit = SUIT_MASK[trump]
            if others_cards & trump_suit:
                own_trumps = mask & trump_suit
                if own_trumps:
                    m = own_trumps
                    best_c = -1
                    best_s = -1
                    st_t = STRENGTH[trump][trump]
                    while m:
                        lsb = m & -m
                        c = lsb.bit_length() - 1
                        m ^= lsb
                        s = st_t[c]
                        if s > best_s:
                            best_s = s
                            best_c = c
                    if (others_cards & higher_table[best_c]) == 0:
                        return best_c

        # 2. Cash a master non-trump card (highest remaining in its suit)
        best_winner = -1
        best_w_pts = -1
        m = mask
        while m:
            lsb = m & -m
            c = lsb.bit_length() - 1
            m ^= lsb
            if (trump >= 4 or (c // 9) != trump) and (others_cards & higher_table[c]) == 0:
                pts = cv[c]
                if pts > best_w_pts:
                    best_w_pts = pts
                    best_winner = c
        if best_winner >= 0:
            return best_winner

        # 3. Otherwise lead lowest-cost card
        best_c = -1
        best_cost = 100000
        m = mask
        while m:
            lsb = m & -m
            c = lsb.bit_length() - 1
            m ^= lsb
            cost = dc[c]
            if cost < best_cost:
                best_cost = cost
                best_c = c
        return best_c

    # Following in a trick
    c0 = state.t0
    lead_suit = c0 // 9
    st = STRENGTH[trump][lead_suit]
    best_s = st[c0]
    win_idx = 0
    win_card = c0
    trick_pts = cv[c0]
    n = state.nr_in_trick
    if n > 1:
        c1 = state.t1
        trick_pts += cv[c1]
        s1 = st[c1]
        if s1 > best_s:
            best_s = s1
            win_idx = 1
            win_card = c1
        if n > 2:
            c2 = state.t2
            trick_pts += cv[c2]
            s2 = st[c2]
            if s2 > best_s:
                best_s = s2
                win_idx = 2
                win_card = c2

    win_player = (state.first_player - win_idx) & 3
    partner_wins = (win_player == (state.player ^ 2))
    is_last = (n == 3)

    if partner_wins:
        # Check if partner's winning card is safe (last to play or highest remaining in its suit)
        if is_last or (others_cards & higher_table[win_card]) == 0:
            ss = SCHMIER_SCORE[trump]
            best_c = -1
            best_sc = -100000
            m = mask
            while m:
                lsb = m & -m
                c = lsb.bit_length() - 1
                m ^= lsb
                sc = ss[c]
                if sc > best_sc:
                    best_sc = sc
                    best_c = c
            return best_c
        # Otherwise discard cheaply
        best_c = -1
        best_cost = 100000
        m = mask
        while m:
            lsb = m & -m
            c = lsb.bit_length() - 1
            m ^= lsb
            cost = dc[c]
            if cost < best_cost:
                best_cost = cost
                best_c = c
        return best_c

    # Opponent is currently winning: find cheapest beating card
    best_beat = -1
    best_beat_cost = 100000
    best_safe_beat = -1
    best_safe_cost = 100000
    m = mask
    while m:
        lsb = m & -m
        c = lsb.bit_length() - 1
        m ^= lsb
        if st[c] > best_s:
            cost = dc[c]
            if cost < best_beat_cost:
                best_beat_cost = cost
                best_beat = c
            if not is_last and (others_cards & higher_table[c]) == 0:
                if cost < best_safe_cost:
                    best_safe_cost = cost
                    best_safe_beat = c

    if is_last:
        if best_beat >= 0:
            # Don't waste Trump Jack/Nine on a trick with < 10 points
            if best_beat_cost < 1200 or (trick_pts + cv[best_beat] >= 10):
                return best_beat
    else:
        if best_safe_beat >= 0:
            return best_safe_beat
        if best_beat >= 0 and trick_pts >= 10 and best_beat_cost < 1000:
            return best_beat

    # Discard cheapest card
    best_c = -1
    best_cost = 100000
    m = mask
    while m:
        lsb = m & -m
        c = lsb.bit_length() - 1
        m ^= lsb
        cost = dc[c]
        if cost < best_cost:
            best_cost = cost
            best_c = c
    return best_c


def fast_heuristic_rollout(state: FastState, rng: random.Random, epsilon: float = 0.15) -> Tuple[int, int]:
    """
    Play out the round using epsilon-greedy fast heuristic moves and return (p0, p1).
    Small epsilon adds diversity while avoiding the huge variance of pure random rollouts.
    """
    while state.nr_tricks < 9:
        if epsilon > 0.0 and rng.random() < epsilon:
            mask = state.valid_cards_mask()
            count = mask.bit_count()
            if count == 1:
                card = mask.bit_length() - 1
            else:
                k = rng.randrange(count)
                m = mask
                while k:
                    m &= m - 1
                    k -= 1
                card = (m & -m).bit_length() - 1
        else:
            card = fast_heuristic_card(state)
        state.play_card(card)
    return state.p0, state.p1


def endgame_alphabeta(
    state: FastState,
    max_team: int,
    alpha: int = 0,
    beta: int = 157,
    tt: Optional[dict] = None,
) -> int:
    """
    Exact alpha-beta minimax solver for a perfect-information FastState with trick-boundary
    transposition table (keyed on remaining hands and leader, independent of past points) and
    strength-based move ordering. Fast enough to solve the last 4 tricks (<= 16 cards) exactly.
    """
    if state.nr_tricks == 9:
        return state.p0 if max_team == 0 else state.p1

    cur = state.p0 if max_team == 0 else state.p1
    rem = 157 - state.p0 - state.p1
    if cur >= beta:
        return cur
    if cur + rem <= alpha:
        return cur + rem

    # Transposition table lookup at trick boundaries (nr_in_trick == 0):
    # remaining optimal points for max_team depend ONLY on (h0, h1, h2, h3, player).
    tt_key = None
    if tt is not None and state.nr_in_trick == 0:
        tt_key = (state.h0, state.h1, state.h2, state.h3, state.player)
        entry = tt.get(tt_key)
        if entry is not None:
            lb, ub = entry
            lb_tot = cur + lb
            ub_tot = cur + ub
            if lb_tot >= beta:
                return lb_tot
            if ub_tot <= alpha:
                return ub_tot
            if lb_tot == ub_tot:
                return lb_tot
            if lb_tot > alpha:
                alpha = lb_tot
            if ub_tot < beta:
                beta = ub_tot

    mask = state.valid_cards_mask()
    maximizing = (state.player & 1) == max_team

    # Single legal move: no branching
    if (mask & (mask - 1)) == 0:
        nxt = state.copy()
        nxt.play_card(mask.bit_length() - 1)
        return endgame_alphabeta(nxt, max_team, alpha, beta, tt)

    # Extract and order legal cards: try strongest cards first for tighter alpha-beta cutoffs
    cards = []
    m = mask
    while m:
        lsb = m & -m
        cards.append(lsb.bit_length() - 1)
        m ^= lsb
    if len(cards) > 1:
        lead_suit = (state.t0 // 9) if state.nr_in_trick > 0 else (state.trump if state.trump < 4 else 0)
        st = STRENGTH[state.trump][lead_suit]
        cards.sort(key=st.__getitem__, reverse=True)

    orig_alpha = alpha
    orig_beta = beta

    if maximizing:
        best = -1
        for c in cards:
            nxt = state.copy()
            nxt.play_card(c)
            val = endgame_alphabeta(nxt, max_team, alpha, beta, tt)
            if val > best:
                best = val
                if best > alpha:
                    alpha = best
                    if alpha >= beta:
                        break
    else:
        best = 158
        for c in cards:
            nxt = state.copy()
            nxt.play_card(c)
            val = endgame_alphabeta(nxt, max_team, alpha, beta, tt)
            if val < best:
                best = val
                if best < beta:
                    beta = best
                    if alpha >= beta:
                        break

    if tt_key is not None:
        fut = best - cur
        prev = tt.get(tt_key)
        lb, ub = prev if prev is not None else (0, rem)
        if best <= orig_alpha:
            if fut < ub:
                ub = fut
        elif best >= orig_beta:
            if fut > lb:
                lb = fut
        else:
            lb = ub = fut
        tt[tt_key] = (lb, ub)

    return best


def endgame_action_values(state: FastState) -> dict:
    """
    Compute the exact minimax points for `state.player`'s team for every valid card in `state`,
    sharing a transposition table across all root actions.
    """
    max_team = state.player & 1
    mask = state.valid_cards_mask()
    tt: dict = {}
    values = {}
    m = mask
    while m:
        lsb = m & -m
        c = lsb.bit_length() - 1
        m ^= lsb
        nxt = state.copy()
        nxt.play_card(c)
        values[c] = endgame_alphabeta(nxt, max_team, 0, 157, tt)
    return values
