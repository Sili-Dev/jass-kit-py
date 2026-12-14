"""
Feature encoding for Jass Schieber card play, shared by supervised training and runtime agents.

All features are computed purely from observable information (GameObservation or a player's view
of a FastState), so the policy & value network is strictly legal (no cheating).

Feature vector layout (NR_PLAY_FEATURES = 367 floats):
  [0:36]     own hand (one-hot)
  [36:72]    valid cards to play (one-hot)
  [72:108]   cards played by self (rel 0) in previous tricks (one-hot)
  [108:144]  cards played by next player (rel 1) in previous tricks (one-hot)
  [144:180]  cards played by partner (rel 2) in previous tricks (one-hot)
  [180:216]  cards played by prev player (rel 3) in previous tricks (one-hot)
  [216:252]  current trick card 0 / lead card (one-hot, zeros if leading)
  [252:288]  current trick card 1 (one-hot, zeros if <2 cards)
  [288:324]  current trick card 2 (one-hot, zeros if <3 cards)
  [324:336]  known voids of (rel 1, rel 2, rel 3) x 4 suits (12 flags)
  [336:342]  trump mode one-hot (6: D, H, S, C, Obe, Une)
  [342:346]  who declared trump relative to player (4: self, rel 1, partner, rel 3)
  [346:350]  position in current trick one-hot (4: 0, 1, 2, 3)
  [350:354]  current trick winner relative to player (4: self, rel 1, partner, rel 3; zeros if leading)
  [354:359]  scalars: nr_tricks/8, own_points/157, opp_points/157, trick_points/50, forehand_declared
  [359:363]  own suit lengths / 9 (4)
  [363:367]  unseen cards per suit / 9 (4)
"""
import itertools
from typing import Tuple

import numpy as np

from jass.agents.mcts.fast_sim import (
    ALL_CARDS_MASK,
    CARD_POINTS,
    STRENGTH,
    SUIT_MASK,
    FastState,
)
from jass.agents.mcts.sampling import known_voids
from jass.game.game_observation import GameObservation
from jass.game.rule_schieber import RuleSchieber

NR_PLAY_FEATURES = 367
_RULE = RuleSchieber()

# Precomputed index maps for all 24 exact suit permutations (S_4) on the 367-dim feature vector
# and on the 36 card indices.
ALL_SUIT_PERMS = list(itertools.permutations(range(4)))


def _build_perm_tables():
    feat_perms = np.empty((24, NR_PLAY_FEATURES), dtype=np.int64)
    card_perms = np.empty((24, 36), dtype=np.int64)
    for k, perm in enumerate(ALL_SUIT_PERMS):
        # perm[new_suit] = old_suit -> inv_perm[old_suit] = new_suit
        inv = [0] * 4
        for new_s, old_s in enumerate(perm):
            inv[old_s] = new_s

        idx = np.arange(NR_PLAY_FEATURES, dtype=np.int64)
        # 9 blocks of 36 cards at offsets 0, 36, 72, ..., 288
        for base in range(0, 324, 36):
            for new_s in range(4):
                old_s = perm[new_s]
                idx[base + new_s * 9: base + (new_s + 1) * 9] = np.arange(
                    base + old_s * 9, base + (old_s + 1) * 9
                )
        # 3 void blocks of 4 suits at 324, 328, 332
        for base in (324, 328, 332):
            for new_s in range(4):
                idx[base + new_s] = base + perm[new_s]
        # Trump suit one-hot [336:340] (Obe=340, Une=341 stay fixed)
        for new_s in range(4):
            idx[336 + new_s] = 336 + perm[new_s]
        # Own suit lengths [359:363] and unseen suit lengths [363:367]
        for base in (359, 363):
            for new_s in range(4):
                idx[base + new_s] = base + perm[new_s]

        feat_perms[k] = idx
        # Map old card index -> new card index
        for old_c in range(36):
            old_s, off = divmod(old_c, 9)
            card_perms[k, old_c] = inv[old_s] * 9 + off
    return feat_perms, card_perms


SUIT_FEAT_PERMS, SUIT_CARD_PERMS = _build_perm_tables()


def permute_suits_batch(
    X: np.ndarray,
    y_card: np.ndarray,
    perm_idx: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply exact suit permutation perm_idx (0..23) to a batch (X, y_card)."""
    if perm_idx == 0:
        return X, y_card
    return X[:, SUIT_FEAT_PERMS[perm_idx]], SUIT_CARD_PERMS[perm_idx, y_card]


def _relative_slot(target: int, player: int) -> int:
    """
    Map target player to relative seat from `player`'s perspective (counterclockwise play order):
      0 = self
      1 = next player
      2 = partner
      3 = previous player
    """
    return (player - target) & 3


def obs_to_play_features(obs: GameObservation, valid_mask: np.ndarray = None) -> np.ndarray:
    """Extract the 367-float feature vector from a GameObservation."""
    x = np.zeros(NR_PLAY_FEATURES, dtype=np.float32)

    player = int(obs.player)
    trump = int(obs.trump)
    nr_tricks = int(obs.nr_tricks)
    nr_in_trick = int(obs.nr_cards_in_trick)

    # Own hand [0:36]
    x[0:36] = obs.hand

    # Valid cards [36:72]
    if valid_mask is None:
        valid_mask = _RULE.get_valid_cards_from_obs(obs)
    x[36:72] = valid_mask

    # Cards played in previous completed tricks, per relative player [72:216]
    played_prev_mask = 0
    for i in range(nr_tricks):
        fp = int(obs.trick_first_player[i])
        row = obs.tricks[i]
        for j in range(4):
            c = int(row[j])
            if c >= 0:
                p = (fp - j) & 3
                rel = (player - p) & 3
                x[72 + rel * 36 + c] = 1.0
                played_prev_mask |= 1 << c

    # Current trick cards [216:324] and winner [350:354]
    trick_pts = 0
    played_cur_mask = 0
    if nr_in_trick > 0:
        ct = obs.current_trick
        c0 = int(ct[0])
        x[216 + c0] = 1.0
        played_cur_mask |= 1 << c0
        cv = CARD_POINTS[trump]
        st = STRENGTH[trump][c0 // 9]
        best_s = st[c0]
        win_idx = 0
        trick_pts = cv[c0]

        if nr_in_trick > 1:
            c1 = int(ct[1])
            x[252 + c1] = 1.0
            played_cur_mask |= 1 << c1
            trick_pts += cv[c1]
            s1 = st[c1]
            if s1 > best_s:
                best_s = s1
                win_idx = 1
        if nr_in_trick > 2:
            c2 = int(ct[2])
            x[288 + c2] = 1.0
            played_cur_mask |= 1 << c2
            trick_pts += cv[c2]
            s2 = st[c2]
            if s2 > best_s:
                best_s = s2
                win_idx = 2

        fp = int(obs.trick_first_player[nr_tricks])
        win_player = (fp - win_idx) & 3
        x[350 + _relative_slot(win_player, player)] = 1.0

    # Known voids for relative players 1, 2, 3 [324:336]
    voids = known_voids(obs)
    for rel in range(1, 4):
        p = (player - rel) & 3
        base = 324 + (rel - 1) * 4
        for s in range(4):
            if voids[p, s]:
                x[base + s] = 1.0

    # Trump one-hot [336:342]
    if 0 <= trump < 6:
        x[336 + trump] = 1.0

    # Who declared trump (relative) [342:346]
    if obs.declared_trump >= 0:
        x[342 + _relative_slot(int(obs.declared_trump), player)] = 1.0

    # Position in current trick [346:350]
    x[346 + nr_in_trick] = 1.0

    # Scalars [354:359]
    own_team = player & 1
    x[354] = nr_tricks / 8.0
    x[355] = obs.points[own_team] / 157.0
    x[356] = obs.points[1 - own_team] / 157.0
    x[357] = trick_pts / 50.0
    x[358] = 1.0 if obs.forehand == 1 else 0.0

    # Own suit counts [359:363] & unseen suit counts [363:367]
    own_mask = 0
    for c in np.flatnonzero(obs.hand):
        own_mask |= 1 << int(c)
    unseen_mask = ALL_CARDS_MASK ^ played_prev_mask ^ played_cur_mask ^ own_mask
    for s in range(4):
        sm = SUIT_MASK[s]
        x[359 + s] = (own_mask & sm).bit_count() / 9.0
        x[363 + s] = (unseen_mask & sm).bit_count() / 9.0

    return x


def fast_state_to_play_features(
    state: FastState,
    voids_mask: int = 0,
    forehand_declared: float = 1.0,
) -> np.ndarray:
    """
    Fast extraction of the exact same 367-float feature vector directly from a FastState
    (for evaluating leaf nodes inside MCTS / ISMCTS without building a GameObservation).
    """
    x = np.zeros(NR_PLAY_FEATURES, dtype=np.float32)

    player = state.player
    trump = state.trump
    nr_tricks = state.nr_tricks
    nr_in_trick = state.nr_in_trick

    # Own hand [0:36]
    own_mask = state.hand_of(player)
    m = own_mask
    while m:
        lsb = m & -m
        x[lsb.bit_length() - 1] = 1.0
        m ^= lsb

    # Valid cards [36:72]
    valid_mask = state.valid_cards_mask()
    m = valid_mask
    while m:
        lsb = m & -m
        x[36 + lsb.bit_length() - 1] = 1.0
        m ^= lsb

    # Current trick cards [216:324] and winner [350:354]
    played_cur_mask = 0
    trick_pts = 0
    if nr_in_trick > 0:
        c0 = state.t0
        x[216 + c0] = 1.0
        played_cur_mask |= 1 << c0
        cv = CARD_POINTS[trump]
        st = STRENGTH[trump][c0 // 9]
        best_s = st[c0]
        win_idx = 0
        trick_pts = cv[c0]
        if nr_in_trick > 1:
            c1 = state.t1
            x[252 + c1] = 1.0
            played_cur_mask |= 1 << c1
            trick_pts += cv[c1]
            s1 = st[c1]
            if s1 > best_s:
                best_s = s1
                win_idx = 1
        if nr_in_trick > 2:
            c2 = state.t2
            x[288 + c2] = 1.0
            played_cur_mask |= 1 << c2
            trick_pts += cv[c2]
            s2 = st[c2]
            if s2 > best_s:
                best_s = s2
                win_idx = 2
        win_player = (state.first_player - win_idx) & 3
        x[350 + ((player - win_player) & 3)] = 1.0

    # Cards played in previous tricks, per relative player [72:216]
    not_cur = ~played_cur_mask
    for rel in range(4):
        p = (player - rel) & 3
        pm = state.played_of(p) & not_cur
        base = 72 + rel * 36
        while pm:
            lsb = pm & -pm
            x[base + lsb.bit_length() - 1] = 1.0
            pm ^= lsb

    # Known voids [324:336]
    if voids_mask:
        for rel in range(1, 4):
            p = (player - rel) & 3
            pv = (voids_mask >> (p * 4)) & 0xF
            if pv:
                base = 324 + (rel - 1) * 4
                for s in range(4):
                    if pv & (1 << s):
                        x[base + s] = 1.0

    # Trump one-hot [336:342]
    x[336 + trump] = 1.0

    # Declared trump relative [342:346]
    if state.declared_trump >= 0:
        x[342 + ((player - state.declared_trump) & 3)] = 1.0

    # Position in trick [346:350]
    x[346 + nr_in_trick] = 1.0

    # Scalars [354:359]
    own_team = player & 1
    own_pts = state.p1 if own_team else state.p0
    opp_pts = state.p0 if own_team else state.p1
    x[354] = nr_tricks / 8.0
    x[355] = own_pts / 157.0
    x[356] = opp_pts / 157.0
    x[357] = trick_pts / 50.0
    x[358] = forehand_declared

    # Suit counts [359:367]
    unseen_mask = ALL_CARDS_MASK ^ state.played_mask ^ own_mask
    for s in range(4):
        sm = SUIT_MASK[s]
        x[359 + s] = (own_mask & sm).bit_count() / 9.0
        x[363 + s] = (unseen_mask & sm).bit_count() / 9.0

    return x
