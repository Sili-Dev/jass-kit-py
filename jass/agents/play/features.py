"""
Feature encoding for Jass Schieber card play, shared by supervised training and runtime agents.

All features are computed purely from observable information (GameObservation or a player's view
of a FastState), so the policy & value network is strictly legal (no cheating).

Feature vector layout (NR_PLAY_FEATURES = 259 floats):
  [0:36]     own hand (one-hot)
  [36:72]    valid cards to play (one-hot)
  [72:108]   cards played in previous tricks (one-hot)
  [108:144]  current trick card 0 / lead card (one-hot, zeros if leading)
  [144:180]  current trick card 1 (one-hot, zeros if <2 cards)
  [180:216]  current trick card 2 (one-hot, zeros if <3 cards)
  [216:228]  known voids of (left, partner, right) x 4 suits (12 flags)
  [228:234]  trump mode one-hot (6: D, H, S, C, Obe, Une)
  [234:238]  who declared trump relative to player (4: self, left, partner, right)
  [238:242]  position in current trick one-hot (4: 0, 1, 2, 3)
  [242:246]  current trick winner relative to player (4: self, left, partner, right; zeros if leading)
  [246:251]  scalars: nr_tricks/8, own_points/157, opp_points/157, trick_points/50, forehand_declared
  [251:255]  own suit lengths / 9 (4)
  [255:259]  unseen cards per suit / 9 (4)
"""
import numpy as np

from jass.agents.mcts.fast_sim import (
    ALL_CARDS_MASK,
    CARD_POINTS,
    CARD_SUIT,
    STRENGTH,
    SUIT_MASK,
    FastState,
)
from jass.agents.mcts.sampling import known_voids
from jass.game.game_observation import GameObservation
from jass.game.rule_schieber import RuleSchieber

NR_PLAY_FEATURES = 259
_RULE = RuleSchieber()


def _relative_slot(target: int, player: int) -> int:
    """
    Map target player to relative seat from `player`'s perspective (counterclockwise play order):
      0 = self
      1 = next player (right/left opponent)
      2 = partner
      3 = previous player (other opponent)
    """
    return (player - target) & 3


def obs_to_play_features(obs: GameObservation, valid_mask: np.ndarray = None) -> np.ndarray:
    """Extract the 259-float feature vector from a GameObservation."""
    x = np.zeros(NR_PLAY_FEATURES, dtype=np.float32)

    player = int(obs.player)
    trump = int(obs.trump)
    nr_tricks = int(obs.nr_tricks)
    nr_in_trick = int(obs.nr_cards_in_trick)

    # Own hand
    x[0:36] = obs.hand

    # Valid cards
    if valid_mask is None:
        valid_mask = _RULE.get_valid_cards_from_obs(obs)
    x[36:72] = valid_mask

    # Cards played in previous completed tricks
    played_prev_mask = 0
    for i in range(nr_tricks):
        row = obs.tricks[i]
        for j in range(4):
            c = int(row[j])
            if c >= 0:
                x[72 + c] = 1.0
                played_prev_mask |= 1 << c

    # Current trick cards and winner
    trick_pts = 0
    played_cur_mask = 0
    if nr_in_trick > 0:
        ct = obs.current_trick
        c0 = int(ct[0])
        x[108 + c0] = 1.0
        played_cur_mask |= 1 << c0
        cv = CARD_POINTS[trump]
        st = STRENGTH[trump][c0 // 9]
        best_s = st[c0]
        win_idx = 0
        trick_pts = cv[c0]

        if nr_in_trick > 1:
            c1 = int(ct[1])
            x[144 + c1] = 1.0
            played_cur_mask |= 1 << c1
            trick_pts += cv[c1]
            s1 = st[c1]
            if s1 > best_s:
                best_s = s1
                win_idx = 1
        if nr_in_trick > 2:
            c2 = int(ct[2])
            x[180 + c2] = 1.0
            played_cur_mask |= 1 << c2
            trick_pts += cv[c2]
            s2 = st[c2]
            if s2 > best_s:
                best_s = s2
                win_idx = 2

        fp = int(obs.trick_first_player[nr_tricks])
        win_player = (fp - win_idx) & 3
        x[242 + _relative_slot(win_player, player)] = 1.0

    # Known voids for relative players 1, 2, 3
    voids = known_voids(obs)
    for rel in range(1, 4):
        p = (player - rel) & 3
        base = 216 + (rel - 1) * 4
        for s in range(4):
            if voids[p, s]:
                x[base + s] = 1.0

    # Trump one-hot
    if 0 <= trump < 6:
        x[228 + trump] = 1.0

    # Who declared trump (relative)
    if obs.declared_trump >= 0:
        x[234 + _relative_slot(int(obs.declared_trump), player)] = 1.0

    # Position in current trick
    x[238 + nr_in_trick] = 1.0

    # Scalars
    own_team = player & 1
    x[246] = nr_tricks / 8.0
    x[247] = obs.points[own_team] / 157.0
    x[248] = obs.points[1 - own_team] / 157.0
    x[249] = trick_pts / 50.0
    x[250] = 1.0 if obs.forehand == 1 else 0.0

    # Own suit counts & unseen suit counts
    own_mask = 0
    for c in np.flatnonzero(obs.hand):
        own_mask |= 1 << int(c)
    unseen_mask = ALL_CARDS_MASK ^ played_prev_mask ^ played_cur_mask ^ own_mask
    for s in range(4):
        sm = SUIT_MASK[s]
        x[251 + s] = (own_mask & sm).bit_count() / 9.0
        x[255 + s] = (unseen_mask & sm).bit_count() / 9.0

    return x


def fast_state_to_play_features(
    state: FastState,
    voids_mask: int = 0,
    forehand_declared: float = 1.0,
) -> np.ndarray:
    """
    Fast extraction of the exact same 259-float feature vector directly from a FastState
    (for evaluating leaf nodes inside MCTS / ISMCTS without building a GameObservation).

    `voids_mask` is an optional 16-bit int where bit `(p * 4 + s)` is 1 if player p is known void in suit s.
    """
    x = np.zeros(NR_PLAY_FEATURES, dtype=np.float32)

    player = state.player
    trump = state.trump
    nr_tricks = state.nr_tricks
    nr_in_trick = state.nr_in_trick

    # Own hand
    own_mask = state.hand_of(player)
    m = own_mask
    while m:
        lsb = m & -m
        x[lsb.bit_length() - 1] = 1.0
        m ^= lsb

    # Valid cards
    valid_mask = state.valid_cards_mask()
    m = valid_mask
    while m:
        lsb = m & -m
        x[36 + lsb.bit_length() - 1] = 1.0
        m ^= lsb

    # Current trick cards
    played_cur_mask = 0
    trick_pts = 0
    if nr_in_trick > 0:
        c0 = state.t0
        x[108 + c0] = 1.0
        played_cur_mask |= 1 << c0
        cv = CARD_POINTS[trump]
        st = STRENGTH[trump][c0 // 9]
        best_s = st[c0]
        win_idx = 0
        trick_pts = cv[c0]
        if nr_in_trick > 1:
            c1 = state.t1
            x[144 + c1] = 1.0
            played_cur_mask |= 1 << c1
            trick_pts += cv[c1]
            s1 = st[c1]
            if s1 > best_s:
                best_s = s1
                win_idx = 1
        if nr_in_trick > 2:
            c2 = state.t2
            x[180 + c2] = 1.0
            played_cur_mask |= 1 << c2
            trick_pts += cv[c2]
            s2 = st[c2]
            if s2 > best_s:
                best_s = s2
                win_idx = 2
        win_player = (state.first_player - win_idx) & 3
        x[242 + ((player - win_player) & 3)] = 1.0

    # Cards played in previous tricks
    played_prev_mask = state.played_mask ^ played_cur_mask
    m = played_prev_mask
    while m:
        lsb = m & -m
        x[72 + lsb.bit_length() - 1] = 1.0
        m ^= lsb

    # Known voids
    if voids_mask:
        for rel in range(1, 4):
            p = (player - rel) & 3
            pv = (voids_mask >> (p * 4)) & 0xF
            if pv:
                base = 216 + (rel - 1) * 4
                for s in range(4):
                    if pv & (1 << s):
                        x[base + s] = 1.0

    # Trump one-hot
    x[228 + trump] = 1.0

    # Declared trump relative
    if state.declared_trump >= 0:
        x[234 + ((player - state.declared_trump) & 3)] = 1.0

    # Position in trick
    x[238 + nr_in_trick] = 1.0

    # Scalars
    own_team = player & 1
    own_pts = state.p1 if own_team else state.p0
    opp_pts = state.p0 if own_team else state.p1
    x[246] = nr_tricks / 8.0
    x[247] = own_pts / 157.0
    x[248] = opp_pts / 157.0
    x[249] = trick_pts / 50.0
    x[250] = forehand_declared

    # Suit counts
    unseen_mask = ALL_CARDS_MASK ^ state.played_mask ^ own_mask
    for s in range(4):
        sm = SUIT_MASK[s]
        x[251 + s] = (own_mask & sm).bit_count() / 9.0
        x[255 + s] = (unseen_mask & sm).bit_count() / 9.0

    return x
