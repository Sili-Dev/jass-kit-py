"""
Value-Network-Guided Trump Selection for Jass Schieber.

Uses the trained PlayModel's Value head V_theta at trick 0 to directly estimate expected team
points for every candidate trump (0..5) and PUSH (when forehand):

- Forehand (can push):
  - For declaring trump t in 0..5, the trick-0 state from forehand's perspective is 100% known
    (own hand, trump=t, declared_trump=self, forehand_declared=1), evaluated in 1 batch of 6 rows.
  - For PUSH, partner will choose trump t' from their 9-card hand, and forehand still leads trick 0
    (own hand, trump=t', declared_trump=partner, forehand_declared=0). We estimate P(partner picks t')
    by sampling K partner hands from the 27 unseen cards and querying a partner trump model
    (models/trump_nn.npz) in one vectorized batch (~1 ms total).

- Rearhand (partner pushed, must choose 0..5):
  - Partner (forehand) leads trick 0. We sample K partner hands from the 27 unseen cards, weight them
    by P(PUSH | partner_hand) under the belief trump model, and evaluate V_theta from partner's
    perspective across all 6 trumps in one vectorized batch (~8 ms total). Since partner is on our
    team, V_theta directly predicts our team's expected points.
"""
import random
from typing import Optional

import numpy as np

from jass.agents.agent_rule_based_schieber import evaluate_trumps
from jass.agents.mcts.fast_sim import ALL_CARDS_MASK, SUIT_MASK, mask_to_cards, one_hot_to_mask
from jass.agents.play.features import NR_PLAY_FEATURES
from jass.agents.play.play_model import PlayModel
from jass.agents.trump.features import FOREHAND_INDEX, NR_FEATURES, PUSH_CLASS, encode_hands
from jass.agents.trump.trump_model import TrumpModel
from jass.game.const import PUSH
from jass.game.game_observation import GameObservation


def _trick0_features_batch(
    lead_hands_one_hot: np.ndarray,
    trumps: np.ndarray,
    declared_rel: int,
    forehand_declared: float,
) -> np.ndarray:
    """
    Build a batch of (N, 367) trick-0 PlayModel features for a leading player at trick 0
    (nr_tricks=0, nr_in_trick=0, no cards played yet, valid_cards == hand).
    """
    n = len(lead_hands_one_hot)
    X = np.zeros((n, NR_PLAY_FEATURES), dtype=np.float32)
    # Own hand [0:36] and valid cards [36:72] (all 9 cards are valid when leading trick 0)
    X[:, 0:36] = lead_hands_one_hot
    X[:, 36:72] = lead_hands_one_hot
    # Trump one-hot [336:342]
    X[np.arange(n), 336 + trumps] = 1.0
    # Who declared trump relative to leading player [342:346]
    X[:, 342 + declared_rel] = 1.0
    # Position in current trick == 0 -> [346] = 1.0
    X[:, 346] = 1.0
    # forehand_declared flag [358]
    X[:, 358] = forehand_declared
    # Suit counts [359:363] and unseen suit counts [363:367]
    by_suit = lead_hands_one_hot.reshape(n, 4, 9).sum(axis=2)
    X[:, 359:363] = by_suit / 9.0
    X[:, 363:367] = (9.0 - by_suit) / 9.0
    return X


class ValueTrumpSelector:
    """
    Selects trump (or PUSH when forehand) by maximizing expected team points predicted by
    PlayModel's Value head V_theta at trick 0.
    """

    def __init__(
        self,
        play_model: PlayModel,
        partner_trump_model: Optional[TrumpModel] = None,
        samples: int = 128,
        push_bias: float = 0.0,
        seed: Optional[int] = None,
    ):
        self._play_model = play_model
        self._partner_trump_model = partner_trump_model
        self._samples = samples
        self._push_bias = push_bias
        self._rng = random.Random(seed)

    def _sample_partner_hands(self, own_hand: np.ndarray, k: int) -> np.ndarray:
        """Sample k random 9-card partner hands (one-hot, shape (k, 36)) from the 27 unseen cards."""
        own_mask = one_hot_to_mask(own_hand)
        unseen = mask_to_cards(ALL_CARDS_MASK ^ own_mask)
        hands = np.zeros((k, 36), dtype=np.float32)
        rng = self._rng
        for i in range(k):
            chosen = rng.sample(unseen, 9)
            hands[i, chosen] = 1.0
        return hands

    def action_trump(self, obs: GameObservation) -> int:
        own_hand = np.asarray(obs.hand, dtype=np.float32)
        can_push = (obs.forehand == -1)

        if can_push:
            # 1. Exact trick-0 expected value for declaring each trump t in 0..5 ourselves
            own_batch = np.repeat(own_hand[None, :], 6, axis=0)
            trumps = np.arange(6, dtype=np.int64)
            X_self = _trick0_features_batch(own_batch, trumps, declared_rel=0, forehand_declared=1.0)
            X_partner_decl = _trick0_features_batch(own_batch, trumps, declared_rel=2, forehand_declared=0.0)
            vals = self._play_model.predict_values_batch(np.concatenate([X_self, X_partner_decl], axis=0))
            v_self = vals[:6]
            v_after_push = vals[6:]

            # 2. Estimate distribution of partner's trump choice after we PUSH
            k = self._samples
            partner_hands = self._sample_partner_hands(own_hand, k)
            if self._partner_trump_model is not None:
                cards_batch = np.zeros((k, NR_FEATURES), dtype=np.float32)
                cards_batch[:, :36] = partner_hands
                cards_batch[:, FOREHAND_INDEX] = 0.0  # partner cannot push back
                feats = encode_hands(cards_batch, self._partner_trump_model.feature_set)
                logits = self._partner_trump_model.logits(feats)[:, :6]
                partner_choices = np.argmax(logits, axis=1)
            else:
                partner_choices = np.array(
                    [int(np.argmax(evaluate_trumps(partner_hands[i]))) for i in range(k)],
                    dtype=np.int64,
                )

            v_push = float(v_after_push[partner_choices].mean()) + self._push_bias
            best_t = int(np.argmax(v_self))
            if v_push > float(v_self[best_t]):
                return PUSH
            return best_t

        # Rearhand (partner pushed to us): score all 6 trumps for our own hand
        own_batch = np.repeat(own_hand[None, :], 6, axis=0)
        trumps = np.arange(6, dtype=np.int64)
        X_self = _trick0_features_batch(own_batch, trumps, declared_rel=0, forehand_declared=1.0)
        v_self = self._play_model.predict_values_batch(X_self)
        return int(np.argmax(v_self))
