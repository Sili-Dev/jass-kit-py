"""
Pure-NumPy Card-Location Belief Network for Jass Schieber.

Given the 367-float observable feature vector of the current player, predicts for every card c in 0..35
the probability distribution over which of the 3 hidden relative players holds it:
  index 0 -> relative player 1: (player - 1) & 3 (next player)
  index 1 -> relative player 2: (player - 2) & 3 (partner)
  index 2 -> relative player 3: (player - 3) & 3 (previous player)

Trained on completed Swisslos games in Data/games/ where all 4 hands are known, using 24x suit-permutation
augmentation. Runs in ~0.1 ms in pure NumPy (zero PyTorch/TensorFlow at runtime).
"""
import os
from pathlib import Path
from typing import List, Tuple

import numpy as np

from jass.agents.play.features import obs_to_play_features
from jass.game.game_observation import GameObservation

BELIEF_NET_PATH_ENV = 'JASS_CARD_BELIEF_MODEL'
DEFAULT_BELIEF_NET_PATH = Path(__file__).resolve().parents[3] / 'models' / 'belief.npz'
FORMAT_BELIEF_RESMLP = 1


def default_card_belief_model_path() -> Path:
    return Path(os.environ.get(BELIEF_NET_PATH_ENV, DEFAULT_BELIEF_NET_PATH))


class BeliefModel:
    """
    Pure-NumPy residual MLP outputting (36, 3) card-location probabilities for the 3 hidden players.
    """

    def __init__(
        self,
        in_w: np.ndarray,
        in_b: np.ndarray,
        res_blocks: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
        out_w: np.ndarray,
        out_b: np.ndarray,
    ):
        self.in_wt = np.ascontiguousarray(in_w.T, dtype=np.float32)
        self.in_b = np.ascontiguousarray(in_b, dtype=np.float32)
        self.res_blocks = [
            (
                np.ascontiguousarray(w1.T, dtype=np.float32),
                np.ascontiguousarray(b1, dtype=np.float32),
                np.ascontiguousarray(w2.T, dtype=np.float32),
                np.ascontiguousarray(b2, dtype=np.float32),
            )
            for (w1, b1, w2, b2) in res_blocks
        ]
        self.out_wt = np.ascontiguousarray(out_w.T, dtype=np.float32)
        self.out_b = np.ascontiguousarray(out_b, dtype=np.float32)

    @classmethod
    def load(cls, path=None) -> 'BeliefModel':
        path = default_card_belief_model_path() if path is None else path
        with np.load(path) as data:
            version = int(data['format_version'])
            if version != FORMAT_BELIEF_RESMLP:
                raise ValueError(f'Unsupported belief model format {version} in {path}')
            nr_blocks = int(data['nr_blocks'])
            blocks = [
                (data[f'res{k}_W1'], data[f'res{k}_b1'], data[f'res{k}_W2'], data[f'res{k}_b2'])
                for k in range(nr_blocks)
            ]
            return cls(
                in_w=data['in_W'],
                in_b=data['in_b'],
                res_blocks=blocks,
                out_w=data['out_W'],
                out_b=data['out_b'],
            )

    def save(self, path) -> None:
        arrays = {
            'format_version': np.array(FORMAT_BELIEF_RESMLP, dtype=np.int32),
            'nr_blocks': np.array(len(self.res_blocks), dtype=np.int32),
            'in_W': self.in_wt.T.astype(np.float32),
            'in_b': self.in_b.astype(np.float32),
            'out_W': self.out_wt.T.astype(np.float32),
            'out_b': self.out_b.astype(np.float32),
        }
        for k, (w1t, b1, w2t, b2) in enumerate(self.res_blocks):
            arrays[f'res{k}_W1'] = w1t.T.astype(np.float32)
            arrays[f'res{k}_b1'] = b1.astype(np.float32)
            arrays[f'res{k}_W2'] = w2t.T.astype(np.float32)
            arrays[f'res{k}_b2'] = b2.astype(np.float32)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **arrays)

    def predict_features(self, x: np.ndarray) -> np.ndarray:
        """Run forward pass on a single 367-float vector; returns (36, 3) probabilities for rel players 1, 2, 3."""
        h = np.maximum(x @ self.in_wt + self.in_b, 0.0)
        for w1t, b1, w2t, b2 in self.res_blocks:
            r = np.maximum(h @ w1t + b1, 0.0)
            h = np.maximum(h + (r @ w2t + b2), 0.0)
        logits = (h @ self.out_wt + self.out_b).reshape(36, 3)
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        return exp / exp.sum(axis=1, keepdims=True)

    def predict_obs(self, obs: GameObservation) -> np.ndarray:
        """
        Returns (4, 36) probability matrix indexed by absolute player [0..3] and card [0..35],
        with row `obs.player` set to 0.
        """
        x = obs_to_play_features(obs)
        probs_rel = self.predict_features(x)  # (36, 3) for rel=1,2,3
        player = int(obs.player)
        probs_abs = np.zeros((4, 36), dtype=np.float32)
        for rel in (1, 2, 3):
            p_abs = (player - rel) & 3
            probs_abs[p_abs] = probs_rel[:, rel - 1]
        return probs_abs
