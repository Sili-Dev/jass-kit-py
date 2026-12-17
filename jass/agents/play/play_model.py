"""
Pure-NumPy Policy + Value Residual MLP for Jass Schieber card play.

Zero TensorFlow/PyTorch dependency at runtime, ~0.08 ms per forward pass.
Format version 1:
  input_W, input_b: (H, D), (H,)   # D = NR_PLAY_FEATURES (367 in v2/v3; 259 in v1)
  res{k}_W1, res{k}_b1, res{k}_W2, res{k}_b2: (H, H), (H,) for k in 0..nr_blocks-1
  policy_W, policy_b: (36, H), (36,)
  value_W1, value_b1: (VH, H), (VH,)
  value_W2, value_b2: (1, VH), (1,)
"""
import os
from pathlib import Path
from typing import List, Tuple

import numpy as np

from jass.agents.play.features import NR_PLAY_FEATURES, fast_state_to_play_features, obs_to_play_features
from jass.agents.mcts.fast_sim import FastState
from jass.game.game_observation import GameObservation
from jass.game.rule_schieber import RuleSchieber

PLAY_MODEL_PATH_ENV = 'JASS_PLAY_MODEL'
DEFAULT_PLAY_MODEL_PATH = Path(__file__).resolve().parents[3] / 'models' / 'play_pv.npz'
FORMAT_RESMLP = 1

_RULE = RuleSchieber()


def default_play_model_path() -> Path:
    return Path(os.environ.get(PLAY_MODEL_PATH_ENV, DEFAULT_PLAY_MODEL_PATH))


class PlayModel:
    """
    Pure-NumPy residual MLP outputting:
      - policy probabilities over the 36 cards (masked to valid cards)
      - value estimate in [0, 1] (expected final team points / 157)
    """

    def __init__(
        self,
        in_w: np.ndarray,
        in_b: np.ndarray,
        res_blocks: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
        policy_w: np.ndarray,
        policy_b: np.ndarray,
        value_w1: np.ndarray,
        value_b1: np.ndarray,
        value_w2: np.ndarray,
        value_b2: np.ndarray,
    ):
        # Store transposed weights (in, out) as contiguous float32 for fast x @ W_T + b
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
        self.policy_wt = np.ascontiguousarray(policy_w.T, dtype=np.float32)
        self.policy_b = np.ascontiguousarray(policy_b, dtype=np.float32)
        self.value_w1t = np.ascontiguousarray(value_w1.T, dtype=np.float32)
        self.value_b1 = np.ascontiguousarray(value_b1, dtype=np.float32)
        self.value_w2t = np.ascontiguousarray(value_w2.T, dtype=np.float32)
        self.value_b2 = np.ascontiguousarray(value_b2, dtype=np.float32)

    @classmethod
    def load(cls, path=None) -> 'PlayModel':
        path = default_play_model_path() if path is None else path
        with np.load(path) as data:
            version = int(data['format_version'])
            if version != FORMAT_RESMLP:
                raise ValueError(f'Unsupported play model format {version} in {path}')
            nr_blocks = int(data['nr_blocks'])
            blocks = [
                (data[f'res{k}_W1'], data[f'res{k}_b1'], data[f'res{k}_W2'], data[f'res{k}_b2'])
                for k in range(nr_blocks)
            ]
            return cls(
                in_w=data['in_W'],
                in_b=data['in_b'],
                res_blocks=blocks,
                policy_w=data['policy_W'],
                policy_b=data['policy_b'],
                value_w1=data['value_W1'],
                value_b1=data['value_b1'],
                value_w2=data['value_W2'],
                value_b2=data['value_b2'],
            )

    def save(self, path) -> None:
        arrays = {
            'format_version': np.array(FORMAT_RESMLP, dtype=np.int32),
            'nr_blocks': np.array(len(self.res_blocks), dtype=np.int32),
            'in_W': self.in_wt.T.astype(np.float32),
            'in_b': self.in_b.astype(np.float32),
            'policy_W': self.policy_wt.T.astype(np.float32),
            'policy_b': self.policy_b.astype(np.float32),
            'value_W1': self.value_w1t.T.astype(np.float32),
            'value_b1': self.value_b1.astype(np.float32),
            'value_W2': self.value_w2t.T.astype(np.float32),
            'value_b2': self.value_b2.astype(np.float32),
        }
        for k, (w1t, b1, w2t, b2) in enumerate(self.res_blocks):
            arrays[f'res{k}_W1'] = w1t.T.astype(np.float32)
            arrays[f'res{k}_b1'] = b1.astype(np.float32)
            arrays[f'res{k}_W2'] = w2t.T.astype(np.float32)
            arrays[f'res{k}_b2'] = b2.astype(np.float32)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **arrays)

    def forward_raw(self, x: np.ndarray) -> Tuple[np.ndarray, float]:
        """Run forward pass on a single 259-float feature vector; returns (logits[36], value in [0,1])."""
        h = np.maximum(x @ self.in_wt + self.in_b, 0.0)
        for w1t, b1, w2t, b2 in self.res_blocks:
            r = np.maximum(h @ w1t + b1, 0.0)
            h = np.maximum(h + (r @ w2t + b2), 0.0)
        logits = h @ self.policy_wt + self.policy_b
        vh = np.maximum(h @ self.value_w1t + self.value_b1, 0.0)
        v_logit = float((vh @ self.value_w2t + self.value_b2)[0])
        val = 1.0 / (1.0 + np.exp(-np.clip(v_logit, -20.0, 20.0)))
        return logits, float(val)

    def predict_values_batch(self, X: np.ndarray) -> np.ndarray:
        """Vectorized value-head forward pass on a batch (N, NR_PLAY_FEATURES); returns values in [0, 1]."""
        h = np.maximum(X @ self.in_wt + self.in_b, 0.0)
        for w1t, b1, w2t, b2 in self.res_blocks:
            r = np.maximum(h @ w1t + b1, 0.0)
            h = np.maximum(h + (r @ w2t + b2), 0.0)
        vh = np.maximum(h @ self.value_w1t + self.value_b1, 0.0)
        v_logits = (vh @ self.value_w2t + self.value_b2).reshape(-1)
        return 1.0 / (1.0 + np.exp(-np.clip(v_logits, -20.0, 20.0)))

    def predict_obs(self, obs: GameObservation) -> Tuple[np.ndarray, float]:
        """Returns (valid-masked policy probs [36], value in [0, 1]) from GameObservation."""
        valid = _RULE.get_valid_cards_from_obs(obs)
        x = obs_to_play_features(obs, valid_mask=valid)
        logits, val = self.forward_raw(x)
        masked = np.where(valid > 0, logits, -1e9)
        m = masked.max()
        exp = np.where(valid > 0, np.exp(masked - m), 0.0)
        s = exp.sum()
        probs = exp / s if s > 0 else valid / valid.sum()
        return probs, val

    def predict_fast_state(
        self,
        state: FastState,
        voids_mask: int = 0,
        forehand_declared: float = 1.0,
    ) -> Tuple[np.ndarray, float]:
        """Returns (valid-masked policy probs [36], value in [0, 1]) from FastState."""
        x = fast_state_to_play_features(state, voids_mask=voids_mask, forehand_declared=forehand_declared)
        logits, val = self.forward_raw(x)
        valid = x[36:72]
        masked = np.where(valid > 0.5, logits, -1e9)
        m = masked.max()
        exp = np.where(valid > 0.5, np.exp(masked - m), 0.0)
        s = exp.sum()
        probs = exp / s if s > 0 else valid / valid.sum()
        return probs, val

    def action_play_card(self, obs: GameObservation) -> int:
        probs, _ = self.predict_obs(obs)
        return int(np.argmax(probs))
