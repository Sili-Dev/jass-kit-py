"""
Train a dual-head Policy + Value Residual MLP for Jass Schieber card play from Swisslos game logs
(Exercises 11 & 12) and export pure-NumPy weights to models/play_pv.npz.

Usage:
    python -m jass.train.play.train_play --games-dir Data/games --stats Data/stat/player_all_stat.json \
        --max-samples 600000 --epochs 15 --out models/play_pv.npz
"""
import argparse
import gzip
import json
import time
from pathlib import Path
from typing import List, Set, Tuple

import numpy as np

from jass.agents.mcts.fast_sim import CARD_SUIT, FastState
from jass.agents.play.features import NR_PLAY_FEATURES, fast_state_to_play_features, permute_suits_batch
from jass.agents.play.play_model import PlayModel
from jass.game.const import card_ids


def load_strong_players(stats_path: Path, min_mean: float = 79.5, min_games: int = 500) -> Set[int]:
    with open(stats_path, 'r') as f:
        stats = json.load(f)
    strong = {
        int(entry['id'])
        for entry in stats
        if int(entry['id']) != 0 and float(entry['mean']) >= min_mean and int(entry['nr']) >= min_games
    }
    return strong


def extract_dataset(
    games_dir: Path,
    strong_players: Set[int],
    max_samples: int = 500000,
    max_files: int = 10,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Stream Swisslos .txt.gz game files and extract (X, y_card, y_value) for non-trivial
    decisions made by strong players.
    """
    files = sorted(games_dir.glob('jass_game_*.txt.gz'))[:max_files]
    X_list: List[np.ndarray] = []
    y_card_list: List[int] = []
    y_val_list: List[float] = []

    X_buf = np.empty((max_samples, NR_PLAY_FEATURES), dtype=np.float32)
    y_card_buf = np.empty(max_samples, dtype=np.int64)
    y_val_buf = np.empty(max_samples, dtype=np.float32)
    n_samples = 0
    n_games_used = 0
    t0 = time.time()

    for fpath in files:
        if n_samples >= max_samples:
            break
        with gzip.open(fpath, 'rt') as f:
            for line in f:
                if n_samples >= max_samples:
                    break
                rec = json.loads(line)
                pids = rec.get('player_ids')
                if not pids or len(pids) != 4:
                    continue
                is_strong = [int(pid) in strong_players for pid in pids]
                if not any(is_strong):
                    continue

                g = rec['game']
                if g.get('jassTyp') != 'SCHIEBER':
                    continue
                tricks = g.get('tricks')
                if not tricks or len(tricks) != 9:
                    continue

                trump = int(g['trump'])
                if trump < 0 or trump > 5:
                    continue
                dealer = int(g['dealer'])
                forehand = int(g['forehand'])
                fh_player = (dealer - 1) & 3
                declared_trump = fh_player if forehand == 1 else (fh_player ^ 2)

                # Reconstruct initial hands and final team points
                hands = [0, 0, 0, 0]
                team_pts = [0, 0]
                parsed_tricks = []
                valid_game = True
                for tr in tricks:
                    cards_str = tr['cards']
                    if len(cards_str) != 4:
                        valid_game = False
                        break
                    first = int(tr['first'])
                    c_ids = [card_ids[s] for s in cards_str]
                    parsed_tricks.append((first, c_ids))
                    for j, c in enumerate(c_ids):
                        p = (first - j) & 3
                        hands[p] |= 1 << c
                    win = int(tr['win'])
                    team_pts[win & 1] += int(tr['points'])

                if not valid_game or (team_pts[0] + team_pts[1]) != 157:
                    continue

                n_games_used += 1
                state = FastState(
                    h0=hands[0], h1=hands[1], h2=hands[2], h3=hands[3],
                    trump=trump,
                    declared_trump=declared_trump,
                    player=parsed_tricks[0][0],
                    first_player=parsed_tricks[0][0],
                    t0=-1, t1=-1, t2=-1,
                    nr_in_trick=0, nr_tricks=0,
                    p0=0, p1=0, played_mask=0,
                )
                voids_mask = 0
                fh_flag = 1.0 if forehand == 1 else 0.0

                for tr_idx, (first, c_ids) in enumerate(parsed_tricks):
                    lead_suit = CARD_SUIT[c_ids[0]]
                    for j, c in enumerate(c_ids):
                        p = state.player
                        if is_strong[p] and tr_idx < 8 and n_samples < max_samples:
                            vmask = state.valid_cards_mask()
                            # Only train on non-trivial decisions (> 1 legal card)
                            if (vmask & (vmask - 1)) != 0 and (vmask & (1 << c)):
                                X_buf[n_samples] = fast_state_to_play_features(
                                    state, voids_mask=voids_mask, forehand_declared=fh_flag
                                )
                                y_card_buf[n_samples] = c
                                y_val_buf[n_samples] = team_pts[p & 1] / 157.0
                                n_samples += 1

                        # Update known voids
                        if j > 0:
                            cs = CARD_SUIT[c]
                            if cs != lead_suit and cs != trump:
                                voids_mask |= 1 << (p * 4 + lead_suit)
                        state.play_card(c)

        print(f'  scanned {fpath.name}: {n_samples:,} samples from {n_games_used:,} games ({time.time() - t0:.1f}s)',
              flush=True)

    return X_buf[:n_samples], y_card_buf[:n_samples], y_val_buf[:n_samples]


def train_and_export(
    X: np.ndarray,
    y_card: np.ndarray,
    y_val: np.ndarray,
    out_path: Path,
    hidden: int = 256,
    nr_blocks: int = 2,
    value_hidden: int = 64,
    epochs: int = 15,
    batch_size: int = 1024,
    lr: float = 2e-3,
    val_fraction: float = 0.05,
    seed: int = 42,
):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.manual_seed(seed)
    np.random.seed(seed)

    # Split sequentially (so moves from the same game stay together in train or val)
    n = len(y_card)
    n_val = max(1000, int(n * val_fraction))
    n_train = n - n_val

    X_tr, yc_tr, yv_tr = X[:n_train], y_card[:n_train], y_val[:n_train]
    X_va, yc_va, yv_va = X[n_train:], y_card[n_train:], y_val[n_train:]
    print(f'Train samples: {n_train:,}, Val samples: {n_val:,}', flush=True)

    class ResMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.in_fc = nn.Linear(NR_PLAY_FEATURES, hidden)
            self.blocks = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(hidden, hidden),
                    nn.ReLU(),
                    nn.Linear(hidden, hidden),
                )
                for _ in range(nr_blocks)
            ])
            self.dropout = nn.Dropout(0.1)
            self.policy_head = nn.Linear(hidden, 36)
            self.value_fc1 = nn.Linear(hidden, value_hidden)
            self.value_fc2 = nn.Linear(value_hidden, 1)

        def forward(self, x):
            h = F.relu(self.in_fc(x))
            for blk in self.blocks:
                h = F.relu(h + self.dropout(blk(h)))
            p_logits = self.policy_head(h)
            v_logit = self.value_fc2(F.relu(self.value_fc1(h))).squeeze(-1)
            return p_logits, v_logit

    net = ResMLP()
    n_params = sum(p.numel() for p in net.parameters())
    print(f'ResMLP parameters: {n_params:,}', flush=True)

    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

    best_val_loss = float('inf')
    best_state = None
    rng = np.random.default_rng(seed)

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        net.train()
        perm = rng.permutation(n_train)
        tr_p_loss = 0.0
        tr_v_loss = 0.0
        steps = 0

        for start in range(0, n_train, batch_size):
            idx = perm[start:start + batch_size]
            xb_np, ycb_np = permute_suits_batch(X_tr[idx], yc_tr[idx], int(rng.integers(24)))
            xb = torch.from_numpy(xb_np)
            ycb = torch.from_numpy(ycb_np)
            yvb = torch.from_numpy(yv_tr[idx])
            valid_mask = xb[:, 36:72] > 0.5

            p_logits, v_logit = net(xb)
            masked_logits = p_logits.masked_fill(~valid_mask, -1e9)
            p_loss = F.cross_entropy(masked_logits, ycb)
            v_pred = torch.sigmoid(v_logit)
            v_loss = F.mse_loss(v_pred, yvb)
            loss = p_loss + 2.0 * v_loss

            opt.zero_grad()
            loss.backward()
            opt.step()

            tr_p_loss += float(p_loss.item())
            tr_v_loss += float(v_loss.item())
            steps += 1

        sched.step()

        # Validation
        net.eval()
        val_p_loss = 0.0
        val_v_loss = 0.0
        correct1 = 0
        val_steps = 0
        with torch.no_grad():
            for start in range(0, n_val, 2048):
                xb = torch.from_numpy(X_va[start:start + 2048])
                ycb = torch.from_numpy(yc_va[start:start + 2048])
                yvb = torch.from_numpy(yv_va[start:start + 2048])
                valid_mask = xb[:, 36:72] > 0.5
                p_logits, v_logit = net(xb)
                masked_logits = p_logits.masked_fill(~valid_mask, -1e9)
                val_p_loss += float(F.cross_entropy(masked_logits, ycb).item())
                v_pred = torch.sigmoid(v_logit)
                val_v_loss += float(F.mse_loss(v_pred, yvb).item())
                correct1 += int((masked_logits.argmax(dim=1) == ycb).sum().item())
                val_steps += 1

        val_p_loss /= val_steps
        val_v_loss /= val_steps
        val_total = val_p_loss + 2.0 * val_v_loss
        val_acc = correct1 / n_val
        val_rmse_pts = (val_v_loss ** 0.5) * 157.0
        print(
            f'Epoch {epoch:2d}/{epochs} ({time.time() - t0:.1f}s) | '
            f'train p={tr_p_loss/steps:.4f} v={tr_v_loss/steps:.4f} | '
            f'val p={val_p_loss:.4f} acc={val_acc:.4f} v_rmse={val_rmse_pts:.2f} pts',
            flush=True,
        )
        if val_total < best_val_loss:
            best_val_loss = val_total
            best_state = {k: v.detach().cpu().numpy().copy() for k, v in net.state_dict().items()}
            res_blocks = [
                (
                    best_state[f'blocks.{k}.0.weight'],
                    best_state[f'blocks.{k}.0.bias'],
                    best_state[f'blocks.{k}.2.weight'],
                    best_state[f'blocks.{k}.2.bias'],
                )
                for k in range(nr_blocks)
            ]
            model = PlayModel(
                in_w=best_state['in_fc.weight'],
                in_b=best_state['in_fc.bias'],
                res_blocks=res_blocks,
                policy_w=best_state['policy_head.weight'],
                policy_b=best_state['policy_head.bias'],
                value_w1=best_state['value_fc1.weight'],
                value_b1=best_state['value_fc1.bias'],
                value_w2=best_state['value_fc2.weight'],
                value_b2=best_state['value_fc2.bias'],
            )
            model.save(out_path)

    print(f'Saved best PlayModel to {out_path} ({out_path.stat().st_size / 1024:.1f} KB)', flush=True)


def main():
    parser = argparse.ArgumentParser(description='Train Jass Policy+Value network (Exercises 11 & 12)')
    parser.add_argument('--games-dir', type=Path, default=Path('Data/games'))
    parser.add_argument('--stats', type=Path, default=Path('Data/stat/player_all_stat.json'))
    parser.add_argument('--min-mean', type=float, default=79.5)
    parser.add_argument('--min-games', type=int, default=500)
    parser.add_argument('--max-samples', type=int, default=500000)
    parser.add_argument('--max-files', type=int, default=10)
    parser.add_argument('--hidden', type=int, default=256)
    parser.add_argument('--blocks', type=int, default=2)
    parser.add_argument('--epochs', type=int, default=15)
    parser.add_argument('--batch-size', type=int, default=1024)
    parser.add_argument('--lr', type=float, default=2e-3)
    parser.add_argument('--out', type=Path, default=Path('models/play_pv.npz'))
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    strong = load_strong_players(args.stats, min_mean=args.min_mean, min_games=args.min_games)
    print(f'Loaded {len(strong)} strong players (mean >= {args.min_mean}, games >= {args.min_games})', flush=True)

    X, y_card, y_val = extract_dataset(
        args.games_dir, strong, max_samples=args.max_samples, max_files=args.max_files
    )
    train_and_export(
        X, y_card, y_val,
        out_path=args.out,
        hidden=args.hidden,
        nr_blocks=args.blocks,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
    )


if __name__ == '__main__':
    main()
