"""
Train a Card-Location Belief Network on Swisslos game logs (Data/games/) and export pure-NumPy
weights to models/belief.npz.

For each game state, the network takes the 367-dim observable feature vector of the current player
and predicts for every unseen card c in 0..35 which of the 3 hidden relative players (rel 1, 2, 3)
currently holds it. Trained with exact 24x suit-permutation augmentation (S_4).

Usage:
    python -m jass.train.play.train_belief --max-samples 600000 --epochs 10 --out models/belief.npz
"""
import argparse
import gzip
import json
import time
from pathlib import Path
from typing import Set, Tuple

import numpy as np

from jass.agents.mcts.fast_sim import CARD_SUIT, FastState
from jass.agents.play.belief_model import BeliefModel
from jass.agents.play.features import (
    NR_PLAY_FEATURES,
    SUIT_FEAT_PERMS,
    fast_state_to_play_features,
)
from jass.game.const import card_ids
from jass.train.play.train_play import load_strong_players


def extract_belief_dataset(
    games_dir: Path,
    strong_players: Set[int],
    max_samples: int = 600000,
    max_files: int = 6,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract (X[N, 367], y_loc[N, 36]) where y_loc[i, c] is in {0, 1, 2} for unseen cards
    (rel players 1, 2, 3) and -100 for own/played cards.
    """
    files = sorted(games_dir.glob('jass_game_*.txt.gz'))[:max_files]
    X_buf = np.empty((max_samples, NR_PLAY_FEATURES), dtype=np.float32)
    y_buf = np.full((max_samples, 36), -100, dtype=np.int8)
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

                hands = [0, 0, 0, 0]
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
                        hands[(first - j) & 3] |= 1 << c
                if not valid_game:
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
                        # Sample tricks 0..7 for strong players (or every 2nd move to diversify games)
                        if is_strong[p] and tr_idx < 8 and n_samples < max_samples:
                            X_buf[n_samples] = fast_state_to_play_features(
                                state, voids_mask=voids_mask, forehand_declared=fh_flag
                            )
                            row_y = y_buf[n_samples]
                            for rel in (1, 2, 3):
                                op = (p - rel) & 3
                                m = state.hand_of(op)
                                cls_idx = rel - 1
                                while m:
                                    lsb = m & -m
                                    row_y[lsb.bit_length() - 1] = cls_idx
                                    m ^= lsb
                            n_samples += 1

                        if j > 0:
                            cs = CARD_SUIT[c]
                            if cs != lead_suit and cs != trump:
                                voids_mask |= 1 << (p * 4 + lead_suit)
                        state.play_card(c)

        print(f'  scanned {fpath.name}: {n_samples:,} samples from {n_games_used:,} games ({time.time() - t0:.1f}s)',
              flush=True)

    return X_buf[:n_samples], y_buf[:n_samples]


def train_and_export(
    X: np.ndarray,
    y_loc: np.ndarray,
    out_path: Path,
    hidden: int = 256,
    nr_blocks: int = 2,
    epochs: int = 10,
    batch_size: int = 2048,
    lr: float = 2.5e-3,
    val_fraction: float = 0.05,
    seed: int = 42,
):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.manual_seed(seed)
    np.random.seed(seed)

    n = len(y_loc)
    n_val = max(2000, int(n * val_fraction))
    n_train = n - n_val
    X_tr, y_tr = X[:n_train], y_loc[:n_train]
    X_va, y_va = X[n_train:], y_loc[n_train:]
    print(f'Train samples: {n_train:,}, Val samples: {n_val:,}', flush=True)

    class BeliefResMLP(nn.Module):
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
            self.out_fc = nn.Linear(hidden, 36 * 3)

        def forward(self, x):
            h = F.relu(self.in_fc(x))
            for blk in self.blocks:
                h = F.relu(h + self.dropout(blk(h)))
            return self.out_fc(h).view(-1, 36, 3)

    net = BeliefResMLP()
    print(f'BeliefResMLP parameters: {sum(p.numel() for p in net.parameters()):,}', flush=True)

    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

    best_val_loss = float('inf')
    rng = np.random.default_rng(seed)

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        net.train()
        perm = rng.permutation(n_train)
        tr_loss = 0.0
        steps = 0

        for start in range(0, n_train, batch_size):
            idx = perm[start:start + batch_size]
            p_idx = int(rng.integers(24))
            if p_idx == 0:
                xb_np = X_tr[idx]
                yb_np = y_tr[idx]
            else:
                fp = SUIT_FEAT_PERMS[p_idx]
                xb_np = X_tr[idx][:, fp]
                yb_np = y_tr[idx][:, fp[:36]]

            xb = torch.from_numpy(xb_np)
            yb = torch.from_numpy(yb_np.astype(np.int64))
            logits = net(xb)  # (B, 36, 3)
            loss = F.cross_entropy(logits.reshape(-1, 3), yb.reshape(-1), ignore_index=-100)

            opt.zero_grad()
            loss.backward()
            opt.step()

            tr_loss += float(loss.item())
            steps += 1

        sched.step()

        # Validation
        net.eval()
        val_loss = 0.0
        val_steps = 0
        correct = 0
        total_unseen = 0
        with torch.no_grad():
            for start in range(0, n_val, 2048):
                xb = torch.from_numpy(X_va[start:start + 2048])
                yb = torch.from_numpy(y_va[start:start + 2048].astype(np.int64))
                logits = net(xb)
                val_loss += float(F.cross_entropy(logits.reshape(-1, 3), yb.reshape(-1), ignore_index=-100).item())
                val_steps += 1
                mask = yb >= 0
                preds = logits.argmax(dim=-1)
                correct += int((preds[mask] == yb[mask]).sum().item())
                total_unseen += int(mask.sum().item())

        val_loss /= val_steps
        val_acc = correct / max(total_unseen, 1)
        print(
            f'Epoch {epoch:2d}/{epochs} ({time.time() - t0:.1f}s) | '
            f'train loss={tr_loss/steps:.4f} | val loss={val_loss:.4f} acc={val_acc:.4f} (uniform=0.3333)',
            flush=True,
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            st = {k: v.detach().cpu().numpy().copy() for k, v in net.state_dict().items()}
            res_blocks = [
                (
                    st[f'blocks.{k}.0.weight'],
                    st[f'blocks.{k}.0.bias'],
                    st[f'blocks.{k}.2.weight'],
                    st[f'blocks.{k}.2.bias'],
                )
                for k in range(nr_blocks)
            ]
            model = BeliefModel(
                in_w=st['in_fc.weight'],
                in_b=st['in_fc.bias'],
                res_blocks=res_blocks,
                out_w=st['out_fc.weight'],
                out_b=st['out_fc.bias'],
            )
            model.save(out_path)

    print(f'Saved best BeliefModel to {out_path} ({out_path.stat().st_size / 1024:.1f} KB)', flush=True)


def main():
    parser = argparse.ArgumentParser(description='Train Card-Location Belief Network on Swisslos games')
    parser.add_argument('--games-dir', type=Path, default=Path('Data/games'))
    parser.add_argument('--stats', type=Path, default=Path('Data/stat/player_all_stat.json'))
    parser.add_argument('--min-mean', type=float, default=79.5)
    parser.add_argument('--min-games', type=int, default=500)
    parser.add_argument('--max-samples', type=int, default=600000)
    parser.add_argument('--max-files', type=int, default=6)
    parser.add_argument('--hidden', type=int, default=256)
    parser.add_argument('--blocks', type=int, default=2)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch-size', type=int, default=2048)
    parser.add_argument('--lr', type=float, default=2.5e-3)
    parser.add_argument('--out', type=Path, default=Path('models/belief.npz'))
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    strong = load_strong_players(args.stats, min_mean=args.min_mean, min_games=args.min_games)
    print(f'Loaded {len(strong)} strong players', flush=True)
    X, y_loc = extract_belief_dataset(args.games_dir, strong, max_samples=args.max_samples, max_files=args.max_files)
    train_and_export(
        X, y_loc,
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
