"""
Train a suit-equivariant neural trump model (format 2, feature_set='cards+suit') directly from
strong human players across all 19 Swisslos game files in Data/games/, using exact 24x suit
permutation augmentation (S_4), and export to models/trump_v2.npz.

Usage:
    python -m jass.train.trump.train_from_games --games-dir Data/games \
        --stats Data/stat/player_all_stat.json --out models/trump_v2.npz
"""
import argparse
import gzip
import itertools
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Set, Tuple

import numpy as np

from jass.agents.trump.features import FOREHAND_INDEX, NR_CLASSES, NR_FEATURES, PUSH_CLASS, encode_hands
from jass.agents.trump.trump_model import TrumpModel
from jass.game.const import card_ids
from jass.train.play.train_play import load_strong_players

ALL_SUIT_PERMS = list(itertools.permutations(range(4)))


def _build_trump_perm_tables():
    """Exact S_4 suit permutation tables for 53-dim 'cards+suit' features and 7 trump classes."""
    feat_perms = np.empty((24, 53), dtype=np.int64)
    class_perms = np.empty((24, NR_CLASSES), dtype=np.int64)
    for k, perm in enumerate(ALL_SUIT_PERMS):
        inv = [0] * 4
        for new_s, old_s in enumerate(perm):
            inv[old_s] = new_s

        idx = np.arange(53, dtype=np.int64)
        # Cards [0:36]
        for new_s in range(4):
            old_s = perm[new_s]
            idx[new_s * 9: (new_s + 1) * 9] = np.arange(old_s * 9, (old_s + 1) * 9)
        # Forehand flag [36] stays fixed
        # Suit summary blocks [37:53]: 4 suits x 4 features each
        for new_s in range(4):
            old_s = perm[new_s]
            idx[37 + new_s * 4: 37 + (new_s + 1) * 4] = np.arange(37 + old_s * 4, 37 + (old_s + 1) * 4)
        feat_perms[k] = idx

        # Target classes: 0..3 permute via inv, 4 (Obe), 5 (Une), 6 (Push) stay fixed
        for c in range(4):
            class_perms[k, c] = inv[c]
        class_perms[k, 4] = 4
        class_perms[k, 5] = 5
        class_perms[k, 6] = 6
    return feat_perms, class_perms


TRUMP_FEAT_PERMS, TRUMP_CLASS_PERMS = _build_trump_perm_tables()


def _extract_trump_from_file(args) -> Tuple[np.ndarray, np.ndarray]:
    fpath, strong_players = args
    X_list = []
    y_list = []

    with gzip.open(fpath, 'rt') as f:
        for line in f:
            rec = json.loads(line)
            pids = rec.get('player_ids')
            if not pids or len(pids) != 4:
                continue
            g = rec['game']
            if g.get('jassTyp') != 'SCHIEBER':
                continue
            trump = int(g['trump'])
            if trump < 0 or trump > 5:
                continue
            dealer = int(g['dealer'])
            forehand = int(g['forehand'])
            fh_player = (dealer - 1) & 3
            partner = fh_player ^ 2

            want_fh = int(pids[fh_player]) in strong_players
            want_partner = (forehand == 0) and (int(pids[partner]) in strong_players)
            if not want_fh and not want_partner:
                continue

            tricks = g.get('tricks')
            if not tricks or len(tricks) != 9:
                continue

            # Reconstruct forehand and partner initial hands
            fh_hand = np.zeros(NR_FEATURES, dtype=np.float32) if want_fh else None
            pt_hand = np.zeros(NR_FEATURES, dtype=np.float32) if want_partner else None
            valid = True
            for tr in tricks:
                cards_str = tr['cards']
                if len(cards_str) != 4:
                    valid = False
                    break
                first = int(tr['first'])
                for j, s in enumerate(cards_str):
                    p = (first - j) & 3
                    if want_fh and p == fh_player:
                        fh_hand[card_ids[s]] = 1.0
                    elif want_partner and p == partner:
                        pt_hand[card_ids[s]] = 1.0
            if not valid:
                continue

            if want_fh:
                fh_hand[FOREHAND_INDEX] = 1.0
                X_list.append(fh_hand)
                y_list.append(trump if forehand == 1 else PUSH_CLASS)
            if want_partner:
                pt_hand[FOREHAND_INDEX] = 0.0
                X_list.append(pt_hand)
                y_list.append(trump)

    if not X_list:
        return np.empty((0, NR_FEATURES), dtype=np.float32), np.empty(0, dtype=np.int64)
    return np.stack(X_list), np.array(y_list, dtype=np.int64)


def extract_trump_dataset(
    games_dir: Path,
    strong_players: Set[int],
    workers: int = 2,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract all strong-player trump decisions; hold out jass_game_0019 as validation set."""
    files = sorted(games_dir.glob('jass_game_*.txt.gz'))
    t0 = time.time()
    tasks = [(fp, strong_players) for fp in files]
    if workers <= 1:
        results = [_extract_trump_from_file(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_extract_trump_from_file, tasks))

    X_train = encode_hands(np.concatenate([r[0] for r in results[:-1]]), 'cards+suit')
    y_train = np.concatenate([r[1] for r in results[:-1]])
    X_val = encode_hands(results[-1][0], 'cards+suit')
    y_val = results[-1][1]
    print(f'Extracted {len(y_train):,} train and {len(y_val):,} val strong-player trump decisions '
          f'({time.time() - t0:.1f}s)', flush=True)
    return X_train, y_train, X_val, y_val


def train_and_export(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    out_path: Path,
    hidden: Tuple[int, ...] = (128, 128),
    epochs: int = 20,
    batch_size: int = 1024,
    lr: float = 2e-3,
    seed: int = 42,
):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.manual_seed(seed)
    np.random.seed(seed)

    layers = []
    in_dim = X_tr.shape[1]
    for h in hidden:
        layers.append(nn.Linear(in_dim, h))
        layers.append(nn.ReLU())
        layers.append(nn.Dropout(0.1))
        in_dim = h
    layers.append(nn.Linear(in_dim, NR_CLASSES))
    net = nn.Sequential(*layers)
    print(f'TrumpMLP ({hidden}) parameters: {sum(p.numel() for p in net.parameters()):,}', flush=True)

    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    rng = np.random.default_rng(seed)

    best_val_loss = float('inf')

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        net.train()
        perm = rng.permutation(len(y_tr))
        tr_loss = 0.0
        steps = 0

        for start in range(0, len(y_tr), batch_size):
            idx = perm[start:start + batch_size]
            p_idx = int(rng.integers(24))
            xb_np = X_tr[idx][:, TRUMP_FEAT_PERMS[p_idx]] if p_idx else X_tr[idx]
            yb_np = TRUMP_CLASS_PERMS[p_idx, y_tr[idx]] if p_idx else y_tr[idx]

            xb = torch.from_numpy(xb_np)
            yb = torch.from_numpy(yb_np)
            logits = net(xb)
            # Mask PUSH where not forehand
            not_fh = xb[:, FOREHAND_INDEX] < 0.5
            logits = logits.clone()
            logits[not_fh, PUSH_CLASS] = -1e9
            loss = F.cross_entropy(logits, yb)

            opt.zero_grad()
            loss.backward()
            opt.step()

            tr_loss += float(loss.item())
            steps += 1

        sched.step()

        # Validation
        net.eval()
        with torch.no_grad():
            xb = torch.from_numpy(X_va)
            yb = torch.from_numpy(y_va)
            logits = net(xb)
            not_fh = xb[:, FOREHAND_INDEX] < 0.5
            logits[not_fh, PUSH_CLASS] = -1e9
            val_loss = float(F.cross_entropy(logits, yb).item())
            val_acc = float((logits.argmax(dim=1) == yb).float().mean().item())

        print(f'Epoch {epoch:2d}/{epochs} ({time.time() - t0:.1f}s) | '
              f'train loss={tr_loss/steps:.4f} | val loss={val_loss:.4f} acc={val_acc:.4f}', flush=True)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            dense_layers = [
                (m.weight.detach().cpu().numpy().copy(), m.bias.detach().cpu().numpy().copy())
                for m in net
                if isinstance(m, nn.Linear)
            ]
            TrumpModel(dense_layers, feature_set='cards+suit').save(out_path)

    print(f'Saved best TrumpModel to {out_path} ({out_path.stat().st_size / 1024:.1f} KB)', flush=True)


def main():
    parser = argparse.ArgumentParser(description='Train suit-equivariant strong-player TrumpModel from Data/games')
    parser.add_argument('--games-dir', type=Path, default=Path('Data/games'))
    parser.add_argument('--stats', type=Path, default=Path('Data/stat/player_all_stat.json'))
    parser.add_argument('--min-mean', type=float, default=80.0)
    parser.add_argument('--min-games', type=int, default=500)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--hidden', type=int, nargs='+', default=[128, 128])
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=1024)
    parser.add_argument('--lr', type=float, default=2e-3)
    parser.add_argument('--out', type=Path, default=Path('models/trump_v2.npz'))
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    strong = load_strong_players(args.stats, min_mean=args.min_mean, min_games=args.min_games)
    print(f'Loaded {len(strong)} strong players (mean >= {args.min_mean}, games >= {args.min_games})', flush=True)
    X_tr, y_tr, X_va, y_va = extract_trump_dataset(args.games_dir, strong, workers=args.workers)
    train_and_export(
        X_tr, y_tr, X_va, y_va,
        out_path=args.out,
        hidden=tuple(args.hidden),
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
    )


if __name__ == '__main__':
    main()
