"""
Train a dual-head Policy + Value Residual MLP for Jass Schieber card play from Swisslos game logs
(Exercises 11 & 12) and export pure-NumPy weights to models/play_pv.npz.

Supports both:
  1. Single-pass in-memory training (quick runs up to ~1M samples):
       python -m jass.train.play.train_play --max-samples 500000 --epochs 10 --out models/play_pv.npz
  2. Sharded low-RAM streaming across all 19 files (~8M strong-player moves) with checkpoint resume
     and automatic CUDA GPU support:
       python -m jass.train.play.train_play --prepare-shards --shards-dir /tmp/jass_shards --workers 2
       python -m jass.train.play.train_play --shards-dir /tmp/jass_shards --hidden 256 --blocks 3 \
           --epochs 6 --resume /tmp/jass_shards/ckpt.pt --out models/play_pv.npz
"""
import argparse
import gzip
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import List, Optional, Set, Tuple

import numpy as np

from jass.agents.mcts.fast_sim import CARD_SUIT, FastState
from jass.agents.play.features import NR_PLAY_FEATURES, fast_state_to_play_features, permute_suits_batch
from jass.agents.play.play_model import PlayModel
from jass.game.const import card_ids


def load_strong_players(stats_path: Path, min_mean: float = 79.5, min_games: int = 500) -> Set[int]:
    with open(stats_path, 'r') as f:
        stats = json.load(f)
    return {
        int(entry['id'])
        for entry in stats
        if int(entry['id']) != 0 and float(entry['mean']) >= min_mean and int(entry['nr']) >= min_games
    }


def extract_file(
    fpath: Path,
    strong_players: Set[int],
    max_samples: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Extract all strong-player non-trivial card-play decisions from a single .txt.gz file."""
    cap = max_samples if max_samples is not None else 600000
    X_buf = np.empty((cap, NR_PLAY_FEATURES), dtype=np.float32)
    yc_buf = np.empty(cap, dtype=np.int16)
    yv_buf = np.empty(cap, dtype=np.float32)
    n_samples = 0
    n_games = 0

    with gzip.open(fpath, 'rt') as f:
        for line in f:
            if max_samples is not None and n_samples >= max_samples:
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
                    hands[(first - j) & 3] |= 1 << c
                win = int(tr['win'])
                team_pts[win & 1] += int(tr['points'])

            if not valid_game or (team_pts[0] + team_pts[1]) != 157:
                continue

            n_games += 1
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
                    if is_strong[p] and tr_idx < 8:
                        vmask = state.valid_cards_mask()
                        if (vmask & (vmask - 1)) != 0 and (vmask & (1 << c)):
                            if n_samples >= len(X_buf):
                                new_cap = int(len(X_buf) * 1.5)
                                X_buf = np.resize(X_buf, (new_cap, NR_PLAY_FEATURES))
                                yc_buf = np.resize(yc_buf, new_cap)
                                yv_buf = np.resize(yv_buf, new_cap)
                            X_buf[n_samples] = fast_state_to_play_features(
                                state, voids_mask=voids_mask, forehand_declared=fh_flag
                            )
                            yc_buf[n_samples] = c
                            yv_buf[n_samples] = team_pts[p & 1] / 157.0
                            n_samples += 1
                            if max_samples is not None and n_samples >= max_samples:
                                break
                    if j > 0:
                        cs = CARD_SUIT[c]
                        if cs != lead_suit and cs != trump:
                            voids_mask |= 1 << (p * 4 + lead_suit)
                    state.play_card(c)
                if max_samples is not None and n_samples >= max_samples:
                    break

    return X_buf[:n_samples], yc_buf[:n_samples], yv_buf[:n_samples], n_games


def _prepare_one_shard(args) -> Tuple[str, int, int, float]:
    fpath, out_dir, strong_players = args
    stem = fpath.name.replace('.txt.gz', '')
    x_path = out_dir / f'{stem}_X.npy'
    yc_path = out_dir / f'{stem}_yc.npy'
    yv_path = out_dir / f'{stem}_yv.npy'
    if x_path.exists() and yc_path.exists() and yv_path.exists():
        n = int(np.load(yc_path, mmap_mode='r').shape[0])
        return stem, n, 0, 0.0
    t0 = time.time()
    X, yc, yv, n_games = extract_file(fpath, strong_players)
    np.save(x_path, X.astype(np.float16))
    np.save(yc_path, yc.astype(np.int8))
    np.save(yv_path, yv.astype(np.float16))
    return stem, len(yc), n_games, time.time() - t0


def prepare_shards(games_dir: Path, shards_dir: Path, strong_players: Set[int], workers: int = 2) -> None:
    shards_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(games_dir.glob('jass_game_*.txt.gz'))
    print(f'Preparing {len(files)} shards into {shards_dir} using {workers} workers...', flush=True)
    tasks = [(fp, shards_dir, strong_players) for fp in files]
    total = 0
    t0 = time.time()
    if workers <= 1:
        results = [_prepare_one_shard(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_prepare_one_shard, tasks))
    for stem, n, ng, dt in results:
        total += n
        print(f'  {stem}: {n:,} samples ({ng:,} games, {dt:.1f}s)', flush=True)
    print(f'Total shard samples: {total:,} ({time.time() - t0:.1f}s)', flush=True)


def extract_dataset(
    games_dir: Path,
    strong_players: Set[int],
    max_samples: int = 500000,
    max_files: int = 10,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    files = sorted(games_dir.glob('jass_game_*.txt.gz'))[:max_files]
    X_parts, yc_parts, yv_parts = [], [], []
    remaining = max_samples
    t0 = time.time()
    for fpath in files:
        if remaining <= 0:
            break
        X, yc, yv, n_games = extract_file(fpath, strong_players, max_samples=remaining)
        X_parts.append(X)
        yc_parts.append(yc.astype(np.int64))
        yv_parts.append(yv)
        remaining -= len(yc)
        print(f'  scanned {fpath.name}: {max_samples - remaining:,} samples ({n_games:,} games, {time.time() - t0:.1f}s)',
              flush=True)
    return np.concatenate(X_parts), np.concatenate(yc_parts), np.concatenate(yv_parts)


def _export_play_model(net, nr_blocks: int, out_path: Path) -> None:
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
    model = PlayModel(
        in_w=st['in_fc.weight'],
        in_b=st['in_fc.bias'],
        res_blocks=res_blocks,
        policy_w=st['policy_head.weight'],
        policy_b=st['policy_head.bias'],
        value_w1=st['value_fc1.weight'],
        value_b1=st['value_fc1.bias'],
        value_w2=st['value_fc2.weight'],
        value_b2=st['value_fc2.bias'],
    )
    model.save(out_path)


def _build_resmlp(hidden: int, nr_blocks: int, value_hidden: int):
    import torch.nn as nn
    import torch.nn.functional as F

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

    return ResMLP()


def _resolve_device(device_arg: str):
    import torch
    if device_arg == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return torch.device(device_arg)


def _evaluate_val(net, X_va: np.ndarray, yc_va: np.ndarray, yv_va: np.ndarray, device):
    import torch
    import torch.nn.functional as F

    net.eval()
    val_p_loss = 0.0
    val_v_loss = 0.0
    correct1 = 0
    val_steps = 0
    n_val = len(yc_va)
    with torch.no_grad():
        for start in range(0, n_val, 2048):
            xb = torch.from_numpy(X_va[start:start + 2048]).to(device)
            ycb = torch.from_numpy(yc_va[start:start + 2048]).to(device)
            yvb = torch.from_numpy(yv_va[start:start + 2048]).to(device)
            valid_mask = xb[:, 36:72] > 0.5
            p_logits, v_logit = net(xb)
            masked_logits = p_logits.masked_fill(~valid_mask, -1e9)
            val_p_loss += float(F.cross_entropy(masked_logits, ycb).item())
            v_pred = torch.sigmoid(v_logit)
            val_v_loss += float(F.mse_loss(v_pred, yvb).item())
            correct1 += int((masked_logits.argmax(dim=1) == ycb).sum().item())
            val_steps += 1
    val_p_loss /= max(val_steps, 1)
    val_v_loss /= max(val_steps, 1)
    return val_p_loss, val_v_loss, correct1 / max(n_val, 1)


def train_sharded(
    shards_dir: Path,
    out_path: Path,
    resume_path: Optional[Path] = None,
    hidden: int = 256,
    nr_blocks: int = 3,
    value_hidden: int = 64,
    total_epochs: int = 6,
    epochs_per_run: Optional[int] = None,
    batch_size: int = 2048,
    lr: float = 2.5e-3,
    device_arg: str = 'auto',
    seed: int = 42,
) -> None:
    """Stream training across all pre-extracted shards with checkpoint resume and low RAM (~700 MB)."""
    import torch
    import torch.nn.functional as F

    device = _resolve_device(device_arg)
    torch.manual_seed(seed)
    np.random.seed(seed)

    shard_stems = sorted(p.name[:-6] for p in shards_dir.glob('*_X.npy'))
    if len(shard_stems) < 2:
        raise ValueError(f'Need at least 2 shards in {shards_dir}, found {len(shard_stems)}')
    val_stem = shard_stems[-1]
    train_stems = shard_stems[:-1]

    X_va = np.load(shards_dir / f'{val_stem}_X.npy').astype(np.float32)
    yc_va = np.load(shards_dir / f'{val_stem}_yc.npy').astype(np.int64)
    yv_va = np.load(shards_dir / f'{val_stem}_yv.npy').astype(np.float32)
    print(f'Device: {device} | Train shards: {len(train_stems)}, Val shard: {val_stem} ({len(yc_va):,} samples)',
          flush=True)

    net = _build_resmlp(hidden, nr_blocks, value_hidden).to(device)
    print(f'ResMLP ({hidden}x{nr_blocks}) parameters: {sum(p.numel() for p in net.parameters()):,}', flush=True)

    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_epochs, eta_min=1e-4)

    start_epoch = 1
    best_val_loss = float('inf')
    if resume_path is not None and resume_path.exists():
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        net.load_state_dict(ckpt['net'])
        opt.load_state_dict(ckpt['opt'])
        sched.load_state_dict(ckpt['sched'])
        start_epoch = int(ckpt['epoch']) + 1
        best_val_loss = float(ckpt['best_val_loss'])
        print(f'Resumed from {resume_path} at epoch {start_epoch}/{total_epochs} (best_val={best_val_loss:.4f})',
              flush=True)

    end_epoch = total_epochs if epochs_per_run is None else min(total_epochs, start_epoch + epochs_per_run - 1)
    if start_epoch > total_epochs:
        print(f'Already completed all {total_epochs} epochs.', flush=True)
        return

    for epoch in range(start_epoch, end_epoch + 1):
        t0 = time.time()
        rng = np.random.default_rng(seed + epoch * 1000)
        net.train()
        tr_p_loss = 0.0
        tr_v_loss = 0.0
        steps = 0

        shard_order = list(train_stems)
        rng.shuffle(shard_order)

        for s_idx, stem in enumerate(shard_order, 1):
            X_s = np.load(shards_dir / f'{stem}_X.npy').astype(np.float32)
            yc_s = np.load(shards_dir / f'{stem}_yc.npy').astype(np.int64)
            yv_s = np.load(shards_dir / f'{stem}_yv.npy').astype(np.float32)
            perm = rng.permutation(len(yc_s))

            for start in range(0, len(yc_s), batch_size):
                idx = perm[start:start + batch_size]
                xb_np, ycb_np = permute_suits_batch(X_s[idx], yc_s[idx], int(rng.integers(24)))
                xb = torch.from_numpy(xb_np).to(device)
                ycb = torch.from_numpy(ycb_np).to(device)
                yvb = torch.from_numpy(yv_s[idx]).to(device)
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

            del X_s, yc_s, yv_s
            if s_idx % 6 == 0 or s_idx == len(shard_order):
                print(f'  epoch {epoch} shard {s_idx}/{len(shard_order)} ({time.time() - t0:.0f}s) '
                      f'p={tr_p_loss/steps:.4f} v={tr_v_loss/steps:.4f}', flush=True)

        sched.step()
        val_p, val_v, val_acc = _evaluate_val(net, X_va, yc_va, yv_va, device)
        val_total = val_p + 2.0 * val_v
        val_rmse_pts = (val_v ** 0.5) * 157.0
        print(
            f'Epoch {epoch:2d}/{total_epochs} ({time.time() - t0:.1f}s) | '
            f'train p={tr_p_loss/steps:.4f} v={tr_v_loss/steps:.4f} | '
            f'val p={val_p:.4f} acc={val_acc:.4f} v_rmse={val_rmse_pts:.2f} pts',
            flush=True,
        )

        if val_total < best_val_loss:
            best_val_loss = val_total
            _export_play_model(net, nr_blocks, out_path)
            print(f'  -> Saved new best PlayModel to {out_path} ({out_path.stat().st_size / 1024:.1f} KB)', flush=True)

        if resume_path is not None:
            resume_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                'epoch': epoch,
                'best_val_loss': best_val_loss,
                'net': net.state_dict(),
                'opt': opt.state_dict(),
                'sched': sched.state_dict(),
            }, resume_path)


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
    device_arg: str = 'auto',
    seed: int = 42,
):
    import torch
    import torch.nn.functional as F

    device = _resolve_device(device_arg)
    torch.manual_seed(seed)
    np.random.seed(seed)

    n = len(y_card)
    n_val = max(1000, int(n * val_fraction))
    n_train = n - n_val

    X_tr, yc_tr, yv_tr = X[:n_train], y_card[:n_train], y_val[:n_train]
    X_va, yc_va, yv_va = X[n_train:], y_card[n_train:], y_val[n_train:]
    print(f'Device: {device} | Train samples: {n_train:,}, Val samples: {n_val:,}', flush=True)

    net = _build_resmlp(hidden, nr_blocks, value_hidden).to(device)
    print(f'ResMLP parameters: {sum(p.numel() for p in net.parameters()):,}', flush=True)

    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

    best_val_loss = float('inf')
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
            xb = torch.from_numpy(xb_np).to(device)
            ycb = torch.from_numpy(ycb_np).to(device)
            yvb = torch.from_numpy(yv_tr[idx]).to(device)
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
        val_p, val_v, val_acc = _evaluate_val(net, X_va, yc_va, yv_va, device)
        val_total = val_p + 2.0 * val_v
        val_rmse_pts = (val_v ** 0.5) * 157.0
        print(
            f'Epoch {epoch:2d}/{epochs} ({time.time() - t0:.1f}s) | '
            f'train p={tr_p_loss/steps:.4f} v={tr_v_loss/steps:.4f} | '
            f'val p={val_p:.4f} acc={val_acc:.4f} v_rmse={val_rmse_pts:.2f} pts',
            flush=True,
        )
        if val_total < best_val_loss:
            best_val_loss = val_total
            _export_play_model(net, nr_blocks, out_path)

    print(f'Saved best PlayModel to {out_path} ({out_path.stat().st_size / 1024:.1f} KB)', flush=True)


def main():
    parser = argparse.ArgumentParser(description='Train Jass Policy+Value network (Exercises 11 & 12)')
    parser.add_argument('--games-dir', type=Path, default=Path('Data/games'))
    parser.add_argument('--stats', type=Path, default=Path('Data/stat/player_all_stat.json'))
    parser.add_argument('--min-mean', type=float, default=79.5)
    parser.add_argument('--min-games', type=int, default=500)
    parser.add_argument('--prepare-shards', action='store_true', help='extract all .txt.gz files into .npy shards')
    parser.add_argument('--shards-dir', type=Path, default=None, help='directory for pre-extracted .npy shards')
    parser.add_argument('--workers', type=int, default=2, help='workers for --prepare-shards')
    parser.add_argument('--resume', type=Path, default=None, help='checkpoint file to save/resume sharded training')
    parser.add_argument('--epochs-per-run', type=int, default=None, help='max epochs to execute in this invocation')
    parser.add_argument('--device', type=str, default='auto', help='auto, cpu, or cuda')
    parser.add_argument('--max-samples', type=int, default=500000)
    parser.add_argument('--max-files', type=int, default=10)
    parser.add_argument('--hidden', type=int, default=256)
    parser.add_argument('--blocks', type=int, default=3)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch-size', type=int, default=2048)
    parser.add_argument('--lr', type=float, default=2.5e-3)
    parser.add_argument('--out', type=Path, default=Path('models/play_pv.npz'))
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    if args.prepare_shards:
        if args.shards_dir is None:
            parser.error('--prepare-shards requires --shards-dir')
        strong = load_strong_players(args.stats, min_mean=args.min_mean, min_games=args.min_games)
        print(f'Loaded {len(strong)} strong players (mean >= {args.min_mean}, games >= {args.min_games})', flush=True)
        prepare_shards(args.games_dir, args.shards_dir, strong, workers=args.workers)
        return

    if args.shards_dir is not None:
        train_sharded(
            shards_dir=args.shards_dir,
            out_path=args.out,
            resume_path=args.resume,
            hidden=args.hidden,
            nr_blocks=args.blocks,
            total_epochs=args.epochs,
            epochs_per_run=args.epochs_per_run,
            batch_size=args.batch_size,
            lr=args.lr,
            device_arg=args.device,
            seed=args.seed,
        )
        return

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
        device_arg=args.device,
        seed=args.seed,
    )


if __name__ == '__main__':
    main()
