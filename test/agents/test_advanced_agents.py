"""
Unit tests for the fast bitboard simulator, ISMCTS, Monte Carlo trump selector,
card-play features, PlayModel, and Neural-Augmented ISMCTS.
"""
import random
import tempfile
from pathlib import Path

import numpy as np

from jass.agents.mcts.fast_sim import (
    FastState,
    endgame_action_values,
    fast_heuristic_rollout,
    fast_random_rollout,
    mask_to_cards,
)
from jass.agents.mcts.ismcts import AgentISMCTS
from jass.agents.mcts.neural_ismcts import AgentNeuralISMCTS
from jass.agents.play.agent_policy import AgentPolicy
from jass.agents.play.features import (
    NR_PLAY_FEATURES,
    fast_state_to_play_features,
    obs_to_play_features,
)
from jass.agents.play.play_model import PlayModel
from jass.agents.trump.mc_trump import MonteCarloTrumpSelector
from jass.arena.dealing_card_seeded_strategy import DealingCardSeededStrategy
from jass.game.const import PUSH, MAX_TRUMP
from jass.game.game_sim import GameSim
from jass.game.rule_schieber import RuleSchieber


def _dummy_play_model(seed: int = 0) -> PlayModel:
    rng = np.random.default_rng(seed)
    h, vh = 32, 16
    return PlayModel(
        in_w=rng.normal(0, 0.05, (h, NR_PLAY_FEATURES)).astype(np.float32),
        in_b=np.zeros(h, dtype=np.float32),
        res_blocks=[
            (
                rng.normal(0, 0.05, (h, h)).astype(np.float32),
                np.zeros(h, dtype=np.float32),
                rng.normal(0, 0.05, (h, h)).astype(np.float32),
                np.zeros(h, dtype=np.float32),
            )
        ],
        policy_w=rng.normal(0, 0.05, (36, h)).astype(np.float32),
        policy_b=np.zeros(36, dtype=np.float32),
        value_w1=rng.normal(0, 0.05, (vh, h)).astype(np.float32),
        value_b1=np.zeros(vh, dtype=np.float32),
        value_w2=rng.normal(0, 0.05, (1, vh)).astype(np.float32),
        value_b2=np.zeros(1, dtype=np.float32),
    )


def test_fast_sim_matches_rule_schieber():
    rule = RuleSchieber()
    dealing = DealingCardSeededStrategy(42)
    rng = random.Random(7)
    for g in range(30):
        sim = GameSim(rule=rule)
        sim.init_from_cards(dealing.deal_cards(g), dealer=g % 4)
        sim.action_trump(g % 6)
        fs = FastState.from_game_state(sim.state)
        while not sim.is_done():
            v_ref = set(np.flatnonzero(rule.get_valid_cards_from_state(sim.state)).tolist())
            v_fast = set(mask_to_cards(fs.valid_cards_mask()))
            assert v_ref == v_fast
            assert fs.player == sim.state.player
            c = rng.choice(sorted(v_ref))
            sim.action_play_card(c)
            fs.play_card(c)
        assert fs.p0 == sim.state.points[0]
        assert fs.p1 == sim.state.points[1]
        assert fs.p0 + fs.p1 == 157


def test_fast_rollouts_sum_to_157():
    rule = RuleSchieber()
    sim = GameSim(rule=rule)
    sim.init_from_cards(DealingCardSeededStrategy(10).deal_cards(0), dealer=0)
    sim.action_trump(2)
    fs = FastState.from_game_state(sim.state)
    rng = random.Random(1)
    p0, p1 = fast_random_rollout(fs.copy(), rng)
    assert p0 + p1 == 157
    p0, p1 = fast_heuristic_rollout(fs.copy(), rng)
    assert p0 + p1 == 157


def test_endgame_alphabeta_exact():
    rule = RuleSchieber()
    sim = GameSim(rule=rule)
    sim.init_from_cards(DealingCardSeededStrategy(11).deal_cards(0), dealer=0)
    sim.action_trump(0)
    fs = FastState.from_game_state(sim.state)
    for _ in range(28):  # 2 tricks left
        fs.play_card(mask_to_cards(fs.valid_cards_mask())[0])
    vals = endgame_action_values(fs)
    assert set(vals.keys()) == set(mask_to_cards(fs.valid_cards_mask()))
    for v in vals.values():
        assert 0 <= v <= 157


def test_obs_and_fast_state_features_match():
    rule = RuleSchieber()
    sim = GameSim(rule=rule)
    sim.init_from_cards(DealingCardSeededStrategy(12).deal_cards(0), dealer=1)
    sim.action_trump(3)
    rng = random.Random(9)
    for _ in range(15):
        obs = sim.get_observation()
        fs = FastState.from_game_state(sim.state)
        f_obs = obs_to_play_features(obs)
        from jass.agents.mcts.sampling import known_voids
        from jass.agents.mcts.neural_ismcts import _voids_array_to_mask
        vm = _voids_array_to_mask(known_voids(obs))
        f_fs = fast_state_to_play_features(fs, voids_mask=vm, forehand_declared=1.0)
        assert f_obs.shape == (NR_PLAY_FEATURES,)
        np.testing.assert_allclose(f_obs, f_fs, atol=1e-6)
        valid = np.flatnonzero(rule.get_valid_cards_from_obs(obs))
        sim.action_play_card(int(rng.choice(valid.tolist())))


def test_play_model_save_load_and_predict():
    model = _dummy_play_model()
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / 'play.npz'
        model.save(p)
        loaded = PlayModel.load(p)

    rule = RuleSchieber()
    sim = GameSim(rule=rule)
    sim.init_from_cards(DealingCardSeededStrategy(13).deal_cards(0), dealer=0)
    sim.action_trump(1)
    obs = sim.get_observation()
    p1, v1 = model.predict_obs(obs)
    p2, v2 = loaded.predict_obs(obs)
    np.testing.assert_allclose(p1, p2, atol=1e-6)
    assert abs(v1 - v2) < 1e-6
    assert 0.0 <= v1 <= 1.0
    assert abs(p1.sum() - 1.0) < 1e-5


def test_ismcts_and_neural_ismcts_play_full_legal_game():
    rule = RuleSchieber()
    model = _dummy_play_model()
    agents = [
        AgentISMCTS(iterations=20, endgame_samples=5, seed=1),
        AgentNeuralISMCTS(play_model=model, iterations=20, endgame_samples=5, seed=2),
        AgentPolicy(play_model=model),
        AgentISMCTS(
            iterations=20,
            endgame_samples=5,
            seed=3,
            trump_selector=MonteCarloTrumpSelector(samples=5, seed=4).action_trump,
        ),
    ]
    sim = GameSim(rule=rule)
    sim.init_from_cards(DealingCardSeededStrategy(14).deal_cards(0), dealer=0)
    t = agents[sim.state.player].action_trump(sim.get_observation())
    assert t == PUSH or 0 <= t <= MAX_TRUMP
    sim.action_trump(t)
    if t == PUSH:
        t2 = agents[sim.state.player].action_trump(sim.get_observation())
        assert 0 <= t2 <= MAX_TRUMP
        sim.action_trump(t2)

    while not sim.is_done():
        obs = sim.get_observation()
        valid = rule.get_valid_cards_from_obs(obs)
        card = agents[sim.state.player].action_play_card(obs)
        assert valid[card] == 1
        sim.action_play_card(card)
    assert sim.state.points.sum() == 157


def test_suit_permutation_equivariance():
    from jass.agents.play.features import permute_suits_batch

    rule = RuleSchieber()
    sim = GameSim(rule=rule)
    sim.init_from_cards(DealingCardSeededStrategy(15).deal_cards(0), dealer=0)
    sim.action_trump(1)
    for _ in range(5):
        obs = sim.get_observation()
        valid = np.flatnonzero(rule.get_valid_cards_from_obs(obs))
        c = int(valid[0])
        x = obs_to_play_features(obs)[None, :]
        y = np.array([c], dtype=np.int64)
        for p_idx in range(24):
            xp, yp = permute_suits_batch(x, y, p_idx)
            # Permuted card must still be marked valid in xp[:, 36:72] and in hand xp[:, 0:36]
            assert xp[0, 36 + yp[0]] == 1.0
            assert xp[0, yp[0]] == 1.0
            # Total number of cards in hand and valid set preserved
            assert xp[0, 0:36].sum() == x[0, 0:36].sum()
            assert xp[0, 36:72].sum() == x[0, 36:72].sum()
        sim.action_play_card(c)


def test_belief_weighted_determinizer():
    from jass.agents.mcts.ismcts import Determinizer
    from jass.agents.trump.trump_model import TrumpModel

    trump_nn_path = Path(__file__).resolve().parents[2] / 'models' / 'trump_nn.npz'
    if not trump_nn_path.exists():
        return
    belief_model = TrumpModel.load(trump_nn_path)
    rule = RuleSchieber()
    sim = GameSim(rule=rule)
    sim.init_from_cards(DealingCardSeededStrategy(16).deal_cards(0), dealer=0)
    sim.action_trump(PUSH)
    sim.action_trump(2)
    # Play one card so player to move is NOT the trump declarer
    obs = sim.get_observation()
    sim.action_play_card(int(np.flatnonzero(rule.get_valid_cards_from_obs(obs))[0]))
    obs = sim.get_observation()

    det = Determinizer(obs, belief_model=belief_model, belief_pool_size=32, belief_beta=0.6)
    rng = random.Random(42)
    fs = det.sample(rng)
    assert det._pool_hands is not None and len(det._pool_hands) == 32
    # Total cards across all 4 hands + played_mask must be all 36 cards with no overlap
    all_h = fs.h0 | fs.h1 | fs.h2 | fs.h3
    assert (all_h | fs.played_mask) == (1 << 36) - 1
    assert (all_h & fs.played_mask) == 0
    # Reconstructed initial hands each have 9 cards
    for p in range(4):
        assert (fs.hand_of(p) | fs.played_of(p)).bit_count() == 9


def test_value_trump_selector():
    from jass.agents.trump.value_trump import ValueTrumpSelector

    model = _dummy_play_model()
    selector = ValueTrumpSelector(model, samples=16, seed=1)
    rule = RuleSchieber()
    sim = GameSim(rule=rule)
    sim.init_from_cards(DealingCardSeededStrategy(17).deal_cards(0), dealer=0)
    # Forehand (can push)
    t1 = selector.action_trump(sim.get_observation())
    assert t1 == PUSH or 0 <= t1 <= MAX_TRUMP
    # Rearhand (after push)
    sim.action_trump(PUSH)
    t2 = selector.action_trump(sim.get_observation())
    assert 0 <= t2 <= MAX_TRUMP


def test_endgame_tt_matches_no_tt():
    from jass.agents.mcts.fast_sim import endgame_alphabeta

    rule = RuleSchieber()
    sim = GameSim(rule=rule)
    sim.init_from_cards(DealingCardSeededStrategy(18).deal_cards(0), dealer=0)
    sim.action_trump(1)
    fs = FastState.from_game_state(sim.state)
    rng = random.Random(5)
    for _ in range(24):  # 3 tricks left
        fs.play_card(rng.choice(mask_to_cards(fs.valid_cards_mask())))
    v_tt = endgame_action_values(fs)
    max_team = fs.player & 1
    for c, val in v_tt.items():
        nxt = fs.copy()
        nxt.play_card(c)
        assert val == endgame_alphabeta(nxt, max_team, 0, 157, tt=None)


def test_card_belief_model_and_determinizer():
    from jass.agents.mcts.ismcts import Determinizer
    from jass.agents.play.belief_model import BeliefModel

    rng_np = np.random.default_rng(0)
    h = 32
    bm = BeliefModel(
        in_w=rng_np.normal(0, 0.05, (h, NR_PLAY_FEATURES)).astype(np.float32),
        in_b=np.zeros(h, dtype=np.float32),
        res_blocks=[(
            rng_np.normal(0, 0.05, (h, h)).astype(np.float32),
            np.zeros(h, dtype=np.float32),
            rng_np.normal(0, 0.05, (h, h)).astype(np.float32),
            np.zeros(h, dtype=np.float32),
        )],
        out_w=rng_np.normal(0, 0.05, (36 * 3, h)).astype(np.float32),
        out_b=np.zeros(36 * 3, dtype=np.float32),
    )
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / 'belief.npz'
        bm.save(p)
        loaded = BeliefModel.load(p)

    rule = RuleSchieber()
    sim = GameSim(rule=rule)
    sim.init_from_cards(DealingCardSeededStrategy(19).deal_cards(0), dealer=0)
    sim.action_trump(0)
    obs = sim.get_observation()
    p1 = bm.predict_obs(obs)
    p2 = loaded.predict_obs(obs)
    assert p1.shape == (4, 36)
    np.testing.assert_allclose(p1, p2, atol=1e-6)
    assert np.all(p1[obs.player] == 0.0)
    np.testing.assert_allclose(p1.sum(axis=0), np.ones(36), atol=1e-5)

    det = Determinizer(obs, card_belief_model=loaded, card_belief_beta=0.7)
    fs = det.sample(random.Random(3))
    all_h = fs.h0 | fs.h1 | fs.h2 | fs.h3
    assert (all_h | fs.played_mask) == (1 << 36) - 1
    assert (all_h & fs.played_mask) == 0



