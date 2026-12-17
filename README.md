# jass-kit-py

Base components to program agents for the game of
[Jass](https://en.wikipedia.org/wiki/Jass) (Schieber): the rules, the game
state, the observation a player has of it, an arena to let agents play against
each other, and a service to make an agent available over the network.

This package is intentionally small and has no machine learning dependencies -
numpy is all it needs. Writing an agent means implementing two methods.

## Installation

```bash
pip install -e .                 # the game & pure-NumPy runtime agents
pip install -e '.[service]'      # additionally flask, to serve an agent
pip install -e '.[train-play]'   # PyTorch, to train card-play, belief, and trump_v2 models
```

## Writing an agent

Derive from `Agent` and implement the two decisions of a Schieber game:

```python
import numpy as np
from jass.agents.agent import Agent
from jass.game.game_observation import GameObservation
from jass.game.rule_schieber import RuleSchieber
from jass.game.const import PUSH, DIAMONDS


class MyAgent(Agent):
    def __init__(self):
        self._rule = RuleSchieber()
        self._rng = np.random.default_rng()

    def action_trump(self, obs: GameObservation) -> int:
        # obs.forehand == -1 means we are the forehand and may push
        if obs.forehand == -1 and self._rng.random() < 0.5:
            return PUSH
        return DIAMONDS

    def action_play_card(self, obs: GameObservation) -> int:
        # only ever play a card the rules allow
        valid_cards = self._rule.get_valid_cards_from_obs(obs)
        return int(self._rng.choice(np.flatnonzero(valid_cards)))
```

### Implemented agents

The repository contains the full progression of agents built across the semester — all running in pure NumPy at inference time (no PyTorch/TensorFlow required in the deployed service):

- **`AgentRandomSchieber`**: uniform random legal baseline.
- **`AgentRuleBasedSchieber`**: heuristic baseline (scores hands per trump, pushes weak hands, pulls trumps, cashes winners, *schmiert* to a winning partner, discards cheaply; ~68% of points vs. random).
- **`AgentCheatingMCTS`** (`jass.agents.mcts`): perfect-information MCTS reference upper bound.
- **`AgentDeterminizationMCTS`** (`jass.agents.mcts`): plain determinization MCTS over void-consistent sampled hands.
- **`AgentISMCTS`** (`jass.agents.mcts.ismcts`): Single-Observer Information Set MCTS on a 36-bit bitboard simulator (`FastState`) with heuristic rollouts, belief-weighted determinization, and an exact Alpha-Beta endgame solver with transposition table.
- **`AgentPolicy`** (`jass.agents.play.agent_policy`): fast neural-network-only card-play agent using `PlayModel` without search.
- **`AgentNeuralISMCTS`** (`jass.agents.mcts.neural_ismcts`) — **Final tournament bot**: combines SO-ISMCTS with:
  1. **Suit-equivariant Trump Network** (`models/trump_v2.npz`) trained on strong Swisslos players with 24× $S_4$ suit-permutation augmentation.
  2. **Card-Location Belief Network** (`models/belief.npz`) predicting hidden card distributions from play history for belief-weighted determinization (with `TrumpModel` fallback).
  3. **Policy + Value Residual MLP** (`models/play_pv.npz`, 367 features, trained across all 19 `Data/games` files / ~8.55M moves) guiding AlphaZero-style PUCT selection (`c_puct=1.6`) and hybrid leaf evaluation (`rollout_weight=0.25`).
  4. **Exact Alpha-Beta endgame solver** with transposition table for the final 4 tricks (`endgame_tricks=5` in the service).

### Evaluation

`examples/arena/evaluate.py` measures one agent against others with
`jass.arena.evaluation`: fixed deals, each played from both sides, reported as
the mean point difference per deal with a 95% confidence interval and logged to
`results/evaluations.jsonl`.

The two methods return **encoded integers**, described below. Returning an
invalid card is an error; `get_valid_cards_from_obs` tells you which cards are
allowed, and using it is the easiest way to be correct.

### What the agent sees

`GameObservation` is the game **from one player's point of view**: their own
hand, the tricks played so far, who dealt, what trump is, how many points each
team has. It deliberately does not contain the other players' hands.

`GameState` is the complete state including all four hands. An agent that gets
it would be cheating, which is why it is a separate class and why cheating
agents derive from `AgentCheating` instead. Such agents are useful as an upper
bound on how well one could play, not as opponents.

## Letting agents play

```python
from jass.arena.arena import Arena

arena = Arena(nr_games_to_play=1000)
arena.set_players(my_agent, opponent, my_agent, opponent)   # north, east, south, west
arena.play_all_games()
print(arena.points_team_0.sum(), arena.points_team_1.sum())
```

Partners sit across from each other: north and south are team 0, east and west
are team 1. 157 points are distributed per game, so a result is usually reported
as a percentage of 157.

## Training models

All training scripts live in `jass.train` and export compact `.npz` weight files into `models/` for pure-NumPy inference:

```bash
# Suit-equivariant strong-player trump network -> models/trump_v2.npz
python -m jass.train.trump.train_from_games --games-dir Data/games --stats Data/stat/player_all_stat.json --out models/trump_v2.npz

# Card-location belief network -> models/belief.npz
python -m jass.train.play.train_belief --max-samples 600000 --epochs 10 --out models/belief.npz

# Policy + Value card-play network -> models/play_pv.npz (sharded full-dataset mode)
python -m jass.train.play.train_play --prepare-shards --shards-dir /tmp/jass_shards --workers 2
python -m jass.train.play.train_play --shards-dir /tmp/jass_shards --hidden 256 --blocks 3 --epochs 6 --out models/play_pv.npz
```

Earlier baseline scripts (`jass.train.trump.train`, `jass.train.trump.train_nn`) and their exported models (`trump_linear.npz`, `trump_nn.npz`, `trump_nn_strong.npz`) are kept for comparison and reproducibility.

## Serving an agent over the network

`jass.service` wraps agents in a flask application, which is how they are
deployed and how the online platform reaches them:

```python
from jass.service.player_service_app import PlayerServiceApp

app = PlayerServiceApp('my_service')
app.add_player('my_agent', MyAgent())
# flask run --host=0.0.0.0 --port=8888
```

`examples/service/player_service.py` serves each agent under its matching endpoint: `random`, `rule_based`, `mcts` (`AgentDeterminizationMCTS`), `mcts_ml` (`AgentDeterminizationMCTS` + trained trump model), `ismcts`, `policy`, and `neural_ismcts` (final tournament bot). `AgentByNetwork` is the counterpart: an agent that forwards decisions to such a service, so a remote agent can play in a local arena.

The `Dockerfile` packages that service; every push to `master` publishes it to
`ghcr.io/sili-dev/jass-kit-py`. `deploy/umbrel` describes running it on an
Umbrel server with Arcane and automatic updates.

## Encodings

Getting these wrong is the most common source of confusion.

**Cards** are 0..35, grouped by suit and descending by rank within a suit:

| Range | Suit | |
| --- | --- | --- |
| 0..8 | diamonds | DA, DK, DQ, DJ, D10, D9, D8, D7, D6 |
| 9..17 | hearts | HA .. H6 |
| 18..26 | spades | SA .. S6 |
| 27..35 | clubs | CA .. C6 |

A hand is a one-hot array of 36 entries, not a list of card numbers.
`jass.game.game_util` converts between the representations
(`convert_one_hot_encoded_cards_to_str_encoded_list` and friends).

**Trump** is 0..5: diamonds, hearts, spades, clubs, obenabe (4), unenufe (5).

**Push** is the constant `PUSH`, which is *not* 6 - use the constant. It may only
be returned when `obs.forehand == -1`, that is when you are the forehand player
and the decision has not been passed to you already.

**Players** are north 0, east 1, south 2, west 3, and play goes
counter-clockwise, so `next_player[NORTH]` is west. The `next_player` and
`partner_player` tables in `jass.game.const` avoid arithmetic mistakes here.

## Contents

| Package | Content |
| --- | --- |
| `jass.game` | State, observation, rules (`RuleSchieber`), the simulation (`GameSim`), constants and conversion helpers |
| `jass.agents` | `Agent` / `AgentCheating` interfaces, random, rule-based, MCTS, ISMCTS, Neural-ISMCTS, Policy/Belief/Trump models, `AgentByNetwork` |
| `jass.arena` | Playing many games between agents, with card dealing strategies (random or seeded) and paired evaluation |
| `jass.service` | Flask application to serve agents over REST |
| `jass.logs` | Reading and writing logged games |
| `jass.train` | Training pipelines for trump selection, card-location belief, and policy+value card-play models |

`Overview.md` and the `*.puml` files hold class diagrams of the game classes.

## Tests

```bash
python -m unittest discover -s test -p "*test*.py"
```

## Related repositories

This repository builds on [jass-kit-py](https://github.com/thomas-koller/jass-kit-py)
and [jass-docs](https://github.com/thomas-koller/jass-docs). The runtime
package stays free of heavy ML dependencies so that serving the bot needs
nothing beyond `numpy` and `flask`.
