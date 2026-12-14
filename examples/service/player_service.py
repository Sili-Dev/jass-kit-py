# HSLU
#
# Created by Thomas Koller on 7/30/2020
#
"""
Example how to use flask to create a service for one or more players
"""
import logging
import os
from pathlib import Path

from jass.service.player_service_app import PlayerServiceApp
from jass.agents.agent_random_schieber import AgentRandomSchieber
from jass.agents.agent_rule_based_schieber import AgentRuleBasedSchieber
from jass.agents.mcts.agent_determinization_mcts import AgentDeterminizationMCTS
from jass.agents.mcts.ismcts import AgentISMCTS
from jass.agents.mcts.neural_ismcts import AgentNeuralISMCTS
from jass.agents.play.agent_policy import AgentPolicy
from jass.agents.play.belief_model import BeliefModel, default_card_belief_model_path
from jass.agents.play.play_model import PlayModel, default_play_model_path
from jass.agents.trump.trump_model import TrumpModel, default_model_path

BELIEF_MODEL_PATH_ENV = 'JASS_BELIEF_MODEL'
DEFAULT_BELIEF_MODEL_PATH = Path(__file__).resolve().parents[2] / 'models' / 'trump_nn.npz'


def create_app():
    """
    This is the factory method for flask. It is automatically detected when flask is run, but we must tell flask
    what python file to use:

        export FLASK_APP=player_service.py
        export FLASK_ENV=development
        flask run --host=0.0.0.0 --port=8888
    """
    logging.basicConfig(level=logging.DEBUG)

    # create and configure the app
    app = PlayerServiceApp('player_service')

    trump_model = load_trump_model()
    belief_model = load_belief_model()
    card_belief_model = load_card_belief_model()
    play_model = load_play_model()

    # Best tournament agent: Neural-Augmented ISMCTS (Policy+Value v2 PUCT, Card-Location Belief Network,
    # 4-trick exact Alpha-Beta endgame, and hybrid value/rollout evaluation), falling back gracefully.
    def make_best_agent(with_trump_model: bool = False):
        tm = (belief_model or trump_model) if with_trump_model else None
        if play_model is not None:
            return AgentNeuralISMCTS(
                play_model=play_model,
                belief_model=belief_model,
                card_belief_model=card_belief_model,
                rollout_weight=0.25,
                endgame_tricks=5,
                time_budget=4.0,
                trump_model=tm,
            )
        return AgentISMCTS(
            belief_model=belief_model,
            card_belief_model=card_belief_model,
            endgame_tricks=5,
            time_budget=4.0,
            trump_model=tm,
        )

    # add players
    app.add_player('random', AgentRandomSchieber())
    app.add_player('rule_based', AgentRuleBasedSchieber())
    app.add_player('ismcts', AgentISMCTS(
        belief_model=belief_model,
        card_belief_model=card_belief_model,
        endgame_tricks=5,
        time_budget=4.0,
    ))
    app.add_player('neural_ismcts', make_best_agent(with_trump_model=False))
    if play_model is not None:
        app.add_player('policy', AgentPolicy(play_model=play_model))
    # Upgrade the default tournament endpoints ('mcts' and 'mcts_ml') to the strongest agent
    app.add_player('mcts', make_best_agent(with_trump_model=False))
    app.add_player('mcts_ml', make_best_agent(with_trump_model=True))
    # Keep the original plain determinization MCTS available for comparison
    app.add_player('mcts_determinization', AgentDeterminizationMCTS(time_budget=4.0))

    return app


def load_trump_model():
    """The trained trump model, or None (rule based trump) if it cannot be loaded, so the service always starts."""
    try:
        return TrumpModel.load()
    except Exception:
        logging.getLogger(__name__).warning('No trump model at %s, selecting trump rule based',
                                            default_model_path(), exc_info=True)
        return None


def load_belief_model():
    """The trained neural trump model used as fallback belief model, or None if unavailable."""
    path = Path(os.environ.get(BELIEF_MODEL_PATH_ENV, DEFAULT_BELIEF_MODEL_PATH))
    try:
        return TrumpModel.load(path)
    except Exception:
        logging.getLogger(__name__).warning('No trump belief model at %s', path, exc_info=True)
        return None


def load_card_belief_model():
    """The trained Card-Location Belief Network, or None if unavailable."""
    try:
        return BeliefModel.load()
    except Exception:
        logging.getLogger(__name__).warning('No card belief model at %s, falling back to trump belief',
                                            default_card_belief_model_path(), exc_info=True)
        return None


def load_play_model():
    """The trained Policy+Value card-play model, or None if it cannot be loaded, so the service always starts."""
    try:
        return PlayModel.load()
    except Exception:
        logging.getLogger(__name__).warning('No play model at %s, falling back to ISMCTS without neural priors',
                                            default_play_model_path(), exc_info=True)
        return None


if __name__ == '__main__':
    app = create_app()
    app.run()
