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
    play_model = load_play_model()

    # Best tournament agent: Neural-Augmented ISMCTS (Policy+Value v2 PUCT, rollout_weight=0.15,
    # belief-weighted determinization, 4-trick exact Alpha-Beta endgame, and TrumpNN), falling back
    # to ISMCTS if the play model is unavailable.
    def make_best_agent(use_trump_nn: bool = True):
        tm = belief_model if (use_trump_nn and belief_model is not None) else trump_model
        if play_model is not None:
            return AgentNeuralISMCTS(
                play_model=play_model,
                belief_model=belief_model,
                rollout_weight=0.15,
                endgame_tricks=5,
                time_budget=4.0,
                trump_model=tm,
            )
        return AgentISMCTS(belief_model=belief_model, endgame_tricks=5, time_budget=4.0, trump_model=tm)

    # add players
    app.add_player('random', AgentRandomSchieber())
    app.add_player('rule_based', AgentRuleBasedSchieber())
    app.add_player('ismcts', AgentISMCTS(belief_model=belief_model, endgame_tricks=5, time_budget=4.0))
    app.add_player('neural_ismcts', make_best_agent(use_trump_nn=True))
    if play_model is not None:
        app.add_player('policy', AgentPolicy(play_model=play_model, trump_model=belief_model))
    # Upgrade the default tournament endpoints ('mcts' and 'mcts_ml') to the strongest agent
    app.add_player('mcts', make_best_agent(use_trump_nn=True))
    app.add_player('mcts_ml', make_best_agent(use_trump_nn=True))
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
    """The trained neural trump model used for belief-weighted determinization, or None if unavailable."""
    path = Path(os.environ.get(BELIEF_MODEL_PATH_ENV, DEFAULT_BELIEF_MODEL_PATH))
    try:
        return TrumpModel.load(path)
    except Exception:
        logging.getLogger(__name__).warning('No belief model at %s, using uniform void-respecting determinization',
                                            path, exc_info=True)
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
