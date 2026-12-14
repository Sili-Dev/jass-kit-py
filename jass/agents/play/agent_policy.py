"""
Standalone supervised neural card-play agent (Exercise 11).
Plays instantly (~0.1 ms per card) using the trained PlayModel policy head.
"""
import logging
from typing import Callable, Optional

import numpy as np

from jass.agents.agent import Agent
from jass.agents.agent_rule_based_schieber import AgentRuleBasedSchieber
from jass.agents.play.play_model import PlayModel
from jass.agents.trump.trump_model import TrumpModel
from jass.game.game_observation import GameObservation
from jass.game.rule_schieber import RuleSchieber


class AgentPolicy(Agent):
    """Plays cards directly from the trained policy network (Exercise 11)."""

    def __init__(
        self,
        play_model: Optional[PlayModel] = None,
        trump_model: Optional[TrumpModel] = None,
        trump_selector: Optional[Callable[[GameObservation], int]] = None,
    ):
        self._logger = logging.getLogger(__name__)
        self._rule = RuleSchieber()
        self._play_model = play_model if play_model is not None else PlayModel.load()
        self._trump_model = trump_model
        self._trump_selector = trump_selector
        self._rule_based = AgentRuleBasedSchieber()

    def action_trump(self, obs: GameObservation) -> int:
        if self._trump_selector is not None:
            return int(self._trump_selector(obs))
        if self._trump_model is not None:
            return self._trump_model.action_trump(obs)
        return self._rule_based.action_trump(obs)

    def action_play_card(self, obs: GameObservation) -> int:
        valid = np.flatnonzero(self._rule.get_valid_cards_from_obs(obs))
        if len(valid) == 1:
            return int(valid[0])
        return self._play_model.action_play_card(obs)
