import numpy as np
from poke_env.player import Player
from poke_env.player.battle_order import DefaultBattleOrder
from poke_env.battle import AbstractBattle
from sb3_contrib import MaskablePPO

from bot.training.obs_encoder import encode_battle
from bot.training.action_encoder import get_action_mask, action_to_order


class PPOPlayer(Player):
    def __init__(self, model_path: str, **kwargs):
        super().__init__(**kwargs)
        self.model = MaskablePPO.load(model_path)

    def choose_move(self, battle: AbstractBattle):
        obs  = encode_battle(battle)
        mask = get_action_mask(battle)
        action, _ = self.model.predict(obs, action_masks=mask, deterministic=True)
        try:
            return action_to_order(int(action), battle)
        except (IndexError, ValueError):
            return self.choose_random_move(battle)
