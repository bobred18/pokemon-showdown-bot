"""
Gymnasium-compatible Pokemon Showdown environment for RL training.

Architecture:
  - PokemonEnv subclasses SinglesEnv (poke-env's PettingZoo multi-agent env)
  - SingleAgentWrapper converts it to a standard single-agent Gymnasium env
  - The agent plays as agent1; agent2 is the opponent (any Player subclass)

Usage:
  from bot.training.env import make_env
  from poke_env.player import RandomPlayer

  env = make_env(opponent=RandomPlayer(...))
  obs, info = env.reset()
  obs, reward, terminated, truncated, info = env.step(action)
  # obs["observation"]  → float32[1083]
  # obs["action_mask"]  → int64[9]
"""

import gymnasium as gym
import numpy as np
from gymnasium.spaces import Box, Discrete
from poke_env.battle import AbstractBattle
from poke_env.battle.pokemon_type import PokemonType
from poke_env.environment import SinglesEnv, SingleAgentWrapper
from poke_env.player import Player
from poke_env.player.battle_order import (
    BattleOrder, DefaultBattleOrder, ForfeitBattleOrder, SingleBattleOrder
)
from poke_env.battle import Move, Pokemon

from bot.training.obs_encoder import encode_battle, OBS_DIM
from bot.training.action_encoder import (
    get_action_mask, action_to_order as _action_to_order,
    ACTION_SPACE_SIZE, N_MOVES,
)

# Reward weights — tunable
_FAINTED_VALUE  = 2.0   # per fainted mon (ours = negative, theirs = positive)
_HP_VALUE       = 1.0   # per HP fraction across full team
_VICTORY_VALUE  = 30.0  # sparse win/loss signal


class PokemonEnv(SinglesEnv):
    """
    Subclasses poke-env's SinglesEnv with our 9-action space, 1083-dim obs,
    and composite reward (HP delta + fainted + win/loss).
    """

    def __init__(self, **kwargs):
        kwargs.setdefault("battle_format", "gen9randombattle")
        super().__init__(**kwargs)

        # Override action spaces to our 9-action scheme
        self.action_spaces = {
            agent: Discrete(ACTION_SPACE_SIZE)
            for agent in self.possible_agents
        }
        # observation_spaces setter auto-wraps raw Box in Dict{"observation", "action_mask"}
        self.observation_spaces = {
            agent: Box(low=0.0, high=1.0, shape=(OBS_DIM,), dtype=np.float32)
            for agent in self.possible_agents
        }

    # ------------------------------------------------------------------
    # Core abstract methods required by PokeEnv
    # ------------------------------------------------------------------

    def embed_battle(self, battle: AbstractBattle) -> np.ndarray:
        return encode_battle(battle)

    def calc_reward(self, battle: AbstractBattle) -> float:
        return self.reward_computing_helper(
            battle,
            fainted_value=_FAINTED_VALUE,
            hp_value=_HP_VALUE,
            victory_value=_VICTORY_VALUE,
        )

    @staticmethod
    def get_action_space_size(gen: int) -> int:
        return ACTION_SPACE_SIZE

    @staticmethod
    def get_action_mask(battle: AbstractBattle):
        return get_action_mask(battle).astype(np.int64).tolist()

    @staticmethod
    def action_to_order(
        action: np.int64,
        battle: AbstractBattle,
        fake: bool = False,
        strict: bool = True,
    ) -> BattleOrder:
        try:
            return _action_to_order(int(action), battle)
        except (IndexError, ValueError):
            # Fallback: choose any legal move
            if battle.available_moves:
                return Player.create_order(battle.available_moves[0])
            if battle.available_switches:
                return Player.create_order(battle.available_switches[0])
            return DefaultBattleOrder()

    @staticmethod
    def order_to_action(
        order: BattleOrder,
        battle: AbstractBattle,
        fake: bool = False,
        strict: bool = True,
    ) -> np.int64:
        """Convert a BattleOrder back to an integer action (used for the opponent)."""
        if isinstance(order, (DefaultBattleOrder, ForfeitBattleOrder)):
            return np.int64(0)
        if not isinstance(order, SingleBattleOrder):
            return np.int64(0)

        target = order.order
        if isinstance(target, Move):
            for i, m in enumerate(battle.available_moves[:N_MOVES]):
                if m.id == target.id:
                    return np.int64(i)
        elif isinstance(target, Pokemon):
            for i, mon in enumerate(battle.available_switches[:5]):
                if mon.species == target.species:
                    return np.int64(N_MOVES + i)

        # Fallback: first legal action
        mask = get_action_mask(battle)
        legal = int(np.argmax(mask))
        return np.int64(legal)


class MaskableWrapper(gym.Wrapper):
    """
    Flattens the Dict observation from SingleAgentWrapper into a plain Box,
    and exposes action_masks() so MaskablePPO can read the legal-action mask.
    """

    def __init__(self, env: SingleAgentWrapper):
        super().__init__(env)
        inner_obs = env.observation_space
        self.observation_space = inner_obs["observation"]
        self._last_mask = np.ones(ACTION_SPACE_SIZE, dtype=np.int64)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._last_mask = obs["action_mask"]
        return obs["observation"], info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._last_mask = obs["action_mask"]
        return obs["observation"], reward, terminated, truncated, info

    def action_masks(self) -> np.ndarray:
        return self._last_mask.astype(bool)


def make_env(opponent: Player, **env_kwargs) -> MaskableWrapper:
    """
    Returns a MaskablePPO-compatible Gymnasium env.

    Observation: np.float32[1083], all values in [0, 1]
    action_masks(): bool[9], True = legal this turn
    """
    env_kwargs.setdefault("battle_format", "gen9randombattle")
    env = PokemonEnv(**env_kwargs)
    wrapped = SingleAgentWrapper(env, opponent)
    return MaskableWrapper(wrapped)
