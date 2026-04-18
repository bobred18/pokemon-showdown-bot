"""
Action space for the RL agent.

9 discrete actions:
  0-3  use move slot 0-3   (index into battle.available_moves)
  4-8  switch to slot 0-4  (index into battle.available_switches)

get_action_mask() returns a bool[9] where True = legal this turn.
action_to_order()  converts an integer action to a poke-env BattleOrder.
"""

import numpy as np
from poke_env.battle import AbstractBattle
from poke_env.player import Player

ACTION_SPACE_SIZE = 9   # 4 moves + 5 switches
N_MOVES = 4
N_SWITCHES = 5


def get_action_mask(battle: AbstractBattle) -> np.ndarray:
    """
    Returns a bool[9] mask. True = action is legal this turn.

    Move slots  (0-3): legal when not forced to switch AND the slot exists.
    Switch slots (4-8): legal when not trapped AND the slot exists,
                        OR when force-switching (must switch, moves blocked).
    """
    mask = np.zeros(ACTION_SPACE_SIZE, dtype=bool)

    force_switch = bool(battle.force_switch)
    trapped = bool(battle.trapped)

    # Move actions — blocked during force-switch
    if not force_switch:
        for i, _ in enumerate(battle.available_moves[:N_MOVES]):
            mask[i] = True

    # Switch actions — blocked when trapped (unless force-switch overrides)
    can_switch = force_switch or not trapped
    if can_switch:
        for i, _ in enumerate(battle.available_switches[:N_SWITCHES]):
            mask[N_MOVES + i] = True

    # Safety: if somehow everything is masked (e.g. all moves disabled + trapped),
    # fall back to move 0 to avoid an all-false mask that would break sampling.
    if not mask.any():
        mask[0] = True

    return mask


def action_to_order(action: int, battle: AbstractBattle):
    """
    Convert an integer action to a poke-env BattleOrder.
    Assumes action is legal (i.e. mask[action] is True).
    """
    if action < N_MOVES:
        move = battle.available_moves[action]
        return Player.create_order(move)
    else:
        switch_idx = action - N_MOVES
        mon = battle.available_switches[switch_idx]
        return Player.create_order(mon)
