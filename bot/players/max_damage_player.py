from poke_env.player import Player
from poke_env.battle import AbstractBattle


class MaxDamagePlayer(Player):
    """
    Picks the move with the highest base power each turn.
    Falls back to a random move if no damaging moves are available.
    Switches randomly when forced.
    """

    def choose_move(self, battle: AbstractBattle):
        if battle.available_moves:
            best = max(battle.available_moves, key=lambda m: m.base_power)
            return self.create_order(best)
        return self.choose_random_move(battle)
