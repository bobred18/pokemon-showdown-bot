from poke_env.player import Player
from poke_env.battle import AbstractBattle, Pokemon

from bot.training.obs_encoder import type_effectiveness, defensive_matchup_vector, TYPE_TO_IDX


class TypeMatchupPlayer(Player):
    """
    Picks the move with the best (effectiveness x base_power) against the
    opponent's active Pokemon. When forced to switch, picks the team member
    that takes the least damage from the opponent's STAB types.
    """

    def _switch_score(self, mon: Pokemon, opponent: Pokemon) -> float:
        # Lower incoming multiplier = better. Sum the opponent's STAB types.
        def_vec = defensive_matchup_vector(mon)
        incoming = 0.0
        for t in opponent.types:
            if t is not None and t in TYPE_TO_IDX:
                incoming += def_vec[TYPE_TO_IDX[t]]
        return -incoming  # higher is better

    def _move_score(self, move, user, opponent) -> float:
        eff = type_effectiveness(move.type, opponent)
        stab = 1.5 if (user is not None and move.type in (user.type_1, user.type_2)) else 1.0
        return eff * stab * max(move.base_power, 1)

    def choose_move(self, battle: AbstractBattle):
        opp = battle.opponent_active_pokemon

        if battle.available_moves and opp is not None:
            best = max(
                battle.available_moves,
                key=lambda m: self._move_score(m, battle.active_pokemon, opp),
            )
            return self.create_order(best)

        if battle.available_switches and opp is not None:
            best = max(
                battle.available_switches,
                key=lambda m: self._switch_score(m, opp),
            )
            return self.create_order(best)

        return self.choose_random_move(battle)
