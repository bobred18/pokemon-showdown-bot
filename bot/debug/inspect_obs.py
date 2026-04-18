"""
Run one battle and pretty-print the observation vector from the first turn.
Usage: python -X utf8 inspect_obs.py
"""
import asyncio
import numpy as np
from poke_env.player import RandomPlayer
from poke_env import LocalhostServerConfiguration
from bot.training.obs_encoder import (
    encode_battle, OBS_DIM, POKEMON_DIM, MOVE_DIM,
    TYPES, STAT_KEYS, BOOST_KEYS, STATUSES,
    TRACKED_WEATHER, TRACKED_TERRAIN, TRACKED_SIDE_CONDITIONS,
)

snapshot = {}

class InspectPlayer(RandomPlayer):
    def choose_move(self, battle):
        if "obs" not in snapshot:
            snapshot["obs"]        = encode_battle(battle)
            snapshot["turn"]       = battle.turn
            snapshot["our_mons"]   = [battle.active_pokemon] + [
                p for p in battle.team.values() if not p.active
            ]
            snapshot["opp_active"] = battle.opponent_active_pokemon
            snapshot["opp_bench"]  = [p for p in battle.opponent_team.values() if not p.active]
            snapshot["moves"]      = list(battle.available_moves)
        return self.choose_random_move(battle)


def print_pokemon_block(vec, label):
    i = 0
    print(f"\n  [{label}]")
    print(f"    HP fraction : {vec[i]:.3f}")
    i += 1
    stats = {k: round(vec[i+j] * 255) for j, k in enumerate(STAT_KEYS)}
    print(f"    Base stats  : " + "  ".join(f"{k}={v}" for k, v in stats.items()))
    i += 6
    status_names = ["none", "BRN", "FRZ", "PAR", "PSN", "SLP", "TOX"]
    print(f"    Status      : {status_names[int(np.argmax(vec[i:i+7]))]}")
    i += 7
    types_on = [TYPES[j].name for j in range(18) if vec[i+j] > 0.5]
    print(f"    Types       : {types_on or ['unknown']}")
    i += 18
    tera_on = [TYPES[j].name for j in range(18) if vec[i+j] > 0.5]
    print(f"    Tera type   : {tera_on[0] if tera_on else 'none'}")
    i += 18
    boosts = {k: round(vec[i+j] * 6, 1) for j, k in enumerate(BOOST_KEYS)}
    nonzero_boosts = {k: v for k, v in boosts.items() if abs(v) > 0.01}
    print(f"    Boosts      : {nonzero_boosts or 'none'}")
    i += 7
    print(f"    active={int(vec[i])}  fainted={int(vec[i+1])}  revealed={int(vec[i+2])}")
    i += 3
    dm = {TYPES[j].name: round(vec[i+j] * 4, 2) for j in range(18) if abs(vec[i+j] * 4 - 1.0) > 0.01}
    print(f"    Def matchup : {dm or 'all 1x'}")


def print_move_block(vec, label):
    bp  = round(vec[0] * 200)
    acc = round(vec[1] * 100)  # vec[1] is 0-1, *100 gives percent
    type_on = [TYPES[j].name for j in range(18) if vec[2+j] > 0.5]
    cats = ["PHYSICAL", "SPECIAL", "STATUS"]
    cat_hot = vec[20:23]
    cat = cats[int(np.argmax(cat_hot))] if cat_hot.max() > 0.5 else "?"
    priority      = round(vec[23] * 7)
    pp_frac       = round(vec[24], 2)
    effectiveness = round(vec[25] * 4, 2)
    stab          = bool(vec[26] > 0.5)
    disabled      = bool(vec[27] > 0.5)

    if bp == 0 and not type_on:
        print(f"\n  [{label}] (empty slot)")
        return
    print(f"\n  [{label}]")
    print(f"    Type / Cat  : {type_on[0] if type_on else '?'} / {cat}")
    print(f"    Power / Acc : {bp} / {int(acc)}%")
    print(f"    vs Opponent : {effectiveness}x  STAB={stab}  Priority={priority}  PP={pp_frac:.0%}")
    print(f"    Disabled    : {disabled}")


def print_battle_state(vec):
    i = 0
    weather_names = [w.name for w in TRACKED_WEATHER] + ["NONE"]
    print(f"  Weather  : {weather_names[int(np.argmax(vec[i:i+len(weather_names)]))]}")
    i += len(weather_names)
    terrain_names = [f.name for f in TRACKED_TERRAIN] + ["NONE"]
    print(f"  Terrain  : {terrain_names[int(np.argmax(vec[i:i+len(terrain_names)]))]}")
    i += len(terrain_names)
    our_sc = {sc.name: round(vec[i+j]*3, 1) for j, sc in enumerate(TRACKED_SIDE_CONDITIONS) if vec[i+j] > 0.01}
    print(f"  Our hazards : {our_sc or 'none'}")
    i += len(TRACKED_SIDE_CONDITIONS)
    opp_sc = {sc.name: round(vec[i+j]*3, 1) for j, sc in enumerate(TRACKED_SIDE_CONDITIONS) if vec[i+j] > 0.01}
    print(f"  Opp hazards : {opp_sc or 'none'}")
    i += len(TRACKED_SIDE_CONDITIONS)
    print(f"  Turn={round(vec[i]*100)}  force_switch={bool(vec[i+1]>0.5)}  trapped={bool(vec[i+2]>0.5)}")
    print(f"  can_tera={bool(vec[i+3]>0.5)}  can_mega={bool(vec[i+4]>0.5)}")


async def main():
    p1 = InspectPlayer(battle_format="gen9randombattle", server_configuration=LocalhostServerConfiguration)
    p2 = RandomPlayer(battle_format="gen9randombattle", server_configuration=LocalhostServerConfiguration)
    await p1.battle_against(p2, n_battles=1)

    obs        = snapshot["obs"]
    our_mons   = snapshot["our_mons"]
    opp_active = snapshot["opp_active"]
    opp_bench  = snapshot["opp_bench"]
    moves      = snapshot["moves"]

    print("=" * 60)
    print(f"OBSERVATION VECTOR  shape={obs.shape}")
    print(f"min={obs.min():.4f}  max={obs.max():.4f}  NaN={np.isnan(obs).sum()}")
    print(f"Turn {snapshot['turn']}:  {our_mons[0].species}  vs  "
          f"{opp_active.species if opp_active else '?'}")
    print("=" * 60)

    print("\n-- OUR TEAM --")
    for idx in range(6):
        block = obs[idx * POKEMON_DIM : (idx+1) * POKEMON_DIM]
        label = our_mons[idx].species if idx < len(our_mons) else "empty"
        if idx == 0:
            label += " (active)"
        print_pokemon_block(block, label)

    print("\n-- OPPONENT TEAM --")
    opp_mons = ([opp_active] if opp_active else []) + opp_bench
    base = 6 * POKEMON_DIM
    for idx in range(6):
        block = obs[base + idx * POKEMON_DIM : base + (idx+1) * POKEMON_DIM]
        label = opp_mons[idx].species + (" (active)" if opp_mons[idx].active else " (seen)") \
                if idx < len(opp_mons) else "unknown"
        print_pokemon_block(block, label)

    print("\n-- AVAILABLE MOVES --")
    move_base = 12 * POKEMON_DIM
    for idx in range(4):
        block = obs[move_base + idx * MOVE_DIM : move_base + (idx+1) * MOVE_DIM]
        label = moves[idx].id if idx < len(moves) else f"slot {idx+1} (empty)"
        print_move_block(block, label)

    print("\n-- BATTLE STATE --")
    state_base = 12 * POKEMON_DIM + 4 * MOVE_DIM
    print_battle_state(obs[state_base:])


if __name__ == "__main__":
    asyncio.run(main())
