"""
Observation encoder: converts a poke-env Battle object into a flat float32
numpy array suitable for feeding into a neural network.

Observation layout (~1082 dims):
  - 6 friendly Pokemon × 78 features  = 468
  - 6 opponent Pokemon × 78 features  = 468
  - 4 available moves × 28 features   = 112
  - battle state                       =  34
  Total                                = 1082
"""

import csv
import os
import numpy as np
from typing import Optional, List

from poke_env.battle import AbstractBattle, Pokemon, Move
from poke_env.battle.pokemon_type import PokemonType
from poke_env.battle import SideCondition, Weather, Field, Status

# ---------------------------------------------------------------------------
# Type chart
# ---------------------------------------------------------------------------

# 18 standard competitive types (same order as CSV columns)
TYPES: List[PokemonType] = [
    PokemonType.NORMAL,   PokemonType.FIRE,     PokemonType.WATER,
    PokemonType.ELECTRIC, PokemonType.GRASS,    PokemonType.ICE,
    PokemonType.FIGHTING, PokemonType.POISON,   PokemonType.GROUND,
    PokemonType.FLYING,   PokemonType.PSYCHIC,  PokemonType.BUG,
    PokemonType.ROCK,     PokemonType.GHOST,    PokemonType.DRAGON,
    PokemonType.DARK,     PokemonType.STEEL,    PokemonType.FAIRY,
]
N_TYPES = len(TYPES)
TYPE_TO_IDX = {t: i for i, t in enumerate(TYPES)}

def _load_type_chart() -> np.ndarray:
    """Returns an (18, 18) matrix where chart[atk][def] = effectiveness multiplier."""
    chart = np.ones((N_TYPES, N_TYPES), dtype=np.float32)
    path = os.path.join(os.path.dirname(__file__), "../resources/effectiveness_chart.csv")
    path = os.path.normpath(path)

    abbr_to_idx = {
        "Nor": 0,  "Fir": 1,  "Wat": 2,  "Ele": 3,  "Gra": 4,  "Ice": 5,
        "Fig": 6,  "Poi": 7,  "Gro": 8,  "Fly": 9,  "Psy": 10, "Bug": 11,
        "Roc": 12, "Gho": 13, "Dra": 14, "Dar": 15, "Ste": 16, "Fai": 17,
    }
    type_name_to_idx = {
        "Normal": 0,  "Fire": 1,    "Water": 2,   "Electric": 3,
        "Grass": 4,   "Ice": 5,     "Fighting": 6, "Poison": 7,
        "Ground": 8,  "Flying": 9,  "Psychic": 10, "Bug": 11,
        "Rock": 12,   "Ghost": 13,  "Dragon": 14,  "Dark": 15,
        "Steel": 16,  "Fairy": 17,
    }

    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)  # "ATTACK ↴", Nor, Fir, ...
        col_abbrs = header[1:]  # skip the label cell

        for row in reader:
            if not row:
                continue
            atk_name = row[0].strip()
            if atk_name not in type_name_to_idx:
                continue
            atk_idx = type_name_to_idx[atk_name]
            for col_i, cell in enumerate(row[1:]):
                cell = cell.strip()
                if col_i >= len(col_abbrs):
                    break
                def_abbr = col_abbrs[col_i].strip()
                if def_abbr not in abbr_to_idx:
                    continue
                def_idx = abbr_to_idx[def_abbr]
                if cell == "2":
                    chart[atk_idx][def_idx] = 2.0
                elif cell == "½":
                    chart[atk_idx][def_idx] = 0.5
                elif cell == "0":
                    chart[atk_idx][def_idx] = 0.0
                # empty → leave as 1.0
    return chart

TYPE_CHART = _load_type_chart()  # (18, 18) loaded once at import


def type_effectiveness(atk_type: PokemonType, defender: Optional[Pokemon]) -> float:
    """Multiplier for atk_type attacking defender (accounts for dual types)."""
    if atk_type not in TYPE_TO_IDX or defender is None:
        return 1.0
    atk_idx = TYPE_TO_IDX[atk_type]
    mult = 1.0
    for def_type in defender.types:
        if def_type is not None and def_type in TYPE_TO_IDX:
            mult *= TYPE_CHART[atk_idx][TYPE_TO_IDX[def_type]]
    return mult


def defensive_matchup_vector(pokemon: Optional[Pokemon]) -> np.ndarray:
    """18-dim vector: for each attack type, effectiveness against this Pokemon."""
    vec = np.ones(N_TYPES, dtype=np.float32)
    if pokemon is None:
        return vec
    for atk_i, atk_type in enumerate(TYPES):
        mult = 1.0
        for def_type in pokemon.types:
            if def_type is not None and def_type in TYPE_TO_IDX:
                mult *= TYPE_CHART[atk_i][TYPE_TO_IDX[def_type]]
        vec[atk_i] = mult
    return vec


# ---------------------------------------------------------------------------
# Per-Pokemon encoder  (78 dims)
# ---------------------------------------------------------------------------

STAT_KEYS = ["hp", "atk", "def", "spa", "spd", "spe"]
BOOST_KEYS = ["atk", "def", "spa", "spd", "spe", "accuracy", "evasion"]
STATUSES = [Status.BRN, Status.FRZ, Status.PAR, Status.PSN, Status.SLP, Status.TOX]
# FNT is handled via the fainted flag

_POKEMON_DIM = 1 + 6 + 7 + 18 + 18 + 7 + 3 + 18  # = 78
POKEMON_DIM = _POKEMON_DIM


def embed_pokemon(
    pokemon: Optional[Pokemon],
    opponent_active: Optional[Pokemon],
) -> np.ndarray:
    """
    78-dim vector for one Pokemon. Pass opponent_active to compute the
    defensive matchup feature relative to the current opponent.
    Unknown/unrevealed Pokemon are all-zeros.
    """
    vec = np.zeros(_POKEMON_DIM, dtype=np.float32)

    if pokemon is None or (not pokemon.revealed and not pokemon.active):
        return vec  # unknown slot

    i = 0

    # HP fraction (1)
    vec[i] = pokemon.current_hp_fraction
    i += 1

    # Stats / 255 (6)  — 255 is Blissey's HP, the max base stat
    for key in STAT_KEYS:
        base = pokemon.base_stats.get(key, 0)
        vec[i] = base / 255.0
        i += 1

    # Status one-hot (7: none + 6 statuses)
    if pokemon.status is None or pokemon.fainted:
        vec[i] = 1.0  # no status
    else:
        for j, s in enumerate(STATUSES):
            if pokemon.status == s:
                vec[i + 1 + j] = 1.0
                break
        else:
            vec[i] = 1.0  # unknown status → treat as none
    i += 7

    # Types multi-hot (18)
    for t in pokemon.types:
        if t is not None and t in TYPE_TO_IDX:
            vec[i + TYPE_TO_IDX[t]] = 1.0
    i += 18

    # Tera type one-hot (18)
    tera = getattr(pokemon, "tera_type", None)
    if tera is not None and tera in TYPE_TO_IDX:
        vec[i + TYPE_TO_IDX[tera]] = 1.0
    i += 18

    # Stat boosts mapped to [0, 1]: (boost + 6) / 12  (-6→0, 0→0.5, +6→1)
    for key in BOOST_KEYS:
        vec[i] = (pokemon.boosts.get(key, 0) + 6) / 12.0
        i += 1

    # Flags: active, fainted, revealed (3)
    vec[i]     = float(pokemon.active)
    vec[i + 1] = float(pokemon.fainted)
    vec[i + 2] = float(pokemon.revealed)
    i += 3

    # Defensive matchup vector vs current opponent (18) — normalise to [0, 1]
    vec[i:i + 18] = defensive_matchup_vector(pokemon) / 4.0
    i += 18

    assert i == _POKEMON_DIM
    return vec


# ---------------------------------------------------------------------------
# Per-move encoder  (28 dims)
# ---------------------------------------------------------------------------

from poke_env.battle.move_category import MoveCategory

MOVE_CATEGORIES = [MoveCategory.PHYSICAL, MoveCategory.SPECIAL, MoveCategory.STATUS]
_MOVE_DIM = 1 + 1 + 18 + 3 + 1 + 1 + 1 + 1 + 1  # = 28
MOVE_DIM = _MOVE_DIM


def embed_move(
    move: Optional[Move],
    user: Optional[Pokemon],
    opponent: Optional[Pokemon],
    disabled: bool = False,
) -> np.ndarray:
    """28-dim vector for one move slot. Zero-vector for empty/unknown slots."""
    vec = np.zeros(_MOVE_DIM, dtype=np.float32)

    if move is None:
        return vec

    i = 0

    # Base power / 200 (1)
    vec[i] = move.base_power / 200.0
    i += 1

    # Accuracy (1) — poke-env returns 0-1 float; 0 means "always hits", treat as 1.0
    acc = move.accuracy
    vec[i] = 1.0 if acc == 0 else float(acc)
    i += 1

    # Move type one-hot (18)
    if move.type in TYPE_TO_IDX:
        vec[i + TYPE_TO_IDX[move.type]] = 1.0
    i += 18

    # Category one-hot (3)
    if move.category in MOVE_CATEGORIES:
        vec[i + MOVE_CATEGORIES.index(move.category)] = 1.0
    i += 3

    # Priority / 7 (1)
    try:
        vec[i] = move.priority / 7.0
    except (KeyError, TypeError):
        vec[i] = 0.0
    i += 1

    # PP fraction (1)
    max_pp = move.max_pp
    vec[i] = (move.current_pp / max_pp) if max_pp else 0.0
    i += 1

    # Type effectiveness vs opponent active (1)
    vec[i] = type_effectiveness(move.type, opponent) / 4.0  # max is 4x → normalise
    i += 1

    # STAB (1)
    if user is not None and move.type in (user.type_1, user.type_2):
        vec[i] = 1.0
    i += 1

    # Disabled (1)
    vec[i] = float(disabled)
    i += 1

    assert i == _MOVE_DIM
    return vec


# ---------------------------------------------------------------------------
# Battle state encoder  (~34 dims)
# ---------------------------------------------------------------------------

TRACKED_WEATHER = [
    Weather.SUNNYDAY, Weather.DESOLATELAND,
    Weather.RAINDANCE, Weather.PRIMORDIALSEA,
    Weather.SANDSTORM,
    Weather.HAIL, Weather.SNOWSCAPE,
]
TRACKED_TERRAIN = [
    Field.ELECTRIC_TERRAIN, Field.GRASSY_TERRAIN,
    Field.MISTY_TERRAIN,    Field.PSYCHIC_TERRAIN,
    Field.TRICK_ROOM,
]
TRACKED_SIDE_CONDITIONS = [
    SideCondition.STEALTH_ROCK,
    SideCondition.SPIKES,
    SideCondition.TOXIC_SPIKES,
    SideCondition.STICKY_WEB,
    SideCondition.REFLECT,
    SideCondition.LIGHT_SCREEN,
    SideCondition.AURORA_VEIL,
    SideCondition.TAILWIND,
]
_BATTLE_STATE_DIM = (
    len(TRACKED_WEATHER) + 1      # weather + "none" flag
    + len(TRACKED_TERRAIN) + 1    # terrain + "none" flag
    + len(TRACKED_SIDE_CONDITIONS) * 2  # ours + opponent
    + 5                            # turn, force_switch, trapped, can_tera, can_mega
)
BATTLE_STATE_DIM = _BATTLE_STATE_DIM


def embed_battle_state(battle: AbstractBattle) -> np.ndarray:
    vec = np.zeros(_BATTLE_STATE_DIM, dtype=np.float32)
    i = 0

    # Weather (8: 7 tracked + 1 none)
    weather_active = False
    for j, w in enumerate(TRACKED_WEATHER):
        if w in battle.weather:
            vec[i + j] = 1.0
            weather_active = True
    if not weather_active:
        vec[i + len(TRACKED_WEATHER)] = 1.0
    i += len(TRACKED_WEATHER) + 1

    # Terrain / field (6: 5 tracked + 1 none)
    terrain_active = False
    for j, f in enumerate(TRACKED_TERRAIN):
        if f in battle.fields:
            vec[i + j] = 1.0
            terrain_active = True
    if not terrain_active:
        vec[i + len(TRACKED_TERRAIN)] = 1.0
    i += len(TRACKED_TERRAIN) + 1

    # Our side conditions (8) — spikes/toxic spikes have stacking layers
    for j, sc in enumerate(TRACKED_SIDE_CONDITIONS):
        val = battle.side_conditions.get(sc, 0)
        vec[i + j] = val / 3.0  # spikes max is 3, others are 0/1
    i += len(TRACKED_SIDE_CONDITIONS)

    # Opponent side conditions (8)
    for j, sc in enumerate(TRACKED_SIDE_CONDITIONS):
        val = battle.opponent_side_conditions.get(sc, 0)
        vec[i + j] = val / 3.0
    i += len(TRACKED_SIDE_CONDITIONS)

    # Misc (5)
    vec[i]     = battle.turn / 100.0
    vec[i + 1] = float(bool(battle.force_switch))
    vec[i + 2] = float(bool(battle.trapped))
    vec[i + 3] = float(bool(getattr(battle, 'can_tera', False)))
    vec[i + 4] = float(bool(getattr(battle, 'can_mega_evolve', False)))
    i += 5

    assert i == _BATTLE_STATE_DIM
    return vec


# ---------------------------------------------------------------------------
# Top-level encoder
# ---------------------------------------------------------------------------

OBS_DIM = 6 * POKEMON_DIM + 6 * POKEMON_DIM + 4 * MOVE_DIM + BATTLE_STATE_DIM


def encode_battle(battle: AbstractBattle) -> np.ndarray:
    """
    Convert a battle state into a flat float32 observation vector.

    Layout:
      [0   : 468)  our 6 Pokemon (active first, then bench)
      [468 : 936)  opponent 6 Pokemon (active first, then bench)
      [936 : 1048) our 4 available moves
      [1048: 1082) battle state
    """
    obs_parts: List[np.ndarray] = []

    opp_active = battle.opponent_active_pokemon

    # Our Pokemon: active first, then bench (pad to 6 total)
    our_mons: List[Optional[Pokemon]] = []
    active = battle.active_pokemon
    our_mons.append(active)
    bench = [p for p in battle.team.values() if not p.active]
    our_mons.extend(bench)
    while len(our_mons) < 6:
        our_mons.append(None)

    for mon in our_mons[:6]:
        obs_parts.append(embed_pokemon(mon, opp_active))

    # Opponent Pokemon: active first, then revealed bench (pad to 6)
    opp_mons: List[Optional[Pokemon]] = []
    if opp_active:
        opp_mons.append(opp_active)
    opp_bench = [p for p in battle.opponent_team.values() if not p.active]
    opp_mons.extend(opp_bench)
    while len(opp_mons) < 6:
        opp_mons.append(None)

    for mon in opp_mons[:6]:
        obs_parts.append(embed_pokemon(mon, active))

    # Our 4 move slots (pad to 4)
    moves = battle.available_moves
    disabled = getattr(battle, 'force_switch', False)
    for j in range(4):
        move = moves[j] if j < len(moves) else None
        # When force-switching, move slots aren't usable
        obs_parts.append(embed_move(
            None if disabled else move,
            active,
            opp_active,
        ))

    # Battle state
    obs_parts.append(embed_battle_state(battle))

    obs = np.concatenate(obs_parts)
    assert obs.shape[0] == OBS_DIM, f"Expected {OBS_DIM} dims, got {obs.shape[0]}"
    return obs
