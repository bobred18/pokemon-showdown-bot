"""
Run local self-play battles between two bot players.

Usage:
    python run_battles.py [--n-battles 100] [--format gen9randombattle]

Requires the local Showdown server to be running:
    cd ../pokemon-showdown && node pokemon-showdown
"""

import asyncio
import argparse
from poke_env.player import RandomPlayer, cross_evaluate
from poke_env import LocalhostServerConfiguration

from bot.players import MaxDamagePlayer


async def main(n_battles: int, battle_format: str):
    p1 = RandomPlayer(
        battle_format=battle_format,
        server_configuration=LocalhostServerConfiguration,
        max_concurrent_battles=n_battles,
    )
    p2 = MaxDamagePlayer(
        battle_format=battle_format,
        server_configuration=LocalhostServerConfiguration,
        max_concurrent_battles=n_battles,
    )

    print(f"Running {n_battles} battles ({battle_format}): RandomPlayer vs MaxDamagePlayer")
    await p1.battle_against(p2, n_battles=n_battles)

    p1_wins = p1.n_won_battles
    p2_wins = p2.n_won_battles
    total = p1_wins + p2_wins

    print(f"\nResults after {total} battles:")
    print(f"  RandomPlayer  : {p1_wins} wins ({100*p1_wins/total:.1f}%)")
    print(f"  MaxDamagePlayer: {p2_wins} wins ({100*p2_wins/total:.1f}%)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-battles", type=int, default=20)
    parser.add_argument("--format", default="gen9randombattle")
    args = parser.parse_args()

    asyncio.run(main(args.n_battles, args.format))
