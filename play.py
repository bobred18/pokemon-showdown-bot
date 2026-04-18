"""
Run the trained PPO bot on the local server and accept challenges from you.

Steps:
  1. Start the server:  cd ../pokemon-showdown && node pokemon-showdown
  2. Run this script:   python play.py
  3. Open http://localhost:8000 in your browser
  4. Log in as any name (click the top-right user icon, type any username)
  5. Challenge "PPOBot" to a [Gen 9] Random Battle

The bot will accept and play using the trained model.
"""

import asyncio
import logging
import argparse
from poke_env import LocalhostServerConfiguration, AccountConfiguration
from bot.players.ppo_player import PPOPlayer

logging.getLogger("poke_env").setLevel(logging.WARNING)


async def main(model_path: str, username: str):
    bot = PPOPlayer(
        model_path=model_path,
        battle_format="gen9randombattle",
        server_configuration=LocalhostServerConfiguration,
        max_concurrent_battles=1,
        account_configuration=AccountConfiguration(username, None),
    )

    print(f"Bot '{username}' connected and waiting for challenges.")
    print(f"Open http://localhost:8000 in your browser, log in, and challenge '{username}'.")
    print("Press Ctrl+C to stop.\n")

    await bot.accept_challenges(None, n_challenges=1000)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/ppo_pokemon",
                        help="Path to saved model (without .zip)")
    parser.add_argument("--username", default="PPOBot",
                        help="Bot username on the server")
    args = parser.parse_args()

    asyncio.run(main(args.model, args.username))
