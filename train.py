"""
Train a MaskablePPO agent to play Pokemon Showdown.

Usage:
    # Terminal 1 — start local server
    cd ../pokemon-showdown && node pokemon-showdown

    # Terminal 2 — train
    python train.py
    python train.py --timesteps 500000 --save-path models/ppo_v1

The agent trains via self-play against a RandomPlayer opponent.
Win rate is printed every eval interval.
"""

import argparse
import os
import logging
import numpy as np
from poke_env.player import RandomPlayer
from poke_env.player import MaxBasePowerPlayer
from poke_env import LocalhostServerConfiguration
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback

from bot.training.env import make_env
from bot.players.type_matchup_player import TypeMatchupPlayer

OPPONENTS = {
    "random": RandomPlayer,
    "max_damage": MaxBasePowerPlayer,
    "type_matchup": TypeMatchupPlayer,
}

logging.getLogger("poke_env").setLevel(logging.WARNING)


# ---------------------------------------------------------------------------
# Evaluation callback
# ---------------------------------------------------------------------------

class WinRateCallback(BaseCallback):
    """Prints win rate vs the training opponent every N steps."""

    def __init__(self, eval_env, eval_freq: int = 10_000, n_eval_episodes: int = 20):
        super().__init__()
        self.eval_env = eval_env
        self.eval_freq = eval_freq
        self.n_eval_episodes = n_eval_episodes
        self._next_eval = eval_freq

    def _on_step(self) -> bool:
        if self.num_timesteps < self._next_eval:
            return True
        self._next_eval += self.eval_freq

        wins = 0
        for _ in range(self.n_eval_episodes):
            obs, _ = self.eval_env.reset()
            done = False
            while not done:
                mask = self.eval_env.action_masks()
                action, _ = self.model.predict(obs, action_masks=mask, deterministic=True)
                obs, _, terminated, truncated, _ = self.eval_env.step(int(action))
                done = terminated or truncated
            # poke-env stores win/loss on the underlying battle
            battle = self.eval_env.env.env.battle1
            if battle and battle.won:
                wins += 1

        win_rate = wins / self.n_eval_episodes
        print(f"[{self.num_timesteps:>8} steps]  win rate: "
              f"{wins}/{self.n_eval_episodes} = {win_rate:.1%}")
        return True


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=100_000,
                        help="Total environment steps to train for")
    parser.add_argument("--save-path", default="models/ppo_pokemon",
                        help="Where to save the trained model")
    parser.add_argument("--eval-freq", type=int, default=10_000,
                        help="Evaluate win rate every N steps")
    parser.add_argument("--n-eval-episodes", type=int, default=20)
    parser.add_argument("--opponent", choices=list(OPPONENTS.keys()),
                        default="type_matchup",
                        help="Which opponent to train against")
    args = parser.parse_args()

    opponent_cls = OPPONENTS[args.opponent]

    os.makedirs(os.path.dirname(args.save_path) or ".", exist_ok=True)

    server_cfg = LocalhostServerConfiguration
    shared = dict(battle_format="gen9randombattle",
                  server_configuration=server_cfg)

    print(f"Creating environments (opponent: {args.opponent})...")
    train_opponent = opponent_cls(**shared)
    eval_opponent  = opponent_cls(**shared)

    train_env = make_env(train_opponent, **shared)
    eval_env  = make_env(eval_opponent,  **shared)

    print("Building model...")
    model = MaskablePPO(
        policy="MlpPolicy",
        env=train_env,
        verbose=0,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,          # small entropy bonus to encourage exploration
        policy_kwargs=dict(net_arch=[256, 256]),
    )

    callback = WinRateCallback(
        eval_env=eval_env,
        eval_freq=args.eval_freq,
        n_eval_episodes=args.n_eval_episodes,
    )

    print(f"Training for {args.timesteps:,} steps...")
    model.learn(total_timesteps=args.timesteps, callback=callback, progress_bar=True)

    model.save(args.save_path)
    print(f"Model saved to {args.save_path}.zip")

    train_env.close()
    eval_env.close()


if __name__ == "__main__":
    main()
