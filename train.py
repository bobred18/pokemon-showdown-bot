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
import time
import logging
import numpy as np
from datetime import datetime
from poke_env.player import RandomPlayer
from poke_env.player import MaxBasePowerPlayer
from poke_env import LocalhostServerConfiguration
from poke_env.ps_client import AccountConfiguration
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv

from bot.training.env import make_env
from bot.players.type_matchup_player import TypeMatchupPlayer

OPPONENTS = {
    "random": RandomPlayer,
    "max_damage": MaxBasePowerPlayer,
    "type_matchup": TypeMatchupPlayer,
}


def _make_env_fn(opponent_name: str, env_kwargs: dict, idx: int, stagger_s: float):
    """
    Factory that constructs one env (opponent + wrapper) inside a subprocess.
    Must be top-level so SubprocVecEnv can pickle it on Windows (spawn).

    `idx` + `stagger_s` stagger websocket logins to avoid a storm on the local
    PS server (each env opens 3 clients: opponent + agent1 + agent2).
    """
    def _init():
        if stagger_s > 0:
            time.sleep(idx * stagger_s)
        opponent_cls = OPPONENTS[opponent_name]
        # Force a random username suffix — Player defaults to a per-process
        # counter, which collides across subprocess workers.
        opp_account = AccountConfiguration.generate(opponent_cls.__name__, rand=True)
        opponent = opponent_cls(account_configuration=opp_account, **env_kwargs)
        return make_env(opponent, **env_kwargs)
    return _init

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
    parser.add_argument("--n-envs", type=int, default=8,
                        help="Number of parallel env subprocesses")
    parser.add_argument("--n-steps", type=int, default=256,
                        help="Rollout length per env (total = n-steps * n-envs)")
    parser.add_argument("--serial", action="store_true",
                        help="Use DummyVecEnv instead of SubprocVecEnv (debug)")
    parser.add_argument("--stagger", type=float, default=2.0,
                        help="Seconds to stagger each worker's login (avoid PS server storm)")
    parser.add_argument("--load-path", default=None,
                        help="Resume training from this saved model (.zip path, no extension)")
    args = parser.parse_args()

    opponent_cls = OPPONENTS[args.opponent]

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_path = f"{args.save_path}_{args.opponent}_{timestamp}"
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)

    server_cfg = LocalhostServerConfiguration
    shared = dict(battle_format="gen9randombattle",
                  server_configuration=server_cfg)

    print(f"Creating {args.n_envs} parallel train envs (opponent: {args.opponent}, "
          f"stagger={args.stagger}s)...")
    env_fns = [
        _make_env_fn(args.opponent, shared, i, args.stagger)
        for i in range(args.n_envs)
    ]
    VecCls = DummyVecEnv if args.serial else SubprocVecEnv
    train_env = VecCls(env_fns)

    # Eval env stays single-process — the callback inspects internal battle state.
    # Build it AFTER train env so it doesn't pile onto the startup login storm.
    eval_account = AccountConfiguration.generate(opponent_cls.__name__, rand=True)
    eval_opponent = opponent_cls(account_configuration=eval_account, **shared)
    eval_env = make_env(eval_opponent, **shared)

    print("Building model...")
    if args.load_path:
        print(f"Resuming from {args.load_path}...")
        model = MaskablePPO.load(args.load_path, env=train_env)
    else:
        model = MaskablePPO(
            policy="MlpPolicy",
            env=train_env,
            verbose=0,
            learning_rate=3e-4,
            n_steps=args.n_steps,
            batch_size=64,
            n_epochs=4,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.01,
            policy_kwargs=dict(net_arch=[256, 256]),
        )

    callback = WinRateCallback(
        eval_env=eval_env,
        eval_freq=args.eval_freq,
        n_eval_episodes=args.n_eval_episodes,
    )

    print(f"Training for {args.timesteps:,} steps...")
    model.learn(total_timesteps=args.timesteps, callback=callback, progress_bar=True)

    model.save(save_path)
    print(f"Model saved to {save_path}.zip")

    train_env.close()
    eval_env.close()


if __name__ == "__main__":
    main()
