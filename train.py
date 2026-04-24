"""
Train a MaskablePPO agent to play Pokemon Showdown.

Usage:
    # BattleStream backend (fast — no WebSocket, no PS server needed)
    python train.py --backend stream --timesteps 500000

    # WebSocket backend — single server
    python train.py --timesteps 300000 --opponent random

    # WebSocket backend — multi-server sharding
    python train.py --server-ports 8000 8001 --n-envs 16 --timesteps 300000 --opponent random

    # Resume from checkpoint
    python train.py --load-path models/ppo_pokemon_random_20260419_143022 --opponent type_matchup
"""

import argparse
import atexit
import os
import socket
import subprocess
import time
import logging
import numpy as np
from datetime import datetime

from poke_env.player import RandomPlayer, MaxBasePowerPlayer
from poke_env.ps_client import AccountConfiguration, ServerConfiguration
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv

from bot.training.env import make_env
from bot.training.battlestream_env import BattleStreamEnv
from bot.players.type_matchup_player import TypeMatchupPlayer

OPPONENTS = {
    "random": RandomPlayer,
    "max_damage": MaxBasePowerPlayer,
    "type_matchup": TypeMatchupPlayer,
}

logging.getLogger("poke_env").setLevel(logging.WARNING)


# ---------------------------------------------------------------------------
# PS server management
# ---------------------------------------------------------------------------

def _make_server_cfg(port: int) -> ServerConfiguration:
    return ServerConfiguration(
        f"ws://localhost:{port}/showdown/websocket",
        "https://play.pokemonshowdown.com/action.php?",
    )


def _port_open(port: int) -> bool:
    try:
        with socket.create_connection(("localhost", port), timeout=1):
            return True
    except OSError:
        return False


def _launch_ps_servers(ports: list[int], ps_dir: str) -> list[subprocess.Popen]:
    """Start a PS server for each port that isn't already listening."""
    procs = []
    for port in ports:
        if _port_open(port):
            print(f"  Port {port}: already running, reusing.")
            continue
        print(f"  Port {port}: launching PS server...")
        proc = subprocess.Popen(
            ["node", "pokemon-showdown", "--no-security", str(port)],
            cwd=ps_dir,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        procs.append(proc)

    # Wait until all ports are accepting connections
    deadline = time.time() + 30
    for port in ports:
        while not _port_open(port):
            if time.time() > deadline:
                raise TimeoutError(f"PS server on port {port} didn't start within 30s")
            time.sleep(0.5)
        print(f"  Port {port}: ready.")

    return procs


# ---------------------------------------------------------------------------
# Env factory
# ---------------------------------------------------------------------------

def _make_env_fn(opponent_name: str, env_kwargs: dict, idx: int, stagger_s: float):
    """
    Factory called inside each SubprocVecEnv worker.
    Must be top-level (picklable) for Windows spawn.
    Stagger prevents a login storm on the PS server.
    """
    def _init():
        if stagger_s > 0:
            time.sleep(idx * stagger_s)
        opponent_cls = OPPONENTS[opponent_name]
        opp_account = AccountConfiguration.generate(opponent_cls.__name__, rand=True)
        opponent = opponent_cls(account_configuration=opp_account, **env_kwargs)
        return make_env(opponent, **env_kwargs)
    return _init


def _make_stream_env_fn(ps_dir: str):
    """Factory for BattleStreamEnv workers — no PS server or stagger needed."""
    def _init():
        return BattleStreamEnv(ps_dir=ps_dir)
    return _init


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
            info = {}
            while not done:
                mask = self.eval_env.action_masks()
                action, _ = self.model.predict(obs, action_masks=mask, deterministic=True)
                obs, _, terminated, truncated, info = self.eval_env.step(int(action))
                done = terminated or truncated
            # BattleStreamEnv puts won in info; websocket env uses battle attr
            if info.get("won") is True:
                wins += 1
            elif info.get("won") is None:
                try:
                    battle = self.eval_env.env.env.battle1
                    if battle and battle.won:
                        wins += 1
                except AttributeError:
                    pass

        win_rate = wins / self.n_eval_episodes
        print(f"[{self.num_timesteps:>8} steps]  win rate: "
              f"{wins}/{self.n_eval_episodes} = {win_rate:.1%}")
        return True


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=100_000)
    parser.add_argument("--save-path", default="models/ppo_pokemon")
    parser.add_argument("--eval-freq", type=int, default=10_000)
    parser.add_argument("--n-eval-episodes", type=int, default=20)
    parser.add_argument("--opponent", choices=list(OPPONENTS.keys()),
                        default="type_matchup")
    parser.add_argument("--n-envs", type=int, default=8,
                        help="Total parallel env workers (split across servers)")
    parser.add_argument("--n-steps", type=int, default=512,
                        help="Rollout steps per env per update")
    parser.add_argument("--serial", action="store_true",
                        help="DummyVecEnv instead of SubprocVecEnv (debug)")
    parser.add_argument("--stagger", type=float, default=2.0,
                        help="Seconds between each worker's login")
    parser.add_argument("--load-path", default=None,
                        help="Resume from this .zip checkpoint (no extension)")
    parser.add_argument("--server-ports", type=int, nargs="+", default=[8000],
                        help="PS server port(s). One server is auto-launched per port.")
    parser.add_argument("--ps-dir", default=".",
                        help="Path to the pokemon-showdown repo (default: current dir)")
    parser.add_argument("--backend", choices=["websocket", "stream"], default="websocket",
                        help="'stream' = BattleStream via Node subprocess (fast, no PS server); "
                             "'websocket' = poke-env WebSocket (default)")
    args = parser.parse_args()

    opponent_cls = OPPONENTS[args.opponent]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_path = f"{args.save_path}_{args.opponent}_{timestamp}"
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)

    VecCls = DummyVecEnv if args.serial else SubprocVecEnv

    # ---- BattleStream backend (fast path — no PS server) -------------------
    if args.backend == "stream":
        print(f"Backend: BattleStream (Node subprocess) — {args.n_envs} workers, "
              f"ps_dir={args.ps_dir}")
        env_fns = [_make_stream_env_fn(args.ps_dir) for _ in range(args.n_envs)]
        train_env = VecCls(env_fns)
        eval_env = BattleStreamEnv(ps_dir=args.ps_dir)

    # ---- WebSocket backend (existing path) ---------------------------------
    else:
        print(f"Setting up {len(args.server_ports)} PS server(s)...")
        ps_procs = _launch_ps_servers(args.server_ports, args.ps_dir)
        if ps_procs:
            atexit.register(lambda: [p.terminate() for p in ps_procs])

        server_cfgs = [_make_server_cfg(p) for p in args.server_ports]

        print(f"Creating {args.n_envs} envs across {len(server_cfgs)} server(s) "
              f"(opponent: {args.opponent}, stagger={args.stagger}s)...")

        env_fns = [
            _make_env_fn(
                args.opponent,
                dict(battle_format="gen9randombattle",
                     server_configuration=server_cfgs[i % len(server_cfgs)]),
                i,
                args.stagger,
            )
            for i in range(args.n_envs)
        ]
        train_env = VecCls(env_fns)

        eval_cfg = dict(battle_format="gen9randombattle",
                        server_configuration=server_cfgs[0])
        eval_account = AccountConfiguration.generate(opponent_cls.__name__, rand=True)
        eval_opponent = opponent_cls(account_configuration=eval_account, **eval_cfg)
        eval_env = make_env(eval_opponent, **eval_cfg)

    # ---- Build model --------------------------------------------------------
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
