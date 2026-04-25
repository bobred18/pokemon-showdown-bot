"""
Train a PPO agent to play Pokemon Showdown.

Usage:
    # LSTM policy (default — history-aware, slower on CPU)
    python train.py --timesteps 500000 --opponent random

    # Frame-stacking policy (history via last N obs, fast MLP + action masking)
    python train.py --policy stack --stack-size 6 --timesteps 500000 --opponent random

    # Memoryless MLP policy (legacy baseline)
    python train.py --policy mlp --timesteps 500000 --opponent random

    # Multi-server sharding
    python train.py --server-ports 8000 8001 --n-envs 16 --timesteps 300000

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
from collections import deque
import numpy as np
import torch
from datetime import datetime

from poke_env.player import RandomPlayer, MaxBasePowerPlayer
from poke_env.ps_client import AccountConfiguration, ServerConfiguration
from sb3_contrib import MaskablePPO, RecurrentPPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv

from bot.training.env import make_env
from bot.training.battlestream_env import BattleStreamEnv
from bot.players.type_matchup_player import TypeMatchupPlayer
from bot.training.obs_encoder import OBS_DIM

OPPONENTS = {
    "random": RandomPlayer,
    "max_damage": MaxBasePowerPlayer,
    "type_matchup": TypeMatchupPlayer,
}

logging.getLogger("poke_env").setLevel(logging.WARNING)


def _find_battle(env):
    """Walk the wrapper chain to find a poke-env battle object."""
    while env is not None:
        if hasattr(env, "battle1"):
            return env.battle1
        env = getattr(env, "env", None)
    return None


# ---------------------------------------------------------------------------
# Frame-stacking env wrapper
# ---------------------------------------------------------------------------

import gymnasium as gym
from gymnasium.spaces import Box


class FrameStackWrapper(gym.Wrapper):
    """
    Concatenates the last n_stack observations into a single flat vector.
    Preserves action_masks() from the inner MaskableWrapper.
    On reset the buffer is filled with the initial obs repeated n_stack times.
    """

    def __init__(self, env: gym.Env, n_stack: int):
        super().__init__(env)
        self.n_stack = n_stack
        self._buf: deque = deque(maxlen=n_stack)
        self.observation_space = Box(
            low=0.0, high=1.0,
            shape=(OBS_DIM * n_stack,),
            dtype=np.float32,
        )

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        for _ in range(self.n_stack):
            self._buf.append(obs)
        return np.concatenate(list(self._buf), dtype=np.float32), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._buf.append(obs)
        return np.concatenate(list(self._buf), dtype=np.float32), reward, terminated, truncated, info

    def action_masks(self) -> np.ndarray:
        return self.env.action_masks()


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

def _make_env_fn(opponent_name: str, env_kwargs: dict, idx: int, stagger_s: float,
                 n_stack: int = 0):
    def _init():
        if stagger_s > 0:
            time.sleep(idx * stagger_s)
        opponent_cls = OPPONENTS[opponent_name]
        opp_account = AccountConfiguration.generate(opponent_cls.__name__, rand=True)
        opponent = opponent_cls(account_configuration=opp_account, **env_kwargs)
        env = make_env(opponent, **env_kwargs)
        if n_stack > 1:
            env = FrameStackWrapper(env, n_stack)
        return env
    return _init


def _make_stream_env_fn(ps_dir: str):
    def _init():
        return BattleStreamEnv(ps_dir=ps_dir)
    return _init


# ---------------------------------------------------------------------------
# Evaluation callback
# ---------------------------------------------------------------------------

class WinRateCallback(BaseCallback):
    """Prints win rate vs the training opponent every N steps."""

    def __init__(self, eval_env, eval_freq: int = 10_000,
                 n_eval_episodes: int = 20, recurrent: bool = True,
                 log_path: str = None, args=None):
        super().__init__()
        self.eval_env = eval_env
        self.eval_freq = eval_freq
        self.n_eval_episodes = n_eval_episodes
        self.recurrent = recurrent
        self._next_eval = eval_freq
        self.log_path = log_path
        self._start_time = time.time()
        self._last_log_time = self._start_time
        self._last_log_steps = 0
        if log_path:
            with open(log_path, "w") as f:
                if args:
                    f.write("=== Training run arguments ===\n")
                    for k, v in vars(args).items():
                        f.write(f"  {k}: {v}\n")
                    f.write("==============================\n\n")
                f.write(f"{'timestamp':<19}  {'steps':>10}  {'wins':>5}  {'total':>5}  {'win_rate':>8}  {'it/s':>7}\n")

    def _on_step(self) -> bool:
        if self.num_timesteps < self._next_eval:
            return True
        self._next_eval += self.eval_freq

        wins = 0
        for _ in range(self.n_eval_episodes):
            obs, _ = self.eval_env.reset()
            done = False
            info = {}

            if self.recurrent:
                lstm_states = None
                episode_start = np.array([True])
                while not done:
                    action, lstm_states = self.model.predict(
                        obs,
                        state=lstm_states,
                        episode_start=episode_start,
                        deterministic=True,
                    )
                    obs, _, terminated, truncated, info = self.eval_env.step(int(action))
                    done = terminated or truncated
                    episode_start = np.array([done])
            else:
                while not done:
                    mask = self.eval_env.action_masks()
                    action, _ = self.model.predict(obs, action_masks=mask, deterministic=True)
                    obs, _, terminated, truncated, info = self.eval_env.step(int(action))
                    done = terminated or truncated

            if info.get("won") is True:
                wins += 1
            elif info.get("won") is not False:
                battle = _find_battle(self.eval_env)
                if battle and battle.won:
                    wins += 1

        now = time.time()
        elapsed = now - self._last_log_time
        steps_since = self.num_timesteps - self._last_log_steps
        its = steps_since / elapsed if elapsed > 0 else 0.0
        self._last_log_time = now
        self._last_log_steps = self.num_timesteps

        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        win_rate = wins / self.n_eval_episodes
        print(f"[{ts}] [{self.num_timesteps:>8} steps]  win rate: "
              f"{wins}/{self.n_eval_episodes} = {win_rate:.1%}  ({its:.0f} it/s)")
        if self.log_path:
            with open(self.log_path, "a") as f:
                f.write(f"{ts}  {self.num_timesteps:>10}  {wins:>5}  {self.n_eval_episodes:>5}"
                        f"  {win_rate:>8.1%}  {its:>7.1f}\n")
        return True

    def _on_training_end(self) -> None:
        total = time.time() - self._start_time
        h, rem = divmod(int(total), 3600)
        m, s = divmod(rem, 60)
        summary = f"\nTotal training time: {h:02d}:{m:02d}:{s:02d} ({total:.0f}s)\n"
        print(summary.strip())
        if self.log_path:
            with open(self.log_path, "a") as f:
                f.write(summary)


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
    parser.add_argument("--n-steps", type=int, default=16,
                        help="Rollout steps per env per update (keep short for LSTM BPTT)")
    parser.add_argument("--torch-threads", type=int, default=None,
                        help="PyTorch intra-op threads (default: physical core count)")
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
    parser.add_argument("--policy", choices=["lstm", "mlp", "stack"], default="lstm",
                        help="'lstm' = RecurrentPPO with LSTM memory (default); "
                             "'stack' = MaskablePPO + frame stacking (fast, history via last N obs); "
                             "'mlp' = MaskablePPO memoryless (legacy baseline)")
    parser.add_argument("--stack-size", type=int, default=6,
                        help="Number of past observations to stack (--policy stack only)")
    parser.add_argument("--compile", action="store_true", default=False,
                        help="torch.compile() the policy (2-4x faster BPTT on CPU, requires PyTorch 2.0+)")
    args = parser.parse_args()

    n_threads = args.torch_threads or max(1, os.cpu_count() // 2)
    torch.set_num_threads(n_threads)
    print(f"PyTorch threads: {n_threads}")

    recurrent = (args.policy == "lstm")
    opponent_cls = OPPONENTS[args.opponent]
    now = datetime.now()
    date_dir = now.strftime("%Y%m%d")
    timestr = now.strftime("%H%M%S")
    model_name = f"ppo_{args.policy}_{args.opponent}_{timestr}"
    save_path = os.path.join("models", date_dir, model_name)
    os.makedirs(os.path.join("models", date_dir), exist_ok=True)

    VecCls = DummyVecEnv if args.serial else SubprocVecEnv

    # ---- BattleStream backend ----------------------------------------------
    if args.backend == "stream":
        print(f"Backend: BattleStream (Node subprocess) — {args.n_envs} workers, "
              f"ps_dir={args.ps_dir}")
        env_fns = [_make_stream_env_fn(args.ps_dir) for _ in range(args.n_envs)]
        train_env = VecCls(env_fns)
        eval_env = BattleStreamEnv(ps_dir=args.ps_dir)

    # ---- WebSocket backend -------------------------------------------------
    else:
        print(f"Setting up {len(args.server_ports)} PS server(s)...")
        ps_procs = _launch_ps_servers(args.server_ports, args.ps_dir)
        if ps_procs:
            atexit.register(lambda: [p.terminate() for p in ps_procs])

        server_cfgs = [_make_server_cfg(p) for p in args.server_ports]

        print(f"Creating {args.n_envs} envs across {len(server_cfgs)} server(s) "
              f"(opponent: {args.opponent}, stagger={args.stagger}s)...")

        n_stack = args.stack_size if args.policy == "stack" else 0
        env_fns = [
            _make_env_fn(
                args.opponent,
                dict(battle_format="gen9randombattle",
                     server_configuration=server_cfgs[i % len(server_cfgs)]),
                i,
                args.stagger,
                n_stack=n_stack,
            )
            for i in range(args.n_envs)
        ]
        train_env = VecCls(env_fns)

        eval_cfg = dict(battle_format="gen9randombattle",
                        server_configuration=server_cfgs[0])
        eval_account = AccountConfiguration.generate(opponent_cls.__name__, rand=True)
        eval_opponent = opponent_cls(account_configuration=eval_account, **eval_cfg)
        eval_env = make_env(eval_opponent, **eval_cfg)
        if args.policy == "stack":
            eval_env = FrameStackWrapper(eval_env, args.stack_size)

    # ---- Build model --------------------------------------------------------
    print(f"Building model (policy={args.policy}"
          + (f", stack_size={args.stack_size}" if args.policy == "stack" else "") + ")...")
    if args.policy == "lstm":
        if args.load_path:
            print(f"Resuming from {args.load_path}...")
            model = RecurrentPPO.load(args.load_path, env=train_env)
        else:
            model = RecurrentPPO(
                policy="MlpLstmPolicy",
                env=train_env,
                verbose=0,
                learning_rate=3e-4,
                n_steps=args.n_steps,
                batch_size=args.n_envs,  # sequences per minibatch; must be ≤ n_envs
                n_epochs=1,
                gamma=0.99,
                gae_lambda=0.95,
                clip_range=0.2,
                ent_coef=0.01,
                policy_kwargs=dict(
                    net_arch=[],
                    lstm_hidden_size=64,
                    n_lstm_layers=1,
                ),
            )
    elif args.policy == "stack":
        if args.load_path:
            print(f"Resuming from {args.load_path}...")
            model = MaskablePPO.load(args.load_path, env=train_env)
        else:
            model = MaskablePPO(
                policy="MlpPolicy",
                env=train_env,
                verbose=0,
                learning_rate=3e-4,
                n_steps=512,   # no BPTT — can use large rollouts again
                batch_size=64,
                n_epochs=4,
                gamma=0.99,
                gae_lambda=0.95,
                clip_range=0.2,
                ent_coef=0.01,
                policy_kwargs=dict(net_arch=[256, 256]),
            )
    else:  # mlp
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

    if args.compile:
        if hasattr(torch, "compile"):
            try:
                # inductor (default) needs cl.exe on Windows; aot_eager traces the graph
                # without codegen — still removes Python dispatch overhead, no compiler needed
                model.policy = torch.compile(model.policy, backend="aot_eager")
                print("torch.compile() applied to policy (aot_eager backend).")
            except Exception as e:
                print(f"torch.compile() failed ({e}), continuing without it.")
        else:
            print("torch.compile() not available (requires PyTorch >= 2.0), skipping.")

    callback = WinRateCallback(
        eval_env=eval_env,
        eval_freq=args.eval_freq,
        n_eval_episodes=args.n_eval_episodes,
        recurrent=recurrent,
        log_path=save_path + ".txt",
        args=args,
    )

    print(f"Training for {args.timesteps:,} steps...")
    model.learn(total_timesteps=args.timesteps, callback=callback, progress_bar=True)

    model.save(save_path)
    print(f"Model saved to {save_path}.zip")

    train_env.close()
    eval_env.close()


if __name__ == "__main__":
    main()
