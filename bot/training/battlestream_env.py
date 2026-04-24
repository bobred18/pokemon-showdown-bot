"""
BattleStreamEnv — Gymnasium env that talks to sim_worker.js over stdin/stdout.

No WebSocket, no PS server. Each env instance spawns one Node.js subprocess
that runs Pokemon Showdown's BattleStream directly. Target: 2000-5000 it/s.

Protocol (Python ↔ Node):
  Python → Node : "NEW_GAME\n" | "QUIT\n" | "<ps_choice>\n"
  Node → Python : PS protocol lines, then "END_TURN\n" or "END_BATTLE\n"
                  Starts with "READY\n" after init.
"""

import json
import logging
import os
import subprocess

import gymnasium as gym
import numpy as np
from gymnasium.spaces import Box, Discrete
from poke_env.battle import Battle

from bot.training.action_encoder import ACTION_SPACE_SIZE, N_MOVES, N_SWITCHES
from bot.training.obs_encoder import OBS_DIM, encode_battle

_SIM_WORKER = os.path.join(os.path.dirname(__file__), "sim_worker.js")
_LOGGER = logging.getLogger(__name__)

_HP_VALUE = 1.0
_FAINTED_VALUE = 2.0
_VICTORY_VALUE = 30.0
_N_POKEMON = 6

_battle_counter = 0


def _next_battle_tag() -> str:
    global _battle_counter
    _battle_counter += 1
    return f"battle-gen9randombattle-{_battle_counter}"


class BattleStreamEnv(gym.Env):
    """
    MaskablePPO-compatible env backed by PS BattleStream via Node.js subprocess.
    The opponent (p2) is a random bot running inside the Node process.
    """

    metadata = {"render_modes": []}

    def __init__(self, ps_dir: str | None = None, debug: bool = False):
        super().__init__()
        self.observation_space = Box(low=0.0, high=1.0, shape=(OBS_DIM,), dtype=np.float32)
        self.action_space = Discrete(ACTION_SPACE_SIZE)

        self._ps_dir = ps_dir
        self._debug = debug
        self._proc: subprocess.Popen | None = None
        self._battle: Battle | None = None
        self._last_request: dict = {}
        self._score_buffer: float = 0.0

        self._start_worker()

    # ------------------------------------------------------------------
    # Subprocess management
    # ------------------------------------------------------------------

    def _start_worker(self):
        cmd = ["node", _SIM_WORKER]
        if self._ps_dir:
            cmd.append(self._ps_dir)
        # Route Node's stderr to parent process stderr so errors and auto-recovery
        # messages are visible (was DEVNULL — silent hangs were impossible to diagnose).
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            text=True,
            bufsize=1,
        )
        ready = self._proc.stdout.readline().strip()
        if ready != "READY":
            raise RuntimeError(f"sim_worker: expected READY, got {ready!r}")

    def _write(self, msg: str):
        self._proc.stdin.write(msg + "\n")
        self._proc.stdin.flush()

    def _readline(self) -> str:
        line = self._proc.stdout.readline()
        if not line:
            raise RuntimeError("sim_worker stdout closed unexpectedly")
        return line.rstrip("\n")

    # ------------------------------------------------------------------
    # Message parsing loop
    # ------------------------------------------------------------------

    def _consume_until_decision(self) -> bool:
        """Read PS lines until the agent must act or the battle ends.
        Returns True  → END_BATTLE (episode done)
                False → END_TURN  (agent must choose)
        """
        while True:
            line = self._readline()
            if line == "END_BATTLE":
                return True
            if line == "END_TURN":
                return False

            if line.startswith("|request|"):
                try:
                    req = json.loads(line[len("|request|"):])
                    self._last_request = req
                    self._battle.parse_request(req)
                except Exception:
                    pass
            elif line.startswith("|win|"):
                winner = line[5:]
                try:
                    self._battle.won_by(winner)
                except Exception:
                    pass
            elif line.startswith("|tie|"):
                try:
                    self._battle.lost_by("__tie__")
                except Exception:
                    self._battle._won = False
            elif line.startswith("|"):
                try:
                    self._battle.parse_message(line.split("|"))
                except Exception:
                    pass

    # ------------------------------------------------------------------
    # Reward (mirrors poke-env's reward_computing_helper)
    # ------------------------------------------------------------------

    def _state_score(self) -> float:
        b = self._battle
        score = 0.0
        for mon in b.team.values():
            score += mon.current_hp_fraction * _HP_VALUE
            if mon.fainted:
                score -= _FAINTED_VALUE
        score += (_N_POKEMON - len(b.team)) * _HP_VALUE

        for mon in b.opponent_team.values():
            score -= mon.current_hp_fraction * _HP_VALUE
            if mon.fainted:
                score += _FAINTED_VALUE
        score -= (_N_POKEMON - len(b.opponent_team)) * _HP_VALUE

        if b.won:
            score += _VICTORY_VALUE
        elif b.lost:
            score -= _VICTORY_VALUE
        return score

    def _step_reward(self) -> float:
        score = self._state_score()
        reward = score - self._score_buffer
        self._score_buffer = score
        return reward

    # ------------------------------------------------------------------
    # Action → PS choice string
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Mask + choice both derived from the raw request JSON — the same
    # data PS itself uses to decide legality. Guaranteed consistent.
    # ------------------------------------------------------------------

    def _legal_move_slots(self) -> list[int]:
        """PS slot numbers (1-indexed) of currently selectable moves."""
        active = self._last_request.get("active") or [{}]
        moves = active[0].get("moves", []) if active else []
        return [i + 1 for i, m in enumerate(moves) if not m.get("disabled", False)]

    def _legal_switch_slots(self) -> list[int]:
        """PS slot numbers (1-indexed, bench only) of currently switchable mons."""
        team = self._last_request.get("side", {}).get("pokemon", [])
        slots = []
        for i, p in enumerate(team):
            if i == 0:  # active — can't switch to self
                continue
            cond = p.get("condition", "")
            if cond.endswith(" fnt") or cond == "0 fnt":
                continue
            slots.append(i + 1)
        return slots

    def _action_to_choice(self, action: int) -> str:
        req = self._last_request
        if req.get("wait"):
            return "default"

        force_switch = bool(req.get("forceSwitch"))
        if action < N_MOVES:
            if force_switch:
                return "default"  # PS won't accept a move here
            slots = self._legal_move_slots()
            return f"move {slots[action]}" if action < len(slots) else "default"
        else:
            switch_idx = action - N_MOVES
            slots = self._legal_switch_slots()
            return f"switch {slots[switch_idx]}" if switch_idx < len(slots) else "default"

    def action_masks(self) -> np.ndarray:
        """
        Mask derived from the raw PS request (not poke-env's filtered views).
        An action is legal iff PS will accept the resulting choice string.
        """
        mask = np.zeros(ACTION_SPACE_SIZE, dtype=bool)
        req = self._last_request

        if not req or req.get("wait"):
            mask[0] = True  # placeholder; step will emit 'default'
            return mask

        force_switch = bool(req.get("forceSwitch"))
        active = (req.get("active") or [{}])[0]
        trapped = bool(active.get("trapped") or active.get("maybeTrapped"))

        if not force_switch:
            for i, slot in enumerate(self._legal_move_slots()[:N_MOVES]):
                mask[i] = True

        if force_switch or not trapped:
            for i, slot in enumerate(self._legal_switch_slots()[:N_SWITCHES]):
                mask[N_MOVES + i] = True

        if not mask.any():
            mask[0] = True  # safety; step emits 'default'
        return mask

    # ------------------------------------------------------------------
    # Gymnasium interface
    # ------------------------------------------------------------------

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._write("NEW_GAME")
        self._battle = Battle(
            battle_tag=_next_battle_tag(),
            username="p1agent",
            logger=_LOGGER,
            gen=9,
        )
        self._last_request = {}
        self._score_buffer = 0.0
        self._consume_until_decision()
        return encode_battle(self._battle), {}

    def step(self, action: int):
        choice = self._action_to_choice(action)
        self._write(choice)
        done = self._consume_until_decision()
        reward = self._step_reward()
        obs = encode_battle(self._battle)
        info = {"won": self._battle.won} if done else {}
        return obs, reward, done, False, info

    def close(self):
        if self._proc and self._proc.poll() is None:
            try:
                self._write("QUIT")
            except Exception:
                pass
            self._proc.terminate()
            self._proc = None
