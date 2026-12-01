# pokemon-showdown-bot

Reinforcement learning bot for **Pokémon Showdown** (`[Gen 9] Random Battle`), trained with **MaskablePPO** and **RecurrentPPO** against scripted heuristic baselines on local Pokémon Showdown server instances.

> **Branch layout:** This repo is a fork of [`smogon/pokemon-showdown`](https://github.com/smogon/pokemon-showdown).
> - **`bot` (default branch):** all RL bot code (`bot/`, `train.py`, `play.py`, `run_battles.py`, `OPTIMIZATION_SYNTHESIS.md`, and trained checkpoints under `models/`).
> - **`master`:** unmodified upstream Pokémon Showdown simulator.

## Architecture

- **Observation encoder (`bot/training/obs_encoder.py`):** 1,083-dim `float32` vector normalized to `[0, 1]`, covering:
  - 6 friendly Pokémon × 78 features (468)
  - 6 opponent Pokémon × 78 features, partially observed as revealed (468)
  - 4 available moves × 28 features, including precomputed effectiveness from an 18×18 type chart (`bot/resources/effectiveness_chart.csv`) (112)
  - Battle state: weather, terrain/field, both sides' hazards/screens, turn counter, `force_switch`, `trapped`, Tera/Mega flags (35)
- **Action space & legal masking (`bot/training/action_encoder.py`):** 9 discrete actions (`0–3` moves, `4–8` switches) with a per-turn boolean mask handling `force_switch` and `trapped` states.
- **Environment & reward (`bot/training/env.py`):** Gymnasium wrapper around `poke-env`'s `SinglesEnv` with dense shaping (HP fraction delta + fainted Pokémon delta) plus a sparse `±30` win/loss terminal reward.
- **Policies (`train.py`):**
  - `--policy stack` — `MaskablePPO` (`[256, 256]` MLP) with `FrameStackWrapper` concatenating the last *N* turns (fast on CPU, preserves legal-action masking)
  - `--policy lstm` — `RecurrentPPO` (`MlpLstmPolicy`, 64-unit LSTM) for turn-history memory
  - `--policy mlp` — memoryless `MaskablePPO` (`[256, 256]` MLP, ~689k parameters) baseline
- **Scripted opponents (`bot/players/`):** `random`, `max_damage` (highest base power), and `type_matchup` (`effectiveness × STAB × base_power` plus defensive switch scoring).
- **Simulation backend (`OPTIMIZATION_SYNTHESIS.md`):** Multi-server WebSocket sharding (`--server-ports 8000 8001 ...`) running ~300–500 it/s across parallel workers. A custom stdin/stdout `BattleStream` subprocess backend (`bot/training/battlestream_env.py` + `bot/training/sim_worker.js`) was also built and benchmarked (~1,000–1,500 it/s raw), then set aside because state desyncs between `poke-env` and Showdown stalled workers; see [`OPTIMIZATION_SYNTHESIS.md`](OPTIMIZATION_SYNTHESIS.md) for the write-up.

## Logged training results

From the training logs under `models/20260425/` (20-episode deterministic evaluations on `gen9randombattle`, frame-stacked `MaskablePPO` with `--stack-size 6`):

| Opponent | Training run | Eval win rate |
|---|---|---|
| `random` | 200k steps from scratch (`+50k` continuation) | **80–90%** (up to 95% on continuation) |
| `max_damage` | 200k steps resumed from the `random` checkpoint | **~50%** (peak 65%) |
| `type_matchup` | 200k steps resumed from the `random` checkpoint | **10–20%** |

## Setup

Requires **Node.js** (for the local Pokémon Showdown simulator) and **Python 3.10+**.

```bash
# 1. Install Pokémon Showdown dependencies (Node)
npm install

# 2. Install Python dependencies
pip install -r requirements.txt
```

## Usage

### Train

`train.py` automatically launches local Pokémon Showdown server(s) on the requested ports (`node pokemon-showdown --no-security`):

```bash
# Frame-stacked MaskablePPO across 2 local Showdown servers
python train.py --policy stack --stack-size 6 --timesteps 200000 --opponent random --server-ports 8000 8001

# Resume from a checkpoint against a stronger opponent
python train.py --policy stack --stack-size 6 --timesteps 200000 --opponent max_damage \
  --server-ports 8000 8001 --load-path models/20260425/ppo_pokemon_random_20260425_164048

# RecurrentPPO (LSTM)
python train.py --policy lstm --timesteps 500000 --opponent random
```

Checkpoints and evaluation logs are saved under `models/<YYYYMMDD>/`.

### Play against the bot in your browser

Start a local Pokémon Showdown server from the repo root, then run `play.py`:

```bash
node pokemon-showdown --no-security
```

In a second terminal:

```bash
python play.py --model models/ppo_pokemon --username PPOBot
```

Open `http://localhost:8000`, pick any username, and challenge `PPOBot` to a **`[Gen 9] Random Battle`**.

> Note: `play.py` loads standard single-observation `MaskablePPO` checkpoints (e.g. `models/ppo_pokemon`, `models/model_2`, `models/model_3`).

### Run scripted baseline battles

```bash
python run_battles.py --n-battles 100 --format gen9randombattle
```

## Repository structure (bot additions)

```text
bot/
  players/        PPOPlayer, RandomPlayer, MaxDamagePlayer, TypeMatchupPlayer
  training/       obs_encoder.py, action_encoder.py, env.py, battlestream_env.py, sim_worker.js
  resources/      effectiveness_chart.csv
  debug/          inspect_obs.py
models/           Saved checkpoints and evaluation logs (grouped by date)
train.py          Parallel MaskablePPO / RecurrentPPO training script
play.py           Host a trained bot on localhost to play against
run_battles.py    Evaluate scripted baselines against each other
OPTIMIZATION_SYNTHESIS.md   WebSocket vs BattleStream benchmark notes & architecture tradeoffs
```

## Upstream

The battle simulator and server code come from [Pokémon Showdown](https://github.com/smogon/pokemon-showdown) (MIT license; see [`LICENSE`](LICENSE) and the `master` branch).
