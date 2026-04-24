## Speed Optimization — Summary & Decision (Apr 2026)

### What was built
- `bot/training/battlestream_env.py` + `bot/training/sim_worker.js`
- Bypasses WebSocket entirely: Python spawns a Node.js subprocess that runs PS's BattleStream directly over stdin/stdout pipes
- Benchmarked at ~1000-1500 it/s raw vs ~500 it/s WebSocket

### Why it was abandoned
The BattleStream backend has a fundamental reliability problem: the action mask and choice string are derived outside poke-env, so they can desync from what PS considers valid. Invalid choices cause PS to wait silently — one stalled worker blocks all 8, killing throughput. Partial fixes (request-JSON-based masks, Node-side auto-recovery) reduced frequency but didn't eliminate the issue, because poke-env's internal state (used for obs encoding) and PS's actual state can diverge silently.

The WebSocket path doesn't have this problem because poke-env owns the full pipeline: parse request → available_moves → BattleOrder → PS message string, all in sync.

### Why a C++ rewrite of Gen 9 is not worth it
- @pkmn/engine (the best native sim) only supports Gen 1/2. Gen 9 is explicitly blocked pending game decompilations — years away.
- Gen 9 is ~23,000 lines of battle logic (moves.ts ~9k, abilities.ts ~6k, items.ts ~3k, core ~5k). The complexity isn't data (stats/types) — it's ~900 moves × ~30 event hooks × ~300 abilities that can intercept any combination. PS has 10+ years of edge-case fixes. Rewriting accurately requires verifying every interaction against PS output — that verification work dwarfs the writing work.
- Simplification to Gen 1/2 cuts complexity ~4x but produces an agent that doesn't transfer to Gen 9 (abilities change everything strategically).
- Conclusion: PS BattleStream (TypeScript, authoritative Gen 9) is the only viable sim for Gen 9 training. Accept the IPC overhead.

### Decision
**Use the WebSocket backend at ~300-500 it/s.** It's reliable, accurate, and already works. The BattleStream code is in the repo and could be revisited if the batched-IPC approach is ever worth building (send a full turn as one JSON blob instead of ~15 individual pipe reads — would cut IPC round-trips ~15x and potentially 3-5x the speed without the validity issues).

### Next focus: better training, not faster simulation
At 300-500 it/s, 500k steps/day is achievable. The bottleneck is now **sample quality, not sample speed**. Key direction: replace single-state MLP policy with a history-aware architecture.

Current policy: `obs_t → action` (MLP, memoryless)
Better policy: `[obs_{t-k}, ..., obs_t] → action` (sequence model)

Why this matters for Pokemon specifically:
- Opponent's hidden moves/items are revealed incrementally — a memoryless agent can't track this
- Good play requires remembering what opponent has used and what's still unknown
- Switching decisions depend on accumulated knowledge of the opponent's team, not just current state
- A pro player reasons from the full game history; current agent is essentially guessing every turn

Concrete approaches to explore:
1. Frame stacking — concatenate last N obs vectors (simple, works for LSTMs as input)
2. LSTM / GRU policy (`policy_kwargs=dict(lstm_hidden_size=256)` in RecurrentPPO from sb3-contrib)
3. Transformer over turn sequence (more expressive but needs more training data)

RecurrentPPO (sb3-contrib) is a drop-in replacement for MaskablePPO and supports LSTM policies natively. This is the most practical first step.
