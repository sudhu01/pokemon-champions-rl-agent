# Champions RL

A reinforcement-learning agent for **Pokémon Champions doubles (VGC)**, trained through self-play on Pokémon Showdown's `[Gen 9 Champions]` formats.

It is built as two separate models:

- **Selection model.** At team preview it sees both 6-Pokémon teams and picks our 4, which also sets the lead pair (90 possible choices).
- **Battle model.** Each turn it picks a move and target, a Mega Evolution, or a switch for each active Pokémon. It is trained with on-policy RL (PPO) through self-play.

## Layout

```
showdown_tools/      Node scripts that call Showdown's simulator directly
  export_dex.js        export game data + legality for a format -> data/dex/<format>/
  random_team.js       generate validated random teams -> JSONL
  bench_sim.js         raw simulator throughput (no Python, no websockets)
  sim_worker.js        many battles in one Node process, driven over stdin/stdout JSON
  replay_check.js      replays bridge battles through Showdown's stock BattleStream
src/champions_rl/
  config.py            format ID, paths, server port (CHAMPIONS_FORMAT / SHOWDOWN_DIR env vars)
  dex.py               makes poke-env use the exported Champions data
  teams.py             team pool for self-play
  players.py           baseline players (random)
  sim/                 direct simulator bridge: Node workers + poke-env state tracking
scripts/
  setup_showdown.ps1   clone/build Showdown and export the dex
  start_showdown.ps1   run a local server (watch at http://localhost:8000)
  smoke_test.py        random-vs-random end-to-end check over websockets
  bench_bridge.py      bridge throughput against number of processes/workers
tests/
```

## Setup (Windows, PowerShell)

Run the Node install from PowerShell. npm's install scripts fail under Git Bash on this machine.

```powershell
uv sync                                   # Python 3.13 env with poke-env
./scripts/setup_showdown.ps1              # Showdown -> ~/dev/pokemon-showdown, exports data/dex
node showdown_tools/random_team.js --n 500 --seed 1 --out data/teams/random_regmc.jsonl
./scripts/start_showdown.ps1              # leave running in its own terminal
uv run python scripts/smoke_test.py --battles 100 --concurrency 8 --replays
uv run pytest
```

Showdown lives outside the project so OneDrive doesn't sync its `node_modules`.

## Simulator bridge

Training doesn't go through a Showdown server. `showdown_tools/sim_worker.js` runs many battles inside one Node process by calling Showdown's `Battle` class directly. `champions_rl.sim` talks to it over pipes and gives each player its own poke-env `DoubleBattle`. Each `DoubleBattle` is fed exactly the protocol lines that player would see in a battle room, so the hidden information is the same as on a real server.

```python
from champions_rl.sim import SimWorker, run_battles
from champions_rl.players import random_policy

workers = [SimWorker(), SimWorker()]          # one Python process drives several workers
stats = run_battles(workers, (random_policy, random_policy), pick_two_teams, n_battles=200)
```

A policy is any `DoubleBattle -> str` that returns a Showdown choice (`"team 1234"`, `"move 1 2, switch 3"`). With several workers, the calls are pipelined: Python parses one worker's reply while the others simulate.

Checks (`tests/test_bridge.py`):

- **Same engine as the server.** Every battle's seed, teams and accepted choices are replayed through Showdown's stock `BattleStream`, the engine a Showdown server runs. The logs must match line for line. A Showdown server won't let a client pick the battle seed, so this replay stands in for a direct websocket comparison.
- **Determinism.** The same seeds and the same choices reproduce the same battles.
- **Views.** Each side sees at most 4 opponent Pokémon and opponent HP only as a percentage. Its revealed opponent moves are real ones. Its record of opponent faints and Mega formes matches the other side's own record.

Fixes the bridge applies on top of poke-env:

- poke-env's `-mega` handler re-derives the Mega forme and turns Champions' Mega-Z formes (Garchomp-Mega-Z, Lucario-Mega-Z) into the wrong Mega. The bridge keeps the forme from `detailschange` instead.
- poke-env reads Round's `[from] move: Round` tag as a called move and crashes. The bridge parses it as the Pokémon's own move.
- poke-env names moves by id, which Showdown rejects for locked moves (Outrage, recharge) in doubles. `players.fix_locked_moves` sends them by slot instead.
- Showdown's own `inputLog` names locked moves without targets, so doubles battles that include one can't be replayed from it. The worker records the choice strings it accepted and replays those.

## Switching regulation

Every regulation-specific setting depends on the format ID. To move to a new regulation, for example M-D once Showdown adds it:

```powershell
$env:CHAMPIONS_FORMAT = "gen9championsvgc2026regmd"
./scripts/setup_showdown.ps1     # pulls the latest Showdown and re-exports data/dex/<format>
```

`data/dex/<format>/meta.json` records the Showdown commit the data came from.

## Throughput (dev laptop: Ryzen 5 5600H, 6 cores / 12 threads; Reg M-C; random vs random)

| Path | Battles/s | Turns/s |
|---|---|---|
| Raw simulator, one process (`bench_sim.js`) | ~18 | ~276 |
| Raw simulator, 12 processes in parallel (whole laptop ceiling) | ~45–49 | |
| poke-env over websockets, one Python process, concurrency 8 | ~6.5 | |
| Bridge, 1 Python process × 1 worker | ~13.5 | ~217 |
| Bridge, 1 Python process × 2 workers | ~20.6 | ~334 |
| Bridge, 3 Python processes × 3 workers | ~36 | ~590 |

`uv run python scripts/bench_bridge.py --procs 1 2 3 4 --workers 3 --battles 300`:

| Python procs × workers | Battles/s | Battles/s per worker |
|---|---|---|
| 1 × 3 | 21.2 | 7.1 |
| 2 × 3 | 30.8 | 5.1 |
| 3 × 3 | 36.0 | 4.0 |
| 4 × 3 | 35.9 | 3.0 |

One bridge process with 2 workers beats a single raw-simulator core, and the whole laptop reaches ~75–80% of its raw-simulator ceiling. Per-worker rates fall as processes are added because the 6 physical cores are shared through SMT and the clock drops under load, which also happens to the raw simulator. In the Node worker, ~83% of the time is spent in Showdown's battle engine itself (event-handler lookup), so the worker has little overhead left to remove.

For sizing the training machine at random play: a Node worker that never waits simulates ~18 battles/s (~55 ms per battle), and one Python process saturates at ~21 battles/s (poke-env parsing plus the random policy, ~45 ms per battle). Feature encoding and network inference will add to the Python side, so plan on more Python processes than this ratio suggests.
