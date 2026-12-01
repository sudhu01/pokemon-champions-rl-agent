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
src/champions_rl/
  config.py            format ID, paths, server port (CHAMPIONS_FORMAT / SHOWDOWN_DIR env vars)
  dex.py               makes poke-env use the exported Champions data
  teams.py             team pool for self-play
  players.py           baseline players (random)
scripts/
  setup_showdown.ps1   clone/build Showdown and export the dex
  start_showdown.ps1   run a local server (watch at http://localhost:8000)
  smoke_test.py        random-vs-random end-to-end check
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

## Switching regulation

Every regulation-specific setting depends on the format ID. To move to a new regulation, for example M-D once Showdown adds it:

```powershell
$env:CHAMPIONS_FORMAT = "gen9championsvgc2026regmd"
./scripts/setup_showdown.ps1     # pulls the latest Showdown and re-exports data/dex/<format>
```

`data/dex/<format>/meta.json` records the Showdown commit the data came from.

## Baseline numbers (12-core dev laptop, 2026-12-01, Reg M-C)

| Path | Throughput |
|---|---|
| Raw simulator, one core (`bench_sim.js`) | ~20 battles/s (~310 turns/s) |
| poke-env over websockets, one Python process, concurrency 8 | ~6.5 battles/s |
