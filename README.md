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
  damage_oracle.js     reference damage numbers from Showdown's engine (checks the baselines)
  team_tools.js        validate/normalise sampled sets and import pasted teams
src/champions_rl/
  config.py            format ID, paths, server port (CHAMPIONS_FORMAT / SHOWDOWN_DIR env vars)
  dex.py               makes poke-env use the exported Champions data
  teams.py             team pool for self-play (mixed sources, validation, paste import)
  usage.py             Smogon usage stats: team sampler, mutations, opponent-set belief
  players.py           random player for poke-env over websockets (smoke test)
  baselines/           evaluation baselines: random, max-damage, heuristic + damage estimate
  eval.py              fixed evaluation suite, seat-swapped matches, round robin
  sim/                 direct simulator bridge: Node workers + poke-env state tracking
  env/                 self-play env, action space + masks, observation encoders
  rl/                  battle model: network, action features, PPO, self-play trainer
scripts/
  setup_showdown.ps1   clone/build Showdown and export the dex
  start_showdown.ps1   run a local server (watch at http://localhost:8000)
  smoke_test.py        random-vs-random end-to-end check over websockets
  bench_bridge.py      bridge throughput against number of processes/workers
  bench_env.py         self-play env throughput, with and without the encoders
  eval_baselines.py    round robin between the baselines on the evaluation suite
  train_ppo.py         PPO self-play training for the battle model (checkpoint/resume)
  eval_ppo.py          a PPO checkpoint against the baselines on the evaluation suite
  build_team_pool.py   build the self-play team pool from usage stats, pastes, mutations
tests/
```

## Setup (Windows, PowerShell)

Run the Node install from PowerShell. npm's install scripts fail under Git Bash on this machine.

```powershell
uv sync                                   # Python 3.13 env with poke-env
./scripts/setup_showdown.ps1              # Showdown -> ~/dev/pokemon-showdown, exports data/dex
node showdown_tools/random_team.js --n 500 --seed 1 --out data/teams/random_regmd.jsonl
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

## Self-play environment

`champions_rl.env` turns the bridge into a two-agent environment for training. Both sides are agents. The env runs many battles across several workers and hands out *decisions*, one for each (battle, side) that owes Showdown a choice:

```python
from champions_rl.env import ObsEncoder, SelfPlayEnv

env = SelfPlayEnv([SimWorker(), SimWorker()], pick_two_teams, battles_per_worker=16)
encoder = ObsEncoder()
while True:
    batch = env.recv()                     # decisions from one worker, plus battles that ended
    obs = encoder.encode_batch(batch.decisions)
    env.send(batch, policy(obs, batch))    # one (slot 1, slot 2) action pair per decision
```

`recv`/`send` work one worker at a time, in the style of EnvPool. While Python encodes and runs the policy on one worker's batch, the other workers keep simulating. `run_policies(env, {"p1": f, "p2": g})` plays a fixed number of battles between two batched policies.

- **Requests.** Move requests and forced switches (after a faint, U-turn, Eject Button) become decisions. `wait` requests are skipped. Team preview is picked uniformly at random inside the env, since the battle model trains on random selections. `teampreview="agent"` returns it as a 90-way decision instead.
- **Actions** (`env/actions.py`). Each active slot picks one of 27 actions: move (4) × target (foe a, foe b, our other slot) × Mega flag, a switch to one of the 2 bench Pokémon, or pass. Moves that take no target (spread, self, field, locked moves) use the first target only. Slot 2 is picked after slot 1 under `joint_mask2`: the same bench Pokémon can't come in twice, only one Pokémon Mega Evolves, and in a forced switch with one replacement for two empty slots exactly one slot passes. Team preview is one categorical over 90 picks (which 4 × which 2 lead).
- **Masks** come from the request JSON, not poke-env's `valid_orders`, and moves are sent by slot index (`move 2 1 mega`). If a Pokémon's only usable move targets an empty ally slot (Helping Hand after the ally fainted), that move is allowed, since Showdown accepts it and the move just fails.
- **Actor observation** (`env/encoder.py`), only what the player can see. There are 10 rows: our 4 in request order, then the opponent's 6 in team-preview order. Unseen opponents carry only their species. Each row has 7 ids (species, item, ability, 4 moves) and 110 features: HP, status, boosts, slot, PP, disabled moves, volatile effects, Protect count and more. A 79-feature `field` vector covers weather, terrain, rooms, both sides' conditions with turn counts, the turn number and the request type. The species id is the *current* forme (Megas, Aegislash-Blade), which poke-env doesn't track for the opponent. `TrackedBattle` follows it from the protocol, and it also fixes poke-env's weather clock, which resets on every upkeep line.
- **Critic input.** The actor observation plus the opponent's 4 as the opponent's own request describes them (exact HP, stats, items, all moves). Both views live in the same process, so this costs no extra simulator output.
- **Static tables** (`env/vocab.py`). Ids come from the dex export in sorted order. `Vocab.fingerprint` changes whenever any id does, so store it with checkpoints. `build_static_tables` gives per-species features (types, base stats) and per-move features (type, power, accuracy, priority, target, flags) for the network to look up. That keeps per-decision encoding small.

Checks (`tests/test_env.py`). Unit tests run the masks and choice strings against hand-written requests: locked moves, fainted slots, trapping, double forced switches, and ally targets from either slot. In 200 uniformly random battles, team preview included, the env must send 0 illegal choices. A 1,000-battle run also sent none. "[Unavailable choice]" rejections are counted separately: Showdown sends them when a disable the player couldn't see (Imprison, a hidden Disable) blocks a move, and it follows up with a corrected request. A second test checks every actor observation against the opponent's own view. At most 4 opponents are revealed, unseen ones carry nothing beyond their species, and revealed moves and items are real. Forme ids on the field match the owner's request.

## Baselines and evaluation

Training progress is measured against fixed opponents on a fixed set of battles.

**Baselines** (`champions_rl.baselines`). Each one is a batched env policy (`List[Decision] -> List[Action]`), the same interface the trained model will have. They see only what the player can see: our own request and the public battle state.

- `random`: uniform over legal actions.
- `maxdamage`: each slot uses the move and target with the highest expected damage on the foes, minus damage to its ally. It Mega Evolves when it can. On a forced switch it brings in the bench Pokémon with the best matchup.
- `heuristic`: scores both slots together. Damage on each foe counts up to the HP it has left, plus a KO bonus, weighted toward the foe that threatens us more, so the two slots focus fire without overkill. Spread moves count every target they hit, and friendly fire counts against them. It also uses Fake Out on a Pokémon's first turn, uses Protect when a slot is threatened (never twice in a row), and sets Tailwind or Trick Room when that flips the speed order. It switches out when the bench Pokémon would take much less damage. Foes are assumed to aim mostly at whichever of our Pokémon they hurt most. A foe that is flinched, or KO'd before it moves, deals no damage that turn.

Randomness is seeded per decision (policy seed, battle, side, request id), so a baseline's choices don't depend on which other battles share its batch.

**Damage estimate** (`baselines/damage.py`). It follows Showdown's level-50 formula with STAB, type effectiveness, spread reduction, weather, terrain, screens, burn, stat stages, common items and abilities (immunities included), multi-hit moves, variable-power moves and accuracy. Opponent stats come from base stats with an even Stat Point spread (Champions: base + 20 + SP at level 50; HP base + 75 + SP). An unrevealed ability counts in proportion to the abilities the species can have. Checked against Showdown's own `getDamage` (`showdown_tools/damage_oracle.js`) on ~5,000 cases from random teams with exact stats, the median error is 1.5% and 98% of cases fall within 15%. The remaining misses are reactive moves (Counter, Fling), which are scored as 0.

**Evaluation suite** (`champions_rl.eval`). `EvalSuite.build(teams, n, seed)` fixes n matchups. Each fixes both teams, the simulator seed and both sides' team-preview picks (uniformly random, as in battle-model training). `evaluate(suite, A, B, workers)` plays every matchup twice, with A in each seat, so team strength and seat bias cancel. The 95% interval treats the two games of a matchup as one sample. `fingerprint()` hashes the suite, so results can be tied to it. With deterministic players the whole evaluation replays exactly, whatever the worker count.

`uv run python scripts/eval_baselines.py --matchups 500 --workers 3` (500 matchups = 1,000 games per pairing; results go to `runs/eval/`):

| Pairing (random teams, Reg M-C) | First player's score | Games | Wall time |
|---|---|---|---|
| random vs maxdamage | 3.2% ± 1.1 | 1,000 | 29 s |
| random vs heuristic | 2.9% ± 1.0 | 1,000 | 39 s |
| maxdamage vs heuristic | 49.1% ± 2.2 | 1,000 | 46 s |

Both damage players beat random ~97% of the time. On random teams the heuristic is no better than max-damage: battles last ~8 turns, random sets rarely carry Fake Out or speed control, and about three quarters of the seat-swapped matchups split 1-1, so the team decides. Tuning didn't change that. Ablations of the KO bonus, the Protect and switch logic, foe-aim prediction and threat weighting all stayed within ±2 points of 50%. Expect the heuristic's doubles logic to matter more once real teams are in the pool (step 5). In battles with the heuristic's team drawn from random teams that carry Fake Out, Protect or Tailwind, Showdown's logs show 21/21 Fake Outs and 232/233 Protects succeeding.

Checks (`tests/test_baselines.py`): the damage estimate against the Showdown oracle (median error < 3%, > 90% within 15%), hand-checked cases (Levitate, 4× vs ½×, spread, Champions stat formula, Mega-Z formes), no illegal choices and > 85% wins against random for both damage players, and an identical replay of the suite with a different worker count and concurrency.

## Team pool

`uv run python scripts/build_team_pool.py --month 2026-11 --usage-format gen9championsvgc2026regmc` writes `data/teams/pool_<format>.jsonl` (one `{"packed", "export", "source"}` per line, ~40 s). Every team passes Showdown's validator (`showdown_tools/team_tools.js`). Until Smogon publishes Reg M-D stats (December's file, early January), `--usage-format` samples from M-C usage while every team is still validated for the current format. Load it with `TeamPool.from_file(path, source_weights={"usage": 0.5, "mutant": 0.35, "random": 0.15})`.

Sources:

- **usage**: sampled from Smogon's monthly ladder stats (`smogon.com/stats/<month>/chaos/<format>-1500.json`, fetched once to `data/usage/`; Reg M-C November 2026 covers ~1.06M battles). The first species is drawn by usage. Each next one is drawn by its mean co-usage with the members already picked, plus a 5% share of plain usage. The rules: Species Clause on base species, at most one Mega, and Item Clause. Each set draws its ability, item, 4 moves (without replacement) and Stat Point spread from that species' own distributions. Options under 1% are dropped. Megas come from their battle-forme entries (`Metagross-Mega`), and `team_tools.js` turns them back into base species + stone.
- **paste**: real teams from Showdown export / pokepaste text (`--pastes <folder of .txt>`; a file may hold several teams separated by `=== [format] name ===` headers). pokebase.app's team listings are disallowed in its robots.txt, so nothing is scraped from it.
- **mutant**: usage-guided edits of usage/paste teams (`mutate_team`: swap a move, item, ability, spread or a whole member chosen by co-usage), 2 edits per team by default.
- **random**: random legal teams (`random_team.js`).

Limitations: the chaos files only hold per-species marginals, so a set's moves, item and spread are drawn independently. You get plausible sets, not exact copies of real ones. For example, a sampled set can pair a special spread with physical moves when the species runs both. Real pastes fill that gap.

**Opponent-set belief** (`usage.SetBelief`). `posterior(species, revealed_moves, item, ability)` gives P(has move) for every move, plus item, ability and spread distributions. Revealed moves get probability 1. The remaining 4 − r slots are shared among the unrevealed moves in proportion to usage, with each probability capped at 1. The baselines and encoder don't use it yet.

Baselines on usage teams (`scripts/eval_baselines.py --teams data/teams/pool_gen9championsvgc2026regmc.jsonl --source usage`, suite `f5c3558aa975`):

| Pairing (usage teams, Reg M-C) | First player's score | Games |
|---|---|---|
| random vs maxdamage | 3.5% ± 1.1 | 1,000 |
| random vs heuristic | 3.4% ± 1.1 | 1,000 |
| maxdamage vs heuristic | 44.0% ± 2.4 | 1,000 |

With realistic teams (Fake Out, Protect, Tailwind, Trick Room and Intimidate are common), the heuristic now beats max-damage, unlike on random teams. Battles are shorter, at ~6 turns.

Checks (`tests/test_teams.py`): usage parsing, ≥95% of sampled teams and mutants validate (mutants differ from their parent), paste import, including a broken paste, the belief update, and pool source weights.

## Battle model: PPO self-play

`champions_rl.rl` trains the battle model with PPO, entirely through self-play. The baselines are only used for evaluation.

```powershell
uv run python scripts/train_ppo.py --name cpu1 --updates 60                 # runs/ppo/cpu1/
uv run python scripts/train_ppo.py --name cpu1 --updates 80 --resume        # continue (spot-safe)
uv run python scripts/eval_ppo.py runs/ppo/cpu1/checkpoints/update_00080.pt --matchups 1000
```

**Network** (`rl/network.py`, ~425k parameters at the CPU default `d_model=64`).
- **Rows.** Each Pokémon row becomes a token built from its species (a learned embedding plus static base stats and types), item, ability, four moves (each a learned embedding plus static move data, PP, disabled and known flags) and its battle-state features. A field token is added, and a 2-layer transformer mixes the tokens.
- **Actor.** Slot 1 scores its 27 actions with a query from its own token and the global token. Each action is described by the move token, the target token (foe a, foe b or ally, located through the slot features, or the bench Pokémon for a switch), the Mega flag and the action features. Slot 2 is scored the same way, with slot 1's chosen action added to its query, so the policy is P(a1)·P(a2 | a1) under `joint_mask2`.
- **Critic.** A separate transformer over the actor's rows plus the opponent's four exact rows (asymmetric actor-critic).
- **Memory.** The actor sees only the current observation. A recurrent core over the turn history is not built yet.

**Action features** (`rl/features.py`). For every (slot, action) pair, the baselines' damage estimate supplies:
- expected damage to each foe and to the ally, plus the KO flags
- whether the move goes first, Fake Out flinches, Protect, Mega and speed control
- for switches, the incoming Pokémon's matchup and the threat it would face

These features use only what the player can see. Without them the network would have to learn the damage formula and the type chart from wins and losses alone, which takes far more battles than a CPU run has.

**Training** (`rl/trainer.py`, `rl/ppo.py`).
- **Opponents.** 80% of battles are mirrors (the learner plays both sides, and both trajectories are trained on). 20% are against a past checkpoint: snapshots are taken every 5 updates and the last 10 are kept, and only the learner's side is trained on.
- **Rewards.** ±1 for a win or loss, plus potential-based HP-difference shaping (coefficient 0.5, annealed to 0 by update 60). Advantages use GAE (γ 0.99, λ 0.95), with values recomputed by the current critic before each update.
- **Update.** One update per 8,192 learner decisions: 4 epochs of 1,024-step minibatches, clip 0.2, early stop when KL exceeds 0.05.
- **Teams.** Drawn from the pool (usage 0.5, mutant 0.35, random 0.15). Team preview is uniformly random. The teams of the 100-matchup evaluation suite are held out of training.
- **Checkpoints.** `latest.pt` is written atomically every 5 updates and on Ctrl+C. It holds the network, optimizer, league, counters and every RNG state, so `--resume` continues the run; `--ppo '{"lr": ...}'` can change the learning rate on resume. A weights-only `update_XXXXX.pt` is kept for each checkpoint, and it is stored with the vocab fingerprint.
- **Logging.** Every update appends a row to `metrics.jsonl`, and so does every evaluation, which also records the suite fingerprint.

**First CPU run** (`runs/ppo/cpu1`, dev laptop, 3 Node workers, 1 Python process). It ran 80 updates: 657k learner decisions and 43k battles in 69 minutes of training time. The learning rate was 3e-4 for updates 1–25, 1e-3 for 26–60 (resumed), and 3e-4 again for 61–80. The entropy coefficient was 0.01, then 0.005 from update 26. The greedy policy against the baselines on usage teams (suite `n1000-s0`; its first 100 matchups are the held-out training-eval suite):

| Checkpoint | vs random | vs maxdamage | vs heuristic |
|---|---|---|---|
| update 0 (untrained) | 74.5% (200 games) | 11.0% (200 games) | |
| update 25 | | 50.3% ± 1.7 | |
| update 45 | | 52.1% ± 1.7 | |
| update 60 | | 51.9% ± 1.7 | 45.9% ± 1.7 |
| **update 80** | **97.6% ± 0.7** | **52.5% ± 1.7** | 46.8% ± 1.7 |
| *for reference: heuristic* | | 56.6% ± 1.7 | |

Rows with ± are 2,000 games each (1,000 matchups × both seats).

- **It learns.** Against random it goes from 74.5% at initialisation to ~97% by update 5. Against max-damage it goes from 11% to ~45% by update 5 (≈40k decisions, 5 minutes), and passes 50% by update 30.
- **It beats max-damage, narrowly.** The 95% interval at update 80 is 50.8–54.2%. That margin is smaller than it looks: in ~73% of matchups each side wins once after the seat swap, so the result turns on the other ~27%, and there the agent wins about 2 to 1.
- **It doesn't reach the hand-written heuristic yet.** It scores 46.8% against it.
- **It plateaued** from about update 45, at roughly 52%, whatever the learning rate. Its play resembles max-damage's: it rarely switches and uses Protect a little more (3.5% of slot actions vs 0.6%).
- **Greedy beats sampled.** Sampling from the policy instead scores 50.7% against max-damage.
- **Cost.** An update takes ~25 s of collection plus ~20 s of PPO on the CPU. Collection runs at ~23 battles/s (~330 learner decisions/s), and 60% of it is spent in the learner's own Python: encoding, action features and the network, about 1.8 ms per decision.
- **Errors.** 0 illegal choices and 0 action-feature failures over the whole run.

Next levers, in the likely order of payoff: much more experience and a bigger network (657k decisions is about an hour of one laptop); several actor processes per learner (one Python process is the bottleneck); feeding the opponent-set belief (`usage.SetBelief`) into the observation; and a recurrent core.

Checks (`tests/test_ppo.py`):
- GAE against a direct sum, and the shaping telescoping to the outcome.
- 40 real battles with 0 illegal choices; the training pass's log-probabilities match the acting pass's to 1e-4.
- A two-update run that checkpoints, resumes and keeps counting.
- League snapshots stay playable until their battles end.

## Switching regulation

Every regulation-specific setting depends on the format ID. To move to a new regulation, for example M-D once Showdown adds it:

```powershell
$env:CHAMPIONS_FORMAT = "gen9championsvgc2026regmd"
./scripts/setup_showdown.ps1     # pulls the latest Showdown and re-exports data/dex/<format>
```

`data/dex/<format>/meta.json` records the Showdown commit the data came from. Then rebuild the team pool from that regulation's usage stats (`build_team_pool.py --month <first full month>`). Until a month of M-D ladder data exists, M-C stats are the closest prior, but species or moves the new regulation removed will fail validation and be dropped.

## Throughput (dev laptop: Ryzen 5 5600H, 6 cores / 12 threads; Reg M-C; random vs random)

| Path | Battles/s | Turns/s |
|---|---|---|
| Raw simulator, one process (`bench_sim.js`) | ~18 | ~276 |
| Raw simulator, 12 processes in parallel (whole laptop ceiling) | ~45–49 | |
| poke-env over websockets, one Python process, concurrency 8 | ~6.5 | |
| Bridge, 1 Python process × 1 worker | ~13.5 | ~217 |
| Bridge, 1 Python process × 2 workers | ~20.6 | ~334 |
| Bridge, 3 Python processes × 3 workers | ~36 | ~590 |
| Self-play env, 1 Python process × 2 workers, masked random play, actor + critic encoding | ~19–21 | ~350–390 |
| Self-play env, 1 Python process × 3 workers, same | ~24–27 | ~420–480 |

`uv run python scripts/bench_bridge.py --procs 1 2 3 4 --workers 3 --battles 300`:

| Python procs × workers | Battles/s | Battles/s per worker |
|---|---|---|
| 1 × 3 | 21.2 | 7.1 |
| 2 × 3 | 30.8 | 5.1 |
| 3 × 3 | 36.0 | 4.0 |
| 4 × 3 | 35.9 | 3.0 |

One bridge process with 2 workers beats a single raw-simulator core, and the whole laptop reaches ~75–80% of its raw-simulator ceiling. Per-worker rates fall as processes are added because the 6 physical cores are shared through SMT and the clock drops under load, which also happens to the raw simulator. In the Node worker, ~83% of the time is spent in Showdown's battle engine itself (event-handler lookup), so the worker has little overhead left to remove.

The env's masks are cheaper than poke-env's random orders, so one env process runs slightly faster than the bare bridge. `scripts/bench_env.py` times the encoders on their own. Encoding a decision for both actor and critic costs ~135 µs with the machine otherwise idle, and ~200–250 µs when Node workers share the cores. That's 15–25% of one process's wall time, so it's the first place to look if training profiles show Python as the limit. A battle has ~38 decisions (both sides), so encoding adds ~5–10 ms per battle.

For sizing the training machine at random play: a Node worker that never waits simulates ~18 battles/s (~55 ms per battle), and one Python process saturates at ~21 battles/s (poke-env parsing plus the random policy, ~45 ms per battle). Feature encoding and network inference will add to the Python side, so plan on more Python processes than this ratio suggests.
