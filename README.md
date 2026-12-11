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
  usage.py             Smogon usage stats: independent team sampler, mutations and belief (older runs)
  sheets.py            open team sheets from public Bo3 replays
  setlib.py            coherent set library, team generator and opponent-set belief
  players.py           random player for poke-env over websockets (smoke test)
  baselines/           evaluation baselines: random, max-damage, heuristic + damage estimate
  eval.py              fixed evaluation suite, seat-swapped matches, round robin
  sim/                 direct simulator bridge: Node workers + poke-env state tracking (+ speed/item evidence)
  env/                 self-play env, action space + masks, observation encoders, belief evidence
  rl/                  battle model: network, action features, PPO, self-play trainer
  search.py            one- or two-turn lookahead on top of the battle model (SearchPolicy)
  distill.py           search-distillation shards, targets and losses
scripts/
  setup_showdown.ps1   clone/build Showdown and export the dex
  start_showdown.ps1   run a local server (watch at http://localhost:8000)
  smoke_test.py        random-vs-random end-to-end check over websockets
  bench_bridge.py      bridge throughput against number of processes/workers
  bench_env.py         self-play env throughput, with and without the encoders
  eval_baselines.py    round robin between the baselines on the evaluation suite
  train_ppo.py         PPO self-play training for the battle model (checkpoint/resume)
  eval_ppo.py          a PPO checkpoint against the baselines on the evaluation suite
  eval_search.py       search on a checkpoint vs a baseline or head-to-head; sharding, replays
  merge_evals.py       join the shard files of one sharded eval_search.py run
  compare_evals.py     paired comparison of two result files on the same suite
  gen_search_data.py   self-play with search, recorded as distillation shards
  distill.py           train a student (or only its critic) on distillation shards
  critic_probe.py      is a run's critic undertrained? fits critics offline on frozen-policy games
  scrape_team_sheets.py  download open team sheets from Champions Bo3 replays
  build_set_library.py build the coherent set library from usage stats and team sheets
  build_team_pool.py   build the self-play team pool (sheets, generated, mutants, random)
  eval_belief.py       opponent-set belief accuracy on held-out real teams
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
- poke-env applies `-copyboost` (Psych Up) backwards, giving the target the user's stat stages. The bridge copies the target's stages to the user.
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
- **Actor observation** (`env/encoder.py`), only what the player can see. There are 10 rows: our 4 in request order, then the opponent's 6 in team-preview order. Unseen opponents carry only their species, unless the belief is on. Then every opponent row gets its unrevealed move slots filled with the most likely remaining moves, an unknown item or ability with the most likely one, and expected stats, all from the opponent-set belief (see *Team pool and opponent sets*). Probability columns say how sure each guess is, and `F_MOVE_KNOWN` still marks what was actually revealed. Each row has 7 ids (species, item, ability, 4 moves) and 110 features: HP, status, boosts, slot, PP, disabled moves, volatile effects, Protect count and more. A 79-feature `field` vector covers weather, terrain, rooms, both sides' conditions with turn counts, the turn number and the request type. The species id is the *current* forme (Megas, Aegislash-Blade), which poke-env doesn't track for the opponent. `TrackedBattle` follows it from the protocol, and it also fixes poke-env's weather clock, which resets on every upkeep line.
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

## Team pool and opponent sets

Training teams and the battle model's guesses about opponent sets both come from one **set library**: complete sets (moves, item, ability, nature and spread together), because a set is built around a role and its parts go together. Choice Specs means no Protect. A Brave 0-Speed spread goes with Trick Room.

```powershell
uv run python scripts/scrape_team_sheets.py     # real team sheets from public Bo3 replays -> data/sheets/ (~1 replay/s, resumable)
uv run python scripts/build_set_library.py      # -> data/sets/library_<format>.json (~15 s)
uv run python scripts/build_team_pool.py        # -> data/teams/pool_<format>.jsonl (~1 min)
uv run python scripts/eval_belief.py            # belief accuracy on held-out real teams
```

**Team sheets** (`sheets.py`). The Champions Bo3 formats force Open Team Sheets: each replay's log has every Pokémon's species, item, ability, four moves and nature. Only Stat Points are hidden. `replay.pokemonshowdown.com` has no robots.txt. Only one game per Bo3 series is fetched, and a player's repeated team counts once. Player names are not stored; a short hash is kept for de-duplication only. Current data: 820 Reg M-D sheets (every Bo3 series since the format opened on 2 December) and 2,132 Reg M-C ones. The scrape was stopped at about 2,000 M-C series and can be resumed for more.

**Set library** (`setlib.py`). For each of the 338 species legal in M-D:
- **Real sets** from the sheets (17.7k sets). M-D sheets count double.
- **Model sets** from a role-aware sampler, which fills the tail and covers species with few sheets. It draws a nature, then an item, then four moves one at a time. Each pick is weighted by the species' own usage (chaos marginals blended with sheet marginals, nothing cut off) times lifts learned from the sheets across all species: move × nature, item × nature, item × move (Choice Specs × status moves 0.27, Assault Vest × status 0.10) and move × move within a species. Each lift compares observed counts with what independence *within each species* predicts. That measures how parts go together, not which species are common.
- **A species' prior mixes the two**: λ·real + (1 − λ)·model, with λ = n/(n + 20) for n sheet sets.
- **Nature filter** (`nature_fits`): when the library loads, model sets whose nature fights their moves are dropped: a raised Attack with no physical attack (Adamant with Draco Meteor and Hyper Voice), a raised Special Attack with no special attack, a lowered stat that 2+ attacks use while no attack uses the other (a support with one weak attack may lower it), or a raised Speed on a Trick Room setter. Real sheet sets are kept as players built them (0.4% of them break a rule, e.g. Timid Trick Room Indeedee). That removed 2.8% of model-set weight; clashing sets in the pool's usage teams fell from 79 to 57 of 18,000, all of the rest real sheet sets.
- **Spreads**: chaos spreads are grouped by nature and by where the points went (each stat bucketed 0–3 / 4–15 / 16–27 / 28–32). Every spread is kept; the old 1% cutoff dropped 43% of spread usage. A set's spread is drawn from its nature's groups weighted by its moves (`spread_weight`): weight 0 for any points (4+) in Attack without a physical move (Fake Out and Foul Play don't count), in Special Attack without a special move, or in Speed on a Trick Room setter, and for unset spreads (under 60 of the 66 points; 0.6% of chaos usage); ×2 for 16+ in the attacking stat that 2+ moves use. When nothing is left, or the species has no chaos spreads for that nature (~20% of species-weighted sets, mostly rare species), `heuristic_spread` builds one from the set: the attacking stat its moves use (Body Press: Defence); full Speed with a Speed-raising nature, Choice Scarf or Focus Sash, none under Trick Room, a Speed-lowering nature or a speed-doubling ability, otherwise full for a base-80+ attacker; the rest into HP and bulk (toward the nature's raised stat, Special Defence with Assault Vest, evenly for supports); never the stat the nature lowers.
- **Team-context lifts** come from the sheets' whole teams. For example, a slow nature is 1.7× as likely when a teammate provides Trick Room. The same goes for Tailwind, sun, rain, sand and snow, acting on natures, moves and abilities.

**Pool sources** (every team passes Showdown's validator, `showdown_tools/team_tools.js`):
- **sheet**: the real teams, with Stat Points drawn from the species' spread groups for the sheet's nature and moves. 2,650 of 2,660 distinct teams validate. Some M-C teams fail because M-D removed a species or move.
- **usage**: generated teams. Species are drawn by co-usage (chaos teammates blended with sheet co-occurrence); Species Clause, Item Clause, at most one Mega. Each set is a whole library set, then re-drawn once given what its teammates provide (`sample_library_team`). 3,000 teams, 100% valid.
- **mutant**: real sheet teams with 1–3 members replaced (45% / 35% / 20%) by Pokémon that fit the rest (`replace_members`). The new species is drawn by its synergy with *every* remaining member (geometric mean of teammate rates: chaos co-usage blended with sheet co-occurrence), its set from its library sets re-weighted by what the team provides. The team keeps its archetype: replacing the only Trick Room, Tailwind or weather setter requires a replacement that sets it too, and nothing new may clash (a second weather, Trick Room on a Tailwind team or the reverse, one set bringing two weathers). Hard cores (Tatsugiri + Dondozo) stay together; Mega stones count their Mega's ability (Mega Froslass sets snow). On 3,594 test mutants: 0 new clashes, 0 lost archetype features; mutants show the real teams' own rates of two weathers (4–5%) and Trick Room + Tailwind (13%), both inherited from the parent. `--mutant-mode edit` gives the old small edits of sheet and usage teams (`mutate_library_team`; the cpu5 pool, kept as `pool_<format>_cpu5.jsonl`).
- **paste**: real teams from Showdown export text (`--pastes`).
- **random**: random legal teams (`random_team.js`).

`--sampler independent` builds usage and mutant teams the old way (each part drawn on its own; `usage.sample_usage_team` / `mutate_team`). The old pool is kept as `pool_<format>_independent.jsonl`. Load a pool with `TeamPool.from_file(path, source_weights={"sheet": 0.4, "usage": 0.3, "mutant": 0.15, "random": 0.15})`.

How often generated sets do something real players almost never do, as a share of sets:

| | Choice item + Protect | Trick Room + Speed nature | −Atk nature, 2+ physical attacks | Distinct moves (usage + mutant) |
|---|---|---|---|---|
| Real sheets (M-D) | 0.16% | 0.06% | 0.14% | |
| Old pool (independent) | 4.0% | 0.67% | 0.37% | 393 |
| New pool, usage teams | 0.29% | 0.24% | 0.18% | 466 |

**Opponent-set belief** (`setlib.LibraryBelief`, drop-in for the old `usage.SetBelief`). It starts from the species' prior sets and multiplies each by 10⁻³ for every fact it contradicts: a revealed move it lacks, a different item or ability. Contradicted sets fade instead of vanishing, so an off-library set still gets the closest sets' guesses. Then:
- **Team context.** P(a teammate provides Trick Room, Tailwind or weather) comes from the other team-preview species and anything they revealed. It re-weights each set through the team lifts.
- **Speed order** (`sim/speed.py`). When one of ours and one of theirs use same-priority moves in a turn, the order bounds the foe's Speed × item multiplier (Choice Scarf ×1.5, Iron Ball ×0.5). Sets whose spreads can't fit lose weight, and the expected stats follow. Only clean comparisons count. Skipped: status, healing or order-changing moves, possible speed abilities in play, Illusion teams, Speed Swap, Skill Swap, Transform, and the rest of any turn in which something changed speed or order.
- **Items.** `TrackedBattle.original_items` remembers the first item seen on a Pokémon, so a berry that was eaten or an item that was knocked off still counts. Items that changed hands (Trick, Thief) become unknown.
- **Moves.** Revealed moves have probability 1. The rest are read off the weighted sets and share the remaining 4 − r slots, with 2% spread over the species' whole legal movepool, so no legal move is ever impossible.
- **Before Mega Evolution**, a base forme also covers its Mega sets (holding the stone), weighted by forme usage.
- **Output.** The posterior also holds expected stats, a nature distribution and the 16 likeliest whole movesets. The baselines' threat estimate (used by the action features) takes the expected best attack over those movesets instead of treating moves as independent.

`env/belief_view.py` gathers that evidence from a player's view for the encoder and the action features. Checkpoints trained with the old belief (3-element `belief_usage`, e.g. cpu4) still get exactly the inputs they were trained on.

Accuracy on held-out real M-D teams (`scripts/eval_belief.py`: 15% of M-D teams held out by team, library built without them, 492 sets both beliefs cover, scored before Mega Evolution). Precision is the share of the belief's top guesses for the still-hidden moves that are right:

| Revealed | Old (independent) | New | New + team context | Item top-1 (old / new) |
|---|---|---|---|---|
| 0 moves | 0.735 | 0.794 | 0.800 | 0.34 / 0.62 |
| 2 moves | 0.687 | 0.789 | 0.789 | 0.34 / 0.68 |
| 3 moves | 0.640 | 0.748 | 0.748 | 0.34 / 0.69 |
| 3 moves + item | 0.630 | 0.766 | 0.762 | |

The old belief gets worse as moves are revealed and ignores a revealed item. The new one uses both. Team context adds about half a point. Over 400 random-team battles (all items and abilities), every speed bound held the foe's true Speed. Encoding plus action features cost ~2.0 ms per decision, against ~1.2 ms with the old belief.

The rare-move side of the tail is handled in the network: with `--net '{"shared_rare_moves": true}'`, moves that fill under 0.005% of move slots (by library usage) share one learned embedding. They are then read through their static data (type, power, accuracy, priority, target, flags) rather than an embedding that has barely been trained.

Baselines on usage teams (`scripts/eval_baselines.py --teams data/teams/pool_gen9championsvgc2026regmc.jsonl --source usage`, suite `f5c3558aa975`):

| Pairing (usage teams, Reg M-C) | First player's score | Games |
|---|---|---|
| random vs maxdamage | 3.5% ± 1.1 | 1,000 |
| random vs heuristic | 3.4% ± 1.1 | 1,000 |
| maxdamage vs heuristic | 44.0% ± 2.4 | 1,000 |

With realistic teams (Fake Out, Protect, Tailwind, Trick Room and Intimidate are common), the heuristic now beats max-damage, unlike on random teams. Battles are shorter, at ~6 turns.

Checks (`tests/test_teams.py`): usage parsing, ≥95% of sampled teams and mutants validate (mutants differ from their parent), paste import, including a broken paste, the independent belief update, and pool source weights. `tests/test_setlib.py`:
- team-sheet parsing, and spread groups keeping every spread
- the library holding whole sets and learning the Choice-item lift
- the belief: Choice Specs cuts Protect, the tail floor, Mega sets before evolution, speed bounds moving expected Speed, team context (Trick Room raises slow natures)
- ≥95% of generated teams and ≥90% of mutants validate
- protocol-level speed bounds (priority and mid-turn speed changes ignored, Speed Swap), remembered items, and Psych Up
- in `tests/test_env.py`, every speed bound holding the foe's true Speed over real battles, with both beliefs

## Battle model: PPO self-play

`champions_rl.rl` trains the battle model with PPO, entirely through self-play. The baselines are only used for evaluation.

```powershell
uv run python scripts/train_ppo.py --name cpu1 --updates 60                 # runs/ppo/cpu1/
uv run python scripts/train_ppo.py --name cpu1 --updates 80 --resume        # continue (spot-safe)
uv run python scripts/eval_ppo.py runs/ppo/cpu1/checkpoints/update_00080.pt --matchups 1000
```

**Network** (`rl/network.py`, ~467k parameters at the CPU default `d_model=64`, memory included).
- **Rows.** Each Pokémon row becomes a token built from its species (a learned embedding plus static base stats and types), item, ability, four moves (each a learned embedding plus static move data, PP, disabled and known flags) and its battle-state features. A field token is added, and a 2-layer transformer mixes the tokens.
- **Actor.** Slot 1 scores its 27 actions with a query from its own token and the global token. Each action is described by the move token, the target token (foe a, foe b or ally, located through the slot features, or the bench Pokémon for a switch), the Mega flag and the action features. Slot 2 is scored the same way, with slot 1's chosen action added to its query, so the policy is P(a1)·P(a2 | a1) under `joint_mask2`.
- **Critic.** A separate transformer over the actor's rows plus the opponent's four exact rows (asymmetric actor-critic). `--net '{"critic_d_model": 128, "critic_layers": 3}'` sizes it apart from the actor (feed-forward width scales with it); `critic_view: "actor"` gives it only the actor's observation. The critic only runs during the update, so a bigger one doesn't slow collection.
- **Memory** (`memory=64`, from cpu4 on). A GRU runs over one side's decisions in a battle. Its input is the actor's summary of the observation plus our previous two slot actions; its output is added to the token the slot queries read. The output starts at zero, so a fresh network acts memoryless. Acting steps it one decision at a time, and training replays whole trajectories. The critic stays memoryless.
- **Rare moves** (`shared_rare_moves`, cpu5). Moves under `--rare-move-share` (0.005%) of move slots share one learned embedding and are read through their static data. The map is saved with the weights.

**Action features** (`rl/features.py`). For every (slot, action) pair, the baselines' damage estimate supplies:
- expected damage to each foe and to the ally, plus the KO flags
- whether the move goes first, Fake Out flinches, Protect, Mega and speed control
- for switches, the incoming Pokémon's matchup and the threat it would face

These features use only what the player can see. Without them the network would have to learn the damage formula and the type chart from wins and losses alone, which takes far more battles than a CPU run has.

**Training** (`rl/trainer.py`, `rl/ppo.py`).
- **Opponents.** Self-play only: 80% of battles are mirrors (the learner plays both sides, and both trajectories are trained on), 20% are against a past checkpoint (snapshots every 5 updates, the last 10 kept; only the learner's side is trained on). The scripted players are benchmarks, not training opponents (cpu2–cpu5 also trained against heuristic 15% / maxdamage 5%, `--baselines`).
- **Paired games** (`paired`, from cpu6). Every matchup is played twice with the teams swapping seats, the same battle seed, and each team bringing the same four and leads in both games. The partner game starts at a random later point, at least `--pair-min-gap` (32) battle starts after the first, never straight after. Each game is credited with its own result: the critic sees both whole teams, so it already accounts for team strength. `--paired-credit` instead credits (own result − what the same team got in the other game) / 2 and holds trajectories until the partner game ends. The first cpu6 attempt (kept as `runs/ppo/cpu6_pairedcredit`) used that and stalled: on the balanced pool the same team won both games only 60% of the time (301 pairs), so 60% of games scored 0, about half of the credit's variance was the other game's luck, and the critic explained 2% of returns after 12 updates (cpu5: 40%). `--no-paired` gives single games.
- **Rewards.** ±1 for a win or loss, plus potential-based HP-difference shaping (coefficient 0.5, annealed to 0 by update 60). Advantages use GAE (γ 0.99, λ 0.95), with values recomputed by the current critic before each update.
- **Update.** One update per 8,192 learner decisions: 4 epochs of 1,024-step minibatches, clip 0.2, early stop when KL exceeds 0.05. `value_epochs` adds critic-only epochs after them. By default one Adam group and one gradient clip (0.5) cover the whole network; `--ppo '{"critic_lr": ..., "critic_max_grad_norm": ...}'` (either one) gives the critic its own learning rate and clip, and clips the actor on its own. Resuming with the split switched on or off keeps Adam's moments.
- **Teams.** Drawn from the pool: sheet 0.47, usage 0.35, mutant 0.18, no random teams (cpu5: sheet 0.4, usage 0.3, mutant 0.15, random 0.15; cpu1–cpu4: the old pool, usage 0.5, mutant 0.35, random 0.15). Random teams lose 97–98% of games against sheet or usage teams, and cpu5's critic calls those games at the first decision (EV 0.85–0.89); every pairing among sheet, usage and mutant teams is close (first-decision EV 0.02–0.13, the sheet side wins 47–55%). With random at 0.15 per side, about 28% of training battles were foregone. Team preview is uniformly random. The 100-matchup evaluation suite is drawn from the real sheet teams (cpu1–cpu4: the old usage teams), and its teams are held out of training.
- **Belief.** `--belief-library` (default `data/sets/library_<format>.json`) gives the coherent belief; `--belief-library ''` the old independent one. The checkpoint records which, and `load_policy` rebuilds it.
- **Checkpoints.** `latest.pt` is written atomically every 5 updates and on Ctrl+C. It holds the network, optimizer, league, counters and every RNG state, so `--resume` continues the run; `--ppo '{"lr": ...}'` can change the learning rate on resume. A weights-only `update_XXXXX.pt` is kept for each checkpoint, and it is stored with the vocab fingerprint.
- **Evaluation.** Every 20 updates (`--eval-every`) the greedy policy plays the 100-matchup suite (both seats) against five scripted benchmarks: heuristic, maxdamage, cautious, pivot and speedcontrol (`--eval-opponents`). The three styles are heuristic variants (`baselines/policies.py`): **cautious** fears incoming damage twice as much and rewards a Protect that blocks a threat (Protect 21% of slot actions vs the heuristic's 9–11%); **pivot** has no switch cost and values the incoming Pokémon's matchup on move turns (switches 4.9% vs 0.7%); **speedcontrol** values Tailwind / Trick Room 6× and Speed-lowering moves (speed control 4.0% vs 2.0%). Each scores 49–51% against the heuristic (200 sheet matchups, both seats); cautious and pivot beat maxdamage 59%, as the heuristic does.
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

**Belief on vs off** (`runs/ppo/cpu2` and `runs/ppo/cpu4`: the same config and seed, 100 updates and ~820k decisions each, and only cpu4 has `belief=True`). On the 100-matchup training-eval suite, where each point is 200 games and about ±5 points, the run with the belief did no better. Over updates 50–100 it averaged 51% against max-damage and 49% against the heuristic, vs 56% and 52% without it. Runs cpu1–cpu3 never had the belief and plateaued anyway (cpu3 still sits at ~55% against both after 200 updates and 1.6M decisions), so the belief's defects are not what holds training back. A belief built from coherent sets may still help once the training teams are coherent too.

**Coherent sets** (`runs/ppo/cpu5`: cpu4's config and seed, GRU memory included, plus the set-library belief, the new pool and shared rare-move embeddings; 100 updates in 80 minutes, 0 illegal choices, 0 feature failures). Both final checkpoints were played on both suites, 500 matchups × both seats = 1,000 games per cell, ±2.5 points (`scripts/eval_ppo.py --matchups 500`):

| update 100 | vs max-damage, old suite | vs max-damage, new suite | vs heuristic, old suite | vs heuristic, new suite |
|---|---|---|---|---|
| cpu4 (independent belief, old pool) | 55.1% | 55.0% | 49.5% | 48.1% |
| cpu5 (coherent belief, new pool) | 54.0% | 57.3% | 48.7% | 48.7% |

"Old suite" is drawn from the old pool's usage teams (`pool_<format>_independent.jsonl --source usage`); "new suite" from real sheet teams (`--source sheet`). Each run trained on teams from its own suite's pool except the first 100 matchups, so each has a small home advantage on one suite. The scores are within noise of each other. Coherent opponents and a more accurate belief did not break the plateau at this scale, which fits the cpu2/cpu4 result above. Play did change: cpu5 uses Protect more (4–6% of slot actions vs 2–4%), Fake Out on turn 1 more (7.4% vs 5.2%) and speed control more (1.5% vs 0.4%), and switches less (0.5% vs 1.9%).

**Rollout size** (`runs/ppo/bs4096`, `runs/ppo/bs16384`: cpu5's config and seed with 4,096 or 16,384 learner decisions per update, ~820k decisions each). Every schedule that counts in updates was rescaled to cover the same number of decisions as in cpu5 (shaping and entropy annealing, snapshot interval, evaluation and checkpoint interval; for 16,384 the snapshots are every 2 updates and 12 are kept, since 2.5 isn't possible). Minibatch (1,024) and epochs (4) stay fixed, so each decision gets the same number of gradient steps. Greedy play on the sheet suite (`--source sheet`), at matched experience; 500 matchups (±2.4) at the first three points and 1,000 matchups (±1.7) at the end:

| decisions | 4,096 vs max-damage / heuristic | 8,192 (cpu5) | 16,384 |
|---|---|---|---|
| ~205k | 52.4% / 44.7% | 50.7% / 43.1% | 49.9% / 41.6% |
| ~410k | 54.1% / 46.5% | 54.4% / 47.2% | 52.8% / 44.1% |
| ~615k | 54.0% / 46.1% | 55.3% / 45.7% | 54.6% / 45.7% |
| ~820k | 57.1% / 47.9% | 57.6% / 48.3% | 57.6% / 46.9% |
| wall time | 94 min | 80 min | 89 min |

Rollout size doesn't change where the agent ends up: the final scores are within 1.4 points of each other, inside the noise. 16,384 is 1–3 points behind early on, since half as many updates move the policy less (entropy 1.31 at the end vs 0.96 and 0.79), but it catches up by 820k. 4,096 is slightly ahead early, within noise, and is the slowest in wall time. This is one seed per setting, so gaps of 1–3 points can't be separated from seed noise. 8,192 stays the default; larger rollouts are safe when more actors feed one learner.

Next levers, in the likely order of payoff: much more experience and a bigger network (657k decisions is about an hour of one laptop); several actor processes per learner (one Python process is the bottleneck); and a larger evaluation (the 200-game training evals swing ±5 points, more than most changes tested so far).

Checks (`tests/test_ppo.py`):
- GAE against a direct sum, and the shaping telescoping to the outcome.
- 40 real battles with 0 illegal choices; the training pass's log-probabilities match the acting pass's to 1e-4.
- A two-update run that checkpoints, resumes and keeps counting.
- League snapshots stay playable until their battles end.

## Search and expert iteration

PPO alone plateaued (~48% vs the heuristic), so the battle model is now improved by **expert
iteration**: play with search on top of the current net, record what the search chose, train the
net to imitate it, repeat.

**Search** (`SearchPolicy`, `src/champions_rl/search.py`). For each decision: our top-k joint
actions and the opponent model's top-k (the same net on the opponent's view), every pair played
for one turn on copies of the battle in the Node worker with `samples` dice seeds, positions scored
by the result or the critic, and our best response to the opponent model played (`mode="prior"`).
`fair=True` samples the opponent's hidden sets from the set-library belief instead of reading
them. `depth=2` scores each first-turn position by a second turn of the same kind (the worker's
`search` op keeps leaf positions with `"save"`); a 3x3 second turn plays as well as 4x4.

**Tools.**
- `eval_search.py CKPT --fair --k-ours 4 --k-theirs 4 --samples 4 [--depth 2 --k2-ours 3 --k2-theirs 3]`
  plays against a baseline; `--against-depth D [--against CKPT2]` plays head-to-head against a
  searcher instead; `--shard START:END` plays part of the suite with the full run's battle ids
  (search is serial per process, so shard across cores and join with `merge_evals.py`);
  `--replays N --replay-names A,B` writes Showdown replay pages; `--critic CKPT` scores leaves
  with another net's value head.
- `gen_search_data.py CKPT --explore 1 --play-temp 0.05 --explore-turns 2 [--depth 2 ...]` records
  self-play with search. Shards from different k (candidate widths) can be mixed in training.
- `distill.py BASE --data DIRS --target search --temp 0.005 --anchor 0` trains the student;
  `--value-only` trains only the critic (the policy stays bit-identical).

**Results** (n1000 sheet suite vs the heuristic, both seats; ±~1.8; paired differences count when
more than 2x their interval). Each round fine-tunes the previous net on ~520k decisions of search
data generated with it.

| net | data from | plain | one-turn search |
|---|---|---|---|
| PPO cpu6 | - | 51% (n200) | 62.9% |
| round 1, 64x2 | search on cpu6 | 53.8% | 68.5% |
| round 2 | search on round 1 | 60.0% | 71.2% |
| round 3 | k6x6 search on round 2 | 63.9% | 71.8% |
| round 4 (d4+d5) | two-turn search on round 3 | 66.1% | 73.2% |

- Two-turn search: 74.7% vs the heuristic and **54.3% ± 1.7 head-to-head against one-turn search**
  (same net), the clearest gain found. Round 4 vs round 3 head-to-head: 52.6% ± 1.7 (one-turn),
  53.1% ± 1.7 (two-turn).
- No gain from: bigger nets (128x4, 256x4) under search, a wider search (k6x6), or retraining the
  critic on more data or deeper-search targets (≤ +1.6 head-to-head).
- In head-to-heads 69-88% of matchups split one game each way: with uniformly random team-preview
  picks (used everywhere so far), the teams decide most games. Next: the selection model.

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
