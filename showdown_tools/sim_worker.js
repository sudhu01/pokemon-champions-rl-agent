'use strict';
// Simulator worker for the Python bridge (src/champions_rl/sim/).
//
// Runs many battles in one Node process by calling Showdown's `Battle` class directly
// (no websockets, no server, no async streams). Speaks line-delimited JSON on
// stdin/stdout. Each input line is either one command object or a JSON array of
// commands; the reply is one line with the matching response object or array.
//
// Commands:
//   {"op":"start","id":"b1","format":"gen9...","seed":[1,2,3,4],
//    "p1":{"name":"A","team":"<packed>"},"p2":{"name":"B","team":"<packed>"}}
//   {"op":"choose","id":"b1","side":"p1","choice":"move 1 1, move 2 -1"}
//   {"op":"inputlog","id":"b1"}     -> {"id","inputlog":[...]} (seed, teams, every accepted choice)
//   {"op":"export","id":"b1"}       -> {"id","inputlog":[...],"log":[...]} and frees the battle;
//                                      log is the omniscient protocol log
//   {"op":"close","id":"b1"}        -> frees the battle
//   {"op":"search","id":"b1","leaves":[...]} -> one-turn lookahead on copies (see search() below)
//   {"op":"prepare","id":"b1","key":"s0",...} -> a copy with one side's hidden sets resampled (see prepare())
//   {"op":"ping"}
//
// Response to start/choose:
//   {"id":"b1","p1":"<protocol lines p1 sees>","p2":"<lines p2 sees>","ended":bool,"winner":"A"|""}
// Each side's text is exactly what that player would receive in its battle room:
// the public log with `|split|` sections resolved to that side's view, followed by
// any `|request|` / `|error|` lines for that side.
//
// The input log we return is Showdown's header (>start, >player) followed by the choice
// strings exactly as the simulator accepted them. Showdown's own battle.inputLog can't
// be used: it rewrites each choice, naming locked moves (recharge, Dive, Uproar...)
// without a target, which a doubles battle then rejects when the log is replayed.

const path = require('path');
const readline = require('readline');
const { showdownDir } = require('./lib');

const simDir = path.join(showdownDir(), 'dist', 'sim');
const { Battle, extractChannelMessages } = require(path.join(simDir, 'battle'));
const { PRNG } = require(path.join(simDir, 'prng'));

const SIDE_CHANNEL = { p1: 1, p2: 2 };
const battles = new Map();

function newEntry() {
	return { battle: null, p1: [], p2: [], ended: false, inputs: [] };
}

function startBattle(cmd) {
	if (battles.has(cmd.id)) throw new Error(`battle ${cmd.id} already exists`);
	const entry = newEntry();
	battles.set(cmd.id, entry);
	const options = { formatid: cmd.format };
	if (cmd.seed) options.seed = cmd.seed;
	options.send = (type, data) => {
		if (type === 'update') {
			const text = Array.isArray(data) ? data.join('\n') : data;
			const channels = extractChannelMessages(text, [1, 2]);
			entry.p1.push(...channels[1]);
			entry.p2.push(...channels[2]);
		} else if (type === 'sideupdate') {
			const nl = data.indexOf('\n');
			const side = data.slice(0, nl);
			if (side === 'p1' || side === 'p2') entry[side].push(data.slice(nl + 1));
		} else if (type === 'end') {
			entry.ended = true;
		}
	};
	entry.battle = new Battle(options);
	entry.battle.setPlayer('p1', cmd.p1);
	entry.battle.setPlayer('p2', cmd.p2);
	entry.inputs.push(...entry.battle.inputLog);
	return entry;
}

// One-turn lookahead on copies of a live battle (src/champions_rl/search.py). The live
// battle is serialized once and every leaf restores its own copy, so nothing a leaf does
// reaches the real battle. Each leaf reseeds the copy's PRNG with its own seed: the real
// battle's next rolls stay unknown, and leaves with different seeds sample the dice.
//   {"op":"search","id":"b1","leaves":[{"p1":"move 1 1, move 2 2","p2":"...","seed":"sodium,..."}, ...]}
// A side without a choice ("p2" missing or null) is not asked (it is waiting).
// -> {"id","leaves":[{"p1":"<lines p1 sees>","p2":"...","ended","winner","ok"}, ...]}
// `ok` is false when the copy rejected a choice.
// A leaf with "snapshot":"<key>" starts from a copy stored by `prepare` (or by an earlier
// leaf's "save") instead of the live battle.
function search(cmd) {
	const entry = battles.get(cmd.id);
	if (!entry) throw new Error(`unknown battle ${cmd.id}`);
	let live = null;
	const leaves = [];
	for (const leaf of cmd.leaves) {
		let snapshot;
		if (leaf.snapshot) {
			snapshot = entry.snapshots && entry.snapshots.get(leaf.snapshot);
			if (!snapshot) throw new Error(`unknown snapshot ${leaf.snapshot} of ${cmd.id}`);
		} else {
			snapshot = live || (live = JSON.stringify(entry.battle.toJSON()));
		}
		const copy = Battle.fromJSON(snapshot);
		const out = { p1: [], p2: [] };
		copy.send = (type, data) => {
			if (type === 'update') {
				const text = Array.isArray(data) ? data.join('\n') : data;
				const channels = extractChannelMessages(text, [1, 2]);
				out.p1.push(...channels[1]);
				out.p2.push(...channels[2]);
			} else if (type === 'sideupdate') {
				const nl = data.indexOf('\n');
				const side = data.slice(0, nl);
				if (side === 'p1' || side === 'p2') out[side].push(data.slice(nl + 1));
			}
		};
		copy.prng = new PRNG(leaf.seed); // not resetRNG(), which logs a message
		let ok = true;
		try {
			for (const side of ['p1', 'p2']) {
				if (leaf[side] && !copy.choose(side, leaf[side])) ok = false;
			}
			copy.sendUpdates();
		} catch (err) {
			// The engine threw on this copy (seen once with a sampled opponent team: a
			// random-target lookup with no target). Report the leaf as rejected.
			leaves.push({ p1: '', p2: '', ended: false, winner: '', ok: false, error: String(err) });
			copy.destroy();
			continue;
		}
		// "save":"<key>": keep the position after this turn for later leaves ("snapshot":"<key>"),
		// e.g. a second turn of lookahead. Cleared with the other snapshots on the next real choice.
		if (leaf.save && ok && !copy.ended) {
			if (!entry.snapshots) entry.snapshots = new Map();
			entry.snapshots.set(leaf.save, JSON.stringify(copy.toJSON()));
		}
		leaves.push({ p1: out.p1.join('\n'), p2: out.p2.join('\n'), ended: copy.ended,
			winner: copy.winner || '', ok });
		copy.destroy();
	}
	return { id: cmd.id, leaves };
}

// Determinization for fair search: a copy of the live battle in which one side's hidden
// information is replaced by sampled sets, stored under `key` for `search` leaves (cleared
// on the battle's next real choice).
//   {"op":"prepare","id":"b1","key":"s0","side":"p2",
//    "seen":{"p2: Garchomp":{"moves":[...],"item":"choicescarf"|null,"ability":"roughskin"|null,
//                            "nature":"Jolly","evs":{...},"hp":0.62}, ...},
//    "hidden":[{"species":"amoonguss","moves":[...],"item":...,"ability":...,"nature":...,"evs":{...}}, ...]}
// Seen Pokémon (matched by "p2: Name") get the sampled moves (slots of moves they already
// have keep their PP), item and ability where given (null keeps the real one), nature and
// spread (stats recomputed, HP set to the given fraction of the new maximum). Mega formes
// and transformed Pokémon keep their ability and item. Pokémon the other player hasn't seen
// are replaced, in order, by new Pokémon built from `hidden`.
// -> {"id","key","request": that side's current request, or null if it has none}
//    (+ "failed": message, and nothing stored, if the engine rejected the sampled sets)
function prepare(cmd) {
	const entry = battles.get(cmd.id);
	if (!entry) throw new Error(`unknown battle ${cmd.id}`);
	const copy = Battle.fromJSON(JSON.stringify(entry.battle.toJSON()));
	try {
		return prepareCopy(cmd, entry, copy);
	} catch (err) {
		// A sampled set the engine can't take: the caller drops this sample. (Not "error",
		// which would fail the whole batch.)
		return { id: cmd.id, key: cmd.key, request: null, failed: String(err) };
	} finally {
		copy.destroy();
	}
}

function prepareCopy(cmd, entry, copy) {
	const side = copy.getSide(cmd.side);
	const megaDone = side.pokemon.some(p => p.species.isMega);
	const dex = copy.dex;
	const hidden = (cmd.hidden || []).slice();
	for (const [k, mon] of side.pokemon.entries()) {
		const seen = cmd.seen && cmd.seen[mon.fullname];
		if (seen) {
			rewriteSet(copy, mon, seen, megaDone);
		} else if (hidden.length && !mon.fainted && !mon.isActive) {
			const h = hidden.shift();
			const species = dex.species.get(h.species);
			if (!species.exists) continue;
			const set = {
				name: species.name, species: species.name, item: h.item || '', ability: h.ability || '',
				moves: h.moves, nature: h.nature, evs: h.evs, ivs: mon.set.ivs, level: mon.set.level,
				gender: '',
			};
			const fresh = new mon.constructor(set, side);
			fresh.position = k;
			fresh.level = mon.level;
			fresh.canMegaEvo = megaDone ? null : copy.actions.canMegaEvo(fresh);
			side.team[side.team.indexOf(mon.set)] = fresh.set; // serialization orders Pokémon by it
			side.pokemon[k] = fresh;
		}
	}
	const requests = copy.getRequests(copy.requestState);
	for (const [i, s] of copy.sides.entries()) {
		if (s.activeRequest) s.activeRequest = requests[i];
	}
	if (!entry.snapshots) entry.snapshots = new Map();
	entry.snapshots.set(cmd.key, JSON.stringify(copy.toJSON()));
	return { id: cmd.id, key: cmd.key, request: side.activeRequest || null };
}

function rewriteSet(battle, mon, s, megaDone) {
	if (mon.transformed) return;
	const isMega = mon.species.isMega;
	if (s.moves && s.moves.length) {
		const slots = [];
		for (const id of s.moves) {
			const move = battle.dex.moves.get(id);
			if (!move.exists) continue;
			const have = mon.baseMoveSlots.find(m => m.id === move.id);
			if (have) {
				slots.push(have);
				continue;
			}
			const pp = battle.calculatePP(move, move.noPPBoosts || move.id === 'trumpcard' ? 0 : 3);
			slots.push({ move: move.name, id: move.id, pp, maxpp: pp, target: move.target, disabled: false,
				disabledSource: '', used: false });
		}
		if (slots.length) {
			mon.baseMoveSlots = slots;
			mon.moveSlots = slots.slice();
			mon.set.moves = slots.map(m => m.move);
		}
	}
	if (!isMega && s.item != null) {
		const item = battle.dex.items.get(s.item);
		mon.item = item.exists ? item.id : '';
		mon.itemState = battle.initEffectState({ id: mon.item, target: mon });
		mon.set.item = item.exists ? item.name : '';
		if (!item.isChoice && mon.volatiles['choicelock']) delete mon.volatiles['choicelock'];
		mon.canMegaEvo = megaDone ? null : battle.actions.canMegaEvo(mon);
	}
	if (!isMega && s.ability) {
		const ability = battle.dex.abilities.get(s.ability);
		if (ability.exists) {
			mon.baseAbility = ability.id;
			mon.ability = ability.id;
			mon.abilityState = battle.initEffectState({ id: ability.id, target: mon });
			mon.set.ability = ability.name;
		}
	}
	if (s.nature) mon.set.nature = s.nature;
	if (s.evs) mon.set.evs = { ...mon.set.evs, ...s.evs };
	const stats = battle.spreadModify(mon.species.baseStats, mon.set);
	mon.baseStoredStats = stats;
	for (const stat in mon.storedStats) mon.storedStats[stat] = stats[stat];
	mon.speed = mon.storedStats.spe;
	if (!mon.species.maxHP) {
		const frac = typeof s.hp === 'number' ? s.hp : mon.hp / mon.maxhp;
		mon.baseMaxhp = stats.hp;
		mon.maxhp = stats.hp;
		mon.hp = mon.hp <= 0 ? 0 : Math.max(1, Math.min(stats.hp, Math.round(frac * stats.hp)));
	}
}

function flush(id, entry) {
	entry.battle.sendUpdates();
	const out = {
		id,
		p1: entry.p1.join('\n'),
		p2: entry.p2.join('\n'),
		ended: entry.ended || entry.battle.ended,
		winner: entry.battle.winner || '',
	};
	entry.p1.length = 0;
	entry.p2.length = 0;
	return out;
}

function handle(cmd) {
	try {
		switch (cmd.op) {
		case 'start':
			return flush(cmd.id, startBattle(cmd));
		case 'choose': {
			const entry = battles.get(cmd.id);
			if (!entry) throw new Error(`unknown battle ${cmd.id}`);
			if (!SIDE_CHANNEL[cmd.side]) throw new Error(`bad side ${cmd.side}`);
			if (entry.snapshots) entry.snapshots.clear();
			if (cmd.choice === 'undo') {
				entry.battle.undoChoice(cmd.side);
				entry.inputs.push(`>${cmd.side} undo`);
			} else if (entry.battle.choose(cmd.side, cmd.choice)) {
				entry.inputs.push(`>${cmd.side} ${cmd.choice}`);
			}
			return flush(cmd.id, entry);
		}
		case 'inputlog': {
			const entry = battles.get(cmd.id);
			if (!entry) throw new Error(`unknown battle ${cmd.id}`);
			return { id: cmd.id, inputlog: entry.inputs };
		}
		case 'export': {
			const entry = battles.get(cmd.id);
			if (!entry) throw new Error(`unknown battle ${cmd.id}`);
			const log = extractChannelMessages(entry.battle.log.join('\n'), [-1])[-1];
			const out = { id: cmd.id, inputlog: entry.inputs, log };
			entry.battle.destroy();
			battles.delete(cmd.id);
			return out;
		}
		case 'search':
			return search(cmd);
		case 'prepare':
			return prepare(cmd);
		case 'close': {
			const entry = battles.get(cmd.id);
			if (entry) entry.battle.destroy();
			battles.delete(cmd.id);
			return { id: cmd.id, closed: true };
		}
		case 'ping':
			return { pong: true, battles: battles.size };
		default:
			throw new Error(`unknown op ${cmd.op}`);
		}
	} catch (err) {
		return { id: cmd.id, error: String(err && err.stack || err) };
	}
}

const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
rl.on('line', line => {
	if (!line) return;
	let reply;
	try {
		const msg = JSON.parse(line);
		reply = Array.isArray(msg) ? msg.map(handle) : handle(msg);
	} catch (err) {
		reply = { error: `bad input: ${err}` };
	}
	process.stdout.write(JSON.stringify(reply) + '\n');
});
rl.on('close', () => process.exit(0));
