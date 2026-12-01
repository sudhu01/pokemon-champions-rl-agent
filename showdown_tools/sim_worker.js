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
