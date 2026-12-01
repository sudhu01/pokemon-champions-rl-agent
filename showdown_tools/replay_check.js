'use strict';
// Equivalence check for the simulator bridge.
//
// Replays each battle's input log (seed, teams, every choice) through Showdown's stock
// async BattleStream, the same engine a Showdown server runs in its simulator process,
// and checks that the omniscient log and winner match what the bridge's worker
// produced. Timestamps (|t:|) are ignored.
//
// Input: JSONL, one {"id", "inputlog": [...], "log": [...]} per line.
// Usage: node showdown_tools/replay_check.js battles.jsonl
// Prints one JSON summary line; exits 1 on any mismatch.

const fs = require('fs');
const { loadSim } = require('./lib');

const { BattleStream } = loadSim();

const normalize = lines => lines.filter(l => !l.startsWith('|t:|'));

async function replay(inputlog) {
	const stream = new BattleStream({ replay: true });
	const chunks = [];
	const done = (async () => {
		for await (const chunk of stream) chunks.push(chunk);
	})();
	void stream.write(inputlog.join('\n'));
	await new Promise(resolve => setImmediate(resolve));
	// A choice the stock engine rejects leaves the battle waiting forever; end the
	// stream so the mismatch is reported instead of Node exiting silently.
	const finished = !!(stream.battle && stream.battle.ended);
	if (!finished) stream.pushEnd();
	await done;
	const lines = chunks.join('\n').split('\n');
	if (!finished) lines.push('<replay stalled: the stock engine rejected a choice>');
	return lines;
}

async function main() {
	const file = process.argv[2];
	if (!file) throw new Error('usage: replay_check.js battles.jsonl');
	const records = fs.readFileSync(file, 'utf8').split('\n').filter(Boolean).map(l => JSON.parse(l));
	const mismatches = [];
	for (const rec of records) {
		const expected = normalize(rec.log);
		const actual = normalize(await replay(rec.inputlog));
		const n = Math.max(expected.length, actual.length);
		for (let i = 0; i < n; i++) {
			if (expected[i] !== actual[i]) {
				mismatches.push({ id: rec.id, line: i, bridge: expected[i], stock: actual[i] });
				break;
			}
		}
	}
	console.log(JSON.stringify({ battles: records.length, mismatches }));
	process.exitCode = mismatches.length ? 1 : 0;
}

main().catch(err => { console.error(err); process.exitCode = 2; });
