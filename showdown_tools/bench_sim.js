'use strict';
// Raw simulator throughput: random-vs-random battles run in-process, with no
// websockets and no Python. This is the ceiling per CPU core, and the number that
// sizes the training machine.
//
// Usage: node showdown_tools/bench_sim.js --battles 200 [--teams data/teams/random_regmc.jsonl]

const fs = require('fs');
const path = require('path');
const { loadSim, parseArgs, showdownDir } = require('./lib');

const args = parseArgs(process.argv.slice(2), {
	format: 'gen9championsvgc2026regmc',
	battles: '200',
	teams: path.join(__dirname, '..', 'data', 'teams', 'random_regmc.jsonl'),
});

async function runBattle(sim, RandomPlayerAI, formatid, p1team, p2team, seed) {
	const { BattleStream, getPlayerStreams } = sim;
	const streams = getPlayerStreams(new BattleStream());
	const p1 = new RandomPlayerAI(streams.p1, { seed: [seed, 1, 2, 3] });
	const p2 = new RandomPlayerAI(streams.p2, { seed: [seed, 4, 5, 6] });
	void p1.start();
	void p2.start();

	let turns = 0;
	let winner = null;
	const done = (async () => {
		for await (const chunk of streams.omniscient) {
			for (const line of chunk.split('\n')) {
				if (line.startsWith('|turn|')) turns = Number(line.slice(6));
				else if (line.startsWith('|win|')) winner = line.slice(5);
				else if (line === '|tie') winner = 'tie';
			}
		}
	})();

	void streams.omniscient.write(
		`>start ${JSON.stringify({ formatid, seed: [seed, seed + 1, seed + 2, seed + 3] })}\n` +
		`>player p1 ${JSON.stringify({ name: 'Bot 1', team: p1team })}\n` +
		`>player p2 ${JSON.stringify({ name: 'Bot 2', team: p2team })}`
	);
	await done;
	return { turns, winner };
}

async function main() {
	const sim = loadSim();
	const { RandomPlayerAI } = require(path.join(showdownDir(), 'dist', 'sim', 'tools', 'random-player-ai'));
	const format = sim.Dex.formats.get(args.format, true);
	const teams = fs.readFileSync(args.teams, 'utf8').trim().split('\n').map(l => JSON.parse(l).packed);
	const n = Number(args.battles);

	// Warm-up (dex loading, JIT) so it doesn't count against throughput.
	await runBattle(sim, RandomPlayerAI, format.id, teams[0], teams[1], 1);

	const start = process.hrtime.bigint();
	let totalTurns = 0;
	let unfinished = 0;
	for (let i = 0; i < n; i++) {
		const t1 = teams[(2 * i) % teams.length];
		const t2 = teams[(2 * i + 1) % teams.length];
		const { turns, winner } = await runBattle(sim, RandomPlayerAI, format.id, t1, t2, 100 + i);
		totalTurns += turns;
		if (!winner) unfinished++;
	}
	const secs = Number(process.hrtime.bigint() - start) / 1e9;
	console.log(`${n} battles in ${secs.toFixed(1)}s on one core: ` +
		`${(n / secs).toFixed(1)} battles/s, ${(totalTurns / secs).toFixed(0)} turns/s ` +
		`(mean ${(totalTurns / n).toFixed(1)} turns, ${unfinished} unfinished)`);
}

main().catch(err => { console.error(err); process.exit(1); });
