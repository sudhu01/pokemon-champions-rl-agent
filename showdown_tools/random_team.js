'use strict';
// Generate random teams that pass Showdown's validator for a format.
// These are the "random legal" slice of the self-play team pool (the rest will
// come from real tournament/ladder teams and mutations of them).
//
// Usage: node showdown_tools/random_team.js --format gen9championsvgc2026regmc --n 100 --seed 1 [--out teams.jsonl]
// Output: one JSON object per line: {"packed": "...", "export": "..."}

const fs = require('fs');
const path = require('path');
const { loadSim, parseArgs, makeRng } = require('./lib');
const { STATS } = require('./legality');

const args = parseArgs(process.argv.slice(2), {
	format: 'gen9championsvgc2026regmc',
	n: '10',
	seed: String(Date.now() % 2147483647),
	out: '',
	dex: path.join(__dirname, '..', 'data', 'dex'),
	'mega-rate': '0.5',
});

const MAX_SP_TOTAL = 66;
const MAX_SP_STAT = 32;

function loadLegality(formatId) {
	const file = path.join(args.dex, formatId, 'legal.json');
	if (!fs.existsSync(file)) {
		throw new Error(`${file} not found. Run: node showdown_tools/export_dex.js --format ${formatId}`);
	}
	return JSON.parse(fs.readFileSync(file, 'utf8'));
}

/** Spread 66 Stat Points over 2-3 stats (how real spreads look), capped at 32 each. */
function randomSpread(rng) {
	const evs = Object.fromEntries(STATS.map(s => [s, 0]));
	const focus = rng.shuffle(STATS).slice(0, 2 + rng.int(2));
	let left = MAX_SP_TOTAL;
	while (left > 0) {
		const open = focus.filter(s => evs[s] < MAX_SP_STAT);
		const stat = open.length ? rng.pick(open) : rng.pick(STATS.filter(s => evs[s] < MAX_SP_STAT));
		const room = MAX_SP_STAT - evs[stat];
		const add = Math.min(left, room, 1 + rng.int(16));
		evs[stat] += add;
		left -= add;
	}
	return evs;
}

function randomTeam(rng, legal, natures, megaRate) {
	// Species Clause works on base species (Rotom and Rotom-Wash can't share a team).
	const speciesNames = [];
	const usedBases = new Set();
	for (const name of rng.shuffle(Object.keys(legal.species))) {
		const base = legal.species[name].baseSpecies;
		if (usedBases.has(base)) continue;
		usedBases.add(base);
		speciesNames.push(name);
		if (speciesNames.length === 6) break;
	}
	const usedItems = new Set();
	let teamHasMega = false;

	return speciesNames.map(name => {
		const info = legal.species[name];
		let item;
		if (info.megaStones.length && !teamHasMega && rng.next() < megaRate) {
			item = rng.pick(info.megaStones);
			teamHasMega = true;
		} else {
			do { item = rng.pick(legal.items); } while (usedItems.has(item));
		}
		usedItems.add(item);
		return {
			name: '',
			species: name,
			item,
			ability: rng.pick(info.abilities),
			moves: rng.shuffle(info.moves).slice(0, 4),
			nature: rng.pick(natures),
			gender: '',
			level: 50,
			evs: randomSpread(rng),
			ivs: Object.fromEntries(STATS.map(s => [s, 31])),
		};
	});
}

function main() {
	const { Dex, Teams, TeamValidator } = loadSim();
	const format = Dex.formats.get(args.format, true);
	if (!format.exists) throw new Error(`Unknown format: ${args.format}`);
	const validator = TeamValidator.get(format.id);
	const legal = loadLegality(format.id);
	const natures = Dex.forFormat(format).natures.all().map(n => n.name);
	const rng = makeRng(Number(args.seed));
	const n = Number(args.n);
	const megaRate = Number(args['mega-rate']);

	const lines = [];
	let attempts = 0;
	while (lines.length < n) {
		attempts++;
		if (attempts > n * 20) throw new Error(`Too many invalid teams (${attempts} attempts for ${lines.length})`);
		const team = randomTeam(rng, legal, natures, megaRate);
		const problems = validator.validateTeam(team);
		if (problems) {
			if (process.env.DEBUG_TEAMS) console.error(problems.join('\n'));
			continue;
		}
		lines.push(JSON.stringify({ packed: Teams.pack(team), export: Teams.export(team) }));
	}

	const text = lines.join('\n') + '\n';
	if (args.out) {
		fs.mkdirSync(path.dirname(path.resolve(args.out)), { recursive: true });
		fs.writeFileSync(args.out, text);
		console.error(`Wrote ${n} valid teams to ${args.out} (${attempts} attempts)`);
	} else {
		process.stdout.write(text);
	}
}

main();
