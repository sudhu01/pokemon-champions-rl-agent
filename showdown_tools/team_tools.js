'use strict';
// Validate and normalise teams that come from outside random_team.js: sets sampled from
// usage stats or mutated in Python, and pasted teams (Showdown export / pokepaste text).
//
// Usage:
//   node showdown_tools/team_tools.js validate --format <id> < sets.jsonl
//       input lines:  {"id": any, "sets": [{species, item, ability, moves, nature, evs}, ...]}
//                     names or ids both work; battle-only formes (Metagross-Mega) are turned
//                     back into the base species holding its stone.
//   node showdown_tools/team_tools.js import --format <id> file.txt [more.txt ...]
//       each file holds one team, or several separated by "=== [format] name ===" headers.
// Output: one JSON line per input team:
//   {"id", "ok", "problems": [...], "packed", "export", "sets": [normalised sets]}

const fs = require('fs');
const { loadSim, parseArgs } = require('./lib');
const { STATS } = require('./legality');

const args = parseArgs(process.argv.slice(2), { format: 'gen9championsvgc2026regmd' });
const mode = process.argv[2];
const files = [];
for (let i = 3; i < process.argv.length; i++) {
	if (process.argv[i].startsWith('--')) i++; // skip the option's value
	else files.push(process.argv[i]);
}

const { Dex, Teams, TeamValidator } = loadSim();
const format = Dex.formats.get(args.format, true);
if (!format.exists) throw new Error(`Unknown format: ${args.format}`);
const dex = Dex.forFormat(format);
const validator = TeamValidator.get(format.id);

function nameOf(table, value) {
	if (!value) return '';
	const entry = dex[table].get(value);
	return entry.exists ? entry.name : value;
}

function normaliseSet(raw) {
	let species = dex.species.get(raw.species);
	let item = nameOf('items', raw.item);
	if (species.exists && species.battleOnly && species.requiredItem) {
		// Usage stats list Megas under the battle forme; teams must hold the base + stone.
		item = species.requiredItem;
		species = dex.species.get(species.changesFrom || species.baseSpecies);
	}
	const evs = Object.fromEntries(STATS.map(s => [s, (raw.evs && raw.evs[s]) || 0]));
	const ivs = Object.fromEntries(STATS.map(s => [s, (raw.ivs && raw.ivs[s] !== undefined) ? raw.ivs[s] : 31]));
	return {
		name: '',
		species: species.exists ? species.name : raw.species,
		item,
		ability: nameOf('abilities', raw.ability),
		moves: (raw.moves || []).map(m => nameOf('moves', m)),
		nature: nameOf('natures', raw.nature) || 'Serious',
		gender: raw.gender || '',
		level: 50,
		evs,
		ivs,
	};
}

function check(id, sets) {
	const team = sets.map(normaliseSet);
	const problems = validator.validateTeam(team);
	if (problems) return { id, ok: false, problems, sets: team };
	return { id, ok: true, problems: [], packed: Teams.pack(team), export: Teams.export(team), sets: team };
}

function splitPaste(text) {
	const chunks = text.split(/^===.*===\s*$/m).map(s => s.trim()).filter(Boolean);
	return chunks.length ? chunks : [text];
}

const out = [];
if (mode === 'validate') {
	const input = fs.readFileSync(0, 'utf8');
	for (const line of input.split('\n')) {
		if (!line.trim()) continue;
		const { id, sets } = JSON.parse(line);
		out.push(check(id, sets));
	}
} else if (mode === 'import') {
	for (const file of files) {
		const chunks = splitPaste(fs.readFileSync(file, 'utf8'));
		chunks.forEach((chunk, i) => {
			const team = Teams.import(chunk);
			const id = chunks.length > 1 ? `${file}#${i}` : file;
			if (!team || !team.length) {
				out.push({ id, ok: false, problems: ['could not parse paste'], sets: [] });
			} else {
				out.push(check(id, team));
			}
		});
	}
} else {
	console.error('usage: team_tools.js validate|import [--format id] [files...]');
	process.exit(2);
}
process.stdout.write(out.map(o => JSON.stringify(o)).join('\n') + (out.length ? '\n' : ''));
