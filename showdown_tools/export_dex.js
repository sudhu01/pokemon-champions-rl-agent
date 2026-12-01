'use strict';
// Export Showdown's game data for a Champions format to JSON so the Python side
// (feature encoders, poke-env) uses exactly the numbers the simulator uses.
//
// Usage: node showdown_tools/export_dex.js --format gen9championsvgc2026regmc --out data/dex

const fs = require('fs');
const path = require('path');
const { execFileSync } = require('child_process');
const { loadSim, parseArgs, showdownDir } = require('./lib');
const { computeLegality } = require('./legality');

const args = parseArgs(process.argv.slice(2), {
	format: 'gen9championsvgc2026regmc',
	out: path.join(__dirname, '..', 'data', 'dex'),
});

function plain(table) {
	// JSON round-trip drops the battle-callback functions, which Python can't use anyway.
	return JSON.parse(JSON.stringify(table));
}

function main() {
	const { Dex } = loadSim();
	const format = Dex.formats.get(args.format, true);
	if (!format.exists) throw new Error(`Unknown format: ${args.format}`);
	const dex = Dex.forFormat(format);
	dex.loadData();

	const outDir = path.join(args.out, format.id);
	fs.mkdirSync(outDir, { recursive: true });

	// Pokedex entries with the mod's tier/legality info merged in.
	const pokedex = {};
	for (const [id, entry] of Object.entries(dex.data.Pokedex)) {
		pokedex[id] = { ...plain(entry), ...plain(dex.data.FormatsData[id] || {}) };
	}

	const tables = {
		pokedex,
		moves: plain(dex.data.Moves),
		items: plain(dex.data.Items),
		abilities: plain(dex.data.Abilities),
		learnsets: plain(dex.data.Learnsets),
		typechart: plain(dex.data.TypeChart),
		natures: plain(dex.data.Natures),
	};

	const start = Date.now();
	tables.legal = computeLegality(format.id);
	const legalCount = Object.keys(tables.legal.species).length;

	for (const [name, table] of Object.entries(tables)) {
		fs.writeFileSync(path.join(outDir, `${name}.json`), JSON.stringify(table));
	}
	let showdownCommit = 'unknown';
	try {
		showdownCommit = execFileSync('git', ['-C', showdownDir(), 'log', '-1', '--format=%H %cs'], { encoding: 'utf8' }).trim();
	} catch {}

	const meta = {
		format: format.name,
		formatId: format.id,
		mod: format.mod,
		gameType: format.gameType,
		showdownCommit,
		exportedAt: new Date().toISOString(),
		legalSpecies: legalCount,
		legalItems: tables.legal.items.length,
	};
	fs.writeFileSync(path.join(outDir, 'meta.json'), JSON.stringify(meta, null, 2));
	console.log(`Exported ${format.name} (mod ${format.mod}) to ${outDir}`);
	console.log(`  ${legalCount} legal species, ${tables.legal.items.length} legal items ` +
		`(legality probe took ${((Date.now() - start) / 1000).toFixed(1)}s)`);
}

main();
