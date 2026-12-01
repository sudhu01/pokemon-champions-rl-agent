'use strict';
// Shared helpers for the Node-side tools. These load Pokémon Showdown's compiled
// simulator directly, so game data and legality always match the battle engine.

const path = require('path');
const fs = require('fs');
const os = require('os');

function showdownDir() {
	const dir = process.env.SHOWDOWN_DIR || path.join(os.homedir(), 'dev', 'pokemon-showdown');
	if (!fs.existsSync(path.join(dir, 'dist', 'sim'))) {
		throw new Error(
			`Pokémon Showdown build not found at ${dir}. ` +
			'Run scripts/setup_showdown.ps1 or set SHOWDOWN_DIR.'
		);
	}
	return dir;
}

function loadSim() {
	return require(path.join(showdownDir(), 'dist', 'sim'));
}

function parseArgs(argv, defaults) {
	const args = { ...defaults };
	for (let i = 0; i < argv.length; i++) {
		const arg = argv[i];
		if (!arg.startsWith('--')) continue;
		const key = arg.slice(2);
		const next = argv[i + 1];
		if (next === undefined || next.startsWith('--')) {
			args[key] = true;
		} else {
			args[key] = next;
			i++;
		}
	}
	return args;
}

/** Deterministic PRNG (mulberry32) so team generation is reproducible from a seed. */
function makeRng(seed) {
	let a = seed >>> 0;
	const next = () => {
		a = (a + 0x6D2B79F5) >>> 0;
		let t = a;
		t = Math.imul(t ^ (t >>> 15), t | 1);
		t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
		return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
	};
	return {
		next,
		int: n => Math.floor(next() * n),
		pick: arr => arr[Math.floor(next() * arr.length)],
		shuffle(arr) {
			const out = arr.slice();
			for (let i = out.length - 1; i > 0; i--) {
				const j = Math.floor(next() * (i + 1));
				[out[i], out[j]] = [out[j], out[i]];
			}
			return out;
		},
	};
}

module.exports = { showdownDir, loadSim, parseArgs, makeRng };
