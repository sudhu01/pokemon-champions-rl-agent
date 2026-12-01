'use strict';
// Work out what is legal in a format by asking Showdown's own TeamValidator,
// instead of re-implementing the rules ourselves.

const { loadSim } = require('./lib');

const STATS = ['hp', 'atk', 'def', 'spa', 'spd', 'spe'];

function blankSet(speciesName, ability, moves, item = '') {
	return {
		name: '', species: speciesName, item, ability, moves,
		nature: 'Serious', gender: '', level: 50,
		// A full, legal 66-point spread: the validator rejects 0 Stat Points as a likely mistake.
		evs: { hp: 32, atk: 0, def: 2, spa: 0, spd: 32, spe: 0 },
		ivs: Object.fromEntries(STATS.map(s => [s, 31])),
	};
}

/**
 * Returns {format, mod, species: {name: {abilities, moves, megaStones}}, items}
 * covering every species/ability/move/item that passes validation on its own.
 */
function computeLegality(formatId) {
	const { Dex, TeamValidator } = loadSim();
	const format = Dex.formats.get(formatId, true);
	if (!format.exists) throw new Error(`Unknown format: ${formatId}`);
	const dex = Dex.forFormat(format);
	const validator = TeamValidator.get(format.id);
	const ruleTable = Dex.formats.getRuleTable(format);

	const items = dex.items.all()
		.filter(item => !item.isNonstandard && !item.megaStone && !ruleTable.isBanned(`item:${item.id}`))
		.map(item => item.name)
		.sort();

	const megaStoneFor = {};
	for (const item of dex.items.all()) {
		if (!item.megaStone || item.isNonstandard || ruleTable.isBanned(`item:${item.id}`)) continue;
		for (const base of Object.keys(item.megaStone)) {
			(megaStoneFor[base] ||= []).push(item.name);
		}
	}

	const species = {};
	for (const sp of dex.species.all()) {
		if (sp.isNonstandard || sp.battleOnly || sp.tier === 'Illegal') continue;
		if (sp.isCosmeticForme) continue;

		const abilities = [...new Set(Object.values(sp.abilities))].filter(Boolean);
		const pool = [...dex.species.getMovePool(sp.id)];

		// Find one legal move so we can probe abilities, then probe every move.
		const legalMoves = [];
		const probeAbility = abilities[0];
		for (const moveId of pool) {
			const move = dex.moves.get(moveId);
			if (!move.exists || move.isNonstandard) continue;
			const problems = validator.validateSet(blankSet(sp.name, probeAbility, [move.name]), {});
			if (!problems) legalMoves.push(move.name);
		}
		if (!legalMoves.length) continue;

		const legalAbilities = abilities.filter(ability =>
			!validator.validateSet(blankSet(sp.name, ability, [legalMoves[0]]), {}));
		if (!legalAbilities.length) continue;

		const stones = (megaStoneFor[sp.name] || []).filter(stone =>
			!validator.validateSet(blankSet(sp.name, legalAbilities[0], [legalMoves[0]], stone), {}));

		species[sp.name] = {
			baseSpecies: sp.baseSpecies,
			abilities: legalAbilities,
			moves: legalMoves.sort(),
			megaStones: stones,
		};
	}

	return { format: format.name, formatId: format.id, mod: format.mod, species, items };
}

module.exports = { computeLegality, blankSet, STATS };
