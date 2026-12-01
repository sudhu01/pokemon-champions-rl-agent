'use strict';
// Reference damage numbers from Showdown's own engine, to check the Python baselines'
// damage estimate (src/champions_rl/baselines/damage.py).
//
// For each sampled team pair it starts a battle, leads with team members 1-4, and asks
// the engine `getDamage(attacker, defender, move)` for every move of every active
// Pokémon against each foe on the field. Damage rolls are fixed at their mean (0.925)
// and crits are off unless the move always crits, so the numbers are expected damage
// for one hit, before accuracy and the spread reduction. Each line also carries both
// Pokémon's stat stages (Intimidate) and the field's weather and terrain.
//
// getDamage skips the ModifyType/ModifyMove events, so effects that live there (the
// -ate abilities, Sheer Force, Weather Ball's type) are not in these numbers.
//
// Usage: node showdown_tools/damage_oracle.js --pairs 100 --seed 1 [--teams data/teams/random_regmc.jsonl]

const fs = require('fs');
const path = require('path');
const { showdownDir, parseArgs, makeRng } = require('./lib');

const { Battle } = require(path.join(showdownDir(), 'dist', 'sim', 'battle'));

const args = parseArgs(process.argv.slice(2), {
	format: 'gen9championsvgc2026regmc',
	pairs: '100',
	seed: '1',
	teams: path.join(__dirname, '..', 'data', 'teams', 'random_regmc.jsonl'),
});

const teams = fs.readFileSync(args.teams, 'utf8').split('\n').filter(Boolean).map(l => JSON.parse(l).packed);
const rng = makeRng(Number(args.seed));

function describe(mon) {
	return {
		species: mon.species.id,
		types: mon.getTypes(),
		stats: { hp: mon.maxhp, ...mon.storedStats },
		ability: mon.ability,
		item: mon.item,
		weight: mon.getWeight() / 10,
		boosts: mon.boosts,
	};
}

for (let n = 0; n < Number(args.pairs); n++) {
	const a = rng.int(teams.length);
	let b = rng.int(teams.length - 1);
	if (b >= a) b++;
	const battle = new Battle({ formatid: args.format, seed: [n + 1, 2, 3, 4] });
	battle.setPlayer('p1', { name: 'A', team: teams[a] });
	battle.setPlayer('p2', { name: 'B', team: teams[b] });
	battle.choose('p1', 'team 1234');
	battle.choose('p2', 'team 1234');
	battle.randomizer = baseDamage => baseDamage * 0.925;
	battle.randomChance = () => false;
	for (const side of battle.sides) {
		for (const attacker of side.active) {
			if (!attacker || attacker.fainted) continue;
			for (const slot of attacker.moveSlots) {
				const data = battle.dex.moves.get(slot.id);
				if (data.category === 'Status') continue;
				for (const defender of side.foe.active) {
					if (!defender || defender.fainted) continue;
					let damage;
					try {
						damage = battle.actions.getDamage(attacker, defender, battle.dex.getActiveMove(slot.id), true);
					} catch (e) {
						continue;
					}
					process.stdout.write(JSON.stringify({
						attacker: describe(attacker), defender: describe(defender), move: slot.id,
						damage: typeof damage === 'number' ? damage : 0,
						weather: battle.field.weather, terrain: battle.field.terrain,
					}) + '\n');
				}
			}
		}
	}
}
