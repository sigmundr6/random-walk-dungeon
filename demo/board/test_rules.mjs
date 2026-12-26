import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const rulesSrc = fs.readFileSync(path.join(here, "rules.js"), "utf8");
const context = vm.createContext({});
vm.runInContext(rulesSrc + "\nthis.DungeonRules = DungeonRules;", context, {
    filename: "rules.js",
});
const DungeonRules = context.DungeonRules;

const FIELDS = ["x", "y", "timeLeft", "health", "gold", "status"];

function compareTrace(label, level, actions, expectedTrace) {
    const actual = DungeonRules.trace(level, actions);
    const minLen = Math.min(actual.length, expectedTrace.length);
    for (let i = 0; i < minLen; i++) {
        const a = actual[i];
        const e = expectedTrace[i];
        for (let f = 0; f < 6; f++) {
            if (a[f] !== e[f]) {
                console.error(
                    `Mismatch in ${label} at row ${i} (${FIELDS[f]}): actual=${JSON.stringify(a)} expected=${JSON.stringify(e)}`
                );
                process.exit(1);
            }
        }
    }
    if (actual.length !== expectedTrace.length) {
        console.error(
            `Length mismatch in ${label}: actual=${actual.length} expected=${expectedTrace.length}`
        );
        process.exit(1);
    }
}

function makeFloorLevel(width, height, opts = {}) {
    const count = width * height;
    const tiles = new Array(count).fill(2);
    const env = new Array(count).fill(0);
    const enc = new Array(count).fill(0);
    const gold = new Array(count).fill(0);
    const cost = new Array(count * 4).fill(-1);
    const dx = [0, 0, -1, 1];
    const dy = [-1, 1, 0, 0];
    for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
            const idx = y * width + x;
            for (let d = 0; d < 4; d++) {
                const nx = x + dx[d];
                const ny = y + dy[d];
                if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                    cost[idx * 4 + d] = 1;
                }
            }
        }
    }
    const level = {
        width,
        height,
        start: opts.start || [0, 0],
        exit: opts.exit || [width - 1, height - 1],
        maxHealth: opts.maxHealth ?? 20,
        timeLimit: opts.timeLimit ?? 20,
        totalGold: opts.totalGold ?? 0,
        tiles,
        env,
        enc,
        gold,
        cost,
        shops: opts.shops || [],
    };
    return level;
}

function runBuiltInTests() {
    // 1. Encounter/gold once, environment every entry, healing cap, escape score.
    {
        const lvl = makeFloorLevel(3, 1, { start: [0, 0], exit: [2, 0], maxHealth: 10, timeLimit: 10 });
        // Tile (1,0): hazard -2 every entry, monster -3 once, gold 5 once
        lvl.env[1] = -2;
        lvl.enc[1] = -3;
        lvl.gold[1] = 5;
        // Move right -> (1,0): -2 env, -3 enc, +5 gold -> HP 5, gold 5
        // Move left -> (0,0): HP 5
        // Move right -> (1,0): -2 env only (visited) -> HP 3, gold 5
        // Move right -> (2,0): exit -> escaped, gold 5, score 6
        const expected = [
            [0, 0, 10, 10, 0, 0],
            [1, 0, 9, 5, 5, 0],
            [0, 0, 8, 5, 5, 0],
            [1, 0, 7, 3, 5, 0],
            [2, 0, 6, 3, 5, 1],
        ];
        compareTrace("env-enc-gold-escape", lvl, [3, 2, 3, 3, 2], expected);
        const s = DungeonRules.initialState(lvl);
        for (const a of [3, 2, 3, 3]) DungeonRules.act(lvl, s, a);
        assert.equal(DungeonRules.score(lvl, s), 6);
        assert.equal(DungeonRules.act(lvl, s, 2), false);
    }

    // 2. Hazard kills before encounter, gold, and visited are applied.
    {
        const lvl = makeFloorLevel(3, 1, { start: [0, 0], exit: [2, 0], maxHealth: 4, timeLimit: 10 });
        lvl.env[1] = -4;
        lvl.enc[1] = 10;
        lvl.gold[1] = 9;
        const s = DungeonRules.initialState(lvl);
        assert.equal(DungeonRules.step(lvl, s, 3), true);
        assert.equal(s.status, 2);
        assert.equal(s.health, 0);
        assert.equal(s.gold, 0);
        assert.equal(s.visited[1], 0);
        assert.equal(DungeonRules.score(lvl, s), 0);
    }

    // 3. Escape on exact timeLeft === 0 beats collapse; non-exit collapses without applying tile effects.
    {
        const lvl = makeFloorLevel(3, 1, { start: [0, 0], exit: [2, 0], maxHealth: 10, timeLimit: 2 });
        lvl.gold[1] = 7;
        lvl.env[1] = -20;
        compareTrace("escape-on-zero-time", lvl, [3, 3], [
            [0, 0, 2, 10, 0, 0],
            [1, 0, 1, 0, 0, 2],
        ]);
        lvl.env[1] = 0;
        lvl.timeLimit = 2;
        compareTrace("escape-exactly-at-zero", lvl, [3, 3], [
            [0, 0, 2, 10, 0, 0],
            [1, 0, 1, 10, 7, 0],
            [2, 0, 0, 10, 7, 1],
        ]);
        lvl.timeLimit = 1;
        compareTrace("collapse-on-zero-time-no-effects", lvl, [3], [
            [0, 0, 1, 10, 0, 0],
            [1, 0, 0, 10, 0, 3],
        ]);
    }

    // 4. Cost > timeLeft collapses without moving.
    {
        const lvl = makeFloorLevel(2, 1, { start: [0, 0], exit: [1, 0], maxHealth: 10, timeLimit: 2 });
        lvl.cost[0 * 4 + 3] = 3;
        compareTrace("cost-exceeds-time", lvl, [3], [
            [0, 0, 2, 10, 0, 0],
            [0, 0, 0, 10, 0, 3],
        ]);
    }

    // 5. One-way trap with no outgoing moves collapses immediately even with time left.
    {
        const lvl = makeFloorLevel(3, 1, { start: [0, 0], exit: [2, 0], maxHealth: 10, timeLimit: 10 });
        // Close left from (1,0) and right from (1,0)
        lvl.cost[1 * 4 + 2] = -1;
        lvl.cost[1 * 4 + 3] = -1;
        compareTrace("no-legal-move-collapse", lvl, [3], [
            [0, 0, 10, 10, 0, 0],
            [1, 0, 0, 10, 0, 3],
        ]);
    }

    // 6. Shop purchases: overheal, time beyond limit, priceStep, stock, spring preserves overheal, damage hits overheal.
    {
        const lvl = makeFloorLevel(4, 1, {
            start: [0, 0],
            exit: [3, 0],
            maxHealth: 10,
            timeLimit: 5,
            shops: [
                {
                    x: 2,
                    y: 0,
                    offers: [
                        { amount: 4, price: 3, priceStep: 2, stock: 2 },
                        { amount: 6, price: 4, priceStep: 1, stock: 2 },
                    ],
                },
            ],
        });
        lvl.gold[1] = 20;
        lvl.env[1] = 5; // spring: +5 every entry, should cap at 10 normally and NOT lower >10
        lvl.enc[1] = 0;
        // Actions: R(1,0 gold 20), R(2,0 shop), buy time (3g -> +4t), buy time (5g -> +4t),
        // buy HP (4g -> +6HP -> 16), L(1,0 spring -> stays 16!), R(2,0), buy HP (5g -> +6HP -> 22), R(3,0 exit)
        const expected = [
            [0, 0, 5, 10, 0, 0],
            [1, 0, 4, 10, 20, 0],
            [2, 0, 3, 10, 20, 0],
            [2, 0, 7, 10, 17, 0],
            [2, 0, 11, 10, 12, 0],
            [2, 0, 11, 16, 8, 0],
            [1, 0, 10, 16, 8, 0],
            [2, 0, 9, 16, 8, 0],
            [2, 0, 9, 22, 3, 0],
            [3, 0, 8, 22, 3, 1],
        ];
        compareTrace("shop-overheal-and-spring", lvl, [3, 3, 4, 4, 5, 2, 3, 5, 3], expected);

        const s = DungeonRules.initialState(lvl);
        assert.equal(DungeonRules.canBuy(lvl, s, 0), false); // not at shop
        assert.equal(DungeonRules.step(lvl, s, 3), true);
        assert.equal(DungeonRules.step(lvl, s, 3), true);
        assert.equal(DungeonRules.shopAt(lvl, s.x, s.y), 0);
        assert.equal(DungeonRules.nextPrice(lvl, s, 0, 0), 3);
        assert.equal(DungeonRules.buy(lvl, s, 0), true);
        assert.equal(DungeonRules.nextPrice(lvl, s, 0, 0), 5);
        assert.equal(DungeonRules.buy(lvl, s, 0), true);
        assert.equal(DungeonRules.nextPrice(lvl, s, 0, 0), 0); // sold out
        assert.equal(DungeonRules.canBuy(lvl, s, 0), false);
    }

    // 7. Illegal action stops trace immediately; healing potion caps at maxHealth; damage hits overheal.
    {
        const lvl = makeFloorLevel(3, 1, {
            start: [0, 0],
            exit: [2, 0],
            maxHealth: 10,
            timeLimit: 10,
            shops: [
                {
                    x: 1,
                    y: 0,
                    offers: [
                        { amount: 1, price: 1, priceStep: 0, stock: 1 },
                        { amount: 5, price: 1, priceStep: 0, stock: 1 },
                    ],
                },
            ],
        });
        lvl.env[0] = -3;
        lvl.gold[1] = 0;
        // Move up (0) is illegal; trace stops with just row 0
        compareTrace("illegal-stops-trace", lvl, [0, 3, 3], [[0, 0, 10, 10, 0, 0]]);
        // Potion caps at maxHealth
        const lvl2 = makeFloorLevel(3, 1, { start: [0, 0], exit: [2, 0], maxHealth: 10, timeLimit: 10 });
        lvl2.env[1] = -3;
        lvl2.enc[1] = 20;
        compareTrace("potion-caps-at-max", lvl2, [3], [
            [0, 0, 10, 10, 0, 0],
            [1, 0, 9, 10, 0, 0],
        ]);
        // Damage subtracts from overheal
        const lvl3 = makeFloorLevel(4, 1, {
            start: [0, 0],
            exit: [3, 0],
            maxHealth: 10,
            timeLimit: 10,
            shops: [
                {
                    x: 1,
                    y: 0,
                    offers: [
                        { amount: 1, price: 1, priceStep: 0, stock: 1 },
                        { amount: 8, price: 5, priceStep: 0, stock: 1 },
                    ],
                },
            ],
        });
        const s3 = DungeonRules.initialState(lvl3);
        s3.gold = 5;
        lvl3.env[2] = -4;
        assert.equal(DungeonRules.step(lvl3, s3, 3), true);
        assert.equal(DungeonRules.buy(lvl3, s3, 1), true);
        assert.equal(s3.health, 18);
        assert.equal(DungeonRules.step(lvl3, s3, 3), true);
        assert.equal(s3.health, 14);
        assert.equal(DungeonRules.canStep(lvl3, s3, 3), true);
        assert.equal(DungeonRules.canStep(lvl3, s3, 0), false);
    }

    // 8. Wall / Nothing tiles block movement even if cost array were populated.
    {
        const lvl = makeFloorLevel(2, 1, { start: [0, 0], exit: [1, 0], maxHealth: 10, timeLimit: 10 });
        lvl.tiles[1] = 1; // wall
        lvl.cost[0 * 4 + 3] = 1;
        assert.equal(DungeonRules.canStep(lvl, DungeonRules.initialState(lvl), 3), false);
        assert.equal(DungeonRules.step(lvl, DungeonRules.initialState(lvl), 3), false);
    }

    console.log("OK: 8 built-in rule tests passed");
}

const fileArg = process.argv[2];
if (!fileArg) {
    runBuiltInTests();
} else {
    const raw = fs.readFileSync(fileArg, "utf8");
    const cases = JSON.parse(raw);
    if (!Array.isArray(cases)) {
        console.error("Expected JSON array of {level, actions, trace}");
        process.exit(1);
    }
    for (let i = 0; i < cases.length; i++) {
        const item = cases[i];
        compareTrace(`case[${i}]`, item.level, item.actions, item.trace);
    }
    console.log(`OK: ${cases.length} parity cases passed`);
}
