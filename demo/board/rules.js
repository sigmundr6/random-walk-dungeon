// Exact port of src/sim/Level.cpp for browser and Node use.
// No import/export: concatenated with board.js inside Gradio's js_on_load.
const DungeonRules = (() => {
    const EXPLORING = 0;
    const ESCAPED = 1;
    const DEAD = 2;
    const COLLAPSED = 3;
    const ESCAPE_BONUS = 1;
    const INT32_MAX = 2147483647;
    const DIR_DX = [0, 0, -1, 1];
    const DIR_DY = [-1, 1, 0, 0];

    function inBounds(level, x, y) {
        return x >= 0 && x < level.width && y >= 0 && y < level.height;
    }

    function isFloor(level, x, y) {
        return inBounds(level, x, y) && level.tiles[y * level.width + x] === 2;
    }

    function travelTime(level, x, y, dir) {
        if (!Number.isInteger(dir) || dir < 0 || dir > 3) return -1;
        if (!isFloor(level, x, y)) return -1;
        const nx = x + DIR_DX[dir];
        const ny = y + DIR_DY[dir];
        if (!isFloor(level, nx, ny)) return -1;
        const c = level.cost[(y * level.width + x) * 4 + dir];
        return typeof c === "number" && c >= 1 ? c : -1;
    }

    function applyHealthChange(health, delta, maxHealth) {
        if (delta > 0) {
            if (health >= maxHealth) return health;
            const next = health + delta;
            return next > maxHealth ? maxHealth : next;
        }
        const next = health + delta;
        return next <= 0 ? 0 : next;
    }

    function shopAt(level, x, y) {
        if (!inBounds(level, x, y)) return -1;
        const shops = level.shops;
        if (!shops) return -1;
        for (let i = 0; i < shops.length; i++) {
            if (shops[i].x === x && shops[i].y === y) return i;
        }
        return -1;
    }

    function initialState(level) {
        const count = level.width * level.height;
        const visited = new Uint8Array(count);
        const sx = level.start[0];
        const sy = level.start[1];
        if (inBounds(level, sx, sy)) {
            visited[sy * level.width + sx] = 1;
        }
        const shopCount = level.shops ? level.shops.length : 0;
        const purchases = new Int32Array(Math.max(16, shopCount * 2));
        return {
            x: sx,
            y: sy,
            timeLeft: level.timeLimit,
            health: level.maxHealth,
            gold: 0,
            status: EXPLORING,
            visited: visited,
            purchases: purchases,
        };
    }

    function canStep(level, s, dir) {
        if (!s || s.status !== EXPLORING) return false;
        return travelTime(level, s.x, s.y, dir) >= 0;
    }

    function step(level, s, dir) {
        if (!s || s.status !== EXPLORING) return false;
        const cost = travelTime(level, s.x, s.y, dir);
        if (cost < 0) return false;

        if (cost > s.timeLeft) {
            s.timeLeft = 0;
            s.status = COLLAPSED;
            return true;
        }

        s.timeLeft -= cost;
        s.x += DIR_DX[dir];
        s.y += DIR_DY[dir];

        if (s.x === level.exit[0] && s.y === level.exit[1]) {
            s.status = ESCAPED;
            return true;
        }
        if (s.timeLeft === 0) {
            s.status = COLLAPSED;
            return true;
        }

        const idx = s.y * level.width + s.x;
        const env = level.env[idx] || 0;
        s.health = applyHealthChange(s.health, env, level.maxHealth);
        if (s.health <= 0) {
            s.status = DEAD;
            return true;
        }

        if (!s.visited[idx]) {
            s.visited[idx] = 1;
            const enc = level.enc[idx] || 0;
            s.health = applyHealthChange(s.health, enc, level.maxHealth);
            if (s.health <= 0) {
                s.status = DEAD;
                return true;
            }
            s.gold += level.gold[idx] || 0;
        }

        let hasMove = false;
        for (let d = 0; d < 4; d++) {
            if (travelTime(level, s.x, s.y, d) >= 0) {
                hasMove = true;
                break;
            }
        }
        if (!hasMove) {
            s.timeLeft = 0;
            s.status = COLLAPSED;
        }
        return true;
    }

    function nextPrice(level, s, shop, item) {
        const shops = level.shops;
        if (!shops || !Number.isInteger(shop) || shop < 0 || shop >= shops.length) return 0;
        if (item !== 0 && item !== 1) return 0;
        const offer = shops[shop].offers[item];
        const bought = s.purchases[shop * 2 + item] || 0;
        if (bought >= offer.stock) return 0;
        const price = offer.price + bought * offer.priceStep;
        return price > INT32_MAX ? INT32_MAX : price;
    }

    function canBuy(level, s, item) {
        if (!s || s.status !== EXPLORING) return false;
        const shop = shopAt(level, s.x, s.y);
        if (shop < 0) return false;
        if (item !== 0 && item !== 1) return false;
        const offer = level.shops[shop].offers[item];
        const bought = s.purchases[shop * 2 + item] || 0;
        if (bought >= offer.stock) return false;
        return s.gold >= nextPrice(level, s, shop, item);
    }

    function buy(level, s, item) {
        if (!canBuy(level, s, item)) return false;
        const shop = shopAt(level, s.x, s.y);
        const offer = level.shops[shop].offers[item];
        const price = nextPrice(level, s, shop, item);
        s.gold -= price;
        s.purchases[shop * 2 + item] = (s.purchases[shop * 2 + item] || 0) + 1;
        if (item === 0) {
            const nextTime = s.timeLeft + offer.amount;
            s.timeLeft = nextTime > INT32_MAX ? INT32_MAX : nextTime;
        } else {
            const nextHealth = s.health + offer.amount;
            s.health = nextHealth > INT32_MAX ? INT32_MAX : nextHealth;
        }
        return true;
    }

    function act(level, s, code) {
        if (code === 0 || code === 1 || code === 2 || code === 3) {
            return step(level, s, code);
        }
        if (code === 4) return buy(level, s, 0);
        if (code === 5) return buy(level, s, 1);
        return false;
    }

    function score(level, s) {
        return s && s.status === ESCAPED ? s.gold + ESCAPE_BONUS : 0;
    }

    function trace(level, actions) {
        const s = initialState(level);
        const rows = [[s.x, s.y, s.timeLeft, s.health, s.gold, s.status]];
        if (!actions) return rows;
        for (let i = 0; i < actions.length; i++) {
            if (!act(level, s, actions[i])) break;
            rows.push([s.x, s.y, s.timeLeft, s.health, s.gold, s.status]);
        }
        return rows;
    }

    return {
        initialState,
        canStep,
        step,
        nextPrice,
        canBuy,
        buy,
        act,
        shopAt,
        score,
        trace,
    };
})();
