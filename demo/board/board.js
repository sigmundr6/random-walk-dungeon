// Interactive canvas board for Random Walk Dungeon.
// Runs inside Gradio gr.HTML js_on_load with (element, trigger, props, server, watch) in scope,
// concatenated after rules.js (which defines DungeonRules).
(function () {
    if (element && typeof element.__dungeonCleanup === "function") {
        element.__dungeonCleanup();
    }

    const THEME = {
        tileGap: "#08090c",
        nothing: "#0e0f14",
        wall: "#3a3e4a",
        floor: "#22252e",
        hazard: "#702222",
        spring: "#185c3c",
        exit: "#ffb020",
        exitDark: "#241606",
        shop: "#6c38ac",
        shopSoldOut: "#3c304e",
        shopMinimap: "#a466ee",
        shopAwning: "#e4c8ff",
        shopAwningAlt: "#985ce0",
        shopAwningDim: "#7c6e8e",
        shopAwningAltDim: "#544668",
        shopBase: "#2a1448",
        shopBaseDim: "#1e1828",
        shopText: "#e6ceff",
        shopTextDim: "#9e90b0",
        playerFill: "#38e4ff",
        playerOutline: "#ffffff",
        playerFace: "#0e1824",
        textShadow: "rgba(10, 12, 16, 0.90)",
        monsterIcon: "#f04848",
        monsterDark: "#480e0e",
        monsterEye: "#fff2ee",
        monsterText: "#ffaea8",
        potionIcon: "#38d674",
        potionDark: "#0e3a1e",
        potionHighlight: "#e8fff0",
        potionText: "#98ffb8",
        goldIcon: "#ffd634",
        goldRim: "#b07c0c",
        goldShine: "#fff4b6",
        goldText: "#ffea7e",
        compactMonster: "#ff6060",
        compactPotion: "#40f088",
        compactGold: "#ffde40",
        hazardIcon: "#ffa8a0",
        springIcon: "#94ffc0",
        oneWayArrow: "#ffb020",
        oneWayOutline: "rgba(24, 16, 8, 0.92)",
        pillBg: "rgba(245, 248, 255, 0.98)",
        pillBorder: "rgba(22, 28, 40, 0.90)",
        pillText: "#12161e",
        pillDimBg: "rgba(188, 198, 214, 0.89)",
        pillDimBorder: "rgba(22, 28, 40, 0.78)",
        pillDimText: "#161a24",
        allCostsText: "rgba(182, 192, 210, 0.84)",
        hoverOutline: "rgba(255, 255, 255, 0.86)",
        timeHealthy: "#4aa8f8",
        healthHealthy: "#38cc76",
        healthOver: "#84f8d4",
        statusAmber: "#f4b62a",
        statusRed: "#ee4c4c",
        statusEscaped: "#74f098",
        moveAvailable: "#7ae8ff",
        minimapBg: "#0c0d12",
        minimapFloor: "#242832",
        minimapWall: "#4c5262",
        minimapView: "rgba(255, 255, 255, 0.86)",
        trailAgent: "#38e4ff",
        trailGreedy: "#ffb020",
        targetRing: "#7ae8ff",
        textMuted: "#808a9c",
        textSecondary: "#b2baca",
    };

    const ZOOM_LEVELS = [16, 24, 32, 48, 64];
    const MIN_OVERVIEW_TILE = 8;
    const DIR_DX = [0, 0, -1, 1];
    const DIR_DY = [-1, 1, 0, 0];
    const OPPOSITE = [1, 0, 3, 2];
    const REPEAT_DELAY_MS = 180;
    const REPEAT_INTERVAL_MS = 60;
    const POLL_INTERVAL_MS = 150;
    const TRAIL_LENGTH = 30;
    const DRAG_THRESHOLD_PX = 6;
    const FONT_FAMILY = '"Segoe UI", system-ui, -apple-system, sans-serif';

    function clamp(v, lo, hi) {
        return v < lo ? lo : v > hi ? hi : v;
    }

    function barColorForFraction(frac, healthy) {
        const c = clamp(frac, 0, 1);
        if (c < 0.25) return THEME.statusRed;
        if (c < 0.5) return THEME.statusAmber;
        return healthy;
    }

    function formatSigned(v) {
        return v > 0 ? "+" + v : String(v);
    }

    function formatCostWord(c) {
        return c < 0 ? "closed" : String(c);
    }

    function statusName(status) {
        if (status === 1) return "Escaped";
        if (status === 2) return "Died";
        if (status === 3) return "Out of time";
        return "Exploring";
    }

    function isShopSoldOut(level, state, shopIdx) {
        if (!level.shops || shopIdx < 0 || shopIdx >= level.shops.length) return true;
        const offers = level.shops[shopIdx].offers;
        for (let i = 0; i < 2; i++) {
            const bought = state.purchases[shopIdx * 2 + i] || 0;
            if (bought < offers[i].stock) return false;
        }
        return true;
    }

    function levelCost(level, x, y, dir) {
        if (x < 0 || x >= level.width || y < 0 || y >= level.height) return -1;
        const idx = y * level.width + x;
        if (level.tiles[idx] !== 2) return -1;
        const nx = x + DIR_DX[dir];
        const ny = y + DIR_DY[dir];
        if (nx < 0 || nx >= level.width || ny < 0 || ny >= level.height) return -1;
        if (level.tiles[ny * level.width + nx] !== 2) return -1;
        const c = level.cost[idx * 4 + dir];
        return typeof c === "number" && c >= 1 ? c : -1;
    }

    function cloneState(s) {
        return {
            x: s.x,
            y: s.y,
            timeLeft: s.timeLeft,
            health: s.health,
            gold: s.gold,
            status: s.status,
            visited: new Uint8Array(s.visited),
            purchases: new Int32Array(s.purchases),
        };
    }

    function createTimeline(level) {
        const s = DungeonRules.initialState(level);
        return {
            cursorState: s,
            states: [cloneState(s)],
            spents: [0],
            boughtTime: [0],
            boughtHealth: [0],
            totalSpent: 0,
            actionsApplied: 0,
            doneApplying: false,
        };
    }

    function appendTimeline(tl, level, actions, startIdx) {
        if (tl.doneApplying) return;
        let spent = tl.totalSpent;
        let bt = tl.boughtTime[tl.boughtTime.length - 1];
        let bh = tl.boughtHealth[tl.boughtHealth.length - 1];
        const s = tl.cursorState;
        for (let i = startIdx; i < actions.length; i++) {
            const code = actions[i];
            const prevTime = s.timeLeft;
            if (!DungeonRules.act(level, s, code)) {
                tl.doneApplying = true;
                break;
            }
            if (code <= 3) {
                spent += Math.max(0, prevTime - s.timeLeft);
            } else if (code === 4) {
                bt += 1;
            } else if (code === 5) {
                bh += 1;
            }
            tl.states.push(cloneState(s));
            tl.spents.push(spent);
            tl.boughtTime.push(bt);
            tl.boughtHealth.push(bh);
            tl.actionsApplied += 1;
        }
        tl.totalSpent = spent;
    }

    function stateIndexAtClock(tl, clock) {
        if (!tl || tl.spents.length === 0) return 0;
        const arr = tl.spents;
        let lo = 0;
        let hi = arr.length - 1;
        let ans = 0;
        while (lo <= hi) {
            const mid = (lo + hi) >> 1;
            if (arr[mid] <= clock) {
                ans = mid;
                lo = mid + 1;
            } else {
                hi = mid - 1;
            }
        }
        return ans;
    }

    function stepClockFrom(timelines, clock, delta) {
        const set = new Set([0]);
        for (let t = 0; t < timelines.length; t++) {
            const tl = timelines[t];
            if (!tl) continue;
            for (let i = 0; i < tl.spents.length; i++) set.add(tl.spents[i]);
        }
        const sorted = Array.from(set).sort((a, b) => a - b);
        if (sorted.length === 0) return 0;
        if (delta > 0) {
            for (let i = 0; i < sorted.length; i++) {
                if (sorted[i] > clock + 1e-6) return sorted[i];
            }
            return sorted[sorted.length - 1];
        }
        for (let i = sorted.length - 1; i >= 0; i--) {
            if (sorted[i] < clock - 1e-6) return sorted[i];
        }
        return sorted[0];
    }

    // ---- Drawing primitives (ported from Icons.cpp & MapView.cpp) ----

    function fillRoundRect(ctx, x, y, w, h, r) {
        const rad = Math.min(r, w * 0.5, h * 0.5);
        ctx.beginPath();
        ctx.moveTo(x + rad, y);
        ctx.arcTo(x + w, y, x + w, y + h, rad);
        ctx.arcTo(x + w, y + h, x, y + h, rad);
        ctx.arcTo(x, y + h, x, y, rad);
        ctx.arcTo(x, y, x + w, y, rad);
        ctx.closePath();
    }

    function drawMonster(ctx, cx, cy, size) {
        const r = size * 0.44;
        const by = cy + size * 0.04;
        const hornSpan = r * 0.78;
        const hornTop = by - r * 1.18;
        const hornBaseY = by - r * 0.45;

        ctx.fillStyle = THEME.monsterIcon;
        ctx.beginPath();
        ctx.moveTo(cx - hornSpan * 0.95, hornTop);
        ctx.lineTo(cx - hornSpan, hornBaseY);
        ctx.lineTo(cx - hornSpan * 0.25, hornBaseY);
        ctx.closePath();
        ctx.fill();

        ctx.beginPath();
        ctx.moveTo(cx + hornSpan * 0.95, hornTop);
        ctx.lineTo(cx + hornSpan * 0.25, hornBaseY);
        ctx.lineTo(cx + hornSpan, hornBaseY);
        ctx.closePath();
        ctx.fill();

        ctx.fillStyle = THEME.monsterDark;
        ctx.beginPath();
        ctx.arc(cx, by, r + 1, 0, Math.PI * 2);
        ctx.fill();

        ctx.fillStyle = THEME.monsterIcon;
        ctx.beginPath();
        ctx.arc(cx, by, r, 0, Math.PI * 2);
        ctx.fill();

        const eyeOx = r * 0.38;
        const eyeY = by - r * 0.12;
        const eyeR = Math.max(1.2, r * 0.28);
        ctx.fillStyle = THEME.monsterEye;
        ctx.beginPath();
        ctx.arc(cx - eyeOx, eyeY, eyeR, 0, Math.PI * 2);
        ctx.arc(cx + eyeOx, eyeY, eyeR, 0, Math.PI * 2);
        ctx.fill();

        if (size >= 12) {
            const pupilR = Math.max(0.8, eyeR * 0.5);
            ctx.fillStyle = THEME.monsterDark;
            ctx.beginPath();
            ctx.arc(cx - eyeOx, eyeY + eyeR * 0.12, pupilR, 0, Math.PI * 2);
            ctx.arc(cx + eyeOx, eyeY + eyeR * 0.12, pupilR, 0, Math.PI * 2);
            ctx.fill();
        }
    }

    function drawPotion(ctx, cx, cy, size) {
        const neckW = Math.max(3, size * 0.32);
        const neckH = Math.max(2, size * 0.28);
        const bodyR = size * 0.38;
        const by = cy + size * 0.14;

        ctx.fillStyle = THEME.potionDark;
        fillRoundRect(ctx, cx - neckW * 0.5 - 1, by - bodyR - neckH - 1, neckW + 2, neckH + 3, 2);
        ctx.fill();
        ctx.beginPath();
        ctx.arc(cx, by, bodyR + 1, 0, Math.PI * 2);
        ctx.fill();

        ctx.fillStyle = THEME.potionIcon;
        fillRoundRect(ctx, cx - neckW * 0.5, by - bodyR - neckH + 1, neckW, neckH + 1, 2);
        ctx.fill();
        ctx.beginPath();
        ctx.arc(cx, by, bodyR, 0, Math.PI * 2);
        ctx.fill();

        const lipW = neckW + 2;
        ctx.fillStyle = THEME.potionHighlight;
        ctx.fillRect(cx - lipW * 0.5, by - bodyR - neckH, lipW, Math.max(1.5, size * 0.14));

        const crossArm = Math.max(2, bodyR * 0.62);
        const crossThick = Math.max(1.5, size * 0.18);
        ctx.fillRect(cx - crossThick * 0.5, by - crossArm, crossThick, crossArm * 2);
        ctx.fillRect(cx - crossArm, by - crossThick * 0.5, crossArm * 2, crossThick);
    }

    function drawCoin(ctx, cx, cy, size) {
        const r = size * 0.44;
        ctx.fillStyle = THEME.goldRim;
        ctx.beginPath();
        ctx.arc(cx, cy, r + 0.6, 0, Math.PI * 2);
        ctx.fill();

        ctx.fillStyle = THEME.goldIcon;
        ctx.beginPath();
        ctx.arc(cx, cy, Math.max(1.5, r - 0.8), 0, Math.PI * 2);
        ctx.fill();

        if (size >= 11) {
            ctx.strokeStyle = THEME.goldRim;
            ctx.lineWidth = 1;
            ctx.beginPath();
            ctx.arc(cx, cy, r * 0.62, 0, Math.PI * 2);
            ctx.stroke();

            const barW = Math.max(1.4, size * 0.14);
            const barH = Math.max(3, r * 0.9);
            ctx.fillStyle = THEME.goldShine;
            ctx.fillRect(cx - barW * 0.5, cy - barH * 0.5, barW, barH);
        }
    }

    function drawRepeat(ctx, cx, cy, size, color) {
        const outerR = size * 0.44;
        const thick = Math.max(1.6, size * 0.18);
        const midR = outerR - thick * 0.5;
        const arrowSize = Math.max(2.2, size * 0.24);
        const deg = Math.PI / 180;

        ctx.strokeStyle = color;
        ctx.lineWidth = thick;
        ctx.lineCap = "butt";

        ctx.beginPath();
        ctx.arc(cx, cy, midR, -150 * deg, -25 * deg);
        ctx.stroke();
        ctx.beginPath();
        ctx.arc(cx, cy, midR, 30 * deg, 155 * deg);
        ctx.stroke();

        ctx.fillStyle = color;
        const angles = [-25, 155];
        for (let i = 0; i < angles.length; i++) {
            const rad = angles[i] * deg;
            const tx = -Math.sin(rad);
            const ty = Math.cos(rad);
            const nx = Math.cos(rad);
            const ny = Math.sin(rad);
            ctx.beginPath();
            ctx.moveTo(cx + nx * midR + tx * arrowSize * 0.9, cy + ny * midR + ty * arrowSize * 0.9);
            ctx.lineTo(
                cx + nx * (midR + arrowSize * 0.75) - tx * arrowSize * 0.55,
                cy + ny * (midR + arrowSize * 0.75) - ty * arrowSize * 0.55
            );
            ctx.lineTo(
                cx + nx * (midR - arrowSize * 0.75) - tx * arrowSize * 0.55,
                cy + ny * (midR - arrowSize * 0.75) - ty * arrowSize * 0.55
            );
            ctx.closePath();
            ctx.fill();
        }
    }

    function drawDoor(ctx, cx, cy, width, height) {
        const left = cx - width * 0.5;
        const top = cy - height * 0.5;
        const archR = width * 0.5;
        ctx.fillStyle = THEME.exitDark;
        if (height > archR) {
            ctx.beginPath();
            ctx.arc(cx, top + archR, archR, Math.PI, 0, false);
            ctx.lineTo(left + width, top + height);
            ctx.lineTo(left, top + height);
            ctx.closePath();
            ctx.fill();
        } else {
            ctx.fillRect(left, top, width, height);
        }
        ctx.fillStyle = THEME.exit;
        ctx.beginPath();
        ctx.arc(left + width * 0.72, top + height * 0.58, Math.max(1.4, width * 0.11), 0, Math.PI * 2);
        ctx.fill();
    }

    function drawShop(ctx, cx, cy, size, soldOut) {
        const awningLight = soldOut ? THEME.shopAwningDim : THEME.shopAwning;
        const awningAlt = soldOut ? THEME.shopAwningAltDim : THEME.shopAwningAlt;
        const base = soldOut ? THEME.shopBaseDim : THEME.shopBase;
        const win = soldOut ? THEME.shopSoldOut : THEME.shop;

        const baseW = size * 0.76;
        const baseH = size * 0.5;
        const baseX = cx - baseW * 0.5;
        const baseY = cy - size * 0.06;

        ctx.fillStyle = base;
        ctx.fillRect(baseX, baseY, baseW, baseH);

        const winW = baseW * 0.68;
        const winH = baseH * 0.44;
        const winX = cx - winW * 0.5;
        const winY = baseY + baseH * 0.16;
        if (size >= 11) {
            ctx.fillStyle = win;
            ctx.fillRect(winX, winY, winW, winH);
        }
        if (size >= 14) {
            ctx.fillStyle = awningLight;
            ctx.fillRect(baseX - size * 0.05, winY + winH, baseW + size * 0.1, Math.max(1.4, size * 0.08));
        }

        const roofW = size * 0.94;
        const roofH = Math.max(2.5, size * 0.34);
        const roofX = cx - roofW * 0.5;
        const roofY = cy - size * 0.42;
        const stripeW = roofW / 4;
        for (let i = 0; i < 4; i++) {
            const sx = roofX + i * stripeW;
            ctx.fillStyle = i % 2 === 0 ? awningLight : awningAlt;
            ctx.fillRect(sx, roofY, stripeW + 0.5, roofH);
            if (size >= 18) {
                ctx.beginPath();
                ctx.arc(sx + stripeW * 0.5, roofY + roofH, stripeW * 0.5, 0, Math.PI * 2);
                ctx.fill();
            }
        }
    }

    function drawAdventurer(ctx, cx, cy, tileSize) {
        const radius = Math.max(3.5, tileSize * 0.29);
        const outlineThick = clamp(tileSize * 0.055, 1.2, 3);
        ctx.fillStyle = THEME.playerOutline;
        ctx.beginPath();
        ctx.arc(cx, cy, radius + outlineThick, 0, Math.PI * 2);
        ctx.fill();

        ctx.fillStyle = THEME.playerFill;
        ctx.beginPath();
        ctx.arc(cx, cy, radius, 0, Math.PI * 2);
        ctx.fill();

        if (tileSize >= 18) {
            const eyeOx = radius * 0.36;
            const eyeY = cy - radius * 0.14;
            const eyeR = Math.max(1.3, radius * 0.18);
            ctx.fillStyle = THEME.playerFace;
            ctx.beginPath();
            ctx.arc(cx - eyeOx, eyeY, eyeR, 0, Math.PI * 2);
            ctx.arc(cx + eyeOx, eyeY, eyeR, 0, Math.PI * 2);
            ctx.fill();

            if (tileSize >= 28) {
                const mouthW = radius * 0.62;
                const mouthY = cy + radius * 0.32;
                ctx.strokeStyle = THEME.playerFace;
                ctx.lineWidth = Math.max(1.2, radius * 0.12);
                ctx.beginPath();
                ctx.moveTo(cx - mouthW * 0.5, mouthY);
                ctx.lineTo(cx + mouthW * 0.5, mouthY);
                ctx.stroke();
            }
        }
    }

    function drawOneWayArrow(ctx, x, y, tileSize, dir, offsetAlongEdge) {
        const cx = x + tileSize * 0.5;
        const cy = y + tileSize * 0.5;
        const half = clamp(tileSize * 0.135, 3, 7.5);
        let pts;
        if (dir === 0) {
            const ax = cx + offsetAlongEdge;
            pts = [[ax, y - half], [ax - half, y + half], [ax + half, y + half]];
        } else if (dir === 1) {
            const ax = cx + offsetAlongEdge;
            pts = [[ax, y + tileSize + half], [ax + half, y + tileSize - half], [ax - half, y + tileSize - half]];
        } else if (dir === 2) {
            const ay = cy + offsetAlongEdge;
            pts = [[x - half, ay], [x + half, ay + half], [x + half, ay - half]];
        } else {
            const ay = cy + offsetAlongEdge;
            pts = [[x + tileSize + half, ay], [x + tileSize - half, ay - half], [x + tileSize - half, ay + half]];
        }
        const mx = (pts[0][0] + pts[1][0] + pts[2][0]) / 3;
        const my = (pts[0][1] + pts[1][1] + pts[2][1]) / 3;
        const sc = 1.32;
        ctx.fillStyle = THEME.oneWayOutline;
        ctx.beginPath();
        ctx.moveTo(mx + (pts[0][0] - mx) * sc, my + (pts[0][1] - my) * sc);
        ctx.lineTo(mx + (pts[1][0] - mx) * sc, my + (pts[1][1] - my) * sc);
        ctx.lineTo(mx + (pts[2][0] - mx) * sc, my + (pts[2][1] - my) * sc);
        ctx.closePath();
        ctx.fill();

        ctx.fillStyle = THEME.oneWayArrow;
        ctx.beginPath();
        ctx.moveTo(pts[0][0], pts[0][1]);
        ctx.lineTo(pts[1][0], pts[1][1]);
        ctx.lineTo(pts[2][0], pts[2][1]);
        ctx.closePath();
        ctx.fill();
    }

    function drawOutlinedText(ctx, text, x, y, color, align) {
        ctx.textAlign = align;
        ctx.textBaseline = "middle";
        ctx.fillStyle = THEME.textShadow;
        ctx.fillText(text, x + 1, y + 1);
        ctx.fillStyle = color;
        ctx.fillText(text, x, y);
    }

    function drawCostPill(ctx, cx, cy, cost, tileSize, bright) {
        const label = String(cost);
        ctx.font = "700 11px " + FONT_FAMILY;
        const textW = Math.ceil(ctx.measureText(label).width);
        const pillH = tileSize >= 48 ? 16 : tileSize >= 32 ? 14 : 13;
        const pillW = Math.max(pillH, textW + 8);
        const rx = cx - pillW * 0.5;
        const ry = cy - pillH * 0.5;
        const radius = pillH * 0.5;

        fillRoundRect(ctx, rx, ry, pillW, pillH, radius);
        ctx.fillStyle = bright ? THEME.pillBg : THEME.pillDimBg;
        ctx.fill();
        ctx.lineWidth = 1;
        ctx.strokeStyle = bright ? THEME.pillBorder : THEME.pillDimBorder;
        ctx.stroke();

        ctx.fillStyle = bright ? THEME.pillText : THEME.pillDimText;
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(label, cx, cy + 0.5);
    }

    function edgeHasPill(x, y, px, py, hovered, tileSize) {
        if (tileSize < 24) return false;
        if (x === px && y === py) return true;
        return !!(hovered && hovered.x === x && hovered.y === y);
    }

    function drawChips(ctx, ix, iy, iw, ih, env, enc, gold, visited, size, showAllCosts) {
        const chips = [];
        if (!visited && enc < 0) chips.push({ kind: 0, label: formatSigned(enc), color: THEME.monsterText });
        else if (!visited && enc > 0) chips.push({ kind: 1, label: formatSigned(enc), color: THEME.potionText });
        if (!visited && gold > 0) chips.push({ kind: 2, label: String(gold), color: THEME.goldText });
        if (env < 0) chips.push({ kind: 3, label: formatSigned(env), color: THEME.monsterText });
        else if (env > 0) chips.push({ kind: 4, label: formatSigned(env), color: THEME.potionText });
        const count = chips.length;
        if (count === 0) return;

        let fontSize = 11;
        let iconSize = 10;
        let gap = 2;
        let rowStep = 13;
        let showIcons = true;

        if (size >= 64) {
            if (count === 1) {
                fontSize = showAllCosts ? 15 : 19;
                iconSize = showAllCosts ? 13 : 16;
                gap = showAllCosts ? 2 : 4;
            } else if (count === 2) {
                fontSize = showAllCosts ? 13 : 16;
                iconSize = showAllCosts ? 11 : 14;
                gap = 3;
                rowStep = showAllCosts ? 16 : 21;
            } else {
                fontSize = showAllCosts ? 11 : 13;
                iconSize = showAllCosts ? 9 : 11;
                gap = 2;
                rowStep = showAllCosts ? 12 : 17;
            }
        } else if (size >= 48) {
            if (count === 1) {
                fontSize = 16;
                iconSize = 13;
                gap = 3;
            } else if (count === 2) {
                fontSize = 13;
                iconSize = 11;
                gap = 2;
                rowStep = 16;
            } else {
                fontSize = 11;
                iconSize = 10;
                gap = 2;
                rowStep = 13;
            }
        } else {
            if (count === 1) {
                fontSize = 12;
                iconSize = 10;
                gap = 2;
            } else if (count === 2) {
                fontSize = 11;
                iconSize = 9;
                gap = 2;
                rowStep = 13;
            } else {
                fontSize = 10;
                iconSize = 0;
                gap = 0;
                rowStep = 10;
                showIcons = false;
            }
        }

        ctx.font = "700 " + fontSize + "px " + FONT_FAMILY;
        const cx = ix + iw * 0.5;
        const cy = iy + ih * 0.5;
        const startY = cy - ((count - 1) * rowStep) * 0.5;
        const maxRowW = iw - 2;

        for (let i = 0; i < count; i++) {
            const chip = chips[i];
            const rowCy = startY + i * rowStep;
            const textW = Math.ceil(ctx.measureText(chip.label).width);
            const useIcon = showIcons && Math.ceil(iconSize) + gap + textW <= maxRowW;
            if (useIcon) {
                const totalW = Math.ceil(iconSize) + gap + textW;
                const leftX = cx - totalW * 0.5;
                const icx = leftX + iconSize * 0.5;
                if (chip.kind === 0) drawMonster(ctx, icx, rowCy, iconSize);
                else if (chip.kind === 1) drawPotion(ctx, icx, rowCy, iconSize);
                else if (chip.kind === 2) drawCoin(ctx, icx, rowCy, iconSize);
                else if (chip.kind === 3) drawRepeat(ctx, icx, rowCy, iconSize, THEME.hazardIcon);
                else drawRepeat(ctx, icx, rowCy, iconSize, THEME.springIcon);
                drawOutlinedText(ctx, chip.label, leftX + Math.ceil(iconSize) + gap, rowCy + 0.5, chip.color, "left");
            } else {
                drawOutlinedText(ctx, chip.label, cx, rowCy + 0.5, chip.color, "center");
            }
        }
    }

    function drawCompactValue(ctx, ix, iy, iw, ih, enc, gold, visited, size) {
        if (visited) return;
        const hasEnc = enc !== 0;
        const hasGold = gold > 0;
        if (!hasEnc && !hasGold) return;
        const color = enc < 0 ? THEME.compactMonster : enc > 0 ? THEME.compactPotion : THEME.compactGold;
        const cx = ix + iw * 0.5;
        const cy = iy + ih * 0.5;

        if (size < 12) {
            const sq = Math.max(3, Math.floor(size * 0.5));
            ctx.fillStyle = color;
            ctx.fillRect(Math.floor(cx - sq * 0.5), Math.floor(cy - sq * 0.5), sq, sq);
            if (hasEnc && hasGold) {
                const pip = Math.max(2, Math.floor(size * 0.25));
                ctx.fillStyle = THEME.goldIcon;
                ctx.fillRect(Math.floor(ix + iw) - pip, Math.floor(iy), pip, pip);
            }
            return;
        }

        const label = hasEnc ? (size >= 24 ? formatSigned(enc) : String(Math.abs(enc))) : String(gold);
        const fontSize = size >= 24 ? 12 : 10;
        ctx.font = "700 " + fontSize + "px " + FONT_FAMILY;
        drawOutlinedText(ctx, label, cx, cy + 0.5, color, "center");

        if (hasEnc && hasGold) {
            const pip = Math.max(3, Math.floor(size * 0.25));
            const px = Math.floor(ix + iw) - pip;
            const py = Math.floor(iy);
            ctx.fillStyle = THEME.textShadow;
            ctx.fillRect(px - 1, py, pip + 1, pip + 1);
            ctx.fillStyle = THEME.goldIcon;
            ctx.fillRect(px, py, pip, pip);
        }
    }

    function computeOverviewTileSize(viewW, viewH, mapW, mapH) {
        const fx = Math.floor(viewW / Math.max(1, mapW));
        const fy = Math.floor(viewH / Math.max(1, mapH));
        return Math.max(MIN_OVERVIEW_TILE, Math.min(fx, fy));
    }

    function computeCamera(cam, viewW, viewH, level) {
        const size = cam.overview
            ? computeOverviewTileSize(viewW, viewH, level.width, level.height)
            : ZOOM_LEVELS[cam.zoomIndex];
        const mapPxW = level.width * size;
        const mapPxH = level.height * size;
        let originX;
        if (mapPxW <= viewW) {
            originX = Math.floor((viewW - mapPxW) * 0.5);
        } else {
            const desired = viewW * 0.5 - cam.cx * size;
            originX = clamp(Math.round(desired), viewW - mapPxW, 0);
        }
        let originY;
        if (mapPxH <= viewH) {
            originY = Math.floor((viewH - mapPxH) * 0.5);
        } else {
            const desired = viewH * 0.5 - cam.cy * size;
            originY = clamp(Math.round(desired), viewH - mapPxH, 0);
        }
        return { size, originX, originY };
    }

    function clampCamera(cam, viewW, viewH, level) {
        const size = cam.overview
            ? computeOverviewTileSize(viewW, viewH, level.width, level.height)
            : ZOOM_LEVELS[cam.zoomIndex];
        const halfW = (viewW * 0.5) / size;
        const halfH = (viewH * 0.5) / size;
        cam.cx = level.width * size <= viewW ? level.width * 0.5 : clamp(cam.cx, halfW, level.width - halfW);
        cam.cy = level.height * size <= viewH ? level.height * 0.5 : clamp(cam.cy, halfH, level.height - halfH);
    }

    function syncCanvasSize(canvas) {
        const rect = canvas.getBoundingClientRect();
        const w = Math.max(1, Math.floor(rect.width));
        const h = Math.max(1, Math.floor(rect.height));
        const dpr = Math.min(window.devicePixelRatio || 1, 3);
        const bw = Math.round(w * dpr);
        const bh = Math.round(h * dpr);
        if (canvas.width !== bw || canvas.height !== bh) {
            canvas.width = bw;
            canvas.height = bh;
        }
        const ctx = canvas.getContext("2d");
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        return { ctx, w, h };
    }

    function drawMapCanvas(canvas, level, state, cam, opts) {
        const { ctx, w, h } = syncCanvasSize(canvas);
        ctx.fillStyle = THEME.nothing;
        ctx.fillRect(0, 0, w, h);
        if (!level || !state) return null;

        const xf = computeCamera(cam, w, h, level);
        const size = xf.size;
        const ox = xf.originX;
        const oy = xf.originY;
        const mapPxW = level.width * size;
        const mapPxH = level.height * size;

        ctx.fillStyle = THEME.tileGap;
        ctx.fillRect(ox, oy, mapPxW, mapPxH);

        const minCol = Math.max(0, Math.floor(-ox / size) - 1);
        const maxCol = Math.min(level.width - 1, Math.floor((w - ox) / size) + 1);
        const minRow = Math.max(0, Math.floor(-oy / size) - 1);
        const maxRow = Math.min(level.height - 1, Math.floor((h - oy) / size) + 1);
        const exitX = level.exit[0];
        const exitY = level.exit[1];
        const showAllCosts = !!(opts && opts.showAllCosts && size === ZOOM_LEVELS[ZOOM_LEVELS.length - 1]);
        const hovered = opts ? opts.hovered : null;

        // Pass 1: tiles, exit, shops, contents
        for (let row = minRow; row <= maxRow; row++) {
            for (let col = minCol; col <= maxCol; col++) {
                const idx = row * level.width + col;
                const tile = level.tiles[idx];
                const ix = ox + col * size;
                const iy = oy + row * size;
                const iw = size - 1;
                const ih = size - 1;

                if (tile === 0) {
                    ctx.fillStyle = THEME.nothing;
                    ctx.fillRect(ix, iy, iw, ih);
                    continue;
                }
                if (tile === 1) {
                    ctx.fillStyle = THEME.wall;
                    ctx.fillRect(ix, iy, iw, ih);
                    continue;
                }

                if (col === exitX && row === exitY) {
                    ctx.fillStyle = THEME.exit;
                    ctx.fillRect(ix, iy, iw, ih);
                    const cx = ix + iw * 0.5;
                    const cy = iy + ih * 0.5;
                    if (size >= 48) {
                        drawDoor(ctx, cx, iy + ih * 0.37, iw * 0.4, ih * 0.52);
                        ctx.font = "700 10px " + FONT_FAMILY;
                        ctx.fillStyle = THEME.exitDark;
                        ctx.textAlign = "center";
                        ctx.textBaseline = "middle";
                        ctx.fillText("EXIT", cx, iy + ih * 0.8);
                    } else {
                        drawDoor(ctx, cx, cy, iw * 0.46, ih * 0.62);
                    }
                    continue;
                }

                const shopIdx = DungeonRules.shopAt(level, col, row);
                if (shopIdx >= 0) {
                    const soldOut = isShopSoldOut(level, state, shopIdx);
                    ctx.fillStyle = soldOut ? THEME.shopSoldOut : THEME.shop;
                    ctx.fillRect(ix, iy, iw, ih);
                    if (col === state.x && row === state.y) continue;
                    const cx = ix + iw * 0.5;
                    const cy = iy + ih * 0.5;
                    if (size >= 48) {
                        drawShop(ctx, cx, iy + ih * 0.39, iw * 0.54, soldOut);
                        ctx.font = "700 10px " + FONT_FAMILY;
                        ctx.fillStyle = soldOut ? THEME.shopTextDim : THEME.shopText;
                        ctx.textAlign = "center";
                        ctx.textBaseline = "middle";
                        ctx.fillText("SHOP", cx, iy + ih * 0.81);
                    } else if (size >= 12) {
                        drawShop(ctx, cx, cy, iw * 0.72, soldOut);
                    } else {
                        ctx.fillStyle = soldOut ? THEME.shopAwningDim : THEME.shopAwning;
                        ctx.fillRect(ix, iy, iw, Math.max(2, ih * 0.32));
                    }
                    continue;
                }

                const env = level.env[idx] || 0;
                ctx.fillStyle = env < 0 ? THEME.hazard : env > 0 ? THEME.spring : THEME.floor;
                ctx.fillRect(ix, iy, iw, ih);

                if (col === state.x && row === state.y) continue;
                const visited = state.visited[idx] === 1;
                const enc = level.enc[idx] || 0;
                const gold = level.gold[idx] || 0;
                if (size >= 32) {
                    drawChips(ctx, ix, iy, iw, ih, env, enc, gold, visited, size, showAllCosts);
                } else {
                    drawCompactValue(ctx, ix, iy, iw, ih, enc, gold, visited, size);
                }
            }
        }

        // Optional trail (watch mode)
        if (opts && opts.trail && opts.trail.length > 1) {
            const trail = opts.trail;
            ctx.save();
            ctx.lineCap = "round";
            ctx.lineJoin = "round";
            for (let i = 1; i < trail.length; i++) {
                const a = trail[i - 1];
                const b = trail[i];
                const t = i / (trail.length - 1);
                ctx.strokeStyle = opts.trailColor || THEME.trailAgent;
                ctx.globalAlpha = 0.14 + 0.52 * t;
                ctx.lineWidth = Math.max(1.5, size * 0.1);
                ctx.beginPath();
                ctx.moveTo(ox + (a.x + 0.5) * size, oy + (a.y + 0.5) * size);
                ctx.lineTo(ox + (b.x + 0.5) * size, oy + (b.y + 0.5) * size);
                ctx.stroke();
            }
            ctx.restore();
        }

        // Optional target marker (agent current decision destination)
        if (opts && opts.target) {
            const tx = ox + (opts.target.x + 0.5) * size;
            const ty = oy + (opts.target.y + 0.5) * size;
            const px = ox + (state.x + 0.5) * size;
            const py = oy + (state.y + 0.5) * size;
            ctx.save();
            ctx.strokeStyle = THEME.targetRing;
            ctx.lineWidth = Math.max(1.5, size * 0.06);
            ctx.setLineDash([4, 4]);
            ctx.globalAlpha = 0.72;
            if (opts.target.x !== state.x || opts.target.y !== state.y) {
                ctx.beginPath();
                ctx.moveTo(px, py);
                ctx.lineTo(tx, ty);
                ctx.stroke();
            }
            ctx.setLineDash([]);
            ctx.globalAlpha = 0.92;
            ctx.beginPath();
            ctx.arc(tx, ty, Math.max(5, size * 0.36), 0, Math.PI * 2);
            ctx.stroke();
            const r = Math.max(3, size * 0.14);
            ctx.fillStyle = THEME.targetRing;
            ctx.beginPath();
            ctx.moveTo(tx, ty - r);
            ctx.lineTo(tx + r, ty);
            ctx.lineTo(tx, ty + r);
            ctx.lineTo(tx - r, ty);
            ctx.closePath();
            ctx.fill();
            ctx.restore();
        }

        // Pass 2: all-costs overlay when zoomed to 64 px
        if (showAllCosts) {
            ctx.font = "700 10px " + FONT_FAMILY;
            for (let row = minRow; row <= maxRow; row++) {
                for (let col = minCol; col <= maxCol; col++) {
                    if (level.tiles[row * level.width + col] !== 2) continue;
                    if (edgeHasPill(col, row, state.x, state.y, hovered, size)) continue;
                    const x = ox + col * size;
                    const y = oy + row * size;
                    const cx = x + (size - 1) * 0.5;
                    const cy = y + (size - 1) * 0.5;
                    for (let d = 0; d < 4; d++) {
                        const cost = levelCost(level, col, row, d);
                        if (cost < 0) continue;
                        if (edgeHasPill(col + DIR_DX[d], row + DIR_DY[d], state.x, state.y, hovered, size)) {
                            continue;
                        }
                        let lx = cx;
                        let ly = cy;
                        if (d === 0) ly = y + 8;
                        else if (d === 1) ly = y + size - 9;
                        else if (d === 2) lx = x + 7;
                        else lx = x + size - 8;
                        drawOutlinedText(ctx, String(cost), lx, ly, THEME.allCostsText, "center");
                    }
                }
            }
        }

        // Pass 3: adventurer
        drawAdventurer(
            ctx,
            ox + state.x * size + (size - 1) * 0.5,
            oy + state.y * size + (size - 1) * 0.5,
            size
        );

        // Pass 4: one-way arrows
        for (let row = minRow; row <= maxRow; row++) {
            for (let col = minCol; col <= maxCol; col++) {
                if (level.tiles[row * level.width + col] !== 2) continue;
                const rx = ox + col * size;
                const ry = oy + row * size;
                for (let d = 0; d < 4; d++) {
                    const cost = levelCost(level, col, row, d);
                    if (cost < 0) continue;
                    const nx = col + DIR_DX[d];
                    const ny = row + DIR_DY[d];
                    if (levelCost(level, nx, ny, OPPOSITE[d]) < 0) {
                        drawOneWayArrow(ctx, rx, ry, size, d, size >= 24 ? size * 0.34 : 0);
                    }
                }
            }
        }

        // Pass 5: hover outline
        if (hovered && hovered.x >= 0 && hovered.x < level.width && hovered.y >= 0 && hovered.y < level.height) {
            if (level.tiles[hovered.y * level.width + hovered.x] === 2) {
                ctx.strokeStyle = THEME.hoverOutline;
                ctx.lineWidth = size >= 24 ? 2 : 1;
                ctx.strokeRect(
                    ox + hovered.x * size + (size >= 24 ? 1 : 0.5),
                    oy + hovered.y * size + (size >= 24 ? 1 : 0.5),
                    size - (size >= 24 ? 3 : 2),
                    size - (size >= 24 ? 3 : 2)
                );
            }
        }

        // Pass 6: edge cost pills (play mode or when hovered)
        if (size >= 24 && (!opts || opts.showPills !== false)) {
            if (hovered && (hovered.x !== state.x || hovered.y !== state.y)) {
                drawPillsForTile(ctx, level, xf, hovered.x, hovered.y, false);
            }
            drawPillsForTile(ctx, level, xf, state.x, state.y, true);
        }

        return { xf, viewW: w, viewH: h };
    }

    function drawPillsForTile(ctx, level, xf, tx, ty, bright) {
        if (tx < 0 || tx >= level.width || ty < 0 || ty >= level.height) return;
        if (level.tiles[ty * level.width + tx] !== 2) return;
        const size = xf.size;
        const x = xf.originX + tx * size;
        const y = xf.originY + ty * size;
        const cx = x + size * 0.5;
        const cy = y + size * 0.5;
        for (let d = 0; d < 4; d++) {
            const cost = levelCost(level, tx, ty, d);
            if (cost < 0) continue;
            let px = cx;
            let py = cy;
            if (d === 0) py = y;
            else if (d === 1) py = y + size;
            else if (d === 2) px = x;
            else px = x + size;
            drawCostPill(ctx, px, py, cost, size, bright);
        }
    }

    function drawMinimap(canvas, level, state, cam, viewW, viewH) {
        if (!canvas || !level || !state) return;
        const maxW = 248;
        const maxH = 180;
        let scale = Math.min(maxW / Math.max(1, level.width), maxH / Math.max(1, level.height));
        if (scale >= 1) scale = Math.floor(scale);
        const cssW = Math.max(1, Math.floor(level.width * scale));
        const cssH = Math.max(1, Math.floor(level.height * scale));
        const dpr = Math.min(window.devicePixelRatio || 1, 3);
        canvas.style.width = cssW + "px";
        canvas.style.height = cssH + "px";
        if (canvas.width !== Math.round(cssW * dpr) || canvas.height !== Math.round(cssH * dpr)) {
            canvas.width = Math.round(cssW * dpr);
            canvas.height = Math.round(cssH * dpr);
        }
        const ctx = canvas.getContext("2d");
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        ctx.fillStyle = THEME.minimapBg;
        ctx.fillRect(0, 0, cssW, cssH);

        const sx = cssW / Math.max(1, level.width);
        const sy = cssH / Math.max(1, level.height);
        const pw = Math.max(1, sx);
        const ph = Math.max(1, sy);
        const exitX = level.exit[0];
        const exitY = level.exit[1];

        for (let r = 0; r < level.height; r++) {
            for (let c = 0; c < level.width; c++) {
                const idx = r * level.width + c;
                const tile = level.tiles[idx];
                if (tile === 0) continue;
                const px = c * sx;
                const py = r * sy;
                if (tile === 1) {
                    ctx.fillStyle = THEME.minimapWall;
                    ctx.fillRect(px, py, pw, ph);
                    continue;
                }
                if (c === exitX && r === exitY) {
                    ctx.fillStyle = THEME.exit;
                    ctx.fillRect(px, py, pw, ph);
                    continue;
                }
                const env = level.env[idx] || 0;
                ctx.fillStyle = env < 0 ? THEME.hazard : env > 0 ? THEME.spring : THEME.minimapFloor;
                ctx.fillRect(px, py, pw, ph);
                if (!state.visited[idx]) {
                    if ((level.enc[idx] || 0) < 0) {
                        ctx.fillStyle = THEME.monsterIcon;
                        ctx.fillRect(px, py, pw, ph);
                    } else if ((level.gold[idx] || 0) > 0) {
                        ctx.fillStyle = THEME.goldIcon;
                        ctx.fillRect(px, py, pw, ph);
                    }
                }
            }
        }

        if (level.shops) {
            for (let i = 0; i < level.shops.length; i++) {
                const sh = level.shops[i];
                const side = Math.max(6, sx);
                const cx = (sh.x + 0.5) * sx;
                const cy = (sh.y + 0.5) * sy;
                ctx.fillStyle = THEME.minimapBg;
                ctx.fillRect(cx - side * 0.5 - 1, cy - side * 0.5 - 1, side + 2, side + 2);
                ctx.fillStyle = isShopSoldOut(level, state, i) ? THEME.shopSoldOut : THEME.shopMinimap;
                ctx.fillRect(cx - side * 0.5, cy - side * 0.5, side, side);
            }
        }

        const pcx = (state.x + 0.5) * sx;
        const pcy = (state.y + 0.5) * sy;
        ctx.fillStyle = THEME.playerOutline;
        ctx.beginPath();
        ctx.arc(pcx, pcy, Math.max(2.5, sx * 0.9), 0, Math.PI * 2);
        ctx.fill();
        ctx.fillStyle = THEME.playerFill;
        ctx.beginPath();
        ctx.arc(pcx, pcy, Math.max(1.6, sx * 0.6), 0, Math.PI * 2);
        ctx.fill();

        if (viewW > 0 && viewH > 0) {
            const xf = computeCamera(cam, viewW, viewH, level);
            const vx1 = clamp(-xf.originX / xf.size, 0, level.width);
            const vy1 = clamp(-xf.originY / xf.size, 0, level.height);
            const vx2 = clamp((viewW - xf.originX) / xf.size, 0, level.width);
            const vy2 = clamp((viewH - xf.originY) / xf.size, 0, level.height);
            ctx.strokeStyle = THEME.minimapView;
            ctx.lineWidth = 1;
            ctx.strokeRect(
                vx1 * sx + 0.5,
                vy1 * sy + 0.5,
                Math.max(2, (vx2 - vx1) * sx - 1),
                Math.max(2, (vy2 - vy1) * sy - 1)
            );
        }
    }

    // ---- Controller state ----

    let root = null;
    let dom = null;
    let resizeObserver = null;
    let destroyed = false;

    let mode = "play"; // "play" | "watch"
    let settings = null;
    let settingsKey = "";
    let lastNonce = undefined;
    let lookahead = false;
    let level = null;
    let loadSeq = 0;
    let errorMsg = "";

    // Human play state
    let humanState = null;
    let humanActions = [];
    let humanLastMove = null;
    let humanServerStatus = null; // null | "checking" | "done" | "error"
    let humanServerScore = null;
    let playRunSeq = 0;
    let playCam = { zoomIndex: 2, overview: false, cx: 0.5, cy: 0.5, showAllCosts: false };
    let needsInitialPlayFit = false;
    let hoveredTile = null;
    let hoverPx = { x: 0, y: 0 };
    let lastPlayTransform = null;

    // Input repeat state
    let heldDir = -1;
    let heldKey = null;
    let repeatTimer = null;
    let repeatInterval = null;

    // Drag / tap tracking
    let mapDrag = null;
    let minimapDragging = false;

    // Per-dungeon caches
    const bestHumanScores = new Map(); // dungeonKey -> number
    const hasFinishedHuman = new Map(); // dungeonKey -> bool
    const greedyCache = new Map(); // dungeonKey -> { actions, score, timeline }
    const agentRuns = new Map(); // dungeonKey -> { quick: runObj, lookahead: runObj }

    // Active server agent job
    let activeJob = null; // { job, dungeonKey, modeKey, seq, pollTimer, inFlight }
    let agentSeq = 0;

    // Watch state
    let watchZoomIndex = 2;
    let watchNeedsInitialFit = false;
    let watchPlaying = false;
    let watchClock = 0;
    let watchSpeed = 6;
    let watchRafId = null;
    let watchLastFrameTs = 0;
    let watchAutoStartedForKey = "";

    // Render coalescing
    let dirty = true;
    let renderRafId = null;

    function getOrInitAgentRun(dKey, modeKey) {
        let bucket = agentRuns.get(dKey);
        if (!bucket) {
            bucket = { quick: null, lookahead: null };
            agentRuns.set(dKey, bucket);
        }
        return bucket[modeKey];
    }

    function setAgentRun(dKey, modeKey, runObj) {
        let bucket = agentRuns.get(dKey);
        if (!bucket) {
            bucket = { quick: null, lookahead: null };
            agentRuns.set(dKey, bucket);
        }
        bucket[modeKey] = runObj;
    }

    function currentModeKey() {
        return lookahead ? "lookahead" : "quick";
    }

    function scheduleRender() {
        dirty = true;
        if (destroyed || renderRafId !== null) return;
        renderRafId = requestAnimationFrame(() => {
            renderRafId = null;
            if (destroyed || !dirty) return;
            dirty = false;
            ensureDom();
            if (!dom) return;
            renderFrame();
        });
    }

    function stopKeyRepeat() {
        heldDir = -1;
        heldKey = null;
        if (repeatTimer !== null) {
            clearTimeout(repeatTimer);
            repeatTimer = null;
        }
        if (repeatInterval !== null) {
            clearInterval(repeatInterval);
            repeatInterval = null;
        }
    }

    function startKeyRepeat(dir, keyLabel) {
        stopKeyRepeat();
        heldDir = dir;
        heldKey = keyLabel;
        performMove(dir);
        repeatTimer = setTimeout(() => {
            repeatTimer = null;
            if (heldDir !== dir || mode !== "play") {
                stopKeyRepeat();
                return;
            }
            repeatInterval = setInterval(() => {
                if (heldDir !== dir || mode !== "play" || !humanState || humanState.status !== 0) {
                    stopKeyRepeat();
                    return;
                }
                performMove(dir);
            }, REPEAT_INTERVAL_MS);
        }, REPEAT_DELAY_MS);
    }

    function setError(msg) {
        errorMsg = msg || "";
        if (dom && dom.errorLine) {
            if (errorMsg) {
                dom.errorLine.textContent = errorMsg;
                dom.errorLine.hidden = false;
            } else {
                dom.errorLine.textContent = "";
                dom.errorLine.hidden = true;
            }
        }
    }

    function stopActiveJob() {
        if (!activeJob) return;
        const old = activeJob;
        activeJob = null;
        agentSeq += 1;
        if (old.pollTimer !== null) {
            clearTimeout(old.pollTimer);
            old.pollTimer = null;
        }
        const bucket = agentRuns.get(old.dungeonKey);
        if (bucket && bucket[old.modeKey] && !bucket[old.modeKey].done && !bucket[old.modeKey].error) {
            bucket[old.modeKey] = null;
        }
        if (old.job && server && typeof server.stop_agent === "function") {
            try {
                Promise.resolve(server.stop_agent({ job: old.job })).catch(() => {});
            } catch (_) {
                // ignore stop errors
            }
        }
    }

    function stopWatchLoop() {
        watchPlaying = false;
        if (watchRafId !== null) {
            cancelAnimationFrame(watchRafId);
            watchRafId = null;
        }
        watchLastFrameTs = 0;
    }

    function toggleWatchPlay() {
        if (watchPlaying) {
            stopWatchLoop();
        } else {
            const run = getOrInitAgentRun(settingsKey, currentModeKey());
            const greedy = greedyCache.get(settingsKey);
            const maxClock = Math.max(
                run && run.timeline ? run.timeline.totalSpent : 0,
                greedy && greedy.timeline ? greedy.timeline.totalSpent : 0
            );
            if (watchClock >= maxClock && run && run.done) watchClock = 0;
            watchPlaying = true;
            ensureWatchLoop();
        }
        scheduleRender();
    }

    // Starts playback once per dungeon and agent setting, as soon as there is something to show.
    function autoPlayWatch() {
        if (mode !== "watch") return;
        const run = getOrInitAgentRun(settingsKey, currentModeKey());
        const key = settingsKey + ":" + currentModeKey();
        if (!run || !run.timeline || run.timeline.actionsApplied === 0) return;
        if (watchAutoStartedForKey === key) return;
        watchAutoStartedForKey = key;
        watchPlaying = true;
        ensureWatchLoop();
    }

    function ensureWatchLoop() {
        if (!watchPlaying || mode !== "watch" || destroyed) return;
        if (watchRafId !== null) return;
        watchLastFrameTs = performance.now();
        const tick = (now) => {
            watchRafId = null;
            if (!watchPlaying || mode !== "watch" || destroyed) return;
            const dt = Math.min(0.2, Math.max(0, (now - watchLastFrameTs) / 1000));
            watchLastFrameTs = now;

            const run = getOrInitAgentRun(settingsKey, currentModeKey());
            const greedy = greedyCache.get(settingsKey);
            const agentMax = run && run.timeline ? run.timeline.totalSpent : 0;
            const greedyMax = greedy && greedy.timeline ? greedy.timeline.totalSpent : 0;
            const maxKnown = Math.max(agentMax, greedyMax);
            const agentDone = !!(run && (run.done || run.error));

            const nextClock = watchClock + dt * watchSpeed;
            if (!agentDone && run && run.timeline && nextClock >= agentMax) {
                watchClock = agentMax;
            } else if (nextClock >= maxKnown) {
                watchClock = maxKnown;
                if (agentDone) {
                    watchPlaying = false;
                    scheduleRender();
                    return;
                }
            } else {
                watchClock = nextClock;
            }
            scheduleRender();
            watchRafId = requestAnimationFrame(tick);
        };
        watchRafId = requestAnimationFrame(tick);
    }

    function startAgentJob(dKey, sObj, useLookahead, autoPlay) {
        const modeKey = useLookahead ? "lookahead" : "quick";
        const existing = getOrInitAgentRun(dKey, modeKey);
        if (existing && existing.done && !existing.error) {
            if (autoPlay) autoPlayWatch();
            scheduleRender();
            return;
        }
        if (activeJob && activeJob.dungeonKey === dKey && activeJob.modeKey === modeKey) {
            return;
        }
        stopActiveJob();
        if (mode === "watch" && modeKey === currentModeKey()) {
            setError("");
        }

        if (!server || typeof server.start_agent !== "function") {
            setError("Agent server function is unavailable.");
            return;
        }

        const seq = ++agentSeq;
        const runObj = {
            modeKey,
            actualMode: modeKey,
            lookahead: useLookahead,
            actions: [],
            decisionEnds: [],
            timeline: level && dKey === settingsKey ? createTimeline(level) : null,
            done: false,
            queued: false,
            score: null,
            error: null,
            note: null,
            started: true,
        };
        setAgentRun(dKey, modeKey, runObj);
        const jobState = {
            job: null,
            dungeonKey: dKey,
            modeKey,
            seq,
            pollTimer: null,
            inFlight: false,
            autoPlay,
        };
        activeJob = jobState;
        scheduleRender();

        Promise.resolve(server.start_agent({ settings: sObj, lookahead: useLookahead }))
            .then((res) => {
                if (destroyed || seq !== agentSeq || dKey !== settingsKey) {
                    if (res && res.job && server && typeof server.stop_agent === "function") {
                        Promise.resolve(server.stop_agent({ job: res.job })).catch(() => {});
                    }
                    return;
                }
                if (!res || res.error || !res.job) {
                    runObj.error = (res && res.error) || "Could not start agent run.";
                    runObj.done = true;
                    if (activeJob && activeJob.seq === seq) activeJob = null;
                    if (mode === "watch" && modeKey === currentModeKey()) setError(runObj.error);
                    scheduleRender();
                    return;
                }
                if (typeof res.note === "string" && res.note) {
                    runObj.note = res.note;
                    runObj.actualMode = "quick";
                }
                jobState.job = res.job;
                if (res.event && typeof trigger === "function") {
                    try {
                        trigger("submit", { job: res.job });
                    } catch (_) {
                        // ignore trigger errors in standalone harnesses
                    }
                }
                scheduleNextPoll(jobState, 0);
            })
            .catch((err) => {
                if (destroyed || seq !== agentSeq || dKey !== settingsKey) return;
                runObj.error = "Agent start failed: " + (err && err.message ? err.message : String(err));
                runObj.done = true;
                if (activeJob && activeJob.seq === seq) activeJob = null;
                if (mode === "watch" && modeKey === currentModeKey()) setError(runObj.error);
                scheduleRender();
            });
    }

    function scheduleNextPoll(jobState, delayMs) {
        if (destroyed || !activeJob || activeJob.seq !== jobState.seq) return;
        if (jobState.pollTimer !== null) clearTimeout(jobState.pollTimer);
        jobState.pollTimer = setTimeout(() => {
            jobState.pollTimer = null;
            runPoll(jobState);
        }, delayMs);
    }

    function runPoll(jobState) {
        if (destroyed || !activeJob || activeJob.seq !== jobState.seq || !jobState.job) return;
        if (jobState.inFlight) return;
        const runObj = getOrInitAgentRun(jobState.dungeonKey, jobState.modeKey);
        if (!runObj) return;
        jobState.inFlight = true;

        Promise.resolve(server.poll_agent({ job: jobState.job, from: runObj.actions.length }))
            .then((res) => {
                jobState.inFlight = false;
                if (destroyed || !activeJob || activeJob.seq !== jobState.seq) return;
                if (!res) {
                    scheduleNextPoll(jobState, POLL_INTERVAL_MS);
                    return;
                }
                if (res.error) {
                    runObj.error = String(res.error);
                    runObj.done = true;
                    runObj.queued = false;
                    activeJob = null;
                    if (mode === "watch" && jobState.modeKey === currentModeKey()) {
                        setError(runObj.error);
                    }
                    scheduleRender();
                    return;
                }

                runObj.queued = !!res.queued;
                if (Array.isArray(res.decisionEnds)) {
                    runObj.decisionEnds = res.decisionEnds.slice();
                }
                const prevLen = runObj.actions.length;
                if (Array.isArray(res.actions) && res.actions.length > 0) {
                    for (let i = 0; i < res.actions.length; i++) {
                        runObj.actions.push(res.actions[i]);
                    }
                    if (!runObj.timeline && level && jobState.dungeonKey === settingsKey) {
                        runObj.timeline = createTimeline(level);
                        appendTimeline(runObj.timeline, level, runObj.actions, 0);
                    } else if (runObj.timeline && level && jobState.dungeonKey === settingsKey) {
                        appendTimeline(runObj.timeline, level, runObj.actions, prevLen);
                    }
                    autoPlayWatch();
                }

                if (res.done) {
                    runObj.done = true;
                    runObj.queued = false;
                    if (typeof res.score === "number") {
                        runObj.score = res.score;
                    } else if (runObj.timeline) {
                        const last = runObj.timeline.states[runObj.timeline.states.length - 1];
                        runObj.score = DungeonRules.score(level, last);
                    }
                    activeJob = null;
                    scheduleRender();
                    return;
                }

                scheduleRender();
                scheduleNextPoll(jobState, POLL_INTERVAL_MS);
            })
            .catch((err) => {
                jobState.inFlight = false;
                if (destroyed || !activeJob || activeJob.seq !== jobState.seq) return;
                runObj.error = "Agent poll failed: " + (err && err.message ? err.message : String(err));
                runObj.done = true;
                activeJob = null;
                if (mode === "watch" && jobState.modeKey === currentModeKey()) {
                    setError(runObj.error);
                }
                scheduleRender();
            });
    }

    function resetHumanRun() {
        stopKeyRepeat();
        playRunSeq += 1;
        humanActions = [];
        humanLastMove = null;
        humanServerStatus = null;
        humanServerScore = null;
        hoveredTile = null;
        if (level) {
            humanState = DungeonRules.initialState(level);
            playCam.cx = humanState.x + 0.5;
            playCam.cy = humanState.y + 0.5;
        } else {
            humanState = null;
        }
        scheduleRender();
    }

    function handleHumanFinished() {
        stopKeyRepeat();
        const myLoadSeq = loadSeq;
        const myRunSeq = playRunSeq;
        const dKey = settingsKey;
        const sObj = settings;
        const actionsCopy = humanActions.slice();
        humanServerStatus = "checking";
        humanServerScore = null;
        scheduleRender();

        if (!server || typeof server.finish_run !== "function") {
            humanServerStatus = "done";
            const localScore = DungeonRules.score(level, humanState);
            humanServerScore = localScore;
            hasFinishedHuman.set(dKey, true);
            const prev = bestHumanScores.get(dKey);
            if (prev === undefined || localScore > prev) bestHumanScores.set(dKey, localScore);
            scheduleRender();
            return;
        }

        Promise.resolve(server.finish_run({ settings: sObj, actions: actionsCopy }))
            .then((res) => {
                if (destroyed || myLoadSeq !== loadSeq || myRunSeq !== playRunSeq) return;
                if (!res || res.error) {
                    humanServerStatus = "error";
                    setError((res && res.error) || "Could not verify finished run.");
                    scheduleRender();
                    return;
                }
                if (!res.valid) {
                    humanServerStatus = "error";
                    setError("Run could not be verified by the server.");
                    scheduleRender();
                    return;
                }
                humanServerStatus = "done";
                humanServerScore = res.score;
                hasFinishedHuman.set(dKey, true);
                const prev = bestHumanScores.get(dKey);
                if (prev === undefined || res.score > prev) bestHumanScores.set(dKey, res.score);

                // Start a quick agent run if none is known for this dungeon.
                const hasQuick = getOrInitAgentRun(dKey, "quick");
                const hasLook = getOrInitAgentRun(dKey, "lookahead");
                if (!hasQuick && !hasLook) {
                    startAgentJob(dKey, sObj, false, false);
                }
                scheduleRender();
            })
            .catch((err) => {
                if (destroyed || myLoadSeq !== loadSeq || myRunSeq !== playRunSeq) return;
                humanServerStatus = "error";
                setError("Could not submit run: " + (err && err.message ? err.message : String(err)));
                scheduleRender();
            });
    }

    function performMove(dir) {
        if (!level || !humanState || humanState.status !== 0) return;
        const prevTime = humanState.timeLeft;
        const prevHealth = humanState.health;
        const prevGold = humanState.gold;
        if (!DungeonRules.step(level, humanState, dir)) return;
        humanActions.push(dir);
        humanLastMove = {
            bought: false,
            timeSpent: prevTime - humanState.timeLeft,
            healthDelta: humanState.health - prevHealth,
            goldGained: humanState.gold - prevGold,
        };
        playCam.cx = humanState.x + 0.5;
        playCam.cy = humanState.y + 0.5;
        if (humanState.status !== 0) {
            handleHumanFinished();
        }
        scheduleRender();
    }

    function performPurchase(item) {
        if (!level || !humanState || humanState.status !== 0) return;
        const shopIdx = DungeonRules.shopAt(level, humanState.x, humanState.y);
        if (shopIdx < 0) return;
        const price = DungeonRules.nextPrice(level, humanState, shopIdx, item);
        const amount = level.shops[shopIdx].offers[item].amount;
        if (!DungeonRules.buy(level, humanState, item)) return;
        humanActions.push(item === 0 ? 4 : 5);
        humanLastMove = {
            bought: true,
            item,
            amount,
            goldSpent: price,
        };
        scheduleRender();
    }

    function zoomCamera(cam, delta, targetPos) {
        if (!level) return;
        const currentSize =
            cam.overview && dom && dom.playCanvasWrap && mode === "play"
                ? computeOverviewTileSize(dom.playCanvasWrap.clientWidth || 640, dom.playCanvasWrap.clientHeight || 620, level.width, level.height)
                : ZOOM_LEVELS[cam.zoomIndex];
        if (cam.overview) {
            cam.overview = false;
            if (delta > 0) {
                cam.zoomIndex = ZOOM_LEVELS.length - 1;
                for (let i = 0; i < ZOOM_LEVELS.length; i++) {
                    if (ZOOM_LEVELS[i] > currentSize) {
                        cam.zoomIndex = i;
                        break;
                    }
                }
            } else {
                cam.zoomIndex = 0;
                for (let i = ZOOM_LEVELS.length - 1; i >= 0; i--) {
                    if (ZOOM_LEVELS[i] < currentSize) {
                        cam.zoomIndex = i;
                        break;
                    }
                }
            }
        } else if (delta > 0) {
            cam.zoomIndex = Math.min(cam.zoomIndex + 1, ZOOM_LEVELS.length - 1);
        } else {
            cam.zoomIndex = Math.max(cam.zoomIndex - 1, 0);
        }
        if (targetPos) {
            cam.cx = targetPos.x + 0.5;
            cam.cy = targetPos.y + 0.5;
        }
        scheduleRender();
    }

    function setMode(nextMode) {
        if (nextMode !== "play" && nextMode !== "watch") return;
        if (mode === nextMode) return;
        stopKeyRepeat();
        mode = nextMode;
        if (dom && dom.root) {
            dom.root.setAttribute("data-mode", mode);
        }
        if (mode === "play") {
            stopWatchLoop();
        } else {
            hoveredTile = null;
            watchNeedsInitialFit = true;
            if (level && settings) {
                const run = getOrInitAgentRun(settingsKey, currentModeKey());
                if (!run || run.error) {
                    watchClock = 0;
                    watchAutoStartedForKey = "";
                    startAgentJob(settingsKey, settings, lookahead, true);
                } else {
                    autoPlayWatch();
                }
            }
        }
        scheduleRender();
    }

    function loadLevel(nextSettings) {
        const seq = ++loadSeq;
        stopActiveJob();
        stopWatchLoop();
        stopKeyRepeat();
        setError("");

        settings = nextSettings;
        settingsKey = JSON.stringify({
            size: nextSettings.size,
            danger: nextSettings.danger,
            time: nextSettings.time,
            shops: !!nextSettings.shops,
            seed: String(nextSettings.seed),
        });
        watchClock = 0;
        watchAutoStartedForKey = "";

        if (dom && dom.dungeonMeta) {
            dom.dungeonMeta.textContent = "Loading dungeon...";
        }

        if (!server || typeof server.load_level !== "function") {
            setError("Server function load_level is unavailable.");
            return;
        }

        Promise.resolve(server.load_level(nextSettings))
            .then((res) => {
                if (destroyed || seq !== loadSeq) return;
                if (!res || res.error || !res.level) {
                    setError((res && res.error) || "Could not load dungeon.");
                    return;
                }
                settings = res.settings || nextSettings;
                settingsKey = JSON.stringify({
                    size: settings.size,
                    danger: settings.danger,
                    time: settings.time,
                    shops: !!settings.shops,
                    seed: String(settings.seed),
                });
                level = res.level;
                const gActions = res.greedy && Array.isArray(res.greedy.actions) ? res.greedy.actions : [];
                const gScore = res.greedy && typeof res.greedy.score === "number" ? res.greedy.score : 0;
                const gTimeline = createTimeline(level);
                appendTimeline(gTimeline, level, gActions, 0);
                greedyCache.set(settingsKey, {
                    actions: gActions,
                    score: gScore,
                    timeline: gTimeline,
                });

                playCam.showAllCosts = false;
                needsInitialPlayFit = true;
                watchNeedsInitialFit = true;
                resetHumanRun();

                if (mode === "watch") {
                    const run = getOrInitAgentRun(settingsKey, currentModeKey());
                    if (!run || run.error) {
                        startAgentJob(settingsKey, settings, lookahead, true);
                    } else {
                        autoPlayWatch();
                    }
                }
                releaseDropdownFocus();
                scheduleRender();
            })
            .catch((err) => {
                if (destroyed || seq !== loadSeq) return;
                setError("Could not load dungeon: " + (err && err.message ? err.message : String(err)));
            });
    }

    function applyIncomingValue(raw) {
        if (raw === null || raw === undefined || raw === "") return;
        let parsed = raw;
        if (typeof raw === "string") {
            try {
                parsed = JSON.parse(raw);
            } catch (_) {
                return;
            }
        }
        if (!parsed || typeof parsed !== "object" || !parsed.settings) return;
        const s = parsed.settings;
        const nextKey = JSON.stringify({
            size: s.size,
            danger: s.danger,
            time: s.time,
            shops: !!s.shops,
            seed: String(s.seed),
        });
        const nextLookahead = !!parsed.lookahead;
        const nextNonce = parsed.nonce;

        const settingsChanged = nextKey !== settingsKey;
        const lookaheadChanged = nextLookahead !== lookahead;
        const nonceChanged = nextNonce !== lastNonce;
        lookahead = nextLookahead;
        lastNonce = nextNonce;

        if (settingsChanged || (!lookaheadChanged && nonceChanged) || !level) {
            loadLevel(s);
            return;
        }
        if (lookaheadChanged && mode === "watch" && level && settings) {
            stopWatchLoop();
            watchClock = 0;
            watchAutoStartedForKey = "";
            stopActiveJob();
            const existing = getOrInitAgentRun(settingsKey, currentModeKey());
            if (!existing || !existing.done || existing.error) {
                setError("");
                startAgentJob(settingsKey, settings, lookahead, true);
            } else {
                setError("");
                autoPlayWatch();
            }
            scheduleRender();
        } else {
            scheduleRender();
        }
    }

    // ---- Rendering UI + canvases ----

    function formatLastMoveText(lm) {
        if (!lm) return "(none)";
        if (lm.bought) {
            return "Bought " + lm.amount + " " + (lm.item === 0 ? "time" : "HP") + " for " + lm.goldSpent + " gold";
        }
        let s = lm.timeSpent + " time";
        if (lm.healthDelta !== 0) s += ", " + formatSigned(lm.healthDelta) + " HP";
        if (lm.goldGained !== 0) s += ", +" + lm.goldGained + " gold";
        return s;
    }

    function updateTooltip() {
        const el = dom.playTooltip;
        if (!level || !humanState || humanState.status !== 0 || !hoveredTile) {
            el.hidden = true;
            return;
        }
        const tx = hoveredTile.x;
        const ty = hoveredTile.y;
        if (tx < 0 || tx >= level.width || ty < 0 || ty >= level.height || level.tiles[ty * level.width + tx] !== 2) {
            el.hidden = true;
            return;
        }
        const idx = ty * level.width + tx;
        const env = level.env[idx] || 0;
        const enc = level.enc[idx] || 0;
        const gold = level.gold[idx] || 0;
        const visited = humanState.visited[idx] === 1;
        const shopIdx = DungeonRules.shopAt(level, tx, ty);
        const isPlayer = tx === humanState.x && ty === humanState.y;
        const isExit = tx === level.exit[0] && ty === level.exit[1];

        const title =
            shopIdx >= 0 ? "Shop" : isPlayer ? "You are here" : isExit ? "Exit" : env < 0 ? "Hazard" : env > 0 ? "Spring" : "Floor";

        el.textContent = "";
        const titleEl = document.createElement("div");
        titleEl.className = "dungeon-tt-title";
        titleEl.textContent = title;
        el.appendChild(titleEl);

        const addLine = (text, color) => {
            const d = document.createElement("div");
            d.className = "dungeon-tt-line";
            d.textContent = text;
            if (color) d.style.color = color;
            el.appendChild(d);
        };

        if (shopIdx >= 0) {
            const offers = level.shops[shopIdx].offers;
            for (let i = 0; i < 2; i++) {
                const offer = offers[i];
                const bought = humanState.purchases[shopIdx * 2 + i] || 0;
                const left = offer.stock - bought;
                const unit = i === 0 ? "time" : "HP";
                if (left <= 0) {
                    addLine("+" + offer.amount + " " + unit + ": sold out", THEME.textMuted);
                } else {
                    const price = DungeonRules.nextPrice(level, humanState, shopIdx, i);
                    addLine("+" + offer.amount + " " + unit + ": " + price + " gold (" + left + " left)", THEME.shopText);
                }
            }
        }

        const fullOrOver = humanState.health >= level.maxHealth;
        if (!visited && enc < 0) addLine("Monster: " + formatSigned(enc) + " HP, once", THEME.monsterText);
        else if (!visited && enc > 0) {
            addLine(
                "Potion: " + formatSigned(enc) + " HP, once" + (fullOrOver ? " (no effect at full health)" : ""),
                THEME.potionText
            );
        }
        if (!visited && gold > 0) addLine("Gold: " + gold + ", once", THEME.goldText);
        if (env < 0) addLine("Hazard: " + formatSigned(env) + " HP, every entry", THEME.monsterText);
        else if (env > 0) {
            addLine(
                "Spring: " + formatSigned(env) + " HP, every entry" + (fullOrOver ? " (no effect at full health)" : ""),
                THEME.potionText
            );
        }

        const costs = document.createElement("div");
        costs.className = "dungeon-tt-costs";
        costs.textContent =
            "Leaving costs: Up " +
            formatCostWord(levelCost(level, tx, ty, 0)) +
            ", Down " +
            formatCostWord(levelCost(level, tx, ty, 1)) +
            ", Left " +
            formatCostWord(levelCost(level, tx, ty, 2)) +
            ", Right " +
            formatCostWord(levelCost(level, tx, ty, 3));
        el.appendChild(costs);

        const dx = tx - humanState.x;
        const dy = ty - humanState.y;
        let adjDir = -1;
        if (dx === 0 && dy === -1) adjDir = 0;
        else if (dx === 0 && dy === 1) adjDir = 1;
        else if (dx === -1 && dy === 0) adjDir = 2;
        else if (dx === 1 && dy === 0) adjDir = 3;
        if (adjDir >= 0) {
            const c = levelCost(level, humanState.x, humanState.y, adjDir);
            if (c >= 0) addLine("Move here: " + c + " time", THEME.moveAvailable);
            else addLine("Closed from here", THEME.statusAmber);
        }

        el.hidden = false;
        const wrapW = dom.playCanvasWrap.clientWidth || 640;
        const wrapH = dom.playCanvasWrap.clientHeight || 620;
        const tw = el.offsetWidth || 200;
        const th = el.offsetHeight || 80;
        let x = hoverPx.x + 16;
        let y = hoverPx.y + 16;
        if (x + tw + 6 > wrapW) x = hoverPx.x - tw - 12;
        if (y + th + 6 > wrapH) y = hoverPx.y - th - 12;
        x = clamp(x, 6, Math.max(6, wrapW - tw - 6));
        y = clamp(y, 6, Math.max(6, wrapH - th - 6));
        el.style.left = Math.round(x) + "px";
        el.style.top = Math.round(y) + "px";
    }

    function updateShopBar() {
        const bar = dom.shopBar;
        if (!level || !humanState || humanState.status !== 0) {
            bar.hidden = true;
            return;
        }
        const shopIdx = DungeonRules.shopAt(level, humanState.x, humanState.y);
        if (shopIdx < 0) {
            bar.hidden = true;
            return;
        }
        const offers = level.shops[shopIdx].offers;
        for (let i = 0; i < 2; i++) {
            const btn = i === 0 ? dom.shopBtn0 : dom.shopBtn1;
            const offer = offers[i];
            const bought = humanState.purchases[shopIdx * 2 + i] || 0;
            const left = offer.stock - bought;
            const price = DungeonRules.nextPrice(level, humanState, shopIdx, i);
            const enabled = DungeonRules.canBuy(level, humanState, i);
            const unit = i === 0 ? "time" : "HP";
            btn.disabled = !enabled;
            btn.textContent = "";
            const main = document.createElement("span");
            if (enabled) {
                main.textContent =
                    (i + 1) + "  +" + offer.amount + " " + unit + "  ·  " + price + " gold  (" + left + " left)";
                btn.appendChild(main);
            } else {
                main.textContent =
                    left <= 0
                        ? (i + 1) + "  +" + offer.amount + " " + unit
                        : (i + 1) + "  +" + offer.amount + " " + unit + "  ·  " + price + " gold";
                const sub = document.createElement("span");
                sub.className = "dungeon-shop-sub";
                sub.textContent = left <= 0 ? "sold out" : "need " + (price - humanState.gold) + " more gold";
                btn.appendChild(main);
                btn.appendChild(sub);
            }
        }
        bar.hidden = false;
    }

    function renderPlayView() {
        dom.playView.hidden = false;
        dom.watchView.hidden = true;

        if (level && needsInitialPlayFit) {
            const w = dom.playCanvasWrap.clientWidth;
            const h = dom.playCanvasWrap.clientHeight;
            if (w > 20 && h > 20) {
                const fit = Math.floor(Math.min(w / level.width, h / level.height));
                if (fit >= 24) {
                    playCam.overview = true;
                } else {
                    playCam.overview = false;
                    playCam.zoomIndex = 2; // 32 px
                }
                if (humanState) {
                    playCam.cx = humanState.x + 0.5;
                    playCam.cy = humanState.y + 0.5;
                }
                needsInitialPlayFit = false;
            }
        }

        const res = drawMapCanvas(dom.playCanvas, level, humanState, playCam, {
            hovered: hoveredTile,
            showAllCosts: playCam.showAllCosts,
            showPills: true,
        });
        lastPlayTransform = res;

        if (level && humanState) {
            const curTileSize = res ? res.xf.size : ZOOM_LEVELS[playCam.zoomIndex];
            dom.playZoomLabel.textContent = curTileSize + " px";
            dom.playOverview.classList.toggle("is-active", playCam.overview);
            dom.playOverview.setAttribute("aria-pressed", playCam.overview ? "true" : "false");
            dom.playCosts.classList.toggle("is-active", playCam.showAllCosts);
            dom.playCosts.setAttribute("aria-pressed", playCam.showAllCosts ? "true" : "false");

            const timeFrac = level.timeLimit > 0 ? humanState.timeLeft / level.timeLimit : 0;
            dom.playTimeNums.textContent = humanState.timeLeft + " / " + level.timeLimit;
            dom.playTimeFill.style.width = clamp(timeFrac * 100, 0, 100) + "%";
            dom.playTimeFill.style.background = barColorForFraction(timeFrac, THEME.timeHealthy);

            const hpFrac = level.maxHealth > 0 ? humanState.health / level.maxHealth : 0;
            dom.playHealthNums.textContent = humanState.health + " / " + level.maxHealth;
            dom.playHealthFill.style.width = clamp(hpFrac * 100, 0, 100) + "%";
            dom.playHealthFill.style.background = barColorForFraction(hpFrac, THEME.healthHealthy);
            if (humanState.health > level.maxHealth && humanState.health > 0) {
                const overPct = clamp(((humanState.health - level.maxHealth) / humanState.health) * 100, 4, 100);
                dom.playHealthOver.style.width = overPct + "%";
                dom.playHealthOver.hidden = false;
            } else {
                dom.playHealthOver.hidden = true;
            }

            dom.playGold.textContent = String(humanState.gold);
            dom.playLastMove.textContent = formatLastMoveText(humanLastMove);
            dom.playSeed.textContent = settings ? "Seed " + settings.seed : "Seed -";

            drawMinimap(
                dom.playMinimap,
                level,
                humanState,
                playCam,
                res ? res.viewW : 0,
                res ? res.viewH : 0
            );

            // Results table: hidden before first finished run on this dungeon
            if (hasFinishedHuman.get(settingsKey)) {
                dom.playResults.hidden = false;
                const best = bestHumanScores.get(settingsKey);
                dom.resYou.textContent = best !== undefined ? String(best) : "-";
                const greedy = greedyCache.get(settingsKey);
                dom.resGreedy.textContent = greedy ? String(greedy.score) : "-";
                const quickRun = getOrInitAgentRun(settingsKey, "quick");
                const lookRun = getOrInitAgentRun(settingsKey, "lookahead");
                const shownRun = quickRun || lookRun;
                if (!shownRun) dom.resAgent.textContent = "-";
                else if (shownRun.error) dom.resAgent.textContent = "Error";
                else if (shownRun.done && shownRun.score !== null) dom.resAgent.textContent = String(shownRun.score);
                else if (shownRun.queued) dom.resAgent.textContent = "Waiting…";
                else dom.resAgent.textContent = "Running…";
            } else {
                dom.playResults.hidden = true;
            }

            // Banner
            if (humanState.status !== 0) {
                dom.playBanner.hidden = false;
                dom.playBannerBox.classList.toggle("is-dead", humanState.status === 2);
                dom.playBannerBox.classList.toggle("is-collapsed", humanState.status === 3);
                if (humanState.status === 1) {
                    dom.bannerTitle.textContent = "ESCAPED";
                    const shownScore =
                        humanServerScore !== null ? humanServerScore : DungeonRules.score(level, humanState);
                    dom.bannerDetail.textContent = "Gold: " + humanState.gold + "   Score: " + shownScore;
                } else if (humanState.status === 2) {
                    dom.bannerTitle.textContent = "YOU DIED";
                    dom.bannerDetail.textContent = "Gold lost: " + humanState.gold;
                } else {
                    dom.bannerTitle.textContent = "OUT OF TIME";
                    dom.bannerDetail.textContent = "Gold lost: " + humanState.gold;
                }
                if (humanServerStatus === "checking") {
                    dom.bannerSub.textContent = "Checking score with server…";
                } else if (humanServerStatus === "done") {
                    dom.bannerSub.textContent = "Score verified · Press R to try again";
                } else if (humanServerStatus === "error") {
                    dom.bannerSub.textContent = "Could not verify score with server.";
                } else {
                    dom.bannerSub.textContent = "Press R to try again";
                }
            } else {
                dom.playBanner.hidden = true;
            }

            updateShopBar();
            updateTooltip();
        } else {
            dom.playBanner.hidden = true;
            dom.shopBar.hidden = true;
            dom.playTooltip.hidden = true;
        }
    }

    function computeDecisionTarget(run, stateIdx) {
        if (!run || !run.timeline || !Array.isArray(run.decisionEnds) || run.decisionEnds.length === 0) {
            return null;
        }
        for (let i = 0; i < run.decisionEnds.length; i++) {
            const endIdx = run.decisionEnds[i];
            if (endIdx > stateIdx && endIdx < run.timeline.states.length) {
                const st = run.timeline.states[endIdx];
                return { x: st.x, y: st.y };
            }
        }
        return null;
    }

    function buildTrail(tl, stateIdx) {
        if (!tl || tl.states.length === 0) return [];
        const start = Math.max(0, stateIdx - TRAIL_LENGTH);
        const out = [];
        for (let i = start; i <= stateIdx; i++) {
            const st = tl.states[i];
            out.push({ x: st.x, y: st.y });
        }
        return out;
    }

    function renderWatchView() {
        dom.playView.hidden = true;
        dom.watchView.hidden = false;

        const modeKey = currentModeKey();
        const run = getOrInitAgentRun(settingsKey, modeKey);
        const shownMode = run && run.actualMode ? run.actualMode : modeKey;
        dom.watchAgentMode.textContent = shownMode === "lookahead" ? "Look-ahead" : "Quick";
        const greedy = greedyCache.get(settingsKey);

        if (level && watchNeedsInitialFit) {
            const cw = dom.watchAgentCanvas.clientWidth;
            const ch = dom.watchAgentCanvas.clientHeight;
            if (cw > 20 && ch > 20) {
                const fit = Math.floor(Math.min(cw / level.width, ch / level.height));
                if (fit >= 24) {
                    let best = 0;
                    for (let i = 0; i < ZOOM_LEVELS.length; i++) {
                        if (ZOOM_LEVELS[i] <= fit) best = i;
                    }
                    watchZoomIndex = best;
                } else {
                    watchZoomIndex = 2; // 32 px
                }
                watchNeedsInitialFit = false;
            }
        }

        const agentTl = run ? run.timeline : null;
        const greedyTl = greedy ? greedy.timeline : null;
        const maxClock = Math.max(agentTl ? agentTl.totalSpent : 0, greedyTl ? greedyTl.totalSpent : 0);
        if (watchClock > maxClock) watchClock = maxClock;

        const aIdx = agentTl ? stateIndexAtClock(agentTl, watchClock) : 0;
        const gIdx = greedyTl ? stateIndexAtClock(greedyTl, watchClock) : 0;
        const aState = agentTl ? agentTl.states[aIdx] : level ? DungeonRules.initialState(level) : null;
        const gState = greedyTl ? greedyTl.states[gIdx] : level ? DungeonRules.initialState(level) : null;

        dom.watchSlider.max = String(maxClock);
        dom.watchSlider.value = String(Math.round(watchClock));
        dom.watchClock.textContent = Math.floor(watchClock) + " / " + maxClock + " time";
        dom.watchToggle.textContent = watchPlaying ? "Pause" : "Play";
        dom.watchZoomLabel.textContent = ZOOM_LEVELS[watchZoomIndex] + " px";

        if (level && aState) {
            const aCam = { zoomIndex: watchZoomIndex, overview: false, cx: aState.x + 0.5, cy: aState.y + 0.5 };
            drawMapCanvas(dom.watchAgentCanvas, level, aState, aCam, {
                trail: buildTrail(agentTl, aIdx),
                trailColor: THEME.trailAgent,
                target: computeDecisionTarget(run, aIdx),
                showPills: false,
            });
            dom.waTime.textContent = aState.timeLeft + " / " + level.timeLimit;
            dom.waHp.textContent = aState.health + " / " + level.maxHealth;
            dom.waGold.textContent = String(aState.gold);
            const bt = agentTl ? agentTl.boughtTime[aIdx] : 0;
            const bh = agentTl ? agentTl.boughtHealth[aIdx] : 0;
            dom.waBought.textContent = bt + bh > 0 ? (bt + bh) + " (" + bt + "T " + bh + "H)" : "0";
        }
        if (level && gState) {
            const gCam = { zoomIndex: watchZoomIndex, overview: false, cx: gState.x + 0.5, cy: gState.y + 0.5 };
            drawMapCanvas(dom.watchGreedyCanvas, level, gState, gCam, {
                trail: buildTrail(greedyTl, gIdx),
                trailColor: THEME.trailGreedy,
                showPills: false,
            });
            dom.wgTime.textContent = gState.timeLeft + " / " + level.timeLimit;
            dom.wgHp.textContent = gState.health + " / " + level.maxHealth;
            dom.wgGold.textContent = String(gState.gold);
            const bt = greedyTl ? greedyTl.boughtTime[gIdx] : 0;
            const bh = greedyTl ? greedyTl.boughtHealth[gIdx] : 0;
            dom.wgBought.textContent = bt + bh > 0 ? (bt + bh) + " (" + bt + "T " + bh + "H)" : "0";
        }

        // Status pills & corner badges
        const setPill = (el, text, cls) => {
            el.textContent = text;
            el.className = "dungeon-status-pill" + (cls ? " " + cls : "");
        };
        const waitingAtEnd =
            run && !run.done && !run.error && agentTl && watchClock >= agentTl.totalSpent;

        if (!run) {
            setPill(dom.watchAgentStatus, "Starting…", "is-thinking");
        } else if (run.error) {
            setPill(dom.watchAgentStatus, "Error", "is-dead");
        } else if (run.queued) {
            setPill(dom.watchAgentStatus, "Waiting for another run", "is-queued");
        } else if (waitingAtEnd) {
            setPill(dom.watchAgentStatus, "Thinking…", "is-thinking");
        } else if (aState && aState.status !== 0) {
            const cls = aState.status === 1 ? "is-escaped" : aState.status === 2 ? "is-dead" : "is-collapsed";
            setPill(dom.watchAgentStatus, statusName(aState.status), cls);
        } else {
            setPill(dom.watchAgentStatus, run.done ? "Playing" : "Thinking…", run.done ? "" : "is-thinking");
        }

        if (gState && gState.status !== 0) {
            const cls = gState.status === 1 ? "is-escaped" : gState.status === 2 ? "is-dead" : "is-collapsed";
            setPill(dom.watchGreedyStatus, statusName(gState.status), cls);
        } else {
            setPill(dom.watchGreedyStatus, "Playing", "");
        }

        // Keep the result a surprise until the playback has reached the end.
        const atEnd = watchClock >= maxClock;
        if (atEnd && run && run.done && !run.error && run.score !== null && greedy) {
            const aLast = agentTl ? agentTl.states[agentTl.states.length - 1] : null;
            const gLast = greedyTl ? greedyTl.states[greedyTl.states.length - 1] : null;
            dom.waFinal.hidden = false;
            dom.waFinal.textContent = "Score: " + run.score;
            dom.waFinal.className =
                "dungeon-corner-badge " +
                (aLast && aLast.status === 1 ? "is-escaped" : aLast && aLast.status === 2 ? "is-dead" : "is-collapsed");
            dom.wgFinal.hidden = false;
            dom.wgFinal.textContent = "Score: " + greedy.score;
            dom.wgFinal.className =
                "dungeon-corner-badge " +
                (gLast && gLast.status === 1 ? "is-escaped" : gLast && gLast.status === 2 ? "is-dead" : "is-collapsed");

            const aScore = run.score;
            const gScore = greedy.score;
            let cmp;
            if (gScore > 0) {
                const pct = Math.round(((aScore - gScore) / gScore) * 100);
                if (pct > 0) cmp = "Agent collected " + pct + "% more than greedy";
                else if (pct < 0) cmp = "Agent collected " + Math.abs(pct) + "% less than greedy";
                else cmp = "Agent tied greedy";
            } else if (aScore > 0) {
                cmp = "Agent escaped; greedy did not";
            } else {
                cmp = "Neither escaped";
            }
            const summaryText =
                "Final scores: agent " + aScore + ", greedy " + gScore + ". " + cmp + ".";
            dom.watchSummary.textContent = run.note ? summaryText + " " + run.note : summaryText;
        } else {
            dom.waFinal.hidden = true;
            dom.wgFinal.hidden = true;
            if (run && run.queued) {
                dom.watchSummary.textContent = run.note
                    ? run.note + " Waiting for another run…"
                    : "Waiting for another run…";
            } else if (run && run.error) {
                dom.watchSummary.textContent = run.error;
            } else if (run && !run.done) {
                dom.watchSummary.textContent = run.note ? run.note + " Thinking…" : "Thinking…";
            } else if (run && run.note) {
                dom.watchSummary.textContent = run.note;
            } else {
                dom.watchSummary.textContent = "";
            }
        }
    }

    function renderFrame() {
        dom.modePlay.classList.toggle("is-active", mode === "play");
        dom.modePlay.setAttribute("aria-pressed", mode === "play" ? "true" : "false");
        dom.modeWatch.classList.toggle("is-active", mode === "watch");
        dom.modeWatch.setAttribute("aria-pressed", mode === "watch" ? "true" : "false");
        dom.root.setAttribute("data-mode", mode);

        if (level && settings) {
            dom.dungeonMeta.textContent =
                level.width + "×" + level.height + " · " + settings.size + " · seed " + settings.seed;
        }
        setError(errorMsg);

        if (mode === "play") renderPlayView();
        else renderWatchView();
    }

    // ---- Event handlers & DOM binding ----

    function screenToPlayTile(clientX, clientY) {
        if (!lastPlayTransform || !dom) return null;
        const rect = dom.playCanvas.getBoundingClientRect();
        const lx = clientX - rect.left;
        const ly = clientY - rect.top;
        const xf = lastPlayTransform.xf;
        const tx = Math.floor((lx - xf.originX) / xf.size);
        const ty = Math.floor((ly - xf.originY) / xf.size);
        return { x: tx, y: ty, lx, ly };
    }

    function panMinimapTo(clientX, clientY) {
        if (!level || !dom || !lastPlayTransform) return;
        const rect = dom.playMinimap.getBoundingClientRect();
        const tx = clamp(((clientX - rect.left) / Math.max(1, rect.width)) * level.width, 0, level.width);
        const ty = clamp(((clientY - rect.top) / Math.max(1, rect.height)) * level.height, 0, level.height);
        playCam.cx = tx;
        playCam.cy = ty;
        clampCamera(playCam, lastPlayTransform.viewW, lastPlayTransform.viewH, level);
        scheduleRender();
    }

    // A dropdown keeps the focus after a choice, which would swallow the movement keys.
    function releaseDropdownFocus() {
        const active = document.activeElement;
        if (active && active.tagName === "INPUT" && active.getAttribute("role") === "combobox") active.blur();
    }

    function isEditableTarget(target) {
        if (!target || target === document.body) return false;
        const tag = target.tagName ? target.tagName.toLowerCase() : "";
        if (tag === "input" && target.type === "checkbox") return false;
        if (tag === "input" && (target.type === "radio" || target.type === "range")) return false;
        if (tag === "input" || tag === "textarea" || tag === "select") return true;
        if (target.isContentEditable) return true;
        return !!(target.closest && target.closest("[contenteditable='true']"));
    }

    function onKeyDown(e) {
        if (destroyed) return;
        if (!element || !element.isConnected) {
            cleanup();
            return;
        }
        if (!dom || !dom.root || dom.root.offsetParent === null) return;
        if (e.ctrlKey || e.metaKey || e.altKey || e.shiftKey) return;
        if (isEditableTarget(e.target) || isEditableTarget(document.activeElement)) return;

        if (mode === "watch") {
            const focused = e.target && e.target.closest ? e.target.closest("button, input") : null;
            if (focused && focused !== dom.watchToggle && focused.type !== "range") return;
            if (e.code === "Space" || e.key === " ") {
                if (e.repeat) return;
                e.preventDefault();
                toggleWatchPlay();
            }
            return;
        }

        // Play mode
        const key = e.key;
        if (key === "r" || key === "R") {
            e.preventDefault();
            resetHumanRun();
            return;
        }
        if (!level || !humanState || humanState.status !== 0) return;

        if (key === "1" || key === "2") {
            if (DungeonRules.shopAt(level, humanState.x, humanState.y) >= 0) {
                e.preventDefault();
                performPurchase(key === "1" ? 0 : 1);
            }
            return;
        }

        let dir = -1;
        if (key === "w" || key === "W" || key === "ArrowUp") dir = 0;
        else if (key === "s" || key === "S" || key === "ArrowDown") dir = 1;
        else if (key === "a" || key === "A" || key === "ArrowLeft") dir = 2;
        else if (key === "d" || key === "D" || key === "ArrowRight") dir = 3;
        if (dir < 0) return;

        e.preventDefault();
        if (e.repeat) return;
        startKeyRepeat(dir, key.toLowerCase());
    }

    function onKeyUp(e) {
        if (heldKey !== null && e.key.toLowerCase() === heldKey) {
            stopKeyRepeat();
        }
    }

    function onWindowBlur() {
        stopKeyRepeat();
    }

    function onVisibilityChange() {
        if (document.hidden) stopKeyRepeat();
    }

    function onWindowResize() {
        if (!element || !element.isConnected) {
            cleanup();
            return;
        }
        scheduleRender();
    }

    function ensureDom() {
        if (!element) return;
        const found = element.querySelector(".dungeon");
        if (!found) {
            dom = null;
            root = null;
            return;
        }
        if (found === root && dom) return;

        if (resizeObserver) {
            resizeObserver.disconnect();
            resizeObserver = null;
        }
        root = found;
        const q = (role) => root.querySelector('[data-role="' + role + '"]');
        dom = {
            root,
            modePlay: q("mode-play"),
            modeWatch: q("mode-watch"),
            dungeonMeta: q("dungeon-meta"),
            errorLine: q("error-line"),
            playView: q("play-view"),
            playZoomOut: q("play-zoom-out"),
            playZoomIn: q("play-zoom-in"),
            playZoomLabel: q("play-zoom-label"),
            playOverview: q("play-overview"),
            playCosts: q("play-costs"),
            playRestart: q("play-restart"),
            playCanvasWrap: q("play-canvas-wrap"),
            playCanvas: q("play-canvas"),
            playTooltip: q("play-tooltip"),
            shopBar: q("shop-bar"),
            shopBtn0: q("shop-btn-0"),
            shopBtn1: q("shop-btn-1"),
            playBanner: q("play-banner"),
            playBannerBox: q("play-banner-box"),
            bannerTitle: q("banner-title"),
            bannerDetail: q("banner-detail"),
            bannerSub: q("banner-sub"),
            bannerRestart: q("banner-restart"),
            playTimeNums: q("play-time-nums"),
            playTimeFill: q("play-time-fill"),
            playHealthNums: q("play-health-nums"),
            playHealthFill: q("play-health-fill"),
            playHealthOver: q("play-health-over"),
            playGold: q("play-gold"),
            playLastMove: q("play-last-move"),
            playMinimap: q("play-minimap"),
            playResults: q("play-results"),
            resYou: q("res-you"),
            resAgent: q("res-agent"),
            resGreedy: q("res-greedy"),
            playSeed: q("play-seed"),
            dpadUp: q("dpad-up"),
            dpadDown: q("dpad-down"),
            dpadLeft: q("dpad-left"),
            dpadRight: q("dpad-right"),
            watchView: q("watch-view"),
            watchStepBack: q("watch-step-back"),
            watchToggle: q("watch-toggle"),
            watchStepFwd: q("watch-step-fwd"),
            watchEnd: q("watch-end"),
            watchSpeed: q("watch-speed"),
            watchSlider: q("watch-slider"),
            watchClock: q("watch-clock"),
            watchZoomOut: q("watch-zoom-out"),
            watchZoomIn: q("watch-zoom-in"),
            watchZoomLabel: q("watch-zoom-label"),
            watchAgentMode: q("watch-agent-mode"),
            watchSummary: q("watch-summary"),
            watchAgentStatus: q("watch-agent-status"),
            watchGreedyStatus: q("watch-greedy-status"),
            waTime: q("wa-time"),
            waHp: q("wa-hp"),
            waGold: q("wa-gold"),
            waBought: q("wa-bought"),
            waFinal: q("wa-final"),
            wgTime: q("wg-time"),
            wgHp: q("wg-hp"),
            wgGold: q("wg-gold"),
            wgBought: q("wg-bought"),
            wgFinal: q("wg-final"),
            watchAgentCanvas: q("watch-agent-canvas"),
            watchGreedyCanvas: q("watch-greedy-canvas"),
        };

        dom.modePlay.addEventListener("click", () => setMode("play"));
        dom.modeWatch.addEventListener("click", () => setMode("watch"));
        dom.playZoomOut.addEventListener("click", () => zoomCamera(playCam, -1, humanState));
        dom.playZoomIn.addEventListener("click", () => zoomCamera(playCam, 1, humanState));
        dom.playOverview.addEventListener("click", () => {
            if (!level) return;
            playCam.overview = !playCam.overview;
            if (humanState) {
                playCam.cx = humanState.x + 0.5;
                playCam.cy = humanState.y + 0.5;
            }
            scheduleRender();
        });
        dom.playCosts.addEventListener("click", () => {
            if (!level) return;
            playCam.showAllCosts = !playCam.showAllCosts;
            if (playCam.showAllCosts) {
                playCam.overview = false;
                playCam.zoomIndex = ZOOM_LEVELS.length - 1;
                if (humanState) {
                    playCam.cx = humanState.x + 0.5;
                    playCam.cy = humanState.y + 0.5;
                }
            }
            scheduleRender();
        });
        dom.playRestart.addEventListener("click", resetHumanRun);
        dom.bannerRestart.addEventListener("click", resetHumanRun);
        dom.shopBtn0.addEventListener("click", () => performPurchase(0));
        dom.shopBtn1.addEventListener("click", () => performPurchase(1));

        // D-pad touch bindings
        const bindDpad = (btn, dir) => {
            if (!btn) return;
            btn.addEventListener("pointerdown", (e) => {
                e.preventDefault();
                startKeyRepeat(dir, null);
            });
            btn.addEventListener("pointerup", stopKeyRepeat);
            btn.addEventListener("pointercancel", stopKeyRepeat);
            btn.addEventListener("pointerleave", stopKeyRepeat);
        };
        bindDpad(dom.dpadUp, 0);
        bindDpad(dom.dpadDown, 1);
        bindDpad(dom.dpadLeft, 2);
        bindDpad(dom.dpadRight, 3);

        // Play canvas wheel, drag, tap-to-step, hover
        dom.playCanvas.addEventListener(
            "wheel",
            (e) => {
                if (!level || e.deltaY === 0) return;
                e.preventDefault();
                zoomCamera(playCam, e.deltaY < 0 ? 1 : -1, humanState);
            },
            { passive: false }
        );

        dom.playCanvas.addEventListener("pointerdown", (e) => {
            if (!level || e.button > 0) return;
            dom.playCanvas.setPointerCapture(e.pointerId);
            mapDrag = {
                id: e.pointerId,
                startX: e.clientX,
                startY: e.clientY,
                lastX: e.clientX,
                lastY: e.clientY,
                moved: false,
            };
        });
        dom.playCanvas.addEventListener("pointermove", (e) => {
            const tileInfo = screenToPlayTile(e.clientX, e.clientY);
            if (mapDrag && mapDrag.id === e.pointerId) {
                const dx = e.clientX - mapDrag.lastX;
                const dy = e.clientY - mapDrag.lastY;
                if (Math.hypot(e.clientX - mapDrag.startX, e.clientY - mapDrag.startY) >= DRAG_THRESHOLD_PX) {
                    mapDrag.moved = true;
                    dom.playCanvas.classList.add("is-dragging");
                }
                if (mapDrag.moved && level && lastPlayTransform) {
                    playCam.cx -= dx / lastPlayTransform.xf.size;
                    playCam.cy -= dy / lastPlayTransform.xf.size;
                    clampCamera(playCam, lastPlayTransform.viewW, lastPlayTransform.viewH, level);
                    hoveredTile = null;
                    scheduleRender();
                }
                mapDrag.lastX = e.clientX;
                mapDrag.lastY = e.clientY;
                return;
            }
            if (tileInfo && level && tileInfo.x >= 0 && tileInfo.x < level.width && tileInfo.y >= 0 && tileInfo.y < level.height && level.tiles[tileInfo.y * level.width + tileInfo.x] === 2) {
                hoveredTile = { x: tileInfo.x, y: tileInfo.y };
                hoverPx = { x: tileInfo.lx, y: tileInfo.ly };
            } else {
                hoveredTile = null;
            }
            scheduleRender();
        });
        const finishPlayPointer = (e) => {
            if (!mapDrag || mapDrag.id !== e.pointerId) return;
            const wasDrag = mapDrag.moved;
            mapDrag = null;
            dom.playCanvas.classList.remove("is-dragging");
            if (!wasDrag && level && humanState && humanState.status === 0) {
                const info = screenToPlayTile(e.clientX, e.clientY);
                if (info) {
                    const dx = info.x - humanState.x;
                    const dy = info.y - humanState.y;
                    if (dx === 0 && dy === -1) performMove(0);
                    else if (dx === 0 && dy === 1) performMove(1);
                    else if (dx === -1 && dy === 0) performMove(2);
                    else if (dx === 1 && dy === 0) performMove(3);
                }
            }
        };
        dom.playCanvas.addEventListener("pointerup", finishPlayPointer);
        dom.playCanvas.addEventListener("pointercancel", () => {
            mapDrag = null;
            dom.playCanvas.classList.remove("is-dragging");
        });
        dom.playCanvas.addEventListener("pointerleave", () => {
            if (!mapDrag) {
                hoveredTile = null;
                scheduleRender();
            }
        });

        // Minimap click/drag
        dom.playMinimap.addEventListener("pointerdown", (e) => {
            if (!level) return;
            minimapDragging = true;
            dom.playMinimap.setPointerCapture(e.pointerId);
            panMinimapTo(e.clientX, e.clientY);
        });
        dom.playMinimap.addEventListener("pointermove", (e) => {
            if (!minimapDragging) return;
            panMinimapTo(e.clientX, e.clientY);
        });
        dom.playMinimap.addEventListener("pointerup", () => {
            minimapDragging = false;
        });
        dom.playMinimap.addEventListener("pointercancel", () => {
            minimapDragging = false;
        });

        // Watch controls
        dom.watchToggle.addEventListener("click", toggleWatchPlay);
        dom.watchStepBack.addEventListener("click", () => {
            stopWatchLoop();
            const run = getOrInitAgentRun(settingsKey, currentModeKey());
            const greedy = greedyCache.get(settingsKey);
            watchClock = stepClockFrom([run ? run.timeline : null, greedy ? greedy.timeline : null], watchClock, -1);
            scheduleRender();
        });
        dom.watchStepFwd.addEventListener("click", () => {
            stopWatchLoop();
            const run = getOrInitAgentRun(settingsKey, currentModeKey());
            const greedy = greedyCache.get(settingsKey);
            watchClock = stepClockFrom([run ? run.timeline : null, greedy ? greedy.timeline : null], watchClock, 1);
            scheduleRender();
        });
        dom.watchEnd.addEventListener("click", () => {
            stopWatchLoop();
            const run = getOrInitAgentRun(settingsKey, currentModeKey());
            const greedy = greedyCache.get(settingsKey);
            watchClock = Math.max(
                run && run.timeline ? run.timeline.totalSpent : 0,
                greedy && greedy.timeline ? greedy.timeline.totalSpent : 0
            );
            scheduleRender();
        });
        dom.watchSpeed.addEventListener("change", () => {
            const v = parseFloat(dom.watchSpeed.value);
            if (Number.isFinite(v) && v > 0) watchSpeed = v;
        });
        dom.watchSlider.addEventListener("input", () => {
            stopWatchLoop();
            const v = parseFloat(dom.watchSlider.value);
            if (Number.isFinite(v) && v >= 0) watchClock = v;
            scheduleRender();
        });
        const onWatchWheel = (e) => {
            if (!level || e.deltaY === 0) return;
            e.preventDefault();
            watchZoomIndex = clamp(watchZoomIndex + (e.deltaY < 0 ? 1 : -1), 0, ZOOM_LEVELS.length - 1);
            scheduleRender();
        };
        dom.watchAgentCanvas.addEventListener("wheel", onWatchWheel, { passive: false });
        dom.watchGreedyCanvas.addEventListener("wheel", onWatchWheel, { passive: false });
        dom.watchZoomOut.addEventListener("click", () => {
            watchZoomIndex = Math.max(0, watchZoomIndex - 1);
            scheduleRender();
        });
        dom.watchZoomIn.addEventListener("click", () => {
            watchZoomIndex = Math.min(ZOOM_LEVELS.length - 1, watchZoomIndex + 1);
            scheduleRender();
        });

        if (typeof ResizeObserver === "function") {
            resizeObserver = new ResizeObserver(() => scheduleRender());
            resizeObserver.observe(dom.playCanvasWrap);
            resizeObserver.observe(dom.watchAgentCanvas);
            resizeObserver.observe(dom.watchGreedyCanvas);
        }
    }

    function cleanup() {
        if (destroyed) return;
        destroyed = true;
        stopKeyRepeat();
        stopWatchLoop();
        stopActiveJob();
        if (renderRafId !== null) {
            cancelAnimationFrame(renderRafId);
            renderRafId = null;
        }
        if (resizeObserver) {
            resizeObserver.disconnect();
            resizeObserver = null;
        }
        document.removeEventListener("keydown", onKeyDown);
        document.removeEventListener("keyup", onKeyUp);
        document.removeEventListener("visibilitychange", onVisibilityChange);
        window.removeEventListener("blur", onWindowBlur);
        window.removeEventListener("resize", onWindowResize);
    }

    if (element) {
        element.__dungeonCleanup = cleanup;
    }

    document.addEventListener("keydown", onKeyDown);
    document.addEventListener("keyup", onKeyUp);
    document.addEventListener("visibilitychange", onVisibilityChange);
    window.addEventListener("blur", onWindowBlur);
    window.addEventListener("resize", onWindowResize);

    ensureDom();
    if (typeof watch === "function") {
        watch("value", () => {
            ensureDom();
            applyIncomingValue(props ? props.value : null);
            scheduleRender();
        });
    }
    if (props && props.value) {
        applyIncomingValue(props.value);
    }
    scheduleRender();
})();
