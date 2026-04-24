/**
 * BattleStream worker — runs one PS battle at a time over stdin/stdout.
 *
 * stdin  (from Python): "NEW_GAME\n" | "QUIT\n" | "<choice>\n"
 * stdout (to   Python): PS protocol lines, then "END_TURN\n" (agent must act)
 *                       or "END_BATTLE\n" (game over).
 *                       Starts with "READY\n" once initialised.
 *
 * Usage: node sim_worker.js <path-to-pokemon-showdown-repo>
 */

'use strict';

const path = require('path');
const psDir = path.resolve(process.argv[2] || path.join(__dirname, '..', '..'));
const { BattleStream, getPlayerStreams } = require(path.join(psDir, 'dist', 'sim', 'battle-stream'));

// ── stdin reader ────────────────────────────────────────────────────────────

const lineQueue = [];
let pendingResolve = null;

process.stdin.setEncoding('utf8');
process.stdin.on('data', data => {
    for (const raw of data.split('\n')) {
        const line = raw.trim();
        if (!line) continue;
        if (pendingResolve) {
            const resolve = pendingResolve;
            pendingResolve = null;
            resolve(line);
        } else {
            lineQueue.push(line);
        }
    }
});

function readLine() {
    if (lineQueue.length > 0) return Promise.resolve(lineQueue.shift());
    return new Promise(resolve => { pendingResolve = resolve; });
}

// ── p2 random opponent ──────────────────────────────────────────────────────

function randomChoice(request) {
    if (!request || request.wait) return null;

    if (request.forceSwitch) {
        const alive = (request.side?.pokemon ?? [])
            .map((p, i) => ({ p, slot: i + 1 }))
            .filter(({ p, slot }) => slot > 1 && !p.condition?.endsWith(' fnt'));
        if (!alive.length) return 'default';
        return `switch ${alive[Math.floor(Math.random() * alive.length)].slot}`;
    }

    if (request.active) {
        const moves = (request.active[0]?.moves ?? [])
            .map((m, i) => ({ m, slot: i + 1 }))
            .filter(({ m }) => !m.disabled);
        if (!moves.length) return 'move 1';
        return `move ${moves[Math.floor(Math.random() * moves.length)].slot}`;
    }

    return 'default';
}

async function handleP2(stream) {
    for await (const chunk of stream) {
        const lines = chunk.split('\n');

        // Auto-recover: if PS rejected our last choice, fall back to default.
        if (lines.some(l => l.startsWith('|error|'))) {
            stream.write('default');
            continue;
        }

        const reqLine = lines.find(l => l.startsWith('|request|'));
        if (!reqLine) continue;
        try {
            const req = JSON.parse(reqLine.slice('|request|'.length));
            const choice = randomChoice(req);
            if (choice) stream.write(choice);
        } catch {
            stream.write('default');
        }
    }
}

// ── p1 (our agent) ──────────────────────────────────────────────────────────

async function handleP1(stream) {
    let awaitingValidChoice = false;   // true iff we just wrote a choice PS hasn't ack'd

    for await (const chunk of stream) {
        const lines = chunk.split('\n');

        // Forward every non-empty line to Python
        for (const line of lines) {
            if (line) process.stdout.write(line + '\n');
        }

        const isDone = lines.some(l => l.startsWith('|win|') || l.startsWith('|tie|'));
        if (isDone) {
            process.stdout.write('END_BATTLE\n');
            return;
        }

        // Auto-recover only if the error came while PS was actually waiting for
        // our choice (i.e., right after we submitted one). A stray error at any
        // other time would cause 'default' to race PS into "It's not your turn".
        const errLine = lines.find(l => l.startsWith('|error|'));
        if (errLine && awaitingValidChoice) {
            process.stderr.write(`[p1 error recovery] ${errLine}\n`);
            stream.write('default');
            // awaitingValidChoice stays true; PS will ack with a new |request|
            continue;
        }

        const reqLine = lines.find(l => l.startsWith('|request|'));
        if (reqLine) {
            try {
                const req = JSON.parse(reqLine.slice('|request|'.length));
                if (!req.wait) {
                    process.stdout.write('END_TURN\n');
                    const choice = await readLine();
                    stream.write(choice);
                    awaitingValidChoice = true;
                } else {
                    awaitingValidChoice = false;
                }
            } catch (e) {
                process.stderr.write(`[p1 parse error] ${e}\n`);
            }
        } else if (lines.some(l => l.startsWith('|turn|') || l.startsWith('|upkeep'))) {
            // Turn advanced — our previous choice was accepted.
            awaitingValidChoice = false;
        }
    }
    // stream closed without explicit winner
    process.stdout.write('END_BATTLE\n');
}

// ── main loop ───────────────────────────────────────────────────────────────

async function runBattle() {
    const stream = new BattleStream();
    const { p1: p1Stream, p2: p2Stream } = getPlayerStreams(stream);

    stream.write('>start {"formatid":"gen9randombattle"}');
    stream.write('>player p1 {"name":"p1agent"}');
    stream.write('>player p2 {"name":"p2agent"}');

    handleP2(p2Stream);          // fire-and-forget
    await handleP1(p1Stream);    // drive the agent turn-by-turn
}

async function main() {
    process.stdout.write('READY\n');
    while (true) {
        const cmd = await readLine();
        if (cmd === 'QUIT') break;
        if (cmd === 'NEW_GAME') await runBattle();
    }
}

main().catch(err => {
    process.stderr.write(`sim_worker fatal: ${err}\n`);
    process.exit(1);
});
