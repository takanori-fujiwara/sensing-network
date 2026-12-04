/*
Test plan, Part 2, item 4 (hardware) and the D1 non-functional targets:

  H4.1  Arduino -> server -> classifier works on the printed 4-node network.
  H4.2  Touch accuracy: each node touched repeatedly; target >= 95% correct.
  H4.3  No false triggers while nothing is touched.
  H4.4  Detection latency: first sensor reading showing contact -> node
        committed by the classifier/tracker (the same chain /explore uses).

Needs: the Arduino on USB, the printed network wired, and a calibration
saved by /calibrate (callibration/public/data/config.json).
Stop any running calibration server first; this script starts its own.

Run:   node --experimental-detect-module tests/hardware/touch_accuracy.mjs [touchesPerNode]
Writes docs/testing/evidence/hardware_results.json and .md
*/

import { spawn } from "node:child_process";
import { createRequire } from "node:module";
import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..", "..");
const APP = path.join(ROOT, "callibration");
const EVIDENCE = path.join(ROOT, "docs", "testing", "evidence");
mkdirSync(EVIDENCE, { recursive: true });
const { io } = createRequire(path.join(APP, "package.json"))("socket.io-client");
const { TouchClassifier, StableNodeTracker, NO_NODE } = await import(
  "../../callibration/public/js/classifier.js"
);

const PER_NODE = Number(process.argv[2]) || 10;
const TOUCH_MS = 3000;
const REST_MS = 2500;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const config = JSON.parse(readFileSync(path.join(APP, "public", "data", "config.json"), "utf8"));
const nodes = Object.keys(config).filter((k) => k !== "-1").map(Number).sort((a, b) => a - b);

// Start a fresh server (one Start only, so readings are not duplicated).
const server = spawn(process.execPath, ["app.js"], { cwd: APP });
let log = "";
server.stdout.on("data", (d) => (log += d));
server.stderr.on("data", (d) => (log += d));
const stop = () => server.kill();
process.on("exit", stop);
for (let i = 0; i < 100 && !/Using (serial|TCP)/.test(log); i++) await sleep(200);
if (!/Using serial port connection/.test(log)) {
  console.error("Server did not find the Arduino on USB:\n" + log);
  process.exit(1);
}
await sleep(1500);
const socket = io("http://localhost:8000", { transports: ["websocket"] });
await new Promise((r) => socket.on("connect", r));

const classifier = new TouchClassifier();
classifier.loadConfig(config);
const tracker = new StableNodeTracker();

// Current phase, set by the prompt loop.
let phase = { kind: "warmup" };
const trials = [];
const restCommits = [];
let readings = 0;

socket.on("data", (d) => {
  const t = performance.now();
  readings++;
  const result = classifier.push(d.capValue);
  const { node, changed } = tracker.push(result.node);
  if (phase.kind === "touch") {
    const tr = phase.trial;
    // first reading that no longer looks like "not touching"
    if (tr.contactAt === null && result.node !== NO_NODE && result.reason !== "baseline") tr.contactAt = t;
    if (changed && node !== NO_NODE && tr.detected === null) {
      tr.detected = node;
      tr.detectedAt = t;
    }
  } else if (phase.kind === "rest" && changed && node !== NO_NODE) {
    restCommits.push({ node, after: phase.after });
  }
});
socket.emit("io", { statuses: "1" });

const order = [];
for (let i = 0; i < PER_NODE; i++) for (const n of nodes) order.push(n);
for (let i = order.length - 1; i > 0; i--) {
  const j = Math.floor(Math.random() * (i + 1));
  [order[i], order[j]] = [order[j], order[i]];
}

console.log(`\nNodes from calibration: ${nodes.join(", ")}. ${order.length} touches (${PER_NODE} per node), random order.`);
console.log("For each prompt: touch the node with one fingertip and hold until 'LET GO'.\n");
phase = { kind: "rest", after: null };
await sleep(3000);

for (let i = 0; i < order.length; i++) {
  const target = order[i];
  const trial = { target, detected: null, contactAt: null, detectedAt: null };
  trials.push(trial);
  tracker.reset();
  process.stdout.write(`[${i + 1}/${order.length}]  TOUCH NODE ${target}   `);
  phase = { kind: "touch", trial };
  await sleep(TOUCH_MS);
  phase = { kind: "rest", after: target };
  const ok = trial.detected === target;
  console.log(`-> detected ${trial.detected ?? "nothing"} ${ok ? "OK" : "MISS"}   ... LET GO`);
  await sleep(REST_MS);
}

socket.close();
stop();

// ---- results
const correct = trials.filter((t) => t.detected === t.target).length;
const accuracy = correct / trials.length;
const lat = trials
  .filter((t) => t.detected === t.target && t.contactAt !== null)
  .map((t) => t.detectedAt - t.contactAt)
  .sort((a, b) => a - b);
const pct = (p) => (lat.length ? lat[Math.min(lat.length - 1, Math.floor(p * lat.length))] : null);
const perNode = nodes.map((n) => {
  const ts = trials.filter((t) => t.target === n);
  return { node: n, touches: ts.length, correct: ts.filter((t) => t.detected === n).length,
    confusedWith: ts.filter((t) => t.detected !== n).map((t) => t.detected ?? "nothing") };
});
// Rest-phase commits right after a touch can be the finger still leaving.
const falseTriggers = restCommits.filter((c) => c.node !== c.after);

const results = {
  date: new Date().toISOString(),
  touchesPerNode: PER_NODE,
  totalTouches: trials.length,
  correct,
  accuracy,
  accuracyTarget: 0.95,
  accuracyPass: accuracy >= 0.95,
  perNode,
  falseTriggersWhileResting: falseTriggers.length,
  detectionLatencyMs: { median: pct(0.5), p90: pct(0.9), max: lat.at(-1) ?? null, n: lat.length },
  latencyTargetMs: 100,
  latencyNote: "From the first sensor reading showing contact to the node being committed (classifier + tracker, the same chain /explore uses). Excludes the Arduino's own sampling time and the audio device's output delay.",
  trials,
};
writeFileSync(path.join(EVIDENCE, "hardware_results.json"), JSON.stringify(results, null, 2));

const md = [
  `# Hardware test results (${results.date})`,
  "",
  `- Touches: ${trials.length} (${PER_NODE} per node, random order)`,
  `- **Accuracy: ${(accuracy * 100).toFixed(1)}%** (${correct}/${trials.length}); target 95% -> ${results.accuracyPass ? "PASS" : "FAIL"}`,
  `- False triggers while nothing was touched: ${falseTriggers.length}`,
  `- Detection latency (contact reading -> node committed): median ${pct(0.5)?.toFixed(0)} ms, 90th pct ${pct(0.9)?.toFixed(0)} ms, max ${lat.at(-1)?.toFixed(0)} ms (n=${lat.length}); target 100 ms`,
  `- ${results.latencyNote}`,
  "",
  "| Node | Touches | Correct | Missed / confused with |",
  "|---|---|---|---|",
  ...perNode.map((p) => `| ${p.node} | ${p.touches} | ${p.correct} | ${p.confusedWith.join(", ") || "-"} |`),
].join("\n");
writeFileSync(path.join(EVIDENCE, "hardware_results.md"), md + "\n");
console.log("\n" + md + "\n\nSaved to docs/testing/evidence/hardware_results.md");
process.exit(0);
