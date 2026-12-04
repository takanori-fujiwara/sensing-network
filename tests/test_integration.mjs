/*
Test plan, Part 2, item 4: Integration Testing (software side).

  I4.1  Sensor readings -> touch classifier -> stability tracker -> audio
        engine: node interactions are translated into the right audio events.
  I4.2  The Python pipeline's sonification.json loads into the JavaScript
        audio engine, and every node plays the tone Python assigned it.

The sensor -> sound chain below is wired exactly as handleReading() in
callibration/public/js/app.js wires it (classifier.push -> tracker.push ->
engine.setTouchedNode on change). app.js itself touches the DOM, so it is
not imported here; the browser tests cover the page.

Run with:  node --test tests/test_integration.mjs
(on Node < 22 add --experimental-detect-module)

I4.2 needs the project's Python environment. It uses .venv if present, or
the interpreter named in SENSING_PYTHON, and is skipped (with the reason
printed) when neither can import sensing_network.
*/

import { test } from "node:test";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { installStubAudio } from "./audio_context_stub.mjs";

const ctx = installStubAudio({ maxChannelCount: 2 });
const { SonificationEngine } = await import("../callibration/public/js/sonification.js");
const { TouchClassifier, StableNodeTracker, NO_NODE } = await import(
  "../callibration/public/js/classifier.js"
);

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");

// Deterministic noise so the suite cannot flake.
function makeRng(seed) {
  let state = seed;
  return () => {
    state = (state * 1103515245 + 12345) % 2147483648;
    return state / 2147483648;
  };
}

// Calibrated means for the untouched baseline (-1) and four nodes.
const MEANS = { "-1": 5, 0: 120, 1: 260, 2: 400, 3: 540 };
const NOISE = 20;

function calibrationSamples(rng) {
  const samples = [];
  for (const [node, mu] of Object.entries(MEANS)) {
    for (let i = 0; i < 80; i++) {
      samples.push({ node, time: i * 50, value: mu + (rng() - 0.5) * NOISE });
    }
  }
  return samples;
}

const SPEC = {
  nodes: [0, 1, 2, 3],
  links: [[0, 1], [1, 2], [2, 3], [0, 3]],
  encoding: [{ channel: "pitch", attribute: "degree", label: "degree", scale: {} }],
  metadata: {},
  legend: [],
  tones: [
    { node: 0, params: { pitch: 261.63, timbre: "sine", duration: 0.2 }, attributes: {} },
    { node: 1, params: { pitch: 329.63, timbre: "square", duration: 0.2 }, attributes: {} },
    { node: 2, params: { pitch: 392.0, timbre: "triangle", duration: 0.2 }, attributes: {} },
    { node: 3, params: { pitch: 523.25, timbre: "sawtooth", duration: 0.2 }, attributes: {} },
  ],
};

// One running instance of the app.js chain, recording every sound it plays.
async function makeChain() {
  ctx.reset();
  ctx.currentTime = 0;
  const engine = new SonificationEngine(JSON.parse(JSON.stringify(SPEC)), { mode: "discrete" });
  await engine.start();
  ctx.reset();
  ctx.advance(1);

  const rng = makeRng(7);
  const classifier = new TouchClassifier();
  classifier.fit(calibrationSamples(rng), { settleMs: 0 });
  const tracker = new StableNodeTracker();
  const played = []; // node id of every tone the engine scheduled

  const pitchToNode = new Map(SPEC.tones.map((t) => [t.params.pitch, t.node]));
  const handleReading = (raw) => {
    const before = ctx.oscillators.length;
    const result = classifier.push(raw);
    const { node, changed } = tracker.push(result.node);
    if (changed) engine.setTouchedNode(node === NO_NODE ? null : node);
    for (const osc of ctx.oscillators.slice(before)) {
      if (pitchToNode.has(osc.frequency.value)) played.push(pitchToNode.get(osc.frequency.value));
    }
    ctx.advance(1 / 35); // the Arduino streams about 35 readings a second
  };
  const hold = (node, n) => {
    for (let i = 0; i < n; i++) handleReading(MEANS[node] + (rng() - 0.5) * NOISE);
  };
  return { handleReading, hold, played, rng };
}

/* --------------------------------------------- I4.1 sensor -> sound chain */

test("I4.1a touching a node plays that node's sound exactly once", async () => {
  const { hold, played } = await makeChain();
  hold("-1", 30);
  hold(2, 40);
  assert.deepEqual(played, [2]);
});

test("I4.1b no sound while nothing is touched", async () => {
  const { hold, played } = await makeChain();
  hold("-1", 200);
  assert.deepEqual(played, []);
});

test("I4.1c a sequence of touches plays each touched node in order", async () => {
  const { hold, played } = await makeChain();
  const order = [0, 3, 1, 2, 0];
  for (const node of order) {
    hold("-1", 20);
    hold(node, 30);
  }
  assert.deepEqual(played, order);
});

test("I4.1d isolated sensor spikes during a touch do not play another node", async () => {
  const { hold, handleReading, played } = await makeChain();
  hold("-1", 20);
  for (let i = 0; i < 10; i++) {
    hold(1, 6);
    handleReading(MEANS[3]); // one-frame spike that looks like node 3
  }
  assert.deepEqual(played, [1]);
});

test("I4.1e readings outside the calibrated range stay silent", async () => {
  const { hold, handleReading, played } = await makeChain();
  hold("-1", 20);
  for (let i = 0; i < 50; i++) handleReading(5000);
  assert.deepEqual(played, []);
});

test("I4.1f releasing and touching the same node again plays it again", async () => {
  const { hold, played } = await makeChain();
  hold("-1", 20);
  hold(3, 30);
  hold("-1", 30);
  hold(3, 30);
  assert.deepEqual(played, [3, 3]);
});

/* ------------------------------------ I4.2 Python spec -> JS audio engine */

function findPython() {
  const candidates = [
    process.env.SENSING_PYTHON,
    path.join(ROOT, ".venv", "Scripts", "python.exe"),
    path.join(ROOT, ".venv", "bin", "python"),
  ].filter(Boolean);
  for (const py of candidates) {
    if (!existsSync(py)) continue;
    const probe = spawnSync(py, ["-c", "import sensing_network.sonification"], { cwd: ROOT });
    if (probe.status === 0) return py;
  }
  return null;
}

const PYTHON = findPython();
const skipReason = PYTHON ? false : "no Python environment with sensing_network (create .venv or set SENSING_PYTHON)";

let generated = null;
function generatedSpec() {
  if (generated) return generated;
  const out = mkdtempSync(path.join(tmpdir(), "sonify-"));
  const run = spawnSync(
    PYTHON,
    ["sonify_pipeline.py", "--network", "simple", "--flat", "--skip-stl", "--no-publish", "--out", out],
    { cwd: ROOT, encoding: "utf8" }
  );
  assert.equal(run.status, 0, `sonify_pipeline.py failed:\n${run.stdout}\n${run.stderr}`);
  generated = {
    spec: JSON.parse(readFileSync(path.join(out, "sonification.json"), "utf8")),
    cad: JSON.parse(readFileSync(path.join(out, "cad_data.json"), "utf8")),
  };
  rmSync(out, { recursive: true, force: true });
  return generated;
}

test("I4.2a the generated spec describes the same nodes and links as the CAD output", { skip: skipReason }, () => {
  const { spec, cad } = generatedSpec();
  assert.deepEqual(spec.nodes.map(Number), cad.nodes.map(Number));
  const key = ([s, t]) => [Number(s), Number(t)].sort((a, b) => a - b).join("-");
  assert.deepEqual(spec.links.map(key).sort(), cad.links.map(key).sort());
  assert.equal(spec.tones.length, spec.nodes.length);
});

test("I4.2b every node in the generated spec plays the pitch and waveform Python assigned", { skip: skipReason }, async () => {
  const { spec } = generatedSpec();
  ctx.reset();
  ctx.currentTime = 0;
  const engine = new SonificationEngine(spec);
  await engine.start();
  for (const tone of spec.tones) {
    ctx.reset();
    const voice = engine.playNode(tone.node);
    assert.ok(voice, `node ${tone.node} produced no voice`);
    assert.ok(Math.abs(voice.oscillators[0].frequency.value - tone.params.pitch) < 1e-6,
      `node ${tone.node}: ${voice.oscillators[0].frequency.value} Hz vs ${tone.params.pitch} Hz`);
    if (tone.params.timbre) assert.equal(voice.oscillators[0].type, tone.params.timbre);
  }
});

test("I4.2c the generated spec's legend and node descriptions load in the engine", { skip: skipReason }, () => {
  const { spec } = generatedSpec();
  const engine = new SonificationEngine(spec);
  assert.ok(engine.legendText().length > 0, "legend is empty");
  for (const id of spec.nodes) {
    assert.match(engine.describeNode(id), new RegExp(`^Node ${id}\\.`));
  }
});
