/*
Test plan, Part 2, item 3: Sonification Testing.

  S3.1  Interacting with different nodes produces their assigned sounds.
  S3.2  Audio playback is consistent across repeated interactions.
  S3.3  Changing the sound mapping produces the expected audio output.

Uses the Web Audio stub in tests/audio_context_stub.mjs, which records what
the engine schedules (oscillators, frequencies, waveforms, start/stop times)
instead of producing sound.

Run with:  node --test tests/test_sonification_playback.mjs
(on Node < 22 add --experimental-detect-module)
*/

import { test } from "node:test";
import assert from "node:assert/strict";
import { installStubAudio } from "./audio_context_stub.mjs";

const ctx = installStubAudio({ maxChannelCount: 2 });
const { SonificationEngine } = await import(
  "../callibration/public/js/sonification.js"
);

// A 4-node spec shaped like the flat square print (nodes 0-3, ring links).
const SPEC = {
  nodes: [0, 1, 2, 3],
  links: [[0, 1], [1, 2], [2, 3], [0, 3]],
  encoding: [
    { channel: "pitch", attribute: "degree", label: "degree", scale: {} },
    { channel: "pulse_rate", attribute: "betweenness", label: "betweenness", scale: {} },
  ],
  metadata: {},
  legend: ["Pitch encodes degree."],
  tones: [
    { node: 0, params: { pitch: 261.63, timbre: "sine", duration: 0.3, loudness: 0.8, brightness: 0.2, pulse_rate: 2 }, attributes: { degree: 2, betweenness: 0.1 } },
    { node: 1, params: { pitch: 329.63, timbre: "square", duration: 0.3, loudness: 0.8, brightness: 0.4, pulse_rate: 4 }, attributes: { degree: 2, betweenness: 0.2 } },
    { node: 2, params: { pitch: 392.0, timbre: "triangle", duration: 0.3, loudness: 0.8, brightness: 0.6, pulse_rate: 6 }, attributes: { degree: 2, betweenness: 0.3 } },
    { node: 3, params: { pitch: 523.25, timbre: "sawtooth", duration: 0.3, loudness: 0.8, brightness: 0.8, pulse_rate: 8 }, attributes: { degree: 2, betweenness: 0.4 } },
  ],
};

const clone = (x) => JSON.parse(JSON.stringify(x));

async function freshEngine(spec = SPEC, options = {}) {
  ctx.reset();
  ctx.currentTime = 0;
  const engine = new SonificationEngine(clone(spec), options);
  await engine.start();
  ctx.reset(); // drop nodes created while starting the context
  // The engine ignores touches within minRetriggerInterval (80 ms) of the
  // last trigger, and that clock starts at 0. Start the tests one second in,
  // as a real session would be.
  ctx.advance(1);
  return engine;
}

// The data tone's main oscillator is the first one of the returned voice.
const signature = (voice) => ({
  pitch: voice.oscillators[0].frequency.value,
  timbre: voice.oscillators[0].type,
  cutoff: voice.filter.frequency.value,
  lfoRate: voice.lfo ? voice.lfo.frequency.value : null,
});

/* ---------------------------------------------------------- S3.1 assigned */

test("S3.1a each node plays the pitch and waveform assigned in the spec", async () => {
  const engine = await freshEngine();
  for (const tone of SPEC.tones) {
    const voice = engine.playNode(tone.node);
    const sig = signature(voice);
    assert.ok(Math.abs(sig.pitch - tone.params.pitch) < 1e-9,
      `node ${tone.node}: expected ${tone.params.pitch} Hz, got ${sig.pitch}`);
    assert.equal(sig.timbre, tone.params.timbre, `node ${tone.node} waveform`);
  }
});

test("S3.1b different nodes produce different sounds", async () => {
  const engine = await freshEngine();
  const seen = new Set();
  for (const id of SPEC.nodes) {
    const sig = signature(engine.playNode(id));
    seen.add(`${sig.pitch}|${sig.timbre}`);
  }
  assert.equal(seen.size, SPEC.nodes.length, "two nodes sounded identical");
});

test("S3.1c the pulse-rate channel is applied as amplitude modulation at the assigned rate", async () => {
  const engine = await freshEngine();
  for (const tone of SPEC.tones) {
    const sig = signature(engine.playNode(tone.node));
    assert.equal(sig.lfoRate, tone.params.pulse_rate, `node ${tone.node} pulse rate`);
  }
});

test("S3.1d brightness maps to a filter cutoff that rises with the value", async () => {
  const engine = await freshEngine();
  const cutoffs = SPEC.tones.map((t) => signature(engine.playNode(t.node)).cutoff);
  for (let i = 1; i < cutoffs.length; i++) {
    assert.ok(cutoffs[i] > cutoffs[i - 1], `cutoffs not increasing: ${cutoffs}`);
  }
});

test("S3.1e a touch routed through setTouchedNode plays that node's sound", async () => {
  const engine = await freshEngine();
  engine.setTouchedNode(2);
  const osc = ctx.oscillators.find((o) => o.type !== "sine" || o.frequency.value > 20);
  assert.ok(osc, "no tone was scheduled");
  assert.ok(Math.abs(osc.frequency.value - 392.0) < 1e-9, `got ${osc.frequency.value} Hz`);
  assert.equal(osc.type, "triangle");
});

/* -------------------------------------------------------- S3.2 repeated */

test("S3.2a playing the same node 50 times gives an identical sound each time", async () => {
  const engine = await freshEngine();
  const first = signature(engine.playNode(1));
  for (let i = 0; i < 49; i++) {
    ctx.advance(0.5);
    assert.deepEqual(signature(engine.playNode(1)), first, `repeat ${i + 2} differed`);
  }
});

test("S3.2b repeated playback never leaks a voice: every oscillator is started and stopped", async () => {
  const engine = await freshEngine();
  for (let i = 0; i < 25; i++) {
    for (const id of SPEC.nodes) {
      engine.playNode(id);
      ctx.advance(0.4);
    }
  }
  assert.ok(ctx.oscillators.length >= 100, "expected at least one oscillator per play");
  for (const osc of ctx.oscillators) {
    assert.notEqual(osc.startTime, null, "an oscillator was never started");
    assert.notEqual(osc.stopTime, null, "an oscillator was never stopped (voice leak)");
    assert.ok(osc.stopTime > osc.startTime, "an oscillator stops before it starts");
  }
});

test("S3.2c holding the same node does not retrigger; release and touch again does", async () => {
  const engine = await freshEngine();
  engine.setTouchedNode(0);
  const afterFirst = ctx.oscillators.length;
  assert.ok(afterFirst > 0, "the first touch did not play");
  for (let i = 0; i < 20; i++) {
    ctx.advance(0.05);
    engine.setTouchedNode(0); // sensor keeps reporting the same node
  }
  assert.equal(ctx.oscillators.length, afterFirst, "a held touch retriggered the tone");

  engine.setTouchedNode(null); // release
  ctx.advance(0.5);
  engine.setTouchedNode(0); // touch again
  assert.ok(ctx.oscillators.length > afterFirst, "a fresh touch did not play");
});

test("S3.2d alternating between nodes plays each node's own sound every time", async () => {
  const engine = await freshEngine();
  const expected = new Map(SPEC.tones.map((t) => [String(t.node), t.params.pitch]));
  for (let round = 0; round < 10; round++) {
    for (const id of [0, 3, 1, 2]) {
      const before = ctx.oscillators.length;
      ctx.advance(0.5);
      engine.setTouchedNode(id);
      const played = ctx.oscillators.slice(before);
      assert.ok(played.length > 0, `round ${round}: node ${id} was silent`);
      assert.ok(Math.abs(played[0].frequency.value - expected.get(String(id))) < 1e-9,
        `round ${round}: node ${id} played ${played[0].frequency.value} Hz`);
    }
  }
});

/* -------------------------------------------------- S3.3 mapping change */

test("S3.3a loading a new mapping changes the sound to the new assignment", async () => {
  const engine = await freshEngine();
  const before = signature(engine.playNode(0));

  const remapped = clone(SPEC);
  remapped.tones[0].params.pitch = 880;
  remapped.tones[0].params.timbre = "square";
  engine.setSpec(remapped);

  const after = signature(engine.playNode(0));
  assert.equal(after.pitch, 880);
  assert.equal(after.timbre, "square");
  assert.notDeepEqual(after, before);
});

test("S3.3b a remap affects only the nodes that changed", async () => {
  const engine = await freshEngine();
  const before = SPEC.nodes.map((id) => signature(engine.playNode(id)));
  const remapped = clone(SPEC);
  remapped.tones[2].params.pitch = 659.25;
  engine.setSpec(remapped);
  const after = SPEC.nodes.map((id) => signature(engine.playNode(id)));
  assert.deepEqual(after[0], before[0]);
  assert.deepEqual(after[1], before[1]);
  assert.deepEqual(after[3], before[3]);
  assert.equal(after[2].pitch, 659.25);
});

test("S3.3c swapping the pitch mapping between two nodes swaps what they sound like", async () => {
  const engine = await freshEngine();
  const remapped = clone(SPEC);
  [remapped.tones[0].params.pitch, remapped.tones[3].params.pitch] =
    [remapped.tones[3].params.pitch, remapped.tones[0].params.pitch];
  engine.setSpec(remapped);
  assert.equal(signature(engine.playNode(0)).pitch, SPEC.tones[3].params.pitch);
  assert.equal(signature(engine.playNode(3)).pitch, SPEC.tones[0].params.pitch);
});

test("S3.3d adding an identity prefix to the mapping plays the marker before the data tone", async () => {
  const engine = await freshEngine();
  const remapped = clone(SPEC);
  remapped.tones[1].params.identity_prefix = [1567.98];
  engine.setSpec(remapped);
  const voice = engine.playNode(1);
  const marker = ctx.oscillators.find((o) => o.frequency.value === 1567.98);
  assert.ok(marker, "marker tone was not scheduled");
  assert.ok(marker.stopTime <= voice.oscillators[0].startTime + 1e-9,
    "marker overlaps the data tone");
});

test("S3.3e the spoken description follows the mapping's attributes", async () => {
  const engine = await freshEngine();
  assert.match(engine.describeNode(2), /Node 2\./);
  assert.match(engine.describeNode(2), /degree 2/);
  assert.match(engine.describeNode(2), /betweenness 0\.3/);
  assert.match(engine.describeNode(99), /not in this sonification/);
});
