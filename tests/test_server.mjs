/*
Test plan, Part 2, item 4: Integration Testing - communication between the
Arduino, the Node.js server, and the browser.

  I4.4a  The calibration server starts and serves every page.
  I4.4b  A browser-side socket.io client can connect.
  I4.4c  [hardware] Readings from the Arduino reach the socket.io client as
         numbers, at a steady rate.
  I4.4d  [hardware] Pressing Start twice does not duplicate readings.

Starts the real server (callibration/app.js) on its fixed port 8000, so stop
any other server on that port first. The [hardware] tests run only when the
server reports "Using serial port connection" (an Arduino is plugged in by
USB) and are skipped otherwise, e.g. in CI.

Run with:  node --test tests/test_server.mjs
*/

import { test, before, after } from "node:test";
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { createRequire } from "node:module";
import path from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const APP_DIR = path.join(ROOT, "callibration");
const { io } = createRequire(path.join(APP_DIR, "package.json"))("socket.io-client");
const BASE = "http://localhost:8000";

let server;
let log = "";
let mode = null; // "serial" | "tcp"

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function startServer() {
  log = "";
  mode = null;
  server = spawn(process.execPath, ["app.js"], { cwd: APP_DIR });
  server.stdout.on("data", (d) => { log += d; });
  server.stderr.on("data", (d) => { log += d; });

  const deadline = Date.now() + 20000;
  while (Date.now() < deadline) {
    if (/Using serial port connection/.test(log)) mode = "serial";
    if (/Using TCP\/IP connection/.test(log)) mode = "tcp";
    if (mode) {
      try {
        const res = await fetch(`${BASE}/`);
        if (res.ok) return;
      } catch { /* not listening yet */ }
    }
    if (server.exitCode !== null) break;
    await sleep(200);
  }
  throw new Error(`server did not start:\n${log}`);
}

async function stopServer() {
  if (!server) return;
  const exited = new Promise((r) => server.once("exit", r));
  server.kill();
  await exited;
  server = null;
  await sleep(1000); // let the OS release the serial port
}

before(startServer);
after(stopServer);

// Decided inside each test: the server's mode is only known after before().
// Returns true when the test was skipped.
function skipWithoutArduino(t) {
  if (mode === "serial") return false;
  t.skip("no Arduino on USB (server is in TCP/IP mode)");
  return true;
}

function connect() {
  return new Promise((resolve, reject) => {
    const socket = io(BASE, { transports: ["websocket"], reconnection: false });
    socket.on("connect", () => resolve(socket));
    socket.on("connect_error", reject);
  });
}

// Collect 'data' events for `ms` milliseconds.
async function collect(socket, ms) {
  const events = [];
  const onData = (d) => events.push({ at: Date.now(), ...d });
  socket.on("data", onData);
  await sleep(ms);
  socket.off("data", onData);
  return events;
}

/* -------------------------------------------------------------- pages */

test("I4.4a the server serves the calibration, explore, calibrate and network pages", async () => {
  for (const route of ["/", "/explore", "/calibrate", "/network"]) {
    const res = await fetch(`${BASE}${route}`);
    assert.equal(res.status, 200, `${route} returned ${res.status}`);
    assert.match(res.headers.get("content-type") || "", /html/, `${route} is not HTML`);
  }
});

test("I4.4b a socket.io client can connect to the server", async () => {
  const socket = await connect();
  assert.ok(socket.connected);
  socket.close();
});

/* ------------------------------------------------------------ hardware */

test("I4.4c [hardware] Arduino readings reach the browser client as numbers at a steady rate", async (t) => {
  if (skipWithoutArduino(t)) return;
  const socket = await connect();
  socket.emit("io", { statuses: "1" }); // what the Start button sends
  await sleep(1500); // the board resets when the port opens
  const events = await collect(socket, 5000);
  socket.close();

  assert.ok(events.length > 0, "no readings arrived in 5 seconds");
  const values = events.map((e) => Number(e.capValue));
  assert.ok(values.every(Number.isFinite), `non-numeric reading(s): ${events.filter((e) => !Number.isFinite(Number(e.capValue))).map((e) => e.capValue).slice(0, 5)}`);
  assert.ok(events.every((e) => e.connectType === "serial"), "connectType should be 'serial'");

  const rate = events.length / 5;
  t.diagnostic(`readings per second: ${rate.toFixed(1)}`);
  t.diagnostic(`value range: ${Math.min(...values)} to ${Math.max(...values)}`);
  assert.ok(rate >= 10, `only ${rate.toFixed(1)} readings/s; expected a steady stream`);
});

test("I4.4d [hardware] pressing Start twice does not duplicate readings", async (t) => {
  if (skipWithoutArduino(t)) return;
  // Fresh server, so no Start from an earlier test is still attached.
  await stopServer();
  await startServer();
  const socket = await connect();
  socket.emit("io", { statuses: "1" });
  await sleep(1500);
  const once = (await collect(socket, 3000)).length / 3;

  socket.emit("io", { statuses: "1" }); // second press of Start
  await sleep(500);
  const twice = (await collect(socket, 3000)).length / 3;
  socket.close();

  t.diagnostic(`readings/s after one Start: ${once.toFixed(1)}, after two: ${twice.toFixed(1)}`);
  assert.ok(twice < once * 1.5,
    `readings jumped from ${once.toFixed(1)}/s to ${twice.toFixed(1)}/s after a second Start: ` +
    "each 'io' event attaches another data listener, so every reading is sent more than once");
});
