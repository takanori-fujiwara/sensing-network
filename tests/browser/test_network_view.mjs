/*
Test plan, Part 2, item 2: Graph Visualization Testing, and the browser half
of item 4 (the visualization talking to the sonification system).

  G2.1  A small sample network loads into the browser visualization.
  G2.2  The correct number of nodes and edges appear.
  G2.3  Node selection works.
  G2.4  Invalid or incomplete network data is handled appropriately.
  I4.3  Clicking a node in the visualization drives the sonification engine.

Drives the real /network page (callibration/public/network.html) in headless
Chromium through Playwright. A small static server serves the page, and each
test supplies its own data/sonification.json and data/layout.json, so no
generated files are needed and nothing on disk is touched.

The page loads three.js from cdn.jsdelivr.net, so these tests need internet.

Run with:  node --test tests/browser/test_network_view.mjs
Screenshots are written to docs/testing/evidence/ as test evidence.
*/

import { test, before, after } from "node:test";
import assert from "node:assert/strict";
import http from "node:http";
import { createRequire } from "node:module";
import { mkdirSync, readFile } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..", "..");
const PUBLIC = path.join(ROOT, "callibration", "public");
const EVIDENCE = path.join(ROOT, "docs", "testing", "evidence");
mkdirSync(EVIDENCE, { recursive: true });

// Playwright is a devDependency of the calibration app.
const { chromium } = createRequire(path.join(ROOT, "callibration", "package.json"))("playwright");

const TYPES = { ".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".ico": "image/x-icon" };

let server;
let baseUrl;
let browser;

before(async () => {
  server = http.createServer((req, res) => {
    const urlPath = decodeURIComponent(new URL(req.url, "http://x").pathname);
    const file = path.join(PUBLIC, urlPath === "/" ? "network.html" : urlPath);
    if (!file.startsWith(PUBLIC)) { res.writeHead(403).end(); return; }
    readFile(file, (err, body) => {
      if (err) { res.writeHead(404).end(); return; }
      res.writeHead(200, { "content-type": TYPES[path.extname(file)] || "application/octet-stream" }).end(body);
    });
  });
  await new Promise((r) => server.listen(0, "127.0.0.1", r));
  baseUrl = `http://127.0.0.1:${server.address().port}`;
  browser = await chromium.launch();
});

after(async () => {
  await browser?.close();
  await new Promise((r) => server.close(r));
});

/* ------------------------------------------------------------- fixtures */

function makeSpec(nodes, links, extra = {}) {
  return {
    nodes,
    links,
    encoding: [{ channel: "pitch", attribute: "degree", label: "degree", scale: {} }],
    attributes: { degree: nodes.map((n) => links.filter((l) => l.includes(n)).length) },
    metadata: { primary: "degree", in_node: nodes[0], out_node: nodes[nodes.length - 1] },
    legend: ["Pitch encodes degree: higher pitch means more links."],
    tones: nodes.map((n, i) => ({
      node: n,
      params: { pitch: 261.63 * Math.pow(2, i / nodes.length), timbre: "sine", duration: 0.3 },
      attributes: { degree: links.filter((l) => l.includes(n)).length },
    })),
    ...extra,
  };
}

// The flat 4-node square that was printed.
const SQUARE = makeSpec([0, 1, 2, 3], [[0, 1], [1, 2], [2, 3], [0, 3]]);
const SQUARE_LAYOUT = {
  nodes: [[-25, -25], [25, -25], [25, 25], [-25, 25]].map(([x, y], i) => ({ id: String(i), fx: x, fy: y, fz: 0 })),
  links: [[0, 1], [1, 2], [2, 3], [0, 3]].map(([s, t]) => ({ source: String(s), target: String(t) })),
  nodeRadius: 10,
  linkRadius: 4.5,
};

// The 20-node, 40-link "usage_scenario" network from sample.py.
const USAGE_LINKS = [[0,3],[0,5],[0,7],[0,8],[1,10],[1,11],[1,14],[1,19],[2,8],[2,9],[2,13],[2,16],[3,5],[3,7],[3,15],[3,16],[4,6],[4,11],[4,12],[5,17],[6,9],[6,11],[6,12],[6,14],[7,9],[7,15],[8,9],[8,16],[8,17],[9,18],[10,11],[10,14],[11,12],[12,14],[12,19],[13,16],[13,17],[14,19],[15,18],[16,17]];
const USAGE = makeSpec([...Array(20).keys()], USAGE_LINKS);

/**
 * Open /network with the given data. `spec` / `layout` may be an object
 * (served as JSON), a string (served verbatim), or null (404).
 */
async function openNetwork({ spec, layout = null }) {
  const page = await browser.newPage({ viewport: { width: 1280, height: 800 } });
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  const serve = (body) => async (route) => {
    if (body === null) return route.fulfill({ status: 404, body: "" });
    const text = typeof body === "string" ? body : JSON.stringify(body);
    return route.fulfill({ status: 200, contentType: "application/json", body: text });
  };
  await page.route("**/data/sonification.json", serve(spec));
  await page.route("**/data/layout.json", serve(layout));
  await page.goto(`${baseUrl}/network.html`);
  return { page, errors };
}

async function waitForView(page, timeout = 20000) {
  await page.waitForFunction(() => window.__networkView && window.__networkView.ready, null, { timeout });
}

// Dismiss the intro and stop auto-rotation so nodes stay where we click.
async function enter(page) {
  await page.click("#enterBtn");
  await page.click("#rotateBtn");
  await page.waitForTimeout(1200); // let orbit damping settle
}

async function clickNode(page, id) {
  const pos = await page.evaluate((nid) => window.__networkView.screenPosition(nid), id);
  assert.ok(pos, `node ${id} has no screen position`);
  await page.mouse.move(pos.x, pos.y);
  await page.mouse.down();
  await page.mouse.up();
}

const view = (page, expr) => page.evaluate(expr);

/* ------------------------------------------------- G2.1 / G2.2 load + counts */

test("G2.1 the 4-node sample network loads in the browser visualization", async () => {
  const { page, errors } = await openNetwork({ spec: SQUARE, layout: SQUARE_LAYOUT });
  await waitForView(page);
  assert.equal(await view(page, () => window.__networkView.error), null);
  assert.equal(await view(page, () => window.__networkView.usedFabricatedLayout), true,
    "the fabricated layout.json should be used when it matches the spec");
  assert.match(await page.textContent("#legendList"), /Pitch encodes degree/);
  await page.screenshot({ path: path.join(EVIDENCE, "G2.1_network_4node_loaded.png") });
  assert.deepEqual(errors, []);
  await page.close();
});

test("G2.2a the 4-node network shows 4 nodes and 4 edges", async () => {
  const { page, errors } = await openNetwork({ spec: SQUARE, layout: SQUARE_LAYOUT });
  await waitForView(page);
  assert.deepEqual((await view(page, () => window.__networkView.nodeIds())).sort(), ["0", "1", "2", "3"]);
  assert.equal(await view(page, () => window.__networkView.linkCount()), 4);
  assert.equal(await page.locator("#labels .label").count(), 4, "one visible label per node");
  const key = ([a, b]) => [a, b].sort().join("-");
  assert.deepEqual((await view(page, () => window.__networkView.links())).map(key).sort(),
    ["0-1", "0-3", "1-2", "2-3"]);
  assert.deepEqual(errors, []);
  await page.close();
});

test("G2.2b the 20-node sample network shows 20 nodes and 40 edges", async () => {
  const { page, errors } = await openNetwork({ spec: USAGE }); // no layout: force-layout fallback
  await waitForView(page);
  assert.equal((await view(page, () => window.__networkView.nodeIds())).length, 20);
  assert.equal(await view(page, () => window.__networkView.linkCount()), 40);
  assert.equal(await page.locator("#labels .label").count(), 20);
  await page.screenshot({ path: path.join(EVIDENCE, "G2.2_network_20node_loaded.png") });
  assert.deepEqual(errors, []);
  await page.close();
});

test("G2.2c each node's neighbours in the view match the edge list", async () => {
  const { page } = await openNetwork({ spec: USAGE });
  await waitForView(page);
  for (const id of USAGE.nodes) {
    const expected = USAGE_LINKS.filter((l) => l.includes(id)).map((l) => String(l[0] === id ? l[1] : l[0])).sort();
    const actual = (await page.evaluate((n) => window.__networkView.neighboursOf(n), id)).sort();
    assert.deepEqual(actual, expected, `neighbours of node ${id}`);
  }
  await page.close();
});

/* ------------------------------------------------------- G2.3 selection */

test("G2.3a clicking a node selects it and shows its details", async () => {
  const { page, errors } = await openNetwork({ spec: SQUARE, layout: SQUARE_LAYOUT });
  await waitForView(page);
  await enter(page);
  await clickNode(page, 2);
  await page.waitForFunction(() => window.__networkView.selected() === "2", null, { timeout: 3000 });
  assert.match(await page.textContent("#info h2"), /Node 2/);
  assert.equal(await page.isDisabled("#neighBtn"), false, "Neighbours button should enable on selection");
  await page.screenshot({ path: path.join(EVIDENCE, "G2.3_node2_selected.png") });
  assert.deepEqual(errors, []);
  await page.close();
});

test("G2.3b selecting a different node moves the selection", async () => {
  const { page } = await openNetwork({ spec: SQUARE, layout: SQUARE_LAYOUT });
  await waitForView(page);
  await enter(page);
  for (const id of [0, 3, 1]) {
    await clickNode(page, id);
    await page.waitForFunction((n) => window.__networkView.selected() === String(n), id, { timeout: 3000 });
    assert.match(await page.textContent("#info h2"), new RegExp(`Node ${id}`));
  }
  await page.close();
});

test("G2.3c the in and out electrodes are labelled when selected", async () => {
  const { page } = await openNetwork({ spec: SQUARE, layout: SQUARE_LAYOUT });
  await waitForView(page);
  await enter(page);
  await clickNode(page, 0);
  await page.waitForFunction(() => window.__networkView.selected() === "0", null, { timeout: 3000 });
  assert.match(await page.textContent("#info h2"), /send electrode/);
  await clickNode(page, 3);
  await page.waitForFunction(() => window.__networkView.selected() === "3", null, { timeout: 3000 });
  assert.match(await page.textContent("#info h2"), /receive electrode/);
  await page.close();
});

test("G2.3d Stop clears the selection", async () => {
  const { page } = await openNetwork({ spec: SQUARE, layout: SQUARE_LAYOUT });
  await waitForView(page);
  await enter(page);
  await clickNode(page, 1);
  await page.waitForFunction(() => window.__networkView.selected() === "1", null, { timeout: 3000 });
  await page.click("#stopBtn");
  assert.equal(await view(page, () => window.__networkView.selected()), null);
  assert.match(await page.textContent("#info h2"), /No node selected/);
  await page.close();
});

/* ------------------------------------------- G2.4 invalid / incomplete data */

test("G2.4a a missing sonification.json shows a clear message instead of a broken page", async () => {
  const { page, errors } = await openNetwork({ spec: null });
  await waitForView(page);
  assert.equal(await view(page, () => window.__networkView.error), "no-spec");
  assert.match(await page.textContent("#introText"), /No data\/sonification\.json found/);
  assert.equal(await page.isDisabled("#enterBtn"), true);
  await page.screenshot({ path: path.join(EVIDENCE, "G2.4a_missing_data_message.png") });
  assert.deepEqual(errors, []);
  await page.close();
});

test("G2.4b a corrupted (non-JSON) sonification.json is handled like a missing one", async () => {
  const { page, errors } = await openNetwork({ spec: "{ this is not json" });
  await waitForView(page);
  assert.equal(await view(page, () => window.__networkView.error), "no-spec");
  assert.equal(await page.isDisabled("#enterBtn"), true);
  assert.deepEqual(errors, []);
  await page.close();
});

test("G2.4c an edge pointing at a node that does not exist is skipped, and the rest still draws", async () => {
  const bad = makeSpec([0, 1, 2, 3], [[0, 1], [1, 2], [2, 3], [0, 3], [3, 99]]);
  const { page, errors } = await openNetwork({ spec: bad });
  try {
    await waitForView(page, 5000);
  } catch {
    await page.screenshot({ path: path.join(EVIDENCE, "G2.4c_edge_to_missing_node.png") });
    assert.fail(`page never finished drawing; uncaught error(s): ${errors.join(" | ") || "none"}`);
  }
  assert.equal((await view(page, () => window.__networkView.nodeIds())).length, 4);
  assert.equal(await view(page, () => window.__networkView.linkCount()), 4);
  assert.deepEqual(errors, []);
  await page.close();
});

test("G2.4d a stale layout.json from a different network is ignored", async () => {
  const stale = { ...SQUARE_LAYOUT, links: SQUARE_LAYOUT.links.slice(0, 3) };
  const { page, errors } = await openNetwork({ spec: SQUARE, layout: stale });
  await waitForView(page);
  assert.equal(await view(page, () => window.__networkView.usedFabricatedLayout), false);
  assert.equal((await view(page, () => window.__networkView.nodeIds())).length, 4);
  assert.deepEqual(errors, []);
  await page.close();
});

test("G2.4e a spec with no node list does not crash the page", async () => {
  const incomplete = { ...SQUARE };
  delete incomplete.nodes;
  const { page, errors } = await openNetwork({ spec: incomplete });
  // Either the page reports the problem through the hook, or it at least
  // does not throw an uncaught error.
  await page.waitForTimeout(3000);
  const hook = await view(page, () => window.__networkView || null);
  await page.screenshot({ path: path.join(EVIDENCE, "G2.4e_spec_without_nodes.png") });
  assert.deepEqual(errors, [], `uncaught page error(s): ${errors.join(" | ")}`);
  assert.ok(hook, "page never finished loading");
  assert.equal(await view(page, () => window.__networkView.error), "invalid-spec");
  assert.match(await page.textContent("#introText"), /no node list/);
  assert.equal(await page.isDisabled("#enterBtn"), true);
  await page.close();
});

/* -------------------------------------- I4.3 visualization -> sonification */

test("I4.3a pressing a node sends it to the sonification engine, and letting go releases it", async () => {
  const { page } = await openNetwork({ spec: SQUARE, layout: SQUARE_LAYOUT });
  await waitForView(page);
  await enter(page);
  for (const id of [1, 3]) {
    const pos = await page.evaluate((n) => window.__networkView.screenPosition(n), id);
    await page.mouse.move(pos.x, pos.y);
    await page.mouse.down(); // finger on the node
    await page.waitForFunction((n) => window.__networkView.touchedNode() === String(n), id, { timeout: 3000 });
    await page.mouse.up(); // finger lifted
    await page.waitForFunction(() => window.__networkView.touchedNode() === null, null, { timeout: 3000 });
  }
  await page.close();
});

test("I4.3b the sound shown for a selected node is the one in the spec", async () => {
  const { page } = await openNetwork({ spec: SQUARE, layout: SQUARE_LAYOUT });
  await waitForView(page);
  await enter(page);
  for (const tone of SQUARE.tones) {
    await clickNode(page, tone.node);
    await page.waitForFunction((n) => window.__networkView.selected() === String(n), tone.node, { timeout: 3000 });
    const text = await page.textContent("#info .sound");
    assert.match(text, new RegExp(`${Math.round(tone.params.pitch)} Hz`), `node ${tone.node}: ${text}`);
    await page.evaluate(() => window.dispatchEvent(new PointerEvent("pointerup")));
  }
  await page.close();
});
