# Test Plan Implementation Report

Team B · Sensing Network: Multimodal Physicalization Pipeline · COMP 523, Fall 2026
Implements **Part 2 ("Planned Testing Within Our Project Timeline")** of *Sonification — Preliminary Test Plan* (D3).
Run on: Windows 11, Python 3.12 (.venv), Node.js 20.16, Arduino Uno R3 (USB, COM5) running `wired_connection.ino` with `capacitiveSensor(150)`, printed flat 4-node network.
Code under test: `dev` branch at `0ad93ed` (the hand-off code), plus the test files.

## Summary

| Plan item | Test file(s) | Tests | Result |
|---|---|---|---|
| 1. Automated unit testing (existing suites) | `tests/test_sonification.py`, `tests/test_classifier.mjs`, `tests/test_audio.mjs` | 86 | 86 pass |
| 1. Automated unit testing (new: fabrication pipeline, edge cases, CLI) | `tests/test_pipeline.py` | 40 | 40 pass (6 failed first → bugs fixed) |
| 2. Graph visualization testing | `tests/browser/test_network_view.mjs` | 15 | 15 pass (2 failed first → bugs fixed) |
| 3. Sonification testing | `tests/test_sonification_playback.mjs` | 14 | 14 pass |
| 4. Integration testing (software) | `tests/test_integration.mjs`, browser I4.3 | 9 + 2 | all pass |
| 4. Integration testing (Arduino → server → browser) | `tests/test_server.mjs` | 4 | 4 pass on `dev` (failed on old `main`: BUG-3) |
| 4. Hardware: accuracy, false triggers, latency | `tests/hardware/touch_accuracy.mjs` | 1 run | see `evidence/hardware_results.md` |
| 5. Client acceptance testing | `CLIENT_ACCEPTANCE.md` | demo held Dec 3 | record to be completed by the team |
| Regression in GitHub Actions | `.github/workflows/tests.yml` | all automated suites | added |

The test plan found **6 real defects** (below). Each was first recorded by a failing test, then fixed (BUG-3 had already been fixed on `dev`), and the same tests now pass. All automated tests pass.

## How to run

```
python tests/test_sonification.py                      # 45  (existing)
node tests/test_classifier.mjs                         # 28  (existing; Node 20: add --experimental-detect-module)
node tests/test_audio.mjs                              # 13  (existing)
python -m unittest tests.test_pipeline -v              # 40  item 1   (~5 min, runs the real pipeline)
node --test tests/browser/test_network_view.mjs        # 15  item 2   (needs internet for three.js)
node --test tests/test_sonification_playback.mjs       # 14  item 3
node --test tests/test_integration.mjs                 # 9   item 4
node --test tests/test_server.mjs                      # 4   item 4   (hardware cases run when an Arduino is on USB)
node tests/hardware/touch_accuracy.mjs                 # item 4 hardware + D1 targets (needs calibration)
```
First-time setup: `py -3.12 -m venv .venv`, `pip install -r requirements.txt trimesh`, `cd callibration && npm install && npx playwright install chromium`.

## Test cases

### Item 1 — Automated unit testing (`tests/test_pipeline.py`)
| ID | Checks | Result |
|---|---|---|
| U1.01–04 | Layout: one 3D position per node; link length scaled exactly; disconnected/isolated nodes still placed; empty network → no positions | pass |
| U1.05–07 | Resistor chain reaches every node using only real links (square, complete graph, 20-node network) | pass |
| U1.08 | `to_paths` groups consecutive links | pass |
| U1.09 | Disconnected network is rejected | pass (failed before fix — BUG-4) |
| U1.10 | Isolated node is rejected | pass (failed before fix — BUG-4) |
| U1.11 | Empty network rejected with a clear error | pass (failed before fix — BUG-4) |
| U1.12 | Link to a non-existent node is rejected | pass (failed before fix — BUG-4) |
| U1.13 | Weighted link selection runs (module used on its own) | pass (failed before fix — BUG-5) |
| U1.14–17 | Resistance optimization: values in range; every node gets a distinct touch delay; optimization never reduces separation; circuit model has every resistor | pass |
| U1.18–22 | Resistor traces hit reachable targets within 1%; unreachable targets are clamped (documented); one trace per resistor; oversized traces rejected; 45° flat base | pass |
| U1.23–25 | CAD JSON round trip; viewer JSON counts; STL export writes 3 meshes | pass |
| U1.26–30 | Flat 4-node print build: succeeds; all 3 STLs watertight; all rest on the bed (z ≥ 0); CAD data matches the printed network; slicer positions file | pass |
| U1.31–33 | Default pipeline end to end: succeeds; nodes don't overlap; mean link 50 mm; every resistor has a value and a trace | pass |
| U1.34 | STLs written into `stl_data/` | pass (failed before fix — BUG-6) |
| U1.35–40 | CLI: line chart form works; non-numeric values, single value, missing values, unknown network, missing/corrupt files all rejected; `check_design.py` passes the printed design (0 errors) | pass |

### Item 2 — Graph visualization (`tests/browser/test_network_view.mjs`, real Chromium)
| ID | Checks | Result |
|---|---|---|
| G2.1 | Small sample network (printed 4-node square) loads; fabricated layout used; legend shown | pass |
| G2.2a–c | Correct counts: 4 nodes / 4 edges; 20 nodes / 40 edges; every node's neighbours match the edge list | pass |
| G2.3a–d | Selecting a node shows its details; selection moves; in/out electrodes labelled; Stop clears selection | pass |
| G2.4a–b | Missing or corrupted data → clear message, controls disabled | pass |
| G2.4c | Edge to a non-existent node is skipped | pass (failed before fix — BUG-1) |
| G2.4d | Stale layout from a different network is ignored | pass |
| G2.4e | Spec with no node list shows a clear message, controls disabled | pass (failed before fix — BUG-2) |
| — | Node editing | not tested: no editing feature exists |

### Item 3 — Sonification (`tests/test_sonification_playback.mjs`)
| ID | Checks | Result |
|---|---|---|
| S3.1a–e | Each node plays its assigned pitch and waveform; nodes sound different; pulse rate and brightness applied; a touch plays the touched node | pass |
| S3.2a–d | 50 repeats identical; no leaked voices over 100 plays; held touch doesn't retrigger, re-touch does; alternating touches always correct | pass |
| S3.3a–e | Changing the mapping changes the output; only changed nodes change; swapped pitches swap; adding an identity marker plays it first; spoken text follows the mapping | pass |

### Item 4 — Integration
| ID | Checks | Result |
|---|---|---|
| I4.1a–f | Sensor readings → classifier → tracker → audio engine: one tone per touch, silence when untouched, correct order, spikes ignored, out-of-range silent, re-touch replays | pass |
| I4.2a–c | Python-generated `sonification.json` matches the CAD output and plays correctly in the JS engine | pass |
| I4.3a–b | Visualization → sonification: pressing a node sends it to the audio engine and releasing stops it; displayed sound equals the spec | pass |
| I4.4a–b | Server serves all pages; browser client connects | pass |
| I4.4c | **Real Arduino**: readings reach the browser as numbers, ~35/s | pass |
| I4.4d | Pressing Start twice doesn't duplicate readings | pass on `dev` (35.3/s → 35.3/s). On old `main` it failed: 35.3/s → 102.7/s (BUG-3) |
| H4.1–4 | **Real print**: touch accuracy (target ≥ 95%), false triggers at rest, detection latency (target < 100 ms) | see `evidence/hardware_results.md` |

### Item 5 — Client acceptance
Demo held with Prof. Szafir on Dec 3. See `CLIENT_ACCEPTANCE.md` (to be completed by the team from the meeting; nothing in it is invented).

## Defects found

| ID | Severity | Where | Problem | Fix |
|---|---|---|---|---|
| BUG-1 | Medium | `callibration/public/network.html` `forceLayout` | A link to a node not in the node list crashes `/network` (`Cannot read properties of undefined (reading 'clone')`); the page never draws. | Links with unknown endpoints are skipped in the layout, as `buildGraph` already did. |
| BUG-2 | Low | `network.html` `boot` | A spec without `nodes` crashes `/network` instead of showing a message. | Checked on load; shows "has no node list", disables Enter. |
| BUG-3 | High — **already fixed on `dev` (`0ad93ed`)** | `callibration/app.js` `io` handler (old `main`) | Each Start (or "Test calibration") re-piped the serial stream and added a listener: readings delivered ~3× (35 → 103/s) and numbers glued together in the terminal. Verified fixed on `dev`; `0ad93ed` still needs merging into `main`. | `0ad93ed`: parser attached once at startup. |
| BUG-4 | Medium | `resistor_link_selection.select_resistor_links` | Disconnected networks, isolated nodes, and links to unknown nodes are accepted silently (nodes that can never be sensed); an empty network gives an unclear `TypeError`. | Input validated first; each case raises `ValueError` saying what is wrong. Evaluation scripts already pass the largest connected component, so they are unaffected. |
| BUG-5 | Medium | `resistor_link_selection.py` | `np.Inf` removed in NumPy 2 → weighted selection crashes when the module is used on its own. Hidden in the full pipeline because `pytorch_lightning` re-adds `np.Inf`. | `np.inf`. |
| BUG-6 | Low | `sonify_pipeline.py` (non-flat) and `sample.py` | STLs written as `result/stl_data.node.stl` instead of into `result/stl_data/` (the flat build and docs use the folder). | Both now write `stl_data/node.stl`, `link.stl`, `resistor.stl`. |

Observations (not failures): resistor targets outside what fits in a link are silently clamped (U1.19); CLI errors on bad input are raw Python tracebacks rather than friendly messages; the engine ignores a touch within 80 ms of enabling audio.

## Not tested, and why
- **Node editing** — the feature was never built.
- **Listening study / representative users, multiple prints, large physical networks** — out of scope for the timeline (Part 1 "ideal" items).
- **End-to-end acoustic latency** — measured from first contact reading to node commit; the Arduino's sampling time and the speaker's output delay need external measurement (e.g. slow-motion video).

## Evidence index (`docs/testing/evidence/`)
- `log_01`–`log_06_*.txt` — console output of every automated suite. These ran before the branch moved from `main` to `dev`; the only code that differs between the two is `app.js` and the Arduino sketch, which these suites do not use, so the results carry over.
- `log_07_server_hardware.txt` — server tests against the real Arduino.
- `G2.*.png` — browser screenshots from the visualization tests (`G2.4c_BEFORE_FIX_page_crashed.png` shows BUG-1 before it was fixed).
- `hardware_results.md` / `.json` — touch accuracy and latency on the printed network.
- Photos/screenshots taken by the team (see the checklist in `CLIENT_ACCEPTANCE.md`).
