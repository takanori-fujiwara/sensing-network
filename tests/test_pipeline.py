"""
Test plan, Part 2, item 1: Automated Unit Testing of the fabrication pipeline
(graph generation, data processing, and export), including the edge cases the
plan names in Part 1: empty networks, disconnected nodes, and invalid input.

Run with:  python -m unittest tests.test_pipeline -v
       or:  python tests/test_pipeline.py

Two groups run the real pipeline end to end and take about a minute each
(the flat 4-node print build, and the default pipeline with --fast).
"""

import json
import os
import subprocess
import sys
import tempfile
import unittest
import warnings

import numpy as np

warnings.filterwarnings("ignore")

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from sample import sample_networks  # noqa: E402
from sensing_network.convert_utils import (  # noqa: E402
    output_to_3dforce_json,
    output_to_json,
    output_to_stl,
    to_lcapy_circuit,
)
from sensing_network.flat_print import (  # noqa: E402
    flat_cut_depth,
    recentre_and_check_traces,
)
from sensing_network.network_layout import layout  # noqa: E402
from sensing_network.resistance_optimization import ResistanceOptimization  # noqa: E402
from sensing_network.resistor_link_selection import (  # noqa: E402
    select_resistor_links,
    to_paths,
)
from sensing_network.resistor_path_generation import (  # noqa: E402
    ResistorPathGenerator,
    generate_all_paths,
)

SQUARE_NODES = [0, 1, 2, 3]
SQUARE_LINKS = [[0, 1], [1, 2], [2, 3], [0, 3]]
SQUARE_POS = np.array(
    [[-25, -25, 0], [25, -25, 0], [25, 25, 0], [-25, 25, 0]], dtype=float
)


def run_cli(*args):
    """Run a project script with the current interpreter, from the repo root."""
    return subprocess.run(
        [sys.executable, *args], cwd=ROOT, capture_output=True, text=True
    )


def link_set(links):
    return {tuple(sorted(map(int, l))) for l in links}


# --------------------------------------------------------------- layout


class LayoutTests(unittest.TestCase):
    def test_U1_01_one_3d_position_per_node(self):
        P = layout(SQUARE_NODES, SQUARE_LINKS)
        self.assertEqual(P.shape, (4, 3))
        self.assertTrue(np.all(np.isfinite(P)))

    def test_U1_02_mean_link_length_is_scaled_exactly(self):
        P = layout(SQUARE_NODES, SQUARE_LINKS, mean_link_length=50)
        lengths = [np.linalg.norm(P[s] - P[t]) for s, t in SQUARE_LINKS]
        self.assertAlmostEqual(float(np.mean(lengths)), 50.0, places=6)

    def test_U1_03_disconnected_and_isolated_nodes_still_get_positions(self):
        self.assertEqual(layout([0, 1, 2, 3], [[0, 1], [2, 3]]).shape, (4, 3))
        self.assertEqual(layout([0, 1, 2], [[0, 1]]).shape, (3, 3))

    def test_U1_04_empty_network_gives_no_positions(self):
        self.assertEqual(len(layout([], [])), 0)


# ------------------------------------------------- resistor link selection


class ResistorLinkSelectionTests(unittest.TestCase):
    def assertValidChain(self, nodes, links):
        resistor_links, order = select_resistor_links(nodes, links)
        # every resistor is a real link of the network
        self.assertTrue(link_set(resistor_links) <= link_set(links))
        # the chain reaches every node, so every node can be sensed
        self.assertEqual(sorted(set(order)), sorted(nodes))
        # a spanning chain over n nodes uses n - 1 resistors
        self.assertEqual(len(resistor_links), len(nodes) - 1)
        return resistor_links, order

    def test_U1_05_square_gets_a_chain_through_every_node(self):
        resistor_links, order = self.assertValidChain(SQUARE_NODES, SQUARE_LINKS)
        self.assertEqual(len(to_paths(resistor_links)), 1, "should be one unbranched chain")

    def test_U1_06_complete_graph_gets_a_chain_through_every_node(self):
        net = sample_networks["simple"]
        self.assertValidChain(net["nodes"], net["links"])

    def test_U1_07_twenty_node_network_gets_a_chain_through_every_node(self):
        net = sample_networks["usage_scenario"]
        self.assertValidChain(net["nodes"], net["links"])

    def test_U1_08_to_paths_groups_consecutive_links(self):
        self.assertEqual(to_paths([[0, 1], [1, 2], [2, 3]]), [[0, 1, 2, 3]])
        self.assertEqual(to_paths([[0, 1], [1, 2], [0, 3]]), [[0, 1, 2], [0, 3]])

    # Edge cases from the test plan. A network the circuit cannot sense in
    # full should be rejected with a clear error, not accepted silently.

    def test_U1_09_disconnected_network_is_rejected(self):
        # Observed: returns a chain over nodes 0-1 only, so nodes 2 and 3
        # could never be sensed, and no error is raised.
        with self.assertRaises(ValueError):
            select_resistor_links([0, 1, 2, 3], [[0, 1], [2, 3]])

    def test_U1_10_isolated_node_is_rejected(self):
        with self.assertRaises(ValueError):
            select_resistor_links([0, 1, 2], [[0, 1]])

    def test_U1_11_empty_network_is_rejected_with_a_clear_error(self):
        # Observed: TypeError "'NoneType' object is not iterable".
        with self.assertRaises(ValueError):
            select_resistor_links([], [])

    def test_U1_12_link_to_unknown_node_is_rejected(self):
        with self.assertRaises(ValueError):
            select_resistor_links([0, 1, 2], [[0, 1], [1, 99]])

    def test_U1_13_weighted_selection_runs_on_its_own(self):
        # Run in a fresh interpreter. Importing pytorch_lightning (which this
        # test file does indirectly, via sample.py -> pipeline) puts np.Inf
        # back on NumPy 2, which would hide the bug. Used on its own, as the
        # evaluation scripts use it, the module must not depend on that.
        code = (
            "from sensing_network.resistor_link_selection import select_resistor_links\n"
            "links, order = select_resistor_links([0,1,2,3], [[0,1],[1,2],[2,3],[0,3]],"
            " link_weights=[1,1,1,1])\n"
            "assert sorted(set(order)) == [0,1,2,3], order\n"
        )
        proc = subprocess.run([sys.executable, "-c", code], cwd=ROOT,
                              capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr[-1500:])


# ------------------------------------------------- resistance optimization


class ResistanceOptimizationTests(unittest.TestCase):
    """Runs the real symbolic circuit solve on the printed 4-node chain."""

    @classmethod
    def setUpClass(cls):
        cls.ropt = ResistanceOptimization(
            SQUARE_NODES, [[0, 1], [1, 2], [2, 3]], in_node=0, out_node=3,
            n_jobs=1, verbose=False,
        )
        cls.range = [50e3, 300e3]
        cls.initial = np.array([100e3, 100e3, 100e3])
        np.random.seed(0)
        cls.resistances, cls.best = cls.ropt.optimize(
            init_resistances=cls.initial.copy(),
            resistance_range=cls.range,
            max_iterations=2000,
        )

    def test_U1_14_resistances_stay_in_the_allowed_range(self):
        self.assertEqual(len(self.resistances), 3)
        self.assertTrue(np.all(self.resistances >= self.range[0] - 1e-6))
        self.assertTrue(np.all(self.resistances <= self.range[1] + 1e-6))

    def test_U1_15_every_node_gets_a_different_touch_delay(self):
        _, thresholds = self.ropt.evaluate_resitances(self.resistances)
        t = np.array(thresholds, dtype=float)
        self.assertEqual(len(t), 4)
        self.assertTrue(np.all(t > 0))
        self.assertEqual(len(set(np.round(t, 12))), 4, f"two nodes share a delay: {t}")

    def test_U1_16_optimization_does_not_reduce_separation(self):
        start, _ = self.ropt.evaluate_resitances(self.initial)
        end, _ = self.ropt.evaluate_resitances(self.resistances)
        self.assertGreaterEqual(float(end), float(start))

    def test_U1_17_circuit_has_one_resistor_per_link_plus_the_arduino_parts(self):
        cct = to_lcapy_circuit(SQUARE_NODES, [[0, 1], [1, 2], [2, 3]], [1e5] * 3, 0, 3)
        names = set(cct.elements.keys())
        self.assertTrue({"R0", "R1", "R2", "Rarduino", "Rin", "Vin"} <= names, names)


# ------------------------------------------------- resistor path generation


def _generator(resistance):
    return ResistorPathGenerator(
        resistance, SQUARE_POS[0].copy(), SQUARE_POS[1].copy(), 4.5, 10.0,
        vertical_step=1.2, vertical_resistivity=930.0, horizontal_resistivity=570.0,
    )


class ResistorPathTests(unittest.TestCase):
    def test_U1_18_reachable_resistances_are_hit_within_one_percent(self):
        for target in (120e3, 170e3, 220e3):
            _, _, total = _generator(target).generate_path()
            self.assertAlmostEqual(total / target, 1.0, delta=0.01, msg=f"target {target}")

    def test_U1_19_unreachable_resistances_are_clamped_to_what_fits(self):
        # Characterises current behaviour: a target that cannot fit in the
        # link is silently replaced by the nearest achievable value. The
        # printed resistor then differs from the optimized one.
        _, _, low = _generator(50e3).generate_path()
        _, _, high = _generator(2e6).generate_path()
        self.assertGreater(low, 50e3)
        self.assertLess(high, 2e6)

    def test_U1_20_generate_all_paths_returns_one_trace_per_resistor(self):
        h, v = generate_all_paths(
            node_positions=SQUARE_POS, resistor_links=[[0, 1], [1, 2], [2, 3]],
            resistances=[120e3, 170e3, 220e3], link_radius=4.5, node_radius=10.0,
            vertical_step=1.2, vertical_resistivity=930.0, horizontal_resistivity=570.0,
        )
        self.assertEqual(len(h), 3)
        self.assertEqual(len(v), 3)

    def test_U1_21_traces_that_do_not_fit_in_the_link_are_rejected(self):
        h, v = generate_all_paths(
            node_positions=SQUARE_POS, resistor_links=[[0, 1]], resistances=[150e3],
            link_radius=4.5, node_radius=10.0, vertical_step=1.2,
            vertical_resistivity=930.0, horizontal_resistivity=570.0,
        )
        with self.assertRaises(ValueError):
            # a link far too thin for this trace stack
            recentre_and_check_traces(h, v, [[0, 1]], SQUARE_POS, 10.0, 1.0, 0.5, h_width=0.5)

    def test_U1_22_flat_cut_leaves_a_45_degree_base(self):
        r = 10.0
        depth = flat_cut_depth(r)
        flat_radius = np.sqrt(r**2 - (r - depth) ** 2)
        self.assertAlmostEqual(flat_radius, r * np.sin(np.deg2rad(45)), places=9)


# ------------------------------------------------------------------ export


class ExportTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.result = dict(
            nodes=SQUARE_NODES, links=SQUARE_LINKS, node_positions=SQUARE_POS,
            node_radius=10.0, link_radius=4.5, resistor_links=[[0, 1], [1, 2], [2, 3]],
            resistances=[120e3, 170e3, 220e3], in_node=0, out_node=3,
            resistors_h_paths=[], resistors_v_boxes=[],
        )

    def tearDown(self):
        self.tmp.cleanup()

    def test_U1_23_cad_json_round_trips(self):
        path = os.path.join(self.tmp.name, "cad.json")
        output_to_json(outfile_path=path, **self.result)
        with open(path) as f:
            d = json.load(f)
        self.assertEqual(d["nodes"], SQUARE_NODES)
        self.assertEqual(d["links"], SQUARE_LINKS)
        self.assertEqual(d["in_node"], 0)
        self.assertEqual(d["out_node"], 3)
        np.testing.assert_allclose(d["node_positions"], SQUARE_POS)

    def test_U1_24_viewer_json_has_every_node_and_link(self):
        path = os.path.join(self.tmp.name, "nw.json")
        output_to_3dforce_json(SQUARE_NODES, SQUARE_LINKS, SQUARE_POS, outfile_path=path)
        with open(path) as f:
            d = json.load(f)
        self.assertEqual([n["id"] for n in d["nodes"]], ["0", "1", "2", "3"])
        self.assertEqual(len(d["links"]), 4)

    def test_U1_25_stl_export_writes_three_non_empty_meshes(self):
        node, link, res = output_to_stl(
            outfile_path=os.path.join(self.tmp.name, "net"),
            **{**self.result, "resistors_h_paths": [[[[0, 0, 0], [1, 0, 0]]]],
               "resistors_v_boxes": [[]]},
        )
        for mesh in (node, link, res):
            self.assertGreater(mesh.n_points, 0)
        for part in ("node", "link", "resistor"):
            self.assertTrue(os.path.exists(os.path.join(self.tmp.name, f"net.{part}.stl")))


# ------------------------------------------- end to end: the printed design


class FlatPrintBuildTests(unittest.TestCase):
    """Builds the 4-node flat print exactly as it was printed (about a minute)."""

    @classmethod
    def setUpClass(cls):
        import pyvista as pv

        cls.tmp = tempfile.TemporaryDirectory()
        cls.out = os.path.join(cls.tmp.name, "flat")
        cls.proc = run_cli("sonify_pipeline.py", "--network", "simple", "--flat",
                          "--out", cls.out, "--no-publish")
        cls.meshes = {}
        if cls.proc.returncode == 0:
            for part in ("node", "link", "resistor"):
                cls.meshes[part] = pv.read(os.path.join(cls.out, "stl_data", f"{part}.stl"))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_U1_26_flat_build_succeeds(self):
        self.assertEqual(self.proc.returncode, 0, self.proc.stdout[-2000:] + self.proc.stderr[-2000:])

    def test_U1_27_all_three_stl_parts_are_watertight(self):
        for part, mesh in self.meshes.items():
            self.assertGreater(mesh.n_cells, 0, part)
            self.assertEqual(mesh.n_open_edges, 0, f"{part}.stl has holes")

    def test_U1_28_every_part_rests_on_the_print_bed(self):
        for part, mesh in self.meshes.items():
            self.assertGreaterEqual(mesh.bounds[4], -1e-6, f"{part}.stl dips below the bed")
        self.assertAlmostEqual(min(m.bounds[4] for m in self.meshes.values()), 0.0, places=3)

    def test_U1_29_cad_data_matches_the_printed_network(self):
        with open(os.path.join(self.out, "cad_data.json")) as f:
            d = json.load(f)
        self.assertEqual(d["nodes"], SQUARE_NODES)
        self.assertEqual(link_set(d["links"]), link_set(SQUARE_LINKS))
        self.assertEqual(d["resistor_links"], [[0, 1], [1, 2], [2, 3]])
        self.assertEqual((d["in_node"], d["out_node"]), (0, 3))

    def test_U1_30_slicer_positions_file_lists_every_part(self):
        with open(os.path.join(self.out, "luban_positions.txt")) as f:
            text = f.read()
        for part in ("node.stl", "link.stl", "resistor.stl"):
            self.assertIn(part, text)


class DefaultPipelineTests(unittest.TestCase):
    """Runs the full default pipeline on the 4-node network with --fast (about 90 s)."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.out = os.path.join(cls.tmp.name, "default")
        cls.proc = run_cli("sonify_pipeline.py", "--network", "simple", "--fast",
                          "--out", cls.out, "--no-publish")
        cls.cad = None
        if cls.proc.returncode == 0:
            with open(os.path.join(cls.out, "cad_data.json")) as f:
                cls.cad = json.load(f)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_U1_31_default_pipeline_succeeds(self):
        self.assertEqual(self.proc.returncode, 0, self.proc.stdout[-2000:] + self.proc.stderr[-2000:])

    def test_U1_32_nodes_do_not_overlap_and_links_average_the_requested_length(self):
        P = np.array(self.cad["node_positions"])
        r = self.cad["node_radius"]
        for i in range(len(P)):
            for j in range(i + 1, len(P)):
                self.assertGreater(np.linalg.norm(P[i] - P[j]), 2 * r, f"nodes {i} and {j} overlap")
        lengths = [np.linalg.norm(P[s] - P[t]) for s, t in self.cad["links"]]
        self.assertAlmostEqual(float(np.mean(lengths)), 50.0, places=3)

    def test_U1_33_every_resistor_gets_a_resistance_and_a_trace(self):
        n = len(self.cad["resistor_links"])
        self.assertEqual(len(self.cad["resistances"]), n)
        self.assertEqual(len(self.cad["resistors_h_paths"]), n)

    def test_U1_34_stl_files_are_written_to_the_stl_data_folder(self):
        # The flat build writes stl_data/node.stl; this checks the default
        # build does the same. Observed: it writes stl_data.node.stl instead.
        for part in ("node", "link", "resistor"):
            self.assertTrue(
                os.path.exists(os.path.join(self.out, "stl_data", f"{part}.stl")),
                f"missing stl_data/{part}.stl; found {sorted(os.listdir(self.out))}",
            )


# ----------------------------------------------- command line + bad input


class CommandLineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def test_U1_35_line_chart_form_generates_a_sonification(self):
        out = os.path.join(self.tmp.name, "line")
        run = run_cli("sonify_pipeline.py", "--form", "line", "--values", "3,7,2,9,5",
                      "--out", out, "--no-publish")
        self.assertEqual(run.returncode, 0, run.stderr[-2000:])
        with open(os.path.join(out, "sonification.json")) as f:
            self.assertEqual(len(json.load(f)["tones"]), 5)

    def test_U1_36_non_numeric_values_are_rejected(self):
        run = run_cli("sonify_pipeline.py", "--form", "line", "--values", "3,x,2",
                      "--out", self.tmp.name, "--no-publish")
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("could not convert string to float: 'x'", run.stderr)

    def test_U1_37_a_single_value_line_chart_is_rejected(self):
        run = run_cli("sonify_pipeline.py", "--form", "line", "--values", "3",
                      "--out", self.tmp.name, "--no-publish")
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("at least two points", run.stderr)

    def test_U1_38_missing_values_and_unknown_network_are_rejected(self):
        run = run_cli("sonify_pipeline.py", "--form", "line", "--no-publish")
        self.assertEqual(run.returncode, 2)
        self.assertIn("requires --values", run.stderr)
        run = run_cli("sonify_pipeline.py", "--network", "nosuch")
        self.assertEqual(run.returncode, 2)
        self.assertIn("invalid choice", run.stderr)

    def test_U1_39_check_design_passes_the_printed_design(self):
        out = os.path.join(self.tmp.name, "flat")
        gen = run_cli("sonify_pipeline.py", "--network", "simple", "--flat", "--skip-stl",
                      "--out", out, "--no-publish")
        self.assertEqual(gen.returncode, 0, gen.stderr[-2000:])
        run = run_cli("check_design.py", os.path.join(out, "sonification.json"))
        self.assertEqual(run.returncode, 0, run.stdout[-2000:])
        self.assertIn("0 error(s)", run.stdout)

    def test_U1_40_check_design_rejects_missing_and_corrupt_files(self):
        run = run_cli("check_design.py", os.path.join(self.tmp.name, "nope.json"))
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("No such file", run.stderr)
        bad = os.path.join(self.tmp.name, "bad.json")
        with open(bad, "w") as f:
            f.write("{bad")
        run = run_cli("check_design.py", bad)
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("JSONDecodeError", run.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
