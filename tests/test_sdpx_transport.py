"""Failures in paired timing comparisons must be visible even with equal endpoints."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools/sdpx_navigator")]
import transport as tx


class Comparison(unittest.TestCase):
    def test_weights_from_log_and_no_auto_timing(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            path = "/different machine/[test]/L11.txt"
            line = "12-19 block_timings from " + path + " (sha256 " + "e" * 64 + "): fixed\n"
            (root / "driver.log").write_text(line)
            self.assertEqual(tx.weights_digest(root, path), "e" * 64)
            for invalid in (None, path[:-1]):
                with self.assertRaises(ValueError):
                    tx.weights_digest(root, invalid)
            (root / "driver.log").write_text(line * 2)
            with self.assertRaises(ValueError):
                tx.weights_digest(root, path)
            # Users pin block_timings in the example for benchmarks. Never
            # launch an actual solver from selftest when that card was edited.
            card = root / "unweighted.toml"
            card.write_text("[skydive]\n")
            with patch.object(tx.subprocess, "run") as launch, self.assertRaisesRegex(ValueError, "weights"):
                tx.measure(card, root / "out")
            launch.assert_not_called()
            self.assertFalse((root / "out").exists())

    def test_timers_and_critical_worker(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            for name, t in zip(tx.NAMES, (1, 4, 2)):
                (root / (name + ".json")).write_text(json.dumps(dict(
                    setup_s=0., build_s=t, convert_s=1/t, memory_s=0.,
                    history=[dict(build_s=t, export_s=1/t)])))
            for mode in ("files", "memory"):
                self.assertEqual(sum(tx.critical(root, mode).values()), 4.25)
            mean = {k: float(k in ("total", "grid")) for k in tx.timing.STAGES}
            row = dict(ranks=1, iterations=1, sum_s=mean, mean_s=mean, input_mean_s=.25,
                       nested_input_mean_s=.1, panels_mean=1)
            log = root / "solver.err"
            log.write_text("BOOTLAB_STAGE_TIMING " + json.dumps(row))
            self.assertEqual(tx.stage(log)["nested_input_mean_s"], .1)
            log.write_text("BOOTLAB_STAGE_TIMING " + json.dumps(row | dict(nested_input_mean_s=.4)))
            with self.assertRaisesRegex(ValueError, "input timers"):
                tx.stage(log)

    def test_mismatches_are_not_a_speedup(self):
        versions = {k + "_sha256": "0" * 64 for k in ("generator", "dynamical_sdp", "sdpx_switches", "sif")}
        data = dict(wall_s=10., endpoint=["1", "2"], gap="0", weights_sha256="a",
                    solution_sha256="b", inputs={"m": "c"}, versions=versions)
        row = dict(node="a", seconds={}, gradient=["1", "2"])
        baseline = data, [row], [{"c": "same"}], [], {}
        def run(update=None, field=None, digest="same"):
            test = data | {"wall_s": 5.} | (update or {})
            candidate = row | dict(node="b", seconds={"pmp": 1}) | (field or {})
            other = test, [candidate], [{"c": digest}], [], {}
            with patch.object(tx, "inspect", side_effect=[baseline, other]):
                return tx.compare(None, None)
        self.assertEqual(run()["speedup"], 2.)
        for change in ("inputs", "weights_sha256", "solution_sha256", "gap", "endpoint"):
            with self.subTest(change=change), self.assertRaises(ValueError):
                run({change: "changed"})
        with self.assertRaisesRegex(ValueError, "gradient"):
            run(field={"gradient": ["2", "1"]})
        with self.assertRaisesRegex(ValueError, "contents"):
            run(digest="changed")
        with self.assertRaisesRegex(ValueError, "generator_sha256"):
            run({"versions": versions | {"generator_sha256": "1" * 64}})
