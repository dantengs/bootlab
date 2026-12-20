"""The generator's input and environment (docs/en/interfaces.md sections 6-7), without a cluster:
python -m unittest discover -s tests (from the repository root)."""
import json
import subprocess
import sys
import tempfile
import time
import unittest
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"   # tools/make_test_fixture.py
sys.path.insert(0, str(ROOT / "src"))

from bootlab import execute, inputs, pmp, skydive  # noqa: E402
from bootlab.numbers import frac  # noqa: E402

EXAMPLE = ROOT / "examples" / "ising" / "run.toml"


class Request(unittest.TestCase):
    def test_request(self):
        """bt's model section, coordinates as exact JSON numbers in the model's order, bt's spectrum section."""
        p = inputs.load(EXAMPLE)
        x = "0.5181489000000000000000000000000000000000000000001"
        pts = {"c": {"deltaSig": x, "deltaEps": "1.4", "theta": "0.956"}}
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            text = pmp.write_request(p, Path("/m/model.json"), pts, out, Path("/b"), 64).read_text()
        self.assertIn(f"{x},", text)            # every digit, as a number, not a string
        req = json.loads(text)
        self.assertEqual(req["model"], {"name": "data", "file": str(Path("/m/model.json")), "lambda": 11,
                                        "blockPreset": "simpleboot"})
        self.assertEqual(req["objective"], "navigator")
        self.assertEqual(req["cores"], 64)
        pt = req["points"][0]
        self.assertEqual(pt["name"], "c")
        self.assertEqual(len(pt["coords"]), 3)
        self.assertEqual(pt["spectrum"], {"twistGap": 0, "isolated": [],
                                          "gaps": [{"channel": "rep1+", "spins": [0], "gap": 3},
                                                   {"channel": "rep2+", "spins": [0], "gap": 3}]})

    def test_precision_of_the_call(self):
        """Below the problem's precision (a mixed precision call) the generator works at the call's; at it, the
        request is the one without bits."""
        p = inputs.load(EXAMPLE)          # Lambda 11: solver 785 bits, blocks 1024 (simpleboot's preset)
        pts = {"c": {"deltaSig": "0.518", "deltaEps": "1.4", "theta": "0.956"}}
        with tempfile.TemporaryDirectory() as d:
            model = {b: json.loads(pmp.write_request(p, Path("/m/model.json"), pts, Path(d) / str(b), Path("/b"), 64,
                                                     b).read_text())["model"] for b in (None, 512, 785)}
        self.assertEqual(model[None], model[785])
        self.assertNotIn("blockPrecision", model[785])
        self.assertEqual(model[512], {**model[785], "blockPrecision": 512})
        p.numerics["block_precision"] = 400
        self.assertEqual(pmp.model_section(p, Path("/m"), 512)["blockPrecision"], 400)
        self.assertEqual(pmp.model_section(p, Path("/m"), 785)["blockPrecision"], 400)

    def test_generator_in_the_image(self):
        """The generator runs in the image like the other programs: apptainer exec of site.toml's sif, the
        generator's path there, the driver's environment (no bt site scripts or libraries from the host)."""
        site = execute.load_site("lab", FIXTURES)
        node = execute.Node("h-1", "amd1", 128, 253099)
        seen = {}

        class Done:
            def wait(self):
                return 0

        def start(cmd, log, env=None):
            seen["cmd"], seen["env"] = [str(c) for c in cmd], env
            return Done()

        with mock.patch.object(execute, "start", start):
            pmp.generate(site, node, Path("/r/request.json"), Path("/l/generator"))
        cmd = seen["cmd"]
        i = cmd.index("apptainer")
        self.assertEqual(cmd[i:i + 2], ["apptainer", "exec"])
        self.assertEqual(cmd[cmd.index(site.sif) + 1:], [site.generator, "pmp", str(Path("/r/request.json"))])
        self.assertEqual(site.generator, "/opt/bootlab/bin/generator")
        self.assertIn("--cpus-per-task=128", cmd)
        self.assertIsNone(seen["env"])
        self.assertNotIn("--mpi=pmix", cmd)

    def test_wide_skydive_request_and_isolation(self):
        problem = inputs.load(EXAMPLE)
        problem.run["skydive"]["infinitesimal"] = "1e-40"
        site = replace(execute.load_site("lab", FIXTURES), generator_wide="/custom/bin/generator-wide")
        node = execute.Node("h-1", "amd1", 128, 253099)
        bits = problem.solver_precision()
        center = {**skydive.start_state(problem)["x"],
                  "deltaSig": "0.5181489000000000000000000000000000000000000000001"}

        def start(cmd, log):
            request = Path(cmd[-1])
            self.assertEqual(cmd[cmd.index(site.sif) + 1:], [site.generator_wide, "pmp", str(request)])
            req = json.loads(request.read_text(), parse_float=Decimal)
            self.assertEqual(Path(req["blocks"]), scratch / "wide" / "blocks" / f"p{bits}")
            self.assertEqual(req["points"][0]["coords"], list(map(Decimal, center.values())))
            for index, point in enumerate(req["points"][1:]):
                self.assertEqual(point["name"], f"plus_{index}")
                delta = [frac(value) - frac(orig) for value, orig in zip(point["coords"], center.values())]
                self.assertEqual(delta, [frac("1e-40") if column == index else 0 for column in range(len(center))])
            for point in req["points"]:
                path = request.parent / point["name"] / "pmp.nsv"
                path.parent.mkdir()
                path.write_text("")
            return SimpleNamespace(poll=lambda: 0)

        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory)
            scratch = run_dir / "scratch"
            ordinary = [scratch / "blocks" / f"p{bits}" / "table", scratch / "step_1" / "pmp" / "c" / "pmp.nsv"]
            for path in ordinary:
                path.parent.mkdir(parents=True)
                path.write_text("ordinary")
            run = skydive.Run(problem, site, node, run_dir, scratch)
            run.model_file.write_text(json.dumps(problem.model))
            with mock.patch.object(execute, "start", side_effect=start) as launch, \
                    mock.patch.object(execute, "job_seconds_left", return_value=3600):
                step, _, lists = run.make_pmps(1, center, bits)
                self.assertEqual(run.solver_options(bits, "1e-20")[1]["externalParamInfinitestimal"], "1e-40")
            self.assertEqual(launch.call_count, 1)
            self.assertEqual(step, scratch / "wide" / "step_1")
            self.assertEqual(list(lists), ["c", "plus_0", "plus_1", "plus_2"])
            self.assertEqual([path.read_text() for path in ordinary], ["ordinary", "ordinary"])

    def test_labels(self):
        with tempfile.TemporaryDirectory() as d:
            nsv = Path(d) / "pmp.nsv"
            nsv.write_text("/j/continuum_rep1+_l0_d3_mat_ab12.json\0/j/objective_x.json\0"
                           "/j/isolated_rep2+_l2_u0.5_mat_cd.json\0")
            got = pmp.labels(nsv)
        self.assertEqual([(x["kind"], x["channel"], x["spin"], x["delta"], x["relative_to_unitarity"]) for x in got],
                         [("continuum", "rep1+", 0, "3", False), ("isolated", "rep2+", 2, "0.5", True)])


class GeneratorLog(unittest.TestCase):
    routine = (b'[Wed 11/18/26 16:41:29] Deployed worker: ( ServiceId "3" , JobName "3" )\n'
               b'[Wed 11/18/26 16:41:30] Acquired worker: (ServiceId "3",JobName "3",pid://node:44739:0:8)\n'
               b'[Wed 11/18/26 16:41:30] Worker finished: ( ServiceId "3" , JobName "3" )\n')

    def setUp(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.log = folder / "generator"
        self.stderr = self.log.with_suffix(".err")
        self.request = folder / "request.json"
        self.request.write_text(json.dumps({"blocks": str(folder / "blocks")}))
        self.enterContext(mock.patch.object(execute, "STALL_POLL_SECONDS", 0.1))

    def proc(self, repeats, delay, diagnostic, code):
        script = (f"import os, time\nfor worker in range({repeats}):\n"
                  f"    os.write(2, {self.routine!r})\n    time.sleep({delay})\n"
                  f"os.write(2, {diagnostic!r})\nraise SystemExit({code})")
        with self.stderr.open("wb") as stream:
            return subprocess.Popen([sys.executable, "-c", script], stderr=stream)

    def test_progress_remains_visible_until_exit(self):
        diagnostic = (b"pmp: blocks done at 25 s\r\n"
                      b'[Wed 11/18/26 16:41:30] Worker finished: ( ServiceId "3" , JobName "3" ): warning\n'
                      b"warning: unmapped channel \xff")
        with self.proc(6, 0.4, diagnostic, 0) as proc:
            pmp.wait_generator(proc, self.request, self.log, 1.5, time.time())
        self.assertEqual(self.stderr.read_bytes(), b"pmp: 18 routine worker messages omitted\n" + diagnostic)

    def test_failed_call_keeps_its_full_log(self):
        diagnostic = b"failed to build block table for point c\n"
        with self.proc(1, 0, diagnostic, 7) as proc, self.assertRaises(execute.StepFailed) as failure:
            pmp.wait_generator(proc, self.request, self.log, 1.5, time.time())
        self.assertNotIsInstance(failure.exception, execute.Stalled)
        self.assertEqual(str(failure.exception), f"generator exit 7; see {self.stderr}")
        self.assertEqual(self.stderr.read_bytes(), self.routine + diagnostic)

    def test_wide_call_uses_the_same_log_policy(self):
        site = execute.load_site("lab", FIXTURES)
        node = execute.Node("h-1", "amd1", 128, 253099)
        diagnostic = b"generator diagnostic\n"

        def wide_call(code):
            with self.proc(1, 0, diagnostic, code) as proc, mock.patch.object(execute, "launch", return_value=proc):
                pmp.generate(site, node, self.request, self.log, 1.5, wide=True)

        wide_call(0)
        self.assertEqual(self.stderr.read_bytes(), b"pmp: 3 routine worker messages omitted\n" + diagnostic)
        with self.assertRaises(execute.StepFailed) as failure:
            wide_call(127)
        self.assertEqual(str(failure.exception), f"wide scalar generator {site.generator_wide} exit 127; see {self.stderr}")
        self.assertEqual(self.stderr.read_bytes(), self.routine + diagnostic)


if __name__ == "__main__":
    unittest.main()
