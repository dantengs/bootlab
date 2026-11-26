"""The text a person reads (report.py): numbers cut for reading, the step row and its events, the start block,
run.toml written again only when it changed, summary.md. python -m unittest discover -s tests"""
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bootlab import cli, inputs, report  # noqa: E402

EXAMPLE = ROOT / "examples" / "ising" / "run.toml"
LONG = "1.7161537669848985925958483546608385259064515583572591851768171146923840087383795976"


def record(step, **kw):
    return {"step": step, "x": [LONG, "0.5", "0.25"], "verdict": "stepped", "navigator": "-1.2822628818796e-30",
            "gap": "7.702387795101295e-31", "gap_threshold": "1e-30", "ext_step": ["4.7e-12", "-1e-13", "0"],
            "precision": 1024, "jump": 2, "call_iterations": 3, "seconds": {"pmp": 210.7, "sdp": 81.6, "dive": 156.4},
            **kw}


class Numbers(unittest.TestCase):
    def test_cut(self):
        self.assertEqual(report.num("-1.2822628818796e-30", sign=True), "-1.282e-30")
        self.assertEqual(report.num(None), "-")
        self.assertEqual(report.sig(LONG), "1.71615376698")
        self.assertEqual(report.sig("0.5194"), "0.5194")
        self.assertEqual(report.short_numbers(f"gap {LONG}e-23: back"), "gap 1.71615e-23: back")
        self.assertEqual(report.short_numbers("cos 0.99805635"), "cos 0.99805635")

    def test_digits_to_tell(self):
        self.assertEqual(report.digits_to_tell(["1.716159199", "1.716159199", "1.716159189"]), 10)
        self.assertEqual(report.digits_to_tell(["1", "2"]), 6)
        self.assertEqual(report.digits_to_tell(["1", "1" + "." + "0" * 30 + "1"]), 16)


class Rows(unittest.TestCase):
    def test_row_and_header_aligned(self):
        coords = ["deltaV", "deltaS", "deltaT"]
        w = report.watched(coords, ["0", "-1", "0"])
        self.assertEqual(w, [1])
        head, row = report.step_header(coords, w), report.step_row(record(108), w, 3)
        self.assertEqual(len(head), len(row))
        self.assertEqual(row.split()[:9], ["108", "1024", "step", "-1.282e-30", "7.702e-31", "1.00e-30", "3", "2",
                                           "9.4e-12"])
        self.assertIn("0.5", row)
        self.assertEqual(report.watched(["a", "b", "c", "d"], []), [])        # more than three, no direction
        self.assertEqual(report.watched(coords, []), [0, 1, 2])

    def test_events(self):
        line = record(25, precision=1024, precision_next=512, precision_state="low",
                      precision_note=f"10 healthy calls; gap {LONG}e-23: back to 512 bits",
                      jump_note="cos 0.99; N changed sign after a step 2 times ahead: no more large steps")
        self.assertEqual(report.events(line), [
            "precision 1024 -> 512 bits (low): 10 healthy calls; gap 1.71615e-23: back to 512 bits",
            "large steps: N changed sign after a step 2 times ahead: no more large steps"])
        self.assertEqual(report.events(record(3, jump_note="cos 0.99")), [])


class Start(unittest.TestCase):
    def test_problem_items(self):
        p = inputs.load(EXAMPLE)
        x = dict(zip(p.coords, p.run["skydive"]["start"]))
        text = "\n".join(report.problem_items(p, x, 0, report.watched(p.coords, [])))
        self.assertIn("3 coordinates: deltaSig deltaEps theta", text)
        self.assertIn("step 1 at 0.519 1.4 0.956", text)
        self.assertIn("boundary direction none", text)
        self.assertIn("each step's x to 12 digits", text)

    def test_run_toml_only_when_changed(self):
        d = Path(tempfile.mkdtemp())
        (d / "run.toml").write_text("a = 1\n")
        r = SimpleNamespace(log=lambda m: report.emit(d, m, echo=False), detail=lambda m: report.emit(d, m, echo=False))
        cli.log_run_toml(r, d)
        cli.log_run_toml(r, d)
        (d / "run.toml").write_text("a = 2\n")
        cli.log_run_toml(r, d)
        log = (d / "driver.log").read_text()
        self.assertEqual(log.count("a = 1"), 1)
        self.assertIn("unchanged since the last start", log)
        self.assertIn("changed since the last start: sha256", log)
        self.assertEqual(log.count("a = 2"), 1)

    def test_echo(self):
        d = Path(tempfile.mkdtemp())
        buf = io.StringIO()
        with redirect_stdout(buf):
            report.emit(d, "shown")
            report.emit(d, "   detail", echo=False)
        self.assertNotIn("detail", buf.getvalue())
        self.assertEqual(len((d / "driver.log").read_text().splitlines()), 2)


class Summary(unittest.TestCase):
    def test_summary_md(self):
        run = {"coords": {"names": ["deltaV", "deltaS", "deltaT"]}, "inputs": {"model": "model.json"},
               "numerics": {"lambda": 11}, "skydive": {"start": [LONG, "0.5", "0.25"],
                                                       "find_boundary_direction": ["0", "-1", "0"]}}
        lines = [record(1), record(2, x=[LONG[:-30] + "1", "0.5", "0.25"],
                                       precision_note="optimal at 512 bits", precision_next=1024)]
        text = "\n".join(report.summary_md("r", run, lines, None, "not finished"))
        self.assertIn("- boundary direction: -deltaS", text)
        self.assertIn("| 1 | 1024 | stepped | -1.2823e-30 |", text)
        self.assertIn("- step 2: precision 1024 -> 1024 bits: optimal at 512 bits", text)
        self.assertIn("Time: the run's steps", text)

    def test_summary_keeps_accepted_points_and_counts_all_call_time(self):
        run = inputs.load(EXAMPLE).run
        accepted = {"find_minimum": True, "seconds": {"dive": 60}}
        lines = [record(1, **accepted),
                 record(2, find_minimum=False, precision_state="confirm", seconds={"dive": 60}),
                 record(2, **accepted),
                 record(3, find_minimum=False, precision_state="confirm", precision_note="discarded confirmation",
                        jump_retry={"m": 4, "step": 2}, jump_note="cos 1.0; back: m = 8 -> 4", seconds={"dive": 60}),
                 record(4, verdict="aborted", reason="aborted retry", seconds={"dive": 60}),
                 record(4, find_minimum=False, seconds={"dive": 60})]
        summary = report.summary_md("r", run, lines, None, "not finished")
        table = [s.split(" | ")[0] for s in summary if s.startswith("| ")][1:]
        self.assertEqual(table, ["| 1", "| 2", "| 4"])
        self.assertIn("- step 3: large steps: back: m = 8 -> 4", summary)
        self.assertIn("- step 4: aborted retry", summary)
        self.assertTrue(any(s.startswith("- step 4: findMinimumQ false for the first time") for s in summary))
        self.assertNotIn("discarded confirmation", "\n".join(summary))
        self.assertTrue(any(s.startswith("Time: the run's steps 6 min 0 s") for s in summary))

    def test_position_uses_the_accepted_points_and_preserves_small_components(self):
        run = inputs.load(EXAMPLE).run
        prefix = "1." + "0" * 49

        def point(offset):
            return [prefix + str(offset), "0.5", "0.25"]

        final = record(6, x=point(4), verdict="optimal")
        records = [record(1, x=point(0), ext_step=["1e-50", "0", "0"], jump=8,
                          ext_step_plus=["+1.23e-40", "-0", "0"]),
                   record(2, x=point(8), jump_retry={"m": 4, "step": 1, "record": 1}),
                   record(3, x=point(4), jump_retry={"m": 2, "step": 1, "record": 1}),
                   record(4, x=point(2), precision=512, precision_next=1024, precision_state="confirm",
                          ext_step_plus=["9", "0", "0"]),
                   record(4, x=point(2), ext_step_plus=["8", "0", "0"]),
                   record(4, x=point(2), ext_step_plus=["3e-40", "0", "0"]),
                   record(5, x=point(5), verdict="optimal", precision=512, precision_next=1024),
                   record(5, x=point(5), ext_step=["-1e-50", "0", "0"], alpha_d="0.1"), final, final]
        self.assertEqual(report.accepted_records(records), [1, 6, 8, 10])
        position = report.end_position(records, final["x"])
        self.assertTrue(position["at_result"])
        self.assertEqual(position["last_record"], 10)
        moves = position["moves"]
        self.assertEqual([(move["from_record"], move["to_record"]) for move in moves], [(1, 6), (6, 8), (8, 10)])
        self.assertEqual([move["ext_step_plus"] for move in moves],
                         [["+1.23e-40", "-0", "0"], ["3e-40", "0", "0"], None])
        tiny = "0." + "0" * 49
        self.assertEqual([move["displacement"] for move in moves],
                         [[tiny + "2", "0", "0"], [tiny + "3", "0", "0"], ["-" + tiny + "1", "0", "0"]])
        summary = report.summary_md("r", run, records, {"x": final["x"]}, "converged")
        self.assertIn("| 1 → 4 | deltaSig | +1.23e-40 | +2.00000000e-50 |", summary)
        self.assertIn("| 5 → 6 | theta | not recorded | 0 |", summary)
        self.assertEqual(sum(row.startswith("| 6 | 1024 | optimal |") for row in summary), 1)

    def test_position_does_not_include_an_unsolved_result_point(self):
        records = [record(1, x=["1", "2", "3"]), record(2, x=["2", "2", "3"]),
                   record(3, x=["3", "2", "3"], verdict="aborted")]
        position = report.end_position(records, ["3", "2", "3"])
        self.assertFalse(position["at_result"])
        self.assertEqual(position["last_record"], 2)
        self.assertEqual([move["displacement"] for move in position["moves"]], [["1", "0", "0"]])
        text = "\n".join(report.position_md(["deltaV", "deltaS", "deltaT"], position))
        self.assertIn("The reported point is not the last accepted solve", text)
        self.assertIn("empirical position scales, not coordinate error bounds", text)

    def test_summary_pairs_old_stdout_with_the_accepted_origin(self):
        origin = record(2, x=["2", "0", "0"], find_minimum=False, iterations=17, primal=LONG, dual="1", gap="0.7")
        low = {**origin, "precision": 512, "precision_state": "confirm"}
        rejected = {**origin, "step": 3, "x": ["9", "0", "0"], "jump_retry": {"step": 2, "m": 1}}
        last = record(4, x=["3", "0", "0"])
        first = record(1, x=["1", "0", "0"], ext_step_plus=["+1.20e-03", "0", "0"])
        lines = [first, low, origin, rejected, last]
        text = ("Elemental precision = 1024\next-step_plus=+4.00E-42 -0 2.30\n"
                "-----met criteria to update sdp input files-----\n"
                f"primalObjective = {LONG}\ndualObjective = 1\ndualityGap = 0.7\ntotalIteration so far = 17\n")
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            stdout = directory / "steps/2/dynamical_sdp.out"
            stdout.parent.mkdir(parents=True)
            stdout.write_text(text)
            archived = directory / "steps/2-512bits/dynamical_sdp.out"
            archived.parent.mkdir()
            archived.write_text(text.replace("1024", "512"))
            (directory / "run.toml").write_bytes(EXAMPLE.read_bytes())
            (directory / "solves.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines))
            result = {"status": "unfinished", "reason": "unfinished: max steps", "steps": 4, "x": ["4", "0", "0"]}
            (directory / "result.json").write_text(json.dumps(result))
            saved = {path: path.read_bytes() for path in directory.rglob("*") if path.is_file()}
            with redirect_stdout(io.StringIO()) as console:
                cli.main(["summary", folder])
            self.assertIn("ext-step_plus on 2/2", console.getvalue())
            summary = (directory / "summary.md").read_text()
            self.assertIn("| 1 → 2 | deltaSig | +1.20e-03 |", summary)
            self.assertIn("| 2 → 4 | deltaSig | +4.00E-42 | +1.00000000e+0 |", summary)
            self.assertIn("reported point is not the last accepted solve", summary)
            self.assertNotIn("| 3 | 1024 | stepped |", summary)
            self.assertEqual(saved, {path: path.read_bytes() for path in saved})

            def raw(history):
                return report.end_position(history, result["x"], directory)["moves"][-1]["ext_step_plus"]

            self.assertIsNone(raw([first, origin.copy(), origin, last]))
            self.assertIsNone(raw([first, origin, {**rejected, "step": 2}, last]))
            for bad in (text.replace("1024", "512"), text.replace(LONG, LONG[:-1]), text.replace("= 17", "= 18"),
                        text + text, text.split("-----")[0], text.replace("ext-step_plus", "ext-step_zero")):
                with self.subTest(stdout=bad):
                    stdout.write_text(bad)
                    self.assertIsNone(raw(lines))
            stdout.unlink()
            self.assertIsNone(raw(lines))

    def test_optimal_at_the_start_has_no_position_step(self):
        first = record(1, verdict="optimal")
        position = report.end_position([first], first["x"])
        self.assertEqual(position, {"last_record": 1, "at_result": True, "moves": []})
        self.assertIn("No move between accepted points was recorded.", report.position_md([], position))

    def test_only_a_precision_increase_defers_an_optimal_arrival(self):
        first = record(1, x=["1", "0", "0"])
        trial = record(2, x=["2", "0", "0"], verdict="optimal", precision=512, precision_next=1024)
        full = {**trial, "precision": 1024, "precision_next": 512}
        self.assertEqual(report.accepted_records([first, trial]), [1])
        self.assertEqual(report.accepted_records([first, trial, full]), [1, 3])


if __name__ == "__main__":
    unittest.main()
