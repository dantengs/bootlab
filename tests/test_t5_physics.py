"""Regression cases for solver evidence, archive portability and EFM reconstruction."""
import json
import shutil
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bootlab import efm, execute, scan, skydive_endpoint as endpoint, skydive_journal as journal
from bootlab import skydive_state as state, solver_contract, solver_io as io
from bootlab.replay_backend import ReplayBackend, recorded_request

ARCHIVE = ROOT / "tests" / "fixtures" / "solver_contract" / "ising_l11" / "optimal"


def output(primal="1", dual="1", gap="0", error="1e-40"):
    return (f'terminateReason = "{io.PRIMAL_DUAL_OPTIMAL}";\n'
            f"primalObjective = {primal};\ndualObjective = {dual};\ndualityGap = {gap};\n"
            f"primalError = {error};\ndualError = {error};\nSolver runtime = 3;\n")


class Certificates(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.row = dict(point=0, x=["1"], reason=scan.OPTIMUM, verdict="optimal", primal="1", dual="1", gap="0")
        self.problem = SimpleNamespace(run={"solver": {"primalErrorThreshold": "1e-30",
                                                       "dualErrorThreshold": "1e-30"}},
                                       objective={"kind": "bound"})

    def test_archived_fields_and_call_precision(self):
        request = recorded_request(ARCHIVE)
        raw = io.read_kv(ARCHIVE / "out" / "out.txt")
        dive = io.read_dive(ARCHIVE / "out", 0, solver=request.solver)
        self.assertEqual(state.optimal_ending(dive.primal, dive.dual, True, dive.reason, dive.gap,
                                               request.gap_threshold), ("converged", "allowed"))
        result = solver_contract.SolveResult.from_dive(dive, request, raw_output=raw)
        solver_contract.check_result(result, result.effective, 3)
        with self.assertRaises(io.SolverFormatError):
            solver_contract.check_result(solver_contract.SolveResult.from_dive(dive, request), result.effective, 3)
        for key in ("primal_error", "dual_error"):
            for value in (None, "-1e-80", "1e-8", "NaN", "Infinity"):
                with self.subTest(key=key, value=value), self.assertRaises(io.SolverFormatError):
                    solver_contract.check_result(replace(result, **{key: value}), result.effective, 3)

    def test_skydive_and_efm_reject_excessive_residuals(self):
        out = self.root / "out"
        shutil.copytree(ARCHIVE / "out", out)
        (out / "y.txt").write_text("0 1\n")
        for error in ("5", "-1", "NaN", "inf", "junk"):
            (out / "out.txt").write_text(output(error=error))
            with self.subTest(error=error), self.assertRaises(io.SolverFormatError):
                io.read_dive(out, 0)
            with self.subTest(error=error), self.assertRaises(execute.StepFailed):
                efm.read_out(out)
        (out / "out.txt").write_text(output(error="1e-20"))
        self.assertEqual(io.read_dive(out, 0).verdict, "optimal")
        with self.assertRaises(io.SolverFormatError):
            io.read_dive(out, 0, solver=self.problem.run["solver"])
        with self.assertRaises(execute.StepFailed):
            efm.read_out(out, self.problem.run["solver"])

    def test_receipt_without_residuals_remains_readable_for_replay_only(self):
        from test_solver_backends import RecordedSkydiveCase
        case = shutil.copytree(ARCHIVE, self.root / "archive")
        summary = case / "out" / "out.txt"
        summary.write_text("".join(line for line in summary.read_text().splitlines(True) if "Error" not in line))
        request = RecordedSkydiveCase.local_request(self, case)
        replay = ReplayBackend(case, solver_contract.Capabilities.current_single_mu("0.1"), from_receipt=True)
        result = replay.solve(request)
        self.assertEqual((result.primal_error, result.dual_error), (None, None))
        solver_contract.check_result(result, result.effective, 3)
        with self.assertRaises(io.SolverFormatError):
            solver_contract.check_result(replace(result, replay=None), result.effective, 3)
        with self.assertRaises(io.SolverFormatError):
            solver_contract.check_result(replace(result, primal_error="5"), result.effective, 3)

    def test_single_side_only_requires_the_proven_residual(self):
        io.check_residuals({"primalError": "0", "dualError": "2"}, io.PRIMAL_FEASIBLE, {}, required=True)
        with self.assertRaises(io.SolverFormatError):
            io.check_residuals({"primalError": "0", "dualError": "2"}, io.DUAL_FEASIBLE, {}, required=True)

    def test_scan_requires_residuals_and_binds_recovery_to_the_same_point(self):
        self.assertFalse(scan.complete(self.row, "bound", primal_error_threshold="1e-30"))
        self.assertFalse(scan.verified(self.row, self.problem, self.root))
        path = self.root / "out.txt"
        path.write_text(output())
        self.assertTrue(scan.verified(self.row, self.problem, self.root))
        for bad in (output(error="1e-20"), output(primal="2", dual="2"),
                    output().replace("dualError = 1e-40;\n", "")):
            path.write_text(bad)
            self.assertFalse(scan.verified(self.row, self.problem, self.root))
        path.write_text(output())
        (self.root / "solve.json").write_text(json.dumps({"point": 1, "x": ["1"]}))
        self.assertFalse(scan.verified(self.row, self.problem, self.root))
        forged = dict(self.row, primal_error="1e-20", dual_error="0", limits={"primal_error_threshold": "1"})
        self.assertFalse(scan.verified(forged, self.problem, self.root))

    def test_gap_normalization_threshold_and_sign(self):
        row = dict(self.row, primal="1.0001e-20", dual="0", gap="9.999e-21")
        self.assertFalse(scan.complete(row, "bound", "1e-20"))
        self.assertFalse(io.objective_gap_consistent("0", "0", "5e-7"))
        self.assertTrue(io.objective_gap_consistent("3", "1", "0.5"))
        for builtin in (True, False):
            for p, d, gap, target in (("3", "1", "2", None), ("3", "1", "0.5", None),
                                       ("1", "3", "0.5", "1"), ("-1", "-2", "0", "1e-6")):
                self.assertEqual(state.optimal_ending(p, d, False, scan.OPTIMUM, gap, target,
                                                      builtin=builtin)[0], "stopped")
        self.assertFalse(state.reached_gap(scan.OPTIMUM, "0", None))

    def test_launcher_options_are_not_solver_options(self):
        problem = SimpleNamespace(numerics={"block_precision": 768}, solver_precision=lambda: 768, run={})
        cmd = self.root / "sdpb.cmd"
        prefix = "srun --exact --nodes=1 apptainer exec --bind '/data path' /opt/sdpb.sif mpirun -n 8 "
        cmd.write_text(prefix + "/bin/sdpb_3.0sky --precision 768 --sdpDir p")
        self.assertTrue(scan.legacy_options_match(self.root, problem))
        cmd.write_text(prefix + "sdpb --precision 768 --extraFlag --sdpDir p")
        self.assertFalse(scan.legacy_options_match(self.root, problem))

    def test_nested_archive_never_falls_back_to_a_sibling_or_the_old_host(self):
        old, new = (self.root / name / "endpoint" / "pmp" for name in ("old", "new"))
        for directory in (old, new):
            (directory / "parts" / "1").mkdir(parents=True)
            (directory / "parts" / "a.json").write_text("{}")
        (old / "parts" / "1" / "a.json").write_text('{"old":true}')
        (new / "pmp.nsv").write_text(f"{old}/parts/a.json\0{old}/parts/1/a.json\0")
        with self.assertRaises(FileNotFoundError):
            efm.resolve_pmp_parts(new)
        local = new / "parts" / "1" / "a.json"
        local.write_text('{"new":true}')
        parts = efm.resolve_pmp_parts(new)
        self.assertEqual(parts, [new / "parts" / "a.json", local])
        manifest = efm.local_manifest(new, self.root, parts)
        self.assertEqual(manifest.read_text(), "".join(f"{p}\0" for p in parts))
        self.assertIn(str(old), (new / "pmp.nsv").read_text())

    def test_endpoint_publication_preserves_duplicate_basenames_and_solver_defaults(self):
        files = [self.root / name / "a.json" for name in ("left", "right")]
        for i, path in enumerate(files):
            path.parent.mkdir()
            path.write_text(str(i))
        source = self.root / "pmp.nsv"
        source.write_text("".join(f"{p}\0" for p in files))
        out = self.root / "out"
        out.mkdir()
        run = SimpleNamespace(dir=self.root, node=SimpleNamespace(others=[]), ck_store=None,
                              bound_solver={"precision": "768", "primalErrorThreshold": "1e-30"})
        endpoint.keep_endpoint(run, source, out, 768)
        parts = efm.resolve_pmp_parts(self.root / "endpoint" / "pmp")
        self.assertEqual([p.read_text() for p in parts], ["0", "1"])
        self.assertEqual(io.solver_settings(SimpleNamespace(run={}, builtin=True), self.root), run.bound_solver)

    def test_continue_endpoint_uses_generated_defaults_and_rejects_invalid_solutions(self):
        self.problem.builtin = True
        self.problem.model = {"generator": "current"}
        site = SimpleNamespace(pmp2sdp="pmp2sdp_3.0sky", sdpb="sdpb_3.0sky",
                               generators={"current": {"pmp2sdp": "pmp2sdp_3.1.0", "sdpb": "sdpb_3.1.0"}})
        self.problem.run["solver"] = {"dualErrorThreshold": "1e-32"}
        end = self.root / "endpoint"
        ck, pmp = end / "checkpoint", end / "pmp"
        ck.mkdir(parents=True)
        (ck / "checkpoint.json").write_text('{"current":1,"backup":0}')
        (ck / "layout.json").write_text('{"precision":768,"ppn":4}')
        (pmp / "parts").mkdir(parents=True)
        part = pmp / "parts" / "a.json"
        part.write_text("{}")
        (pmp / "pmp.nsv").write_text(f"{part}\0")
        (pmp / "sdpb.args.json").write_text('["--primalErrorThreshold","1e-30","--dualErrorThreshold","1e-30"]')
        node = SimpleNamespace(cores=4, launcher="local")

        def solve(site, node, name, procs, sdp, out, ck, args, log):
            self.assertEqual(name, "sdpb_3.0sky")
            self.assertEqual(args[args.index("--primalErrorThreshold") + 1], "1e-30")
            self.assertEqual(args[args.index("--dualErrorThreshold") + 1], "1e-32")
            out.mkdir()
            (out / "out.txt").write_text(text)
            return code

        with mock.patch.object(execute, "run_sdpb", side_effect=solve), \
                mock.patch.object(execute, "build_sdps", return_value=({"c": pmp}, [])) as convert:
            for i, (code, text) in enumerate(((0, output()), (1, output()), (0, output(error="1e-20")),
                                               (0, output(primal="1e-20", dual="0", gap="1e-20")))):
                work = self.root / str(i)
                args = self.problem, site, node, self.root, work, "1e-30", lambda _: None
                if not i:
                    self.assertEqual(endpoint.continue_endpoint(*args), work / "out")
                    self.assertEqual(convert.call_args.kwargs["program"], "pmp2sdp_3.1.0")
                else:
                    with self.assertRaises(SystemExit):
                        endpoint.continue_endpoint(*args)
        old = self.root / "steps" / "3"
        old.mkdir(parents=True)
        (pmp / "sdpb.args.json").rename(old / "sdpb.args.json")
        (self.root / "result.json").write_text('{"steps": 3}')
        self.assertEqual(io.solver_settings(self.problem, self.root)["primalErrorThreshold"], "1e-30")

    def test_efm_continuation_cannot_publish_negative_iterations(self):
        run = SimpleNamespace(dir=self.root, p=SimpleNamespace(coords=["x"]), efm={"gap": "1e-30"},
                              solver_options=lambda *a: ({}, {}), log=lambda msg: None, efm_stage=mock.Mock())
        run.solve = lambda *a, **kw: (SimpleNamespace(to_dive=lambda: SimpleNamespace(iterations=299)), 1)
        with self.assertRaisesRegex(io.SolverFormatError, "decreased"):
            endpoint.efm_continue(run, {}, SimpleNamespace(iterations=300), {"precision": 768}, 4, 1,
                                  self.root, self.root / "pmp.nsv")
        run.efm_stage.assert_not_called()

    def test_unfinished_high_solve_is_retryable(self):
        run = SimpleNamespace(dir=self.root, efm={"gap": "1e-30"}, records=lambda: 1, log=lambda msg: None)
        dive = io.Dive("aborted", "unfinished: maxIterations exceeded", gap="1e-15")
        with mock.patch.object(efm, "check_available"):
            self.assertIsNone(endpoint.efm_stage(run, "high", self.root, self.root, 768, {}, dive, extra={}))
        self.assertTrue(run._efm_had_error)
        ref = {"stage": "high", "solve": {"gap": "1e-40"}}
        self.assertFalse(journal.spectra_present(self.root, [ref]))
        (self.root / "efm" / "high" / "spectrum.json").write_text('{"meta":{"solve":{"gap":"0"}}}')
        self.assertFalse(journal.spectra_present(self.root, [ref]))


@unittest.skipIf(efm.mpmath is None, "mpmath not available")
class EfmReconstruction(unittest.TestCase):
    def test_precision_and_exact_cutoffs(self):
        with efm.mp.workdps(9):
            matrix = efm.mp.eye(2)
            self.assertEqual(efm.pseudo_inverse(matrix), matrix)
        with efm.mp.workdps(120):
            self.assertEqual(efm.gap_class(efm.mpf("1e-21")), "provisional")
            self.assertEqual(efm.gap_class(efm.mpf("1e-30")), "final")
            self.assertEqual(efm.reliability(efm.mpf("1e-12"))[1], "doubtful")

    def test_mismatched_primal_equations_cannot_be_final(self):
        result = dict(out={"dualityGap": "1e-40"}, pmp={"blocks": []}, blocks=[],
                      primal_check="1.0", primal_check_other_sign="1.0")
        self.assertEqual(efm.tables(result, {}, {})["class"], "incomplete")
        result["primal_check_other_sign"] = "1e-48"
        self.assertEqual(efm.tables(result, {}, {})["class"], "final")

    def test_64_bit_solve_keeps_a_nonzero_rank(self):
        from test_efm import BlockSupport
        with efm.mp.workdps(80):
            block = ("continuum_c_l0_d3.0", [[[0, 1]]], [[efm.mpf("0.75")]], 0)
            result, _ = BlockSupport.spectrum(self, [block], bits=64)
        self.assertEqual(result["meta"]["precision (bits)"], 64)
        self.assertEqual(result["rows"][0]["rank"], 1)

    def test_empty_minima_at_small_amplitude_is_incomplete(self):
        from test_efm import BlockSupport
        with efm.mp.workdps(80):
            block = ("continuum_c_l0_d1.0", [[["0.64", "-1.6", "1"]]], [[efm.mpf("1e-9")]], efm.mpf("0.8"))
            result, report = BlockSupport.spectrum(self, [block])
        self.assertEqual(result["class"], "incomplete")
        self.assertIn("unexplained primal support", report)
