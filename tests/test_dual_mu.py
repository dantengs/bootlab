"""Synthetic dual-mu guards. No solver process or binary checkpoint required."""
from dataclasses import replace
from pathlib import Path
from unittest import mock

from test_solver_backends import RecordedSkydiveCase, STEP
from bootlab import builtin, skydive
from bootlab.dual_mu_backend import check_hop
from bootlab.errors import SolverFormatError, StepFailed
from bootlab.solver_contract import SolveResult, sizing_gap
from bootlab.solver_io import Dive
from bootlab.solver_modes import DualMu, option_errors


class DualMuGuards(RecordedSkydiveCase):
    def setUp(self):
        super().setUp()
        self.enterContext(mock.patch("bootlab.dual_mu_deploy.verify_binary"))  # synthetic solver
        self.site.dual_mu_solver = "renamed"
        self.card = self.problem.run
        self.opts = self.card["skydive"]
        self.opts["dual_mu"] = True
        self.card["solver"]["dualityGapThreshold"] = "1e-15"

    def driver(self, cls=skydive.Run, **options):
        return cls(self.problem, self.site, self.node, self.root, self.root / "scratch", **options)

    def test_target_order_and_termination(self):
        self.assertEqual(option_errors(self.card), [])
        with mock.patch.dict(self.opts, dual_mu_high_gap="1.00000001e-12"):
            self.assertIn("overlap", " ".join(option_errors(self.card)))
        for key, value in (("dual_mu", 1), ("dual_mu_low_gap", "0"), ("dual_mu_high_gap", "1e-12"),
                           ("dual_mu_high_gap", "1.000000000000000000001e-3"), ("dual_mu_low_gap", "NaN"),
                           ("dual_mu_cache_dir", 1), ("large_steps_dual_mu_growth", 1),
                           ("find_boundary_direction", ["1", "0", "0"])):
            with self.subTest(key=key, value=value), mock.patch.dict(self.opts, {key: value}):
                self.assertTrue(option_errors(self.card))
        self.card["solver"].clear()  # the scalar default threshold would stop before a hop
        with self.assertRaisesRegex(ValueError, "dualityGapThreshold"):
            self.driver()
        self.assertTrue(option_errors(self.card, builtin=True, generated={"dualityGapThreshold": "1e-12"}))
        self.card["solver"].update(dualityGapThreshold="1e-40", centeringRThreshold="1e-40")
        self.opts["dual_mu_low_gap"] = "1e-30"
        self.assertIn("gap_threshold_tighten", " ".join(option_errors(self.card)))
        self.opts["gap_threshold_tighten"] = False
        self.assertEqual(option_errors(self.card), [])
        self.card["dynamical"]["centeringRThreshold"] = "1e-40"
        self.assertIn("only one section", " ".join(option_errors(self.card)))

    def test_driver_owned_flags_and_abbreviations_are_rejected(self):
        for gamma in ("0", "1", "1.01", "NaN"):
            with mock.patch.dict(self.card["solver"], stepLengthReduction=gamma):
                self.assertIn("stepLengthReduction", " ".join(option_errors(self.card)))
        for section in ("solver", "dynamical"):
            for key in ("dualCacheLowGap", "dualCacheDirectory", "dualCacheL", "paramFile",
                        "finiteDualityGapTarget", "maxClimbingSteps", "findBoundaryDirection"):
                with self.subTest(section=section, key=key), mock.patch.dict(self.card[section], {key: "1"}):
                    self.assertTrue(option_errors(self.card))
            with mock.patch.dict(self.card[section], centeringRThreshold="1e-12"):
                self.assertIn("centeringRThreshold", " ".join(option_errors(self.card)))

    def test_stable_centering_requires_an_explicit_adaptive_card(self):
        for adaptive, value in ((False, True), (True, 1), (True, "True")):
            with mock.patch.dict(self.opts, dual_mu_adaptive=adaptive, dual_mu_stable_centering=value):
                self.assertTrue(option_errors(self.card))
        for dual in (False, True):
            self.opts.update(dual_mu=dual)
            for key in ("stableDualCentering", "stableDual", "stableDualC=True"):
                for section in ("solver", "dynamical"):
                    with mock.patch.dict(self.card[section], {key: True}):
                        self.assertTrue(option_errors(self.card))
                self.assertTrue(option_errors(self.card, generated={key: True}))

    def test_stable_flag_is_private_and_only_emitted_for_active_dual_calls(self):
        request = replace(self.local_request(STEP), gap_upper_limit="1e-3",
                          dual_targets=dict(high_gap="1e-10", low_gap="1e-12"))
        for adaptive, stable in ((False, False), (True, False), (True, True)):
            self.opts.update(dual_mu_adaptive=adaptive, dual_mu_stable_centering=stable)
            backend = self.driver().backend
            with mock.patch.object(backend.solver, "solve", side_effect=InterruptedError) as start:
                for call in (request, replace(request, step="efm"),
                             replace(request, dual_targets={"stage": "single"})):
                    with self.assertRaises(InterruptedError):
                        backend.solve(call)
                    dyn = start.call_args.args[0].dynamical
                    self.assertEqual(dyn.get("stableDualCentering"), True if stable and call is request else None)
                self.assertNotIn("stableDualCentering", request.dynamical)
                with self.assertRaisesRegex(StepFailed, "private"):
                    backend.solve(replace(request, solver={**request.solver, "stableDualC": True}))

    def test_program_requires_site_or_generator_declaration(self):
        with self.assertRaisesRegex(ValueError, "capabilities"):
            self.driver(backend=mock.Mock(capabilities=self.caps))
        self.site.dynamical_sdp = "dynamical_sdp_dual_mu"
        self.site.dual_mu_solver = None
        with self.assertRaisesRegex(SystemExit, "dual_mu_solver"):
            self.driver()
        self.site.dual_mu_solver = "renamed"
        self.assertEqual(self.driver().backend.solver.program, "renamed")
        self.problem.model.update(format="bootlab-builtin/1", generator="g")
        self.site.generators["g"] = dict(pmp2sdp="pmp", dynamical_sdp="plain", dual_mu_solver="other")
        self.assertEqual(self.driver(builtin.Skydive).backend.solver.program, "other")
        self.opts["dual_mu_solver"] = "renamed"
        with self.assertRaisesRegex(SystemExit, "differs"):
            self.driver(builtin.Skydive)

    def test_effective_limit_and_threshold_avoid_early_termination(self):
        self.opts.update(gap_upper_limit="1e-22", gap_threshold_tighten=True, stop_on_negative=False)
        self.assertEqual(builtin.check_skydive(self.card, {"kind": "ope_bound"}), [])
        state = skydive.call_state(self.problem, {"prev_navigator": "9.9999997e-10"}, False, "9.9999999e-13")
        self.assertEqual(state["gap_threshold"], "9.9999999e-13")

    def test_retry_uses_fresh_private_cache_and_leaves_foreign_files(self):
        self.opts["dual_mu_cache_dir"] = "cache"
        backend = self.driver().backend
        old = self.root / "cache" / "dual-mu-old"
        old.mkdir(parents=True)
        req = self.local_request(STEP)
        with self.assertRaises(InterruptedError), backend.cache(req) as path:
            first = Path(path)
            (first / "rank0").touch()
            raise InterruptedError
        self.assertFalse(first.exists())
        with self.assertRaisesRegex(StepFailed, "replaced"), backend.cache(req) as path:
            private = Path(path)
            self.assertNotEqual(private, first)
            self.assertEqual(private.parent, old.parent.resolve())
            private.rename(self.root / "moved")
            private.mkdir()
            (private / "foreign").touch()
        self.assertTrue((private / "foreign").is_file())
        self.assertTrue(old.is_dir())

    def test_cache_scope_and_replay(self):
        req = self.local_request(STEP)
        self.opts["dual_mu_cache_dir"] = "checkpoint/kept"
        with self.assertRaisesRegex(StepFailed, "checkpoint"), self.driver().backend.cache(req):
            self.fail("cache opened inside checkpoint")
        with self.driver(backend="replay", replay_case=STEP).backend.cache(req) as path:
            self.assertIsNone(path)
        self.assertFalse(req.checkpoint.exists())
        self.node.hosts = ["node", "node2"]
        self.opts["dual_mu_cache_dir"] = "../outside"
        with self.assertRaisesRegex(ValueError, "shared run directory"):
            self.driver()

    def test_efm_is_plain_and_abort_does_not_require_a_hop(self):
        backend = self.driver().backend
        req = self.local_request(STEP)
        req.solver.update(centeringRThreshold="1e-22", dualityGapThreshold="1e-15")
        req.gap_upper_limit = "1e-3"
        stopped = Dive("aborted", "unfinished: time limit")
        with mock.patch.object(backend.solver, "solve") as solve:
            solve.side_effect = lambda r: SolveResult.from_dive(stopped, r)
            self.assertEqual(backend.solve(req).effective.sizing_gap, "1e-12")
            with mock.patch.object(stopped, "gap", "0"):
                self.assertEqual(backend.solve(req).effective.sizing_gap, "0")
            live = solve.call_args.args[0].dynamical
            self.assertNotIn("centeringRThreshold", live)
            self.assertNotIn("dualCacheDirectory", live)
            self.assertEqual(live["dualCacheLowGap"], "1e-12")
            efm = backend.solve(replace(req, step="efm", gap_upper_limit="1e-25"))
            self.assertIsNone(efm.effective.sizing_gap)
            plain = solve.call_args.args[0].dynamical
            self.assertNotIn("dualCacheLowGap", plain)
            self.assertEqual(plain["finiteDualityGapTarget"], "0")
            self.assertIn("centeringRThreshold", req.dynamical)

    def test_solve_rebuilds_disk_cache_after_conversion_and_rollback(self):
        self.opts["dual_mu_cache_dir"] = "cache"
        backend = self.driver().backend
        req = self.local_request(STEP)
        req.gap_upper_limit = "1e-3"
        req.checkpoint.mkdir()
        paths = []

        def interrupted(request):
            private = Path(request.dynamical["dualCacheDirectory"])
            self.assertEqual(list(private.iterdir()), [])
            self.assertNotIn(private, paths)
            paths.append(private)
            (private / "rank-0.bin").write_bytes(b"partial snapshot")
            raise InterruptedError

        with mock.patch.object(backend.solver, "solve", side_effect=interrupted):
            for generation, bits in ((1, 512), (2, 785), (1, 512), (1, 512)):
                (req.checkpoint / "checkpoint.json").write_text('{"current":%d}' % generation)
                with self.assertRaises(InterruptedError):
                    backend.solve(replace(req, solver={**req.solver, "precision": bits}))
                self.assertFalse(paths[-1].exists())
        self.assertNotIn("dualCacheDirectory", req.dynamical)

    def test_ordered_hop_checks_trace_ratio_and_dual_damping(self):
        log = self.root / "solver.out"
        mode = DualMu.configured(self.opts)
        dive = Dive("stepped", "", ext_step=["0.5", "-1"], alpha_p="1", alpha_d="0.25",
                    beta="1", find_minimum=True, climbed=False)
        valid = """dual-cache save_seconds=0 mu_high=5.00000e-12
dual-cache mu_low=5.00000e-14
dual-cache raw_dp 2 -4
dual-cache restore_seconds=0
dual-cache after mu=4.99e-12 R=1e-15
"""
        log.write_text(valid)
        check_hop(log, dive, 512, mode, "1e-20")
        # A bad primal step is reported before parsing the malformed dual step.
        with self.assertRaisesRegex(SolverFormatError, "inconsistent high/low state or damping"):
            check_hop(log, replace(dive, alpha_p="-1", alpha_d="0.1_"), 512, mode, "1e-20")
        with self.assertRaisesRegex(SolverFormatError, "beta=1"):
            check_hop(log, replace(dive, beta="0.4"), 512, mode, "1e-20")
        with self.assertRaisesRegex(SolverFormatError, "dualStepSize"):
            check_hop(log, replace(dive, ext_step=["0.125", "-0.25"]), 512, mode, "1e-20")
        log.write_text(valid.replace("5.00000e-14", "5.00e-12").replace("5.00000e-12", "5.00e-12"))
        check_hop(log, dive, 512, replace(mode, low="9.99999e-11"), "1e-20")
        for bad in ("", valid * 2, valid.replace("restore", "save"), valid.replace("5.00000e-14", "5.01e-14"),
                    valid.replace("2 -4", "2 -3"), valid.replace("2 -4", "2 NaN")):
            log.write_text(bad)
            with self.subTest(log=bad), self.assertRaises(SolverFormatError):
                check_hop(log, dive, 512, mode, "1e-20")

    def test_sizing_gap_preserves_exact_values(self):
        tiny = "9.999999999999999999999999999999999e-13"
        for gap, expected in ((None, "1e-12"), ("0", "0"), ("1e-10", "1e-12"), (tiny, tiny)):
            self.assertEqual(sizing_gap(gap, "1e-12"), expected)
        for bad in ("-1e-90", "Infinity", "NaN"):
            with self.assertRaises(SolverFormatError):
                sizing_gap(bad, "1e-12")
