"""Synthetic staged controller and one-rank checkpoint tests. No certified physics here."""
import json
import shutil
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from registry_replay import stub_sdp_build
from test_solver_backends import RecordedSkydiveCase, STEP

from bootlab import adaptive_mu, execute, inputs, skydive
from bootlab.checkpoint_store import CheckpointStore
from bootlab.dual_mu_backend import low_transition
from bootlab.dual_mu_seed import LowSeed, candidate
from bootlab.errors import SolverFormatError, StepFailed
from bootlab.numbers import frac
from bootlab.solver_io import Dive
from bootlab.solver_modes import DualMu, option_errors

OPTS = dict(dual_mu=True, dual_mu_adaptive=True, dual_mu_stable_centering=True,
            dual_mu_start_upper="1e-7", dual_mu_low_handoff=True, dual_mu_warm_low=True,
            gap_threshold_tighten=False)
MODE = DualMu.configured(OPTS)


class HybridMu(RecordedSkydiveCase):
    def test_controls_are_opt_in_and_do_not_override_scientific_settings(self):
        def errors(opts, **kw):
            return option_errors(dict(skydive=opts, solver={"dualityGapThreshold": "1e-15"}), **kw)
        self.assertEqual(errors(OPTS), [])
        self.assertTrue(errors(OPTS, builtin=True))
        for key, value in (("dual_mu_start_upper", "NaN"), ("dual_mu_start_upper", 0),
                           ("dual_mu_warm_low", 1), ("dual_mu_stable_centering", False),
                           ("mixed_precision", True), ("large_steps", True), ("stop_on_negative", True),
                           ("gap_threshold_tighten", True)):
            self.assertTrue(errors({**OPTS, key: value}), key)
        self.assertEqual(option_errors({"dynamical": {"freezeOnNegative": True}}), [])
        for key in ("freezeOn", "freezeOnNegative=true", "dualSeed", "dualHandoff"):
            self.assertTrue(option_errors({"dynamical": {key: True}}))
        self.assertTrue(option_errors({"solver": {"freezeOnNegative": True}}))
        self.assertTrue(option_errors({"dynamical": {"freezeOnNegative": 1}}))

    def test_entry_is_one_way_exact_and_clamped(self):
        self.assertIsNone(adaptive_mu.resolve(MODE, MODE.initial_targets()))
        self.assertEqual(adaptive_mu.resolve(DualMu.configured({"dual_mu": True}),
                                            {"high_gap": "1e-10", "low_gap": "1e-12"}).high, "1e-10")
        def enter(p, gap):
            return adaptive_mu.feedback(OPTS, MODE.initial_targets(), Dive("stepped", "", p, "-1", gap), None)
        self.assertEqual(enter("1.0000000000000000000001e-7", "1e-3")["next"], adaptive_mu.LEAD)
        self.assertEqual(enter("-1e-12", "1e-15")["next"], adaptive_mu.SINGLE)
        for gap, want in (("1e-15", "1e-10"), ("1e-3", "1e-4"), ("2.123e-8", "2.123e-8")):
            update = enter("1e-7", gap)
            self.assertEqual(update["reason"], "enter_dual")
            self.assertEqual(frac(update["next"]["high_gap"]), frac(want))
        self.assertEqual(adaptive_mu.feedback(OPTS, adaptive_mu.SINGLE, None, None)["next"], adaptive_mu.SINGLE)

    def test_screen_and_late_handoff_are_independent_and_default_off(self):
        opts = {**OPTS, "dual_mu_handoff_factor": "1", "dual_mu_seed_max_shift": "10"}
        for wrong in (dict(dual_mu_handoff_factor=True), dict(dual_mu_handoff_factor="101"),
                      dict(dual_mu_low_handoff=False), dict(dual_mu_seed_max_shift="-1"),
                      dict(dual_mu_warm_low=False)):
            self.assertTrue(option_errors(dict(skydive={**opts, **wrong}, solver={"dualityGapThreshold":"1e-15"})))
        low = dict(primal="1.517e-11", dual="1.417e-11", trace="1e-12", primal_error="0", dual_error="0")
        targets = dict(high_gap="2.41e-7", low_gap="1e-12")
        hop = Dive("stepped", "", alpha_p="0.4", alpha_d="0.4", gradient=["-1", "1"], ext_step=["1e-11", "0"])
        self.assertEqual(adaptive_mu.feedback(OPTS, targets, hop, low)["next"], adaptive_mu.SINGLE)
        later = adaptive_mu.feedback(opts, targets, hop, low)
        self.assertNotIn("stage", later["next"])
        self.assertTrue(later["keep_seed"])
        for vec in (["1.0000000000000000000001e-11","0"], ["0","1.1e-11"]):
            hop.ext_step = vec
            # A second alpha multiplication would wrongly retain this seed.
            self.assertFalse(adaptive_mu.feedback(opts, targets, hop, low)["keep_seed"])
        low.update(primal="2e-12", dual="1e-12")
        self.assertEqual(adaptive_mu.feedback(opts, targets, hop, low)["next"], adaptive_mu.SINGLE)
        low.update(primal="2.0000000000001e-12", dual="1.0000000000001e-12")
        self.assertNotIn("stage", adaptive_mu.feedback(opts, targets, hop, low)["next"])
        low.update(primal="-1e-12",dual="-2e-12")
        self.assertEqual(adaptive_mu.feedback(opts, targets, hop, low)["reason"], "negative")

    def test_relative_entry_uses_the_positive_lower_bound_once(self):
        opts = dict(OPTS, dual_mu_start_upper="1e-6", dual_mu_relative_entry=True)
        for bad in ({**opts, "dual_mu_relative_entry": 1},
                    {k:v for k,v in opts.items() if k!="dual_mu_start_upper"}):
            self.assertTrue(option_errors(dict(skydive=bad, solver={"dualityGapThreshold": "1e-15"})))

        def entry(d, gap, active=True):
            config = {**opts, "dual_mu_relative_entry": active}
            dive = Dive("stepped", "", "1e-6", d, gap)
            update = adaptive_mu.feedback(config, adaptive_mu.LEAD, dive, None)
            return frac(update["next"]["low_gap"])

        self.assertEqual(entry("8e-7", "2e-7", False), frac("1e-12"))
        self.assertEqual(entry("8e-7", "2e-7"), frac("1e-9"))
        self.assertEqual(entry("1e-7", "9e-7"), frac("1e-9"))
        self.assertEqual(entry("9.99999999999999999999e-8", "9e-7"), frac("1e-10"))
        self.assertEqual(entry("9.999e-7", "1e-10"), frac("1e-12"))
        for d in ("0", "-1e-8", "1e-18"):
            self.assertEqual(entry(d, "1e-6"), frac("1e-12"))
        low = dict(primal="9.99e-7", dual="9.989e-7", trace="1e-10", primal_error="0", dual_error="0")
        hop = Dive("stepped", "", alpha_p="0.2", alpha_d="0.2")
        update = adaptive_mu.feedback(opts, dict(high_gap="2e-7",low_gap="1e-10"), hop, low)
        self.assertEqual(frac(update["next"]["low_gap"]), frac("1e-10"))

    def test_loose_negative_interval_can_freeze_but_not_start_a_scan(self):
        req = self.local_request(STEP)
        path = req.log.with_suffix(".out")
        mode = replace(MODE, relative_entry=True, low="1e-9", high="1e-7")
        result = SimpleNamespace(dive=Dive("optimal", "", "-3e-10", "-3.000001e-10", "1e-16"))
        prefix = ("dual-cache save_seconds=1 mu_high=1e-8\n"
                  "finite-mu low_state primal=-3e-10 dual=-1.3e-9 trace=1e-9 primal_error=0 dual_error=0\n")
        path.write_text(prefix+"finite-mu handoff=fixed before_hop=1\nfixed-point finish: negative feasible interval\n")
        self.assertTrue(low_transition(path, result, mode, "1e-20", req, None))
        with self.assertRaises(SolverFormatError):
            low_transition(path, result, replace(mode,relative_entry=False), "1e-20", req, None)
        result.dive.verdict="stepped"
        path.write_text(prefix.replace("-3e-10","7e-10").replace("-1.3e-9","-3e-10"))
        self.assertFalse(low_transition(path, result, mode, "1e-20", req, None))
        path.write_text(path.read_text()+"finite-mu handoff=scan before_hop=1\n")
        with self.assertRaises(SolverFormatError):
            low_transition(path, result, mode, "1e-20", req, None)

    def test_low_scan_never_restores_high_and_fixed_requires_optimal(self):
        request = self.local_request(STEP)
        path = request.log.with_suffix(".out")
        result = SimpleNamespace(dive=Dive("stepped", "", "4e-11", "3.9e-11", "1e-12",
                                           climbed=False, find_minimum=True, alpha_p="1", alpha_d="1", beta="0.4"))
        log = ("dual-cache save_seconds=1 mu_high=1e-11\n"
               "finite-mu low_state primal=4e-11 dual=3.9e-11 trace=1e-12 primal_error=0 dual_error=0\n"
               "finite-mu handoff=scan before_hop=1\n")
        def check(text, loaded=False):
            path.write_text(text)
            return low_transition(path, result, MODE, "1e-20", request, "1e-10", SimpleNamespace(loaded=loaded))
        self.assertTrue(check(log))
        for wrong in (log + "dual-cache restore_seconds=0.1\n", log.replace("before_hop=1", "before_hop=0"),
                      log.replace("4e-11", "5e-11"), log.replace("scan", "fixed"), log + "finite-mu seed=loaded\n"):
            with self.assertRaises(SolverFormatError):
                check(wrong)
        with self.assertRaises(SolverFormatError):
            check(log, True)
        for decision in ("accepted", "fallback"):
            self.assertTrue(check(f"finite-mu seed=loaded\nfinite-mu seed={decision} corrections=2\n" + log, True))
        fixed = (log.replace("4e-11", "-3e-11").replace("3.9e-11", "-3.1e-11").replace("scan", "fixed")
                 + "fixed-point finish: negative feasible interval, no external hop\n")
        with self.assertRaises(SolverFormatError):
            check(fixed)
        result.dive.verdict = "optimal"
        self.assertTrue(check(fixed))

    def test_seed_bound_to_accepted_source_both_sets_of_ranks_and_layout(self):
        req = replace(self.local_request(STEP), step=1, procs=2, inputs="input", x=("1", "2", "3"))
        ck = req.checkpoint
        ck.mkdir()
        store = CheckpointStore(ck)
        (ck / "checkpoint.json").write_text('{"current":1,"backup":0}')
        (ck / "block_timings").write_text("1\n")
        for r in range(2):
            (ck / f"checkpoint_1_{r}").write_bytes(bytes(16))
        store.keep(1, {"node_type": "amd1", "nodes": ["node"], "ppn": 2, "precision": req.precision})
        kept = store.record_path(1)
        seed = LowSeed(req)
        self.addCleanup(seed.temp.cleanup)
        self.assertFalse(seed.loaded)
        for r in range(2):
            (seed.path / f"out-{r}").write_bytes(bytes(16))
        (seed.path / "out-1").write_bytes(bytes(12))
        with self.assertRaises(StepFailed):
            seed.publish(kept)
        (seed.path / "out-1").write_bytes(bytes(16))
        seed.publish(kept)
        step = ["1e-50", "0", "0"]
        call = dict(step=1, record=1, inputs=req.inputs, coords=req.coords, x=req.x, run=str(ck.parent.resolve()))
        dive = dict(verdict="stepped", iterations=10, ext_step=step)
        (kept / "solve.json").write_text(json.dumps(dict(call=call, generation=1, dive=dive, low_state={"trace": "1e-12"})))
        warm = replace(req, step=2, total_iterations=10, prev_step=step, x=("1." + "0"*49 + "1", "2", "3"))
        paths = candidate(warm)
        self.assertEqual(len(paths), 2)
        for wrong in (dict(step=3), dict(inputs="other"), dict(procs=3), dict(x=req.x), dict(total_iterations=9),
                      dict(prev_step=["0"] * 3), dict(solver={**warm.solver, "precision": 64})):
            self.assertEqual(candidate(replace(warm, **wrong)), [])
        for path in (paths[0], kept / "checkpoint_1_0", ck / "block_timings", ck / "checkpoint.json",
                     kept / "low-seed" / "manifest.json"):
            old = path.read_bytes()
            path.write_bytes(b"x" + old[1:])
            self.assertEqual(candidate(warm), [])
            path.write_bytes(old)
        self.assertEqual(candidate(warm), paths)
        paths[1].unlink()
        self.assertEqual(candidate(warm), [])

    def test_run_recovers_after_lead_high_and_low_handoff_without_repeating_a_call(self):
        self.recover_run(False)

    def test_screened_seed_is_not_published_or_loaded_after_resume(self):
        self.recover_run(True)

    def test_recover_from_relative_entry_through_tightening_and_handoff(self):
        self.recover_run(True, relative=True)

    def test_optimized_recovery_requires_same_profile_across_all_stages(self):
        self.recover_run(True, relative=True, profile="optimized")

    def recover_run(self, screened, relative=False, profile=None):
        self.enterContext(mock.patch("bootlab.dual_mu_deploy.verify_binary"))  # synthetic solver
        self.site.dual_mu_solver = "custom"
        self.site.dual_mu_optimized_solver = "optimized-solver"
        card = self.problem.run_toml
        for path in self.problem.run["inputs"].values():
            shutil.copyfile(card.parent / path, self.root / path)
        opts = dict(OPTS, dual_mu_seed_max_shift="10", dual_mu_handoff_factor="1") if screened else OPTS
        if profile:
            opts = dict(opts, dual_mu_profile=profile)
        if relative:
            opts.update(dual_mu_start_upper="1e-6", dual_mu_relative_entry=True)
        args = "\n".join(f"{key} = {json.dumps(value)}" for key, value in opts.items())
        text = card.read_text().replace("[skydive]", "[skydive]\n" + args)
        local = self.root / "run.toml"
        local.write_text(text.replace("[solver]", '[solver]\ndualityGapThreshold = "1e-15"'))
        launches = []

        def solve(site, node, procs, center, neighbors, out, ck, solver, dyn, state, log, program=None):
            n = len(launches) + 1
            launches.append(n)
            self.assertEqual(program, "optimized-solver" if profile else "custom")
            self.assertEqual(dyn.get("dualMuProfile"), profile if n in (2, 3) else None)
            self.assertTrue(dyn["freezeOnNegative"])
            self.assertEqual(state["total_iterations"], (n - 1) * 5)
            p, d, gap, beta = "1e-7", "9.99e-8", "1e-10", "1"
            if relative and n in (1, 2):
                p, d, gap = "1e-6", "8e-7", "2e-7"
            lines = []
            if n in (2, 3):
                loose = relative and n == 2
                if loose:
                    self.assertNotIn("dualHandoffThreshold", dyn)
                else:
                    self.assertEqual(frac(dyn["dualHandoffThreshold"]), frac("1e-12" if screened else "1e-10"))
                self.assertEqual(frac(dyn["dualCacheLowGap"]), frac("1e-9" if loose else "1e-12"))
                root = Path(dyn["dualSeedDirectory"])
                self.assertEqual((root / "in-0").is_file(), n == 3 and not screened)
                lines.append("dual-cache save_seconds=0.1 mu_high=" + ("2e-8" if loose else "1e-11"))
                if n == 2:
                    (root / "out-0").write_bytes(bytes(16))
                    lines.extend(["dual-cache mu_low=1e-13", "dual-cache raw_dp 0.0001 0 0",
                                  "finite-mu low_state primal=2e-9 dual=1.999e-9 trace=1e-12 primal_error=0 dual_error=0",
                                  "dual-cache restore_seconds=0.1", "dual-cache after mu=1e-11 R=0"])
                    if loose:
                        lines[1] = "dual-cache mu_low=1e-10"
                        lines[3] = "finite-mu low_state primal=1.01e-9 dual=1e-11 trace=1e-9 primal_error=0 dual_error=0"
                        lines[-1] = "dual-cache after mu=2e-8 R=0"
                else:
                    p, d = ("2e-12", "1e-12") if screened else ("4e-11", "3.9e-11")
                    gap, beta = "1e-12", "0.3"
                    if not screened:
                        lines.extend(["finite-mu seed=loaded", "finite-mu seed=accepted corrections=2"])
                    lines.extend([f"finite-mu low_state primal={p} dual={d} trace=1e-12 primal_error=0 dual_error=0",
                                  "finite-mu handoff=scan before_hop=1"])
            else:
                self.assertNotIn("dualCacheLowGap", dyn)
                self.assertNotIn("dualSeedDirectory", dyn)
            log.with_suffix(".out").write_text("\n".join(lines) + "\n")
            out.mkdir(parents=True)
            (out / "out.txt").write_text('terminateReason = "met criteria to update sdp input files";\n'
                f"primalObjective = {p};\ndualObjective = {d};\ndualityGap = {gap};\nprimalError = 0;\ndualError = 0;\n")
            (out / "skydiving_out.txt").write_text(f"NavigatorValue = {d};\nprimalStepSize = 1;\ndualStepSize = 1;\n"
                f"beta = {beta};\nfindMinimumQ = 1;\nclimbedQ = 0;\n")
            (out / "externalParamStep.txt").write_text("3 1\n0.0001 0 0\n")
            (out / "gradient.txt").write_text("3 1\n-1 0 0\n")
            (out / "hessBFGS.txt").write_text("3 3\n1 0 0\n0 1 0\n0 0 1\n")
            (out / "iterations.txt").write_text(f"{5*n}\n")
            ck.mkdir(exist_ok=True)
            (ck / "checkpoint.json").write_text(json.dumps(dict(current=n, backup=n-1)))
            (ck / f"checkpoint_{n}_0").write_bytes(bytes(16))
            (ck / "block_timings").write_text("1\n")
            return 0

        def driver(n):
            problem = inputs.load(local)
            problem.run["skydive"]["max_steps"] = n
            return skydive.Run(problem, self.site, self.node, self.root, self.root / "scratch")
        self.enterContext(mock.patch.object(execute, "job_seconds_left", return_value=3600))
        self.enterContext(mock.patch.object(execute, "run_dynamical_sdp", solve))
        rows = []
        for n in range(1, 5):
            run = driver(n)
            st = skydive.resume_state(run.p, self.root, True, lines=rows) if rows else skydive.start_state(run.p)
            with stub_sdp_build(run), mock.patch.object(skydive.journal, "append_record", side_effect=InterruptedError):
                with self.assertRaises(InterruptedError):
                    run.loop(st["x"], st["n"], st["bfgs"], st["boundary_on"], 1, resume=bool(rows))
            run = driver(n)
            pending = skydive.completed_dive(run.p, self.root, rows, node=self.node)
            self.assertIsNotNone(pending)
            expected = profile if n in (2, 3) else None
            self.assertEqual(pending["call"]["state"].get("dual_mu_profile"), expected)
            if profile:
                with mock.patch.dict(run.p.run["skydive"], dual_mu_profile="reference"):
                    self.assertIsNone(skydive.completed_dive(run.p, self.root, rows, node=self.node))
            run.ck_store.restore(run.ck_store.record_path(n))
            st = pending["state"]
            with mock.patch.object(run, "step", side_effect=AssertionError("unexpected re-solve")):
                run.loop(st["x"], st["n"], st["bfgs"], st["boundary_on"], st["procs"], resume=True, completed=pending)
            rows = skydive.read_records(self.root, problem=run.p)
            self.assertEqual(len(rows), n)
            self.assertEqual(rows[-1].get("dual_mu_relative_entry", False), relative)
            self.assertEqual(rows[-1].get("dual_mu_profile"), expected)
            if relative and n == 1:
                self.assertEqual(frac(rows[0]["dual_feedback"]["next"]["low_gap"]), frac("1e-9"))
                # An old run card must not reinterpret the accepted entry on resume.
                run.p.run["skydive"].pop("dual_mu_relative_entry")
                self.assertEqual(skydive.resume_state(run.p,self.root,True)["bfgs"]["dual_targets"],
                                 rows[0]["dual_feedback"]["next"])
            if n == 2:
                self.assertEqual((run.ck_store.record_path(2) / "low-seed").exists(), not screened)
                if screened:
                    self.assertIs(rows[-1]["dual_feedback"]["keep_seed"], False)
                else:
                    self.assertNotIn("keep_seed", rows[-1]["dual_feedback"])
        self.assertEqual(launches, [1, 2, 3, 4])
        self.assertEqual([r["dual_feedback"].get("reason") for r in rows], ["enter_dual", "feedback", "near_zero", None])
        self.assertEqual(rows[-1]["dual_feedback"]["next"], adaptive_mu.SINGLE)
        self.assertFalse(list(self.root.glob(".low-*")))
