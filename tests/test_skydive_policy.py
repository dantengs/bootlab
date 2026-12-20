"""Policy arbitration and state lifetimes. The backend and solve outputs here are synthetic."""
from dataclasses import replace
from unittest import mock

from test_solver_backends import RecordedSkydiveCase
from test_skydive import jumped
from registry_replay import stub_sdp_build
from bootlab import skydive
from bootlab.skydive_policy import Policy
from bootlab.solver_contract import JumpProfile, SolveResult
from bootlab.trajectory import Action, transition


class PolicyDispatch(RecordedSkydiveCase):
    def setUp(self):
        super().setUp()
        self.problem.run["skydive"].update(large_steps=True, mixed_precision=True, max_steps=3)
        self.backend = mock.Mock(capabilities=replace(self.caps, uses_binary_checkpoint=False))
        self.run_job = skydive.Run(self.problem, self.site, self.node, self.root, self.root / "scratch",
                                   backend=self.backend)
        self.start = skydive.start_state(self.problem)

    def test_real_loop_binds_profile_and_both_sizing_gaps(self):
        run = self.run_job
        self.backend.capabilities = replace(self.backend.capabilities, initial_sizing_gap="1e-50",
                                            jump_profile=JumpProfile(max_jump=3))
        attempts = []

        def solve(request):
            attempts.append(run.attempt)
            dive = replace(jumped(request.step, request.step * 2), climbed=False, find_minimum=False)
            result = SolveResult.from_dive(dive, request)
            if request.step == 1:
                result.effective = replace(result.effective, sizing_gap=None)
            return result

        self.backend.solve.side_effect = solve
        with stub_sdp_build(run), mock.patch.object(skydive.execute, "job_seconds_left", return_value=3000), \
                mock.patch.object(run, "finish") as finish, mock.patch.object(run, "threshold_setting",
                                                                               return_value="1e-30") as threshold:
            run.loop(**{**self.start, "procs": 1})
        rows = skydive.read_records(self.root)
        self.assertEqual(threshold.call_args.args[2], 768)
        self.assertEqual([r["precision"] for r in rows], [768, 785, 785])
        self.assertEqual([r["jump"] for r in rows], [1, 3, 3])
        self.assertEqual(rows[2]["x"][0], "0.5194")
        self.assertEqual([r["gap"] for r in rows], ["2"] * 3)
        self.assertEqual(len({id(a) for a in attempts}), 3)
        self.assertEqual([a.effective.sizing_gap for a in attempts], [None, "2", "2"])
        self.assertEqual(finish.call_args.args[:2], ("unfinished", "unfinished: max steps"))
        self.assertNotIn("precision", self.start["bfgs"])

    def test_resume_precision_and_rejections_take_precedence(self):
        policy = Policy.bind(self.problem, self.caps)
        self.assertEqual(policy.initial_state({"precision": 768})["precision"], 768)
        decide = mock.Mock(side_effect=AssertionError("should not request a precision decision"))
        row = dict(verdict="stepped", find_minimum=False, step=1, jump=8)
        history = [row]
        rejected = policy.decide(dict(row, step=2, find_minimum=True), history, transition(history), {}, decide)
        self.assertNotIn("jump_retry", row)
        history.append(rejected)
        retry = transition(history)
        self.assertEqual((retry.action, retry.multiplier, retry.checkpoint), (Action.RETRY, 4, (1, True)))
        aborted = policy.decide(dict(verdict="aborted"), history, retry, {}, decide)
        self.assertEqual(aborted, {"verdict": "aborted"})
        self.assertEqual(transition(history + [aborted]).checkpoint, (1, True))
        low = transition(history + [dict(verdict="optimal", precision=512, precision_next=785)])
        self.assertEqual((low.action, low.source, low.checkpoint), (Action.REFINE, 1, (3, True)))

    def test_only_an_accepted_precision_change_cools_the_jump_when_requested(self):
        caps = replace(self.caps, jump_profile=JumpProfile(precision_change_cooldown=4))
        policy = Policy.bind(self.problem, caps)
        first = dict(step=1, verdict="stepped", ext_step=["0.0001", "0", "0"], alpha_d="0.05",
                     precision=512, climbed=False, find_minimum=False)
        for state, bits, expected in (("low", 768, (1, 4)), ("low", 512, (8, 0)), ("confirm", 785, (8, 0))):
            sizing = mock.Mock(return_value=dict(precision_state=state, precision_next=bits))
            row = policy.decide(dict(first, step=2), [first], transition([first]), self.start["x"], sizing)
            self.assertEqual((row["jump"], row["jump_cooldown"]), expected)
            self.assertNotIn("jump", sizing.call_args.args[0])

    def test_abort_with_incomplete_precision_fields_does_not_select_a_new_checkpoint(self):
        base = dict(verdict="stepped", step=1)
        abort = dict(verdict="aborted", precision_state="confirm")
        self.assertEqual(skydive.resume_checkpoint_record([base, abort]), (2, False))
        provisional = dict(abort, precision_next=785)
        self.assertEqual(skydive.resume_checkpoint_record([base, provisional, abort]), (1, False))

    def test_standalone_step_drops_prior_generation_and_build_state_is_per_job(self):
        run = self.run_job
        other = skydive.Run(self.problem, self.site, self.node, self.root, backend=self.backend)
        run.block_calls.append({"table"})
        self.assertEqual(other.build.block_calls, [])
        run.sdp_mem = {"k": 2}
        self.assertIsNone(other.sdp_mem)
        self.backend.capabilities = self.caps
        self.backend.solve.side_effect = lambda r: SolveResult.from_dive(jumped(r.step, r.step), r, exit_code=0)
        state = skydive.call_state(self.problem, self.start["bfgs"], False, "1e-30")
        with stub_sdp_build(run), mock.patch.object(skydive.execute, "job_seconds_left", return_value=3000), \
                mock.patch.object(run, "match_checkpoint"), mock.patch.object(run.ck_store, "current_generation",
                                                                              return_value=1), \
                mock.patch.object(run, "keep_generation", side_effect=[dict(seconds=1, generation=2), None]):
            run.step(1, self.start["x"], state, 1)
            previous = run.attempt
            self.assertEqual(run.solve_generations, (1, 2))
            run.step(2, self.start["x"], state, 1)
        self.assertIsNot(previous, run.attempt)
        self.assertIsNone(run.solve_generations)
        self.assertEqual(run.sdp_mem, {"k": 2})

    def test_non_projectable_settings_do_not_create_misleading_v1_receipts(self):
        run = self.run_job
        self.backend.capabilities = self.caps
        run.solve_generations = (None, 1)
        dive = jumped(1, 2)
        state = skydive.call_state(self.problem, self.start["bfgs"], False, "1e-30")
        for caps, gap in ((self.caps, "0"), (self.caps, None), (replace(self.caps, initial_sizing_gap="1e-50"), "2"),
                          (replace(self.caps, mode="other"), "2"),
                          (replace(self.caps, jump_profile=JumpProfile(max_jump=2)), "2")):
            with self.subTest(caps=caps, gap=gap), mock.patch.object(skydive, "save_json") as save:
                self.backend.capabilities = caps
                run.attempt.effective = skydive.EffectiveSolve(512, "0.1", "1e-30", gap)
                run.save_solve({"step": 1, "seconds": {}}, [], self.start["x"], state, "1e-30", dive, None, None)
                save.assert_not_called()
