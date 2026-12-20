"""Synthetic dual-mu driver replays. No solver or physical endpoint is involved."""
import json
import shutil
from itertools import product
from unittest import mock

from test_registry_jump import jump_case
from test_solver_backends import RecordedSkydiveCase
from test_solver_contract import ROOT, read_json
from registry_replay import stub_sdp_build
from bootlab import execute, skydive


def dual_case(case, bits, n, *call):
    jump_case(case, n, *call)
    # The replay backend checks these independently specified argv values and their order.
    command = case / "dynamical_sdp.cmd"
    argv = command.read_text().replace("--precision 785", f"--precision {bits}")
    argv = argv.replace("--dualityGapThreshold 1e-6", "--dualityGapThreshold 1e-20")
    argv = argv.replace("--finiteDualityGapTarget 0", "--finiteDualityGapTarget 1e-10")
    argv = argv.replace("--maxClimbingSteps 1", "--maxClimbingSteps 0")
    command.write_text(argv.replace("--dualityGapUpperLimit 0.1",
                                    "--dualCacheLowGap 1e-12 --dualityGapUpperLimit 1e-3"))
    receipt = read_json(case / "solve.json")
    receipt["call"]["state"]["gap_upper_limit"] = "1e-3"
    (case / "solve.json").write_text(json.dumps(receipt))

    # Two aligned full steps, then a right-angle turn damped by one half.
    raw, alpha = ("0 2e-4 0", "0.5") if n == 3 else ("1e-4 0 0", "1")
    (case / "dynamical_sdp.out").write_text(f"""dual-cache save_seconds=0.1 mu_high=1e-11
dual-cache mu_low=1e-13
dual-cache raw_dp {raw}
dual-cache restore_seconds=0.1
dual-cache after mu=1e-11 R=1e-20
""")
    (case / "out" / "out.txt").write_text(
        'terminateReason = "met criteria to update sdp input files";\n'
        "primalObjective = 0.2000000001;\ndualObjective = 0.2;\ndualityGap = 1e-10;\n")
    (case / "out" / "skydiving_out.txt").write_text(
        "findMinimumQ = 1;\nclimbedQ = 0;\nNavigatorValue = 0.2;\n"
        f"primalStepSize = 1;\ndualStepSize = {alpha};\nbeta = 1;\n")
    return case


class DualMuReplay(RecordedSkydiveCase):
    def test_old_digest_can_only_be_replayed_without_claiming_a_current_kernel(self):
        for name in self.problem.run["inputs"].values():
            shutil.copyfile(ROOT / "examples" / "ising" / name, self.root / name)
        case = dual_case(self.root / "old", 785, 1, "0.519", None, None, 0, 100)
        self.problem.run["skydive"].update(dual_mu=True, max_steps=1, gap_threshold_tighten=False)
        self.problem.run["solver"]["dualityGapThreshold"] = "1e-20"
        receipt = read_json(case / "solve.json")
        receipt["call"]["inputs"] = skydive.solve_inputs(self.problem, legacy=True)
        (case / "solve.json").write_text(json.dumps(receipt))
        run = skydive.Run(self.problem, self.site, self.node, self.root, self.root / "scratch",
                          backend="replay", replay_case=case)
        with stub_sdp_build(run), mock.patch.object(execute, "job_seconds_left", return_value=3409):
            run.loop(**{**skydive.start_state(self.problem), "procs": 128})
        row, = skydive.read_records(self.root)
        self.assertNotIn("dual_mu_sha256", row)
        self.assertTrue(row["replay"]["inputs_verified"])
        self.assertEqual(row["replay"]["kernel_identity"], "unverified")

    def test_precision_and_large_steps(self):
        for mixed, large in product((False, True), repeat=2):
            with self.subTest(mixed=mixed, large=large):
                root = self.root / f"run-{mixed}-{large}"
                root.mkdir()
                for name in self.problem.run["inputs"].values():
                    shutil.copyfile(ROOT / "examples" / "ising" / name, root / name)
                bits = 512 if mixed else 785
                sigma, dx = ("0.5193", "0.0002") if large else ("0.5192", "1e-4")
                calls = [("0.519", None, None, 0, 100), ("0.5191", "1e-4", 1, 100, 103),
                         (sigma, dx, 2, 103, 106)]
                cases = [dual_case(root / f"case-{n}", bits, n, *call) for n, call in enumerate(calls, 1)]
                self.problem.run["skydive"].update(dual_mu=True, mixed_precision=mixed, large_steps=large,
                                                   max_steps=3, gap_threshold_tighten=False)
                self.problem.run["solver"]["dualityGapThreshold"] = "1e-20"
                run = skydive.Run(self.problem, self.site, self.node, root, root / "scratch",
                                  backend="replay", replay_case=cases)
                with stub_sdp_build(run), mock.patch.object(execute, "job_seconds_left", return_value=3409):
                    run.loop(**{**skydive.start_state(self.problem), "procs": 128})

                rows = skydive.read_records(root)
                self.assertEqual([r["precision"] for r in rows], [bits] * 3)
                self.assertEqual([r.get("precision_next") for r in rows], [bits if mixed else None] * 3)
                self.assertEqual([r.get("jump") for r in rows], [1, 2, 1] if large else [None] * 3)
                self.assertEqual([r["gap"] for r in rows], ["1e-10"] * 3)
                self.assertEqual([r["x"][0] for r in rows], [c[0] for c in calls])
                self.assertEqual(read_json(root / "result.json")["x"], [sigma, "1.4001", "0.956"])
                for row in rows:
                    self.assertEqual(row["solver_mode"], {"mode": "dual_mu", "high_gap": "1e-10",
                                                          "low_gap": "1e-12", "cache": "memory"})
                    self.assertEqual((row["gap_upper_limit"], row["gap_threshold"]), ("1e-3", "1e-20"))
                self.assertFalse(run.ck.exists())
