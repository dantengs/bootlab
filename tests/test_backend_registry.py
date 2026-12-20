"""Named Run backends at the Python entry point, including the archived Ising step 2."""
from dataclasses import asdict
from unittest import mock

from test_solver_backends import RecordedSkydiveCase
from test_solver_contract import STEP, read_json
from registry_replay import stub_sdp_build
from bootlab import execute, skydive
from bootlab.solver_backends import SdpbCpuBackend


class BackendRegistry(RecordedSkydiveCase):
    def test_cpu_and_unknown_name(self):
        args = (self.problem, self.site, self.node, self.root)
        for name in (None, "cpu"):
            with self.subTest(name=name):
                run = skydive.Run(*args, backend=name)
                self.assertIsInstance(run.backend, SdpbCpuBackend)
                self.assertEqual(run.backend.program, self.site.dynamical_sdp)
        with self.assertRaisesRegex(ValueError, "unknown solver backend"):
            skydive.Run(*args, backend="missing")

    def test_named_replay_of_ising_step_preserves_checkpoint(self):
        saved = read_json(STEP / "solve.json")
        call = saved["call"]
        run = skydive.Run(self.problem, self.site, self.node, self.root, self.root / "scratch",
                          backend="replay", replay_case=STEP, from_receipt=True)
        run.ck.mkdir()
        # Any attempt to parse this active generation as an SDPB checkpoint would fail.
        marker = run.ck / "checkpoint.json"
        marker.write_bytes(b"existing checkpoint")
        with stub_sdp_build(run), mock.patch.object(execute, "job_seconds_left", return_value=3409):
            dive, *_ = run.step(call["step"], dict(zip(call["coords"], call["x"])), call["state"], 128)
        self.assertEqual(asdict(dive), saved["dive"])
        self.assertEqual(list(run.ck.iterdir()), [marker])
        self.assertEqual(marker.read_bytes(), b"existing checkpoint")
