"""Check the execution entry points and the independent runtime modules."""
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bootlab import execute, runtime_hosts, runtime_process, runtime_site, runtime_transfer, solver_io


class ExecutionModules(unittest.TestCase):
    def test_runtime_imports_work_without_loading_drivers(self):
        check = """
import sys
sys.path.insert(0, sys.argv[1])
from bootlab import runtime_hosts, runtime_process, runtime_site, runtime_transfer, solver_io
loaded = {"bootlab.execute", "bootlab.solver_backends", "bootlab.skydive", "bootlab.cli"} & sys.modules.keys()
assert not loaded, loaded
"""
        result = subprocess.run([sys.executable, "-I", "-B", "-c", check, ROOT / "src"],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_legacy_objects_are_shared(self):
        # A caller can construct a site or receive a Dive through either import path.
        self.assertIs(execute.Site, runtime_site.Site)
        self.assertIs(execute.Node, runtime_site.Node)
        self.assertIs(execute.Dive, solver_io.Dive)
        self.assertIs(execute.SolverFormatError, solver_io.SolverFormatError)
        self.assertIs(execute.StepFailed, runtime_hosts.StepFailed)
        self.assertIs(execute.stream, runtime_transfer.stream)

    def test_trial_placement_applies_to_launch_and_conversion(self):
        # A multi-node driver pins every srun step by overriding execute.srun_argv.
        def pinned(*args, **kwargs):
            argv = runtime_process.srun_argv(*args, **kwargs)
            return [argv[0], "--nodelist=first", *argv[1:]]

        site = execute.load_site("lab", ROOT / "tests" / "fixtures")
        node = execute.Node("first", "t", 8, 16000, ["first", "second"])
        with mock.patch.object(execute, "srun_argv", pinned), mock.patch.object(execute, "start") as start, \
                mock.patch.object(execute, "job_cgroup", side_effect=OSError), \
                mock.patch.object(execute, "node_used_mb", return_value=0):
            start.return_value.poll.return_value = 0
            start.return_value.wait.return_value = 0
            execute.launch(site, node, ["generator"], 1, 2, 1000, False, Path("generator"))
            execute.build_sdps(site, node, {"center": Path("input")}, Path("out"), 785, Path("logs"), 1, 2)
        self.assertEqual(start.call_count, 2)
        for call in start.call_args_list:
            self.assertEqual(call.args[0][:3], ["srun", "--nodelist=first", "--exact"])
