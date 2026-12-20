"""Scratch layout for replay tests without launching the generator or converter."""
from contextlib import contextmanager
from unittest import mock

from bootlab import execute


@contextmanager
def stub_sdp_build(run):
    def make_pmps(n, x, bits):
        step = run.work / f"step_{n}"
        logs = run.dir / "steps" / str(n)
        logs.mkdir(parents=True, exist_ok=True)
        lists = {name: step / "pmp" / name / "pmp.nsv" for name in run.points(x)}
        return step, logs, lists

    def build_sdps(n, lists, root, logs, bits):
        return {name: root / name for name in lists}

    with mock.patch.object(run, "make_pmps", make_pmps), mock.patch.object(run, "build_sdps", build_sdps), \
            mock.patch.object(execute, "launch", side_effect=AssertionError("unexpected executable launch")):
        yield
