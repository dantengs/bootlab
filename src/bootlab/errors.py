"""Errors shared by solver execution and checkpoint I/O."""


class SolverFormatError(SystemExit):
    """A solver file the driver cannot interpret. An optional EFM solve can stop here on its own."""


class StepFailed(Exception):
    """A program of the step failed: the step ends as aborted, failed."""
