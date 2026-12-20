"""Reference solver parameters shared by run-card validation and Skydive."""

GAP_FLOOR = "1e-30"  # Lower limit in the dynamic gap-threshold rule.

# The options of dynamical_sdp that bt r3.8 passes when the parameter file leaves them out: upstream's
# defaultDynamicalConfig (dynamical-sdp, Projects.SkydivingRun). run.toml [dynamical] overrides them.
DYNAMICAL_DEFAULTS = {
    "centeringRThreshold": "1e-20",
    "betaScanMin": "0.1",
    "betaScanMax": "1.01",
    "betaScanStep": "0.1",
    "stepMinThreshold": "0.1",
    "stepMaxThreshold": "0.6",
    "primalDualObjWeight": "0.2",
    "maxClimbingSteps": 1,
    "betaClimbing": "2",
    "navigatorWithLogDetX": False,
    "gradientWithLogDetX": True,
    "finiteDualityGapTarget": "0",
    "BFGSPartialUpdate": -1,
}


# SDPB's options as bt r3.8 passes them to dynamical_sdp (sdpb-haskell getParamArgs passes every one) when
# the parameter file leaves them out. bt's Skydive bound has Hyperion's optimizationParams at its nmax
# (bootstrap-params sdpbParamsNmax over sdpb-haskell defaultParams), with bt's Skydive solver defaults on
# top (SkydiveBT isingSkydiver: dualityGap 1e-6, errors 1e-12, feasible centering 0.3, for every model) and
# writeSolution y,x. The precision is the problem's (Problem.solver_precision, bt's solverPrecisionDefault);
# maxRuntime is set per step from the job's time left (docs/en/interfaces.md section 8), where bt passes 20 h at
# nmax <= 6, 4 h up to 14 and 8 h above. run.toml [solver] overrides the defaults and can set full precision.
# Checked against the parameters dynamical_sdp printed in a reference run (ising-oe, Lambda 11, nmax 6).
SOLVER_COMMON = {
    "dualityGapThreshold": "1e-6",
    "primalErrorThreshold": "1e-12",
    "dualErrorThreshold": "1e-12",
    "feasibleCenteringParameter": "0.3",
    "infeasibleCenteringParameter": "0.3",
    "stepLengthReduction": "0.7",
    "maxIterations": 1000,
    "verbosity": 1,
    "procGranularity": 1,
    "writeSolution": "y,x",
}
# By nmax, upper bounds inclusive: checkpointInterval, initialMatrixScalePrimal = initialMatrixScaleDual,
# maxComplementarity. (sdpbParamsNmax's error and gap thresholds are all replaced by the Skydive defaults.)
SOLVER_BY_NMAX = [
    (6, 3600, "1e20", "1e100"),
    (10, 1800, "1e40", "1e100"),
    (14, 1800, "1e50", "1e130"),
    (18, 1800, "1e50", "1e160"),
    (20, 1800, "1e60", "1e180"),
    (None, 1800, "1e60", "1e200"),
]


def solver_defaults(nmax: int) -> dict:
    ck, scale, comp = next((c, s, m) for top, c, s, m in SOLVER_BY_NMAX if top is None or nmax <= top)
    return {**SOLVER_COMMON, "checkpointInterval": ck, "initialMatrixScalePrimal": scale,
            "initialMatrixScaleDual": scale, "maxComplementarity": comp}
