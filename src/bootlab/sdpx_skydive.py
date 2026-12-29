"""Fixed O(2) sampled model. Only generation and conversion differ from the usual single-mu Run."""
import json

from . import inputs, run_identity, sdpx_sampled, skydive
from .errors import StepFailed
from .sdpx_o2 import AXES, executable, generator, require, validate_point
from .skydive_journal import save_json


class Problem(inputs.Problem):
    sampled_o2 = True

    @property
    def wide_scalar(self):
        return False  # fixed 512-bit host generator, no scalar block tables


def load(path, run, model, spectrum, objective):
    # These parameters are in the compiled Rust model. Never silently ignore a card edit.
    if run.get("format") != "bootlab-run/1" or any(not isinstance(run.get(k, {}), dict)
            for k in ("skydive", "dynamical", "solver", "resources", "efm")):
        raise SystemExit("expected bootlab-run/1 and Skydive option tables")
    expected = dict(format="bootlab-spectrum/1", default_above_unitarity="0",
                    gap=[dict(channel=c, spins=[0], delta="3") for c in ("S", "V")],
                    isolated=[dict(channel="S", spin=0, delta="Delta_s"),
                              dict(channel="V", spin=0, delta="Delta_phi")])
    if (model != {"format": "sdpx-o2/1", "name": "o2-mixed"} or spectrum != expected or
            objective != dict(format="bootlab-objective/1", kind="navigator") or
            run.get("coords") != {"names": AXES} or run.get("numerics") != {"lambda": 11, "solver_precision": 512}):
        raise SystemExit("sdpx-o2/1 requires the fixed mixed model, spectrum, objective, coordinates and "
                         "numerics in examples/o2-sdpx")
    opts = run.get("skydive", {})
    if ("scan" in run or "feasibility" in run or opts.get("dual_mu") is not False or
            opts.get("mixed_precision") or opts.get("sparse_perturbations") or
            "freezeOnNegative" in run.get("dynamical", {})):
        raise SystemExit("sdpx-o2/1 requires single-mu Skydive at 512 bits with both perturbations")
    if inputs.efm_options(run)["low"] or inputs.efm_options(run)["high"]:
        raise SystemExit("set [efm] low = false and high = false for sampled SDPs")
    p = Problem(path, run, model, spectrum, objective, AXES.copy(), AXES.copy(), list(range(13)), [[0], [0]])
    errors = inputs.check_run_numbers(run, AXES, infinitesimal_min=inputs.WIDE_INFINITESIMAL_MIN)
    errors += inputs.execution_errors(run)
    if not errors:
        errors += inputs.skydive_mode_errors(p)
    if errors:
        raise SystemExit("\n".join(errors))
    try:
        validate_point([inputs.decimal_text(inputs.frac(v)) for v in opts["start"]])
    except (ValueError, ZeroDivisionError) as exc:
        raise SystemExit(str(exc)) from exc
    return p


class Skydive(skydive.Run):
    def __init__(self, problem, site, node, run_dir, scratch=None):
        super().__init__(problem, site, node, run_dir, scratch)
        self.gen = generator(site)
        self.pmp2sdp = "bootlab.sdpx_sampled"
        self.pin = run_dir / ".sdpx-o2.json"
        if self.pin.exists():
            pin = json.loads(self.pin.read_bytes())
            if pin["sha256"] != self.gen["sha256"]:
                raise SystemExit("SDPX generator changed since the first solve")
            self.layout = pin["layout"]
            if self.layout is None and self.records():
                raise SystemExit("missing SDPX basis layout for this trajectory")
        elif self.records():
            raise SystemExit("missing SDPX generator identity for this trajectory")
        else:
            self.layout = None
            save_json(self.pin, dict(sha256=self.gen["sha256"], layout=None))

    def versions(self):
        return dict(super().versions(), generator=self.gen["program"], generator_in="host",
                    generator_sha256=self.gen["sha256"])

    def make_pmps(self, n, x, bits):
        run_identity.verify_model(self.p, self.model_file)
        sdir = self.work / f"step_{n}"
        logs = self.dir / "steps" / str(n)
        pts = self.points(x)
        raw = sdir / "sampled"
        try:
            require(bits == 512, "precision changed")
            program = executable(self.gen["program"], self.gen["sha256"])
            self.timed_generator(n, lambda stall: sdpx_sampled.generate(
                program, pts, raw, logs / "generator", self.node.cores, stall))
        except (ValueError, OSError, TypeError, KeyError, IndexError) as exc:
            raise StepFailed(f"sampled generator failed: {exc}") from exc
        return sdir, logs, {name: raw / name / "sampled.nsv" for name in pts}

    def build_sdps(self, n, lists, sdp_root, logs, prec):
        try:
            sdps, layout = sdpx_sampled.build(lists, sdp_root, logs / "generator")
            require(self.layout is None or self.layout == layout, "sampled layout changed since the first solve")
            if self.layout is None:
                save_json(self.pin, dict(sha256=self.gen["sha256"], layout=layout))
                self.layout = layout
            return sdps
        except (ValueError, OSError, TypeError, KeyError, IndexError) as exc:
            raise StepFailed(f"sampled conversion failed: {exc}") from exc
