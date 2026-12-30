"""Adapters between the model-free navigator and BootLab's existing physics inputs."""
from collections import Counter
from contextlib import ExitStack
from dataclasses import replace
from decimal import Decimal as D, localcontext
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tarfile
import tempfile
import tomllib

from . import execute, inputs, pmp
from .builtin import file_sha256
from .navigator import Axis, Sample, number, require, stencil
from .runtime_process import local_env


def _digest(manifest):
    """The adapter reads and hashes the exact part bytes, in manifest order."""
    h = hashlib.sha256()
    paths = [Path(p) for p in manifest.read_text().split("\0") if p]
    require(paths and len(paths) == len(set(paths)), "empty PMP or duplicate part")
    for path in paths:
        data = path.read_bytes()
        h.update(len(data).to_bytes(8, "big"))
        h.update(data)
    return h.hexdigest()


def _layout(manifest):
    # Moving a gap is fine. Repeated isolated terms at a given spin need
    # their dimensions too, since a swap could pair different cone variables.
    layout = []
    for path in manifest.read_text().split("\0"):
        if path:
            name = Path(path).name
            label = pmp._LABEL.match(name)
            key = label.groups()[:4] if label else name.split("_mat_")[0]
            layout.append((key, label.group(5) if label else None))
    counts = Counter(k for k, _ in layout)
    return [(k, dim if counts[k] > 1 else None) for k, dim in layout]


def _audit(row, req, manifest):
    info, r, attempts = row["input"], row["residuals"], row["attempts"]
    require(row["status"] == "Solved" and row["accepted"] is True and 1 <= len(attempts) <= 2
            and attempts[-1]["accepted"] is True and attempts[-1]["status"] == "Solved"
            and attempts[-1]["residuals"] == r and all(0 < a["iterations"] <= req["max_iter"] for a in attempts),
            "incomplete original-scale solve")
    require(all(info[k] == req[k] for k in ("precision", "threads", "max_iter"))
            and info["manifest"] == str(manifest) and info["pmp_sha256"] == _digest(manifest)
            and all(info[k] > 0 for k in ("blocks", "variables", "rows")), "SDPX input mismatch")
    # Allow only MPFR decimal serialization roundoff in the contract and gap identity.
    rounding = D(2)**(12-req["precision"])
    gap, feas = number(info["gap"]), number(info["feasibility"])
    require(abs(gap/number(req["gap"])-1) < rounding and abs(feas/number(req["feasibility"])-1) < rounding
            and number(r["gap_limit"]) == gap
            and abs(number(attempts[0]["gap"])/number(req["inner_gap"])-1) < rounding,
            "wrong tolerances")
    require(all(0 < number(a["gap"]) <= gap and 0 < number(a["feasibility"]) <= feas for a in attempts)
            and (len(attempts) == 1 or (attempts[0]["accepted"] is False and attempts[0]["status"] == "Solved"
                                       and all(number(attempts[1][k]) < number(attempts[0][k])
                                               for k in ("gap", "feasibility")))), "invalid retry")
    a, b = number(row["objective"]), number(row["dual_objective"])
    eps = rounding*max(1, abs(a), abs(b), abs(number(info["objective_offset"])))
    require(all(0 <= number(r[k]) <= feas for k in ("primal", "dual", "primal_abs", "dual_abs"))
            and all(0 <= number(r[k]) <= gap for k in ("gap", "complementarity"))
            and abs(abs(a-b)-number(r["gap"])) <= eps, "unacceptable residuals, gap or complementarity")
    return b, max(abs(a-b), eps, *(number(r[k]) for k in ("primal_abs", "dual_abs", "complementarity")))


def _generate(site, node, request, log):
    """Keep concurrent generator logs off shared storage. Preserve them even on a failed step."""
    with tempfile.TemporaryDirectory(prefix="bootlab-nav-") as tmp:
        binds = list(site.binds)
        for name in ("timing", "workers"):
            local, target = Path(tmp) / name, request.parent / name
            require(not any(c in str(p) for p in (local, target) for c in ",:"),
                    "use output and temporary paths without commas or colons for Apptainer binds")
            local.mkdir()
            target.mkdir()
            binds.append(f"{local}:{target}")
        try:
            pmp.generate(replace(site, binds=binds), node, request, log)
        finally:
            with tarfile.open(log.with_suffix(".tar.gz"), "x:gz", compresslevel=1) as archive:
                for folder in sorted(Path(tmp).iterdir()):
                    archive.add(folder, arcname=folder.name)


class Polynomial:
    """A bt-model/2 objective and spectrum. No model-specific algebra."""

    def __init__(self, card, site_name, options, out):
        from .cli import here
        self.problem = p = inputs.load(card)
        require(inputs.is_navigator(p.model, p.objective["kind"]), "unsupported Navigator normalization")
        require(not (set(p.objective)-{"kind", "format", "sigma"}), "unexpected objective keys")
        require(set(options) <= {"gap", "inner_gap", "feasibility", "max_iter", "gradient"}, "unknown SDPX setting")
        for key in ("gap", "feasibility"):
            require(number(options[key]) > 0, f"invalid {key}")
        require(type(options["max_iter"]) is int and options["max_iter"] > 0, "invalid iteration limit")
        require(options["gradient"] in ("envelope", "difference"), "unknown gradient method")
        self.has_gradient = options["gradient"] == "envelope"
        inner = number(options.get("inner_gap", options["gap"]))
        require(0 < inner <= number(options["gap"]), "inner_gap must be positive and at most gap")
        self.settings = dict(gap=str(options["gap"]), inner_gap=str(inner), feasibility=str(options["feasibility"]),
                             max_iter=options["max_iter"], precision=p.solver_precision())
        self.site = execute.load_site(site_name)
        self.image_stamp = self._image_stamp()
        self.node = here(p, self.site)
        require(not self.node.multi and not pmp.distribution_config(self.site),
                "use one node and a single-node generator site")
        self.model_file = out / "effective-model.json"
        self.model_file.write_text(json.dumps(p.model, indent=1)+"\n")
        self.identity = dict(model=p.model_name, coords=p.coords, fixed=p.fixed_coords, spins=p.spins,
                             solver=self.settings, residuals="absolute", objective=p.objective["kind"],
                             normalization=p.model["objectives"][p.objective["kind"]], warnings=p.warnings,
                             block_precision=inputs.block_precision(p.numerics),
                             generator=pmp.generator_program(self.site, False), image=file_sha256(self.site.sif),
                             effective_model=file_sha256(self.model_file))

    def _image_stamp(self):
        # Avoid hashing a multi-GB generator image for every solve.
        st = Path(self.site.sif).stat()
        return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns

    def check(self):
        require(self._image_stamp() == self.image_stamp, "generator image changed during navigation")
        require(file_sha256(self.model_file) == self.identity["effective_model"], "effective model changed")

    def contains(self, point):
        try:
            inputs.resolve_spectrum(self.problem, point)
            return not inputs.spectrum_warnings(self.problem, point)
        except (ValueError, ZeroDivisionError, SystemExit):
            return False

    def batch(self, folder, program, threads, points, gradient, cold, witness):
        if gradient:
            points = [*points, *stencil(points[0], self.axes, gradient)]
        coords = {f"p{i}": {k: format(v, "f") for k, v in p.items()} for i, p in enumerate(points)}
        blocks = (folder if cold else folder.parent) / "blocks"
        data = folder / "pmp"
        path = pmp.write_request(self.problem, self.model_file, coords, data, blocks, self.node.cores)
        _generate(self.site, self.node, path, folder / "generate")
        manifests = list(pmp.pmp_lists(data, coords).values())
        if gradient:
            require(len(points) == 1+2*len(gradient) and all(_layout(m) == _layout(manifests[0])
                    for m in manifests[1:]), "changing stencil layout, use solved differences")
        req = dict(self.settings, threads=threads, manifests=list(map(str, manifests)), envelope=bool(gradient))
        raw = json.dumps(req)
        (folder / "solver.json").write_text(raw+"\n")
        output = folder / "solver.jsonl"
        env = dict(local_env(), SLURM_NTASKS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
        with output.open("w") as log, (folder / "solver.err").open("w") as err:
            proc = subprocess.run([program], input=raw, text=True, stdout=log, stderr=err, env=env)
        rows = [json.loads(line) for line in output.read_text().splitlines()]
        if proc.returncode:
            status = next((r["status"] for r in rows if not r["accepted"]), f"exit {proc.returncode}")
            raise ValueError(f"SDPX failed ({status}), see {folder / 'solver.err'} and {output}")
        require(len(rows) == (1 if gradient else len(points)), "truncated SDPX batch")
        result = []
        for i, row in enumerate(rows):
            with localcontext() as ctx:
                ctx.prec = max(ctx.prec, req["precision"]//3+24)
                value, noise = _audit(row, req, manifests[i])
            partials = None
            if gradient:
                panels = row["panels"]
                delta = []
                for m, a in zip(manifests[1:], panels, strict=True):
                    require(a["manifest"] == str(m) and a["pmp_sha256"] == _digest(m), "wrong derivative panel")
                    delta.append(number(a["lagrangian"]))
                partials = {k: (delta[2*j]-delta[2*j+1])/(2*self.axes[k].step) for j, k in enumerate(gradient)}
            if witness:
                require(abs(value) > noise and number(row["objective"])*value > 0, "ambiguous numerical sign")
            result.append(Sample(points[i], value, noise, row["status"], row, partials))
        return result


class Native:
    """Compiled mixed model. Keep its own domain, arithmetic and witness checks."""
    has_gradient = True

    def __init__(self, card, run, model, options):
        from . import sdpx_o2 as o2, sdpx_skydive
        def read(key):
            return tomllib.loads((card.parent/run["inputs"][key]).read_text(encoding="utf-8"))
        sdpx_skydive.check_model_card(run, model, read("spectrum"), read("objective"))
        require(not options, "the compiled adapter fixes its tolerances and gradient")
        gap, feas = o2.tolerances("left")
        self.cutoff = run["numerics"]["lambda"]
        self.query = None
        self.identity = dict(model=model["name"], coords=o2.AXES, normalization="Sigma",
                             anchor=["0.515", "1.508"], gap=gap, feasibility=feas, residuals="relative")

    def contains(self, point):
        return 0.5 < float(point["Delta_phi"]) < float(point["Delta_s"]) < 3

    def batch(self, folder, program, threads, points, gradient, cold, witness):
        from . import sdpx_o2 as o2, sdpx_navigator as nav, sdpx_left
        if cold:
            self.sessions.close()
            self.query = None
        elif self.query is None:
            self.query = self.sessions.enter_context(sdpx_left.oracle(folder, program, threads, self.cutoff))
        result = []
        for i, point in enumerate(points):
            coords = [point[k] for k in o2.AXES]
            if cold:
                sub = folder / str(i)
                sub.mkdir()
                with sdpx_left.oracle(sub, program, threads, self.cutoff) as query:
                    j, row = query(coords, witness)
            else:
                j, row = self.query(coords, witness)
            require(row["phase"] == "QUERY" and row["tag"] == str(j) and row["precision"] == 512
                    and row["cached"] is False and row["cruise"] is False
                    and (j > 0 or (row["warm_start"] is False and row["reused"] is False))
                    and all(abs(number(v)-x) < D("1e-150") for x, v in zip(coords, row["point"], strict=True)),
                    "wrong native query")
            with localcontext() as ctx:
                ctx.prec = 185
                nav.check_solve(row, *o2.tolerances("left"), False, trace=not witness)
                if witness:
                    nav.sign(row)
            g = dict(zip(o2.AXES, map(number, row["gradient"]), strict=True))
            noise = max(number(row["residuals"][k]) for k in ("gap", "complementarity", "primal", "dual"))
            result.append(Sample(point, number(row["dual_objective"]), noise, row["status"], row,
                                 {k: g[k] for k in gradient} if gradient else None))
        return result


def _unknown(data, keys, label):
    require(isinstance(data, dict) and not set(data)-set(keys), f"unexpected {label} settings")


def _strict(value):
    if isinstance(value, dict):
        for v in value.values():
            _strict(v)
    elif isinstance(value, list):
        for v in value:
            _strict(v)
    else:
        require(not isinstance(value, float), "write decimals as quoted strings, never binary floats")


class CardModel:
    """Create a model from immutable card snapshots and record one directory per call."""

    def __init__(self, card, site, program, sha256, threads, folder, start):
        card = Path(card).resolve()
        self.folder, self.calls = folder, 0
        self.program, self.sha256, self.threads = str(program), sha256, threads
        require(Path(program).is_absolute() and Path(program).is_file() and os.access(program, os.X_OK)
                and file_sha256(program) == sha256, "expected a pinned absolute executable path")
        require(type(threads) is int and threads > 0, "invalid thread count")
        run = tomllib.loads(card.read_text(encoding="utf-8"))
        require(run["format"] == "bootlab-run/1", "expected bootlab-run/1")
        _strict(run)
        _unknown(run, ("format", "name", "inputs", "coords", "numerics", "navigator"), "run")
        _unknown(run["inputs"], ("model", "spectrum", "objective"), "input")
        _unknown(run["coords"], ("names", "fixed"), "coordinate")
        n = run["numerics"]
        _unknown(n, ("lambda", "spins", "block_preset", "block_precision", "solver_precision"), "numerics")
        if "block_precision" in n:
            require(type(n["block_precision"]) is int and n["block_precision"] > 0, "invalid block precision")
        require(type(n["lambda"]) is int and type(n["solver_precision"]) is int
                and 128 <= n["solver_precision"] <= 2048 and n["solver_precision"] % 64 == 0
                and n.get("block_preset", "simpleboot") in ("simpleboot", "upstream"), "invalid numerics")
        if "spins" in n:
            spins = n["spins"]
            require(isinstance(spins, list) and spins and all(type(i) is int and i >= 0 for i in spins)
                    and len(spins) == len(set(spins)), "invalid spin list")
        paths = {k: card.parent/run["inputs"][k] for k in ("model", "spectrum", "objective")}
        self.sources = dict(paths, card=card)
        hashes = self.digests()
        model = json.loads(paths["model"].read_bytes(), parse_float=inputs._reject_float,
                           parse_constant=inputs._reject_float)
        for name in ("spectrum", "objective"):
            _strict(tomllib.loads(paths[name].read_text(encoding="utf-8")))
        nav = run["navigator"]
        _unknown(nav, ("axes", "sdpx", "tolerances"), "navigator")
        opts = nav.get("sdpx", {})
        if model["format"] == "bt-model/2":
            require(site, "provide --site for the BootLab polynomial generator")
            backend = Polynomial(card, site, opts, folder)
            require(threads <= backend.node.cores, "more threads than allocated physical cores")
        elif model["format"] == "sdpx-o2/1":
            require(site is None, "the compiled model does not read generator site settings")
            backend = Native(card, run, model, opts)
        else:
            raise ValueError("unsupported card format; provide a navigator.Model adapter")
        self.backend = backend
        self.sessions = backend.sessions = ExitStack()
        self.has_gradient = backend.has_gradient
        names = backend.identity["coords"]
        require(set(start) <= set(names) == nav["axes"].keys(), "missing or unexpected coordinate")
        for k in names:
            require(set(nav["axes"][k]) == {"start", "lower", "upper", "scale", "step"}, f"invalid axis {k}")
        self.axes = backend.axes = {k: Axis(**(nav["axes"][k] | ({"start": start[k]} if k in start else {})))
                                    for k in names}
        self.tolerances = nav.get("tolerances", {})
        self.identity = dict(backend.identity, hashes=hashes, program_sha256=sha256, numerics=n, sdpx=opts)
        self.check()

    def digests(self):
        return {k: file_sha256(p) for k, p in self.sources.items()}

    def check(self):
        require(self.identity["hashes"] == self.digests() and file_sha256(self.program) == self.sha256,
                "physics inputs or solver changed during navigation")
        if isinstance(self.backend, Polynomial):
            self.backend.check()

    def contains(self, point):
        return self.backend.contains(point)

    def evaluate(self, points, *, gradient, cold, witness):
        self.check()
        self.calls += 1
        folder = self.folder / f"{self.calls:05d}"
        folder.mkdir()
        return self.backend.batch(folder, self.program, self.threads, points, gradient, cold, witness)
