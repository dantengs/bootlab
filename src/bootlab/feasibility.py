"""Single-node, single-slot point-table driver for bt-model/2 inputs."""
import hashlib
import json
import shutil
import subprocess
import time
import uuid
from dataclasses import replace
from decimal import Decimal
from pathlib import Path

from . import bench, execute, inputs, pmp, point, report, run_identity, search
from .inputs import DEFAULT_FEASIBILITY_SDPB, FEASIBILITY_SDPB
from .solver_defaults import solver_defaults
from .numbers import decimal_text, dumps, frac
from .checkpoint_store import CheckpointStore, _rank_sizes, rank_files


def programs(problem, site, directory=None, *, for_stop=False):
    """Freeze a matched converter and solver without changing the shared site."""
    table = problem.run["feasibility"]
    selected = FEASIBILITY_SDPB[table.get("sdpb_version", DEFAULT_FEASIBILITY_SDPB)]
    if directory is None:
        return selected
    path = Path(directory) / "feasibility-inputs.json"
    if not path.exists():
        if any((path.parent / name).exists() for name in ("queue.jsonl", "points.jsonl")):
            raise SystemExit("feasibility journal has no input identity; refusing to replay")
        return selected
    saved = json.loads(path.read_text())
    pair = saved.get("pmp2sdp"), saved.get("sdpb")
    # Earlier cards inherited the site. Never execute arbitrary paths from a journal.
    if pair not in FEASIBILITY_SDPB.values() and pair != (site.pmp2sdp, site.sdpb):
        raise SystemExit("feasibility solver changed; start a new run")
    # Stop targets the running ranks even if the card was edited after launch.
    if not for_stop and "sdpb_version" in table and pair != selected:
        raise SystemExit("feasibility solver changed; start a new run")
    return pair


def _input_hashes(directory):
    paths = [directory / name for name in ("run.toml", "model.json", "spectrum.toml", "objective.toml")]
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def _identity(problem, directory, site):
    hashes = _input_hashes(directory)
    with open(site.sif, "rb") as image:
        hashes["image"] = hashlib.file_digest(image, "sha256").hexdigest()
    hashes.update(generator=pmp.generator_program(site, False), pmp2sdp=site.pmp2sdp, sdpb=site.sdpb)
    hashes["site_environment"] = _environment(site)
    return hashes


def _environment(site):
    environment = {name: getattr(site, name, None) for name in
                   ("binds", "env", "env_unset", "generator_distribution")}
    return hashlib.sha256(json.dumps(environment, sort_keys=True).encode()).hexdigest()


def _legacy_environment(site, directory, saved):
    """Reconstruct old dynamic mounts without opening paths supplied by a request."""
    for request in directory.glob("points/*/*/request.json"):
        try:
            scratch = Path(json.loads(request.read_text())["blocks"]).parent
        except (ValueError, KeyError, TypeError, OSError):
            continue
        if scratch.name != directory.name:
            continue
        old = replace(site, binds=site.binds + [str(scratch)])
        if _environment(execute.with_binds(old, [directory])) == saved:
            return saved
    return None


def _coordinates(problem, x):
    return {"p": {c: decimal_text(frac(v)) for c, v in zip(problem.coords, x, strict=True)}}


def _interrupted(row):
    return (row.get("verdict") == "aborted" and str(row.get("reason")).startswith("unfinished:") and
            isinstance(row.get("raw"), dict) and
            row["raw"].get("terminateReason") in ("SIGTERM signal received", "maxRuntime exceeded"))


def _read_output(path):
    data = path.read_bytes()
    return point.parse_output(data.decode()), hashlib.sha256(data).hexdigest()


def _flags(settings):
    flags = []
    for name, value in settings.items():
        if value is False:
            continue
        flags.append(f"--{name}")
        if value is not True:
            flags.append(str(value))
    return flags


def sdp_manifest(directory):
    """Bind a checkpoint to every byte of the SDP used to generate it."""
    directory = Path(directory)
    if directory.is_symlink():
        raise ValueError("symlinked SDP")
    files = {}
    for path in sorted(directory.rglob("*")):
        if path.is_symlink():
            raise ValueError("symlink in SDP")
        if path.is_file():
            with path.open("rb") as f:
                files[path.relative_to(directory).as_posix()] = hashlib.file_digest(f, "sha256").hexdigest()
        elif not path.is_dir():
            raise ValueError("unexpected SDP entry")
    if not files:
        raise ValueError("empty SDP")
    return files


def checkpoint_fingerprint(directory, receipt, node, procs, bits):
    """Validate the committed SDPB generation and hash its exact rank bytes."""
    try:
        directory = Path(directory)
        if directory.is_symlink():
            return None
        if (directory / "checkpoint.json").is_symlink():
            return None
        data = json.loads((directory / "checkpoint.json").read_text())
        generation = CheckpointStore(directory).generation()
        if int(data["options"]["precision"]) != bits:
            return None
        if data["options"]["sdpDir"] != receipt["sdp_path"]:
            return None
        lay = {"nodes": [node.host], "node_type": node.node_type, "ppn": procs, "precision": bits}
        wanted = set(rank_files(lay, generation))
        found = {p.name for p in directory.iterdir() if p.name.startswith(f"checkpoint_{generation}_")}
        if found != wanted:
            return None
        _rank_sizes(directory, lay, generation)
        # SDPB assigns blocks to ranks using these costs. Never re-time a multi-rank checkpoint.
        if procs > 1:
            timings = directory / "block_timings"
            if timings.is_symlink() or not timings.is_file() or not timings.stat().st_size:
                return None
            wanted.add("block_timings")
        hashes = {}
        for name in sorted(wanted | {"checkpoint.json"}):
            with (directory / name).open("rb") as f:
                hashes[name] = hashlib.file_digest(f, "sha256").hexdigest()
        return {"generation": generation, "sha256": hashes}
    except (OSError, ValueError, TypeError, KeyError):
        return None


def interrupted_checkpoint(directory, receipt, item, manifest, node, procs, bits):
    """Return a same-point generation only when its saved provenance matches."""
    if (receipt.get("id"), receipt.get("x"), receipt.get("sdp_sha256"), receipt.get("layout")) != (
            item["id"], item["x"], manifest,
            {"nodes": 1, "node_type": node.node_type, "procs": procs, "precision": bits}):
        return None
    fingerprint = checkpoint_fingerprint(directory, receipt, node, procs, bits)
    if fingerprint is None or fingerprint != receipt.get("checkpoint"):
        return None
    return fingerprint["generation"]


class Run:
    def __init__(self, problem, site, node, run_dir, scratch):
        converter, solver = programs(problem, site, run_dir)
        self.programs = {"pmp2sdp": converter, "sdpb": solver}
        self.template = replace(site, **self.programs)
        self.site = execute.with_binds(self.template, [scratch, run_dir])
        self.p, self.node = problem, node
        self.dir, self.scratch = Path(run_dir), Path(scratch)
        self.decide = problem.run.get("point", {}).get("decide", "jump")
        defaults = point.jump_defaults if self.decide == "jump" else solver_defaults
        self.options = {**defaults((problem.numerics["lambda"] + 1) // 2), **problem.run.get("solver", {}),
                        "precision": problem.solver_precision()}

    def freeze_inputs(self):
        ident = _identity(self.p, self.dir, self.template)
        # The CLI loads the card before waiting for resources and claiming scratch.
        run_identity.verify_model(self.p, self.dir / "model.json")
        for key, name in (("model", "model.json"), ("spectrum", "spectrum.toml"), ("objective", "objective.toml")):
            if (self.dir / self.p.run["inputs"][key]).resolve() != (self.dir / name).absolute():
                raise ValueError("feasibility run must use its local input snapshots")
        if self.p != inputs.load(self.dir / "run.toml") or not _input_hashes(self.dir).items() <= ident.items():
            raise ValueError("feasibility inputs changed before execution")
        path = self.dir / "feasibility-inputs.json"
        if not path.exists():
            ident["run_id"] = uuid.uuid4().hex
            tmp = path.with_suffix("." + ident["run_id"] + ".new")
            with tmp.open("x") as f:
                json.dump(ident, f, indent=2)
                f.write("\n")
            tmp.replace(path)
        saved = json.loads(path.read_text())
        if "run_id" in saved:
            ident["run_id"] = uuid.UUID(hex=saved["run_id"]).hex
        else:
            # The legacy digest included the mounts added by the driver.
            ident["site_environment"] = _environment(self.site)
            if ident["site_environment"] != saved.get("site_environment"):
                original = _legacy_environment(self.template, self.dir, saved.get("site_environment"))
                if original:
                    ident["site_environment"] = original
        if saved != ident:
            raise SystemExit("feasibility inputs changed; start a new run")
        self.binding = hashlib.sha256(json.dumps(ident, sort_keys=True).encode()).hexdigest()
        self.legacy = "run_id" not in ident
        self.frozen = ident
        return ident

    def check_inputs(self):
        if any(self.frozen[k] != v for k, v in _input_hashes(self.dir).items()):
            raise ValueError("feasibility inputs changed during execution")

    def verify_record(self, row):
        """Rebuild the physical request and reclassify the exact archived output."""
        attempt = row.get("attempt")
        if type(attempt) is not int or attempt < 1:
            raise ValueError("point result has no valid attempt")
        output = Path("points") / str(row["id"]) / str(attempt)
        if row.get("output") != str(output) or row.get("precision") != self.options["precision"]:
            raise ValueError("point result provenance does not match")
        logs = self.dir / output
        options = row.get("solver")
        if not isinstance(options, dict):
            raise ValueError("point result lacks solver settings")
        expected = self.options.copy()
        if "maxRuntime" in options and self.node.launcher != "local" and options != expected:
            limit = options["maxRuntime"]
            if type(limit) is not int or not 0 < limit <= int(expected.get("maxRuntime", limit)):
                raise ValueError("invalid point time limit")
            expected["maxRuntime"] = limit
        if options != expected:
            raise ValueError("point result solver settings do not match")
        receipt = json.loads((logs / "receipt.json").read_text())
        if not isinstance(receipt, dict):
            raise ValueError("invalid point call receipt")
        data = (logs / "request.json").read_bytes()
        request = json.loads(data, parse_float=Decimal)
        if not isinstance(request, dict):
            raise ValueError("invalid point request")
        wanted = pmp.request_data(self.p, self.dir / "model.json", _coordinates(self.p, row["x"]), row["precision"])
        for key in ("out", "blocks", "cores"):
            request.pop(key)
        if not self.legacy and isinstance(request.get("model"), dict):
            # A new receipt pins the model bytes even if the run has moved.
            wanted["model"]["file"] = request["model"].get("file")
        if request != json.loads(dumps(wanted), parse_float=Decimal):
            raise ValueError("point request differs from the frozen problem")
        fields = {k: row[k] for k in ("id", "x", "solver", "procs")}
        if not self.legacy or "inputs_sha256" in row or "inputs_sha256" in receipt:
            if row.get("inputs_sha256") != self.binding or row.get("programs") != self.programs:
                raise ValueError("point belongs to different inputs or run")
            fields.update({k: row[k] for k in ("attempt", "inputs_sha256", "exit_code", "output_sha256", "start", "source_attempt",
                                                "source_generation", "sdp_source_attempt")})
        if row.get("warm_from") is not None or row["start"] not in ("cold", "resume"):
            raise ValueError("invalid point start")
        if row["start"] == "cold" and (row.get("source_attempt") is not None or
                row.get("source_generation") is not None or row.get("sdp_source_attempt", attempt) != attempt):
            raise ValueError("invalid cold point provenance")
        fields["request_sha256"] = hashlib.sha256(data).hexdigest()
        if any(k not in receipt or receipt[k] != v for k, v in fields.items()):
            raise ValueError("point call receipt does not match")
        raw, digest = _read_output(logs / "out.txt")
        if raw != row.get("raw") or digest != row.get("output_sha256"):
            raise ValueError("point result lacks matching original output")
        verdict, reason = point.assess(raw, options, self.decide, exit_code=row.get("exit_code", -1),
                                       warm_from=row["id"] if row.get("start") == "resume" else row.get("warm_from"))
        if (verdict, reason) != (row["verdict"], row.get("reason")):
            raise ValueError("point result differs from its original solver output")
        return receipt

    def verify_chain(self, attempts):
        """A restart must trace back to a cold solve of the same point."""
        row = attempts[-1]
        result = receipt = self.verify_record(row)
        for previous in reversed(attempts[:-1]):
            if row["start"] == "cold":
                break
            if (not _interrupted(previous) or previous["attempt"] != row["source_attempt"] or
                    previous["attempt"] >= row["attempt"]):
                raise ValueError("invalid point restart source")
            source = self.verify_record(previous)
            if (source["checkpoint"]["generation"] != row["source_generation"] or
                    any(source[k] != receipt[k] for k in ("sdp_source_attempt", "sdp_sha256", "layout", "sdp_path"))):
                raise ValueError("point restart generation or SDP changed")
            row, receipt = previous, source
        if row["start"] != "cold":
            raise ValueError("missing point restart source")
        return result

    def verify_history(self, rows):
        attempts = {}
        for row in rows:
            if "programs" in row and row["programs"] != self.programs:
                raise ValueError("point programs disagree with the frozen run")
            history = attempts.setdefault(row["id"], [])
            history.append(row)
            if row["verdict"] == "aborted":
                continue  # Never a result. Check before using its checkpoint instead.
            try:
                self.verify_chain(history)
            except (KeyError, TypeError, OSError) as exc:
                raise ValueError("incomplete point history") from exc

    def resume_source(self, item, previous, procs, size):
        if not previous:
            return None
        row = previous[-1]
        if not _interrupted(row):
            return None
        attempt = row.get("attempt")
        try:
            receipt = self.verify_chain(previous)
            if row["procs"] != procs or row.get("programs", self.programs) != self.programs:
                return None
            sdp_attempt = receipt.get("sdp_source_attempt")
            if (type(sdp_attempt) is not int or not 1 <= sdp_attempt <= attempt or
                    sdp_attempt != row.get("sdp_source_attempt")):
                return None
            source_sdp = self.scratch / f"point_{item['id']}_{sdp_attempt}" / "sdp" / "p"
            if receipt["sdp_path"] != str(source_sdp) or row.get("size") != size:
                return None
            # Use exactly the recorded SDP, including control.json. Its command
            # contains attempt-specific paths, so a regenerated file differs.
            manifest = sdp_manifest(source_sdp)
            ck = self.dir / "checkpoint" / str(item["id"]) / str(attempt)
            generation = interrupted_checkpoint(ck, receipt, item, manifest, self.node, procs, self.options["precision"])
            if generation is not None:
                return ck, attempt, generation, source_sdp, manifest, sdp_attempt
        except (OSError, ValueError, KeyError, TypeError, ArithmeticError):
            return None
        return None

    def solve(self, item, previous=()):
        i, x = item["id"], item["x"]
        attempts = self.dir / "points" / str(i)
        attempts.mkdir(parents=True, exist_ok=True)
        used = [r["attempt"] for r in previous if type(r.get("attempt")) is int]
        used.extend(int(p.name) for p in attempts.iterdir() if p.name.isdecimal())
        n = max([0, *used]) + 1
        while (self.dir / "checkpoint" / str(i) / str(n)).exists() or (self.scratch / f"point_{i}_{n}").exists():
            n += 1
        logs = attempts / str(n)
        logs.mkdir()
        work = self.scratch / f"point_{i}_{n}"
        work.mkdir(parents=True)
        bits = self.p.solver_precision()
        options = self.options.copy()
        row = {"id": i, "x": x, "precision": bits, "warm_from": None, "start": "cold",
               "inputs_sha256": self.binding, "source_attempt": None,
               "source_generation": None, "slot": 0, "node": self.node.host,
               "programs": self.programs, "solver": options, "attempt": n, "output": str(logs.relative_to(self.dir))}
        started = time.monotonic()
        try:
            self.check_inputs()
            pmps = work / "pmp"
            request = pmp.write_request(self.p, self.dir / "model.json", _coordinates(self.p, x),
                                        pmps, self.scratch / "blocks", self.node.cores, bits)
            shutil.copyfile(request, logs / "request.json")
            pmp.generate(self.site, self.node, request, logs / "generator")
            self.check_inputs()
            lists = pmp.pmp_lists(pmps, ["p"])
            sdps, _ = execute.build_sdps(self.site, self.node, lists, work / "sdp", bits, logs, 1,
                                         bench.pmp2sdp_procs(self.node.cores, 1))
            size, blocks = execute.sdp_size(sdps["p"])
            procs, _ = bench.solver_procs(bench.load_bench(self.site.bench_dir, self.node.node_type),
                                           self.node.cores, size, blocks, self.site.sdpb, precision=bits)
            row.update(size={"n": size, "blocks": blocks}, procs=procs)
            size_info = {"n": size, "blocks": blocks}
            source = self.resume_source(item, previous, procs, size_info)
            chosen_sdp = source[3] if source else sdps["p"]
            manifest = source[4] if source else sdp_manifest(chosen_sdp)
            sdp_attempt = source[5] if source else n
            row["sdp_source_attempt"] = sdp_attempt
            if source:
                row.update(start="resume", source_attempt=source[1], source_generation=source[2])
            out = work / "out"
            out.mkdir()
            (out / "out.txt").symlink_to((logs / "out.txt").absolute())
            ck = self.dir / "checkpoint" / str(i) / str(n)
            ck.mkdir(parents=True)
            if self.node.launcher != "local":
                try:
                    left = execute.job_seconds_left() - 900
                except (AttributeError, subprocess.CalledProcessError) as exc:
                    raise ValueError("could not read Slurm job time") from exc
                if left <= 0:
                    row.update(verdict="aborted", reason="unfinished: insufficient job time",
                               seconds=round(time.monotonic() - started, 3))
                    return row
                options["maxRuntime"] = min(left, int(options.get("maxRuntime", left)))
            receipt = {k: row[k] for k in ("id", "x", "solver", "procs", "attempt", "inputs_sha256", "start",
                                           "source_attempt", "source_generation", "sdp_source_attempt")}
            receipt.update(layout={"nodes": 1, "node_type": self.node.node_type, "procs": procs, "precision": bits},
                           sdp_path=str(chosen_sdp), sdp_sha256=manifest,
                           request_sha256=hashlib.sha256(request.read_bytes()).hexdigest())
            (logs / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
            args = _flags(options) + (["--initialCheckpointDir", str(source[0])] if source else [])
            code = execute.run_sdpb(self.site, self.node, self.site.sdpb, procs, chosen_sdp, out,
                                    ck, args, logs / "sdpb")
            row["exit_code"] = code
            raw, digest = _read_output(logs / "out.txt")
            decision, reason = point.assess(raw, options, self.decide, exit_code=code, warm_from=i if source else None)
            row.update(verdict=decision, reason=reason, raw=raw, output_sha256=digest)
            receipt.update(exit_code=code, output_sha256=digest)
            if _interrupted(row):
                fingerprint = checkpoint_fingerprint(ck, receipt, self.node, procs, bits)
                if fingerprint:
                    receipt["checkpoint"] = fingerprint
            pending = logs / "receipt.json.new"
            with pending.open("x") as f:
                json.dump(receipt, f, indent=2)
                f.write("\n")
            pending.replace(logs / "receipt.json")
        except (execute.StepFailed, OSError, ValueError, KeyError, ArithmeticError) as exc:
            row.update(verdict="aborted", reason=f"failed: {exc}")
        row["seconds"] = round(time.monotonic() - started, 3)
        return row

    def run(self):
        search.check_run_paths(self.dir)
        ident = self.freeze_inputs()
        queue_path, points_path = self.dir / "queue.jsonl", self.dir / "points.jsonl"
        queue = search.read_log(queue_path, repair=True)
        results = search.read_log(points_path, repair=True)
        expected = [{"id": i, "x": list(map(str, x)), "purpose": "feasibility", "round": i, "extra": {}}
                    for i, x in enumerate(self.p.run["feasibility"]["points"])]
        if queue != expected[:len(queue)]:
            raise SystemExit("feasibility queue does not match the frozen point table")
        for item in expected[len(queue):]:
            search.append(queue_path, item)
        queue = expected
        known, pending = search.replay(queue, results)
        self.verify_history(results)
        status, reason = "done", "point table complete"
        undecided = next((i for i, row in known.items() if row["verdict"] == "undecided"), None)
        if undecided is not None:
            status, reason, pending = "stopped", f"undecided point {undecided}", []
        for item in pending:
            row = self.solve(item, [r for r in results if r.get("id") == item["id"]])
            search.append(points_path, row)
            results.append(row)
            if row["verdict"] != "aborted":
                execute.discard_step(self.site, self.node, self.scratch / f"point_{item['id']}_{row['attempt']}")
            report.emit(self.dir, f"point {item['id']}: {row['verdict']} ({row['reason']})")
            if row["verdict"] == "aborted":
                status = "failed" if row["reason"].startswith("failed:") else "unfinished"
                reason = row["reason"]
                break
            if row["verdict"] == "undecided":
                status, reason = "stopped", f"undecided point {item['id']}"
                break
        if results != search.read_log(points_path) or queue != search.read_log(queue_path):
            raise ValueError("point journals changed during execution")
        known, unfinished = search.replay(queue, results)
        if status == "done":
            self.check_inputs()
            if unfinished:
                raise ValueError("incomplete point table")
            self.verify_history(results)
        result = {"status": status, "reason": reason, "inputs": ident,
                  **{key: [i for i, row in known.items() if row["verdict"] == key]
                     for key in ("allowed", "excluded", "undecided", "skipped")}}
        tmp = self.dir / "result.json.new"
        tmp.write_text(json.dumps(result, indent=2) + "\n")
        tmp.replace(self.dir / "result.json")
        return result


def write_summary(run_dir):
    run_dir = Path(run_dir)
    rows = search.read_log(run_dir / "points.jsonl")
    out = [f"# {run_dir.name}", "", "The rows below are journal entries; this summary does not independently verify them.", "", "| Point | Coordinates | Verdict | Reason |", "| --- | --- | --- | --- |"]
    out += [f"| {r['id']} | {', '.join(r['x'])} | {r['verdict']} | {r['reason']} |" for r in rows]
    text = "\n".join(out) + "\n"
    (run_dir / "summary.md").write_text(text, encoding="utf-8")
    return text
