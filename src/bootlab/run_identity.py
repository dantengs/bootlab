"""Bind a Skydive journal and its endpoint to the physical problem, independent of run controls."""
import hashlib
import json
import re
import tomllib
from dataclasses import replace
from pathlib import Path

from .dual_mu_deploy import sdpx_switches
from .numbers import decimal_text, frac
from .report import CLOCK
from .skydive_journal import KERNEL_KEYS, record_digest, save_json, solve_inputs
from .skydive_state import kernel_identity


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _digest(value):
    return _sha(json.dumps(value, sort_keys=True, default=str).encode())


def _numerics(values):
    # The active solver precision can change on a hot restart.
    return {k: v for k, v in values.items() if k != "solver_precision"}


def identity(problem):
    return {"version": 1, "coords": problem.coords, "fixed": problem.fixed_coords,
            "model": _digest(problem.model), "objective": _digest(problem.objective),
            "spectrum": _digest(problem.spectrum), "numerics": _digest(_numerics(problem.numerics))}


def _logged_card(run_dir):
    """Recover the first logged run.toml only when its original content hash matches."""
    log = run_dir / "driver.log"
    if not log.is_file():
        return None
    text = log.read_text(errors="replace")
    m = re.search(r"run\.toml sha256 ([a-f0-9]{12}):\n", text)
    if not m:
        return None
    lines = []
    for line in text[m.end():].split("\n"):
        if line and not line.startswith(" " * CLOCK):
            break
        lines.append(line[CLOCK:])
    card = "\n".join(lines)
    for candidate in (card, card.removesuffix("\n")):
        if _sha(candidate.encode()).startswith(m[1]):
            return tomllib.loads(candidate)
    return None


def _verified_legacy(problem, run_dir, history):
    """Use a v1 input digest, or the original files plus independent coordinate evidence."""
    result_path = run_dir / "result.json"
    old = json.loads(result_path.read_text()) if result_path.is_file() else {}
    if "replay" in old:
        raise SystemExit(f"{run_dir}: replay has no physical endpoint")
    saved = old.get("inputs")
    card = _logged_card(run_dir)
    fixed = problem.fixed_coords
    if card:
        coords = card.get("coords", {})
        original = {k: decimal_text(frac(v)) for k, v in coords.get("fixed", {}).items()}
        if original != fixed or coords.get("names") != problem.coords:
            raise SystemExit(f"{run_dir}: changed coordinates or fixed values since the original run")
        if _numerics(card.get("numerics", {})) != _numerics(problem.numerics):
            raise SystemExit(f"{run_dir}: changed numerical problem since the original run")
    numerics = _numerics(problem.numerics)
    versions = [problem.numerics, numerics]
    if card:
        versions.append(card.get("numerics", {}))
    for bits in {row.get("precision") for row in history if type(row.get("precision")) is int}:
        versions.extend({**numerics, "solver_precision": v} for v in (bits, str(bits)))
    if saved:
        for key in ("model", "spectrum", "objective"):
            path = problem.run_toml.parent / problem.run["inputs"][key]
            if saved.get(path.name) != _sha(path.read_bytes()):
                raise SystemExit(f"{run_dir}: changed {key} since the original solve")
        hashes = {_digest(n) for n in versions}
        if saved.get("numerics") not in hashes or old.get("coords", problem.coords) != problem.coords:
            raise SystemExit(f"{run_dir}: changed numerical problem or coordinates")
    kept = run_dir / "checkpoint" / "kept"
    proofs = [run_dir / "endpoint" / "checkpoint" / "solve.json"]
    proofs.extend(kept / str(i) / "solve.json" for i in range(len(history) + 1, 0, -1))
    candidates = [{**problem.run, "numerics": n} for n in versions]
    if card and "skydive" in card:
        candidates.append(card)
    # Pre-pin hashes can still identify the *physical* inputs, never a pending solve.
    digests = {solve_inputs(replace(problem, run=run), legacy=legacy) for run in candidates for legacy in (False, True)}
    for path in proofs:
        if not path.is_file():
            continue
        call = json.loads(path.read_text()).get("call", {})
        if call.get("coords") == problem.coords and call.get("inputs") in digests:
            return True
        if call.get("inputs") and not card:
            # The old file hashes alone omit fixed coordinates.
            return False
    return bool(saved and (card or not fixed))


def single_versions(site):
    versions = {"dynamical_sdp_sha256": site.dynamical_sdp_sha256}
    if switches := sdpx_switches(site):
        versions["sdpx_switches_sha256"] = _digest(switches)
    return versions


def _single_pin(versions):
    if not isinstance(versions, dict):
        return None
    binary = versions.get("dynamical_sdp_sha256")
    # Keep the original marker byte-for-byte for a plain single-mu site.
    if "sdpx_switches_sha256" not in versions:
        return binary
    return _digest([binary, versions["sdpx_switches_sha256"]])


def single_solver(site, run_dir, *, bind=False):
    """Keep an optional external solver pin separate from the physics identity."""
    pin = _single_pin(single_versions(site)) if getattr(site, "dynamical_sdp_sha256", None) else None
    marker = run_dir / ".single-solver.sha256"
    result = run_dir / "result.json"
    if marker.exists():
        previous = marker.read_text().strip()
    elif result.is_file():
        # Single-mu jobs written before the marker recorded the digest in versions.
        # Ordinary runs recover a truncated result from their retained receipt.
        # An external pin still requires positive evidence of the original digest.
        try:
            payload = json.loads(result.read_bytes())
        except (ValueError, UnicodeError):
            payload = None
        versions = payload.get("versions") if isinstance(payload, dict) else None
        previous = _single_pin(versions)
    elif (run_dir / "solves.jsonl").exists() or any(
            path.name != "block_timings" for path in (run_dir / "checkpoint").glob("*")):
        previous = None
    else:
        previous = pin
    if previous != pin:
        raise SystemExit(f"{run_dir}: single-mu solver pin changed or missing. Use a new run directory.")
    if bind and pin is not None and not marker.exists():
        with marker.open("x") as stream:
            stream.write(pin + "\n")


def check_mode(problem, run_dir):
    table = "feasibility" in problem.run
    incompatible = (("solves.jsonl", ".physics.json", "endpoint") if table else
                    ("feasibility-inputs.json", "queue.jsonl", "points.jsonl"))
    if any((run_dir / name).exists() for name in incompatible):
        raise SystemExit(f"{run_dir}: cannot switch between feasibility and another run mode")
    if "scan" in problem.run and ((run_dir / ".physics.json").exists() or (run_dir / "endpoint").exists()):
        raise SystemExit(f"{run_dir}: cannot resume a Skydive trajectory as a scan")


def verify_model(problem, path):
    """The scalar generator reads this exact snapshot, even if the card refers elsewhere."""
    if json.loads(path.read_text(encoding="utf-8")) != problem.model:
        raise SystemExit(f"{path}: physical inputs disagree with the generator's model.json")


def endpoint_point(problem, run_dir, history):
    verify(problem, run_dir, history, endpoint=True)
    path = run_dir / "result.json"
    if not path.is_file():
        return {}
    result = json.loads(path.read_text())
    if result.get("status") != "converged":
        raise SystemExit(f"{path}: no converged endpoint")
    last = history[-1] if history else {}
    if (result.get("coords") != problem.coords or last.get("verdict") != "optimal"
            or (last["step"], last["x"], last.get("gap")) !=
               (result.get("steps"), result.get("x"), result.get("gap"))):
        raise SystemExit(f"{path}: endpoint does not match the last optimal solve")
    return problem.full_point(dict(zip(problem.coords, last["x"], strict=True)))


def _legacy_dual_solver(problem, run_dir, history, bind):
    """A pre-pin dual trajectory needs its original result before resume removes that file."""
    if not history:
        return
    # Older drivers did not include mode fields on a failed attempt.
    committed = [r for r in history if r.get("verdict") != "aborted"]
    last = committed[-1] if committed else history[-1]
    # Adaptive single-mu finish calls could also lack mode fields. If the
    # optimum is retracted, its dual predecessor must remain identifiable.
    if any(k in last for k in KERNEL_KEYS) or not any(
            k in row for row in (committed or history) for k in ("solver_mode", "dual_feedback", "dual_mu_start_upper")):
        return
    expected = kernel_identity(problem)
    if "dual_mu_kernel" not in expected:
        return  # Explicit hot switch to ordinary single mu, or the separately pinned sparse reader.
    marker = run_dir / ".legacy-dual-solver.json"
    # resume_call may retract an unproven final optimum. Authorize only
    # the precise preceding state from this same verified journal.
    records = [record_digest(last)]
    if last.get("verdict") == "optimal" and len(committed) > 1:
        records.append(record_digest(committed[-2]))
    try:
        if marker.exists():
            proof = json.loads(marker.read_bytes())
            if (not isinstance(proof["records"], list) or records[0] not in proof["records"]
                    or any(proof[k] != v for k, v in expected.items())):
                raise ValueError
            return
        versions = json.loads((run_dir / "result.json").read_bytes())["versions"]
        if any(versions[k] != expected[k] for k in ("dual_mu_revision", "dual_mu_sha256")):
            raise ValueError
        if bind:
            save_json(marker, {"records": records, **expected})
    except (OSError, ValueError, TypeError, KeyError):
        raise SystemExit(f"{run_dir}: legacy dual-mu solver identity missing or changed. Use a new run directory.") from None


def verify(problem, run_dir: Path, history, *, endpoint=False, bind_solver=False):
    """Check provenance before recovering, truncating a journal or evaluating an endpoint."""
    marker = run_dir / ".physics.json"
    try:
        if not problem.builtin and problem.run_toml.parent == run_dir.resolve():
            verify_model(problem, run_dir / "model.json")
        if marker.is_file():
            if json.loads(marker.read_text()) != identity(problem):
                raise SystemExit(f"{run_dir}: physical inputs differ from the recorded run")
        elif (history or endpoint or (run_dir / "result.json").exists()
              or (run_dir / "checkpoint" / "checkpoint.json").exists()) and not _verified_legacy(problem, run_dir, history):
            raise SystemExit(f"{run_dir}: cannot verify legacy physical inputs. Keep this run intact and start a new run.")
        _legacy_dual_solver(problem, run_dir, history, bind_solver)
    except (ValueError, TypeError, OSError, KeyError, AttributeError, ZeroDivisionError) as e:
        raise SystemExit(f"{run_dir}: cannot verify physical inputs: {e}") from None


def bind(problem, run_dir: Path, history):
    """Publish identity before the first solve, including calls without a binary checkpoint."""
    verify(problem, run_dir, history, bind_solver=True)
    marker = run_dir / ".physics.json"
    if not marker.exists():
        payload = json.dumps(identity(problem), sort_keys=True) + "\n"
        with marker.open("x") as f:
            f.write(payload)
