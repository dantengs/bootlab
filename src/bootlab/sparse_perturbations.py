"""Convert changed gen5 PMP parts and publish ordinary complete SDP directories.

Inputs are immutable for the duration of one local step. Sharing means the
same file in the same manifest position, never a numerical tolerance, an OPE
name, or a hash inferred from a filename. No cache survives this call.
"""
import json
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory


_MATRIX = re.compile(rb'^\s*\{\s*"PositiveMatrixWithPrefactorArray"\s*:\s*\[\s*\{')
_GLOBAL = ("objectives.json", "normalization.json")


def _parts(nsv):
    paths = Path(nsv).read_bytes().removesuffix(b"\0").split(b"\0")
    if len(paths) < 3 or not all(os.path.isabs(p) and p.endswith(b".json") for p in paths):
        raise ValueError("unsupported PMP manifest")
    return paths


def _nonempty(parts):
    # A parseable gen5 part with this prefix contains at least one matrix.
    # After conversion the reported total must equal the part count. Together
    # these tests prove one matrix per part without parsing GB of polynomials.
    for part in parts:
        with open(part, "rb") as f:
            if not _MATRIX.match(f.read(128)):
                raise ValueError("unsupported or empty matrix part")


def _plan(lists, folder, program, audit):
    if Path(program).name != "pmp2sdp_3.0sky" or "c" not in lists:
        raise ValueError("unsupported converter or missing centre")
    origin = _parts(lists["c"])
    for path, field in zip(origin[:2], ("objective", "normalization")):
        with open(path, "rb") as f:
            obj = json.load(f)
        if not isinstance(obj, dict) or list(obj) != [field] or not isinstance(obj[field], list) or not obj[field]:
            raise ValueError("unsupported global part")
    blocks = audit["blocks"] = len(origin) - 2
    plans = {}
    for name, nsv in lists.items():
        if name == "c":
            continue
        try:
            if not re.fullmatch(r"plus_[0-9]+", name):
                raise ValueError("not a positive neighbour")
            paths = _parts(nsv)
            if len(paths) != len(origin) or paths[:2] != origin[:2]:
                raise ValueError("different layout, objective or normalization")
            changed = [i for i in range(blocks) if paths[i + 2] != origin[i + 2]]
            if not changed or 2 * len(changed) > blocks:
                raise ValueError("no sparse subset")
            delta = [paths[i + 2] for i in changed]
            _nonempty(delta)
            compact = folder / (name + ".nsv")
            compact.write_bytes(b"\0".join(paths[:2] + delta) + b"\0")
            plans[name] = (compact, changed)
            audit["directions"][name] = {"mode": "planned", "changed": changed}
        except (OSError, ValueError) as exc:
            audit["directions"][name] = {"mode": "dense", "reason": str(exc)}
    if plans:
        _nonempty(origin[2:])
    return plans


def _check_output(folder, blocks, nsv, prec):
    control = json.loads((folder / "control.json").read_bytes())
    suffix = f" --precision {prec} --input {nsv} --output {folder}"
    if (not isinstance(control, dict) or set(control) != {"num_blocks", "command"}
            or control["num_blocks"] != blocks or not isinstance(control["command"], str)
            or not control["command"].endswith(suffix)):
        raise ValueError("unexpected block count or converter command")
    files = {"control.json", *_GLOBAL}
    files.update(f"block_{kind}_{i}.{ext}" for i in range(blocks) for kind, ext in (("info", "json"), ("data", "bin")))
    if {p.name for p in folder.iterdir()} != files:
        raise ValueError("unexpected SDP layout")
    return control


def _expand(ready, centre, partial, compact, changed, full, blocks, prec):
    control = _check_output(partial, len(changed), compact, prec)
    ready.mkdir()
    for filename in _GLOBAL:
        if (centre / filename).read_bytes() != (partial / filename).read_bytes():
            raise ValueError("different converted objective or normalization")
        os.link(centre / filename, ready / filename)
    local = {index: i for i, index in enumerate(changed)}
    for index in range(blocks):
        source, i = (partial, local[index]) if index in local else (centre, index)
        info = f"block_info_{index}.json"
        src_info = source / f"block_info_{i}.json"
        if index in local and src_info.read_bytes() != (centre / info).read_bytes():
            raise ValueError("changed block layout")
        os.link(src_info, ready / info)
        os.link(source / f"block_data_{i}.bin", ready / f"block_data_{index}.bin")
    # Describe the full grid in control.json. The actual compact command is
    # preserved separately in pmp2sdp-<name>.cmd.
    control["num_blocks"] = blocks
    control["command"] = control["command"].replace(f" --input {compact} ", f" --input {full} ")
    (ready / "control.json").write_text(json.dumps(control, indent=2) + "\n", encoding="utf8")


def convert(lists, sdp_root, logs, prec, build, *, program="pmp2sdp_3.0sky"):
    """build(manifests, logs) is the normal memory-limited wave scheduler.

    Converter/Slurm errors propagate. On an unsupported output layout or a
    filesystem without hard links, run the original whole grid once, keeping
    the first set of logs. Never give a partial directory to the solver.
    """
    logs.mkdir(exist_ok=True, parents=True)
    sdp_root.parent.mkdir(exist_ok=True, parents=True)
    audit = {"precision": prec, "blocks": None, "directions": {}}

    def record():
        (logs / "sparse-perturbations.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf8")

    with TemporaryDirectory(dir=sdp_root.parent, prefix="sparse-") as tmp:
        folder = Path(tmp)
        try:
            plans = _plan(lists, folder, program, audit)
        except (OSError, ValueError) as exc:
            plans = {}
            audit["directions"] = {n: {"mode": "dense", "reason": str(exc)} for n in lists if n != "c"}
        record()
        manifests = {n: plans[n][0] if n in plans else path for n, path in lists.items()}
        sdps = build(manifests, logs)
        if not plans:
            return sdps
        blocks = audit["blocks"]
        try:
            _check_output(sdps["c"], blocks, lists["c"], prec)
            for name, (compact, changed) in plans.items():
                _expand(folder / name, sdps["c"], sdps[name], compact, changed, lists[name], blocks, prec)
        except (OSError, ValueError) as exc:
            for name in plans:
                audit["directions"][name].update(mode="dense", reason=str(exc))
            record()
            fallback = logs / "sparse-fallback"
            fallback.mkdir(exist_ok=True)
            return build(lists, fallback)
        for name, (_, changed) in plans.items():
            sdps[name].rename(folder / (name + "-partial"))
            (folder / name).rename(sdps[name])
            audit["directions"][name].update(mode="sparse", linked=blocks - len(changed))
        record()
        return sdps
