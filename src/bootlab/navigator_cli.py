"""Public standalone Navigator command. The original specialized commands stay separate."""
from dataclasses import asdict
import json
from pathlib import Path
import time

from . import navigator as nav
from .builtin import file_sha256
from .navigator_models import CardModel


def _encode(data):
    return json.dumps(data, default=str, ensure_ascii=False, allow_nan=False)


def _write(path, data):
    with path.open("x", encoding="utf-8") as f:
        f.write(_encode(data)+"\n")


def _vector(items):
    vector = {}
    for s in items or []:
        k, sep, v = s.partition("=")
        nav.require(sep and k and k not in vector, f"expected a unique name=value pair, got {s!r}")
        vector[k] = str(nav.number(v))
    return vector


def _request(args):
    if args.mode == "verify":
        nav.require(args.source and not any((args.axis, args.start, args.direction, args.maximize, args.plane,
                    args.segments, args.reverse, args.close, args.step)), "verify needs only --source and run options")
        data = json.loads((args.source / "result.json").read_bytes())
        nav.require(data["schema"] == "bootlab-navigator/1" and data["status"] == "numerically_verified"
                    and data["history_sha256"] == file_sha256(args.source / "history.jsonl")
                    and data["request"] == json.loads((args.source / "request.json").read_bytes()),
                    "incomplete or modified source")
        # None is the Python API's instruction to start a fresh search.
        nav.require(isinstance(data.get("candidates"), list) and data["candidates"],
                    "verify requires a nonempty list of saved candidates")
        return data["request"]["start"], nav.Task(**data["request"]["task"]), data
    nav.require(not args.source, "use --source with verify")
    nav.require(args.step is None or args.mode in ("slice", "trace"), "--step needs a ray or trace")
    direction = {args.axis: "1"} if args.axis else _vector(args.direction)
    task = nav.Task(args.mode, direction, args.maximize, tuple(args.plane or ()), args.segments,
                    nav.number(args.step if args.step is not None else "0.1"), args.reverse, args.close)
    return _vector(args.start), task, None


def execute(args, out):
    started = time.monotonic()
    start, task, source = _request(args)
    model = CardModel(args.card, args.site, args.program, args.sha256, args.threads, out, start)
    tol = nav.Tolerances(**model.tolerances)
    request = dict(model=model.identity, start=start, axes={k: asdict(v) for k, v in model.axes.items()},
                   task=asdict(task), tolerances=asdict(tol))
    _write(out / "request.json", request)
    if source is not None:
        nav.require(json.loads(_encode(request)) == source["request"], "source model or settings changed")
    history = out / "history.jsonl"
    with model.sessions, history.open("x", encoding="utf-8") as stream:
        def record(rows, **flags):
            stream.write(_encode(dict(batch=model.calls, elapsed_s=time.monotonic()-started,
                                      samples=[asdict(r) for r in rows], **flags))+"\n")
            stream.flush()

        result = nav.run(model, task, tol, record=record, candidates=source["candidates"] if source else None)
    model.check()
    code = {k: file_sha256(Path(__file__).with_name(k)) for k in
            ("navigator.py", "navigator_cli.py", "navigator_models.py", "inputs.py", "pmp.py",
             "execute.py", "sdpx_left.py", "sdpx_o2.py", "sdpx_navigator.py", "sdpx_skydive.py")}
    result.update(schema="bootlab-navigator/1", request=request, threads=args.threads, code_sha256=code,
                  history_sha256=file_sha256(history), verification_only=source is not None,
                  seconds=time.monotonic()-started)
    _write(out / "result.json", result)
    print(_encode(dict(status=result["status"], mode=task.mode, points=len(result["verified"]),
                       last=result["candidates"][-1], output=str(out))))


def command(args):
    out = args.output.resolve()
    try:
        out.mkdir(parents=True)
    except OSError as exc:
        raise SystemExit(f"navigate requires a new directory: {exc}") from None
    try:
        execute(args, out)
    except (Exception, SystemExit) as exc:
        _write(out / "failure.json", dict(status="failed", error=str(exc), kind=type(exc).__name__))
        raise SystemExit(f"navigate: {exc} (see {out})") from None


def add_parser(sub):
    p = sub.add_parser("navigate", help="standalone Navigator on a model card, in named coordinates")
    p.add_argument("mode", choices=("point", "interior", "slice", "extremum", "trace", "verify"))
    p.add_argument("card", type=Path)
    p.add_argument("--program", type=Path, required=True, help="absolute path to the adapter for this model")
    p.add_argument("--sha256", required=True, help="adapter digest from the build")
    p.add_argument("--site", help="generator site for polynomial models")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--output", type=Path, required=True, help="new directory")
    p.add_argument("--start", nargs="+", metavar="NAME=VALUE", help="override named seed coordinates")
    target = p.add_mutually_exclusive_group()
    target.add_argument("--axis", help="one positive coordinate direction")
    target.add_argument("--direction", nargs="+", metavar="NAME=VALUE", help="physical vector or linear objective")
    p.add_argument("--maximize", action="store_true", help="maximize the linear objective, default minimize")
    p.add_argument("--plane", nargs=2, metavar=("X", "Y"), help="trace in these coordinates, freeze all others")
    p.add_argument("--step", help="initial ray or trace step in scaled coordinates")
    p.add_argument("--segments", type=int, default=0, help="requested arc length in segments, or limit with --close")
    p.add_argument("--reverse", action="store_true", help="reverse the trace orientation")
    p.add_argument("--close", action="store_true", help="require a return to the starting section")
    p.add_argument("--source", type=Path, help="previous result directory for a new independent verification")
    p.set_defaults(fn=command)
