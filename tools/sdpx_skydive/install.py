"""Install optional single-mu kernels in a separate checkout of SDPB."""
import argparse
import hashlib
import os
from pathlib import Path
import re
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
UPSTREAM = "cb3fa24a31987954c18109f755c3259eded296af"
HEADERS = """
    b_cache basis_cache call_timer diagnostics exact_dot fast_step ifma_dot pairings
    pc_local pc_solve q_column resident residual s_factor schur_chol schur_q schur_trsm
    sdpx_memory session stage_timer step_congruence step_refine tuning xsolve
""".split()
INDEX = re.compile(
    rb"^diff --git a/(src/[\w./-]+) b/\1\nindex ([0-9a-f]{40})\.\.([0-9a-f]{40}) 100644$",
    re.MULTILINE,
)


def blob_id(data):
    """Compare the complete Git blob IDs recorded in the patch."""
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest().encode()


def read_patch(name):
    patch = (HERE / f"{name}.patch").read_bytes()
    changes = INDEX.findall(patch)
    if not changes or len(changes) != patch.count(b"diff --git "):
        raise ValueError(f"unexpected patch format in {name}")
    return patch, [(Path(path.decode("ascii")), old, new) for path, old, new in changes]


def check(root, *, beta_only=False):
    """Verify every patched file and header before building or testing."""
    root = root.resolve(strict=True)
    expected = {path: new for path, _, new in read_patch("winning_beta")[1]}
    for path, old, new in read_patch("skydive")[1]:
        expected[path] = old if beta_only else new
    for header in HEADERS:
        path = Path("src") / f"{header}.hxx"
        if not beta_only:
            expected[path] = blob_id((HERE / path.name).read_bytes())
        elif (root / path).exists() or (root / path).is_symlink():
            raise ValueError(f"unexpected {path} in reference build")
    for path, wanted in expected.items():
        src = root / path
        if ".." in path.parts or src.resolve() != src or blob_id(src.read_bytes()) != wanted:
            raise ValueError(f"installed file differs from the reviewed source at {path}")
    return len(expected)


def install(root, *, beta_only=False, beta_applied=False):
    root = root.resolve(strict=True)
    if beta_only and beta_applied:
        raise ValueError("choose one beta option")
    files = {}
    # Check every input and output in a scratch tree first. A mismatched
    # source, a partially applied patch or a Git prefix must fail before
    # writing any files in the caller's tree.
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp).resolve()
        env["GIT_CEILING_DIRECTORIES"] = str(stage.parent)
        names = (["winning_beta"] if not beta_applied else []) + ["skydive"]
        for name in names:
            patch, changes = read_patch(name)
            for path, old, _ in changes:
                src = root / path
                if ".." in path.parts or src.resolve() != src or not src.is_file():
                    raise ValueError(f"expected a regular file at {src}")
                data = files.get(path)
                if data is None:
                    data = src.read_bytes()
                if blob_id(data) != old:
                    raise ValueError(f"{path} does not match the expected {name} input at {UPSTREAM}")
                if beta_only and name == "skydive":
                    continue
                (stage / path).parent.mkdir(parents=True, exist_ok=True)
                (stage / path).write_bytes(data)
            if beta_only and name == "skydive":
                break
            subprocess.run(["git", "-c", "core.autocrlf=false", "apply", "--whitespace=error", "-"],
                           cwd=stage, env=env, input=patch, check=True)
            for path, _, new in changes:
                data = (stage / path).read_bytes()
                if blob_id(data) != new:
                    raise ValueError(f"patched file mismatch in {path}")
                files[path] = data

    for header in HEADERS:
        path = Path("src") / f"{header}.hxx"
        if (root / path).exists() or (root / path).is_symlink():
            raise FileExistsError(f"{path} already exists, use a fresh source tree")
        if not beta_only:
            files[path] = (HERE / path.name).read_bytes()
    for path, data in files.items():
        # Replace the directory entry, never write through a hard link.
        target = root / path
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as stream:
            stream.write(data)
        new = Path(stream.name)
        try:
            new.chmod(0o644)
            new.replace(target)
        finally:
            new.unlink(missing_ok=True)
    return check(root, beta_only=beta_only)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("--check", action="store_true", help="verify installed files without changing them")
    options = cli.add_mutually_exclusive_group()
    options.add_argument("--beta-only", action="store_true", help="prepare the reference solver")
    options.add_argument("--beta-applied", action="store_true", help="start with the reference patch installed")
    args = cli.parse_args()
    try:
        if args.check:
            count = check(args.source, beta_only=args.beta_only)
        else:
            count = install(args.source, beta_only=args.beta_only, beta_applied=args.beta_applied)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        cli.error(str(exc))
    print(f"Verified {count} files under {args.source.resolve()}")
