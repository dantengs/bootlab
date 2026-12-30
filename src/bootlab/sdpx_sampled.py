"""Lossless SDPX sampled-cone export to SDPB 3.0sky split JSON (mixed O(2), Lambda 11)."""
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import chain, groupby

from .sdpx_o2 import (AXES, check_export, check_model, command, file_sha256, launch, number,
                      require, validate_point)


def generate(program, points, root, logs, cores, stall=None):
    """One independent SDPX build per point. Keep decimals, including the 1e-30 shifts."""
    workers = min(cores, len(points))
    args = command(program, cores // workers, 11)
    for point in points.values():
        validate_point([point[key] for key in AXES])
    root.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)

    def one(name):
        folder = root / name
        folder.mkdir()
        phi, singlet = (points[name][key] for key in AXES)
        raw = folder / "input.json"
        report = logs / f"{name}.json"
        launch([*args, "--mode", "point", "--start-ds", phi, "--start-de", singlet,
                "--export", str(raw), "--result", str(report)], logs / name, stall)
        result = json.loads(report.read_bytes())
        check_model(result, 11, False)
        row, = result["history"]
        require(result["mode"] == "point" and result["status"] == row["status"] == "Generated"
                and row["phase"] == "POINT" and row["piv"] == 119 and row["cached"] is False and
                (row["n"], row["m"]) == (1493, 14404), "unexpected sampled problem")
        meta = check_export(raw, result, [phi, singlet])
        save(logs / f"{name}.input.json", meta)

    start = time.monotonic()
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, points))
    return time.monotonic() - start


def save(path, data):
    path.write_text(json.dumps(data, separators=(",", ":")) + "\n", encoding="utf-8")


def decimals(data):
    for value in data:
        require(isinstance(value, str), "expected decimal strings")
        number(value)


def convert(data, constant, dest):
    """Each column of the equality part of A becomes a row of B. PSD rows are implicit."""
    q, b, a, p = (data[k] for k in ("q", "b", "A", "P"))
    cones, sampled = data["cones"], data["sampled"]
    ne = cones[0]["ZeroConeT"]
    n, m = len(q), len(b)
    require(0 < ne < m and cones[0] == {"ZeroConeT": ne} and all(number(v) == 0 for v in b[ne:]),
            "unsupported cone offsets")
    require(p == dict(m=n, n=n, colptr=[0] * (n + 1), rowval=[], nzval=[]), "quadratic objective")
    ptr, rows, values = (a[k] for k in ("colptr", "rowval", "nzval"))
    require(a["m"] == m and a["n"] == n and len(ptr) == n + 1 and ptr[0] == 0 and
            ptr[-1] == len(rows) == len(values) and all(i <= j for i, j in zip(ptr, ptr[1:])),
            "bad compressed column matrix")
    rhs = b[:ne]
    decimals(chain((constant,), rhs, q))
    decimals(values)

    def dense(col):
        row = ["0"] * ne
        seen = set()
        for i in range(ptr[col], ptr[col + 1]):
            r = rows[i]
            require(0 <= r < ne and r not in seen, "duplicate or non-equality coefficient")
            seen.add(r)
            row[r] = values[i]
        return row

    dest.mkdir(parents=True)
    save(dest / "objectives.json", dict(constant=constant, b=rhs))
    col, row, cone, count = 0, ne, 1, 0
    for start, group in groupby(sampled, key=lambda item: item["column_start"]):
        blocks = list(group)
        d, k = blocks[0]["dim"], blocks[0]["basis_cols"]
        size = d * (d + 1) // 2 * k
        require(start == col and d > 0 and k > 0 and col + size <= n and len(blocks) == 1 + (k > 1),
                "noncontiguous sampled columns or missing parity")
        bases = [[], []]
        for parity, v in enumerate(blocks):
            h = (k + 1 - parity) // 2
            require((v["row_start"], v["dim"], v["basis_rows"], v["basis_cols"]) == (row, d, h, k)
                    and len(v["basis"]) == h * k and cones[cone] == {"PSDTriangleConeT": d * h},
                    "sampled basis and PSD cone disagree")
            require(len(v["weights"]) == size and all(number(w) == -1 for w in v["weights"]),
                    "unexpected sampled weights")
            decimals(v["basis"])
            bases[parity] = [v["basis"][r::h] for r in range(h)]
            row += d * h * (d * h + 1) // 2
            cone += 1
        save(dest / f"block_info_{count}.json", dict(dim=d, num_points=k))
        save(dest / f"block_data_{count}.json", dict(bilinear_bases_even=bases[0], bilinear_bases_odd=bases[1],
             c=q[col:col + size], B=[dense(j) for j in range(col, col + size)]))
        count += 1
        col += size
    require(col == n and n and row == m and cone == len(cones), "missing rows, columns or cones")
    save(dest / "control.json", dict(num_blocks=count, command="SDPX navigator sampled data"))
    return hashlib.sha256(json.dumps([cones, sampled], sort_keys=True).encode()).hexdigest()


def build(lists, dest, logs):
    """Compare the entire basis and cone layout. A basis change invalidates the derivative and checkpoint."""
    sdps, layouts, hashes = {}, set(), {}
    for name, manifest in lists.items():
        meta = json.loads((logs / f"{name}.input.json").read_bytes())
        raw = (manifest.parent / "input.json").read_bytes()
        require(hashlib.sha256(raw).hexdigest() == meta["sha256"], "input changed after generation")
        folder = dest / name
        layouts.add(convert(json.loads(raw), meta["objective_offset"], folder))
        require(len(layouts) == 1, "sampled layout changed between neighbours")
        files = sorted(folder.glob("*.json"))
        manifest.write_text("".join(f"{p.resolve()}\0" for p in files))
        hashes[name] = {p.name: file_sha256(p) for p in files}
        sdps[name] = folder
    layout, = layouts
    save(logs / "panels.json", dict(layout=layout, files=hashes))
    return sdps, layout
