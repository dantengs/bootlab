#!/usr/bin/env python3
"""Plot Skydive optimization trajectory from a bootlab run directory or solves.jsonl.

Features:
- Parses solves.jsonl and result.json to extract physical coordinates, navigator values, and gaps.
- Styling rules:
  - Trajectory points: nvg > 0 in red (excluded), nvg <= 0 in black (allowed).
  - Endpoint: orange star (marker='*', color='orange').
  - Trajectory line: thin dashed line connecting steps in order.
- Multi-dimensional projection:
  - Auto-detects coordinates; supports --x and --y flags (names, aliases, or indices).
  - Use explicit axes to override the default projection.
  - Supports --all to generate pairwise projection multi-subplot panel.
  - Supports --with-nvg to include a convergence diagnostic panel (N and gap vs step).
  - Supports --3d for 3D trajectory visualization.
- Publication-quality formatting with mathematical axis labels, clean grids, and clear legends.
- One-click export to PNG, PDF, or SVG.

Usage:
    python tools/plot_skydive.py <run_dir_or_solves_jsonl> [options]

Examples:
    python tools/plot_skydive.py ./run_dir
    python tools/plot_skydive.py ./run_dir --x deltaSig --y deltaEps -o trajectory.png
    python tools/plot_skydive.py ./run_dir --all -o all_projections.png
    python tools/plot_skydive.py ./run_dir --with-nvg -o diag.png
"""

import argparse
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import matplotlib
import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

# Configure fonts for CJK and standard mathematical notation
matplotlib.rcParams["mathtext.fontset"] = "dejavusans"
matplotlib.rcParams["font.sans-serif"] = [
    "Microsoft YaHei",
    "SimHei",
    "PingFang SC",
    "Noto Sans CJK SC",
    "WenQuanYi Micro Hei",
    "DejaVu Sans",
    "Arial",
    "sans-serif",
]
matplotlib.rcParams["axes.unicode_minus"] = False


# ---------------------------------------------------------------------------
# Coordinate LaTeX label formatting
# ---------------------------------------------------------------------------

LATEX_REPLACEMENTS = [
    (r"^delta([A-Za-z0-9]+)$", r"\\Delta_{\1}"),
    (r"^Delta_([A-Za-z0-9]+)$", r"\\Delta_{\1}"),
    (r"^Delta([A-Za-z0-9]+)$", r"\\Delta_{\1}"),
    (r"^ope([A-Z0-9]+)$", r"\\lambda_{\1}"),
    (r"^ope([a-z0-9]+)$", r"\\lambda_{\1}"),
    (r"^lambda_([A-Za-z0-9]+)$", r"\\lambda_{\1}"),
]


def format_coord_label(name: str) -> str:
    """Format coordinate name into a nice LaTeX representation with original name."""
    tex = name
    for pattern, repl in LATEX_REPLACEMENTS:
        m = re.match(pattern, tex, re.IGNORECASE)
        if m:
            sub = m.group(1).lower()
            if "delta" in name.lower():
                tex = rf"$\Delta_{{{sub}}}$"
            elif "ope" in name.lower() or "lambda" in name.lower():
                tex = rf"$\lambda_{{{sub.upper()}}}$"
            break
    else:
        # Default simple cleanup
        if "_" in name:
            parts = name.split("_", 1)
            tex = rf"${parts[0]}_{{{parts[1]}}}$"
        else:
            tex = rf"${name}$"

    return f"{tex} ({name})"


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def parse_num(v) -> Optional[float]:
    """Parse float from string or number, handling Mathematica notation and exponents."""
    if v is None or v == "":
        return None
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip().replace("`", "").replace(" ", "")
    if "*^" in s:
        parts = s.split("*^")
        try:
            return float(parts[0]) * (10.0 ** float(parts[1]))
        except ValueError:
            return None
    try:
        return float(s)
    except ValueError:
        return None


def parse_dims_arg(dims_str: str, coords: List[str]) -> List[int]:
    """Parse comma- or space-separated dimension names or indices."""
    parts = [p.strip() for p in re.split(r"[,;\s]+", dims_str) if p.strip()]
    return [match_coord_index(p, coords) for p in parts]


def _split_remote_spec(path_str: str) -> Optional[Tuple[str, str]]:
    """Split 'host:/path' into (host, path), ignoring single-letter Windows drive prefixes."""
    if ":" not in path_str:
        return None
    if len(path_str) >= 2 and path_str[0].isalpha() and path_str[1] == ":":
        return None
    host, remote_path = path_str.split(":", 1)
    if not host or "/" in host or "\\" in host:
        return None
    return host, remote_path


def fetch_remote_run(remote_path: str, host: Optional[str] = None) -> Path:
    """Fetch solves.jsonl and result.json from a remote host to a local cache directory."""
    import subprocess
    clean_path = remote_path
    parsed = _split_remote_spec(remote_path)
    if parsed is not None:
        spec_host, clean_path = parsed
        host = host or spec_host
    host = (host or "").strip()
    if not host:
        raise ValueError("Remote host must be non-empty (pass --host or use host:/path)")
    if not clean_path.strip():
        raise ValueError(f"Remote path must be non-empty: {remote_path!r}")
    run_name = Path(clean_path).name or "remote_run"
    cache_dir = Path(".cache/bootlab-plot") / run_name
    cache_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Remote] Fetching {clean_path} from {host}...", file=sys.stderr)
    subprocess.run(["scp", f"{host}:{clean_path.rstrip('/')}/result.json", str(cache_dir / "result.json")], check=False)
    res = subprocess.run(["scp", f"{host}:{clean_path.rstrip('/')}/solves.jsonl", str(cache_dir / "solves.jsonl")], check=True)
    if res.returncode != 0:
        raise RuntimeError(f"Failed to scp solves.jsonl from {host}:{clean_path}")
    return cache_dir


def resolve_run_paths(path_str: str, host: Optional[str] = None) -> Tuple[Path, Optional[Path]]:
    """Resolve directory or file path to (solves_jsonl_path, result_json_path), supporting remote paths."""
    parsed = _split_remote_spec(path_str)
    if host is not None or parsed is not None:
        if host is not None and not host.strip():
            raise ValueError("Remote --host must be non-empty")
        cached_dir = fetch_remote_run(path_str, host=host)
        return cached_dir / "solves.jsonl", (cached_dir / "result.json" if (cached_dir / "result.json").exists() else None)

    p = Path(path_str).resolve()
    if p.is_dir():
        sj = p / "solves.jsonl"
        rj = p / "result.json"
        if not sj.exists():
            raise FileNotFoundError(f"solves.jsonl not found in directory: {p}")
        return sj, (rj if rj.exists() else None)
    elif p.is_file():
        rj = p.parent / "result.json"
        return p, (rj if rj.exists() else None)
    else:
        raise FileNotFoundError(f"Path does not exist: {path_str}")


def load_skydive_data(path_str: str, host: Optional[str] = None) -> dict:
    """Load and parse solves.jsonl and result.json into structured trajectory data."""
    solves_path, result_path = resolve_run_paths(path_str, host=host)
    run_dir = solves_path.parent

    # Read result.json if present
    result_meta = {}
    if result_path and result_path.exists():
        try:
            result_meta = json.loads(result_path.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"[Warning] Failed to parse result.json: {e}", file=sys.stderr)

    # Read solves.jsonl
    steps = []
    with open(solves_path, "r", encoding="utf-8", errors="replace") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                steps.append(rec)
            except json.JSONDecodeError as e:
                print(f"[Warning] Skipping malformed line {line_num} in solves.jsonl: {e}", file=sys.stderr)

    if not steps:
        raise ValueError(f"No valid records found in {solves_path}")

    # Determine coordinates
    coords = result_meta.get("coords")
    if not coords:
        # Check run.toml if exists
        run_toml = run_dir / "run.toml"
        if run_toml.exists():
            m = re.search(r'names\s*=\s*\[([^\]]+)\]', run_toml.read_text(encoding="utf-8"))
            if m:
                coords = [c.strip().strip('"\'') for c in m.group(1).split(",")]

    # Infer dimension from first record's x
    dim = len(steps[0].get("x", []))
    if not coords or len(coords) != dim:
        coords = [f"x_{i}" for i in range(dim)]

    # Extract trajectory arrays
    step_nums = []
    P_list = []
    nvg_list = []
    gap_list = []
    verdicts = []

    for rec in steps:
        x_raw = rec.get("x")
        if x_raw is None or len(x_raw) != dim:
            continue
        try:
            x_vals = [float(v) for v in x_raw]
        except (ValueError, TypeError):
            continue

        step_nums.append(rec.get("step", len(step_nums) + 1))
        P_list.append(x_vals)
        nvg_val = parse_num(rec.get("navigator"))
        # If optimal verdict and nvg is None, it is strictly feasible (nvg <= 0)
        if nvg_val is None and rec.get("verdict") == "optimal":
            nvg_val = -1e-30
        nvg_list.append(nvg_val if nvg_val is not None else float("nan"))
        gap_val = parse_num(rec.get("gap"))
        gap_list.append(gap_val if gap_val is not None else float("nan"))
        verdicts.append(rec.get("verdict", ""))

    P = np.array(P_list, dtype=np.float64)
    nvg = np.array(nvg_list, dtype=np.float64)
    gaps = np.array(gap_list, dtype=np.float64)
    step_nums = np.array(step_nums, dtype=np.int32)

    # Endpoint from result.json or last step
    endpoint_x = None
    if "x" in result_meta and len(result_meta["x"]) == dim:
        endpoint_x = np.array([float(v) for v in result_meta["x"]], dtype=np.float64)
    elif len(P) > 0:
        endpoint_x = P[-1].copy()

    endpoint_nvg = parse_num(result_meta.get("navigator"))
    if endpoint_nvg is None and len(nvg) > 0:
        endpoint_nvg = nvg[-1]

    return {
        "run_dir": run_dir,
        "coords": coords,
        "dim": dim,
        "step_nums": step_nums,
        "P": P,
        "nvg": nvg,
        "gaps": gaps,
        "verdicts": verdicts,
        "endpoint_x": endpoint_x,
        "endpoint_nvg": endpoint_nvg,
        "result_meta": result_meta,
    }


# ---------------------------------------------------------------------------
# Coordinate resolution
# ---------------------------------------------------------------------------

def match_coord_index(query: str, coords: List[str]) -> int:
    """Find the best-matching coordinate index for a given query string."""
    q = query.strip()
    # 1. Numeric index
    if q.isdigit():
        idx = int(q)
        if 0 <= idx < len(coords):
            return idx
        raise ValueError(f"Coordinate index {idx} out of range [0, {len(coords)-1}]")

    q_lower = q.lower()

    # 2. Exact match
    for i, c in enumerate(coords):
        if c == q:
            return i

    # 3. Case-insensitive match
    for i, c in enumerate(coords):
        if c.lower() == q_lower:
            return i

    # 4. Standard physics shorthand mappings
    alias_map = {
        "s": ["deltas", "s", "sigma", "delta_s"],
        "v": ["deltav", "v", "eps", "epsilon", "delta_v"],
        "t": ["deltat", "t", "delta_t"],
        "t4": ["deltat4", "t4", "delta_t4"],
        "phi": ["deltaphi", "phi", "delta_phi"],
        "svv": ["opesvv", "svv", "lambda_svv"],
        "ttt": ["opettt", "ttt", "lambda_ttt"],
        "stt": ["opestt", "stt", "lambda_stt"],
        "sss": ["opesss", "sss", "lambda_sss"],
    }
    for alias_key, alias_list in alias_map.items():
        if q_lower == alias_key or q_lower in alias_list:
            for cand in alias_list:
                for i, c in enumerate(coords):
                    if cand in c.lower():
                        return i

    # 5. Substring / partial match
    for i, c in enumerate(coords):
        if q_lower in c.lower():
            return i

    raise ValueError(f"Unknown coordinate '{query}'. Available: {coords}")


def select_default_axes(coords: List[str]) -> Tuple[int, int]:
    """Select standard default (x, y) projection axes, favoring (Delta_s, Delta_v)."""
    coords_lower = [c.lower() for c in coords]
    idx_s = -1
    idx_v = -1

    for i, c in enumerate(coords_lower):
        if "deltas" in c or c == "s":
            idx_s = i
        elif "deltav" in c or c == "v":
            idx_v = i

    if idx_s != -1 and idx_v != -1:
        # Standard: Delta_s on horizontal x-axis, Delta_v on vertical y-axis
        return idx_s, idx_v
    elif len(coords) >= 2:
        return 0, 1
    else:
        return 0, 0


# ---------------------------------------------------------------------------
# Plotting core
# ---------------------------------------------------------------------------

def apply_smart_formatter(ax, axis="both"):
    """Format tick labels cleanly so tiny coordinate variations remain clearly visible."""
    formatter = ticker.ScalarFormatter(useOffset=True, useMathText=True)
    formatter.set_powerlimits((-3, 4))
    if axis in ("x", "both"):
        ax.xaxis.set_major_formatter(formatter)
        ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=5, prune="both"))
    if axis in ("y", "both"):
        ax.yaxis.set_major_formatter(formatter)
        ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=5, prune="both"))
    if axis in ("z", "both") and hasattr(ax, "zaxis"):
        ax.zaxis.set_major_formatter(formatter)
        ax.zaxis.set_major_locator(ticker.MaxNLocator(nbins=5, prune="both"))


def plot_single_projection(
    ax,
    data: dict,
    x_idx: int,
    y_idx: int,
    show_arrows: bool = True,
    annotate_steps: bool = False,
    point_size: float = 38,
):
    """Draw a 2D trajectory onto a given matplotlib axis conforming strictly to color rules."""
    P = data["P"]
    nvg = data["nvg"]
    steps = data["step_nums"]
    coords = data["coords"]
    endpoint_x = data["endpoint_x"]

    px = P[:, x_idx]
    py = P[:, y_idx]

    # 1. Trajectory line (smooth thin dashed line)
    ax.plot(
        px,
        py,
        linestyle="--",
        color="#707070",
        linewidth=1.1,
        alpha=0.65,
        zorder=2,
        label="_nolegend_",
    )

    # Direction arrows placed on the line segments between points
    if show_arrows and len(P) >= 2:
        # Determine adaptive stride: every segment if <= 30 points, else spaced evenly
        if len(P) <= 30:
            stride = 1
        elif len(P) <= 75:
            stride = 2
        else:
            stride = max(1, len(P) // 24)

        # Compute step lengths to also highlight large/jump steps
        step_diffs = np.hypot(np.diff(px), np.diff(py))
        median_len = np.median(step_diffs) if len(step_diffs) > 0 else 0

        for i in range(0, len(P) - 1):
            is_stride = (i % stride == 0)
            is_jump = (step_diffs[i] > 2.2 * median_len) if median_len > 0 else False
            if not (is_stride or is_jump):
                continue

            dx = px[i + 1] - px[i]
            dy = py[i + 1] - py[i]
            dist = math.hypot(dx, dy)
            if dist > 0:
                mid_x = 0.5 * (px[i] + px[i + 1])
                mid_y = 0.5 * (py[i] + py[i + 1])
                # Draw arrowhead cleanly on the connecting line between the two points
                ax.annotate(
                    "",
                    xy=(mid_x + 0.16 * dx, mid_y + 0.16 * dy),
                    xytext=(mid_x - 0.16 * dx, mid_y - 0.16 * dy),
                    arrowprops=dict(
                        arrowstyle="-|>",
                        color="#4a4a4a",
                        lw=1.15,
                        mutation_scale=11,
                    ),
                    zorder=3,
                )

    # 2. Points colored strictly by N sign
    mask_pos = nvg > 0
    mask_neg = (nvg <= 0) & (~np.isnan(nvg))
    mask_nan = np.isnan(nvg)

    # N > 0: Excluded region (Red)
    if np.any(mask_pos):
        ax.scatter(
            px[mask_pos],
            py[mask_pos],
            color="red",
            s=point_size,
            alpha=0.88,
            edgecolors="darkred",
            linewidth=0.5,
            zorder=3,
            label=r"$N > 0$ (Excluded / 排除区)",
        )

    # N <= 0: Allowed region (Black)
    if np.any(mask_neg):
        ax.scatter(
            px[mask_neg],
            py[mask_neg],
            color="black",
            s=point_size,
            alpha=0.88,
            edgecolors="#333333",
            linewidth=0.5,
            zorder=4,
            label=r"$N \leq 0$ (Allowed / 允许区)",
        )

    # Unknown / nan
    if np.any(mask_nan):
        ax.scatter(
            px[mask_nan],
            py[mask_nan],
            color="gray",
            s=point_size * 0.8,
            alpha=0.6,
            zorder=3,
            label=r"$N$ unrecorded",
        )

    # 3. Start Point marker (subtle green diamond or circle for context)
    ax.scatter(
        px[0],
        py[0],
        marker="o",
        facecolors="none",
        edgecolors="forestgreen",
        s=point_size * 2.2,
        linewidth=1.8,
        zorder=5,
        label=f"Start (Step {steps[0]})",
    )

    # 4. Final Endpoint: Orange star (marker='*', color='orange')
    if endpoint_x is not None:
        end_x = endpoint_x[x_idx]
        end_y = endpoint_x[y_idx]
    else:
        end_x = px[-1]
        end_y = py[-1]

    ax.scatter(
        end_x,
        end_y,
        marker="*",
        color="orange",
        s=260,
        edgecolors="darkorange",
        linewidth=0.9,
        zorder=6,
        label="Endpoint (终点)",
    )

    # Step annotations if requested
    if annotate_steps:
        # Annotate start, end, and occasional intermediate steps
        anno_indices = [0, len(P) - 1]
        if len(P) > 10:
            anno_indices += list(range(10, len(P) - 1, max(1, len(P) // 6)))
        for idx in set(anno_indices):
            ax.annotate(
                f"{steps[idx]}",
                (px[idx], py[idx]),
                textcoords="offset points",
                xytext=(5, 5),
                fontsize=8,
                color="#333333",
                alpha=0.8,
                zorder=7,
            )

    # Formatting
    ax.set_xlabel(format_coord_label(coords[x_idx]), fontsize=11, fontweight="medium")
    ax.set_ylabel(format_coord_label(coords[y_idx]), fontsize=11, fontweight="medium")
    ax.grid(True, linestyle=":", alpha=0.45, color="#888888")
    ax.tick_params(direction="in", top=True, right=True, labelsize=9)
    apply_smart_formatter(ax)


# ---------------------------------------------------------------------------
# Multi-subplot panel (--all)
# ---------------------------------------------------------------------------

def plot_all_projections(
    data: dict,
    pairs: Optional[List[Tuple[int, int]]] = None,
    output_path: Optional[str] = None,
    dpi: int = 300,
    title: Optional[str] = None,
) -> plt.Figure:
    """Generate a multi-subplot panel covering specified or all pairwise projections of coordinates."""
    coords = data["coords"]
    dim = data["dim"]

    if pairs is None:
        if dim < 2:
            raise ValueError("Cannot plot projections with dimension < 2")
        # Generate unique pairs (j, i) with j < i
        pairs = [(j, i) for i in range(dim) for j in range(i)]

    n_pairs = len(pairs)
    if n_pairs == 0:
        raise ValueError("No projection pairs provided")

    # Determine grid layout
    if n_pairs == 1:
        nrows, ncols = 1, 1
        fig_h = 4.8
    elif n_pairs <= 3:
        nrows, ncols = 1, n_pairs
        fig_h = 4.5
    elif n_pairs <= 6:
        nrows, ncols = 2, 3
        fig_h = 7.6
    elif n_pairs <= 12:
        nrows, ncols = 3, 4
        fig_h = 10.5
    elif n_pairs <= 21:
        nrows, ncols = 4, 6
        fig_h = 13.5
    else:
        ncols = 5
        nrows = (n_pairs + ncols - 1) // ncols
        fig_h = 3.4 * nrows

    fig, axes = plt.subplots(
        nrows, ncols, figsize=(3.8 * ncols, fig_h), constrained_layout=False
    )
    fig.subplots_adjust(top=0.81, bottom=0.14, left=0.08, right=0.96, wspace=0.28, hspace=0.35)
    axes_flat = np.array(axes).flatten() if hasattr(axes, "flatten") else [axes]

    for idx, (x_idx, y_idx) in enumerate(pairs):
        ax = axes_flat[idx]
        plot_single_projection(
            ax,
            data,
            x_idx,
            y_idx,
            show_arrows=True,
            point_size=26,
        )

    # Hide unused subplots
    for k in range(n_pairs, len(axes_flat)):
        axes_flat[k].set_visible(False)

    # Global legend
    handles = [
        mlines.Line2D([], [], color="red", marker="o", linestyle="None", markersize=6, label=r"$N > 0$ (Excluded / 排除区)"),
        mlines.Line2D([], [], color="black", marker="o", linestyle="None", markersize=6, label=r"$N \leq 0$ (Allowed / 允许区)"),
        mlines.Line2D([], [], color="orange", marker="*", linestyle="None", markersize=11, label="Endpoint (终点)"),
        mlines.Line2D([], [], color="forestgreen", marker="o", markerfacecolor="none", linestyle="None", markersize=7, label="Start"),
        mlines.Line2D([], [], color="#707070", linestyle="--", linewidth=1.1, label="Search Path"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.92),
        ncol=len(handles),
        fontsize=9.5,
        frameon=True,
        framealpha=0.92,
    )

    fig_title = title or f"Skydive Pairwise Projections ({n_pairs} pairs, {len(data['P'])} steps)"
    fig.suptitle(fig_title, fontsize=13.5, fontweight="bold", y=0.98)

    if output_path:
        fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
        print(f"[Exported] {output_path}")

    return fig


# ---------------------------------------------------------------------------
# Diagnostics panel (--with-nvg)
# ---------------------------------------------------------------------------

def plot_trajectory_with_nvg(
    data: dict,
    x_idx: int,
    y_idx: int,
    output_path: Optional[str] = None,
    dpi: int = 300,
    title: Optional[str] = None,
) -> plt.Figure:
    """Plot 2D trajectory on the left and Navigator/Gap convergence profiles on the right."""
    fig = plt.figure(figsize=(13.5, 5.8), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.3, 1.0])

    ax_traj = fig.add_subplot(gs[:, 0])
    ax_nvg = fig.add_subplot(gs[0, 1])
    ax_gap = fig.add_subplot(gs[1, 1], sharex=ax_nvg)

    # 1. 2D Trajectory
    plot_single_projection(ax_traj, data, x_idx, y_idx, show_arrows=True, annotate_steps=True)
    ax_traj.legend(loc="best", fontsize=9, framealpha=0.9)

    steps = data["step_nums"]
    nvg = data["nvg"]
    gaps = data["gaps"]

    # 2. Navigator profile
    ax_nvg.axhline(0, color="gray", linestyle=":", linewidth=0.9, alpha=0.7)
    pos_mask = nvg > 0
    neg_mask = nvg <= 0

    ax_nvg.plot(steps, nvg, color="#555555", linestyle="--", linewidth=1.0, alpha=0.7, zorder=2)
    if np.any(pos_mask):
        ax_nvg.scatter(steps[pos_mask], nvg[pos_mask], color="red", s=28, zorder=3, label=r"$N > 0$")
    if np.any(neg_mask):
        ax_nvg.scatter(steps[neg_mask], nvg[neg_mask], color="black", s=28, zorder=4, label=r"$N \leq 0$")

    ax_nvg.scatter(steps[-1], nvg[-1], marker="*", color="orange", s=180, zorder=5, label="End")
    ax_nvg.set_ylabel(r"Navigator $N$", fontsize=10, fontweight="medium")
    ax_nvg.set_yscale("symlog", linthresh=1e-28)
    ax_nvg.grid(True, linestyle=":", alpha=0.45)
    ax_nvg.tick_params(direction="in", top=True, right=True, labelsize=9)
    ax_nvg.legend(loc="upper right", fontsize=8)

    # 3. Duality Gap profile
    valid_gap = ~np.isnan(gaps) & (gaps > 0)
    if np.any(valid_gap):
        ax_gap.plot(steps[valid_gap], gaps[valid_gap], color="#1f77b4", marker=".", linewidth=1.1, label="Duality Gap")
        ax_gap.set_yscale("log")
    ax_gap.set_xlabel("Step Number", fontsize=10, fontweight="medium")
    ax_gap.set_ylabel("Duality Gap", fontsize=10, fontweight="medium")
    ax_gap.grid(True, linestyle=":", alpha=0.45)
    ax_gap.tick_params(direction="in", top=True, right=True, labelsize=9)
    ax_gap.legend(loc="upper right", fontsize=8)

    fig_title = title or f"Skydive Search Trajectory & Convergence ({len(data['P'])} steps)"
    fig.suptitle(fig_title, fontsize=13, fontweight="bold")

    if output_path:
        fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
        print(f"[Exported] {output_path}")

    return fig


# ---------------------------------------------------------------------------
# Standard 2D figure
# ---------------------------------------------------------------------------

def plot_trajectory_2d(
    data: dict,
    x_idx: int,
    y_idx: int,
    output_path: Optional[str] = None,
    dpi: int = 300,
    title: Optional[str] = None,
    show_legend: bool = True,
    annotate_steps: bool = False,
) -> plt.Figure:
    """Generate a clean, publication-grade 2D projection figure."""
    fig, ax = plt.subplots(figsize=(7.5, 6.2), constrained_layout=True)

    plot_single_projection(
        ax,
        data,
        x_idx,
        y_idx,
        show_arrows=True,
        annotate_steps=annotate_steps,
        point_size=42,
    )

    if show_legend:
        ax.legend(loc="best", fontsize=9.5, frameon=True, framealpha=0.92, edgecolor="#cccccc")

    res = data["result_meta"]
    status_str = f" | Status: {res.get('status', 'complete')} ({res.get('reason', '')})" if res else ""
    fig_title = title or f"Skydive Search Trajectory ({len(data['P'])} steps{status_str})"
    ax.set_title(fig_title, fontsize=12, fontweight="bold", pad=10)

    if output_path:
        fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
        print(f"[Exported] {output_path}")

    return fig


# ---------------------------------------------------------------------------
# 3D interactive HTML figure (Plotly)
# ---------------------------------------------------------------------------

def plot_trajectory_3d_html(
    data: dict,
    x_idx: int,
    y_idx: int,
    z_idx: int,
    output_path: str,
    title: Optional[str] = None,
    shadows: bool = True,
):
    """Generate an interactive 3D HTML plot where users can freely rotate, pan, and inspect points."""
    try:
        import plotly.graph_objects as go
    except ImportError:
        print("[Warning] plotly is not installed. To generate interactive HTML, run: pip install plotly", file=sys.stderr)
        return

    P = data["P"]
    nvg = data["nvg"]
    gaps = data["gaps"]
    verdicts = data["verdicts"]
    coords = data["coords"]
    endpoint_x = data["endpoint_x"]
    steps = data["step_nums"]

    px, py, pz = P[:, x_idx], P[:, y_idx], P[:, z_idx]

    fig = go.Figure()

    # 1. 3D Trajectory line
    fig.add_trace(go.Scatter3d(
        x=px, y=py, z=pz,
        mode="lines",
        line=dict(color="#555555", width=3.5, dash="dash"),
        name="Search Path (搜索路径)",
        hoverinfo="none",
    ))

    # 2. 3D Directional cones along line segments
    if len(P) >= 2:
        stride3d = 1 if len(P) <= 25 else (2 if len(P) <= 60 else max(1, len(P) // 18))
        mid_x, mid_y, mid_z = [], [], []
        u_arr, v_arr, w_arr = [], [], []

        for i in range(0, len(P) - 1, stride3d):
            vx = px[i + 1] - px[i]
            vy = py[i + 1] - py[i]
            vz = pz[i + 1] - pz[i]
            seg_len = math.sqrt(vx * vx + vy * vy + vz * vz)
            if seg_len > 0:
                mid_x.append(0.5 * (px[i] + px[i + 1]))
                mid_y.append(0.5 * (py[i] + py[i + 1]))
                mid_z.append(0.5 * (pz[i] + pz[i + 1]))
                u_arr.append(vx)
                v_arr.append(vy)
                w_arr.append(vz)

        if mid_x:
            fig.add_trace(go.Cone(
                x=mid_x, y=mid_y, z=mid_z,
                u=u_arr, v=v_arr, w=w_arr,
                sizemode="scaled",
                sizeref=0.22,
                showscale=False,
                colorscale=[[0, "#333333"], [1, "#333333"]],
                name="Direction (搜索方向)",
                hoverinfo="none",
            ))

    # 3. Projection shadows on walls if requested
    if shadows and len(P) > 1:
        z_floor = pz.min() - (pz.max() - pz.min()) * 0.08
        y_wall = py.max() + (py.max() - py.min()) * 0.08
        x_wall = px.min() - (px.max() - px.min()) * 0.08

        fig.add_trace(go.Scatter3d(
            x=px, y=py, z=np.full_like(pz, z_floor),
            mode="lines",
            line=dict(color="#cccccc", width=1.8, dash="dot"),
            name="Shadow (xy floor)",
            hoverinfo="none",
            showlegend=False,
        ))
        fig.add_trace(go.Scatter3d(
            x=px, y=np.full_like(py, y_wall), z=pz,
            mode="lines",
            line=dict(color="#cccccc", width=1.8, dash="dot"),
            name="Shadow (xz wall)",
            hoverinfo="none",
            showlegend=False,
        ))
        fig.add_trace(go.Scatter3d(
            x=np.full_like(px, x_wall), y=py, z=pz,
            mode="lines",
            line=dict(color="#cccccc", width=1.8, dash="dot"),
            name="Shadow (yz wall)",
            hoverinfo="none",
            showlegend=False,
        ))

    # Build detailed hover text
    def build_hover(indices):
        texts = []
        for i in indices:
            n_str = f"{nvg[i]:.4e}" if not np.isnan(nvg[i]) else "unrecorded"
            g_str = f"{gaps[i]:.4e}" if not np.isnan(gaps[i]) else "unrecorded"
            state_str = "Excluded / 排除区" if nvg[i] > 0 else ("Allowed / 允许区" if nvg[i] <= 0 else "-")
            t = (
                f"<b>Step {steps[i]}</b> ({state_str})<br>"
                f"----------------------------<br>"
                f"{coords[x_idx]}: {px[i]:.9g}<br>"
                f"{coords[y_idx]}: {py[i]:.9g}<br>"
                f"{coords[z_idx]}: {pz[i]:.9g}<br>"
                f"Navigator N: {n_str}<br>"
                f"Duality Gap: {g_str}<br>"
                f"Verdict: {verdicts[i]}"
            )
            texts.append(t)
        return texts

    # 4. Red points (N > 0, Excluded)
    mask_pos = np.where(nvg > 0)[0]
    if len(mask_pos) > 0:
        fig.add_trace(go.Scatter3d(
            x=px[mask_pos], y=py[mask_pos], z=pz[mask_pos],
            mode="markers",
            marker=dict(size=4.5, color="red", line=dict(color="darkred", width=0.5)),
            name=f"N > 0 ({len(mask_pos)} steps, Excluded / 排除区)",
            text=build_hover(mask_pos),
            hoverinfo="text",
        ))

    # 5. Black points (N <= 0, Allowed)
    mask_neg = np.where((nvg <= 0) & (~np.isnan(nvg)))[0]
    if len(mask_neg) > 0:
        fig.add_trace(go.Scatter3d(
            x=px[mask_neg], y=py[mask_neg], z=pz[mask_neg],
            mode="markers",
            marker=dict(size=4.5, color="black", line=dict(color="#222222", width=0.5)),
            name=f"N ≤ 0 ({len(mask_neg)} steps, Allowed / 允许区)",
            text=build_hover(mask_neg),
            hoverinfo="text",
        ))

    # 6. Start marker (Green circle)
    fig.add_trace(go.Scatter3d(
        x=[px[0]], y=[py[0]], z=[pz[0]],
        mode="markers",
        marker=dict(size=9, color="forestgreen", symbol="circle-open", line=dict(color="forestgreen", width=3)),
        name=f"Start (Step {steps[0]})",
        text=[f"<b>Start (Step {steps[0]})</b><br>{coords[x_idx]}: {px[0]:.9g}<br>{coords[y_idx]}: {py[0]:.9g}<br>{coords[z_idx]}: {pz[0]:.9g}"],
        hoverinfo="text",
    ))

    # 7. Endpoint marker (Orange diamond, prominent)
    end_pt = endpoint_x if endpoint_x is not None else P[-1]
    fig.add_trace(go.Scatter3d(
        x=[end_pt[x_idx]], y=[end_pt[y_idx]], z=[end_pt[z_idx]],
        mode="markers",
        marker=dict(size=13, color="orange", symbol="diamond", line=dict(color="darkorange", width=2)),
        name="★ Endpoint (终点)",
        text=[f"<b>★ Endpoint (终点)</b><br>{coords[x_idx]}: {end_pt[x_idx]:.9g}<br>{coords[y_idx]}: {end_pt[y_idx]:.9g}<br>{coords[z_idx]}: {end_pt[z_idx]:.9g}"],
        hoverinfo="text",
    ))

    # Layout styling
    res = data["result_meta"]
    status_str = f" | Status: {res.get('status', 'complete')} ({res.get('reason', '')})" if res else ""
    fig_title = title or f"Skydive 3D Trajectory ({len(P)} steps{status_str})"

    fig.update_layout(
        title=dict(text=fig_title, font=dict(size=15, weight="bold"), x=0.5, y=0.96),
        scene=dict(
            xaxis=dict(title=format_coord_label(coords[x_idx]), showbackground=True, backgroundcolor="rgba(245,245,245,0.4)"),
            yaxis=dict(title=format_coord_label(coords[y_idx]), showbackground=True, backgroundcolor="rgba(245,245,245,0.4)"),
            zaxis=dict(title=format_coord_label(coords[z_idx]), showbackground=True, backgroundcolor="rgba(245,245,245,0.4)"),
            aspectmode="cube",  # Normalizes tiny coordinate spans into an intuitive 3D box
        ),
        legend=dict(
            x=0.02, y=0.98,
            bgcolor="rgba(255,255,255,0.85)",
            bordercolor="#cccccc",
            borderwidth=1,
            font=dict(size=11),
        ),
        margin=dict(l=20, r=20, b=20, t=50),
    )

    fig.write_html(output_path, include_plotlyjs="cdn")
    print(f"[Exported 3D HTML] {output_path}")


# ---------------------------------------------------------------------------
# 3D trajectory figure (Matplotlib static)
# ---------------------------------------------------------------------------

def plot_trajectory_3d(
    data: dict,
    x_idx: int,
    y_idx: int,
    z_idx: int,
    output_path: Optional[str] = None,
    dpi: int = 300,
    title: Optional[str] = None,
    elev: float = 26.0,
    azim: float = 45.0,
    shadows: bool = True,
) -> plt.Figure:
    """Generate a clean, publication-grade 3D trajectory plot."""
    fig = plt.figure(figsize=(9.2, 8.0))
    ax = fig.add_subplot(111, projection="3d")
    fig.subplots_adjust(left=0.05, right=0.95, bottom=0.08, top=0.92)

    P = data["P"]
    nvg = data["nvg"]
    coords = data["coords"]
    endpoint_x = data["endpoint_x"]
    steps = data["step_nums"]

    px, py, pz = P[:, x_idx], P[:, y_idx], P[:, z_idx]

    # Coordinate ranges and padding
    xmin, xmax = px.min(), px.max()
    ymin, ymax = py.min(), py.max()
    zmin, zmax = pz.min(), pz.max()

    dx = (xmax - xmin) * 0.08 if xmax > xmin else 1e-6
    dy = (ymax - ymin) * 0.08 if ymax > ymin else 1e-6
    dz = (zmax - zmin) * 0.08 if zmax > zmin else 1e-6

    floor_z = zmin - dz
    wall_y = ymax + dy
    wall_x = xmin - dx

    # 1. Trajectory line in 3D
    ax.plot(px, py, pz, linestyle="--", color="#606060", linewidth=1.2, alpha=0.75, zorder=3)

    # Direction arrows on line segments between points in 3D
    if len(P) >= 2:
        stride3d = 1 if len(P) <= 25 else (2 if len(P) <= 60 else max(1, len(P) // 18))
        for i in range(0, len(P) - 1, stride3d):
            vx = px[i + 1] - px[i]
            vy = py[i + 1] - py[i]
            vz = pz[i + 1] - pz[i]
            seg_len = math.sqrt(vx * vx + vy * vy + vz * vz)
            if seg_len > 0:
                mid_x = 0.5 * (px[i] + px[i + 1])
                mid_y = 0.5 * (py[i] + py[i + 1])
                mid_z = 0.5 * (pz[i] + pz[i + 1])
                ax.quiver(
                    mid_x - 0.15 * vx, mid_y - 0.15 * vy, mid_z - 0.15 * vz,
                    vx, vy, vz,
                    color="#444444",
                    length=seg_len * 0.35,
                    normalize=True,
                    arrow_length_ratio=0.5,
                    linewidth=1.15,
                    alpha=0.85,
                    zorder=4,
                )

    # 2. Wall projection shadows (drastically enhances 3D depth perception)
    if shadows and len(P) > 1:
        ax.plot(px, py, np.full_like(pz, floor_z), color="#b0b0b0", linestyle=":", linewidth=0.8, alpha=0.45, zorder=1)
        ax.plot(px, np.full_like(py, wall_y), pz, color="#b0b0b0", linestyle=":", linewidth=0.8, alpha=0.45, zorder=1)
        ax.plot(np.full_like(px, wall_x), py, pz, color="#b0b0b0", linestyle=":", linewidth=0.8, alpha=0.45, zorder=1)

    # 3. Points colored strictly by N sign
    mask_pos = nvg > 0
    mask_neg = (nvg <= 0) & (~np.isnan(nvg))
    mask_nan = np.isnan(nvg)

    if np.any(mask_pos):
        ax.scatter(
            px[mask_pos],
            py[mask_pos],
            pz[mask_pos],
            color="red",
            s=40,
            alpha=0.9,
            edgecolors="darkred",
            linewidth=0.5,
            zorder=4,
            label=r"$N > 0$ (Excluded / 排除区)",
        )

    if np.any(mask_neg):
        ax.scatter(
            px[mask_neg],
            py[mask_neg],
            pz[mask_neg],
            color="black",
            s=40,
            alpha=0.9,
            edgecolors="#222222",
            linewidth=0.5,
            zorder=5,
            label=r"$N \leq 0$ (Allowed / 允许区)",
        )

    if np.any(mask_nan):
        ax.scatter(
            px[mask_nan],
            py[mask_nan],
            pz[mask_nan],
            color="gray",
            s=30,
            alpha=0.6,
            zorder=4,
            label=r"$N$ unrecorded",
        )

    # 4. Start marker
    ax.scatter(
        px[0],
        py[0],
        pz[0],
        marker="o",
        facecolors="none",
        edgecolors="forestgreen",
        s=80,
        linewidth=2.0,
        zorder=6,
        label=f"Start (Step {steps[0]})",
    )

    # 5. Endpoint (Orange star)
    end_pt = endpoint_x if endpoint_x is not None else P[-1]
    ax.scatter(
        end_pt[x_idx],
        end_pt[y_idx],
        end_pt[z_idx],
        marker="*",
        color="orange",
        s=280,
        edgecolors="darkorange",
        linewidth=1.0,
        zorder=7,
        label="Endpoint (终点)",
    )

    # Axis limits & labels
    ax.set_xlim(wall_x, xmax + dx)
    ax.set_ylim(ymin - dy, wall_y)
    ax.set_zlim(floor_z, zmax + dz)

    ax.set_xlabel(format_coord_label(coords[x_idx]), fontsize=10.5, labelpad=12, fontweight="medium")
    ax.set_ylabel(format_coord_label(coords[y_idx]), fontsize=10.5, labelpad=12, fontweight="medium")
    ax.set_zlabel(format_coord_label(coords[z_idx]), fontsize=10.5, labelpad=14, fontweight="medium")

    # Clean transparent panes and subtle grids
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.xaxis.pane.set_edgecolor("#d0d0d0")
    ax.yaxis.pane.set_edgecolor("#d0d0d0")
    ax.zaxis.pane.set_edgecolor("#d0d0d0")
    ax.grid(True, linestyle=":", alpha=0.45, color="#999999")

    # View angle
    ax.view_init(elev=elev, azim=azim)

    # Smart ticker formatting
    apply_smart_formatter(ax, axis="both")

    # Legend & Title
    ax.legend(loc="upper left", bbox_to_anchor=(0.02, 0.98), fontsize=9.5, frameon=True, framealpha=0.92)

    res = data["result_meta"]
    status_str = f" | Status: {res.get('status', 'complete')} ({res.get('reason', '')})" if res else ""
    fig_title = title or f"Skydive 3D Search Trajectory ({len(P)} steps{status_str})"
    ax.set_title(fig_title, fontsize=12.5, fontweight="bold", pad=16)

    if output_path:
        fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
        print(f"[Exported] {output_path}")

    return fig


# ---------------------------------------------------------------------------
# CLI and Terminal Summary
# ---------------------------------------------------------------------------

def print_summary(data: dict):
    """Print a concise tabular summary of the loaded run."""
    run_dir = data["run_dir"]
    coords = data["coords"]
    P = data["P"]
    nvg = data["nvg"]
    gaps = data["gaps"]
    res = data["result_meta"]

    n_pos = int(np.sum(nvg > 0))
    n_neg = int(np.sum(nvg <= 0))
    n_nan = int(np.sum(np.isnan(nvg)))

    print("=" * 70)
    print(f"Skydive Run Directory : {run_dir}")
    if res:
        print(f"Status / Reason       : {res.get('status', '-')} / {res.get('reason', '-')}")
        if "gap" in res:
            print(f"Final Duality Gap     : {res['gap']}")
        if "navigator" in res and res["navigator"] is not None:
            print(f"Final Navigator N     : {res['navigator']}")
    print(f"Coordinates ({len(coords)}D)       : {', '.join(coords)}")
    print(f"Total Trajectory Steps: {len(P)}")
    print(f"  - Excluded (N > 0)  : {n_pos} (red)")
    print(f"  - Allowed  (N <= 0) : {n_neg} (black)")
    if n_nan:
        print(f"  - Unrecorded        : {n_nan}")

    net_disp = np.linalg.norm(P[-1] - P[0])
    total_path = np.sum(np.linalg.norm(np.diff(P, axis=0), axis=1)) if len(P) > 1 else 0.0
    eff = (net_disp / total_path) if total_path > 0 else 1.0

    print(f"Path Length           : {total_path:.6e}")
    print(f"Net Displacement      : {net_disp:.6e} (Efficiency: {eff:.3f})")
    print("-" * 70)
    print(f"{'Coord':<12} {'Start':<16} {'End':<16} {'Delta':<14} {'Min':<14} {'Max':<14}")
    for i, c in enumerate(coords):
        s_val = P[0, i]
        e_val = P[-1, i]
        delta = e_val - s_val
        vmin = P[:, i].min()
        vmax = P[:, i].max()
        print(f"{c:<12} {s_val:<16.9g} {e_val:<16.9g} {delta:<+14.4e} {vmin:<14.9g} {vmax:<14.9g}")
    print("=" * 70)


def parse_pairs_arg(pairs_str: str, coords: List[str]) -> List[Tuple[int, int]]:
    """Parse string specifying projection pairs, e.g. '0,1; 0,2; 1,2'."""
    raw_pairs = [p.strip() for p in pairs_str.split(";") if p.strip()]
    pairs = []
    for rp in raw_pairs:
        parts = [p.strip() for p in re.split(r"[,/\s]+", rp) if p.strip()]
        if len(parts) != 2:
            raise ValueError(f"Pair '{rp}' must specify exactly two coordinates, e.g. 'deltaSig,deltaEps'")
        pairs.append((match_coord_index(parts[0], coords), match_coord_index(parts[1], coords)))
    return pairs


def main():
    parser = argparse.ArgumentParser(
        description="One-click Skydive trajectory visualization tool.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("path", help="Path to bootlab run directory or solves.jsonl (or remote host:/path)")
    parser.add_argument("--host", default=None,
                        help="Remote SSH host to fetch run data from (optional if path is host:/path)")
    parser.add_argument("--dims", "-d", "--coords", dest="dims",
                        help="Comma- or space-separated list of dimensions to plot (e.g. 'deltaSig,deltaEps,theta' or '0,1,2')")
    parser.add_argument("--pairs",
                        help="Explicit list of 2D projection pairs (e.g. 'deltaSig,deltaEps; deltaSig,theta')")
    parser.add_argument("--x", "-x", help="Coordinate name, alias, or index for horizontal axis (e.g. deltaSig or 0)")
    parser.add_argument("--y", "-y", help="Coordinate name, alias, or index for vertical axis (e.g. deltaEps or 1)")
    parser.add_argument("--z", "-z", help="Coordinate name, alias, or index for 3D depth axis")
    parser.add_argument("--3d", dest="is_3d", action="store_true",
                        help="Plot 3D trajectory (uses --x,--y,--z or first 3 dimensions in --dims)")
    parser.add_argument("--html", dest="is_html", action="store_true",
                        help="Generate interactive 3D HTML plot (allows free mouse drag/rotation, zoom and hover tips)")
    parser.add_argument("--elev", type=float, default=26.0, help="3D plot elevation angle in degrees (default: 26)")
    parser.add_argument("--azim", type=float, default=45.0, help="3D plot azimuth angle in degrees (default: 45)")
    parser.add_argument("--no-shadows", dest="shadows", action="store_false", help="Disable 3D wall/floor projection shadows")
    parser.add_argument("--all", action="store_true", help="Plot all pairwise 2D projections in a multi-subplot panel")
    parser.add_argument("--with-nvg", action="store_true", help="Include Navigator N and Duality Gap convergence diagnostic subplots")
    parser.add_argument("--output", "-o", help="Output file path (.png, .pdf, .svg). Defaults to <run_dir>/skydive_trajectory.png")
    parser.add_argument("--dpi", type=int, default=300, help="Resolution for raster export (default: 300)")
    parser.add_argument("--title", help="Custom title for the figure")
    parser.add_argument("--no-legend", action="store_true", help="Do not draw legend")
    parser.add_argument("--annotate-steps", action="store_true", help="Annotate step numbers along path")
    parser.add_argument("--show", action="store_true", help="Display interactive window")
    parser.add_argument("--info", action="store_true", help="Print summary information only without plotting")

    args = parser.parse_args()

    # Load data
    try:
        data = load_skydive_data(args.path, host=args.host)
    except Exception as e:
        print(f"Error loading run data: {e}", file=sys.stderr)
        sys.exit(1)

    print_summary(data)
    if args.info:
        return

    coords = data["coords"]
    dim = data["dim"]

    # Parse --dims if provided
    selected_dims = parse_dims_arg(args.dims, coords) if args.dims else None

    # Parse --pairs if provided
    custom_pairs = parse_pairs_arg(args.pairs, coords) if args.pairs else None

    # Determine default output filename
    out_path = args.output
    if not out_path:
        if args.is_3d or args.z:
            default_name = "skydive_trajectory_3d.png"
        elif args.all or custom_pairs or (selected_dims and len(selected_dims) > 2 and not args.is_3d):
            default_name = "skydive_projections_panel.png"
        elif args.with_nvg:
            default_name = "skydive_trajectory_diag.png"
        else:
            default_name = "skydive_trajectory.png"
        out_path = str(data["run_dir"] / default_name)

    # 1. Handle 3D / HTML mode
    if args.is_3d or args.is_html or args.z or (args.output and args.output.endswith(".html")):
        if selected_dims and len(selected_dims) >= 3:
            x_idx, y_idx, z_idx = selected_dims[0], selected_dims[1], selected_dims[2]
        else:
            x_idx = match_coord_index(args.x, coords) if args.x else 0
            y_idx = match_coord_index(args.y, coords) if args.y else (1 if dim > 1 else 0)
            z_idx = match_coord_index(args.z, coords) if args.z else (2 if dim > 2 else 0)

        is_html_target = args.is_html or (args.output and args.output.endswith(".html"))
        if is_html_target:
            html_out = out_path if out_path.endswith(".html") else str(Path(out_path).with_suffix(".html"))
            plot_trajectory_3d_html(
                data,
                x_idx,
                y_idx,
                z_idx,
                output_path=html_out,
                title=args.title,
                shadows=args.shadows,
            )
        else:
            plot_trajectory_3d(
                data,
                x_idx,
                y_idx,
                z_idx,
                output_path=out_path,
                dpi=args.dpi,
                title=args.title,
                elev=args.elev,
                azim=args.azim,
                shadows=args.shadows,
            )
            # Auto-generate companion interactive HTML file
            html_out = str(Path(out_path).with_suffix(".html"))
            plot_trajectory_3d_html(
                data,
                x_idx,
                y_idx,
                z_idx,
                output_path=html_out,
                title=args.title,
                shadows=args.shadows,
            )

    # 2. Handle explicit pairs
    elif custom_pairs:
        plot_all_projections(
            data,
            pairs=custom_pairs,
            output_path=out_path,
            dpi=args.dpi,
            title=args.title,
        )

    # 3. Handle --dims subset projection panel
    elif selected_dims and len(selected_dims) > 2:
        # Pairwise combinations among the selected dimensions
        pairs = [(selected_dims[j], selected_dims[i]) for i in range(len(selected_dims)) for j in range(i)]
        plot_all_projections(
            data,
            pairs=pairs,
            output_path=out_path,
            dpi=args.dpi,
            title=args.title,
        )

    # 4. Handle --dims with exactly 2 dimensions
    elif selected_dims and len(selected_dims) == 2:
        x_idx, y_idx = selected_dims[0], selected_dims[1]
        if args.with_nvg:
            plot_trajectory_with_nvg(
                data,
                x_idx,
                y_idx,
                output_path=out_path,
                dpi=args.dpi,
                title=args.title,
            )
        else:
            plot_trajectory_2d(
                data,
                x_idx,
                y_idx,
                output_path=out_path,
                dpi=args.dpi,
                title=args.title,
                show_legend=not args.no_legend,
                annotate_steps=args.annotate_steps,
            )

    # 5. Handle full --all
    elif args.all:
        plot_all_projections(
            data,
            pairs=None,
            output_path=out_path,
            dpi=args.dpi,
            title=args.title,
        )

    # 6. Handle --with-nvg
    elif args.with_nvg:
        def_x, def_y = select_default_axes(coords)
        x_idx = match_coord_index(args.x, coords) if args.x else def_x
        y_idx = match_coord_index(args.y, coords) if args.y else def_y
        plot_trajectory_with_nvg(
            data,
            x_idx,
            y_idx,
            output_path=out_path,
            dpi=args.dpi,
            title=args.title,
        )

    # 7. Standard 2D projection
    else:
        def_x, def_y = select_default_axes(coords)
        x_idx = match_coord_index(args.x, coords) if args.x else def_x
        y_idx = match_coord_index(args.y, coords) if args.y else def_y
        plot_trajectory_2d(
            data,
            x_idx,
            y_idx,
            output_path=out_path,
            dpi=args.dpi,
            title=args.title,
            show_legend=not args.no_legend,
            annotate_steps=args.annotate_steps,
        )

    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
