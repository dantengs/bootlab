"""Pair-probe decisions shared by probe merge and site gen. Raw measurements are never changed."""
import math
from statistics import median
from typing import NamedTuple


STARTUP_PASS = 3


def _peer_clique(edges: set) -> set:
    """Largest deterministic set of hosts in which every pair passed."""
    neighbors = {}
    for a, b in edges:
        neighbors.setdefault(a, set()).add(b)
        neighbors.setdefault(b, set()).add(a)
    best = set()

    def extend(chosen, candidates):
        nonlocal best
        if len(chosen) > len(best):
            best = chosen
        for i, h in enumerate(candidates):
            if len(chosen) + len(candidates) - i <= len(best):
                break
            extend(chosen | {h}, [v for v in candidates[i+1:] if v in neighbors[h]])

    extend(set(), sorted(neighbors))
    return best


def multinode(pairs: list, mask: set, local_types: set = None) -> tuple:
    """(allowed, refused): type -> hosts that may solve together, and type -> (hosts, why not) for the pair-probed
    types that are one node by default (several nodes only when the pair probe's rc start-ups all passed and the
    type has a writable node-local disk; TCP or no local disk: one node unless run.toml says
    allow_multinode). local_types: the types with a local disk (None: all)."""
    passed_edges, failed_edges, no = {}, {}, {}
    for p in pairs:
        edge = frozenset(p["hosts"])
        if len(edge) != 2:
            continue
        t = p["type"] if "type" in p else p["hosts"][0]
        runs = [s for s in p.get("startup", []) if s.get("name") == "rc" and not s.get("skipped")]
        passed = sum(1 for s in runs if s.get("exit") == 0 and not s.get("timed_out"))
        if "ib" in mask:
            why = f"no IB (masked): MPI over TCP (pair probe {p.get('job')})"
        elif len(runs) < STARTUP_PASS or passed < len(runs):
            why = f"IB rc start-up passed {passed} of {len(runs)}, {STARTUP_PASS} needed (pair probe {p.get('job')})"
        elif local_types is not None and t not in local_types:
            why = f"no writable node-local disk (pair probe {p.get('job')})"
        else:
            passed_edges.setdefault(t, set()).add(edge)
            continue
        failed_edges.setdefault(t, set()).add(edge)
        hosts, whys = no.get(t, (set(), []))
        no[t] = (hosts | set(p["hosts"]), whys + [why])
    ok = {t: clique for t, edges in passed_edges.items()
          if (clique := _peer_clique(edges - failed_edges.get(t, set())))}
    return ok, {t: (h, "; ".join(w)) for t, (h, w) in no.items() if t not in ok}


def successful_copies(pair: dict) -> list:
    """A failed later repeat invalidates the variant, even if the first transfer finished."""
    return [c for c in pair.get("copies", []) if c.get("variant") and c.get("seconds")
            and not c.get("error") and not c.get("timed_out") and c.get("exit", 0) == 0
            and all(type(s) in (int, float) and 0 < s < math.inf for s in c["seconds"])]


def _copy_routes(pair, overrides):
    """Map each working (transport, network) to its timing, including older variant-only probes."""
    routes = {}
    for c in successful_copies(pair):
        method, _, kind = c["variant"].partition("-")
        if method not in ("srun", "ssh") or method != overrides.get("transfer", method):
            continue
        key = "ipoib_prefix" if method == "ssh" else "copy_network"
        prefix = c.get(key) or next((n["prefix"] for n in pair.get("networks", []) if n["kind"] == kind), None)
        if (method == "ssh" and not prefix) or overrides.get(key, prefix) != prefix:
            continue
        routes[method, prefix] = c
    return routes


def _copy_choice(pairs, overrides):
    """One site has one transfer configuration. Price only routes that worked on every accepted pair."""
    routes = [_copy_routes(p, overrides) for p in pairs]
    common = set.intersection(*(set(r) for r in routes)) if routes else set()
    if not common:
        return None, {}
    route = min(common, key=lambda k: (sum(median(r[k]["seconds"]) for r in routes),
                                       k[0], k[1] or ""))
    # A node type can run on any of its accepted pairs. Use its slowest measured pair.
    by_type = {}
    for pair, r in zip(pairs, routes):
        row = r[route]
        t = pair["type"]
        if t not in by_type or median(row["seconds"]) > median(by_type[t]["copies"][0]["seconds"]):
            by_type[t] = {**pair, "copies": [row]}
    return route, by_type


class PairPlan(NamedTuple):
    pairs: list
    allowed: dict
    refused: dict
    selected: list
    route: tuple | None
    pair_of: dict


def select_pairs(probe: dict, records: list, mask: set, overrides: dict) -> PairPlan:
    """Only price transfers for types that default to multiple nodes, using their accepted peers."""
    types = probe["types"]
    type_of = {h: t for t, v in types.items() for h in v["hosts"]}
    pairs = [{**p, "type": type_of[p["hosts"][0]]} for p in probe.get("pairs", [])
             if len(p["hosts"]) == len(set(p["hosts"])) == 2 and all(h in type_of for h in p["hosts"])
             and len({type_of[h] for h in p["hosts"]}) == 1]
    local_types = {type_of[r["host"]] for r in records if r["host"] in type_of
                   and any(c.get("writable") and c.get("local_block_device") for c in r.get("local", []))}
    allowed, refused = multinode(pairs, mask, local_types)
    selected = [p for p in pairs if set(p["hosts"]) <= allowed.get(p["type"], set())]
    route, by_type = _copy_choice(selected, overrides)
    if selected and not route:
        by_type = {p["type"]: {**p, "copies": []} for p in selected}
    pair_of = {h: p for t, p in by_type.items() for h in types[t]["hosts"]}
    return PairPlan(pairs, allowed, refused, selected, route, pair_of)
