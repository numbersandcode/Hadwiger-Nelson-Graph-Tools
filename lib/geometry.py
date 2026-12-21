"""Geometry shared by both starting graphs. All coordinates have denominator seven."""

import json
import math
import random
from collections import Counter
from pathlib import Path

from core import (
    W,
    close,
    digest,
    edges,
    jsonout,
    minus,
    plus,
    points,
    seed_rows,
    turn,
    unit,
    validate_sites,
    writelines,
)

ZERO = (0,) * 12


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(p):
    return json.loads(Path(p).read_bytes())


def rotate(g, steps=1):
    for _ in range(steps % 7):
        g = [turn(x) for x in g]
    return g


def wide_directions():
    # Check divisibility before converting each product back to the lattice.
    w = (-8, 6, 5, -5, 5, 3, -2, -4, 7, -1, -2, 4)

    def mul(a, b):
        v = [0] * 12
        for i, x in enumerate(a):
            for j, y in enumerate(b):
                if x * y:
                    for k, t in enumerate(W[(i + j) % 21]):
                        v[k] += x * y * t
        require(all(x % 7 == 0 for x in v), "nonintegral direction")
        return tuple(x // 7 for x in v)

    conj = tuple(sum(x * W[-i][j] for i, x in enumerate(w)) for j in range(12))
    directions = set()
    for base in (w, conj):
        a = (7,) + (0,) * 11
        for k in range(7):
            if k:
                a = mul(a, base)
            for t in W:
                d = mul(a, tuple(7 * x for x in t))
                directions.update((d, tuple(-x for x in d)))
    require(len(directions) == 546 and all(map(unit, directions)), "bad direction set")
    return directions


def expand(members, directions):
    """Count translations, keeping sites with at least four contacts."""
    base = set(members)
    steps = list(directions)
    if not base or not steps:
        return base
    # Each digit of the biased sum is in [0, 2*bound]. No carry can cross
    # coordinates, even for translated drawings with large coefficients.
    bound = max(max(map(abs, p)) for p in base) + max(max(map(abs, d)) for d in steps)
    bits = (2 * bound).bit_length() or 1
    mask = (1 << bits) - 1

    def pack(row):
        return sum(c << (i * bits) for i, c in enumerate(row))

    def unpack(value):
        return tuple(((value >> (i * bits)) & mask) - bound for i in range(12))

    bias = pack([bound] * 12)
    offsets = [bias + pack(d) for d in steps]
    counts = Counter(x + y for x in map(pack, base) for y in offsets)
    return base | {unpack(v) for v, n in counts.items() if n >= 4}


def relabel(selected, source):
    """Map subset positions explicitly. Indices never carry across pools."""
    idx = {p: i for i, p in enumerate(source)}
    return [idx[p] for p in selected]


def trim(own, table, count, core, seed, width, reserved=0):
    require(
        1 <= width <= 6 and width <= count and math.comb(count, width) <= 3_000_000,
        "choose a smaller ring sample for this width",
    )
    # The smallest start has the most outside rings. Some already belong
    # to other starts and must survive sampling.
    free = count - reserved
    require(free >= 0, f"--keep must be at least {reserved} to retain all starting graphs")
    if core is None:
        core = free * 2 // 3
    require(0 <= core <= free, f"--core must be between 0 and {free}")
    contact = dict.fromkeys(table, 0)
    for i, j in edges(table):
        contact[table[i]] += table[j] in own
        contact[table[j]] += table[i] in own
    rings = [p for p in sorted(set(table) - own) if p != ZERO and p == min(close([p]))]
    require(free <= len(rings), "too few outside rings")
    rings.sort(key=lambda p: (-contact[p], p))
    chosen = rings[:core] + random.Random(seed).sample(rings[core:], free - core)
    return sorted(own | close(chosen)), dict(
        core=core, selected=chosen, available=reserved + len(rings), combinations=math.comb(count, width)
    )


def omissions_bank(path, base):
    """Bind each omission bank to its source file or legacy parent label."""
    bank = read(path)
    require(isinstance(bank, dict), "expected an omission bank")
    if "source" in bank:
        require(bank["source"] == digest(base), "wrong parent for hole bank")
    else:
        require(bank.get("parent") == Path(base).stem, "wrong legacy parent name")
    if "colourings" in bank:
        require(isinstance(bank["colourings"], list) and len(bank["colourings"]) == len(points(base)),
                "legacy bank length")
        bank["checks"] = [dict(omit=[i], colouring=w) for i, w in enumerate(bank["colourings"])]
    require(isinstance(bank.get("checks"), list), "missing omission rows")
    for row in bank["checks"]:
        require(isinstance(row, dict) and isinstance(row.get("omit"), list)
                and all(type(i) is int for i in row["omit"])
                and isinstance(row.get("colouring"), str), "invalid omission row")
    return bank


def starting_drawings(paths, rings):
    """Keep the first ordering of each distinct point set."""
    seen = set()
    starts = []
    for path in paths:
        drawing = points(path)
        key = frozenset(drawing)
        if key in seen:
            continue
        if rings:
            require(ZERO in key and key == close(key),
                    f"--rings needs a closed starting graph with the origin: {path}")
        seen.add(key)
        starts.append((path, drawing))
    return starts


def pool(args):
    starts = starting_drawings([args.base, *args.start], args.rings)
    base = starts[0][1]
    own = set().union(*(drawing for _, drawing in starts))
    members = own.copy()
    for f in args.relative:
        members.update(points(f))
    ambient = set(points(args.ambient)) if args.ambient else set()
    if args.directions:
        seed = points(args.directions)
        directions = close(
            {minus(seed[u], seed[v]) for i, j in edges(seed) for u, v in ((i, j), (j, i))}
        )
        sites = expand(members, directions)
    elif args.wide:
        sites = expand(members, wide_directions())
    else:
        sites = members
    sites |= ambient
    if args.rings:
        sites = close(sites)
    require(len(sites) <= 40000, "pool too large")
    table = sorted(sites)
    detail = {}
    if args.keep is not None:
        require(args.rings and args.incoming, "--keep needs --rings and --incoming")
        smallest = min(len(drawing) for _, drawing in starts)
        reserved = (len(own) - smallest) // 7
        table, detail = trim(own, table, args.keep, args.core, args.seed, args.incoming, reserved)
        if len(starts) > 1:
            detail["reserved"] = reserved
    else:
        require(args.core is None and args.incoming is None, "--core and --incoming require --keep")
    validate_sites(table)
    e = edges(table)
    lines = ["FABGEN-UNIVERSE 1", "k 4", f"n {len(table)}", f"edges {len(e)}"]
    lines.extend(f"{i} {j}" for i, j in e)
    lines.append("perms " + str(int(args.rings)))
    if args.rings:
        lines.append(" ".join(map(str, relabel(rotate(table), table))))
    files = [args.base, *args.start, *args.relative, args.start_list, args.list,
             args.ambient, args.directions, args.holes]
    sources = {f: digest(f) for f in dict.fromkeys(files) if f}
    index = {site: i for i, site in enumerate(table)}
    lines.append(f"bases {len(starts)}")
    records = []
    for i, (path, drawing) in enumerate(starts, 1):
        name = "start" if i == 1 else f"start{i}"
        ids = [index[p] for p in drawing]
        lines.append(f"{name} {len(ids)} " + " ".join(map(str, ids)))
        records.append(dict(name=name, ids=ids, sha256=sources[path]))
    if len(records) > 1:
        detail["starts"] = records
    rows = []
    if args.holes:
        bank = omissions_bank(args.holes, args.base)
        rows = seed_rows(base, table, bank["checks"])
        if rows:
            lines.append(f"rows {len(rows)}")
            lines.extend(rows)
    out = Path(args.out)
    out.mkdir()
    jsonout(out / "pool.json", table)
    writelines(out / "pool.fgu", lines)
    jsonout(
        out / "pool-meta.json",
        dict(
            options=vars(args),
            sources=sources,
            fgu=digest(out / "pool.fgu"),
            sites=digest(out / "pool.json"),
            base=base,
            **detail,
        ),
    )
    summary = f"{len(base)} base," if len(starts) == 1 else f"{len(starts)} starts,"
    print(summary, len(table), "sites,", len(e), "edges,", len(rows), "hole rows")


def point_peel(g, sizes, seed):
    """Recompute the live minimum degree after each point removal."""
    require(all(1 <= n <= len(g) for n in sizes), "invalid order")
    adj = [set() for _ in g]
    for i, j in edges(g):
        adj[i].add(j)
        adj[j].add(i)
    live = set(range(len(g)))
    rng = random.Random(seed)
    cases = []
    for n in sorted(set(sizes), reverse=True):
        while len(live) > n:
            v = min(sorted(live), key=lambda i: (len(adj[i]), rng.random()))
            live.remove(v)
            for j in adj[v]:
                adj[j].remove(v)
        cases.append(dict(name=f"point{seed}_{n}", ids=sorted(live)))
    return dict(sites=g, cases=cases)
