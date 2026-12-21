"""Rank complete orbits of a Q(zeta_21) set by the cost of peeling them."""

import collections
import random

from core import close, edges


def peel(sites, seed=0, style="degree"):
    """Keep the centre fixed. Break ties in a reproducible orbit order."""
    rng = random.Random(seed)
    table = sorted(close(sites))
    index = {p: i for i, p in enumerate(table)}
    blocks = {}
    orbit_ids = []
    for x in table:
        label = min(close([x]))
        orbit_ids.append(blocks.setdefault(label, len(blocks)))
    origin = blocks.get((0,) * 12, -1)
    hits = collections.Counter(orbit_ids[index[x]] for x in sites)
    contacts = [collections.Counter() for _ in blocks]
    for i, j in edges(table):
        u, v = orbit_ids[i], orbit_ids[j]
        contacts[u][v] += 1
        contacts[v][u] += 1
    live = set(orbit_ids)
    order = []
    while live - {origin}:

        def score(orbit):
            # A within-orbit edge occurs twice in the contact table.
            degree = sum(n for v, n in contacts[orbit].items() if v in live) - contacts[orbit][orbit] / 2
            return (
                degree
                + (hits[orbit] * 7 if style == "support" else 0)
                + rng.random() * (17 if style == "shuffle" else 0.1)
            )

        orbit = min(sorted(live - {origin}), key=score)
        live.remove(orbit)
        order.append(orbit)
    return table, orbit_ids, order


def pack(sites, seed, style, sizes):
    table, orbit_ids, order = peel(sites, seed, style)
    pairs = edges(table)
    cases = []
    for size in sizes:
        if size <= 0 or size > len(table) or (len(table) - size) % 7:
            raise ValueError("need a size achievable by removing groups of seven")
        remove = set(order[: (len(table) - size) // 7])
        chosen = [i for i, orbit in enumerate(orbit_ids) if orbit not in remove]
        if len(chosen) != size:
            raise ValueError("infeasible size")
        positions = {j: i for i, j in enumerate(chosen)}
        subset_edges = [(positions[i], positions[j]) for i, j in pairs if i in positions and j in positions]
        name = f"{style}{seed}_{size}"
        cases.append(dict(name=name, ids=chosen, n=size, edges=subset_edges))
        print(style, seed, size, len(subset_edges), flush=True)
    return dict(sites=table, cases=cases)
