"""Sample larger sevenfold exchanges from an exact pool and validate the partial-colouring filter."""

import collections
import random

from core import close, edges, points
from geometry import omissions_bank


def extendable(w, removed, front, inner):
    # Work only on new vertices. Return true solely after finding a full list-colouring.
    masks = []
    for neighbours in front:
        mask = 15
        for i in neighbours:
            if i not in removed:
                mask &= ~(1 << int(w[i]))
        if not mask:
            return False
        masks.append(mask)
    remaining = 12000

    def walk(masks):
        nonlocal remaining
        remaining -= 1
        if remaining < 0:
            return False  # retain a difficult proposal for the full solver
        v = min((i for i, m in enumerate(masks) if m), key=lambda i: masks[i].bit_count(), default=-1)
        if v < 0:
            return True
        rem = masks[v]
        while rem:
            bit = rem & -rem
            rem -= bit
            more = masks.copy()
            more[v] = 0
            for u in inner[v]:
                if more[u] & bit:
                    more[u] ^= bit
                    if not more[u]:
                        break
            else:
                if walk(more):
                    return True
        return False

    return walk(masks)


def weighted(rng, pool, weights, amount):
    # Preserve the seeded sequence for widths up to five. At larger
    # widths, redraw duplicates to avoid losing most of the sample.
    if amount <= 5:
        return tuple(sorted(set(rng.choices(pool, weights, k=amount))))
    picked = set()
    remaining = amount
    for trial in range(12):
        picked.update(rng.choices(pool, weights, k=remaining))
        remaining = amount - len(picked)
        if not remaining:
            break
    return tuple(sorted(picked))


def propose(parent, universe, proof, tag, k, limit, seed, attempts, net_rings=1):
    if net_rings not in (0, 1, 2):
        raise ValueError("net reduction must be zero, one or two rings")
    nout = k + net_rings
    if limit <= 0 or attempts <= 0:
        raise ValueError("limit and attempts must be positive")
    if not 1 <= k <= 12:
        raise ValueError("insert one to twelve rings")
    rng = random.Random(seed)
    base = points(parent)
    n = len(base)
    ambient = points(universe)
    table = base + sorted(set(ambient) - set(base))
    num = {x: i for i, x in enumerate(table)}
    if len(table) > 40000:
        raise ValueError("pool too large")
    if not set(base) <= set(ambient) or set(table) != close(table) or set(base) != close(base):
        raise ValueError("require nested closed point sets")
    adj = [set() for x in table]
    E = edges(table)
    for u, v in E:
        adj[u].add(v)
        adj[v].add(u)
    rows = omissions_bank(proof, parent)
    bank = {}
    for z in rows["checks"]:
        a = tuple(sorted(z["omit"]))
        s = z["colouring"]
        if len(a) != 7:
            raise ValueError("sample requires whole-ring omissions")
        if (
            any(type(j) is not int or not 0 <= j < n for j in a)
            or len(set(a)) != 7 or not isinstance(s, str)
            or {table[j] for j in a} != close([table[a[0]]])
            or len(s) != n
            or set(s) - set(".0123")
            or set(a) != {j for j, c in enumerate(s) if c == "."}
        ):
            raise ValueError("incorrect hole")
        if any(s[i] == s[j] != "." for i, j in E if j < n):
            raise ValueError("conflicting witness")
        bank[a] = s
    if len(bank) < nout:
        raise ValueError("too few recorded holes")
    add = []
    for x in range(n, len(table)):
        r = tuple(sorted(num[v] for v in close([table[x]])))
        if r[0] == x and len(r) == 7:
            add.append(r)
    old = set(range(n))
    external = [len(a & old) for a in adj]
    ins = [sum(external[i] for i in a) / 7 + len(adj[a[0]].intersection(a)) / 2 for a in add]
    remove = list(bank)
    newweights = [max(1, x - 1) ** 2 for x in ins]
    oldweights = [1 / max(1, external[a[0]] - 2) ** 2 for a in remove]
    if k > len(add):
        raise ValueError("not enough incoming orbits")

    seen = set()
    pool = []
    passed = 0
    usable = 0
    unique = 0
    for _ in range(attempts):
        opened = weighted(rng, add, newweights, k)
        if len(opened) != k:
            continue
        bits = tuple(sorted(v for r in opened for v in r))
        linked = set(bits) | old
        if any(len(adj[a[0]] & linked) < 4 for a in opened):
            continue
        lost = weighted(rng, remove, oldweights, nout)
        if len(lost) != nout or (opened, lost) in seen:
            continue
        seen.add((opened, lost))
        unique += 1
        gone = {j for a in lost for j in a}
        live = linked - gone
        if any(len(adj[u] & live) < 4 for u in bits):
            continue
        changed = {v for u in gone for v in adj[u] if v < n and v in live}
        if any(len(adj[u] & live) < 4 for u in changed):
            continue
        usable += 1
        pos = {u: i for i, u in enumerate(bits)}
        front = [[v for v in adj[u] if v < n] for u in bits]
        inner = [[pos[v] for v in adj[u] if v in pos] for u in bits]
        if any(extendable(bank[a], gone, front, inner) for a in lost):
            continue
        passed += 1
        # Exact net change in edge count relative to the parent, with each internal pair counted once.
        delta = (
            sum(len(adj[u] & live) for u in bits)
            - sum(len(v) for v in inner) // 2
            - sum(external[u] for u in gone)
            + sum(len(adj[u] & gone) for u in gone) // 2
        )
        pool.append((delta, opened, lost))
    rng.shuffle(pool)
    pool.sort(key=lambda row: -row[0])
    pick = pool[: limit * 3 // 4]
    rest = pool[len(pick) :]
    rng.shuffle(rest)
    pick.extend(rest[: limit - len(pick)])
    cases = []
    for delta, opened, lost in pick:
        gone = {i for a in lost for i in a}
        bits = sorted(v for r in opened for v in r)
        keep = [j for j in range(n) if j not in gone] + bits
        rank = {v: i for i, v in enumerate(keep)}
        pairs = [(rank[a], rank[b]) for a, b in E if a in rank and b in rank]
        if len(pairs) != delta + sum(external[:n]) // 2 or len(keep) != n - 7 * net_rings:
            raise ValueError("inconsistent exchange")
        warm = []
        for a in lost:
            w = bank[a]
            s = [w[j] for j in keep if j < n]
            for u in bits:
                used = collections.Counter(s[rank[v]] for v in adj[u] if v in rank and rank[v] < len(s))
                s.append(min("0123", key=lambda col: used[col]))
            warm.append("".join(s))
        name = (
            "rx_"
            + tag
            + "_"
            + str(k)
            + "in_"
            + "-".join(str(r[0]) for r in opened)
            + "_drop_"
            + "-".join(str(a[0]) for a in lost)
        )
        cases.append(dict(name=name, ids=keep, n=n - 7 * net_rings, edges=pairs, warm=warm))
    print(
        "out/in",
        nout,
        k,
        "unique",
        unique,
        "degree",
        usable,
        "past hints",
        passed,
        "selected",
        len(cases),
        flush=True,
    )
    return dict(sites=table, cases=cases)
