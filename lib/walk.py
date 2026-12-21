"""Turn selected point sets into checked parents of the next round."""

import hashlib
import json
import time
from collections import Counter
from pathlib import Path

from core import (
    close,
    digest,
    edges,
    jsonout,
    points,
    require_binary,
    start,
    validate_sites,
    wait_for_solver,
    writelines,
)
from geometry import read, require
from series import read_decision, solve


def fingerprint(g):
    return hashlib.sha256(json.dumps(sorted(g), separators=(",", ":")).encode()).hexdigest()


def save_deck(path, deck, source, options):
    # Edges are derived from the site table again when the deck is tested.
    for c in deck["cases"]:
        c.pop("edges", None)
    validate_sites(deck["sites"])
    deck.update(parent=Path(source).stem, source=digest(source), options=options)
    jsonout(path, deck)
    print(len(deck["cases"]), "proposals in", path)


def omissions(g, rings):
    if rings:
        require(close(g) == set(g), "ring omissions require full symmetry")
        lookup = {p: i for i, p in enumerate(g)}
        drops = [sorted(lookup[q] for q in close([p])) for p in g if any(p) and min(close([p])) == p]
    else:
        drops = [[i] for i in range(len(g))]
    require(all(len(group) < len(g) for group in drops), "a deletion would leave an empty graph")
    cases = [
        dict(name="omit_" + str(s[0]), omit=s, ids=[i for i in range(len(g)) if i not in s])
        for s in drops
    ]
    return dict(sites=g, cases=cases, omissions=True)


def collect(folder, run, target):
    """Include both native finds and jobs deferred for a longer check."""
    folder, run = Path(folder), Path(run)
    meta = read(folder / "pool-meta.json")
    record = read(run / "run.json")
    require(isinstance(record, dict) and isinstance(meta, dict), "expected run and pool metadata")
    require(
        record["input"] == meta["fgu"] == digest(folder / "pool.fgu")
        and record.get("sites", meta["sites"]) == meta["sites"] == digest(folder / "pool.json"),
        "generation and pool differ",
    )
    table = points(folder / "pool.json")
    cases, seen = [], set()
    for f in sorted(run.glob("*.vtx")) + sorted((run / "hard").glob("*.vtx")):
        ids = list(map(int, f.read_text().split()))
        require(
            ids and len(ids) == len(set(ids)) and min(ids) >= 0 and max(ids) < len(table),
            "bad native selection",
        )
        key = tuple(sorted(ids))
        if key in seen:
            continue
        seen.add(key)
        cases.append(
            dict(name=f.stem, ids=ids, selection=str(f.relative_to(run)), selection_sha256=digest(f))
        )
    deck = dict(
        sites=table,
        cases=cases,
        base=meta["base"],
        base_sha256=meta["sources"][meta["options"]["base"]],
    )
    if "starts" in meta:
        deck["starts"] = meta["starts"]
    save_deck(target, deck, folder / "pool.json", record)


def five(out, g, e, threads, seed, limit, negative=True):
    """Return a checked upper witness if one is available within the budget."""
    if not e:
        require(not negative, "an edgeless graph is four-colourable")
        return "0" * len(g)
    active = sorted({v for pair in e for v in pair})
    pos = {v: i for i, v in enumerate(active)}
    path = out / "five.edges"
    writelines(path, (f"{pos[i]} {pos[j]}" for i, j in e))
    cmd = [
        require_binary("fabsolver_v8_6_1"),
        path,
        5,
        "--engine=race",
        "--no-gpu",
        "--threads=" + str(threads),
        "--time=" + str(limit),
        "--seed=" + str(seed),
        "--priority=belownormal",
    ]
    with (out / "five.log").open("wb") as log:
        p = start(cmd, log)
        if not wait_for_solver(p, limit + 20):
            return None
    status, witness = read_decision(out / "five.log", p.returncode, len(active), len(e), 5)
    if status != "colourable":
        return None
    require(set(witness) <= set("01234"), "bad upper witness")
    colours = "".join(witness[pos[i]] if i in pos else "0" for i in range(len(g)))
    require(all(colours[i] != colours[j] for i, j in e), "invalid upper witness")
    require(not negative or len(set(colours)) == 5, "contradiction between upper and lower search")
    return colours


def cases(path):
    # A deck is a JSON object regardless of the extension chosen for the output.
    with Path(path).open(encoding="utf-8-sig") as stream:
        first = next((line.lstrip() for line in stream if line.strip()), "")
    if first.startswith("{"):
        data = read(path)
        if "cases" in data:
            return data
    sites = points(path)
    return dict(
        sites=sites,
        cases=[dict(name=Path(path).stem, ids=list(range(len(sites))))],
        parent=Path(path).stem,
        source=digest(path),
    )


def validate_deck(data):
    """Check the whole deck before creating outputs or launching any process."""
    table = validate_sites(data["sites"])
    require(len(table) <= 40000, "site table too large")
    require(isinstance(data["cases"], list), "invalid deck")
    if data.get("omissions"):
        require(isinstance(data.get("parent"), str) and isinstance(data.get("source"), str),
                "missing omission provenance")
    for case in data["cases"]:
        require(isinstance(case, dict) and isinstance(case.get("name"), str), "invalid case")
        ids = case.get("ids")
        require(
            isinstance(ids, list) and ids
            and all(type(i) is int and 0 <= i < len(table) for i in ids)
            and len(ids) == len(set(ids)),
            "invalid subset",
        )
        if data.get("omissions"):
            omitted = case.get("omit")
            require(isinstance(omitted, list) and omitted and all(type(i) is int for i in omitted)
                    and omitted == sorted(set(range(len(table))) - set(ids)), "bad omission")
        warm = case.get("warm", [])
        require(isinstance(warm, list) and all(
            isinstance(row, str) and len(row) == len(ids) and set(row) <= set("0123") for row in warm
        ), "bad warm row")
    return table


def save_parent(args, out, result, sites, pairs, case, source, deadline):
    require(not args.backend.endswith("_racer"), "accelerator cannot promote a parent")
    require(set(edges(sites)) == set(pairs), "induced edges disagree")
    remaining = int(deadline - time.monotonic())
    colours = None
    if remaining > 0:
        colours = five(out, sites, pairs, args.threads, result["seed"], min(remaining, 10))
    label = f"{len(sites)}_{len(pairs)}_{result['placement'][:16]}"
    directory = "parents" if colours else "pending-upper"
    result["saved"] = f"{directory}/{label}.json"
    jsonout(
        out / result["saved"],
        dict(points=sites, colouring=colours, source=source, case=case["name"],
             index=result["index"], seed=result["seed"], result="solver-negative"),
    )


def batch(args):
    begin = time.monotonic()
    gpu = args.backend.endswith("_racer")
    exe = require_binary(args.backend if gpu else "fabsolver_v8_6_1")
    input_sha = digest(args.input)
    data = cases(args.input)
    require(input_sha == digest(args.input), "input changed during load")
    table = validate_deck(data)
    require(args.seed + len(data["cases"]) <= 2**64, "case seed exceeds unsigned 64-bit range")
    out = Path(args.out)
    out.mkdir()
    (out / "parents").mkdir()
    (out / "pending-upper").mkdir()
    jsonout(out / "run.json", dict(options=vars(args), input=input_sha, binary=digest(exe)))
    # Derive every case from the exact site table, ignoring any supplied edges.
    adj = [[] for _ in table]
    for u, v in edges(table):
        adj[u].append(v)
        adj[v].append(u)
    pending, bank, seen, counts = [], [], set(), Counter()
    # Advance only after logging the result. If a solver fails, the current
    # case and the unexamined suffix still belong to the pending deck.
    next_case = 0
    try:
        with (out / "results.jsonl").open("x", encoding="utf8", buffering=1) as log:
            for j, c in enumerate(data["cases"]):
                if (out / "HALT").exists() or time.monotonic() - begin >= args.seconds:
                    break
                ids = c["ids"]
                key = tuple(sorted(ids))
                if key in seen:
                    counts["duplicate"] += 1
                    next_case = j + 1
                    continue
                seen.add(key)
                g = [table[i] for i in ids]
                pos = {v: k for k, v in enumerate(ids)}
                e = sorted(
                    ((k, pos[v]) for k, u in enumerate(ids) for v in adj[u] if v in pos and k < pos[v]),
                    key=lambda edge: (edge[1], edge[0]),
                )
                limit = min(args.hard, max(1, int(args.seconds + begin - time.monotonic())))
                r = solve(
                    out,
                    dict(c, edges=e, n=len(g)),
                    args.backend,
                    limit,
                    args.threads,
                    args.seed + j,
                    bool(c.get("warm")),
                    True,
                    args.iterations,
                )
                r.update(index=j, placement=fingerprint(g))
                if r["status"] == "solver-negative":
                    save_parent(args, out, r, g, e, c, input_sha, begin + args.seconds)
                elif r["status"] == "four":
                    w = r["colouring"]
                    require(
                        len(w) == len(g) and set(w) <= set("0123") and all(w[u] != w[v] for u, v in e),
                        "invalid four-colouring",
                    )
                    if data.get("omissions"):
                        bank.append(
                            dict(
                                omit=c["omit"],
                                colouring="".join(
                                    w[pos[v]] if v in pos else "." for v in range(len(table))
                                ),
                            )
                        )
                print(json.dumps(r), file=log)
                if r["status"] not in ("solver-negative", "four"):
                    pending.append(c)
                next_case = j + 1
                counts[r["status"]] += 1
                print(j + 1, "/", len(data["cases"]), c["name"], r["status"], flush=True)
                if gpu and r["status"] == "heat pause":
                    break
                if gpu and args.rest:
                    time.sleep(min(max(0, begin + args.seconds - time.monotonic()), args.rest * r["seconds"]))
    finally:
        remaining = data["cases"][next_case:]
        if remaining and pending and pending[-1] is remaining[0]:
            remaining = remaining[1:]
        pending.extend(remaining)
        jsonout(out / "pending.json", dict(data, cases=pending))
        if data.get("omissions"):
            jsonout(out / "holes.json", dict(parent=data["parent"], source=data["source"], checks=bank))
    print("END", dict(counts), "pending", len(pending))
