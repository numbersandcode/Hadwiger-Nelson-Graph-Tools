"""Reconstruct the Galán reductions using only the public commands and test fixtures."""

import argparse
import json
import subprocess
import sys
import tempfile
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tests" / "data"
SEED = ROOT / "examples" / "galan640.json"
sys.path.insert(0, str(ROOT / "lib"))

from proof446 import check_formula, independent_unit
from core import close, digest, edges, jsonout, points
from geometry import read, require
from walk import fingerprint, omissions


def run(*args):
    result = subprocess.run(
        [sys.executable, "-B", str(ROOT / "fab.py"), *map(str, args)],
        capture_output=True, text=True, timeout=120,
    )
    if result.returncode:
        raise RuntimeError(f"{args[0]}: {result.stdout[-400:]} {result.stderr[-600:]}")


def check_deletions(name, n, pairs):
    rows = (DATA / (name + ".txt")).read_text().splitlines()
    require(len(rows) == n, name + " deletion count")
    for i, row in enumerate(rows):
        require(len(row) == n and set(row) <= set("0123."), name + " alphabet")
        require(row.count(".") == 1 and row[i] == ".", name + " omitted vertex")
        require(all(row[u] != row[v] for u, v in pairs), f"{name} deletion {i}")
    return rows


def check_graph(folder, record, sites, independent):
    name = record["graph"]
    sites = sorted(sites)
    require(len(sites) == int(name[1:4]) and fingerprint(sites) == record["sha256"], name)
    pairs = edges(sites)
    require(len(pairs) == record["edges"], name + " edge count")
    colors = record["colors"]
    require(len(colors) == len(sites) and set(colors) == set("01234"), name + " colors")
    require(all(colors[u] != colors[v] for u, v in pairs), name + " unit edge conflict")
    graph = folder / (name + ".json")
    jsonout(graph, dict(points=sites, colouring=colors))
    if len(sites) == 446:
        if independent:
            reference = {(u, v) for u, v in combinations(range(446), 2)
                         if independent_unit(sites[u], sites[v])}
            require(reference == set(pairs), name + " independent edge comparison")
        check_deletions(name, len(sites), pairs)
        proof = folder / (name + "-cnf")
        run("certify", graph, proof, "--prepare-only")
        cnf = (proof / "four.cnf").read_text().splitlines()
        require(cnf[0] == f"p cnf 1784 {7*446 + 4*len(pairs) + 3}", "CNF header")
        require(len(cnf) == int(cnf[0].split()[-1]) + 1, "CNF clause count")
        if name == "G446-01":
            require(graph.read_bytes() == (DATA / graph.name).read_bytes(), "G446-01 drawing")
            check_formula((proof / "four.cnf").read_bytes(), set(pairs))
        require(not (proof / "verified.json").exists(), "preparing CNF is not verification")
        print("PASS", name, len(pairs), "edges, 446 deletion witnesses, CNF", flush=True)
    return graph


def peel_levels(folder):
    """Impose sevenfold symmetry before removing whole orbits of seven points."""
    current = SEED
    for style, seed, sizes in [
        ("support", 11, [638, 617]), ("degree", 909, [568]),
        ("degree", 1250, [554]), ("shuffle", 1601, [547]),
    ]:
        path = folder / f"peel-{seed}.json"
        run("peel", current, path, "--style", style, "--seed", seed, "--sizes", *sizes)
        deck = read(path)
        if current == SEED:
            # The support rule needs the original 640 points. The peel command
            # combines their seven rotations internally before the first removal.
            original = points(SEED)
            sites = [tuple(p) for p in deck["sites"]]
            require(len(original) == 640 and len(sites) == 1520 and set(sites) == close(original),
                    "expected the seven rotations of the 640-point drawing")
            print("PASS sevenfold symmetry: 640 input points, 1520 distinct sites before peeling", flush=True)
        for case, n in zip(deck["cases"], sizes, strict=True):
            sites = [tuple(deck["sites"][i]) for i in case["ids"]]
            require(len(sites) == n, "peel order")
            yield sites
            current = folder / f"level-{n}.json"
            jsonout(current, sites)


def replay_moves(folder, steps, independent):
    paths = {}
    levels = peel_levels(folder)
    for record in steps:
        name = record["graph"]
        if "parent" not in record:
            sites = next(levels)
        else:
            parent = paths[record["parent"]]
            moved = folder / (name + "-move.json")
            args = ["move", parent, moved, "--remove", *record["remove"]]
            incoming = [tuple(x) for x in record["add"]]
            # At 449 vertices each branch switches from whole orbits to individual deletions.
            if record["rings"]:
                args.append("--rings")
            if incoming:
                ambient = folder / (name + "-incoming.json")
                table = sorted(close(incoming)) if record["rings"] else incoming
                jsonout(ambient, table)
                args.extend(["--ambient", ambient, "--add", *map(table.index, incoming)])
            run(*args)
            sites = points(moved)
        paths[name] = check_graph(folder, record, sites, independent)
    require(len(paths) == 24, "missing placements")
    print("PASS 24 placements from 640 through 449 and all three 446 branches", flush=True)
    return paths


def grow_pools(folder, layers):
    # Each list is the union of the contributing parents, compressed to orbit
    # representatives in the previous table. Only that union supplies contacts.
    previous = folder / "overlay.json"
    run("overlay", SEED, previous)
    grown = {}
    for layer in layers:
        sites = points(previous)
        members = sorted(close(sites[i] for i in layer["orbits"]))
        name = str(layer["layer"])
        base, relative = folder / ("base" + name), folder / ("relative" + name)
        first_orbit = close([members[0]]) | {(0,) * 12}
        jsonout(base, sorted(first_orbit))
        jsonout(relative, sorted(set(members) - first_orbit))
        out = folder / ("family" + name)
        run("pool", base, out, "--relative", relative, "--directions", SEED,
            "--ambient", previous, "--rings")
        previous = grown[layer["layer"]] = out / "pool.json"
        table = points(previous)
        require(len(table) == layer["size"] and table == sorted(table), "pool order")
        require(fingerprint(table) == layer["sha256"], "family " + name)
    require(len(grown) == 5, "missing pool")
    print("PASS five ordered pools, 2353 through 4215 sites", flush=True)
    return grown


def check_native_input(folder, route, paths, pools, generator):
    ordered = points(paths["G456-004"])
    base = [ordered[i] for i in route["order456"]]
    rows = check_deletions("G456-004", 456, edges(base))
    parent = folder / "ordered.json"
    bank = folder / "holes.json"
    jsonout(parent, base)
    jsonout(bank, dict(source=digest(parent), colourings=rows))
    limited = folder / "limited"
    run("pool", parent, limited, "--ambient", pools[6], "--rings", "--keep", 67,
        "--core", 46, "--incoming", 4, "--seed", 321604, "--holes", bank)
    meta = read(limited / "pool-meta.json")
    require((meta["available"], meta["combinations"]) == (428, 766480), "selection")
    require(digest(limited / "pool.fgu") == route["native_sha256"], "native input bytes")
    selected = points(limited / "pool.json")
    result = points(paths["G449-001"])
    require(len(selected) == 925 and set(result) <= set(selected), "5/4 exchange")
    original = set(points(SEED))
    rotated = close(original)
    require((len(original & set(result)), len(rotated & set(result))) == (313, 435),
            "449 point origins")
    print("PASS 456 deletion rows and byte-identical 925-site generator input", flush=True)
    if generator:
        check_generator(folder, limited)
    check_sampling(folder, parent, limited, base, rows)

    # Exercise the actual importer with same points under two distinct labelings.
    for idx, pool in enumerate([limited, pools[7].parent]):
        table = points(pool / "pool.json")
        folder_run = folder / f"export-{idx}"
        hard = folder_run / "hard"
        hard.mkdir(parents=True)
        jsonout(folder_run / "run.json", dict(input=digest(pool / "pool.fgu")))
        selection = "\n".join(str(table.index(v)) for v in result)
        (hard / "example.vtx").write_text(selection)
        (folder_run / "duplicate.vtx").write_text(selection)
        deck_path = folder_run / "deck.json"
        run("collect", pool, folder_run, deck_path)
        deck = read(deck_path)
        case, = deck["cases"]
        require([tuple(deck["sites"][i]) for i in case["ids"]] == result, "relabeling")


def check_family(folder, paths, generator):
    """Start from three 449s, keeping a fourth drawing as a source of points."""
    a, b, c, donor = [paths[name] for name in ("G449-001", "G449-015", "G449-077", "G456-004")]
    pool = folder / "three"
    run("pool", a, pool, "--start", b, "--start", c, "--relative", donor, "--rings",
        "--wide", "--keep", 24, "--incoming", 2)
    table = points(pool / "pool.json")
    meta = read(pool / "pool-meta.json")
    starts = [points(path) for path in (a, b, c)]
    reserved = (len(set().union(*starts)) - 449) // 7
    require(len(table) == 449 + 7 * 24 and close(table) == set(table), "trimmed ring family")
    require(meta["reserved"] == reserved and len(meta["selected"]) == 24 - reserved, "ring budget")
    for entry, expected in zip(meta["starts"], starts, strict=True):
        require([table[i] for i in entry["ids"]] == expected, "start changed after trimming")
    if generator:
        out = folder / "family-run"
        run("search", pool, out, "--moves", "2/1,1/1", "--no-descent", "--seconds", 2, "--hard", 1)
        log = (out / "gen.log").read_text(errors="replace")
        for name in ("start", "start2", "start3"):
            require(f"base {name}: 449 vertices," in log, "missing starting graph " + name)
    print("PASS three 449 starting graphs in a shared ring pool", flush=True)


def check_generator(folder, limited):
    # Test the real pool and stop/checkpoint path. The number of completed moves
    # depends on the machine, so the test sets no minimum generation rate.
    output = folder / "search"
    run("search", limited, output, "--moves", "5/4", "--threads", 1, "--seconds", 5,
        "--hard", 2, "--seed", 321604)
    log = (output / "gen.log").read_text(errors="replace")
    require("rows given 456, accepted 456" in log, "native omission import " + log[:450])
    require((output / "state.fgs").stat().st_size, "missing checkpoint")
    deck = read(output / "deck.json")
    require(deck["sites"] == read(limited / "pool.json"), "generator table changed")
    print("PASS bounded 5/4 search, 456 accepted rows, checkpoint and export", flush=True)


def check_sampling(folder, parent, limited, base, rows):
    # Deleting the rest of an orbit preserves a single-deletion colouring.
    checks = []
    for case in omissions(base, True)["cases"]:
        omitted = case["omit"]
        witness = list(rows[omitted[0]])
        for i in omitted:
            witness[i] = "."
        checks.append(dict(omit=omitted, colouring="".join(witness)))
    require(len(checks) == 65, "ring omission count")
    bank = folder / "ring-omissions.json"
    jsonout(bank, dict(source=digest(parent), checks=checks))
    deck = folder / "sample.json"
    run("sample", parent, limited / "pool.json", bank, deck, "--insert", 4, "--net", 1,
        "--seed", 321604, "--attempts", 6000, "--limit", 8)
    data = read(deck)
    table = list(map(tuple, data["sites"]))
    seen = set()
    for case in data["cases"]:
        chosen = frozenset(table[i] for i in case["ids"])
        require(len(chosen) == 449 and close(chosen) == chosen, "sample geometry")
        require(len(chosen - set(base)) == 28 and chosen not in seen, "sample exchange")
        require(len(case["warm"]) == 5 and all(len(w) == 449 and set(w) <= set("0123")
                                               for w in case["warm"]), "sample initial states")
        seen.add(chosen)
    require(0 < len(seen) <= 8, "sample candidate count")
    print("PASS 65 ring witnesses and", len(seen), "distinct 5/4 proposals", flush=True)


def solve_446(graph, output):
    """Opt-in repetition of one CPU decision, retaining logs for inspection."""
    subprocess.run(
        [sys.executable, "-B", str(ROOT / "fab.py"), "test", graph, output, "--threads", "2",
         "--hard", "700", "--seconds", "720", "--seed", "111026"],
        check=True, timeout=800,
    )
    verdict = read(output / "results.jsonl")
    require(verdict["status"] == "solver-negative", "expected a completed four-colour decision")
    saved = read(output / verdict["saved"])
    require(fingerprint(saved["points"]) == fingerprint(points(graph)), "changed placement")
    colours = saved["colouring"]
    require(colours and len(colours) == 446 and set(colours) == set("01234")
            and all(colours[i] != colours[j] for i, j in edges(points(graph))), "upper witness")
    print("PASS 446-01 CPU negative and checked five-colouring", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all-pairs", action="store_true",
                        help="check all 99,235 pairs in each 446-vertex drawing independently")
    parser.add_argument("--generator", action="store_true", help="use the built FabGen on the 925-site pool")
    parser.add_argument("--solve-446", type=Path, metavar="NEW_DIRECTORY",
                        help="also run a bounded two-thread CPU search on G446-01")
    args = parser.parse_args()
    route = read(DATA / "route.json")
    with tempfile.TemporaryDirectory(prefix="Fab replay ") as tmp:
        folder = Path(tmp)
        paths = replay_moves(folder, route["steps"], args.all_pairs)
        check_family(folder, paths, args.generator)
        pools = grow_pools(folder, route["layers"])
        check_native_input(folder, route, paths, pools, args.generator)
        if args.solve_446:
            solve_446(paths["G446-01"], args.solve_446)
    print("PASS geometric replay. No lower-bound proof is claimed.")


if __name__ == "__main__":
    main()
