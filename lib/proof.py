"""Independently test four-colour impossibility from exact geometry and a checked upper witness."""

import argparse
import json
import os
import subprocess
from itertools import combinations
from pathlib import Path

from core import PROJECT, digest, exact_edges, jsonout, points, writelines


def cnf(E, k, out, n=None):
    if Path(out).exists():
        raise FileExistsError(out)
    if n is None:
        n = max(max(e) for e in E) + 1
    if n <= 0 or any(not (0 <= a < n and 0 <= b < n) or a == b for a, b in E):
        raise ValueError("Expected a nonempty simple graph with zero-based vertex IDs")
    nb = [set() for i in range(n)]
    for a, b in E:
        nb[a].add(b)
        nb[b].add(a)
    triangle = max(
        ((i, j, t) for i, j in E for t in nb[i] & nb[j] if i < j < t),
        key=lambda tri: sum(len(nb[u]) for u in tri),
        default=(),
    )

    def var(u, c):
        return k * u + c + 1

    clauses = []
    for u in range(n):
        clauses.append([var(u, c) for c in range(k)])
        clauses.extend((-var(u, a), -var(u, b)) for a, b in combinations(range(k), 2))
    for i, j in E:
        clauses.extend((-var(i, c), -var(j, c)) for c in range(k))
    for c, u in enumerate(triangle[:k]):
        clauses.append([var(u, c)])
    writelines(
        out,
        ["p cnf %d %d" % (n * k, len(clauses))] + [" ".join(map(str, c)) + " 0" for c in clauses],
    )
    print(n, len(E), k, triangle, len(clauses))


def external(key, name):
    default = PROJECT / "bin" / "external" / (name + (".exe" if os.name == "nt" else ""))
    return Path(os.environ.get(key, default)).resolve()


CADICAL = external("FAB_CADICAL", "cadical")
CHECKER = external("FAB_LRAT_CHECKER", "lrat-trim-binary")


def graph(path):
    sites = points(path)
    witness = json.loads(path.read_text(encoding="utf-8-sig"))["colouring"]
    pairs = exact_edges(sites)
    if (
        not isinstance(witness, str)
        or len(witness) != len(sites)
        or not set(witness) <= set("01234")
        or any(witness[i] == witness[j] for i, j in pairs)
    ):
        raise ValueError("Invalid upper witness")
    sidecar = path.with_suffix(".edges")
    if sidecar.exists():
        recorded = set()
        for number, line in enumerate(sidecar.read_text(encoding="utf-8-sig").splitlines(), 1):
            fields = line.partition("#")[0].split()
            if not fields:
                continue
            if len(fields) != 2 or not all(f.isascii() and f.isdecimal() for f in fields):
                raise ValueError(f"Invalid edge at {sidecar.name} line {number}")
            a, b = sorted(map(int, fields))
            if not a < b < len(sites) or (a, b) in recorded:
                raise ValueError(f"Invalid or repeated edge at {sidecar.name} line {number}")
            recorded.add((a, b))
        if set(pairs) != recorded:
            raise ValueError("Sidecar differs from exact unit edges")
    return len(sites), pairs, len(set(witness))


def execute(command, log, timeout, expected):
    with log.open("xb") as stream:
        proc = subprocess.run(
            command,
            stdin=subprocess.DEVNULL,
            stdout=stream,
            stderr=subprocess.STDOUT,
            timeout=timeout,
            creationflags=0x08004000 if os.name == "nt" else 0,
        )
    with log.open("rb") as stream:
        statuses = [line.strip() for line in stream if line.startswith(b"s ")]
    if proc.returncode != 20 or statuses != [expected]:
        raise RuntimeError(f"No verified lower bound. See {log} (exit {proc.returncode})")


def proof(formula, out, cadical, checker, seconds):
    lrat = out / "four.lrat"
    if lrat.exists():
        raise FileExistsError(lrat)
    original = digest(formula)
    solver_hash, checker_hash = digest(cadical), digest(checker)
    execute(
        [cadical, "--unsat", "--lrat=true", "--binary=true", formula, lrat],
        out / "solve.log",
        seconds,
        b"s UNSATISFIABLE",
    )
    if not lrat.stat().st_size:
        raise RuntimeError("Empty LRAT")
    proof_hash = digest(lrat)
    # Forward verification lets lrat-trim release deleted clauses during parsing.
    execute([checker, "--forward", formula, lrat], out / "check.log", seconds, b"s VERIFIED")
    if digest(lrat) != proof_hash:
        raise RuntimeError("Proof changed during checking")
    if digest(formula) != original:
        raise RuntimeError("Formula changed during checking")
    if (digest(cadical), digest(checker)) != (solver_hash, checker_hash):
        raise RuntimeError("Executable changed during checking")
    return {
        "cnf": original,
        "lrat": proof_hash,
        "cadical": solver_hash,
        "checker": checker_hash,
        "verified": True,
    }


def add_arguments(parser):
    parser.add_argument("input", type=Path, help="drawing with a checked five-colouring")
    parser.add_argument("out", type=Path, help="new proof directory")
    parser.add_argument("--cadical", type=Path, default=CADICAL, help="CaDiCaL executable")
    parser.add_argument("--checker", type=Path, default=CHECKER, help="binary LRAT checker")
    parser.add_argument("--seconds", type=int, default=60, help="Limit per executable")
    parser.add_argument(
        "--prepare-only", action="store_true", help="Produce CNF without running a solver"
    )


def certify(args):
    if not args.prepare_only:
        for exe in (args.cadical, args.checker):
            if not exe.is_file():
                raise ValueError(f"Missing {exe}. Supply the executable path or use --prepare-only")
    source = digest(args.input)
    n, pairs, upper = graph(args.input)
    if digest(args.input) != source:
        raise ValueError("Input changed during validation")
    if upper < 5:
        raise ValueError("Already colourable with four or fewer colours")
    args.out.mkdir(parents=True, exist_ok=False)
    formula = args.out / "four.cnf"
    cnf(pairs, 4, formula, n=n)
    record = dict(source=source, vertices=n, edges=len(pairs), upper=upper, cnf=digest(formula))
    jsonout(args.out / "geometry.json", record)
    if not args.prepare_only:
        try:
            record.update(proof(formula, args.out, args.cadical.resolve(), args.checker.resolve(), args.seconds))
        except (subprocess.TimeoutExpired, RuntimeError) as exc:
            raise SystemExit(f"Inconclusive for a five-colour claim. {exc}")
        jsonout(args.out / "verified.json", record)
        print("Four-colour CNF verified UNSAT. Exact geometry and five-colouring checked.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    args = parser.parse_args()
    if args.seconds <= 0:
        parser.error("Use a positive deadline")
    certify(args)
