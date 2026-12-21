"""Run a checked partition with CaDiCaL and trim the binary LRAT fragments."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import hashlib
import itertools
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

from proof446 import sha256


def read_partition(file, digest, limit, count):
    raw = file.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Unexpected partition digest")
    paths = []
    stack = []
    for line in raw.splitlines():
        tag, *values, end = line.split()
        path = tuple(map(int, values))
        variables = set(map(abs, path))
        if (tag != b"a" or end != b"0" or len(variables) != len(path)
                or not 1 <= len(path) <= 12 or min(variables) < 1 or max(variables) > limit):
            raise ValueError("Invalid decision path")
        paths.append(path)
        # Collapse each completed pair of opposite branches to its common prefix.
        while path and stack and path[-1] > 0 and stack[-1] == path[:-1] + (-path[-1],):
            stack.pop()
            path = path[:-1]
        stack.append(path)
    if stack != [()] or len(paths) != count:
        raise ValueError("Expected one complete binary decision tree")
    return paths


def invoke(command, status, seconds, cwd):
    proc = subprocess.run(
        command, cwd=cwd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, timeout=seconds,
        creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 0,
    )
    lines = [line.strip() for line in proc.stdout.splitlines() if line.startswith(b"s ")]
    if proc.returncode != 20 or lines != [status]:
        raise RuntimeError(f"{command[0]} exit {proc.returncode}. {proc.stdout[-500:]!r}")


def case_formula(path, body, variables, clauses):
    header = f"p cnf {variables} {clauses + len(path)}\n".encode()
    units = b"".join(f"{lit} 0\n".encode() for lit in path)
    return header + body + units


def solve(index, path, body, out, solver, checker, seconds, variables, clauses, options):
    start = time.monotonic()
    name = f"case-{index:04d}"
    formula = case_formula(path, body, variables, clauses)
    fragment = out / (name + ".lrat")
    with tempfile.TemporaryDirectory(dir=out, prefix=name + "-") as tmp:
        folder = Path(tmp)
        source = folder / "case.cnf"
        source.write_bytes(formula)
        if fragment.exists():
            # A worker can finish between the last log entry and an interrupt.
            # Check that unlogged proof directly before adopting it.
            before = sha256(fragment)
            invoke([checker, "--forward", "case.cnf", fragment], b"s VERIFIED", seconds, folder)
            if sha256(fragment) != before:
                raise ValueError(f"Changed fragment for {name}")
        else:
            invoke([solver, *options, "--lrat=true", "--binary=true",
                    "case.cnf", "full.lrat"], b"s UNSATISFIABLE", seconds, folder)
            invoke([checker, "case.cnf", "full.lrat", "trimmed.lrat"], b"s VERIFIED", seconds, folder)
            (folder / "trimmed.lrat").rename(fragment)
        if source.read_bytes() != formula:
            raise ValueError(f"Changed input for {name}")
    return dict(case=index, seconds=round(time.monotonic() - start, 3),
                cnf=hashlib.sha256(formula).hexdigest(), lrat=sha256(fragment),
                size=fragment.stat().st_size)


def checked_cases(out, paths, body, variables, clauses):
    """Reconstruct the inputs before trusting a previous worker's receipts."""
    done = set()
    with (out / "cases.jsonl").open(encoding="ascii") as log:
        for line in log:
            if not line.endswith("\n"):
                raise ValueError("Incomplete final case receipt")
            row = json.loads(line)
            i = row["case"]
            if type(i) is not int or not 1 <= i <= len(paths) or i in done:
                raise ValueError(f"Invalid or repeated case {i}")
            formula = case_formula(paths[i-1], body, variables, clauses)
            fragment = out / "fragments" / f"case-{i:04d}.lrat"
            if (hashlib.sha256(formula).hexdigest() != row["cnf"]
                    or fragment.stat().st_size != row["size"] or sha256(fragment) != row["lrat"]):
                raise ValueError(f"Case {i} differs from its receipt")
            done.add(i)
    return done


def run_cases(items, jobs, run):
    """Keep at most one active case per worker. Stop submitting on error."""
    items = iter(items)
    with ThreadPoolExecutor(jobs) as pool:
        pending = {pool.submit(run, item) for item in itertools.islice(items, jobs)}
        while pending:
            finished, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in finished:
                yield future.result()
            pending.update(pool.submit(run, item) for item in itertools.islice(items, len(finished)))


def generate(description, cases, case_hash, paths, prepare, options):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("out", type=Path, help="output directory (new unless resuming)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true", help="verify and continue an interrupted run")
    mode.add_argument("--prepare-only", action="store_true",
                        help="write and check the formula without running external tools")
    parser.add_argument("--cadical", type=Path, help="CaDiCaL executable")
    parser.add_argument("--checker", type=Path, help="binary lrat-trim")
    parser.add_argument("--jobs", type=int, default=1, help="concurrent cases (default 1)")
    parser.add_argument("--seconds", type=int, default=300, help="per external process")
    args = parser.parse_args()
    if args.jobs < 1 or args.seconds < 1:
        parser.error("Use positive worker and time limits")
    out = args.out.resolve()
    if args.prepare_only:
        prepare(out)
        print("Formula checked. No proof requested.")
        return
    if not args.cadical or not args.checker:
        parser.error("Supply --cadical and --checker or use --prepare-only")
    solver = args.cadical.resolve(strict=True)
    checker = args.checker.resolve(strict=True)
    binaries = sha256(solver), sha256(checker)
    start = time.monotonic()
    if args.resume:
        if (out / "split.json").exists() or (out / "four.lrat").exists():
            parser.error("Run already completed or joined")
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            fresh = Path(tmp) / "check"
            prepare(fresh)
            if sha256(fresh / "four.cnf") != sha256(out / "four.cnf"):
                parser.error("Saved formula differs from the reconstructed formula")
    else:
        prepare(out)
    formula = (out / "four.cnf").read_bytes()
    header, body = formula.split(b"\n", 1)
    kind, fmt, n, m = header.split()
    variables, clauses = int(n), int(m)
    if kind != b"p" or fmt != b"cnf" or variables < 1 or clauses != body.count(b"\n"):
        raise ValueError("Unexpected DIMACS header")
    fragments = out / "fragments"
    inputs = dict(partition=case_hash, cnf=hashlib.sha256(formula).hexdigest(),
                  cadical=binaries[0], checker=binaries[1], options=options)
    record = out / "case-inputs.json"
    if args.resume:
        if json.loads(record.read_text(encoding="ascii")) != inputs:
            parser.error("Resume requires the original partition, formula, tools and options")
    else:
        fragments.mkdir()
        shutil.copyfile(cases, out / "cases.icnf")
        record.write_text(json.dumps(inputs, indent=2) + "\n", encoding="ascii")
    if sha256(out / "cases.icnf") != case_hash:
        raise ValueError("Unexpected partition")
    done = checked_cases(out, paths, body, variables, clauses) if args.resume else set()

    def run(item):
        index, path = item
        return solve(index, path, body, fragments, solver, checker, args.seconds,
                     variables, clauses, options)

    count = len(done)
    print(f"Checked {count} previous cases. Starting {args.jobs} workers for {len(paths)-count} cases.", flush=True)
    todo = ((i, path) for i, path in enumerate(paths, 1) if i not in done)
    mode = "a" if args.resume else "x"
    with (out / "cases.jsonl").open(mode, encoding="ascii", newline="\n") as log:
        for row in run_cases(todo, args.jobs, run):
            print(json.dumps(row), file=log, flush=True)
            count += 1
            if count % 100 == 0 or count == len(paths):
                print(count, "cases in", round(time.monotonic() - start, 1), "s", flush=True)
    if count != len(paths) or sha256(out / "four.cnf") != inputs["cnf"] or sha256(out / "cases.icnf") != case_hash:
        raise ValueError("Incomplete partition or changed input")
    if binaries != (sha256(solver), sha256(checker)):
        raise ValueError("External program changed during the run")
    summary = dict(cases=len(paths), partition=case_hash, cnf=sha256(out / "four.cnf"),
                   cadical=binaries[0], checker=binaries[1], jobs=args.jobs,
                   reused=len(done), seconds=round(time.monotonic() - start, 2))
    (out / "split.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="ascii")
    print("Fragments ready. Join them and check the combined proof on the unsplit CNF.")
