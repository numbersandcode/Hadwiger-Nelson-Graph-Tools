"""Compare bounded CPU decisions with exhaustive colouring of small graphs."""

import io
import json
import itertools
import random
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "lib"))

from core import close, digest, edges, jsonout, plus, points, turn, wait_for_solver
from geometry import expand, read, wide_directions
from collections import Counter
from shards import audit
import core
from multiswap import extendable, weighted
from series import check_result, guard, solve
from walk import batch, collect, five, validate_deck
from proof import cnf, execute, graph, proof
from proof446 import DRAWING, check_drawing, check_formula, independent_unit
from split446 import partition
import proof440
import split440
from replay import check_deletions
from proof_cases import checked_cases, read_partition, run_cases


def brute_force(n, pairs):
    # Fix the first colour by symmetry. This needs at most 4^7 assignments.
    for tail in itertools.product(range(4), repeat=n - 1):
        assignment = (0,) + tail
        if all(assignment[u] != assignment[v] for u, v in pairs):
            return True
    return False


def graphs():
    yield 5, []
    yield 7, list(itertools.combinations([0, 2, 3, 5, 6], 2))
    yield 6, list(itertools.combinations(range(4), 2)) + [(1, 5)]
    # The join of a five-cycle with K2 needs five colours, even without a K5.
    cycle = [(i, (i + 1) % 5) for i in range(5)]
    join = cycle + [(i, j) for i in range(5) for j in (5, 6)]
    yield 7, join
    yield 7, join + [(5, 6)]
    rng = random.Random(1009)
    for density in (0.35, 0.55, 0.75, 0.9):
        yield 8, [e for e in itertools.combinations(range(8), 2) if rng.random() < density]


class Checks(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix="Fab decisions ")
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)

    def test_warm_starts(self):
        for backend in ("dfs", "race", "cdcl", "cnc"):
            with self.subTest(backend=backend):
                case = dict(name="warm", n=5, edges=list(itertools.combinations((0, 1, 3, 4), 2)),
                            warm=["32110", "00000"])
                result = solve(self.folder, case, backend, 4, 1, 61, warm=True, shuffle=True)
                self.assertEqual(result["status"], "four")
                self.assertEqual(result["isolates"], 1)
                row = result["colouring"]
                self.assertTrue(all(row[a] != row[b] for a, b in case["edges"]))
                perm = list(range(4))
                random.Random(61).shuffle(perm)
                seed = (self.folder / "w0.txt").read_text().strip()
                self.assertEqual("".join(seed[i] for i in perm), "3210")

    def test_sidecar(self):
        path = self.folder / "graph.json"
        points = [[7 * i] + [0] * 11 for i in range(4)]
        jsonout(path, dict(points=points, colouring="0123"))
        expected = graph(path)
        sidecar = path.with_suffix(".edges")
        sidecar.write_text("# graph\n\n2 3\n 1 0  # reverse\n1 2\n")
        self.assertEqual(graph(path), expected)
        for bad in ("", "0 0", "0 1\n1 0", "0 4", "1 -1", "1 2 3", "1 2\n0 1\n2 3\n0 1", "1 2\n0 1\n0 3"):
            sidecar.write_text(bad)
            with self.assertRaises(ValueError):
                graph(path)

    def test_residues_and_growth(self):
        # Widely separated pairs and an axis-aligned row crossing the origin.
        rng = random.Random(23)
        steps = [tuple(7 * c for c in core.power(i)) for i in range(21)]
        sites = []
        for i in range(540):
            point = tuple(rng.randint(-100000, 100000) for _ in range(12))
            sites.extend((point, plus(point, steps[i % len(steps)])))
        sites.extend(tuple(7 * i if j == 0 else 0 for j in range(12)) for i in range(-30, 30))
        for prime, z in [(core._P, core._ZP), (core._Q, core._ZQ)]:
            self.assertEqual(pow(z, 21, prime), 1)
            self.assertNotIn(1, (pow(z, 7, prime), pow(z, 3, prime)))
        # A non-unit displacement passing both modular filters.
        sites.append(plus(sites[0], (7 + core._P * core._Q,) + (0,) * 11))
        found = edges(sites)
        self.assertNotIn((0, len(sites) - 1), found)
        self.assertGreaterEqual(len(found), 599)
        sample = sites[:75] + sites[-35:]
        expected = [(j, i) for i, a in enumerate(sample) for j in range(i) if independent_unit(a, sample[j])]
        result = edges(sample)
        self.assertEqual(result, expected)
        result.clear()
        self.assertEqual(edges(sample), expected)
        self.assertEqual(edges([list(row) for row in sample]), expected)
        for base in ([], sites, [core.minus(steps[0], v) for v in steps]):
            translations = Counter(plus(p, step) for p in set(base) for step in steps)
            expected = set(base) | {p for p, n in translations.items() if n >= 4}
            self.assertEqual(expand(base, steps), expected)

    def test_shard_audit(self):
        base = dict(format="fabshard-v1", graph_sig="f" * 16, manifest_hash="e" * 16, total_jobs=7,
                    status="SHARD_UNSAT", stopped_early=False, shard_total=3, mode="modulo")
        a = dict(base, slice_lo=0, slice_hi=0, assigned_jobs=3, closed_jobs=3)
        b = dict(base, slice_lo=1, slice_hi=2, assigned_jobs=4, closed_jobs=4)

        def check(*rows):
            paths = []
            for i, row in enumerate(rows):
                path = self.folder / f"worker{i}.json"
                path.write_text(json.dumps(row))
                paths.append(path)
            return audit(paths)

        self.assertEqual(check(b, a)["total_jobs"], 7)
        left = dict(a, mode="range", range_begin=0, range_end=3)
        right = dict(b, mode="range", range_begin=3, range_end=7)
        self.assertEqual(check(right, left)["total_jobs"], 7)
        for rows in [(a,), (b,), (a, a, b), (left, b), (left, dict(right, range_begin=2)),
                     (a, dict(b, status="TIMEOUT")), (a, dict(b, stopped_early=True)),
                     (a, dict(b, manifest_hash="a" * 16)), (a, dict(b, graph_sig="0" * 16)),
                     (a, dict(b, total_jobs=8)), (a, dict(b, assigned_jobs=3)),
                     (a, dict(b, closed_jobs=True)), (a, dict(b, slice_hi=3))]:
            with self.assertRaises(ValueError):
                check(*rows)

    def test_cpu_engines(self):
        for i, (n, pairs) in enumerate(graphs()):
            colourable = brute_force(n, pairs)
            for engine in ("dfs", "race", "cdcl", "cnc"):
                with self.subTest(case=i, engine=engine):
                    graph = dict(name=f"case{i}", n=n, edges=pairs)
                    result = solve(self.folder, graph, engine, 4, 1, 157 + i, shuffle=True)
                    self.assertEqual(result["status"], "four" if colourable else "solver-negative")
                    if colourable:
                        w = result["colouring"]
                        self.assertEqual(len(w), n)
                        self.assertTrue(set(w) <= set("0123"))
                        self.assertTrue(all(w[a] != w[b] for a, b in pairs))

    def test_solver_output(self):
        path = self.folder / "solver.log"

        def parse(text, code, gpu=False):
            path.write_text(text)
            return check_result(path, dict(n=3, code=code, seed=7), [(0, 1)], [2, 0, 1], gpu)

        for status, code, gpu in [("TIMEOUT", 124, False), ("UNKNOWN", 0, True), ("STOPPED", 0, True)]:
            message = f"RESULT {status} n=3 m=1 k=4"
            self.assertEqual(parse(message, code, gpu)["status"], "unresolved")
        positive = "RESULT COLOURABLE n=3 m=1 k=4\nCOLOURING "
        self.assertEqual(parse(positive + "012", 10)["colouring"], "201")
        negative = "RESULT NOT_COLOURABLE n=3 m=1 k=4"
        self.assertEqual(parse(negative + " backend=cpu-root", 20, True)["status"], "unresolved")
        for message, code, gpu in [
            (negative, 20, True), (negative, 0, False), (negative.replace("n=3", "n=4"), 20, False),
            (negative.replace("m=1", "m=2"), 20, False), (negative.replace("k=4", "k=5"), 20, False),
            (positive + "010", 10, False), (positive + "01", 10, True), (positive + "014", 10, False),
            (positive + "012", 2, False), (positive + "012\nCOLOURING 012", 10, False),
            (negative + "\nRESULT TIMEOUT n=3 m=1 k=4", 20, False),
            (negative + "\nCOLOURING 012", 20, False), ("COLOURING 012", 10, False),
            ("ERROR", 2, False),
        ]:
            with self.subTest(text=message, code=code, gpu=gpu), self.assertRaises(RuntimeError):
                parse(message, code, gpu)
        self.assertFalse(list(self.folder.glob("negative*")))

    def test_pending_and_deduplication(self):
        from argparse import Namespace

        path = self.folder / "cases.json"
        table = [[i * 7] + [0] * 11 for i in range(3)]
        cases = [dict(name="a", ids=[0, 1], edges=[]), dict(name="b", ids=[1, 0]),
                 dict(name="c", ids=[1, 2])]
        jsonout(path, dict(sites=table, cases=cases))
        # A heat pause preserves the entire unexamined suffix, including duplicates.
        for status, backend, count in [("unresolved", "dfs", 1), ("heat pause", "gpu_racer", 3)]:
            out = self.folder / backend
            args = Namespace(input=str(path), out=str(out), seed=1, rest=0, hard=2, seconds=30,
                             backend=backend, threads=1, iterations=100)
            with patch("walk.require_binary", return_value=path), patch("walk.solve") as mock:
                mock.side_effect = [dict(status=status), dict(status="four", colouring="01")]
                batch(args)
                self.assertEqual(mock.call_args_list[0].args[1]["edges"], [(0, 1)])
            pending = read(out / "pending.json")["cases"]
            self.assertEqual(len(pending), count)
            self.assertEqual(pending[0]["name"], "a")
            self.assertFalse(list((out / "parents").iterdir()))
            self.assertFalse(list((out / "pending-upper").iterdir()))

    def test_interrupted_batch(self):
        from argparse import Namespace

        source = self.folder / "input.json"
        table = [[7 * i] + [0] * 11 for i in range(4)]
        cases = [dict(name=str(i), ids=[v for v in range(4) if v != i], omit=[i]) for i in range(4)]
        jsonout(source, dict(sites=table, cases=cases, omissions=True, parent="line", source="example"))
        for error in (RuntimeError("solver failed"), KeyboardInterrupt()):
            out = self.folder / type(error).__name__
            args = Namespace(input=str(source), out=str(out), backend="dfs", seed=0, seconds=15,
                             threads=1, hard=2, iterations=10)
            with patch("walk.require_binary", return_value=source), patch("walk.solve") as mock:
                mock.side_effect = [dict(status="four", colouring="010"), dict(status="unresolved"), error]
                with self.assertRaises(type(error)):
                    batch(args)
            self.assertEqual(read(out / "pending.json")["cases"], cases[1:])
            self.assertEqual(read(out / "holes.json")["checks"], [dict(omit=[0], colouring=".010")])
            self.assertEqual(len((out / "results.jsonl").read_text().splitlines()), 2)

    def test_weighted_draw_width(self):
        rng = Mock()
        rng.choices.side_effect = [[0, 0, 1, 2, 3], [0, 0, 1, 2, 3, 4], [5]]
        pool, weights = list(range(6)), [1] * 6
        self.assertEqual(weighted(rng, pool, weights, 5), (0, 1, 2, 3))
        self.assertEqual(weighted(rng, pool, weights, 6), tuple(pool))
        self.assertEqual([c.kwargs["k"] for c in rng.choices.call_args_list], [5, 6, 1])

    def test_guards(self):
        child = Mock()
        child.wait.side_effect = [subprocess.TimeoutExpired("solver", 3),
                                  subprocess.TimeoutExpired("solver", 6), -1]
        self.assertFalse(wait_for_solver(child, 3))
        child.terminate.assert_called_once()
        child.kill.assert_called_once()
        self.assertEqual(child.wait.call_count, 3)
        with patch("series.subprocess.check_output") as query:
            query.side_effect = [b"40\n55", b"78", b"N/A", b"nan", FileNotFoundError(),
                                 subprocess.TimeoutExpired("monitor", 8)]
            self.assertTrue(guard())
            for _ in range(5):
                self.assertFalse(guard())

    def test_deck_validation(self):
        table = [[i * 7] + [0] * 11 for i in range(3)]
        good = dict(name="first", ids=[0, 1])
        for case in [dict(good, ids=x) for x in ([], [True], [0, 0], [3], [-1], "01")] + [
            None, {}, dict(good, warm=["012"]), dict(good, warm=["0."]), dict(good, warm="01")
        ]:
            with self.subTest(case=case), self.assertRaises(ValueError):
                validate_deck(dict(sites=table, cases=[good, case]))
        with self.assertRaisesRegex(ValueError, "bad omission"):
            validate_deck(dict(sites=table, cases=[dict(good, omit=[0])], omissions=True,
                               parent="parent", source="parent hash"))
        self.assertEqual(five(self.folder, table, [], 1, 1, 3, negative=False), "000")

    def test_collect_checks_coordinate_table(self):
        # Translation can leave the entire native graph file unchanged.
        folder = self.folder
        table = folder / "pool.json"
        native = folder / "pool.fgu"
        native.write_text("same adjacency")
        jsonout(table, [[0] * 12])
        jsonout(folder / "run.json", dict(input=digest(native), sites=digest(table)))
        table.write_text("[[7,0,0,0,0,0,0,0,0,0,0,0]]")
        jsonout(folder / "pool-meta.json", dict(fgu=digest(native), sites=digest(table)))
        with self.assertRaisesRegex(ValueError, "generation and pool differ"):
            collect(folder, folder, folder / "deck.json")

    def test_cnf_truth_table(self):
        # Enumerate all Boolean assignments on three vertices for two colours.
        for i, pairs in enumerate([[(0, 1), (1, 2)], [(0, 1), (1, 2), (0, 2)], []]):
            path = self.folder / f"formula{i}"
            cnf(pairs, 2, path, 3)
            head, *rows = path.read_text().splitlines()
            self.assertEqual(head, f"p cnf 6 {len(rows)}")
            clauses = [list(map(int, row.split())) for row in rows]
            self.assertTrue(all(row[-1] == 0 for row in clauses))
            for assignment in itertools.product([False, True], repeat=6):
                valid = all(any(assignment[abs(x) - 1] == (x > 0) for x in row[:-1])
                            for row in clauses)
                proper = all(assignment[2*v] != assignment[2*v+1] for v in range(3))
                proper &= all(assignment[2*u] != assignment[2*v] for u, v in pairs)
                self.assertEqual(valid, proper)

    def test_all_four_vertex_graphs(self):
        # Pinning a triangle may remove assignments but must preserve existence.
        possible = list(itertools.combinations(range(4), 2))
        for k in (2, 3, 4):
            for mask in range(1 << len(possible)):
                pairs = [edge for bit, edge in enumerate(possible) if mask & (1 << bit)]
                path = self.folder / f"{k}-{mask}.cnf"
                with redirect_stdout(io.StringIO()):
                    cnf(pairs, k, path, 4)
                clauses = [list(map(int, row.split()[:-1])) for row in path.read_text().splitlines()[1:]]
                direct = encoded = False
                for colours in itertools.product(range(k), repeat=4):
                    proper = all(colours[u] != colours[v] for u, v in pairs)
                    direct |= proper
                    chosen = {v*k + c + 1 for v, c in enumerate(colours)}
                    if all(any((x > 0) == (abs(x) in chosen) for x in row) for row in clauses):
                        self.assertTrue(proper)
                        encoded = True
                self.assertEqual(encoded, direct, (k, mask))

    def test_distance_invariance(self):
        rng = random.Random(75)
        sites = rng.sample(points(ROOT / "examples/galan640.json"), 65)
        sites += [(0,) * 12] + rng.sample(sorted(wide_directions()), 80)
        sites.extend(tuple(rng.randint(-500, 500) for _ in range(12)) for _ in range(55))
        # Unit-length residues modulo 337 that are longer than one in the plane.
        sites.extend((337*t + 7,) + (0,) * 11 for t in (1, 2, 3))
        sites = list(dict.fromkeys(sites))
        expected = {(i, j) for i, j in itertools.combinations(range(len(sites)), 2)
                    if independent_unit(sites[i], sites[j])}
        self.assertEqual(set(edges(sites)), expected)
        offset = (1, -2, 3, -5, 8, 13, -21, 34, 55, 89, 144, -233)
        for _ in range(7):
            sites = [turn(site) for site in sites]
            self.assertEqual(set(edges([plus(site, offset) for site in sites])), expected)

    def test_certificate_inputs(self):
        pairs = check_drawing()
        formula = self.folder / "four.cnf"
        with redirect_stdout(io.StringIO()):
            cnf(edges(points(DRAWING)), 4, formula, n=446)
        raw = formula.read_bytes()
        check_formula(raw, pairs)
        for changed in (raw[:-1], raw.replace(b"451 0\n", b"452 0\n"),
                        raw.replace(b"1 2 3 4 0\n", b"1 2 3 3 0\n"),
                        raw.replace(b"-1 -3 0\n", b"-1 -4 0\n")):
            with self.assertRaises(ValueError):
                check_formula(changed, pairs)
        paths = partition()
        # Each path fixes distinct variables. Their fractions of the Boolean
        # space must sum to one, in addition to the tree check in partition().
        self.assertEqual(sum(1 << (12 - len(p)) for p in paths), 1 << 12)

    def test_case_recovery(self):
        # A failed case must leave the rest of a single-worker queue untouched.
        started = []

        def work(i):
            started.append(i)
            if i == 2:
                raise RuntimeError("incomplete case")
            return i

        with self.assertRaises(RuntimeError):
            list(run_cases(range(500), 1, work))
        self.assertEqual(started, [0, 1, 2])
        self.assertEqual(sorted(run_cases(range(17), 2, int)), list(range(17)))

        folder = self.folder
        (folder / "fragments").mkdir()
        fragment = folder / "fragments" / "case-0002.lrat"
        fragment.write_bytes(b"test")
        formula = folder / "test.cnf"
        formula.write_bytes(b"p cnf 1 2\n1 0\n1 0\n")
        row = dict(case=2, size=4, lrat=digest(fragment), cnf=digest(formula))
        log = folder / "cases.jsonl"
        line = json.dumps(row) + "\n"
        log.write_text(line)

        def recover():
            return checked_cases(folder, [(-1,), (1,)], b"1 0\n", 1, 1)

        self.assertEqual(recover(), {2})
        for bad in (line + line, line.rstrip(), json.dumps(dict(row, cnf="wrong")) + "\n"):
            log.write_text(bad)
            with self.assertRaises(ValueError):
                recover()
        log.write_text(line)
        fragment.write_bytes(b"edit")
        with self.assertRaises(ValueError):
            recover()

    def test_g440_certificate_inputs(self):
        directory = self.folder / "paper"
        split440.prepare(directory)
        formula = directory / "four.cnf"
        self.assertEqual(digest(formula), proof440.CNF_SHA256)
        raw = formula.read_bytes()
        self.assertEqual(raw.splitlines()[0], b"p cnf 1760 8839")
        self.assertEqual(len(raw.splitlines()), 8840)
        self.assertEqual(raw.splitlines()[-3:], [b"453 0", b"1074 0", b"1391 0"])
        pairs = edges(points(split440.INPUT))
        self.assertEqual(len(check_deletions("G440", 440, pairs)), 440)
        for altered in (raw.replace(b"1391 0\n", b"1387 0\n"), raw[:-1],
                        raw.replace(b"1 2 3 4 0\n", b"1 1 3 4 0\n")):
            with self.assertRaises(ValueError):
                proof440.check_formula(altered, pairs)
        with self.assertRaises(FileExistsError):
            split440.prepare(directory)
        paths = split440.partition()
        self.assertEqual(sum(1 << (12 - len(p)) for p in paths), 1 << 12)

    def test_partition_validation(self):
        f = self.folder / "short.icnf"
        f.write_bytes(b"a -1 0\na 1 -2 0\na 1 2 0\n")
        self.assertEqual(read_partition(f, digest(f), 2, 3), [(-1,), (1, -2), (1, 2)])
        with self.assertRaises(ValueError):
            read_partition(f, "wrong", 2, 3)
        for invalid in (b"a -1 0\na 1 -2 0\n", b"a -1 0\na -1 0\n",
                        b"a -3 0\na 3 0\n", b"a -1 0\na 1 -1 0\na 1 1 0\n",
                        b"a 1 0\na -1 0\n", b"a 0\n"):
            f.write_bytes(invalid)
            with self.assertRaises(ValueError):
                read_partition(f, digest(f), 2, len(invalid.splitlines()))

    def test_proof_protocol(self):
        # Exercise the external program contract without relying on a SAT installation.
        with patch("proof.subprocess.run") as invoke:
            for i, (code, message) in enumerate([
                (20, b"s VERIFIED\n"), (0, b"s VERIFIED\n"),
                (20, b"s INVALID\n"), (20, b"s VERIFIED\ns INVALID\n"),
            ]):
                def response(*args, **kwargs):
                    kwargs["stdout"].write(message)
                    return Mock(returncode=code)
                invoke.side_effect = response
                log = self.folder / f"log{i}"
                if i == 0:
                    execute(["checker"], log, 1, b"s VERIFIED")
                else:
                    with self.assertRaises(RuntimeError):
                        execute(["checker"], log, 1, b"s VERIFIED")
        for target in ("proof", "formula", "executable", "empty", "none"):
            out = self.folder / target
            out.mkdir()
            formula, solver, checker = [out / name for name in ("cnf", "solver", "checker")]
            for path in (formula, solver, checker):
                path.write_bytes(b"original")

            def simulate(cmd, log, timeout, expected):
                if cmd[0] == solver:
                    cmd[-1].write_bytes(b"" if target == "empty" else b"proof data")
                elif target != "none":
                    {"proof": cmd[-1], "formula": formula, "executable": solver}[target].write_bytes(b"changed")

            with patch("proof.execute", side_effect=simulate):
                if target == "none":
                    self.assertTrue(proof(formula, out, solver, checker, 10)["verified"])
                else:
                    with self.assertRaises(RuntimeError):
                        proof(formula, out, solver, checker, 10)

    def test_extension_filter(self):
        # Both new vertices have only colour 3 available. An edge prevents extension.
        neighbours = [[0, 1, 2], [0, 1, 2]]
        self.assertFalse(extendable("0123", set(), neighbours, [[1], [0]]))
        self.assertTrue(extendable("0123", {2}, neighbours, [[1], [0]]))
        self.assertFalse(extendable("0123", set(), [[0, 1, 2, 3]], [[]]))

    def test_coordinate_formats(self):
        path = self.folder / "drawing"
        zero = (0,) * 12
        step = (7,) + (0,) * 11
        path.write_text("K21 42 12 49 2\n" + "0 " * 12 + "\n49 " + "0 " * 11 + "\n")
        self.assertEqual(points(path), [zero, step])
        for key in ("points", "points_7x", "G449_points_7x", "exact_coordinates", "vertices"):
            target = self.folder / key
            rows = [zero, step]
            jsonout(target, {key: [dict(exact7=s) for s in rows] if key == "vertices" else rows})
            self.assertEqual(points(target), rows)
        self.assertEqual(len(close([step])), 7)
        rotated = step
        for _ in range(7):
            rotated = turn(rotated)
        self.assertEqual(rotated, step)
        # A modular false positive must still fail the integer norm check.
        self.assertEqual(edges([zero, step, (344,) + (0,) * 11]), [(0, 1)])
        for bad in ["[]", "[1]", "[[1,2]]", "K21 42 12 49 1\n1 " + "0 " * 11]:
            path.write_text(bad)
            with self.assertRaises(ValueError):
                points(path)


if __name__ == "__main__":
    unittest.main(verbosity=2)
