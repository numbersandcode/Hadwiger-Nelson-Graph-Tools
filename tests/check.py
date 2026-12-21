"""One compiler-independent check of the installed native and Python commands."""

import argparse
import itertools
import json
import platform
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "lib"))
from core import digest, edges, points, require_binary
from geometry import read, require, wide_directions
from series import guard, solve
from walk import five


def check_native_bank(folder):
    """Read a JSONL bank against a four-vertex universe, including escaped digits."""
    for number, (payload, code) in enumerate([
        (r'{"word":"01\u00300"}' + '\n' + r'{"col":"1011"}', 0),
        (r'{"digits":"0000"}', 2),
        (r'{"coloring":"01\u00xx0"}', 2),
    ]):
        path = folder / f"bank{number}.jsonl"
        path.write_text(payload + "\n")
        output = folder / f"native{number}"
        output.mkdir()
        result = subprocess.run(
            [require_binary("fabgen_v5_3_1"), folder / "withholes/pool.fgu",
             f"--out={output}", f"--word-oracle={path}", "--threads=1",
             "--solve-only", "--hard=2", "--gpu=off", "--priority=belownormal"],
            timeout=15, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        require(result.returncode == code, f"native bank {number} {result.stdout[-450:]}")
        if code == 0:
            row = (output / "start.col").read_text().strip()
            require(len(row) == 4 and row[0] != row[1] and row[1] != row[2], "native witness")
        else:
            require("--word-oracle" in result.stdout, "unexpected native rejection")
    print("PASS native word banks, escaped digits and inconsistent rows", flush=True)


def check_starting_graphs(folder, run):
    """Both real starts must reach FabGen, with the omission bank on G440 alone."""
    data = ROOT / "tests/data"
    a, b = data / "G440.json", data / "G446-01.json"
    inputs = folder / "inputs"
    inputs.mkdir()
    (inputs / "second graph.json").write_bytes(b.read_bytes())
    (inputs / "repeat.json").write_text(json.dumps(points(a)[::-1]))
    (inputs / "starts.txt").write_text("\nrepeat.json\nsecond graph.json\n", encoding="utf-8-sig")
    bank = dict(source=digest(a), colourings=(data / "G440.txt").read_text().splitlines())
    (folder / "bank.json").write_text(json.dumps(bank))
    run("pool", a, "family", "--start-list", "inputs/starts.txt", "--holes", "bank.json")
    pool = folder / "family"
    table = points(pool / "pool.json")
    require(len(table) == 534 and set(table) == set(points(a)) | set(points(b)), "start union")
    starts = read(pool / "pool-meta.json")["starts"]
    require([s["name"] for s in starts] == ["start", "start2"], "duplicate or missing start")
    for source, entry in zip((a, b), starts, strict=True):
        require([table[i] for i in entry["ids"]] == points(source), "wrong starting order")
        require(entry["sha256"] == digest(source), "wrong starting file")
    run("search", "family", "paired", "--threads", 1, "--seconds", 2, "--hard", 1)
    log = (folder / "paired/gen.log").read_text(errors="replace")
    require("base start: 440 vertices, 2099 edges; rows given 440, accepted 440" in log, "first bank")
    require("base start2: 446 vertices, 2184 edges; rows given 0, accepted 0" in log, "second base")
    require(read(folder / "paired/deck.json")["starts"] == starts, "missing starts in deck")
    run("pool", a, "donors", "--relative", b, "--holes", "bank.json")
    require(points(folder / "donors/pool.json") == table, "contributor changed sites")
    require("bases 1" in (folder / "donors/pool.fgu").read_text().splitlines(), "extra base")
    run("collect", "donors", "paired", "wrong.json", reject=True)
    (inputs / "empty.txt").write_text("\n")
    run("pool", a, "invalid", "--start-list", "inputs/empty.txt", reject=True)
    run("pool", b, "invalid", "--start", a, "--holes", "bank.json", reject=True)
    run("pool", a, "invalid", "--start", b, "--start", "missing.json", reject=True)
    require(not (folder / "invalid").exists(), "partial family")
    print("PASS two starting graphs, contributor, deduplication, omission bank and export", flush=True)


def check_cuda_helper(folder):
    """Check the generator's separate GPU helper on the complete graph K5."""
    require(guard(), "CUDA temperature check")
    graph = folder / "clique.edges"
    graph.write_text("".join(f"{i} {j}\n" for i, j in itertools.combinations(range(5), 2)))
    result = folder / "colour"
    subprocess.run(
        [require_binary("gpu_colour"), "colour", graph, result, "--k=5", "--seconds=1",
         "--blocks=2", "--warps=2", "--duty=0.2", "--hash-log2=14", "--pair-hash-log2=12",
         "--pair-rows=64", "--colour-buf=64", "--max-rows=8", "--seed=3"],
        timeout=30, check=True, stdout=subprocess.DEVNULL,
    )
    report = read(result / "summary.json")
    require(report["proper_colourings_cpu_verified"] and not report["rows_failed"], "GPU rows")
    with zipfile.ZipFile(result / "colourings.npz") as archive:
        array = archive.read("cols.npy")
    require(array.startswith(b"\x93NUMPY\x01\x00"), "unexpected array format")
    data = array[10 + int.from_bytes(array[8:10], "little"):]
    require(len(data) == 5 * report["colourings_written"] > 0, "array size")
    for offset in range(0, len(data), 5):
        require(sorted(data[offset:offset + 5]) == list(range(5)), "K5 GPU colouring")
    print("PASS gpu_colour K5 output and CPU validation", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cuda", action="store_true")
    p.add_argument("--metal", action="store_true")
    a = p.parse_args()
    print("System", platform.system(), platform.machine(), platform.python_version(), flush=True)
    with tempfile.TemporaryDirectory(prefix="Fab test ") as folder:
        d = Path(folder)

        def run(*argv, reject=False):
            r = subprocess.run(
                [sys.executable, "-B", str(ROOT / "fab.py"), *map(str, argv)],
                cwd=d,
                timeout=90,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                creationflags=0x08004000 if sys.platform == "win32" else 0,
            )
            text = r.stdout.decode("utf8", "replace")
            if (r.returncode == 0) == reject or "Traceback" in text:
                for f in d.glob("*/gen.log"):
                    print(f.read_text(errors="replace")[-350:])
                raise RuntimeError(str(argv) + " " + text[-550:])
            return text

        check_starting_graphs(d, run)
        galan = ROOT / "examples/galan640.json"
        shukla = ROOT / "examples/shukla557.json"
        require("640 edges 3150" in run("info", galan), "Galán input")
        require("557 edges 2811" in run("info", shukla), "Shukla input")
        require(len(wide_directions()) == 546, "directions")
        run("overlay", galan, "seven.json")
        require("1520 edges 9646" in run("info", "seven.json"), "closure")
        run("overlay", galan, "two.json", "--second", galan, "--turn", 1)
        require(
            set(points(galan)) < set(points(d / "two.json")) < set(points(d / "seven.json")),
            "paired rotation",
        )
        run("peel", galan, "early.json", "--sizes", 638, 617, "--style", "support", "--seed", 11)
        b = read(d / "early.json")
        for case, n, m in zip(b["cases"], [638, 617], [3479, 3346], strict=True):
            g = [b["sites"][i] for i in case["ids"]]
            require(len(g) == n and len(edges(g)) == m, "support peel")
        (d / "base.json").write_text(json.dumps(g))
        run(
            "move",
            "base.json",
            "step.json",
            "--rings",
            "--remove",
            next(i for i, v in enumerate(g) if any(v)),
        )
        require(len(points(d / "step.json")) == 610, "individual ring removal")
        # Adding this larger start uses the last free ring in a one-ring budget.
        run("pool", "step.json", "exact", "--start", "base.json", "--rings",
            "--ambient", "seven.json", "--keep", 1, "--incoming", 1)
        require(set(points(d / "exact/pool.json")) == set(map(tuple, g)), "trim lost part of a start")
        for extra, flags in [
            (galan, []),
            ("seven.json", ["--keep", 1, "--incoming", 1]),
            ("base.json", ["--keep", 1, "--incoming", 1, "--core", 1]),
        ]:
            run("pool", "step.json", "invalid", "--start", extra, "--rings", *flags, reject=True)
        require(not (d / "invalid").exists(), "invalid ring starts created output")
        run(
            "pool",
            "base.json",
            "rings",
            "--rings",
            "--ambient",
            "seven.json",
            "--keep",
            16,
            "--incoming",
            2,
            "--seed",
            22,
        )
        require(len(points(d / "rings/pool.json")) == 617 + 7 * 16, "bounded pool")
        run("pool", shukla, "point", "--wide")
        print("PASS seeds, rotations, 546 directions, peels, point and ring pools", flush=True)
        for folder, opts in [("rings", ["--moves", "2/1,3/2,2/2", "--no-descent",
                                       "--rows", 3, "--tabu", 1000, "--walk", 7000,
                                       "--max-finds", 8, "--chaos", 0, "--kempe-bank", "--bridges"]), ("point", ["--mix"])]:
            name = folder + "-trial"
            run("search", folder, name, "--threads", 1, "--seconds", 4, "--hard", 2, *opts)
            require("END 0" in (d / name / "progress.log").read_text(), "native completion")
            require((d / name / "deck.json").is_file(), "deck export")
            arguments = read(d / name / "run.json")["argv"]
            if folder == "rings":
                flags = {"--rows=3", "--tabu=1000", "--walk=7000", "--max-finds=8", "--chaos=0.0",
                         "--kempe-bank", "--bridges", "--orbit-only"}
                require(flags <= set(arguments) and "--orbit-descent" not in arguments, "search overrides")
            else:
                require({"--rows=4", "--tabu=40000", "--walk=150000", "--max-finds=300",
                         "--chaos=40"} <= set(arguments), "search defaults")
        for invalid in (["--descent"], ["--rows", -1], ["--max-finds", 0], ["--chaos", "nan"],
                        ["--walk", 2**60], ["--tabu", -1]):
            run("search", "point", "bad", *invalid, reject=True)
        run("search", "rings", "bad", "--moves", "13/12", reject=True)
        run("search", "rings", "bad", "--moves", "4/3", reject=True)
        with (d / "rings/pool.fgu").open("ab") as stream:
            stream.write(b"\n")
        run("search", "rings", "bad", "--moves", "2/1", reject=True)
        require(not (d / "bad").exists(), "invalid search created output")
        run("pool", shukla, "point", reject=True)
        print("PASS FabGen point and orbit searches, export, invalid widths and overwrites", flush=True)
        for n in [4, 5]:
            e = list(itertools.combinations(range(n), 2))
            case = dict(name="K" + str(n), n=n, edges=e)
            r = solve(d, case, "dfs", 4, 1, 25, shuffle=True)
            require(r["status"] == ("four" if n == 4 else "solver-negative"), "K4/K5")
        require(len(set(five(d, list(range(5)), e, 1, 42, 6))) == 5, "upper witness")
        # A small unit-distance drawing with one isolated vertex.
        g = [[7 * i] + [0] * 11 for i in [0, 1, 2, 9]]
        (d / "small.json").write_text(json.dumps(g))
        (d / "single").write_text(json.dumps(g[:1]))
        run("upper", "single", "trivial")
        require(read(d / "trivial/graph.json")["colouring"] == "0", "edgeless drawing")
        run("omit", "single", "empty-deck", reject=True)
        require(not (d / "empty-deck").exists(), "empty omission produced an output")
        run("omit", "small.json", "no-extension")
        run("test", "no-extension", "tested", "--hard", 2, "--seconds", 20)
        require(len(read(d / "tested/holes.json")["checks"]) == 4, "deck without extension")
        run("test", "no-extension", "bad-deck", "--seed", 2**64 - 2, reject=True)
        corrupt = read(d / "no-extension")
        corrupt["cases"][-1]["ids"] = [-1]
        (d / "late-error").write_text(json.dumps(corrupt))
        run("test", "late-error", "bad-deck", reject=True)
        require(not (d / "bad-deck").exists(), "invalid deck started a partial run")
        run("test", "no-extension", "too-many", "--threads", 513, reject=True)
        run("test", "no-extension", "bad-rest", "--rest", "nan", reject=True)
        run("overlay", "small.json", "ignored-turn", "--turn", 2, reject=True)
        run("move", "small.json", "point-step.json", "--remove", 3)
        require(len(points(d / "point-step.json")) == 3, "point move")
        run("omit", "small.json", "deletions.json")
        run("test", "deletions.json", "checked", "--seconds", 25, "--hard", 4)
        require(len(read(d / "checked/holes.json")["checks"]) == 4, "omission witnesses")
        run("pool", "small.json", "withholes", "--holes", "checked/holes.json")
        check_native_bank(d)
        for source, omitted, colours in [
            ("wrong", 3, "010."), (digest(d / "small.json"), -1, "010."),
            (digest(d / "small.json"), 3, "000."), (digest(d / "small.json"), 3, "014."),
            (digest(d / "small.json"), 1, "010."),
        ]:
            bad = dict(source=source, checks=[dict(omit=[omitted], colouring=colours)])
            (d / "invalid-bank.json").write_text(json.dumps(bad))
            run("pool", "small.json", "badpool", "--holes", "invalid-bank.json", reject=True)
            require(not (d / "badpool").exists(), "invalid bank created a partial pool")
        run("upper", "small.json", "positive", "--seconds", 5)
        run("certify", "positive/graph.json", "wrong", "--prepare-only", reject=True)
        require(not (d / "wrong").exists(), "rejected upper bound produced a proof folder")
        # Check the relabelling of a saved subset, even if the short native
        # run finishes before it can supply any deferred examples.
        demo = d / "demo"
        (demo / "hard").mkdir(parents=True)
        (demo / "run.json").write_text(json.dumps({"input": read(d / "point/pool-meta.json")["fgu"]}))
        (demo / "hard/subset.vtx").write_text("1\n2\n0\n")
        run("collect", "point", "demo", "probe.json")
        require(read(d / "probe.json")["cases"][0]["ids"] == [1, 2, 0], "native ordering")
        run("test", "probe.json", "probe-test", "--seconds", 10)
        require(read(d / "probe-test/results.jsonl")["status"] == "four", "exported deck")
        (demo / "hard/subset.vtx").write_text("1\n1\n")
        run("collect", "point", "demo", "bad.json", reject=True)
        (d / "duplicates.json").write_text(json.dumps([g[0], g[0]]))
        run("info", "duplicates.json", reject=True)
        print(
            "PASS FabSolver K4/K5, five colours, omissions, isolates, duplicate rejection", flush=True
        )
        for backend, active in [("gpu_racer", a.cuda), ("metal_racer", a.metal)]:
            if active:
                # Connected, degree >= 4 and no K4 pin. The low-degree reducer
                # cannot dispose of this whole case before the accelerator.
                n = 128
                e = sorted({tuple(sorted((i, (i + k) % n))) for i in range(n) for k in (1, 3, 9, 13)})
                r = solve(d, dict(name="circulant", n=n, edges=e), backend, 6, 1, 234, iterations=50000)
                require(r["status"] == "four", "accelerator witness")
                print("PASS", backend, "128 vertices, 512 edges, verified colouring", flush=True)
        if a.cuda:
            check_cuda_helper(d)
    print("PASS all requested checks", flush=True)


if __name__ == "__main__":
    main()
