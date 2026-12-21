"""Exercise native search, proof generation and command-line validation."""

import argparse
import itertools
import json
import os
import random
import re
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "lib"))
from core import require_binary
from geometry import read, require

SOLVER = "fabsolver_v8_6_1"
GENERATOR = "fabgen_v5_3_1"


def invoke(folder, name, code, *args):
    result = subprocess.run(
        [require_binary(name), *args], cwd=folder, timeout=20,
        env=dict(os.environ, FAB_WORKER_ID="test-worker"),
        capture_output=True, text=True, errors="replace",
        creationflags=0x08004000 if os.name == "nt" else 0,
    )
    text = result.stdout + result.stderr
    require(result.returncode == code, f"{name} {args} exited {result.returncode}\n{text[-400:]}")
    return text


def check_solver(folder):
    def solve(n, code, *options):
        return invoke(folder, SOLVER, code, f"k{n}.edges", "4", "--threads=1",
                      "--time=3", "--no-gpu", *options)

    for n in (4, 5):
        pairs = itertools.combinations(range(n), 2)
        (folder / f"k{n}.edges").write_text("".join(f"{a} {b}\n" for a, b in pairs))
    solve(4, 10, "--seed=1.5e2", "--best-out=best.txt", "--telemetry-json=stats.json",
          "--harvest=2", "--harvest-out=colours.jsonl")
    require(sorted((folder / "best.txt").read_text().strip()) == list("0123"), "best witness")
    require(read(folder / "stats.json")["status"] == "COLOURABLE", "solver telemetry")
    rows = (folder / "colours.jsonl").read_text().splitlines()
    require(rows and all(sorted(json.loads(row)["colouring"]) == list("0123") for row in rows),
            "invalid collection of colourings")

    solve(5, 20, "--cnf-out=standalone.cnf")
    solve(5, 20, "--engine=cdcl", "--cnf-out=checked.cnf", "--lrat=checked.lrat", "--check-lrat")
    require((folder / "checked.lrat").stat().st_size > 0, "missing native proof")
    for name in ("standalone.cnf", "checked.cnf"):
        rows = [row for row in (folder / name).read_text().splitlines()
                if row and not row.startswith("c")]
        require(rows[0] == f"p cnf 20 {len(rows) - 1}", "native formula size")
        require(all(row.split()[-1] == "0" for row in rows[1:]), "incomplete native clause")
    solve(5, 2, "--cnf-out=same", "--lrat=same")
    solve(5, 2, "--engine=dfs", "--cnf-out=invalid")
    solve(5, 2, "--check-lrat")
    solve(5, 2, "--threads=0")
    solve(5, 2, "--seed=18446744073709551616")
    solve(5, 2, "--time=nan")
    solve(5, 2, "--split=2e-1")
    solve(5, 20, "--seed=18446744073709551615", "--engine=dfs")
    for _ in range(2):
        text = solve(5, 20, "--checkpoint=state.bin")
        require("NOT_COLOURABLE" in text, "checkpoint result")
    require((folder / "state.bin").stat().st_size > 0, "missing checkpoint")
    solve(4, 2, "--checkpoint=state.bin")
    text = solve(5, 0, "--shard=0/2", "--receipt=receipt.json")
    require("RESULT SHARD_UNSAT" in text and "NOT_COLOURABLE" not in text, "partial verdict")
    require(read(folder / "receipt.json")["host"] == "test-worker", "worker label")
    print("PASS native CNF, LRAT self-check, telemetry, checkpoint and shard limits", flush=True)


def check_cubes(folder):
    # The Mycielski construction raises the chromatic number by one.
    # Failed lookahead children used to produce an invalid colouring here.
    n = 5
    edges = [(i, (i + 1) % n) for i in range(n)]
    for k in (3, 4):
        edges = (edges + [(j, n+i) for i, j in edges] + [(i, n+j) for i, j in edges]
                 + [(i+n, 2*n) for i in range(n)])
        n = 2*n + 1
        (folder / "myc.edges").write_text("".join(f"{min(e)} {max(e)}\n" for e in edges))
        for limit in (2, 200, 5000):
            name = f"myc{n}-{limit}"
            result = invoke(folder, SOLVER, 20, "myc.edges", str(k), "--no-gpu", "--threads=1",
                            "--time=5", "--engine=cnc", f"--cube-limit={limit}", "--cube-depth=64",
                            f"--cnf-out={name}.cnf", f"--lrat={name}.lrat", "--check-lrat")
            require("empty-clause" in result, "missing final LRAT step")
        for threads in (1, 2):
            args = ["--engine=dfs", "--sym", "--pairs", "--rule=impact", "--no-gpu",
                    "--time=5", f"--threads={threads}"]
            for colours, status in [(k, 20), (k+1, 10)]:
                results = [invoke(folder, SOLVER, status, "myc.edges", str(colours),
                                  *args, "--bitboard-dfs=" + mode) for mode in ("off", "on")]
                if status == 10:
                    for text in results:
                        row = text.split("COLOURING ")[1].split()[0]
                        require(len(row) == n and all(row[a] != row[b] for a, b in edges), "bad impact row")
                elif threads == 1:
                    counts = [re.search(r"nodes=(\d+)", text)[1] for text in results]
                    require(counts[0] == counts[1], "impact search order changed")
    print("PASS cube refutations, LRAT self-check and impact branching", flush=True)


def check_hybrid(folder):
    # A clique with a path attached exercises both vertex-count and palette thresholds.
    for n, k in ((12, 4), (1025, 4), (12, 7)):
        for clique in (k, k + 1):
            edges = list(itertools.combinations(range(clique), 2))
            edges.extend((u, u + 1) for u in range(clique - 1, n - 1))
            (folder / "hybrid.edges").write_text("".join(f"{a} {b}\n" for a, b in edges))
            text = invoke(folder, SOLVER, 10 if clique == k else 20, "hybrid.edges", str(k),
                          "--engine=dfs", "--hybrid=1", "--seed=51", "--threads=1", "--time=5", "--no-gpu")
            require(re.search(r"HYBRID budget=1 cdcl_calls=[1-9]", text), "missing hybrid continuation")
            if clique == k:
                row = text.split("COLOURING ")[1].split()[0]
                require(len(row) == n and all(row[u] != row[v] for u, v in edges), "invalid hybrid row")
    invoke(folder, SOLVER, 2, "k5.edges", "4", "--engine=cdcl", "--hybrid=1")

    # Two Mycielski steps on K3 give a five-chromatic graph with no K4.
    n, original = 3, set(itertools.combinations(range(3), 2))
    for _ in range(2):
        cross = {(a, b + n) for i, j in original for a, b in ((i, j), (j, i))}
        original |= cross | {(n + a, 2 * n) for a in range(n)}
        n = 2 * n + 1
    for size, option in ((n, "--hybrid=1"), (1025, "--hybrid=1"), (31, "--orbit-sb")):
        pairs = original | {(i, i + 1) for i in range(n - 1, size - 1)}
        if option == "--orbit-sb":
            pairs = original | {(a + n, b + n) for a, b in original} | {(29, 30)}
        lines = ["FABGEN-UNIVERSE 1", "k 4", f"n {size}", f"edges {len(pairs)}"]
        lines += [f"{a} {b}" for a, b in sorted(pairs)]
        lines += ["perms 0", "bases 1", f"start {size} " + " ".join(map(str, range(size)))]
        (folder / "test.fgu").write_text("\n".join(lines) + "\n")
        text = invoke(folder, GENERATOR, 0, "test.fgu", "--threads=1", "--solve-only", "--hard=4",
                      "--gpu=off", "--walk=0", f"--out=run{size}", option)
        pattern = r"ORBIT-SB clauses=[1-9]" if option == "--orbit-sb" else r"HYBRID budget=1 cdcl_calls=[1-9]"
        require("NOT_COLOURABLE (two runs)" in text and re.search(pattern, text), text[-500:])
    for flags in (("--hybrid=2", "--orbit-sb"), ("--no-sym", "--orbit-sb"), ("--cnc",), ("--compact-lrat",)):
        invoke(folder, GENERATOR, 2, "test.fgu", *flags)
    print("PASS hybrid continuations on both graph sizes and native orbit clauses", flush=True)


def check_receipts(folder):
    pairs = random.Random(3).sample(list(itertools.combinations(range(130), 2)), 611)
    (folder / "split.edges").write_text("".join(f"{i} {j}\n" for i, j in sorted(pairs)))
    receipts = []
    for i in range(2):
        path = f"part{i}.json"
        invoke(folder, SOLVER, 0, "split.edges", "4", "--engine=dfs", "--threads=1",
               "--no-gpu", "--time=5", f"--shard={i}/2", "--receipt=" + path)
        receipts.append(path)
    for files, success in ((receipts, True), (receipts[:1], False), (receipts * 2, False)):
        result = subprocess.run([sys.executable, "-B", ROOT / "fab.py", "merge-shards", *files],
                                cwd=folder, capture_output=True, text=True, timeout=10)
        require((result.returncode == 0) == success, result.stderr[-300:])
        if success:
            require("No proof checked" in result.stdout, "unexpected proof claim")
    print("PASS matching native shard receipts, gap and overlap", flush=True)


def check_racer(folder, tool):
    initial = folder / "warm.col"
    header = "# FABELITE v1 hash=0011223300112233\nCOLOURING "
    for word in ("01234", "0123", "012300", "01x30"):
        initial.write_text(header + word + "\n")
        invoke(folder, tool, 2, "k5.edges", "4", "--init-col=warm.col", "--time=1")
    initial.write_text(header + "01230\n")
    text = invoke(folder, tool, 0, "k5.edges", "4", "--init-col=warm.col", "--dls=on",
                  "--walkers=2048", "--max-iters=256", "--best-out=best.col", "--time=3")
    row = (folder / "best.col").read_text().strip()
    require(len(row) == 5 and set(row) <= set("0123") and len(set(row)) == 4, "best K5 row")
    require("best_conf=1 best_conf_verified=1" in text, "racer reported the wrong conflict count")
    print("PASS", tool, "warm input validation and best-row recount", flush=True)


def check_options(folder, cuda, metal):
    for tool in (SOLVER, GENERATOR):
        require("usage:" in invoke(folder, tool, 0, "--help"), "missing help")
        require("fab" in invoke(folder, tool, 0, "--version"), "missing version")
    for option in ("--threads=0", "--threads=1025", "--out=", "--hard=nan",
                   "--rows=2147483647", "--orbit-moves=4/0", "--seed=18446744073709551616"):
        text = invoke(folder, GENERATOR, 2, "missing.fgu", option)
        require(option.split("=")[0] in text, f"unrecognized rejection of {option}")
    for tool, enabled in [("gpu_racer", cuda), ("metal_racer", metal)]:
        if enabled:
            invoke(folder, tool, 0, "--help")
            check_racer(folder, tool)
            for option in ("--time=nan", "--time=garbled", "--seed=-1", "--warm-fraction=nan",
                           "--harvest=3x", "--walkers=0", "--max-iters=1.4"):
                text = invoke(folder, tool, 2, "k4.edges", "4", option)
                require("bad option" in text, f"unexpected rejection of {option}")
    if cuda:
        invoke(folder, "gpu_colour", 0, "--help")
        (folder / "bad.txt").write_text("256 1 2 3 4\n")
        for option in ("--seconds=inf", "--state=unknown", "--typo=1", "--warps=0",
                       "--init=bad.txt", "--k=4294967301", "--checkpoints=1,bad", "--blocks=0"):
            invoke(folder, "gpu_colour", 2, "colour", "k5.edges", "rejected", "--cpu", option)
        require(not (folder / "rejected").exists(), "invalid accelerator options created output")
    print("PASS native help and rejection of invalid options", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--metal", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="Fab native ") as tmp:
        check_solver(Path(tmp))
        check_cubes(Path(tmp))
        check_hybrid(Path(tmp))
        check_receipts(Path(tmp))
        check_options(Path(tmp), args.cuda, args.metal)


if __name__ == "__main__":
    main()
