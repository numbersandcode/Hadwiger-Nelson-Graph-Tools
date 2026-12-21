"""Finite FabSolver and accelerator batches. Independently check colourings."""

import random
import subprocess
import time

from core import binary, start, wait_for_solver, writelines


def guard():
    try:
        output = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            timeout=8, stderr=subprocess.DEVNULL,
        )
        temps = list(map(float, output.split()))
    except (OSError, subprocess.SubprocessError, ValueError):
        return False
    return bool(temps) and all(0 <= t < 78 for t in temps)


def solve(out, case, backend, sec, threads, seed, warm=False, shuffle=False, iterations=24000):
    name = case["name"]
    n = case["n"]
    pairs = case["edges"]
    perm = list(range(n))
    if shuffle:
        random.Random(seed).shuffle(perm)
    if n <= 0 or any(len(e) != 2 or e[0] == e[1] or min(e) < 0 or max(e) >= n for e in pairs):
        raise ValueError("invalid graph")
    active = sorted({v for e in pairs for v in e})
    if len(active) < n:
        # Isolated vertices can be assigned 0 after solving the induced subgraph.
        if not active:
            return dict(
                name=name,
                n=n,
                m=0,
                status="four",
                colouring="0" * n,
                backend=backend,
                code=10,
                seconds=0,
                seed=seed,
            )
        pos = {v: k for k, v in enumerate(active)}
        smaller = dict(
            case,
            n=len(active),
            edges=[[pos[u], pos[v]] for u, v in pairs],
            warm=["".join(s[v] for v in active) for s in case.get("warm", [])],
        )
        r = solve(out, smaller, backend, sec, threads, seed, warm, shuffle, iterations)
        r.update(n=n, isolates=n - len(active))
        if r["status"] == "four":
            r["colouring"] = "".join(r["colouring"][pos[v]] if v in pos else "0" for v in range(n))
        return r
    path = out / "work.edges"
    writelines(path, ("%d %d" % (perm[u], perm[v]) for u, v in pairs))
    accelerated = backend in ("gpu_racer", "metal_racer")
    if backend == "gpu_racer" and not guard():
        return dict(name=name, n=n, m=len(pairs), backend=backend, seed=seed, status="heat pause", seconds=0)
    tick = time.monotonic()
    logfile = out / "solver.log"
    cmd = [
        binary(backend if accelerated else "fabsolver_v8_6_1"),
        path,
        4,
        "--seed=" + str(seed),
        "--time=" + str(sec),
        "--priority=belownormal",
    ]
    if accelerated:
        cmd += ["--walkers=256", "--max-iters=" + str(iterations)]
    else:
        cmd += [
            "--threads=" + str(threads),
            "--engine=" + backend,
            "--no-gpu",
            "--sym",
            "--pairs",
            "--rule=impact",
        ]
    if warm and case.get("warm"):
        initial = []
        rows = case["warm"] if accelerated or backend in ("dfs", "race") else case["warm"][:1]
        for j, row in enumerate(rows):
            if len(row) != n or not set(row) <= set("0123"):
                raise ValueError("bad warm row")
            path = out / f"w{j}.txt"
            if "," in str(path):
                raise ValueError("warm-start paths cannot contain commas")
            shuffled = ["."] * n
            for k, colour in enumerate(row):
                shuffled[perm[k]] = colour
            writelines(path, ["".join(shuffled)])
            initial.append(str(path))
        cmd.append("--init-col=" + ",".join(initial))
        if accelerated:
            cmd.append("--warm-fraction=0.9")
    with logfile.open("wb") as f:
        p = start(cmd, f)
        completed = wait_for_solver(p, sec + 30)
    res = dict(
        name=name,
        n=n,
        m=len(pairs),
        seed=seed,
        backend=backend,
        warm=warm,
        seconds=round(time.monotonic() - tick, 3),
        code=p.returncode,
    )
    if not completed:
        return dict(res, status="unresolved", reason="native deadline exceeded")
    return check_result(logfile, res, pairs, perm, accelerated)


def read_decision(logfile, code, n, m, k):
    """Require one consistent result for the requested instance before using it."""
    text = logfile.read_text(errors="replace")
    lines = [line.split() for line in text.splitlines()]
    decisions = [line for line in lines if line[:1] == ["RESULT"]]
    colourings = [line for line in lines if line[:1] == ["COLOURING"]]
    if len(decisions) != 1 or decisions[0][2:5] != [f"n={n}", f"m={m}", f"k={k}"]:
        raise RuntimeError(f"missing, ambiguous or mismatched solver result (exit {code}). See {logfile}")
    decision = decisions[0]
    if decision[1] == "COLOURABLE" and code == 10:
        if len(colourings) != 1 or len(colourings[0]) != 2 or len(colourings[0][1]) != n:
            raise RuntimeError("expected one complete colouring")
        return "colourable", colourings[0][1]
    if not colourings:
        if decision[1] == "NOT_COLOURABLE" and code == 20:
            return ("root-negative" if "backend=cpu-root" in decision else "negative"), None
        if decision[1] in ("TIMEOUT", "UNKNOWN", "STOPPED") and code in (0, 124):
            return "unresolved", None
    raise RuntimeError(f"inconsistent solver output (exit {code}). See {logfile}")


def check_result(logfile, res, pairs, perm, accelerated):
    """Only full CPU searches may provide a provisional negative decision."""
    status, witness = read_decision(logfile, res["code"], res["n"], len(pairs), 4)
    if status == "colourable":
        colours = "".join(witness[v] for v in perm)
        if not set(colours) <= set("0123") or any(colours[u] == colours[v] for u, v in pairs):
            raise RuntimeError("invalid colouring")
        res.update(status="four", colouring=colours)
    elif status == "negative" and not accelerated:
        res.update(status="solver-negative")
        logfile.with_name(f"negative_{res['seed']}.log").write_bytes(logfile.read_bytes())
    elif status == "root-negative" and accelerated:
        # Accelerator drivers may stop after propagation. Retest on a CPU.
        res.update(status="unresolved", reason="accelerator preprocessing")
    elif status == "unresolved":
        res.update(status="unresolved")
    else:
        raise RuntimeError(f"unexpected decision for this backend. See {logfile}")
    return res
