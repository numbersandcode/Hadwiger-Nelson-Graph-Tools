"""Fab research front end. Exact Q(zeta_21)/7 graph preparation and bounded runs."""

import hashlib
import json
import os
import platform
import subprocess
import time
from functools import lru_cache, partial
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]


def power(k):
    """Reduce a power of the primitive root modulo the cyclotomic polynomial."""
    a = [0] * 21
    a[k % 21] = 1
    for j in range(20, 11, -1):
        for offset, m in enumerate([-1, 1, 0, -1, 1, 0, -1, 0, 1, -1, 0, 1]):
            a[j - 12 + offset] += m * a[j]
    return tuple(a[:12])


W = [power(i) for i in range(21)]


def turn(p):
    return tuple(sum(c * W[(i + 3) % 21][j] for i, c in enumerate(p)) for j in range(12))


def close(s):
    s = set(s)
    result = s.copy()
    for i in range(6):
        s = {turn(p) for p in s}
        result.update(s)
    return result


CONJUGATE_SUMS = [[W[i][j] + W[-i][j] for i in range(1, 12)] for j in range(12)]


def unit(d):
    """Test d times its conjugate against 49 before dividing coordinates by 7."""
    v = [sum(x * y for x, y in zip(d, d[i:])) for i in range(1, 12)]
    return sum(x * x for x in d) + sum(x * y for x, y in zip(v, CONJUGATE_SUMS[0])) == 49 and all(
        sum(x * y for x, y in zip(v, row)) == 0 for row in CONJUGATE_SUMS[1:]
    )


def minus(x, y):
    return tuple(a - b for a, b in zip(x, y))


def plus(x, y):
    return tuple(a + b for a, b in zip(x, y))


def edges(points):
    """Return a fresh list so callers may reorder it without changing the cache."""
    key = tuple(map(tuple, points))
    return list(_edge_table(key)) if len(key) <= 5000 else exact_edges(key)


@lru_cache(maxsize=4)
def _edge_table(sites):
    return tuple(exact_edges(sites))


# Both roots have order 21. Evaluation at each root and its inverse
# preserves the unit identity, including for negative coefficients.
_P, _ZP = 43, 9
_Q, _ZQ = 2147483647, 1180629309
_OFFSETS = tuple((x, 49 * pow(x, -1, _P) % _P) for x in range(1, _P))


def _project(sites, prime, root, sign):
    powers = [pow(root, sign * j, prime) for j in range(12)]
    return [sum(x * y for x, y in zip(row, powers)) % prime for row in sites]


def exact_edges(sites):
    """Find unit pairs (j, i) with j < i, in the original clause order."""
    a = _project(sites, _P, _ZP, 1)
    b = _project(sites, _P, _ZP, -1)
    u = _project(sites, _Q, _ZQ, 1)
    v = _project(sites, _Q, _ZQ, -1)
    # A unit difference has residues (x, 49/x). Search those buckets of
    # earlier sites, then reject mismatches at the larger prime. Neither
    # congruence certifies an edge. Repeated directions share the exact test.
    buckets = [{} for _ in range(_P)]
    check = lru_cache(maxsize=4096)(unit)
    found = []
    for i, (ai, bi) in enumerate(zip(a, b)):
        for dx, dy in _OFFSETS:
            for j in buckets[(ai - dx) % _P].get((bi - dy) % _P, ()):
                if (u[i] - u[j]) * (v[i] - v[j]) % _Q == 49 and check(minus(sites[i], sites[j])):
                    found.append((j, i))
        buckets[ai].setdefault(bi, []).append(i)
    found.sort(key=lambda pair: (pair[1], pair[0]))
    return found


def writelines(p, lines):
    Path(p).write_bytes(("".join(str(x) + "\n" for x in lines)).encode())


def jsonout(p, o):
    with Path(p).open("x", encoding="utf8", newline="\n") as stream:
        stream.write(json.dumps(o, separators=(",", ":")) + "\n")


def points(path):
    text = Path(path).read_text(encoding="utf-8-sig")
    raw = parse_k21(text) if text.startswith("K21 ") else parse_json_sites(text)
    return validate_sites(raw)


def validate_sites(rows):
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected a nonempty list of sites")
    for row in rows:
        if (not isinstance(row, (list, tuple)) or len(row) != 12
                or any(type(c) is not int or abs(c) > 100000 for c in row)):
            raise ValueError("Expected twelve small integer coefficients per site")
    sites = list(map(tuple, rows))
    if len(sites) != len(set(sites)):
        raise ValueError("Repeated site")
    return sites


def parse_json_sites(text):
    data = json.loads(text)
    if not isinstance(data, dict):
        return data
    vertices = data.get("vertices")
    if (isinstance(vertices, list) and vertices and isinstance(vertices[0], dict)
            and "exact7" in vertices[0]):
        return [row["exact7"] for row in vertices]
    for key in ("exact_coordinates", "points_7x", "G449_points_7x", "points"):
        if isinstance(data.get(key), list):
            return data[key]
    raise ValueError("Missing coordinate table")


def parse_k21(text):
    """Convert a K21 drawing in the 42nd-root basis to numerator rows."""
    lines = text.splitlines()
    head = lines[0].split()
    if head[:4] != ["K21", "42", "12", "49"] or len(head) != 5:
        raise ValueError("Expected K21 42 12 49 N")
    sites = []
    for line in lines[1:]:
        if not line.strip():
            continue
        row = list(map(int, line.split()))
        if len(row) not in (12, 13):
            raise ValueError("K21 row")
        numerator = [
            sum(c * (-1) ** j * W[11 * j % 21][axis] for j, c in enumerate(row[:12]))
            for axis in range(12)
        ]
        if any(x % 7 for x in numerator):
            raise ValueError("Not in the supported coefficient lattice")
        sites.append([x // 7 for x in numerator])
    if len(sites) != int(head[-1]):
        raise ValueError("K21 count")
    return sites


def seed_rows(base, table, checks):
    """Validate each omission in parent order, then emit it in pool order."""
    index = {site: i for i, site in enumerate(table)}
    order = sorted(range(len(base)), key=lambda j: index[base[j]])
    graph = edges(base)
    rows = []
    for row in checks:
        omitted = row["omit"]
        if len(omitted) != 1:
            raise ValueError("pool expects individual omissions")
        i = omitted[0]
        colours = row["colouring"]
        if (
            type(i) is not int or not 0 <= i < len(base)
            or not isinstance(colours, str) or len(colours) != len(base)
            or colours.count(".") != 1 or colours[i] != "."
            or not set(colours) <= set(".0123")
            or any(colours[u] == colours[v] for u, v in graph)
        ):
            raise ValueError("Invalid hole witness")
        rows.append(f"start {index[base[i]]} " + "".join(colours[j] for j in order))
    return rows


def binary(name):
    return PROJECT / "bin" / (name + (".exe" if os.name == "nt" else ""))


def require_binary(name):
    path = binary(name)
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run build.py with the desired options.")
    return path


def start(args, log):
    cmd = list(map(str, args))
    return subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=log,
        stderr=subprocess.STDOUT,
        creationflags=(0x08000000 | 0x4000 if os.name == "nt" else 0),
    )


def digest(p):
    # Proof files can be much larger than the memory used for a drawing.
    with Path(p).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def wait_for_solver(process, timeout):
    """Reap the native child even if it exceeds the wrapper's grace period."""
    try:
        process.wait(timeout)
        return True
    except subprocess.TimeoutExpired:
        process.terminate()
        try:
            process.wait(6)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        return False


def generator_command(args, out):
    cmd = [
        str(binary("fabgen_v5_3_1")),
        args.pool + ".fgu",
        "--out=" + str(out),
        "--threads=" + str(args.threads),
        "--seed=" + str(args.seed),
        "--quick=" + str(min(args.hard, 2)),
        "--mid=" + str(min(args.hard, 12)),
        "--hard=" + str(args.hard),
        f"--rows={args.rows}",
        f"--tabu={args.tabu}",
        f"--walk={args.walk}",
        "--heartbeat=15",
        "--save-every=40",
        "--log-every=45",
        "--durable",
        "--skip-tried",
        "--priority=belownormal",
        "--solver-tabu=1" if args.threads > 1 else "--solver-tabu=0",
        "--solver-tabu-seconds=2",
        "--defer-long",
        "--frontier-files",
        f"--max-finds={args.max_finds}",
    ]
    if args.moves:
        cmd.append("--orbit-mode")
        if args.descent is not False:
            cmd.append("--orbit-descent")
        cmd += ["--orbit-only", "--orbit-moves=" + args.moves]
    if args.bridges:
        cmd.append("--bridges")
    if args.kempe_bank:
        cmd.append("--kempe-bank")
    if args.gpu:
        cmd += [
            "--gpu=auto",
            "--gpu-tool=" + str(binary("gpu_colour")),
            "--gpu-seconds=3",
            "--gpu-call-cap=12",
            "--gpu-duty=0.45",
            "--gpu-max-temp=78",
            "--gpu-max-failures=2",
        ]
    else:
        cmd += ["--gpu=off"]
    if args.mix:
        cmd += [
            "--one-one",
            "--plus",
            "--plus-cap=3",
            "--solver-first",
        ]
    if args.chaos is not None or args.mix:
        cmd.append("--chaos=" + str(args.chaos if args.chaos is not None else 40))
    return cmd


def search(args):
    require_binary("fabgen_v5_3_1")
    if args.gpu:
        require_binary("gpu_colour")
    out = Path(args.out)
    out.mkdir(exist_ok=False)
    cmd = generator_command(args, out)
    with (out / "progress.log").open("w", buffering=1) as record:
        report = partial(print, file=record)
        report("START", platform.system(), platform.machine(), time.time(), vars(args))
        jsonout(
            out / "run.json",
            dict(
                argv=cmd,
                limit=args.seconds,
                binary=digest(cmd[0]),
                input=digest(args.pool + ".fgu"),
                sites=digest(args.pool + ".json"),
            ),
        )
        with (out / "gen.log").open("wb") as log:
            p = start(cmd, log)
            t = time.monotonic()
            report("GEN", p.pid)
            while p.poll() is None:
                now = time.monotonic() - t
                if now > args.seconds or (out / "HALT").exists():
                    (out / "STOP").touch()
                    report("stop requested", round(now))
                    if not wait_for_solver(p, 90):
                        report("native stop overdue")
                    break
                if int(now) % 30 < 3:
                    report("pulse", round(now), log.tell())
                time.sleep(min(3, max(0.05, args.seconds - now)))
            report("END", p.returncode, round(time.monotonic() - t))
            if p.returncode:
                raise RuntimeError(f"FabGen exited {p.returncode}, see {out / 'gen.log'}")
