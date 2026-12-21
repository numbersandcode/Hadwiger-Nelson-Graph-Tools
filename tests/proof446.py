"""Recheck a G446-01 certificate with Python and an external binary LRAT checker."""

import argparse
import hashlib
from itertools import combinations
import json
import os
from pathlib import Path
import subprocess
import sys

DRAWING = Path(__file__).resolve().parent / "data" / "G446-01.json"
DRAWING_SHA256 = "8dbbb7d09d4cfb14832a273b8e896d744f977d1be7519ca4bd0b76f2d6291983"
TRIANGLE = (33, 73, 112)


def independent_unit(a, b):
    """Test |a-b|^2 = 49 by cyclic convolution, without the library's modular filter.

    Index the 21 coefficients by residues modulo 3 and 7. A rational polynomial
    vanishes at a primitive 21st root iff the grid is the sum of a row vector
    and a column vector. Such grids vanish by the two geometric sums and span
    the kernel, whose dimension is 21 - phi(21) = 3 + 7 - 1.
    """
    d = [x - y for x, y in zip(a, b)]
    product = [0] * 21
    product[0] = -49
    for i, x in enumerate(d):
        if x:
            for j, y in enumerate(d):
                product[i - j] += x * y
    return all(
        product[(i + j) % 21] + product[0] == product[i] + product[j]
        for i in (7, 14) for j in range(3, 21, 3)
    )


def check_drawing():
    raw = DRAWING.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DRAWING_SHA256:
        raise ValueError("Unexpected reference drawing")
    data = json.loads(raw)
    points = data["points"]
    if (len(points) != 446 or len(set(map(tuple, points))) != 446 or
            any(len(p) != 12 or any(type(x) is not int for x in p) for p in points)):
        raise ValueError("Expected 446 distinct points in the integral basis")
    pairs = {(i, j) for i, j in combinations(range(446), 2)
             if independent_unit(points[i], points[j])}
    if len(pairs) != 2184:
        raise ValueError("Unexpected number of unit pairs")
    colours = data["colouring"]
    if (len(colours) != 446 or set(colours) != set("01234") or
            any(colours[i] == colours[j] for i, j in pairs)):
        raise ValueError("Invalid five-colouring")
    return pairs


def check_formula(raw, pairs):
    """Reconstruct every DIMACS clause independently, including its position."""
    # Any four-colouring has three distinct colours here. Rename them 0, 1, 2.
    if not set(combinations(TRIANGLE, 2)) <= pairs:
        raise ValueError("The three fixed vertices must form a triangle")
    expected = ["p cnf 1784 11861"]
    for first in range(1, 1785, 4):
        choices = range(first, first + 4)
        expected.append(" ".join(map(str, choices)) + " 0")
        expected.extend(f"-{a} -{b} 0" for a, b in combinations(choices, 2))
    for i, j in sorted(pairs, key=lambda pair: pair[::-1]):
        expected.extend(f"-{4*i + c} -{4*j + c} 0" for c in range(1, 5))
    expected.extend(f"{4*v + c} 0" for c, v in enumerate(TRIANGLE, start=1))
    if len(expected) != 11862 or raw != ("\n".join(expected) + "\n").encode("ascii"):
        raise ValueError("Formula differs from the G446-01 four-colour encoding")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="folder containing four.cnf and four.lrat")
    parser.add_argument("--checker", required=True, type=Path, help="binary lrat-trim executable")
    parser.add_argument("--seconds", type=int, default=600, help="checker time limit (default 600)")
    args = parser.parse_args()
    if args.seconds <= 0:
        parser.error("Use a positive time limit")
    formula = args.directory / "four.cnf"
    proof = args.directory / "four.lrat"
    checker = args.checker.resolve(strict=True)
    raw = formula.read_bytes()
    check_formula(raw, check_drawing())
    print("PASS exact unit edges, five-colouring and all 11,861 clauses", flush=True)
    if not proof.stat().st_size:
        raise ValueError("Empty proof")
    before = hashlib.sha256(raw).hexdigest(), sha256(proof), sha256(checker)
    result = subprocess.run(
        [checker, "--forward", formula, proof], stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=args.seconds,
        creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 0,
    )
    sys.stdout.buffer.write(result.stdout)
    sys.stdout.flush()
    statuses = [line.strip() for line in result.stdout.splitlines() if line.startswith(b"s ")]
    if result.returncode != 20 or statuses != [b"s VERIFIED"]:
        raise ValueError(f"Proof not verified (checker exit {result.returncode})")
    if before != (sha256(formula), sha256(proof), sha256(checker)):
        raise ValueError("Formula, proof or checker changed during the run")
    for label, value in zip(("CNF", "LRAT", "checker"), before):
        print(label, "SHA-256", value)
    print("PASS G446-01 has chromatic number five")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.TimeoutExpired) as err:
        sys.exit(f"Check failed. {err}")
