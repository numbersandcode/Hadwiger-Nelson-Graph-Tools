"""Check G440 from its original K21 coordinates and a binary LRAT proof."""

import argparse
import hashlib
from itertools import combinations
import os
from pathlib import Path
import subprocess
import sys

from proof446 import independent_unit, sha256

DRAWING = Path(__file__).resolve().parent / "data" / "G440.k21"
DRAWING_SHA256 = "ec96c3a0a527cbe0ee184fc6b1e7b9b6654f363f0ebb485ba36595beedaa6b52"
CNF_SHA256 = "bc323ec4c1dc95753e02b3e2141e136b5471b4c3a939114f2806705309843fae"
TRIANGLE = (113, 268, 347)


def check_drawing():
    """Evaluate the 42nd-root rows directly, independently of the conversion in lib/core.py."""
    raw = DRAWING.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DRAWING_SHA256:
        raise ValueError("Unexpected G440 drawing")
    header, *lines = raw.splitlines()
    if header != b"K21 42 12 49 440" or len(lines) != 440:
        raise ValueError("Expected 440 K21 points")
    sites, colours = [], []
    for line in lines:
        *coeffs, colour = map(int, line.split())
        if len(coeffs) != 12 or any(c % 7 for c in coeffs):
            raise ValueError("Expected twelve coefficients divisible by seven")
        # For a primitive 42nd root x, -x is a primitive 21st root. Changing
        # signs in odd degrees and dividing by seven puts the denominator at 7.
        sites.append(tuple((c if i % 2 == 0 else -c) // 7 for i, c in enumerate(coeffs)))
        colours.append(colour)
    if len(set(sites)) != 440 or set(colours) != set(range(5)):
        raise ValueError("Repeated point or unexpected colour labels")
    pairs = [(i, j) for i, j in combinations(range(440), 2)
             if independent_unit(sites[i], sites[j])]
    if len(pairs) != 2099 or any(colours[i] == colours[j] for i, j in pairs):
        raise ValueError("Wrong edge count or invalid five-colouring")
    return pairs


def check_formula(raw, pairs):
    """Use the paper's at-least-one encoding and its original edge order."""
    if not set(combinations(TRIANGLE, 2)) <= set(pairs):
        raise ValueError("Invalid triangle")
    lines = ["p cnf 1760 8839"]
    for start in range(1, 1761, 4):
        lines.append(" ".join(map(str, range(start, start + 4))) + " 0")
    for i, j in sorted(pairs):
        lines.extend(f"-{4*i + c} -{4*j + c} 0" for c in range(1, 5))
    lines.extend(f"{4*v + c} 0" for c, v in enumerate(TRIANGLE, 1))
    if raw != ("\n".join(lines) + "\n").encode("ascii") or hashlib.sha256(raw).hexdigest() != CNF_SHA256:
        raise ValueError("Formula differs from the original G440 four-colour encoding")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="folder containing four.cnf and four.lrat")
    parser.add_argument("--checker", required=True, type=Path, help="binary lrat-trim executable")
    parser.add_argument("--seconds", type=int, default=1800, help="checker time limit (default 1800)")
    args = parser.parse_args()
    if args.seconds <= 0:
        parser.error("Use a positive time limit")
    formula = args.directory / "four.cnf"
    proof = args.directory / "four.lrat"
    checker = args.checker.resolve(strict=True)
    check_formula(formula.read_bytes(), check_drawing())
    print("PASS exact unit edges, five-colouring and all 8,839 clauses", flush=True)
    if not proof.stat().st_size:
        raise ValueError("Empty proof")
    before = CNF_SHA256, sha256(proof), sha256(checker)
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
    print("PASS G440 has chromatic number five")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.TimeoutExpired) as err:
        sys.exit(f"Check failed. {err}")
