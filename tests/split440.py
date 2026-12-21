"""Generate checked LRAT fragments for G440 in the original vertex order."""

from pathlib import Path
import sys

from proof440 import DRAWING, check_drawing, check_formula, sha256
from proof_cases import generate, read_partition

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from core import jsonout, points, writelines
from proof import graph

INPUT = DRAWING.with_suffix(".json")
CASES = DRAWING.with_suffix(".icnf")
CASES_SHA256 = "d5c9f8144a3ed8626ba2ff4b4a054ef29007711a181db2a959c3ce92a26c6a6a"


def partition():
    return read_partition(CASES, CASES_SHA256, 1760, 3471)


def prepare(out):
    """Write the paper's DIMACS file, then recheck every clause directly from K21."""
    sites = points(DRAWING)
    n, pairs, upper = graph(INPUT)
    if sites != points(INPUT) or n != 440 or upper != 5 or len(pairs) != 2099:
        raise ValueError("The JSON and K21 inputs disagree")
    clauses = [[4*v + c + 1 for c in range(4)] for v in range(n)]
    for a, b in sorted(pairs):
        for c in range(4):
            clauses.append([-(4*a + c + 1), -(4*b + c + 1)])
    clauses.extend([[453], [1074], [1391]])
    out.mkdir(parents=True, exist_ok=False)
    cnf = out / "four.cnf"
    writelines(cnf, [f"p cnf {4*n} {len(clauses)}"] +
               [" ".join(map(str, row)) + " 0" for row in clauses])
    check_formula(cnf.read_bytes(), check_drawing())
    jsonout(out / "geometry.json", dict(source=sha256(DRAWING), json_input=sha256(INPUT),
                                         vertices=n, edges=len(pairs), upper=upper, cnf=sha256(cnf)))


if __name__ == "__main__":
    generate(__doc__, CASES, CASES_SHA256, partition(), prepare, ["--sat", "--forcephase"])
