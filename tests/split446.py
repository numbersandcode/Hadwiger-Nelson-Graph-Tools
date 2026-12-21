"""Generate checked LRAT fragments for the fixed G446-01 partition."""

from pathlib import Path
import subprocess
import sys

from proof_cases import generate, read_partition
from proof446 import DRAWING, check_drawing, check_formula

ROOT = Path(__file__).resolve().parents[1]
CASES = DRAWING.with_suffix(".icnf")
CASES_SHA256 = "06ca974de145ad43e82159c9bdeb06bc608063895927ae70a73d75ce81fc18d3"


def partition():
    return read_partition(CASES, CASES_SHA256, 1784, 3705)


def prepare(out):
    subprocess.run([sys.executable, "-B", ROOT / "fab.py", "certify", DRAWING,
                    out, "--prepare-only"], check=True)
    check_formula((out / "four.cnf").read_bytes(), check_drawing())


if __name__ == "__main__":
    generate(__doc__, CASES, CASES_SHA256, partition(), prepare,
             ["--sat", "--forcephase", "--plain"])
