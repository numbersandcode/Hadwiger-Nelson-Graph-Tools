"""Run the bounded test suite, optionally with a locally built accelerator."""

import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--metal", action="store_true")
    args = parser.parse_args()
    options = [f"--{key}" for key, value in vars(args).items() if value]
    for name, flags in [
        ("documentation", []),
        ("decisions", []),
        ("native_cli", options),
        ("check", options),
        ("replay", ["--all-pairs", "--generator"]),
    ]:
        print(f"Running {name}", flush=True)
        subprocess.run([sys.executable, "-B", HERE / (name + ".py"), *flags], check=True)
    print("PASS all suites")


if __name__ == "__main__":
    main()
