"""Check documented options against the interfaces and run the small tutorial."""

import argparse
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fab import build_parser
from geometry import read, require


def source(relative):
    return (ROOT / relative).read_text(encoding="utf8")


def section(text, title):
    marker = "## " + title + "\n"
    require(marker in text, f"missing heading {title}")
    return text.split(marker, 1)[1].split("\n## ", 1)[0]


def check_links():
    for path in (ROOT / "README.md", ROOT / "tests/README.md", *(ROOT / "docs").glob("*.md")):
        for target in re.findall(r"\]\(([^)]+)\)", source(path)):
            file, _, anchor = target.partition("#")
            dest = path.parent / file if file else path
            require(dest.is_file(), f"missing link {target} in {path}")
            if anchor:
                headings = re.findall(r"^#+ (.+)$", source(dest), re.M)
                require(anchor in [h.lower().replace(" ", "-") for h in headings],
                        f"missing section {target} in {path}")


def check_options(title, expected, doc):
    documented = set(re.findall(r"--([a-z0-9][a-z0-9-]*)", section(doc, title)))
    missing = expected - documented - {"help", "version"}
    require(not missing, f"undocumented in {title} {sorted(missing)}")
    return len(expected - {"help", "version"})


def check_python():
    doc = source("docs/commands.md")
    parser = build_parser()
    commands = next(a.choices for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    total = 0
    for name, command in commands.items():
        expected = {flag[2:] for flag in command._option_string_actions if flag.startswith("--")}
        total += check_options(name, expected, doc)
    build_flags = set(re.findall(r'add_argument\("--([a-z-]+)', source("build.py")))
    total += check_options("Build", build_flags, doc)
    for line in (source("README.md") + "\n" + section(doc, "Installation check")).splitlines():
        if line.startswith("python fab.py "):
            parser.parse_args(shlex.split(line)[2:])
    print("PASS", len(commands), "commands and", total, "Python option entries", flush=True)


def check_native():
    doc = source("docs/native.md")
    groups = [
        ("FabGen", "fabgen/fabgen.cpp", r'(?:value\(|a == )"--([\w-]+)'),
        ("FabSolver", "fabsolver/engine.hpp", r'str(?:n)?cmp\(arg, "--([\w-]+)'),
        ("CUDA and Metal racers", "cuda/gpu_racer.cu", r'key == "--([\w-]+)'),
        ("CUDA and Metal racers", "metal/metal_racer.mm", r'key == "--([\w-]+)'),
        ("CUDA colouring helper", "cuda/gpu_colour.cu", r'o\.(?:str|has|u|num)\("([\w-]+)"'),
    ]
    total = 0
    for title, file, pattern in groups:
        options = set(re.findall(pattern, source("native/" + file)))
        require(options, f"no option definitions found in {file}")
        total += check_options(title, options, doc)
    print("PASS", total, "native option entries across five executables", flush=True)


def check_example():
    manual = source("docs/commands.md")
    formats = section(manual, "Drawing and deck formats")
    drawing = re.search(r"```json\n(.*?)\n```", formats, re.S).group(1)
    text = section(manual, "Installation check")
    commands = [shlex.split(line) for line in text.splitlines() if line.startswith("python fab.py ")]
    require(len(commands) == 4, "incomplete tutorial")
    with tempfile.TemporaryDirectory(prefix="Fab example ") as tmp:
        folder = Path(tmp)
        (folder / "path.json").write_text(json.dumps(json.loads(drawing)))
        for args in commands:
            result = subprocess.run(
                [sys.executable, "-B", ROOT / "fab.py", *args[2:]],
                cwd=folder, capture_output=True, text=True, timeout=45,
            )
            require(result.returncode == 0, f"{args} {result.stderr[-400:]}")
            if args[2] == "info":
                require("vertices 3 edges 2" in result.stdout, "tutorial counts")
        require(len(read(folder / "checked-path/holes.json")["checks"]) == 3, "tutorial holes")
        require("rows 3" in (folder / "path-pool/pool.fgu").read_text().splitlines(), "tutorial pool")
    print("PASS links and end-to-end three-point tutorial", flush=True)


if __name__ == "__main__":
    check_links()
    check_python()
    check_native()
    check_example()
