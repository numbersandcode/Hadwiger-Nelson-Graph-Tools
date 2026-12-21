"""Build FabGen and FabSolver in bin/ with optional CUDA or Metal coloring tools."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "native"
WIN = os.name == "nt"
APPLE = sys.platform == "darwin"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    default = "clang++" if WIN or APPLE else "g++"
    p.add_argument("--cxx", default=os.environ.get("CXX", default), help="C++ compiler executable")
    p.add_argument("--jobs", type=int, choices=range(1, 5), default=1,
                   help="concurrent CPU compiler processes (default 1)")
    p.add_argument("--portable", action="store_true", help="avoid host tuning on Linux and macOS")
    p.add_argument("--wrapper", help="optional compiler environment launcher")
    p.add_argument("--cuda", action="store_true", help="also build gpu_racer and gpu_colour with nvcc")
    p.add_argument("--arch", default="native", help="CUDA architecture")
    p.add_argument("--metal", action="store_true", help="also build metal_racer on macOS")
    p.add_argument("--accelerator-only", action="store_true", help="skip rebuilding the CPU tools")
    args = p.parse_args()
    if args.metal and not APPLE:
        p.error("Metal requires macOS")
    if args.accelerator_only and not (args.cuda or args.metal):
        p.error("choose --cuda or --metal")
    out = ROOT / "bin"
    out.mkdir(exist_ok=True)

    def run(*cmd):
        print(" ".join(map(str, cmd)), flush=True)
        command = ([args.wrapper] if args.wrapper else []) + list(map(str, cmd))
        subprocess.run(command, cwd=SRC, check=True, timeout=420,
                       creationflags=0x08004000 if WIN else 0)

    flags = ["-O3", "-std=c++20", "-I.", "-Isc", "-DFABSOLVER_V7_BRIDGE"]
    if WIN:
        flags.extend(["-mavx2", "-mbmi2", "-mpopcnt", "-D_CRT_SECURE_NO_WARNINGS"])
    else:
        flags.append("-pthread")
        if not args.portable:
            flags.append("-mcpu=native" if platform.machine() in ("arm64", "aarch64") else "-march=native")
        elif platform.machine().lower() in ("amd64", "x86_64"):
            flags.extend(["-mavx2", "-mbmi2", "-mpopcnt"])
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        def dest(name):
            return Path(tmp) / (name + (".exe" if WIN else ""))

        binaries = []
        if not args.accelerator_only:
            run(args.cxx, "--version")
            def compile_object(source):
                obj = Path(tmp)/(source.stem + (".obj" if WIN else ".o"))
                run(args.cxx, *flags, "-c", source.relative_to(SRC), "-o", obj)
                return obj

            sources = [file for file in sorted((SRC/"sc").glob("*.cpp")) if file.name != "hitset.cpp"]
            # Preserve the link order even when compilation finishes out of order.
            with ThreadPoolExecutor(args.jobs) as pool:
                objects = list(pool.map(compile_object, sources))
            for name, version in (("fabgen", "5_3_1"), ("fabsolver", "8_6_1")):
                exe = dest(name + "_v" + version)
                run(args.cxx, *flags, f"{name}/{name}.cpp", *objects, "-o", exe)
                binaries.append(exe)
        if args.cuda:
            for name, extra in [("gpu_racer", ["sc/graph.cpp"]), ("gpu_colour", [])]:
                run("nvcc", "-O3", "-std=c++20", "-arch="+args.arch, "-I.", "-Isc",
                    "cuda/"+name+".cu", *extra, "-o", dest(name))
                binaries.append(dest(name))
        if args.metal:
            run(args.cxx, "-O3", "-std=c++20", "-fobjc-arc", "-I.", "-Isc",
                "metal/metal_racer.mm", "sc/graph.cpp", "-framework", "Foundation",
                "-framework", "Metal", "-o", dest("metal_racer"))
            binaries.append(dest("metal_racer"))
        for f in binaries:
            f.replace(out/f.name)
        # Retain prior targets only if this build knows them and their bytes still match.
        known = ("fabgen_v5_3_1", "fabsolver_v8_6_1", "gpu_racer", "gpu_colour", "metal_racer")
        manifest = out / "binaries.json"
        previous = json.loads(manifest.read_text(encoding="utf8")) if manifest.is_file() else {}
        hashes = {}
        for target in known:
            f = out / dest(target).name
            if f.is_file():
                digest = hashlib.sha256(f.read_bytes()).hexdigest()
                if dest(target) in binaries or previous.get(f.name) == digest:
                    hashes[f.name] = digest
        (out/"binaries.json").write_text(json.dumps(hashes, indent=2)+"\n", encoding="utf8")
        print("BUILT", *hashes, flush=True)


if __name__ == "__main__":
    main()
