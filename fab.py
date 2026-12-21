"""Search unit-distance graphs by exchanging points or sevenfold orbits, test colorings and verify proofs."""

import argparse
import math
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent / "lib"))
from core import close, digest, edges, jsonout, minus, points, require_binary, search, validate_sites
from shards import merge_shards
from proof import add_arguments as add_proof_arguments, certify
from geometry import ZERO, point_peel, pool, read, require, rotate
from walk import batch, collect, fingerprint, five, omissions, save_deck


PATH_HELP = {
    "graph": "exact drawing",
    "base": "parent drawing",
    "folder": "prepared pool directory",
    "input": "drawing or deck",
    "universe": "closed pool of candidate points including the parent",
    "holes": "whole-orbit omission bank",
    "run": "generator output directory",
    "out": "new output file",
    **{(command, "out"): "new output directory" for command in ("upper", "pool", "search", "test")},
}


class CommandHelp(argparse.ArgumentDefaultsHelpFormatter):
    """Show numeric and named defaults, omitting unset paths and switches."""

    def _get_help_string(self, action):
        if action.default is None or isinstance(action.default, (bool, list, Path)):
            return action.help
        return super()._get_help_string(action)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    sub = parser.add_subparsers(dest="action", required=True)

    def command(name, help_text, *paths):
        p = sub.add_parser(
            name, help=help_text, description=help_text, allow_abbrev=False,
            formatter_class=CommandHelp,
        )
        for path in paths:
            p.add_argument(path, help=PATH_HELP.get((name, path), PATH_HELP.get(path, path)))
        return p

    def seed(p):
        p.add_argument("--seed", type=int, default=1, help="nonnegative random seed")

    def budget(p, generator=False):
        seed(p)
        threads = "generator threads, 1 to 1024" if generator else "CPU threads, 1 to 512"
        p.add_argument("--threads", type=int, default=1, help=threads)
        p.add_argument("--hard", type=int, default=15, help="per-case limit in seconds")
        p.add_argument("--seconds", type=int, default=120, help="budget in seconds before stopping")

    command("info", "Count exact unit edges, symmetry and degree.", "graph")
    p = command("overlay", "Union of seven turns or two specified drawings.", "base", "out")
    p.add_argument("--second", help="union the first with one rotation of this other drawing")
    p.add_argument("--turn", type=int, help="sevenths of a turn for --second, normally one")
    p.add_argument("--hub", type=int, help="zero-based index in base to move to the origin")
    p = command("move", "Exchange chosen point indices or whole ring representatives.", "base", "out")
    p.add_argument("--remove", type=int, nargs="+", default=[], help="indices in base")
    p.add_argument("--add", type=int, nargs="+", default=[], help="indices in --ambient")
    p.add_argument("--ambient", help="exact point file to use for incoming indices")
    p.add_argument("--rings", action="store_true", help="use complete noncentral orbits")
    p = command("upper", "Seek a five-colouring of a saved proposal.", "base", "out")
    seed(p)
    p.add_argument("--threads", type=int, default=1, help="CPU threads, 1 to 512")
    p.add_argument("--seconds", type=int, default=20, help="search budget in seconds")
    p = command("peel", "Propose smaller subsets of a rotation closure or point set.", "base", "out")
    seed(p)
    p.add_argument("--sizes", type=int, nargs="+", required=True, help="target vertex counts")
    p.add_argument(
        "--style", choices=["support", "degree", "shuffle", "points"], default="degree",
        help="deletion rule",
    )
    p = command("pool", "Prepare one site table for one or more starting graphs.", "base", "out")
    seed(p)
    p.add_argument("--start", action="append", default=[], metavar="FILE",
                   help="additional starting graph, repeatable")
    p.add_argument("--start-list", help="list of additional starts, paths relative to the list")
    p.add_argument("--relative", action="append", default=[], help="contribute points only, repeatable")
    p.add_argument("--list", help="point contributors only, paths relative to the list")
    p.add_argument("--ambient", help="retain these pool sites without counting them for growth")
    d = p.add_mutually_exclusive_group()
    d.add_argument("--directions", help="grow by the rotated unit directions of this seed")
    d.add_argument("--wide", action="store_true", help="grow with 546 module directions")
    p.add_argument("--rings", action="store_true", help="require symmetric starts and complete the pool")
    p.add_argument("--holes", help="single-vertex omissions for the positional base only")
    p.add_argument("--keep", type=int, help="outside ring budget for the smallest starting graph")
    p.add_argument("--core", type=int, help="high-contact rings to fix after reserving all starts")
    p.add_argument("--incoming", type=int, help="largest incoming width for --keep, 1 to 6")
    p = command("search", "Run FabGen and export finds and deferred cases.", "folder", "out")
    budget(p, generator=True)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--moves", help="whole rings out/in, e.g. 2/1,3/2,2/2. Omit for point moves")
    mode.add_argument("--mix", action="store_true", help="also try lateral single points and growth")
    p.add_argument("--descent", action=argparse.BooleanOptionalAction, default=None,
                   help="try orbit deletions before --moves (default on)")
    p.add_argument("--rows", type=int, default=4, help="target rows per deletion (default 4)")
    p.add_argument("--tabu", type=int, default=40000, help="tabu iteration budget (default 40000)")
    p.add_argument("--walk", type=int, default=150000, help="walk budget (default 150000)")
    p.add_argument("--max-finds", type=int, default=300, help="stop after this many finds (default 300)")
    p.add_argument("--chaos", type=float, help="random stage seconds per base (40 with --mix, else 0)")
    p.add_argument("--bridges", action="store_true", help="enable native bridge screening")
    p.add_argument("--kempe-bank", action="store_true", help="expand deletion rows by Kempe interchanges")
    p.add_argument("--gpu", action="store_true", help="use optional CUDA colour helper")
    command("collect", "Re-export a stopped native run to a fresh deck.", "folder", "run", "out")
    p = command("omit", "Propose each point deletion or each whole-ring deletion.", "base", "out")
    p.add_argument("--rings", action="store_true", help="use complete noncentral orbits")
    p = command(
        "sample",
        "Sample wider exchanges using validated ring omissions.",
        "base",
        "universe",
        "holes",
        "out",
    )
    seed(p)
    p.add_argument("--insert", type=int, required=True, help="incoming orbits, 1 to 12")
    p.add_argument("--net", type=int, choices=[0, 1, 2], default=1, help="net orbits removed")
    p.add_argument("--attempts", type=int, default=6000, help="number of exchange attempts")
    p.add_argument("--limit", type=int, default=120, help="maximum proposals to retain")
    p = command("test", "Check a graph or candidate deck with a bounded solver.", "input", "out")
    budget(p)
    p.add_argument(
        "--backend", choices=["dfs", "race", "cdcl", "cnc", "gpu_racer", "metal_racer"], default="dfs",
        help="four-colour search engine",
    )
    p.add_argument("--iterations", type=int, default=340000, help="accelerator iterations per walker")
    p.add_argument("--rest", type=float, default=1.1, help="GPU rest as a multiple of solve time")
    proof_parser = command("certify", "Prepare CNF or produce and check an LRAT proof.")
    add_proof_arguments(proof_parser)
    p = command("merge-shards", "Audit matching native shard receipts for complete coverage.")
    p.add_argument("receipts", nargs="+", help="local fabshard-v1 receipt files")
    return parser


def parse_args(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    for k in ["hard", "threads", "seconds", "iterations", "keep", "limit", "attempts"]:
        v = getattr(args, k, None)
        if v is not None and v <= 0:
            parser.error(k + " must be positive")
    if any(getattr(args, k, 0) < 0 for k in ("seed", "rest")) or not math.isfinite(getattr(args, "rest", 0)):
        parser.error("nonnegative seed and finite nonnegative rest required")
    if args.action in ("test", "upper", "search"):
        limit = 1024 if args.action == "search" else 512
        if args.threads > limit:
            parser.error(f"--threads must be at most {limit}")
        if args.seed >= 2**64 or getattr(args, "iterations", 1) >= 2**64:
            parser.error("native seed and iteration count must fit in 64 bits")
    if args.action == "search":
        if args.descent is not None and not args.moves:
            parser.error("--descent and --no-descent require --moves")
        if not 0 <= args.rows <= (2**31 - 1) // 6 or not 1 <= args.max_finds < 2**31:
            parser.error("invalid --rows or --max-finds limit")
        if not all(0 <= value < 2**60 for value in (args.tabu, args.walk)):
            parser.error("--tabu and --walk must be in 0..2^60-1")
        if args.chaos is not None and (args.chaos < 0 or not math.isfinite(args.chaos)):
            parser.error("--chaos requires finite nonnegative seconds")
    if args.action == "overlay" and args.turn is not None and not args.second:
        parser.error("--turn requires --second")
    if args.action == "move" and args.ambient and not args.add:
        parser.error("--ambient requires --add")
    if args.action == "test" and not args.backend.endswith("_racer") and (
            args.iterations != 340000 or args.rest != 1.1):
        parser.error("--iterations and --rest apply only to accelerator backends")
    return args


def do_info(args):
    g = points(args.graph)
    e = edges(g)
    deg = [0] * len(g)
    for i, j in e:
        deg[i] += 1
        deg[j] += 1
    print(
        "vertices",
        len(g),
        "edges",
        len(e),
        "min-degree",
        min(deg),
        "closure",
        len(close(g)),
        "centre",
        ZERO in g,
        "id",
        fingerprint(g),
    )


def do_overlay(args):
    g = points(args.base)
    require(args.hub is None or 0 <= args.hub < len(g), "invalid centre index")
    hub = ZERO if args.hub is None else g[args.hub]
    g = [minus(x, hub) for x in g]
    if args.second:
        h = [minus(x, hub) for x in points(args.second)]
        union = set(g) | set(rotate(h, 1 if args.turn is None else args.turn))
    else:
        union = close(g)
    jsonout(
        args.out,
        dict(
            points=validate_sites(sorted(union)),
            options=vars(args),
            hub=hub,
            inputs=[digest(p) for p in [args.base, args.second] if p],
        ),
    )
    print("sites", len(union))


def do_move(args):
    g = points(args.base)
    table = points(args.ambient) if args.ambient else []
    require(args.remove or args.add, "specify removals or additions")
    require(
        all(0 <= i < len(g) for i in args.remove) and all(0 <= i < len(table) for i in args.add),
        "invalid move indices or missing ambient table",
    )
    gone = {g[i] for i in args.remove}
    new = {table[i] for i in args.add}
    width = 7 if args.rings else 1
    if args.rings:
        require(close(g) == set(g) and ZERO in g, "expected closed base with centre")
        gone, new = close(gone), close(new)
    require(
        len(gone) == width * len(args.remove)
        and len(new) == width * len(args.add)
        and new <= set(table)
        and not (new & set(g)),
        "repeated, incomplete or existing groups",
    )
    result = [v for v in g if v not in gone] + sorted(new)
    require(result, "empty move result")
    jsonout(
        args.out,
        dict(
            points=result,
            options=vars(args),
            source=digest(args.base),
            ambient=digest(args.ambient) if args.ambient else None,
        ),
    )
    print(len(result), "points", len(edges(result)), "unit edges")


def do_upper(args):
    g = points(args.base)
    out = Path(args.out)
    e = edges(g)
    if e:
        require_binary("fabsolver_v8_6_1")
    out.mkdir()
    w = five(out, g, e, args.threads, args.seed, args.seconds, negative=False)
    require(w is not None, "upper witness unresolved")
    jsonout(out / "graph.json", dict(points=g, colouring=w, source=digest(args.base)))
    print("Checked five-colouring only")


def do_peel(args):
    from rings import pack

    g = points(args.base)
    deck = (
        point_peel(g, args.sizes, args.seed) if args.style == "points" else pack(g, args.seed, args.style, args.sizes)
    )
    save_deck(args.out, deck, args.base, vars(args))


def do_omit(args):
    save_deck(args.out, omissions(points(args.base), args.rings), args.base, vars(args))


def listed_drawings(path):
    p = Path(path)
    lines = p.read_text(encoding="utf-8-sig").splitlines()
    return [str(p.parent / line.strip()) for line in lines if line.strip()]


def do_pool(args):
    if args.start_list:
        extra = listed_drawings(args.start_list)
        require(extra, "empty start list")
        args.start.extend(extra)
    if args.list:
        args.relative.extend(listed_drawings(args.list))
    pool(args)


def do_search(args):
    folder = Path(args.folder)
    meta = read(folder / "pool-meta.json")
    require(isinstance(meta, dict) and isinstance(meta.get("options"), dict), "invalid pool metadata")
    require(
        meta["sites"] == digest(folder / "pool.json")
        and meta["fgu"] == digest(folder / "pool.fgu"),
        "pool changed since preparation",
    )
    args.pool = str(folder / "pool")
    if args.moves is not None:
        require(re.fullmatch(r"[1-8]/[1-6](,[1-8]/[1-6])*", args.moves), "invalid out/in list")
        require(meta["options"]["rings"], "use a ring pool with --moves")
        width = meta["options"]["incoming"]
        if width:
            require(
                all(int(t.split("/")[1]) <= width for t in args.moves.split(",")),
                "requested width exceeds pool budget",
            )
    search(args)
    collect(folder, args.out, Path(args.out) / "deck.json")


def do_collect(args):
    collect(args.folder, args.run, args.out)


def do_sample(args):
    from multiswap import propose

    deck = propose(
        args.base, args.universe, args.holes, "trial", args.insert, args.limit,
        args.seed, args.attempts, args.net,
    )
    save_deck(args.out, deck, args.base, vars(args))


def do_test(args):
    batch(args)


COMMANDS = {
    "info": do_info,
    "overlay": do_overlay,
    "move": do_move,
    "upper": do_upper,
    "peel": do_peel,
    "omit": do_omit,
    "pool": do_pool,
    "search": do_search,
    "collect": do_collect,
    "sample": do_sample,
    "test": do_test,
    "certify": certify,
    "merge-shards": merge_shards,
}


def cli():
    args = parse_args()
    COMMANDS[args.action](args)


if __name__ == "__main__":
    try:
        cli()
    except (OSError, ValueError, KeyError, IndexError, RuntimeError, TypeError, OverflowError) as e:
        if sys.flags.dev_mode:
            raise
        raise SystemExit(f"fab.py error: {e}")
