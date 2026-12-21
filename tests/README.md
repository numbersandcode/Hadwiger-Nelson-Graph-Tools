# Reproducing the checks

Run these commands from the project root. The short suite uses one native search at a time and creates its working files in temporary directories. The replay reads the supplied starter and test data. It runs offline.

```text
python build.py
python tests/run.py
```

## Tested configurations

On 21 December 2026, fresh builds on all three systems below passed the short suite. The checks covered all 440 deletion colourings, native cube proofs, recovery after an interruption and the Galán replay. Both accelerator runs included the CPU tests. The large external proof checks run separately. The macOS and Ubuntu builds used `--jobs 2` and the same source archive.

| System | Toolchain | Build and test |
| --- | --- | --- |
| Windows x64 | Python 3.13.17, Clang 23.1.7, CUDA 13.5 | `python build.py --cuda` then `python tests/run.py --cuda` |
| Ubuntu 26.04.1 x86-64 | Python 3.14.4, GCC 15.2 | `python3 build.py --jobs 2 --portable` then `python3 tests/run.py` |
| macOS 27.3 arm64 | Python 3.14.10, Apple Clang 21 | `python3 build.py --jobs 2 --metal --cxx /usr/bin/clang++` then `python3 tests/run.py --metal` |

In an earlier comparison, all three systems produced byte-identical formulas for G440 and G446-01. To compare your build, use a fresh directory for each formula and compare the SHA-256 digests with those in the proof guides.

```text
python tests/split440.py prepared-440 --prepare-only
python tests/split446.py prepared-446 --prepare-only
```

The C++20 joiner also produced the same binary proof on all three systems for a two-case example with two Boolean variables. Binary lrat-trim accepted it on Windows. The native CPU and GPU searches can take different paths on different systems. Check any returned colouring directly.

## What the suite checks

| Command | Coverage |
| --- | --- |
| `python tests/decisions.py` | Compare DFS, CDCL, cube-and-conquer and race with exhaustive enumeration on nine small graphs. Exercise relabelling, isolated vertices, partial-colouring extension, input formats, warm starts, edge sidecars, the two residue filters, translation counts, reported shard coverage, pending cases and invalid solver output. |
| `python tests/documentation.py` | Check links, compare option names with the Python and native parsers, parse the tutorial commands and run the three-point example. |
| `python tests/native_cli.py` | Exercise native help, numeric input rejection, checkpoint reuse, a mismatched checkpoint, telemetry, a partial verdict, the worker label and native LRAT self-checks on K₅ and the 11- and 23-vertex Mycielski graphs. Compare scalar and bitboard impact branching. Check both hybrid graph sizes, actual CDCL continuations, orbit clauses and pairs of worker receipts. |
| `python tests/check.py` | Run point and orbit searches. Load G440 and G446-01 together, check duplicate starts, contributors, omission rows and exported indices. Reject invalid starts, insufficient ring budgets, inconsistent rows, altered pools, repeated sites, invalid moves and existing outputs. |
| `python tests/replay.py --all-pairs --generator` | Reconstruct 24 placements and five historical pools. Exercise a shared ring pool with three distinct 449s. Check the three 446s, compare the 925-site native input byte for byte and run bounded FabGen searches. |
| `python tests/run.py --cuda` | Include both the CUDA racer on a 128-vertex circulant and an independent readback of the generator helper’s five-colour output on K₅. |
| `python tests/run.py --metal` | Include the Metal racer on the same circulant. |

The formula tests enumerate all Boolean assignments for three two-colour examples. They also compare the formula with direct enumeration on all 64 labelled four-vertex graphs for each of two, three and four colours. A separate test compares exact edges on a mixed point set before and after translation and seven rotations. Tests of the external solver and checker protocol use controlled responses, including failed statuses and file changes. They do not require external executables. The K₅ test runs the actual built-in proof generator and checker.

The CUDA and Metal test commands require the corresponding accelerator build. Each checks malformed seed files and the best conflict count on K₅ with 2,048 walkers.

## The Galán sequence

Run `python tests/replay.py --all-pairs` from the repository root with Python 3.11 or later. This check needs only the standard library. It reconstructs selected paths using saved seeds and moves. A fresh search may follow a different path.

The first `peel --style support` command imposes sevenfold rotational symmetry automatically. It combines the [640 starting points](../examples/galan640.json) with six copies rotated about the origin in steps of 2π/7. The script checks all 1,520 distinct sites before the first removal. Use the original 640 points as input because the support rule counts how many points of each orbit were present in that drawing.

The search keeps the centre fixed and removes or exchanges whole orbits of seven points. The replay uses `move --rings` for these exchanges. Once each branch reaches its chosen 449-vertex drawing, the script omits `--rings` to allow individual point deletions. The symmetry constraint applies only to the point set. Colourings remain unrestricted.

The search on 19 December 2026 yielded 165 saved drawings on 449 vertices with sevenfold symmetry. The three 446-vertex drawings below represent two abstract graphs. The replay compares exact coordinates. It does not test graph isomorphism.

The independent distance check multiplies the difference polynomial by its conjugate modulo x²¹ − 1. A separate test for vanishing at ζ uses the 3 by 7 grid of coefficient indices. This checks every one of the 99,235 pairs in each final drawing without using the production modular filter.

| Drawing | Vertices | Unit edges | Checked single-deletion four-colourings |
| --- | ---: | ---: | ---: |
| G446-01 | 446 | 2,184 | 446 |
| G446-02 | 446 | 2,184 | 446 |
| G446-03 | 446 | 2,198 | 446 |

1. Start with the 640 points. The support rule with seed 11 gives orders 638 and 617. Continue from 617 with degree seeds 909 and 1250 to obtain 568 and 554, then use the shuffle rule with seed 1601 to obtain 547.
2. Replay the recorded orbit removals and exchanges through 470, 463, a second 463, 456 and 449. Of the 449 points in G449-001, 313 belong to the original drawing and another 122 belong to its rotations. The other 14 form two additional orbits.
3. Replay the order-preserving exchanges and individual deletions on each branch. One branch removes two points at once. Check the point set, edge count and supplied five-colouring at each step.
4. Reconstruct the successive pools of 2,353, 2,738, 3,060, 3,452 and 4,215 sites. For each enlargement the fixtures specify the union of the contributing drawings by orbit representatives in the preceding pool. The replay partitions that union to exercise the relative-drawing interface. It retains the previous pool as ambient sites.
5. Restore the vertex order of G456-004 and check 456 omission rows. With seed 321604, select 46 high-contact orbits and 21 further orbits from 428 available outside orbits. Compare the resulting 925-site native input with the recorded SHA-256 digest. In the native test, check that FabGen accepts all rows, starts a 5/4 search, writes a checkpoint and exports a deck.
6. Restrict deletion colourings to obtain 65 whole-orbit omissions. Sample 5/4 exchanges and check cardinality, symmetry, distinctness and initial assignments.

The recorded moves make the reconstruction deterministic. The short generator test checks execution and file formats. The number of candidates generated in five seconds depends on the machine. Rediscovering a particular reduction in that interval is not a test requirement.

## External proof for G440

Follow the [G440 guide](../docs/proof440.md) for the 440-point drawing in the paper. The [K21 file](data/G440.k21) supplies the original coordinates and five-colouring. The [JSON file](data/G440.json) gives the same points in the 21st-root basis. Unlike the Galán examples, this drawing comes from the reduction starting with Shukla's graph. The short suite reconstructs the 8,839-clause formula, checks its archived digest and checks the [3,471 decision paths](data/G440.icnf) used in the new run. It verifies a [four-colouring](data/G440.txt) for each of the 440 single-vertex deletions. Solving the cases and checking the combined proof are separate operations.

The scripts `split440.py` and `split446.py` accept `--prepare-only` for a formula and geometry record without a solver. Both use [proof_cases.py](proof_cases.py) for the external runs and [join446.cpp](join446.cpp) for proof assembly. Their formulas and decision paths are specific to each drawing.

## External proof for G446-01

Use the [certificate guide](../docs/proof446.md) to recheck a saved LRAT or generate a new one. These are separate, opt-in operations. The short suite checks the complete encoding, rejects altered clauses and verifies the structure of the 3,705-case partition. It does not invoke the external tools.

[G446-01.json](data/G446-01.json) fixes the exact point order and a proper five-colouring. The replay checks it against the route reconstructed from the Galán starter. [G446-01.icnf](data/G446-01.icnf) contains the signed decisions used to divide the computation. The final LRAT is checked on the original four-colour formula, with no decisions appended.

## Restarting an interrupted proof run

For either `split440.py` or `split446.py`, repeat the original command with the same output directory and add `--resume`. Wait for previous workers to exit first. The driver stops assigning cases after a failure, allowing at most the already submitted cases to finish. It appends receipts in completion order. The joiner uses case numbers.

Resuming requires the original `case-inputs.json`, solver and checker digests, solver options, partition and formula. You may change `--jobs` and `--seconds`. The driver reconstructs the formula and checks each logged case against its formula digest, fragment size and SHA-256. It checks an unlogged fragment with the external checker before adopting it. A missing or changed logged fragment, malformed receipt or different input stops the run. Keep the interrupted directory for diagnosis and start a new directory if its contents cannot be recovered.

Resume applies only to interrupted runs made by this version. A finished proof or a preparation-only directory is ineligible. In `split.json`, `reused` counts accepted receipts and `seconds` covers the latest invocation. The combined proof still needs the external check against the unsplit formula.

## Fixture format

[route.json](data/route.json) stores parent identifiers, removals by index in the sorted parent, incoming point or orbit representatives, five-colourings in sorted order, edge counts and expected digests. Graph digests use compact JSON of lexicographically sorted coefficient rows. Pool digests likewise fix the sorted site sets. The final native digest also fixes the serialization of edges, permutations and omission rows.

The five `.txt` files in `data/` contain one partial colouring per line. Row i has a dot at index i, counting from zero. The 440 rows follow the K21 vertex order. The 446 rows use the sorted coordinates of their respective drawing. The 456 rows use the order specified by `order456`. Only the regression tests read these files.

## Optional longer CPU decision

```text
python tests/replay.py --all-pairs --solve-446 decision-446
```

Choose a new directory for each attempt. This rebuilds the drawing from the test data and runs DFS on G446-01 with seed 111026, two threads, a 700-second per-case limit and a 720-second work budget. The command checks a fresh five-colouring on every edge and leaves the solver logs and saved drawing in the chosen directory. A slower machine may exhaust the time budget. The test then reports an incomplete decision.

A five-colouring establishes an upper bound. A deletion colouring applies only to the indicated subgraph. The replay checks the variable and clause counts of the four-colour CNF for each 446 and reconstructs all clauses for G446-01. The optional DFS decision does not generate or verify an LRAT proof.

### Reference result for G446-01

Three runs with the parameters above used the archived drawing once and the reconstructed drawing twice. All had placement digest `a609c5c5924a82f79b018c76dd9bac03f6565ea1b7f05a32d75e9faae24a1910`. All three returned a negative four-colour decision after 554,515,559 nodes in 576 subproblems. A fresh five-colouring passed the edge check each time. The solver reported 275, 254 and 285 seconds, rounded to the nearest second, on Windows x64 with Clang 23.1.7. These timings describe these runs only. Neither timing nor node count is a condition for passing the test.
