# Python command reference

[Project overview](../README.md) · [Native programs](native.md) · [Reproduction and tests](../tests/README.md)

Run `python fab.py COMMAND --help` for the syntax of one command. Use the full option names. All indices are zero-based. Names in capitals are arguments you supply. A file argument may be relative or absolute. An output must have a new name in an existing directory. The exception is `certify`, which can also create intermediate directories.

## Choosing a command

| Input | Result | Command |
| --- | --- | --- |
| A drawing | Counts and a placement identifier | [info](#info) |
| One or two drawings | A union under rotation | [overlay](#overlay) |
| Specific points to exchange | A new drawing | [move](#move) |
| A drawing and target orders | A deck of progressively smaller subsets | [peel](#peel) |
| A potential parent | Deletion cases for a colouring bank | [omit](#omit), then [test](#test) |
| A family of drawings | A table of allowed positions | [pool](#pool) |
| A pool | Native proposals and deferred cases | [search](#search) |
| A stopped run | Another copy of the exported deck | [collect](#collect) |
| A whole-orbit omission bank | A bounded sample of wider exchanges | [sample](#sample) |
| A drawing or a deck | Four-colour decisions and provisional parents | [test](#test) |
| A drawing without a five-colouring | An upper-bound witness | [upper](#upper) |
| A drawing with a five-colouring | A four-colour formula or a checked LRAT proof | [certify](#certify) |
| Native receipts from one partition | Check disjoint coverage | [merge-shards](#merge-shards) |

## Build

```text
python build.py [--jobs N] [--portable] [--cxx COMPILER] [--wrapper PROGRAM] [--cuda] [--arch ARCH] [--metal] [--accelerator-only]
```

| Option | Meaning |
| --- | --- |
| `--cxx` | C++ compiler executable. Defaults to `CXX` if set, otherwise `clang++` on Windows and macOS or `g++` elsewhere. |
| `--jobs` | Compile shared CPU objects with 1 to 4 compiler processes (default 1). The two executables link in sequence. |
| `--portable` | Skip host-specific CPU tuning. On x86-64 this selects AVX2, BMI2 and POPCNT, already the Windows baseline. On Arm use the compiler defaults. CUDA architecture is set separately. |
| `--wrapper` | One executable prepended to each compiler invocation. It receives the compiler and its arguments. |
| `--cuda` | Build the NVIDIA racer and the separate CUDA colouring helper with `nvcc`. |
| `--arch` | Value for the CUDA compiler's `-arch` option. Defaults to `native`. |
| `--metal` | Build the Apple Metal racer on macOS. |
| `--accelerator-only` | Skip both CPU programs. Requires at least one accelerator option. Use after a CPU build. |

By default the build compiles one file at a time. With `--jobs` it can compile shared CPU sources in parallel. It places completed executables in `bin/` and records SHA-256 digests in `bin/binaries.json` for the targets built and any unchanged, previously recorded Fab binaries. An existing accelerator stays in place on a CPU-only rebuild. Rebuild it too after changing shared native code.

## Drawing and deck formats

See [the coordinate and formula conventions](algebra.md) for the mathematics behind these formats.

A drawing can be a JSON array of sites or an object with a `points` array. Each site is a row of twelve integers between −100000 and 100000. For ζ a primitive 21st root, the row represents (a₀ + a₁ζ + ⋯ + a₁₁ζ¹¹)/7. Repeated points are invalid. This three-point example is a path with two unit edges.

```json
{
  "points": [
    [0,0,0,0,0,0,0,0,0,0,0,0],
    [7,0,0,0,0,0,0,0,0,0,0,0],
    [14,0,0,0,0,0,0,0,0,0,0,0]
  ],
  "colouring": "010"
}
```

The parser also accepts `exact_coordinates`, `points_7x`, `G449_points_7x`, and `vertices` with an `exact7` row per vertex. In the text format the header is `K21 42 12 49 N`, followed by N rows of twelve integers in the 42nd-root basis with denominator 49. A thirteenth integer is ignored. Conversion must give an integral numerator in the denominator-seven convention.

A **deck** is a JSON object with `sites` and `cases`. Each case has a string `name` and a nonempty list of distinct indices `ids`. Within a case, the order of the indices determines the order of its colouring. Optional `warm` strings contain one digit 0–3 per case vertex. They may contain conflicts. A deck can have no cases. The solver reconstructs its edges from the coordinates.

## Installation check

After building the tools, save the [three-point drawing](#drawing-and-deck-formats) as `path.json` in the repository root. Run these commands there with fresh output names.

```text
python fab.py info path.json
python fab.py omit path.json drops.json
python fab.py test drops.json checked-path --hard 2 --seconds 15
python fab.py pool path.json path-pool --holes checked-path/holes.json
```

The first command should report three vertices and two edges. The next two commands generate and test all three single-vertex deletions. The final command imports three partial colourings into `path-pool/pool.fgu`.

## info

```text
python fab.py info GRAPH
```

Print vertex and unit-edge counts, minimum degree, number of sites in the sevenfold closure, presence of the origin and a SHA-256 placement identifier. The identifier uses sorted coordinate rows. Different labellings of the same points give the same identifier. Translation, rotation and abstract isomorphism are separate comparisons.

## overlay

```text
python fab.py overlay BASE OUT [--hub INDEX] [--second OTHER [--turn T]]
```

With one input, form the union of all seven rotations. With `--second`, keep BASE and add just one rotated copy of OTHER. The integer `--turn` is measured in sevenths of a full turn, defaults to 1 and is reduced modulo 7. Negative values reverse the direction. With `--hub`, first subtract the specified BASE point from every point of both drawings. The default centre is the origin. The output contains sorted, distinct points.

## move

```text
python fab.py move BASE OUT [--remove BASE_INDEX ...] [--ambient TABLE --add TABLE_INDEX ...] [--rings]
```

Give at least one removal or insertion. The indices after `--remove` refer to BASE. Those after `--add` refer to the file named by `--ambient`. Surviving points keep their order, followed by the sorted additions. An insertion must be outside the original base. The command rejects repeated groups and empty results.

With `--rings`, BASE must be closed under rotation and contain the origin. One index names all seven points of an orbit. TABLE must contain each entire incoming orbit. The origin cannot be exchanged in this mode.

## peel

```text
python fab.py peel BASE OUT --sizes N ... [--style degree|support|shuffle|points] [--seed S]
```

The required `--sizes` are positive vertex counts. The default `--seed` is 1. All requested levels follow one deletion order.

| `--style` | How the next deletion is selected |
| --- | --- |
| `degree` (default) | Close under rotation. Remove an orbit losing the fewest live edges, with seeded tie-breaking. |
| `support` | Add seven times the number of original points on the orbit to its loss score. |
| `shuffle` | Perturb the edge loss by a random amount in [0,17). |
| `points` | Use BASE directly. Repeatedly delete a vertex of minimum current degree, breaking ties by seed. |

Orbit deletions preserve the origin if present. Each target must be reachable from the closure by deleting seven points at a time. The point rule emits distinct sizes in descending order. The output is a deck. To extract a particular drawing, take the rows of `sites` in the order specified by that case's `ids`.

## omit

```text
python fab.py omit BASE OUT [--rings]
```

Produce a deck with one case per vertex deletion. With `--rings`, omit each complete noncentral orbit in turn. The base must then be closed under rotation. A deletion leaving an empty graph is rejected. Pass the deck to `test`. A successful deletion yields a partial four-colouring with dots at the omitted indices, in original parent order.

## pool

```text
python fab.py pool BASE OUT [--start FILE ...] [--start-list FILE]
    [--relative FILE ...] [--list FILE] [--ambient TABLE]
    [--directions SEED_GRAPH | --wide] [--rings] [--holes BANK]
    [--keep R [--core C] --incoming W] [--seed S]
```

The syntax spans lines for readability. Enter it on one line. The result is a **directory**. Pass `OUT/pool.json` to commands that take a point table. Use OUT itself with `search` and `collect`.

BASE is the first starting graph. Use `--start` to search another drawing in the same pool. For example, these two drawings occupy 534 distinct sites. FabGen tries exchanges on one drawing at a time and can use replacement points from either.

```text
python fab.py pool tests/data/G440.json pair --start tests/data/G446-01.json
python fab.py search pair trial --mix --threads 1 --hard 2 --seconds 30
```

For a larger family, put additional starts in `starts.txt` and drawings that only contribute points in `relatives.txt`. Each list contains one path per nonempty line, relative to the list file. This example grows the union in 546 directions.

```text
python fab.py pool first.json family --start-list starts.txt --list relatives.txt --wide
```

The contact set is the union of all starts and contributors. The four neighbours of a new point can come from different drawings. To reuse a fixed set of candidate sites, omit growth and supply the existing point table with `--ambient`. Any starting points outside that table are also included.

| Option | Effect |
| --- | --- |
| `--start FILE` | Add a starting graph. Repeat for each file. Starts can have different sizes. |
| `--start-list FILE` | Add starts from a nonempty list after all explicit starts. |
| `--relative FILE` | Add points to the contact set without starting a search on this drawing. Repeat for each file. |
| `--list FILE` | Add point contributors from a list. Can accompany `--relative`. |
| `--directions SEED_GRAPH` | Translate by both orientations of each unit edge of this drawing and their seven rotations. |
| `--wide` | Use the fixed 546-direction set instead. |
| `--ambient TABLE` | Retain previous sites after growth. These contribute no extra contacts. |
| `--rings` | Require every start to contain the centre and all seven rotations of its points. Complete the pool under rotation and write a rotation permutation. Contributors may be asymmetric. |
| `--holes BANK` | Import single-point omission rows from `test` for BASE only. Validate against its original ordering and reindex to native order. |
| `--keep R` | Keep R orbits outside the smallest start, reserving any needed by other starts. Requires `--rings` and `--incoming`. |
| `--core C` | Of the remaining slots, fill C with the orbits having the most contacts with the union of starts. Sample the rest without replacement. The default is two thirds of the remaining slots, rounded down. Requires `--keep`. |
| `--incoming W` | Largest allowed incoming width for a trimmed pool, from 1 to min(6,R). The binomial coefficient C(R,W) must be at most 3,000,000. Requires `--keep`. |
| `--seed S` | Seed for sampling the noncore orbits, default 1. |

Without a direction option no growth is performed. With either direction set, keep new sites reached from at least four distinct members of the contact set. The 40,000-site limit applies before trimming. Keep `pool.fgu`, `pool.json` and `pool-meta.json` together. The latter records input digests, base order and, when applicable, the selected representatives.

For example, if the smallest start has 64 rings and the union of starts has 67, `--keep 10` reserves three rings and selects seven more. A budget smaller than three would discard starting points, so the command rejects it.

Starts with identical coordinates in a different order count once. The first ordering is retained. FabGen names the distinct starts `start`, `start2`, `start3` and so on. For multiple starts, `pool-meta.json` and the collected deck both include a `starts` array with each name, the site indices in input order and the source file digest. The `base` field still describes the first drawing.

## search

```text
python fab.py search FOLDER OUT [--moves A/B,... | --mix] [--gpu]
    [--descent | --no-descent] [--rows N] [--tabu N] [--walk N]
    [--max-finds N] [--chaos S] [--bridges] [--kempe-bank]
    [--threads N] [--seed S] [--hard H] [--seconds T]
```

The default search exchanges individual points. `--mix` adds same-size moves, limited growth and random exchanges. Use `--moves 5/4,4/4` on a ring pool to request whole-orbit stages, giving the number out first and the number in second. Use no spaces within the list. Allowed widths are 1–8 out and 1–6 in, subject to any smaller incoming budget in the pool.

All starts share one run and time budget. FabGen skips starts it can four-colour and may spend the available time on smaller graphs first. The log lists each accepted start. Preparing a pool does not establish chromatic numbers.

With `--moves`, the default `--descent` first tries deleting whole orbits from the union of the accepted starts. Use `--no-descent` to begin directly with exchanges on the individual starts. Both switches require `--moves`. For example, to skip deletions and increase the number of rows per hole, run

```text
python fab.py search limited trial --moves 5/4 --no-descent --rows 10 --seconds 600
```

| Search control | Python default | Meaning |
| --- | ---: | --- |
| `--rows` | 4 | Target number of colourings per hole, 0–357,913,941. |
| `--tabu` | 40000 | Local probe steps. |
| `--walk` | 150000 | Walker steps per thread. Both step limits accept integers from 0 through 2⁶⁰−1. |
| `--max-finds` | 300 | Stop after this many finds, 1–2,147,483,647. |
| `--chaos` | 40 with `--mix`, 0 otherwise | Seconds of random moves per eligible base. Zero disables this stage. |
| `--bridges` | off | Enable FabGen’s degree-three and triangle screening. |
| `--kempe-bank` | off | Enrich deletion rows by interchanging two colours on a connected component. |

These are the front end’s limits. Direct [FabGen defaults](native.md#fabgen) differ. The exact native command is recorded in `run.json`.

The wrapper sets `--threads` to 1 by default (range 1–1024), `--seed` to 1, `--hard` to 15 seconds and `--seconds` to 120. The quick and middle solver limits are the smaller of H and 2 or 12 seconds respectively. `--gpu` requests the CUDA colouring helper, which is separate from the racer used by `test`. The default is CPU only.

To stop, create an empty `HALT` file in OUT. The wrapper requests a native checkpoint via `STOP` and allows up to 90 seconds for shutdown. The elapsed time can exceed the work budget. Review `progress.log`, `gen.log` and `run.json`. Successful completion exports `deck.json` with both finds and deferred selections. Pass this deck to `test` even if the generator found a negative decision.

## collect

```text
python fab.py collect FOLDER RUN OUT
```

Use the original pool directory, a generator run directory and a fresh deck filename. The command reads `*.vtx` in RUN and `RUN/hard/`, checking ranges and removing duplicate selections. It preserves the first ordering of each set. It checks the native input digest and, for current runs, the ordered site-table digest. Older run records lack the second digest. Keep those paired with their original coordinate table. Collection exports existing selections without restarting a search.

## sample

```text
python fab.py sample BASE UNIVERSE HOLES OUT --insert K [--net D] [--attempts A] [--limit L] [--seed S]
```

UNIVERSE is a point file containing BASE. Both sets must be closed under rotation. HOLES is a bank from testing `omit --rings`. The sampler needs at least K + D distinct valid outgoing rows and K available outside orbits.

| Option | Default | Meaning |
| --- | ---: | --- |
| `--insert` | required | Number of incoming orbits, 1–12. |
| `--net` | 1 | Net decrease in orbits, 0, 1 or 2. The order changes by −7D. |
| `--attempts` | 6000 | Number of weighted draws, including discarded attempts. |
| `--limit` | 120 | Maximum number of proposals retained. |
| `--seed` | 1 | Random seed. |

For each draw of six or more orbits, the sampler retries duplicate choices up to a total of twelve draws. It treats the outgoing and incoming counts separately. For a fixed seed, this changes the sequence from earlier versions when at most five orbits enter and six or more leave. The 5/4 sequence is unchanged.

The sampler checks degrees and tries to extend the stored colourings over the insertions. An extension eliminates that candidate. Difficult extensions remain eligible for full testing. The output deck can be empty.

## test

```text
python fab.py test INPUT OUT [--backend ENGINE] [--threads N] [--seed S]
    [--hard H] [--seconds T] [--iterations COUNT] [--rest R]
```

INPUT is a drawing or a deck, including a previous `pending.json`. OUT is a new directory. The solver reconstructs all unit pairs, ignores supplied edge lists, removes isolates for the native call and restores their colours afterwards.

| Option | Default | Meaning |
| --- | ---: | --- |
| `--backend` | `dfs` | CPU choices are `dfs`, `cdcl`, `cnc` and `race`. Accelerator choices are `gpu_racer` and `metal_racer`. |
| `--threads` | 1 | CPU worker count, 1–512. Each accelerator attempt uses a single racer process. |
| `--seed` | 1 | Add the zero-based case position to this seed for the permutation and solver. Each resulting seed must fit in 64 unsigned bits. |
| `--hard` | 15 | Maximum seconds requested for each four-colour solve. |
| `--seconds` | 120 | Overall work budget in seconds, including preparation. An active attempt may finish later. |
| `--iterations` | 340000 | Accelerator iteration limit per walker. |
| `--rest` | 1.1 | Accelerator delay as a multiple of the preceding solve time. Use a finite nonnegative value. |

Optional `warm` rows travel with their case through isolate removal and vertex permutation. DFS, race and the two accelerators receive the list. Direct CDCL and cube-and-conquer receive the first row. The rows are starting preferences and may contain conflicts. The final colouring is checked against all edges. Avoid commas in the output path when using warm starts.

Creating `HALT` in OUT prevents new cases from starting. The CUDA racer pauses if a temperature cannot be read or any reported GPU is at least 78 °C. An accelerator preprocessing rejection is deferred for a CPU run.

| Status in `results.jsonl` | How to proceed |
| --- | --- |
| `four` | The witness passed the edge check. The drawing is four-colourable. |
| `solver-negative` | A complete CPU search reported no four-colouring. Check the saved path. A checked five-colouring puts the drawing in `parents/`, otherwise it goes to `pending-upper/`. |
| `unresolved`, `heat pause` | Test `pending.json` in a new directory, usually with a longer CPU budget. The deck also includes unstarted cases. |

If the solver fails or you interrupt the case loop with Ctrl-C, the program saves the current and unstarted cases along with any unresolved cases. It also saves completed omission colourings in `holes.json` for omission decks. Resolve the error before passing `pending.json` to a new run. A forced process exit or storage failure can prevent these writes. For a Python traceback, run the command with `python -X dev fab.py` followed by its arguments.

The five-colour follow-up uses at most ten seconds of the remaining budget. In an omission run, `holes.json` contains only checked successes. Use the identical parent file with that bank. Current banks are bound by the digest of the parent bytes. Older banks can be identified by parent stem only, so retain their original ordering. Keep the per-seed negative logs for subsequent checks. The working edge file and general solver log are reused across cases.

## upper

```text
python fab.py upper BASE OUT [--threads N] [--seconds T] [--seed S]
```

Seek a proper colouring with at most five colours. Defaults are one CPU thread (range 1–512), 20 seconds and seed 1. The output `OUT/graph.json` contains the points and checked witness. An edgeless drawing receives colour 0 throughout. This command supplies an upper bound only. Preserve the original negative log when processing a pending parent.

## certify

```text
python fab.py certify INPUT OUT [--prepare-only] [--cadical FILE] [--checker FILE] [--seconds T]
```

INPUT must be a JSON drawing with a `colouring` string. Each digit 0–4 corresponds to the point at that index. The command checks all unit edges and rejects a witness already using fewer than five colours. A sibling file with the same stem and suffix `.edges`, if present, must match the exact undirected edge set. Give two zero-based indices per line. Blank lines and text following `#` are ignored. Either endpoint order and any line order are accepted. Loops, duplicates, out-of-range indices, missing and extra edges are errors. The formula always uses the recomputed ordering.

- `--prepare-only` writes `four.cnf` and `geometry.json`. The formula uses variable 4v + c + 1 for vertex v and colour c, exactly one colour per vertex, distinct colours at adjacent vertices, and three symmetry-breaking units if a triangle exists.
- Otherwise `--cadical` selects CaDiCaL and `--checker` selects a binary LRAT checker that accepts `--forward`. Defaults come from `FAB_CADICAL` and `FAB_LRAT_CHECKER`, then `bin/external/cadical` and `bin/external/lrat-trim-binary` with the platform executable suffix.
- `--seconds` defaults to 60 **per external program**. These tools must support the command lines in [proof.py](../lib/proof.py). Each must return exit code 20 with exactly one status line, respectively `s UNSATISFIABLE` and `s VERIFIED`.

Only a successful check creates `verified.json`. Keep the formula, `four.lrat`, the logs, the original drawing and the executable digests. When any step fails, inspect the output and retry in a fresh directory. The program makes no lower-bound claim from the mere existence of a formula or proof file.

This command sends one formula to the solver. The [G446-01 guide](proof446.md) gives a separate procedure that solves cases and combines them into one checkable proof for the same formula. The [G440 guide](proof440.md) uses the paper's original, shorter encoding. Use `python tests/split440.py prepared-440 --prepare-only` to reproduce that file. Both guides explain how to verify an existing proof without rerunning a solver.

## merge-shards

```text
python fab.py merge-shards part0.json part1.json
```

Pass native `--receipt` files from one [sharded search](native.md#fabsolver). Use the same graph, pins, seed, engine and partition settings for every worker. For instance, run the solver once with `--shard=0/2 --receipt=part0.json` and once with `--shard=1/2 --receipt=part1.json`.

The command checks `fabshard-v1` records with a common graph signature, manifest fingerprint and positive job count. Use either a common modulus or contiguous half-open ranges. It recomputes the number of assigned positions, checks that all were closed with `SHARD_UNSAT`, and rejects overlaps, gaps, empty assignments and early stops. A root decision made before partitioning has no work list to merge.

On success the command prints the coverage counts. Receipts are reports from workers. Their fingerprints do not authenticate the run or encode every solver setting. To establish a lower bound, independently check a proof against the full formula.
