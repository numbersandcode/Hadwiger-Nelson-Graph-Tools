# Native program reference

[Project overview](../README.md) · [Python commands](commands.md) · [Tests](../tests/README.md)

Use the Python commands to manage exact drawings, save inputs and check witnesses. The executables in `bin/` also accept graph files directly. The defaults below apply to binaries built with `build.py`. Running FabGen directly can use more threads and a longer time budget than the Python examples.

## Before a direct run

- On Windows, replace `bin/` by `.\bin\` and append `.exe` if required by your shell. Use `--help` or `-h` for syntax. FabGen, FabSolver and the racers support `--version` or `-V`.
- Supply long options as `--name=value` or as a switch, according to the tables. Quote an entire argument if its path contains spaces. Times are seconds unless marked otherwise. Use a positive time limit for bounded work. Decimal integer options can use scientific notation when the value is exactly integral.
- In an edge file, write each undirected edge once as two distinct nonnegative vertex indices separated by whitespace. Vertex count is inferred from the largest index. Edgeless drawings and trailing isolates are easier to handle with the Python interface.
- In a literal file a positive integer v·k + c + 1 fixes vertex v to colour c. Its negative forbids the colour. Both v and c start at zero. Restrictions in a literal file change the question being decided. Keep the file with any resulting formula, proof or checkpoint.
- Native runs can reuse or overwrite output files. Choose separate paths for every graph, proof and log. A run record can contain local paths. For sharded work, set `FAB_WORKER_ID` to a distinct neutral label on each worker if you want to keep host names out of receipts, stop signals and shared filenames. The label defaults to the computer name. Only the first 24 characters are used, with characters outside ASCII letters, digits, underscore and hyphen replaced by underscores.

## FabGen

```text
bin/fabgen_v5_3_1 family/pool.fgu --out=trial --threads=1 --gpu=off --orbit-moves=2/1,3/2 --hard=15
```

The argument is a universe, normally produced by [pool](commands.md#pool). The example gives a solver call in the longest tier up to 15 seconds. A run may make many such calls. To limit the whole run, use [search](commands.md#search).

In FabGen’s logs, `refused` means the solver ruled out a colouring with the specified number of colours. A call that reaches its limit without a decision leaves the case unresolved. For a lower bound, check a proof against the formula for the drawing.

The native file begins with `FABGEN-UNIVERSE 1`, followed by `k K`, `n N`, `edges M` and M edge pairs. Next come `perms P` and P permutations, each listing the image of every index. The section `bases B` gives each base a name, size and subset of indices. Optional `rows R` and `orows R` sections hold partial colourings for point and orbit omissions. A point row contains the base name, the omitted universe index and a string in **sorted base-index order**. FabGen accepts 2–8 colours and up to 40,000 sites.

The Python pool command writes the positional base as `start`, followed by distinct additional starts as `start2`, `start3` and so on. For example, use `--only=start2` to work on the second graph in a fresh run. Drawings supplied only as point contributors have no entry in `bases`. FabGen can skip equivalent starts under the supplied permutations.

### Inputs and controls

| Options | Behaviour |
| --- | --- |
| `--out=DIR`, `--only=NAME` | Use a run directory (default `fabgen_out`) and optionally restrict work to one base. Resume with the same universe, options and directory. |
| `--seed=N`, `--threads=N`, `--priority=MODE` | Defaults 1, 8 and `inherit`. Thread range 1–1024. Priorities throughout the suite are `inherit`, `belownormal` and `normal`. |
| `--solve-only` | Decide each selected base without generating exchanges. A negative requires two decisions, the second after relabelling. The second solve can exceed the long tier. Inspect each verdict. Exit 0 means all selected bases were decided, 1 means some were undecided, 2 indicates an input or setup error and 4 indicates disagreement. |
| `--share=R/N` | Process bases whose zero-based positions leave remainder R on division by N. Use a fresh directory for each share, 0 ≤ R < N ≤ 4096. |
| `--coords=FILE`, `--known=FILE` | Optional floating-point unit-edge check from a companion `.xy` or `.points.json` file, or `none` to disable. The optional list of known results defaults to `OUT/known.tsv`. The Python check uses exact coordinates. |
| `--max-finds=N`, `--memory-mb=N` | Limit finds (default 1,000,000) and the size of an individual filter table (default 8000 MB). The latter is not a process memory limit. |

### Generating exchanges

FabGen visits incoming orbit sets in lexicographic order without storing the full list. When no edge joins different incoming orbits, the first 64 bank rows per omitted orbit can be checked by intersecting masks. A common bit identifies one colouring that extends on every component. If the masks do not settle the question, FabGen checks the full bank. Adjacent incoming orbits always use the joint test.

| Options | Behaviour |
| --- | --- |
| `--no21`, `--no32`, `--no22` | Disable the respective two-out/one-in, three-out/two-in and two-out/two-in point stages. |
| `--one-one`, `--plus`, `--plus-cap=N` | Add lateral one-for-one moves in the 2/1 stage, or allow one out and two in. The cap limits growth finds per base. |
| `--orbit-mode`, `--orbit-only`, `--orbit-moves=LIST` | Put orbit stages first on symmetric bases. The second switch skips their point stages. Either of the last two options enables orbit mode. Default list `2/1,1/1,3/2,2/2,3/1,4/2,4/3,3/3`. Use 1–8 out and 1–6 in. |
| `--orbit-descent`, `--descents=N`, `--from-universe` | Try a whole-orbit descent, N random point descents, or both. The starting set is formed from the given bases and their images. The last switch uses the entire universe instead. |
| `--max-hset=N`, `--max-ohset=N` | Skip broad enumerations when too many point holes (60 for 3/2) or orbit holes (40) remain unresolved. A skipped combination carries no conclusion. |
| `--rows=N`, `--word-oracle=FILE`, `--kempe-bank`, `--bridges` | Target 10 colourings per hole by default. The optional bank supplies additional extension checks. Kempe exchanges diversify the rows. The bridge filter examines degree-three contacts and triangles. |
| `--chaos=S`, `--chaos-min=R`, `--chaos-max=R` | Enable random exchanges for S seconds per eligible base (default off). Try R incoming and R + 1 outgoing points. The default range is 1–7, within 1–16. |
| `--chaos-max-orbits=R`, `--chaos-radius=D` | Upper limit for incoming orbits in the random stage (3) and neighbourhood radius for removals (2). Both are limited to 1–8. |

The word oracle accepts a universe containing rows, plain digit strings or JSON lines with a string field named `word`, `col`, `coloring` or `digits`. Each row must match the base order and must be proper on all coloured edges. A dot denotes an omission. The extension filter is a way to discard colourable proposals.

### Solving and saving

| Options | Behaviour |
| --- | --- |
| `--quick=S`, `--mid=S`, `--hard=S` | Three exact solver tiers, default 4, 40 and 1800. |
| `--tabu=N`, `--walk=N`, `--solver-first` | Local probe steps (200,000), walker moves per thread (2,000,000) and an option to try the solver before the walkers on bank holes and quick cases. |
| `--solver-rule=RULE`, `--solver-split=N` | Choose `impact` (default), `domwdeg`, `degree` or `dynamic`. Set the number of initial pieces per thread for quick parallel calls. |
| `--solver-tabu=T`, `--solver-tabu-seconds=S` | Reserve T threads for local search while leaving a tree-search thread. Auto reserves one at four or more threads. Zero seconds means no separate local time cap. |
| `--sym`, `--no-sym`, `--hybrid=N` | Enable or disable colour symmetry breaking (default on for k ≥ 5). With a positive hybrid node budget, the exact search hands unresolved DFS branches to an in-process CDCL solver after that many nodes per subproblem. This applies on both graph sizes. The ordinary tabu workers are disabled for a hybrid call. |
| `--orbit-sb` | Use the native solver with clique pins and vertex-orbit clauses on the first exact attempt. The second check still uses a renumbered graph. This option excludes `--no-sym` and `--hybrid`. A graph can yield zero additional clauses. |
| `--emit-lrat`, `--cnc`, `--compact-lrat` | Request a fresh single-thread proof attempt on eligible finds, with `--hard` seconds for the solve. The proof omits vertex-orbit clauses. With `--emit-lrat`, `--cnc` selects cube-and-conquer and `--compact-lrat` invokes a separate sibling `lrat_compact` program. Only verified compact output replaces the original. Check the log for timeouts or errors. |
| `--defer-long`, `--defer-wait=S`, `--frontier-files` | Queue difficult cases under `hard/`, waiting up to 3600 seconds by default before retrying internally. Frontier files also retain selections given a long solve directly. |
| `--heartbeat=S`, `--log-every=S`, `--save-every=S` | Refresh status (30), log progress (900, zero disables) and save within a stage (300). |
| `--durable`, `--durable-gap=S`, `--skip-tried` | Flush checkpoint and find files, request saves before long calls when the last save is old enough (60), and avoid repeating an unresolved case at the same tier. |
| `--lean` | Reduce stored state, omitting saved colouring banks and the backup checkpoint. |

A file named `STOP` in the native output directory requests a checkpoint. Keep `state.fgs`, the universe and the command together. Native `.vtx` files list universe indices. `found.tsv` records finds. A direct native invocation does not write the Python wrapper's `run.json`, which [collect](commands.md#collect) needs.

### Optional GPU screening

| Options | Behaviour |
| --- | --- |
| `--gpu=MODE`, `--gpu-tool=PATH`, `--gpu-args=TEXT` | Use `auto` (default), `on` or `off` to detect a sibling helper, require it or disable it. The supplied generator helper is `gpu_colour`. Extra arguments are split at spaces. |
| `--gpu-seconds=S`, `--gpu-call-cap=S`, `--gpu-duty=F` | Default search time 6, call cap equal to the search time plus 20, and target duty fraction 0.6 (clamped to 0.05–1). |
| `--gpu-device=INDEX`, `--gpu-max-temp=C`, `--gpu-max-failures=N` | CUDA device 0, temperature threshold 85 °C and five failed calls before disabling the helper. |
| `--test-gpu-first`, `--stop-after=N` | Diagnostic modes. The first exercises the GPU path early. The second deliberately interrupts the process at its Nth internal checkpoint opportunity for recovery testing. Use disposable runs. |

## FabSolver

```text
bin/fabsolver_v8_6_1 graph.edges 4 --threads=1 --time=30 --engine=dfs --no-gpu
bin/fabsolver_v8_6_1 graph.edges 4 --threads=1 --time=60 --engine=cdcl --cnf-out=four.cnf --lrat=four.lrat --check-lrat
```

Give an edge file and a colour count k from 2 through 8. The small DFS implementation handles up to 1,024 vertices and six colours. Larger instances use a separate representation. For a conventional run, read the `RESULT` line together with the exit code.

| Exit | Meaning |
| ---: | --- |
| 10 | `COLOURABLE`. Check the `COLOURING` digits against all edges and restrictions. |
| 20 | `NOT_COLOURABLE` for the supplied problem. Keep the proof and its verification record for a certified claim. |
| 0 | Inspect the status. A timeout or `SHARD_UNSAT` leaves the full problem open. Help, version and bridge reports also use 0. |
| 2 | Input, configuration or execution error. Inspect standard error. |

### Choosing an engine

| Engine | Use | Evidence |
| --- | --- | --- |
| `dfs` | Branch on a vertex and propagate colour restrictions. Supports checkpoints in the small engine. | A colouring can be checked directly. A negative decision has no LRAT output. |
| `cdcl` | Learn clauses during a single search. | Can produce a native LRAT proof with its matching CNF. |
| `cnc` | Split by lookahead and solve the resulting cases. | With LRAT, one solver checks even the branches rejected by lookahead and closes the root using its learned clauses. |
| `race`, `race-gpu` | Combine search methods to find a decision or a colouring sooner. | Check colourings directly. Use an explicit proof run for a lower bound. |

The cuber orders equal vertex scores by vertex index and equal priorities by creation order. Use the same build and options throughout a partition. Earlier builds may order the same work differently. Always compare receipt hashes.

Checkpoint and receipt writes flush the file before replacement. The tools request write-through on Windows and sync the containing directory after a rename on Unix. Storage systems can differ in their guarantees.

### Search options

| Options | Behaviour |
| --- | --- |
| `--engine=NAME`, `--cnc` | Choose `auto` (default), `dfs`, `cdcl`, `cnc` (cube-and-conquer), `race` or `race-gpu`. The switch `--cnc` selects the CNC engine. Auto can choose a different engine according to graph size and options. |
| `--threads=N`, `--time=S`, `--seed=N`, `--priority=MODE` | Default one thread, effectively unlimited time, seed 0 and inherited priority. Thread count 1–512. Seed 0 preserves the original ordering where applicable. |
| `--lits=FILE`, `--sym`, `--pairs` | Apply signed literals, break colour symmetry or enable the DFS same-two-colours rule. The direct CDCL path enables colour symmetry breaking by default for unpinned graphs. |
| `--rule=NAME`, `--val-order=NAME`, `--cbj` | Branch by `degree`, `dynamic`, `impact` or `domwdeg`. Try colours in `default` or `phase_lcv` order. Enable conflict-directed backjumping on supported DFS paths. |
| `--split=N`, `--order=NAME`, `--steal` | Set the initial partition size. Choose `tree` or bit-reversed `spread` order. Allow dynamic work redistribution in a parallel DFS. |
| `--avx2=MODE`, `--bitboard-dfs=MODE` | Select `auto`, `on` or `off` for vectorized propagation and in-search bitboards respectively. Availability depends on the CPU and build. Explicit `--bitboard-dfs=on` supports degree and impact branching, including pairs and multiple workers, on the small DFS path (up to 1,024 vertices and six colours). Backjumping and nondefault value ordering use the scalar path. Automatic selection remains limited to single-thread degree branching without pairs, four colours and 256–512 vertices. |
| `--hybrid=N`, `--cube-limit=N`, `--cube-depth=D` | Give a positive DFS node budget per subproblem before an in-process CDCL continuation, including for more than 1,024 vertices or more than six colours. Direct CDCL, CNC, proof output and checkpoints exclude hybrid search. A `HYBRID` line reports the number of CDCL calls when the worker pool runs. For CNC, control the number of cubes (0 for automatic, at most 1,000,000) and split depth (1–64, default 12). |
| `--orbit-sb`, `--orbit-break=on`, `--orbit-break=off` | Select vertex-orbit symmetry breaking on the supporting solver path. The switch is equivalent to `on`. The LRAT route omits orbit clauses. This option is independent of moving rotation orbits in FabGen. |
| `--tabu=T`, `--tabu-seconds=S`, `--local=NAME`, `--gls-decay=N` | Reserve local workers while retaining a DFS worker. A separate time cap of 0 leaves them under the global limit. Modes are `mix`, `mix62`, `tabu` and `dls`. Set the edge-weight decay interval to at least 64. |
| `--init-col=FILES`, `--race-tabu-burst=S` | Supply a comma-separated list of colour files as starting assignments. The direct CDCL route reads the first seed. The initial local-search interval in race mode is 0–60 seconds, default 2. |
| `--gpu-racer`, `--no-gpu`, `--gpu-tool=PATH`, `--gpu-walkers=N` | Request or disable a sibling racer. Specify its executable and optionally 1–65536 walkers. `--no-gpu` takes precedence. |
| `--warm-fraction=F`, `--dls`, `--wide-shake` | Forward the fraction of initialized walkers (0–1), dynamic local search and wider neighbourhood changes to the racer. |

### Outputs, partitions and restart

| Options | Behaviour |
| --- | --- |
| `--quiet`, `--best-out=FILE`, `--telemetry-json=FILE` | Suppress colouring output, save the best available assignment or write run statistics. A best assignment after timeout can contain conflicts. |
| `--harvest=K`, `--harvest-out=FILE` | Seek up to K distinct witnesses (1–64) and save them as JSON lines. |
| `--detect-bridges=FILE` | Read a subset of universe indices from a `.vtx` file, report degree-three attachments and related structures, then exit. |
| `--shard=R/N`, `--shard=A-B/N`, `--cube-range=A:B` | Select positions with remainder R modulo N, an inclusive interval of residues, or the half-open interval [A,B) of the ordered work list. `A:` continues to the end. Use one selector. Preserve graph order and all partitioning parameters across runs. |
| `--receipt=FILE`, `--stop-file=FILE` | Save a partition record or use a shared stop signal. Use a fresh signal path. A local negative on a partition cannot settle the unexamined partitions. |
| `--elite-dir=DIR`, `--elite-poll=S` | Exchange promising assignments via a directory and set its polling interval (default 20). These assignments are hints. |
| `--checkpoint=FILE`, `--job-nodes=N`, `--checkpoint-every=S` | Resume or create an interruptible DFS. Defaults 500,000 nodes per job and 300 seconds between saves. Zero interval saves at the end. Use a positive job size, seed 0, tree order and the same inputs on restart. |
| `--certificate=DIR`, `--tree-proof-dir=DIR` | Synonyms for a diagnostic DFS tree record in a new folder. No independent replayer is included. Use LRAT for a checkable refutation. This format needs four colours, three pins on a triangle in colours 0, 1, 2, seed 0, tree order, and no colour symmetry or local workers. |
| `--cnf-out=FILE`, `--lrat=FILE` | Write a DIMACS formula or a native LRAT proof. Use different paths. CNF alone supports auto, CDCL or CNC. LRAT request selects the proof-capable solver, using CNC if requested. |
| `--check-lrat`, `--compact-lrat` | Request the native self-check or invoke a separately installed sibling `lrat_compact` with verification. Both require `--lrat`. Keep the exact companion CNF. |

Checkpoint and tree-certificate modes are mutually exclusive. Both use small-graph DFS and exclude sharding, GPU search, native LRAT/CNF output, warm starts, backjumping, work stealing and custom value order. For a minimal checkpoint run, use `--engine=dfs --checkpoint=state.bin --time=60` with the same graph and colour count on every invocation. Sharding is incompatible with direct CDCL, work stealing and LRAT generation.

Proof formats are specific to the input formula. Native and Python-generated formulas can use different symmetry constraints. Do not interchange their proof files.

Use [merge-shards](commands.md#merge-shards) to audit coverage of a set of matching receipts. Keep the formula paired with its proof. The [Python and native CNF conventions](algebra.md#which-formula-to-check) differ in ordering and automatic pins.

## CUDA and Metal racers

```text
bin/gpu_racer graph.edges 4 --time=5 --walkers=256 --max-iters=340000 --seed=42
bin/metal_racer graph.edges 4 --time=5 --walkers=auto
```

Use the executable for the local accelerator. Both accept an edge file and 1–16 colours. They seek a proper colouring. CPU preprocessing can finish before the accelerator is launched. The Python interface defers a negative preprocessing result for a separate CPU check. Verify the final assignment even when using initial colourings.

| Options | Behaviour |
| --- | --- |
| `--time=S`, `--max-iters=N`, `--walkers=N`, `--seed=N` | Defaults 5 seconds, no iteration cap, automatic walker count and seed 42. Use `--walkers=auto` or a positive count. At least one of the time and iteration limits must be positive. |
| `--lits=FILE`, `--assume=LIST` | Supply signed restrictions in a file or as a list. |
| `--init-col=FILES`, `--warm-fraction=F` | Initialize from comma-separated colour files. F is the fraction of walkers to seed (0–1, default 0.5). |
| `--dls=MODE`, `--wide-shake=MODE` | DLS modes are `mix` (default), `on` and `off`. Wider changes support `auto`, `on` and `off` (default). A bare switch selects `on`. |
| `--harvest=K`, `--harvest-out=FILE`, `--best-out=FILE` | Seek 1–4096 colourings (default 1), save the collection, or retain the best assignment even when incomplete. |
| `--stop-file=FILE`, `--elite-dir=DIR`, `--elite-poll=S` | Use a stop signal, exchange assignments or change the polling interval. |
| `--priority=MODE`, `--quiet`, `--no-persist` | Select process priority, omit the printed colouring or disable persistent search state. |

Use one colour per vertex in input order. A compact row may begin with `COLOURING `. Alternatively, give space-separated integers. Full lines starting with `#` are comments. The racers check the graph signature when supplied in a `# FABELITE` header. Out-of-range colours and incorrect lengths are errors. An assignment may still have conflicts. The program checks edges and restrictions before reporting success.

With DLS enabled, a walker prefers a repeatedly conflicted vertex among moves with equal change in conflict count. Penalties are updated on up to 32 conflicted vertices at a time. Continuing CUDA walkers retain their best count, tabu durations and progress across slices. When saving best assignments or exchanging elites, CUDA allocates an additional four bytes per vertex per walker. The host selects a best row after each slice. A saved near-colouring can still have conflicts.

## CUDA colouring helper

```text
bin/gpu_colour colour graph.edges results --k=5 --seconds=5
bin/gpu_colour witness graph.edges edge-results --k=4 --seconds=5
```

The separate helper accepts `colour` (also `color`), `witness` or `test`. Colour mode saves proper rows in `colourings.npz`. Witness mode searches for colourings of the graph with an edge removed and writes `seed_store.npz` and `witnessed_edges.tsv` when available. Review `summary.json` and `progress.tsv`. These are screening results. They do not certify a lower bound.

| Options | Behaviour |
| --- | --- |
| `--k=K`, `--n=N`, `--seed=S`, `--seconds=T` | K is 2–16, default 5 for colour or 4 for witness. Provide N to include trailing isolates. Default seed 1 and duration 60 seconds. |
| `--device=INDEX`, `--blocks=B`, `--warps=W`, `--state=MODE` | CUDA device 0, 32 blocks and 8 warps per block by default (1–8). Storage is `auto`, `shared` or `global`. |
| `--cpu`, `--cpu-walkers=N`, `--affinity=MASK` | Use the CPU reference routine in this executable, default 16 walkers. Optional processor mask, zero leaves affinity unchanged. The executable still requires a CUDA build. |
| `--duty=F`, `--batch-ms=N`, `--report=S`, `--power-every=S` | Target compute fraction (default 0.5), batch duration (50 ms), report interval (10) and power sample interval (2, zero disables). |
| `--checkpoints=LIST`, `--max-rows=N`, `--rows-per-edge=N` | Comma-separated recording times, maximum output rows (20,000) and witness rows per edge (16). |
| `--tl-alpha=A`, `--tl-rand=N`, `--restart=N`, `--perturb=F` | Tabu tenure coefficient and random term, restart interval and perturbation fraction. Defaults 0.6, 10, 200000 and 0.05. |
| `--kempe=F`, `--kempe-proper=N`, `--kempe-post=S` | Frequency of Kempe changes, changes from proper rows and optional CPU postprocessing time in witness mode. |
| `--target=F`, `--target-budget=N` | Fraction of witness walkers assigned to specific edges and the budget per target. Defaults 0 and 50,000. |
| `--init=FILE`, `--init-rows=FILE`, `--init-max-rows=N` | Use either one space-separated row of colour integers or a stored NPZ containing an unsigned-byte matrix named `cols`. The default row limit is 1,048,576. |
| `--init-frac=F`, `--init-perturb=F` | Fraction starting from supplied assignments and fraction perturbed initially. The first defaults to 1 for a single row or 0.5 for a matrix. |
| `--pairs=FILE`, `--all-pairs-within=D` | In colour mode, track a list of vertex pairs or all pairs within graph distance D. An observed relation across a sample can change with another colouring. |
| `--pair-rows=N`, `--colour-buf=N`, `--hash-log2=N`, `--pair-hash-log2=N` | Set row buffers and base-two logarithms of the distinct-state table sizes. Defaults 1048576, 16384, 25 and 23. Reduce these for small diagnostic runs. |
| `--gamma16` | Force 16-bit neighbour counts. Selected automatically above degree 255. The maximum supported degree is 65535. |
| `--example=FILE`, `--big=FILE`, `--big-k=K` | Optional additional edge files for `gpu_colour test` and colour count for the large example. `--r035` is an older spelling of `--example`. The test mode runs a separate CUDA diagnostic suite. |
