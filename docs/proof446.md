# Checking that G446-01 has chromatic number five

The [reference drawing](../tests/data/G446-01.json) contains the 446 points of the first Galán branch in lexicographic order and a five-colouring in the same order. Use this drawing throughout. Two placements may have the same order and edge count, and different vertex orders give different formulas.

**G446-01 has chromatic number five.** On 21 December 2026, CaDiCaL refuted all 3,705 cases and lrat-trim independently verified the combined proof against the original formula. The exact distance check and the five-colouring give the matching upper bound. The [deletion witnesses](../tests/data/G446-01.txt) checked by the replay further show that the graph is vertex-critical. This certificate concerns G446-01 only.

## Recheck an existing proof

The source package includes the drawing and the case split. It omits the large binary proof and the external tools. To [generate a fresh proof](#generate-a-fresh-proof), start with the supplied drawing. To check an existing proof, put `four.cnf` and `four.lrat` in the same directory. This check needs Python 3.11 or later and an external **binary LRAT** build of lrat-trim.

Run the PowerShell examples from the repository root. The paths below assume a separate `Proofs` directory beside that root. Set `$checker` and `$proof` to your own locations.

```powershell
$checker = '..\Proofs\tools\lrat-trim-binary.exe'
$proof = '..\Proofs\G446-01'
python -B tests/proof446.py $proof --checker $checker --seconds 1800
if ($LASTEXITCODE -ne 0) { throw 'Verification failed' }
```

The [verification script](../tests/proof446.py) depends only on the Python standard library, the reference drawing and the external checker. It reads no solver verdicts or earlier verification records. It checks every distance, checks the five-colouring, reconstructs the DIMACS file byte for byte and calls the following command.

```powershell
& $checker --forward "$proof\four.cnf" "$proof\four.lrat"
```

The direct checker must return **20** and print **`s VERIFIED`**. It checks the proof against the formula only. The Python script additionally checks the graph and verifies that the formula, proof and checker hashes stayed unchanged. The script returns **0** and prints **`PASS G446-01 has chromatic number five`** on success. A timeout or incomplete proof leaves the result open. Forward checking validates additions as they arrive and can release deleted clauses as it reads the file.

## Reference run

On Windows x64, solving and trimming took 1,264 seconds with three workers. Joining took 89 seconds. The final checker verified all 94,135,625 additions in 191 seconds and reported a peak of 1,159 MB. The complete recheck including geometry and hashing took 213 seconds. The fragments occupied 21.7 GB and the joined proof occupies 26,115,184,136 bytes. Allow at least 50 GB free for a similar regeneration and more if retaining additional runs. Checking the saved proof requires no fragments.

| File or program | SHA-256 |
| --- | --- |
| G446-01.json | `8dbbb7d09d4cfb14832a273b8e896d744f977d1be7519ca4bd0b76f2d6291983` |
| G446-01.icnf | `06ca974de145ad43e82159c9bdeb06bc608063895927ae70a73d75ce81fc18d3` |
| four.cnf | `539926d7f54162cd6847e636aaca2fe42a207663455c0136c623afc532fdc03d` |
| four.lrat | `3bce4fd5852b0819763ead0f445f5c148effd209cb06e6b1794869dabec646b3` |
| CaDiCaL 2.1.2 | `e2604fce7746795bf5949a43caaffbda06a9aabd2d038eb512978d87e2d45486` |
| lrat-trim 0.2.0 | `778ae840fb0075af50a4834e2ee924032b377c5545713486661c6244f013780d` |

These digests identify the recorded run. A different solver build may produce a different valid proof. Always check the proof against the independently reconstructed formula.

## Why the formula suffices

Let ζ be a primitive 21st root of unity. Each row represents the polynomial with those coefficients evaluated at ζ and divided by seven. For each of the 99,235 pairs, the script multiplies the difference polynomial by its conjugate modulo x²¹ − 1 and subtracts 49. It tests for vanishing at ζ by indexing the coefficients modulo 3 and 7. A grid which is the sum of a row function and a column function vanishes by the two geometric sums. These grids have dimension 3 + 7 − 1 = 9, the dimension of the kernel of evaluation since φ(21) = 12. This gives an exact test independent of the modular filter in the search program.

Exactly 2,184 pairs are unit edges. The supplied colouring assigns distinct colours at both ends of every one of them. For four colours, variable 4v + c + 1 means that vertex v has colour c, with vertices and colours numbered from zero.

| Constraint | Clauses |
| --- | ---: |
| One or more colours per vertex | 446 |
| At most one colour per vertex | 2,676 |
| No equal colours across an edge | 8,736 |
| A fixed labelling of one triangle | 3 |
| **Total for 1,784 variables** | **11,861** |

Vertices 33, 73 and 112 are pairwise adjacent. A permutation of the four colour names can assign them colours 0, 1 and 2 in that order in any proper four-colouring. Thus the three unit clauses 133, 294 and 451 preserve satisfiability. A refutation of this formula excludes every four-colouring. Together with the checked five-colouring it establishes chromatic number five for this particular graph.

## Generate a fresh proof

Use a new output directory. This route needs CaDiCaL, binary lrat-trim and a C++20 compiler. The reference run used Windows x64, CaDiCaL 2.1.2, lrat-trim 0.2.0 built for binary input and output, and Clang. Keep the Windows CaDiCaL runtime library beside its executable. The solver must support binary LRAT and the checker must support binary proof input and output, including trimming with a third filename.

```powershell
$solver = '..\Proofs\tools\cadical.exe'
$checker = '..\Proofs\tools\lrat-trim-binary.exe'
$fresh = 'proof-446-new'
clang++ -std=c++20 -O3 tests/join446.cpp -o join446.exe
if ($LASTEXITCODE -ne 0) { throw 'Build failed' }
python -B tests/split446.py $fresh --cadical $solver --checker $checker --jobs 3 --seconds 900
if ($LASTEXITCODE -ne 0) { throw 'A case did not complete' }
.\join446.exe $fresh
if ($LASTEXITCODE -ne 0) { throw 'Proof assembly failed' }
python -B tests/proof446.py $fresh --checker $checker --seconds 1800
if ($LASTEXITCODE -ne 0) { throw 'Verification failed' }
```

These scripts need no native build. `--jobs` defaults to one worker and `--seconds` in the splitting script defaults to 300 per external invocation. The verification timeout applies to the final checker. For other systems use the local executable names and a C++20 compiler. Keep the reference files in their original LF encoding.

1. [split446.py](../tests/split446.py) runs `fab.py certify` with `--prepare-only`. It checks the drawing and the formula independently and validates the [3,705 decision paths](../tests/data/G446-01.icnf). Each row gives a conjunction of signed literals between `a` and the terminating zero. Every internal node has two children for the opposite values of one variable.
2. At each leaf the program appends the decisions as unit clauses and updates the clause count. It invokes `cadical --sat --forcephase --plain --lrat=true --binary=true case.cnf full.lrat`. The `--sat` preset controls search heuristics. Each case must return 20 with `s UNSATISFIABLE`. The command `lrat-trim-binary case.cnf full.lrat trimmed.lrat` must return 20 with `s VERIFIED`. The script retains the trimmed proofs in `fragments/`, records their digests in `cases.jsonl` and writes `split.json` after all cases finish.
3. [join446.cpp](../tests/join446.cpp) converts the fragments into a single proof. If a case assumes literals P and derives a clause D, the corresponding clause in the combined proof is D together with the negations of the literals in P. Negating this new clause supplies all the assumptions during reverse unit propagation. The program drops references to the appended units, remaps the remaining clause identifiers and keeps the original formula available throughout. The empty clause of a case thus excludes its decision path. Opposite children exclude their common prefix, ending with the empty clause at the root.
4. The external checker reads the resulting `four.lrat` against the original `four.cnf` with **no case assumptions**. This last step checks even the clauses introduced by the joining program. Its correctness does not depend on trusting the partition, the search or the joiner.

The joiner accepts consecutive binary LRAT additions with positive propagation hints as emitted by the trimming step. It refuses an existing output or partial file. If an operation fails, retain its diagnostics and choose a fresh destination. To recheck a completed proof later, only the original formula and combined proof are needed in the proof directory.

## Recover the drawing or formula alone

Run `python -B tests/replay.py --all-pairs` to reconstruct the drawing from the Galán starter and the recorded moves. This compares the resulting file byte for byte with the reference and checks the four-colourings after each of the 446 individual vertex deletions. Run `python -B fab.py certify tests/data/G446-01.json prepared-446 --prepare-only` to regenerate the exact unsplit formula without an external solver. Neither command runs the complete proof check.

The supplied partition suffices to regenerate the proof without running the splitter. To reproduce the partition itself, use colour-cuber 0.1.0 at depth 12 with at most 4,096 leaves, 1,784 lookahead candidates and a total lookahead budget of 20,000,000,000. The colour map lists the four consecutive variables per vertex, beginning with `v 1 1 2 3 4 0`. These settings select the work distribution only.

For an interrupted case run, see [resuming from checked fragments](../tests/README.md#restarting-an-interrupted-proof-run). The saved reference proof can be checked directly without regeneration.
