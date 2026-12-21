# Checking that G440 has chromatic number five

The drawings immediately before and after the **second** two-for-two exchange both have 440 vertices and 2,099 edges. The first has archive identifier `fb3866ce`. The proof uses the second, G440, whose identifier ends in `8586a657`.

## Check the saved proof

The source package includes the drawing and the case split. It omits the large binary proof and the external tools. To [generate a new proof](#generate-a-new-proof), start with the supplied drawing. To check an existing proof, use Python 3.11 or later and a build of lrat-trim that reads binary LRAT files.

Run the PowerShell examples from the repository root. The paths below assume a separate `Proofs` directory beside that root. Set `$checker` and `$proof` to your own locations.

```powershell
$checker = '..\Proofs\tools\lrat-trim-binary.exe'
$proof = '..\Proofs\G440'
python -B tests/proof440.py $proof --checker $checker --seconds 1800
if ($LASTEXITCODE -ne 0) { throw 'G440 verification failed' }
```

The [verifier](../tests/proof440.py) reads [G440.k21](../tests/data/G440.k21) directly. It uses the integer distance test and file hash routine in [proof446.py](../tests/proof446.py). No native build, search logs, case proofs or SAT solver are needed to recheck the result. The proof directory needs just `four.cnf` and `four.lrat`.

The script requires exactly one `s VERIFIED` status and exit code 20 from the checker. It also checks the geometry, five-colouring and contents of the formula and confirms that the proof, formula and checker stayed unchanged. The script itself must exit with code 0 and print **`PASS G440 has chromatic number five`**. To check the LRAT alone, use the following command.

```powershell
& $checker --forward "$proof\four.cnf" "$proof\four.lrat"
```

## Reference run

CaDiCaL and lrat-trim solved and trimmed the 3,471 cases in 4,865 seconds on Windows x64 with three workers. Each saved fragment and each input formula matched its recorded digest. The fragments occupied 64.2 GB. Joining took 267 seconds and produced a single binary LRAT of **89,635,396,839 bytes**. Allow about 170 GB of free space for regeneration, including both the fragments and the result.

The checker verified 300,604,928 additions on the original formula in 638.91 seconds and reported a peak of 4,615 MB. The full recheck including the geometry and file digests took 719 seconds. Checking an existing proof requires neither the case files nor a second copy of the proof.

| File or program | SHA-256 |
| --- | --- |
| G440.k21 | `ec96c3a0a527cbe0ee184fc6b1e7b9b6654f363f0ebb485ba36595beedaa6b52` |
| four.cnf | `bc323ec4c1dc95753e02b3e2141e136b5471b4c3a939114f2806705309843fae` |
| cases.icnf (G440.icnf) | `d5c9f8144a3ed8626ba2ff4b4a054ef29007711a181db2a959c3ce92a26c6a6a` |
| four.lrat | `08fac22346a371c128679ab8e187c4d9e9d3a2c95b4a9cf29246c38b47f7679a` |
| CaDiCaL | `e2604fce7746795bf5949a43caaffbda06a9aabd2d038eb512978d87e2d45486` |
| Binary lrat-trim | `778ae840fb0075af50a4834e2ee924032b377c5545713486661c6244f013780d` |

## Check the single-vertex deletions

[The deletion file](../tests/data/G440.txt) contains 440 lines. In line i, numbered from zero, the dot in column i marks the omitted vertex. Each other character is the colour of the vertex in that column, using labels 0 through 3. The columns follow the K21 order. To check the rows without a solver, run

```text
python -B tests/decisions.py Checks.test_g440_certificate_inputs
```

The test reconstructs the drawing and checks the length, alphabet, omitted vertex and edge constraints of every row. The rows came from several searches, including SAT, depth-first search on reordered vertices and repairs of partial colourings. Checking a row does not depend on how it was found.

For the last two deletions, the starting colour patterns came from other rows by matching overlapping copies of the drawing. To read the patterns, order the vertices by decreasing degree in G440, breaking ties by increasing index. The first sixteen are 268, 30, 68, 253, 260, 262, 271, 61, 87, 101, 104, 109, 113, 244, 328 and 342. The patterns below specify colours in that order, up to permutation.

| Omitted vertex | Pattern | FabSolver seed |
| ---: | --- | ---: |
| 156 | `0012321233131101` | 176600 |
| 324 | `0001231132323120` | 127007 |

To repeat either search, omit the indicated vertex. Identify vertices of the same prescribed colour and number the four resulting vertices 0 to 3 by colour. Number the other vertices consecutively from 4 in their original order. Discard duplicate edges and join the four prescribed vertices pairwise. The result has 427 vertices and either 2,057 edges (omitting 156) or 2,061 edges (omitting 324). Write the edges as sorted pairs of zero-based integers in lexicographic order, one pair per line.

For example, if you saved the first graph as `omit156.edges`, run the following command from the project root on Windows.

```powershell
.\bin\fabsolver_v8_6_1.exe omit156.edges 4 --threads=1 --engine=dfs --no-gpu --rule=impact --sym --pairs --seed=176600
```

For the second graph, substitute its file name and `--seed=127007`. A successful run returns exit code 10 and a `COLOURING` line. Give each identified vertex the colour of its representative and check all remaining edges of the original graph. A successful search suffices for this step. An unsuccessful pattern alone gives no information about other patterns.

Every single-vertex deletion therefore admits a four-colouring. If one admitted a three-colouring, adding back the missing vertex in a fourth colour would give a four-colouring of G440. Together with the checked proof this shows that **G440 is vertex-critical**. This argument makes no claim about deleting an edge.

## From the coordinates to the formula

The K21 header specifies 440 rows of twelve integer coefficients with denominator 49. The final integer in each row gives the colour. Write x for a primitive 42nd root of unity. Then −x is a primitive 21st root. Negate the odd-degree coefficients and divide all coefficients by seven to use the basis of powers of −x with denominator seven. The verifier compares the squared distance with one by exact [cyclic convolution](proof446.md#why-the-formula-suffices). It checks all 96,580 pairs, finds 2,099 unit edges and checks that their endpoints receive distinct colours.

The [JSON input](../tests/data/G440.json) uses the same row order, with the coordinates expressed in the usual 21st-root basis. The preparation step independently obtains the edges from that representation. The formula and proof use the original vertex order throughout. For vertex v and colour c, the variable number is 4v + c + 1, starting both indices at zero.

| Clauses in file order | Count |
| --- | ---: |
| At least one of the four colours for each vertex | 440 |
| For each edge in lexicographic order, forbid both endpoints taking the same colour, once per colour | 8,396 |
| Assign colours 0, 1 and 2 to vertices 113, 268 and 347 | 3 |
| **Total for 1,760 variables** | **8,839** |

The three vertices form a triangle. Renaming colours in any proper four-colouring gives the three unit clauses 453, 1074 and 1391. A satisfying assignment may select several colours at one vertex. The selected sets at adjacent vertices are disjoint, so choosing any one selected colour per vertex gives a proper four-colouring. Conversely, a proper four-colouring with these labels satisfies the formula. A checked refutation therefore excludes every four-colouring.

The standard `fab.py certify` command also encodes at most one colour per vertex. Here the aim is to match the original 8,839-clause DIMACS file byte for byte. Use the procedure below to generate the input for this proof.

## Generate a new proof

The November 2026 certificate used Kissat, drat-trim and cake_lpr on 3,207 cases. This independent run uses CaDiCaL 2.1.2 and binary lrat-trim 0.2.0. The **same formula** is split afresh into 3,471 cases. Their proofs are joined into one binary LRAT checked against the original formula without additional assumptions.

Use a new output directory. A C++20 compiler is needed to build the joining program. The commands assume the local Windows tools, including the runtime library beside CaDiCaL. Adjust executable names for other platforms.

```powershell
$solver = '..\Proofs\tools\cadical.exe'
$checker = '..\Proofs\tools\lrat-trim-binary.exe'
$fresh = 'proof-440-new'
clang++ -std=c++20 -O3 tests/join446.cpp -o join440.exe
if ($LASTEXITCODE -ne 0) { throw 'Build failed' }
python -B tests/split440.py $fresh --cadical $solver --checker $checker --jobs 3 --seconds 1200
if ($LASTEXITCODE -ne 0) { throw 'A case did not complete' }
.\join440.exe $fresh
if ($LASTEXITCODE -ne 0) { throw 'Proof assembly failed' }
python -B tests/proof440.py $fresh --checker $checker --seconds 1800
if ($LASTEXITCODE -ne 0) { throw 'Verification failed' }
```

1. [split440.py](../tests/split440.py) recreates the paper formula and compares it with an independent reconstruction from K21. To generate the formula and geometry record alone, run `python -B tests/split440.py prepared-440 --prepare-only` with a new directory name.
2. [proof_cases.py](../tests/proof_cases.py) checks the [decision paths](../tests/data/G440.icnf) as a complete binary tree. Each line contains signed decisions between `a` and zero. For each path it appends the decisions as unit clauses and updates the DIMACS clause count. It runs `cadical --sat --forcephase --lrat=true --binary=true case.cnf full.lrat`, then `lrat-trim-binary case.cnf full.lrat trimmed.lrat`. The preset controls search heuristics. Both programs must return 20 and report the expected status. The defaults are one worker and 300 seconds per external process.
3. [join446.cpp](../tests/join446.cpp) is shared by both graphs. It reads the dimensions from the header. For each derived clause it adds the negations of the path decisions. The negation of this enlarged clause supplies the assumptions during unit propagation. The joiner removes the corresponding unit hints, remaps the other clause identifiers and derives a clause excluding each path. Opposite children exclude their common prefix, leading to an empty clause at the root.
4. Run the final verifier on the unsplit formula. It checks every derivation, including the clauses introduced in step 3. This is the decisive check. Incomplete runs, timeouts or a successful join by itself give no lower bound.

The partition is supplied for reproducibility. To generate it again, colour-cuber 0.1.0 used a depth limit of 12, a maximum of 4,096 leaves, 1,760 lookahead candidates and a lookahead work limit of 20,000,000,000. Its colour map has one row per vertex, beginning with `v 1 1 2 3 4 0`. The two lookahead options affect the partition only.

For an interrupted case run, see [resuming from checked fragments](../tests/README.md#restarting-an-interrupted-proof-run). The saved reference proof can be checked directly without regeneration.
