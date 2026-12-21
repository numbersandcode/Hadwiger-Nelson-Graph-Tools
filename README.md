*21 December 2026*

# Hadwiger-Nelson Graph Tools

Erik deNeve

The aim is to find small unit-distance graphs that need five colors. **FabGen** searches for smaller graphs by exchanging vertices. **FabSolver** tests whether the resulting graphs can be colored with four colors.

For example, deleting any vertex from Chandan Shukla’s 557-vertex graph makes it four-colorable. Replacing two vertices with one new point gave a graph on 556 vertices that still needed five colors.

[Hadwiger–Nelson problem on Wolfram MathWorld][mathworld]

<p align="center">
  <img src="docs/figures/G440.png" width="49%" alt="A five-coloring of G440 with 440 vertices and 2,099 unit edges.">
  <img src="docs/figures/G446-01.png" width="49%" alt="A five-coloring of G446-01 with 446 vertices and 2,184 unit edges.">
</p>

**[G440](tests/data/G440.json)** (left, 440 vertices and 2,099 edges) comes from a search that began with [Chandan Shukla’s 557-vertex graph](examples/shukla557.json).

**[G446-01](tests/data/G446-01.json)** (right, 446 vertices and 2,184 edges) derives from Sergi Galán’s 852-vertex graph.

Both graphs are shown at the same scale, each with a five-coloring.

## How the search works

**FabGen** can exchange individual points or whole rings of points related by rotation. Replacing two rings of seven points with one saves seven vertices. FabGen can also keep alternatives of the same size. Exchanging one ring for another can make a later reduction possible.

A shared [pool](docs/commands.md#pool) can contain points from several graphs or from different placements of the same graph. FabGen can try exchanges in one graph using points from the pool. It can also combine the point sets of several starting graphs and try removing vertices or whole rings. Every pair of points exactly one unit apart forms an edge.

A single four-coloring rules out a candidate. FabGen tries to extend saved colorings to the new points and uses local search to find new colorings. It uses FabSolver’s search engine for the remaining cases.

**FabSolver** tests *k*-colorability, either within FabGen or as a standalone program. It includes a backtracking solver with constraint propagation and a SAT solver with conflict-driven clause learning (CDCL). A timeout is inconclusive.

## Verifying the examples

The supplied colorings show that five colors suffice. The proof guides for [G440](docs/proof440.md) and [G446-01](docs/proof446.md) explain how to generate and independently check proofs that neither graph admits a four-coloring. The large proof files and external tools are omitted.

## Building the search tools

New searches require Python 3.11 or later and a C++20 compiler. The [build instructions](docs/commands.md#build) cover Windows, Linux and macOS. The CPU build runs the full default test suite.

```text
python build.py
python tests/run.py
```

Optional CUDA and Metal tools run many searches for a four-coloring in parallel on the GPU. The benefit varies with the hardware and the graphs being tested. Overall search-time gains have not been systematically measured.

**[User manual and command reference](docs/commands.md)** · [Preparing a pool](docs/commands.md#pool) · [Running a search](docs/commands.md#search)

[Exact coordinates](docs/algebra.md) · [Native programs](docs/native.md) · [Tests](tests/README.md) · [MIT License](LICENSE)

## Data attribution

[`examples/shukla557.json`](examples/shukla557.json) — [Chandan Shukla’s 557-vertex graph][shukla557], licensed under [CC BY 4.0][cc-by-4.0]. Coordinates reformatted for these tools.

[mathworld]: https://mathworld.wolfram.com/Hadwiger-NelsonProblem.html
[shukla557]: https://doi.org/10.5281/zenodo.23841693
[cc-by-4.0]: https://creativecommons.org/licenses/by/4.0/
