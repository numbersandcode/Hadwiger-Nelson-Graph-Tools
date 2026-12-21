*21 December 2026*

# Hadwiger-Nelson Graph Tools

Erik deNeve

These tools search for small unit-distance graphs that require exactly five colors.

[Hadwiger–Nelson problem on Wolfram MathWorld][mathworld]

<p align="center">
  <img src="docs/figures/G440.png" width="49%" alt="A five-coloring of G440 with 440 vertices and 2,099 unit edges.">
  <img src="docs/figures/G446-01.png" width="49%" alt="A five-coloring of G446-01 with 446 vertices and 2,184 unit edges.">
</p>

**[G440](tests/data/G440.json)** (left, 440 vertices and 2,099 edges) comes from a search that began with [Chandan Shukla’s 557-point drawing](examples/shukla557.json).

**[G446-01](tests/data/G446-01.json)** (right, 446 vertices and 2,184 edges) derives from Sergi Galán’s 852-vertex graph.

The drawings use the same scale and show a five-coloring of each graph.

The proof guides for [G440](docs/proof440.md) and [G446-01](docs/proof446.md) explain how to verify that neither graph admits a four-coloring. They include instructions for regenerating the proofs from the supplied data. The large proof files and external tools are omitted.

## Building the search tools

New searches require Python 3.11 or later and a C++20 compiler. The [build instructions](docs/commands.md#build) cover Windows, Linux and macOS. The CPU build runs the full default test suite. CUDA and Metal support are optional. Both can speed up candidate screening by running many parallel searches for a valid four-coloring on the GPU.

```text
python build.py
python tests/run.py
```

**[User manual and command reference](docs/commands.md)**

[Exact coordinates](docs/algebra.md) · [Native programs](docs/native.md) · [Tests](tests/README.md) · [MIT License](LICENSE)

## Data attribution

[`examples/shukla557.json`](examples/shukla557.json) — [Chandan Shukla’s 557-vertex graph][shukla557], licensed under [CC BY 4.0][cc-by-4.0]. Coordinates reformatted for these tools.

[mathworld]: https://mathworld.wolfram.com/Hadwiger-NelsonProblem.html
[shukla557]: https://doi.org/10.5281/zenodo.23841693
[cc-by-4.0]: https://creativecommons.org/licenses/by/4.0/
