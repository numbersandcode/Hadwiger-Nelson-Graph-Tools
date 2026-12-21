# Coordinates, unit edges and colour clauses

## The point table

Let ζ = exp(2πi/21). The twelve entries of a row are the coefficients of a polynomial A of degree at most eleven. The point is A(ζ)/7. Thus in `points_7x`, the row beginning with 7 followed by eleven zeros represents the point 1. The denominator scales the coordinates. All polynomial calculations take place over the integers.

The minimal polynomial of ζ is

```text
Φ₂₁(t) = t¹² − t¹¹ + t⁹ − t⁸ + t⁶ − t⁴ + t³ − t + 1.
```

Reducing modulo this polynomial gives a unique row. Multiplication by ζ³ rotates the point by one seventh of a turn. Conjugation replaces ζ by ζ⁻¹. For two rows with difference D, the unit-distance test is

```text
D(ζ) D(ζ⁻¹) − 49 = 0.
```

The K21 files instead use x = exp(πi/21) and denominator 49. The [reader](../lib/core.py) substitutes x = −ζ¹¹, reduces powers, then divides each numerator coefficient by seven. It rejects coefficients that do not divide evenly. The [G440 verifier](../tests/proof440.py) can just use −x itself as the primitive 21st root. This changes the basis, preserving the unit-distance identity.

FabGen reads a separate coordinate file for geometric diagnostics. It also accepts `xy` and `points_q31115`. In the latter format let a = i√3, b = i√11 and c = i√15. Eight coefficients multiply 1, a, b, ab, c, ac, bc and abc in that order. The denominator defaults to 96. FabGen evaluates these coordinates numerically. Its search uses the edges supplied in the universe. The Python commands require the 21st-root representation for exact geometry. Both example drawings already use it.

## Finding all the edges

A unit displacement D satisfies D(z)D(z⁻¹) = 49 at any root z of order 21 modulo a prime other than 3 or 7. The search uses z = 9 modulo 43 and z = 1,180,629,309 modulo 2,147,483,647. In each case z²¹ = 1 while z³ and z⁷ differ from 1, so Φ₂₁(z) vanishes.

Store the two evaluations of each earlier point as a pair of residues modulo 43. For a new point with residues (a,b), a neighbour must be in one of the 42 buckets (a − x, b − 49/x) for nonzero x. Here division means multiplication by the inverse modulo 43. Test the same identity at the larger prime, then check the exact integer identity above. Even agreement at both primes does not suffice to certify an edge.

The search reuses up to 4,096 exact difference tests per call. It returns edges in order of the larger endpoint, then the smaller one, preserving the order of the colour clauses. The front end caches up to four ordered tables of at most 5,000 points and gives callers separate copies of the edge lists.

## The independent distance test

[proof446.py](../tests/proof446.py) tests every pair directly. It computes the 21 coefficients of D(t)D(t⁻¹) − 49 modulo t²¹ − 1. Write these in a 3 by 7 array M, putting coefficient 7i + 3j modulo 21 in position (i,j). Every row and column sums to zero when the corresponding powers of ζ are added. Thus an array of the form M(i,j) = r(i) + c(j) vanishes at ζ.

Conversely these arrays form a space of dimension 3 + 7 − 1 = 9 over the rationals. The kernel of evaluation has dimension 21 − 12 = 9. Hence vanishing is equivalent to the twelve equalities

```text
M(i,j) + M(0,0) = M(i,0) + M(0,j)     (1 ≤ i ≤ 2, 1 ≤ j ≤ 6).
```

## Which formula to check

Variable kv + c + 1 assigns colour c to vertex v, both indexed from zero. For each vertex require at least one colour. For each edge and each colour forbid its two ends from having that colour in common. The vertices of a clique have distinct colours. A permutation of the colour names gives any prescribed ordering of those colours.

| Producer | Vertex clauses and pins |
| --- | --- |
| [fab.py certify](commands.md#certify) | Exactly one colour per vertex. Each positive clause is followed by the exclusions for that vertex. Pin a triangle of maximum degree sum when one exists. |
| [FabSolver](native.md#fabsolver) with `--cnf-out` | All positive vertex clauses first, then the exclusions. The direct solver can pin up to k vertices of a clique it finds when there are no explicit literals. Clique search is bounded. |
| [G440](proof440.md) | One positive clause per vertex. Edges in lexicographic order. Pin vertices 113, 268 and 347 to colours 0, 1 and 2. |
| [G446-01](proof446.md) | Use the exact Python encoding, including the exclusions and the chosen triangle. |

The G440 formula permits a nonempty set of colours at a vertex. Adjacent sets are disjoint, so selecting one element of each set gives a proper colouring. This accounts for the smaller formula. A proof refers to clauses by number. Keep each proof together with the exact formula used to generate it.
