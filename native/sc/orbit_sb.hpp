// Native cyclic/dihedral & general vertex-orbit symmetry breaking (BreakID-free).
#pragma once

#include "common.hpp"
#include "graph.hpp"

#include <vector>

namespace sc {

struct OrbitBreakResult {
    std::vector<std::vector<int>> clauses; // solver literals (2*var+neg): binary lex-leader clauses
    int orbits_broken = 0;
    int group_size = 1;
};

// Computes the stabilizer subgroup of `aut` preserving `pins` setwise, builds a stabilizer chain
// over unpinned vertices, and emits canonical lex-leader binary clauses col(p_i) <= col(u) for
// u in S_i(p_i).  Safe under arbitrary --lits because any generator moving pins is excluded.
OrbitBreakResult build_orbit_breaking(const Graph &g, int k, const AutInfo &aut, const std::vector<int> &pins,
                                      int max_orbits = 16, int max_clauses = 4096);

} // namespace sc
