// Graph input, adjacency (dense bitsets / sparse CSR), diamonds, cliques, automorphisms.
#pragma once

#include "common.hpp"

#include <string>
#include <utility>
#include <vector>

namespace sc {

struct Diamond {
    int a, b; // the shared edge
    int u, v; // the two (non-adjacent) tips, both joined to a and b
};

struct Graph {
    int n = 0;
    std::vector<std::pair<int, int>> edges; // in file order (duplicates kept: they are CNF clauses too)
    std::vector<int> off, nbr, nbr_edge;    // CSR without duplicates; nbr_edge = index of first file edge
    std::vector<int> deg;
    int W = 0;                // 64-bit words per vertex bitset, padded to AVX2 lanes
    bool dense = false;       // adjacency bitsets present (n <= kDenseLimit)
    std::vector<u64> adjbits; // n * W

    std::vector<Diamond> diamonds;
    std::vector<int> dia_off, dia_idx; // per vertex: the diamonds it belongs to
    i64 triangles = 0;
    std::vector<int> tri_deg; // per-vertex count of triangles

    const u64 *adj(int v) const {
        return adjbits.data() + static_cast<size_t>(v) * W;
    }

    bool adjacent(int u, int v) const;
    int edge_index(int u, int v) const; // -1 if not adjacent
};

bool read_edges(const std::string &path, Graph &g, std::string &err);
// Builds CSR, bitsets, degree, triangles, diamonds (capped). Edges must be loaded already (g.n set).
void build_graph(Graph &g, size_t diamond_cap = 4000000);
// Reads a DIMACS-style literal file (signed ints, 0 ignored). Checks range 1..n*k.
bool read_lits(const std::string &path, int n, int k, std::vector<int> &dimacs_lits, std::string &err);
// Parses comma/space-separated DIMACS literals from a string.
bool parse_lits_string(const std::string &text, int n, int k, std::vector<int> &dimacs_lits, std::string &err);
// Reads pin groups (one group per line, space-separated DIMACS literals).
bool read_pin_groups(const std::string &path, int n, int k, std::vector<std::vector<int>> &groups, std::string &err);

// Automorphisms -------------------------------------------------------------------------------
struct AutInfo {
    std::vector<std::vector<int>> generators; // verified automorphisms
    std::vector<int> orbit;                   // orbit representative per vertex
    int orbits = 0;
    int wl_cells = 0; // cells of the 1-WL equitable partition
    std::string kind; // e.g. "trivial", "C7", "D6", "gens=..."
    long long group_order_estimate = 1;
};

// A large clique, preferring cliques stabilized by `aut` (if provided) on ties in size.
std::vector<int> find_clique(const Graph &g, int cap, double budget_seconds, const AutInfo *aut = nullptr);

bool read_aut_file(const std::string &path, const Graph &g, AutInfo &info, std::string &err);
void detect_automorphisms(const Graph &g, AutInfo &info, double budget_seconds);
bool is_automorphism(const Graph &g, const std::vector<int> &perm);
void recompute_aut_info(const Graph &g, AutInfo &info);

} // namespace sc
