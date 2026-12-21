// Deg_B = 3 external-site detector (2-point forced-clash bridges and 3-point pure triangles).
#pragma once

#include "graph.hpp"

#include <array>
#include <string>
#include <utility>
#include <vector>

namespace sc {

struct BridgeReport {
    int universe_n = 0, base_n = 0;
    std::vector<int> degB;
    std::vector<int> contacts4;                // x not in B with deg_B(x) >= 4
    std::vector<int> deg3;                     // x not in B with deg_B(x) == 3
    std::vector<std::pair<int, int>> bridges;  // (x, y): deg_B(x)=3, y not in B, x-y edge, deg_B(y) >= 3
    std::vector<std::array<int, 3>> triangles; // (x, y, z): deg_B(x)=3, y,z not in B, triangle, deg_B(y), deg_B(z) >= 2
    std::vector<int> caught;                   // distinct deg-3 x in a bridge or triangle
};

bool read_vtx(const std::string &path, int universe_n, std::vector<int> &base, std::string &err);
BridgeReport detect_bridges(const Graph &U, const std::vector<int> &base, int min_contacts = 4);
Graph induced_subgraph(const Graph &U, const std::vector<int> &verts);

struct BridgeCliOptions {
    int k = 4;
    bool solve = false;
    double time_per_site = 10;
    int threads = 1;
    bool quiet = false;
    int max_print = 1000000;
};

int bridge_cli(const std::string &universe_path, const std::string &vtx_path, const BridgeCliOptions &opt);

} // namespace sc
