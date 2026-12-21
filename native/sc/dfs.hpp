// Randomised DFS lane for the colourable side of a portfolio / CnC.
#pragma once

#include "common.hpp"
#include "graph.hpp"

#include <atomic>
#include <vector>

namespace sc {

struct DfsStats {
    u64 nodes = 0, restarts = 0;
};

bool dfs_colour(const Graph &g, int k, const std::vector<Mask> &rootdom, u64 seed, std::atomic<bool> &stop,
                std::vector<int> &out, DfsStats &st, u64 restart_unit = 20000, u64 max_nodes = 0, int lane = 0,
                int lanes = 0, std::atomic<size_t> *shared_next = nullptr);

} // namespace sc
