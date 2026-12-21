// Kempe-chain tabu local search racer.
#pragma once

#include "common.hpp"
#include "graph.hpp"

#include <atomic>
#include <vector>

namespace sc {

bool kempe_tabu(const Graph &g, int k, const std::vector<Mask> &rootdom, u64 seed, std::atomic<bool> &stop,
                std::vector<int> &out, u64 &kempe_moves, u64 max_iters = 0);

} // namespace sc
