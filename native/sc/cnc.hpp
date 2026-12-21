// Coloring-tuned Lookahead Cuber + Work-Stealing Cube-and-Conquer engine.
#pragma once

#include "common.hpp"
#include "graph.hpp"
#include "lan_coord.hpp"
#include "proof.hpp"
#include "solver.hpp"

#include <atomic>
#include <vector>

namespace sc {

struct CncConfig {
    int threads = 1;
    int cube_limit = 0;  // 0 = auto (max(64, threads * 16))
    int cube_depth = 12; // max lookahead split depth
    double time_limit = 0;
    bool kempe_racer = true;
    int dfs_lanes = 0;
    lan::ShardSpec shard; // optional coordinator-free LAN sharding
};

struct CncResult {
    int status = 0; // 10 SAT, 20 UNSAT, 0 TIMEOUT
    std::vector<int> colouring;
    std::string found_by;
    int cubes_generated = 0;
    int cubes_solved = 0;
    int assigned_cubes = 0;
    u64 manifest_hash = 0;
    bool shard_unsat = false;
    u64 kempe_moves = 0;
    u64 dfs_nodes = 0;
    Stats st;
    bool proof_ok = true;
    std::string proof_error;
};

// Runs Lookahead Cube-and-Conquer (and optional LRAT cube-tree proof if `proof != nullptr`).
CncResult run_cnc(const Graph &g, const BaseCnf &cnf, const SolverOptions &base_opt,
                  const std::vector<std::vector<int>> &extra_clauses, const CncConfig &cfg, const Timer &timer,
                  std::atomic<bool> &stop, LratWriter *proof = nullptr);

} // namespace sc
