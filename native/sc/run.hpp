// Orchestration of one solve (pins, orbit-SB, CnC, GPU racer, LRAT, verification).
#pragma once

#include "common.hpp"
#include "graph.hpp"
#include "lan_coord.hpp"
#include "solver.hpp"

#include <string>
#include <vector>

namespace sc {

struct RunConfig {
    int k = 4;
    std::vector<int> lits; // DIMACS literals from --lits / --assume / --pin-groups
    int threads = 1;
    double time_limit = 0;
    std::atomic<bool> *stop_flag = nullptr; // optional per-call flag shared with the caller
    bool sym = true;
    bool orbit_sb = true; // native vertex-orbit symmetry breaking (--orbit-sb / --orbit-break=on|off)
    bool kempe = true;
    bool diamond = true;
    int diamond_trigger = -1;
    bool tri = true;
    bool cnc = false;      // Lookahead Cube-and-Conquer (--cnc)
    int cube_limit = 0;    // --cube-limit / --cnc-cubes
    int cube_depth = 12;   // --cube-depth
    bool gpu_race = false; // --gpu-race (launch gpu_racer.exe in parallel on SAT)
    std::string gpu_tool;  // --gpu-tool=<path>
    std::string lrat_path, cnf_path, aut_path;
    bool lrat_unpinned = false;
    bool eager_lrat_del = true;
    int branch = -1;
    int restart_mode = -1;
    int random_top = -1;
    int dfs_lanes = -1;
    bool dfs_only = false;
    u64 seed = 0;
    bool check_lrat = false;
    bool verbose = false;
    std::vector<int> init_col; // optional native warm_sat phase preference
    lan::ShardSpec shard;      // optional CnC sharding
    std::string stop_file;     // optional cluster stop-file
    std::string receipt_path;  // optional JSON shard receipt path
};

struct RunResult {
    int status = 2; // 10 colourable, 20 not colourable, 0 timeout/shard_unsat, 2 error
    std::vector<int> colouring;
    Stats st;
    double seconds = 0;
    int threads_used = 1;
    std::string error;
    std::vector<int> pins;
    std::vector<int> clique;
    AutInfo aut;
    std::string lrat_msg;
    bool lrat_checked = false, lrat_ok = false;
    u64 kempe_moves = 0;
    bool found_by_local_search = false;
    std::string found_by;
    int dfs_lanes = 0;
    u64 dfs_nodes = 0;
    int cnc_cubes = 0;
    int assigned_cubes = 0;
    int solved_cubes = 0;
    u64 manifest_hash = 0;
    bool shard_unsat = false;
    bool stopped_by_stopfile = false;
    int orbit_breaks = 0;
    u64 lrat_dels = 0;
};

RunResult run_solver(const Graph &g, const RunConfig &cfg);
void align_clique_colours(std::vector<int> &col, const std::vector<int> &clique, int k);

inline bool verify_colouring(const Graph &g, int k, const std::vector<int> &col, const std::vector<int> &lits,
                      std::string &why) {
    if (static_cast<int>(col.size()) != g.n) {
        why = "colouring has the wrong length";
        return false;
    }
    for (int v = 0; v < g.n; v++)
        if (col[static_cast<size_t>(v)] < 0 || col[static_cast<size_t>(v)] >= k) {
            why = "vertex " + std::to_string(v) + " has no valid colour";
            return false;
        }
    for (const auto &[a, b] : g.edges)
        if (col[static_cast<size_t>(a)] == col[static_cast<size_t>(b)]) {
            why = "edge " + std::to_string(a) + "-" + std::to_string(b) + " is monochromatic";
            return false;
        }
    for (int d : lits) {
        const int var = std::abs(d) - 1;
        const bool is = col[static_cast<size_t>(var / k)] == var % k;
        if (is != (d > 0)) {
            why = "literal " + std::to_string(d) + " is violated";
            return false;
        }
    }
    return true;
}

} // namespace sc
