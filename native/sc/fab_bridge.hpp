// Interfaces to the SpecColor, Kempe, Tabu and word-oracle kernels.
#pragma once

#include "bridge.hpp"
#include "cnc.hpp"
#include "common.hpp"
#include "lan_coord.hpp"
#include "proc_priority.hpp"
#include "graph.hpp"
#include "kempe.hpp"
#include "orbit_sb.hpp"
#include "proof.hpp"
#include "run.hpp"
#include "solver.hpp"
#include "word_oracle.hpp"

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace fab_bridge {

// Build a SpecColor Graph (CSR + AVX2 bitboards for n <= 4096 + diamonds) from 0-based edges.
sc::Graph build_sc_graph(int n, const std::vector<std::pair<int, int>> &edges);

// AVX2 bitboard propagation & word-parallel --pairs triangle stripping for n <= 4096.
// Updates `dom` (bitmask of allowed colours per vertex, bit c = colour c) in place.
// Returns false on contradiction (empty domain), true if consistent fixpoint reached.
bool avx2_propagate_domains(const sc::Graph &g, int k, std::vector<sc::Mask> &dom, bool pairs_rule,
                            std::uint64_t *propagations_out = nullptr);

// Connected (a, b)-Kempe component interchange on a proper colouring `col` (skipping `hole` if >= 0).
// Returns true if at least one vertex changed colour and the swap was strictly proper.
bool kempe_swap_component(const std::vector<std::vector<int>> &adj, std::vector<std::uint8_t> &col, int start_v,
                          int c_other, int hole = -1);

// Zero-dependency in-process CDCL handoff for a FabSolver cube (`--hybrid=N`):
// Takes propagated per-vertex colour bitmasks `dom[0..n-1]` (bit c = colour c allowed).
// Returns 10 (SAT, fills `colouring_out`), 20 (UNSAT), or 0 (stopped/timeout).
int solve_cube_cdcl_inprocess(const sc::Graph &g, int k, const std::vector<sc::Mask> &dom, double time_limit,
                              std::uint64_t seed, std::atomic<bool> *stop, std::vector<int> &colouring_out,
                              sc::Stats *stats_out = nullptr, const std::vector<int> &init_col = {});

// Persistent in-process CDCL solver reused across hybrid cubes & rem_open DFS leaves.
class PersistentCdclCubeSolver {
  public:
    PersistentCdclCubeSolver(const sc::Graph &g, int k, std::uint64_t seed, std::atomic<bool> *stop,
                             const std::vector<int> &init_col = {}, const std::vector<int> &dimacs_lits = {});
    int solve_dom(const std::vector<sc::Mask> &dom, double time_limit, std::vector<int> &colouring_out,
                  bool &global_unsat_out, sc::Stats *stats_out = nullptr);
    const sc::Stats &stats() const;

  private:
    sc::BaseCnf cnf_;
    sc::SolverOptions opt_;
    std::unique_ptr<sc::Solver> solver_;
    int n_ = 0;
    int k_ = 0;
    bool root_unsat_ = false;
    sc::Stats zero_stats_{};
};

// Cooperative CDCL + Kempe-Tabu portfolio result (for racing alongside FabSolver DFS/Tabu).
struct CoopResult {
    std::atomic<int> status{0}; // 0 = none/timeout, 10 = SAT, 20 = UNSAT
    std::mutex mu;
    std::vector<int> colouring;
    std::string winner; // "cdcl" or "kempe-tabu"
    std::uint64_t cdcl_conflicts = 0;
    std::uint64_t kempe_moves = 0;
    std::atomic<std::uint64_t> total_cdcl_conflicts{0};
    std::atomic<std::uint64_t> total_cdcl_decisions{0};
    std::atomic<std::uint64_t> total_kempe_moves{0};
};

// Run `n_cdcl` SpecColor-v7 CDCL+Kempe lanes (sharing LBD<=3 clauses via sc::SharedPool)
// and `n_kempe` Kempe-Chain Tabu lanes, stopping immediately when `stop` becomes true or a verdict is found.
void run_cdcl_and_kempe_lanes(const sc::Graph &g, int k, const std::vector<int> &dimacs_lits,
                              const std::vector<sc::Mask> &root_dom, int n_cdcl, int n_kempe, double time_limit,
                              std::uint64_t seed, bool sym, std::atomic<bool> &stop, CoopResult &out,
                              std::atomic<bool> *aux_stop = nullptr, const std::vector<int> &init_col = {});

// Full SpecColor-v8 solve with optional Lookahead CnC, Orbit-SB, and native LRAT proof generation & verification.
sc::RunResult run_sc_with_lrat(const sc::Graph &g, int k, const std::vector<int> &dimacs_lits, int threads,
                               double time_limit, std::uint64_t seed, bool sym, const std::string &lrat_path,
                               const std::string &cnf_path, bool check_lrat, bool use_cnc = false,
                               bool use_orbit_sb = false, int cube_limit = 0, int cube_depth = 12,
                               const lan::ShardSpec &shard = {}, const std::string &stop_file = "",
                               const std::string &receipt_path = "", const std::vector<int> &init_col = {});

// Invoke sibling `lrat_compact` binary to compact `lrat_path` against `cnf_path` in place (with --verify).
bool compact_lrat_in_place(const std::string &self_exe_path, const std::string &cnf_path, const std::string &lrat_path,
                           std::string &err_out);

// Native deg_B = 3 bridge & pure-triangle site detector for FabGen `--bridges`.
sc::BridgeReport detect_deg3_bridges(const sc::Graph &U, const std::vector<int> &base_verts);

// Start the optional GPU helper when enabled. If the executable or device
// is unavailable, the CPU search can continue.
struct GpuSiblingOptions {
    std::string gpu_tool;
    std::string stop_file;
    std::string elite_dir;
    int elite_poll_sec = 0;
    std::string best_out;
    std::string init_col;
    double warm_fraction = -1.0;
    bool dls = false;
    bool wide_shake = false;
};

void run_gpu_racer_sibling(const std::string &self_exe_path, const std::string &graph_path, int k,
                           const std::string &lits_path, double time_limit, std::uint64_t seed,
                           const std::string &priority_mode, int walkers, int n_verts, std::atomic<bool> &stop,
                           CoopResult &out, std::string &note_out, const GpuSiblingOptions &extra_opts = {});

} // namespace fab_bridge
