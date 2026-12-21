// CDCL search over colour-elimination literals with bitboard domains,
// triangle/diamond propagators, assumption/CnC incremental solving, and streaming LRAT deletions.
#pragma once

#include "common.hpp"
#include "graph.hpp"
#include "proof.hpp"

#include <atomic>
#include <bit>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace sc {

struct SharedPool {
    std::mutex m;
    std::vector<std::vector<int>> clauses;
    std::vector<int> source_thread;
    std::atomic<bool> unsat{false};
};

struct SolverOptions {
    int k = 4;
    bool tri = true;
    bool diamond = true;
    int diamond_trigger = 2; // 2 = lazy (<=2), 3 = eager (<=3)
    bool kempe = true;
    int branch = 0; // 0 = VSIDS, 1 = DSATUR on bitboards
    u64 seed = 0;
    double time_limit = 0;
    const Timer *timer = nullptr;
    std::atomic<bool> *stop = nullptr;
    std::vector<int> swap_colours;
    std::vector<std::vector<int>> vertex_auts;
    SharedPool *pool = nullptr;
    int thread_id = 0;
    int restart_base = 100;
    int restart_mode = 1; // 0 = Luby, 1 = glucose, 2 = mixed
    int random_top = 0;
    bool positive_phase = true;
    bool eager_lrat_del = true; // eagerly emit LRAT deletions for level-0 satisfied / subsumed clauses
    std::vector<int> init_col;  // optional per-vertex phase-preference seed (0 fixed vars)
};

struct Stats {
    u64 decisions = 0, conflicts = 0, propagations = 0, kempe_learned = 0, aut_learned = 0;
    u64 diamond_props = 0, tri_props = 0, learned = 0, restarts = 0, reductions = 0, imported = 0;
    u64 lemmas = 0, minimised = 0, lrat_dels = 0;
};

class Solver {
  public:
    Solver(const Graph &g, const BaseCnf &cnf, const SolverOptions &opt, LratWriter *proof);

    // Loads root pins and optional extra binary/symmetry clauses (non-LRAT only).
    // Returns false if the root formula is already UNSAT.
    bool init_root(const std::vector<std::vector<int>> &extra_clauses = {});

    // Update timer/wall deadline when reusing this persistent solver across cubes.
    void set_deadline(const Timer *t, double lim) {
        opt.timer = t;
        opt.time_limit = lim;
    }

    // Standard solve (from level 0). Returns 10 (SAT), 20 (UNSAT), or 0 (stopped/timeout).
    int solve();

    // Incremental assumption solve (assumptions are solver literals: mklit(var, neg)).
    // Keeps globally valid learned clauses across calls.
    // If UNSAT under assumptions, fills `blocking_clause_out` (subset of ~assumptions; empty = globally UNSAT)
    // and `blocking_id_out` (LRAT clause id if proof != nullptr).
    int solve_assumptions(const std::vector<int> &assumptions, u64 conflict_budget,
                          std::vector<int> &blocking_clause_out, i64 *blocking_id_out = nullptr);

    // Expose root domains after init_root() (for CnC cuber / DFS / Kempe racers).
    const std::vector<Mask> &root_dom() const {
        return dom;
    }

    // Expose level-0 unit LRAT id for a solver variable (or 0).
    i64 level0_unit_id(int var) const {
        return unit_id[static_cast<size_t>(var)];
    }

    std::vector<int> colouring;
    Stats st;
    bool proof_ok = true;
    std::string proof_error;

    bool audit_planes() const;

  private:
    enum : std::uint8_t {
        R_NONE,
        R_DEC,
        R_ALO,
        R_AMO,
        R_EDGE,
        R_CLAUSE,
        R_TRI,
        R_DIA,
        R_UNIT,
        R_PIN
    };

    struct Reason {
        std::uint8_t kind = R_NONE;
        std::uint8_t pad = 0;
        Mask mask = 0;
        std::int32_t a = 0;
        std::int32_t b = 0;
    };

    struct Watch {
        std::uint32_t cref;
        int blocker;
    };

    struct LemmaKey {
        int kind, x, y, z, w, m;

        bool operator==(const LemmaKey &o) const {
            return kind == o.kind && x == o.x && y == o.y && z == o.z && w == o.w && m == o.m;
        }
    };

    struct LemmaHash {
        size_t operator()(const LemmaKey &k) const {
            u64 h = 1469598103934665603ULL;
            for (int v : {k.kind, k.x, k.y, k.z, k.w, k.m})
                h = (h ^ static_cast<u64>(static_cast<std::uint32_t>(v))) * 1099511628211ULL;
            return static_cast<size_t>(h);
        }
    };

    static constexpr int HDR = 5;

    const Graph &g;
    const BaseCnf &cnf;
    SolverOptions opt;
    LratWriter *proof;
    bool lrat;
    std::unique_ptr<LocalProver> prover;
    int n, k, nvars, W, Wn;
    std::vector<signed char> val;
    std::vector<int> lvl, tpos;
    std::vector<Reason> rsn;
    std::vector<int> vof, cof;
    std::vector<int> trail, trail_lim;
    size_t qhead = 0;
    std::vector<Mask> dom;
    std::vector<int> colour;
    std::vector<u64> avail;
    std::vector<i64> unit_id;
    size_t units_done = 0;
    std::vector<std::uint32_t> arena;
    std::vector<std::uint32_t> learnts;
    size_t wasted = 0;
    std::vector<std::vector<Watch>> watches;
    std::vector<double> act;
    double var_inc = 1.0;
    std::vector<int> heap, heap_pos;
    std::vector<char> phase;
    std::vector<char> seen;
    std::unordered_map<LemmaKey, i64, LemmaHash> lemma_ids;
    int conf_lit = -1;
    Reason conf_r;
    SplitMix64 rng;
    std::vector<u64> scratch1, scratch2;
    std::vector<u64> branch_zero, branch_unit, branch_pair, branch_triple;
    std::vector<std::vector<int>> pending;
    size_t pool_read = 0;
    double cla_inc = 1.0;
    size_t max_learnts = 0;
    unsigned abstract_levels = 0;
    // Reuse reason storage by depth when minimizing successive learnt clauses.
    struct ReasonFrame {
        int var;
        std::vector<int> lits;
        size_t next;
    };
    std::vector<ReasonFrame> reason_stack;
    std::vector<int> analysis_lits, analysis_resolved, analysis_redundant, analysis_clear;
    std::vector<std::uint32_t> level_stamp;
    std::uint32_t stamp = 0;
    bool root_initialized = false;
    bool root_unsat = false;
    int assume_level = 0;

    int dl() const {
        return static_cast<int>(trail_lim.size());
    }

    int value(int lit) const {
        const int x = val[static_cast<size_t>(litvar(lit))];
        return litneg(lit) ? -x : x;
    }

    std::uint32_t csize(std::uint32_t cr) const {
        return arena[cr];
    }

    std::uint32_t *clits(std::uint32_t cr) {
        return arena.data() + cr + HDR;
    }

    const std::uint32_t *clits(std::uint32_t cr) const {
        return arena.data() + cr + HDR;
    }

    i64 cid(std::uint32_t cr) const {
        return static_cast<i64>(arena[cr + 2] | (static_cast<u64>(arena[cr + 3]) << 32));
    }

    bool cdeleted(std::uint32_t cr) const {
        return (arena[cr + 1] & 2u) != 0;
    }

    std::uint32_t clbd(std::uint32_t cr) const {
        return arena[cr + 1] >> 8;
    }

    float cact(std::uint32_t cr) const {
        return std::bit_cast<float>(arena[cr + 4]);
    }

    void set_cact(std::uint32_t cr, float value) {
        arena[cr + 4] = std::bit_cast<std::uint32_t>(value);
    }

    void bump_cact(std::uint32_t cr, float delta) {
        set_cact(cr, cact(cr) + delta);
    }

    int solve_assumptions_impl(const std::vector<int> &assumptions, u64 conflict_budget,
                               std::vector<int> &blocking_clause_out, i64 *blocking_id_out);
    std::uint32_t alloc_clause(const std::vector<int> &lits, i64 id, std::uint32_t lbd);

    void assign(int lit, Reason r);

    bool enqueue(int lit, Reason r) {
        const int v = value(lit);
        if (v > 0)
            return true;
        if (v < 0) {
            conf_lit = lit;
            conf_r = r;
            return false;
        }
        assign(lit, r);
        return true;
    }

    void backtrack(int level);
    bool propagate();
    bool triangle(int v);
    bool diamond_check(int v);

    void reason_lits(int lit, const Reason &r, std::vector<int> &out) const;
    i64 reason_id(int lit, const Reason &r);
    void analyze(std::vector<int> &learnt, int &bt_level, std::uint32_t &lbd, std::vector<i64> &hints);
    void analyze_final(int conflict_lit, const Reason &conflict_r, std::vector<int> &out, std::vector<i64> &hints);
    bool lit_redundant(int lit, std::vector<int> &redundant_vars);
    void collect_hints(const std::vector<int> &vars_in_order, int conflict_lit, const Reason &conflict_r,
                       std::vector<i64> &hints);
    void emit_level0_units();
    void final_empty();
    bool add_clause_level0(std::vector<int> lits, i64 id, bool protect_lrat = false);
    bool probe_and_add(const std::vector<int> &cand, bool &unsat);
    void generalise(const std::vector<int> &learnt, std::uint32_t lbd);
    bool restart_work(const std::vector<int> &assumptions);
    bool apply_assumptions(const std::vector<int> &assumptions, std::vector<int> &blocking_out, i64 *blocking_id);
    void reduce_db();
    void collect_garbage();
    void sweep_satisfied_level0();

    void heap_insert(int var);
    void heap_up(int i);
    void heap_down(int i);
    int heap_pop();
    void bump(int var);
    int pick_branch();
    bool out_of_time();
};

} // namespace sc
