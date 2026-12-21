// Coloring-tuned Lookahead Cuber (K4-e diamond + Kempe-pivot impact) & Work-Stealing CnC.
#include "cnc.hpp"

#include "dfs.hpp"
#include "kempe.hpp"

#include <algorithm>
#include <cmath>
#include <deque>
#include <mutex>
#include <queue>
#include <thread>

namespace sc {

namespace {

// Lightweight domain-only lookahead propagator (unit + triangle naked pair + K4-e diamond).
struct LookaheadState {
    const Graph &g;
    int n, k;
    std::vector<Mask> dom;
    std::vector<int> queue;
    std::vector<char> queued;
    u64 unit_props = 0;
    u64 new_pairs = 0;
    u64 diamond_props = 0;
    bool use_tri = true;
    bool use_dia = true;

    LookaheadState(const Graph &gr, int kk, const std::vector<Mask> &init_dom, bool tri, bool dia)
        : g(gr), n(gr.n), k(kk), dom(init_dom), queued(static_cast<size_t>(gr.n), 0), use_tri(tri), use_dia(dia) {}

    bool remove(int w, int c) {
        const Mask m = dom[static_cast<size_t>(w)];
        if (!((m >> c) & 1u))
            return true;
        const Mask nm = static_cast<Mask>(m & ~(1u << c));
        if (nm == 0)
            return false;
        dom[static_cast<size_t>(w)] = nm;
        unit_props++;
        const int cnt = popc32(nm);
        if (cnt == 2)
            new_pairs++;
        if (cnt <= (use_dia ? 3 : 2) && !queued[static_cast<size_t>(w)]) {
            queued[static_cast<size_t>(w)] = 1;
            queue.push_back(w);
        }
        return true;
    }

    bool assign_colour(int v, int c) {
        const Mask m = dom[static_cast<size_t>(v)];
        if (!((m >> c) & 1u))
            return false;
        if (m == static_cast<Mask>(1u << c))
            return true;
        dom[static_cast<size_t>(v)] = static_cast<Mask>(1u << c);
        if (!queued[static_cast<size_t>(v)]) {
            queued[static_cast<size_t>(v)] = 1;
            queue.push_back(v);
        }
        return propagate();
    }

    bool propagate() {
        size_t head = 0;
        while (head < queue.size()) {
            const int v = queue[head++];
            queued[static_cast<size_t>(v)] = 0;
            const Mask d = dom[static_cast<size_t>(v)];
            const int cnt = popc32(d);
            if (cnt == 0)
                return false;
            if (cnt == 1) {
                const int c = ctz32(d);
                for (int i = g.off[v]; i < g.off[v + 1]; i++) {
                    if (!remove(g.nbr[static_cast<size_t>(i)], c))
                        return false;
                }
            } else if (cnt == 2 && use_tri) {
                const int c1 = ctz32(d), c2 = ctz32(static_cast<unsigned>(d & (d - 1)));
                for (int i = g.off[v]; i < g.off[v + 1]; i++) {
                    const int u = g.nbr[static_cast<size_t>(i)];
                    if (dom[static_cast<size_t>(u)] != d)
                        continue;
                    int a = g.off[v], b = g.off[u];
                    const int ae = g.off[v + 1], be = g.off[u + 1];
                    while (a < ae && b < be) {
                        const int x = g.nbr[static_cast<size_t>(a)], y = g.nbr[static_cast<size_t>(b)];
                        if (x < y)
                            a++;
                        else if (y < x)
                            b++;
                        else {
                            if (!remove(x, c1) || !remove(x, c2))
                                return false;
                            a++;
                            b++;
                        }
                    }
                }
            }
            if (cnt <= 2 && use_dia && g.dia_off[static_cast<size_t>(v)] != g.dia_off[static_cast<size_t>(v) + 1]) {
                for (int i = g.dia_off[static_cast<size_t>(v)]; i < g.dia_off[static_cast<size_t>(v) + 1]; i++) {
                    const Diamond &D = g.diamonds[static_cast<size_t>(g.dia_idx[static_cast<size_t>(i)])];
                    const Mask du = dom[static_cast<size_t>(D.u)], dv = dom[static_cast<size_t>(D.v)];
                    if (du == dv)
                        continue;
                    const Mask U =
                        static_cast<Mask>(dom[static_cast<size_t>(D.a)] | dom[static_cast<size_t>(D.b)] | du | dv);
                    if (popc32(U) != 3)
                        continue;
                    unsigned ru = static_cast<unsigned>(du & ~dv), rv = static_cast<unsigned>(dv & ~du);
                    while (ru) {
                        diamond_props++;
                        if (!remove(D.u, ctz32(ru)))
                            return false;
                        ru &= ru - 1;
                    }
                    while (rv) {
                        diamond_props++;
                        if (!remove(D.v, ctz32(rv)))
                            return false;
                        rv &= rv - 1;
                    }
                }
            }
        }
        queue.clear();
        return true;
    }

    double impact_score() const {
        return static_cast<double>(unit_props) + 2.0 * static_cast<double>(new_pairs)
               + 3.0 * static_cast<double>(diamond_props);
    }

    bool all_coloured() const {
        for (int v = 0; v < n; v++)
            if (popc32(dom[static_cast<size_t>(v)]) != 1)
                return false;
        return true;
    }

    std::vector<int> extract_colouring() const {
        std::vector<int> col(static_cast<size_t>(n), 0);
        for (int v = 0; v < n; v++)
            col[static_cast<size_t>(v)] = ctz32(dom[static_cast<size_t>(v)]);
        return col;
    }
};

struct Cube {
    std::vector<int> assumptions; // solver literals
    std::vector<Mask> dom;
    int depth = 0;
    size_t sequence = 0;
    i64 priority = 0;
};

void add_stats(Stats &a, const Stats &b) {
    a.decisions += b.decisions;
    a.conflicts += b.conflicts;
    a.propagations += b.propagations;
    a.kempe_learned += b.kempe_learned;
    a.aut_learned += b.aut_learned;
    a.diamond_props += b.diamond_props;
    a.tri_props += b.tri_props;
    a.learned += b.learned;
    a.restarts += b.restarts;
    a.reductions += b.reductions;
    a.imported += b.imported;
    a.lemmas += b.lemmas;
    a.minimised += b.minimised;
    a.lrat_dels += b.lrat_dels;
}

} // namespace

CncResult run_cnc(const Graph &g, const BaseCnf &cnf, const SolverOptions &base_opt,
                  const std::vector<std::vector<int>> &extra_clauses, const CncConfig &cfg, const Timer &timer,
                  std::atomic<bool> &stop, LratWriter *proof) {
    CncResult res;
    const int k = base_opt.k;
    const bool lrat = (proof != nullptr);

    // 1. Root initialization via Solver to get exact propagated root_dom (plus unit_ids if LRAT).
    Solver root_solver(g, cnf, base_opt, proof);
    if (!root_solver.init_root(extra_clauses)) {
        res.status = 20;
        res.st = root_solver.st;
        res.proof_ok = root_solver.proof_ok;
        res.proof_error = root_solver.proof_error;
        return res;
    }
    if (g.n == 0) {
        res.status = 10;
        return res;
    }

    const std::vector<Mask> root_dom = root_solver.root_dom();
    {
        LookaheadState st0(g, k, root_dom, base_opt.tri, base_opt.diamond);
        if (st0.all_coloured()) {
            res.status = 10;
            res.colouring = st0.extract_colouring();
            res.found_by = "cnc-cuber";
            return res;
        }
    }

    const int T = lrat ? 1 : std::max(1, cfg.threads);
    const int target_cubes = cfg.cube_limit > 0
                                 ? cfg.cube_limit
                                 : (cfg.shard.active() ? std::max<int>(64, static_cast<int>(cfg.shard.shard_total) * 16)
                                                       : std::max(64, T * 16));
    const int max_depth = cfg.cube_depth > 0 ? cfg.cube_depth : 12;

    // 2. Lookahead cuber: expand frontier best-first up to target_cubes.
    size_t sequence = 0;
    auto score_cube = [&](const std::vector<Mask> &dom, int depth) -> i64 {
        int uncoloured = 0, pairs = 0;
        for (int v = 0; v < g.n; v++) {
            const int cnt = popc32(dom[static_cast<size_t>(v)]);
            if (cnt > 1)
                uncoloured++;
            if (cnt == 2)
                pairs++;
        }
        return 10LL * uncoloured - pairs - 150LL * depth;
    };

    auto cmp = [](const Cube &a, const Cube &b) {
        return a.priority != b.priority ? a.priority < b.priority : a.sequence > b.sequence;
    };
    std::priority_queue<Cube, std::vector<Cube>, decltype(cmp)> pq(cmp);
    pq.push(Cube{{}, root_dom, 0, 0, score_cube(root_dom, 0)});

    std::vector<Cube> leaves;
    while (!pq.empty() && static_cast<int>(pq.size() + leaves.size()) < target_cubes) {
        if (stop.load(std::memory_order_relaxed) || (cfg.time_limit > 0 && timer.seconds() > cfg.time_limit)) {
            if (cfg.shard.active()) {
                // Fail closed: never emit a partial cube tree or truncated manifest_hash for a shard.
                res.status = 0;
                res.manifest_hash = 0ULL;
                res.cubes_generated = 0;
                res.assigned_cubes = 0;
                res.cubes_solved = 0;
                res.shard_unsat = false;
                return res;
            }
            break;
        }
        Cube cur = pq.top();
        pq.pop();
        if (cur.depth >= max_depth) {
            leaves.push_back(std::move(cur));
            continue;
        }

        // Select top candidate vertices by small domain + diamond + triangle + degree.
        std::vector<std::pair<double, int>> cands;
        for (int v = 0; v < g.n; v++) {
            const int cnt = popc32(cur.dom[static_cast<size_t>(v)]);
            if (cnt <= 1)
                continue;
            int sat_nbr = 0;
            for (int i = g.off[v]; i < g.off[v + 1]; i++) {
                if (popc32(cur.dom[static_cast<size_t>(g.nbr[static_cast<size_t>(i)])]) <= 2)
                    sat_nbr++;
            }
            const int dia = g.dia_off[static_cast<size_t>(v) + 1] - g.dia_off[static_cast<size_t>(v)];
            const int tri = g.tri_deg[static_cast<size_t>(v)];
            // Scale by ten. Only the domain term needs division.
            const double h = 8000.0 / (cnt * cnt) + (25LL * dia + 12LL * tri + 8LL * sat_nbr + 2LL * g.deg[v]);
            cands.push_back({h, v});
        }
        if (cands.empty()) {
            // Completely coloured.
            LookaheadState st(g, k, cur.dom, base_opt.tri, base_opt.diamond);
            res.status = 10;
            res.colouring = st.extract_colouring();
            res.found_by = "cnc-cuber";
            return res;
        }
        const size_t topk = std::min<size_t>(12, cands.size());
        std::partial_sort(cands.begin(), cands.begin() + static_cast<ptrdiff_t>(topk), cands.end(),
                          [](const auto &a, const auto &b) {
                              return a.first != b.first ? a.first > b.first : a.second < b.second;
                          });

        int best_v = -1;
        double best_vscore = -1.0;
        std::vector<std::pair<int, std::vector<Mask>>> best_children;

        for (size_t ci = 0; ci < topk; ci++) {
            const int v = cands[ci].second;
            const Mask d = cur.dom[static_cast<size_t>(v)];
            std::vector<std::pair<int, std::vector<Mask>>> children;
            double min_imp = 1e18, sum_imp = 0.0;
            int surviving = 0;
            for (unsigned m = d; m; m &= m - 1) {
                const int c = ctz32(m);
                LookaheadState ls(g, k, cur.dom, base_opt.tri, base_opt.diamond);
                if (!ls.assign_colour(v, c)) {
                    // A failed assumption still needs a CDCL proof. An empty domain
                    // vector marks a terminal case and never enters the split queue.
                    if (lrat)
                        children.emplace_back(c, std::vector<Mask>{});
                    continue;
                }
                if (ls.all_coloured()) {
                    res.status = 10;
                    res.colouring = ls.extract_colouring();
                    res.found_by = "cnc-cuber";
                    return res;
                }
                const double imp = ls.impact_score() + 1.0;
                min_imp = std::min(min_imp, imp);
                sum_imp += imp;
                surviving++;
                children.push_back({c, std::move(ls.dom)});
            }
            if (!lrat && surviving == 0) {
                // Current cube is proved UNSAT by lookahead.
                best_v = -2;
                break;
            }
            if (!lrat && surviving == 1) {
                // Forced unit by failed-literal pruning: replace cur in-place without increasing cube count.
                cur.assumptions.push_back(mklit(v * k + children[0].first, false));
                cur.dom = std::move(children[0].second);
                cur.priority = score_cube(cur.dom, cur.depth);
                pq.push(std::move(cur));
                best_v = -3;
                break;
            }
            const int branch_deg = std::max(2, surviving);
            const int diamonds = g.dia_off[v + 1] - g.dia_off[v];
            const int divisor = branch_deg * branch_deg;
            const double vscore = (20.0 * min_imp * sum_imp + static_cast<double>(diamonds) * divisor) / divisor;
            if (vscore > best_vscore) {
                best_vscore = vscore;
                best_v = v;
                best_children = std::move(children);
            }
        }

        if (best_v == -2)
            continue; // UNSAT cube pruned
        if (best_v == -3)
            continue; // unit-simplified cube pushed back
        if (best_v < 0 || best_children.empty()) {
            leaves.push_back(std::move(cur));
            continue;
        }

        for (auto &[c, child_dom] : best_children) {
            Cube child{cur.assumptions, std::move(child_dom), cur.depth + 1, ++sequence};
            child.assumptions.push_back(mklit(best_v * k + c, false));
            if (child.dom.empty()) {
                leaves.push_back(std::move(child));
            } else {
                child.priority = score_cube(child.dom, child.depth);
                pq.push(std::move(child));
            }
        }
    }
    while (!pq.empty()) {
        leaves.push_back(std::move(const_cast<Cube &>(pq.top())));
        pq.pop();
    }

    for (Cube &leaf : leaves)
        std::vector<Mask>().swap(leaf.dom);
    res.cubes_generated = static_cast<int>(leaves.size());
    if (leaves.empty() && !lrat) {
        // Every cube was pruned UNSAT during lookahead.
        res.status = 20;
        res.manifest_hash = 0x9e3779b97f4a7c15ULL;
        return res;
    }

    // Deterministic global order + manifest hash before sharding
    std::vector<size_t> global_order(leaves.size());
    for (size_t i = 0; i < leaves.size(); i++)
        global_order[i] = i;
    if (cfg.shard.active() && global_order.size() > 2) {
        int bits = 0;
        while ((static_cast<size_t>(1) << bits) < global_order.size())
            bits++;
        auto rev_bits = [bits](size_t x) {
            size_t r = 0;
            for (int b = 0; b < bits; b++)
                if ((x >> b) & 1u)
                    r |= static_cast<size_t>(1) << (bits - 1 - b);
            return r;
        };
        std::stable_sort(global_order.begin(), global_order.end(), [&](size_t a, size_t b) {
            return rev_bits(a) < rev_bits(b);
        });
    }
    uint64_t mhash = 0xcbf29ce484222325ULL;
    mhash = lan::fnv1a_mix(mhash, static_cast<uint64_t>(leaves.size()));
    for (size_t idx : global_order) {
        mhash = lan::fnv1a_mix(mhash, static_cast<uint64_t>(idx));
        mhash = lan::fnv1a_mix(mhash, static_cast<uint64_t>(leaves[idx].assumptions.size()));
        for (int lit : leaves[idx].assumptions) {
            mhash = lan::fnv1a_mix(mhash, static_cast<uint64_t>(static_cast<uint32_t>(lit)));
        }
    }
    res.manifest_hash = mhash;

    const std::vector<size_t> local_ids = cfg.shard.select_indices(global_order);
    res.assigned_cubes = static_cast<int>(local_ids.size());
    if (cfg.shard.active() && local_ids.empty() && !lrat) {
        res.shard_unsat = true;
        res.status = 0;
        return res;
    }

    // 3. Solve cubes: single-threaded if LRAT, work-stealing thread pool otherwise.
    if (lrat) {
        for (const auto &cube : leaves) {
            if (stop.load(std::memory_order_relaxed) || (cfg.time_limit > 0 && timer.seconds() > cfg.time_limit)) {
                res.status = 0;
                res.st = root_solver.st;
                return res;
            }
            std::vector<int> block;
            const int r = root_solver.solve_assumptions(cube.assumptions, 0, block, nullptr);
            res.cubes_solved++;
            if (r == 10) {
                res.status = 10;
                res.colouring = root_solver.colouring;
                res.found_by = "cnc-cdcl";
                res.st = root_solver.st;
                return res;
            }
            if (r == 0) {
                res.status = 0;
                res.st = root_solver.st;
                return res;
            }
            if (block.empty()) {
                // Globally UNSAT already proved and empty clause emitted.
                res.status = 20;
                res.st = root_solver.st;
                res.proof_ok = root_solver.proof_ok;
                res.proof_error = root_solver.proof_error;
                return res;
            }
        }
        // The solver retained the proved blocking clauses. Close the root in
        // the same solver so that every colour excluded by propagation has
        // its actual proof hints, including exclusions local to a subtree.
        std::vector<int> block;
        const int status = root_solver.solve_assumptions({}, 0, block, nullptr);
        res.st = root_solver.st;
        res.proof_ok = root_solver.proof_ok;
        res.proof_error = root_solver.proof_error;
        if (status == 10 || !block.empty()) {
            res.proof_ok = false;
            res.proof_error = "Cube refutations did not exclude every colouring";
        }
        res.status = res.proof_ok && status == 20 ? 20 : 0;
        return res;
    }

    // 4. Work-stealing parallel CnC (+ fast-SAT Kempe-tabu / DFS racers).
    const bool racer = T >= 3 && cfg.kempe_racer;
    int dfs_lanes = cfg.dfs_lanes;
    if (dfs_lanes < 0)
        dfs_lanes = (T >= 8) ? 1 : 0;
    dfs_lanes = std::max(0, std::min(dfs_lanes, T - 1 - (racer ? 1 : 0)));
    const int cdcl_workers = std::max(1, T - (racer ? 1 : 0) - dfs_lanes);

    struct WorkerQueue {
        std::mutex m;
        std::deque<Cube> dq;
    };

    std::vector<WorkerQueue> wqs(static_cast<size_t>(cdcl_workers));
    const int total_leaves = static_cast<int>(local_ids.size());
    // Round-robin initial distribution of assigned cubes (interleaving deep/high-priority cubes across workers).
    for (size_t i = 0; i < local_ids.size(); i++) {
        wqs[i % static_cast<size_t>(cdcl_workers)].dq.push_back(std::move(leaves[local_ids[i]]));
    }
    std::vector<Cube>().swap(leaves);

    SharedPool pool;
    std::mutex res_mu;
    int final_status = 0;
    bool shard_completed = false;
    std::vector<int> final_col;
    std::string found_by;
    std::vector<Stats> worker_stats(static_cast<size_t>(cdcl_workers));
    std::atomic<int> solved_count{0};
    std::atomic<bool> all_cubes_unsat{false};
    std::atomic<u64> kempe_moves{0};
    std::vector<u64> dfs_nodes(static_cast<size_t>(dfs_lanes), 0);

    auto pop_or_steal = [&](int wid, Cube &out) -> bool {
        {
            std::lock_guard<std::mutex> lk(wqs[static_cast<size_t>(wid)].m);
            if (!wqs[static_cast<size_t>(wid)].dq.empty()) {
                out = std::move(wqs[static_cast<size_t>(wid)].dq.front());
                wqs[static_cast<size_t>(wid)].dq.pop_front();
                return true;
            }
        }
        // Steal from the busiest worker's back.
        for (int pass = 0; pass < cdcl_workers; pass++) {
            const int victim = (wid + 1 + pass) % cdcl_workers;
            if (victim == wid)
                continue;
            std::lock_guard<std::mutex> lk(wqs[static_cast<size_t>(victim)].m);
            if (!wqs[static_cast<size_t>(victim)].dq.empty()) {
                out = std::move(wqs[static_cast<size_t>(victim)].dq.back());
                wqs[static_cast<size_t>(victim)].dq.pop_back();
                return true;
            }
        }
        return false;
    };

    auto cdcl_fn = [&](int wid) {
        SolverOptions o = base_opt;
        o.thread_id = wid;
        o.seed = base_opt.seed + static_cast<u64>(wid) * 17ULL + 1ULL;
        o.pool = (cdcl_workers > 1) ? &pool : nullptr;
        o.stop = &stop;
        if (cdcl_workers > 1) {
            o.branch = (wid % 4 == 3) ? 1 : 0;
            const int bases[4] = {100, 64, 200, 128};
            o.restart_base = bases[wid % 4];
            o.positive_phase = (wid % 2 == 0);
            o.restart_mode = (wid % 3 == 1) ? 2 : (wid % 3 == 2 ? 0 : 1);
            if (wid % 4 == 2)
                o.diamond = false;
        }
        Solver s(g, cnf, o, nullptr);
        if (!s.init_root(extra_clauses)) {
            std::lock_guard<std::mutex> lk(res_mu);
            if (final_status == 0)
                final_status = 20;
            stop.store(true);
            worker_stats[static_cast<size_t>(wid)] = s.st;
            return;
        }
        Cube cube;
        std::vector<int> block;
        while (!stop.load(std::memory_order_relaxed)) {
            if (cfg.time_limit > 0 && timer.seconds() > cfg.time_limit) {
                stop.store(true);
                break;
            }
            if (!pop_or_steal(wid, cube))
                break;
            const int r = s.solve_assumptions(cube.assumptions, 0, block);
            if (r == 10) {
                std::lock_guard<std::mutex> lk(res_mu);
                if (final_status == 0) {
                    final_status = 10;
                    final_col = s.colouring;
                    found_by = "cnc-cdcl";
                }
                stop.store(true);
                break;
            }
            if (r == 20) {
                if (block.empty()) {
                    // Globally UNSAT.
                    std::lock_guard<std::mutex> lk(res_mu);
                    if (final_status == 0)
                        final_status = 20;
                    stop.store(true);
                    break;
                }
                const int done = solved_count.fetch_add(1) + 1;
                if (done >= total_leaves) {
                    std::lock_guard<std::mutex> lk(res_mu);
                    if (cfg.shard.active()) {
                        shard_completed = true;
                    } else {
                        all_cubes_unsat.store(true);
                        if (final_status == 0)
                            final_status = 20;
                    }
                    stop.store(true);
                    break;
                }
            }
        }
        worker_stats[static_cast<size_t>(wid)] = s.st;
    };

    std::vector<std::thread> threads;
    for (int i = 1; i < cdcl_workers; i++)
        threads.emplace_back(cdcl_fn, i);

    std::atomic<size_t> dfs_next{0};
    for (int i = 0; i < dfs_lanes; i++) {
        threads.emplace_back([&, i]() {
            std::vector<int> col;
            DfsStats ds;
            const bool ok = dfs_colour(g, k, root_dom, base_opt.seed + 1000 + static_cast<u64>(i), stop, col, ds,
                                       static_cast<u64>(20000) << (i % 4), 0, i, dfs_lanes, &dfs_next);
            dfs_nodes[static_cast<size_t>(i)] = ds.nodes;
            if (ok) {
                std::lock_guard<std::mutex> lk(res_mu);
                if (final_status == 0) {
                    final_status = 10;
                    final_col = std::move(col);
                    found_by = "cnc-dfs";
                    stop.store(true);
                }
            }
        });
    }

    std::thread ls;
    if (racer) {
        ls = std::thread([&]() {
            std::vector<int> col;
            u64 moves = 0;
            const bool ok = kempe_tabu(g, k, root_dom, base_opt.seed + 777, stop, col, moves);
            kempe_moves.store(moves);
            if (ok) {
                std::lock_guard<std::mutex> lk(res_mu);
                if (final_status == 0) {
                    final_status = 10;
                    final_col = std::move(col);
                    found_by = "cnc-kempe-tabu";
                    stop.store(true);
                }
            }
        });
    }

    cdcl_fn(0);
    for (auto &t : threads)
        t.join();
    stop.store(true);
    if (ls.joinable())
        ls.join();

    if (final_status == 0 && all_cubes_unsat.load())
        final_status = 20;
    if (final_status == 0 && cfg.shard.active() && shard_completed)
        res.shard_unsat = true;
    res.status = final_status;
    res.colouring = std::move(final_col);
    res.found_by = found_by;
    res.cubes_solved = solved_count.load();
    res.kempe_moves = kempe_moves.load();
    for (u64 d : dfs_nodes)
        res.dfs_nodes += d;
    for (const auto &ws : worker_stats)
        add_stats(res.st, ws);
    return res;
}

} // namespace sc
