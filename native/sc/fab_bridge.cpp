// Adapter from FabSolver and FabGen to the colouring kernels.
#include "fab_bridge.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <sstream>
#include <thread>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
#ifdef __APPLE__
#include <mach-o/dyld.h>
#include <crt_externs.h>
#else
extern char **environ;
#endif
#endif

namespace fab_bridge {

namespace {

std::filesystem::path resolve_self_dir(const std::string &self_exe_path) {
    namespace fs = std::filesystem;
    std::error_code ec;
#ifdef _WIN32
    char buf[4096];
    DWORD len = GetModuleFileNameA(nullptr, buf, static_cast<DWORD>(sizeof(buf)));
    if (len > 0 && len < sizeof(buf)) {
        fs::path p(std::string(buf, len));
        if (p.has_parent_path())
            return p.parent_path();
    }
#elif defined(__APPLE__)
    uint32_t sz = 0;
    _NSGetExecutablePath(nullptr, &sz);
    if (sz > 0) {
        std::string buf(sz, '\0');
        if (_NSGetExecutablePath(buf.data(), &sz) == 0) {
            fs::path p = fs::weakly_canonical(fs::path(buf.c_str()), ec);
            if (!ec && p.has_parent_path())
                return p.parent_path();
            fs::path p_raw(buf.c_str());
            if (p_raw.has_parent_path())
                return p_raw.parent_path();
        }
    }
#else
    char buf[4096];
    ssize_t len = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (len > 0) {
        buf[len] = '\0';
        fs::path p(buf);
        if (p.has_parent_path())
            return p.parent_path();
    }
#endif
    if (!self_exe_path.empty()) {
        fs::path p(self_exe_path);
        if (p.has_parent_path())
            return p.parent_path();
    }
    return {};
}

} // namespace

sc::Graph build_sc_graph(int n, const std::vector<std::pair<int, int>> &edges) {
    sc::Graph g;
    g.n = n;
    g.edges = edges;
    sc::build_graph(g);
    return g;
}

bool avx2_propagate_domains(const sc::Graph &g, int k, std::vector<sc::Mask> &dom, bool pairs_rule,
                            std::uint64_t *propagations_out) {
    const int n = g.n;
    if (n <= 0 || k <= 0 || k > sc::kMaxColours)
        return true;
    if (!g.dense || n > sc::kDenseLimit) {
        // Fallback scalar propagation for sparse n > 4096
        std::vector<int> q;
        q.reserve(static_cast<size_t>(n));
        std::vector<char> inq(static_cast<size_t>(n), 0);
        for (int v = 0; v < n; v++) {
            if (dom[static_cast<size_t>(v)] == 0)
                return false;
            if (sc::popc32(dom[static_cast<size_t>(v)]) == 1) {
                q.push_back(v);
                inq[static_cast<size_t>(v)] = 1;
            }
        }
        size_t head = 0;
        while (head < q.size()) {
            const int v = q[head++];
            const sc::Mask m = dom[static_cast<size_t>(v)];
            for (int e = g.off[static_cast<size_t>(v)]; e < g.off[static_cast<size_t>(v + 1)]; e++) {
                const int u = g.nbr[static_cast<size_t>(e)];
                const sc::Mask nm = static_cast<sc::Mask>(dom[static_cast<size_t>(u)] & ~m);
                if (nm != dom[static_cast<size_t>(u)]) {
                    dom[static_cast<size_t>(u)] = nm;
                    if (propagations_out)
                        (*propagations_out)++;
                    if (nm == 0)
                        return false;
                    if (sc::popc32(nm) == 1 && !inq[static_cast<size_t>(u)]) {
                        q.push_back(u);
                        inq[static_cast<size_t>(u)] = 1;
                    }
                }
            }
        }
        return true;
    }

    const int W = g.W;
    std::vector<sc::u64> avail(static_cast<size_t>(k) * static_cast<size_t>(W), 0ULL);
    const sc::u64 *planes[sc::kMaxColours];
    for (int c = 0; c < k; c++)
        planes[c] = avail.data() + static_cast<size_t>(c) * static_cast<size_t>(W);

    for (int v = 0; v < n; v++) {
        const sc::Mask m = dom[static_cast<size_t>(v)];
        if (m == 0)
            return false;
        const int w = v >> 6;
        const sc::u64 bit = 1ULL << (v & 63);
        for (int c = 0; c < k; c++) {
            if ((m >> c) & 1u)
                avail[static_cast<size_t>(c) * static_cast<size_t>(W) + static_cast<size_t>(w)] |= bit;
        }
    }

    std::vector<sc::u64> zero(static_cast<size_t>(W), 0ULL);
    std::vector<sc::u64> unit(static_cast<size_t>(W), 0ULL);
    std::vector<sc::u64> pair_m(static_cast<size_t>(W), 0ULL);
    std::vector<sc::u64> triple_m(static_cast<size_t>(W), 0ULL);
    std::vector<sc::u64> done_unit(static_cast<size_t>(W), 0ULL);
    std::vector<sc::u64> scratch(static_cast<size_t>(W), 0ULL);
    std::vector<sc::u64> common(static_cast<size_t>(W), 0ULL);
    std::vector<sc::u64> valid(static_cast<size_t>(W), 0ULL);
    for (int v = 0; v < n; v++)
        valid[static_cast<size_t>(v >> 6)] |= (1ULL << (v & 63));

    bool changed = true;
    while (changed) {
        changed = false;
        sc::vertical_count(planes, k, W, zero.data(), unit.data(), pair_m.data(), triple_m.data());
        for (int w = 0; w < W; w++) {
            if (zero[static_cast<size_t>(w)] & valid[static_cast<size_t>(w)])
                return false;
        }
        // Propagate all newly-unit vertices using AVX2 and_words(adj[v], avail[c])
        for (int w = 0; w < W; w++) {
            sc::u64 remaining_bits =
                unit[static_cast<size_t>(w)] & valid[static_cast<size_t>(w)] & ~done_unit[static_cast<size_t>(w)];
            while (remaining_bits) {
                const int b = sc::ctz64(remaining_bits);
                remaining_bits &= remaining_bits - 1;
                const int v = (w << 6) + b;
                done_unit[static_cast<size_t>(w)] |= (1ULL << b);
                // Find the unique colour c of v
                int vc = -1;
                for (int c = 0; c < k; c++) {
                    if ((planes[c][w] >> b) & 1ULL) {
                        vc = c;
                        break;
                    }
                }
                if (vc < 0)
                    return false;
                sc::u64 *plane_c = avail.data() + static_cast<size_t>(vc) * static_cast<size_t>(W);
                if (sc::and_words(g.adj(v), plane_c, scratch.data(), W)) {
                    for (int wi = 0; wi < W; wi++) {
                        const sc::u64 hit = scratch[static_cast<size_t>(wi)];
                        if (hit) {
                            plane_c[wi] &= ~hit;
                            if (propagations_out)
                                (*propagations_out) += static_cast<std::uint64_t>(sc::popc(hit));
                            changed = true;
                        }
                    }
                }
            }
        }
        if (changed)
            continue;

        // Optional word-parallel --pairs triangle stripping:
        // If adjacent u, v both have identical 2-colour domain {a, b}, strip {a, b} from all common neighbours w.
        if (pairs_rule) {
            // Recompute dom[] for pair vertices
            std::vector<int> pair_verts;
            for (int w = 0; w < W; w++) {
                sc::u64 pm = pair_m[static_cast<size_t>(w)] & valid[static_cast<size_t>(w)];
                while (pm) {
                    const int b = sc::ctz64(pm);
                    pm &= pm - 1;
                    const int v = (w << 6) + b;
                    sc::Mask dm = 0;
                    for (int c = 0; c < k; c++) {
                        if ((planes[c][w] >> b) & 1ULL)
                            dm = static_cast<sc::Mask>(dm | (1u << c));
                    }
                    dom[static_cast<size_t>(v)] = dm;
                    pair_verts.push_back(v);
                }
            }
            for (int u : pair_verts) {
                const sc::Mask du = dom[static_cast<size_t>(u)];
                if (sc::popc32(du) != 2)
                    continue;
                const int c1 = sc::ctz32(du);
                const int c2 = sc::ctz32(du & ~(1u << c1));
                // Adjacent pair vertices of u
                if (!sc::and_words(g.adj(u), pair_m.data(), scratch.data(), W))
                    continue;
                for (int w = 0; w < W; w++) {
                    sc::u64 adj_p = scratch[static_cast<size_t>(w)] & valid[static_cast<size_t>(w)];
                    while (adj_p) {
                        const int b = sc::ctz64(adj_p);
                        adj_p &= adj_p - 1;
                        const int v = (w << 6) + b;
                        if (v <= u || dom[static_cast<size_t>(v)] != du)
                            continue;
                        if (sc::and_words(g.adj(u), g.adj(v), common.data(), W)) {
                            sc::u64 *p1 = avail.data() + static_cast<size_t>(c1) * static_cast<size_t>(W);
                            sc::u64 *p2 = avail.data() + static_cast<size_t>(c2) * static_cast<size_t>(W);
                            for (int wi = 0; wi < W; wi++) {
                                const sc::u64 cm = common[static_cast<size_t>(wi)];
                                if (!cm)
                                    continue;
                                const sc::u64 h1 = p1[wi] & cm;
                                const sc::u64 h2 = p2[wi] & cm;
                                if (h1) {
                                    p1[wi] &= ~h1;
                                    if (propagations_out)
                                        (*propagations_out) += static_cast<std::uint64_t>(sc::popc(h1));
                                    changed = true;
                                }
                                if (h2) {
                                    p2[wi] &= ~h2;
                                    if (propagations_out)
                                        (*propagations_out) += static_cast<std::uint64_t>(sc::popc(h2));
                                    changed = true;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Write back updated bitmask domains
    for (int v = 0; v < n; v++) {
        const int w = v >> 6;
        const int b = v & 63;
        sc::Mask m = 0;
        for (int c = 0; c < k; c++) {
            if ((planes[c][w] >> b) & 1ULL)
                m = static_cast<sc::Mask>(m | (1u << c));
        }
        if (m == 0)
            return false;
        dom[static_cast<size_t>(v)] = m;
    }
    return true;
}

bool kempe_swap_component(const std::vector<std::vector<int>> &adj, std::vector<std::uint8_t> &col, int start_v,
                          int c_other, int hole) {
    const int n = static_cast<int>(adj.size());
    if (start_v < 0 || start_v >= n || start_v == hole)
        return false;
    const int c_orig = static_cast<int>(col[static_cast<size_t>(start_v)]);
    if (c_orig == c_other)
        return false;
    std::vector<char> vis(static_cast<size_t>(n), 0);
    std::vector<int> q;
    q.push_back(start_v);
    vis[static_cast<size_t>(start_v)] = 1;
    for (size_t head = 0; head < q.size(); head++) {
        const int u = q[head];
        for (int w : adj[static_cast<size_t>(u)]) {
            if (w == hole || vis[static_cast<size_t>(w)])
                continue;
            const int cw = static_cast<int>(col[static_cast<size_t>(w)]);
            if (cw == c_orig || cw == c_other) {
                vis[static_cast<size_t>(w)] = 1;
                q.push_back(w);
            }
        }
    }
    if (q.empty())
        return false;
    for (int u : q) {
        col[static_cast<size_t>(u)] = (static_cast<int>(col[static_cast<size_t>(u)]) == c_orig)
                                          ? static_cast<std::uint8_t>(c_other)
                                          : static_cast<std::uint8_t>(c_orig);
    }
    return true;
}

int solve_cube_cdcl_inprocess(const sc::Graph &g, int k, const std::vector<sc::Mask> &dom, double time_limit,
                              std::uint64_t seed, std::atomic<bool> *stop, std::vector<int> &colouring_out,
                              sc::Stats *stats_out, const std::vector<int> &init_col) {
    sc::BaseCnf cnf;
    cnf.init(g.n, k, static_cast<long long>(g.edges.size()));
    const sc::Mask full = static_cast<sc::Mask>((1u << k) - 1u);
    for (int v = 0; v < g.n; v++) {
        const sc::Mask m = static_cast<sc::Mask>(dom[static_cast<size_t>(v)] & full);
        if (m == 0)
            return 20;
        if (m == full)
            continue;
        if (sc::popc32(m) == 1) {
            const int c = sc::ctz32(m);
            cnf.pins.push_back(v * k + c + 1);
        } else {
            for (int c = 0; c < k; c++) {
                if (!((m >> c) & 1u))
                    cnf.pins.push_back(-(v * k + c + 1));
            }
        }
    }
    sc::Timer timer;
    sc::SolverOptions opt;
    opt.k = k;
    opt.tri = true;
    opt.diamond = true;
    opt.kempe = true;
    opt.seed = seed;
    opt.time_limit = time_limit;
    opt.timer = &timer;
    opt.stop = stop;
    if (static_cast<int>(init_col.size()) == g.n) {
        opt.init_col = init_col;
        opt.positive_phase = false;
    }
    sc::Solver solver(g, cnf, opt, nullptr);
    const int rc = solver.solve();
    if (stats_out)
        *stats_out = solver.st;
    if (rc == 10)
        colouring_out = solver.colouring;
    return rc;
}

PersistentCdclCubeSolver::PersistentCdclCubeSolver(const sc::Graph &g, int k, std::uint64_t seed,
                                                   std::atomic<bool> *stop, const std::vector<int> &init_col,
                                                   const std::vector<int> &dimacs_lits)
    : n_(g.n), k_(k) {
    cnf_.init(g.n, k, static_cast<long long>(g.edges.size()));
    cnf_.pins = dimacs_lits;
    opt_.k = k;
    opt_.tri = true;
    opt_.diamond = true;
    opt_.kempe = true;
    opt_.seed = seed;
    opt_.stop = stop;
    if (static_cast<int>(init_col.size()) == g.n && g.n > 0) {
        opt_.init_col = init_col;
        opt_.positive_phase = false;
    }
    solver_ = std::make_unique<sc::Solver>(g, cnf_, opt_, nullptr);
    if (!solver_->init_root())
        root_unsat_ = true;
}

int PersistentCdclCubeSolver::solve_dom(const std::vector<sc::Mask> &dom, double time_limit,
                                        std::vector<int> &colouring_out, bool &global_unsat_out, sc::Stats *stats_out) {
    global_unsat_out = false;
    if (root_unsat_) {
        global_unsat_out = true;
        if (stats_out)
            *stats_out = solver_->st;
        return 20;
    }
    if (n_ == 0)
        return 10;
    const sc::Mask full = static_cast<sc::Mask>((1u << k_) - 1u);
    const auto &rdom = solver_->root_dom();
    std::vector<int> assumptions;
    assumptions.reserve(static_cast<size_t>(n_));
    for (int v = 0; v < n_; v++) {
        const sc::Mask m = static_cast<sc::Mask>(dom[static_cast<size_t>(v)] & full);
        if (m == 0) {
            if (stats_out)
                *stats_out = solver_->st;
            return 20;
        }
        if ((m & rdom[static_cast<size_t>(v)]) == 0) {
            if (stats_out)
                *stats_out = solver_->st;
            return 20;
        }
        if (m == full || m == rdom[static_cast<size_t>(v)])
            continue;
        if (sc::popc32(m) == 1) {
            const int c = sc::ctz32(m);
            assumptions.push_back(sc::mklit(v * k_ + c, false));
        } else {
            for (int c = 0; c < k_; c++) {
                if (!((m >> c) & 1u) && ((rdom[static_cast<size_t>(v)] >> c) & 1u)) {
                    assumptions.push_back(sc::mklit(v * k_ + c, true));
                }
            }
        }
    }
    sc::Timer call_timer;
    solver_->set_deadline(&call_timer, time_limit > 0.0 ? time_limit : 0.0);
    std::vector<int> block;
    const int rc = solver_->solve_assumptions(assumptions, 0, block);
    solver_->set_deadline(nullptr, 0.0);
    if (stats_out)
        *stats_out = solver_->st;
    if (rc == 10)
        colouring_out = solver_->colouring;
    else if (rc == 20 && block.empty()) {
        root_unsat_ = true;
        global_unsat_out = true;
    }
    return rc;
}

const sc::Stats &PersistentCdclCubeSolver::stats() const {
    return solver_ ? solver_->st : zero_stats_;
}

void run_cdcl_and_kempe_lanes(const sc::Graph &g, int k, const std::vector<int> &dimacs_lits,
                              const std::vector<sc::Mask> &root_dom, int n_cdcl, int n_kempe, double time_limit,
                              std::uint64_t seed, bool sym, std::atomic<bool> &stop, CoopResult &out,
                              std::atomic<bool> *aux_stop, const std::vector<int> &init_col) {
    if (n_cdcl <= 0 && n_kempe <= 0)
        return;

    sc::BaseCnf cnf;
    cnf.init(g.n, k, static_cast<long long>(g.edges.size()));
    cnf.pins = dimacs_lits;

    // Optional clique colour symmetry breaking when no external pins and sym enabled
    auto aligned = init_col;
    std::vector<int> swap_colours;
    if (sym && dimacs_lits.empty() && g.n >= k) {
        const std::vector<int> clique = sc::find_clique(g, k, 0.2);
        if (static_cast<int>(aligned.size()) == g.n)
            sc::align_clique_colours(aligned, clique, k);
        for (size_t i = 0; i < clique.size() && static_cast<int>(i) < k; i++) {
            cnf.pins.push_back(clique[i] * k + static_cast<int>(i) + 1);
        }
        for (int c = static_cast<int>(clique.size()); c < k; c++)
            swap_colours.push_back(c);
    } else if (dimacs_lits.empty()) {
        for (int c = 0; c < k; c++)
            swap_colours.push_back(c);
    }

    sc::SharedPool pool;
    sc::Timer timer;
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(std::max(0, n_cdcl) + std::max(0, n_kempe)));

    for (int t = 0; t < n_cdcl; t++) {
        workers.emplace_back([&, t]() {
            sc::SolverOptions opt;
            opt.k = k;
            opt.tri = true;
            opt.diamond = true;
            opt.diamond_trigger = (t % 2 == 0) ? 3 : 2;
            opt.kempe = true;
            opt.branch = (t % 3 == 2) ? 1 : 0;
            opt.restart_mode = t % 3;
            opt.random_top = (t >= 1) ? 2 : 0;
            opt.positive_phase = init_col.empty() ? (t % 2 == 0) : false;
            if (static_cast<int>(init_col.size()) == g.n && (t % 2 == 0)) {
                opt.init_col = aligned;
            }
            opt.seed = seed ^ (0x9E3779B97F4A7C15ULL * static_cast<std::uint64_t>(t + 1));
            opt.time_limit = time_limit;
            opt.timer = &timer;
            opt.stop = aux_stop ? aux_stop : &stop;
            opt.swap_colours = swap_colours;
            opt.pool = (n_cdcl > 1) ? &pool : nullptr;
            opt.thread_id = t;
            sc::Solver solver(g, cnf, opt, nullptr);
            const int rc = solver.solve();
            out.total_cdcl_conflicts.fetch_add(solver.st.conflicts, std::memory_order_relaxed);
            out.total_cdcl_decisions.fetch_add(solver.st.decisions, std::memory_order_relaxed);
            if (rc == 10 || rc == 20) {
                int expected = 0;
                if (out.status.compare_exchange_strong(expected, rc)) {
                    stop.store(true, std::memory_order_relaxed);
                    if (aux_stop)
                        aux_stop->store(true, std::memory_order_relaxed);
                    std::lock_guard<std::mutex> lk(out.mu);
                    if (rc == 10)
                        out.colouring = solver.colouring;
                    out.winner = "cdcl";
                    out.cdcl_conflicts = solver.st.conflicts;
                }
            } else if (time_limit > 0.0 && timer.seconds() >= time_limit * 0.99) {
                // Tier-1 wall-clock cap reached: retire sibling Kempe lanes cleanly as well.
                if (aux_stop)
                    aux_stop->store(true, std::memory_order_relaxed);
            }
        });
    }

    for (int t = 0; t < n_kempe; t++) {
        workers.emplace_back([&, t]() {
            std::vector<int> col;
            sc::u64 kmoves = 0;
            const std::uint64_t kseed = seed ^ (0xBF58476D1CE4E5B9ULL * static_cast<std::uint64_t>(t + 17));
            std::atomic<bool> &kstop = aux_stop ? *aux_stop : stop;
            const bool ksat = sc::kempe_tabu(g, k, root_dom, kseed, kstop, col, kmoves, 0);
            out.total_kempe_moves.fetch_add(kmoves, std::memory_order_relaxed);
            if (ksat) {
                int expected = 0;
                if (out.status.compare_exchange_strong(expected, 10)) {
                    stop.store(true, std::memory_order_relaxed);
                    if (aux_stop)
                        aux_stop->store(true, std::memory_order_relaxed);
                    std::lock_guard<std::mutex> lk(out.mu);
                    out.colouring = std::move(col);
                    out.winner = "kempe-tabu";
                    out.kempe_moves = kmoves;
                }
            }
        });
    }

    for (auto &th : workers)
        th.join();
}

sc::RunResult run_sc_with_lrat(const sc::Graph &g, int k, const std::vector<int> &dimacs_lits, int threads,
                               double time_limit, std::uint64_t seed, bool sym, const std::string &lrat_path,
                               const std::string &cnf_path, bool check_lrat, bool use_cnc, bool use_orbit_sb,
                               int cube_limit, int cube_depth, const lan::ShardSpec &shard,
                               const std::string &stop_file, const std::string &receipt_path,
                               const std::vector<int> &init_col) {
    sc::RunConfig cfg;
    cfg.k = k;
    cfg.lits = dimacs_lits;
    cfg.threads = (!lrat_path.empty() && !use_cnc) ? 1 : std::max(1, threads);
    cfg.time_limit = time_limit;
    cfg.sym = sym;
    cfg.orbit_sb = use_orbit_sb;
    cfg.cnc = use_cnc;
    cfg.cube_limit = cube_limit;
    cfg.cube_depth = cube_depth;
    cfg.kempe = true;
    cfg.diamond = true;
    cfg.tri = true;
    cfg.lrat_path = lrat_path;
    cfg.cnf_path = cnf_path;
    cfg.seed = seed;
    cfg.check_lrat = check_lrat;
    cfg.shard = shard;
    cfg.stop_file = stop_file;
    cfg.receipt_path = receipt_path;
    cfg.init_col = init_col;
    return sc::run_solver(g, cfg);
}

namespace {
#ifdef _WIN32
std::string quote_win(const std::string &arg) {
    std::string result = "\"";
    size_t slashes = 0;
    for (char c : arg) {
        if (c == '\\') {
            ++slashes;
            continue;
        }
        result.append(c == '"' ? 2 * slashes + 1 : slashes, '\\');
        slashes = 0;
        result += c;
    }
    result.append(2 * slashes, '\\');
    return result + '"';
}
#endif

int run_compactor(std::vector<std::string> args) {
#ifdef _WIN32
    std::string line;
    for (const auto &arg : args) {
        if (!line.empty())
            line += ' ';
        line += quote_win(arg);
    }
    STARTUPINFOA startup{};
    startup.cb = sizeof(startup);
    PROCESS_INFORMATION pi{};
    if (!CreateProcessA(args[0].c_str(), line.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW,
                        nullptr, nullptr, &startup, &pi))
        return -1;
    CloseHandle(pi.hThread);
    DWORD status = 0;
    const bool ok = WaitForSingleObject(pi.hProcess, INFINITE) == WAIT_OBJECT_0
                    && GetExitCodeProcess(pi.hProcess, &status);
    CloseHandle(pi.hProcess);
    return ok ? static_cast<int>(status) : -1;
#else
    std::vector<char *> argv;
    for (auto &arg : args)
        argv.push_back(arg.data());
    argv.push_back(nullptr);
    pid_t pid;
#ifdef __APPLE__
    char **env = *_NSGetEnviron();
#else
    char **env = environ;
#endif
    if (posix_spawn(&pid, argv[0], nullptr, nullptr, argv.data(), env) != 0)
        return -1;
    int status;
    while (waitpid(pid, &status, 0) < 0)
        if (errno != EINTR)
            return -1;
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
#endif
}
} // namespace

bool compact_lrat_in_place(const std::string &self_exe_path, const std::string &cnf_path, const std::string &lrat_path,
                           std::string &err_out) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (cnf_path.empty() || lrat_path.empty() || !fs::exists(cnf_path, ec) || !fs::exists(lrat_path, ec)) {
        err_out = "compact_lrat_in_place: missing cnf or lrat file";
        return false;
    }
#ifdef _WIN32
    const std::string tool_name = "lrat_compact.exe";
#else
    const std::string tool_name = "lrat_compact";
#endif
    const fs::path self_dir = resolve_self_dir(self_exe_path);
    const std::string tool = (self_dir / tool_name).string();
    if (self_dir.empty() || !fs::is_regular_file(tool, ec)) {
        err_out = "missing sibling " + tool_name;
        return false;
    }
    const std::string tmp_path = lrat_path + ".compact.tmp";
    if (fs::exists(tmp_path, ec) || ec) {
        err_out = "cannot use temporary proof path " + tmp_path;
        return false;
    }
    std::vector<std::string> args{tool, cnf_path, lrat_path, tmp_path};
    if (fs::file_size(lrat_path, ec) > (8ULL << 20) && !ec)
        args.emplace_back("--no-reprove");
    const int rc = run_compactor(std::move(args));
    if (rc != 0 || !fs::exists(tmp_path, ec)) {
        fs::remove(tmp_path, ec);
        err_out = "lrat_compact exited with code " + std::to_string(rc);
        return false;
    }
    const int rc_v = run_compactor({tool, "--verify", cnf_path, tmp_path});
    if (rc_v != 0) {
        fs::remove(tmp_path, ec);
        err_out = "lrat_compact --verify exited with code " + std::to_string(rc_v);
        return false;
    }
#ifdef _WIN32
    if (!MoveFileExA(tmp_path.c_str(), lrat_path.c_str(), MOVEFILE_REPLACE_EXISTING)) {
        err_out = "failed to replace lrat with compacted output (MoveFileExA error "
                  + std::to_string(static_cast<unsigned long>(GetLastError())) + ")";
        return false;
    }
#else
    if (std::rename(tmp_path.c_str(), lrat_path.c_str()) != 0) {
        err_out = std::string("failed to replace lrat with compacted output: ") + std::strerror(errno);
        return false;
    }
#endif
    return true;
}

sc::BridgeReport detect_deg3_bridges(const sc::Graph &U, const std::vector<int> &base_verts) {
    return sc::detect_bridges(U, base_verts);
}

namespace {

bool parse_gpu_racer_colouring(const std::string &stdout_text, int n_verts, int k, std::vector<int> &col_out) {
    std::istringstream iss(stdout_text);
    std::string line;
    while (std::getline(iss, line)) {
        if (!line.empty() && line.back() == '\r')
            line.pop_back();
        if (line.rfind("COLOURING ", 0) == 0) {
            const std::string digits = line.substr(10);
            if (static_cast<int>(digits.size()) != n_verts)
                continue;
            std::vector<int> col(static_cast<size_t>(n_verts), 0);
            bool ok = true;
            for (int v = 0; v < n_verts; v++) {
                const char ch = digits[static_cast<size_t>(v)];
                int c = -1;
                if (ch >= '0' && ch <= '9')
                    c = ch - '0';
                else if (ch >= 'a' && ch <= 'f')
                    c = 10 + (ch - 'a');
                if (c < 0 || c >= k) {
                    ok = false;
                    break;
                }
                col[static_cast<size_t>(v)] = c;
            }
            if (ok) {
                col_out = std::move(col);
                return true;
            }
        }
    }
    return false;
}

} // namespace

void run_gpu_racer_sibling(const std::string &self_exe_path, const std::string &graph_path, int k,
                           const std::string &lits_path, double time_limit, std::uint64_t seed,
                           const std::string &priority_mode, int walkers, int n_verts, std::atomic<bool> &stop,
                           CoopResult &out, std::string &note_out, const GpuSiblingOptions &extra_opts) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path self_dir = resolve_self_dir(self_exe_path);
    fs::path tool_path;
#ifdef _WIN32
    const char *candidates[] = {"gpu_racer.exe"};
#elif defined(__APPLE__)
    const char *candidates[] = {"metal_racer"};
#else
    const char *candidates[] = {"gpu_racer", "gpu_racer_hip"};
#endif
    if (!extra_opts.gpu_tool.empty()) {
        if (fs::exists(extra_opts.gpu_tool, ec)) {
            tool_path = fs::path(extra_opts.gpu_tool);
        } else {
            note_out = "specified --gpu-tool not found: " + extra_opts.gpu_tool + "; falling back to CPU";
            return;
        }
    } else if (!self_dir.empty()) {
        for (const char *nm : candidates) {
            const fs::path cand = self_dir / nm;
            if (fs::exists(cand, ec)) {
                tool_path = cand;
                break;
            }
        }
    }
    if (tool_path.empty()) {
        note_out = std::string("sibling ") + candidates[0] + " not found; falling back to CPU";
        return;
    }

    std::vector<std::string> argv_s;
    argv_s.push_back(tool_path.string());
    argv_s.push_back(graph_path);
    argv_s.push_back(std::to_string(k));
    if (!lits_path.empty())
        argv_s.push_back("--lits=" + lits_path);
    if (time_limit > 0.0 && time_limit < 1e17) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "--time=%.3f", time_limit);
        argv_s.push_back(buf);
    } else {
        argv_s.push_back("--time=0");
    }
    if (seed != 0)
        argv_s.push_back("--seed=" + std::to_string(seed));
    if (walkers > 0)
        argv_s.push_back("--walkers=" + std::to_string(walkers));
    if (!priority_mode.empty())
        argv_s.push_back("--priority=" + priority_mode);
    if (!extra_opts.stop_file.empty())
        argv_s.push_back("--stop-file=" + extra_opts.stop_file);
    if (!extra_opts.elite_dir.empty())
        argv_s.push_back("--elite-dir=" + extra_opts.elite_dir);
    if (extra_opts.elite_poll_sec > 0)
        argv_s.push_back("--elite-poll=" + std::to_string(extra_opts.elite_poll_sec));
    if (!extra_opts.best_out.empty())
        argv_s.push_back("--best-out=" + extra_opts.best_out);
    if (!extra_opts.init_col.empty())
        argv_s.push_back("--init-col=" + extra_opts.init_col);
    if (extra_opts.warm_fraction >= 0.0) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "--warm-fraction=%.4f", extra_opts.warm_fraction);
        argv_s.push_back(buf);
    }
    if (extra_opts.dls)
        argv_s.push_back("--dls");
    if (extra_opts.wide_shake)
        argv_s.push_back("--wide-shake");

    std::string stdout_text;
    int exit_code = 2;

#ifdef _WIN32
    std::string cmdline;
    for (size_t i = 0; i < argv_s.size(); i++) {
        if (i > 0)
            cmdline.push_back(' ');
        cmdline += quote_win(argv_s[i]);
    }
    SECURITY_ATTRIBUTES sa{};
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;
    HANDLE h_read = nullptr, h_write = nullptr;
    if (!CreatePipe(&h_read, &h_write, &sa, 0)) {
        note_out = "gpu_racer CreatePipe failed; falling back to CPU";
        return;
    }
    SetHandleInformation(h_read, HANDLE_FLAG_INHERIT, 0);

    HANDLE h_nul =
        CreateFileA("NUL", GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_EXISTING, 0, nullptr);

    STARTUPINFOA si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdOutput = h_write;
    si.hStdError = (h_nul != INVALID_HANDLE_VALUE) ? h_nul : GetStdHandle(STD_ERROR_HANDLE);
    si.hStdInput = GetStdHandle(STD_INPUT_HANDLE);

    PROCESS_INFORMATION pi{};
    std::vector<char> cmdbuf(cmdline.begin(), cmdline.end());
    cmdbuf.push_back('\0');
    const DWORD flags = static_cast<DWORD>(sc::inherited_win32_priority_class()) | CREATE_NO_WINDOW;
    const BOOL ok = CreateProcessA(tool_path.string().c_str(), cmdbuf.data(), nullptr, nullptr, TRUE, flags, nullptr,
                                   nullptr, &si, &pi);
    CloseHandle(h_write);
    if (h_nul != INVALID_HANDLE_VALUE)
        CloseHandle(h_nul);
    if (!ok) {
        CloseHandle(h_read);
        note_out = "gpu_racer CreateProcess failed; falling back to CPU";
        return;
    }

    auto drain_pipe = [&]() {
        DWORD avail = 0;
        char buf[4096];
        while (PeekNamedPipe(h_read, nullptr, 0, nullptr, &avail, nullptr) && avail > 0) {
            DWORD got = 0;
            const DWORD want = avail < sizeof(buf) ? avail : static_cast<DWORD>(sizeof(buf));
            if (!ReadFile(h_read, buf, want, &got, nullptr) || got == 0)
                break;
            stdout_text.append(buf, got);
        }
    };

    for (;;) {
        drain_pipe();
        const DWORD wr = WaitForSingleObject(pi.hProcess, 20);
        if (wr == WAIT_OBJECT_0)
            break;
        if (stop.load(std::memory_order_acquire)) {
            TerminateProcess(pi.hProcess, 1);
            WaitForSingleObject(pi.hProcess, 1000);
            break;
        }
    }
    drain_pipe();
    DWORD ec_win = 2;
    if (GetExitCodeProcess(pi.hProcess, &ec_win))
        exit_code = static_cast<int>(ec_win);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    CloseHandle(h_read);
#else
    int pipefd[2];
    if (pipe(pipefd) != 0) {
        note_out = "gpu_racer pipe failed; falling back to CPU";
        return;
    }
    const pid_t pid = fork();
    if (pid < 0) {
        close(pipefd[0]);
        close(pipefd[1]);
        note_out = "gpu_racer fork failed; falling back to CPU";
        return;
    }
    if (pid == 0) {
        close(pipefd[0]);
        dup2(pipefd[1], STDOUT_FILENO);
        close(pipefd[1]);
        int devnull = open("/dev/null", O_WRONLY);
        if (devnull >= 0) {
            dup2(devnull, STDERR_FILENO);
            close(devnull);
        }
        std::vector<char *> cargv;
        cargv.reserve(argv_s.size() + 1);
        for (auto &s : argv_s)
            cargv.push_back(s.data());
        cargv.push_back(nullptr);
        execv(tool_path.c_str(), cargv.data());
        _exit(2);
    }
    close(pipefd[1]);
    fcntl(pipefd[0], F_SETFL, O_NONBLOCK);
    auto drain_fd = [&]() {
        char buf[4096];
        for (;;) {
            const ssize_t r = read(pipefd[0], buf, sizeof(buf));
            if (r > 0)
                stdout_text.append(buf, static_cast<size_t>(r));
            else
                break;
        }
    };
    int wstatus = 0;
    for (;;) {
        drain_fd();
        const pid_t w = waitpid(pid, &wstatus, WNOHANG);
        if (w == pid)
            break;
        if (stop.load(std::memory_order_acquire)) {
            kill(pid, SIGTERM);
            const auto termination_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
            bool reaped = false;
            while (std::chrono::steady_clock::now() < termination_deadline) {
                const pid_t wr = waitpid(pid, &wstatus, WNOHANG);
                if (wr == pid || (wr < 0 && errno != EINTR)) {
                    reaped = true;
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
            }
            if (!reaped) {
                kill(pid, SIGKILL);
                while (waitpid(pid, &wstatus, 0) < 0 && errno == EINTR) {
                }
            }
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    drain_fd();
    close(pipefd[0]);
    if (WIFEXITED(wstatus))
        exit_code = WEXITSTATUS(wstatus);
#endif

    if (exit_code == 10) {
        std::vector<int> col;
        if (parse_gpu_racer_colouring(stdout_text, n_verts, k, col)) {
            int expected = 0;
            if (out.status.compare_exchange_strong(expected, 10)) {
                stop.store(true, std::memory_order_release);
                std::lock_guard<std::mutex> lk(out.mu);
                out.colouring = std::move(col);
                out.winner = "gpu-racer";
            }
        }
    } else if (exit_code == 20) {
        int expected = 0;
        if (out.status.compare_exchange_strong(expected, 20)) {
            stop.store(true, std::memory_order_release);
            std::lock_guard<std::mutex> lk(out.mu);
            out.winner = "gpu-racer-root";
        }
    } else if (exit_code == 2 && !stop.load(std::memory_order_acquire)) {
        note_out = "gpu_racer unavailable or failed; falling back to CPU";
    }
}

} // namespace fab_bridge
