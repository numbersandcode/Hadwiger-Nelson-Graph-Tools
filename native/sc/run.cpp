// Orchestration of one solve (pins, orbit-SB, CnC, GPU racer, LRAT, verification).
#include "run.hpp"

#include "cnc.hpp"
#include "dfs.hpp"
#include "kempe.hpp"
#include "orbit_sb.hpp"
#include "proof.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <sstream>
#include <thread>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <process.h>
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace sc {

// A warm start is only a preference. Relabel it when clique colours are distinct.
void align_clique_colours(std::vector<int> &col, const std::vector<int> &clique, int k) {
    if (col.empty() || clique.empty())
        return;
    const int q = std::min(static_cast<int>(clique.size()), k);
    std::vector<int> map(static_cast<size_t>(k), -1);
    for (int i = 0; i < q; ++i) {
        const int c = col[clique[i]];
        if (c < 0 || c >= k || map[c] >= 0)
            return;
        map[c] = i;
    }
    int next = q;
    for (int &c : map)
        if (c < 0)
            c = next++;
    for (int &c : col)
        if (c >= 0 && c < k)
            c = map[c];
}

namespace {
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

// Optionally spawns gpu_racer.exe in a temp file exchange while CPU solves.
bool launch_gpu_racer(const Graph &g, int k, const std::vector<int> &pins, const std::string &gpu_tool,
                      double time_limit, u64 seed, std::atomic<bool> &stop, std::vector<int> &out_col) {
#ifdef _WIN32
    namespace fs = std::filesystem;
    std::error_code ec;
    std::string tool = gpu_tool;
    if (tool.empty()) {
        char exe_buf[MAX_PATH];
        const DWORD len = GetModuleFileNameA(nullptr, exe_buf, MAX_PATH);
        if (len > 0) {
            const fs::path cand = fs::path(std::string(exe_buf, len)).parent_path() / "gpu_racer.exe";
            if (fs::exists(cand, ec))
                tool = cand.string();
        }
    }
    if (tool.empty() || !fs::exists(tool, ec))
        return false;

    const fs::path tmp = fs::temp_directory_path(ec);
    const std::string tag = "sc_gpu_" + std::to_string(GetCurrentProcessId()) + "_" + std::to_string(seed);
    const fs::path efile = tmp / (tag + ".edges");
    const fs::path lfile = tmp / (tag + ".lits");
    {
        std::ofstream eo(efile);
        if (!eo)
            return false;
        for (const auto &[a, b] : g.edges)
            eo << a << ' ' << b << '\n';
        if (!pins.empty()) {
            std::ofstream lo(lfile);
            for (int d : pins)
                lo << d << '\n';
        }
    }
    std::string cmd = "\"" + tool + "\" \"" + efile.string() + "\" " + std::to_string(k);
    if (!pins.empty())
        cmd += " --lits=\"" + lfile.string() + "\"";
    if (time_limit > 0)
        cmd += " --time=" + std::to_string(time_limit);
    cmd += " --seed=" + std::to_string(seed);

    SECURITY_ATTRIBUTES sa{sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE};
    HANDLE hRead = nullptr, hWrite = nullptr;
    if (!CreatePipe(&hRead, &hWrite, &sa, 0))
        return false;
    SetHandleInformation(hRead, HANDLE_FLAG_INHERIT, 0);

    STARTUPINFOA si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdOutput = hWrite;
    si.hStdError = hWrite;
    PROCESS_INFORMATION pi{};
    std::vector<char> cmd_buf(cmd.begin(), cmd.end());
    cmd_buf.push_back('\0');
    const BOOL created =
        CreateProcessA(nullptr, cmd_buf.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi);
    CloseHandle(hWrite);
    if (!created) {
        CloseHandle(hRead);
        fs::remove(efile, ec);
        fs::remove(lfile, ec);
        return false;
    }

    std::string stdout_str;
    while (!stop.load(std::memory_order_relaxed)) {
        DWORD avail = 0;
        if (PeekNamedPipe(hRead, nullptr, 0, nullptr, &avail, nullptr) && avail > 0) {
            char buf[4096];
            DWORD rd = 0;
            if (ReadFile(hRead, buf, sizeof(buf), &rd, nullptr) && rd > 0)
                stdout_str.append(buf, rd);
        }
        const DWORD wait_rc = WaitForSingleObject(pi.hProcess, 20);
        if (wait_rc == WAIT_OBJECT_0) {
            char buf[4096];
            DWORD rd = 0;
            while (ReadFile(hRead, buf, sizeof(buf), &rd, nullptr) && rd > 0)
                stdout_str.append(buf, rd);
            break;
        }
    }
    if (stop.load(std::memory_order_relaxed)) {
        TerminateProcess(pi.hProcess, 0);
        WaitForSingleObject(pi.hProcess, 500);
    }
    DWORD exit_code = 1;
    GetExitCodeProcess(pi.hProcess, &exit_code);
    CloseHandle(pi.hProcess);
    CloseHandle(pi.hThread);
    CloseHandle(hRead);
    fs::remove(efile, ec);
    fs::remove(lfile, ec);

    if (exit_code != 10)
        return false;
    const size_t pos = stdout_str.find("COLOURING ");
    if (pos == std::string::npos)
        return false;
    size_t start = pos + 10;
    size_t end = stdout_str.find_first_of("\r\n ", start);
    if (end == std::string::npos)
        end = stdout_str.size();
    const std::string digits = stdout_str.substr(start, end - start);
    if (static_cast<int>(digits.size()) != g.n)
        return false;
    out_col.resize(static_cast<size_t>(g.n));
    for (int i = 0; i < g.n; i++) {
        const char ch = digits[static_cast<size_t>(i)];
        if (ch >= '0' && ch <= '9')
            out_col[static_cast<size_t>(i)] = ch - '0';
        else if (ch >= 'a' && ch <= 'z')
            out_col[static_cast<size_t>(i)] = 10 + (ch - 'a');
        else
            return false;
    }
    std::string why;
    return verify_colouring(g, k, out_col, pins, why);
#else
    (void)g;
    (void)k;
    (void)pins;
    (void)gpu_tool;
    (void)time_limit;
    (void)seed;
    (void)stop;
    (void)out_col;
    return false;
#endif
}
} // namespace

RunResult run_solver(const Graph &g, const RunConfig &cfg) {
    Timer timer;
    RunResult res;
    const int k = cfg.k;
    const bool want_lrat = !cfg.lrat_path.empty();
    lan::StopFile sf(cfg.stop_file, 100);
    if (sf.triggered_now()) {
        res.status = 0;
        res.stopped_by_stopfile = true;
        res.seconds = timer.seconds();
        if (!cfg.receipt_path.empty()) {
            const uint64_t gsig = lan::graph_signature(g.n, k, g.edges);
            cfg.shard.write_receipt(cfg.receipt_path, gsig, 0ULL, 0, 0, 0, "TIMEOUT", true, res.seconds);
        }
        return res;
    }

    // 1. Detect automorphisms first (if sym enabled) so clique search can prefer orbit-stabilized cliques.
    if (cfg.sym) {
        std::string err;
        if (!cfg.aut_path.empty()) {
            if (!read_aut_file(cfg.aut_path, g, res.aut, err)) {
                res.error = err;
                return res;
            }
        } else if (g.n > 0 && g.n <= 6000) {
            detect_automorphisms(g, res.aut, 0.3);
        }
    }

    // 2. Formula: explicit literals, then canonical clique pins.
    BaseCnf cnf;
    cnf.init(g.n, k, static_cast<long long>(g.edges.size()));
    cnf.pins = cfg.lits;
    const bool may_pin = cfg.sym && cfg.lits.empty() && !(want_lrat && cfg.lrat_unpinned) && g.n > 0;
    if (may_pin) {
        res.clique = find_clique(g, k + 1, 0.25, &res.aut);
        // Put vertices fixed by all automorphisms first so pins[0] anchors Stab(v0) without dropping clique pins.
        if (!res.aut.generators.empty() && !res.clique.empty()) {
            std::stable_partition(res.clique.begin(), res.clique.end(), [&](int v) {
                for (const auto &perm : res.aut.generators) {
                    if (perm[static_cast<size_t>(v)] != v)
                        return false;
                }
                return true;
            });
        }
        const int q = std::min(static_cast<int>(res.clique.size()), k);
        for (int i = 0; i < q; i++)
            cnf.pins.push_back(res.clique[static_cast<size_t>(i)] * k + i + 1);
    }
    res.pins = cnf.pins;

    // 3. Native vertex-orbit symmetry breaking (disabled in LRAT mode so proof matches BaseCnf RUP strictly).
    OrbitBreakResult orb_res;
    if (cfg.sym && cfg.orbit_sb && !want_lrat && !res.aut.generators.empty()) {
        orb_res = build_orbit_breaking(g, k, res.aut, cnf.pins);
        res.orbit_breaks = static_cast<int>(orb_res.clauses.size());
    }

    // Colours not mentioned by any unit clause (and not constrained by orbit_sb) are interchangeable.
    std::vector<int> swap_colours;
    if (orb_res.clauses.empty()) {
        std::vector<char> mentioned(static_cast<size_t>(k), 0);
        for (int d : cnf.pins)
            mentioned[static_cast<size_t>((std::abs(d) - 1) % k)] = 1;
        for (int c = 0; c < k; c++)
            if (!mentioned[static_cast<size_t>(c)])
                swap_colours.push_back(c);
    }

    std::vector<std::vector<int>> usable_auts;
    if (cfg.sym && orb_res.clauses.empty() && !res.aut.generators.empty()) {
        std::vector<int> sorted_pins(cnf.pins);
        std::sort(sorted_pins.begin(), sorted_pins.end());
        for (const auto &perm : res.aut.generators) {
            std::vector<int> img;
            for (int d : cnf.pins) {
                const int var = std::abs(d) - 1;
                const int nv = perm[static_cast<size_t>(var / k)] * k + var % k + 1;
                img.push_back(d > 0 ? nv : -nv);
            }
            std::sort(img.begin(), img.end());
            if (img == sorted_pins && usable_auts.size() < 4)
                usable_auts.push_back(perm);
        }
    }

    if (!cfg.cnf_path.empty()) {
        std::string err;
        if (!write_cnf(cfg.cnf_path, g, cnf, err)) {
            res.error = err;
            return res;
        }
    }

    SolverOptions base;
    base.k = k;
    base.tri = cfg.tri;
    base.diamond = cfg.diamond;
    base.kempe = cfg.kempe;
    base.time_limit = cfg.time_limit;
    base.timer = &timer;
    base.swap_colours = (cfg.kempe && orb_res.clauses.empty()) ? swap_colours : std::vector<int>{};
    base.vertex_auts = usable_auts;
    base.branch = cfg.branch < 0 ? 0 : cfg.branch;
    base.restart_mode = cfg.restart_mode < 0 ? 1 : cfg.restart_mode;
    base.random_top = cfg.random_top < 0 ? 0 : cfg.random_top;
    base.diamond_trigger = cfg.diamond_trigger < 0 ? 2 : cfg.diamond_trigger;
    base.seed = cfg.seed;
    base.eager_lrat_del = cfg.eager_lrat_del;
    if (static_cast<int>(cfg.init_col.size()) == g.n && g.n > 0) {
        base.init_col = cfg.init_col;
        if (may_pin)
            align_clique_colours(base.init_col, res.clique, k);
        base.positive_phase = false;
    }
    std::atomic<bool> local_stop{false};
    auto &stop = cfg.stop_flag ? *cfg.stop_flag : local_stop;
    std::atomic<bool> watcher_done{false};
    std::atomic<bool> sf_stopped{false};
    base.stop = &stop;
    std::thread sf_watcher;
    if (sf.enabled()) {
        sf_watcher = std::thread([&]() {
            while (!watcher_done.load(std::memory_order_acquire) && !stop.load(std::memory_order_acquire)) {
                if (sf.triggered()) {
                    sf_stopped.store(true, std::memory_order_release);
                    stop.store(true, std::memory_order_release);
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
        });
    }

    struct WatcherJoinGuard {
        std::atomic<bool> &done;
        std::thread &thr;

        ~WatcherJoinGuard() {
            done.store(true, std::memory_order_release);
            if (thr.joinable())
                thr.join();
        }
    } sf_guard{watcher_done, sf_watcher};

    if (want_lrat) {
        LratWriter w;
        if (!w.open(cfg.lrat_path, cnf.total() + 1)) {
            res.error = "cannot write " + cfg.lrat_path;
            return res;
        }
        if (cfg.cnc) {
            CncConfig cc;
            cc.threads = 1;
            cc.cube_limit = cfg.cube_limit > 0 ? cfg.cube_limit : 32;
            cc.cube_depth = cfg.cube_depth;
            cc.time_limit = cfg.time_limit;
            cc.kempe_racer = false;
            cc.dfs_lanes = 0;
            const CncResult cr = run_cnc(g, cnf, base, {}, cc, timer, stop, &w);
            res.status = cr.status;
            res.colouring = cr.colouring;
            res.st = cr.st;
            res.found_by = cr.found_by;
            res.cnc_cubes = cr.cubes_generated;
            if (!w.close()) {
                res.status = 2;
                res.error = "Failed to write/close LRAT proof: " + cfg.lrat_path;
                return res;
            }
            res.lrat_dels = static_cast<u64>(w.dels());
            if (!cr.proof_ok) {
                res.error = "LRAT generation failed: " + cr.proof_error;
                res.status = 2;
                return res;
            }
        } else {
            Solver s(g, cnf, base, &w);
            if (!s.init_root())
                res.status = 20;
            else
                res.status = s.solve();
            res.st = s.st;
            res.colouring = s.colouring;
            if (!w.close()) {
                res.status = 2;
                res.error = "Failed to write/close LRAT proof: " + cfg.lrat_path;
                return res;
            }
            res.lrat_dels = static_cast<u64>(w.dels());
            if (!s.proof_ok) {
                res.error = "LRAT generation failed: " + s.proof_error;
                res.status = 2;
                return res;
            }
        }
        if (cfg.check_lrat && res.status == 20) {
            std::string cnf_path = cfg.cnf_path;
            bool temp_cnf = false;
            if (cnf_path.empty()) {
                namespace fs = std::filesystem;
                std::error_code ec;
                static std::atomic<uint64_t> s_chk_seq{0};
                const uint64_t chk_seq = s_chk_seq.fetch_add(1, std::memory_order_relaxed);
#ifdef _WIN32
                const int pid_num = _getpid();
#else
                const int pid_num = static_cast<int>(getpid());
#endif
                cnf_path = (fs::temp_directory_path(ec)
                            / ("sc_v8_chk_" + std::to_string(pid_num) + "_" + std::to_string(chk_seq) + "_"
                               + std::to_string(cfg.seed) + ".cnf"))
                               .string();
                std::string err;
                if (!write_cnf(cnf_path, g, cnf, err)) {
                    res.status = 2;
                    res.error = "Failed to write temp CNF for LRAT check: " + err;
                    return res;
                }
                temp_cnf = true;
            }
            res.lrat_checked = true;
            res.lrat_ok = lrat_check(cnf_path, cfg.lrat_path, true, res.lrat_msg);
            if (temp_cnf) {
                std::error_code ec;
                std::filesystem::remove(cnf_path, ec);
            }
            if (res.lrat_checked && !res.lrat_ok) {
                res.status = 2;
                res.error = "LRAT verification failed: " + res.lrat_msg;
                return res;
            }
        }
    } else if (cfg.cnc) {
        const int T = std::max(1, cfg.threads);
        res.threads_used = T;
        CncConfig cc;
        cc.threads = T;
        cc.cube_limit = cfg.cube_limit;
        cc.cube_depth = cfg.cube_depth;
        cc.time_limit = cfg.time_limit;
        cc.kempe_racer = cfg.kempe;
        cc.dfs_lanes = cfg.dfs_lanes;
        cc.shard = cfg.shard;

        std::thread gpu_thr;
        std::vector<int> gpu_col;
        std::atomic<bool> gpu_won{false};
        if (cfg.gpu_race && g.n > 0) {
            gpu_thr = std::thread([&]() {
                std::vector<int> c;
                if (launch_gpu_racer(g, k, cnf.pins, cfg.gpu_tool, cfg.time_limit, cfg.seed + 9001, stop, c)) {
                    gpu_col = std::move(c);
                    gpu_won.store(true);
                    stop.store(true);
                }
            });
        }

        const CncResult cr = run_cnc(g, cnf, base, orb_res.clauses, cc, timer, stop, nullptr);
        stop.store(true);
        if (gpu_thr.joinable())
            gpu_thr.join();

        if (gpu_won.load() && cr.status != 20) {
            res.status = 10;
            res.colouring = std::move(gpu_col);
            res.found_by = "gpu-racer";
        } else {
            res.status = cr.status;
            res.colouring = cr.colouring;
            res.found_by = cr.found_by;
        }
        res.st = cr.st;
        res.kempe_moves = cr.kempe_moves;
        res.dfs_nodes = cr.dfs_nodes;
        res.cnc_cubes = cr.cubes_generated;
        res.assigned_cubes = cr.assigned_cubes;
        res.solved_cubes = cr.cubes_solved;
        res.manifest_hash = cr.manifest_hash;
        res.shard_unsat = cr.shard_unsat;
    } else {
        const int T = std::max(1, cfg.threads);
        res.threads_used = T;
        SharedPool pool;
        std::mutex mu;
        int status = 0;
        std::vector<int> colouring;
        std::vector<Stats> stats(static_cast<size_t>(T));
        std::string found_by;
        u64 kempe_moves = 0;
        auto worker = [&](int id) {
            SolverOptions o = base;
            o.thread_id = id;
            o.seed = cfg.seed + static_cast<u64>(id);
            if (T > 1) {
                o.pool = &pool;
                if (cfg.branch < 0)
                    o.branch = (id % 4 == 3) ? 1 : 0;
                const int bases[4] = {100, 64, 200, 128};
                o.restart_base = bases[id % 4];
                if (base.init_col.empty()) {
                    o.positive_phase = (id % 2 == 0);
                } else {
                    o.positive_phase = false;
                    if (id % 2 == 1)
                        o.init_col.clear();
                }
                if (cfg.restart_mode < 0)
                    o.restart_mode = (id % 3 == 1) ? 2 : (id % 3 == 2 ? 0 : 1);
                if (id % 4 == 2)
                    o.diamond = false;
            }
            Solver s(g, cnf, o, nullptr);
            int r = 20;
            if (s.init_root(orb_res.clauses))
                r = s.solve();
            stats[static_cast<size_t>(id)] = s.st;
            if (r == 10 || r == 20) {
                std::lock_guard<std::mutex> lock(mu);
                if (status == 0) {
                    status = r;
                    colouring = s.colouring;
                    found_by = "cdcl";
                }
                stop.store(true);
            }
        };
        const bool racer = T >= 3 && cfg.kempe && g.n > 0 && !cfg.dfs_only;
        int dfs_lanes = cfg.dfs_lanes >= 0 ? cfg.dfs_lanes : (T >= 4 ? std::max(1, T / 4) : 0);
        dfs_lanes = std::max(0, std::min(dfs_lanes, T - 1 - (racer ? 1 : 0)));
        if (cfg.dfs_only)
            dfs_lanes = T;
        if (g.n == 0)
            dfs_lanes = 0;
        const int cdcl_threads = cfg.dfs_only && g.n > 0 ? 0 : T - (racer ? 1 : 0) - dfs_lanes;
        std::vector<Mask> rootdom(static_cast<size_t>(g.n), static_cast<Mask>((1u << k) - 1u));
        for (int d : cnf.pins) {
            const int var = std::abs(d) - 1;
            const int v = var / k, c = var % k;
            if (d > 0)
                rootdom[static_cast<size_t>(v)] = static_cast<Mask>(rootdom[static_cast<size_t>(v)] & (1u << c));
            else
                rootdom[static_cast<size_t>(v)] = static_cast<Mask>(rootdom[static_cast<size_t>(v)] & ~(1u << c));
        }
        std::vector<std::thread> pool_threads;
        for (int i = 1; i < cdcl_threads; i++)
            pool_threads.emplace_back(worker, i);
        std::vector<u64> dfs_nodes(static_cast<size_t>(dfs_lanes), 0);
        std::atomic<size_t> next_piece{0};
        for (int i = 0; i < dfs_lanes; i++) {
            pool_threads.emplace_back([&, i]() {
                std::vector<int> col;
                DfsStats ds;
                const bool ok = dfs_colour(g, k, rootdom, cfg.seed + 1000 + static_cast<u64>(i), stop, col, ds,
                                           static_cast<u64>(20000) << (i % 4), 0, i, dfs_lanes, &next_piece);
                std::lock_guard<std::mutex> lock(mu);
                dfs_nodes[static_cast<size_t>(i)] = ds.nodes;
                if (ok && status == 0) {
                    std::string why;
                    if (verify_colouring(g, k, col, cnf.pins, why)) {
                        status = 10;
                        colouring = col;
                        found_by = "dfs";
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
                const bool ok = kempe_tabu(g, k, rootdom, cfg.seed + 777, stop, col, moves);
                std::lock_guard<std::mutex> lock(mu);
                kempe_moves = moves;
                if (ok && status == 0) {
                    std::string why;
                    if (verify_colouring(g, k, col, cnf.pins, why)) {
                        status = 10;
                        colouring = col;
                        found_by = "kempe-tabu";
                        stop.store(true);
                    }
                }
            });
        }
        std::thread gpu_thr;
        if (cfg.gpu_race && g.n > 0) {
            gpu_thr = std::thread([&]() {
                std::vector<int> col;
                if (launch_gpu_racer(g, k, cnf.pins, cfg.gpu_tool, cfg.time_limit, cfg.seed + 9001, stop, col)) {
                    std::lock_guard<std::mutex> lock(mu);
                    if (status == 0) {
                        status = 10;
                        colouring = std::move(col);
                        found_by = "gpu-racer";
                        stop.store(true);
                    }
                }
            });
        }
        if (cdcl_threads > 0) {
            worker(0);
        } else {
            while (!stop.load()) {
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
                if (cfg.time_limit > 0 && timer.seconds() > cfg.time_limit)
                    stop.store(true);
            }
        }
        for (auto &t : pool_threads)
            t.join();
        stop.store(true);
        if (ls.joinable())
            ls.join();
        if (gpu_thr.joinable())
            gpu_thr.join();
        res.status = status;
        res.colouring = colouring;
        res.found_by = found_by;
        res.found_by_local_search = found_by == "kempe-tabu";
        res.kempe_moves = kempe_moves;
        res.dfs_lanes = dfs_lanes;
        for (u64 x : dfs_nodes)
            res.dfs_nodes += x;
        for (const auto &s : stats)
            add_stats(res.st, s);
    }

    watcher_done.store(true, std::memory_order_release);
    if (sf_watcher.joinable())
        sf_watcher.join();
    res.stopped_by_stopfile = sf_stopped.load(std::memory_order_acquire);

    if (res.status == 10) {
        std::string why;
        if (!verify_colouring(g, k, res.colouring, cnf.pins, why)) {
            res.error = "INTERNAL ERROR: colouring failed verification: " + why;
            res.status = 2;
        } else {
            sf.signal_sat("sc");
        }
    }
    res.seconds = timer.seconds();
    if (!cfg.receipt_path.empty() && cfg.cnc) {
        const uint64_t gsig = lan::graph_signature(g.n, k, g.edges);
        const char *st_str = (res.status == 10)   ? "COLOURABLE"
                             : (res.status == 20) ? "NOT_COLOURABLE"
                                                  : (res.shard_unsat ? "SHARD_UNSAT" : "TIMEOUT");
        const size_t total_c = static_cast<size_t>(std::max(0, res.cnc_cubes));
        const size_t assgn_c = cfg.shard.active() ? static_cast<size_t>(std::max(0, res.assigned_cubes)) : total_c;
        const size_t closd_c = (res.status == 20) ? assgn_c : static_cast<size_t>(std::max(0, res.solved_cubes));
        const bool stopped_e = (res.status == 0 && !res.shard_unsat);
        if (!cfg.shard.write_receipt(cfg.receipt_path, gsig, res.manifest_hash, total_c, assgn_c, closd_c, st_str,
                                     stopped_e, res.seconds)) {
            res.error = "failed writing receipt: " + cfg.receipt_path;
            res.status = 2;
        }
    }
    return res;
}

} // namespace sc
