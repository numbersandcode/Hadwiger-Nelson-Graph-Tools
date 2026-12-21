// FabSolver command-line interface and runtime coordination.
#include "engine.hpp"

namespace {

bool write_telemetry_json(const std::string &path, const char *status, int n, int m, int k, uint64_t nodes,
                          uint64_t cdcl_conflicts, uint64_t cdcl_decisions, uint64_t local_flips,
                          uint64_t witness_count, double elapsed_s, double longest_job_s) {
    if (path.empty())
        return true;
    FILE *tf = fopen(path.c_str(), "wb");
    if (!tf) {
        fprintf(stderr, "error: cannot write --telemetry-json=%s\n", path.c_str());
        return false;
    }
    const long long elapsed_ms = static_cast<long long>(elapsed_s * 1000.0 + 0.5);
    const long long longest_ms = static_cast<long long>(longest_job_s * 1000.0 + 0.5);
    const int wr =
        fprintf(tf,
                "{\"version\":\"%s\",\"status\":\"%s\",\"n\":%d,\"m\":%d,\"k\":%d,"
                "\"nodes\":%llu,\"cdcl_conflicts\":%llu,\"cdcl_decisions\":%llu,"
                "\"local_flips\":%llu,\"witness_count\":%llu,\"elapsed_ms\":%lld,\"longest_job_ms\":%lld}\n",
                kFabVersion, status, n, m, k, static_cast<unsigned long long>(nodes),
                static_cast<unsigned long long>(cdcl_conflicts), static_cast<unsigned long long>(cdcl_decisions),
                static_cast<unsigned long long>(local_flips), static_cast<unsigned long long>(witness_count),
                elapsed_ms, longest_ms);
    const bool ok = (wr > 0) && (ferror(tf) == 0);
    if (fclose(tf) != 0 || !ok) {
        fprintf(stderr, "error: failed writing --telemetry-json=%s\n", path.c_str());
        return false;
    }
    return true;
}

void run_handoff_dfs_worker(const Graph &graph, const Options &dfs_opts, Shared &shared, TabuHandoff &handoff,
                            double t_done) {
    double p_start = 0.0;
    {
        std::unique_lock<std::mutex> lock(handoff.mu);
        handoff.cv.wait(lock, [&]() {
            return handoff.ready || shared.stop.load(std::memory_order_acquire);
        });
        if (!handoff.join_dfs || shared.stop.load(std::memory_order_acquire))
            return;
        handoff.in_dfs++;
        handoff.transitioned++;
        p_start = handoff.pool_start;
    }
    std::unique_ptr<Searcher> searcher(new Searcher(graph, dfs_opts, shared));
    const bool use_sym = dfs_opts.sym;
    double w_busy = std::max(0.0, t_done - p_start);
    double w_longest = 0.0;
    const auto &hjobs = *handoff.jobs;
    const auto *horder = handoff.order;
    const size_t total_jobs = horder ? horder->size() : hjobs.size();
    for (;;) {
        const size_t turn = handoff.next_job->fetch_add(1);
        if (turn >= total_jobs)
            break;
        if (shared.stop.load(std::memory_order_acquire)) {
            shared.dfs_aborted.store(true, std::memory_order_release);
            break;
        }
        const size_t job = horder ? (*horder)[turn] : turn;
        const double j0 = shared.seconds();
        searcher->load(hjobs[job]);
        const bool found = use_sym ? searcher->solve_sym(false) : searcher->solve();
        const double dt = shared.seconds() - j0;
        w_busy += dt;
        if (dt > w_longest)
            w_longest = dt;
        if (found) {
            shared.dfs_found_colouring.store(true, std::memory_order_release);
            std::lock_guard<std::mutex> lock(shared.colouring_mutex);
            if (!shared.found) {
                shared.colouring = searcher->snapshot();
                shared.found = true;
                shared.found_atomic.store(true, std::memory_order_relaxed);
            }
            shared.stop.store(true, std::memory_order_release);
            shared.aux_tier1_stop.store(true, std::memory_order_release);
            shared.aux_stop.store(true, std::memory_order_release);
        } else if (shared.stop.load(std::memory_order_acquire) || shared.timed_out.load(std::memory_order_acquire)) {
            shared.dfs_aborted.store(true, std::memory_order_release);
        } else {
            handoff.completed_jobs->fetch_add(1, std::memory_order_acq_rel);
        }
    }
    shared.nodes += searcher->nodes();
    {
        std::lock_guard<std::mutex> lock(shared.colouring_mutex);
        shared.busy_seconds += w_busy;
        if (w_longest > shared.longest_job)
            shared.longest_job = w_longest;
    }
    {
        std::lock_guard<std::mutex> lock(handoff.mu);
        handoff.in_dfs--;
    }
    handoff.cv.notify_all();
}

std::string format_colouring_string(int n, const std::vector<int> &internal_of, const std::vector<ColourSet> &col,
                                    const std::vector<int> &colour_out) {
    std::string s;
    s.resize(static_cast<size_t>(n), '0');
    for (int v = 0; v < n; v++) {
        const int inside = internal_of.empty() ? v : internal_of[static_cast<size_t>(v)];
        s[static_cast<size_t>(v)] = static_cast<char>(
            '0' + colour_out[static_cast<size_t>(lowest_bit_position(col[static_cast<size_t>(inside)]))]);
    }
    return s;
}

class LanRuntimeCoord {
  public:
    LanRuntimeCoord(const Options &opts, int raw_n, const std::vector<std::pair<int, int>> &raw_edges,
                    const std::vector<int> &internal_of, const std::vector<int> &colour_in,
                    const std::vector<int> &colour_out, const std::vector<ColourSet> &root_state, Shared &shared)
        : opts_(opts), n_(raw_n), edges_(raw_edges), internal_of_(internal_of), colour_in_(colour_in),
          colour_out_(colour_out), root_state_(root_state), shared_(shared),
          gsig_(lan::graph_signature(raw_n, opts.colours, raw_edges)), sf_(opts.stop_file, 100),
          elite_pool_(opts.elite_dir, gsig_, raw_n, opts.colours, 12, 15, 2) {
        if (!opts.best_out_file.empty() || !opts.elite_dir.empty()) {
            shared_.tabu_elites.track_best = true;
        }
    }

    ~LanRuntimeCoord() {
        stop_watcher();
    }

    bool check_initial_stop(int raw_m) {
        if (!sf_.triggered_now())
            return false;
        shared_.stopped_by_stopfile.store(true, std::memory_order_release);
        shared_.stop.store(true, std::memory_order_release);
        if (!opts_.receipt_file.empty()) {
            opts_.shard.write_receipt(opts_.receipt_file, gsig_, 0ULL, 0, 0, 0, "TIMEOUT", true, shared_.seconds());
        }
        printf(
            "RESULT TIMEOUT n=%d m=%d k=%d nodes=0 seconds=%.3f threads=%d subproblems=0 busy=0.00 longest_job=0.000\n",
            n_, raw_m, opts_.colours, shared_.seconds(), opts_.threads);
        return true;
    }

    void start_watcher(TabuHandoff *handoff = nullptr) {
        if (!sf_.enabled() && !elite_pool_.enabled())
            return;
        handoff_ = handoff;
        running_.store(true, std::memory_order_release);
        watcher_ = std::thread([this]() {
            int tick = 0;
            while (running_.load(std::memory_order_acquire) && !shared_.stop.load(std::memory_order_acquire)) {
                if (sf_.enabled() && sf_.triggered()) {
                    shared_.stopped_by_stopfile.store(true, std::memory_order_release);
                    shared_.stop.store(true, std::memory_order_release);
                    shared_.aux_tier1_stop.store(true, std::memory_order_release);
                    shared_.aux_stop.store(true, std::memory_order_release);
                    if (handoff_)
                        handoff_->cv.notify_all();
                    break;
                }
                if (elite_pool_.enabled() && (tick % 20) == 0) {
                    sync_elites();
                }
                tick++;
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
        });
    }

    void stop_watcher() {
        running_.store(false, std::memory_order_release);
        if (watcher_.joinable())
            watcher_.join();
    }

    void publish_sat(const std::vector<ColourSet> &internal_col, size_t subproblems, size_t closed_done) {
        std::vector<uint8_t> raw_u8(static_cast<size_t>(n_), 0);
        for (int rv = 0; rv < n_; rv++) {
            const int iv = internal_of_.empty() ? rv : internal_of_[static_cast<size_t>(rv)];
            const int ic = lowest_bit_position(internal_col[static_cast<size_t>(iv)]);
            raw_u8[static_cast<size_t>(rv)] = static_cast<uint8_t>(colour_out_[static_cast<size_t>(ic)]);
        }
        if (!opts_.best_out_file.empty()) {
            lan::write_coloring_file(opts_.best_out_file, raw_u8);
        }
        if (elite_pool_.enabled()) {
            elite_pool_.maybe_publish(raw_u8.data(), 0, true);
        }
        sf_.signal_sat("fabsolver");
        if (!opts_.receipt_file.empty()) {
            const size_t tot = shared_.shard_total_jobs > 0 ? shared_.shard_total_jobs : subproblems;
            const size_t asg = opts_.shard.active() ? shared_.shard_assigned_jobs : tot;
            opts_.shard.write_receipt(opts_.receipt_file, gsig_, shared_.shard_manifest_hash, tot, asg, closed_done,
                                      "COLOURABLE", false, shared_.seconds());
        }
    }

    void publish_timeout_or_shard_unsat(const char *status_str, bool stopped_early, size_t subproblems,
                                        size_t closed_done) {
        if (!opts_.best_out_file.empty() && !root_state_.empty()) {
            std::vector<int> best_int;
            long long cf = 0;
            if (shared_.tabu_elites.best_copy(best_int, cf) && static_cast<int>(best_int.size()) == n_) {
                std::vector<uint8_t> raw_u8(static_cast<size_t>(n_), 0);
                for (int rv = 0; rv < n_; rv++) {
                    const int iv = internal_of_.empty() ? rv : internal_of_[static_cast<size_t>(rv)];
                    raw_u8[static_cast<size_t>(rv)] =
                        static_cast<uint8_t>(colour_out_[static_cast<size_t>(best_int[static_cast<size_t>(iv)])]);
                }
                lan::write_coloring_file(opts_.best_out_file, raw_u8);
            }
        }
        if (!opts_.receipt_file.empty()) {
            const size_t tot = shared_.shard_total_jobs > 0 ? shared_.shard_total_jobs : subproblems;
            const size_t asg = opts_.shard.active() ? shared_.shard_assigned_jobs : tot;
            opts_.shard.write_receipt(opts_.receipt_file, gsig_, shared_.shard_manifest_hash, tot, asg, closed_done,
                                      status_str, stopped_early, shared_.seconds());
        }
    }

    fab_bridge::GpuSiblingOptions gpu_sibling_opts() const {
        fab_bridge::GpuSiblingOptions go;
        go.gpu_tool = opts_.gpu_tool;
        go.stop_file = opts_.stop_file;
        go.elite_dir = opts_.elite_dir;
        go.elite_poll_sec = opts_.elite_poll_sec;
        go.best_out = opts_.best_out_file;
        go.init_col = opts_.init_col_file;
        go.warm_fraction = opts_.warm_fraction;
        go.dls = opts_.dls;
        go.wide_shake = opts_.wide_shake;
        return go;
    }

  private:
    void sync_elites() {
        if (root_state_.empty() || n_ <= 0)
            return;
        std::vector<int> best_int;
        long long best_cf = 0;
        if (shared_.tabu_elites.best_copy(best_int, best_cf) && static_cast<int>(best_int.size()) == n_) {
            std::vector<uint8_t> raw_u8(static_cast<size_t>(n_), 0);
            for (int rv = 0; rv < n_; rv++) {
                const int iv = internal_of_.empty() ? rv : internal_of_[static_cast<size_t>(rv)];
                raw_u8[static_cast<size_t>(rv)] =
                    static_cast<uint8_t>(colour_out_[static_cast<size_t>(best_int[static_cast<size_t>(iv)])]);
            }
            const int exact_cf = lan::count_conflicts_edges(raw_u8, edges_);
            elite_pool_.maybe_publish(raw_u8.data(), exact_cf);
        }
        const int added = elite_pool_.poll(edges_, opts_.elite_poll_sec);
        if (elite_pool_.fleet_best_conf() == 0 && !elite_pool_.elites().empty()) {
            const auto &win = elite_pool_.elites().front();
            std::vector<ColourSet> verified(static_cast<size_t>(n_), 0);
            bool ok = (static_cast<int>(win.col.size()) == n_);
            for (int rv = 0; ok && rv < n_; rv++) {
                const int ic = colour_in_[static_cast<size_t>(win.col[static_cast<size_t>(rv)])];
                const int iv = internal_of_.empty() ? rv : internal_of_[static_cast<size_t>(rv)];
                const ColourSet bit = static_cast<ColourSet>(1u << ic);
                if ((bit & root_state_[static_cast<size_t>(iv)]) == 0) {
                    ok = false;
                    break;
                }
                verified[static_cast<size_t>(iv)] = bit;
            }
            for (const auto &e : edges_) {
                const int u = internal_of_.empty() ? e.first : internal_of_[static_cast<size_t>(e.first)];
                const int v = internal_of_.empty() ? e.second : internal_of_[static_cast<size_t>(e.second)];
                if (ok && verified[static_cast<size_t>(u)] == verified[static_cast<size_t>(v)]) {
                    ok = false;
                    break;
                }
            }
            if (ok) {
                std::lock_guard<std::mutex> lk(shared_.colouring_mutex);
                if (!shared_.found) {
                    shared_.colouring = std::move(verified);
                    shared_.found = true;
                    shared_.found_atomic.store(true, std::memory_order_release);
                }
                shared_.stop.store(true, std::memory_order_release);
                shared_.aux_tier1_stop.store(true, std::memory_order_release);
                shared_.aux_stop.store(true, std::memory_order_release);
                if (handoff_)
                    handoff_->cv.notify_all();
                return;
            }
        }
        if (added > 0) {
            for (const auto &entry : elite_pool_.elites()) {
                if (static_cast<int>(entry.col.size()) != n_ || entry.conf <= 0)
                    continue;
                std::vector<int> ic(static_cast<size_t>(n_), 0);
                for (int rv = 0; rv < n_; rv++) {
                    const int mapped = colour_in_[static_cast<size_t>(entry.col[static_cast<size_t>(rv)])];
                    const int iv = internal_of_.empty() ? rv : internal_of_[static_cast<size_t>(rv)];
                    if ((root_state_[static_cast<size_t>(iv)] >> mapped) & 1u) {
                        ic[static_cast<size_t>(iv)] = mapped;
                    } else {
                        ic[static_cast<size_t>(iv)] = lowest_bit_position(root_state_[static_cast<size_t>(iv)]);
                    }
                }
                shared_.tabu_elites.submit(ic, entry.conf, n_, true);
            }
        }
    }

    const Options &opts_;
    int n_;
    const std::vector<std::pair<int, int>> &edges_;
    const std::vector<int> &internal_of_;
    const std::vector<int> &colour_in_;
    const std::vector<int> &colour_out_;
    const std::vector<ColourSet> &root_state_;
    Shared &shared_;
    uint64_t gsig_;
    lan::StopFile sf_;
    lan::ElitePool elite_pool_;
    TabuHandoff *handoff_ = nullptr;
    std::atomic<bool> running_{false};
    std::thread watcher_;
};

bool write_harvest_jsonl(const std::string &path, int n, int k,
                         const std::vector<std::pair<std::string, std::string>> &witnesses) {
    if (path.empty())
        return true;
    FILE *hf = fopen(path.c_str(), "wb");
    if (!hf) {
        fprintf(stderr, "error: cannot write --harvest-out=%s\n", path.c_str());
        return false;
    }
    bool ok = true;
    for (size_t i = 0; i < witnesses.size(); i++) {
        if (fprintf(hf, "{\"index\":%zu,\"source\":\"%s\",\"k\":%d,\"n\":%d,\"colouring\":\"%s\"}\n", i,
                    witnesses[i].first.c_str(), k, n, witnesses[i].second.c_str())
            <= 0) {
            ok = false;
            break;
        }
    }
    if (ferror(hf) != 0)
        ok = false;
    if (fclose(hf) != 0 || !ok) {
        fprintf(stderr, "error: failed writing --harvest-out=%s\n", path.c_str());
        return false;
    }
    return true;
}

#ifdef FABSOLVER_V7_BRIDGE
void harvest_cdcl_blocking_lane(const sc::Graph &sc_g, int k, const std::vector<int> &dimacs_lits, int target_k,
                                double total_time_limit, uint64_t base_seed,
                                std::chrono::steady_clock::time_point t_start, std::mutex &hmu,
                                std::vector<std::pair<std::string, std::string>> &harvested,
                                std::unordered_set<std::string> &hseen, std::atomic<bool> &hdone,
                                std::atomic<uint64_t> &cdcl_conflicts, std::atomic<uint64_t> &cdcl_decisions) {
    if (sc_g.n <= 0 || k < 2 || k > sc::kMaxColours)
        return;
    sc::BaseCnf cnf;
    cnf.init(sc_g.n, k, static_cast<long long>(sc_g.edges.size()));
    cnf.pins = dimacs_lits;

    sc::Timer htimer;
    std::vector<std::vector<int>> blocking_clauses;
    size_t blocked_upto = 0;

    auto sync_blocking_clauses = [&]() -> bool {
        std::vector<std::string> snapshot;
        {
            std::lock_guard<std::mutex> lk(hmu);
            if (static_cast<int>(harvested.size()) >= target_k) {
                hdone.store(true, std::memory_order_release);
                return false;
            }
            while (blocked_upto < harvested.size()) {
                snapshot.push_back(harvested[blocked_upto].second);
                blocked_upto++;
            }
        }
        for (const std::string &wstr : snapshot) {
            if (static_cast<int>(wstr.size()) != sc_g.n)
                continue;
            std::vector<int> blk;
            blk.reserve(static_cast<size_t>(sc_g.n));
            for (int v = 0; v < sc_g.n; v++) {
                const int c = wstr[static_cast<size_t>(v)] - '0';
                if (c >= 0 && c < k) {
                    blk.push_back(sc::mklit(v * k + c, true));
                }
            }
            if (!blk.empty())
                blocking_clauses.push_back(std::move(blk));
        }
        return true;
    };

    for (int iter = 0; !hdone.load(std::memory_order_acquire) && g_interrupt == 0; iter++) {
        const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        if (total_time_limit > 0.0 && elapsed >= total_time_limit)
            break;
        if (!sync_blocking_clauses()) {
            hdone.store(true, std::memory_order_release);
            break;
        }
        sc::SolverOptions opt;
        opt.k = k;
        opt.tri = true;
        opt.diamond = true;
        opt.kempe = true;
        opt.seed = base_seed ^ (0xD1B54A32D192ED03ULL * static_cast<uint64_t>(iter + 1));
        opt.random_top = 2;
        opt.positive_phase = (iter % 2 == 0);
        opt.timer = &htimer;
        opt.stop = &hdone;
        const double rem = (total_time_limit > 0.0) ? std::max(0.05, total_time_limit - elapsed) : 0.0;
        opt.time_limit = (rem > 0.0) ? (htimer.seconds() + rem) : 0.0;

        sc::Solver solver(sc_g, cnf, opt, nullptr);
        if (!solver.init_root(blocking_clauses)) {
            hdone.store(true, std::memory_order_release);
            break;
        }
        const int rc = solver.solve();
        cdcl_conflicts.fetch_add(solver.st.conflicts, std::memory_order_relaxed);
        cdcl_decisions.fetch_add(solver.st.decisions, std::memory_order_relaxed);
        if (rc == 20) {
            // Proved no further distinct proper k-colourings exist.
            hdone.store(true, std::memory_order_release);
            break;
        }
        if (rc == 10 && static_cast<int>(solver.colouring.size()) == sc_g.n) {
            std::string why;
            if (sc::verify_colouring(sc_g, k, solver.colouring, dimacs_lits, why)) {
                std::string cs(static_cast<size_t>(sc_g.n), '0');
                for (int v = 0; v < sc_g.n; v++)
                    cs[static_cast<size_t>(v)] = static_cast<char>('0' + solver.colouring[static_cast<size_t>(v)]);
                std::lock_guard<std::mutex> lk(hmu);
                if (static_cast<int>(harvested.size()) < target_k && hseen.insert(cs).second) {
                    harvested.emplace_back("cdcl", cs);
                    if (static_cast<int>(harvested.size()) >= target_k) {
                        hdone.store(true, std::memory_order_release);
                    }
                }
            }
        } else {
            break;
        }
    }
}
#endif  // FABSOLVER_V7_BRIDGE

} // namespace

int main(int argc, char **argv) {
    if (argc >= 2 && (std::strcmp(argv[1], "--version") == 0 || std::strcmp(argv[1], "-V") == 0)) {
        printf("fabsolver %s\n", kFabVersion);
        return 0;
    }
    const bool help = argc == 2 && (!strcmp(argv[1], "--help") || !strcmp(argv[1], "-h"));
    if (argc < 3 || help) {
        fprintf(
            help ? stdout : stderr,
            "usage: fabsolver (version %s) <graph.edges> <k> [--lits=<file>] [--threads=T] [--split=N] "
            "[--rule=degree|dynamic|impact|domwdeg] [--time=<seconds>] [--quiet] [--seed=N] [--pairs] "
            "[--order=tree|spread] [--steal] [--sym] [--tabu=T] [--tabu-seconds=<seconds>] "
            "[--local=mix|mix62|tabu|dls] [--gls-decay=N] [--init-col=<f1,f2>] "
            "[--val-order=default|phase_lcv] [--cbj] "
            "[--avx2=auto|on|off] [--bitboard-dfs=auto|on|off] [--engine=auto|dfs|cdcl|cnc|race|race-gpu] "
            "[--gpu-racer] [--no-gpu] [--gpu-tool=<path>] [--gpu-walkers=W] [--warm-fraction=F] [--dls] "
            "[--wide-shake] [--race-tabu-burst=S] [--orbit-sb] [--cube-limit=N] [--cube-depth=D] "
            "[--hybrid=<node_budget>] "
            "[--shard=I/N|A-B/N] [--cube-range=A:B] [--receipt=<json>] [--stop-file=<path>] "
            "[--elite-dir=<dir>] [--elite-poll=<sec>] [--best-out=<col>] "
            "[--lrat=<file>] [--cnf-out=<file>] [--check-lrat] [--compact-lrat] "
            "[--priority=inherit|belownormal|normal] [--harvest=K] [--harvest-out=<jsonl>] "
            "[--telemetry-json=<path>]\n"
            "       See docs/native.md for aliases, restrictions and --detect-bridges.\n"
            "       optional modes: --certificate=<new folder>   |   --checkpoint=<file> "
            "[--job-nodes=N] [--checkpoint-every=<seconds>]\n",
            kFabVersion);
        return help ? 0 : 2;
    }

    Options options;
    if (!parse_options(argc, argv, options))
        return 2;
    if (options.no_gpu)
        options.gpu_racer = false;
#ifdef FABSOLVER_V7_BRIDGE
    {
        std::string perr;
        if (!sc::apply_priority_option(options.priority, perr)) {
            fprintf(stderr, "error: %s\n", perr.c_str());
            return 2;
        }
    }
#endif

    int raw_n = 0;
    std::vector<std::pair<int, int>> raw_edges;
    if (!read_graph_edges(argv[1], kBigMaxVertices, raw_n, raw_edges))
        return 2;

#ifdef FABSOLVER_V7_BRIDGE
    if (!options.detect_bridges_vtx.empty()) {
        const sc::Graph sc_g = fab_bridge::build_sc_graph(raw_n, raw_edges);
        std::vector<int> base_verts;
        std::string berr;
        if (!sc::read_vtx(options.detect_bridges_vtx, raw_n, base_verts, berr)) {
            fprintf(stderr, "error: %s\n", berr.c_str());
            return 2;
        }
        const sc::BridgeReport br = fab_bridge::detect_deg3_bridges(sc_g, base_verts);
        printf("BRIDGES universe_n=%d base_n=%d contacts4=%zu deg3=%zu bridges=%zu triangles=%zu caught=%zu\n",
               br.universe_n, br.base_n, br.contacts4.size(), br.deg3.size(), br.bridges.size(), br.triangles.size(),
               br.caught.size());
        return 0;
    }
    const bool has_v6_mode =
#ifndef FABSOLVER_NO_MODES
        (!options.certificate_dir.empty() || !options.checkpoint_file.empty());
#else
        false;
#endif
    const bool use_sc_direct =
        !options.lrat_file.empty() || !options.cnf_out_file.empty()
        || options.engine == EngineMode::Cdcl || options.engine == EngineMode::Cnc
        || (options.engine == EngineMode::Auto && options.colours >= 5 && raw_n < 1000 && options.tabu_threads < 0
            && options.init_col_file.empty() && !has_v6_mode && options.hybrid_nodes == 0);
    if (use_sc_direct && options.colours <= sc::kMaxColours) {
        const sc::Graph sc_g = fab_bridge::build_sc_graph(raw_n, raw_edges);
        std::vector<int> dimacs_lits;
        if (!options.literal_file.empty()) {
            std::string lerr;
            if (!sc::read_lits(options.literal_file, raw_n, options.colours, dimacs_lits, lerr)) {
                fprintf(stderr, "%s\n", lerr.c_str());
                return 2;
            }
        }
        const double tlim = (options.time_limit < 1e17) ? options.time_limit : 0.0;
        const bool sym_flag = options.sym || options.literal_file.empty();
        const bool use_cnc = (options.engine == EngineMode::Cnc);
        std::vector<int> init_col_raw;
        if (!options.init_col_file.empty()) {
            std::stringstream ss(options.init_col_file);
            std::string first_seed;
            while (std::getline(ss, first_seed, ',')) {
                if (!first_seed.empty())
                    break;
            }
            std::vector<uint8_t> raw_u8;
            if (first_seed.empty() || !lan::load_coloring_file(first_seed, raw_n, options.colours, raw_u8)) {
                fprintf(stderr, "invalid or unreadable --init-col file (expected %d colours 0..%d): %s\n", raw_n,
                        options.colours - 1, options.init_col_file.c_str());
                return 2;
            }
            init_col_raw.resize(static_cast<size_t>(raw_n));
            for (int v = 0; v < raw_n; v++)
                init_col_raw[static_cast<size_t>(v)] = static_cast<int>(raw_u8[static_cast<size_t>(v)]);
        }
        std::string eff_cnf = options.cnf_out_file;
        if (options.compact_lrat && !options.lrat_file.empty() && eff_cnf.empty()) {
            eff_cnf = options.lrat_file + ".cnf";
        }
        const auto sc_t0 = std::chrono::steady_clock::now();
        const sc::RunResult rr = fab_bridge::run_sc_with_lrat(
            sc_g, options.colours, dimacs_lits, options.threads, tlim, options.seed, sym_flag, options.lrat_file,
            eff_cnf, options.check_lrat, use_cnc, options.orbit_sb, options.cube_limit, options.cube_depth,
            options.shard, options.stop_file, options.receipt_file, init_col_raw);
        if (rr.status == 2) {
            fprintf(stderr, "error: %s\n", rr.error.c_str());
            return 2;
        }
        if (rr.status == 10) {
            std::string why;
            if (!sc::verify_colouring(sc_g, options.colours, rr.colouring, dimacs_lits, why)) {
                fprintf(stderr, "error: internal colouring verification failed: %s\n", why.c_str());
                return 2;
            }
            if (!options.best_out_file.empty()) {
                lan::write_coloring_file(options.best_out_file, rr.colouring);
            }
            if (!options.stop_file.empty()) {
                lan::StopFile(options.stop_file, 0).signal_sat("fabsolver-sc");
            }
            if (!options.elite_dir.empty()) {
                lan::ElitePool ep(options.elite_dir, lan::graph_signature(raw_n, options.colours, raw_edges), raw_n,
                                  options.colours, 12, 15, 2);
                std::vector<uint8_t> raw_u8(static_cast<size_t>(raw_n));
                for (int v = 0; v < raw_n; v++)
                    raw_u8[static_cast<size_t>(v)] = static_cast<uint8_t>(rr.colouring[static_cast<size_t>(v)]);
                ep.maybe_publish(raw_u8.data(), 0, true);
            }
            std::string first_s(static_cast<size_t>(raw_n), '0');
            for (int v = 0; v < raw_n; v++)
                first_s[static_cast<size_t>(v)] = static_cast<char>('0' + rr.colouring[static_cast<size_t>(v)]);
            std::vector<std::pair<std::string, std::string>> harvested;
            std::unordered_set<std::string> hseen;
            hseen.insert(first_s);
            harvested.emplace_back("cdcl", first_s);
            std::atomic<uint64_t> total_c{rr.st.conflicts};
            std::atomic<uint64_t> total_d{rr.st.decisions};
            if (options.harvest > 1) {
                std::mutex hmu;
                std::atomic<bool> hdone{false};
                harvest_cdcl_blocking_lane(sc_g, options.colours, dimacs_lits, options.harvest, tlim, options.seed,
                                           sc_t0, hmu, harvested, hseen, hdone, total_c, total_d);
            }
            if (!write_harvest_jsonl(options.harvest_out_file, raw_n, options.colours, harvested))
                return 2;
            const double total_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - sc_t0).count();
            if (!write_telemetry_json(options.telemetry_json_file, "COLOURABLE", raw_n,
                                      static_cast<int>(raw_edges.size()), options.colours,
                                      total_d.load() + rr.dfs_nodes, total_c.load(), total_d.load(), 0ULL,
                                      static_cast<uint64_t>(harvested.size()), total_sec, rr.seconds))
                return 2;
            printf(
                "RESULT COLOURABLE n=%d m=%zu k=%d nodes=%llu seconds=%.3f threads=%d subproblems=1 busy=1.00 longest_job=%.3f\n",
                raw_n, raw_edges.size(), options.colours,
                static_cast<unsigned long long>(total_d.load() + rr.dfs_nodes), total_sec, rr.threads_used, rr.seconds);
            if (!options.quiet) {
                printf("COLOURING %s\n", first_s.c_str());
            }
            return 10;
        }
        if (rr.status == 20) {
            if (!options.lrat_file.empty() && options.check_lrat && !rr.lrat_ok) {
                fprintf(stderr, "error: LRAT self-check failed: %s\n", rr.lrat_msg.c_str());
                return 2;
            }
            if (!options.lrat_file.empty() && options.compact_lrat) {
                std::string cerr_msg;
                if (!fab_bridge::compact_lrat_in_place(argv[0], eff_cnf, options.lrat_file, cerr_msg)) {
                    fprintf(stderr, "error: --compact-lrat failed: %s\n", cerr_msg.c_str());
                    return 2;
                }
            }
            if (!options.lrat_file.empty() && !rr.lrat_msg.empty()) {
                fprintf(stderr, "LRAT %s\n", rr.lrat_msg.c_str());
            }
            if (!write_telemetry_json(options.telemetry_json_file, "NOT_COLOURABLE", raw_n,
                                      static_cast<int>(raw_edges.size()), options.colours,
                                      rr.st.decisions + rr.dfs_nodes, rr.st.conflicts, rr.st.decisions, 0ULL, 0ULL,
                                      rr.seconds, rr.seconds))
                return 2;
            printf(
                "RESULT NOT_COLOURABLE n=%d m=%zu k=%d nodes=%llu seconds=%.3f threads=%d subproblems=1 busy=1.00 longest_job=%.3f\n",
                raw_n, raw_edges.size(), options.colours, static_cast<unsigned long long>(rr.st.decisions), rr.seconds,
                rr.threads_used, rr.seconds);
            return 20;
        }
        const char *sc_status = rr.shard_unsat ? "SHARD_UNSAT" : "TIMEOUT";
        if (!write_telemetry_json(options.telemetry_json_file, sc_status, raw_n, static_cast<int>(raw_edges.size()),
                                  options.colours, rr.st.decisions + rr.dfs_nodes, rr.st.conflicts, rr.st.decisions,
                                  0ULL, 0ULL, rr.seconds, rr.seconds))
            return 2;
        printf(
            "RESULT %s n=%d m=%zu k=%d nodes=%llu seconds=%.3f threads=%d subproblems=%d busy=1.00 longest_job=%.3f\n",
            sc_status, raw_n, raw_edges.size(), options.colours,
            static_cast<unsigned long long>(rr.st.decisions + rr.dfs_nodes), rr.seconds, rr.threads_used,
            std::max(1, rr.assigned_cubes > 0 ? rr.assigned_cubes : rr.cnc_cubes), rr.seconds);
        return 0;
    }
#endif  // FABSOLVER_V7_BRIDGE

    if (raw_n > kMaxVertices || options.colours > kMaxColours) {
#ifndef FABSOLVER_NO_MODES
        if (!options.certificate_dir.empty() || !options.checkpoint_file.empty()) {
            fprintf(stderr, "--certificate and --checkpoint currently require n <= %d and k <= %d (got n=%d, k=%d)\n",
                    kMaxVertices, kMaxColours, raw_n, options.colours);
            return 2;
        }
#endif
        fab_big::BigGraph big_graph;
        const std::vector<std::pair<int, int>> big_raw_edges = raw_edges;
        fab_big::build_big_graph(raw_n, std::move(raw_edges), big_graph, options.seed);

        std::vector<int> colour_in(options.colours), colour_out(options.colours);
        for (int c = 0; c < options.colours; c++)
            colour_in[c] = c;
        if (options.seed != 0) {
            SplitMix64 random{options.seed ^ 0x5EEDC0105EEDC010ULL};
            colour_in = random_order(options.colours, random);
        }
        for (int c = 0; c < options.colours; c++)
            colour_out[colour_in[c]] = c;

        Shared shared;
        shared.start = std::chrono::steady_clock::now();
        shared.time_limit = options.time_limit;

        std::unique_ptr<fab_big::SearcherBig> root(new fab_big::SearcherBig(big_graph, options, shared));
        bool consistent = true;
        if (!fab_big::apply_literals_big(options.literal_file, big_graph, options.colours, colour_in, *root,
                                         consistent))
            return 2;
        if (consistent)
            consistent = root->propagate_all_singles();
        root->forget_undo_history();

        std::vector<std::vector<ColourSet>> open;
        std::vector<ColourSet> root_state;
        if (consistent) {
            root_state = root->snapshot();
            open.push_back(root_state);
        }

        size_t wanted = 1;
        bool use_racing = false;
        std::vector<int> init_col_raw;
        if (consistent && !options.init_col_file.empty() && !root_state.empty()) {
            if (!load_init_col_file(options.init_col_file, big_graph.vertex_count, options.colours,
                                    big_graph.internal_of, colour_in, root_state, big_graph.edges, shared,
                                    &init_col_raw))
                return 2;
        }
        LanRuntimeCoord big_coord(options, raw_n, big_raw_edges, big_graph.internal_of, colour_in, colour_out,
                                  root_state, shared);
        if (big_coord.check_initial_stop(static_cast<int>(big_raw_edges.size())))
            return 0;
        const int standalone_tabu =
            (options.hybrid_nodes == 0 && consistent && root->choose_vertex() >= 0 && !shared.found)
                ? effective_tabu_threads(options, big_graph.vertex_count)
                : 0;
        Options dfs_opts = options;
        if (standalone_tabu > 0) {
            dfs_opts.threads = std::max(1, options.threads - standalone_tabu);
            dfs_opts.tabu_threads = 0;
        }
        if (dfs_opts.split >= 0) {
            wanted = static_cast<size_t>(dfs_opts.split);
        } else if (options.shard.active()) {
            wanted = std::max<size_t>(256, options.shard.shard_total * 64);
        } else if (options.threads > 1) {
#ifdef FABSOLVER_HYBRID
            if (options.hybrid_nodes > 0) {
                int cl = 0, tl = 0, dl = 1;
                hybrid_lane_counts(options, cl, tl, dl, big_graph.vertex_count);
                const int eff_dl = dl + ((options.tabu_seconds > 0.0) ? tl : 0);
                wanted = (cl == 0 && eff_dl == 1) ? 1 : static_cast<size_t>(256) * eff_dl;
                use_racing = true;
            } else
#endif
            {
                const int split_thr = (standalone_tabu > 0 && options.tabu_seconds > 0.0 && !dfs_opts.steal)
                                          ? options.threads
                                          : dfs_opts.threads;
                wanted = (split_thr > 1) ? static_cast<size_t>(256) * split_thr : 1;
            }
        }
        const size_t memory_cap = std::max<size_t>(
            1, (static_cast<size_t>(2) << 30) / std::max<size_t>(1, static_cast<size_t>(big_graph.vertex_count)));
        if (wanted > memory_cap) {
            if (dfs_opts.split >= 0) {
                fprintf(stderr, "note: --split=%zu capped at %zu pieces (2 GB cut budget)\n", wanted, memory_cap);
            }
            wanted = memory_cap;
        }

        const double tabu_cap =
            (options.tabu_seconds > 0.0) ? std::min(shared.time_limit, options.tabu_seconds) : shared.time_limit;
        TabuHandoff handoff;
        big_coord.start_watcher(&handoff);
        std::vector<std::thread> tabu_pool;
        for (int t = 0; t < standalone_tabu; t++) {
            const uint64_t tseed = options.seed ^ (static_cast<uint64_t>(t + 1) * 0x9E3779B97F4A7C15ULL);
            tabu_pool.emplace_back([&, t, tseed, tabu_cap]() {
                TabuElitePool *lane_pool = (standalone_tabu >= 2 && !options.init_col_file.empty() && ((t & 1) == 1))
                                               ? nullptr
                                               : &shared.tabu_elites;
                run_tabu_racer(big_graph.vertex_count, options.colours, big_graph.edges, root_state, shared, tseed,
                               tabu_cap, true, nullptr, options.local, t, lane_pool, effective_gls_decay(options),
                               &shared.aux_stop);
                if (shared.stop.load(std::memory_order_acquire))
                    return;
                const double t_done = shared.seconds();
                double p_start = 0.0;
                {
                    std::unique_lock<std::mutex> lock(handoff.mu);
                    handoff.cv.wait(lock, [&]() {
                        return handoff.ready || shared.stop.load(std::memory_order_acquire);
                    });
                    if (!handoff.join_dfs || shared.stop.load(std::memory_order_acquire))
                        return;
                    handoff.in_dfs++;
                    handoff.transitioned++;
                    p_start = handoff.pool_start;
                }
                std::unique_ptr<fab_big::SearcherBig> searcher(new fab_big::SearcherBig(big_graph, dfs_opts, shared));
                double w_busy = std::max(0.0, t_done - p_start);
                double w_longest = 0.0;
                const auto &hjobs = *handoff.jobs;
                const auto *horder = handoff.order;
                const size_t total_hjobs = horder ? horder->size() : hjobs.size();
                for (;;) {
                    const size_t turn = handoff.next_job->fetch_add(1);
                    if (turn >= total_hjobs)
                        break;
                    const size_t job = horder ? (*horder)[turn] : turn;
                    if (shared.stop.load(std::memory_order_acquire)) {
                        shared.dfs_aborted.store(true, std::memory_order_release);
                        break;
                    }
                    const double j0 = shared.seconds();
                    searcher->load(hjobs[job]);
                    const bool found = searcher->solve();
                    const double dt = shared.seconds() - j0;
                    w_busy += dt;
                    if (dt > w_longest)
                        w_longest = dt;
                    if (found) {
                        shared.dfs_found_colouring.store(true, std::memory_order_release);
                        std::lock_guard<std::mutex> lock(shared.colouring_mutex);
                        if (!shared.found) {
                            shared.colouring = searcher->snapshot();
                            shared.found = true;
                            shared.found_atomic.store(true, std::memory_order_relaxed);
                        }
                        shared.stop.store(true, std::memory_order_release);
                    } else if (shared.stop.load(std::memory_order_acquire)
                               || shared.timed_out.load(std::memory_order_acquire)) {
                        shared.dfs_aborted.store(true, std::memory_order_release);
                    } else {
                        handoff.completed_jobs->fetch_add(1, std::memory_order_acq_rel);
                    }
                }
                shared.nodes += searcher->nodes();
                {
                    std::lock_guard<std::mutex> lock(shared.colouring_mutex);
                    shared.busy_seconds += w_busy;
                    if (w_longest > shared.longest_job)
                        shared.longest_job = w_longest;
                }
                {
                    std::lock_guard<std::mutex> lock(handoff.mu);
                    handoff.in_dfs--;
                }
                handoff.cv.notify_all();
            });
        }

        uint64_t split_nodes = 0;
        bool colourable = fab_big::split_tree_big(*root, wanted, open, split_nodes, shared);
        const size_t subproblems = open.size();
        if (consistent && !colourable && open.empty() && !shared.dfs_aborted.load(std::memory_order_acquire)
            && !shared.timed_out.load(std::memory_order_acquire)) {
            shared.closed_all_jobs.store(true, std::memory_order_release);
#ifdef FABSOLVER_HYBRID
            if (options.hybrid_nodes > 0)
                shared.closed_dfs.fetch_add(1, std::memory_order_relaxed);
#endif
        }
#ifdef FABSOLVER_V7_BRIDGE
        // Use bounded CDCL for large sparse graphs in automatic mode.
        // Strict thread cap: only spawn auxiliary CDCL lane when dfs_opts.threads >= 2, and deduct 1 DFS thread.
        const bool run_sparse_auto_cdcl =
            consistent && !colourable && !open.empty() && options.hybrid_nodes == 0 && dfs_opts.threads >= 2
            && options.colours >= 4 && options.colours <= sc::kMaxColours
            && (options.engine == EngineMode::Race
                || (options.engine == EngineMode::Auto && !has_v6_mode
                    && ((raw_n >= 1200
                         && static_cast<uint64_t>(big_raw_edges.size()) * 2ULL < static_cast<uint64_t>(raw_n) * 16ULL)
                        || raw_n >= 2000)));
        fab_bridge::CoopResult sparse_coop;
        std::thread sparse_cdcl_thread;
        if (run_sparse_auto_cdcl) {
            dfs_opts.threads = std::max(1, dfs_opts.threads - 1);
            const sc::Graph sc_big_g = fab_bridge::build_sc_graph(raw_n, big_raw_edges);
            std::vector<int> big_dimacs_lits;
            if (!options.literal_file.empty()) {
                std::string lerr;
                sc::read_lits(options.literal_file, raw_n, options.colours, big_dimacs_lits, lerr);
            }
            const double tlim = (shared.time_limit < 1e17) ? shared.time_limit : 0.0;
            const bool sym_flag = options.sym || options.literal_file.empty();
            sparse_cdcl_thread = std::thread(
                [sc_big_g, big_dimacs_lits, tlim, sym_flag, &init_col_raw, &options, &shared, &sparse_coop]() {
                    std::vector<sc::Mask> empty_dom;
                    fab_bridge::run_cdcl_and_kempe_lanes(sc_big_g, options.colours, big_dimacs_lits, empty_dom, 1, 0,
                                                         tlim, options.seed, sym_flag, shared.stop, sparse_coop,
                                                         &shared.aux_stop, init_col_raw);
                    shared.cdcl_conflicts.fetch_add(sparse_coop.total_cdcl_conflicts.load(std::memory_order_relaxed),
                                                    std::memory_order_relaxed);
                    shared.cdcl_decisions.fetch_add(sparse_coop.total_cdcl_decisions.load(std::memory_order_relaxed),
                                                    std::memory_order_relaxed);
                });
        }
        fab_bridge::CoopResult gpu_big_coop;
        std::string gpu_big_note;
        std::thread gpu_big_thread;
        if (options.gpu_racer && !options.no_gpu && consistent && !colourable && !open.empty()
            && options.colours <= sc::kMaxColours) {
            const std::string self_exe = argv[0] ? std::string(argv[0]) : std::string();
            const std::string gpath = argv[1] ? std::string(argv[1]) : std::string();
            const double tlim = (shared.time_limit < 1e17) ? shared.time_limit : 0.0;
            const fab_bridge::GpuSiblingOptions big_gopts = big_coord.gpu_sibling_opts();
            gpu_big_thread = std::thread(
                [self_exe, gpath, tlim, raw_n, big_gopts, &options, &shared, &gpu_big_coop, &gpu_big_note]() {
                    fab_bridge::run_gpu_racer_sibling(self_exe, gpath, options.colours, options.literal_file, tlim,
                                                      options.seed, options.priority, options.gpu_walkers, raw_n,
                                                      shared.stop, gpu_big_coop, gpu_big_note, big_gopts);
                    if (gpu_big_coop.status.load(std::memory_order_acquire) != 0) {
                        shared.aux_tier1_stop.store(true, std::memory_order_release);
                        shared.aux_stop.store(true, std::memory_order_release);
                    }
                });
        }
#endif
        if (!colourable && !open.empty() && !shared.stop.load(std::memory_order_acquire)) {
#ifdef FABSOLVER_HYBRID
            if (use_racing)
                fab_big::run_workers_big_hybrid_racing(big_graph, options, shared, root_state, open);
            else if (options.hybrid_nodes > 0)
                fab_big::run_workers_big_hybrid(big_graph, options, shared, root_state, open);
            else
#elif defined(FABSOLVER_V7_BRIDGE)
            if (options.hybrid_nodes > 0) {
                const sc::Graph raw_graph = fab_bridge::build_sc_graph(raw_n, big_raw_edges);
                std::vector<int> pins;
                std::string error;
                if (!options.literal_file.empty() && !sc::read_lits(options.literal_file, raw_n, options.colours, pins, error)) {
                    fprintf(stderr, "error: %s\n", error.c_str());
                    shared.dfs_aborted.store(true);
                } else {
                    run_workers_v7_inprocess_hybrid(big_graph, raw_graph, pins, colour_in, colour_out, init_col_raw,
                                                    options, shared, open);
                }
            } else
#endif
            {
                if (dfs_opts.steal && !dfs_opts.cbj) {
                    {
                        std::lock_guard<std::mutex> lock(handoff.mu);
                        handoff.ready = true;
                        handoff.join_dfs = false;
                    }
                    handoff.cv.notify_all();
                }
                const bool use_steal = dfs_opts.steal && !dfs_opts.cbj;
                fab_big::run_workers_big(big_graph, dfs_opts, shared, open, use_steal,
                                         (standalone_tabu > 0 && !use_steal) ? &handoff : nullptr);
            }
        } else if (!colourable && !open.empty() && shared.stop.load(std::memory_order_acquire)) {
            shared.dfs_aborted.store(true, std::memory_order_release);
        }
#ifdef FABSOLVER_V7_BRIDGE
        if (sparse_cdcl_thread.joinable()) {
            shared.stop.store(true, std::memory_order_release);
            shared.aux_stop.store(true, std::memory_order_release);
            sparse_cdcl_thread.join();
            const int cstat = sparse_coop.status.load(std::memory_order_acquire);
            if (cstat == 10 && !shared.found && static_cast<int>(sparse_coop.colouring.size()) == raw_n) {
                std::vector<ColourSet> internal_col(static_cast<size_t>(raw_n), 0);
                for (int rv = 0; rv < raw_n; rv++) {
                    const int iv = big_graph.internal_of.empty() ? rv : big_graph.internal_of[rv];
                    internal_col[static_cast<size_t>(iv)] =
                        static_cast<ColourSet>(1u << colour_in[sparse_coop.colouring[static_cast<size_t>(rv)]]);
                }
                std::lock_guard<std::mutex> lk(shared.colouring_mutex);
                if (!shared.found) {
                    shared.colouring = std::move(internal_col);
                    shared.found = true;
                    shared.found_atomic.store(true, std::memory_order_relaxed);
                }
            } else if (cstat == 20 && !shared.found) {
                shared.closed_all_jobs.store(true, std::memory_order_release);
                shared.dfs_aborted.store(false, std::memory_order_release);
                shared.timed_out.store(false, std::memory_order_release);
            }
        }
        if (gpu_big_thread.joinable()) {
            shared.stop.store(true, std::memory_order_release);
            shared.aux_stop.store(true, std::memory_order_release);
            gpu_big_thread.join();
            if (!gpu_big_note.empty()) {
                fprintf(stderr, "note: %s\n", gpu_big_note.c_str());
            }
            const int gstat = gpu_big_coop.status.load(std::memory_order_acquire);
            if (gstat == 10 && !shared.found && static_cast<int>(gpu_big_coop.colouring.size()) == raw_n) {
                std::vector<ColourSet> internal_col(static_cast<size_t>(raw_n), 0);
                for (int rv = 0; rv < raw_n; rv++) {
                    const int iv = big_graph.internal_of.empty() ? rv : big_graph.internal_of[rv];
                    internal_col[static_cast<size_t>(iv)] =
                        static_cast<ColourSet>(1u << colour_in[gpu_big_coop.colouring[static_cast<size_t>(rv)]]);
                }
                if (fab_big::colouring_is_proper_big(big_graph, internal_col, options.colours)) {
                    std::lock_guard<std::mutex> lk(shared.colouring_mutex);
                    if (!shared.found) {
                        shared.colouring = std::move(internal_col);
                        shared.found = true;
                        shared.found_atomic.store(true, std::memory_order_relaxed);
                    }
                }
            } else if (gstat == 20 && !shared.found) {
                shared.closed_all_jobs.store(true, std::memory_order_release);
                shared.dfs_aborted.store(false, std::memory_order_release);
                shared.timed_out.store(false, std::memory_order_release);
            }
        }
#endif
        if (!tabu_pool.empty()) {
            {
                std::lock_guard<std::mutex> lock(handoff.mu);
                handoff.ready = true;
                handoff.join_dfs = false;
            }
            handoff.cv.notify_all();
            shared.stop.store(true, std::memory_order_release);
            for (auto &th : tabu_pool)
                th.join();
        }
        big_coord.stop_watcher();
        if (check_tabu_dfs_contradiction(consistent, shared))
            return 3;
        colourable = colourable || shared.found;
        (void)use_racing;
        double busy = 1.0;
        const int denom_threads = (shared.busy_threads > 0) ? shared.busy_threads : std::max(1, options.threads);
        if (shared.pool_seconds > 0)
            busy = shared.busy_seconds / (shared.pool_seconds * denom_threads);
        if (busy < 0.0)
            busy = 0.0;
        if (busy > 1.0)
            busy = 1.0;
        const double seconds = shared.seconds();
        const unsigned long long nodes = shared.nodes.load() + split_nodes;
        const int n = big_graph.vertex_count;
        const int m = static_cast<int>(big_graph.edges.size());
#ifdef FABSOLVER_HYBRID
        if (options.hybrid_nodes > 0) {
            fprintf(
                stderr,
                "HYBRID budget=%llu closed_dfs=%llu closed_cdcl=%llu cdcl_calls=%llu pass2_calls=%llu probe_sat=%llu\n",
                static_cast<unsigned long long>(options.hybrid_nodes),
                static_cast<unsigned long long>(shared.closed_dfs.load()),
                static_cast<unsigned long long>(shared.closed_cdcl.load()),
                static_cast<unsigned long long>(shared.cdcl_calls.load()),
                static_cast<unsigned long long>(shared.pass2_calls.load()),
                static_cast<unsigned long long>(shared.probe_sat.load()));
        }
#endif
        if (colourable) {
            if (!fab_big::colouring_is_proper_big(big_graph, shared.colouring, options.colours))
                return 2;
            std::vector<std::pair<std::string, std::string>> harvested;
            std::unordered_set<std::string> hseen;
            const std::string first_s = format_colouring_string(n, big_graph.internal_of, shared.colouring, colour_out);
            hseen.insert(first_s);
            harvested.emplace_back("primary", first_s);
            if (options.harvest > 1 && !root_state.empty()) {
                std::mutex hmu;
                std::atomic<bool> hdone{false};
                std::atomic<int> next_round{1};
                const int hthreads = std::max(1, options.threads);
                const int max_rounds = options.harvest * 16;
                std::vector<std::thread> hpool;
                for (int tw = 0; tw < hthreads; tw++) {
                    hpool.emplace_back([&]() {
                        while (!hdone.load(std::memory_order_acquire) && shared.seconds() < shared.time_limit
                               && g_interrupt == 0) {
                            const int round = next_round.fetch_add(1);
                            if (round > max_rounds)
                                break;
                            std::vector<ColourSet> cand_col;
                            const double rem = std::max(0.05, shared.time_limit - shared.seconds());
                            const double rcap = shared.seconds() + std::min(rem, 2.5);
                            const LocalMode rmode = (round % 3 == 0)   ? LocalMode::Tabu
                                                    : (round % 3 == 1) ? LocalMode::Dls
                                                                       : LocalMode::Mix62;
                            const uint64_t rseed =
                                options.seed ^ (static_cast<uint64_t>(round + 31) * 0x9E3779B97F4A7C15ULL);
                            Shared hsh;
                            hsh.start = shared.start;
                            hsh.time_limit = shared.time_limit;
                            const bool found = run_tabu_racer(
                                big_graph.vertex_count, options.colours, big_graph.edges, root_state, hsh,
                                rseed, rcap, false, &cand_col, rmode, round, nullptr,
                                effective_gls_decay(options), &hdone);
                            shared.local_flips.fetch_add(hsh.local_flips.load(std::memory_order_relaxed),
                                                         std::memory_order_relaxed);
                            if (!found || !fab_big::colouring_is_proper_big(big_graph, cand_col, options.colours))
                                continue;
                            const std::string cs =
                                format_colouring_string(n, big_graph.internal_of, cand_col, colour_out);
                            std::lock_guard<std::mutex> lk(hmu);
                            if (static_cast<int>(harvested.size()) >= options.harvest
                                || !hseen.insert(cs).second)
                                continue;
                            harvested.emplace_back(rmode == LocalMode::Dls ? "dls" : "mix62", cs);
                            if (static_cast<int>(harvested.size()) >= options.harvest)
                                hdone.store(true, std::memory_order_release);
                        }
                    });
                }
                for (auto &th : hpool)
                    th.join();
            }
            shared.witness_count.store(static_cast<uint64_t>(harvested.size()), std::memory_order_relaxed);
            if (!write_harvest_jsonl(options.harvest_out_file, n, options.colours, harvested))
                return 2;
            const size_t closed_done = (options.shard.active() ? shared.shard_assigned_jobs : subproblems);
            big_coord.publish_sat(shared.colouring, subproblems, closed_done);
            const double final_sec = shared.seconds();
            if (!write_telemetry_json(options.telemetry_json_file, "COLOURABLE", n, m, options.colours, nodes,
                                      shared.cdcl_conflicts.load(), shared.cdcl_decisions.load(),
                                      shared.local_flips.load(), shared.witness_count.load(), final_sec,
                                      shared.longest_job))
                return 2;
#ifdef FABSOLVER_HYBRID
            if (options.hybrid_nodes > 0) {
                printf(
                    "RESULT COLOURABLE n=%d m=%d k=%d nodes=%llu seconds=%.3f threads=%d subproblems=%zu busy=%.2f longest_job=%.3f closed_dfs=%llu closed_cdcl=%llu cdcl_calls=%llu probe_sat=%llu\n",
                    n, m, options.colours, nodes, final_sec, options.threads, subproblems, busy, shared.longest_job,
                    static_cast<unsigned long long>(shared.closed_dfs.load()),
                    static_cast<unsigned long long>(shared.closed_cdcl.load()),
                    static_cast<unsigned long long>(shared.cdcl_calls.load()),
                    static_cast<unsigned long long>(shared.probe_sat.load()));
            } else
#endif
                printf(
                    "RESULT COLOURABLE n=%d m=%d k=%d nodes=%llu seconds=%.3f threads=%d subproblems=%zu busy=%.2f longest_job=%.3f\n",
                    n, m, options.colours, nodes, final_sec, options.threads, subproblems, busy, shared.longest_job);
            if (!options.quiet) {
                printf("COLOURING %s\n", first_s.c_str());
            }
            return 10;
        }
        bool proved_unsat = !consistent || shared.closed_all_jobs.load(std::memory_order_acquire);
#ifdef FABSOLVER_HYBRID
        if (options.hybrid_nodes > 0) {
            proved_unsat = proved_unsat || shared.whole_cdcl_unsat.load(std::memory_order_acquire);
        }
#endif
        const bool timed_out_flag = shared.timed_out.load(std::memory_order_acquire);
        const bool dfs_aborted_flag = shared.dfs_aborted.load(std::memory_order_acquire);
        const bool fail_closed = !timed_out_flag && (!proved_unsat || (options.hybrid_nodes == 0 && dfs_aborted_flag));
        if (fail_closed) {
            fprintf(
                stderr,
                "note: search stopped before closing all subproblems (dfs_aborted=%d closed_all_jobs=%d); reporting TIMEOUT (fail-closed)\n",
                dfs_aborted_flag ? 1 : 0, shared.closed_all_jobs.load(std::memory_order_acquire) ? 1 : 0);
        }
        const bool timed_out =
            timed_out_flag || fail_closed || shared.stopped_by_stopfile.load(std::memory_order_acquire);
        const bool shard_unsat_only = !timed_out && options.shard.active()
                                      && !shared.global_unsat_proved.load(std::memory_order_acquire) && consistent;
        const char *big_st = timed_out ? "TIMEOUT" : (shard_unsat_only ? "SHARD_UNSAT" : "NOT_COLOURABLE");
        const size_t big_closed =
            (timed_out ? 0ULL : (options.shard.active() ? shared.shard_assigned_jobs : subproblems));
        big_coord.publish_timeout_or_shard_unsat(big_st, timed_out, subproblems, big_closed);
        if (!write_telemetry_json(options.telemetry_json_file, big_st, n, m, options.colours, nodes,
                                  shared.cdcl_conflicts.load(), shared.cdcl_decisions.load(), shared.local_flips.load(),
                                  0ULL, seconds, shared.longest_job))
            return 2;
#ifdef FABSOLVER_HYBRID
        if (options.hybrid_nodes > 0) {
            printf(
                "RESULT %s n=%d m=%d k=%d nodes=%llu seconds=%.3f threads=%d subproblems=%zu busy=%.2f longest_job=%.3f closed_dfs=%llu closed_cdcl=%llu cdcl_calls=%llu probe_sat=%llu\n",
                big_st, n, m, options.colours, nodes, seconds, options.threads, subproblems, busy, shared.longest_job,
                static_cast<unsigned long long>(shared.closed_dfs.load()),
                static_cast<unsigned long long>(shared.closed_cdcl.load()),
                static_cast<unsigned long long>(shared.cdcl_calls.load()),
                static_cast<unsigned long long>(shared.probe_sat.load()));
        } else
#endif
            printf(
                "RESULT %s n=%d m=%d k=%d nodes=%llu seconds=%.3f threads=%d subproblems=%zu busy=%.2f longest_job=%.3f\n",
                big_st, n, m, options.colours, nodes, seconds, options.threads, subproblems, busy, shared.longest_job);
        return (timed_out || shard_unsat_only) ? 0 : 20;
    }

    const std::vector<std::pair<int, int>> sm_raw_edges = raw_edges;
#ifdef FABSOLVER_V7_BRIDGE
    const std::vector<std::pair<int, int>> &sc_raw_edges = sm_raw_edges;
#endif
    Graph graph;
    if (!build_small_graph(raw_n, std::move(raw_edges), graph, options.seed))
        return 2;

#ifndef FABSOLVER_NO_MODES
    // Dispatch optional modes before the default search.
    if (!options.certificate_dir.empty())
        return run_certificate(graph, options);
    if (!options.checkpoint_file.empty())
        return run_interruptible(graph, options);
#endif

    // With --seed the colours are renumbered too: colour c of the input is colour colour_in[c] inside.
    std::vector<int> colour_in(options.colours), colour_out(options.colours);
    for (int c = 0; c < options.colours; c++)
        colour_in[c] = c;
    if (options.seed != 0) {
        SplitMix64 random{options.seed ^ 0x5EEDC0105EEDC010ULL};
        colour_in = random_order(options.colours, random);
    }
    for (int c = 0; c < options.colours; c++)
        colour_out[colour_in[c]] = c;

    Shared shared;
    shared.start = std::chrono::steady_clock::now();
    shared.time_limit = options.time_limit;

    // The root state: all colours everywhere, then the literals, then their consequences.
    std::unique_ptr<Searcher> root(new Searcher(graph, options, shared));
    bool consistent = true;
    if (!apply_literals(options.literal_file, graph, options.colours, colour_in, *root, consistent))
        return 2;
    if (consistent)
        consistent = root->propagate_all_singles();
    root->forget_undo_history();

#ifdef FABSOLVER_V7_BRIDGE
    sc::Graph sc_g;
    std::vector<int> sc_dimacs_lits;
    std::vector<sc::Mask> sc_root_dom;
    const bool need_sc_graph =
        (options.avx2 != Avx2Mode::Off && raw_n <= sc::kDenseLimit && options.colours <= sc::kMaxColours)
        || options.hybrid_nodes > 0 || options.engine == EngineMode::Race;
    if (consistent && need_sc_graph && options.colours <= sc::kMaxColours) {
        sc_g = fab_bridge::build_sc_graph(raw_n, sc_raw_edges);
        if (!options.literal_file.empty()) {
            std::string lerr;
            sc::read_lits(options.literal_file, raw_n, options.colours, sc_dimacs_lits, lerr);
        }
        const auto pre_snap = root->snapshot();
        sc_root_dom.assign(static_cast<size_t>(raw_n), 0);
        for (int rv = 0; rv < raw_n; rv++) {
            const int iv = graph.internal_of.empty() ? rv : graph.internal_of[rv];
            const ColourSet cs = pre_snap[static_cast<size_t>(iv)];
            sc::Mask m = 0;
            for (int ci = 0; ci < options.colours; ci++) {
                if ((cs >> ci) & 1u)
                    m = static_cast<sc::Mask>(m | (1u << colour_out[ci]));
            }
            sc_root_dom[static_cast<size_t>(rv)] = m;
        }
        if (options.avx2 != Avx2Mode::Off && raw_n <= sc::kDenseLimit) {
            if (!fab_bridge::avx2_propagate_domains(sc_g, options.colours, sc_root_dom, options.pairs)) {
                consistent = false;
            } else {
                std::vector<ColourSet> tightened = pre_snap;
                for (int rv = 0; rv < raw_n; rv++) {
                    const int iv = graph.internal_of.empty() ? rv : graph.internal_of[rv];
                    ColourSet cs = 0;
                    for (int rc = 0; rc < options.colours; rc++) {
                        if ((sc_root_dom[static_cast<size_t>(rv)] >> rc) & 1u)
                            cs = static_cast<ColourSet>(cs | (1u << colour_in[rc]));
                    }
                    tightened[static_cast<size_t>(iv)] = cs;
                }
                root->load(tightened);
                consistent = root->propagate_all_singles();
                root->forget_undo_history();
            }
        }
    }
#endif  // FABSOLVER_V7_BRIDGE

    // Cut the tree, then let the workers finish the pieces.
    std::vector<std::vector<ColourSet>> open;
    std::vector<ColourSet> root_state;
    if (consistent) {
        root_state = root->snapshot();
        open.push_back(root_state);
    }

    size_t wanted = 1;
    bool use_racing = false;
    std::vector<int> init_col_raw;
    if (consistent && !options.init_col_file.empty() && !root_state.empty()) {
        if (!load_init_col_file(options.init_col_file, graph.vertex_count, options.colours, graph.internal_of,
                                colour_in, root_state, graph.edges, shared, &init_col_raw))
            return 2;
    }
    LanRuntimeCoord sm_coord(options, raw_n, sm_raw_edges, graph.internal_of, colour_in, colour_out, root_state,
                             shared);
    if (sm_coord.check_initial_stop(static_cast<int>(sm_raw_edges.size())))
        return 0;
#ifdef FABSOLVER_V7_BRIDGE
    const bool suppress_auto_tabu_for_race =
        (options.engine == EngineMode::Race && options.tabu_threads < 0 && options.colours <= sc::kMaxColours);
#else
    const bool suppress_auto_tabu_for_race = false;
#endif
    const int standalone_tabu = (!suppress_auto_tabu_for_race && options.hybrid_nodes == 0 && consistent
                                 && root->choose_vertex() >= 0 && !shared.found)
                                    ? effective_tabu_threads(options, graph.vertex_count)
                                    : 0;
    Options dfs_opts = options;
    if (standalone_tabu > 0) {
        dfs_opts.threads = std::max(1, options.threads - standalone_tabu);
        dfs_opts.tabu_threads = 0;
    }
    if (dfs_opts.split >= 0) {
        wanted = static_cast<size_t>(dfs_opts.split);
    } else if (options.shard.active()) {
        wanted = std::max<size_t>(256, options.shard.shard_total * 64);
    } else if (options.threads > 1) {
#ifdef FABSOLVER_HYBRID
        if (options.hybrid_nodes > 0) {
            int cl = 0, tl = 0, dl = 1;
            hybrid_lane_counts(options, cl, tl, dl, graph.vertex_count);
            const int eff_dl = dl + ((options.tabu_seconds > 0.0) ? tl : 0);
            wanted = (cl == 0 && eff_dl == 1) ? 1 : static_cast<size_t>(256) * eff_dl;
            use_racing = true;
        } else
#endif
        {
            const int split_thr = ((standalone_tabu > 0 && options.tabu_seconds > 0.0 && !dfs_opts.steal)
                                   || (suppress_auto_tabu_for_race && !dfs_opts.steal))
                                      ? options.threads
                                      : dfs_opts.threads;
            wanted = (split_thr > 1) ? static_cast<size_t>(256) * split_thr : 1;
        }
    }
    const size_t memory_cap = std::max<size_t>(1, (static_cast<size_t>(2) << 30)
                                                      / std::max<size_t>(1, static_cast<size_t>(graph.vertex_count)));
    if (wanted > memory_cap) {
        if (dfs_opts.split >= 0) {
            fprintf(stderr, "note: --split=%zu capped at %zu pieces (2 GB cut budget)\n", wanted, memory_cap);
        }
        wanted = memory_cap;
    }

    const double tabu_cap =
        (options.tabu_seconds > 0.0) ? std::min(shared.time_limit, options.tabu_seconds) : shared.time_limit;
    TabuHandoff handoff;
    sm_coord.start_watcher(&handoff);
    std::vector<std::thread> tabu_pool;
    for (int t = 0; t < standalone_tabu; t++) {
        const uint64_t tseed = options.seed ^ (static_cast<uint64_t>(t + 1) * 0x9E3779B97F4A7C15ULL);
        tabu_pool.emplace_back([&, t, tseed, tabu_cap]() {
            TabuElitePool *lane_pool = (standalone_tabu >= 2 && !options.init_col_file.empty() && ((t & 1) == 1))
                                           ? nullptr
                                           : &shared.tabu_elites;
            run_tabu_racer(graph.vertex_count, options.colours, graph.edges, root_state, shared, tseed, tabu_cap, true,
                           nullptr, options.local, t, lane_pool, effective_gls_decay(options), &shared.aux_stop);
            if (shared.stop.load(std::memory_order_acquire))
                return;
            const double t_done = shared.seconds();
            run_handoff_dfs_worker(graph, dfs_opts, shared, handoff, t_done);
        });
    }

    uint64_t split_nodes = 0;
    bool colourable = split_tree(*root, wanted, open, split_nodes, shared);
    const size_t subproblems = open.size();
    if (consistent && !colourable && open.empty() && !shared.dfs_aborted.load(std::memory_order_acquire)
        && !shared.timed_out.load(std::memory_order_acquire)) {
        shared.closed_all_jobs.store(true, std::memory_order_release);
#ifdef FABSOLVER_HYBRID
        if (options.hybrid_nodes > 0)
            shared.closed_dfs.fetch_add(1, std::memory_order_relaxed);
#endif
    }

#ifdef FABSOLVER_V7_BRIDGE
    // Automatic mode uses DFS alone for k <= 4.
    // on --engine=race, strictly partition options.threads across DFS + CDCL + Kempe + DLS (<= options.threads concurrent).
    const bool run_coop_race = consistent && !colourable && !open.empty() && options.hybrid_nodes == 0
                               && options.colours <= sc::kMaxColours && options.engine == EngineMode::Race;
    fab_bridge::CoopResult coop_res;
    std::thread coop_thread;
    std::thread race_dls_thread;
    bool race_dls_active = false;
    bool coop_active = false;
    if (run_coop_race) {
        if (!options.rule_explicit)
            dfs_opts.rule = BranchRule::DomWdeg;
        const int avail = std::max(1, options.threads - standalone_tabu);
        const bool want_dls = (standalone_tabu == 0 && !root_state.empty());
        int n_cdcl = 0;
        int n_kempe = 0;
        int n_dls = 0;
        if (avail == 1) {
            // 1T: sequential 2.0s DLS pre-probe on main thread (0 extra threads), then 1T DFS.
            if (want_dls && !shared.stop.load(std::memory_order_acquire)) {
                const double now = shared.seconds();
                if (now < shared.time_limit) {
                    const double probe_cap = std::min(shared.time_limit, now + 2.0);
                    const LocalMode rmode = options.local_explicit ? options.local : LocalMode::Dls;
                    const uint64_t rseed = options.seed ^ 0xA0761D6478BD642FULL;
                    run_tabu_racer(graph.vertex_count, options.colours, graph.edges, root_state, shared, rseed,
                                   probe_cap, true, nullptr, rmode, 0, &shared.tabu_elites,
                                   effective_gls_decay(options), &shared.aux_stop);
                    if (shared.found)
                        colourable = true;
                }
            }
            dfs_opts.threads = 1;
        } else if (avail == 2) {
            n_dls = want_dls ? 1 : 0;
            n_cdcl = want_dls ? 0 : 1;
            dfs_opts.threads = std::max(1, avail - n_cdcl - n_kempe - n_dls);
        } else if (avail == 3) {
            n_cdcl = 1;
            n_kempe = want_dls ? 0 : 1;
            n_dls = want_dls ? 1 : 0;
            dfs_opts.threads = std::max(1, avail - n_cdcl - n_kempe - n_dls);
        } else if (avail <= 5) {
            // Reserve at least two DFS threads on a four- or five-thread search.
            n_dls = want_dls ? 1 : 0;
            n_cdcl = 1;
            n_kempe = 0;
            dfs_opts.threads = std::max(1, avail - n_cdcl - n_kempe - n_dls);
        } else if (avail <= 7) {
            n_dls = want_dls ? 1 : 0;
            n_cdcl = 1;
            n_kempe = want_dls ? 0 : 1;
            dfs_opts.threads = std::max(1, avail - n_cdcl - n_kempe - n_dls);
        } else {
            // avail >= 8: keep >= 6/8 (75%+) threads on DFS from t=0.
            n_dls = want_dls ? 1 : 0;
            n_cdcl = 1;
            n_kempe = (avail >= 10 && !want_dls) ? 1 : 0;
            dfs_opts.threads = std::max(1, avail - n_cdcl - n_kempe - n_dls);
        }
        if (!colourable && (n_cdcl > 0 || n_kempe > 0)) {
            coop_active = true;
            // Start the extra workers with a short local search. After the
            // CDCL or Kempe step they join the remaining DFS work.
            const double tlim_tier1 = (shared.time_limit < 1e17) ? std::min(shared.time_limit, 60.0) : 60.0;
            const bool sym_flag = options.sym || options.literal_file.empty();
            const uint64_t bseed = options.seed ^ 0xBF58476D1CE4E5B9ULL;
            coop_thread = std::thread([&, n_cdcl, n_kempe, tlim_tier1, sym_flag, bseed]() {
                if (options.race_tabu_burst > 0.0 && !root_state.empty() && !shared.stop.load(std::memory_order_acquire)
                    && !shared.aux_tier1_stop.load(std::memory_order_acquire)) {
                    const double now = shared.seconds();
                    const double burst_cap = std::min(tlim_tier1, now + options.race_tabu_burst);
                    if (burst_cap > now + 0.02) {
                        const LocalMode bmode = options.local_explicit ? options.local : LocalMode::Mix;
                        run_tabu_racer(graph.vertex_count, options.colours, graph.edges, root_state, shared, bseed,
                                       burst_cap, true, nullptr, bmode, 1, &shared.tabu_elites,
                                       effective_gls_decay(options), &shared.aux_tier1_stop);
                    }
                }
                const double cdcl_rem = tlim_tier1 - shared.seconds();
                if (cdcl_rem > 0.05 && !shared.stop.load(std::memory_order_acquire)
                    && !shared.aux_tier1_stop.load(std::memory_order_acquire)) {
                    fab_bridge::run_cdcl_and_kempe_lanes(sc_g, options.colours, sc_dimacs_lits, sc_root_dom, n_cdcl,
                                                         n_kempe, cdcl_rem, options.seed, sym_flag, shared.stop,
                                                         coop_res, &shared.aux_tier1_stop, init_col_raw);
                    shared.cdcl_conflicts.fetch_add(coop_res.total_cdcl_conflicts.load(std::memory_order_relaxed),
                                                    std::memory_order_relaxed);
                    shared.cdcl_decisions.fetch_add(coop_res.total_cdcl_decisions.load(std::memory_order_relaxed),
                                                    std::memory_order_relaxed);
                    shared.local_flips.fetch_add(coop_res.total_kempe_moves.load(std::memory_order_relaxed),
                                                 std::memory_order_relaxed);
                }
                if (shared.stop.load(std::memory_order_acquire))
                    return;
                // Reuse the worker for any unfinished DFS subproblems.
                const double t_done = shared.seconds();
                run_handoff_dfs_worker(graph, dfs_opts, shared, handoff, t_done);
            });
        }
        if (!colourable && n_dls > 0) {
            race_dls_active = true;
            const uint64_t rseed = options.seed ^ 0xA0761D6478BD642FULL;
            race_dls_thread = std::thread([&, rseed]() {
                // Run the selected local search for at most five minutes, or until
                // aux_stop is set. Then join the DFS workers if the search is still open.
                const double local_wall_cap = std::min(shared.time_limit, 300.0);
                const LocalMode rmode = options.local_explicit ? options.local : LocalMode::Mix;
                run_tabu_racer(graph.vertex_count, options.colours, graph.edges, root_state, shared, rseed,
                               local_wall_cap, true, nullptr, rmode, 0, &shared.tabu_elites,
                               effective_gls_decay(options), &shared.aux_stop);
                if (shared.stop.load(std::memory_order_acquire))
                    return;
                const double t_done = shared.seconds();
                run_handoff_dfs_worker(graph, dfs_opts, shared, handoff, t_done);
            });
        }
    }
    fab_bridge::CoopResult gpu_coop;
    std::string gpu_note;
    std::thread gpu_thread;
    if (options.gpu_racer && !options.no_gpu && consistent && !colourable && !open.empty()
        && options.colours <= sc::kMaxColours) {
        const std::string self_exe = argv[0] ? std::string(argv[0]) : std::string();
        const std::string gpath = argv[1] ? std::string(argv[1]) : std::string();
        const double tlim = (shared.time_limit < 1e17) ? shared.time_limit : 0.0;
        const fab_bridge::GpuSiblingOptions sm_gopts = sm_coord.gpu_sibling_opts();
        gpu_thread = std::thread([self_exe, gpath, tlim, raw_n, sm_gopts, &options, &shared, &gpu_coop, &gpu_note]() {
            fab_bridge::run_gpu_racer_sibling(self_exe, gpath, options.colours, options.literal_file, tlim,
                                              options.seed, options.priority, options.gpu_walkers, raw_n, shared.stop,
                                              gpu_coop, gpu_note, sm_gopts);
            if (gpu_coop.status.load(std::memory_order_acquire) != 0) {
                shared.aux_tier1_stop.store(true, std::memory_order_release);
                shared.aux_stop.store(true, std::memory_order_release);
            }
        });
    }
#endif  // FABSOLVER_V7_BRIDGE

    if (!colourable && !open.empty() && !shared.stop.load(std::memory_order_acquire)) {
#ifdef FABSOLVER_HYBRID
        if (use_racing)
            run_workers_hybrid_racing(graph, options, shared, root_state, open);
        else if (options.hybrid_nodes > 0)
            run_workers_hybrid(graph, options, shared, root_state, open);
        else
#elif defined(FABSOLVER_V7_BRIDGE)
        if (options.hybrid_nodes > 0) {
            run_workers_v7_inprocess_hybrid(graph, sc_g, sc_dimacs_lits, colour_in, colour_out, init_col_raw, options,
                                            shared, open);
        } else
#endif
#ifndef FABSOLVER_NO_MODES
            if (dfs_opts.steal && !dfs_opts.cbj) {
            {
                std::lock_guard<std::mutex> lock(handoff.mu);
                handoff.ready = true;
                handoff.join_dfs = false;
            }
            handoff.cv.notify_all();
            run_workers_stealing(graph, dfs_opts, shared, open);
        } else
#endif
        {
#ifdef FABSOLVER_V7_BRIDGE
            const bool use_handoff = (standalone_tabu > 0 || race_dls_active || coop_active);
#else
            const bool use_handoff = (standalone_tabu > 0);
#endif
            run_workers(graph, dfs_opts, shared, open, use_handoff ? &handoff : nullptr);
        }
    } else if (!colourable && !open.empty() && shared.stop.load(std::memory_order_acquire)) {
        shared.dfs_aborted.store(true, std::memory_order_release);
    }
#ifdef FABSOLVER_V7_BRIDGE
    if (race_dls_thread.joinable()) {
        shared.stop.store(true, std::memory_order_release);
        shared.aux_tier1_stop.store(true, std::memory_order_release);
        shared.aux_stop.store(true, std::memory_order_release);
        handoff.cv.notify_all();
        race_dls_thread.join();
    }
    if (coop_thread.joinable()) {
        shared.stop.store(true, std::memory_order_release);
        shared.aux_tier1_stop.store(true, std::memory_order_release);
        shared.aux_stop.store(true, std::memory_order_release);
        handoff.cv.notify_all();
        coop_thread.join();
    }
    {
        const int cstat = coop_res.status.load(std::memory_order_acquire);
        if (cstat == 10 && !shared.found && static_cast<int>(coop_res.colouring.size()) == raw_n) {
            std::vector<ColourSet> internal_col(static_cast<size_t>(raw_n), 0);
            for (int rv = 0; rv < raw_n; rv++) {
                const int iv = graph.internal_of.empty() ? rv : graph.internal_of[rv];
                internal_col[static_cast<size_t>(iv)] =
                    static_cast<ColourSet>(1u << colour_in[coop_res.colouring[static_cast<size_t>(rv)]]);
            }
            std::lock_guard<std::mutex> lk(shared.colouring_mutex);
            if (!shared.found) {
                shared.found = true;
                shared.found_atomic.store(true, std::memory_order_release);
                shared.colouring = std::move(internal_col);
            }
        } else if (cstat == 20 && !shared.found) {
            shared.closed_all_jobs.store(true, std::memory_order_release);
            shared.dfs_aborted.store(false, std::memory_order_release);
        }
    }
    if (gpu_thread.joinable()) {
        shared.stop.store(true, std::memory_order_release);
        shared.aux_tier1_stop.store(true, std::memory_order_release);
        shared.aux_stop.store(true, std::memory_order_release);
        handoff.cv.notify_all();
        gpu_thread.join();
        if (!gpu_note.empty()) {
            fprintf(stderr, "note: %s\n", gpu_note.c_str());
        }
        const int gstat = gpu_coop.status.load(std::memory_order_acquire);
        if (gstat == 10 && !shared.found && static_cast<int>(gpu_coop.colouring.size()) == raw_n) {
            std::vector<ColourSet> internal_col(static_cast<size_t>(raw_n), 0);
            for (int rv = 0; rv < raw_n; rv++) {
                const int iv = graph.internal_of.empty() ? rv : graph.internal_of[rv];
                internal_col[static_cast<size_t>(iv)] =
                    static_cast<ColourSet>(1u << colour_in[gpu_coop.colouring[static_cast<size_t>(rv)]]);
            }
            if (colouring_is_proper(graph, internal_col, options.colours)) {
                std::lock_guard<std::mutex> lk(shared.colouring_mutex);
                if (!shared.found) {
                    shared.found = true;
                    shared.found_atomic.store(true, std::memory_order_release);
                    shared.colouring = std::move(internal_col);
                }
            }
        } else if (gstat == 20 && !shared.found) {
            shared.closed_all_jobs.store(true, std::memory_order_release);
            shared.dfs_aborted.store(false, std::memory_order_release);
        }
    }
#endif  // FABSOLVER_V7_BRIDGE
    if (!tabu_pool.empty()) {
        {
            std::lock_guard<std::mutex> lock(handoff.mu);
            handoff.ready = true;
            handoff.join_dfs = false;
        }
        handoff.cv.notify_all();
        shared.stop.store(true, std::memory_order_release);
        for (auto &th : tabu_pool)
            th.join();
    }
    sm_coord.stop_watcher();
    if (check_tabu_dfs_contradiction(consistent, shared))
        return 3;
    colourable = colourable || shared.found;
    (void)use_racing;

    // Share of the active workers' time spent inside sub-problems.
    double busy = 1.0;
    const int denom_threads = (shared.busy_threads > 0) ? shared.busy_threads : std::max(1, options.threads);
    if (shared.pool_seconds > 0)
        busy = shared.busy_seconds / (shared.pool_seconds * denom_threads);
    if (busy < 0.0)
        busy = 0.0;
    if (busy > 1.0)
        busy = 1.0;

    const double seconds = shared.seconds();
    const unsigned long long nodes = shared.nodes.load() + split_nodes;
    const int n = graph.vertex_count;
    const int m = static_cast<int>(graph.edges.size());

#ifdef FABSOLVER_HYBRID
    if (options.hybrid_nodes > 0) {
        fprintf(stderr,
                "HYBRID budget=%llu closed_dfs=%llu closed_cdcl=%llu cdcl_calls=%llu pass2_calls=%llu probe_sat=%llu\n",
                static_cast<unsigned long long>(options.hybrid_nodes),
                static_cast<unsigned long long>(shared.closed_dfs.load()),
                static_cast<unsigned long long>(shared.closed_cdcl.load()),
                static_cast<unsigned long long>(shared.cdcl_calls.load()),
                static_cast<unsigned long long>(shared.pass2_calls.load()),
                static_cast<unsigned long long>(shared.probe_sat.load()));
    }
#endif

    if (colourable) {
        if (!colouring_is_proper(graph, shared.colouring, options.colours))
            return 2;
        std::vector<std::pair<std::string, std::string>> harvested;
        std::unordered_set<std::string> hseen;
        const std::string first_s = format_colouring_string(n, graph.internal_of, shared.colouring, colour_out);
        hseen.insert(first_s);
        harvested.emplace_back("primary", first_s);
        if (options.harvest > 1 && !root_state.empty()) {
            std::mutex hmu;
            std::atomic<bool> hdone{false};
            std::atomic<int> next_round{1};
            const int total_ht = std::max(1, options.threads);
            const int max_rounds = options.harvest * 16;
            std::vector<std::thread> hpool;
#ifdef FABSOLVER_V7_BRIDGE
            const bool add_cdcl_lane = (total_ht >= 2 && options.colours <= sc::kMaxColours);
            const int dls_ht = add_cdcl_lane ? (total_ht - 1) : total_ht;
            if (add_cdcl_lane) {
                const double htlim = (shared.time_limit < 1e17) ? shared.time_limit : 0.0;
                hpool.emplace_back([&, htlim]() {
                    harvest_cdcl_blocking_lane(sc_g, options.colours, sc_dimacs_lits, options.harvest, htlim,
                                               options.seed, shared.start, hmu, harvested, hseen, hdone,
                                               shared.cdcl_conflicts, shared.cdcl_decisions);
                });
            }
#else
            const int dls_ht = total_ht;
#endif
            for (int tw = 0; tw < dls_ht; tw++) {
                hpool.emplace_back([&]() {
                    while (!hdone.load(std::memory_order_acquire) && shared.seconds() < shared.time_limit
                           && g_interrupt == 0) {
                        const int round = next_round.fetch_add(1);
                        if (round > max_rounds)
                            break;
                        std::vector<ColourSet> cand_col;
                        const double rem = std::max(0.05, shared.time_limit - shared.seconds());
                        const double rcap = shared.seconds() + std::min(rem, 2.5);
                        const LocalMode rmode = (round % 3 == 0)   ? LocalMode::Tabu
                                                : (round % 3 == 1) ? LocalMode::Dls
                                                                   : LocalMode::Mix62;
                        const uint64_t rseed =
                            options.seed ^ (static_cast<uint64_t>(round + 31) * 0x9E3779B97F4A7C15ULL);
                        Shared hsh;
                        hsh.start = shared.start;
                        hsh.time_limit = shared.time_limit;
                        if (run_tabu_racer(graph.vertex_count, options.colours, graph.edges, root_state, hsh, rseed,
                                           rcap, false, &cand_col, rmode, round, nullptr, effective_gls_decay(options),
                                           &hdone)) {
                            shared.local_flips.fetch_add(hsh.local_flips.load(std::memory_order_relaxed),
                                                         std::memory_order_relaxed);
                            if (colouring_is_proper(graph, cand_col, options.colours)) {
                                const std::string cs =
                                    format_colouring_string(n, graph.internal_of, cand_col, colour_out);
                                std::lock_guard<std::mutex> lk(hmu);
                                if (static_cast<int>(harvested.size()) < options.harvest && hseen.insert(cs).second) {
                                    harvested.emplace_back(rmode == LocalMode::Dls ? "dls" : "mix62", cs);
                                    if (static_cast<int>(harvested.size()) >= options.harvest) {
                                        hdone.store(true, std::memory_order_release);
                                    }
                                }
                            }
                        } else {
                            shared.local_flips.fetch_add(hsh.local_flips.load(std::memory_order_relaxed),
                                                         std::memory_order_relaxed);
                        }
                    }
                });
            }
            for (auto &th : hpool)
                th.join();
        }
        shared.witness_count.store(static_cast<uint64_t>(harvested.size()), std::memory_order_relaxed);
        if (!write_harvest_jsonl(options.harvest_out_file, n, options.colours, harvested))
            return 2;
        const size_t closed_done = (options.shard.active() ? shared.shard_assigned_jobs : subproblems);
        sm_coord.publish_sat(shared.colouring, subproblems, closed_done);
        const double final_sec = shared.seconds();
        if (!write_telemetry_json(options.telemetry_json_file, "COLOURABLE", n, m, options.colours, nodes,
                                  shared.cdcl_conflicts.load(), shared.cdcl_decisions.load(), shared.local_flips.load(),
                                  shared.witness_count.load(), final_sec, shared.longest_job))
            return 2;
#ifdef FABSOLVER_HYBRID
        if (options.hybrid_nodes > 0) {
            printf(
                "RESULT COLOURABLE n=%d m=%d k=%d nodes=%llu seconds=%.3f threads=%d subproblems=%zu busy=%.2f longest_job=%.3f closed_dfs=%llu closed_cdcl=%llu cdcl_calls=%llu probe_sat=%llu\n",
                n, m, options.colours, nodes, final_sec, options.threads, subproblems, busy, shared.longest_job,
                static_cast<unsigned long long>(shared.closed_dfs.load()),
                static_cast<unsigned long long>(shared.closed_cdcl.load()),
                static_cast<unsigned long long>(shared.cdcl_calls.load()),
                static_cast<unsigned long long>(shared.probe_sat.load()));
        } else
#endif
            printf(
                "RESULT COLOURABLE n=%d m=%d k=%d nodes=%llu seconds=%.3f threads=%d subproblems=%zu busy=%.2f longest_job=%.3f\n",
                n, m, options.colours, nodes, final_sec, options.threads, subproblems, busy, shared.longest_job);
        if (!options.quiet) {
            printf("COLOURING %s\n", first_s.c_str());
        }
        return 10;
    }

    bool proved_unsat = !consistent || shared.closed_all_jobs.load(std::memory_order_acquire);
#ifdef FABSOLVER_HYBRID
    if (options.hybrid_nodes > 0) {
        proved_unsat = proved_unsat || shared.whole_cdcl_unsat.load(std::memory_order_acquire);
    }
#endif
    const bool timed_out_flag = shared.timed_out.load(std::memory_order_acquire);
    const bool dfs_aborted_flag = shared.dfs_aborted.load(std::memory_order_acquire);
    const bool fail_closed = !timed_out_flag && (!proved_unsat || (options.hybrid_nodes == 0 && dfs_aborted_flag));
    if (fail_closed) {
        fprintf(
            stderr,
            "note: search stopped before closing all subproblems (dfs_aborted=%d closed_all_jobs=%d); reporting TIMEOUT (fail-closed)\n",
            dfs_aborted_flag ? 1 : 0, shared.closed_all_jobs.load(std::memory_order_acquire) ? 1 : 0);
    }
    const bool timed_out = timed_out_flag || fail_closed || shared.stopped_by_stopfile.load(std::memory_order_acquire);
    const bool shard_unsat_only = !timed_out && options.shard.active()
                                  && !shared.global_unsat_proved.load(std::memory_order_acquire) && consistent;
    const char *sm_st = timed_out ? "TIMEOUT" : (shard_unsat_only ? "SHARD_UNSAT" : "NOT_COLOURABLE");
    const size_t sm_closed = (timed_out ? 0ULL : (options.shard.active() ? shared.shard_assigned_jobs : subproblems));
    sm_coord.publish_timeout_or_shard_unsat(sm_st, timed_out, subproblems, sm_closed);
    if (!write_telemetry_json(options.telemetry_json_file, sm_st, n, m, options.colours, nodes,
                              shared.cdcl_conflicts.load(), shared.cdcl_decisions.load(), shared.local_flips.load(),
                              0ULL, seconds, shared.longest_job))
        return 2;
#ifdef FABSOLVER_HYBRID
    if (options.hybrid_nodes > 0) {
        printf(
            "RESULT %s n=%d m=%d k=%d nodes=%llu seconds=%.3f threads=%d subproblems=%zu busy=%.2f longest_job=%.3f closed_dfs=%llu closed_cdcl=%llu cdcl_calls=%llu probe_sat=%llu\n",
            sm_st, n, m, options.colours, nodes, seconds, options.threads, subproblems, busy, shared.longest_job,
            static_cast<unsigned long long>(shared.closed_dfs.load()),
            static_cast<unsigned long long>(shared.closed_cdcl.load()),
            static_cast<unsigned long long>(shared.cdcl_calls.load()),
            static_cast<unsigned long long>(shared.probe_sat.load()));
    } else
#endif
        printf(
            "RESULT %s n=%d m=%d k=%d nodes=%llu seconds=%.3f threads=%d subproblems=%zu busy=%.2f longest_job=%.3f\n",
            sm_st, n, m, options.colours, nodes, seconds, options.threads, subproblems, busy, shared.longest_job);
    return (timed_out || shard_unsat_only) ? 0 : 20;
}
