#pragma once

// FabSolver engine shared by both executables. The command-line driver lives in fabsolver.cpp.
// Search domains encode the colors still available at each vertex. Propagation removes colors
// from neighbors, then a depth-first search branches on a remaining choice.
// Each executable includes this header once. Functions used only by the standalone
// solver are marked maybe_unused because the generator calls the engine directly.
#if defined(FABSOLVER_UNDO_LOG) && defined(FABSOLVER_BYTE_COPY)
#error "FABSOLVER_UNDO_LOG and FABSOLVER_BYTE_COPY exclude each other"
#endif
#if !defined(FABSOLVER_UNDO_LOG) && !defined(FABSOLVER_BYTE_COPY)
#define FABSOLVER_BYTE_COPY 1
#endif

#include "cli_numbers.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <type_traits>
#include <vector>

#ifdef FABSOLVER_HYBRID
#include "cadical.hpp"
#endif

#ifdef FABSOLVER_V7_BRIDGE
#include "../sc/bitboard_dfs.hpp"
#include "../sc/fab_bridge.hpp"
#endif
#include "../sc/lan_coord.hpp"

#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#endif

// Platform-specific directory creation and atomic file replacement.
#ifdef _WIN32
#include <direct.h>
#else
#include <sys/stat.h>
#endif

// Keep the innermost propagation helpers inline when compiling the optional modes.
#if defined(FABSOLVER_NO_MODES)
#define FAB_INLINE
#elif defined(__GNUC__) || defined(__clang__)
#define FAB_INLINE inline __attribute__((always_inline))
#elif defined(_MSC_VER)
#define FAB_INLINE __forceinline
#else
#define FAB_INLINE inline
#endif

namespace {

inline constexpr char kFabVersion[] = "8.6.1";
const int kMaxVertices = 1024;       // small fast path: a vertex number fits in 10 bits
const int kMaxColours = 6;           // small fast path: a colour set fits in 6 bits; together one 16-bit undo entry
const int kBigMaxVertices = 1 << 24; // big path: a vertex number fits in 24 bits (32-bit undo entry)
const int kBigMaxColours = 8;        // big path: a colour set fits in 8 bits

using ColourSet = uint8_t; // bit c set = colour c is still possible

// The two bit operations the compiler has to supply: how many bits are set, and the position of
// the lowest set bit.  GCC and clang have builtins; Microsoft's compiler has intrinsics.
#if defined(_MSC_VER) && !defined(__clang__)
inline int count_bits(unsigned s) {
    return static_cast<int>(__popcnt(s));
}

inline int lowest_bit_position(unsigned s) {
    unsigned long position = 0;
    _BitScanForward(&position, s);
    return static_cast<int>(position);
}

inline int highest_bit_64(uint64_t s) {
    unsigned long position = 0;
    _BitScanReverse64(&position, s);
    return static_cast<int>(position);
}
#else
inline int count_bits(unsigned s) {
    return __builtin_popcount(s);
}

inline int lowest_bit_position(unsigned s) {
    return __builtin_ctz(s);
}

inline int highest_bit_64(uint64_t s) {
    return 63 - __builtin_clzll(s);
}
#endif

inline int count_colours(ColourSet s) {
    return count_bits(s);
}

inline bool is_single(ColourSet s) {
    return s != 0 && (s & (s - 1)) == 0;
}

inline ColourSet lowest_colour(ColourSet s) {
    return static_cast<ColourSet>(s & (~s + 1));
}

inline bool is_pair(ColourSet s) {
    return count_bits(s) == 2;
}

// kIsPair[s] = 1 if the colour set s holds exactly two colours (a table, so the inner loop has no jump for it).
struct PairTable {
    uint8_t cell[64];

    PairTable() {
        for (int a = 0; a < 64; a++)
            cell[a] = static_cast<uint8_t>(count_bits(a) == 2);
    }
};

static const PairTable kPairTable;

// Propagating a vertex takes exactly ONE colour from a neighbour that changes.  So what the neighbour becomes can be
// read from the set it had BEFORE: two colours -> one is left (bit 0), three colours -> two are left (bit 1).
// Reading the class before the store saves the look-up of the new set after it.
struct SingleRemovalClasses {
    uint8_t cell[1u << kMaxColours];

    constexpr SingleRemovalClasses() : cell{} {
        for (unsigned mask = 0; mask < (1u << kMaxColours); ++mask) {
            unsigned count = 0;
            for (unsigned bits = mask; bits; bits &= bits - 1)
                ++count;
            cell[mask] = static_cast<uint8_t>(count == 2 ? 1 : count == 3 ? 2 : 0);
        }
    }
};

static constexpr SingleRemovalClasses kSingleRemovalClasses{};

// ---------------------------------------------------------------------------------------------
// The graph: read once, shared read-only by all threads.
// ---------------------------------------------------------------------------------------------

struct Graph {
    int vertex_count = 0;
    std::vector<std::pair<int, int>> edges;

    // Neighbours of v are neighbour[first_neighbour[v]] .. neighbour[first_neighbour[v + 1] - 1].
    // Within one list the neighbours of highest degree come first.
    std::vector<int> first_neighbour;
    std::vector<uint16_t> neighbour;

    // All vertices, highest degree first (ties: lower index first).
    std::vector<int> by_degree;

    // With --seed: the number each vertex of the input file has inside the solver (empty = the same).
    std::vector<int> internal_of;

    // --pairs: the triangles through each vertex.  For v, entries first_triangle[v] .. first_triangle[v + 1] - 1 give
    // the pairs (triangle_x[i], triangle_z[i]) of neighbours of v that are neighbours of each other; every triangle
    // {v, x, z} appears twice in the list of v, once as (x, z) and once as (z, x).
    std::vector<int> first_triangle;
    std::vector<uint16_t> triangle_x, triangle_z;

    int degree(int v) const {
        return first_neighbour[v + 1] - first_neighbour[v];
    }
};

// A small fixed random generator (SplitMix64): a seed gives the same order on every machine.
struct SplitMix64 {
    uint64_t state;

    uint64_t next() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
};

// The numbers 0..n-1 in a random order (Fisher-Yates).
std::vector<int> random_order(int n, SplitMix64 &random) {
    std::vector<int> order(n);
    for (int i = 0; i < n; i++)
        order[i] = i;
    for (int i = n - 1; i > 0; i--) {
        std::swap(order[i], order[static_cast<int>(random.next() % static_cast<uint64_t>(i + 1))]);
    }
    return order;
}

bool read_graph_edges(const char *path, int max_vertices, int &vertex_count, std::vector<std::pair<int, int>> &edges) {
    std::ifstream in(path);
    if (!in) {
        fprintf(stderr, "cannot read %s\n", path);
        return false;
    }

    vertex_count = 0;
    edges.clear();
    std::string line;
    long line_number = 0;
    while (std::getline(in, line)) {
        line_number++;
        const size_t first = line.find_first_not_of(" \t\r");
        if (first == std::string::npos || line[first] == '#')
            continue; // blank line or comment

        std::istringstream fields(line);
        long a, b;
        if (!(fields >> a >> b)) {
            fprintf(stderr, "%s line %ld is not an edge: %s\n", path, line_number, line.c_str());
            return false;
        }
        std::string extra;
        if (fields >> extra && extra[0] != '#') {
            fprintf(stderr, "%s line %ld has trailing token \"%s\": %s\n", path, line_number, extra.c_str(),
                    line.c_str());
            return false;
        }
        if (a < 0 || b < 0 || a >= max_vertices || b >= max_vertices || a == b) {
            fprintf(stderr, "bad edge %ld %ld (vertices must be 0..%d and different)\n", a, b, max_vertices - 1);
            return false;
        }
        edges.push_back({static_cast<int>(a), static_cast<int>(b)});
        if (a + 1 > vertex_count)
            vertex_count = static_cast<int>(a) + 1;
        if (b + 1 > vertex_count)
            vertex_count = static_cast<int>(b) + 1;
    }
    if (in.bad() || !in.eof()) {
        fprintf(stderr, "error reading %s\n", path);
        return false;
    }
    return true;
}

bool build_small_graph(int vertex_count, std::vector<std::pair<int, int>> edges, Graph &graph, uint64_t seed) {
    if (vertex_count > kMaxVertices)
        return false;
    graph = Graph{};
    graph.vertex_count = vertex_count;
    graph.edges = std::move(edges);
    const int n = graph.vertex_count;
    if (seed != 0) {
        // Renumber the vertices.  Everything below, and the whole search, sees only the new numbers.
        SplitMix64 random{seed};
        graph.internal_of = random_order(n, random);
        for (auto &edge : graph.edges) {
            edge.first = graph.internal_of[edge.first];
            edge.second = graph.internal_of[edge.second];
        }
    }
    std::vector<int> degree(n, 0);
    for (const auto &edge : graph.edges) {
        degree[edge.first]++;
        degree[edge.second]++;
    }

    graph.first_neighbour.assign(n + 1, 0);
    for (int v = 0; v < n; v++) {
        graph.first_neighbour[v + 1] = graph.first_neighbour[v] + degree[v];
    }

    graph.neighbour.assign(2 * graph.edges.size(), 0);
    std::vector<int> fill(graph.first_neighbour.begin(), graph.first_neighbour.end() - 1);
    for (const auto &edge : graph.edges) {
        graph.neighbour[fill[edge.first]++] = static_cast<uint16_t>(edge.second);
        graph.neighbour[fill[edge.second]++] = static_cast<uint16_t>(edge.first);
    }

    // Visit busy neighbours first: a conflict tends to show up sooner.  The order of visits
    // changes neither the result of a propagation nor whether it fails, so the tree is the same.
    for (int v = 0; v < n; v++) {
        std::sort(graph.neighbour.begin() + graph.first_neighbour[v],
                  graph.neighbour.begin() + graph.first_neighbour[v + 1], [&](uint16_t a, uint16_t b) {
                      return degree[a] != degree[b] ? degree[a] > degree[b] : a < b;
                  });
    }

    // Stable insertion sort by degree, highest first; n is small.
    graph.by_degree.resize(n);
    for (int v = 0; v < n; v++)
        graph.by_degree[v] = v;
    for (int i = 1; i < n; i++) {
        const int v = graph.by_degree[i];
        int j = i;
        while (j > 0 && degree[graph.by_degree[j - 1]] < degree[v]) {
            graph.by_degree[j] = graph.by_degree[j - 1];
            j--;
        }
        graph.by_degree[j] = v;
    }
    // A nonzero seed shuffles only ties in the degree order.
    if (seed != 0 && n > 1) {
        SplitMix64 tie_rng{seed ^ 0xA0761D6478BD642FULL};
        int start = 0;
        while (start < n) {
            int end = start + 1;
            const int d0 = degree[graph.by_degree[start]];
            while (end < n && degree[graph.by_degree[end]] == d0)
                end++;
            for (int k = end - 1; k > start; k--) {
                const int pick = start + static_cast<int>(tie_rng.next() % static_cast<uint64_t>(k - start + 1));
                std::swap(graph.by_degree[k], graph.by_degree[pick]);
            }
            start = end;
        }
    }

    // The triangles (used only by --pairs; cheap to build: the sum of degree squared).
    // neighbour_of[z] == v marks the neighbours of the vertex v being worked on.
    std::vector<int> neighbour_of(n, -1);
    graph.first_triangle.assign(n + 1, 0);
    for (int v = 0; v < n; v++) {
        const int begin = graph.first_neighbour[v], end = graph.first_neighbour[v + 1];
        for (int i = begin; i < end; i++)
            neighbour_of[graph.neighbour[i]] = v;
        for (int i = begin; i < end; i++) {
            const int x = graph.neighbour[i];
            const int x_end = graph.first_neighbour[x + 1];
            for (int j = graph.first_neighbour[x]; j < x_end; j++) {
                const int z = graph.neighbour[j];
                if (z != v && neighbour_of[z] == v) {
                    graph.triangle_x.push_back(static_cast<uint16_t>(x));
                    graph.triangle_z.push_back(static_cast<uint16_t>(z));
                }
            }
        }
        graph.first_triangle[v + 1] = static_cast<int>(graph.triangle_x.size());
    }
    return true;
}

[[maybe_unused]] bool read_graph(const char *path, Graph &graph, uint64_t seed) {
    int vertex_count = 0;
    std::vector<std::pair<int, int>> edges;
    if (!read_graph_edges(path, kMaxVertices, vertex_count, edges))
        return false;
    return build_small_graph(vertex_count, std::move(edges), graph, seed);
}

// ---------------------------------------------------------------------------------------------
// Settings and the few things the threads share.
// ---------------------------------------------------------------------------------------------

enum class BranchRule {
    Degree,
    Dynamic,
    Impact,
    DomWdeg
};
enum class LocalMode {
    Mix,
    Mix62,
    Tabu,
    Dls
};
enum class ValOrder {
    Default,
    PhaseLcv
};

enum class Avx2Mode {
    Auto,
    On,
    Off
};
enum class BitboardMode {
    Auto,
    On,
    Off
};
enum class EngineMode {
    Auto,
    Dfs,
    Cdcl,
    Cnc,
    Race
};

struct Options {
    int colours = 4;
    int threads = 1;
    long split = -1; // -1 = choose from the thread count
    BranchRule rule = BranchRule::Degree;
    double time_limit = 1e18;
    bool quiet = false;
    bool pairs = false;  // --pairs: the same-two-colours pair rule in the propagation
    bool spread = false; // --order=spread: hand the pieces of the cut out in bit-reversed order
    bool steal = false;  // --steal: dynamic work-stealing via solve_within when threads > 1
    uint64_t seed = 0;   // 0 = the input's own order of vertices and colours
    std::string literal_file;

#ifndef FABSOLVER_NO_MODES
    // Both empty for the default search.
    std::string certificate_dir;   // --certificate: write a replayable record of the search into this new folder
    std::string checkpoint_file;   // --checkpoint: interruptible run, open states kept in this file
    uint64_t job_nodes = 500000;   // --job-nodes: allowance of one job in an interruptible run
    double checkpoint_every = 300; // --checkpoint-every: seconds between saves (0 = only at the end)
#endif
    std::string stop_file;       // --stop-file: pause/stop across cluster when this file appears
    lan::ShardSpec shard;        // --shard=I/N|A-B/N or --cube-range=A:B: coordinator-free LAN sharding
    std::string receipt_file;    // --receipt=<path.json>: write fabshard-v1 audit receipt
    std::string best_out_file;   // --best-out=<path>: write best coloring found on SAT or TIMEOUT
    std::string elite_dir;       // --elite-dir=<dir>: directory for sharing promising assignments between workers
    int elite_poll_sec = 20;     // --elite-poll=<sec>: poll interval for --elite-dir
    double warm_fraction = -1.0; // --warm-fraction=<f>: optional warm fraction forwarded to GPU sibling
    bool dls = false;            // --dls: forwarded to GPU sibling
    bool wide_shake = false;     // --wide-shake: forwarded to GPU sibling
    std::string gpu_tool;        // --gpu-tool=<path>: explicit GPU sibling executable path
    bool sym = false;            // --sym: colour-symmetry breaking by fresh colours (see fresh_colours)
    uint64_t hybrid_nodes = 0;   // --hybrid=N: DFS node budget before in-process CDCL handoff (0 = off)
    int tabu_threads = -1;       // --tabu=T: -1 = auto (1 if threads >= 4, else 0), 0 = disabled
    bool threads_set = false;    // true iff --threads= was explicitly given
    double tabu_seconds = 0.0;   // --tabu-seconds=S: time cap for persistent TabuCol before joining DFS (0 = unlimited)
    LocalMode local = LocalMode::
        Mix; // --local=mix|mix62|tabu|dls: local search mode for --tabu threads (default mix = 60/20/20)
    int gls_decay = 2048;       // --gls-decay=N: DLS edge-weight decay interval (default 2048; 16384 for --local=mix62)
    bool gls_decay_set = false; // true iff --gls-decay= was explicitly given
    std::string init_col_file;  // --init-col <file> / --init-col=<file>: optional warm-start colouring
    ValOrder val_order = ValOrder::Default; // --val-order=phase_lcv: opt-in phase-then-LCV colour ordering
    bool cbj = false;                       // --cbj: opt-in exact uint64_t conflict-directed backjumping
    Avx2Mode avx2 = Avx2Mode::Auto; // --avx2=auto|on|off: root AVX2/NEON bitboard propagation & word-parallel --pairs
    BitboardMode bitboard_dfs =
        BitboardMode::Auto; // --bitboard-dfs=auto|on|off: in-search AVX2/NEON color-plane bitboard DFS (v8)
    EngineMode engine = EngineMode::Auto; // --engine=auto|dfs|cdcl|cnc|race: cooperative multi-engine portfolio (v8)
    bool engine_explicit = false;
    bool rule_explicit = false;
    bool local_explicit = false;
    bool orbit_sb = false;          // --orbit-sb / --orbit-break=on|off: pin-aware vertex-orbit symmetry breaking (v8)
    bool compact_lrat = false;      // --compact-lrat: invoke sibling lrat_compact --verify on emitted LRAT (v8)
    int cube_limit = 0;             // --cube-limit=N: Lookahead CnC cube cap (v8)
    int cube_depth = 12;            // --cube-depth=D: Lookahead CnC max split depth (v8)
    std::string lrat_file;          // --lrat=<file>: native SpecColor LRAT proof output (v8)
    std::string cnf_out_file;       // --cnf-out=<file>: companion DIMACS CNF for --lrat (v8)
    bool check_lrat = false;        // --check-lrat: run built-in strict RUP LRAT checker after proving UNSAT (v8)
    std::string detect_bridges_vtx; // --detect-bridges=<base.vtx>: run native deg_B=3 bridge/triangle detector (v8)
    std::string priority = "inherit"; // --priority=inherit|belownormal|normal
    int harvest = 0;                  // --harvest=K (1..64): harvest up to K distinct 0-mono witnesses
    std::string harvest_out_file;     // --harvest-out=<jsonl>: JSONL output for harvested witnesses
    std::string telemetry_json_file;  // --telemetry-json=<path>: integer statistics in JSON
    bool gpu_racer = false;           // --gpu-racer / --engine=race-gpu: start the optional GPU worker
    bool no_gpu = false;              // --no-gpu: use CPU workers only
    int gpu_walkers = 0;              // --gpu-walkers=W: optional CUDA walker count override
    double race_tabu_burst = 2.0;     // --race-tabu-burst=S: initial Mix burst on coop_thread before CDCL
};

struct TabuElitePool {
    std::mutex mu;
    std::vector<std::vector<uint8_t>> cols;
    std::vector<long long> cfs;
    bool seeded = false;
    bool track_best = false;

    void submit(const std::vector<int> &col, long long cf, int n, bool force_seed = false) {
        if ((!force_seed && !track_best && n < 1000) || cf <= 0)
            return;
        std::lock_guard<std::mutex> lk(mu);
        if (force_seed)
            seeded = true;
        if (cols.size() >= 8) {
            size_t worst = 0;
            for (size_t i = 1; i < cfs.size(); i++)
                if (cfs[i] > cfs[worst])
                    worst = i;
            if (cf >= cfs[worst])
                return;
            cols[worst].resize(static_cast<size_t>(n));
            for (int v = 0; v < n; v++)
                cols[worst][static_cast<size_t>(v)] = static_cast<uint8_t>(col[static_cast<size_t>(v)]);
            cfs[worst] = cf;
            return;
        }
        std::vector<uint8_t> entry(static_cast<size_t>(n));
        for (int v = 0; v < n; v++)
            entry[static_cast<size_t>(v)] = static_cast<uint8_t>(col[static_cast<size_t>(v)]);
        cols.push_back(std::move(entry));
        cfs.push_back(cf);
    }

    bool sample(SplitMix64 &rng, std::vector<int> &out) {
        std::lock_guard<std::mutex> lk(mu);
        if (cols.empty())
            return false;
        size_t idx = 0;
        if ((rng.next() & 1u) == 0u) {
            for (size_t i = 1; i < cfs.size(); i++)
                if (cfs[i] < cfs[idx])
                    idx = i;
        } else {
            idx = static_cast<size_t>(rng.next() % cols.size());
        }
        const auto &src = cols[idx];
        out.resize(src.size());
        for (size_t i = 0; i < src.size(); i++)
            out[i] = static_cast<int>(src[i]);
        return true;
    }

    bool best_copy(std::vector<int> &out, long long &best_cf_out) {
        std::lock_guard<std::mutex> lk(mu);
        if (cols.empty())
            return false;
        size_t best_i = 0;
        for (size_t i = 1; i < cfs.size(); i++) {
            if (cfs[i] < cfs[best_i])
                best_i = i;
        }
        best_cf_out = cfs[best_i];
        const auto &src = cols[best_i];
        out.resize(src.size());
        for (size_t i = 0; i < src.size(); i++)
            out[i] = static_cast<int>(src[i]);
        return true;
    }
};

inline int effective_tabu_threads(const Options &opt, int n = 0) {
    if (opt.tabu_threads >= 0)
        return opt.tabu_threads;
#ifndef FABSOLVER_NO_MODES
    const bool no_cert = opt.certificate_dir.empty();
#else
    const bool no_cert = true;
#endif
    if (no_cert && n >= 1000 && opt.threads >= 4) {
        return std::min(opt.threads - 1, std::max(3, (opt.threads * 3) / 4));
    }
    return opt.threads >= 4 ? 1 : 0;
}

inline int effective_gls_decay(const Options &opt) {
    if (opt.gls_decay_set)
        return opt.gls_decay;
    return (opt.local == LocalMode::Mix62) ? 16384 : opt.gls_decay;
}

volatile std::sig_atomic_t g_interrupt = 0;
#ifndef FABSOLVER_NO_MODES
void note_interrupt(int) {
    g_interrupt = 1;
}
#endif

struct Shared {
    std::chrono::steady_clock::time_point start;
    double time_limit = 1e18;

    std::atomic<bool> stop{false}; // a colouring was found, or time is up
    std::atomic<bool> aux_tier1_stop{
        false}; // tier-1 lane yield (60s wall-clock or UNSAT progress): retire CDCL/Kempe to DFS
    std::atomic<bool> aux_stop{
        false}; // tier-2 lane yield (300s wall-clock or UNSAT progress): retire all aux lanes to DFS
    std::atomic<bool> timed_out{false};
    std::atomic<uint64_t> nodes{0};
    std::atomic<uint64_t> hybrid_handoffs{0};
    std::atomic<uint64_t> cdcl_conflicts{0};
    std::atomic<uint64_t> cdcl_decisions{0};
    std::atomic<uint64_t> local_flips{0};
    std::atomic<uint64_t> witness_count{0};

    std::mutex colouring_mutex;
    bool found = false;               // a colouring is stored below
    std::vector<ColourSet> colouring; // the first colouring found (one colour per vertex)
    TabuElitePool tabu_elites;        // shared elite near-words across --tabu lanes (n >= 1000)

    // How evenly the work was spread (filled in by the worker pool).
    double pool_seconds = 0; // wall time of the worker phase
    double busy_seconds = 0; // time inside sub-problems, summed over threads
    double longest_job = 0;  // the largest single sub-problem

    std::atomic<bool> found_atomic{false}; // lock-free mirror of `found` for CaDiCaL terminator polling
    std::atomic<uint64_t> tabu_sat{0};     // count of verified colourings found by built-in TabuCol racer
#ifdef FABSOLVER_HYBRID
    std::atomic<uint64_t> closed_dfs{0};  // sub-problems completely refuted by native DFS within budget
    std::atomic<uint64_t> closed_cdcl{0}; // sub-problems closed UNSAT by CaDiCaL (incremental or whole-problem racing)
    std::atomic<uint64_t> cdcl_calls{0};  // total handoffs / racing launches to CaDiCaL
    std::atomic<uint64_t> pass2_calls{0}; // Pass-2 unlimited CaDiCaL calls after Pass-1 8,000-conflict cap
    std::atomic<uint64_t> probe_sat{0};   // count of verified colourings found by TabuCol local search
    std::atomic<bool> whole_cdcl_unsat{false}; // whole-problem racing CaDiCaL lane proved UNSAT
#endif
    std::atomic<bool> dfs_aborted{
        false}; // true if any DFS worker aborted early (stop, time_limit, or unclosed hybrid error)
    std::atomic<bool> dfs_found_colouring{false}; // true if DFS (split or worker) itself found a colouring
    std::atomic<bool> closed_all_jobs{false};     // true if DFS completed every job in `open` without aborting
    std::atomic<bool> stopped_by_stopfile{false}; // true if --stop-file halted search
    std::atomic<bool> global_unsat_proved{false}; // true if persistent CDCL proved global root UNSAT across shard
    uint64_t shard_manifest_hash = 0;
    size_t shard_total_jobs = 0;
    size_t shard_assigned_jobs = 0;
    int busy_threads = 0; // active worker denominator for `busy` (0 = fall back to options.threads)

    double seconds() const {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    }
};

inline bool load_init_col_file(const std::string &path_list, int n, int k, const std::vector<int> &internal_of,
                               const std::vector<int> &colour_in, const std::vector<ColourSet> &root_state,
                               const std::vector<std::pair<int, int>> &edges, Shared &shared,
                               std::vector<int> *first_raw_col_out = nullptr) {
    std::stringstream ss(path_list);
    std::string single_path;
    bool loaded_any = false;
    while (std::getline(ss, single_path, ',')) {
        if (single_path.empty())
            continue;
        loaded_any = true;
        std::vector<uint8_t> raw_u8;
        if (!lan::load_coloring_file(single_path, n, k, raw_u8)) {
            fprintf(stderr, "invalid or unreadable --init-col file (expected %d colours 0..%d): %s\n", n, k - 1,
                    single_path.c_str());
            return false;
        }
        if (first_raw_col_out && first_raw_col_out->empty()) {
            first_raw_col_out->resize(static_cast<size_t>(n));
            for (int v = 0; v < n; v++)
                (*first_raw_col_out)[static_cast<size_t>(v)] = static_cast<int>(raw_u8[static_cast<size_t>(v)]);
        }
        std::vector<int> init_c(static_cast<size_t>(n), 0);
        for (int v = 0; v < n; v++) {
            const int ci = colour_in[static_cast<size_t>(raw_u8[static_cast<size_t>(v)])];
            const int inside = internal_of.empty() ? v : internal_of[static_cast<size_t>(v)];
            if (((root_state[static_cast<size_t>(inside)] >> ci) & 1u) != 0u) {
                init_c[static_cast<size_t>(inside)] = ci;
            } else {
                init_c[static_cast<size_t>(inside)] = lowest_bit_position(root_state[static_cast<size_t>(inside)]);
            }
        }
        long long init_cf = 0;
        for (const auto &e : edges) {
            if (init_c[static_cast<size_t>(e.first)] == init_c[static_cast<size_t>(e.second)])
                init_cf++;
        }
        if (init_cf == 0) {
            std::vector<ColourSet> verified(static_cast<size_t>(n), 0);
            bool ok = true;
            for (int v = 0; v < n; v++) {
                const ColourSet bit = static_cast<ColourSet>(1u << init_c[static_cast<size_t>(v)]);
                if ((bit & root_state[static_cast<size_t>(v)]) == 0) {
                    ok = false;
                    break;
                }
                verified[static_cast<size_t>(v)] = bit;
            }
            if (ok) {
                for (const auto &e : edges) {
                    if (verified[static_cast<size_t>(e.first)] == verified[static_cast<size_t>(e.second)]) {
                        ok = false;
                        break;
                    }
                }
            }
            if (ok) {
                std::lock_guard<std::mutex> lock(shared.colouring_mutex);
                if (!shared.found) {
                    shared.colouring = std::move(verified);
                    shared.found = true;
                    shared.found_atomic.store(true, std::memory_order_relaxed);
                }
                shared.stop.store(true, std::memory_order_release);
            }
        } else {
            shared.tabu_elites.submit(init_c, init_cf, n, true);
        }
    }
    if (!loaded_any) {
        fprintf(stderr, "empty --init-col path list\n");
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------------------------
// One searcher.  Each thread owns one; the split phase uses one as well.
// ---------------------------------------------------------------------------------------------

class Searcher {
  public:
    Searcher(const Graph &graph, const Options &options, Shared &shared)
        : graph_(graph), options_(options), shared_(shared) {
        const ColourSet all = static_cast<ColourSet>((1u << options.colours) - 1);
        for (int v = 0; v < graph.vertex_count; v++)
            possible_[v] = all;
#ifdef FABSOLVER_BYTE_COPY
        // One uninitialized n-byte snapshot for each possible live decision depth.
        const size_t n = static_cast<size_t>(graph.vertex_count);
        snapshots_.reset(new ColourSet[n * n]);
#endif
        random_colours_ = options.seed != 0;
        pairs_ = options.pairs;
        domwdeg_ = (options.rule == BranchRule::DomWdeg);
        val_order_ = options.val_order;
        cbj_ = options.cbj;
        random_.state = options.seed * 0x9E3779B97F4A7C15ULL + 0x632BE59BD9B4E019ULL;
        if (domwdeg_) {
            wdeg_.resize(static_cast<size_t>(graph.vertex_count));
            for (int v = 0; v < graph.vertex_count; v++) {
                wdeg_[static_cast<size_t>(v)] = static_cast<uint32_t>(std::max(1, graph.degree(v)));
            }
            in_hot_.assign(static_cast<size_t>(graph.vertex_count), 0);
            hot_verts_.reserve(256);
        }
        if (domwdeg_ || val_order_ == ValOrder::PhaseLcv) {
            phase_.assign(static_cast<size_t>(graph.vertex_count), 0);
        }
        if (cbj_) {
            elim_deps_.assign(static_cast<size_t>(graph.vertex_count) * kMaxColours, 0ULL);
        }
    }

    ColourSet possible(int v) const {
        return possible_[v];
    }

    uint64_t nodes() const {
        return nodes_;
    }

    // --sym.  The FRESH colours of the current state: colours that no decided vertex (one colour left)
    // has, and that are still possible at every undecided vertex.  Swapping two fresh colours maps every
    // colour set to itself, so trying only the lowest fresh colour alongside all non-fresh colours is sound.
    // Because `used` only grows along a search path, once `count_bits(all & ~used) <= 1` no descendant can
    // ever have >= 2 fresh colours; setting `permanently_none = true` avoids O(n) scans with zero loss of pruning.
    ColourSet fresh_colours(bool &permanently_none) const {
        const ColourSet all = static_cast<ColourSet>((1u << options_.colours) - 1);
        ColourSet open = all, used = 0;
        for (int v = 0; v < graph_.vertex_count; v++) {
            const ColourSet s = possible_[v];
            if (is_single(s))
                used = static_cast<ColourSet>(used | s);
            else
                open = static_cast<ColourSet>(open & s);
        }
        const ColourSet unused = static_cast<ColourSet>(all & ~used);
        const ColourSet fresh = static_cast<ColourSet>(open & unused);
        permanently_none = (fresh == 0) || (count_bits(unused) <= 1);
        return fresh;
    }

    ColourSet fresh_colours() const {
        bool ignored = false;
        return fresh_colours(ignored);
    }

    bool sym() const {
        return options_.sym;
    }

    static ColourSet branch_colours(ColourSet at_v, ColourSet fresh) {
        const ColourSet fv = static_cast<ColourSet>(at_v & fresh);
        if (count_bits(fv) <= 1)
            return at_v;
        return static_cast<ColourSet>((at_v & ~fresh) | lowest_colour(fv));
    }

    void load(const std::vector<ColourSet> &state) {
        if (graph_.vertex_count > 0)
            memcpy(possible_, state.data(), graph_.vertex_count);
        undo_count_ = 0;
#ifdef FABSOLVER_BYTE_COPY
        snapshot_valid_ = 0;
#endif
        if (cbj_) {
            std::fill(elim_deps_.begin(), elim_deps_.end(), 0ULL);
            last_conf_deps_ = 0ULL;
        }
    }

    std::vector<ColourSet> snapshot() const {
        return std::vector<ColourSet>(possible_, possible_ + graph_.vertex_count);
    }

    // Shrink the colour set of v to `remaining` and follow all consequences.
    // Returns false if some vertex ends up with no colour; the caller then undoes.
    bool restrict_and_propagate(int v, ColourSet remaining) {
        pending_count_ = 0;
        two_count_ = 0;
        if (!restrict(v, remaining))
            return false;
        return pairs_ ? propagate_with_pairs() : propagate();
    }

    // Propagate every vertex that already has a single colour (used once, after the literals).
    bool propagate_all_singles() {
        pending_count_ = 0;
        two_count_ = 0;
        for (int v = 0; v < graph_.vertex_count; v++) {
            if (possible_[v] == 0)
                return false;
            if (is_single(possible_[v]))
                pending_[pending_count_++] = static_cast<uint16_t>(v);
            else if (pairs_ && is_pair(possible_[v]))
                two_[two_count_++] = static_cast<uint16_t>(v);
        }
        return pairs_ ? propagate_with_pairs() : propagate();
    }

#ifdef FABSOLVER_BYTE_COPY
    // undo_count_ is the snapshot depth in this build, not a trail length.
    // A restored parent's snapshot remains valid for the next sibling branch.
    int undo_mark() {
        const int mark = undo_count_;
        const size_t n = static_cast<size_t>(graph_.vertex_count);
        if (snapshot_valid_ <= mark) {
            memcpy(snapshots_.get() + static_cast<size_t>(mark) * n, possible_, n);
        }
        undo_count_ = mark + 1;
        snapshot_valid_ = mark + 1; // discard all snapshots of the previous child
        return mark;
    }

    void undo_to(int mark) {
        const size_t n = static_cast<size_t>(graph_.vertex_count);
        memcpy(possible_, snapshots_.get() + static_cast<size_t>(mark) * n, n);
        undo_count_ = mark;
        snapshot_valid_ = mark + 1; // this restored parent can be reused
    }
#else
    int undo_mark() const {
        return undo_count_;
    }

    void undo_to(int mark) {
        while (undo_count_ > mark) {
            const uint16_t entry = undo_[--undo_count_];
            possible_[entry >> kUndoShift] = static_cast<ColourSet>(entry & kUndoMask);
        }
    }
#endif

    // What has been restricted so far becomes permanent (the pins and the cube).
    void forget_undo_history() {
        undo_count_ = 0;
#ifdef FABSOLVER_BYTE_COPY
        snapshot_valid_ = 0;
#endif
    }

    // The vertex to branch on, or -1 when every vertex has exactly one colour.
    FAB_INLINE int choose_vertex() const {
        if (options_.rule == BranchRule::DomWdeg)
            return choose_by_domwdeg();
        if (options_.rule == BranchRule::Impact)
            return choose_by_impact();
        return options_.rule == BranchRule::Degree ? choose_by_degree() : choose_by_undecided_neighbours();
    }

    int choose_by_domwdeg() const {
        const ColourSet *const poss = possible_;
        const uint32_t *const wd = wdeg_.data();
        int best = -1;
        uint64_t best_w = 0;
        int best_sz_m1 = kMaxColours + 1;
        for (int v : hot_verts_) {
            const ColourSet set = poss[v];
            if ((set & (set - 1)) == 0)
                continue;
            const int sz_m1 = count_colours(set) - 1;
            const uint64_t w = wd[v];
            if (best < 0 || w * static_cast<uint64_t>(best_sz_m1) > best_w * static_cast<uint64_t>(sz_m1)) {
                best = v;
                best_w = w;
                best_sz_m1 = sz_m1;
            }
        }
        int cold_best = -1, cold_sz = kMaxColours + 1;
        for (int v : graph_.by_degree) {
            const ColourSet set = poss[v];
            if ((set & (set - 1)) == 0)
                continue;
            const int sz = count_colours(set);
            if (sz < cold_sz) {
                cold_best = v;
                cold_sz = sz;
                if (sz == 2)
                    break;
            }
        }
        if (cold_best >= 0) {
            const int sz_m1 = cold_sz - 1;
            const uint64_t w = wd[cold_best];
            if (best < 0 || w * static_cast<uint64_t>(best_sz_m1) > best_w * static_cast<uint64_t>(sz_m1)) {
                best = cold_best;
            }
        }
        return best;
    }

    // Rule impact.  impact_table()[a][b] = what a neighbour with colour set b adds to the score of a
    // candidate with colour set a: nothing if the neighbour is decided, else the number of shared
    // colours, counted four times if the neighbour has exactly two colours left.
    struct ImpactTable {
        uint8_t cell[64][64];

        ImpactTable() {
            for (int a = 0; a < 64; a++) {
                for (int b = 0; b < 64; b++) {
                    const int size = count_bits(b);
                    cell[a][b] = static_cast<uint8_t>(size < 2 ? 0 : count_bits(a & b) * (size == 2 ? 4 : 1));
                }
            }
        }
    };

    static const uint8_t (*impact_table())[64] {
        static const ImpactTable table; // built once; the language makes this safe with threads
        return table.cell;
    }

    FAB_INLINE int choose_by_impact() const {
        const uint8_t (*const table)[64] = impact_table_;
        int best = -1;
        int best_score = -1;
        int candidates = 0;
        int fallback = -1;
        int fallback_size = kMaxColours + 1;

        for (int v : graph_.by_degree) {
            const ColourSet set = possible_[v];
            const int size = count_colours(set);
            if (size < 2)
                continue;

            if (size == 2) {
                const uint8_t *const scores = table[set];
                int score = 0;
                const int end = graph_.first_neighbour[v + 1];
                for (int i = graph_.first_neighbour[v]; i < end; i++) {
                    score += scores[possible_[graph_.neighbour[i]]];
                }
                if (score > best_score) {
                    best = v;
                    best_score = score;
                }
                if (++candidates == 8)
                    break;
            } else if (best < 0 && size < fallback_size) {
                fallback = v;
                fallback_size = size;
            }
        }
        return best >= 0 ? best : fallback;
    }

    const uint8_t (*const impact_table_)[64] = impact_table();

    // Depth-first search from the current state.  True = a full colouring is in possible_[].
    bool solve() {
        if (cbj_)
            return solve_cbj();
        const int v = choose_vertex();
        if (v < 0)
            return true;

        nodes_++;
        if ((nodes_ & 4095) == 0 && should_stop())
            return false;

        ColourSet untried = possible_[v];
        while (untried != 0) {
            const ColourSet colour = next_colour(untried, v);
            untried ^= colour;

            const int mark = undo_mark();
            if (restrict_and_propagate(v, colour)) {
                if (domwdeg_ || val_order_ == ValOrder::PhaseLcv)
                    phase_[static_cast<size_t>(v)] = colour;
                if (solve())
                    return true;
            }
            undo_to(mark);

            if (shared_.stop.load(std::memory_order_relaxed))
                return false;
        }
        return false;
    }

    // Keep symmetry checks in a separate search loop for --sym.
    bool solve_sym(bool no_fresh = false) {
        if (cbj_)
            return solve_cbj();
        const int v = choose_vertex();
        if (v < 0)
            return true;

        nodes_++;
        if ((nodes_ & 4095) == 0 && should_stop())
            return false;

        ColourSet untried = possible_[v];
        bool child_no_fresh = no_fresh;
        if (!child_no_fresh) {
            const ColourSet fresh = fresh_colours(child_no_fresh);
            untried = branch_colours(untried, fresh);
        }
        while (untried != 0) {
            const ColourSet colour = next_colour(untried, v);
            untried ^= colour;

            const int mark = undo_mark();
            if (restrict_and_propagate(v, colour)) {
                if (domwdeg_ || val_order_ == ValOrder::PhaseLcv)
                    phase_[static_cast<size_t>(v)] = colour;
                if (solve_sym(child_no_fresh))
                    return true;
            }
            undo_to(mark);

            if (shared_.stop.load(std::memory_order_relaxed))
                return false;
        }
        return false;
    }

#ifdef FABSOLVER_HYBRID
    // Budgeted DFS for --hybrid=<node_budget>: returns 0 = refuted, 1 = colouring in possible_[],
    // 2 = DFS node budget exhausted, 3 = stopped early (shared_.stop / time_limit / interrupt).
    int solve_budgeted(uint64_t &budget, bool no_fresh = false) {
        const int v = choose_vertex();
        if (v < 0)
            return 1;

        if ((nodes_ & 4095) == 0 && should_stop())
            return 3;
        if (g_interrupt != 0) {
            shared_.timed_out.store(true, std::memory_order_relaxed);
            shared_.stop.store(true, std::memory_order_relaxed);
            return 3;
        }
        if (budget == 0)
            return 2;
        budget--;
        nodes_++;

        ColourSet untried = possible_[v];
        bool child_no_fresh = true;
        if (options_.sym) {
            child_no_fresh = no_fresh;
            if (!child_no_fresh) {
                const ColourSet fresh = fresh_colours(child_no_fresh);
                untried = branch_colours(untried, fresh);
            }
        }
        while (untried != 0) {
            const ColourSet colour = next_colour(untried);
            untried ^= colour;

            const int mark = undo_mark();
            if (restrict_and_propagate(v, colour)) {
                const int outcome = solve_budgeted(budget, child_no_fresh);
                if (outcome != 0)
                    return outcome;
            }
            undo_to(mark);

            if (shared_.stop.load(std::memory_order_relaxed))
                return 3;
        }
        return 0;
    }

    // r(r-1)/2 fresh-colour unit symmetry breaking before handing a state to CaDiCaL when --sym is set.
    // Picks m = min(r - 1, #undecided) undecided vertices (greedily growing a high-degree clique first, then
    // highest-degree remaining undecided vertices) and forbids {f_{j+1}, ..., f_{r-1}} on u_j (0 aux vars,
    // 100% equisatisfiable by S_r permutation on fresh colours).
    // Returns 0 = refuted by propagation, 1 = complete colouring in `state`, 2 = tightened `state` ready for CDCL.
    int tighten_sym_for_root_cdcl(std::vector<ColourSet> &state) {
        if (!options_.sym)
            return 2;
        load(state);
        const ColourSet fresh = fresh_colours();
        const int r = count_bits(fresh);
        if (r <= 1)
            return choose_vertex() < 0 ? 1 : 2;

        ColourSet fresh_bits[kBigMaxColours];
        int nf = 0;
        for (int c = 0; c < options_.colours; c++) {
            if ((fresh >> c) & 1u)
                fresh_bits[nf++] = static_cast<ColourSet>(1u << c);
        }
        const int limit = nf - 1;

        std::vector<int> undecided;
        undecided.reserve(static_cast<size_t>(graph_.vertex_count));
        for (int v : graph_.by_degree) {
            if (!is_single(possible_[v]))
                undecided.push_back(v);
        }
        if (undecided.empty())
            return 1;
        const int m = std::min(limit, static_cast<int>(undecided.size()));

        auto is_adj = [&](int a, int b) -> bool {
            for (int i = graph_.first_neighbour[a]; i < graph_.first_neighbour[a + 1]; i++) {
                if (graph_.neighbour[i] == b)
                    return true;
            }
            return false;
        };

        std::vector<int> picked;
        picked.reserve(static_cast<size_t>(m));
        std::vector<uint8_t> chosen(static_cast<size_t>(graph_.vertex_count), 0);
        for (int v : undecided) {
            if (static_cast<int>(picked.size()) >= m)
                break;
            bool adj_all = true;
            for (int p : picked) {
                if (!is_adj(v, p)) {
                    adj_all = false;
                    break;
                }
            }
            if (adj_all) {
                picked.push_back(v);
                chosen[static_cast<size_t>(v)] = 1;
            }
        }
        for (int v : undecided) {
            if (static_cast<int>(picked.size()) >= m)
                break;
            if (!chosen[static_cast<size_t>(v)]) {
                picked.push_back(v);
                chosen[static_cast<size_t>(v)] = 1;
            }
        }

        for (int j = 0; j < static_cast<int>(picked.size()); j++) {
            ColourSet forbid = 0;
            for (int t = j + 1; t < nf; t++)
                forbid = static_cast<ColourSet>(forbid | fresh_bits[t]);
            const int u = picked[static_cast<size_t>(j)];
            possible_[u] = static_cast<ColourSet>(possible_[u] & ~forbid);
            if (possible_[u] == 0)
                return 0;
        }
        if (!propagate_all_singles())
            return 0;
        state = snapshot();
        return choose_vertex() < 0 ? 1 : 2;
    }

    int tighten_sym_for_cdcl(std::vector<ColourSet> &state) {
        return tighten_sym_for_root_cdcl(state);
    }
#endif

  private:
#ifndef FABSOLVER_NO_MODES
    friend class CheckpointSearcher; // checkpoint and certificate traversal
#endif

    const Graph &graph_;
    const Options &options_;
    Shared &shared_;

    ColourSet possible_[kMaxVertices];

    // Undo log: one 16-bit entry per change = (vertex << 6) | its colour set before the change.
    // A set shrinks at most k - 1 times on one path, so k entries per vertex are enough.
    // The extra slot at the end is for the store-first loop in propagate(): it writes to the
    // next free slot before it knows whether the entry will be kept.
#ifndef FABSOLVER_BYTE_COPY
    static const int kUndoShift = 6;
    static const int kUndoMask = (1 << kUndoShift) - 1;
    uint16_t undo_[kMaxVertices * kMaxColours + 1];
#endif
    int undo_count_ = 0; // undo log: entries in the log; rollback by copy: the depth of the search
#ifdef FABSOLVER_BYTE_COPY
    std::unique_ptr<ColourSet[]> snapshots_;
    int snapshot_valid_ = 0;
#endif

    // Vertices that have just come down to one colour and still have to be propagated.
    // A vertex comes down to one colour at most once per propagation; one extra slot as above.
    uint16_t pending_[kMaxVertices + 1];
    int pending_count_ = 0;

    // --pairs: vertices that have just come down to exactly two colours and still have to be looked at.
    // A set passes through "exactly two colours" at most once per propagation; one extra slot as above.
    uint16_t two_[kMaxVertices + 1];
    int two_count_ = 0;
    bool pairs_ = false;

    uint64_t nodes_ = 0;

    // --seed: the colours of a branching vertex are tried in a random order (a fresh draw at every
    // node).  Without it: lowest colour first, as in every version before.
    bool random_colours_ = false;
    bool domwdeg_ = false;
    ValOrder val_order_ = ValOrder::Default;
    bool cbj_ = false;
    SplitMix64 random_{0};
    std::vector<uint32_t> wdeg_;
    std::vector<ColourSet> phase_;
    std::vector<uint8_t> in_hot_;
    std::vector<int> hot_verts_;
    std::vector<uint64_t> elim_deps_;
    uint64_t last_conf_deps_ = 0ULL;

    uint64_t all_elim_dep(int v) const {
        const ColourSet s = possible_[v];
        uint64_t d = 0ULL;
        const size_t base = static_cast<size_t>(v) * kMaxColours;
        for (int c = 0; c < options_.colours; c++) {
            if (((s >> c) & 1u) == 0u)
                d |= elim_deps_[base + static_cast<size_t>(c)];
        }
        return d;
    }

    bool restrict_cbj(int v, ColourSet remaining, uint64_t dep_mask) {
        const ColourSet before = possible_[v];
        if (remaining == before)
            return true;
        const ColourSet lost = static_cast<ColourSet>(before & ~remaining);
        const size_t base = static_cast<size_t>(v) * kMaxColours;
        for (int c = 0; c < options_.colours; c++) {
            if ((lost >> c) & 1u)
                elim_deps_[base + static_cast<size_t>(c)] = dep_mask;
        }
#ifndef FABSOLVER_BYTE_COPY
        undo_[undo_count_++] = static_cast<uint16_t>((v << kUndoShift) | before);
#endif
        possible_[v] = remaining;
        if (remaining == 0) {
            last_conf_deps_ = all_elim_dep(v) | dep_mask;
            return false;
        }
        if (is_single(remaining))
            pending_[pending_count_++] = static_cast<uint16_t>(v);
        else if (pairs_ && is_pair(remaining))
            two_[two_count_++] = static_cast<uint16_t>(v);
        return true;
    }

    bool propagate_cbj() {
        const uint16_t *const neighbour = graph_.neighbour.data();
        const int *const first_neighbour = graph_.first_neighbour.data();
        const int *const first_triangle = graph_.first_triangle.data();
        const uint16_t *const triangle_x = graph_.triangle_x.data();
        const uint16_t *const triangle_z = graph_.triangle_z.data();
        const uint8_t *const pair_table = kPairTable.cell;
        ColourSet *const possible = possible_;
#ifndef FABSOLVER_BYTE_COPY
        uint16_t *const undo = undo_;
#endif
        uint16_t *const pending = pending_;
        uint16_t *const two = two_;

        for (;;) {
            while (pending_count_ > 0) {
                const int v = pending[--pending_count_];
                const ColourSet colour = possible[v];
                const int cv = lowest_bit_position(colour);
                const uint64_t v_dep = all_elim_dep(v);
                const int end = first_neighbour[v + 1];
                for (int i = first_neighbour[v]; i < end; i++) {
                    const int w = neighbour[i];
                    const ColourSet before = possible[w];
                    const ColourSet after = static_cast<ColourSet>(before & ~colour);
                    if (after == before)
                        continue;
                    if (after == 0) {
                        last_conf_deps_ = all_elim_dep(w) | v_dep;
                        if (domwdeg_) {
                            bump_wdeg(w, 4);
                            bump_wdeg(v, 1);
                        }
                        return false;
                    }
                    elim_deps_[static_cast<size_t>(w) * kMaxColours + static_cast<size_t>(cv)] = v_dep;
#ifndef FABSOLVER_BYTE_COPY
                    undo[undo_count_++] = static_cast<uint16_t>((w << kUndoShift) | before);
#endif
                    possible[w] = after;
                    if (is_single(after))
                        pending[pending_count_++] = static_cast<uint16_t>(w);
                    else if (pairs_ && pair_table[after])
                        two[two_count_++] = static_cast<uint16_t>(w);
                }
            }
            if (!pairs_ || two_count_ == 0)
                break;
            const int w = two[--two_count_];
            const ColourSet both = possible[w];
            if (!pair_table[both])
                continue;
            const uint64_t w_dep = all_elim_dep(w);
            const int end = first_triangle[w + 1];
            for (int i = first_triangle[w]; i < end; i++) {
                const int x = triangle_x[i];
                if (possible[x] != both)
                    continue;
                const int z = triangle_z[i];
                const ColourSet before = possible[z];
                const ColourSet after = static_cast<ColourSet>(before & ~both);
                if (after == before)
                    continue;
                const uint64_t p_dep = w_dep | all_elim_dep(x);
                if (after == 0) {
                    last_conf_deps_ = all_elim_dep(z) | p_dep;
                    if (domwdeg_) {
                        bump_wdeg(z, 4);
                        bump_wdeg(w, 2);
                    }
                    return false;
                }
                const ColourSet lost = static_cast<ColourSet>(before & both);
                for (int c = 0; c < options_.colours; c++) {
                    if ((lost >> c) & 1u)
                        elim_deps_[static_cast<size_t>(z) * kMaxColours + static_cast<size_t>(c)] = p_dep;
                }
#ifndef FABSOLVER_BYTE_COPY
                undo[undo_count_++] = static_cast<uint16_t>((z << kUndoShift) | before);
#endif
                possible[z] = after;
                if (is_single(after))
                    pending[pending_count_++] = static_cast<uint16_t>(z);
                else if (pair_table[after])
                    two[two_count_++] = static_cast<uint16_t>(z);
            }
        }
        pending_count_ = 0;
        two_count_ = 0;
        return true;
    }

    bool solve_cbj() {
        struct Frame {
            int vertex;
            ColourSet untried;
            int mark;
            bool no_fresh;
            uint64_t conflict_deps;
            bool sym_trimmed;
        };

        std::vector<Frame> stack;
        stack.reserve(256);
        for (;;) {
            const int v = choose_vertex();
            if (v < 0)
                return true;
            nodes_++;
            if ((nodes_ & 4095) == 0 && should_stop())
                return false;
            ColourSet untried = possible_[v];
            bool no_fresh = true;
            bool sym_trimmed = false;
            if (options_.sym) {
                no_fresh = !stack.empty() && stack.back().no_fresh;
                if (!no_fresh) {
                    const ColourSet fresh = fresh_colours(no_fresh);
                    const ColourSet trimmed = branch_colours(untried, fresh);
                    sym_trimmed = (trimmed != untried);
                    untried = trimmed;
                }
            }
            const int lvl = static_cast<int>(stack.size());
            const uint64_t init_deps = (lvl < 64 && !sym_trimmed) ? all_elim_dep(v) : ~0ULL;
            stack.push_back({v, untried, 0, no_fresh, init_deps, sym_trimmed});
            for (;;) {
                Frame &top = stack.back();
                const int cur_lvl = static_cast<int>(stack.size()) - 1;
                bool advanced = false;
                while (top.untried != 0) {
                    const ColourSet colour = next_colour(top.untried, top.vertex);
                    top.untried ^= colour;
                    top.mark = undo_mark();
                    pending_count_ = 0;
                    two_count_ = 0;
                    const uint64_t dmask = (cur_lvl < 64) ? (1ULL << cur_lvl) : ~0ULL;
                    if (restrict_cbj(top.vertex, colour, dmask) && propagate_cbj()) {
                        if (domwdeg_ || val_order_ == ValOrder::PhaseLcv)
                            phase_[static_cast<size_t>(top.vertex)] = colour;
                        advanced = true;
                        break;
                    }
                    undo_to(top.mark);
                    if (cur_lvl < 64 && last_conf_deps_ != ~0ULL) {
                        if (((last_conf_deps_ >> cur_lvl) & 1ULL) == 0ULL && !top.sym_trimmed) {
                            top.conflict_deps = last_conf_deps_;
                            top.untried = 0;
                            break;
                        }
                        top.conflict_deps |= last_conf_deps_;
                    } else {
                        top.conflict_deps = ~0ULL;
                    }
                    if (shared_.stop.load(std::memory_order_relaxed))
                        return false;
                }
                if (advanced)
                    break;

                const uint64_t failed_deps = top.conflict_deps;
                const bool failed_sym = top.sym_trimmed;
                stack.pop_back();
                if (stack.empty())
                    return false;
                if (cur_lvl < 64 && !failed_sym && failed_deps != ~0ULL) {
                    const uint64_t anc_deps = failed_deps & ((1ULL << cur_lvl) - 1ULL);
                    if (anc_deps == 0ULL) {
                        undo_to(stack[0].mark);
                        return false;
                    }
                    const int bj_lvl = highest_bit_64(anc_deps);
                    while (static_cast<int>(stack.size()) - 1 > bj_lvl)
                        stack.pop_back();
                    undo_to(stack.back().mark);
                    if (stack.back().conflict_deps != ~0ULL)
                        stack.back().conflict_deps |= anc_deps;
                } else {
                    undo_to(stack.back().mark);
                    stack.back().conflict_deps = ~0ULL;
                }
                if (shared_.stop.load(std::memory_order_relaxed))
                    return false;
            }
        }
    }

    ColourSet pick_lcv(ColourSet untried, int v) const {
        if (is_single(untried))
            return untried;
        int scores[kMaxColours] = {0};
        const ColourSet *const poss = possible_;
        const int start = graph_.first_neighbour[v];
        const int end = graph_.first_neighbour[v + 1];
        const uint16_t *const nbr = graph_.neighbour.data();
        for (int i = start; i < end; i++) {
            const ColourSet s = poss[nbr[i]];
            if ((s & (s - 1)) == 0)
                continue;
            const ColourSet common = static_cast<ColourSet>(s & untried);
            if (common == 0)
                continue;
            const int wt = (count_colours(s) == 2) ? 4 : 1;
            ColourSet m = common;
            while (m) {
                const int c = lowest_bit_position(m);
                scores[c] += wt;
                m = static_cast<ColourSet>(m & (m - 1));
            }
        }
        ColourSet m = untried;
        int best_c = lowest_bit_position(m);
        int best_sc = scores[best_c];
        m = static_cast<ColourSet>(m & (m - 1));
        while (m) {
            const int c = lowest_bit_position(m);
            if (scores[c] < best_sc) {
                best_sc = scores[c];
                best_c = c;
            }
            m = static_cast<ColourSet>(m & (m - 1));
        }
        return static_cast<ColourSet>(1u << best_c);
    }

    void prune_hot() {
        if (hot_verts_.size() <= 64)
            return;
        std::partial_sort(hot_verts_.begin(), hot_verts_.begin() + 64, hot_verts_.end(), [&](int a, int b) {
            return wdeg_[static_cast<size_t>(a)] != wdeg_[static_cast<size_t>(b)]
                       ? wdeg_[static_cast<size_t>(a)] > wdeg_[static_cast<size_t>(b)]
                       : a < b;
        });
        for (size_t i = 64; i < hot_verts_.size(); i++)
            in_hot_[static_cast<size_t>(hot_verts_[i])] = 0;
        hot_verts_.resize(64);
    }

    void bump_wdeg(int v, uint32_t delta) {
        wdeg_[static_cast<size_t>(v)] += delta;
        if (!in_hot_[static_cast<size_t>(v)]) {
            in_hot_[static_cast<size_t>(v)] = 1;
            hot_verts_.push_back(v);
            if (hot_verts_.size() >= 192)
                prune_hot();
        }
        if (wdeg_[static_cast<size_t>(v)] > (1u << 28)) {
            for (auto &w : wdeg_)
                w = (w >> 1) | 1u;
        }
    }

    ColourSet next_colour(ColourSet untried, int v = -1) {
        if (v >= 0 && (domwdeg_ || val_order_ == ValOrder::PhaseLcv)) {
            const ColourSet pref = static_cast<ColourSet>(untried & phase_[static_cast<size_t>(v)]);
            if (pref != 0)
                return lowest_colour(pref);
            if (val_order_ == ValOrder::PhaseLcv)
                return pick_lcv(untried, v);
        }
        if (!random_colours_ || is_single(untried))
            return lowest_colour(untried);
        const ColourSet first = lowest_colour(untried);
        const ColourSet rest_after = static_cast<ColourSet>(untried ^ first);
        if (is_single(rest_after))
            return (random_.next() & 1u) ? first : rest_after;
        int skip = static_cast<int>(random_.next() % static_cast<uint64_t>(count_bits(untried)));
        ColourSet rest = untried;
        while (skip-- > 0)
            rest = static_cast<ColourSet>(rest & (rest - 1)); // drop the lowest colour
        return lowest_colour(rest);
    }

    // Shrink the colour set of one vertex (the branching vertex, or a literal).
    bool restrict(int v, ColourSet remaining) {
        if (remaining == possible_[v])
            return true;

#ifndef FABSOLVER_BYTE_COPY
        undo_[undo_count_++] = static_cast<uint16_t>((v << kUndoShift) | possible_[v]);
#endif
        possible_[v] = remaining;

        if (remaining == 0)
            return false;
        if (is_single(remaining))
            pending_[pending_count_++] = static_cast<uint16_t>(v);
        else if (pairs_ && is_pair(remaining))
            two_[two_count_++] = static_cast<uint16_t>(v);
        return true;
    }

    // --pairs.  The propagation above plus one more rule: if two NEIGHBOURS both have exactly the same two colours
    // left, they take those two colours between them, so every common neighbour loses both.  (Plain propagation sees
    // that only after one of the two has been decided.)  A vertex is looked at when it comes down to two colours;
    // whichever of the two neighbours gets there later finds the other.  Like the plain rule this only removes colours
    // that no colouring below the current state can use, and the final sets do not depend on the order of the steps.
    bool propagate_with_pairs() {
        const uint16_t *const neighbour = graph_.neighbour.data();
        const int *const first_neighbour = graph_.first_neighbour.data();
        const int *const first_triangle = graph_.first_triangle.data();
        const uint16_t *const triangle_x = graph_.triangle_x.data();
        const uint16_t *const triangle_z = graph_.triangle_z.data();
        const uint8_t *const pair_table = kPairTable.cell;
        const uint8_t *const removal_classes = kSingleRemovalClasses.cell;

        ColourSet *const possible = possible_;
#ifndef FABSOLVER_BYTE_COPY
        uint16_t *const undo = undo_;
#endif
        uint16_t *const pending = pending_;
        uint16_t *const two = two_;
#ifndef FABSOLVER_BYTE_COPY
        int undo_count = undo_count_;
#endif
        int pending_count = pending_count_;
        int two_count = two_count_;

        for (;;) {
            while (pending_count > 0) {
                const int v = pending[--pending_count];
                const ColourSet colour = possible[v];

                const int end = first_neighbour[v + 1];
                for (int i = first_neighbour[v]; i < end; i++) {
                    const int w = neighbour[i];
                    const ColourSet before = possible[w];
                    const unsigned before_classes = removal_classes[before];
                    const ColourSet after = static_cast<ColourSet>(before & ~colour);
                    if (after == 0) {
#ifndef FABSOLVER_BYTE_COPY
                        undo_count_ = undo_count;
#endif
                        pending_count_ = pending_count;
                        if (domwdeg_) {
                            bump_wdeg(w, 4);
                            bump_wdeg(v, 1);
                        }
                        return false;
                    }

                    const bool changed = after != before;
#ifndef FABSOLVER_BYTE_COPY
                    undo[undo_count] = static_cast<uint16_t>((w << kUndoShift) | before);
                    undo_count += changed;
#endif
                    possible[w] = after;

                    const unsigned queue_classes = before_classes & (0u - static_cast<unsigned>(changed));
                    pending[pending_count] = static_cast<uint16_t>(w);
                    pending_count += static_cast<int>(queue_classes & 1u);
                    two[two_count] = static_cast<uint16_t>(w);
                    two_count += static_cast<int>(queue_classes >> 1);
                }
            }
            if (two_count == 0)
                break;

            const int w = two[--two_count];
            const ColourSet both = possible[w];
            if (!pair_table[both])
                continue; // it has lost another colour since
            const int end = first_triangle[w + 1];
            for (int i = first_triangle[w]; i < end; i++) {
                if (possible[triangle_x[i]] != both)
                    continue; // the neighbour x does not hold the same two colours
                const int z = triangle_z[i];
                const ColourSet before = possible[z];
                const ColourSet after = static_cast<ColourSet>(before & ~both);
                if (after == before)
                    continue;
                if (after == 0) {
#ifndef FABSOLVER_BYTE_COPY
                    undo_count_ = undo_count;
#endif
                    pending_count_ = pending_count;
                    if (domwdeg_) {
                        bump_wdeg(z, 4);
                        bump_wdeg(w, 2);
                    }
                    return false;
                }
#ifndef FABSOLVER_BYTE_COPY
                undo[undo_count++] = static_cast<uint16_t>((z << kUndoShift) | before);
#endif
                possible[z] = after;
                if (is_single(after))
                    pending[pending_count++] = static_cast<uint16_t>(z);
                else if (pair_table[after])
                    two[two_count++] = static_cast<uint16_t>(z);
            }
        }
#ifndef FABSOLVER_BYTE_COPY
        undo_count_ = undo_count;
#endif
        pending_count_ = 0;
        two_count_ = 0;
        return true;
    }

    // The inner loop of the whole program.  Every pending vertex has exactly one colour; take
    // that colour away from each neighbour.
    //
    // Store first, count afterwards: the undo entry and the pending entry are written to the
    // next free slot every time, and the two counters move on only if the entry is wanted
    // (the set really changed; it came down to one colour).  An entry that is not wanted is
    // simply overwritten by the next one.  This leaves the conflict as the only jump in the
    // loop, which processors predict well; the search itself is exactly as before.
    bool propagate() {
        const uint16_t *const neighbour = graph_.neighbour.data();
        const int *const first_neighbour = graph_.first_neighbour.data();

        // The colour sets are bytes, and a store through a byte pointer may, for all the compiler
        // knows, change any other object.  Kept as members, the two counters would be written to
        // memory and read back after every such store.  As locals they stay in registers.
        ColourSet *const possible = possible_;
#ifndef FABSOLVER_BYTE_COPY
        uint16_t *const undo = undo_;
#endif
        uint16_t *const pending = pending_;
#ifndef FABSOLVER_BYTE_COPY
        int undo_count = undo_count_;
#endif
        int pending_count = pending_count_;

        while (pending_count > 0) {
            const int v = pending[--pending_count];
            const ColourSet colour = possible[v];

            const int end = first_neighbour[v + 1];
            for (int i = first_neighbour[v]; i < end; i++) {
                const int w = neighbour[i];
                const ColourSet before = possible[w];
                const ColourSet after = static_cast<ColourSet>(before & ~colour);
                if (after == 0) { // conflict: w has no colour left
#ifndef FABSOLVER_BYTE_COPY
                    undo_count_ = undo_count;
#endif
                    pending_count_ = pending_count;
                    if (domwdeg_) {
                        bump_wdeg(w, 4);
                        bump_wdeg(v, 1);
                    }
                    return false;
                }

                const bool changed = after != before;
#ifndef FABSOLVER_BYTE_COPY
                undo[undo_count] = static_cast<uint16_t>((w << kUndoShift) | before);
                undo_count += changed;
#endif
                possible[w] = after;

                pending[pending_count] = static_cast<uint16_t>(w);
                pending_count += changed & is_single(after);
            }
        }
#ifndef FABSOLVER_BYTE_COPY
        undo_count_ = undo_count;
#endif
        pending_count_ = 0;
        return true;
    }

    // Fewest colours left; among those, the vertex of highest degree.  A vertex with two
    // colours cannot be beaten, so the scan stops there.
    FAB_INLINE int choose_by_degree() const {
        int best = -1;
        int best_size = kMaxColours + 1;
        for (int v : graph_.by_degree) {
            const int size = count_colours(possible_[v]);
            if (size < 2 || size >= best_size)
                continue;
            best = v;
            best_size = size;
            if (size == 2)
                break;
        }
        return best;
    }

    // Fewest colours left; among those, the vertex with the most undecided neighbours.
    // More work per node than the rule above (this was the first version's rule).
    FAB_INLINE int choose_by_undecided_neighbours() const {
        int best = -1;
        int best_size = kMaxColours + 1;
        int best_undecided = -1;
        for (int v = 0; v < graph_.vertex_count; v++) {
            const int size = count_colours(possible_[v]);
            if (size < 2 || size > best_size)
                continue;

            int undecided = 0;
            const int end = graph_.first_neighbour[v + 1];
            for (int i = graph_.first_neighbour[v]; i < end; i++) {
                if (!is_single(possible_[graph_.neighbour[i]]))
                    undecided++;
            }

            if (size < best_size || undecided > best_undecided) {
                best = v;
                best_size = size;
                best_undecided = undecided;
            }
        }
        return best;
    }

    FAB_INLINE bool should_stop() {
        if (shared_.stop.load(std::memory_order_relaxed))
            return true;
        if (shared_.seconds() > shared_.time_limit) {
            shared_.timed_out = true;
            shared_.stop = true;
            return true;
        }
        return false;
    }
};

#ifdef FABSOLVER_V7_BRIDGE
// ---------------------------------------------------------------------------------------------
// Each bit plane records which vertices can still take one colour. The bit
// positions follow graph_.by_degree, so the first set bit in a nonempty
// word selects the next vertex in degree order. The search also supports
// pair propagation and symmetry breaking for unused colours.
// ---------------------------------------------------------------------------------------------
class BitboardSearcher {
  public:
    BitboardSearcher(const Graph &graph, const Options &options, Shared &shared)
        : graph_(graph), shared_(shared), n_(graph.vertex_count), k_(options.colours),
          W_(sc::padded_words(std::max(1, graph.vertex_count))), pairs_(options.pairs),
          impact_(options.rule == BranchRule::Impact),
          random_colours_(options.seed != 0) {
        random_.state = options.seed * 0x9E3779B97F4A7C15ULL + 0x632BE59BD9B4E019ULL;
        rank_.assign(static_cast<size_t>(n_), 0);
        for (int r = 0; r < n_; r++)
            rank_[static_cast<size_t>(graph_.by_degree[static_cast<size_t>(r)])] = r;

        adj_bits_.assign(static_cast<size_t>(n_) * static_cast<size_t>(W_), 0ULL);
        valid_.assign(static_cast<size_t>(W_), 0ULL);
        for (int r = 0; r < n_; r++) {
            valid_[static_cast<size_t>(r >> 6)] |= (1ULL << (r & 63));
            const int orig = graph_.by_degree[static_cast<size_t>(r)];
            sc::u64 *row = adj_bits_.data() + static_cast<size_t>(r) * static_cast<size_t>(W_);
            for (int i = graph_.first_neighbour[orig]; i < graph_.first_neighbour[orig + 1]; i++) {
                const int q = rank_[static_cast<size_t>(graph_.neighbour[i])];
                row[q >> 6] |= (1ULL << (q & 63));
            }
        }

        state_words_ = (k_ + 1 + (pairs_ ? 1 : 0)) * W_;
        cur_.assign(static_cast<size_t>(state_words_), 0ULL);
        stack_.assign(static_cast<size_t>(n_ + 2) * static_cast<size_t>(state_words_), 0ULL);
        zero_.assign(static_cast<size_t>(W_), 0ULL);
        unit_.assign(static_cast<size_t>(W_), 0ULL);
        pair_.assign(static_cast<size_t>(W_), 0ULL);
        triple_.assign(static_cast<size_t>(W_), 0ULL);
        scratch1_.assign(static_cast<size_t>(W_), 0ULL);
        scratch2_.assign(static_cast<size_t>(W_), 0ULL);
    }

    uint64_t nodes() const {
        return nodes_;
    }

    void load(const std::vector<ColourSet> &state) {
        std::fill(cur_.begin(), cur_.end(), 0ULL);
        for (int r = 0; r < n_; r++) {
            const ColourSet cs = state[static_cast<size_t>(graph_.by_degree[static_cast<size_t>(r)])];
            const int w = r >> 6;
            const sc::u64 bit = 1ULL << (r & 63);
            for (int c = 0; c < k_; c++) {
                if ((cs >> c) & 1u)
                    plane(c)[w] |= bit;
            }
        }
        consistent_ = propagate_planes();
    }

    std::vector<ColourSet> snapshot() const {
        std::vector<ColourSet> out(static_cast<size_t>(n_), 0);
        for (int r = 0; r < n_; r++) {
            out[static_cast<size_t>(graph_.by_degree[static_cast<size_t>(r)])] = domain_of(r);
        }
        return out;
    }

    bool solve() {
        if (!consistent_)
            return false;
        return solve_rec(0, false, true);
    }

    bool solve_sym(bool no_fresh = false) {
        if (!consistent_)
            return false;
        return solve_rec(0, true, no_fresh);
    }

  private:
    const Graph &graph_;
    Shared &shared_;
    int n_ = 0;
    int k_ = 0;
    int W_ = 0;
    int state_words_ = 0;
    bool pairs_ = false;
    bool impact_ = false;
    bool random_colours_ = false;
    bool consistent_ = true;
    uint64_t nodes_ = 0;
    SplitMix64 random_{0};

    std::vector<int> rank_;
    std::vector<sc::u64> adj_bits_;
    std::vector<sc::u64> valid_;
    std::vector<sc::u64> cur_;
    std::vector<sc::u64> stack_;
    std::vector<sc::u64> zero_, unit_, pair_, triple_, scratch1_, scratch2_;

    FAB_INLINE sc::u64 *plane(int c) {
        return cur_.data() + static_cast<size_t>(c) * static_cast<size_t>(W_);
    }

    FAB_INLINE const sc::u64 *plane(int c) const {
        return cur_.data() + static_cast<size_t>(c) * static_cast<size_t>(W_);
    }

    FAB_INLINE sc::u64 *done_unit() {
        return cur_.data() + static_cast<size_t>(k_) * static_cast<size_t>(W_);
    }

    FAB_INLINE sc::u64 *done_pair() {
        return cur_.data() + static_cast<size_t>(k_ + 1) * static_cast<size_t>(W_);
    }

    FAB_INLINE const sc::u64 *adj(int r) const {
        return adj_bits_.data() + static_cast<size_t>(r) * static_cast<size_t>(W_);
    }

    FAB_INLINE ColourSet domain_of(int r) const {
        const int w = r >> 6;
        const int b = r & 63;
        ColourSet cs = 0;
        for (int c = 0; c < k_; c++) {
            if ((plane(c)[w] >> b) & 1ULL)
                cs = static_cast<ColourSet>(cs | (1u << c));
        }
        return cs;
    }

    FAB_INLINE bool compute_vertical() {
        if (k_ == 4) {
            return sc::vertical_count_k4(plane(0), plane(1), plane(2), plane(3), valid_.data(), W_, unit_.data(),
                                         pair_.data(), triple_.data());
        }
        const sc::u64 *ptrs[kMaxColours];
        for (int c = 0; c < k_; c++)
            ptrs[c] = plane(c);
        sc::vertical_count(ptrs, k_, W_, zero_.data(), unit_.data(), pair_.data(), triple_.data());
        sc::u64 any_z = 0;
        for (int w = 0; w < W_; w++) {
            const sc::u64 vld = valid_[static_cast<size_t>(w)];
            any_z |= (zero_[static_cast<size_t>(w)] & vld);
            unit_[static_cast<size_t>(w)] &= vld;
            pair_[static_cast<size_t>(w)] &= vld;
            triple_[static_cast<size_t>(w)] &= vld;
        }
        return any_z == 0;
    }

    bool propagate_planes() {
        sc::u64 *const du = done_unit();
        sc::u64 *const dp = pairs_ ? done_pair() : nullptr;

        for (;;) {
            if (!compute_vertical())
                return false;

            bool unit_changed = false;
            for (;;) {
                bool round_hit = false;
                for (int w = 0; w < W_; w++) {
                    sc::u64 remaining_bits = unit_[static_cast<size_t>(w)] & ~du[w];
                    while (remaining_bits) {
                        const int b = sc::ctz64(remaining_bits);
                        remaining_bits &= (remaining_bits - 1);
                        const int r = (w << 6) + b;
                        du[w] |= (1ULL << b);
                        int vc = -1;
                        for (int c = 0; c < k_; c++) {
                            if ((plane(c)[w] >> b) & 1ULL) {
                                vc = c;
                                break;
                            }
                        }
                        if (vc < 0)
                            return false;
                        if (sc::andnot_words_changed(plane(vc), adj(r), W_)) {
                            round_hit = true;
                            unit_changed = true;
                        }
                    }
                }
                if (!round_hit)
                    break;
                if (!compute_vertical())
                    return false;
            }

            if (!pairs_)
                return true;

            bool pair_changed = false;
            for (int w = 0; w < W_; w++) {
                sc::u64 todo_p = pair_[static_cast<size_t>(w)] & ~dp[w];
                while (todo_p) {
                    const int b = sc::ctz64(todo_p);
                    todo_p &= (todo_p - 1);
                    const int r = (w << 6) + b;
                    dp[w] |= (1ULL << b);
                    const ColourSet dm = domain_of(r);
                    if (!is_pair(dm))
                        continue;
                    const int c1 = lowest_bit_position(dm);
                    const int c2 = lowest_bit_position(static_cast<ColourSet>(dm ^ (1u << c1)));
                    if (!sc::and4_words(adj(r), pair_.data(), plane(c1), plane(c2), scratch1_.data(), W_))
                        continue;
                    for (int wi = 0; wi < W_; wi++) {
                        sc::u64 sp = scratch1_[static_cast<size_t>(wi)];
                        while (sp) {
                            const int xb = sc::ctz64(sp);
                            sp &= (sp - 1);
                            const int x = (wi << 6) + xb;
                            if (sc::and_words(adj(r), adj(x), scratch2_.data(), W_)) {
                                if (sc::andnot_words_changed(plane(c1), scratch2_.data(), W_))
                                    pair_changed = true;
                                if (sc::andnot_words_changed(plane(c2), scratch2_.data(), W_))
                                    pair_changed = true;
                            }
                        }
                    }
                }
            }
            if (!pair_changed)
                return true;
            (void)unit_changed;
        }
    }

    // Same eight candidates and degree-order tie break as Searcher.
    // A shared colour counts once per open neighbour, four times for a pair.
    int pair_impact(int r) const {
        const ColourSet domain = domain_of(r);
        const int a = lowest_bit_position(domain);
        const int b = lowest_bit_position(static_cast<ColourSet>(domain ^ (1u << a)));
        int score = 0;
        for (int w = 0; w < W_; ++w) {
            const auto open = adj(r)[w] & ~unit_[w];
            if (!open)
                continue;
            const auto paired = open & pair_[w];
            for (int c : {a, b})
                score += std::popcount(open & plane(c)[w]) + 3 * std::popcount(paired & plane(c)[w]);
        }
        return score;
    }

    FAB_INLINE int choose_vertex() const {
        int chosen = -1, high = -1, examined = 0;
        for (int w = 0; w < W_; ++w) {
            for (auto pm = pair_[w]; pm; pm &= pm - 1) {
                const int r = (w << 6) + sc::ctz64(pm);
                if (!impact_)
                    return r;
                const int score = pair_impact(r);
                if (score > high) {
                    high = score;
                    chosen = r;
                }
                if (++examined == 8)
                    return chosen;
            }
        }
        if (chosen >= 0)
            return chosen;
        if (k_ >= 3) {
            for (int w = 0; w < W_; w++) {
                const sc::u64 tm = triple_[static_cast<size_t>(w)];
                if (tm)
                    return (w << 6) + sc::ctz64(tm);
            }
        }
        int best = -1;
        int best_sz = k_ + 1;
        for (int w = 0; w < W_; w++) {
            sc::u64 und = valid_[static_cast<size_t>(w)] & ~unit_[static_cast<size_t>(w)];
            while (und) {
                const int b = sc::ctz64(und);
                und &= (und - 1);
                const int r = (w << 6) + b;
                const int sz = count_colours(domain_of(r));
                if (sz >= 2 && sz < best_sz) {
                    best = r;
                    best_sz = sz;
                    if (best_sz == 4)
                        return best;
                }
            }
        }
        return best;
    }

    ColourSet fresh_colours(bool &permanently_none) const {
        const ColourSet all = static_cast<ColourSet>((1u << k_) - 1);
        ColourSet used = 0;
        ColourSet open = all;
        for (int c = 0; c < k_; c++) {
            const sc::u64 *pc = plane(c);
            sc::u64 any_u = 0;
            sc::u64 miss_open = 0;
            for (int w = 0; w < W_; w++) {
                const sc::u64 u = unit_[static_cast<size_t>(w)];
                const sc::u64 und = valid_[static_cast<size_t>(w)] & ~u;
                any_u |= (pc[w] & u);
                miss_open |= (~pc[w] & und);
            }
            if (any_u)
                used = static_cast<ColourSet>(used | (1u << c));
            if (miss_open)
                open = static_cast<ColourSet>(open & ~(1u << c));
        }
        const ColourSet unused = static_cast<ColourSet>(all & ~used);
        const ColourSet fresh = static_cast<ColourSet>(open & unused);
        permanently_none = (fresh == 0) || (count_bits(unused) <= 1);
        return fresh;
    }

    ColourSet next_colour(ColourSet untried) {
        if (!random_colours_ || is_single(untried))
            return lowest_colour(untried);
        const ColourSet first = lowest_colour(untried);
        const ColourSet rest_after = static_cast<ColourSet>(untried ^ first);
        if (is_single(rest_after))
            return (random_.next() & 1u) ? first : rest_after;
        int skip = static_cast<int>(random_.next() % static_cast<uint64_t>(count_bits(untried)));
        ColourSet rest = untried;
        while (skip-- > 0)
            rest = static_cast<ColourSet>(rest & (rest - 1));
        return lowest_colour(rest);
    }

    FAB_INLINE bool should_stop() {
        if (shared_.stop.load(std::memory_order_relaxed))
            return true;
        if (shared_.seconds() > shared_.time_limit) {
            shared_.timed_out = true;
            shared_.stop = true;
            return true;
        }
        return false;
    }

    bool solve_rec(int depth, bool sym_mode, bool no_fresh) {
        const int r = choose_vertex();
        if (r < 0)
            return true;

        nodes_++;
        if ((nodes_ & 4095) == 0 && should_stop())
            return false;

        ColourSet untried = domain_of(r);
        bool child_no_fresh = no_fresh;
        if (sym_mode && !child_no_fresh) {
            const ColourSet fresh = fresh_colours(child_no_fresh);
            untried = Searcher::branch_colours(untried, fresh);
        }

        sc::u64 *const saved = stack_.data() + static_cast<size_t>(depth) * static_cast<size_t>(state_words_);
        const size_t nbytes = static_cast<size_t>(state_words_) * sizeof(sc::u64);
        std::memcpy(saved, cur_.data(), nbytes);

        const int rw = r >> 6;
        const sc::u64 rbit = 1ULL << (r & 63);
        bool first_branch = true;

        while (untried != 0) {
            if (!first_branch)
                std::memcpy(cur_.data(), saved, nbytes);
            first_branch = false;

            const ColourSet colour = next_colour(untried);
            untried ^= colour;
            const int vc = lowest_bit_position(colour);

            for (int c = 0; c < k_; c++) {
                if (c != vc)
                    plane(c)[rw] &= ~rbit;
            }
            done_unit()[rw] |= rbit;
            sc::andnot_words(plane(vc), adj(r), W_);
            if (propagate_planes()) {
                if (solve_rec(depth + 1, sym_mode, child_no_fresh))
                    return true;
            }
            if (shared_.stop.load(std::memory_order_relaxed))
                return false;
        }
        return false;
    }
};

// Use the bitboard path only for supported graph sizes, branching rules and thread counts.
static bool should_use_bitboard_dfs(const Graph &graph, const Options &options) {
    if (options.bitboard_dfs == BitboardMode::Off)
        return false;
    if (graph.vertex_count <= 0 || graph.vertex_count > kMaxVertices || options.colours > kMaxColours)
        return false;
    if (options.cbj || options.val_order != ValOrder::Default)
        return false;
    if (options.bitboard_dfs == BitboardMode::On)
        return options.rule == BranchRule::Degree || options.rule == BranchRule::Impact;
    return options.rule == BranchRule::Degree && options.threads == 1 && !options.pairs && options.colours == 4 && graph.vertex_count >= 256
           && graph.vertex_count <= 512;
}
#endif  // FABSOLVER_V7_BRIDGE

#ifndef FABSOLVER_NO_MODES
// ---------------------------------------------------------------------------------------------
// Keep certificate and checkpoint traversal separate from the normal DFS path.

class CheckpointSearcher : public Searcher {
  public:
    CheckpointSearcher(const Graph &graph, const Options &options, Shared &shared, std::atomic<bool> *pause = nullptr)
        : Searcher(graph, options, shared), pause_(pause), record_(new unsigned char[kRecordBytes]) {}

    // --certificate.  solve() plus one record per branching node: the vertex, two bytes, low byte first.
    // Colours are tried lowest first (the mode refuses --seed), which is the order the checker uses.
    void record_into(FILE *file) {
        record_file_ = file;
        record_used_ = 0;
        record_failed_ = false;
    }

    // False if a write failed at any time since record_into().
    bool finish_record() {
        if (record_used_ > 0 && fwrite(record_.get(), 1, record_used_, record_file_) != record_used_)
            record_failed_ = true;
        record_used_ = 0;
        record_file_ = nullptr;
        return !record_failed_;
    }

    bool solve_recording(bool no_fresh = false) {
        const int v = choose_vertex();
        if (v < 0)
            return true;

        nodes_++;
        if ((nodes_ & 4095) == 0 && should_stop())
            return false;

        record_[record_used_++] = static_cast<unsigned char>(v & 255);
        record_[record_used_++] = static_cast<unsigned char>(v >> 8);
        if (record_used_ == kRecordBytes) {
            if (fwrite(record_.get(), 1, record_used_, record_file_) != record_used_)
                record_failed_ = true;
            record_used_ = 0;
        }

        ColourSet untried = possible_[v];
        bool child_no_fresh = true;
        if (options_.sym) {
            child_no_fresh = no_fresh;
            if (!child_no_fresh) {
                const ColourSet fresh = fresh_colours(child_no_fresh);
                untried = branch_colours(untried, fresh);
            }
        }
        while (untried != 0) {
            const ColourSet colour = lowest_colour(untried);
            untried ^= colour;

            const int mark = undo_mark();
            if (restrict_and_propagate(v, colour) && solve_recording(child_no_fresh))
                return true;
            undo_to(mark);

            if (shared_.stop.load(std::memory_order_relaxed))
                return false;
        }
        return false;
    }

    // --checkpoint.  The same search with an allowance of nodes.  Returns
    //   0  the current state has no colouring (searched to the end),
    //   1  a full colouring is in possible_[],
    //   2  handed back: `open` has received states that together cover exactly the part of the current state that
    //      was not searched.  Why exactly: a node that is not expanded is saved whole (and not counted); on the way
    //      up, each node on the path has finished the children before the one that handed back, that one has saved
    //      its own remainder, and every colour not yet tried is saved as a propagated state unless it is a conflict
    //      (a conflict has nothing left to search).  Those cases are disjoint and together they are the node.
    int solve_within(uint64_t &allowance, std::vector<std::vector<ColourSet>> &open, bool no_fresh = false) {
        const int v = choose_vertex();
        if (v < 0)
            return 1;

        if (allowance == 0 || (pause_ && pause_->load(std::memory_order_relaxed))
            || ((nodes_ & 1023u) == 0 && should_stop())) {
            open.push_back(snapshot());
            return 2;
        }
        allowance--;
        nodes_++;

        ColourSet untried = possible_[v];
        bool child_no_fresh = true;
        if (options_.sym) {
            child_no_fresh = no_fresh;
            if (!child_no_fresh) {
                const ColourSet fresh = fresh_colours(child_no_fresh);
                untried = branch_colours(untried, fresh);
            }
        }
        while (untried != 0) {
            const ColourSet colour = lowest_colour(untried);
            untried ^= colour;

            const int mark = undo_mark();
            int outcome = 0;
            if (restrict_and_propagate(v, colour))
                outcome = solve_within(allowance, open, child_no_fresh);
            if (outcome == 1)
                return 1;
            undo_to(mark);

            if (outcome == 2) {
                while (untried != 0) {
                    const ColourSet sibling = lowest_colour(untried);
                    untried ^= sibling;
                    const int sibling_mark = undo_mark();
                    if (restrict_and_propagate(v, sibling))
                        open.push_back(snapshot());
                    undo_to(sibling_mark);
                }
                return 2;
            }
        }
        return 0;
    }

    // Keep sibling states local until an idle worker sets work_needed.
    // Return codes
    //   0  no colouring (subtree completely refuted),
    //   1  complete colouring in possible_[],
    //   2  handed back exact disjoint remainder into `open`,
    //   3  stopped early (shared_.stop or time_limit).
    int solve_within_steal(std::atomic<bool> &work_needed, uint64_t &job_nodes,
                           std::vector<std::vector<ColourSet>> &open, bool no_fresh = false) {
        const int v = choose_vertex();
        if (v < 0)
            return 1;

        if ((nodes_ & 4095) == 0) {
            if (should_stop())
                return 3;
            if (job_nodes >= 4096 && work_needed.load(std::memory_order_relaxed)
                && work_needed.exchange(false, std::memory_order_acq_rel)) {
                open.push_back(snapshot());
                return 2;
            }
        }
        nodes_++;
        job_nodes++;

        ColourSet untried = possible_[v];
        bool child_no_fresh = true;
        if (options_.sym) {
            child_no_fresh = no_fresh;
            if (!child_no_fresh) {
                const ColourSet fresh = fresh_colours(child_no_fresh);
                untried = branch_colours(untried, fresh);
            }
        }
        while (untried != 0) {
            const ColourSet colour = lowest_colour(untried);
            untried ^= colour;

            const int mark = undo_mark();
            int outcome = 0;
            if (restrict_and_propagate(v, colour))
                outcome = solve_within_steal(work_needed, job_nodes, open, child_no_fresh);
            if (outcome == 1 || outcome == 3)
                return outcome;
            undo_to(mark);

            if (outcome == 2) {
                while (untried != 0) {
                    const ColourSet sibling = lowest_colour(untried);
                    untried ^= sibling;
                    const int sibling_mark = undo_mark();
                    if (restrict_and_propagate(v, sibling))
                        open.push_back(snapshot());
                    undo_to(sibling_mark);
                }
                return 2;
            }
            if (shared_.stop.load(std::memory_order_relaxed))
                return 3;
        }
        return 0;
    }

  private:
    static const size_t kRecordBytes = 65536;
    std::atomic<bool> *pause_;                // --checkpoint: set = hand the work back
    std::unique_ptr<unsigned char[]> record_; // --certificate: records waiting to be written
    FILE *record_file_ = nullptr;
    size_t record_used_ = 0;
    bool record_failed_ = false;
};
#endif  // FABSOLVER_NO_MODES

// ---------------------------------------------------------------------------------------------
// Reading the literals (pins and cube).
// ---------------------------------------------------------------------------------------------

// Returns false on a bad file; `consistent` says whether the literals left every vertex a colour.
// `colour_in` gives the colour number inside the solver for each colour of the input (see --seed).
bool apply_literals(const std::string &path, const Graph &graph, int colours, const std::vector<int> &colour_in,
                    Searcher &root, bool &consistent) {
    consistent = true;
    if (path.empty())
        return true;

    std::ifstream in(path);
    if (!in) {
        fprintf(stderr, "cannot read %s\n", path.c_str());
        return false;
    }

    const long largest = static_cast<long>(graph.vertex_count) * colours;
    std::string token;
    while (in >> token) {
        char *end = nullptr;
        const long literal = strtol(token.c_str(), &end, 10);
        if (*end != 0) {
            fprintf(stderr, "%s: \"%s\" is not a literal\n", path.c_str(), token.c_str());
            return false;
        }
        if (literal == 0)
            continue; // DIMACS terminator, harmless here
        if (literal < -largest || literal > largest) {
            fprintf(stderr, "literal %ld is outside 1..%ld (the graph has %d vertices)\n", literal, largest,
                    graph.vertex_count);
            return false;
        }

        const long variable = (literal > 0 ? literal : -literal) - 1;
        const int named_vertex = static_cast<int>(variable / colours);
        const int vertex = graph.internal_of.empty() ? named_vertex : graph.internal_of[named_vertex];
        const int colour = colour_in[static_cast<int>(variable % colours)];

        const ColourSet bit = static_cast<ColourSet>(1u << colour);
        const ColourSet now = root.possible(vertex);
        const ColourSet remaining =
            literal > 0 ? static_cast<ColourSet>(now & bit) : static_cast<ColourSet>(now & ~bit);
        if (!root.restrict_and_propagate(vertex, remaining))
            consistent = false;
    }
    if (in.bad() || !in.eof()) {
        fprintf(stderr, "error reading %s\n", path.c_str());
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------------------------
// Cutting the tree into sub-problems, and the worker pool.
// ---------------------------------------------------------------------------------------------

// Expand the tree level by level (every open state branches once per round) until there are at
// least `wanted` states.  Each state is a full table of colour sets, already propagated.
// Returns true if a complete colouring turned up on the way (it is stored in `shared`).
bool split_tree(Searcher &root, size_t wanted, std::vector<std::vector<ColourSet>> &open, uint64_t &split_nodes,
                Shared &shared) {
    while (!open.empty() && open.size() < wanted) {
        if (shared.stop.load(std::memory_order_relaxed)) {
            shared.dfs_aborted.store(true, std::memory_order_release);
            return false;
        }
        std::vector<std::vector<ColourSet>> next;

        for (const auto &state : open) {
            if (shared.stop.load(std::memory_order_relaxed)) {
                shared.dfs_aborted.store(true, std::memory_order_release);
                return false;
            }
            root.load(state);
            const int v = root.choose_vertex();
            if (v < 0) {
                shared.dfs_found_colouring.store(true, std::memory_order_release);
                std::lock_guard<std::mutex> lock(shared.colouring_mutex);
                if (!shared.found) {
                    shared.colouring = state;
                    shared.found = true;
                    shared.found_atomic.store(true, std::memory_order_relaxed);
                }
                shared.stop.store(true, std::memory_order_release);
                return true;
            }

            split_nodes++;
            if ((split_nodes & 1023) == 0 && shared.seconds() > shared.time_limit) {
                shared.timed_out = true;
                shared.dfs_aborted.store(true, std::memory_order_release);
                shared.stop = true;
                return false;
            }
            ColourSet untried = root.possible(v);
            if (root.sym())
                untried = Searcher::branch_colours(untried, root.fresh_colours());
            while (untried != 0) {
                const ColourSet colour = lowest_colour(untried);
                untried ^= colour;

                const int mark = root.undo_mark();
                if (root.restrict_and_propagate(v, colour))
                    next.push_back(root.snapshot());
                root.undo_to(mark);
            }
        }
        open.swap(next);
    }
    return false;
}

struct TabuHandoff {
    std::mutex mu;
    std::condition_variable cv;
    bool ready = false;
    bool join_dfs = false;
    int in_dfs = 0;
    int transitioned = 0;
    double pool_start = 0.0;
    const std::vector<std::vector<ColourSet>> *jobs = nullptr;
    const std::vector<uint32_t> *order = nullptr;
    std::atomic<size_t> *next_job = nullptr;
    std::atomic<size_t> *completed_jobs = nullptr;
};

inline bool check_tabu_dfs_contradiction(bool consistent, const Shared &shared) {
    if (consistent && !shared.dfs_aborted.load(std::memory_order_acquire)
        && !shared.timed_out.load(std::memory_order_acquire) && shared.closed_all_jobs.load(std::memory_order_acquire)
        && !shared.dfs_found_colouring.load(std::memory_order_acquire) && shared.found) {
        fprintf(stderr, "INTERNAL ERROR: verified tabu colouring contradicts exhaustive DFS UNSAT\n");
        return true;
    }
    return false;
}

inline bool should_yield_aux_lanes(size_t done, size_t total, const Shared &shared) {
    if (shared.found_atomic.load(std::memory_order_relaxed))
        return false;
    const double sec = shared.seconds();
    if (sec >= 300.0)
        return true;
    if (total < 16)
        return false;
    return (done * 4 >= total * 3) || (done * 4 >= total && sec >= 40.0);
}

inline bool should_yield_aux_tier1(size_t done, size_t total, const Shared &shared) {
    if (shared.found_atomic.load(std::memory_order_relaxed))
        return false;
    return shared.seconds() >= 60.0 || should_yield_aux_lanes(done, total, shared);
}

inline std::vector<uint32_t> build_shard_manifest_and_slice(const std::vector<std::vector<ColourSet>> &jobs,
                                                            const std::vector<int> &internal_of,
                                                            const std::vector<uint32_t> &global_order,
                                                            const lan::ShardSpec &shard, Shared &shared) {
    uint64_t mhash = 0xcbf29ce484222325ULL;
    mhash = lan::fnv1a_mix(mhash, static_cast<uint64_t>(jobs.size()));
    const int n = jobs.empty() ? 0 : static_cast<int>(jobs[0].size());
    for (uint32_t idx : global_order) {
        mhash = lan::fnv1a_mix(mhash, static_cast<uint64_t>(idx));
        const auto &st = jobs[idx];
        for (int rv = 0; rv < n; rv++) {
            const int iv = internal_of.empty() ? rv : internal_of[static_cast<size_t>(rv)];
            const uint8_t mask = static_cast<uint8_t>(st[static_cast<size_t>(iv)]);
            if ((mask & (mask - 1u)) == 0u || mask == 0u) {
                mhash = lan::fnv1a_mix(mhash, (static_cast<uint64_t>(rv) << 8) | mask);
            }
        }
    }
    shared.shard_manifest_hash = mhash;
    shared.shard_total_jobs = jobs.size();
    std::vector<uint32_t> sliced = shard.select_indices(global_order);
    shared.shard_assigned_jobs = sliced.size();
    return sliced;
}

void run_workers(const Graph &graph, const Options &options, Shared &shared,
                 const std::vector<std::vector<ColourSet>> &jobs, TabuHandoff *handoff = nullptr) {
    if (jobs.empty() || shared.stop.load(std::memory_order_acquire)) {
        if (!jobs.empty() && shared.stop.load(std::memory_order_acquire)) {
            shared.dfs_aborted.store(true, std::memory_order_release);
        }
        return;
    }
    std::atomic<size_t> next_job{0};
    std::atomic<size_t> completed_jobs{0};

    std::vector<uint32_t> global_order(jobs.size());
    for (size_t i = 0; i < global_order.size(); i++)
        global_order[i] = static_cast<uint32_t>(i);
    if ((options.spread || options.engine == EngineMode::Race || options.shard.active()) && global_order.size() > 2) {
        int bits = 0;
        while ((static_cast<size_t>(1) << bits) < global_order.size())
            bits++;
        auto reversed = [bits](uint32_t x) {
            uint32_t r = 0;
            for (int b = 0; b < bits; b++)
                if ((x >> b) & 1u)
                    r |= 1u << (bits - 1 - b);
            return r;
        };
        std::stable_sort(global_order.begin(), global_order.end(), [&](uint32_t a, uint32_t b) {
            return reversed(a) < reversed(b);
        });
    }
    std::vector<uint32_t> order =
        build_shard_manifest_and_slice(jobs, graph.internal_of, global_order, options.shard, shared);
    if (order.empty()) {
        if (handoff != nullptr) {
            {
                std::lock_guard<std::mutex> lock(handoff->mu);
                handoff->join_dfs = false;
                handoff->ready = true;
            }
            handoff->cv.notify_all();
        }
        shared.closed_all_jobs.store(true, std::memory_order_release);
        return;
    }
    const int worker_count = std::max(1, std::min(options.threads, static_cast<int>(order.size())));

    const double pool_start = shared.seconds();
    if (handoff != nullptr) {
        std::lock_guard<std::mutex> lock(handoff->mu);
        handoff->pool_start = pool_start;
        handoff->jobs = &jobs;
        handoff->order = &order;
        handoff->next_job = &next_job;
        handoff->completed_jobs = &completed_jobs;
        handoff->join_dfs = true;
        handoff->ready = true;
        handoff->cv.notify_all();
    }

    auto worker = [&](int wid) {
        Options w_opts = options;
        if (w_opts.engine == EngineMode::Race) {
            w_opts.seed = options.seed ^ (static_cast<uint64_t>(wid + 1) * 0x517CC1B727220A95ULL);
            if (w_opts.seed == 0)
                w_opts.seed = static_cast<uint64_t>(wid + 1);
        }
#ifdef FABSOLVER_V7_BRIDGE
        if (should_use_bitboard_dfs(graph, w_opts)) {
            std::unique_ptr<BitboardSearcher> searcher(new BitboardSearcher(graph, w_opts, shared));
            const bool use_sym = w_opts.sym;
            double busy = 0;
            double longest = 0;

            for (;;) {
                const size_t turn = next_job.fetch_add(1);
                if (turn >= order.size())
                    break;
                if (shared.stop.load(std::memory_order_acquire)) {
                    shared.dfs_aborted.store(true, std::memory_order_release);
                    break;
                }
                const size_t job = order[turn];

                const double job_start = shared.seconds();
                searcher->load(jobs[job]);
                const bool found = use_sym ? searcher->solve_sym(false) : searcher->solve();
                const double job_seconds = shared.seconds() - job_start;
                busy += job_seconds;
                if (job_seconds > longest)
                    longest = job_seconds;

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
                } else if (shared.stop.load(std::memory_order_acquire)
                           || shared.timed_out.load(std::memory_order_acquire)) {
                    shared.dfs_aborted.store(true, std::memory_order_release);
                } else {
                    const size_t done = completed_jobs.fetch_add(1, std::memory_order_acq_rel) + 1;
                    if (should_yield_aux_tier1(done, order.size(), shared)) {
                        shared.aux_tier1_stop.store(true, std::memory_order_release);
                    }
                    if (should_yield_aux_lanes(done, order.size(), shared)) {
                        shared.aux_stop.store(true, std::memory_order_release);
                    }
                }
            }

            shared.nodes += searcher->nodes();
            std::lock_guard<std::mutex> lock(shared.colouring_mutex);
            shared.busy_seconds += busy;
            if (longest > shared.longest_job)
                shared.longest_job = longest;
            return;
        }
#endif
        // A searcher holds large arrays, so it lives on the heap, one per thread.
        std::unique_ptr<Searcher> searcher(new Searcher(graph, w_opts, shared));
        const bool use_sym = w_opts.sym;
        double busy = 0;
        double longest = 0;

        for (;;) {
            const size_t turn = next_job.fetch_add(1);
            if (turn >= order.size())
                break;
            if (shared.stop.load(std::memory_order_acquire)) {
                shared.dfs_aborted.store(true, std::memory_order_release);
                break;
            }
            const size_t job = order[turn];

            const double job_start = shared.seconds();
            searcher->load(jobs[job]);
            const bool found = use_sym ? searcher->solve_sym(false) : searcher->solve();
            const double job_seconds = shared.seconds() - job_start;
            busy += job_seconds;
            if (job_seconds > longest)
                longest = job_seconds;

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
            } else if (shared.stop.load(std::memory_order_acquire)
                       || shared.timed_out.load(std::memory_order_acquire)) {
                shared.dfs_aborted.store(true, std::memory_order_release);
            } else {
                const size_t done = completed_jobs.fetch_add(1, std::memory_order_acq_rel) + 1;
                if (should_yield_aux_tier1(done, order.size(), shared)) {
                    shared.aux_tier1_stop.store(true, std::memory_order_release);
                }
                if (should_yield_aux_lanes(done, order.size(), shared)) {
                    shared.aux_stop.store(true, std::memory_order_release);
                }
            }
        }

        shared.nodes += searcher->nodes();
        std::lock_guard<std::mutex> lock(shared.colouring_mutex);
        shared.busy_seconds += busy;
        if (longest > shared.longest_job)
            shared.longest_job = longest;
    };

    std::vector<std::thread> pool;
    for (int i = 0; i < worker_count; i++)
        pool.emplace_back(worker, i);
    for (auto &thread : pool)
        thread.join();

    int extra_workers = 0;
    if (handoff != nullptr) {
        std::unique_lock<std::mutex> lock(handoff->mu);
        handoff->join_dfs = false;
        handoff->cv.wait(lock, [&]() {
            return handoff->in_dfs == 0;
        });
        extra_workers = handoff->transitioned;
    }
    if (!shared.dfs_aborted.load(std::memory_order_acquire) && !shared.timed_out.load(std::memory_order_acquire)
        && !shared.dfs_found_colouring.load(std::memory_order_acquire)
        && completed_jobs.load(std::memory_order_acquire) == order.size()) {
        shared.closed_all_jobs.store(true, std::memory_order_release);
    }
    shared.busy_threads = worker_count + extra_workers;
    shared.pool_seconds = shared.seconds() - pool_start;
}

// ---------------------------------------------------------------------------------------------
// Persistent TabuCol worker shared by the search modes.
// Unweighted tabucol.cpp diffusion strictly respecting every domain bit in `root_state`
// (including all --lits pins and forbidden colours). Never emits NOT_COLOURABLE; verifies
// every vertex against `root_state` and every graph edge before publishing a solution.
// ---------------------------------------------------------------------------------------------
bool run_tabu_racer(int n, int k, const std::vector<std::pair<int, int>> &edges,
                    const std::vector<ColourSet> &root_state, Shared &shared, uint64_t seed, double max_sec,
                    bool continuous, std::vector<ColourSet> *out_colouring = nullptr,
                    LocalMode local_mode = LocalMode::Mix, int racer_id = 0, TabuElitePool *elite_pool = nullptr,
                    int gls_decay = 2048, std::atomic<bool> *extra_stop = nullptr) {
    if (n <= 0 || k < 2 || static_cast<int>(root_state.size()) != n)
        return false;
    const double now0 = shared.seconds();
    const double rem = shared.time_limit - now0;
    if (rem <= 0.005)
        return false;
    if (!continuous && max_sec <= 0.0)
        return false;
    const double end_time = continuous ? ((max_sec > 0.0) ? std::min(shared.time_limit, max_sec) : shared.time_limit)
                                       : (now0 + std::min(max_sec, rem * 0.50));
    if (now0 >= end_time)
        return false;

    std::vector<int> deg(static_cast<size_t>(n), 0);
    for (const auto &e : edges) {
        deg[e.first]++;
        deg[e.second]++;
    }
    std::vector<int> start(static_cast<size_t>(n) + 1, 0);
    for (int v = 0; v < n; v++)
        start[v + 1] = start[v] + deg[v];
    std::vector<int> adj(2 * edges.size(), 0);
    std::vector<int> adj_e(2 * edges.size(), 0);
    std::vector<int> fill(start.begin(), start.end() - 1);
    for (size_t ei = 0; ei < edges.size(); ei++) {
        const int a = edges[ei].first, b = edges[ei].second;
        const int pa = fill[a]++, pb = fill[b]++;
        adj[pa] = b;
        adj_e[pa] = static_cast<int>(ei);
        adj[pb] = a;
        adj_e[pb] = static_cast<int>(ei);
    }

    std::vector<uint8_t> allowed_cnt(static_cast<size_t>(n), 0);
    std::vector<uint8_t> allowed_cols(static_cast<size_t>(n) * static_cast<size_t>(k), 0);
    for (int v = 0; v < n; v++) {
        const ColourSet rs = root_state[v];
        if (rs == 0)
            return false;
        uint8_t cnt = 0;
        for (int c = 0; c < k; c++) {
            if ((rs >> c) & 1u)
                allowed_cols[static_cast<size_t>(v) * k + cnt++] = static_cast<uint8_t>(c);
        }
        if (cnt == 0)
            return false;
        allowed_cnt[v] = cnt;
    }

    SplitMix64 rng{seed * 0x9E3779B97F4A7C15ULL + 0xA5A5A5A55A5A5A5AULL};
    std::vector<int> col(static_cast<size_t>(n), 0);
    std::vector<int> gamma(static_cast<size_t>(n) * static_cast<size_t>(k), 0);
    std::vector<int> wgamma;
    std::vector<int> ew;
    std::vector<long long> tabu(static_cast<size_t>(n) * static_cast<size_t>(k), 0);
    std::vector<int> conf_list;
    std::vector<int> pos(static_cast<size_t>(n), -1);
    conf_list.reserve(static_cast<size_t>(n));

    auto publish_or_return = [&]() -> bool {
        std::vector<ColourSet> verified(static_cast<size_t>(n), 0);
        for (int v = 0; v < n; v++) {
            if (col[v] < 0 || col[v] >= k)
                return false;
            const ColourSet bit = static_cast<ColourSet>(1u << col[v]);
            if ((bit & root_state[v]) == 0)
                return false;
            verified[v] = bit;
        }
        for (const auto &e : edges) {
            if (verified[e.first] == verified[e.second])
                return false;
        }
        if (out_colouring != nullptr) {
            *out_colouring = std::move(verified);
            return true;
        }
        std::lock_guard<std::mutex> lock(shared.colouring_mutex);
        if (!shared.found) {
            shared.colouring = std::move(verified);
            shared.found = true;
            shared.found_atomic.store(true, std::memory_order_relaxed);
            shared.tabu_sat.fetch_add(1, std::memory_order_relaxed);
#ifdef FABSOLVER_HYBRID
            shared.probe_sat.fetch_add(1, std::memory_order_relaxed);
#endif
        }
        shared.stop.store(true, std::memory_order_release);
        shared.aux_tier1_stop.store(true, std::memory_order_release);
        shared.aux_stop.store(true, std::memory_order_release);
        return true;
    };

    const unsigned all_mask = (k >= 32) ? ~0u : ((1u << k) - 1u);
    const int max_restarts = continuous ? INT_MAX : 64;
    auto stop_now = [&]() -> bool {
        return shared.stop.load(std::memory_order_relaxed)
               || (extra_stop != nullptr && extra_stop->load(std::memory_order_relaxed)) || g_interrupt != 0
               || shared.seconds() >= end_time;
    };
    for (int r = 0; r < max_restarts; r++) {
        if (stop_now())
            return false;

        std::fill(gamma.begin(), gamma.end(), 0);
        std::fill(tabu.begin(), tabu.end(), 0);
        conf_list.clear();
        std::fill(pos.begin(), pos.end(), -1);

        const bool use_kempe = (local_mode == LocalMode::Mix && (((racer_id + r) % 5) == 4));
        const bool use_dls = (local_mode == LocalMode::Dls)     ? true
                             : (local_mode == LocalMode::Tabu)  ? false
                             : (local_mode == LocalMode::Mix62) ? (((racer_id + r) & 3) != 3)
                                                                : (((racer_id + r) % 5) != 3);
        const bool elite_ok =
            (elite_pool != nullptr) && ((n >= 1000 && ((r & 3) != 0)) || (elite_pool->seeded && ((r & 3) != 3)));
        const bool use_elite = (elite_ok && elite_pool->sample(rng, col));
        const bool use_dsatur = !use_elite && ((n >= 1000) || ((r % 3) == 0));
        if (use_elite) {
            for (int v = 0; v < n; v++) {
                if (allowed_cnt[v] == 1)
                    col[v] = allowed_cols[static_cast<size_t>(v) * k];
                const int cv = col[v];
                for (int j = start[v]; j < start[v + 1]; j++)
                    gamma[static_cast<size_t>(adj[j]) * k + cv]++;
            }
        } else if (use_dsatur) {
            std::fill(col.begin(), col.end(), -1);
            std::vector<unsigned> sat_mask(static_cast<size_t>(n), 0u);
            std::vector<int> sat_deg(static_cast<size_t>(n), 0);
            std::vector<std::vector<int>> buckets(static_cast<size_t>(k) + 1);
            std::vector<int> perm(static_cast<size_t>(n));
            for (int v = 0; v < n; v++)
                perm[v] = v;
            for (int i = n - 1; i > 0; i--) {
                std::swap(perm[i], perm[static_cast<size_t>(rng.next() % static_cast<uint64_t>(i + 1))]);
            }
            for (int v = 0; v < n; v++) {
                const unsigned forb = (~static_cast<unsigned>(root_state[v])) & all_mask;
                sat_mask[v] = forb;
                sat_deg[v] = count_bits(forb);
            }
            int placed = 0, max_sat = 0;
            for (int v = 0; v < n; v++) {
                if (allowed_cnt[v] == 1) {
                    const int c = allowed_cols[static_cast<size_t>(v) * k];
                    col[v] = c;
                    placed++;
                    const unsigned bit = 1u << c;
                    for (int j = start[v]; j < start[v + 1]; j++) {
                        const int w = adj[j];
                        gamma[static_cast<size_t>(w) * k + c]++;
                        if (col[w] < 0 && (sat_mask[w] & bit) == 0u) {
                            sat_mask[w] |= bit;
                            sat_deg[w]++;
                        }
                    }
                }
            }
            for (int v : perm) {
                if (col[v] < 0) {
                    buckets[static_cast<size_t>(sat_deg[v])].push_back(v);
                    if (sat_deg[v] > max_sat)
                        max_sat = sat_deg[v];
                }
            }
            while (placed < n) {
                while (max_sat > 0 && buckets[static_cast<size_t>(max_sat)].empty())
                    max_sat--;
                auto &bk = buckets[static_cast<size_t>(max_sat)];
                int v = -1;
                while (!bk.empty()) {
                    const int cand = bk.back();
                    bk.pop_back();
                    if (col[cand] < 0 && sat_deg[cand] == max_sat) {
                        v = cand;
                        break;
                    }
                }
                if (v < 0) {
                    if (max_sat == 0)
                        break;
                    continue;
                }
                placed++;
                int best_c = allowed_cols[static_cast<size_t>(v) * k], best_cost = INT_MAX, ties = 0;
                for (int j = 0; j < allowed_cnt[v]; j++) {
                    const int c = allowed_cols[static_cast<size_t>(v) * k + j];
                    const int cost = gamma[static_cast<size_t>(v) * k + c];
                    if (cost < best_cost) {
                        best_cost = cost;
                        best_c = c;
                        ties = 1;
                    } else if (cost == best_cost && (rng.next() % static_cast<uint64_t>(++ties)) == 0)
                        best_c = c;
                }
                col[v] = best_c;
                const unsigned bit = 1u << best_c;
                for (int j = start[v]; j < start[v + 1]; j++) {
                    const int w = adj[j];
                    gamma[static_cast<size_t>(w) * k + best_c]++;
                    if (col[w] < 0 && (sat_mask[w] & bit) == 0u) {
                        sat_mask[w] |= bit;
                        sat_deg[w]++;
                        buckets[static_cast<size_t>(sat_deg[w])].push_back(w);
                        if (sat_deg[w] > max_sat)
                            max_sat = sat_deg[w];
                    }
                }
            }
        } else {
            for (int v = 0; v < n; v++) {
                if (allowed_cnt[v] == 1)
                    col[v] = allowed_cols[static_cast<size_t>(v) * k];
                else
                    col[v] = allowed_cols[static_cast<size_t>(v) * k
                                          + static_cast<int>(rng.next() % static_cast<uint64_t>(allowed_cnt[v]))];
            }
            for (int v = 0; v < n; v++) {
                const int cv = col[v];
                for (int j = start[v]; j < start[v + 1]; j++)
                    gamma[static_cast<size_t>(adj[j]) * k + cv]++;
            }
        }

        long long conflicts = 0;
        for (int v = 0; v < n; v++) {
            const int g = gamma[static_cast<size_t>(v) * k + col[v]];
            conflicts += g;
            if (g > 0 && allowed_cnt[v] > 1) {
                pos[v] = static_cast<int>(conf_list.size());
                conf_list.push_back(v);
            }
        }
        conflicts /= 2;
        if (conflicts == 0) {
            if (publish_or_return())
                return true;
            continue;
        }
        if (conf_list.empty())
            return false;

        // Keep the same swap-with-last order for all local moves. The next
        // random choice indexes this list, so changing its order changes the walk.
        auto refresh_conflicts = [&](int vertex) {
            const int count = gamma[static_cast<size_t>(vertex) * k + col[vertex]];
            if (count > 0 && pos[vertex] < 0) {
                pos[vertex] = static_cast<int>(conf_list.size());
                conf_list.push_back(vertex);
            } else if (count == 0 && pos[vertex] >= 0) {
                const int last = conf_list.back();
                conf_list[pos[vertex]] = last;
                pos[last] = pos[vertex];
                conf_list.pop_back();
                pos[vertex] = -1;
            }
        };

        // Limit the size of a Kempe exchange and preserve the root domains.
        std::vector<uint32_t> k_seen;
        uint32_t k_stamp = 0;
        std::vector<int> k_comp;
        auto try_kempe_kick = [&](bool update_wgamma, bool allow_zero_move) -> bool {
            if (conf_list.empty() || conflicts <= 0 || conflicts > 15)
                return false;
            if (k_seen.empty())
                k_seen.assign(static_cast<size_t>(n), 0u);
            const int tries = std::min<int>(static_cast<int>(conf_list.size()), 12);
            bool did_any = false;
            for (int t = 0; t < tries && conflicts > 0; ++t) {
                const int v0 = conf_list[static_cast<size_t>(rng.next() % conf_list.size())];
                const int c1 = col[v0];
                const uint8_t acnt = allowed_cnt[v0];
                int best_c2 = -1;
                int best_delta = 1;
                std::vector<int> best_comp;
                for (int j = 0; j < acnt; ++j) {
                    const int c2 = allowed_cols[static_cast<size_t>(v0) * k + j];
                    if (c2 == c1)
                        continue;
                    k_stamp++;
                    if (k_stamp == 0) {
                        std::fill(k_seen.begin(), k_seen.end(), 0u);
                        k_stamp = 1;
                    }
                    k_comp.clear();
                    k_comp.push_back(v0);
                    k_seen[static_cast<size_t>(v0)] = k_stamp;
                    bool legal = true;
                    for (size_t head = 0; head < k_comp.size(); ++head) {
                        const int u = k_comp[head];
                        const int cu = col[u];
                        const int other = (cu == c1) ? c2 : c1;
                        if (((root_state[u] >> other) & 1u) == 0u) {
                            legal = false;
                            break;
                        }
                        for (int ei = start[u]; ei < start[u + 1]; ++ei) {
                            const int w = adj[ei];
                            if (col[w] == other && k_seen[static_cast<size_t>(w)] != k_stamp) {
                                k_seen[static_cast<size_t>(w)] = k_stamp;
                                k_comp.push_back(w);
                                if (k_comp.size() > 512) {
                                    legal = false;
                                    break;
                                }
                            }
                        }
                        if (!legal)
                            break;
                    }
                    if (!legal)
                        continue;
                    int delta = 0;
                    for (int u : k_comp) {
                        const int cu = col[u];
                        for (int ei = start[u]; ei < start[u + 1]; ++ei) {
                            const int w = adj[ei];
                            if (col[w] == cu && k_seen[static_cast<size_t>(w)] != k_stamp)
                                delta--;
                        }
                    }
                    if (delta < best_delta
                        || (allow_zero_move && delta == 0 && best_delta > 0 && k_comp.size() >= 2
                            && k_comp.size() <= 256)) {
                        best_delta = delta;
                        best_c2 = c2;
                        best_comp = k_comp;
                        if (delta < 0)
                            break;
                    }
                }
                if (best_c2 >= 0 && (best_delta < 0 || (allow_zero_move && best_delta == 0))) {
                    for (int u : best_comp) {
                        const int old_c = col[u];
                        const int new_c = (old_c == c1) ? best_c2 : c1;
                        col[u] = new_c;
                        for (int ei = start[u]; ei < start[u + 1]; ++ei) {
                            const int w = adj[ei];
                            const size_t wb = static_cast<size_t>(w) * k;
                            --gamma[wb + old_c];
                            ++gamma[wb + new_c];
                            if (update_wgamma) {
                                const int wt = ew[static_cast<size_t>(adj_e[ei])];
                                wgamma[wb + old_c] -= wt;
                                wgamma[wb + new_c] += wt;
                            }
                        }
                    }
                    conflicts += best_delta;
                    for (int u : best_comp) {
                        if (allowed_cnt[u] > 1)
                            refresh_conflicts(u);
                        for (int ei = start[u]; ei < start[u + 1]; ++ei) {
                            const int w = adj[ei];
                            if (allowed_cnt[w] > 1)
                                refresh_conflicts(w);
                        }
                    }
                    did_any = true;
                }
            }
            return did_any;
        };

        if (use_dls) {
            // Dynamic Edge-Weighting (DLS) + TabuCol leg: crushes large geometric pools (P3_pool_k5 0.14s)
            // and trapped near-critical k=4 graphs (518, m31_2070 2-4s).
            ew.assign(edges.size(), 1);
            wgamma = gamma;
            long long best = conflicts;
            std::vector<int> best_col;
            const bool track_col =
                (elite_pool != nullptr) && (n >= 1000 || elite_pool->seeded || elite_pool->track_best);
            if (track_col)
                best_col = col;
            const long long iters = (n >= 1000) ? 5000000LL : 1500000LL;
            int w_bumps = 0;
            long long dls_last_gain = 0;
            for (long long it = 1; it <= iters && conflicts > 0; ++it) {
                if ((it & 511LL) == 0) {
                    shared.local_flips.fetch_add(512, std::memory_order_relaxed);
                    if (stop_now()) {
                        if (conflicts > 0 && track_col && !best_col.empty()) {
                            elite_pool->submit(best_col, best, n, elite_pool->seeded || elite_pool->track_best);
                        }
                        return false;
                    }
                }
                if (conf_list.empty())
                    break;
                const int m = static_cast<int>(conf_list.size());
                const int tries = (m <= 64) ? m : 16;
                int bv = -1, bc = -1, bwd = 1 << 30, bud = 0, ties = 0;
                for (int t = 0; t < tries; ++t) {
                    const int v = (m <= 64) ? conf_list[t]
                                            : conf_list[static_cast<size_t>(rng.next() % static_cast<uint64_t>(m))];
                    const int old_c = col[v];
                    const size_t base = static_cast<size_t>(v) * k;
                    const int curu = gamma[base + old_c], curw = wgamma[base + old_c];
                    const uint8_t acnt = allowed_cnt[v];
                    for (int j = 0; j < acnt; ++j) {
                        const int c = allowed_cols[base + j];
                        if (c == old_c)
                            continue;
                        const int ud = gamma[base + c] - curu;
                        const int wd = wgamma[base + c] - curw;
                        if (tabu[base + c] > it && !(conflicts + ud < best))
                            continue;
                        if (wd < bwd) {
                            bwd = wd;
                            bud = ud;
                            bv = v;
                            bc = c;
                            ties = 1;
                        } else if (wd == bwd && (rng.next() % static_cast<uint64_t>(++ties)) == 0) {
                            bud = ud;
                            bv = v;
                            bc = c;
                        }
                    }
                }
                if (bv < 0) {
                    bv = conf_list[static_cast<size_t>(rng.next() % static_cast<uint64_t>(m))];
                    const int old_c = col[bv];
                    const int j = static_cast<int>(rng.next() % static_cast<uint64_t>(allowed_cnt[bv]));
                    bc = allowed_cols[static_cast<size_t>(bv) * k + j];
                    if (bc == old_c)
                        bc = allowed_cols[static_cast<size_t>(bv) * k + ((j + 1) % allowed_cnt[bv])];
                    bud = gamma[static_cast<size_t>(bv) * k + bc] - gamma[static_cast<size_t>(bv) * k + old_c];
                    bwd = wgamma[static_cast<size_t>(bv) * k + bc] - wgamma[static_cast<size_t>(bv) * k + old_c];
                }
                if (bwd >= 0 && (rng.next() & 7u) == 0u) {
                    const int v = conf_list[static_cast<size_t>(rng.next() % static_cast<uint64_t>(m))];
                    const int cb = col[v];
                    for (int j = start[v]; j < start[v + 1]; ++j) {
                        const int u = adj[j];
                        if (col[u] == cb) {
                            ew[static_cast<size_t>(adj_e[j])]++;
                            wgamma[static_cast<size_t>(v) * k + cb]++;
                            wgamma[static_cast<size_t>(u) * k + cb]++;
                            w_bumps++;
                        }
                    }
                    if (w_bumps >= gls_decay) {
                        w_bumps = 0;
                        std::fill(wgamma.begin(), wgamma.end(), 0);
                        for (size_t ei = 0; ei < edges.size(); ei++) {
                            if (ew[ei] > 1)
                                ew[ei] = (ew[ei] + 1) >> 1;
                            const int a = edges[ei].first, b = edges[ei].second, w = ew[ei];
                            wgamma[static_cast<size_t>(a) * k + col[b]] += w;
                            wgamma[static_cast<size_t>(b) * k + col[a]] += w;
                        }
                    }
                }
                const int old = col[bv];
                for (int j = start[bv]; j < start[bv + 1]; ++j) {
                    const int u = adj[j], w = ew[static_cast<size_t>(adj_e[j])];
                    const size_t ubase = static_cast<size_t>(u) * k;
                    --gamma[ubase + old];
                    ++gamma[ubase + bc];
                    wgamma[ubase + old] -= w;
                    wgamma[ubase + bc] += w;
                    if (allowed_cnt[u] > 1)
                        refresh_conflicts(u);
                }
                col[bv] = bc;
                conflicts += bud;
                refresh_conflicts(bv);
                tabu[static_cast<size_t>(bv) * k + old] =
                    it + 4 + static_cast<long long>(rng.next() % 10u)
                    + std::min<long long>(20LL, static_cast<long long>(conf_list.size()) / 2);
                if (conflicts < best) {
                    best = conflicts;
                    dls_last_gain = it;
                    if (track_col)
                        best_col = col;
                } else if (use_kempe && conflicts <= 15 && (it - dls_last_gain) >= 100000LL) {
                    if (try_kempe_kick(true, true)) {
                        dls_last_gain = it;
                        if (conflicts < best) {
                            best = conflicts;
                            if (track_col)
                                best_col = col;
                        }
                    } else {
                        dls_last_gain = it;
                    }
                }
            }
            if (use_kempe && conflicts > 0 && conflicts <= 15) {
                try_kempe_kick(true, false);
                if (conflicts < best) {
                    best = conflicts;
                    if (track_col)
                        best_col = col;
                }
            }
            if (conflicts > 0 && track_col && !best_col.empty()) {
                elite_pool->submit(best_col, best, n, elite_pool->seeded || elite_pool->track_best);
            }
        } else {
            // Pure unweighted tabucol.cpp diffusion leg (+ domain-respecting neighbourhood shake on r%6==5).
            const long long iters = (n >= 1000) ? 5000000LL : 1500000LL;
            const long long stall = ((r % 6) == 5) ? 200000LL : 0LL;
            long long best = conflicts, last_gain = 0;
            std::vector<int> best_col;
            const bool track_col =
                (elite_pool != nullptr) && (n >= 1000 || elite_pool->seeded || elite_pool->track_best);
            if (track_col)
                best_col = col;
            for (long long it = 1; it <= iters && conflicts > 0; ++it) {
                if ((it & 511LL) == 0) {
                    shared.local_flips.fetch_add(512, std::memory_order_relaxed);
                    if (stop_now()) {
                        if (conflicts > 0 && track_col && !best_col.empty()) {
                            elite_pool->submit(best_col, best, n, elite_pool->seeded || elite_pool->track_best);
                        }
                        return false;
                    }
                }
                if (conf_list.empty())
                    break;
                int bv = -1, bc = -1, bd = 1 << 30, ties = 0;
                const int m = static_cast<int>(conf_list.size()), tries = std::min(m, 60);
                for (int t = 0; t < tries; ++t) {
                    const int v = (m <= 60) ? conf_list[t]
                                            : conf_list[static_cast<size_t>(rng.next() % static_cast<uint64_t>(m))];
                    const int old_c = col[v];
                    const size_t base = static_cast<size_t>(v) * k;
                    const int cur = gamma[base + old_c];
                    const uint8_t acnt = allowed_cnt[v];
                    for (int j = 0; j < acnt; ++j) {
                        const int c = allowed_cols[base + j];
                        if (c == old_c)
                            continue;
                        const int d = gamma[base + c] - cur;
                        if (tabu[base + c] > it && !(conflicts + d < best))
                            continue;
                        if (d < bd) {
                            bd = d;
                            bv = v;
                            bc = c;
                            ties = 1;
                        } else if (d == bd && (rng.next() % static_cast<uint64_t>(++ties)) == 0) {
                            bv = v;
                            bc = c;
                        }
                    }
                }
                if (bv < 0) {
                    bv = conf_list[static_cast<size_t>(rng.next() % static_cast<uint64_t>(m))];
                    const int old_c = col[bv],
                              j = static_cast<int>(rng.next() % static_cast<uint64_t>(allowed_cnt[bv]));
                    bc = allowed_cols[static_cast<size_t>(bv) * k + j];
                    if (bc == old_c)
                        bc = allowed_cols[static_cast<size_t>(bv) * k + ((j + 1) % allowed_cnt[bv])];
                    bd = gamma[static_cast<size_t>(bv) * k + bc] - gamma[static_cast<size_t>(bv) * k + old_c];
                }
                const int old = col[bv];
                for (int j = start[bv]; j < start[bv + 1]; ++j) {
                    const int u = adj[j];
                    const size_t ubase = static_cast<size_t>(u) * k;
                    --gamma[ubase + old];
                    ++gamma[ubase + bc];
                    if (allowed_cnt[u] > 1)
                        refresh_conflicts(u);
                }
                col[bv] = bc;
                conflicts += bd;
                refresh_conflicts(bv);
                tabu[static_cast<size_t>(bv) * k + old] =
                    it + static_cast<long long>((3 * conf_list.size()) / 5) + static_cast<long long>(rng.next() % 10u);
                if (n >= 1000) {
                    tabu[static_cast<size_t>(bv) * k + old] =
                        it + 4 + static_cast<long long>(rng.next() % 10u)
                        + std::min<long long>(20LL, static_cast<long long>(conf_list.size()) / 2);
                }
                if (conflicts < best) {
                    best = conflicts;
                    last_gain = it;
                    if (track_col)
                        best_col = col;
                } else if (stall > 0 && it - last_gain > stall && conflicts > 0) {
                    std::vector<int> touched(conf_list);
                    for (int v : touched) {
                        if (allowed_cnt[v] > 1 && (rng.next() & 1u))
                            col[v] =
                                allowed_cols[static_cast<size_t>(v) * k
                                             + static_cast<int>(rng.next() % static_cast<uint64_t>(allowed_cnt[v]))];
                        for (int j = start[v]; j < start[v + 1]; ++j) {
                            const int u = adj[j];
                            if (allowed_cnt[u] > 1 && (rng.next() & 1u))
                                col[u] = allowed_cols[static_cast<size_t>(u) * k
                                                      + static_cast<int>(rng.next()
                                                                         % static_cast<uint64_t>(allowed_cnt[u]))];
                        }
                    }
                    std::fill(gamma.begin(), gamma.end(), 0);
                    for (int v = 0; v < n; v++) {
                        const int cv = col[v];
                        for (int j = start[v]; j < start[v + 1]; j++)
                            gamma[static_cast<size_t>(adj[j]) * k + cv]++;
                    }
                    conf_list.clear();
                    std::fill(pos.begin(), pos.end(), -1);
                    conflicts = 0;
                    for (int v = 0; v < n; v++) {
                        const int g2 = gamma[static_cast<size_t>(v) * k + col[v]];
                        conflicts += g2;
                        if (g2 > 0 && allowed_cnt[v] > 1) {
                            pos[v] = static_cast<int>(conf_list.size());
                            conf_list.push_back(v);
                        }
                    }
                    conflicts /= 2;
                    last_gain = it;
                }
            }
            if (conflicts > 0 && track_col && !best_col.empty()) {
                elite_pool->submit(best_col, best, n, elite_pool->seeded || elite_pool->track_best);
            }
        }
        if (conflicts == 0 && publish_or_return())
            return true;
    }
    return false;
}

#ifdef FABSOLVER_HYBRID
// ---------------------------------------------------------------------------------------------
// Opt-in --hybrid=<node_budget>: per-worker incremental CaDiCaL 3.0.1 fallback.
// Each worker lazily owns ONE persistent CaDiCaL::Solver initialized once with the base CNF
// of G + root-propagated literals. Sub-problems that exhaust their DFS node budget hand their
// root propagated domain state to CaDiCaL via assume(...), preserving learned clauses across
// subsequent sub-problems on the same worker.
// ---------------------------------------------------------------------------------------------

struct HybridTerminator : public CaDiCaL::Terminator {
    Shared &shared;
    uint64_t calls = 0;

    explicit HybridTerminator(Shared &s) : shared(s) {}

    bool terminate() override {
        if (shared.found_atomic.load(std::memory_order_relaxed) || shared.timed_out.load(std::memory_order_relaxed)
            || shared.stop.load(std::memory_order_relaxed) || g_interrupt != 0) {
            if (g_interrupt != 0) {
                shared.timed_out.store(true, std::memory_order_relaxed);
                shared.stop.store(true, std::memory_order_relaxed);
            }
            return true;
        }
        if ((++calls & 1023u) == 0u && shared.seconds() > shared.time_limit) {
            shared.timed_out.store(true, std::memory_order_relaxed);
            shared.stop.store(true, std::memory_order_relaxed);
            return true;
        }
        return false;
    }
};

class HybridCdclWorker {
  public:
    HybridCdclWorker(int n, int k, const std::vector<std::pair<int, int>> &edges,
                     const std::vector<ColourSet> &root_state, Shared &shared, int worker_id = 0)
        : n_(n), k_(k), edges_(edges), root_state_(root_state), term_(shared) {
        solver_.set("quiet", 1);
        solver_.set("factor", 0); // prevent BVA extension vars from colliding with incremental user vars
        solver_.set("walk", 1);
        solver_.set("lucky", 1);
        solver_.set("seed", worker_id + 1);
        solver_.declare_more_variables(n_ * k_);
        for (int v = 0; v < n_; v++) {
            for (int c = 0; c < k_; c++)
                solver_.add(var(v, c));
            solver_.add(0);
            for (int c1 = 0; c1 < k_; c1++) {
                for (int c2 = c1 + 1; c2 < k_; c2++) {
                    solver_.clause(-var(v, c1), -var(v, c2));
                }
            }
        }
        for (const auto &edge : edges_) {
            for (int c = 0; c < k_; c++) {
                solver_.clause(-var(edge.first, c), -var(edge.second, c));
            }
        }
        const bool have_root = static_cast<int>(root_state_.size()) == n_;
        const ColourSet all = static_cast<ColourSet>((1u << k_) - 1);
        if (have_root) {
            for (int v = 0; v < n_; v++) {
                const ColourSet rs = root_state_[v];
                if (is_single(rs)) {
                    solver_.clause(var(v, lowest_bit_position(rs)));
                } else {
                    for (int c = 0; c < k_; c++) {
                        if (((rs >> c) & 1u) == 0u)
                            solver_.clause(-var(v, c));
                    }
                }
            }
        }
        // Freeze every variable that may be passed to assume(...) on future sub-problems (IPASIR incremental contract).
        for (int v = 0; v < n_; v++) {
            const ColourSet rs = have_root ? root_state_[v] : all;
            if (!is_single(rs)) {
                for (int c = 0; c < k_; c++) {
                    if ((rs >> c) & 1u)
                        solver_.freeze(var(v, c));
                }
            }
        }
        solver_.connect_terminator(&term_);
    }

    ~HybridCdclWorker() {
        solver_.disconnect_terminator();
    }

    // Solve `state` under incremental assumptions with optional conflict limit (-1 = unlimited).
    // Returns 10 (SAT), 20 (UNSAT), or 0 (UNKNOWN / conflict cap / terminator).
    int solve_state(const std::vector<ColourSet> &state, std::vector<ColourSet> &out_colouring,
                    int conflict_limit = -1) {
        if (solver_.inconsistent())
            return 20;
        const bool have_root = static_cast<int>(root_state_.size()) == n_;
        const ColourSet all = static_cast<ColourSet>((1u << k_) - 1);
        for (int v = 0; v < n_; v++) {
            const ColourSet s = state[v];
            const ColourSet rs = have_root ? root_state_[v] : all;
            if (s == rs)
                continue;
            if (is_single(s)) {
                solver_.assume(var(v, lowest_bit_position(s)));
            } else {
                for (int c = 0; c < k_; c++) {
                    if (((rs >> c) & 1u) != 0u && ((s >> c) & 1u) == 0u) {
                        solver_.assume(-var(v, c));
                    }
                }
            }
        }
        solver_.limit("conflicts", conflict_limit);
        const int st = solver_.solve();
        if (st == 10) {
            out_colouring.assign(static_cast<size_t>(n_), 0);
            for (int v = 0; v < n_; v++) {
                ColourSet picked = 0;
                for (int c = 0; c < k_; c++) {
                    if (solver_.val(var(v, c)) > 0) {
                        picked = static_cast<ColourSet>(1u << c);
                        break;
                    }
                }
                if (!is_single(picked) || (picked & state[v]) == 0) {
                    fprintf(stderr, "internal error: hybrid CaDiCaL model violates domain at vertex %d\n", v);
                    return 0;
                }
                out_colouring[v] = picked;
            }
            for (const auto &edge : edges_) {
                if (out_colouring[edge.first] == out_colouring[edge.second]) {
                    fprintf(stderr, "internal error: hybrid CaDiCaL model violates edge %d %d\n", edge.first,
                            edge.second);
                    return 0;
                }
            }
        }
        return st;
    }

  private:
    int var(int v, int c) const {
        return v * k_ + c + 1;
    }

    int n_;
    int k_;
    const std::vector<std::pair<int, int>> &edges_;
    const std::vector<ColourSet> &root_state_;
    HybridTerminator term_;
    CaDiCaL::Solver solver_;
};

// Partition T racing threads into whole-problem CDCL lanes, persistent TabuCol lanes (via effective_tabu_threads),
// and uninterrupted native DFS lanes (always >= 1; total lanes == T).
inline void hybrid_lane_counts(const Options &options, int &cdcl_lanes, int &tabu_lanes, int &dfs_lanes, int n = 0) {
    const int T = std::max(1, options.threads);
    if (T <= 1) {
        cdcl_lanes = 0;
        tabu_lanes = 0;
        dfs_lanes = 1;
        return;
    }
    tabu_lanes = effective_tabu_threads(options, n);
    if (tabu_lanes >= T)
        tabu_lanes = T - 1;
    int desired_cdcl = 1;
    if (T <= 4)
        desired_cdcl = 1;
    else if (T <= 7)
        desired_cdcl = 2;
    else
        desired_cdcl = std::min(3, T / 3);
    const int rem = T - tabu_lanes;
    cdcl_lanes = std::min(desired_cdcl, std::max(0, rem - 1));
    dfs_lanes = rem - cdcl_lanes;
}

// One-shot un-frozen CaDiCaL 3.0.1 solver with full inprocessing (elim=1 BVE + vivify + probe + walk).
// Profile 0 disables bounded variable addition on the at-most-one clauses.
// Profile 1 enables it to vary the search across workers. Check each returned
// colouring against the original domains and all edges.
int hybrid_solve_oneshot_cdcl(int n, int k, const std::vector<std::pair<int, int>> &edges,
                              const std::vector<ColourSet> &orig_root_state, const std::vector<ColourSet> &sym_state,
                              Shared &shared, int lane_id, uint64_t base_seed, std::vector<ColourSet> &out_colouring) {
    if (shared.stop.load(std::memory_order_relaxed))
        return 0;
    CaDiCaL::Solver solver;
    HybridTerminator term(shared);
    solver.set("quiet", 1);
    solver.set("elim", 1);
    const int seed_val =
        static_cast<int>(((base_seed ^ (static_cast<uint64_t>(lane_id + 1) * 101ULL)) & 0x3FFFFFFFULL) + 1ULL);
    solver.set("seed", seed_val);
    const int profile = lane_id & 3;
    if (profile == 0) {
        solver.set("factor", 0);
        solver.set("walk", 1);
        solver.set("lucky", 1);
    } else if (profile == 1) {
        solver.set("factor", 1);
        solver.set("stabilize", 0);
        solver.set("walk", 0);
        solver.set("lucky", 1);
    } else if (profile == 2) {
        solver.set("factor", 0);
        solver.set("stabilizeonly", 1);
        solver.set("walk", 1);
        solver.set("phase", 0);
    } else {
        solver.set("factor", 0);
        solver.set("phase", 1);
        solver.set("rephaseint", 500);
        solver.set("walk", 1);
    }
    solver.declare_more_variables(n * k);
    auto var = [k](int v, int c) {
        return v * k + c + 1;
    };

    const bool have_sym = static_cast<int>(sym_state.size()) == n;
    const ColourSet all = static_cast<ColourSet>((1u << k) - 1);
    for (int v = 0; v < n; v++) {
        if ((v & 1023) == 0 && shared.stop.load(std::memory_order_relaxed))
            return 0;
        const ColourSet sv = have_sym ? sym_state[v] : all;
        if (sv == 0)
            return 20;
        if (is_single(sv)) {
            const int c0 = lowest_bit_position(sv);
            solver.clause(var(v, c0));
            for (int c = 0; c < k; c++) {
                if (c != c0)
                    solver.clause(-var(v, c));
            }
        } else {
            for (int c = 0; c < k; c++) {
                if ((sv >> c) & 1u)
                    solver.add(var(v, c));
            }
            solver.add(0);
            for (int c = 0; c < k; c++) {
                if (((sv >> c) & 1u) == 0u)
                    solver.clause(-var(v, c));
            }
            for (int c1 = 0; c1 < k; c1++) {
                if (((sv >> c1) & 1u) == 0u)
                    continue;
                for (int c2 = c1 + 1; c2 < k; c2++) {
                    if (((sv >> c2) & 1u) == 0u)
                        continue;
                    solver.clause(-var(v, c1), -var(v, c2));
                }
            }
        }
    }
    for (size_t ei = 0; ei < edges.size(); ei++) {
        if ((ei & 4095u) == 0u && shared.stop.load(std::memory_order_relaxed))
            return 0;
        const int a = edges[ei].first;
        const int b = edges[ei].second;
        const ColourSet common =
            static_cast<ColourSet>((have_sym ? sym_state[a] : all) & (have_sym ? sym_state[b] : all));
        for (int c = 0; c < k; c++) {
            if ((common >> c) & 1u)
                solver.clause(-var(a, c), -var(b, c));
        }
    }
    if (shared.stop.load(std::memory_order_relaxed))
        return 0;
    solver.connect_terminator(&term);
    const int st = solver.solve();
    solver.disconnect_terminator();
    if (st == 10) {
        out_colouring.assign(static_cast<size_t>(n), 0);
        const bool have_orig = static_cast<int>(orig_root_state.size()) == n;
        for (int v = 0; v < n; v++) {
            ColourSet picked = 0;
            for (int c = 0; c < k; c++) {
                if (solver.val(var(v, c)) > 0) {
                    picked = static_cast<ColourSet>(1u << c);
                    break;
                }
            }
            const ColourSet allowed = have_orig ? orig_root_state[v] : all;
            if (!is_single(picked) || (picked & allowed) == 0) {
                fprintf(stderr, "internal error: oneshot CaDiCaL model violates domain at vertex %d\n", v);
                return 0;
            }
            out_colouring[v] = picked;
        }
        for (const auto &edge : edges) {
            if (out_colouring[edge.first] == out_colouring[edge.second]) {
                fprintf(stderr, "internal error: oneshot CaDiCaL model violates edge %d %d\n", edge.first, edge.second);
                return 0;
            }
        }
    }
    return st;
}

// Run whole-problem CaDiCaL workers alongside native DFS and, optionally,
// a TabuCol worker. A decision sets shared.stop for the other workers.
void run_workers_hybrid_racing(const Graph &graph, const Options &options, Shared &shared,
                               const std::vector<ColourSet> &root_state,
                               const std::vector<std::vector<ColourSet>> &jobs) {
    if (jobs.empty() || shared.stop.load(std::memory_order_acquire)) {
        if (!jobs.empty() && shared.stop.load(std::memory_order_acquire)) {
            shared.dfs_aborted.store(true, std::memory_order_release);
        }
        return;
    }

    // Build read-only symmetry-tightened root state for whole-problem CaDiCaL lanes before spawning threads.
    std::vector<ColourSet> root_sym_state = root_state;
    if (options.sym) {
        std::unique_ptr<Searcher> sym_prep(new Searcher(graph, options, shared));
        const int tight = sym_prep->tighten_sym_for_root_cdcl(root_sym_state);
        if (tight == 0) {
            shared.closed_dfs.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        if (tight == 1) {
            bool ok = (static_cast<int>(root_sym_state.size()) == graph.vertex_count);
            for (int v = 0; ok && v < graph.vertex_count; v++) {
                if (!is_single(root_sym_state[v]) || (root_sym_state[v] & root_state[v]) == 0)
                    ok = false;
            }
            for (const auto &e : graph.edges) {
                if (ok && root_sym_state[e.first] == root_sym_state[e.second])
                    ok = false;
            }
            if (ok) {
                std::lock_guard<std::mutex> lock(shared.colouring_mutex);
                shared.colouring = std::move(root_sym_state);
                shared.found = true;
                shared.found_atomic.store(true, std::memory_order_relaxed);
                shared.stop = true;
                return;
            }
            root_sym_state = root_state;
        }
    }

    int cdcl_lanes = 0, tabu_lanes = 0, dfs_lanes = 1;
    hybrid_lane_counts(options, cdcl_lanes, tabu_lanes, dfs_lanes, graph.vertex_count);
    const int dfs_worker_count = std::max(1, std::min(dfs_lanes, static_cast<int>(jobs.size())));

    std::vector<uint32_t> order(jobs.size());
    for (size_t i = 0; i < order.size(); i++)
        order[i] = static_cast<uint32_t>(i);
    if ((options.spread || options.engine == EngineMode::Race) && order.size() > 2) {
        int bits = 0;
        while ((static_cast<size_t>(1) << bits) < order.size())
            bits++;
        auto reversed = [bits](uint32_t x) {
            uint32_t r = 0;
            for (int b = 0; b < bits; b++)
                if ((x >> b) & 1u)
                    r |= 1u << (bits - 1 - b);
            return r;
        };
        std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
            return reversed(a) < reversed(b);
        });
    }

    std::atomic<size_t> next_job{0};
    std::atomic<size_t> dfs_completed_jobs{0};
    std::atomic<bool> dfs_proved_unsat{false};
    const double pool_start = shared.seconds();

    auto publish_solution = [&](std::vector<ColourSet> &found_sol) {
        std::lock_guard<std::mutex> lock(shared.colouring_mutex);
        if (!shared.found) {
            shared.colouring = std::move(found_sol);
            shared.found = true;
            shared.found_atomic.store(true, std::memory_order_relaxed);
        }
        shared.stop.store(true, std::memory_order_release);
    };

    auto dfs_worker = [&]() {
        std::unique_ptr<Searcher> searcher(new Searcher(graph, options, shared));
        const bool use_sym = options.sym;
        uint64_t closed_dfs = 0;
        double busy = 0, longest = 0;
        for (;;) {
            const size_t turn = next_job.fetch_add(1);
            if (turn >= jobs.size())
                break;
            if (shared.stop.load(std::memory_order_acquire)) {
                shared.dfs_aborted.store(true, std::memory_order_release);
                break;
            }
            const size_t job = order[turn];
            const double t0 = shared.seconds();
            searcher->load(jobs[job]);
            bool found = false;
            bool solved_by_cdcl = false;
            if (cdcl_lanes == 0 && jobs.size() == 1) {
                uint64_t budget = options.hybrid_nodes;
                const int outcome = searcher->solve_budgeted(budget, false);
                if (outcome == 1) {
                    found = true;
                } else if (outcome == 2) {
                    shared.dfs_aborted.store(true, std::memory_order_release);
                    if (!shared.stop.load(std::memory_order_acquire)) {
                        std::vector<ColourSet> sol;
                        shared.cdcl_calls.fetch_add(1, std::memory_order_relaxed);
                        const int st =
                            hybrid_solve_oneshot_cdcl(graph.vertex_count, options.colours, graph.edges, root_state,
                                                      root_sym_state, shared, 0, options.seed, sol);
                        if (st == 10) {
                            publish_solution(sol);
                            solved_by_cdcl = true;
                        } else if (st == 20) {
                            shared.closed_cdcl.fetch_add(1, std::memory_order_relaxed);
                            shared.whole_cdcl_unsat.store(true, std::memory_order_release);
                            shared.stop.store(true, std::memory_order_release);
                            solved_by_cdcl = true;
                        } else {
                            // An inconclusive or invalid model leaves this subproblem open.
                            std::fprintf(
                                stderr,
                                "warning: hybrid CDCL returned %d (neither SAT nor UNSAT); job left open, verdict cannot be NOT\n",
                                st);
                            shared.timed_out.store(true, std::memory_order_relaxed);
                            shared.stop.store(true, std::memory_order_release);
                            solved_by_cdcl = true; // leave the loop WITHOUT counting the job
                        }
                    } else {
                        solved_by_cdcl = true;
                    }
                } else if (outcome == 3) {
                    shared.dfs_aborted.store(true, std::memory_order_release);
                }
            } else {
                found = use_sym ? searcher->solve_sym(false) : searcher->solve();
            }
            const double dt = shared.seconds() - t0;
            busy += dt;
            if (dt > longest)
                longest = dt;
            if (solved_by_cdcl)
                break;
            if (found) {
                shared.dfs_found_colouring.store(true, std::memory_order_release);
                std::vector<ColourSet> sol = searcher->snapshot();
                publish_solution(sol);
                break;
            }
            if (shared.stop.load(std::memory_order_acquire) || shared.timed_out.load(std::memory_order_acquire)) {
                shared.dfs_aborted.store(true, std::memory_order_release);
            } else {
                closed_dfs++;
                if (dfs_completed_jobs.fetch_add(1, std::memory_order_acq_rel) + 1 == jobs.size()
                    && !shared.dfs_aborted.load(std::memory_order_acquire)
                    && !shared.timed_out.load(std::memory_order_acquire)) {
                    dfs_proved_unsat.store(true, std::memory_order_release);
                    shared.closed_all_jobs.store(true, std::memory_order_release);
                    shared.stop.store(true, std::memory_order_release);
                    break;
                }
            }
        }
        shared.nodes += searcher->nodes();
        shared.closed_dfs += closed_dfs;
        std::lock_guard<std::mutex> lock(shared.colouring_mutex);
        shared.busy_seconds += busy;
        if (longest > shared.longest_job)
            shared.longest_job = longest;
    };

    auto cdcl_worker = [&](int lane_id) {
        const double t0 = shared.seconds();
        std::vector<ColourSet> sol;
        // Without a dedicated TabuCol worker, worker 0 runs a short probe unless --tabu=0 disables it.
        if (lane_id == 0 && tabu_lanes == 0 && options.tabu_threads != 0
            && !shared.stop.load(std::memory_order_relaxed)) {
            const double probe_sec = (graph.vertex_count >= 1000) ? 1.50 : (graph.vertex_count >= 200) ? 1.20 : 0.08;
            if (run_tabu_racer(graph.vertex_count, options.colours, graph.edges, root_state, shared,
                               options.seed ^ 0x518C010ULL, probe_sec, false, &sol)) {
                shared.tabu_sat.fetch_add(1, std::memory_order_relaxed);
                shared.probe_sat.fetch_add(1, std::memory_order_relaxed);
                publish_solution(sol);
                const double dt = shared.seconds() - t0;
                std::lock_guard<std::mutex> lock(shared.colouring_mutex);
                shared.busy_seconds += dt;
                if (dt > shared.longest_job)
                    shared.longest_job = dt;
                return;
            }
        }
        if (!shared.stop.load(std::memory_order_relaxed)) {
            shared.cdcl_calls.fetch_add(1, std::memory_order_relaxed);
            const int st = hybrid_solve_oneshot_cdcl(graph.vertex_count, options.colours, graph.edges, root_state,
                                                     root_sym_state, shared, lane_id, options.seed, sol);
            if (st == 10) {
                publish_solution(sol);
            } else if (st == 20) {
                shared.closed_cdcl.fetch_add(1, std::memory_order_relaxed);
                shared.whole_cdcl_unsat.store(true, std::memory_order_release);
                shared.stop.store(true, std::memory_order_release);
            }
        }
        const double dt = shared.seconds() - t0;
        std::lock_guard<std::mutex> lock(shared.colouring_mutex);
        shared.busy_seconds += dt;
        if (dt > shared.longest_job)
            shared.longest_job = dt;
    };

    auto tabu_worker = [&](int lane_id) {
        const double t0 = shared.seconds();
        const uint64_t tseed = options.seed ^ (static_cast<uint64_t>(lane_id + 1) * 0x9E3779B97F4A7C15ULL);
        const double tabu_cap =
            (options.tabu_seconds > 0.0) ? std::min(shared.time_limit, options.tabu_seconds) : shared.time_limit;
        TabuElitePool *lane_pool =
            (tabu_lanes >= 2 && !options.init_col_file.empty() && ((lane_id & 1) == 1)) ? nullptr : &shared.tabu_elites;
        run_tabu_racer(graph.vertex_count, options.colours, graph.edges, root_state, shared, tseed, tabu_cap, true,
                       nullptr, options.local, lane_id, lane_pool, effective_gls_decay(options));
        const double dt = shared.seconds() - t0;
        {
            std::lock_guard<std::mutex> lock(shared.colouring_mutex);
            shared.busy_seconds += dt;
            if (dt > shared.longest_job)
                shared.longest_job = dt;
        }
        if (options.tabu_seconds > 0.0 && !shared.stop.load(std::memory_order_acquire)) {
            dfs_worker();
        }
    };

    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(dfs_worker_count + cdcl_lanes + tabu_lanes));
    for (int t = 0; t < tabu_lanes; t++)
        pool.emplace_back(tabu_worker, t);
    for (int l = 0; l < cdcl_lanes; l++)
        pool.emplace_back(cdcl_worker, l);
    for (int i = 0; i < dfs_worker_count; i++)
        pool.emplace_back(dfs_worker);
    for (auto &th : pool)
        th.join();

    if (!shared.found) {
        if (shared.whole_cdcl_unsat.load(std::memory_order_acquire)
            || dfs_proved_unsat.load(std::memory_order_acquire)) {
            shared.timed_out.store(false, std::memory_order_relaxed);
        } else {
            shared.timed_out.store(true, std::memory_order_relaxed);
        }
    }
    shared.busy_threads = dfs_worker_count + cdcl_lanes + tabu_lanes;
    shared.pool_seconds = shared.seconds() - pool_start;
}

void run_workers_hybrid(const Graph &graph, const Options &options, Shared &shared,
                        const std::vector<ColourSet> &root_state, const std::vector<std::vector<ColourSet>> &jobs) {
    if (jobs.empty() || shared.stop.load(std::memory_order_acquire)) {
        if (!jobs.empty() && shared.stop.load(std::memory_order_acquire)) {
            shared.dfs_aborted.store(true, std::memory_order_release);
        }
        return;
    }

    // For one unsplit job, try bounded DFS, then a TabuCol and Kempe probe,
    // then a single CaDiCaL call on root_sym_state.
    if (options.threads == 1 && jobs.size() == 1) {
        const double t0 = shared.seconds();
        std::unique_ptr<Searcher> searcher(new Searcher(graph, options, shared));
        searcher->load(jobs[0]);
        uint64_t budget = options.hybrid_nodes;
        const int outcome = searcher->solve_budgeted(budget, false);
        std::vector<ColourSet> sol;
        bool found_here = false;
        if (outcome == 1) {
            shared.dfs_found_colouring.store(true, std::memory_order_release);
            sol = searcher->snapshot();
            found_here = true;
        } else if (outcome == 0) {
            shared.closed_dfs.fetch_add(1, std::memory_order_relaxed);
            shared.closed_all_jobs.store(true, std::memory_order_release);
        } else if (outcome == 2 && !shared.stop.load(std::memory_order_relaxed)) {
            shared.dfs_aborted.store(true, std::memory_order_release);
            std::vector<ColourSet> sym_state = root_state;
            const int tight = searcher->tighten_sym_for_root_cdcl(sym_state);
            if (tight == 0) {
                shared.closed_dfs.fetch_add(1, std::memory_order_relaxed);
                shared.closed_all_jobs.store(true, std::memory_order_release);
            } else if (tight == 1) {
                sol = sym_state;
                found_here = true;
            } else {
                if (options.tabu_threads != 0) {
                    const double probe_sec = (graph.vertex_count >= 1000)  ? 1.50
                                             : (graph.vertex_count >= 200) ? 1.20
                                                                           : 0.08;
                    if (run_tabu_racer(graph.vertex_count, options.colours, graph.edges, root_state, shared,
                                       options.seed ^ 0x518C010ULL, probe_sec, false, &sol)) {
                        shared.tabu_sat.fetch_add(1, std::memory_order_relaxed);
                        shared.probe_sat.fetch_add(1, std::memory_order_relaxed);
                        found_here = true;
                    }
                }
                if (!found_here && !shared.stop.load(std::memory_order_relaxed)) {
                    shared.cdcl_calls.fetch_add(1, std::memory_order_relaxed);
                    const int st = hybrid_solve_oneshot_cdcl(graph.vertex_count, options.colours, graph.edges,
                                                             root_state, sym_state, shared, 0, options.seed, sol);
                    if (st == 10) {
                        found_here = true;
                    } else if (st == 20) {
                        shared.closed_cdcl.fetch_add(1, std::memory_order_relaxed);
                        shared.whole_cdcl_unsat.store(true, std::memory_order_release);
                    } else if (!shared.found_atomic.load(std::memory_order_relaxed)) {
                        shared.timed_out.store(true, std::memory_order_relaxed);
                        shared.stop.store(true, std::memory_order_relaxed);
                    }
                }
            }
        } else {
            shared.dfs_aborted.store(true, std::memory_order_release);
        }
        if (found_here) {
            std::lock_guard<std::mutex> lock(shared.colouring_mutex);
            if (!shared.found) {
                shared.colouring = std::move(sol);
                shared.found = true;
                shared.found_atomic.store(true, std::memory_order_relaxed);
            }
            shared.stop = true;
        }
        shared.nodes += searcher->nodes();
        const double dt = shared.seconds() - t0;
        shared.busy_threads = 1;
        shared.pool_seconds = dt;
        shared.busy_seconds = dt;
        shared.longest_job = dt;
        return;
    }

    const int worker_count = std::max(1, std::min(options.threads, static_cast<int>(jobs.size())));
    std::atomic<size_t> next_job{0};
    std::atomic<bool> probe_done{false};
    const int pass1_conflict_cap = 8000;
    const double pass1_probe_sec = (graph.vertex_count >= 1000) ? 1.50 : (graph.vertex_count >= 200) ? 0.35 : 0.15;
    const double pass2_probe_sec = (graph.vertex_count >= 200) ? 4.50 : 0.20;

    std::mutex pass2_mutex;
    std::condition_variable pass2_cv;
    std::vector<std::vector<ColourSet>> pass2_jobs;
    int pass1_finished = 0;
    std::atomic<size_t> next_pass2{0};

    std::vector<uint32_t> order(jobs.size());
    for (size_t i = 0; i < order.size(); i++)
        order[i] = static_cast<uint32_t>(i);
    if ((options.spread || options.engine == EngineMode::Race) && order.size() > 2) {
        int bits = 0;
        while ((static_cast<size_t>(1) << bits) < order.size())
            bits++;
        auto reversed = [bits](uint32_t x) {
            uint32_t r = 0;
            for (int b = 0; b < bits; b++)
                if ((x >> b) & 1u)
                    r |= 1u << (bits - 1 - b);
            return r;
        };
        std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
            return reversed(a) < reversed(b);
        });
    }

    const double pool_start = shared.seconds();

    auto worker = [&](int worker_id) {
        std::unique_ptr<Searcher> searcher(new Searcher(graph, options, shared));
        std::unique_ptr<HybridCdclWorker> cdcl;
        std::vector<ColourSet> cdcl_state;
        std::vector<ColourSet> sol;
        uint64_t closed_dfs = 0;
        uint64_t closed_cdcl = 0;
        uint64_t cdcl_calls = 0;
        uint64_t pass2_calls = 0;
        double busy = 0;
        double longest = 0;

        auto publish_solution = [&](std::vector<ColourSet> &found_sol) {
            std::lock_guard<std::mutex> lock(shared.colouring_mutex);
            if (!shared.found) {
                shared.colouring = std::move(found_sol);
                shared.found = true;
                shared.found_atomic.store(true, std::memory_order_relaxed);
            }
            shared.stop = true;
        };

        // Pass 1: native DFS up to hybrid_nodes; on exhaustion, lazy adaptive TabuCol probe once per run,
        // then incremental CaDiCaL with 8,000-conflict cap (deferring hard sub-problems to Pass 2).
        for (;;) {
            const size_t turn = next_job.fetch_add(1);
            if (turn >= jobs.size() || shared.stop.load(std::memory_order_relaxed))
                break;
            const size_t job = order[turn];

            const double job_start = shared.seconds();
            searcher->load(jobs[job]);
            uint64_t budget = options.hybrid_nodes;
            const int outcome = searcher->solve_budgeted(budget, false);

            bool found_here = false;
            if (outcome == 1) {
                sol = searcher->snapshot();
                found_here = true;
            } else if (outcome == 0) {
                closed_dfs++;
            } else if (outcome == 2 && !shared.stop.load(std::memory_order_relaxed)) {
                if (options.tabu_threads != 0 && !probe_done.exchange(true, std::memory_order_acq_rel)) {
                    if (run_tabu_racer(graph.vertex_count, options.colours, graph.edges, root_state, shared,
                                       options.seed ^ 0x518C010ULL, pass1_probe_sec, false, &sol)) {
                        shared.tabu_sat.fetch_add(1, std::memory_order_relaxed);
                        shared.probe_sat.fetch_add(1, std::memory_order_relaxed);
                        found_here = true;
                    }
                }
                if (!found_here && !shared.stop.load(std::memory_order_relaxed)) {
                    cdcl_state = jobs[job];
                    const int tight = searcher->tighten_sym_for_cdcl(cdcl_state);
                    if (tight == 0) {
                        closed_dfs++;
                    } else if (tight == 1) {
                        sol = cdcl_state;
                        found_here = true;
                    } else {
                        if (!cdcl) {
                            cdcl.reset(new HybridCdclWorker(graph.vertex_count, options.colours, graph.edges,
                                                            root_state, shared, worker_id));
                        }
                        cdcl_calls++;
                        const int st = cdcl->solve_state(cdcl_state, sol, pass1_conflict_cap);
                        if (st == 10) {
                            found_here = true;
                        } else if (st == 20) {
                            closed_cdcl++;
                        } else {
                            if (pass1_conflict_cap > 0 && !shared.stop.load(std::memory_order_relaxed)
                                && !shared.timed_out.load(std::memory_order_relaxed) && g_interrupt == 0
                                && shared.seconds() <= shared.time_limit) {
                                std::lock_guard<std::mutex> lock(pass2_mutex);
                                pass2_jobs.push_back(std::move(cdcl_state));
                            } else if (!shared.found_atomic.load(std::memory_order_relaxed)) {
                                shared.timed_out.store(true, std::memory_order_relaxed);
                                shared.stop.store(true, std::memory_order_relaxed);
                            }
                        }
                    }
                }
            }

            const double job_seconds = shared.seconds() - job_start;
            busy += job_seconds;
            if (job_seconds > longest)
                longest = job_seconds;

            if (found_here) {
                publish_solution(sol);
                break;
            }
            if (outcome == 3)
                break;
        }

        // Barrier between Pass 1 and Pass 2 so every worker retains its persistent CaDiCaL instance & learned clauses.
        {
            std::unique_lock<std::mutex> lock(pass2_mutex);
            pass1_finished++;
            if (pass1_finished == worker_count)
                pass2_cv.notify_all();
            else
                pass2_cv.wait(lock, [&] {
                    return pass1_finished == worker_count;
                });
        }

        // Pass 2: if hard sub-problems exceeded Pass 1's 8,000-conflict cap, run a parallel multi-seed
        // TabuCol burst before draining Pass 2 with unlimited incremental CaDiCaL (keeping Pass-1 clauses).
        if (options.tabu_threads != 0 && !shared.stop.load(std::memory_order_relaxed) && !pass2_jobs.empty()) {
            const double p2_t0 = shared.seconds();
            const uint64_t p2_seed =
                (options.seed ^ 0x9E3779B97F4A7C15ULL) + static_cast<uint64_t>(worker_id + 1) * 0xBF58476D1CE4E5B9ULL;
            if (run_tabu_racer(graph.vertex_count, options.colours, graph.edges, root_state, shared, p2_seed,
                               pass2_probe_sec, false, &sol)) {
                shared.tabu_sat.fetch_add(1, std::memory_order_relaxed);
                shared.probe_sat.fetch_add(1, std::memory_order_relaxed);
                publish_solution(sol);
            }
            const double p2_dt = shared.seconds() - p2_t0;
            busy += p2_dt;
            if (p2_dt > longest)
                longest = p2_dt;
        }
        if (!shared.stop.load(std::memory_order_relaxed) && !pass2_jobs.empty()) {
            for (;;) {
                const size_t idx = next_pass2.fetch_add(1);
                if (idx >= pass2_jobs.size() || shared.stop.load(std::memory_order_relaxed))
                    break;
                const double job_start = shared.seconds();
                if (!cdcl) {
                    cdcl.reset(new HybridCdclWorker(graph.vertex_count, options.colours, graph.edges, root_state,
                                                    shared, worker_id));
                }
                cdcl_calls++;
                pass2_calls++;
                const int st = cdcl->solve_state(pass2_jobs[idx], sol, -1);
                const double job_seconds = shared.seconds() - job_start;
                busy += job_seconds;
                if (job_seconds > longest)
                    longest = job_seconds;
                if (st == 10) {
                    publish_solution(sol);
                    break;
                } else if (st == 20) {
                    closed_cdcl++;
                } else {
                    if (!shared.found_atomic.load(std::memory_order_relaxed)) {
                        shared.timed_out.store(true, std::memory_order_relaxed);
                        shared.stop.store(true, std::memory_order_relaxed);
                    }
                    break;
                }
            }
        }

        shared.nodes += searcher->nodes();
        shared.closed_dfs += closed_dfs;
        shared.closed_cdcl += closed_cdcl;
        shared.cdcl_calls += cdcl_calls;
        shared.pass2_calls += pass2_calls;
        std::lock_guard<std::mutex> lock(shared.colouring_mutex);
        shared.busy_seconds += busy;
        if (longest > shared.longest_job)
            shared.longest_job = longest;
    };

    std::vector<std::thread> pool;
    for (int i = 0; i < worker_count; i++)
        pool.emplace_back(worker, i);
    for (auto &thread : pool)
        thread.join();

    if (!shared.found && !shared.timed_out.load(std::memory_order_acquire)
        && !shared.stop.load(std::memory_order_acquire)
        && (shared.closed_dfs.load(std::memory_order_acquire) + shared.closed_cdcl.load(std::memory_order_acquire)
            >= jobs.size())) {
        shared.closed_all_jobs.store(true, std::memory_order_release);
    }
    shared.busy_threads = worker_count;
    shared.pool_seconds = shared.seconds() - pool_start;
}
#endif  // FABSOLVER_HYBRID

#ifndef FABSOLVER_NO_MODES
// Dynamic work-stealing worker pool using CheckpointSearcher::solve_within_steal().
// Idle workers can take unexplored branches from a larger subtree.
void run_workers_stealing(const Graph &graph, const Options &options, Shared &shared,
                          const std::vector<std::vector<ColourSet>> &jobs) {
    if (jobs.empty() || shared.stop.load(std::memory_order_acquire)) {
        if (!jobs.empty() && shared.stop.load(std::memory_order_acquire)) {
            shared.dfs_aborted.store(true, std::memory_order_release);
        }
        return;
    }
    if (options.threads <= 1 || options.seed != 0) {
        run_workers(graph, options, shared, jobs);
        return;
    }
    const int worker_count = std::max(1, options.threads);

    std::vector<uint32_t> order(jobs.size());
    for (size_t i = 0; i < order.size(); i++)
        order[i] = static_cast<uint32_t>(i);
    if ((options.spread || options.engine == EngineMode::Race) && order.size() > 2) {
        int bits = 0;
        while ((static_cast<size_t>(1) << bits) < order.size())
            bits++;
        auto reversed = [bits](uint32_t x) {
            uint32_t r = 0;
            for (int b = 0; b < bits; b++)
                if ((x >> b) & 1u)
                    r |= 1u << (bits - 1 - b);
            return r;
        };
        std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
            return reversed(a) < reversed(b);
        });
    }

    std::deque<std::vector<ColourSet>> queue;
    for (uint32_t idx : order)
        queue.push_back(jobs[idx]);

    std::mutex qmutex;
    std::condition_variable qcv;
    std::atomic<bool> work_needed{false};
    size_t active = 0;
    size_t closed_cubes = 0;
    const double pool_start = shared.seconds();

    auto worker = [&](int wid) {
        Options w_opts = options;
        if (options.engine == EngineMode::Race) {
            w_opts.seed = options.seed ^ (static_cast<uint64_t>(wid + 1) * 0x517CC1B727220A95ULL);
        }
        std::unique_ptr<CheckpointSearcher> searcher(new CheckpointSearcher(graph, w_opts, shared));
        std::vector<std::vector<ColourSet>> handback;
        double busy = 0;
        double longest = 0;

        for (;;) {
            std::vector<ColourSet> state;
            bool got = false;
            {
                std::unique_lock<std::mutex> lock(qmutex);
                for (;;) {
                    if (shared.stop.load(std::memory_order_relaxed)) {
                        if (!queue.empty())
                            shared.dfs_aborted.store(true, std::memory_order_release);
                        break;
                    }
                    if (!queue.empty()) {
                        state = std::move(queue.front());
                        queue.pop_front();
                        active++;
                        got = true;
                        if (queue.empty() && active < static_cast<size_t>(worker_count)) {
                            work_needed.store(true, std::memory_order_relaxed);
                        }
                        break;
                    }
                    if (active == 0)
                        break;
                    work_needed.store(true, std::memory_order_relaxed);
                    qcv.wait(lock);
                }
            }
            if (!got)
                break;

            const double job_start = shared.seconds();
            searcher->load(state);
            handback.clear();
            uint64_t job_nodes = 0;
            const int outcome = searcher->solve_within_steal(work_needed, job_nodes, handback);
            const double job_seconds = shared.seconds() - job_start;
            busy += job_seconds;
            if (job_seconds > longest)
                longest = job_seconds;

            if (outcome == 1) {
                shared.dfs_found_colouring.store(true, std::memory_order_release);
                std::lock_guard<std::mutex> lock(shared.colouring_mutex);
                if (!shared.found) {
                    shared.colouring = searcher->snapshot();
                    shared.found = true;
                    shared.found_atomic.store(true, std::memory_order_relaxed);
                }
                shared.stop = true;
            } else if (outcome == 3
                       || (outcome == 0
                           && (shared.stop.load(std::memory_order_acquire)
                               || shared.timed_out.load(std::memory_order_acquire)))) {
                shared.dfs_aborted.store(true, std::memory_order_release);
            }

            {
                std::lock_guard<std::mutex> lock(qmutex);
                active--;
                if (outcome == 2) {
                    if (!shared.stop.load(std::memory_order_acquire)) {
                        // handback is collected [deepest, ..., shallowest]; pushing front in forward order leaves shallowest at queue.front().
                        for (auto &s : handback) {
                            queue.push_front(std::move(s));
                        }
                        if (queue.size() >= static_cast<size_t>(worker_count)) {
                            work_needed.store(false, std::memory_order_relaxed);
                        }
                    } else {
                        // Single stop check under qmutex avoids TOCTOU window where handback is dropped without marking dfs_aborted.
                        shared.dfs_aborted.store(true, std::memory_order_release);
                    }
                } else if (outcome == 0 && !shared.stop.load(std::memory_order_acquire)
                           && !shared.timed_out.load(std::memory_order_acquire)) {
                    closed_cubes++;
                    if (should_yield_aux_tier1(closed_cubes, jobs.size(), shared)) {
                        shared.aux_tier1_stop.store(true, std::memory_order_release);
                    }
                    if (should_yield_aux_lanes(closed_cubes, jobs.size(), shared)) {
                        shared.aux_stop.store(true, std::memory_order_release);
                    }
                }
                if (shared.stop.load(std::memory_order_relaxed) || (queue.empty() && active == 0)) {
                    work_needed.store(false, std::memory_order_relaxed);
                }
            }
            qcv.notify_all();
        }

        shared.nodes += searcher->nodes();
        std::lock_guard<std::mutex> lock(shared.colouring_mutex);
        shared.busy_seconds += busy;
        if (longest > shared.longest_job)
            shared.longest_job = longest;
    };

    std::vector<std::thread> pool;
    for (int i = 0; i < worker_count; i++)
        pool.emplace_back(worker, i);
    for (auto &thread : pool)
        thread.join();

    if (!shared.dfs_aborted.load(std::memory_order_acquire) && !shared.timed_out.load(std::memory_order_acquire)
        && !shared.dfs_found_colouring.load(std::memory_order_acquire) && queue.empty() && active == 0) {
        shared.closed_all_jobs.store(true, std::memory_order_release);
    }
    shared.busy_threads = worker_count;
    shared.pool_seconds = shared.seconds() - pool_start;
}
#endif  // FABSOLVER_NO_MODES

// ---------------------------------------------------------------------------------------------
// Command line and result.
// ---------------------------------------------------------------------------------------------

[[maybe_unused]]
bool parse_options(int argc, char **argv, Options &options) {
    uint64_t k_val = 0;
    if (!fab_cli::unsigned_integer(argv[2], k_val) || k_val < 2 || k_val > static_cast<uint64_t>(kBigMaxColours)) {
        fprintf(stderr, "k must be 2..%d\n", kBigMaxColours);
        return false;
    }
    options.colours = static_cast<int>(k_val);
    for (int i = 3; i < argc; i++) {
        const char *arg = argv[i];
        uint64_t u = 0;
        double d = 0.0;
        if (!strncmp(arg, "--lits=", 7))
            options.literal_file = arg + 7;
        else if (!strncmp(arg, "--threads=", 10)) {
            if (!fab_cli::unsigned_integer(arg + 10, u) || u < 1 || u > 512) {
                fprintf(stderr, "threads must be 1..512\n");
                return false;
            }
            options.threads = static_cast<int>(u);
            options.threads_set = true;
        } else if (!strncmp(arg, "--tabu=", 7)) {
            if (!fab_cli::unsigned_integer(arg + 7, u) || u > 512) {
                fprintf(stderr, "invalid --tabu value (must be 0..512): %s\n", arg + 7);
                return false;
            }
            options.tabu_threads = static_cast<int>(u);
        } else if (!strncmp(arg, "--tabu-seconds=", 15)) {
            if (!fab_cli::nonnegative_real(arg + 15, d)) {
                fprintf(stderr, "invalid --tabu-seconds value (must be >= 0): %s\n", arg + 15);
                return false;
            }
            options.tabu_seconds = d;
        } else if (!strncmp(arg, "--split=", 8)) {
            if (!fab_cli::unsigned_integer(arg + 8, u) || u > static_cast<uint64_t>(LONG_MAX)) {
                fprintf(stderr, "invalid --split value: %s\n", arg + 8);
                return false;
            }
            options.split = static_cast<long>(u);
        } else if (!strncmp(arg, "--time=", 7)) {
            if (!fab_cli::nonnegative_real(arg + 7, d)) {
                fprintf(stderr, "invalid --time value: %s\n", arg + 7);
                return false;
            }
            options.time_limit = d;
        } else if (!strcmp(arg, "--rule=degree")) {
            options.rule = BranchRule::Degree;
            options.rule_explicit = true;
        } else if (!strcmp(arg, "--rule=dynamic")) {
            options.rule = BranchRule::Dynamic;
            options.rule_explicit = true;
        } else if (!strcmp(arg, "--rule=impact")) {
            options.rule = BranchRule::Impact;
            options.rule_explicit = true;
        } else if (!strcmp(arg, "--rule=domwdeg")) {
            options.rule = BranchRule::DomWdeg;
            options.rule_explicit = true;
        } else if (!strcmp(arg, "--local=mix")) {
            options.local = LocalMode::Mix;
            options.local_explicit = true;
        } else if (!strcmp(arg, "--local=mix62")) {
            options.local = LocalMode::Mix62;
            options.local_explicit = true;
        } else if (!strcmp(arg, "--local=tabu")) {
            options.local = LocalMode::Tabu;
            options.local_explicit = true;
        } else if (!strcmp(arg, "--local=dls")) {
            options.local = LocalMode::Dls;
            options.local_explicit = true;
        } else if (!strncmp(arg, "--gls-decay=", 12)) {
            char *end = nullptr;
            const long long val = strtoll(arg + 12, &end, 10);
            if (*end != '\0' || arg[12] == '\0' || val < 64 || val > INT_MAX) {
                fprintf(stderr, "invalid --gls-decay value (must be >= 64): %s\n", arg + 12);
                return false;
            }
            options.gls_decay = static_cast<int>(val);
            options.gls_decay_set = true;
        } else if (!strncmp(arg, "--init-col=", 11))
            options.init_col_file = arg + 11;
        else if (!strcmp(arg, "--init-col")) {
            if (i + 1 >= argc) {
                fprintf(stderr, "--init-col requires a file path\n");
                return false;
            }
            options.init_col_file = argv[++i];
        } else if (!strcmp(arg, "--val-order=default"))
            options.val_order = ValOrder::Default;
        else if (!strcmp(arg, "--val-order=phase_lcv"))
            options.val_order = ValOrder::PhaseLcv;
        else if (!strcmp(arg, "--cbj"))
            options.cbj = true;
        else if (!strcmp(arg, "--quiet"))
            options.quiet = true;
        else if (!strcmp(arg, "--pairs"))
            options.pairs = true;
        else if (!strcmp(arg, "--order=spread"))
            options.spread = true;
        else if (!strcmp(arg, "--order=tree"))
            options.spread = false;
        else if (!strcmp(arg, "--steal"))
            options.steal = true;
        else if (!strcmp(arg, "--sym"))
            options.sym = true;
        else if (!strcmp(arg, "--avx2=auto"))
            options.avx2 = Avx2Mode::Auto;
        else if (!strcmp(arg, "--avx2=on"))
            options.avx2 = Avx2Mode::On;
        else if (!strcmp(arg, "--avx2=off"))
            options.avx2 = Avx2Mode::Off;
        else if (!strcmp(arg, "--bitboard-dfs=auto"))
            options.bitboard_dfs = BitboardMode::Auto;
        else if (!strcmp(arg, "--bitboard-dfs=on"))
            options.bitboard_dfs = BitboardMode::On;
        else if (!strcmp(arg, "--bitboard-dfs=off"))
            options.bitboard_dfs = BitboardMode::Off;
        else if (!strcmp(arg, "--engine=auto")) {
            options.engine = EngineMode::Auto;
            options.engine_explicit = true;
        } else if (!strcmp(arg, "--engine=dfs")) {
            options.engine = EngineMode::Dfs;
            options.engine_explicit = true;
        } else if (!strcmp(arg, "--engine=cdcl")) {
            options.engine = EngineMode::Cdcl;
            options.engine_explicit = true;
        } else if (!strcmp(arg, "--engine=cnc") || !strcmp(arg, "--cnc")) {
            options.engine = EngineMode::Cnc;
            options.engine_explicit = true;
        } else if (!strcmp(arg, "--engine=race")) {
            options.engine = EngineMode::Race;
            options.engine_explicit = true;
        } else if (!strcmp(arg, "--engine=race-gpu")) {
            options.engine = EngineMode::Race;
            options.engine_explicit = true;
            options.gpu_racer = true;
        } else if (!strcmp(arg, "--gpu-racer")) {
            options.gpu_racer = true;
        } else if (!strcmp(arg, "--no-gpu")) {
            options.no_gpu = true;
            options.gpu_racer = false;
        } else if (!strncmp(arg, "--gpu-walkers=", 14)) {
            if (!fab_cli::unsigned_integer(arg + 14, u) || u == 0 || u > 65536ULL) {
                fprintf(stderr, "invalid --gpu-walkers value: %s\n", arg + 14);
                return false;
            }
            options.gpu_walkers = static_cast<int>(u);
        } else if (!strncmp(arg, "--race-tabu-burst=", 18)) {
            if (!fab_cli::nonnegative_real(arg + 18, d) || d > 60.0) {
                fprintf(stderr, "invalid --race-tabu-burst value (0..60): %s\n", arg + 18);
                return false;
            }
            options.race_tabu_burst = d;
        } else if (!strcmp(arg, "--orbit-sb") || !strcmp(arg, "--orbit-break=on"))
            options.orbit_sb = true;
        else if (!strcmp(arg, "--orbit-break=off"))
            options.orbit_sb = false;
        else if (!strcmp(arg, "--compact-lrat"))
            options.compact_lrat = true;
        else if (!strncmp(arg, "--priority=", 11))
            options.priority = arg + 11;
        else if (!strncmp(arg, "--harvest=", 10)) {
            if (!fab_cli::unsigned_integer(arg + 10, u) || u < 1 || u > 64) {
                fprintf(stderr, "invalid --harvest value (1..64): %s\n", arg + 10);
                return false;
            }
            options.harvest = static_cast<int>(u);
        } else if (!strncmp(arg, "--harvest-out=", 14))
            options.harvest_out_file = arg + 14;
        else if (!strncmp(arg, "--telemetry-json=", 17))
            options.telemetry_json_file = arg + 17;
        else if (!strncmp(arg, "--cube-limit=", 13)) {
            if (!fab_cli::unsigned_integer(arg + 13, u) || u > 1000000ULL) {
                fprintf(stderr, "invalid --cube-limit value: %s\n", arg + 13);
                return false;
            }
            options.cube_limit = static_cast<int>(u);
        } else if (!strncmp(arg, "--cube-depth=", 13)) {
            if (!fab_cli::unsigned_integer(arg + 13, u) || u < 1 || u > 64) {
                fprintf(stderr, "invalid --cube-depth value: %s\n", arg + 13);
                return false;
            }
            options.cube_depth = static_cast<int>(u);
        } else if (!strncmp(arg, "--lrat=", 7))
            options.lrat_file = arg + 7;
        else if (!strncmp(arg, "--cnf-out=", 10))
            options.cnf_out_file = arg + 10;
        else if (!strcmp(arg, "--check-lrat"))
            options.check_lrat = true;
        else if (!strncmp(arg, "--detect-bridges=", 17))
            options.detect_bridges_vtx = arg + 17;
        else if (!strncmp(arg, "--hybrid=", 9)) {
            if (!fab_cli::unsigned_integer(arg + 9, u) || u == 0) {
                fprintf(stderr, "invalid --hybrid value (must be integer >= 1): %s\n", arg + 9);
                return false;
            }
#if defined(FABSOLVER_HYBRID) || defined(FABSOLVER_V7_BRIDGE)
            options.hybrid_nodes = u;
#else
            fprintf(stderr, "--hybrid requires a binary built with -DFABSOLVER_HYBRID or -DFABSOLVER_V7_BRIDGE\n");
            return false;
#endif
        } else if (!strncmp(arg, "--seed=", 7)) {
            if (!fab_cli::unsigned_integer(arg + 7, u)) {
                fprintf(stderr, "invalid --seed value: %s\n", arg + 7);
                return false;
            }
            options.seed = u;
        } else if (!strncmp(arg, "--shard=", 8)) {
            if (options.shard.active()) {
                fprintf(stderr, "error: --shard and --cube-range are mutually exclusive\n");
                return false;
            }
            std::string serr;
            if (!lan::ShardSpec::parse_shard(arg + 8, options.shard, serr)) {
                fprintf(stderr, "error: %s\n", serr.c_str());
                return false;
            }
        } else if (!strncmp(arg, "--cube-range=", 13)) {
            if (options.shard.active()) {
                fprintf(stderr, "error: --shard and --cube-range are mutually exclusive\n");
                return false;
            }
            std::string serr;
            if (!lan::ShardSpec::parse_range(arg + 13, options.shard, serr)) {
                fprintf(stderr, "error: %s\n", serr.c_str());
                return false;
            }
        } else if (!strncmp(arg, "--receipt=", 10))
            options.receipt_file = arg + 10;
        else if (!strncmp(arg, "--best-out=", 11))
            options.best_out_file = arg + 11;
        else if (!strncmp(arg, "--elite-dir=", 12))
            options.elite_dir = arg + 12;
        else if (!strncmp(arg, "--elite-poll=", 13)) {
            if (!fab_cli::unsigned_integer(arg + 13, u) || u < 1 || u > 3600) {
                fprintf(stderr, "invalid --elite-poll value (1..3600): %s\n", arg + 13);
                return false;
            }
            options.elite_poll_sec = static_cast<int>(u);
        } else if (!strncmp(arg, "--warm-fraction=", 16)) {
            if (!fab_cli::nonnegative_real(arg + 16, d) || d > 1.0) {
                fprintf(stderr, "invalid --warm-fraction value (0..1): %s\n", arg + 16);
                return false;
            }
            options.warm_fraction = d;
        } else if (!strcmp(arg, "--dls"))
            options.dls = true;
        else if (!strcmp(arg, "--wide-shake"))
            options.wide_shake = true;
        else if (!strncmp(arg, "--gpu-tool=", 11))
            options.gpu_tool = arg + 11;
        else if (!strncmp(arg, "--stop-file=", 12))
            options.stop_file = arg + 12;
#ifndef FABSOLVER_NO_MODES
        else if (!strncmp(arg, "--certificate=", 14))
            options.certificate_dir = arg + 14;
        else if (!strncmp(arg, "--tree-proof-dir=", 17))
            options.certificate_dir = arg + 17;
        else if (!strncmp(arg, "--checkpoint=", 13))
            options.checkpoint_file = arg + 13;
        else if (!strncmp(arg, "--job-nodes=", 12)) {
            if (!fab_cli::unsigned_integer(arg + 12, u)) {
                fprintf(stderr, "invalid --job-nodes value: %s\n", arg + 12);
                return false;
            }
            options.job_nodes = u;
        } else if (!strncmp(arg, "--checkpoint-every=", 19)) {
            if (!fab_cli::nonnegative_real(arg + 19, d)) {
                fprintf(stderr, "invalid --checkpoint-every value: %s\n", arg + 19);
                return false;
            }
            options.checkpoint_every = d;
        }
#endif
        else {
            fprintf(stderr, "unknown option %s\n", arg);
            return false;
        }
    }
    if (options.tabu_threads > 0) {
        if (!options.threads_set && options.threads <= options.tabu_threads) {
            options.threads = options.tabu_threads + 1;
        } else if (options.threads_set && options.threads <= options.tabu_threads) {
            fprintf(stderr, "--tabu=%d requires --threads >= %d so at least one thread searches the tree\n",
                    options.tabu_threads, options.tabu_threads + 1);
            return false;
        }
    }
#ifndef FABSOLVER_NO_MODES
    if (!options.certificate_dir.empty() && !options.checkpoint_file.empty()) {
        fprintf(stderr, "--certificate and --checkpoint cannot be used together yet\n");
        return false;
    }
    if (!options.certificate_dir.empty() && options.sym) {
        fprintf(stderr, "--sym and --certificate cannot be used together\n");
        return false;
    }
    if (!options.certificate_dir.empty() && options.tabu_threads > 0) {
        fprintf(stderr, "--tabu and --certificate cannot be used together\n");
        return false;
    }
    if (!options.certificate_dir.empty() && options.tabu_seconds > 0.0) {
        fprintf(stderr, "--tabu-seconds and --certificate cannot be used together\n");
        return false;
    }
    if (!options.certificate_dir.empty() && options.rule == BranchRule::DomWdeg) {
        fprintf(stderr, "--rule=domwdeg and --certificate cannot be used together\n");
        return false;
    }
    if (!options.certificate_dir.empty() && options.val_order != ValOrder::Default) {
        fprintf(stderr, "--val-order and --certificate cannot be used together\n");
        return false;
    }
    if (!options.certificate_dir.empty() && options.cbj) {
        fprintf(stderr, "--cbj and --certificate cannot be used together\n");
        return false;
    }
    if (!options.certificate_dir.empty() && !options.init_col_file.empty()) {
        fprintf(stderr, "--init-col and --certificate cannot be used together\n");
        return false;
    }
    if (!options.certificate_dir.empty()
        && (options.steal || options.checkpoint_every != 300.0 || options.job_nodes != 500000)) {
        fprintf(stderr, "--certificate does not support --steal, --checkpoint-every or --job-nodes\n");
        return false;
    }
    if (!options.checkpoint_file.empty()
        && (options.cbj || options.val_order != ValOrder::Default || options.steal || !options.init_col_file.empty())) {
        fprintf(stderr, "--checkpoint does not support --cbj, --val-order, --steal or --init-col\n");
        return false;
    }
    if (options.hybrid_nodes && (options.engine == EngineMode::Cdcl || options.engine == EngineMode::Cnc
                                || !options.cnf_out_file.empty() || !options.lrat_file.empty()
                                || !options.certificate_dir.empty() || !options.checkpoint_file.empty())) {
        fprintf(stderr, "--hybrid requires a DFS search without proof or checkpoint output\n");
        return false;
    }
    if (options.shard.active()) {
        if (!options.certificate_dir.empty() || !options.checkpoint_file.empty() || !options.lrat_file.empty()) {
            fprintf(stderr, "--shard/--cube-range cannot be combined with --certificate, --checkpoint, or --lrat\n");
            return false;
        }
        if (options.steal) {
            fprintf(
                stderr,
                "--shard/--cube-range cannot be combined with --steal (cube boundaries must remain deterministic)\n");
            return false;
        }
        if (options.engine == EngineMode::Cdcl) {
            fprintf(
                stderr,
                "--shard/--cube-range is not supported with --engine=cdcl (use --engine=cnc, --engine=dfs, --engine=race, or --hybrid)\n");
            return false;
        }
        if (options.split == 0) {
            fprintf(stderr, "--shard/--cube-range requires --split >= 1 (or omit --split for auto)\n");
            return false;
        }
    }
    const bool legacy_mode = !options.certificate_dir.empty() || !options.checkpoint_file.empty();
    const bool legacy_engine = (options.engine == EngineMode::Auto || options.engine == EngineMode::Dfs);
    if (legacy_mode
        && (!legacy_engine || (options.gpu_racer && !options.no_gpu) || !options.lrat_file.empty()
            || !options.cnf_out_file.empty())) {
        fprintf(stderr,
                "--certificate/--checkpoint require --engine=auto|dfs and do not support GPU/LRAT/CNF output\n");
        return false;
    }
#endif
    if (!options.cnf_out_file.empty() && options.lrat_file.empty()
        && (options.engine == EngineMode::Dfs || options.engine == EngineMode::Race)) {
        fprintf(stderr, "--cnf-out requires --engine=auto, cdcl or cnc\n");
        return false;
    }
    if (!options.cnf_out_file.empty() && options.cnf_out_file == options.lrat_file) {
        fprintf(stderr, "use separate paths for --cnf-out and --lrat\n");
        return false;
    }
    if ((options.check_lrat || options.compact_lrat) && options.lrat_file.empty()) {
        fprintf(stderr, "--check-lrat/--compact-lrat require --lrat\n");
        return false;
    }
    return true;
}

// A found colouring is trusted only after this check.
bool colouring_is_proper(const Graph &graph, const std::vector<ColourSet> &colouring, int colours = kMaxColours) {
    const ColourSet all = static_cast<ColourSet>((1u << colours) - 1);
    for (int v = 0; v < graph.vertex_count; v++) {
        if (!is_single(colouring[v]) || (colouring[v] & ~all) != 0) {
            fprintf(stderr, "internal error: vertex %d does not have a valid single colour\n", v);
            return false;
        }
    }
    for (const auto &edge : graph.edges) {
        if (colouring[edge.first] == colouring[edge.second]) {
            fprintf(stderr, "internal error: edge %d %d has one colour at both ends\n", edge.first, edge.second);
            return false;
        }
    }
    return true;
}

#ifndef FABSOLVER_NO_MODES
// ---------------------------------------------------------------------------------------------
// Shared checkpoint and certificate utilities.
// ---------------------------------------------------------------------------------------------

void print_colouring_line(const Graph &graph, const std::vector<ColourSet> &colouring) {
    printf("COLOURING ");
    for (int v = 0; v < graph.vertex_count; v++)
        putchar('0' + lowest_bit_position(colouring[v]));
    putchar('\n');
}

size_t pieces_wanted(const Options &options) {
    if (options.split >= 0)
        return static_cast<size_t>(options.split);
    if (options.shard.active())
        return std::max<size_t>(256, options.shard.shard_total * 64);
    return options.threads > 1 ? static_cast<size_t>(256) * options.threads : 1;
}

bool are_neighbours(const Graph &graph, int a, int b) {
    for (int i = graph.first_neighbour[a]; i < graph.first_neighbour[a + 1]; i++) {
        if (graph.neighbour[i] == b)
            return true;
    }
    return false;
}

// ---------------------------------------------------------------------------------------------
// --certificate=<new folder>.  Files (all numbers low byte first):
//   frontier.bin   "FABFRN1\n", vertices:u16, edges:u32, k:u8 (4), pair rule:u8, three pins (vertex:u16, colour:u8),
//                  node count:u32, root:u32 (0), then per node  type:u8, vertex:u16, colour set:u8, job:u32,
//                  children:u8 and one u32 index per child.  Type 1 = a branching node of the cut, one child for
//                  every colour of its set, lowest first; type 0 = that colour is a conflict; type 2 = piece `job`.
//   job_<N>.tree   "FABJOB1\n", N:u32, the branching vertex (u16) of every node of the piece in the order of the
//                  search, then "COMPLETE".  A piece that was not searched to the end has no "COMPLETE".
// ---------------------------------------------------------------------------------------------

void put16(FILE *file, unsigned x) {
    fputc(static_cast<int>(x & 255), file);
    fputc(static_cast<int>((x >> 8) & 255), file);
}

void put32(FILE *file, unsigned x) {
    put16(file, x & 65535);
    put16(file, x >> 16);
}

[[maybe_unused]]
int run_certificate(const Graph &graph, const Options &options) {
    const int n = graph.vertex_count;
    const int m = static_cast<int>(graph.edges.size());

    if (options.colours != 4 || options.seed != 0 || options.spread || options.sym || options.tabu_threads > 0
        || options.tabu_seconds > 0.0 || options.hybrid_nodes > 0) {
        fprintf(
            stderr,
            "--certificate (format 1) needs k = 4, no --seed, no --sym, no --tabu, no --tabu-seconds, no --hybrid and the default order\n");
        return 2;
    }
    {
        std::vector<std::pair<int, int>> sorted;
        for (const auto &edge : graph.edges)
            sorted.push_back({std::min(edge.first, edge.second), std::max(edge.first, edge.second)});
        std::sort(sorted.begin(), sorted.end());
        if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end()) {
            fprintf(stderr, "--certificate needs every edge once in the graph file\n");
            return 2;
        }
    }

    // The three pins, read here once more: exactly three positive literals, colours 0, 1, 2, on a triangle.
    std::vector<int> pin;
    {
        std::ifstream in(options.literal_file);
        long literal = 0;
        bool good = static_cast<bool>(in);
        while (good && in >> literal) {
            if (literal == 0)
                continue;
            if (literal < 1 || literal > 4L * n || (literal - 1) % 4 != static_cast<long>(pin.size()))
                good = false;
            else
                pin.push_back(static_cast<int>((literal - 1) / 4));
        }
        if (good && (!in.eof() || pin.size() != 3))
            good = false;
        if (good)
            good = are_neighbours(graph, pin[0], pin[1]) && are_neighbours(graph, pin[0], pin[2])
                   && are_neighbours(graph, pin[1], pin[2]);
        if (!good) {
            fprintf(
                stderr,
                "--certificate needs --lits with exactly three pins: the corners of a triangle, colours 0, 1, 2 in this order\n");
            return 2;
        }
    }

#ifdef _WIN32
    const bool made = _mkdir(options.certificate_dir.c_str()) == 0;
#else
    const bool made = mkdir(options.certificate_dir.c_str(), 0777) == 0;
#endif
    if (!made) {
        fprintf(stderr, "cannot make the folder %s (a certificate needs a NEW folder)\n",
                options.certificate_dir.c_str());
        return 2;
    }

    Shared shared;
    shared.start = std::chrono::steady_clock::now();
    shared.time_limit = options.time_limit;

    std::unique_ptr<Searcher> root(new Searcher(graph, options, shared));
    const std::vector<int> colour_in = {0, 1, 2, 3};
    bool consistent = true;
    if (!apply_literals(options.literal_file, graph, 4, colour_in, *root, consistent))
        return 2;
    if (consistent)
        consistent = root->propagate_all_singles();
    root->forget_undo_history();

    // The cut, as split_tree() makes it, with every node and every colour case written down.
    struct Node {
        unsigned type = 0, vertex = 0, set = 0, job = 0;
        std::vector<unsigned> children;
    };

    struct Piece {
        std::vector<ColourSet> state;
        unsigned node;
    };

    std::vector<Node> tree(1);
    std::vector<Piece> pieces;
    if (consistent)
        pieces.push_back({root->snapshot(), 0});

    const size_t wanted = pieces_wanted(options);
    uint64_t split_nodes = 0;
    bool colourable = false, timed_out = false;
    std::vector<ColourSet> colouring;

    while (!pieces.empty() && pieces.size() < wanted && !colourable && !timed_out) {
        std::vector<Piece> next;
        for (const Piece &piece : pieces) {
            root->load(piece.state);
            const int v = root->choose_vertex();
            if (v < 0) {
                colouring = piece.state;
                colourable = true;
                break;
            }
            if ((++split_nodes & 1023) == 0 && shared.seconds() > shared.time_limit) {
                timed_out = true;
                break;
            }
            ColourSet untried = root->possible(v);
            if (root->sym())
                untried = Searcher::branch_colours(untried, root->fresh_colours());
            tree[piece.node].type = 1;
            tree[piece.node].vertex = static_cast<unsigned>(v);
            tree[piece.node].set = untried;

            while (untried != 0) {
                const ColourSet colour = lowest_colour(untried);
                untried ^= colour;

                const unsigned child = static_cast<unsigned>(tree.size());
                tree.emplace_back(); // type 0 until shown otherwise
                tree[piece.node].children.push_back(child);

                const int mark = root->undo_mark();
                if (root->restrict_and_propagate(v, colour))
                    next.push_back({root->snapshot(), child});
                root->undo_to(mark);
            }
        }
        if (!colourable && !timed_out)
            pieces.swap(next);
    }

    std::atomic<bool> write_failed{false};
    if (!colourable && !timed_out) {
        for (size_t j = 0; j < pieces.size(); j++) {
            tree[pieces[j].node].type = 2;
            tree[pieces[j].node].job = static_cast<unsigned>(j);
        }
        const std::string path = options.certificate_dir + "/frontier.bin";
        FILE *file = fopen(path.c_str(), "wb");
        if (!file) {
            fprintf(stderr, "cannot write %s\n", path.c_str());
            return 2;
        }
        fwrite("FABFRN1\n", 1, 8, file);
        put16(file, static_cast<unsigned>(n));
        put32(file, static_cast<unsigned>(m));
        fputc(4, file);
        fputc(options.pairs ? 1 : 0, file);
        for (int c = 0; c < 3; c++) {
            put16(file, static_cast<unsigned>(pin[c]));
            fputc(c, file);
        }
        put32(file, static_cast<unsigned>(tree.size()));
        put32(file, 0);
        for (const Node &node : tree) {
            fputc(static_cast<int>(node.type), file);
            put16(file, node.vertex);
            fputc(static_cast<int>(node.set), file);
            put32(file, node.job);
            fputc(static_cast<int>(node.children.size()), file);
            for (unsigned child : node.children)
                put32(file, child);
        }
        const bool bad = ferror(file) != 0;
        if (fclose(file) != 0 || bad) {
            fprintf(stderr, "cannot write %s\n", path.c_str());
            return 2;
        }

        std::atomic<size_t> next_job{0};
        const double pool_start = shared.seconds();
        auto worker = [&]() {
            std::unique_ptr<CheckpointSearcher> searcher(new CheckpointSearcher(graph, options, shared));
            double busy = 0, longest = 0;
            for (;;) {
                const size_t j = next_job.fetch_add(1);
                if (j >= pieces.size() || shared.stop.load())
                    break;

                const std::string name = options.certificate_dir + "/job_" + std::to_string(j) + ".tree";
                FILE *out = fopen(name.c_str(), "wb");
                if (!out) {
                    write_failed = true;
                    shared.stop = true;
                    break;
                }
                setvbuf(out, nullptr, _IOFBF, 1 << 20);
                fwrite("FABJOB1\n", 1, 8, out);
                put32(out, static_cast<unsigned>(j));

                const double job_start = shared.seconds();
                searcher->load(pieces[j].state);
                searcher->record_into(out);
                const bool found = searcher->solve_recording();
                bool good = searcher->finish_record();
                const double job_seconds = shared.seconds() - job_start;
                busy += job_seconds;
                if (job_seconds > longest)
                    longest = job_seconds;

                // "COMPLETE" only for a piece searched to the end without a colouring.
                if (!found && !shared.stop.load())
                    fwrite("COMPLETE", 1, 8, out);
                if (ferror(out) != 0)
                    good = false;
                if (fclose(out) != 0)
                    good = false;
                if (!good) {
                    write_failed = true;
                    shared.stop = true;
                    break;
                }
                if (found) {
                    std::lock_guard<std::mutex> lock(shared.colouring_mutex);
                    if (!shared.found) {
                        shared.colouring = searcher->snapshot();
                        shared.found = true;
                    }
                    shared.stop = true;
                    break;
                }
            }
            shared.nodes += searcher->nodes();
            std::lock_guard<std::mutex> lock(shared.colouring_mutex);
            shared.busy_seconds += busy;
            if (longest > shared.longest_job)
                shared.longest_job = longest;
        };
        const int cert_workers = std::max(1, std::min(options.threads, static_cast<int>(pieces.size())));
        std::vector<std::thread> pool;
        for (int i = 0; i < cert_workers; i++)
            pool.emplace_back(worker);
        for (auto &thread : pool)
            thread.join();
        shared.pool_seconds = shared.seconds() - pool_start;

        if (shared.found) {
            colouring = shared.colouring;
            colourable = true;
        }
        if (shared.timed_out.load())
            timed_out = true;
    }

    double busy = 1.0;
    if (shared.pool_seconds > 0)
        busy = shared.busy_seconds / (shared.pool_seconds * std::max(1, options.threads));
    if (busy > 1.0)
        busy = 1.0;
    const unsigned long long nodes = shared.nodes.load() + split_nodes;
    const double seconds = shared.seconds();

    if (colourable) {
        if (!colouring_is_proper(graph, colouring, 4))
            return 2;
        printf(
            "RESULT COLOURABLE n=%d m=%d k=4 nodes=%llu seconds=%.3f threads=%d subproblems=%zu busy=%.2f longest_job=%.3f certificate=none\n",
            n, m, nodes, seconds, options.threads, pieces.size(), busy, shared.longest_job);
        if (!options.quiet)
            print_colouring_line(graph, colouring);
        return 10;
    }
    if (write_failed.load()) {
        fprintf(stderr, "the certificate could not be written; no answer is given\n");
        return 2;
    }
    if (timed_out) {
        printf(
            "RESULT TIMEOUT n=%d m=%d k=4 nodes=%llu seconds=%.3f threads=%d subproblems=%zu busy=%.2f longest_job=%.3f certificate=incomplete\n",
            n, m, nodes, seconds, options.threads, pieces.size(), busy, shared.longest_job);
        return 0;
    }

    // Human-readable summary outside the checked proof.
    {
        const std::string path = options.certificate_dir + "/certificate.txt";
        if (FILE *note = fopen(path.c_str(), "w")) {
            fprintf(note,
                    "FabSolver version 6 certificate, format 1 (frontier.bin FABFRN1, job_<N>.tree FABJOB1)\n"
                    "claim: the graph has no proper colouring with 4 colours\n"
                    "vertices %d\nedges %d\npins %d %d %d (colours 0 1 2, a triangle)\npair rule %d\nrule %s\n"
                    "pieces %zu\nbranching nodes %llu\n"
                    "A claim is established only by a replay of these files against the graph by a separate checker.\n",
                    n, m, pin[0], pin[1], pin[2], options.pairs ? 1 : 0,
                    options.rule == BranchRule::Impact   ? "impact"
                    : options.rule == BranchRule::Degree ? "degree"
                                                         : "dynamic",
                    pieces.size(), nodes);
            fclose(note);
        }
    }
    printf(
        "RESULT NOT_COLOURABLE n=%d m=%d k=4 nodes=%llu seconds=%.3f threads=%d subproblems=%zu busy=%.2f longest_job=%.3f certificate=%s\n",
        n, m, nodes, seconds, options.threads, pieces.size(), busy, shared.longest_job,
        options.certificate_dir.c_str());
    return 20;
}

// ---------------------------------------------------------------------------------------------
// --checkpoint=<file>: an interruptible run.
//
// The file ("FABCKP2\n", low byte first): fingerprint:u64, vertices:u32, k:u8, rule:u8, pair rule:u8,
// status:u8 (0 = open states follow, 10 = finished COLOURABLE with the colouring as the one state,
// 20 = finished NOT_COLOURABLE), nodes so far:u64, states:u64, then one byte per vertex per state (its colour set),
// then checksum:u64 over everything before it.  The fingerprint covers the graph as read, k, rule, pair rule and
// the bytes of the literal file.  A file is written beside the old one and then put in its place in one step.
// ---------------------------------------------------------------------------------------------

struct Fnv64 {
    uint64_t value = 1469598103934665603ULL;

    void byte(unsigned char b) {
        value ^= b;
        value *= 1099511628211ULL;
    }

    void number(uint64_t x) {
        for (int i = 0; i < 8; i++)
            byte(static_cast<unsigned char>(x >> (8 * i)));
    }
};

void append_number(std::string &out, uint64_t x, int bytes) {
    for (int i = 0; i < bytes; i++)
        out.push_back(static_cast<char>((x >> (8 * i)) & 255));
}

uint64_t read_number(const std::string &in, size_t at, int bytes) {
    uint64_t x = 0;
    for (int i = 0; i < bytes; i++)
        x |= static_cast<uint64_t>(static_cast<unsigned char>(in[at + i])) << (8 * i);
    return x;
}

bool compute_run_fingerprint(const Graph &graph, const Options &options, uint64_t &out) {
    Fnv64 f;
    f.number(static_cast<uint64_t>(graph.vertex_count));
    f.number(graph.edges.size());
    for (const auto &edge : graph.edges) {
        f.number(static_cast<uint64_t>(edge.first));
        f.number(static_cast<uint64_t>(edge.second));
    }
    f.number(static_cast<uint64_t>(options.colours));
    f.number(static_cast<uint64_t>(options.rule));
    f.number(options.pairs ? 1 : 0);
    if (options.sym)
        f.number(0x53594D31ULL);
    f.number(options.literal_file.empty() ? 0 : 1);
    if (!options.literal_file.empty()) {
        std::ifstream in(options.literal_file, std::ios::binary);
        if (!in) {
            fprintf(stderr, "cannot read %s\n", options.literal_file.c_str());
            return false;
        }
        uint64_t len = 0;
        char c;
        while (in.get(c)) {
            f.byte(static_cast<unsigned char>(c));
            len++;
        }
        if (!in.eof()) {
            fprintf(stderr, "error reading %s\n", options.literal_file.c_str());
            return false;
        }
        f.number(len);
    }
    out = f.value;
    return true;
}

bool write_checkpoint(const Graph &graph, const Options &options, uint64_t fingerprint, int status, uint64_t nodes,
                      const std::deque<std::vector<ColourSet>> &states) {
    const size_t n = static_cast<size_t>(graph.vertex_count);
    std::string data = "FABCKP2\n";
    append_number(data, fingerprint, 8);
    append_number(data, n, 4);
    append_number(data, static_cast<uint64_t>(options.colours), 1);
    append_number(data, static_cast<uint64_t>(options.rule), 1);
    append_number(data, options.pairs ? 1 : 0, 1);
    append_number(data, static_cast<uint64_t>(status), 1);
    append_number(data, nodes, 8);
    append_number(data, states.size(), 8);
    for (const auto &state : states)
        data.append(reinterpret_cast<const char *>(state.data()), n);
    Fnv64 sum;
    for (char c : data)
        sum.byte(static_cast<unsigned char>(c));
    append_number(data, sum.value, 8);

    return lan::atomic_write_text(options.checkpoint_file, data);
}

// 0 = no file (a fresh run), 1 = read, -1 = a file that cannot be used (the reason is printed).
int read_checkpoint(const Graph &graph, const Options &options, uint64_t fingerprint, int &status, uint64_t &nodes,
                    std::deque<std::vector<ColourSet>> &states) {
    errno = 0;
    std::ifstream in(options.checkpoint_file, std::ios::binary);
    if (!in) {
        if (errno == ENOENT)
            return 0;
        fprintf(stderr, "STOPPED: cannot read existing checkpoint %s: %s\n", options.checkpoint_file.c_str(),
                std::strerror(errno ? errno : EIO));
        return -1;
    }
    const std::string data((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (in.bad()) {
        fprintf(stderr, "STOPPED: error reading checkpoint %s\n", options.checkpoint_file.c_str());
        return -1;
    }
    const size_t n = static_cast<size_t>(graph.vertex_count);
    const size_t head = 8 + 8 + 4 + 4 + 8 + 8;
    const char *const name = options.checkpoint_file.c_str();

    if (data.size() < head + 8 || data.compare(0, 8, "FABCKP2\n") != 0) {
        fprintf(stderr, "STOPPED: %s is not a FabSolver checkpoint (or is cut short)\n", name);
        return -1;
    }
    Fnv64 sum;
    for (size_t i = 0; i + 8 < data.size(); i++)
        sum.byte(static_cast<unsigned char>(data[i]));
    if (sum.value != read_number(data, data.size() - 8, 8)) {
        fprintf(stderr, "STOPPED: %s is damaged (checksum)\n", name);
        return -1;
    }
    if (read_number(data, 8, 8) != fingerprint || read_number(data, 16, 4) != n
        || read_number(data, 20, 1) != static_cast<uint64_t>(options.colours)
        || read_number(data, 21, 1) != static_cast<uint64_t>(options.rule)
        || read_number(data, 22, 1) != (options.pairs ? 1u : 0u)) {
        fprintf(stderr,
                "STOPPED: %s belongs to another graph, other literals or other options (k, --rule, --pairs, --sym)\n",
                name);
        return -1;
    }
    status = static_cast<int>(read_number(data, 23, 1));
    nodes = read_number(data, 24, 8);
    const uint64_t count = read_number(data, 32, 8);
    if ((status != 0 && status != 10 && status != 20) || count > (data.size() - head - 8) / (n ? n : 1)
        || data.size() != head + count * n + 8 || (status == 0 && count == 0) || (status == 10 && count != 1)
        || (status == 20 && count != 0)) {
        fprintf(stderr, "STOPPED: %s has an impossible header\n", name);
        return -1;
    }
    const ColourSet all = static_cast<ColourSet>((1u << options.colours) - 1);
    states.clear();
    for (uint64_t s = 0; s < count; s++) {
        std::vector<ColourSet> state(n);
        if (n > 0)
            memcpy(state.data(), data.data() + head + s * n, n);
        for (ColourSet set : state) {
            if (set == 0 || (set & ~all) != 0) {
                fprintf(stderr, "STOPPED: %s holds an impossible colour set\n", name);
                return -1;
            }
        }
        states.push_back(std::move(state));
    }
    return 1;
}

[[maybe_unused]]
int run_interruptible(const Graph &graph, const Options &options) {
    const int n = graph.vertex_count;
    const int m = static_cast<int>(graph.edges.size());
    const int k = options.colours;

    if (options.seed != 0 || options.spread || options.job_nodes == 0 || options.hybrid_nodes > 0) {
        fprintf(stderr, "--checkpoint needs no --seed, no --hybrid, the default order and --job-nodes above 0\n");
        return 2;
    }

    Shared shared;
    shared.start = std::chrono::steady_clock::now();
    shared.time_limit = 1e18; // the limit is watched below, not inside the searchers

    uint64_t fingerprint = 0;
    if (!compute_run_fingerprint(graph, options, fingerprint))
        return 2;
    std::deque<std::vector<ColourSet>> queue;
    uint64_t earlier_nodes = 0;
    int status = 0;
    const int have = read_checkpoint(graph, options, fingerprint, status, earlier_nodes, queue);
    if (have < 0)
        return 2;

    uint64_t split_nodes = 0;
    bool colourable = false;
    std::vector<ColourSet> colouring;
    bool finished_before = false;

    if (have == 1 && status == 20)
        finished_before = true;
    if (have == 1 && status == 10) {
        colouring = queue.front();
        colourable = true;
        finished_before = true;
        queue.clear();
    }
    if (have == 0) {
        std::unique_ptr<Searcher> root(new Searcher(graph, options, shared));
        std::vector<int> colour_in(k);
        for (int c = 0; c < k; c++)
            colour_in[c] = c;
        bool consistent = true;
        if (!apply_literals(options.literal_file, graph, k, colour_in, *root, consistent))
            return 2;
        if (consistent)
            consistent = root->propagate_all_singles();
        root->forget_undo_history();

        // The same cut as the normal search, finished whatever the time limit says (it takes milliseconds,
        // and half a round of it cannot be saved).
        std::vector<std::vector<ColourSet>> open;
        if (consistent)
            open.push_back(root->snapshot());
        size_t wanted = pieces_wanted(options);
        const size_t memory_cap = std::max<size_t>(
            1, (static_cast<size_t>(2) << 30) / std::max<size_t>(1, static_cast<size_t>(graph.vertex_count)));
        if (wanted > memory_cap) {
            if (options.split >= 0) {
                fprintf(stderr, "note: --split=%zu capped at %zu pieces (2 GB cut budget)\n", wanted, memory_cap);
            }
            wanted = memory_cap;
        }
        if (split_tree(*root, wanted, open, split_nodes, shared)) {
            colouring = shared.colouring;
            colourable = true;
        }
        for (auto &state : open)
            queue.push_back(std::move(state));
    }
    const size_t pieces_at_start = queue.size();

    std::atomic<bool> pause{false}; // set = every job hands its work back
    std::mutex mutex;
    std::condition_variable changed;
    size_t active = 0;
    bool quit = false, found = colourable;
    uint64_t run_nodes = 0; // by the jobs of this run
    bool interrupted = false, save_failed = false;
    double busy_seconds = 0, longest_job = 0;
    const double pool_start = shared.seconds();

    auto worker = [&]() {
        std::unique_ptr<CheckpointSearcher> searcher(new CheckpointSearcher(graph, options, shared, &pause));
        std::vector<std::vector<ColourSet>> open;
        for (;;) {
            std::vector<ColourSet> state;
            {
                std::unique_lock<std::mutex> lock(mutex);
                changed.wait(lock, [&] {
                    return quit || (!pause.load() && !queue.empty());
                });
                if (quit)
                    break;
                state = std::move(queue.back());
                queue.pop_back();
                active++;
            }
            searcher->load(state);
            uint64_t allowance = options.job_nodes;
            open.clear();
            const uint64_t nodes_before = searcher->nodes();
            const double job_start = shared.seconds();
            const int outcome = searcher->solve_within(allowance, open);
            const double job_seconds = shared.seconds() - job_start;
            {
                std::lock_guard<std::mutex> lock(mutex);
                active--;
                run_nodes += searcher->nodes() - nodes_before;
                busy_seconds += job_seconds;
                if (job_seconds > longest_job)
                    longest_job = job_seconds;
                if (outcome == 1) {
                    if (!found) {
                        colouring = searcher->snapshot();
                        found = true;
                    }
                    pause = true; // the others hand back at once
                } else {
                    for (auto &piece : open)
                        queue.push_back(std::move(piece));
                }
            }
            changed.notify_all();
        }
    };

    if (!finished_before && !found && !queue.empty()) {
        g_interrupt = 0;
        auto prev_int = std::signal(SIGINT, note_interrupt);
        auto prev_term = std::signal(SIGTERM, note_interrupt);

        const int worker_count = std::max(1, options.threads);
        std::vector<std::thread> pool;
        for (int i = 0; i < worker_count; i++)
            pool.emplace_back(worker);

        double last_save = shared.seconds();
        {
            std::unique_lock<std::mutex> lock(mutex);
            for (;;) {
                changed.wait_for(lock, std::chrono::milliseconds(100));
                if (found || (queue.empty() && active == 0))
                    break;

                const double now = shared.seconds();
                bool stop_now = now > options.time_limit || g_interrupt != 0;
                if (!stop_now && !options.stop_file.empty())
                    stop_now = static_cast<bool>(std::ifstream(options.stop_file));
                const bool save_now = options.checkpoint_every > 0 && now - last_save >= options.checkpoint_every;
                if (!stop_now && !save_now)
                    continue;

                pause = true; // every job hands back within a few nodes
                changed.wait(lock, [&] {
                    return active == 0;
                });
                if (found || queue.empty())
                    break;
                if (!write_checkpoint(graph, options, fingerprint, 0, earlier_nodes + split_nodes + run_nodes, queue)) {
                    save_failed = true;
                    break;
                }
                if (stop_now) {
                    interrupted = true;
                    break;
                }
                last_save = shared.seconds();
                pause = false;
                changed.notify_all();
            }
            pause = true;
            changed.wait(lock, [&] {
                return active == 0;
            });
            quit = true;
        }
        changed.notify_all();
        for (auto &thread : pool)
            thread.join();
        std::signal(SIGINT, prev_int);
        std::signal(SIGTERM, prev_term);
        colourable = found;
    }
    const double pool_seconds = shared.seconds() - pool_start;

    double busy = 1.0;
    if (pool_seconds > 0 && busy_seconds > 0)
        busy = busy_seconds / (pool_seconds * std::max(1, options.threads));
    if (busy > 1.0)
        busy = 1.0;
    const unsigned long long nodes = earlier_nodes + split_nodes + run_nodes;
    const double seconds = shared.seconds();
    const char *const name = options.checkpoint_file.c_str();

    if (save_failed) {
        fprintf(stderr, "STOPPED: cannot write %s; the earlier file, if any, is unchanged\n", name);
        return 2;
    }
    if (colourable) {
        if (!colouring_is_proper(graph, colouring, k))
            return 2;
        if (!finished_before) {
            std::deque<std::vector<ColourSet>> one(1, colouring);
            if (!write_checkpoint(graph, options, fingerprint, 10, nodes, one))
                fprintf(stderr, "note: cannot write %s\n", name);
        }
        printf(
            "RESULT COLOURABLE n=%d m=%d k=%d nodes=%llu seconds=%.3f threads=%d subproblems=%zu busy=%.2f longest_job=%.3f checkpoint=%s\n",
            n, m, k, nodes, seconds, options.threads, pieces_at_start, busy, longest_job,
            finished_before ? "answer_on_file" : "finished");
        if (!options.quiet)
            print_colouring_line(graph, colouring);
        return 10;
    }
    if (interrupted) {
        fprintf(stderr, "PAUSED: %zu open states saved in %s; run the same command again to continue\n", queue.size(),
                name);
        printf(
            "RESULT TIMEOUT n=%d m=%d k=%d nodes=%llu seconds=%.3f threads=%d subproblems=%zu busy=%.2f longest_job=%.3f checkpoint=saved open=%zu\n",
            n, m, k, nodes, seconds, options.threads, pieces_at_start, busy, longest_job, queue.size());
        return 0;
    }
    if (!finished_before) {
        const std::deque<std::vector<ColourSet>> none;
        if (!write_checkpoint(graph, options, fingerprint, 20, nodes, none))
            fprintf(stderr, "note: cannot write %s\n", name);
    }
    printf(
        "RESULT NOT_COLOURABLE n=%d m=%d k=%d nodes=%llu seconds=%.3f threads=%d subproblems=%zu busy=%.2f longest_job=%.3f checkpoint=%s\n",
        n, m, k, nodes, seconds, options.threads, pieces_at_start, busy, longest_job,
        finished_before ? "answer_on_file" : "finished");
    return 20;
}
#endif  // FABSOLVER_NO_MODES

// ---------------------------------------------------------------------------------------------
// Large graph solver (n > 1024 or k > 6, up to n <= 2^24 and k <= 8).
// Uses unsigned 32-bit undo entries ((uint32_t(v) << 8) | before), an explicit heap stack,
// and a compact 28 x 256 pair-only ImpactTable (7 KB instead of 64 KB), leaving Searcher for
// n <= 1024, k <= 6 completely untouched.
// ---------------------------------------------------------------------------------------------
namespace fab_big {

struct BigPairTables {
    uint8_t is_pair[256];
    uint8_t pair_index[256];
    uint8_t removal_classes[256];
    uint8_t impact[28][256];

    BigPairTables() {
        int next_pair = 0;
        for (int a = 0; a < 256; a++) {
            const int bits = count_bits(static_cast<unsigned>(a));
            is_pair[a] = static_cast<uint8_t>(bits == 2);
            removal_classes[a] = static_cast<uint8_t>(bits == 2 ? 1 : bits == 3 ? 2 : 0);
            if (bits == 2) {
                pair_index[a] = static_cast<uint8_t>(next_pair);
                for (int b = 0; b < 256; b++) {
                    const int sb = count_bits(static_cast<unsigned>(b));
                    impact[next_pair][b] =
                        static_cast<uint8_t>(sb < 2 ? 0 : count_bits(static_cast<unsigned>(a & b)) * (sb == 2 ? 4 : 1));
                }
                next_pair++;
            } else {
                pair_index[a] = 0;
            }
        }
    }
};

static const BigPairTables kBigTables;

struct BigGraph {
    int vertex_count = 0;
    std::vector<std::pair<int, int>> edges;
    std::vector<size_t> first_neighbour;
    std::vector<uint32_t> neighbour;
    std::vector<uint16_t> neighbour16;
    bool use_u16 = false;
    std::vector<int> by_degree;
    std::vector<int> by_input_order;
    std::vector<int> internal_of;
    std::vector<size_t> first_triangle;
    std::vector<uint32_t> triangle_x, triangle_z;

    int degree(int v) const {
        return static_cast<int>(first_neighbour[static_cast<size_t>(v) + 1] - first_neighbour[static_cast<size_t>(v)]);
    }
};

void build_big_graph(int vertex_count, std::vector<std::pair<int, int>> edges, BigGraph &graph, uint64_t seed) {
    graph = BigGraph{};
    graph.vertex_count = vertex_count;
    graph.edges = std::move(edges);
    const int n = graph.vertex_count;
    std::vector<int> seed_map(n);
    if (seed != 0) {
        SplitMix64 random{seed};
        seed_map = random_order(n, random);
        for (auto &edge : graph.edges) {
            edge.first = seed_map[edge.first];
            edge.second = seed_map[edge.second];
        }
    } else {
        for (int v = 0; v < n; v++)
            seed_map[v] = v;
    }
    std::vector<int> pre_deg(n, 0);
    for (const auto &edge : graph.edges) {
        pre_deg[edge.first]++;
        pre_deg[edge.second]++;
    }
    std::vector<int> order(n);
    for (int v = 0; v < n; v++)
        order[v] = v;
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        return pre_deg[a] > pre_deg[b];
    });
    graph.by_input_order.resize(n);
    for (int p = 0; p < n; p++)
        graph.by_input_order[order[p]] = p;
    graph.internal_of.resize(n);
    for (int orig_v = 0; orig_v < n; orig_v++)
        graph.internal_of[orig_v] = graph.by_input_order[seed_map[orig_v]];
    for (auto &edge : graph.edges) {
        edge.first = graph.by_input_order[edge.first];
        edge.second = graph.by_input_order[edge.second];
    }
    std::vector<int> degree(n, 0);
    for (const auto &edge : graph.edges) {
        degree[edge.first]++;
        degree[edge.second]++;
    }
    graph.first_neighbour.assign(static_cast<size_t>(n) + 1, 0);
    for (int v = 0; v < n; v++)
        graph.first_neighbour[v + 1] = graph.first_neighbour[v] + static_cast<size_t>(degree[v]);
    graph.neighbour.assign(2 * graph.edges.size(), 0);
    std::vector<size_t> fill(graph.first_neighbour.begin(), graph.first_neighbour.end() - 1);
    for (const auto &edge : graph.edges) {
        graph.neighbour[fill[edge.first]++] = static_cast<uint32_t>(edge.second);
        graph.neighbour[fill[edge.second]++] = static_cast<uint32_t>(edge.first);
    }
    for (int v = 0; v < n; v++) {
        std::sort(graph.neighbour.begin() + static_cast<ptrdiff_t>(graph.first_neighbour[v]),
                  graph.neighbour.begin() + static_cast<ptrdiff_t>(graph.first_neighbour[v + 1]));
    }
    graph.use_u16 = (n <= 65535);
    if (graph.use_u16) {
        graph.neighbour16.resize(graph.neighbour.size());
        for (size_t i = 0; i < graph.neighbour.size(); i++)
            graph.neighbour16[i] = static_cast<uint16_t>(graph.neighbour[i]);
    }
    graph.by_degree.resize(n);
    for (int v = 0; v < n; v++)
        graph.by_degree[v] = v;
    std::vector<int> neighbour_of(n, -1);
    graph.first_triangle.assign(static_cast<size_t>(n) + 1, 0);
    for (int v = 0; v < n; v++) {
        const size_t begin = graph.first_neighbour[v], end = graph.first_neighbour[v + 1];
        for (size_t i = begin; i < end; i++)
            neighbour_of[graph.neighbour[i]] = v;
        for (size_t i = begin; i < end; i++) {
            const uint32_t x = graph.neighbour[i];
            const size_t x_end = graph.first_neighbour[x + 1];
            for (size_t j = graph.first_neighbour[x]; j < x_end; j++) {
                const uint32_t z = graph.neighbour[j];
                if (z != static_cast<uint32_t>(v) && neighbour_of[z] == v) {
                    graph.triangle_x.push_back(x);
                    graph.triangle_z.push_back(z);
                }
            }
        }
        graph.first_triangle[v + 1] = graph.triangle_x.size();
    }
}

[[maybe_unused]]
bool colouring_is_proper_big(const BigGraph &graph, const std::vector<ColourSet> &colouring, int colours) {
    const ColourSet all = static_cast<ColourSet>((1u << colours) - 1);
    for (int v = 0; v < graph.vertex_count; v++) {
        if (!is_single(colouring[v]) || (colouring[v] & ~all) != 0)
            return false;
    }
    for (const auto &edge : graph.edges) {
        if (colouring[edge.first] == colouring[edge.second])
            return false;
    }
    return true;
}

class SearcherBig {
  public:
    static const unsigned kUndoShift = 8;
    static const uint32_t kUndoMask = 0xFFu;

    SearcherBig(const BigGraph &graph, const Options &options, Shared &shared)
        : graph_(graph), options_(options), shared_(shared) {
        const ColourSet all = static_cast<ColourSet>((1u << options.colours) - 1);
        possible_.assign(static_cast<size_t>(graph.vertex_count), all);
        undo_.assign(static_cast<size_t>(graph.vertex_count) * static_cast<size_t>(options.colours) + 2, 0);
        pending_.assign(static_cast<size_t>(graph.vertex_count) + 1, 0);
        two_.assign(static_cast<size_t>(graph.vertex_count) + 1, 0);
        random_colours_ = options.seed != 0;
        pairs_ = options.pairs;
        domwdeg_ = (options.rule == BranchRule::DomWdeg);
        val_order_ = options.val_order;
        cbj_ = options.cbj;
        random_.state = options.seed * 0x9E3779B97F4A7C15ULL + 0x632BE59BD9B4E019ULL;
        if (domwdeg_) {
            wdeg_.resize(static_cast<size_t>(graph.vertex_count));
            for (int v = 0; v < graph.vertex_count; v++) {
                wdeg_[static_cast<size_t>(v)] = static_cast<uint32_t>(std::max(1, graph.degree(v)));
            }
            in_hot_.assign(static_cast<size_t>(graph.vertex_count), 0);
            hot_verts_.reserve(256);
        }
        if (domwdeg_ || val_order_ == ValOrder::PhaseLcv) {
            phase_.assign(static_cast<size_t>(graph.vertex_count), 0);
        }
        if (cbj_) {
            elim_deps_.assign(static_cast<size_t>(graph.vertex_count) * kBigMaxColours, 0ULL);
        }
    }

    ColourSet possible(int v) const {
        return possible_[static_cast<size_t>(v)];
    }

    uint64_t nodes() const {
        return nodes_;
    }

    ColourSet fresh_colours(bool &permanently_none) const {
        const ColourSet all = static_cast<ColourSet>((1u << options_.colours) - 1);
        ColourSet open = all, used = 0;
        for (const ColourSet s : possible_) {
            if (is_single(s))
                used = static_cast<ColourSet>(used | s);
            else
                open = static_cast<ColourSet>(open & s);
        }
        const ColourSet unused = static_cast<ColourSet>(all & ~used);
        const ColourSet fresh = static_cast<ColourSet>(open & unused);
        permanently_none = (fresh == 0) || (count_bits(unused) <= 1);
        return fresh;
    }

    ColourSet fresh_colours() const {
        bool ignored = false;
        return fresh_colours(ignored);
    }

    bool sym() const {
        return options_.sym;
    }

    static ColourSet branch_colours(ColourSet at_v, ColourSet fresh) {
        const ColourSet fv = static_cast<ColourSet>(at_v & fresh);
        if (count_bits(fv) <= 1)
            return at_v;
        return static_cast<ColourSet>((at_v & ~fresh) | lowest_colour(fv));
    }

    void load(const std::vector<ColourSet> &state) {
        if (graph_.vertex_count > 0)
            memcpy(possible_.data(), state.data(), static_cast<size_t>(graph_.vertex_count));
        undo_count_ = 0;
        if (cbj_) {
            std::fill(elim_deps_.begin(), elim_deps_.end(), 0ULL);
            last_conf_deps_ = 0ULL;
        }
    }

    std::vector<ColourSet> snapshot() const {
        return possible_;
    }

    size_t undo_mark() const {
        return undo_count_;
    }

    void undo_to(size_t mark) {
        while (undo_count_ > mark) {
            const uint32_t entry = undo_[--undo_count_];
            possible_[entry >> kUndoShift] = static_cast<ColourSet>(entry & kUndoMask);
        }
    }

    void forget_undo_history() {
        undo_count_ = 0;
    }

    bool restrict_and_propagate(int v, ColourSet remaining) {
        pending_count_ = 0;
        two_count_ = 0;
        if (!restrict(v, remaining))
            return false;
        return pairs_ ? propagate_with_pairs() : propagate();
    }

    bool propagate_all_singles() {
        pending_count_ = 0;
        two_count_ = 0;
        for (int v = 0; v < graph_.vertex_count; v++) {
            const ColourSet s = possible_[v];
            if (s == 0)
                return false;
            if (is_single(s))
                pending_[pending_count_++] = static_cast<uint32_t>(v);
            else if (pairs_ && kBigTables.is_pair[s])
                two_[two_count_++] = static_cast<uint32_t>(v);
        }
        return pairs_ ? propagate_with_pairs() : propagate();
    }

    int choose_vertex() const {
        if (options_.rule == BranchRule::DomWdeg)
            return choose_by_domwdeg();
        if (options_.rule == BranchRule::Impact)
            return choose_by_impact();
        return options_.rule == BranchRule::Degree ? choose_by_degree() : choose_by_undecided_neighbours();
    }

    int choose_by_domwdeg() const {
        const ColourSet *const poss = possible_.data();
        const uint32_t *const wd = wdeg_.data();
        int best = -1;
        uint64_t best_w = 0;
        int best_sz_m1 = kBigMaxColours + 1;
        for (int v : hot_verts_) {
            const ColourSet set = poss[v];
            if ((set & (set - 1)) == 0)
                continue;
            const int sz_m1 = count_colours(set) - 1;
            const uint64_t w = wd[v];
            if (best < 0 || w * static_cast<uint64_t>(best_sz_m1) > best_w * static_cast<uint64_t>(sz_m1)) {
                best = v;
                best_w = w;
                best_sz_m1 = sz_m1;
            }
        }
        const int n = graph_.vertex_count;
        int cold_best = -1, cold_sz = kBigMaxColours + 1;
        for (int v = 0; v < n; v++) {
            const ColourSet set = poss[v];
            if ((set & (set - 1)) == 0)
                continue;
            const int sz = count_colours(set);
            if (sz < cold_sz) {
                cold_best = v;
                cold_sz = sz;
                if (sz == 2)
                    break;
            }
        }
        if (cold_best >= 0) {
            const int sz_m1 = cold_sz - 1;
            const uint64_t w = wd[cold_best];
            if (best < 0 || w * static_cast<uint64_t>(best_sz_m1) > best_w * static_cast<uint64_t>(sz_m1)) {
                best = cold_best;
            }
        }
        return best;
    }

    bool solve() {
        if (cbj_)
            return solve_cbj();

        struct Frame {
            int v;
            ColourSet untried;
            size_t mark;
            bool no_fresh;
        };

        std::vector<Frame> stack;
        stack.reserve(256);
        for (;;) {
            const int v = choose_vertex();
            if (v < 0)
                return true;
            nodes_++;
            if ((nodes_ & 4095) == 0 && should_stop())
                return false;
            ColourSet untried = possible_[v];
            bool no_fresh = true;
            if (options_.sym) {
                no_fresh = !stack.empty() && stack.back().no_fresh;
                if (!no_fresh) {
                    const ColourSet fresh = fresh_colours(no_fresh);
                    untried = branch_colours(untried, fresh);
                }
            }
            stack.push_back({v, untried, undo_mark(), no_fresh});
            bool descended = false;
            while (!stack.empty()) {
                Frame &f = stack.back();
                if (shared_.stop.load(std::memory_order_relaxed))
                    return false;
                if (f.untried == 0) {
                    stack.pop_back();
                    if (!stack.empty())
                        undo_to(stack.back().mark);
                    continue;
                }
                const ColourSet colour = next_colour(f.untried, f.v);
                f.untried ^= colour;
                f.mark = undo_mark();
                if (restrict_and_propagate(f.v, colour)) {
                    if (domwdeg_ || val_order_ == ValOrder::PhaseLcv)
                        phase_[static_cast<size_t>(f.v)] = colour;
                    descended = true;
                    break;
                }
                undo_to(f.mark);
            }
            if (!descended)
                return false;
        }
    }

    int solve_within(uint64_t &allowance, std::vector<std::vector<ColourSet>> &open,
                     std::atomic<bool> *pause = nullptr) {
        struct Frame {
            int v;
            ColourSet untried;
            size_t mark;
            bool no_fresh;
        };

        std::vector<Frame> stack;
        stack.reserve(256);
        for (;;) {
            const int v = choose_vertex();
            if (v < 0)
                return 1;
            if (allowance == 0 || (pause && pause->load(std::memory_order_relaxed))) {
                open.push_back(snapshot());
                while (!stack.empty()) {
                    Frame f = stack.back();
                    stack.pop_back();
                    undo_to(f.mark);
                    ColourSet rem = f.untried;
                    while (rem != 0) {
                        const ColourSet sib = lowest_colour(rem);
                        rem ^= sib;
                        const size_t sm = undo_mark();
                        if (restrict_and_propagate(f.v, sib))
                            open.push_back(snapshot());
                        undo_to(sm);
                    }
                }
                return 2;
            }
            allowance--;
            nodes_++;
            ColourSet untried = possible_[v];
            bool no_fresh = true;
            if (options_.sym) {
                no_fresh = !stack.empty() && stack.back().no_fresh;
                if (!no_fresh) {
                    const ColourSet fresh = fresh_colours(no_fresh);
                    untried = branch_colours(untried, fresh);
                }
            }
            stack.push_back({v, untried, undo_mark(), no_fresh});
            bool descended = false;
            while (!stack.empty()) {
                Frame &f = stack.back();
                if (f.untried == 0) {
                    stack.pop_back();
                    if (!stack.empty())
                        undo_to(stack.back().mark);
                    continue;
                }
                const ColourSet colour = lowest_colour(f.untried);
                f.untried ^= colour;
                f.mark = undo_mark();
                if (restrict_and_propagate(f.v, colour)) {
                    descended = true;
                    break;
                }
                undo_to(f.mark);
            }
            if (!descended)
                return 0;
        }
    }

    int solve_within_steal(std::atomic<bool> &work_needed, uint64_t &job_nodes,
                           std::vector<std::vector<ColourSet>> &open) {
        struct Frame {
            int v;
            ColourSet untried;
            size_t mark;
            bool no_fresh;
        };

        std::vector<Frame> stack;
        stack.reserve(256);
        for (;;) {
            const int v = choose_vertex();
            if (v < 0)
                return 1;
            if ((nodes_ & 4095) == 0) {
                if (should_stop())
                    return 3;
                if (job_nodes >= 4096 && work_needed.load(std::memory_order_relaxed)
                    && work_needed.exchange(false, std::memory_order_acq_rel)) {
                    open.push_back(snapshot());
                    while (!stack.empty()) {
                        Frame f = stack.back();
                        stack.pop_back();
                        undo_to(f.mark);
                        ColourSet rem = f.untried;
                        while (rem != 0) {
                            const ColourSet sib = lowest_colour(rem);
                            rem ^= sib;
                            const size_t sm = undo_mark();
                            if (restrict_and_propagate(f.v, sib))
                                open.push_back(snapshot());
                            undo_to(sm);
                        }
                    }
                    return 2;
                }
            }
            nodes_++;
            job_nodes++;
            ColourSet untried = possible_[v];
            bool no_fresh = true;
            if (options_.sym) {
                no_fresh = !stack.empty() && stack.back().no_fresh;
                if (!no_fresh) {
                    const ColourSet fresh = fresh_colours(no_fresh);
                    untried = branch_colours(untried, fresh);
                }
            }
            stack.push_back({v, untried, undo_mark(), no_fresh});
            bool descended = false;
            while (!stack.empty()) {
                Frame &f = stack.back();
                if (shared_.stop.load(std::memory_order_relaxed))
                    return 3;
                if (f.untried == 0) {
                    stack.pop_back();
                    if (!stack.empty())
                        undo_to(stack.back().mark);
                    continue;
                }
                const ColourSet colour = lowest_colour(f.untried);
                f.untried ^= colour;
                f.mark = undo_mark();
                if (restrict_and_propagate(f.v, colour)) {
                    descended = true;
                    break;
                }
                undo_to(f.mark);
            }
            if (!descended)
                return 0;
        }
    }

#ifdef FABSOLVER_HYBRID
    int solve_budgeted(uint64_t &budget) {
        struct Frame {
            int v;
            ColourSet untried;
            size_t mark;
            bool no_fresh;
        };

        std::vector<Frame> stack;
        stack.reserve(256);
        for (;;) {
            const int v = choose_vertex();
            if (v < 0)
                return 1;
            if ((nodes_ & 4095) == 0 && should_stop())
                return 3;
            if (g_interrupt != 0) {
                shared_.timed_out.store(true, std::memory_order_relaxed);
                shared_.stop.store(true, std::memory_order_relaxed);
                return 3;
            }
            if (budget == 0)
                return 2;
            budget--;
            nodes_++;
            ColourSet untried = possible_[v];
            bool no_fresh = true;
            if (options_.sym) {
                no_fresh = !stack.empty() && stack.back().no_fresh;
                if (!no_fresh) {
                    const ColourSet fresh = fresh_colours(no_fresh);
                    untried = branch_colours(untried, fresh);
                }
            }
            stack.push_back({v, untried, undo_mark(), no_fresh});
            bool descended = false;
            while (!stack.empty()) {
                Frame &f = stack.back();
                if (shared_.stop.load(std::memory_order_relaxed))
                    return 3;
                if (f.untried == 0) {
                    stack.pop_back();
                    if (!stack.empty())
                        undo_to(stack.back().mark);
                    continue;
                }
                const ColourSet colour = next_colour(f.untried, f.v);
                f.untried ^= colour;
                f.mark = undo_mark();
                if (restrict_and_propagate(f.v, colour)) {
                    if (domwdeg_ || val_order_ == ValOrder::PhaseLcv)
                        phase_[static_cast<size_t>(f.v)] = colour;
                    descended = true;
                    break;
                }
                undo_to(f.mark);
            }
            if (!descended)
                return 0;
        }
    }

    int tighten_sym_for_root_cdcl(std::vector<ColourSet> &state) {
        if (!options_.sym)
            return 2;
        load(state);
        const ColourSet fresh = fresh_colours();
        const int r = count_bits(fresh);
        if (r <= 1)
            return choose_vertex() < 0 ? 1 : 2;

        ColourSet fresh_bits[kBigMaxColours];
        int nf = 0;
        for (int c = 0; c < options_.colours; c++) {
            if ((fresh >> c) & 1u)
                fresh_bits[nf++] = static_cast<ColourSet>(1u << c);
        }
        const int limit = nf - 1;

        std::vector<int> undecided;
        undecided.reserve(static_cast<size_t>(graph_.vertex_count));
        for (int v : graph_.by_degree) {
            if (!is_single(possible_[v]))
                undecided.push_back(v);
        }
        if (undecided.empty())
            return 1;
        const int m = std::min(limit, static_cast<int>(undecided.size()));

        auto is_adj = [&](int a, int b) -> bool {
            for (size_t i = graph_.first_neighbour[a]; i < graph_.first_neighbour[a + 1]; i++) {
                if (static_cast<int>(graph_.neighbour[i]) == b)
                    return true;
            }
            return false;
        };

        std::vector<int> picked;
        picked.reserve(static_cast<size_t>(m));
        std::vector<uint8_t> chosen(static_cast<size_t>(graph_.vertex_count), 0);
        for (int v : undecided) {
            if (static_cast<int>(picked.size()) >= m)
                break;
            bool adj_all = true;
            for (int p : picked) {
                if (!is_adj(v, p)) {
                    adj_all = false;
                    break;
                }
            }
            if (adj_all) {
                picked.push_back(v);
                chosen[static_cast<size_t>(v)] = 1;
            }
        }
        for (int v : undecided) {
            if (static_cast<int>(picked.size()) >= m)
                break;
            if (!chosen[static_cast<size_t>(v)]) {
                picked.push_back(v);
                chosen[static_cast<size_t>(v)] = 1;
            }
        }

        for (int j = 0; j < static_cast<int>(picked.size()); j++) {
            ColourSet forbid = 0;
            for (int t = j + 1; t < nf; t++)
                forbid = static_cast<ColourSet>(forbid | fresh_bits[t]);
            const int u = picked[static_cast<size_t>(j)];
            possible_[u] = static_cast<ColourSet>(possible_[u] & ~forbid);
            if (possible_[u] == 0)
                return 0;
        }
        if (!propagate_all_singles())
            return 0;
        state = snapshot();
        return choose_vertex() < 0 ? 1 : 2;
    }

    int tighten_sym_for_cdcl(std::vector<ColourSet> &state) {
        return tighten_sym_for_root_cdcl(state);
    }
#endif

  private:
    const BigGraph &graph_;
    const Options &options_;
    Shared &shared_;
    std::vector<ColourSet> possible_;
    std::vector<uint32_t> undo_;
    size_t undo_count_ = 0;
    std::vector<uint32_t> pending_;
    size_t pending_count_ = 0;
    std::vector<uint32_t> two_;
    size_t two_count_ = 0;
    bool pairs_ = false;
    uint64_t nodes_ = 0;
    bool random_colours_ = false;
    bool domwdeg_ = false;
    ValOrder val_order_ = ValOrder::Default;
    bool cbj_ = false;
    SplitMix64 random_{0};
    std::vector<uint32_t> wdeg_;
    std::vector<ColourSet> phase_;
    std::vector<uint8_t> in_hot_;
    std::vector<int> hot_verts_;
    std::vector<uint64_t> elim_deps_;
    uint64_t last_conf_deps_ = 0ULL;

    uint64_t all_elim_dep(int v) const {
        const ColourSet s = possible_[v];
        uint64_t d = 0ULL;
        const size_t base = static_cast<size_t>(v) * kBigMaxColours;
        for (int c = 0; c < options_.colours; c++) {
            if (((s >> c) & 1u) == 0u)
                d |= elim_deps_[base + static_cast<size_t>(c)];
        }
        return d;
    }

    bool restrict_cbj(int v, ColourSet remaining, uint64_t dep_mask) {
        const ColourSet before = possible_[v];
        if (remaining == before)
            return true;
        const ColourSet lost = static_cast<ColourSet>(before & ~remaining);
        const size_t base = static_cast<size_t>(v) * kBigMaxColours;
        for (int c = 0; c < options_.colours; c++) {
            if ((lost >> c) & 1u)
                elim_deps_[base + static_cast<size_t>(c)] = dep_mask;
        }
        undo_[undo_count_++] = (static_cast<uint32_t>(v) << kUndoShift) | before;
        possible_[v] = remaining;
        if (remaining == 0) {
            last_conf_deps_ = all_elim_dep(v) | dep_mask;
            return false;
        }
        if (is_single(remaining))
            pending_[pending_count_++] = static_cast<uint32_t>(v);
        else if (pairs_ && kBigTables.is_pair[remaining])
            two_[two_count_++] = static_cast<uint32_t>(v);
        return true;
    }

    bool propagate_cbj() {
        const size_t *const first_neighbour = graph_.first_neighbour.data();
        const uint32_t *const neighbour = graph_.neighbour.data();
        const size_t *const first_triangle = graph_.first_triangle.data();
        const uint32_t *const triangle_x = graph_.triangle_x.data();
        const uint32_t *const triangle_z = graph_.triangle_z.data();
        const uint8_t *const pair_table = kBigTables.is_pair;
        ColourSet *const possible = possible_.data();
        uint32_t *const undo = undo_.data();
        uint32_t *const pending = pending_.data();
        uint32_t *const two = two_.data();

        for (;;) {
            while (pending_count_ > 0) {
                const int v = static_cast<int>(pending[--pending_count_]);
                const ColourSet colour = possible[v];
                const int cv = lowest_bit_position(colour);
                const uint64_t v_dep = all_elim_dep(v);
                const size_t end = first_neighbour[static_cast<size_t>(v) + 1];
                for (size_t i = first_neighbour[static_cast<size_t>(v)]; i < end; i++) {
                    const int w = static_cast<int>(neighbour[i]);
                    const ColourSet before = possible[w];
                    const ColourSet after = static_cast<ColourSet>(before & ~colour);
                    if (after == before)
                        continue;
                    if (after == 0) {
                        last_conf_deps_ = all_elim_dep(w) | v_dep;
                        if (domwdeg_) {
                            bump_wdeg(w, 4);
                            bump_wdeg(v, 1);
                        }
                        return false;
                    }
                    elim_deps_[static_cast<size_t>(w) * kBigMaxColours + static_cast<size_t>(cv)] = v_dep;
                    undo[undo_count_++] = (static_cast<uint32_t>(w) << kUndoShift) | before;
                    possible[w] = after;
                    if (is_single(after))
                        pending[pending_count_++] = static_cast<uint32_t>(w);
                    else if (pairs_ && pair_table[after])
                        two[two_count_++] = static_cast<uint32_t>(w);
                }
            }
            if (!pairs_ || two_count_ == 0)
                break;
            const int w = static_cast<int>(two[--two_count_]);
            const ColourSet both = possible[w];
            if (!pair_table[both])
                continue;
            const uint64_t w_dep = all_elim_dep(w);
            const size_t end = first_triangle[static_cast<size_t>(w) + 1];
            for (size_t i = first_triangle[static_cast<size_t>(w)]; i < end; i++) {
                const int x = static_cast<int>(triangle_x[i]);
                if (possible[x] != both)
                    continue;
                const int z = static_cast<int>(triangle_z[i]);
                const ColourSet before = possible[z];
                const ColourSet after = static_cast<ColourSet>(before & ~both);
                if (after == before)
                    continue;
                const uint64_t p_dep = w_dep | all_elim_dep(x);
                if (after == 0) {
                    last_conf_deps_ = all_elim_dep(z) | p_dep;
                    if (domwdeg_) {
                        bump_wdeg(z, 4);
                        bump_wdeg(w, 2);
                    }
                    return false;
                }
                const ColourSet lost = static_cast<ColourSet>(before & both);
                for (int c = 0; c < options_.colours; c++) {
                    if ((lost >> c) & 1u)
                        elim_deps_[static_cast<size_t>(z) * kBigMaxColours + static_cast<size_t>(c)] = p_dep;
                }
                undo[undo_count_++] = (static_cast<uint32_t>(z) << kUndoShift) | before;
                possible[z] = after;
                if (is_single(after))
                    pending[pending_count_++] = static_cast<uint32_t>(z);
                else if (pair_table[after])
                    two[two_count_++] = static_cast<uint32_t>(z);
            }
        }
        pending_count_ = 0;
        two_count_ = 0;
        return true;
    }

    bool solve_cbj() {
        struct Frame {
            int v;
            ColourSet untried;
            size_t mark;
            bool no_fresh;
            uint64_t conflict_deps;
            bool sym_trimmed;
        };

        std::vector<Frame> stack;
        stack.reserve(256);
        for (;;) {
            const int v = choose_vertex();
            if (v < 0)
                return true;
            nodes_++;
            if ((nodes_ & 4095) == 0 && should_stop())
                return false;
            ColourSet untried = possible_[v];
            bool no_fresh = true;
            bool sym_trimmed = false;
            if (options_.sym) {
                no_fresh = !stack.empty() && stack.back().no_fresh;
                if (!no_fresh) {
                    const ColourSet fresh = fresh_colours(no_fresh);
                    const ColourSet trimmed = branch_colours(untried, fresh);
                    sym_trimmed = (trimmed != untried);
                    untried = trimmed;
                }
            }
            const int lvl = static_cast<int>(stack.size());
            const uint64_t init_deps = (lvl < 64 && !sym_trimmed) ? all_elim_dep(v) : ~0ULL;
            stack.push_back({v, untried, 0, no_fresh, init_deps, sym_trimmed});
            for (;;) {
                Frame &top = stack.back();
                const int cur_lvl = static_cast<int>(stack.size()) - 1;
                bool advanced = false;
                while (top.untried != 0) {
                    const ColourSet colour = next_colour(top.untried, top.v);
                    top.untried ^= colour;
                    top.mark = undo_mark();
                    pending_count_ = 0;
                    two_count_ = 0;
                    const uint64_t dmask = (cur_lvl < 64) ? (1ULL << cur_lvl) : ~0ULL;
                    if (restrict_cbj(top.v, colour, dmask) && propagate_cbj()) {
                        if (domwdeg_ || val_order_ == ValOrder::PhaseLcv)
                            phase_[static_cast<size_t>(top.v)] = colour;
                        advanced = true;
                        break;
                    }
                    undo_to(top.mark);
                    if (cur_lvl < 64 && last_conf_deps_ != ~0ULL) {
                        if (((last_conf_deps_ >> cur_lvl) & 1ULL) == 0ULL && !top.sym_trimmed) {
                            top.conflict_deps = last_conf_deps_;
                            top.untried = 0;
                            break;
                        }
                        top.conflict_deps |= last_conf_deps_;
                    } else {
                        top.conflict_deps = ~0ULL;
                    }
                    if (shared_.stop.load(std::memory_order_relaxed))
                        return false;
                }
                if (advanced)
                    break;

                const uint64_t failed_deps = top.conflict_deps;
                const bool failed_sym = top.sym_trimmed;
                stack.pop_back();
                if (stack.empty())
                    return false;
                if (cur_lvl < 64 && !failed_sym && failed_deps != ~0ULL) {
                    const uint64_t anc_deps = failed_deps & ((1ULL << cur_lvl) - 1ULL);
                    if (anc_deps == 0ULL) {
                        undo_to(stack[0].mark);
                        return false;
                    }
                    const int bj_lvl = highest_bit_64(anc_deps);
                    while (static_cast<int>(stack.size()) - 1 > bj_lvl)
                        stack.pop_back();
                    undo_to(stack.back().mark);
                    if (stack.back().conflict_deps != ~0ULL)
                        stack.back().conflict_deps |= anc_deps;
                } else {
                    undo_to(stack.back().mark);
                    stack.back().conflict_deps = ~0ULL;
                }
                if (shared_.stop.load(std::memory_order_relaxed))
                    return false;
            }
        }
    }

    ColourSet pick_lcv(ColourSet untried, int v) const {
        if (is_single(untried))
            return untried;
        int scores[kBigMaxColours] = {0};
        const ColourSet *const poss = possible_.data();
        const size_t start = graph_.first_neighbour[static_cast<size_t>(v)];
        const size_t end = graph_.first_neighbour[static_cast<size_t>(v) + 1];
        if (graph_.use_u16) {
            const uint16_t *const nbr = graph_.neighbour16.data();
            for (size_t i = start; i < end; i++) {
                const ColourSet s = poss[nbr[i]];
                if ((s & (s - 1)) == 0)
                    continue;
                const ColourSet common = static_cast<ColourSet>(s & untried);
                if (common == 0)
                    continue;
                const int wt = (count_colours(s) == 2) ? 4 : 1;
                ColourSet m = common;
                while (m) {
                    const int c = lowest_bit_position(m);
                    scores[c] += wt;
                    m = static_cast<ColourSet>(m & (m - 1));
                }
            }
        } else {
            const uint32_t *const nbr = graph_.neighbour.data();
            for (size_t i = start; i < end; i++) {
                const ColourSet s = poss[nbr[i]];
                if ((s & (s - 1)) == 0)
                    continue;
                const ColourSet common = static_cast<ColourSet>(s & untried);
                if (common == 0)
                    continue;
                const int wt = (count_colours(s) == 2) ? 4 : 1;
                ColourSet m = common;
                while (m) {
                    const int c = lowest_bit_position(m);
                    scores[c] += wt;
                    m = static_cast<ColourSet>(m & (m - 1));
                }
            }
        }
        ColourSet m = untried;
        int best_c = lowest_bit_position(m);
        int best_sc = scores[best_c];
        m = static_cast<ColourSet>(m & (m - 1));
        while (m) {
            const int c = lowest_bit_position(m);
            if (scores[c] < best_sc) {
                best_sc = scores[c];
                best_c = c;
            }
            m = static_cast<ColourSet>(m & (m - 1));
        }
        return static_cast<ColourSet>(1u << best_c);
    }

    void prune_hot() {
        if (hot_verts_.size() <= 64)
            return;
        std::partial_sort(hot_verts_.begin(), hot_verts_.begin() + 64, hot_verts_.end(), [&](int a, int b) {
            return wdeg_[static_cast<size_t>(a)] != wdeg_[static_cast<size_t>(b)]
                       ? wdeg_[static_cast<size_t>(a)] > wdeg_[static_cast<size_t>(b)]
                       : a < b;
        });
        for (size_t i = 64; i < hot_verts_.size(); i++)
            in_hot_[static_cast<size_t>(hot_verts_[i])] = 0;
        hot_verts_.resize(64);
    }

    void bump_wdeg(int v, uint32_t delta) {
        wdeg_[static_cast<size_t>(v)] += delta;
        if (!in_hot_[static_cast<size_t>(v)]) {
            in_hot_[static_cast<size_t>(v)] = 1;
            hot_verts_.push_back(v);
            if (hot_verts_.size() >= 192)
                prune_hot();
        }
        if (wdeg_[static_cast<size_t>(v)] > (1u << 28)) {
            for (auto &w : wdeg_)
                w = (w >> 1) | 1u;
        }
    }

    ColourSet next_colour(ColourSet untried, int v = -1) {
        if (v >= 0 && (domwdeg_ || val_order_ == ValOrder::PhaseLcv)) {
            const ColourSet pref = static_cast<ColourSet>(untried & phase_[static_cast<size_t>(v)]);
            if (pref != 0)
                return lowest_colour(pref);
            if (val_order_ == ValOrder::PhaseLcv)
                return pick_lcv(untried, v);
        }
        if (!random_colours_ || is_single(untried))
            return lowest_colour(untried);
        const ColourSet first = lowest_colour(untried);
        const ColourSet rest_after = static_cast<ColourSet>(untried ^ first);
        if (is_single(rest_after))
            return (random_.next() & 1u) ? first : rest_after;
        int skip = static_cast<int>(random_.next() % static_cast<uint64_t>(count_bits(untried)));
        ColourSet rest = untried;
        while (skip-- > 0)
            rest = static_cast<ColourSet>(rest & (rest - 1));
        return lowest_colour(rest);
    }

    bool restrict(int v, ColourSet remaining) {
        if (remaining == possible_[v])
            return true;
        if (remaining == 0)
            return false;
        undo_[undo_count_++] = (static_cast<uint32_t>(v) << kUndoShift) | possible_[v];
        possible_[v] = remaining;
        if (is_single(remaining))
            pending_[pending_count_++] = static_cast<uint32_t>(v);
        else if (pairs_ && kBigTables.is_pair[remaining])
            two_[two_count_++] = static_cast<uint32_t>(v);
        return true;
    }

    bool propagate() {
        const size_t *const first_neighbour = graph_.first_neighbour.data();
        ColourSet *const possible = possible_.data();
        uint32_t *const undo = undo_.data();
        uint32_t *const pending = pending_.data();
        size_t undo_count = undo_count_;
        size_t pending_count = pending_count_;
        if (graph_.use_u16) {
            const uint16_t *const neighbour = graph_.neighbour16.data();
            while (pending_count > 0) {
                const uint32_t v = pending[--pending_count];
                const ColourSet colour = possible[v];
                const size_t end = first_neighbour[v + 1];
                for (size_t i = first_neighbour[v]; i < end; i++) {
                    const uint32_t w = neighbour[i];
                    const ColourSet before = possible[w];
                    const ColourSet after = static_cast<ColourSet>(before & ~colour);
                    if (after == 0) {
                        undo_count_ = undo_count;
                        pending_count_ = pending_count;
                        if (domwdeg_) {
                            bump_wdeg(static_cast<int>(w), 4);
                            bump_wdeg(static_cast<int>(v), 1);
                        }
                        return false;
                    }
                    const bool changed = after != before;
                    undo[undo_count] = (w << kUndoShift) | before;
                    undo_count += changed;
                    possible[w] = after;
                    pending[pending_count] = w;
                    pending_count += changed & ((after & (after - 1)) == 0);
                }
            }
        } else {
            const uint32_t *const neighbour = graph_.neighbour.data();
            while (pending_count > 0) {
                const uint32_t v = pending[--pending_count];
                const ColourSet colour = possible[v];
                const size_t end = first_neighbour[v + 1];
                for (size_t i = first_neighbour[v]; i < end; i++) {
                    const uint32_t w = neighbour[i];
                    const ColourSet before = possible[w];
                    const ColourSet after = static_cast<ColourSet>(before & ~colour);
                    if (after == 0) {
                        undo_count_ = undo_count;
                        pending_count_ = pending_count;
                        if (domwdeg_) {
                            bump_wdeg(static_cast<int>(w), 4);
                            bump_wdeg(static_cast<int>(v), 1);
                        }
                        return false;
                    }
                    const bool changed = after != before;
                    undo[undo_count] = (w << kUndoShift) | before;
                    undo_count += changed;
                    possible[w] = after;
                    pending[pending_count] = w;
                    pending_count += changed & is_single(after);
                }
            }
        }
        undo_count_ = undo_count;
        pending_count_ = 0;
        return true;
    }

    bool propagate_with_pairs() {
        const uint32_t *const neighbour = graph_.neighbour.data();
        const size_t *const first_neighbour = graph_.first_neighbour.data();
        const size_t *const first_triangle = graph_.first_triangle.data();
        const uint32_t *const triangle_x = graph_.triangle_x.data();
        const uint32_t *const triangle_z = graph_.triangle_z.data();
        const uint8_t *const pair_table = kBigTables.is_pair;
        const uint8_t *const removal_classes = kBigTables.removal_classes;
        ColourSet *const possible = possible_.data();
        uint32_t *const undo = undo_.data();
        uint32_t *const pending = pending_.data();
        uint32_t *const two = two_.data();
        size_t undo_count = undo_count_;
        size_t pending_count = pending_count_;
        size_t two_count = two_count_;
        for (;;) {
            while (pending_count > 0) {
                const uint32_t v = pending[--pending_count];
                const ColourSet colour = possible[v];
                const size_t end = first_neighbour[v + 1];
                for (size_t i = first_neighbour[v]; i < end; i++) {
                    const uint32_t w = neighbour[i];
                    const ColourSet before = possible[w];
                    const unsigned before_classes = removal_classes[before];
                    const ColourSet after = static_cast<ColourSet>(before & ~colour);
                    if (after == 0) {
                        undo_count_ = undo_count;
                        pending_count_ = pending_count;
                        if (domwdeg_) {
                            bump_wdeg(static_cast<int>(w), 4);
                            bump_wdeg(static_cast<int>(v), 1);
                        }
                        return false;
                    }
                    const bool changed = after != before;
                    undo[undo_count] = (w << kUndoShift) | before;
                    undo_count += changed;
                    possible[w] = after;
                    const unsigned q = before_classes & (0u - static_cast<unsigned>(changed));
                    pending[pending_count] = w;
                    pending_count += static_cast<size_t>(q & 1u);
                    two[two_count] = w;
                    two_count += static_cast<size_t>(q >> 1);
                }
            }
            if (two_count == 0)
                break;
            const uint32_t w = two[--two_count];
            const ColourSet both = possible[w];
            if (!pair_table[both])
                continue;
            const size_t end = first_triangle[w + 1];
            for (size_t i = first_triangle[w]; i < end; i++) {
                if (possible[triangle_x[i]] != both)
                    continue;
                const uint32_t z = triangle_z[i];
                const ColourSet before = possible[z];
                const ColourSet after = static_cast<ColourSet>(before & ~both);
                if (after == before)
                    continue;
                if (after == 0) {
                    undo_count_ = undo_count;
                    pending_count_ = pending_count;
                    if (domwdeg_) {
                        bump_wdeg(static_cast<int>(z), 4);
                        bump_wdeg(static_cast<int>(w), 2);
                    }
                    return false;
                }
                undo[undo_count++] = (z << kUndoShift) | before;
                possible[z] = after;
                if (is_single(after))
                    pending[pending_count++] = z;
                else if (pair_table[after])
                    two[two_count++] = z;
            }
        }
        undo_count_ = undo_count;
        pending_count_ = 0;
        two_count_ = 0;
        return true;
    }

    int choose_by_impact() const {
        int best = -1, best_score = -1, candidates = 0, fallback = -1, fallback_size = kBigMaxColours + 1;
        for (int v : graph_.by_degree) {
            const ColourSet set = possible_[v];
            const int size = count_colours(set);
            if (size < 2)
                continue;
            if (size == 2) {
                const uint8_t *const scores = kBigTables.impact[kBigTables.pair_index[set]];
                int score = 0;
                const size_t end = graph_.first_neighbour[v + 1];
                for (size_t i = graph_.first_neighbour[v]; i < end; i++)
                    score += scores[possible_[graph_.neighbour[i]]];
                if (score > best_score) {
                    best = v;
                    best_score = score;
                }
                if (++candidates == 8)
                    break;
            } else if (best < 0 && size < fallback_size) {
                fallback = v;
                fallback_size = size;
            }
        }
        return best >= 0 ? best : fallback;
    }

    int choose_by_degree() const {
        const ColourSet *const poss = possible_.data();
        const int n = graph_.vertex_count;
        int best = -1, best_size = kBigMaxColours + 1;
        for (int v = 0; v < n; v++) {
            const ColourSet set = poss[v];
            if ((set & (set - 1)) == 0)
                continue;
            const int size = count_colours(set);
            if (size >= best_size)
                continue;
            best = v;
            best_size = size;
            if (size == 2)
                break;
        }
        return best;
    }

    int choose_by_undecided_neighbours() const {
        int best = -1, best_size = kBigMaxColours + 1, best_undecided = -1;
        for (int v : graph_.by_input_order) {
            const int size = count_colours(possible_[v]);
            if (size < 2 || size > best_size)
                continue;
            int undecided = 0;
            const size_t end = graph_.first_neighbour[v + 1];
            for (size_t i = graph_.first_neighbour[v]; i < end; i++)
                if (!is_single(possible_[graph_.neighbour[i]]))
                    undecided++;
            if (size < best_size || undecided > best_undecided) {
                best = v;
                best_size = size;
                best_undecided = undecided;
            }
        }
        return best;
    }

    bool should_stop() {
        if (shared_.stop.load(std::memory_order_relaxed))
            return true;
        if (shared_.seconds() > shared_.time_limit) {
            shared_.timed_out = true;
            shared_.stop = true;
            return true;
        }
        return false;
    }
};

[[maybe_unused]]
bool apply_literals_big(const std::string &path, const BigGraph &graph, int colours, const std::vector<int> &colour_in,
                        SearcherBig &root, bool &consistent) {
    consistent = true;
    if (path.empty())
        return true;
    std::ifstream in(path);
    if (!in) {
        fprintf(stderr, "cannot read %s\n", path.c_str());
        return false;
    }
    const long long largest = static_cast<long long>(graph.vertex_count) * colours;
    std::string token;
    while (in >> token) {
        char *end = nullptr;
        const long long literal = strtoll(token.c_str(), &end, 10);
        if (*end != 0) {
            fprintf(stderr, "%s: \"%s\" is not a literal\n", path.c_str(), token.c_str());
            return false;
        }
        if (literal == 0)
            continue;
        if (literal < -largest || literal > largest) {
            fprintf(stderr, "literal %lld is outside 1..%lld (the graph has %d vertices)\n", literal, largest,
                    graph.vertex_count);
            return false;
        }
        const long long variable = (literal > 0 ? literal : -literal) - 1;
        const int named_vertex = static_cast<int>(variable / colours);
        const int vertex = graph.internal_of.empty() ? named_vertex : graph.internal_of[named_vertex];
        const int colour = colour_in[static_cast<int>(variable % colours)];
        const ColourSet bit = static_cast<ColourSet>(1u << colour);
        const ColourSet now = root.possible(vertex);
        const ColourSet remaining =
            literal > 0 ? static_cast<ColourSet>(now & bit) : static_cast<ColourSet>(now & ~bit);
        if (!root.restrict_and_propagate(vertex, remaining))
            consistent = false;
    }
    if (in.bad() || !in.eof()) {
        fprintf(stderr, "error reading %s\n", path.c_str());
        return false;
    }
    return true;
}

bool split_tree_big(SearcherBig &root, size_t wanted, std::vector<std::vector<ColourSet>> &open, uint64_t &split_nodes,
                    Shared &shared) {
    // Budget about 256 MiB for the snapshots of open states.
    const size_t cap =
        root.snapshot().empty() ? wanted : std::max<size_t>(1, (256ULL * 1024 * 1024) / root.snapshot().size());
    const size_t target = std::min(wanted, cap);
    while (!open.empty() && open.size() < target) {
        if (shared.stop.load(std::memory_order_relaxed)) {
            shared.dfs_aborted.store(true, std::memory_order_release);
            return false;
        }
        std::vector<std::vector<ColourSet>> next;
        for (const auto &state : open) {
            if (shared.stop.load(std::memory_order_relaxed)) {
                shared.dfs_aborted.store(true, std::memory_order_release);
                return false;
            }
            root.load(state);
            const int v = root.choose_vertex();
            if (v < 0) {
                shared.dfs_found_colouring.store(true, std::memory_order_release);
                std::lock_guard<std::mutex> lock(shared.colouring_mutex);
                if (!shared.found) {
                    shared.colouring = state;
                    shared.found = true;
                    shared.found_atomic.store(true, std::memory_order_relaxed);
                }
                shared.stop.store(true, std::memory_order_release);
                return true;
            }
            split_nodes++;
            if ((split_nodes & 1023) == 0 && shared.seconds() > shared.time_limit) {
                shared.timed_out = true;
                shared.dfs_aborted.store(true, std::memory_order_release);
                shared.stop = true;
                return false;
            }
            ColourSet untried = root.possible(v);
            if (root.sym())
                untried = SearcherBig::branch_colours(untried, root.fresh_colours());
            while (untried != 0) {
                const ColourSet colour = lowest_colour(untried);
                untried ^= colour;
                const size_t mark = root.undo_mark();
                if (root.restrict_and_propagate(v, colour))
                    next.push_back(root.snapshot());
                root.undo_to(mark);
            }
        }
        open.swap(next);
    }
    return false;
}

void run_workers_big(const BigGraph &graph, const Options &options, Shared &shared,
                     const std::vector<std::vector<ColourSet>> &jobs, bool steal, TabuHandoff *handoff = nullptr) {
    if (jobs.empty() || shared.stop.load(std::memory_order_acquire)) {
        if (!jobs.empty() && shared.stop.load(std::memory_order_acquire)) {
            shared.dfs_aborted.store(true, std::memory_order_release);
        }
        return;
    }
    const int worker_count = std::max(1, options.threads);
    const double pool_start = shared.seconds();

    std::vector<uint32_t> global_order(jobs.size());
    for (size_t i = 0; i < global_order.size(); i++)
        global_order[i] = static_cast<uint32_t>(i);
    if ((options.spread || options.engine == EngineMode::Race || options.shard.active()) && global_order.size() > 2) {
        int bits = 0;
        while ((static_cast<size_t>(1) << bits) < global_order.size())
            bits++;
        auto reversed = [bits](uint32_t x) {
            uint32_t r = 0;
            for (int b = 0; b < bits; b++)
                if ((x >> b) & 1u)
                    r |= 1u << (bits - 1 - b);
            return r;
        };
        std::stable_sort(global_order.begin(), global_order.end(), [&](uint32_t a, uint32_t b) {
            return reversed(a) < reversed(b);
        });
    }
    std::vector<uint32_t> order =
        build_shard_manifest_and_slice(jobs, graph.internal_of, global_order, options.shard, shared);
    if (order.empty()) {
        if (handoff != nullptr) {
            {
                std::lock_guard<std::mutex> lock(handoff->mu);
                handoff->join_dfs = false;
                handoff->ready = true;
            }
            handoff->cv.notify_all();
        }
        shared.closed_all_jobs.store(true, std::memory_order_release);
        return;
    }

    if (!steal || worker_count == 1 || options.seed != 0) {
        const int count = std::min(worker_count, static_cast<int>(order.size()));
        std::atomic<size_t> next_job{0};
        std::atomic<size_t> completed_jobs{0};
        if (handoff != nullptr) {
            std::lock_guard<std::mutex> lock(handoff->mu);
            handoff->pool_start = pool_start;
            handoff->jobs = &jobs;
            handoff->order = &order;
            handoff->next_job = &next_job;
            handoff->completed_jobs = &completed_jobs;
            handoff->join_dfs = true;
            handoff->ready = true;
            handoff->cv.notify_all();
        }
        auto worker = [&](int wid) {
            Options w_opts = options;
            if (options.engine == EngineMode::Race) {
                w_opts.seed = options.seed ^ (static_cast<uint64_t>(wid + 1) * 0x517CC1B727220A95ULL);
            }
            std::unique_ptr<SearcherBig> searcher(new SearcherBig(graph, w_opts, shared));
            double busy = 0, longest = 0;
            for (;;) {
                const size_t turn = next_job.fetch_add(1);
                if (turn >= order.size())
                    break;
                if (shared.stop.load(std::memory_order_acquire)) {
                    shared.dfs_aborted.store(true, std::memory_order_release);
                    break;
                }
                const size_t job = order[turn];
                const double t0 = shared.seconds();
                searcher->load(jobs[job]);
                const bool found = searcher->solve();
                const double dt = shared.seconds() - t0;
                busy += dt;
                if (dt > longest)
                    longest = dt;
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
                    const size_t done = completed_jobs.fetch_add(1, std::memory_order_acq_rel) + 1;
                    if (should_yield_aux_tier1(done, order.size(), shared)) {
                        shared.aux_tier1_stop.store(true, std::memory_order_release);
                    }
                    if (should_yield_aux_lanes(done, order.size(), shared)) {
                        shared.aux_stop.store(true, std::memory_order_release);
                    }
                }
            }
            shared.nodes += searcher->nodes();
            std::lock_guard<std::mutex> lock(shared.colouring_mutex);
            shared.busy_seconds += busy;
            if (longest > shared.longest_job)
                shared.longest_job = longest;
        };
        std::vector<std::thread> pool;
        for (int i = 0; i < count; i++)
            pool.emplace_back(worker, i);
        for (auto &t : pool)
            t.join();
        int extra_workers = 0;
        if (handoff != nullptr) {
            std::unique_lock<std::mutex> lock(handoff->mu);
            handoff->join_dfs = false;
            handoff->cv.wait(lock, [&]() {
                return handoff->in_dfs == 0;
            });
            extra_workers = handoff->transitioned;
        }
        if (!shared.dfs_aborted.load(std::memory_order_acquire) && !shared.timed_out.load(std::memory_order_acquire)
            && !shared.dfs_found_colouring.load(std::memory_order_acquire)
            && completed_jobs.load(std::memory_order_acquire) == order.size()) {
            shared.closed_all_jobs.store(true, std::memory_order_release);
        }
        shared.busy_threads = count + extra_workers;
        shared.pool_seconds = shared.seconds() - pool_start;
        return;
    }

    std::deque<std::vector<ColourSet>> queue;
    for (uint32_t idx : order)
        queue.push_back(jobs[idx]);
    std::mutex qmutex;
    std::condition_variable qcv;
    std::atomic<bool> work_needed{false};
    size_t active = 0;
    size_t closed_cubes = 0;
    auto worker = [&](int wid) {
        Options w_opts = options;
        if (options.engine == EngineMode::Race) {
            w_opts.seed = options.seed ^ (static_cast<uint64_t>(wid + 1) * 0x517CC1B727220A95ULL);
        }
        std::unique_ptr<SearcherBig> searcher(new SearcherBig(graph, w_opts, shared));
        std::vector<std::vector<ColourSet>> handback;
        double busy = 0, longest = 0;
        for (;;) {
            std::vector<ColourSet> state;
            bool got = false;
            {
                std::unique_lock<std::mutex> lock(qmutex);
                for (;;) {
                    if (shared.stop.load(std::memory_order_relaxed)) {
                        if (!queue.empty())
                            shared.dfs_aborted.store(true, std::memory_order_release);
                        break;
                    }
                    if (!queue.empty()) {
                        state = std::move(queue.front());
                        queue.pop_front();
                        active++;
                        got = true;
                        if (queue.empty() && active < static_cast<size_t>(worker_count))
                            work_needed.store(true, std::memory_order_relaxed);
                        break;
                    }
                    if (active == 0)
                        break;
                    work_needed.store(true, std::memory_order_relaxed);
                    qcv.wait(lock);
                }
            }
            if (!got)
                break;
            const double t0 = shared.seconds();
            searcher->load(state);
            handback.clear();
            uint64_t job_nodes = 0;
            const int outcome = searcher->solve_within_steal(work_needed, job_nodes, handback);
            const double dt = shared.seconds() - t0;
            busy += dt;
            if (dt > longest)
                longest = dt;
            if (outcome == 1) {
                shared.dfs_found_colouring.store(true, std::memory_order_release);
                std::lock_guard<std::mutex> lock(shared.colouring_mutex);
                if (!shared.found) {
                    shared.colouring = searcher->snapshot();
                    shared.found = true;
                    shared.found_atomic.store(true, std::memory_order_relaxed);
                }
                shared.stop = true;
            } else if (outcome == 3
                       || (outcome == 0
                           && (shared.stop.load(std::memory_order_acquire)
                               || shared.timed_out.load(std::memory_order_acquire)))) {
                shared.dfs_aborted.store(true, std::memory_order_release);
            }
            {
                std::lock_guard<std::mutex> lock(qmutex);
                active--;
                if (outcome == 2) {
                    if (!shared.stop.load(std::memory_order_acquire)) {
                        for (auto &s : handback)
                            queue.push_front(std::move(s));
                        if (queue.size() >= static_cast<size_t>(worker_count))
                            work_needed.store(false, std::memory_order_relaxed);
                    } else {
                        shared.dfs_aborted.store(true, std::memory_order_release);
                    }
                } else if (outcome == 0 && !shared.stop.load(std::memory_order_acquire)
                           && !shared.timed_out.load(std::memory_order_acquire)) {
                    closed_cubes++;
                    if (should_yield_aux_tier1(closed_cubes, jobs.size(), shared)) {
                        shared.aux_tier1_stop.store(true, std::memory_order_release);
                    }
                    if (should_yield_aux_lanes(closed_cubes, jobs.size(), shared)) {
                        shared.aux_stop.store(true, std::memory_order_release);
                    }
                }
                if (shared.stop.load(std::memory_order_relaxed) || (queue.empty() && active == 0))
                    work_needed.store(false, std::memory_order_relaxed);
            }
            qcv.notify_all();
        }
        shared.nodes += searcher->nodes();
        std::lock_guard<std::mutex> lock(shared.colouring_mutex);
        shared.busy_seconds += busy;
        if (longest > shared.longest_job)
            shared.longest_job = longest;
    };
    std::vector<std::thread> pool;
    for (int i = 0; i < worker_count; i++)
        pool.emplace_back(worker, i);
    for (auto &t : pool)
        t.join();
    if (!shared.dfs_aborted.load(std::memory_order_acquire) && !shared.timed_out.load(std::memory_order_acquire)
        && !shared.dfs_found_colouring.load(std::memory_order_acquire) && queue.empty() && active == 0) {
        shared.closed_all_jobs.store(true, std::memory_order_release);
    }
    shared.busy_threads = worker_count;
    shared.pool_seconds = shared.seconds() - pool_start;
}

#ifdef FABSOLVER_HYBRID
void run_workers_big_hybrid_racing(const BigGraph &graph, const Options &options, Shared &shared,
                                   const std::vector<ColourSet> &root_state,
                                   const std::vector<std::vector<ColourSet>> &jobs) {
    if (jobs.empty() || shared.stop.load(std::memory_order_acquire)) {
        if (!jobs.empty() && shared.stop.load(std::memory_order_acquire)) {
            shared.dfs_aborted.store(true, std::memory_order_release);
        }
        return;
    }

    std::vector<ColourSet> root_sym_state = root_state;
    if (options.sym) {
        std::unique_ptr<SearcherBig> sym_prep(new SearcherBig(graph, options, shared));
        const int tight = sym_prep->tighten_sym_for_root_cdcl(root_sym_state);
        if (tight == 0) {
            shared.closed_dfs.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        if (tight == 1) {
            bool ok = (static_cast<int>(root_sym_state.size()) == graph.vertex_count);
            for (int v = 0; ok && v < graph.vertex_count; v++) {
                if (!is_single(root_sym_state[v]) || (root_sym_state[v] & root_state[v]) == 0)
                    ok = false;
            }
            for (const auto &e : graph.edges) {
                if (ok && root_sym_state[e.first] == root_sym_state[e.second])
                    ok = false;
            }
            if (ok) {
                std::lock_guard<std::mutex> lock(shared.colouring_mutex);
                shared.colouring = std::move(root_sym_state);
                shared.found = true;
                shared.found_atomic.store(true, std::memory_order_relaxed);
                shared.stop = true;
                return;
            }
            root_sym_state = root_state;
        }
    }

    int cdcl_lanes = 0, tabu_lanes = 0, dfs_lanes = 1;
    hybrid_lane_counts(options, cdcl_lanes, tabu_lanes, dfs_lanes, graph.vertex_count);
    const int dfs_worker_count = std::max(1, std::min(dfs_lanes, static_cast<int>(jobs.size())));

    std::vector<uint32_t> order(jobs.size());
    for (size_t i = 0; i < order.size(); i++)
        order[i] = static_cast<uint32_t>(i);
    if ((options.spread || options.engine == EngineMode::Race) && order.size() > 2) {
        int bits = 0;
        while ((static_cast<size_t>(1) << bits) < order.size())
            bits++;
        auto reversed = [bits](uint32_t x) {
            uint32_t r = 0;
            for (int b = 0; b < bits; b++)
                if ((x >> b) & 1u)
                    r |= 1u << (bits - 1 - b);
            return r;
        };
        std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
            return reversed(a) < reversed(b);
        });
    }

    std::atomic<size_t> next_job{0};
    std::atomic<size_t> dfs_completed_jobs{0};
    std::atomic<bool> dfs_proved_unsat{false};
    const double pool_start = shared.seconds();

    auto publish_solution = [&](std::vector<ColourSet> &found_sol) {
        std::lock_guard<std::mutex> lock(shared.colouring_mutex);
        if (!shared.found) {
            shared.colouring = std::move(found_sol);
            shared.found = true;
            shared.found_atomic.store(true, std::memory_order_relaxed);
        }
        shared.stop.store(true, std::memory_order_release);
    };

    auto dfs_worker = [&]() {
        std::unique_ptr<SearcherBig> searcher(new SearcherBig(graph, options, shared));
        uint64_t closed_dfs = 0;
        double busy = 0, longest = 0;
        for (;;) {
            const size_t turn = next_job.fetch_add(1);
            if (turn >= jobs.size())
                break;
            if (shared.stop.load(std::memory_order_acquire)) {
                shared.dfs_aborted.store(true, std::memory_order_release);
                break;
            }
            const size_t job = order[turn];
            const double t0 = shared.seconds();
            searcher->load(jobs[job]);
            bool found = false;
            bool solved_by_cdcl = false;
            if (cdcl_lanes == 0 && jobs.size() == 1) {
                uint64_t budget = options.hybrid_nodes;
                const int outcome = searcher->solve_budgeted(budget);
                if (outcome == 1) {
                    found = true;
                } else if (outcome == 2) {
                    shared.dfs_aborted.store(true, std::memory_order_release);
                    if (!shared.stop.load(std::memory_order_acquire)) {
                        std::vector<ColourSet> sol;
                        shared.cdcl_calls.fetch_add(1, std::memory_order_relaxed);
                        const int st =
                            hybrid_solve_oneshot_cdcl(graph.vertex_count, options.colours, graph.edges, root_state,
                                                      root_sym_state, shared, 0, options.seed, sol);
                        if (st == 10) {
                            publish_solution(sol);
                            solved_by_cdcl = true;
                        } else if (st == 20) {
                            shared.closed_cdcl.fetch_add(1, std::memory_order_relaxed);
                            shared.whole_cdcl_unsat.store(true, std::memory_order_release);
                            shared.stop.store(true, std::memory_order_release);
                            solved_by_cdcl = true;
                        } else {
                            // An inconclusive or invalid model leaves this subproblem open.
                            std::fprintf(
                                stderr,
                                "warning: hybrid CDCL returned %d (neither SAT nor UNSAT); job left open, verdict cannot be NOT\n",
                                st);
                            shared.timed_out.store(true, std::memory_order_relaxed);
                            shared.stop.store(true, std::memory_order_release);
                            solved_by_cdcl = true; // leave the loop WITHOUT counting the job
                        }
                    } else {
                        solved_by_cdcl = true;
                    }
                } else if (outcome == 3) {
                    shared.dfs_aborted.store(true, std::memory_order_release);
                }
            } else {
                found = searcher->solve();
            }
            const double dt = shared.seconds() - t0;
            busy += dt;
            if (dt > longest)
                longest = dt;
            if (solved_by_cdcl)
                break;
            if (found) {
                shared.dfs_found_colouring.store(true, std::memory_order_release);
                std::vector<ColourSet> sol = searcher->snapshot();
                publish_solution(sol);
                break;
            }
            if (shared.stop.load(std::memory_order_acquire) || shared.timed_out.load(std::memory_order_acquire)) {
                shared.dfs_aborted.store(true, std::memory_order_release);
            } else {
                closed_dfs++;
                if (dfs_completed_jobs.fetch_add(1, std::memory_order_acq_rel) + 1 == jobs.size()
                    && !shared.dfs_aborted.load(std::memory_order_acquire)
                    && !shared.timed_out.load(std::memory_order_acquire)) {
                    dfs_proved_unsat.store(true, std::memory_order_release);
                    shared.closed_all_jobs.store(true, std::memory_order_release);
                    shared.stop.store(true, std::memory_order_release);
                    break;
                }
            }
        }
        shared.nodes += searcher->nodes();
        shared.closed_dfs += closed_dfs;
        std::lock_guard<std::mutex> lock(shared.colouring_mutex);
        shared.busy_seconds += busy;
        if (longest > shared.longest_job)
            shared.longest_job = longest;
    };

    auto cdcl_worker = [&](int lane_id) {
        const double t0 = shared.seconds();
        std::vector<ColourSet> sol;
        if (lane_id == 0 && tabu_lanes == 0 && options.tabu_threads != 0
            && !shared.stop.load(std::memory_order_relaxed)) {
            const double probe_sec = (graph.vertex_count >= 1000) ? 1.50 : (graph.vertex_count >= 200) ? 1.20 : 0.08;
            if (run_tabu_racer(graph.vertex_count, options.colours, graph.edges, root_state, shared,
                               options.seed ^ 0x518C010ULL, probe_sec, false, &sol)) {
                shared.tabu_sat.fetch_add(1, std::memory_order_relaxed);
                shared.probe_sat.fetch_add(1, std::memory_order_relaxed);
                publish_solution(sol);
                const double dt = shared.seconds() - t0;
                std::lock_guard<std::mutex> lock(shared.colouring_mutex);
                shared.busy_seconds += dt;
                if (dt > shared.longest_job)
                    shared.longest_job = dt;
                return;
            }
        }
        if (!shared.stop.load(std::memory_order_relaxed)) {
            shared.cdcl_calls.fetch_add(1, std::memory_order_relaxed);
            const int st = hybrid_solve_oneshot_cdcl(graph.vertex_count, options.colours, graph.edges, root_state,
                                                     root_sym_state, shared, lane_id, options.seed, sol);
            if (st == 10) {
                publish_solution(sol);
            } else if (st == 20) {
                shared.closed_cdcl.fetch_add(1, std::memory_order_relaxed);
                shared.whole_cdcl_unsat.store(true, std::memory_order_release);
                shared.stop.store(true, std::memory_order_release);
            }
        }
        const double dt = shared.seconds() - t0;
        std::lock_guard<std::mutex> lock(shared.colouring_mutex);
        shared.busy_seconds += dt;
        if (dt > shared.longest_job)
            shared.longest_job = dt;
    };

    auto tabu_worker = [&](int lane_id) {
        const double t0 = shared.seconds();
        const uint64_t tseed = options.seed ^ (static_cast<uint64_t>(lane_id + 1) * 0x9E3779B97F4A7C15ULL);
        const double tabu_cap =
            (options.tabu_seconds > 0.0) ? std::min(shared.time_limit, options.tabu_seconds) : shared.time_limit;
        TabuElitePool *lane_pool =
            (tabu_lanes >= 2 && !options.init_col_file.empty() && ((lane_id & 1) == 1)) ? nullptr : &shared.tabu_elites;
        run_tabu_racer(graph.vertex_count, options.colours, graph.edges, root_state, shared, tseed, tabu_cap, true,
                       nullptr, options.local, lane_id, lane_pool, effective_gls_decay(options));
        const double dt = shared.seconds() - t0;
        {
            std::lock_guard<std::mutex> lock(shared.colouring_mutex);
            shared.busy_seconds += dt;
            if (dt > shared.longest_job)
                shared.longest_job = dt;
        }
        if (options.tabu_seconds > 0.0 && !shared.stop.load(std::memory_order_acquire)) {
            dfs_worker();
        }
    };

    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(dfs_worker_count + cdcl_lanes + tabu_lanes));
    for (int t = 0; t < tabu_lanes; t++)
        pool.emplace_back(tabu_worker, t);
    for (int l = 0; l < cdcl_lanes; l++)
        pool.emplace_back(cdcl_worker, l);
    for (int i = 0; i < dfs_worker_count; i++)
        pool.emplace_back(dfs_worker);
    for (auto &th : pool)
        th.join();

    if (!shared.found) {
        if (shared.whole_cdcl_unsat.load(std::memory_order_acquire)
            || dfs_proved_unsat.load(std::memory_order_acquire)) {
            shared.timed_out.store(false, std::memory_order_relaxed);
        } else {
            shared.timed_out.store(true, std::memory_order_relaxed);
        }
    }
    shared.busy_threads = dfs_worker_count + cdcl_lanes + tabu_lanes;
    shared.pool_seconds = shared.seconds() - pool_start;
}

void run_workers_big_hybrid(const BigGraph &graph, const Options &options, Shared &shared,
                            const std::vector<ColourSet> &root_state, const std::vector<std::vector<ColourSet>> &jobs) {
    if (jobs.empty() || shared.stop.load(std::memory_order_acquire)) {
        if (!jobs.empty() && shared.stop.load(std::memory_order_acquire)) {
            shared.dfs_aborted.store(true, std::memory_order_release);
        }
        return;
    }

    if (options.threads == 1 && jobs.size() == 1) {
        const double t0 = shared.seconds();
        std::unique_ptr<SearcherBig> searcher(new SearcherBig(graph, options, shared));
        searcher->load(jobs[0]);
        uint64_t budget = options.hybrid_nodes;
        const int outcome = searcher->solve_budgeted(budget);
        std::vector<ColourSet> sol;
        bool found_here = false;
        if (outcome == 1) {
            shared.dfs_found_colouring.store(true, std::memory_order_release);
            sol = searcher->snapshot();
            found_here = true;
        } else if (outcome == 0) {
            shared.closed_dfs.fetch_add(1, std::memory_order_relaxed);
            shared.closed_all_jobs.store(true, std::memory_order_release);
        } else if (outcome == 2 && !shared.stop.load(std::memory_order_relaxed)) {
            shared.dfs_aborted.store(true, std::memory_order_release);
            std::vector<ColourSet> sym_state = root_state;
            const int tight = searcher->tighten_sym_for_root_cdcl(sym_state);
            if (tight == 0) {
                shared.closed_dfs.fetch_add(1, std::memory_order_relaxed);
                shared.closed_all_jobs.store(true, std::memory_order_release);
            } else if (tight == 1) {
                sol = sym_state;
                found_here = true;
            } else {
                if (options.tabu_threads != 0) {
                    const double probe_sec = (graph.vertex_count >= 1000)  ? 1.50
                                             : (graph.vertex_count >= 200) ? 1.20
                                                                           : 0.08;
                    if (run_tabu_racer(graph.vertex_count, options.colours, graph.edges, root_state, shared,
                                       options.seed ^ 0x518C010ULL, probe_sec, false, &sol)) {
                        shared.tabu_sat.fetch_add(1, std::memory_order_relaxed);
                        shared.probe_sat.fetch_add(1, std::memory_order_relaxed);
                        found_here = true;
                    }
                }
                if (!found_here && !shared.stop.load(std::memory_order_relaxed)) {
                    shared.cdcl_calls.fetch_add(1, std::memory_order_relaxed);
                    const int st = hybrid_solve_oneshot_cdcl(graph.vertex_count, options.colours, graph.edges,
                                                             root_state, sym_state, shared, 0, options.seed, sol);
                    if (st == 10) {
                        found_here = true;
                    } else if (st == 20) {
                        shared.closed_cdcl.fetch_add(1, std::memory_order_relaxed);
                        shared.whole_cdcl_unsat.store(true, std::memory_order_release);
                    } else if (!shared.found_atomic.load(std::memory_order_relaxed)) {
                        shared.timed_out.store(true, std::memory_order_relaxed);
                        shared.stop.store(true, std::memory_order_relaxed);
                    }
                }
            }
        } else {
            shared.dfs_aborted.store(true, std::memory_order_release);
        }
        if (found_here) {
            std::lock_guard<std::mutex> lock(shared.colouring_mutex);
            if (!shared.found) {
                shared.colouring = std::move(sol);
                shared.found = true;
                shared.found_atomic.store(true, std::memory_order_relaxed);
            }
            shared.stop = true;
        }
        shared.nodes += searcher->nodes();
        const double dt = shared.seconds() - t0;
        shared.busy_threads = 1;
        shared.pool_seconds = dt;
        shared.busy_seconds = dt;
        shared.longest_job = dt;
        return;
    }

    const int worker_count = std::max(1, std::min(options.threads, static_cast<int>(jobs.size())));
    std::atomic<size_t> next_job{0};
    std::atomic<bool> probe_done{false};
    const int pass1_conflict_cap = 8000;
    const double pass1_probe_sec = (graph.vertex_count >= 1000) ? 1.50 : (graph.vertex_count >= 200) ? 0.35 : 0.15;
    const double pass2_probe_sec = (graph.vertex_count >= 200) ? 4.50 : 0.20;

    std::mutex pass2_mutex;
    std::condition_variable pass2_cv;
    std::vector<std::vector<ColourSet>> pass2_jobs;
    int pass1_finished = 0;
    std::atomic<size_t> next_pass2{0};

    std::vector<uint32_t> order(jobs.size());
    for (size_t i = 0; i < order.size(); i++)
        order[i] = static_cast<uint32_t>(i);
    if ((options.spread || options.engine == EngineMode::Race) && order.size() > 2) {
        int bits = 0;
        while ((static_cast<size_t>(1) << bits) < order.size())
            bits++;
        auto reversed = [bits](uint32_t x) {
            uint32_t r = 0;
            for (int b = 0; b < bits; b++)
                if ((x >> b) & 1u)
                    r |= 1u << (bits - 1 - b);
            return r;
        };
        std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
            return reversed(a) < reversed(b);
        });
    }

    const double pool_start = shared.seconds();

    auto worker = [&](int worker_id) {
        std::unique_ptr<SearcherBig> searcher(new SearcherBig(graph, options, shared));
        std::unique_ptr<HybridCdclWorker> cdcl;
        std::vector<ColourSet> cdcl_state;
        std::vector<ColourSet> sol;
        uint64_t closed_dfs = 0;
        uint64_t closed_cdcl = 0;
        uint64_t cdcl_calls = 0;
        uint64_t pass2_calls = 0;
        double busy = 0;
        double longest = 0;

        auto publish_solution = [&](std::vector<ColourSet> &found_sol) {
            std::lock_guard<std::mutex> lock(shared.colouring_mutex);
            if (!shared.found) {
                shared.colouring = std::move(found_sol);
                shared.found = true;
                shared.found_atomic.store(true, std::memory_order_relaxed);
            }
            shared.stop = true;
        };

        for (;;) {
            const size_t turn = next_job.fetch_add(1);
            if (turn >= jobs.size() || shared.stop.load(std::memory_order_relaxed))
                break;
            const size_t job = order[turn];

            const double t0 = shared.seconds();
            searcher->load(jobs[job]);
            uint64_t budget = options.hybrid_nodes;
            const int outcome = searcher->solve_budgeted(budget);

            bool found_here = false;
            if (outcome == 1) {
                sol = searcher->snapshot();
                found_here = true;
            } else if (outcome == 0) {
                closed_dfs++;
            } else if (outcome == 2 && !shared.stop.load(std::memory_order_relaxed)) {
                if (options.tabu_threads != 0 && !probe_done.exchange(true, std::memory_order_acq_rel)) {
                    if (run_tabu_racer(graph.vertex_count, options.colours, graph.edges, root_state, shared,
                                       options.seed ^ 0x518C010ULL, pass1_probe_sec, false, &sol)) {
                        shared.tabu_sat.fetch_add(1, std::memory_order_relaxed);
                        shared.probe_sat.fetch_add(1, std::memory_order_relaxed);
                        found_here = true;
                    }
                }
                if (!found_here && !shared.stop.load(std::memory_order_relaxed)) {
                    cdcl_state = jobs[job];
                    const int tight = searcher->tighten_sym_for_cdcl(cdcl_state);
                    if (tight == 0) {
                        closed_dfs++;
                    } else if (tight == 1) {
                        sol = cdcl_state;
                        found_here = true;
                    } else {
                        if (!cdcl) {
                            cdcl.reset(new HybridCdclWorker(graph.vertex_count, options.colours, graph.edges,
                                                            root_state, shared, worker_id));
                        }
                        cdcl_calls++;
                        const int st = cdcl->solve_state(cdcl_state, sol, pass1_conflict_cap);
                        if (st == 10) {
                            found_here = true;
                        } else if (st == 20) {
                            closed_cdcl++;
                        } else {
                            if (pass1_conflict_cap > 0 && !shared.stop.load(std::memory_order_relaxed)
                                && !shared.timed_out.load(std::memory_order_relaxed) && g_interrupt == 0
                                && shared.seconds() <= shared.time_limit) {
                                std::lock_guard<std::mutex> lock(pass2_mutex);
                                pass2_jobs.push_back(std::move(cdcl_state));
                            } else if (!shared.found_atomic.load(std::memory_order_relaxed)) {
                                shared.timed_out.store(true, std::memory_order_relaxed);
                                shared.stop.store(true, std::memory_order_relaxed);
                            }
                        }
                    }
                }
            }

            const double dt = shared.seconds() - t0;
            busy += dt;
            if (dt > longest)
                longest = dt;

            if (found_here) {
                publish_solution(sol);
                break;
            }
            if (outcome == 3)
                break;
        }

        {
            std::unique_lock<std::mutex> lock(pass2_mutex);
            pass1_finished++;
            if (pass1_finished == worker_count)
                pass2_cv.notify_all();
            else
                pass2_cv.wait(lock, [&] {
                    return pass1_finished == worker_count;
                });
        }

        if (options.tabu_threads != 0 && !shared.stop.load(std::memory_order_relaxed) && !pass2_jobs.empty()) {
            const double p2_t0 = shared.seconds();
            const uint64_t p2_seed =
                (options.seed ^ 0x9E3779B97F4A7C15ULL) + static_cast<uint64_t>(worker_id + 1) * 0xBF58476D1CE4E5B9ULL;
            if (run_tabu_racer(graph.vertex_count, options.colours, graph.edges, root_state, shared, p2_seed,
                               pass2_probe_sec, false, &sol)) {
                shared.tabu_sat.fetch_add(1, std::memory_order_relaxed);
                shared.probe_sat.fetch_add(1, std::memory_order_relaxed);
                publish_solution(sol);
            }
            const double p2_dt = shared.seconds() - p2_t0;
            busy += p2_dt;
            if (p2_dt > longest)
                longest = p2_dt;
        }
        if (!shared.stop.load(std::memory_order_relaxed) && !pass2_jobs.empty()) {
            for (;;) {
                const size_t idx = next_pass2.fetch_add(1);
                if (idx >= pass2_jobs.size() || shared.stop.load(std::memory_order_relaxed))
                    break;
                const double t0 = shared.seconds();
                if (!cdcl) {
                    cdcl.reset(new HybridCdclWorker(graph.vertex_count, options.colours, graph.edges, root_state,
                                                    shared, worker_id));
                }
                cdcl_calls++;
                pass2_calls++;
                const int st = cdcl->solve_state(pass2_jobs[idx], sol, -1);
                const double dt = shared.seconds() - t0;
                busy += dt;
                if (dt > longest)
                    longest = dt;
                if (st == 10) {
                    publish_solution(sol);
                    break;
                } else if (st == 20) {
                    closed_cdcl++;
                } else {
                    if (!shared.found_atomic.load(std::memory_order_relaxed)) {
                        shared.timed_out.store(true, std::memory_order_relaxed);
                        shared.stop.store(true, std::memory_order_relaxed);
                    }
                    break;
                }
            }
        }

        shared.nodes += searcher->nodes();
        shared.closed_dfs += closed_dfs;
        shared.closed_cdcl += closed_cdcl;
        shared.cdcl_calls += cdcl_calls;
        shared.pass2_calls += pass2_calls;
        std::lock_guard<std::mutex> lock(shared.colouring_mutex);
        shared.busy_seconds += busy;
        if (longest > shared.longest_job)
            shared.longest_job = longest;
    };

    std::vector<std::thread> pool;
    for (int i = 0; i < worker_count; i++)
        pool.emplace_back(worker, i);
    for (auto &t : pool)
        t.join();
    if (!shared.found && !shared.timed_out.load(std::memory_order_acquire)
        && !shared.stop.load(std::memory_order_acquire)
        && (shared.closed_dfs.load(std::memory_order_acquire) + shared.closed_cdcl.load(std::memory_order_acquire)
            >= jobs.size())) {
        shared.closed_all_jobs.store(true, std::memory_order_release);
    }
    shared.busy_threads = worker_count;
    shared.pool_seconds = shared.seconds() - pool_start;
}
#endif  // FABSOLVER_HYBRID

} // namespace fab_big

} // namespace

#ifdef FABSOLVER_V7_BRIDGE
// Zero-dependency in-process --hybrid=<N> worker pool: runs FabSolver DFS up to N nodes per cube,
// then hands rem_open leaves into each worker's PersistentCdclCubeSolver (reusing learned clauses).
template <class GraphType>
static void run_workers_v7_inprocess_hybrid(const GraphType &graph, const sc::Graph &sc_g,
                                            const std::vector<int> &dimacs_lits, const std::vector<int> &colour_in,
                                            const std::vector<int> &colour_out, const std::vector<int> &init_col_raw,
                                            const Options &options, Shared &shared,
                                            const std::vector<std::vector<ColourSet>> &jobs) {
    if (jobs.empty())
        return;
    const int n = graph.vertex_count;
    const int k = options.colours;
    std::vector<uint32_t> global_order(jobs.size());
    for (size_t i = 0; i < global_order.size(); i++)
        global_order[i] = static_cast<uint32_t>(i);
    if ((options.spread || options.engine == EngineMode::Race || options.shard.active()) && global_order.size() > 2) {
        int bits = 0;
        while ((static_cast<size_t>(1) << bits) < global_order.size())
            bits++;
        auto reversed = [bits](uint32_t x) {
            uint32_t r = 0;
            for (int b = 0; b < bits; b++)
                if ((x >> b) & 1u)
                    r |= 1u << (bits - 1 - b);
            return r;
        };
        std::stable_sort(global_order.begin(), global_order.end(), [&](uint32_t a, uint32_t b) {
            return reversed(a) < reversed(b);
        });
    }
    std::vector<uint32_t> order =
        build_shard_manifest_and_slice(jobs, graph.internal_of, global_order, options.shard, shared);
    if (order.empty()) {
        shared.closed_all_jobs.store(true, std::memory_order_release);
        return;
    }

    const int T = std::max(1, std::min(options.threads, static_cast<int>(order.size())));
    std::atomic<size_t> next_job{0};
    std::atomic<size_t> finished_jobs{0};
    const auto pool_start = std::chrono::steady_clock::now();
    std::mutex timing_mu;
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(T));
    for (int t = 0; t < T; t++) {
        workers.emplace_back([&, t]() {
            Options worker = options;
            worker.sym = options.sym && options.literal_file.empty();
            auto searcher = [&]() {
                if constexpr (std::is_same_v<GraphType, Graph>)
                    return std::make_unique<CheckpointSearcher>(graph, worker, shared, &shared.stop);
                else
                    return std::make_unique<fab_big::SearcherBig>(graph, worker, shared);
            }();
            const uint64_t wseed = options.seed ^ (static_cast<uint64_t>(t + 1) * 0x9E3779B97F4A7C15ULL);
            std::unique_ptr<fab_bridge::PersistentCdclCubeSolver> cdcl_solver(
                new fab_bridge::PersistentCdclCubeSolver(sc_g, k, wseed, &shared.stop, init_col_raw, dimacs_lits));
            sc::Stats last_st{};
            double my_busy = 0.0, my_longest = 0.0;
            while (!shared.stop.load(std::memory_order_acquire)) {
                const size_t turn = next_job.fetch_add(1, std::memory_order_relaxed);
                if (turn >= order.size())
                    break;
                const size_t idx = order[turn];
                const auto j0 = std::chrono::steady_clock::now();
                searcher->load(jobs[idx]);
                bool resolved = false;
                uint64_t allowance = options.hybrid_nodes;
                std::vector<std::vector<ColourSet>> rem_open;
                int sw;
                if constexpr (std::is_same_v<GraphType, Graph>)
                    sw = searcher->solve_within(allowance, rem_open, !worker.sym);
                else
                    sw = searcher->solve_within(allowance, rem_open, &shared.stop);
                if (sw == 1) {
                    std::lock_guard<std::mutex> lk(shared.colouring_mutex);
                    if (!shared.found) {
                        shared.found = true;
                        shared.found_atomic.store(true, std::memory_order_release);
                        shared.colouring = searcher->snapshot();
                        shared.stop.store(true, std::memory_order_release);
                    }
                    resolved = true;
                } else if (sw == 0) {
                    resolved = true;
                } else if (shared.stop.load(std::memory_order_acquire)) {
                    break;
                } else {
                    // Cube exceeded N DFS nodes: solve rem_open remainder via persistent sc::Solver
                    std::vector<std::vector<ColourSet>> fallback_one;
                    const std::vector<std::vector<ColourSet>> *leaf_list = &rem_open;
                    if (rem_open.empty() || rem_open.size() > 128) {
                        fallback_one.push_back(jobs[idx]);
                        leaf_list = &fallback_one;
                    }
                    bool all_leaves_unsat = true;
                    for (const auto &snap : *leaf_list) {
                        if (shared.stop.load(std::memory_order_acquire)) {
                            all_leaves_unsat = false;
                            break;
                        }
                        std::vector<sc::Mask> dom_raw(static_cast<size_t>(n), 0);
                        for (int raw_v = 0; raw_v < n; raw_v++) {
                            const int iv = graph.internal_of.empty() ? raw_v : graph.internal_of[raw_v];
                            const ColourSet cs = snap[static_cast<size_t>(iv)];
                            sc::Mask m = 0;
                            for (int ci = 0; ci < k; ci++) {
                                if ((cs >> ci) & 1u)
                                    m = static_cast<sc::Mask>(m | (1u << colour_out[ci]));
                            }
                            dom_raw[static_cast<size_t>(raw_v)] = m;
                        }
                        const bool finite = (shared.time_limit < 1e17);
                        const double rem = shared.time_limit - shared.seconds();
                        if (finite && rem <= 0.0) {
                            shared.timed_out.store(true, std::memory_order_relaxed);
                            shared.dfs_aborted.store(true, std::memory_order_relaxed);
                            shared.stop.store(true, std::memory_order_release);
                            all_leaves_unsat = false;
                            break;
                        }
                        std::vector<int> col_raw;
                        bool global_unsat = false;
                        shared.hybrid_handoffs.fetch_add(1, std::memory_order_relaxed);
                        const int rc =
                            cdcl_solver->solve_dom(dom_raw, (finite ? rem : 0.0), col_raw, global_unsat, &last_st);
                        if (rc == 10 && static_cast<int>(col_raw.size()) == n) {
                            std::vector<ColourSet> internal_col(static_cast<size_t>(n), 0);
                            for (int raw_v = 0; raw_v < n; raw_v++) {
                                const int iv = graph.internal_of.empty() ? raw_v : graph.internal_of[raw_v];
                                internal_col[static_cast<size_t>(iv)] =
                                    static_cast<ColourSet>(1u << colour_in[col_raw[static_cast<size_t>(raw_v)]]);
                            }
                            std::lock_guard<std::mutex> lk(shared.colouring_mutex);
                            if (!shared.found) {
                                shared.found = true;
                                shared.found_atomic.store(true, std::memory_order_release);
                                shared.colouring = std::move(internal_col);
                                shared.stop.store(true, std::memory_order_release);
                            }
                            resolved = true;
                            all_leaves_unsat = false;
                            break;
                        } else if (rc == 20) {
                            if (global_unsat) {
                                shared.global_unsat_proved.store(true, std::memory_order_release);
                                shared.closed_all_jobs.store(true, std::memory_order_release);
                                shared.stop.store(true, std::memory_order_release);
                                resolved = true;
                                all_leaves_unsat = true;
                                break;
                            }
                        } else {
                            all_leaves_unsat = false;
                            break;
                        }
                    }
                    if (all_leaves_unsat)
                        resolved = true;
                }
                const double jsec = std::chrono::duration<double>(std::chrono::steady_clock::now() - j0).count();
                my_busy += jsec;
                if (jsec > my_longest)
                    my_longest = jsec;
                if (resolved)
                    finished_jobs.fetch_add(1, std::memory_order_relaxed);
            }
            shared.cdcl_conflicts.fetch_add(last_st.conflicts, std::memory_order_relaxed);
            shared.cdcl_decisions.fetch_add(last_st.decisions, std::memory_order_relaxed);
            shared.nodes.fetch_add(searcher->nodes(), std::memory_order_relaxed);
            std::lock_guard<std::mutex> lk(timing_mu);
            shared.busy_seconds += my_busy;
            if (my_longest > shared.longest_job)
                shared.longest_job = my_longest;
            shared.busy_threads++;
        });
    }
    for (auto &th : workers)
        th.join();
    if (!options.quiet)
        fprintf(stderr, "HYBRID budget=%llu cdcl_calls=%llu\n",
                static_cast<unsigned long long>(options.hybrid_nodes),
                static_cast<unsigned long long>(shared.hybrid_handoffs.load()));
    shared.pool_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - pool_start).count();
    if (shared.global_unsat_proved.load(std::memory_order_acquire)
        || (finished_jobs.load(std::memory_order_acquire) == order.size() && !shared.found)) {
        shared.closed_all_jobs.store(true, std::memory_order_release);
    }
}
#endif  // FABSOLVER_V7_BRIDGE
