// FabGen builds smaller induced subgraphs by exchanging vertices or entire orbits.
// A universe contains candidate sites, their edges, optional permutations and starting subsets.
// For a base B, store proper colorings of B minus one vertex or one orbit. If any row extends
// to the proposed additions after the removals, the candidate is colorable and can be skipped.
// Otherwise try local search and a bounded exact solve. Defer unresolved cases for a longer test.
// Recheck a negative decision on a relabeling before using the graph as a new base.
// These search decisions are separate from proof checking. See docs/native.md for the universe format.
// For GPU coloring searches, see the CUDA and Metal racers in native/cuda and native/metal.
// The optional helper called directly by FabGen is the separate CUDA program gpu_colour.
#include "../fabsolver/engine.hpp"

#include <sys/stat.h>
#ifdef _WIN32                    // process control for the GPU tool (start without a console, time limit, end)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <io.h>                  // _commit (--durable)
#else
#include <fcntl.h>
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
extern char **environ;
#endif

#include <bit>
#include <cerrno>
#include <climits>
#include <cmath>
#include <complex>
#include <cstdarg>
#include <sstream>
#include <ctime>
#include <filesystem>
#include <functional>
#include <iterator>
#include <map>
#include <numeric>
#include <set>
#include <unordered_map>
#include <unordered_set>

namespace {

// ---------------------------------------------------------------------------------------------------------------
// Small tools
// ---------------------------------------------------------------------------------------------------------------

#if defined(_MSC_VER) && !defined(__clang__)
inline int fab_popcount32(unsigned x) {
    return static_cast<int>(__popcnt(x));
}

inline int fab_popcount64(uint64_t x) {
    return static_cast<int>(__popcnt64(x));
}

inline int fab_ctz32(unsigned x) {
    unsigned long pos = 0;
    _BitScanForward(&pos, x);
    return static_cast<int>(pos);
}
#else
inline int fab_popcount32(unsigned x) {
    return __builtin_popcount(x);
}

inline int fab_popcount64(uint64_t x) {
    return __builtin_popcountll(x);
}

inline int fab_ctz32(unsigned x) {
    return __builtin_ctz(x);
}
#endif

// Atomic single-step file replacement (no remove-then-rename window on Windows).
bool atomic_replace_file(const std::string &from, const std::string &to, bool durable) {
#ifdef _WIN32
    const DWORD flags = MOVEFILE_REPLACE_EXISTING | (durable ? MOVEFILE_WRITE_THROUGH : 0);
    for (int attempt = 0; attempt < 6; attempt++) {
        if (MoveFileExA(from.c_str(), to.c_str(), flags) != 0)
            return true;
        const DWORD err = GetLastError();
        if (err != ERROR_SHARING_VIOLATION && err != ERROR_ACCESS_DENIED)
            return false;
        Sleep(5);
    }
    return false;
#else
    if (std::rename(from.c_str(), to.c_str()) != 0)
        return false;
    auto parent = std::filesystem::path(to).parent_path();
    return !durable || lan::sync_directory(parent.empty() ? "." : parent);
#endif
}

struct Rng {
    uint64_t state;

    uint64_t next() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    int below(int n) {
        return static_cast<int>(next() % static_cast<uint64_t>(n));
    }
};

inline uint64_t hash_vertex(uint64_t h, int v) {
    h ^= static_cast<uint64_t>(static_cast<uint32_t>(v)) + 0x9E3779B97F4A7C15ULL;
    h *= 1099511628211ULL;
    return h ^ (h >> 29);
}

uint64_t hash_ints(const std::vector<int> &v, uint64_t h = 1469598103934665603ULL) {
    for (int x : v)
        h = hash_vertex(h, x);
    return h;
}

FILE *g_log = nullptr;
std::chrono::steady_clock::time_point g_start;
std::mutex g_say_guard;

double elapsed_now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - g_start).count();
}

// Where the run is, for the status file (status.txt in the output folder, rewritten by a ticker thread) and for one
// compact line in the log every --log-every seconds.  Everything here is behind `guard`.
struct Progress {
    std::mutex guard;
    std::string base, stage, unit, queue, last_event;
    long done = 0, total = 0;              // position inside the stage (holes, sites, site pairs, groups)
    long open = 0, coloured = 0, hard = 0; // candidates the bank did not settle; coloured; sent to a later limit
    std::string tier;                      // "" while enumerating; "middle limit" / "long limit" on the hard list
    long hard_done = 0, hard_total = 0;
    double stage_start = 0;
    double solver_start = -1, solver_limit = 0; // the exact-solver call in flight
    int solver_vertices = 0;
    std::string solver_what;            // what the call is for, when it is not a candidate's first run
    long long_calls = 0, mid_calls = 0; // measured: solver calls that gave a verdict under the long / middle limit
    double long_seconds = 0, mid_seconds = 0;
    long walker_calls = 0;
    double walker_seconds = 0;
    std::map<std::string, std::pair<long, double>> stage_seconds; // finished stages: how many, total seconds
};

Progress P;
std::string gpu_status_line(); // the GPU screen's line in status.txt (empty when it never ran)

void say(const char *format, ...) {
    char text[2048];
    va_list args;
    va_start(args, format);
    vsnprintf(text, sizeof text, format, args);
    va_end(args);
    std::lock_guard<std::mutex> say_lock(g_say_guard);
    time_t now = time(nullptr);
    struct tm local;
#ifdef _WIN32
    localtime_s(&local, &now);
#else
    localtime_r(&now, &local);
#endif
    char stamp[16];
    strftime(stamp, sizeof stamp, "%H:%M:%S", &local);
    if (strncmp(text, "progress:", 9) != 0) {
        std::lock_guard<std::mutex> lock(P.guard);
        P.last_event = std::string(stamp) + "  " + text;
    }
    const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - g_start).count();
    printf("%s %7.0f s  %s\n", stamp, elapsed, text);
    fflush(stdout);
    if (g_log) {
        fprintf(g_log, "%s %7.0f s  %s\n", stamp, elapsed, text);
        fflush(g_log);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// The universe
// ---------------------------------------------------------------------------------------------------------------

struct Universe {
    int n = 0, k = 4;
    std::vector<std::vector<int>> adj;
    std::vector<uint64_t> bits;
    int words = 0;
    std::vector<std::vector<int>> group; // automorphisms as permutations, closed under composition
    std::vector<std::pair<std::string, std::vector<int>>> bases;
    std::vector<std::pair<std::string, std::pair<int, std::string>>> rows;  // base name, (hole, colours)
    std::vector<std::pair<std::string, std::pair<int, std::string>>> orows; // base name, (orbit min vertex, colours)

    bool adjacent(int a, int b) const {
        return (bits[static_cast<size_t>(a) * words + (b >> 6)] >> (b & 63)) & 1ULL;
    }
};

Universe U;

bool load_universe(const char *path) {
    std::ifstream in(path);
    if (!in) {
        fprintf(stderr, "cannot read %s\n", path);
        return false;
    }
    std::string word;
    int version = 0;
    if (!(in >> word >> version) || word != "FABGEN-UNIVERSE") {
        fprintf(stderr, "%s is not a universe file\n", path);
        return false;
    }
    long edges = 0;
    int perms = 0, bases = 0;
    if (!(in >> word >> U.k) || word != "k")
        return false;
    if (!(in >> word >> U.n) || word != "n")
        return false;
    if (!(in >> word >> edges) || word != "edges")
        return false;
    if (U.k < 2 || U.k > kBigMaxColours || U.n < 1 || U.n > 40000 || edges < 0) {
        fprintf(stderr, "%s: k must be 2..%d, n 1..40000, edges not negative (found k = %d, n = %d, edges = %ld)\n",
                path, kBigMaxColours, U.k, U.n, edges);
        return false;
    }
    U.adj.assign(U.n, {});
    U.words = (U.n + 63) / 64;
    U.bits.assign(static_cast<size_t>(U.n) * U.words, 0);
    for (long i = 0; i < edges; i++) {
        int a, b;
        if (!(in >> a >> b) || a < 0 || b < 0 || a >= U.n || b >= U.n || a == b) {
            fprintf(stderr, "bad edge %ld\n", i);
            return false;
        }
        if (U.adjacent(a, b))
            continue;
        U.adj[a].push_back(b);
        U.adj[b].push_back(a);
        U.bits[static_cast<size_t>(a) * U.words + (b >> 6)] |= 1ULL << (b & 63);
        U.bits[static_cast<size_t>(b) * U.words + (a >> 6)] |= 1ULL << (a & 63);
    }
    for (auto &list : U.adj)
        std::sort(list.begin(), list.end());
    if (!(in >> word >> perms) || word != "perms" || perms < 0 || perms > 64)
        return false;
    std::vector<std::vector<int>> generators;
    for (int p = 0; p < perms; p++) {
        std::vector<int> perm(U.n);
        std::vector<char> seen(U.n, 0);
        for (int i = 0; i < U.n; i++) {
            if (!(in >> perm[i]) || perm[i] < 0 || perm[i] >= U.n || seen[perm[i]]) {
                fprintf(stderr, "bad permutation %d\n", p);
                return false;
            }
            seen[perm[i]] = 1;
        }
        for (int a = 0; a < U.n; a++)
            for (int b : U.adj[a])
                if (!U.adjacent(perm[a], perm[b])) {
                    fprintf(stderr, "permutation %d is not an automorphism\n", p);
                    return false;
                }
        generators.push_back(perm);
    }
    // close the group (breadth first, at most 4096 elements)
    std::vector<int> identity(U.n);
    for (int i = 0; i < U.n; i++)
        identity[i] = i;
    std::set<std::vector<int>> seen{identity};
    U.group = {identity};
    for (size_t at = 0; at < U.group.size() && U.group.size() < 4096; at++) {
        for (const auto &g : generators) {
            std::vector<int> product(U.n);
            for (int i = 0; i < U.n; i++)
                product[i] = g[U.group[at][i]];
            if (seen.insert(product).second)
                U.group.push_back(product);
        }
    }
    if (U.group.size() >= 4096) {
        // a cut-off list is not a group; classes and orbits would be wrong
        fprintf(stderr, "%s: the automorphisms generate 4,096 or more elements: not supported (give a smaller group)\n",
                path);
        return false;
    }
    if (!(in >> word >> bases) || word != "bases" || bases < 0)
        return false;
    for (int b = 0; b < bases; b++) {
        std::string name;
        int count = 0;
        if (!(in >> name >> count) || count < 0 || count > U.n) {
            fprintf(stderr, "bad base %d\n", b);
            return false;
        }
        std::vector<int> list(count);
        for (int &v : list)
            if (!(in >> v) || v < 0 || v >= U.n) {
                fprintf(stderr, "bad base %s\n", name.c_str());
                return false;
            }
        std::sort(list.begin(), list.end());
        for (size_t di = 1; di < list.size(); di++) {
            if (list[di] == list[di - 1]) {
                fprintf(stderr, "duplicate base vertex %d in %s\n", list[di], name.c_str());
                return false;
            }
        }
        U.bases.push_back({name, list});
    }
    // optional: rows and/or orows for the bases' banks.  One line each: base name, universe number of the hole
    // (or smallest vertex of the hole orbit for orows), one character per vertex of the base in increasing universe order.
    int sec_count = 0;
    while (in >> word >> sec_count) {
        if (word == "rows" && sec_count >= 0) {
            for (int r = 0; r < sec_count; r++) {
                std::string name, text;
                int hole = 0;
                if (!(in >> name >> hole >> text)) {
                    fprintf(stderr, "bad row %d\n", r);
                    return false;
                }
                U.rows.push_back({name, {hole, text}});
            }
        } else if (word == "orows" && sec_count >= 0) {
            for (int r = 0; r < sec_count; r++) {
                std::string name, text;
                int rep = 0;
                if (!(in >> name >> rep >> text)) {
                    fprintf(stderr, "bad orow %d\n", r);
                    return false;
                }
                U.orows.push_back({name, {rep, text}});
            }
        } else {
            break;
        }
    }
    return true;
}

// Optional geometric diagnostic. Measure the supplied edges against a coordinate sidecar.
// A discrepancy is reported in found.tsv without changing the coloring problem.
// The Python front end independently reconstructs every unit pair in exact arithmetic.

struct UnitCheck {
    bool checked = false;
    std::string source, kind;             // coordinate file and its format
    std::string why_not;                  // when not checked: the reason
    std::vector<std::pair<int, int>> bad; // edges not of length 1, then pairs of vertices at one point
    std::vector<double> bad_length;
    long edges = 0, unit = 0, coincident = 0, missing = 0; // missing: unit-distance pairs that are not edges
    bool missing_counted = true;
    bool complete = true;
};

UnitCheck g_unit;
std::string g_coords_option; // --coords=<file> | none
std::atomic<long> g_finds_not_unit{0};
long g_given_not_unit = 0; // given bases with an edge not of length 1
std::atomic<bool> g_unchecked_noted{false};

// The rows of the nested JSON array after "key": [[a, b, ...], [c, d, ...], ...] (numbers only).
bool json_rows(const std::string &text, const char *key, std::vector<std::vector<double>> &rows) {
    const std::string quoted = std::string("\"") + key + "\"";
    size_t at = text.find(quoted);
    if (at == std::string::npos)
        return false;
    at = text.find('[', at + quoted.size());
    if (at == std::string::npos)
        return false;
    int depth = 0;
    std::vector<double> row;
    for (size_t i = at; i < text.size(); i++) {
        const char c = text[i];
        if (c == '[') {
            if (++depth > 2)
                return false;
            if (depth == 2)
                row.clear();
        } else if (c == ']') {
            if (depth == 2)
                rows.push_back(row);
            if (--depth == 0)
                return true;
        } else if (depth == 2 && (c == '-' || c == '+' || c == '.' || (c >= '0' && c <= '9'))) {
            char *end = nullptr;
            const double v = strtod(text.c_str() + i, &end);
            if (end == text.c_str() + i)
                return false;
            row.push_back(v);
            i = static_cast<size_t>(end - text.c_str()) - 1;
        }
    }
    return false;
}

// Coordinates of the universe's vertices from an .xy file ("x y" per line; '#' lines skipped) or a .points.json
// ("xy": [[x, y], ...], or "points_7x": 12 integers over 7 in the power basis of zeta = exp(2 pi i / 21), or
// "points_q31115": 8 integers over "denominator" in the basis 1, s3, s11, s3 s11, s15, ... with s_q = i sqrt(q)).
bool unit_coordinates(const std::string &path, std::vector<double> &x, std::vector<double> &y, std::string &kind,
                      std::string &error) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        error = "cannot read " + path;
        return false;
    }
    std::stringstream buffer;
    buffer << in.rdbuf();
    const std::string text = buffer.str();
    const bool json = path.size() >= 5 && path.compare(path.size() - 5, 5, ".json") == 0;
    if (!json) {
        std::istringstream lines(text);
        std::string line;
        while (std::getline(lines, line)) {
            const size_t first = line.find_first_not_of(" \t\r");
            if (first == std::string::npos || line[first] == '#')
                continue;
            double a = 0, b = 0;
            if (sscanf(line.c_str(), "%lf %lf", &a, &b) != 2) {
                error = "a line of " + path + " is not \"x y\"";
                return false;
            }
            x.push_back(a);
            y.push_back(b);
        }
        kind = "x y";
        return true;
    }
    std::vector<std::vector<double>> rows;
    const long double pi = 3.141592653589793238462643383279502884L;
    if (json_rows(text, "xy", rows)) {
        kind = "x y";
        for (const auto &r : rows) {
            if (r.size() != 2) {
                error = "an xy entry of " + path + " without two numbers";
                return false;
            }
            x.push_back(r[0]);
            y.push_back(r[1]);
        }
        return true;
    }
    if (json_rows(text, "points_7x", rows)) {
        kind = "Q(zeta21) points";
        for (const auto &r : rows) {
            if (r.size() != 12) {
                error = "a points_7x entry of " + path + " without 12 numbers";
                return false;
            }
            long double a = 0, b = 0;
            for (int j = 0; j < 12; j++) {
                a += r[j] * cosl(2 * pi * j / 21);
                b += r[j] * sinl(2 * pi * j / 21);
            }
            x.push_back(static_cast<double>(a / 7));
            y.push_back(static_cast<double>(b / 7));
        }
        return true;
    }
    if (json_rows(text, "points_q31115", rows)) {
        kind = "Q(sqrt-3, sqrt-11, sqrt-15) points";
        double denominator = 96;
        const size_t at = text.find("\"denominator\"");
        if (at != std::string::npos) {
            const size_t colon = text.find(':', at);
            if (colon != std::string::npos)
                denominator = strtod(text.c_str() + colon + 1, nullptr);
        }
        if (!(denominator > 0)) {
            error = "bad denominator in " + path;
            return false;
        }
        const long double roots[3] = {sqrtl(3.0L), sqrtl(11.0L), sqrtl(15.0L)};
        std::complex<long double> basis[8];
        for (int m = 0; m < 8; m++) {
            std::complex<long double> v(1, 0);
            for (int bit = 0; bit < 3; bit++)
                if ((m >> bit) & 1)
                    v *= std::complex<long double>(0, roots[bit]);
            basis[m] = v;
        }
        for (const auto &r : rows) {
            if (r.size() != 8) {
                error = "a points_q31115 entry of " + path + " without 8 numbers";
                return false;
            }
            std::complex<long double> z(0, 0);
            for (int m = 0; m < 8; m++)
                z += static_cast<long double>(r[m]) * basis[m];
            x.push_back(static_cast<double>(z.real() / denominator));
            y.push_back(static_cast<double>(z.imag() / denominator));
        }
        return true;
    }
    error = path + " has none of \"xy\", \"points_7x\", \"points_q31115\"";
    return false;
}

void unit_check(const std::string &universe_path) {
    UnitCheck &c = g_unit;
    std::string path = g_coords_option;
    if (path == "none") {
        c.why_not = "switched off (--coords=none)";
        say("unit edge check: switched off (--coords=none). Every graph is evaluated as given; finds are marked unit=unchecked");
        return;
    }
    if (path.empty()) {
        std::string stem = universe_path;
        if (stem.size() > 4 && stem.compare(stem.size() - 4, 4, ".fgu") == 0)
            stem.resize(stem.size() - 4);
        for (const char *extension : {".xy", ".points.json"}) {
            std::ifstream probe(stem + extension);
            if (probe) {
                path = stem + extension;
                break;
            }
        }
        if (path.empty()) {
            c.why_not = "no coordinates beside the universe (" + stem + ".xy or " + stem
                        + ".points.json; --coords=<file> names one)";
            say("unit edge check: not done: %s. Every graph is evaluated as given; finds are marked unit=unchecked until their geometry is checked",
                c.why_not.c_str());
            return;
        }
    }
    std::vector<double> x, y;
    std::string error;
    if (!unit_coordinates(path, x, y, c.kind, error)) {
        c.why_not = error;
        say("unit edge check: not done: %s. Every graph is evaluated as given; finds are marked unit=unchecked",
            error.c_str());
        return;
    }
    if (static_cast<int>(x.size()) != U.n) {
        c.why_not =
            path + " has " + std::to_string(x.size()) + " points, the universe " + std::to_string(U.n) + " vertices";
        say("unit edge check: not done: %s (not this universe's coordinates?). Every graph is evaluated as given; finds are marked unit=unchecked",
            c.why_not.c_str());
        return;
    }
    const double kMaxUnitCoord = 1.0e6;
    for (int i = 0; i < U.n; i++) {
        if (!std::isfinite(x[i]) || !std::isfinite(y[i])) {
            c.why_not = path + ": coordinates of vertex " + std::to_string(i) + " are not finite numbers";
            say("unit edge check: not done: %s. Every graph is evaluated as given; finds are marked unit=unchecked",
                c.why_not.c_str());
            return;
        }
        if (std::fabs(x[i]) > kMaxUnitCoord || std::fabs(y[i]) > kMaxUnitCoord) {
            c.why_not =
                path + ": coordinates of vertex " + std::to_string(i) + " exceed safe floating-point span (1e6)";
            say("unit edge check: not done: %s. Every graph is evaluated as given; finds are marked unit=unchecked",
                c.why_not.c_str());
            return;
        }
    }
    c.source = path;
    const double tolerance = 1e-9;
    for (int a = 0; a < U.n; a++) {
        for (int b : U.adj[a]) {
            if (b < a)
                continue;
            c.edges++;
            const double dx = x[a] - x[b], dy = y[a] - y[b], d2 = dx * dx + dy * dy;
            if (std::fabs(d2 - 1) <= tolerance) {
                c.unit++;
                continue;
            }
            c.bad.push_back({a, b});
            c.bad_length.push_back(std::sqrt(d2));
        }
    }
    // pairs at one point, and unit-distance pairs that are not edges: a grid of unit cells
    std::unordered_map<uint64_t, std::vector<int>> cells;
    auto key = [](int64_t cx, int64_t cy) -> uint64_t {
        return (static_cast<uint64_t>(static_cast<uint32_t>(cx)) << 32)
               | static_cast<uint64_t>(static_cast<uint32_t>(cy));
    };
    auto check_pair = [&](int i, int j) {
        const double dx = x[i] - x[j], dy = y[i] - y[j], d2 = dx * dx + dy * dy;
        if (d2 <= tolerance) {
            c.coincident++;
            if (!U.adjacent(i, j)) {
                c.bad.push_back({j, i});
                c.bad_length.push_back(0);
            }
        } else if (std::fabs(d2 - 1) <= tolerance && !U.adjacent(i, j)) {
            c.missing++;
        }
    };
    long long tests = 0;
    const long long cap = 400000000LL;
    for (int i = 0; i < U.n && tests < cap; i++) {
        const int64_t cx = static_cast<int64_t>(std::floor(x[i])), cy = static_cast<int64_t>(std::floor(y[i]));
        for (int64_t gx = cx - 1; gx <= cx + 1; gx++) {
            for (int64_t gy = cy - 1; gy <= cy + 1; gy++) {
                const auto found = cells.find(key(gx, gy));
                if (found == cells.end())
                    continue;
                for (int j : found->second) {
                    ++tests;
                    check_pair(i, j);
                }
            }
        }
        cells[key(cx, cy)].push_back(i);
    }
    if (tests >= cap) {
        c.missing_counted = false;
        c.complete = false;
        say("unit edge check: the pair scan stopped at %lld tests; finds with no known bad edge are marked unit=unchecked, not unit=yes",
            tests);
    }
    c.checked = true;
    const std::string missing =
        !c.missing_counted ? "; unit-distance pairs that are not edges: not counted (too many points close together)"
        : c.missing
            ? "; " + std::to_string(c.missing)
                  + " unit-distance pairs of these points are not edges (finds stay unit-distance graphs: fewer edges only make colouring easier)"
            : "; every unit-distance pair is an edge";
    const long not_unit = c.edges - c.unit;
    if (not_unit == 0 && c.coincident == 0) {
        say("unit edge check (%s, %s, floating point): all %ld edges have length 1%s", path.c_str(), c.kind.c_str(),
            c.edges, missing.c_str());
        return;
    }
    if (not_unit > 0) {
        const size_t first = 0; // the edges come first in c.bad
        say("unit edge check (%s, %s, floating point): %ld of %ld edges have length 1; %ld %s not (first: %d-%d, length %.6g)%s. "
            "Every graph is still evaluated as given; a find that contains such an edge is a graph result (for example a gadget "
            "with a solver-only edge), not a unit-distance graph, and is marked unit=no in found.tsv",
            path.c_str(), c.kind.c_str(), c.unit, c.edges, not_unit, not_unit == 1 ? "does" : "do", c.bad[first].first,
            c.bad[first].second, c.bad_length[first], missing.c_str());
    } else {
        say("unit edge check (%s, %s, floating point): all %ld edges have length 1%s", path.c_str(), c.kind.c_str(),
            c.edges, missing.c_str());
    }
    if (c.coincident > 0)
        say("unit edge check: %ld pair%s of vertices sit%s at the same point; a find that contains both vertices of such a pair is marked unit=no",
            c.coincident, c.coincident == 1 ? "" : "s", c.coincident == 1 ? "s" : "");
}

// The unit mark of a vertex set: number of edges not of length 1 and of pairs at one point inside it (-1 unchecked).
long unit_flaws(const std::vector<int> &vertices, std::pair<int, int> *first = nullptr,
                double *first_length = nullptr) {
    if (!g_unit.checked)
        return -1;
    if (g_unit.bad.empty())
        return g_unit.complete ? 0 : -1;
    std::vector<int> sorted = vertices;
    if (!std::is_sorted(sorted.begin(), sorted.end()))
        std::sort(sorted.begin(), sorted.end());
    long flaws = 0;
    for (size_t i = 0; i < g_unit.bad.size(); i++) {
        const auto &e = g_unit.bad[i];
        if (std::binary_search(sorted.begin(), sorted.end(), e.first)
            && std::binary_search(sorted.begin(), sorted.end(), e.second)) {
            if (flaws == 0 && first)
                *first = e;
            if (flaws == 0 && first_length)
                *first_length = g_unit.bad_length[i];
            flaws++;
        }
    }
    if (flaws > 0)
        return flaws;
    return g_unit.complete ? 0 : -1;
}

std::string unit_mark(long flaws) {
    return flaws < 0 ? "unchecked" : flaws == 0 ? "yes" : "no:" + std::to_string(flaws);
}

std::string unit_status_line() {
    const UnitCheck &c = g_unit;
    if (!c.checked)
        return "not checked: " + c.why_not + "; finds are unit=unchecked";
    const long not_unit = c.edges - c.unit;
    std::string line = "checked (" + c.source + "): " + std::to_string(c.unit) + " of " + std::to_string(c.edges)
                       + " edges of length 1";
    if (not_unit)
        line += ", " + std::to_string(not_unit) + " not";
    if (c.coincident)
        line += ", " + std::to_string(c.coincident) + (c.coincident == 1 ? " pair" : " pairs") + " at one point";
    if (g_given_not_unit)
        line += "; given bases with unit=no: " + std::to_string(g_given_not_unit);
    line += "; finds marked unit=no in this run: " + std::to_string(g_finds_not_unit.load());
    return line;
}

// The same vertex set up to an automorphism of the universe gets the same number.
uint64_t canonical(const std::vector<int> &vertices) {
    // The first permutation is the identity. Stream the other images in
    // ascending order without sorting. Sparse sets still use the short list.
    thread_local std::vector<uint64_t> original, image;
    thread_local std::vector<int> list;
    original.assign(U.words, 0);
    bool sorted = true;
    int previous = -1;
    for (int v : vertices) {
        sorted &= v > previous;
        previous = v;
        original[v >> 6] |= 1ULL << (v & 63);
    }
    if (vertices.size() < 16 || vertices.size() * 4 < original.size() || !sorted) {
        // Also preserve multiplicities for non-set inputs.
        uint64_t best = ~0ULL;
        list.resize(vertices.size());
        for (const auto &g : U.group) {
            std::transform(vertices.begin(), vertices.end(), list.begin(), [&](int v) { return g[v]; });
            std::sort(list.begin(), list.end());
            best = std::min(best, hash_ints(list));
        }
        return best;
    }
    uint64_t best = hash_ints(vertices);
    for (size_t i = 1; i < U.group.size(); ++i) {
        image.assign(U.words, 0);
        for (int v : vertices) {
            const int u = U.group[i][v];
            image[u >> 6] |= 1ULL << (u & 63);
        }
        if (image == original)
            continue;
        uint64_t h = 1469598103934665603ULL;
        for (int w = 0; w < U.words; ++w)
            for (uint64_t bits = image[w]; bits; bits &= bits - 1)
                h = hash_vertex(h, 64 * w + std::countr_zero(bits));
        best = std::min(best, h);
    }
    return best;
}

// ---------------------------------------------------------------------------------------------------------------
// Induced graphs, the exact solver, the tabu search
// ---------------------------------------------------------------------------------------------------------------

struct Local {
    std::vector<int> vertex; // universe number of each local vertex
    std::vector<std::vector<int>> adj;
    std::vector<std::pair<int, int>> edges;
};

Local induce(const std::vector<int> &vertices) {
    thread_local std::vector<int> position;
    if (static_cast<int>(position.size()) != U.n)
        position.assign(U.n, -1);
    Local g;
    g.vertex = vertices;
    for (size_t i = 0; i < vertices.size(); i++)
        position[vertices[i]] = static_cast<int>(i);
    g.adj.assign(vertices.size(), {});
    for (size_t i = 0; i < vertices.size(); i++) {
        for (int w : U.adj[vertices[i]]) {
            const int j = position[w];
            if (j < 0)
                continue;
            g.adj[i].push_back(j);
            if (static_cast<int>(i) < j)
                g.edges.push_back({static_cast<int>(i), j});
        }
    }
    for (int v : vertices)
        position[v] = -1;
    return g;
}

size_t count_induced_edges(const std::vector<int> &vertices) {
    thread_local std::vector<char> mark;
    if (static_cast<int>(mark.size()) != U.n)
        mark.assign(U.n, 0);
    for (int v : vertices)
        mark[v] = 1;
    size_t twice = 0;
    for (int v : vertices)
        for (int w : U.adj[v])
            if (mark[w])
                twice++;
    for (int v : vertices)
        mark[v] = 0;
    return twice / 2;
}

bool proper(const Local &g, const std::vector<uint8_t> &colour, int k) {
    if (colour.size() != g.vertex.size())
        return false;
    for (uint8_t c : colour)
        if (c >= k)
            return false;
    for (const auto &e : g.edges)
        if (colour[e.first] == colour[e.second])
            return false;
    return true;
}

struct Verdict {
    int code = 0; // 10 colourable, 20 not colourable, 0 time limit
    std::vector<uint8_t> colour;
    unsigned long long nodes = 0;
    double seconds = 0;
};

int g_threads = 8;
bool g_threads_set = false;                   // true iff --threads= was explicitly given
double g_mid_limit = 40, g_long_limit = 1800; // copies of --mid and --hard for the solver statistics
bool g_orbit_sb = false;
int g_sym_mode = -1;                          // --sym / --no-sym: -1 = auto (on when U.k >= 5), 0 = off, 1 = on
uint64_t g_hybrid_nodes = 0;                  // --hybrid=N: opt-in DFS node budget before CDCL handoff (0 = off)
int g_tabu_threads = -1;                      // --solver-tabu=T: -1 = auto (1 if threads >= 4, else 0), 0 = disabled
double g_tabu_seconds = 0.0;                  // --solver-tabu-seconds=S: 0 = unlimited
int g_solver_rule =
    0; // --solver-rule=impact|domwdeg|degree|dynamic: 0 = impact (default), 1 = domwdeg, 2 = degree, 3 = dynamic
int g_quick_split =
    256; // --solver-split=N: pieces per thread of the cut made before the workers start, for calls under the quick limit

// Disable the shortest time limit for a stage if it rarely gives a decision.
long g_quick_calls = 0, g_quick_verdicts = 0;
uint64_t g_stage_id = 0, g_stage_counter = 0; // id of the stage running now (class listings are scoped to it)
bool g_quick_off = false;
uint64_t g_walker_seed = 0x1234567ULL;
unsigned long long g_exact_calls = 0;
double g_exact_seconds = 0;

void flush_file_to_disk(const std::string &path) {
    FILE *f = fopen(path.c_str(), "ab");
    if (f) {
        lan::sync_file(f);
        fclose(f);
    }
}

void save_before_long_call(double limit); // --durable (defined with the state file)

// A file named <out>/STOP, Ctrl-C or SIGTERM requests a stop.  The ticker thread sees the request within a
// quarter of a second and ends the solver call in flight as "no verdict"; the main thread then saves the state at its
// next quiet point and leaves.  Nothing is concluded from the call that was cut.
std::atomic<bool> g_stop_asked{false};
volatile std::sig_atomic_t g_stop_signal = 0;
std::mutex g_live_guard;
Shared *g_live_solver = nullptr; // the solver call in flight (behind g_live_guard)

void stop_signal(int) {
    if (g_stop_signal)
        _Exit(130); // a second signal: at once
    g_stop_signal = 1;
}

void ask_stop(const char *why) {
    if (g_stop_asked.exchange(true))
        return;
    say("stop requested (%s): the solver call in flight is ended without a verdict, the state is saved at the next quiet point",
        why);
    std::lock_guard<std::mutex> lock(g_live_guard);
    if (g_live_solver) {
        g_live_solver->timed_out = true;
        g_live_solver->stop = true;
    }
}

// FabSolver in-process: rule impact, pair rule, triangle pins (the triangle with the highest degree sum, as pick_pins.py),
// `seed` != 0 renumbers vertices and colours inside (another search tree for the second run), while keeping per-node colour
// order deterministic so repeated full searches visit the same nodes.
// For n > kMaxVertices or k > kMaxColours, dispatches transparently to fab_big::SearcherBig.
Verdict exact(const Local &local, int k, double time_limit, uint64_t seed) {
    save_before_long_call(time_limit);
    Verdict verdict;
    if (g_stop_asked.load())
        return verdict; // a stop was requested: no verdict, no work
    const int n = static_cast<int>(local.vertex.size());
    if (n > kBigMaxVertices || k > kBigMaxColours) {
        static std::atomic<bool> warned{false};
        if (!warned.exchange(true)) {
            say("note: graph (%d vertices, k=%d) exceeds solver limits (%d vertices, k=%d): left undecided", n, k,
                kBigMaxVertices, kBigMaxColours);
        }
        verdict.code = 0;
        return verdict;
    }
    if (local.edges.empty()) {
        verdict.code = 10;
        verdict.colour.assign(n, 0);
        return verdict;
    }
    Options options;
    options.colours = k;
    options.threads = std::max(1, g_threads); // A decision requires at least one worker.
    options.rule = g_solver_rule == 1   ? BranchRule::DomWdeg
                   : g_solver_rule == 2 ? BranchRule::Degree
                   : g_solver_rule == 3 ? BranchRule::Dynamic
                                        : BranchRule::Impact; // --solver-rule
    options.pairs = true;
    options.time_limit = time_limit;
    options.seed = 0; // Apply the relabelling below, without a second shuffle in the solver.
    options.quiet = true;
    options.sym = (g_sym_mode >= 0) ? (g_sym_mode != 0) : (U.k >= 5);
    options.hybrid_nodes = g_hybrid_nodes;
    options.tabu_threads = g_tabu_threads;
    options.tabu_seconds = g_tabu_seconds;

    // pins: the triangle of the input numbering whose three degrees add up highest (ties: smallest triple)
    int pin[3] = {-1, -1, -1};
    {
        long best = -1;
        std::vector<int> local_degree(n);
        for (int v = 0; v < n; v++)
            local_degree[v] = static_cast<int>(local.adj[v].size());
        std::vector<char> mark(n, 0);
        for (int a = 0; a < n; a++) {
            for (int b : local.adj[a])
                mark[b] = 1;
            for (int b : local.adj[a])
                if (b > a)
                    for (int c : local.adj[b])
                        if (c > b && mark[c]) {
                            const long sum = local_degree[a] + local_degree[b] + local_degree[c];
                            if (sum > best) {
                                best = sum;
                                pin[0] = a;
                                pin[1] = b;
                                pin[2] = c;
                            }
                        }
            for (int b : local.adj[a])
                mark[b] = 0;
        }
    }
    std::vector<int> colour_in(k), colour_out(k);
    for (int c = 0; c < k; c++)
        colour_in[c] = c;
    if (seed != 0) {
        SplitMix64 random{seed ^ 0x5EEDC0105EEDC010ULL};
        colour_in = random_order(k, random);
    }
    for (int c = 0; c < k; c++)
        colour_out[colour_in[c]] = c;

    {
        std::lock_guard<std::mutex> lock(P.guard);
        P.solver_start = elapsed_now();
        P.solver_limit = time_limit;
        P.solver_vertices = n;
    }
    Shared shared;
    shared.start = std::chrono::steady_clock::now();
    shared.time_limit = time_limit;

    struct LiveSolver { // lets ask_stop() end this call; cleared on every way out

        explicit LiveSolver(Shared *s) {
            std::lock_guard<std::mutex> lock(g_live_guard);
            g_live_solver = s;
            if (g_stop_asked.load()) {
                s->timed_out = true;
                s->stop = true;
            }
        }

        ~LiveSolver() {
            std::lock_guard<std::mutex> lock(g_live_guard);
            g_live_solver = nullptr;
        }
    } live_solver(&shared);

    auto finish = [&]() {
        g_exact_calls++;
        g_exact_seconds += verdict.seconds;
        {
            std::lock_guard<std::mutex> lock(P.guard);
            P.solver_start = -1;
            if (verdict.code != 0) { // a verdict: remember what such a call costs, for the estimates
                if (time_limit >= g_long_limit) {
                    P.long_calls++;
                    P.long_seconds += verdict.seconds;
                } else if (time_limit >= g_mid_limit) {
                    P.mid_calls++;
                    P.mid_seconds += verdict.seconds;
                }
            }
        }
        return std::move(verdict);
    };
    if (g_orbit_sb && seed == 0) {
        sc::RunConfig cfg;
        cfg.k = k;
        cfg.sym = true;
        cfg.orbit_sb = true;
        cfg.threads = options.threads;
        cfg.time_limit = time_limit;
        cfg.stop_flag = &shared.stop;
        const auto result = sc::run_solver(fab_bridge::build_sc_graph(n, local.edges), cfg);
        verdict.seconds = shared.seconds();
        verdict.nodes = result.st.decisions + result.dfs_nodes;
        if (result.status == 10) {
            verdict.colour.assign(result.colouring.begin(), result.colouring.end());
            if (!proper(local, verdict.colour, k)) {
                say("Invalid colouring returned by the orbit search");
                _Exit(3);
            }
            verdict.code = 10;
        } else if (result.status == 20 && !g_stop_asked.load()) {
            verdict.code = 20;
        }
        say("ORBIT-SB clauses=%d status=%d", result.orbit_breaks, verdict.code);
        return finish();
    }

    const int standalone_tabu_req = (options.hybrid_nodes == 0)
                                        ? std::min(effective_tabu_threads(options, n), std::max(0, options.threads - 1))
                                        : 0;
    Options dfs_opts = options;
    if (standalone_tabu_req > 0) {
        dfs_opts.threads = std::max(1, options.threads - standalone_tabu_req);
        dfs_opts.tabu_threads = 0;
    }
    const int split_thr = (standalone_tabu_req > 0 && options.tabu_seconds > 0.0 && dfs_opts.threads == 1)
                              ? options.threads
                              : dfs_opts.threads;
    // The cut costs one node per piece on this thread before any worker starts, on every call.  The work-stealing
    // pool shares the tree by itself, so a call under the quick limit (most of them are easy) gets a small cut.
    const bool stealing_pool = dfs_opts.threads > 1 && options.hybrid_nodes == 0;
    const size_t pieces_per_thread =
        (stealing_pool && time_limit < g_mid_limit) ? static_cast<size_t>(g_quick_split) : 256;
    size_t wanted = split_thr > 1 ? pieces_per_thread * split_thr : 1;
    bool use_racing = false;
#ifdef FABSOLVER_HYBRID
    if (options.threads >= 2 && options.hybrid_nodes > 0) {
        int cl = 0, tl = 0, dl = 1;
        hybrid_lane_counts(options, cl, tl, dl);
        const int eff_dl = dl + ((options.tabu_seconds > 0.0) ? tl : 0);
        wanted = (cl == 0 && eff_dl == 1) ? 1 : static_cast<size_t>(256) * eff_dl;
        use_racing = true;
    }
#endif
    const double tabu_cap =
        (options.tabu_seconds > 0.0) ? std::min(shared.time_limit, options.tabu_seconds) : shared.time_limit;
    uint64_t split_nodes = 0;
    bool colourable = false;
    bool root_consistent = true;
    std::vector<int> internal_of;

    if (n <= kMaxVertices && k <= kMaxColours) {
        Graph graph;
        build_small_graph(n, local.edges, graph, seed);
        internal_of = graph.internal_of;
        std::unique_ptr<Searcher> root(new Searcher(graph, options, shared));
        bool consistent = true;
        if (pin[0] >= 0 && k >= 3) {
            for (int i = 0; i < 3; i++) {
                const int vertex = graph.internal_of.empty() ? pin[i] : graph.internal_of[pin[i]];
                const ColourSet bit = static_cast<ColourSet>(1u << colour_in[i]);
                if (!root->restrict_and_propagate(vertex, static_cast<ColourSet>(root->possible(vertex) & bit)))
                    consistent = false;
            }
        }
        if (consistent)
            consistent = root->propagate_all_singles();
        root_consistent = consistent;
        root->forget_undo_history();
        std::vector<std::vector<ColourSet>> open;
        std::vector<ColourSet> root_state;
        if (consistent) {
            root_state = root->snapshot();
            open.push_back(root_state);
        }
        TabuHandoff handoff;
        std::vector<std::thread> tabu_pool;
        const int run_tabu = (consistent && root->choose_vertex() >= 0) ? standalone_tabu_req : 0;
        for (int t = 0; t < run_tabu; t++) {
            const uint64_t tseed = seed ^ (static_cast<uint64_t>(t + 1) * 0x9E3779B97F4A7C15ULL);
            tabu_pool.emplace_back([&, tseed]() {
                run_tabu_racer(graph.vertex_count, options.colours, graph.edges, root_state, shared, tseed, tabu_cap,
                               true, nullptr);
                if (options.tabu_seconds <= 0.0 || shared.stop.load(std::memory_order_acquire))
                    return;
                {
                    std::unique_lock<std::mutex> lock(handoff.mu);
                    handoff.cv.wait(lock, [&]() {
                        return handoff.ready || shared.stop.load(std::memory_order_acquire);
                    });
                    if (!handoff.join_dfs || shared.stop.load(std::memory_order_acquire))
                        return;
                    handoff.in_dfs++;
                    handoff.transitioned++;
                }
                std::unique_ptr<Searcher> searcher(new Searcher(graph, dfs_opts, shared));
                const bool use_sym = dfs_opts.sym;
                const auto &hjobs = *handoff.jobs;
                const auto *horder = handoff.order;
                for (;;) {
                    const size_t turn = handoff.next_job->fetch_add(1);
                    if (turn >= hjobs.size())
                        break;
                    if (shared.stop.load(std::memory_order_acquire)) {
                        shared.dfs_aborted.store(true, std::memory_order_release);
                        break;
                    }
                    const size_t job = horder ? (*horder)[turn] : turn;
                    searcher->load(hjobs[job]);
                    const bool found = use_sym ? searcher->solve_sym(false) : searcher->solve();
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
                    std::lock_guard<std::mutex> lock(handoff.mu);
                    handoff.in_dfs--;
                }
                handoff.cv.notify_all();
            });
        }
        colourable = split_tree(*root, wanted, open, split_nodes, shared);
        if (consistent && !colourable && open.empty() && !shared.dfs_aborted.load(std::memory_order_acquire)
            && !shared.timed_out.load(std::memory_order_acquire)) {
            shared.closed_all_jobs.store(true, std::memory_order_release);
        }
        if (!colourable && !open.empty() && !shared.stop.load(std::memory_order_acquire)) {
#ifdef FABSOLVER_HYBRID
            if (use_racing)
                run_workers_hybrid_racing(graph, options, shared, root_state, open);
            else if (options.hybrid_nodes > 0)
                run_workers_hybrid(graph, options, shared, root_state, open);
            else
#elif defined(FABSOLVER_V7_BRIDGE)
            if (options.hybrid_nodes > 0) {
                const auto raw_graph = fab_bridge::build_sc_graph(n, local.edges);
                run_workers_v7_inprocess_hybrid(graph, raw_graph, {}, colour_in, colour_out, {},
                                                options, shared, open);
            } else
#endif
                // DFS workers share open subproblems.
                if (dfs_opts.threads > 1) {
                    {
                        std::lock_guard<std::mutex> lock(handoff.mu);
                        handoff.ready = true;
                        handoff.join_dfs = false;
                    }
                    handoff.cv.notify_all();
                    run_workers_stealing(graph, dfs_opts, shared, open);
                } else {
                    run_workers(graph, dfs_opts, shared, open, (run_tabu > 0) ? &handoff : nullptr);
                }
        } else if (!colourable && !open.empty() && shared.stop.load(std::memory_order_acquire)) {
            shared.dfs_aborted.store(true, std::memory_order_release);
        }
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
        if (check_tabu_dfs_contradiction(consistent, shared)) {
            fflush(nullptr);
            _Exit(3);
        }
        colourable = colourable || shared.found;
    } else {
        // The wider representation supports up to 2^24 vertices and eight colours.
        fab_big::BigGraph big_graph;
        fab_big::build_big_graph(n, local.edges, big_graph, seed);
        internal_of = big_graph.internal_of;
        std::unique_ptr<fab_big::SearcherBig> root(new fab_big::SearcherBig(big_graph, options, shared));
        bool consistent = true;
        if (pin[0] >= 0 && k >= 3) {
            for (int i = 0; i < 3; i++) {
                const int vertex = big_graph.internal_of.empty() ? pin[i] : big_graph.internal_of[pin[i]];
                const ColourSet bit = static_cast<ColourSet>(1u << colour_in[i]);
                if (!root->restrict_and_propagate(vertex, static_cast<ColourSet>(root->possible(vertex) & bit)))
                    consistent = false;
            }
        }
        if (consistent)
            consistent = root->propagate_all_singles();
        root_consistent = consistent;
        root->forget_undo_history();
        std::vector<std::vector<ColourSet>> open;
        std::vector<ColourSet> root_state;
        if (consistent) {
            root_state = root->snapshot();
            open.push_back(root_state);
        }
        const size_t memory_cap = std::max<size_t>(dfs_opts.threads, (static_cast<size_t>(2) << 30) / std::max(1, n));
        if (wanted > memory_cap)
            wanted = memory_cap;
        TabuHandoff handoff;
        std::vector<std::thread> tabu_pool;
        const int run_tabu = (consistent && root->choose_vertex() >= 0) ? standalone_tabu_req : 0;
        for (int t = 0; t < run_tabu; t++) {
            const uint64_t tseed = seed ^ (static_cast<uint64_t>(t + 1) * 0x9E3779B97F4A7C15ULL);
            tabu_pool.emplace_back([&, tseed]() {
                run_tabu_racer(big_graph.vertex_count, options.colours, big_graph.edges, root_state, shared, tseed,
                               tabu_cap, true, nullptr);
                if (options.tabu_seconds <= 0.0 || shared.stop.load(std::memory_order_acquire))
                    return;
                {
                    std::unique_lock<std::mutex> lock(handoff.mu);
                    handoff.cv.wait(lock, [&]() {
                        return handoff.ready || shared.stop.load(std::memory_order_acquire);
                    });
                    if (!handoff.join_dfs || shared.stop.load(std::memory_order_acquire))
                        return;
                    handoff.in_dfs++;
                    handoff.transitioned++;
                }
                std::unique_ptr<fab_big::SearcherBig> searcher(new fab_big::SearcherBig(big_graph, dfs_opts, shared));
                const auto &hjobs = *handoff.jobs;
                for (;;) {
                    const size_t job = handoff.next_job->fetch_add(1);
                    if (job >= hjobs.size())
                        break;
                    if (shared.stop.load(std::memory_order_acquire)) {
                        shared.dfs_aborted.store(true, std::memory_order_release);
                        break;
                    }
                    searcher->load(hjobs[job]);
                    const bool found = searcher->solve();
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
                    std::lock_guard<std::mutex> lock(handoff.mu);
                    handoff.in_dfs--;
                }
                handoff.cv.notify_all();
            });
        }
        colourable = fab_big::split_tree_big(*root, wanted, open, split_nodes, shared);
        if (consistent && !colourable && open.empty() && !shared.dfs_aborted.load(std::memory_order_acquire)
            && !shared.timed_out.load(std::memory_order_acquire)) {
            shared.closed_all_jobs.store(true, std::memory_order_release);
        }
        if (!colourable && !open.empty() && !shared.stop.load(std::memory_order_acquire)) {
#ifdef FABSOLVER_HYBRID
            if (use_racing)
                fab_big::run_workers_big_hybrid_racing(big_graph, options, shared, root_state, open);
            else if (options.hybrid_nodes > 0)
                fab_big::run_workers_big_hybrid(big_graph, options, shared, root_state, open);
            else
#elif defined(FABSOLVER_V7_BRIDGE)
            if (options.hybrid_nodes > 0) {
                const auto raw_graph = fab_bridge::build_sc_graph(n, local.edges);
                run_workers_v7_inprocess_hybrid(big_graph, raw_graph, {}, colour_in, colour_out, {},
                                                options, shared, open);
            } else
#endif
            {
                const bool use_steal = dfs_opts.threads > 1;
                if (use_steal) {
                    {
                        std::lock_guard<std::mutex> lock(handoff.mu);
                        handoff.ready = true;
                        handoff.join_dfs = false;
                    }
                    handoff.cv.notify_all();
                }
                fab_big::run_workers_big(big_graph, dfs_opts, shared, open, use_steal,
                                         (run_tabu > 0 && !use_steal) ? &handoff : nullptr);
            }
        } else if (!colourable && !open.empty() && shared.stop.load(std::memory_order_acquire)) {
            shared.dfs_aborted.store(true, std::memory_order_release);
        }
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
        if (check_tabu_dfs_contradiction(consistent, shared)) {
            fflush(nullptr);
            _Exit(3);
        }
        colourable = colourable || shared.found;
    }
    (void)use_racing;

    verdict.seconds = shared.seconds();
    verdict.nodes = shared.nodes.load() + split_nodes;
    if (options.hybrid_nodes > 0 && shared.hybrid_handoffs.load() > 0)
        say("HYBRID budget=%llu cdcl_calls=%llu", static_cast<unsigned long long>(options.hybrid_nodes),
            static_cast<unsigned long long>(shared.hybrid_handoffs.load()));
    if (colourable) {
        verdict.colour.resize(n);
        for (int v = 0; v < n; v++) {
            const int inside = internal_of.empty() ? v : internal_of[v];
            const ColourSet cs = shared.colouring[inside];
            if (!is_single(cs)) {
                say("SOLVER COLOURING NON-SINGLETON: stopping");
                fflush(nullptr);
                _Exit(3);
            }
            verdict.colour[v] = static_cast<uint8_t>(colour_out[lowest_bit_position(cs)]);
        }
        if (!proper(local, verdict.colour, k)) {
            say("SOLVER COLOURING FAILED THE EDGE CHECK: stopping");
            fflush(nullptr);
            _Exit(3);
        }
        verdict.code = 10;
    } else {
        bool proved_unsat = !root_consistent || shared.closed_all_jobs.load(std::memory_order_acquire);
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
                "note: fabgen exact() stopped before closing all subproblems (dfs_aborted=%d closed_all_jobs=%d); reporting TIMEOUT (fail-closed)\n",
                dfs_aborted_flag ? 1 : 0, shared.closed_all_jobs.load(std::memory_order_acquire) ? 1 : 0);
        }
        verdict.code = (timed_out_flag || fail_closed) ? 0 : 20;
    }
    return finish();
}

// Tabu search for a proper k-colouring.  colour: start values (255 = choose here); on success the colouring.
// `stop` (optional): another walker found a colouring; give up early.
bool tabu(const std::vector<std::vector<int>> &adj, int k, std::vector<uint8_t> &colour, long long max_iterations,
          Rng &rng, const std::atomic<bool> *stop = nullptr) {
    const int n = static_cast<int>(adj.size());
    std::vector<int> gamma(static_cast<size_t>(n) * k, 0);
    for (int v = 0; v < n; v++) {
        if (colour[v] != 255)
            continue;
        int count[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int w : adj[v])
            if (colour[w] != 255)
                count[colour[w]]++;
        int best = 0, ties = 1;
        for (int c = 1; c < k; c++) {
            if (count[c] < count[best]) {
                best = c;
                ties = 1;
            } else if (count[c] == count[best] && rng.below(++ties) == 0)
                best = c;
        }
        colour[v] = static_cast<uint8_t>(best);
    }
    for (int v = 0; v < n; v++)
        for (int w : adj[v])
            gamma[static_cast<size_t>(v) * k + colour[w]]++;
    std::vector<int> list, position(n, -1);
    long total = 0;
    for (int v = 0; v < n; v++) {
        const int c = gamma[static_cast<size_t>(v) * k + colour[v]];
        if (c > 0) {
            position[v] = static_cast<int>(list.size());
            list.push_back(v);
        }
        total += c;
    }
    total /= 2;
    if (total == 0)
        return true;
    std::vector<long long> tabu_until(static_cast<size_t>(n) * k, 0);
    long best_total = total;
    auto fix = [&](int v) {
        const bool in = gamma[static_cast<size_t>(v) * k + colour[v]] > 0;
        if (in && position[v] < 0) {
            position[v] = static_cast<int>(list.size());
            list.push_back(v);
        } else if (!in && position[v] >= 0) {
            const int p = position[v], last = list.back();
            list[p] = last;
            position[last] = p;
            list.pop_back();
            position[v] = -1;
        }
    };
    for (long long it = 1; it <= max_iterations; it++) {
        if (stop && (it & 1023) == 0 && stop->load(std::memory_order_relaxed))
            return false;
        int move_v = -1, move_c = -1, move_d = 1 << 30, ties = 0;
        for (int v : list) {
            const size_t row = static_cast<size_t>(v) * k;
            const int current = gamma[row + colour[v]];
            for (int c = 0; c < k; c++) {
                if (c == colour[v])
                    continue;
                const int d = gamma[row + c] - current;
                if (tabu_until[row + c] > it && !(total + d < best_total))
                    continue;
                if (d < move_d) {
                    move_d = d;
                    move_v = v;
                    move_c = c;
                    ties = 1;
                } else if (d == move_d && rng.below(++ties) == 0) {
                    move_v = v;
                    move_c = c;
                }
            }
        }
        if (move_v < 0) {
            move_v = list[rng.below(static_cast<int>(list.size()))];
            do
                move_c = rng.below(k);
            while (move_c == colour[move_v]);
            move_d = gamma[static_cast<size_t>(move_v) * k + move_c]
                     - gamma[static_cast<size_t>(move_v) * k + colour[move_v]];
        }
        const int old = colour[move_v];
        const long long tenure = 7 + rng.below(10) + static_cast<long long>(0.6 * static_cast<double>(list.size()));
        for (int w : adj[move_v]) {
            gamma[static_cast<size_t>(w) * k + old]--;
            gamma[static_cast<size_t>(w) * k + move_c]++;
        }
        colour[move_v] = static_cast<uint8_t>(move_c);
        total += move_d;
        tabu_until[static_cast<size_t>(move_v) * k + old] = it + tenure;
        fix(move_v);
        for (int w : adj[move_v])
            fix(w);
        if (total < best_total)
            best_total = total;
        if (total == 0)
            return true;
    }
    return false;
}

// Each thread restarts after each slice. A value of 255 leaves the color to the walker.
bool walkers(const Local &g, int k, const std::vector<std::vector<uint8_t>> &starts, long long moves,
             std::vector<uint8_t> &result) {
    std::atomic<bool> found{false};
    std::mutex guard;
    const int thread_count = std::max(1, g_threads);
    std::vector<uint64_t> seeds(thread_count);
    for (auto &s : seeds)
        s = g_walker_seed += 0x9E3779B97F4A7C15ULL;
    const long long slice = 60000;
    auto worker = [&](int t) {
        Rng rng{seeds[t]};
        for (long long left = moves; left > 0 && !found.load(); left -= slice) {
            std::vector<uint8_t> colour(g.vertex.size(), 255);
            if (!starts.empty() && rng.below(8) != 0) {
                colour = starts[rng.below(static_cast<int>(starts.size()))];
                const int forget = rng.below(1 + static_cast<int>(colour.size()) / 40);
                for (int i = 0; i < forget; i++)
                    colour[rng.below(static_cast<int>(colour.size()))] = 255;
            }
            if (tabu(g.adj, k, colour, std::min(slice, left), rng, &found)) {
                std::lock_guard<std::mutex> lock(guard);
                if (!found.load()) {
                    result = colour;
                    found = true;
                }
                return;
            }
        }
    };
    const double began = elapsed_now();
    std::vector<std::thread> pool;
    for (int t = 0; t < thread_count; t++)
        pool.emplace_back(worker, t);
    for (auto &thread : pool)
        thread.join();
    {
        std::lock_guard<std::mutex> lock(P.guard);
        P.walker_calls++;
        P.walker_seconds += elapsed_now() - began;
    }
    return found.load() && proper(g, result, k);
}

// ---------------------------------------------------------------------------------------------------------------
// Settings
// ---------------------------------------------------------------------------------------------------------------

struct Settings {
    std::string out = "fabgen_out";
    double quick = 4, mid = 40, hard = 1800;
    long long tabu_iterations = 200000; // one short probe (the learning stage of the site pairs)
    long long walk = 2000000;           // moves per thread for the walkers on a hole or a candidate
    double memory_mb = 8000;            // --memory-mb: upper limit for one filter table
    double heartbeat = 30;              // --heartbeat: seconds between rewrites of status.txt
    double log_every = 900;             // --log-every: seconds between "progress:" lines in the log (0 = none)
    double save_every = 300;            // --save-every: seconds between writes of state.fgs inside a stage
    long stop_after = 0;                // --stop-after=N: a test aid; the process ends abruptly at its N-th quiet point
    bool orbit_mode = false;            // --orbit-mode: bases that are unions of orbits get the orbit stages first
    bool orbit_only = false;            // --orbit-only: symmetric bases skip the point stages
    // Checkpoints record stage positions. Append moves to preserve the earlier indices.
    std::vector<std::pair<int, int>> orbit_moves{{2, 1}, {1, 1}, {3, 2}, {2, 2},
                                                 {3, 1}, {4, 2}, {4, 3}, {3, 3}}; // --orbit-moves=2/1,1/1,...
    int max_ohset =
        40; // orbit moves: incoming orbit sets with more unsettled base orbits than this are counted, not enumerated
    bool lean = false; // --lean: graphs and conclusions only (no stored colourings in the state file, no .bak copy)
    bool solve_only =
        false; // --solve-only: exact verdict for every given base (walkers, solver, second run), nothing else
    bool defer_long =
        false; // --defer-long: candidates for the long limit wait in a queue of their own (and in <out>/hard/)
    bool frontier_files =
        false; // --frontier-files: candidates the run solves itself under the long limit are written to <out>/hard/ too
    std::string priority = "inherit"; // --priority=inherit|belownormal|normal
    double defer_wait =
        3600; // --defer-wait: seconds a deferred candidate waits for an outside verdict before the run takes it itself
    int rows_wanted = 10;
    uint64_t seed = 1;
    bool plus = false, do21 = true, do32 = true, do22 = true;
    bool orbit_descent = false, from_universe = false; // --orbit-descent, --from-universe
    int descents = 0;                                  // --descents=N: N point descents in random orders
    int max_finds = 1000000;
    int max_hset =
        60; // 3 out / 2 in: a site pair with more unresolved holes than this is taken in the 2 / 2 stage only
    std::string only;
    std::string gpu_mode = "auto"; // --gpu=auto|on|off: the GPU colouring screen
    std::string gpu_tool;          // --gpu-tool=<path to gpu_colour or mtl_colour> (default: looked for beside fabgen)
    std::string gpu_args;   // --gpu-args="...": extra options for the tool (tests: "--cpu" runs gpu_colour's CPU twin)
    double gpu_seconds = 6; // --gpu-seconds: budget of one GPU call (it stops at the first verified colouring)
    // Bound each GPU call, its duty cycle and the number of failed attempts.
    double gpu_call_cap =
        0; // --gpu-call-cap: wall-clock cap of one call; the tool is ended beyond it (0 = --gpu-seconds + 20)
    double gpu_duty = 0.6; // --gpu-duty: at most this fraction of wall time computing on average (rests between calls)
    int gpu_max_temp =
        85; // --gpu-max-temp: degrees C (nvidia-smi); above it the GPU rests until 5 degrees below (0 = no check)
    int gpu_max_failures =
        5; // --gpu-max-failures: failed calls (tool error, cap reached, wrong colouring) before the screen is switched off
    int gpu_device = 0; // --gpu-device: CUDA device number (gpu_colour --device, nvidia-smi -i)
    bool test_gpu_first =
        false; // --test-gpu-first: a test aid: candidates skip the walkers and the quick limit, and the
               // middle limit waits for the GPU's answer first (so tiny test graphs reach the GPU path)
    // Optional randomized local exchanges after the regular stages.
    double chaos = 0;  // --chaos=SECONDS: budget of the chaos stage of each such base (0 = off)
    int chaos_max = 7; // --chaos-max=R: point moves "R in, R+1 out" with R drawn from 1..R
    int chaos_min = 1; // --chaos-min=R: smallest R of a chaos point move
    int chaos_max_orbits = 3; // --chaos-max-orbits=R: orbit moves "R orbits in, R+1 out" with R from 1..R
    int chaos_radius = 2;     // --chaos-radius=D: the vertices that leave lie within distance D of a random centre
    bool durable = false; // --durable: state, found.tsv and find files forced to disk; a save before long solver calls
    bool skip_tried =
        false; // --skip-tried: candidates and holes without a verdict under a limit are not given that limit again (tried.tsv)
    double durable_gap =
        60;            // --durable-gap=SECONDS: such a save when the last one is older and the call may take as long
    int sym_mode = -1; // --sym / --no-sym: -1 = auto (on when U.k >= 5), 0 = off, 1 = on
    uint64_t hybrid_nodes = 0; // --hybrid=N: opt-in DFS node budget before incremental CDCL handoff (0 = off)
    int tabu_threads = -1;     // --solver-tabu=T: -1 = auto (1 if threads >= 4, else 0), 0 = disabled
    double tabu_seconds = 0.0; // --solver-tabu-seconds=S: 0 = unlimited
    int solver_rule =
        0; // --solver-rule=impact|domwdeg|degree|dynamic: the branching rule of exact(); 0 = impact
    bool solver_first =
        false; // --solver-first: bank holes and quick-limit candidates go to the solver before the walkers
    bool one_one =
        false;         // --one-one: the 2 out / 1 in stage also tries "1 out, 1 in" (a graph of the same size)
    long plus_cap = 0; // --plus-cap=K: the "1 out / 2 in" stage of a base ends after K finds (0 = no cap)
    int share_i = 0,
        share_n =
            1; // --share=I/N: of the given bases (in file order) only those with index % N == I are worked here
    bool emit_lrat =
        false; // --emit-lrat (v5): emit and self-check <name>.cnf + <name>.lrat on every NOT_COLOURABLE find
    bool compact_lrat = false; // --compact-lrat (v5): compact emitted .lrat via sibling lrat_compact --verify
    bool use_cnc = false;      // --cnc (v5): use Lookahead Cube-and-Conquer for --emit-lrat proofs
    bool orbit_sb = false;     // --orbit-sb (v5): enable pin-aware orbit symmetry breaking
    bool bridges =
        false; // --bridges (v5): synthesize deg_B=3 forced-clash bridges & pure-triangle sites via sc::detect_bridges
    bool kempe_bank =
        false; // --kempe-bank (v5): enrich B-h row banks with connected (a,b)-Kempe component interchanges
    bool word_oracle = false;     // --word-oracle[=<bank>] (v5): bit-parallel AVX2/NEON incompatible-word pre-screener
    std::string word_oracle_file; // optional external word bank file for --word-oracle=<path>
};

Settings S;
Rng g_rng{12345};
std::string g_self_exe;
#ifdef FABSOLVER_V7_BRIDGE
sc::WordBank g_word_bank;
std::vector<int> g_word_bank_vertices;
bool g_word_bank_loaded = false;
uint64_t g_oracle_pruned = 0;
#endif

// Progress reporting. A timer updates status.txt while the solver is running.
// Keep periodic measurements separate from the per-stage summary in the log.

std::string span(double seconds) {
    char text[32];
    if (seconds < 0)
        seconds = 0;
    if (seconds < 90)
        snprintf(text, sizeof text, "%.0f s", seconds);
    else if (seconds < 5400)
        snprintf(text, sizeof text, "%.0f min", seconds / 60);
    else
        snprintf(text, sizeof text, "%.1f h", seconds / 3600);
    return text;
}

struct StageLabels {
    const char *a, *b, *c;
};

const StageLabels kCandidateLabels{"open after the bank", "coloured", "hard (to a later limit)"};
const StageLabels kDescentLabels{"groups removed", "needed", "set aside"};
const StageLabels kBankLabels{"rows by the walkers", "rows by the solver", "holes to the long limit"};
StageLabels g_labels = kCandidateLabels;
long g_finds_shown = 0, g_finds_earlier_shown = 0;
int g_resumes_shown = 0;

void stage_begin(const std::string &base, const char *stage, long total, const char *unit,
                 const StageLabels &labels = kCandidateLabels) {
    std::lock_guard<std::mutex> lock(P.guard);
    P.base = base;
    P.stage = stage;
    P.unit = unit;
    P.total = total;
    P.done = 0;
    P.open = P.coloured = P.hard = 0;
    P.tier.clear();
    P.hard_done = P.hard_total = 0;
    P.stage_start = elapsed_now();
    g_labels = labels;
    g_quick_calls = g_quick_verdicts = 0;
    g_stage_id = ++g_stage_counter;
    g_quick_off = false;
}

void stage_at(long done, long a = -1, long b = -1, long c = -1) {
    std::lock_guard<std::mutex> lock(P.guard);
    P.done = done;
    if (a >= 0)
        P.open = a;
    if (b >= 0)
        P.coloured = b;
    if (c >= 0)
        P.hard = c;
}

void hard_begin(const char *tier, long total) {
    std::lock_guard<std::mutex> lock(P.guard);
    P.tier = tier;
    P.hard_total = total;
    P.hard_done = 0;
}

void hard_step() {
    std::lock_guard<std::mutex> lock(P.guard);
    P.hard_done++;
}

void stage_end() {
    std::lock_guard<std::mutex> lock(P.guard);
    auto &entry = P.stage_seconds[P.stage];
    entry.first++;
    entry.second += elapsed_now() - P.stage_start;
    P.tier.clear();
}

struct
    StageScope { // a stage has several ways out (a find one vertex below returns at once): the end is recorded in any case

    StageScope(const std::string &base, const char *stage, long total, const char *unit,
               const StageLabels &labels = kCandidateLabels) {
        stage_begin(base, stage, total, unit, labels);
    }

    ~StageScope() {
        stage_end();
    }
};

// probe_child may start a nested search while a stage is running.
// Restore the outer stage's progress and quick-limit counters on return.
struct ProgressSave {
    std::string base, stage, unit, tier;
    long total, done, open, coloured, hard, hard_done, hard_total, quick_calls, quick_verdicts;
    uint64_t stage_id;
    double stage_start;
    bool quick_off;
    StageLabels labels;

    ProgressSave() {
        std::lock_guard<std::mutex> lock(P.guard);
        base = P.base;
        stage = P.stage;
        unit = P.unit;
        tier = P.tier;
        total = P.total;
        done = P.done;
        open = P.open;
        coloured = P.coloured;
        hard = P.hard;
        hard_done = P.hard_done;
        hard_total = P.hard_total;
        stage_start = P.stage_start;
        labels = g_labels;
        quick_calls = g_quick_calls;
        quick_verdicts = g_quick_verdicts;
        quick_off = g_quick_off;
        stage_id = g_stage_id;
    }

    ~ProgressSave() {
        std::lock_guard<std::mutex> lock(P.guard);
        P.base = base;
        P.stage = stage;
        P.unit = unit;
        P.tier = tier;
        P.total = total;
        P.done = done;
        P.open = open;
        P.coloured = coloured;
        P.hard = hard;
        P.hard_done = hard_done;
        P.hard_total = hard_total;
        P.stage_start = stage_start;
        g_labels = labels;
        g_quick_calls = quick_calls;
        g_quick_verdicts = quick_verdicts;
        g_quick_off = quick_off;
        g_stage_id = stage_id;
    }
};

// The status text; *line gets the compact one-line form for the log.
std::string status_text(std::string *line) {
    std::lock_guard<std::mutex> lock(P.guard);
    const double now = elapsed_now();
    char buffer[1024];
    time_t wall = time(nullptr);
    struct tm local;
#ifdef _WIN32
    localtime_s(&local, &wall);
#else
    localtime_r(&wall, &local);
#endif
    char stamp[16];
    strftime(stamp, sizeof stamp, "%H:%M:%S", &local);
    std::string out = std::string("fabgen status at ") + stamp + ", running " + span(now) + "\n";
    out += "base      " + (P.base.empty() ? std::string("-") : P.base) + "\n";
    const double percent = P.total > 0 ? 100.0 * static_cast<double>(P.done) / static_cast<double>(P.total) : 0;
    snprintf(buffer, sizeof buffer, "stage     %s: %ld of %ld %s (%.0f %%), running %s\n",
             P.stage.empty() ? "-" : P.stage.c_str(), P.done, P.total, P.unit.c_str(), percent,
             span(now - P.stage_start).c_str());
    out += buffer;
    snprintf(buffer, sizeof buffer, "counts    %s %ld, %s %ld, %s %ld\n", g_labels.a, P.open, g_labels.b, P.coloured,
             g_labels.c, P.hard);
    out += buffer;
    const double in_call = P.solver_start >= 0 ? now - P.solver_start : 0;
    if (!P.tier.empty()) {
        snprintf(buffer, sizeof buffer, "hard list %s: %ld of %ld decided\n", P.tier.c_str(), P.hard_done,
                 P.hard_total);
        out += buffer;
    }
    if (P.solver_start >= 0) {
        snprintf(buffer, sizeof buffer, "solver    a call is running%s: %d vertices, %s of at most %s\n",
                 P.solver_what.empty() ? "" : (" (" + P.solver_what + ")").c_str(), P.solver_vertices,
                 span(in_call).c_str(), span(P.solver_limit).c_str());
        out += buffer;
    }
    const double mean_long = P.long_calls ? P.long_seconds / static_cast<double>(P.long_calls) : g_long_limit / 4;
    const double mean_mid = P.mid_calls ? P.mid_seconds / static_cast<double>(P.mid_calls) : g_mid_limit / 2;
    std::string estimate = "no estimate yet", brief = "no estimate yet";
    if (!P.tier.empty() && P.hard_total > 0) {
        const bool long_tier = P.tier == "long limit";
        const double cap = long_tier ? g_long_limit : g_mid_limit, mean = long_tier ? mean_long : mean_mid;
        const long left = P.hard_total - P.hard_done;
        const double expected = std::max(0.0, static_cast<double>(left) * mean - std::min(in_call, mean));
        const double upper = std::max(0.0, static_cast<double>(left) * cap - in_call);
        brief = "about " + span(expected) + " left on this list (at most " + span(upper) + ")";
        estimate = brief + "; mean per decided call under this limit: " + span(mean)
                   + ((long_tier ? P.long_calls : P.mid_calls) ? " (measured)" : " (not measured yet: a guess)");
    } else if (P.total > 0 && P.done > 0 && P.done <= P.total) {
        const double expected =
            (now - P.stage_start) * static_cast<double>(P.total - P.done) / static_cast<double>(P.done);
        brief = "about " + span(expected) + " left in this pass";
        estimate = brief;
        if (P.hard > 0 && g_labels.a == kCandidateLabels.a) {
            estimate += "; then " + std::to_string(P.hard) + " hard candidates: at most "
                        + span(static_cast<double>(P.hard) * g_mid_limit) + " under the middle limit, and "
                        + span(mean_long) + " (mean) to " + span(g_long_limit) + " (limit) for each that remains";
            brief += " + hard list";
        }
    }
    out += "estimate  " + estimate + "\n";
    out += "queue     " + (P.queue.empty() ? std::string("-") : P.queue) + "\n";
    snprintf(
        buffer, sizeof buffer,
        "measured  solver verdicts under the long limit: %ld%s; under the middle limit: %ld%s; walker runs: %ld (%s in all)\n",
        P.long_calls, P.long_calls ? (" (mean " + span(mean_long) + ")").c_str() : " (none yet)", P.mid_calls,
        P.mid_calls ? (" (mean " + span(mean_mid) + ")").c_str() : " (none yet)", P.walker_calls,
        span(P.walker_seconds).c_str());
    out += buffer;
    std::string stages = "stages    finished so far:";
    for (const auto &entry : P.stage_seconds) {
        snprintf(buffer, sizeof buffer, " %s x%ld (mean %s);", entry.first.c_str(), entry.second.first,
                 span(entry.second.second / static_cast<double>(entry.second.first)).c_str());
        stages += buffer;
    }
    out += stages + "\n";
    {
        const std::string gpu = gpu_status_line();
        if (!gpu.empty())
            out += "gpu       " + gpu + "\n";
    }
    out += "unit      " + unit_status_line() + "\n";
    snprintf(buffer, sizeof buffer, "finds     %ld written to found.tsv in this run", g_finds_shown);
    out += buffer;
    if (g_resumes_shown > 0) {
        snprintf(buffer, sizeof buffer, "; start number %d in this folder, %ld graphs of earlier runs are bases again",
                 g_resumes_shown + 1, g_finds_earlier_shown);
        out += buffer;
    }
    out += "\n";
    out += "last      " + P.last_event + "\n";
    if (line) {
        snprintf(
            buffer, sizeof buffer, "%s | %s %ld/%ld %s (%.0f %%) | %s %ld, %s %ld, %s %ld%s | %s | finds %ld",
            P.base.c_str(), P.stage.c_str(), P.done, P.total, P.unit.c_str(), percent, g_labels.a, P.open, g_labels.b,
            P.coloured, g_labels.c, P.hard,
            P.tier.empty()
                ? ""
                : (" | " + P.tier + " " + std::to_string(P.hard_done) + "/" + std::to_string(P.hard_total)).c_str(),
            brief.c_str(), g_finds_shown);
        *line = buffer;
        // After one minute report elapsed time and the limit for the active solver call.
        if (P.solver_start >= 0 && in_call >= 60)
            *line += " | solver call" + std::string(P.solver_what.empty() ? "" : " (" + P.solver_what + ")") + ": "
                     + std::to_string(P.solver_vertices) + " vertices, " + span(in_call) + " of at most "
                     + span(P.solver_limit);
    }
    return out;
}

void write_status(bool to_log) {
    std::string line;
    const std::string text = status_text(&line);
    const std::string path = S.out + "/status.txt", fresh = path + ".new";
    {
        std::ofstream f(fresh, std::ios::binary);
        f << text;
    }
    atomic_replace_file(fresh, path, false);
    if (to_log)
        say("progress: %s", line.c_str());
}

std::atomic<bool> g_ticker_stop{false};

void ticker() {
    double next_status = 0, next_log = S.log_every;
    while (!g_ticker_stop.load()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(250));
        const double now = elapsed_now();
        if (!g_stop_asked.load()) {
            if (g_stop_signal)
                ask_stop("signal");
            else if (std::ifstream(S.out + "/STOP"))
                ask_stop("the file STOP in the output folder");
        } else {
            // Re-assert stop/timed_out on any live solver in flight (including --defer-long WAITING calls)
            std::lock_guard<std::mutex> lock(g_live_guard);
            if (g_live_solver) {
                g_live_solver->timed_out.store(true, std::memory_order_release);
                g_live_solver->stop.store(true, std::memory_order_release);
            }
        }
        if (now >= next_status) {
            write_status(false);
            next_status = now + S.heartbeat;
        }
        if (S.log_every > 0 && now >= next_log) {
            write_status(true);
            next_log = now + S.log_every;
        }
    }
    write_status(false);
}

// ---------------------------------------------------------------------------------------------------------------
// A base and its bank
// ---------------------------------------------------------------------------------------------------------------

using Row = std::vector<uint8_t>; // one colour per vertex of the base (local order), 255 at the hole

struct Base {
    std::string name, origin;
    std::vector<int> vertex; // sorted universe numbers
    Local graph;
    uint64_t canon = 0;
    std::vector<std::vector<Row>> rows; // per hole
    std::vector<std::unordered_set<uint64_t>> row_seen;
    std::vector<char> hole_open;          // 1 = no row yet and not decided
    int stage = 0;                        // next stage to run
    std::unordered_set<uint64_t> decided; // candidates already settled by a colouring or by the solver
    std::unordered_map<uint64_t, double>
        tried;                 // candidates and holes WITHOUT a verdict: the longest solver limit (s) that gave none
    uint64_t rows_version = 0; // goes up with every row added (scan_pairs: is a scan of the bank still current?)

    // sites and what the rows say about them
    std::vector<int> site;                      // universe numbers
    std::vector<std::vector<int>> site_nb;      // neighbours inside the base (local numbers)
    std::vector<std::vector<char>> free21;      // [site][hole]: some row of the hole leaves the site a colour
    std::vector<std::vector<uint64_t>> pair21;  // [site]: bit (a, b): a row of hole a frees the site once b is gone
    std::vector<std::pair<int, int>> site_pair; // pairs of sites (indices into site)
    std::vector<std::vector<uint64_t>> joint;   // [hole]: bit per site pair: some row of the hole extends to both
    bool pairs_ready = false;
    int words21 = 0;

    // orbit mode (a base that is a union of orbits of the automorphism group)
    bool symmetric = false;
    int ostage = 0;                      // 0 = orbit bank, 1..M = the orbit moves, M + 1 = done
    std::vector<int> borbit;             // universe orbit numbers inside the base
    std::vector<std::vector<Row>> orows; // per base orbit: colourings of B minus that orbit (255 there)
    std::vector<std::unordered_set<uint64_t>> orow_seen;
    std::vector<int> osite;                   // universe orbits outside the base with a neighbour in it
    std::vector<int> lof;                     // universe number -> local number (-1 outside); orbit mode
    bool chaos_done = false;                  // the chaos stage ran for this base (memory only)
    bool base_group_ready = false;            // Local permutations when U.group preserves the base.
    std::vector<std::vector<int>> base_group; // [g][local_v] -> local index of g(b.vertex[local_v])

    int n() const {
        return static_cast<int>(vertex.size());
    }
};

std::string base_text(const Base &b) {
    return b.name + " (" + std::to_string(b.n()) + " vertices, " + std::to_string(b.graph.edges.size()) + " edges)";
}

std::vector<std::unique_ptr<Base>> g_bases;
std::unordered_set<uint64_t> g_known; // canonical numbers of every graph found or given
int g_finds = 0;
FILE *g_found = nullptr;

// Cache colorable candidates up to the supplied automorphisms.
// The cache is bounded, disposable and independent of saved search state.
std::unordered_set<uint64_t> g_class_coloured; // canonical numbers of coloured candidates
const size_t kClassCap = 4000000;
long g_class_skips = 0;

void class_coloured(uint64_t canon) {
    if (g_class_coloured.size() >= kClassCap)
        g_class_coloured.clear();
    g_class_coloured.insert(canon);
}

// true if another image of this candidate is already on a hard list OF THE CURRENT STAGE (the candidate itself is that
// representative when its key matches).  The listing is scoped to one stage (a stage that
// ends early leaves its list behind), entered only when a candidate really goes to a hard list, and a skipped image is
// not marked settled (decided): if its stage runs again, it is looked at again.
std::unordered_map<uint64_t, std::pair<uint64_t, uint64_t>> g_class_listed_in_stage; // canonical -> (key, stage id)

bool class_listed_elsewhere(uint64_t canon, uint64_t key) {
    const auto it = g_class_listed_in_stage.find(canon);
    return it != g_class_listed_in_stage.end() && it->second.second == g_stage_id && it->second.first != key;
}

void class_list(uint64_t canon, uint64_t key) {
    if (g_class_listed_in_stage.size() >= kClassCap)
        g_class_listed_in_stage.clear();
    g_class_listed_in_stage[canon] = {key, g_stage_id};
}

// (b) THE MIDDLE LIMIT FOLLOWS THE MEASURED PROOFS.  There the refusals took 35.6 to 39.8 s against a middle limit of
//     40 s, so refusals just above it went to the long-limit queue.  Middle limit for a candidate with n vertices:
//     twice the median of the first-run refusals seen at n (the last 64), at least --mid, at most the larger of --mid
//     and --hard / 12 (one slow refusal does not stretch every later call).
std::map<size_t, std::vector<double>> g_refusal_seconds; // vertex count -> first-run refusal times in this run

void note_refusal(size_t n, double seconds) {
    auto &list = g_refusal_seconds[n];
    list.push_back(seconds);
    if (list.size() > 64)
        list.erase(list.begin());
}

double mid_for(size_t n) {
    const auto it = g_refusal_seconds.find(n);
    if (it == g_refusal_seconds.end() || it->second.empty())
        return S.mid;
    std::vector<double> sorted = it->second;
    std::sort(sorted.begin(), sorted.end());
    const double median = sorted[sorted.size() / 2];
    return std::max(S.mid, std::min(2.0 * median, std::max(S.mid, S.hard / 12)));
}

// Read known.tsv when it changes. A known graph is skipped rather than added as a base.
// Canonical identifiers require the same vertex numbering in all contributing runs.
std::string g_known_path;
long long g_known_stamp = -1;
double g_known_next_check = 0;
std::unordered_set<uint64_t> g_outside;      // (n, m, low 32 bits) of lines without the full class number
std::unordered_set<uint64_t> g_outside_full; // full 64-bit class numbers (lines with canon=)
long g_outside_skips = 0;

uint64_t outside_key(size_t n, size_t m, uint64_t low32) {
    return hash_ints(
        {static_cast<int>(n), static_cast<int>(m), static_cast<int>(low32 & 0x7FFFFFFF), static_cast<int>(low32 >> 31)},
        0x0D7C0FFEEULL);
}

void refresh_known_file() {
    if (g_known_path.empty())
        return;
    const double now = elapsed_now();
    if (now < g_known_next_check)
        return;
    g_known_next_check = now + 60;
    struct stat st;
    if (stat(g_known_path.c_str(), &st) != 0)
        return;
    const long long stamp = static_cast<long long>(st.st_mtime) * 1000003LL + static_cast<long long>(st.st_size);
    if (stamp == g_known_stamp)
        return;
    g_known_stamp = stamp;
    std::ifstream in(g_known_path);
    std::string line;
    size_t before = g_outside.size() + g_outside_full.size();
    std::unordered_set<uint64_t> keys, full;
    while (std::getline(in, line)) {
        // a line "# k=K" binds the file to a palette; a file for another k is not used
        int k = 0;
        const size_t text_at = line.find_first_not_of("# ");
        if (!line.empty() && line[0] == '#' && text_at != std::string::npos
            && sscanf(line.c_str() + text_at, "k=%d", &k) == 1 && k != U.k) {
            say("known.tsv says k = %d, this run has k = %d: not used", k, U.k);
            g_outside.clear();
            g_outside_full.clear();
            return;
        }
        unsigned n = 0, m = 0;
        unsigned long long low = 0;
        char tail = 0;
        if (line.empty() || line[0] != 'g')
            continue;
        if (sscanf(line.c_str(), "g%u_%u_%8llx%c", &n, &m, &low, &tail) < 3)
            continue;
        if (tail && tail != '\t' && tail != ' ' && tail != '\r' && tail != '\n' && tail != '_')
            continue;
        // a line with the full class number in found.tsv is matched on all 64 bits
        const size_t at = line.find("canon=");
        unsigned long long whole = 0;
        if (at != std::string::npos && sscanf(line.c_str() + at, "canon=%16llx", &whole) == 1)
            full.insert(whole);
        else
            keys.insert(outside_key(n, m, low));
    }
    g_outside.swap(keys);
    g_outside_full.swap(full);
    const size_t now_total = g_outside.size() + g_outside_full.size();
    say("known.tsv: %zu graphs found by other runs (%zu with the full class number; %ld new); they are not solved again here",
        now_total, g_outside_full.size(), static_cast<long>(now_total) - static_cast<long>(before));
}

bool found_elsewhere(size_t n, size_t m, uint64_t canon) {
    refresh_known_file();
    if (!g_outside_full.empty() && g_outside_full.count(canon))
        return true;
    return !g_outside.empty() && g_outside.count(outside_key(n, m, canon & 0xFFFFFFFFULL));
}

// (d) TURN AT ONCE.  A graph with fewer vertices than the base being worked on, found off the usual path (a waiting
//     candidate taken inside a long list, or the cheap stages of a better relative), makes the stage end so that the
//     main loop turns to it; the stage itself runs again later (settled candidates are remembered).
const Base *g_current = nullptr;
bool g_turn_now = false;

// Every known graph and its images under the automorphisms, as bit sets over the universe: a candidate that holds one
// of them with fewer vertices is not k-colourable for a known reason and is of no interest.
// By vertex count, each size one flat block of U.words words per image: contains_smaller() looks only at the sizes
// below the candidate's and walks memory in order.  (The 64-bit signature that stood here hardly ever rejected: of the
// vertex sets of this campaign, 440 and more points, over 98 in 100 set all 64 of its bits.)
std::map<int, std::vector<uint64_t>> g_images;

// Orbits of the automorphism group on the universe (orbit mode).
std::vector<std::vector<int>> g_orbits;
std::vector<int> g_orbit_of;

// The orbits inside `vertices` if it is a union of whole orbits; empty otherwise.
std::vector<int> orbits_if_union(const std::vector<int> &vertices) {
    if (g_orbits.empty() || vertices.empty())
        return {};
    std::vector<char> in(U.n, 0);
    for (int v : vertices)
        in[v] = 1;
    std::vector<int> list;
    std::vector<char> seen(g_orbits.size(), 0);
    for (int v : vertices) {
        const int o = g_orbit_of[v];
        if (seen[o])
            continue;
        seen[o] = 1;
        for (int w : g_orbits[o])
            if (!in[w])
                return {};
        list.push_back(o);
    }
    std::sort(list.begin(), list.end());
    return list;
}

void remember_images(const std::vector<int> &vertices) {
    std::vector<uint64_t> &block = g_images[static_cast<int>(vertices.size())];
    for (const auto &g : U.group) {
        const size_t at = block.size();
        block.resize(at + U.words, 0);
        for (int v : vertices) {
            const int gv = g[v];
            block[at + (gv >> 6)] |= 1ULL << (gv & 63);
        }
    }
}

bool contains_smaller(const std::vector<int> &vertices) {
    const int n = static_cast<int>(vertices.size());
    if (g_images.empty() || g_images.begin()->first >= n)
        return false; // nothing known is smaller (the usual case at the frontier)
    thread_local std::vector<uint64_t> bits;
    bits.assign(U.words, 0);
    for (int v : vertices)
        bits[v >> 6] |= 1ULL << (v & 63);
    const size_t words = static_cast<size_t>(U.words);
    for (auto size = g_images.begin(); size != g_images.end() && size->first < n; ++size) {
        const uint64_t *image = size->second.data(), *const end = image + size->second.size();
        for (; image != end; image += words) {
            size_t w = 0;
            while (w < words && !(image[w] & ~bits[w]))
                w++;
            if (w == words)
                return true;
        }
    }
    return false;
}

bool row_is_proper(const Base &b, const Row &row, int hole) {
    if (static_cast<int>(row.size()) != b.n() || row[hole] != 255)
        return false;
    for (int v = 0; v < b.n(); v++)
        if (v != hole && row[v] >= U.k)
            return false;
    for (const auto &e : b.graph.edges) {
        if (e.first == hole || e.second == hole)
            continue;
        if (row[e.first] == row[e.second])
            return false;
    }
    return true;
}

// What one row of hole `a` says about the sites: free colours, and for a blocked site the neighbours whose removal frees it.
void apply_row_to_sites(Base &b, int a, const Row &row) {
    const int k = U.k;
    const int sites = static_cast<int>(b.site.size());
    std::vector<uint8_t> free_mask(sites, 0);
    for (int s = 0; s < sites; s++) {
        int count[8] = {0, 0, 0, 0, 0, 0, 0, 0}, unique[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int w : b.site_nb[s]) {
            if (w == a)
                continue;
            count[row[w]]++;
            unique[row[w]] = w;
        }
        uint8_t mask = 0;
        for (int c = 0; c < k; c++)
            if (count[c] == 0)
                mask |= static_cast<uint8_t>(1u << c);
        free_mask[s] = mask;
        if (mask)
            b.free21[s][a] = 1;
        else if (b.words21)
            for (int c = 0; c < k; c++)
                if (count[c] == 1) {
                    const size_t bit = static_cast<size_t>(a) * b.n() + unique[c];
                    b.pair21[s][bit >> 6] |= 1ULL << (bit & 63);
                }
    }
    if (b.pairs_ready) {
        auto &joint = b.joint[a];
        for (size_t p = 0; p < b.site_pair.size(); p++) {
            const uint8_t fx = free_mask[b.site_pair[p].first], fy = free_mask[b.site_pair[p].second];
            if (!fx || !fy)
                continue;
            if (fx == fy && (fx & (fx - 1)) == 0
                && U.adjacent(b.site[b.site_pair[p].first], b.site[b.site_pair[p].second]))
                continue;
            joint[p >> 6] |= 1ULL << (p & 63);
        }
    }
}

bool add_row(Base &b, int hole, const Row &row) {
    if (!row_is_proper(b, row, hole))
        return false;
    uint64_t h = 1469598103934665603ULL;
    { // colour names do not matter: hash the canonical renaming
        uint8_t name[8] = {255, 255, 255, 255, 255, 255, 255, 255}, next = 0;
        for (int v = 0; v < b.n(); v++) {
            if (v == hole)
                continue;
            if (name[row[v]] == 255)
                name[row[v]] = next++;
            h = (h ^ name[row[v]]) * 1099511628211ULL;
        }
    }
    if (!b.row_seen[hole].insert(h).second)
        return false;
    b.rows_version++;
    b.rows[hole].push_back(row);
    b.hole_open[hole] = 0;
    if (!b.site.empty())
        apply_row_to_sites(b, hole, row);
    return true;
}

// When the group preserves the base, cache its local permutations to generate
// all images of each new vertex or orbit deletion colouring.
void setup_base_group(Base &b) {
    if (b.base_group_ready)
        return;
    b.base_group_ready = true;
    b.base_group.clear();
    if (U.group.size() < 2)
        return;
    std::vector<int> local_of(U.n, -1);
    for (int i = 0; i < b.n(); i++)
        local_of[b.vertex[i]] = i;
    for (const auto &g : U.group) {
        for (int v : b.vertex)
            if (local_of[g[v]] < 0)
                return;
    }
    b.base_group.reserve(U.group.size());
    for (const auto &g : U.group) {
        std::vector<int> perm(b.n());
        for (int i = 0; i < b.n(); i++)
            perm[i] = local_of[g[b.vertex[i]]];
        b.base_group.push_back(std::move(perm));
    }
}

// Add a point row for `hole`, and when B is U.group-invariant map it through every g in U.group
// so all images g(hole) receive their corresponding proper colouring at once.
long add_row_sym(Base &b, int hole, const Row &row, std::vector<int> *filled_holes = nullptr) {
    long added = 0;
    const bool was_empty = b.rows[hole].empty();
    if (add_row(b, hole, row)) {
        added++;
        if (was_empty && filled_holes)
            filled_holes->push_back(hole);
#ifdef FABSOLVER_V7_BRIDGE
        if (S.kempe_bank && b.n() > 2 && static_cast<int>(b.rows[hole].size()) < S.rows_wanted) {
            for (int kt = 0; kt < 2 && static_cast<int>(b.rows[hole].size()) < S.rows_wanted; kt++) {
                Row krow = row;
                int sv = g_rng.below(b.n());
                if (sv == hole)
                    sv = (sv + 1) % b.n();
                int c2 = g_rng.below(U.k);
                if (c2 == static_cast<int>(krow[sv]))
                    c2 = (c2 + 1) % U.k;
                if (fab_bridge::kempe_swap_component(b.graph.adj, krow, sv, c2, hole)) {
                    if (add_row(b, hole, krow))
                        added++;
                }
            }
        }
#endif
    } else if (!row_is_proper(b, row, hole)) {
        return 0;
    }
    setup_base_group(b);
    if (b.base_group.size() <= 1)
        return added;
    Row mapped(b.n(), 255);
    for (size_t gi = 1; gi < b.base_group.size(); gi++) {
        const auto &perm = b.base_group[gi];
        const int mhole = perm[hole];
        for (int i = 0; i < b.n(); i++)
            mapped[perm[i]] = row[i];
        const bool empty_before = b.rows[mhole].empty();
        if (add_row(b, mhole, mapped)) {
            added++;
            if (empty_before && filled_holes)
                filled_holes->push_back(mhole);
        }
    }
    return added;
}

// A Kempe exchange on a row: another proper colouring of the same graph.
Row kempe_variant(const Base &b, const Row &row, int hole) {
    Row out = row;
    const int n = b.n();
    for (int step = 0; step < 3; step++) {
        int v;
        do
            v = g_rng.below(n);
        while (v == hole);
        const uint8_t c1 = out[v];
        uint8_t c2;
        do
            c2 = static_cast<uint8_t>(g_rng.below(U.k));
        while (c2 == c1);
        std::vector<int> stack{v};
        std::vector<char> seen(n, 0);
        seen[v] = 1;
        while (!stack.empty()) {
            const int x = stack.back();
            stack.pop_back();
            for (int w : b.graph.adj[x])
                if (w != hole && !seen[w] && (out[w] == c1 || out[w] == c2)) {
                    seen[w] = 1;
                    stack.push_back(w);
                }
        }
        for (int x = 0; x < n; x++)
            if (seen[x])
                out[x] = out[x] == c1 ? c2 : c1;
    }
    return out;
}

void setup_sites(Base &b) {
    const int k = U.k;
    std::vector<char> inside(U.n, 0);
    std::vector<int> local_of(U.n, -1);
    for (int i = 0; i < b.n(); i++) {
        inside[b.vertex[i]] = 1;
        local_of[b.vertex[i]] = i;
    }
    b.site.clear();
    b.site_nb.clear();
    for (int u = 0; u < U.n; u++) {
        if (inside[u])
            continue;
        std::vector<int> nb;
        for (int w : U.adj[u])
            if (inside[w])
                nb.push_back(local_of[w]);
        if (static_cast<int>(nb.size()) >= k - 1) {
            b.site.push_back(u);
            b.site_nb.push_back(nb);
        }
    }
#ifdef FABSOLVER_V7_BRIDGE
    if (S.bridges && U.n > 0) {
        std::vector<std::pair<int, int>> u_edges;
        for (int u = 0; u < U.n; u++) {
            for (int w : U.adj[u])
                if (u < w)
                    u_edges.emplace_back(u, w);
        }
        const sc::Graph u_sc = fab_bridge::build_sc_graph(U.n, u_edges);
        const sc::BridgeReport br = fab_bridge::detect_deg3_bridges(u_sc, b.vertex);
        std::vector<char> in_site(U.n, 0);
        for (int u : b.site)
            in_site[u] = 1;
        auto add_bridge_site = [&](int u) {
            if (u < 0 || u >= U.n || inside[u] || in_site[u])
                return;
            std::vector<int> nb;
            for (int w : U.adj[u])
                if (inside[w])
                    nb.push_back(local_of[w]);
            b.site.push_back(u);
            b.site_nb.push_back(std::move(nb));
            in_site[u] = 1;
        };
        for (const auto &pr : br.bridges) {
            add_bridge_site(pr.first);
            add_bridge_site(pr.second);
        }
        for (const auto &tr : br.triangles) {
            add_bridge_site(tr[0]);
            add_bridge_site(tr[1]);
            add_bridge_site(tr[2]);
        }
        say("%s: --bridges: deg3=%zu bridges=%zu triangles=%zu caught=%zu (total sites=%zu)", b.name.c_str(),
            br.deg3.size(), br.bridges.size(), br.triangles.size(), br.caught.size(), b.site.size());
    }
#endif
    const int sites = static_cast<int>(b.site.size());
    b.words21 = static_cast<int>((static_cast<size_t>(b.n()) * b.n() + 63) / 64);
    // memory guard: the table "site x pair of base vertices" is the large one; without it the stage still works,
    // only fewer candidates are settled by the bank alone
    if (static_cast<double>(sites) * b.words21 * 8.0 > S.memory_mb * 1.0e6) {
        say("%s: %d sites x %d base vertices: the fine table of the 2 out / 1 in stage would need %.0f MB (limit %.0f): left out, the stage runs without it",
            b.name.c_str(), sites, b.n(), static_cast<double>(sites) * b.words21 * 8.0 / 1.0e6, S.memory_mb);
        b.words21 = 0;
    }
    b.free21.assign(sites, std::vector<char>(b.n(), 0));
    b.pair21.assign(sites, std::vector<uint64_t>(b.words21, 0));
    b.pairs_ready = false;
    for (int a = 0; a < b.n(); a++)
        for (const Row &row : b.rows[a])
            apply_row_to_sites(b, a, row);
}

void setup_pairs(Base &b) {
    const int k = U.k;
    b.site_pair.clear();
    const int sites = static_cast<int>(b.site.size());
    for (int x = 0; x < sites; x++) {
        for (int y = x + 1; y < sites; y++) {
            const int joined = U.adjacent(b.site[x], b.site[y]) ? 1 : 0;
            const bool bridge_ok =
                S.bridges && joined
                && (static_cast<int>(b.site_nb[x].size()) + static_cast<int>(b.site_nb[y].size()) >= 5);
            if (!bridge_ok
                && (static_cast<int>(b.site_nb[x].size()) + joined < k
                    || static_cast<int>(b.site_nb[y].size()) + joined < k))
                continue;
            b.site_pair.push_back({x, y});
        }
    }
    const size_t words = (b.site_pair.size() + 63) / 64;
    if (static_cast<double>(words) * 8.0 * b.n() > S.memory_mb * 1.0e6) {
        say("%s: %zu site pairs x %d base vertices would need %.0f MB (limit %.0f, --memory-mb): the stages with two newcomers are left out for this base",
            b.name.c_str(), b.site_pair.size(), b.n(), static_cast<double>(words) * 8.0 * b.n() / 1.0e6, S.memory_mb);
        b.site_pair.clear();
        b.joint.assign(b.n(), std::vector<uint64_t>(0));
        b.pairs_ready = true;
        return;
    }
    b.joint.assign(b.n(), std::vector<uint64_t>(words, 0));
    b.pairs_ready = true;
    for (int a = 0; a < b.n(); a++)
        for (const Row &row : b.rows[a])
            apply_row_to_sites(b, a, row);
}

// ---------------------------------------------------------------------------------------------------------------
// Candidates
// ---------------------------------------------------------------------------------------------------------------

struct Candidate {
    std::vector<int> out; // local numbers of the base vertices that leave
    std::vector<int> in;  // site indices that come in
};

uint64_t set_key(const std::vector<int> &sorted_vertices) {
    return hash_ints(sorted_vertices, 0x51ED270B27C1A3F5ULL);
}

uint64_t candidate_key_parts(const std::vector<int> &out, const std::vector<int> &in) {
    uint64_t h = hash_ints(out);
    h ^= static_cast<uint64_t>(static_cast<uint32_t>(-1)) + 0x9E3779B97F4A7C15ULL;
    h *= 1099511628211ULL;
    h ^= h >> 29;
    return hash_ints(in, h);
}

std::vector<int> candidate_vertices(const Base &b, const Candidate &c) {
    std::vector<char> gone(b.n(), 0);
    for (int v : c.out)
        gone[v] = 1;
    std::vector<int> list;
    for (int i = 0; i < b.n(); i++)
        if (!gone[i])
            list.push_back(b.vertex[i]);
    for (int s : c.in)
        list.push_back(b.site[s]);
    std::sort(list.begin(), list.end());
    return list;
}

// Hash the sorted universe vertices of (B - out) + in identically to set_key(candidate_vertices(b, {out, in})),
// without heap allocation or sorting when out and in are sorted (the common case).
uint64_t candidate_set_key(const Base &b, const std::vector<int> &out, const std::vector<int> &in) {
    if (!std::is_sorted(out.begin(), out.end()) || !std::is_sorted(in.begin(), in.end())) {
        Candidate c{out, in};
        return set_key(candidate_vertices(b, c));
    }
    uint64_t h = 0x51ED270B27C1A3F5ULL;
    auto feed = [&](int x) {
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(x)) + 0x9E3779B97F4A7C15ULL;
        h *= 1099511628211ULL;
        h ^= h >> 29;
    };
    size_t oi = 0, ii = 0;
    const int n = b.n();
    for (int i = 0; i < n; i++) {
        while (oi < out.size() && out[oi] < i)
            oi++;
        if (oi < out.size() && out[oi] == i)
            continue;
        const int bv = b.vertex[i];
        while (ii < in.size() && b.site[in[ii]] < bv) {
            feed(b.site[in[ii]]);
            ii++;
        }
        feed(bv);
    }
    while (ii < in.size()) {
        feed(b.site[in[ii]]);
        ii++;
    }
    return h;
}

// Base::decided uses set_key(vertices) uniformly across point and orbit stages; also check legacy candidate_key
// so existing state.fgs files remain fully compatible on resume.
bool is_decided_candidate(const Base &b, const std::vector<int> &out, const std::vector<int> &in, uint64_t vkey) {
    return b.decided.count(vkey) != 0 || b.decided.count(candidate_key_parts(out, in)) != 0;
}

// From a colouring of the candidate: rows for the holes in c.out (each needs colours for the other removed vertices).
void learn(Base &b, const Candidate &c, const Local &local, const std::vector<uint8_t> &colour) {
    std::vector<int> local_of(U.n, -1);
    for (size_t i = 0; i < local.vertex.size(); i++)
        local_of[local.vertex[i]] = static_cast<int>(i);
    Row partial(b.n(), 255);
    for (int i = 0; i < b.n(); i++) {
        const int j = local_of[b.vertex[i]];
        if (j >= 0)
            partial[i] = colour[j];
    }
    for (int hole : c.out) {
        Row row = partial;
        std::vector<int> rest;
        for (int v : c.out)
            if (v != hole)
                rest.push_back(v);
        // colour the other removed vertices one after another (at most two of them): small exact search
        std::function<bool(size_t)> place = [&](size_t i) {
            if (i == rest.size())
                return true;
            const int v = rest[i];
            uint8_t used = 0;
            for (int w : b.graph.adj[v])
                if (w != hole && row[w] != 255)
                    used |= static_cast<uint8_t>(1u << row[w]);
            for (int col = 0; col < U.k; col++) {
                if (used & (1u << col))
                    continue;
                row[v] = static_cast<uint8_t>(col);
                if (place(i + 1))
                    return true;
                row[v] = 255;
            }
            return false;
        };
        if (place(0))
            add_row_sym(b, hole, row);
    }
}

void write_find(const std::string &name, const std::vector<int> &vertices, const Local &local, const Base *parent,
                const char *move, unsigned long long nodes1, unsigned long long nodes2, uint64_t canon) {
    {
        std::ofstream f(S.out + "/" + name + ".vtx");
        for (int v : vertices)
            f << v << "\n";
    }
    {
        std::ofstream f(S.out + "/" + name + ".edges");
        for (const auto &e : local.edges)
            f << e.first << " " << e.second << "\n";
    }
    // the full 64-bit class number (known.tsv in other runs matches on it); the unit edge mark
    // (yes / no:<flaws> / unchecked) as a 10th column
    fprintf(g_found, "%s\t%zu\t%zu\t%s\t%s\t%llu\t%llu\tNOT_COLOURABLE twice\tcanon=%016llx\tunit=%s\n", name.c_str(),
            vertices.size(), local.edges.size(), parent ? parent->name.c_str() : "-", move, nodes1, nodes2,
            static_cast<unsigned long long>(canon), unit_mark(unit_flaws(vertices)).c_str());
    fflush(g_found);
    if (S.durable) { // the find's files and its line reach the disk at once
        flush_file_to_disk(S.out + "/" + name + ".vtx");
        flush_file_to_disk(S.out + "/" + name + ".edges");
        lan::sync_file(g_found);
    }
#ifdef FABSOLVER_V7_BRIDGE
    if (S.emit_lrat && U.k <= sc::kMaxColours) {
        const sc::Graph sc_g = fab_bridge::build_sc_graph(static_cast<int>(vertices.size()), local.edges);
        const std::string cnf_p = S.out + "/" + name + ".cnf";
        const std::string lrat_p = S.out + "/" + name + ".lrat";
        // Keep a single proof stream. The proof must not assume orbit clauses.
        const sc::RunResult rr = fab_bridge::run_sc_with_lrat(sc_g, U.k, {}, 1, S.hard, S.seed, true, lrat_p,
                                                              cnf_p, true, S.use_cnc, false);
        if (rr.status == 2) {
            say("LRAT %s: ERROR (%s)", name.c_str(), rr.error.c_str());
        } else if (rr.status == 20 && rr.lrat_ok) {
            if (S.compact_lrat) {
                std::string cerr_msg;
                if (fab_bridge::compact_lrat_in_place(g_self_exe, cnf_p, lrat_p, cerr_msg)) {
                    say("LRAT %s: verified & compacted (%s)", name.c_str(), rr.lrat_msg.c_str());
                } else {
                    say("LRAT %s: ERROR compaction failed (%s)", name.c_str(), cerr_msg.c_str());
                }
            } else {
                say("LRAT %s: verified (%s)", name.c_str(), rr.lrat_msg.c_str());
            }
        } else {
            say("LRAT %s: status=%d ok=%d (%s)", name.c_str(), rr.status, rr.lrat_ok ? 1 : 0, rr.lrat_msg.c_str());
        }
    }
#endif
}

Base *make_base(const std::string &name, const std::vector<int> &vertices, const std::string &origin) {
    std::unique_ptr<Base> b(new Base);
    b->name = name;
    b->origin = origin;
    b->vertex = vertices;
    b->graph = induce(vertices);
    b->canon = canonical(vertices);
    b->rows.assign(vertices.size(), {});
    b->row_seen.assign(vertices.size(), {});
    b->hole_open.assign(vertices.size(), 1);
    if (S.orbit_mode) {
        b->borbit = orbits_if_union(vertices);
        b->symmetric = !b->borbit.empty() && U.group.size() > 1;
        if (b->symmetric) {
            b->orows.assign(b->borbit.size(), {});
            b->orow_seen.assign(b->borbit.size(), {});
        } else {
            b->borbit.clear();
        }
    }
    remember_images(vertices);
    g_bases.push_back(std::move(b));
    return g_bases.back().get();
}

// Rows of the parent that still fit the child: restrict to the common vertices, colour the child's new vertices.
void inherit_rows(Base &child, const Base &parent) {
    std::vector<int> child_of(U.n, -1), parent_of(U.n, -1);
    for (int i = 0; i < child.n(); i++)
        child_of[child.vertex[i]] = i;
    for (int i = 0; i < parent.n(); i++)
        parent_of[parent.vertex[i]] = i;
    std::vector<int> fresh;
    for (int i = 0; i < child.n(); i++)
        if (parent_of[child.vertex[i]] < 0)
            fresh.push_back(i);
    long added = 0;
    for (int ph = 0; ph < parent.n(); ph++) {
        const int ch = child_of[parent.vertex[ph]];
        for (const Row &prow : parent.rows[ph]) {
            // the child's hole: the parent's hole if it is still there, else each fresh vertex in turn and each removed parent vertex
            Row base_row(child.n(), 255);
            for (int i = 0; i < parent.n(); i++)
                if (i != ph && child_of[parent.vertex[i]] >= 0)
                    base_row[child_of[parent.vertex[i]]] = prow[i];
            std::vector<int> holes;
            if (ch >= 0)
                holes.push_back(ch);
            else
                for (int f : fresh)
                    holes.push_back(f);
            for (int hole : holes) {
                Row row = base_row;
                row[hole] = 255;
                std::vector<int> unassigned;
                for (int i = 0; i < child.n(); i++)
                    if (i != hole && row[i] == 255)
                        unassigned.push_back(i);
                std::function<bool(size_t)> place = [&](size_t i) {
                    if (i == unassigned.size())
                        return true;
                    const int v = unassigned[i];
                    uint8_t used = 0;
                    for (int w : child.graph.adj[v])
                        if (w != hole && row[w] != 255)
                            used |= static_cast<uint8_t>(1u << row[w]);
                    for (int col = 0; col < U.k; col++) {
                        if (used & (1u << col))
                            continue;
                        row[v] = static_cast<uint8_t>(col);
                        if (place(i + 1))
                            return true;
                        row[v] = 255;
                    }
                    return false;
                };
                if (unassigned.size() <= 4 && place(0) && add_row(child, hole, row))
                    added++;
            }
        }
    }
    say("   %s: %ld rows taken over from %s", child.name.c_str(), added, parent.name.c_str());
}

// ---------------------------------------------------------------------------------------------------------------
// state.fgs records bases, stage positions and settled candidate keys. It
// includes colouring banks unless --lean is set. The universe identifier
// binds the checkpoint to the site order.
// Write state.fgs.new before replacing the checkpoint. Unless --lean is set,
// keep the previous complete checkpoint as state.fgs.bak. A restart may repeat
// work done since the last successful save.
// Recheck restored colourings on the edges. Before recording a find, require
// two negative solver decisions, including one on a relabelled graph.
// ---------------------------------------------------------------------------------------------------------------

uint64_t g_universe_mark = 0;
int g_resumes = 0, g_orbit_descents_done = 0, g_point_descents_done = 0;
long g_finds_earlier = 0, g_quiet_points = 0;
double g_next_save = 0;
bool g_save_warned = false;

uint64_t universe_mark() {
    uint64_t h = 1469598103934665603ULL ^ (static_cast<uint64_t>(U.k) << 32) ^ static_cast<uint64_t>(U.n);
    for (int v = 0; v < U.n; v++) {
        h = hash_ints(U.adj[v], h);
        h = (h ^ 0xFFULL) * 1099511628211ULL;
    }
    return h;
}

struct Deferred;
void write_deferred(FILE *f);

// A state file is complete when it ends with its end marker (a file cut short does not).
bool state_file_complete(const std::string &path) {
    std::ifstream tail(path, std::ios::binary);
    if (!tail)
        return false;
    tail.seekg(0, std::ios::end);
    const std::streamoff size = tail.tellg();
    if (size < 4)
        return false;
    const std::streamoff back = std::min<std::streamoff>(size, 8);
    tail.seekg(-back, std::ios::end);
    std::string last(static_cast<size_t>(back), '\0');
    tail.read(&last[0], back);
    while (!last.empty() && (last.back() == '\n' || last.back() == '\r' || last.back() == ' '))
        last.pop_back();
    return last.size() >= 3 && last.compare(last.size() - 3, 3, "end") == 0;
}

double g_last_save_end = -1e9, g_last_save_cost = 0;

void save_state() {
    const double began = elapsed_now();
    const std::string path = S.out + "/state.fgs", fresh = path + ".new", backup = path + ".bak";
    FILE *f = fopen(fresh.c_str(), "wb");
    bool fine = f != nullptr;
    if (f) {
        fprintf(f, "FABGEN-STATE 2\nuniverse %d %d %016llx\nresumes %d\ndescents %d %d\nbases %zu\n", U.n, U.k,
                static_cast<unsigned long long>(g_universe_mark), g_resumes, g_orbit_descents_done,
                g_point_descents_done, g_bases.size());
        std::string text;
        for (const auto &b : g_bases) {
            long rows = 0, orows = 0;
            if (!S.lean) { // --lean: no colourings in the state; banks are rebuilt on a restart
                for (const auto &list : b->rows)
                    rows += static_cast<long>(list.size());
                for (const auto &list : b->orows)
                    orows += static_cast<long>(list.size());
            }
            fprintf(f, "base %s %d %d %zu %ld %d %ld\norigin %s\n", b->name.c_str(), b->n(), b->stage,
                    b->decided.size(), rows, std::min(b->ostage, 1000000), orows, b->origin.c_str());
            for (int v : b->vertex)
                fprintf(f, "%d ", v);
            fputs("\nd", f);
            for (uint64_t key : b->decided)
                fprintf(f, " %016llx", static_cast<unsigned long long>(key));
            fputc('\n', f);
            text.assign(static_cast<size_t>(b->n()), '.');
            if (S.lean)
                continue;
            for (int hole = 0; hole < b->n(); hole++) {
                for (const Row &row : b->rows[hole]) {
                    for (int i = 0; i < b->n(); i++)
                        text[i] = i == hole ? '.' : static_cast<char>('0' + row[i]);
                    fprintf(f, "%d %s\n", b->vertex[hole], text.c_str());
                }
            }
            for (size_t oi = 0; oi < b->orows.size(); oi++) {
                for (const Row &row : b->orows[oi]) {
                    for (int i = 0; i < b->n(); i++)
                        text[i] = row[i] == 255 ? '.' : static_cast<char>('0' + row[i]);
                    fprintf(f, "%d %s\n", b->borbit[oi], text.c_str());
                }
            }
        }
        write_deferred(f);
        fputs("end\n", f);
        fine = !ferror(f);
        if (S.durable && fine)
            fine = lan::sync_file(f);
        fine = fclose(f) == 0 && fine;
    }
    if (fine) {
        if (S.lean) {
            std::remove(backup.c_str());
            fine = atomic_replace_file(fresh, path, S.durable);
        } else if (state_file_complete(path)) {
#ifdef _WIN32
            // Atomic swap on Windows: moves existing complete `path` -> `backup` and `fresh` -> `path`
            // without leaving any window where `state.fgs` is missing.
            fine = ReplaceFileA(path.c_str(), fresh.c_str(), backup.c_str(),
                                REPLACEFILE_IGNORE_MERGE_ERRORS | REPLACEFILE_IGNORE_ACL_ERRORS, nullptr, nullptr)
                   != 0;
            if (!fine) {
                atomic_replace_file(path, backup, false);
                fine = atomic_replace_file(fresh, path, S.durable);
            }
#else
            std::remove(backup.c_str());
            std::rename(path.c_str(), backup.c_str());
            fine = atomic_replace_file(fresh, path, S.durable);
#endif
        } else {
            // Preserve the valid checkpoint and replace the damaged file atomically.
            fine = atomic_replace_file(fresh, path, S.durable);
        }
    }
    if (!fine && !g_save_warned) {
        g_save_warned = true;
        say("the state file %s could not be written: the run goes on; a restart would begin with the given bases and found.tsv only",
            path.c_str());
    }
    g_last_save_end = elapsed_now();
    g_last_save_cost = g_last_save_end - began;
    g_next_save = g_last_save_end + S.save_every;
}

// --durable: a save right before a solver call that may take --durable-gap seconds or more, when the last
// save is older than that (a machine switched off during a long call then loses that call only).  Only on the main
// thread and only once the main loop runs (the state is complete there); the usual cost rule applies.
std::thread::id g_main_thread;
bool g_durable_armed = false;

void save_before_long_call(double limit) {
    if (!S.durable || !g_durable_armed || S.solve_only || limit < S.durable_gap)
        return;
    if (std::this_thread::get_id() != g_main_thread)
        return;
    const double now = elapsed_now();
    if (now - g_last_save_end >= S.durable_gap && now >= g_last_save_end + 10.0 * g_last_save_cost)
        save_state();
}

// Saving after a stage or a find, but never more than about a tenth of the time (a burst of small finds would
// otherwise write the whole state again and again).  found.tsv holds every find at once, so nothing is lost.
void save_state_soon() {
    if (elapsed_now() >= g_last_save_end + std::max(2.0, 10.0 * g_last_save_cost))
        save_state();
}

// A quiet point: between two candidates or two holes, on the main thread, nothing half done.
bool g_stop_armed = false; // set in main once every base is loaded: a requested stop may save the state
size_t g_deferred_count();
void gpu_stop();

void quiet_point() {
    g_quiet_points++;
    if (S.stop_after > 0 && g_quiet_points >= S.stop_after) {
        say("ending abruptly at quiet point %ld (--stop-after, a test aid)", g_quiet_points);
        fflush(nullptr);
        _Exit(3);
    }
    if (g_stop_asked.load() && g_stop_armed) {
        save_state();
        say("ended on request: state saved (%zu bases, %zu waiting candidates); the same command line goes on from here",
            g_bases.size(), g_deferred_count());
        std::remove((S.out + "/STOP").c_str());
        write_status(false);
        gpu_stop();
        fflush(nullptr);
        _Exit(0); // without destructors: the ticker thread is still running
    }
    const double now = elapsed_now();
    if (now >= g_next_save && now >= g_last_save_end + 10.0 * g_last_save_cost)
        save_state();
}

struct SavedBase {
    std::string name, origin;
    std::vector<int> vertex;
    int stage = 0, ostage = 0;
    std::vector<uint64_t> decided;
    std::vector<std::pair<int, std::string>> rows;  // universe number of the hole, colour text
    std::vector<std::pair<int, std::string>> orows; // universe orbit number, colour text ('.' on the orbit)
};

struct SavedDeferred {
    std::string name, base, move;
    bool smaller = false;
    bool has_first_refusal = false;
    unsigned long long first_nodes = 0;
    double first_seconds = 0;
    bool local_attempts_exhausted = false;
    std::vector<int> vertices;
};

struct SavedState {
    int resumes = 0, orbit_done = 0, points_done = 0;
    std::vector<SavedBase> bases;
    std::vector<SavedDeferred> deferred;
};

// 1 = read; 0 = no such file; -1 = damaged or cut short; -2 = written for another universe.
int read_state(const std::string &path, SavedState &state) {
    { // A missing end marker indicates an incomplete checkpoint.
        std::ifstream probe(path, std::ios::binary);
        if (!probe)
            return 0;
        if (!state_file_complete(path))
            return -1;
    }
    std::ifstream in(path);
    if (!in)
        return 0;
    std::string word, mark;
    int version = 0, n = 0, k = 0;
    long long count = 0;
    if (!(in >> word >> version) || word != "FABGEN-STATE" || (version != 1 && version != 2))
        return -1;
    if (!(in >> word >> n >> k >> mark) || word != "universe")
        return -1;
    char expected[32];
    snprintf(expected, sizeof expected, "%016llx", static_cast<unsigned long long>(g_universe_mark));
    if (n != U.n || k != U.k || mark != expected)
        return -2;
    if (!(in >> word >> state.resumes) || word != "resumes" || state.resumes < 0 || state.resumes > 1000000)
        return -1;
    if (!(in >> word >> state.orbit_done >> state.points_done) || word != "descents" || state.orbit_done < 0
        || state.points_done < 0)
        return -1;
    if (!(in >> word >> count) || word != "bases" || count < 0 || count > 10000000)
        return -1;
    for (long long b = 0; b < count; b++) {
        SavedBase sb;
        int size = 0;
        long long decided = 0, rows = 0, orows = 0;
        if (!(in >> word >> sb.name >> size >> sb.stage >> decided >> rows) || word != "base")
            return -1;
        if (version >= 2 && !(in >> sb.ostage >> orows))
            return -1;
        if (sb.ostage < 0 || orows < 0 || orows > 2000000000LL)
            return -1;
        if (size < 1 || size > U.n || decided < 0 || rows < 0 || decided > 2000000000LL || rows > 2000000000LL)
            return -1;
        if (!((sb.stage >= 0 && sb.stage <= 6) || sb.stage == 99))
            return -1;
        if (!(in >> word) || word != "origin")
            return -1;
        std::getline(in, sb.origin);
        while (!sb.origin.empty() && (sb.origin.back() == '\r' || sb.origin.back() == ' '))
            sb.origin.pop_back();
        if (!sb.origin.empty() && sb.origin[0] == ' ')
            sb.origin.erase(0, 1);
        sb.vertex.resize(static_cast<size_t>(size));
        for (int i = 0; i < size; i++) {
            if (!(in >> sb.vertex[i]) || sb.vertex[i] < 0 || sb.vertex[i] >= U.n
                || (i && sb.vertex[i] <= sb.vertex[i - 1]))
                return -1;
        }
        if (!(in >> word) || word != "d")
            return -1;
        for (long long i = 0; i < decided; i++) {
            if (!(in >> word) || word.size() != 16 || word.find_first_not_of("0123456789abcdef") != std::string::npos)
                return -1;
            sb.decided.push_back(strtoull(word.c_str(), nullptr, 16));
        }
        for (long long i = 0; i < rows; i++) {
            int hole = 0;
            std::string text;
            if (!(in >> hole >> text))
                return -1;
            sb.rows.push_back({hole, text});
        }
        for (long long i = 0; i < orows; i++) {
            int orbit = 0;
            std::string text;
            if (!(in >> orbit >> text))
                return -1;
            sb.orows.push_back({orbit, text});
        }
        state.bases.push_back(std::move(sb));
    }
    if (!(in >> word))
        return -1;
    if (word == "deferred") {
        long long count_d = 0;
        if (!(in >> count_d) || count_d < 0 || count_d > 100000000LL)
            return -1;
        for (long long i = 0; i < count_d; i++) {
            SavedDeferred d;
            int smaller = 0, size = 0;
            if (!(in >> word >> d.name >> d.base >> d.move >> smaller))
                return -1;
            if (word == "w") {
                if (!(in >> size) || size < 1 || size > U.n)
                    return -1;
            } else if (word == "w2") {
                int has_first = 0, exhausted = 0;
                if (!(in >> has_first >> d.first_nodes >> d.first_seconds >> exhausted >> size))
                    return -1;
                if ((has_first != 0 && has_first != 1) || (exhausted != 0 && exhausted != 1)
                    || !std::isfinite(d.first_seconds) || d.first_seconds < 0.0 || size < 1 || size > U.n)
                    return -1;
                d.has_first_refusal = has_first != 0;
                d.local_attempts_exhausted = exhausted != 0;
            } else {
                return -1;
            }
            for (char &ch : d.move)
                if (ch == '_')
                    ch = ' ';
            d.smaller = smaller != 0;
            d.vertices.resize(static_cast<size_t>(size));
            for (int j = 0; j < size; j++)
                if (!(in >> d.vertices[j]) || d.vertices[j] < 0 || d.vertices[j] >= U.n
                    || (j && d.vertices[j] <= d.vertices[j - 1]))
                    return -1;
            state.deferred.push_back(std::move(d));
        }
        if (!(in >> word))
            return -1;
    }
    if (word != "end")
        return -1;
    return 1;
}

bool add_orow(Base &b, int oi, const Row &row);

// An orbit row as text ('.' on the orbit's vertices) joins the bank of that orbit if it is proper.
bool take_orow(Base &b, int orbit, const std::string &text) {
    if (!b.symmetric || static_cast<int>(text.size()) != b.n())
        return false;
    const auto at = std::find(b.borbit.begin(), b.borbit.end(), orbit);
    if (at == b.borbit.end())
        return false;
    Row row(b.n(), 255);
    for (int i = 0; i < b.n(); i++) {
        const char ch = text[i];
        if (ch == '.')
            continue;
        if (ch < '0' || ch >= '0' + U.k)
            return false;
        row[i] = static_cast<uint8_t>(ch - '0');
    }
    return add_orow(b, static_cast<int>(at - b.borbit.begin()), row); // checks the orbit's vertices and every edge
}

// A stored row as text (one character per base vertex in increasing universe order, '.' at the hole) joins the bank
// if it is well-formed and proper on every edge.
bool take_row(Base &b, int hole_vertex, const std::string &text) {
    const auto at = std::lower_bound(b.vertex.begin(), b.vertex.end(), hole_vertex);
    if (at == b.vertex.end() || *at != hole_vertex || static_cast<int>(text.size()) != b.n())
        return false;
    const int hole = static_cast<int>(at - b.vertex.begin());
    Row row(b.n(), 255);
    for (int i = 0; i < b.n(); i++) {
        const char ch = text[i];
        if (i == hole) {
            if (ch != '.')
                return false;
            continue;
        }
        if (ch < '0' || ch >= '0' + U.k)
            return false;
        row[i] = static_cast<uint8_t>(ch - '0');
    }
    return add_row(b, hole, row); // add_row checks every edge
}

bool add_orow(Base &b, int oi, const Row &row);

// Carried-over orbit row from .fgu `orows` section: `rep_vertex` is any universe vertex in the hole orbit.
bool take_orow_by_vertex(Base &b, int rep_vertex, const std::string &text) {
    if (!b.symmetric || static_cast<int>(text.size()) != b.n() || rep_vertex < 0 || rep_vertex >= U.n)
        return false;
    const int o = g_orbit_of[rep_vertex];
    const auto it = std::find(b.borbit.begin(), b.borbit.end(), o);
    if (it == b.borbit.end())
        return false;
    const int oi = static_cast<int>(it - b.borbit.begin());
    Row row(b.n(), 255);
    for (int i = 0; i < b.n(); i++) {
        const char ch = text[i];
        if (ch == '.') {
            row[i] = 255;
            continue;
        }
        if (ch < '0' || ch >= '0' + U.k)
            return false;
        row[i] = static_cast<uint8_t>(ch - '0');
    }
    return add_orow(b, oi, row);
}

Base *register_find(Base *parent, const std::vector<int> &vertices, const char *move, const Verdict &first,
                    const std::string *preserve_name = nullptr);
void conclude(const std::vector<int> &vertices, size_t edges, const std::string &base, const char *move,
              const Verdict &v, double limit);

// Optional GPU screening. Only a valid coloring settles a candidate.
// An unsuccessful or interrupted attempt leaves the case for CPU search.
struct GpuJob {
    uint64_t key; // set_key of the candidate's vertex set
    int n;
    std::vector<std::pair<int, int>> edges; // local numbering, as induce() gives it
};

struct GpuScreen {
    std::atomic<bool> on{false};
    std::atomic<bool> started{false}; // set once when the worker starts, never cleared
    bool metal = false;               // mtl_colour (else gpu_colour)
    std::string tool;
    std::mutex guard;
    std::condition_variable wake;
    std::deque<GpuJob> high, low;              // hard lists first, then the long-limit queue
    std::unordered_set<uint64_t> queued, done; // done: settled by the CPU or by the GPU (no call needed)
    std::unordered_map<uint64_t, std::vector<uint8_t>> coloured;
    std::unordered_set<uint64_t> tried; // calls that ended (for --test-gpu-first only)
    uint64_t running = 0;               // key of the call in progress (0 = none)
    long calls = 0, hits = 0, misses = 0, failures = 0, capped = 0, wrong = 0, used = 0, rests = 0;
    double busy = 0, rest_seconds = 0;
    bool stop = false;
    std::thread worker;
};

GpuScreen GS;

// Read <member>.npy (uint8, 2-D, C order) from a stored .npz, as gpu_colour and mtl_colour write it (the reader of
// gpu_colour.cu, kept the same).
bool read_npz_u8(const std::string &path, const std::string &member, std::vector<uint8_t> &data, size_t &rows,
                 size_t &cols) {
    std::ifstream f(path, std::ios::binary);
    if (!f)
        return false;
    std::string buf((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    auto rd16 = [&](size_t o) -> uint32_t {
        return o + 2 <= buf.size()
                   ? static_cast<uint8_t>(buf[o]) | (static_cast<uint32_t>(static_cast<uint8_t>(buf[o + 1])) << 8)
                   : 0;
    };
    auto rd32 = [&](size_t o) -> uint32_t {
        return rd16(o) | (rd16(o + 2) << 16);
    };
    auto rd64 = [&](size_t o) -> uint64_t {
        return rd32(o) | (static_cast<uint64_t>(rd32(o + 4)) << 32);
    };
    size_t off = 0;
    while (off + 30 <= buf.size() && rd32(off) == 0x04034b50) {
        const uint32_t flags = rd16(off + 6), method = rd16(off + 8), nlen = rd16(off + 26), xlen = rd16(off + 28);
        uint64_t csize = rd32(off + 18);
        const std::string name = buf.substr(off + 30, nlen);
        const size_t xo = off + 30 + nlen, dat = xo + xlen;
        for (size_t e = xo; e + 4 <= dat;) {
            const uint32_t id = rd16(e), sz = rd16(e + 2);
            if (id == 1 && sz >= 16 && csize == 0xFFFFFFFFu)
                csize = rd64(e + 4 + 8);
            e += 4 + sz;
        }
        if (name == member + ".npy") {
            if (method != 0 || dat + 10 > buf.size() || buf.compare(dat, 6, "\x93NUMPY") != 0)
                return false;
            const uint32_t major = static_cast<uint8_t>(buf[dat + 6]);
            const size_t hl = major == 1 ? rd16(dat + 8) : rd32(dat + 8), ho = dat + (major == 1 ? 10 : 12);
            if (ho + hl > buf.size())
                return false;
            const std::string hdr = buf.substr(ho, hl);
            if (hdr.find("u1'") == std::string::npos || hdr.find("'fortran_order': False") == std::string::npos)
                return false;
            const size_t sp = hdr.find("'shape': (");
            if (sp == std::string::npos)
                return false;
            unsigned long long r = 0, c = 0;
            if (sscanf(hdr.c_str() + sp + 10, "%llu, %llu", &r, &c) != 2)
                return false;
            // bounds checked without overflow before any read
            if (r > (1ULL << 24) || c > (1ULL << 24))
                return false;
            rows = static_cast<size_t>(r);
            cols = static_cast<size_t>(c);
            const size_t d0 = ho + hl;
            if (d0 > buf.size() || (cols && rows > (buf.size() - d0) / cols))
                return false;
            data.assign(buf.begin() + static_cast<std::ptrdiff_t>(d0),
                        buf.begin() + static_cast<std::ptrdiff_t>(d0 + rows * cols));
            return true;
        }
        if (flags & 8)
            return false;
        off = dat + csize;
    }
    return false;
}

// Run a program (no shell, no console window) with stdout and stderr into `log`, for at most `cap` seconds of wall
// clock; `poll` is called every 100 ms (it may ask the tool to stop through its STOP file, or return true to end the
// process at once).  Beyond the cap the process is ended.  Returns the exit code, -1 if it could not start, -2 if it
// was ended at the cap, -3 if poll ended it.
#ifdef _WIN32
// one argument for a Windows command line, as the C runtime parses it back (backslashes before a quote are doubled)
std::string windows_quote(const std::string &a) {
    if (!a.empty() && a.find_first_of(" \t\"") == std::string::npos)
        return a;
    std::string q = "\"";
    size_t slashes = 0;
    for (char ch : a) {
        if (ch == '\\') {
            slashes++;
            continue;
        }
        if (ch == '"')
            q.append(2 * slashes + 1, '\\');
        else
            q.append(slashes, '\\');
        slashes = 0;
        q += ch;
    }
    q.append(2 * slashes, '\\');
    return q + "\"";
}
#endif

int run_tool(const std::vector<std::string> &args, const std::string &log, double cap,
             const std::function<bool()> &poll) {
    const auto t0 = std::chrono::steady_clock::now();
    auto elapsed = [&] {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    };
#ifdef _WIN32
    std::string line;
    for (const std::string &a : args)
        line += (line.empty() ? "" : " ") + windows_quote(a);
    SECURITY_ATTRIBUTES sa{sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE};
    HANDLE out = CreateFileA(log.c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, CREATE_ALWAYS,
                             FILE_ATTRIBUTE_NORMAL, nullptr);
    if (out == INVALID_HANDLE_VALUE)
        return -1;
    STARTUPINFOA si{};
    si.cb = sizeof si;
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput = nullptr;
    si.hStdOutput = out;
    si.hStdError = out;
    PROCESS_INFORMATION pi{};
    std::vector<char> buffer(line.begin(), line.end());
    buffer.push_back('\0');
    if (!CreateProcessA(nullptr, buffer.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi)) {
        CloseHandle(out);
        return -1;
    }
    int result = -2;
    for (;;) {
        if (WaitForSingleObject(pi.hProcess, 100) == WAIT_OBJECT_0) {
            DWORD code = 0;
            GetExitCodeProcess(pi.hProcess, &code);
            result = static_cast<int>(code);
            break;
        }
        if (poll()) {
            TerminateProcess(pi.hProcess, 98);
            WaitForSingleObject(pi.hProcess, 10000);
            result = -3;
            break;
        }
        if (elapsed() > cap) {
            TerminateProcess(pi.hProcess, 99);
            WaitForSingleObject(pi.hProcess, 10000);
            break;
        }
    }
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    CloseHandle(out);
    return result;
#else
    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_addopen(&fa, 1, log.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    posix_spawn_file_actions_adddup2(&fa, 1, 2);
    std::vector<char *> argv;
    for (const std::string &a : args)
        argv.push_back(const_cast<char *>(a.c_str()));
    argv.push_back(nullptr);
    pid_t pid = 0;
    const int rc = posix_spawnp(&pid, argv[0], &fa, nullptr, argv.data(), environ);
    posix_spawn_file_actions_destroy(&fa);
    if (rc != 0)
        return -1;
    for (;;) {
        int status = 0;
        const pid_t w = waitpid(pid, &status, WNOHANG);
        if (w == pid)
            return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
        if (w < 0)
            return -1;
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        const bool end_now = poll();
        if (end_now || elapsed() > cap) {
            kill(pid, SIGTERM);
            for (int i = 0; i < 25 && waitpid(pid, &status, WNOHANG) == 0; i++)
                std::this_thread::sleep_for(std::chrono::milliseconds(200));
            if (waitpid(pid, &status, WNOHANG) == 0) {
                kill(pid, SIGKILL);
                waitpid(pid, &status, 0);
            }
            return end_now ? -3 : -2;
        }
    }
#endif
}

// The reading of the GPU (degrees C) by nvidia-smi, or -1 when there is none (Metal, no nvidia-smi).
// Each reading starts a process. Cache it for 15 seconds unless a fresh value is requested.
int gpu_temperature(bool fresh = false) {
    if (GS.metal || S.gpu_max_temp <= 0)
        return -1;
    static double last_at = -1e9;
    static int last = -1;
    const double now = elapsed_now();
    if (!fresh && now - last_at < 15)
        return last;
    last_at = now;
    const std::string file = S.out + "/gpu/temperature.txt";
    const int rc = run_tool({"nvidia-smi", "-i", std::to_string(S.gpu_device), "--query-gpu=temperature.gpu",
                             "--format=csv,noheader,nounits"},
                            file, 15, [] {
                                return false;
                            });
    std::ifstream f(file);
    int t = -1;
    last = (rc == 0 && (f >> t)) ? t : -1;
    return last;
}

// One call of the tool on one graph.  Returns 1 with a colouring checked on every edge, 0 if none came back, -1 if
// the tool failed (could not start, wrote nothing usable, returned a colouring that is not proper), -2 if it was
// ended at --gpu-call-cap.
int gpu_call(const GpuJob &job, int k, double seconds, const std::string &dir, std::vector<uint8_t> &colour) {
    namespace fs = std::filesystem;
    std::error_code ec;
    // a fresh output folder per call (a file left by an earlier call is never read)
    static unsigned long long serial = 0;
    const std::string out = dir + "/out" + std::to_string(++serial), edges_path = dir + "/G.edges",
                      log = dir + "/tool.log";
    fs::remove_all(dir + "/out" + std::to_string(serial - 1), ec);
    fs::remove_all(out, ec);
    fs::create_directories(dir, ec);
    {
        std::ofstream f(edges_path);
        for (const auto &e : job.edges)
            f << e.first << " " << e.second << "\n";
    }
    char buf[64];
    std::vector<std::string> args{GS.tool, "colour", edges_path, out, "--k=" + std::to_string(k)};
    snprintf(buf, sizeof buf, "--seconds=%.1f", seconds);
    args.push_back(buf);
    args.push_back("--seed=" + std::to_string((job.key & 0x7FFFFFFFULL) + 1));
    if (GS.metal)
        args.push_back("--stop-after=1");
    else {
        args.push_back("--report=0.25"); // the first colouring is seen within 0.25 s
        args.push_back("--max-rows=4");
        args.push_back("--device=" + std::to_string(S.gpu_device));
        snprintf(buf, sizeof buf, "--duty=%.2f", std::min(1.0, std::max(0.05, S.gpu_duty)));
        args.push_back(buf);
        // fabgen needs one colouring, not statistics: small dedupe tables (instead of
        // 256 + 64 MB cleared per call), a small copy buffer, no nvidia-smi power sampling, and n given (isolated tops)
        args.push_back("--hash-log2=10");
        args.push_back("--pair-hash-log2=10");
        args.push_back("--colour-buf=64");
        args.push_back("--power-every=0");
        args.push_back("--n=" + std::to_string(job.n));
    }
    { // --gpu-args: extra options, split at spaces
        std::istringstream extra(S.gpu_args);
        std::string a;
        while (extra >> a)
            args.push_back(a);
    }
    bool stop_written = false;
    auto poll = [&]() -> bool {
        bool stop_now = false, settled = false;
        {
            std::lock_guard<std::mutex> lock(GS.guard);
            stop_now = GS.stop;
            settled = GS.done.count(job.key) > 0; // the CPU settled the candidate meanwhile: no need to go on
        }
        if (GS.metal)
            return stop_now || settled; // mtl_colour has no STOP file: end it
        if (stop_written)
            return false;
        if (!stop_now && !settled) {
            // gpu_colour: stop at the first verified colouring (progress.tsv, column verified_colourings)
            std::ifstream p(out + "/progress.tsv");
            std::string line, last;
            while (std::getline(p, line))
                if (!line.empty())
                    last = line;
            if (!last.empty() && last[0] >= '0' && last[0] <= '9') {
                std::istringstream fields(last);
                std::string field;
                int column = 0;
                while (std::getline(fields, field, '\t')) {
                    if (column == 8 && atoll(field.c_str()) > 0)
                        stop_now = true;
                    column++;
                }
            }
        }
        if (stop_now || settled) {
            std::ofstream(out + "/STOP") << "fabgen\n";
            stop_written = true;
        }
        return false;
    };
    const double cap = S.gpu_call_cap > 0 ? S.gpu_call_cap : seconds + 20;
    const int rc = run_tool(args, log, cap, poll);
    if (rc == -2)
        return -2;
    std::vector<uint8_t> data;
    size_t rows = 0, cols = 0;
    if (!read_npz_u8(out + "/colourings.npz", "cols", data, rows, cols))
        return rc == -3 ? 0 : -1; // ended early on purpose: no answer
    if (rows == 0)
        return rc == 0 || rc == -3 ? 0 : -1;
    if (cols > static_cast<size_t>(job.n))
        return -1;
    colour.assign(job.n, 0); // vertices the tool did not see (above its largest id) are isolated
    for (size_t v = 0; v < cols; v++)
        colour[v] = data[v];
    for (int v = 0; v < job.n; v++)
        if (colour[v] >= k)
            return -1;
    for (const auto &e : job.edges)
        if (colour[e.first] == colour[e.second])
            return -1;
    return 1;
}

// Sleep for `seconds`, waking early when the run ends.  Returns false if it ended.
bool gpu_rest(double seconds) {
    const auto until =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(static_cast<long long>(seconds * 1000));
    while (std::chrono::steady_clock::now() < until) {
        {
            std::lock_guard<std::mutex> lock(GS.guard);
            if (GS.stop)
                return false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
    }
    return true;
}

// Enforce the configured time, temperature, duty cycle and failure limits.
// Repeated failures disable the accelerator for the remainder of this run.
void gpu_worker() {
    const std::string dir = S.out + "/gpu";
    for (;;) {
        GpuJob job;
        {
            std::unique_lock<std::mutex> lock(GS.guard);
            GS.wake.wait(lock, [] {
                return GS.stop || !GS.high.empty() || !GS.low.empty();
            });
            if (GS.stop)
                return;
            std::deque<GpuJob> &q = GS.high.empty() ? GS.low : GS.high;
            job = std::move(q.front());
            q.pop_front();
            GS.queued.erase(job.key);
            if (GS.done.count(job.key))
                continue; // the CPU settled it meanwhile
            GS.running = job.key;
        }
        int t = gpu_temperature();
        if (t >= S.gpu_max_temp && S.gpu_max_temp > 0) {
            say("GPU screen: %d C (limit %d C, --gpu-max-temp): resting until %d C", t, S.gpu_max_temp,
                S.gpu_max_temp - 5);
            const auto rest0 = std::chrono::steady_clock::now();
            while (t >= S.gpu_max_temp - 5) {
                if (!gpu_rest(10))
                    return;
                t = gpu_temperature(true);
                if (t < 0)
                    break;
            }
            const double rested = std::chrono::duration<double>(std::chrono::steady_clock::now() - rest0).count();
            std::lock_guard<std::mutex> lock(GS.guard);
            GS.rests++;
            GS.rest_seconds += rested;
            if (GS.done.count(job.key)) {
                GS.running = 0;
                continue;
            } // settled by the CPU during the rest
        }
        std::vector<uint8_t> colour;
        const auto t0 = std::chrono::steady_clock::now();
        const int r = gpu_call(job, U.k, S.gpu_seconds, dir, colour);
        const double took = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        bool give_up = false;
        long calls_now = 0, failures_now = 0;
        {
            std::lock_guard<std::mutex> lock(GS.guard);
            calls_now = ++GS.calls;
            GS.busy += took;
            GS.running = 0;
            // every call is remembered, so the same candidate (same seed) is never queued
            // again after a miss; a late colouring of a candidate the CPU settled meanwhile is not kept
            GS.tried.insert(job.key);
            if (r == 1) {
                GS.hits++;
                if (!GS.done.count(job.key) && GS.coloured.size() < 1000000)
                    GS.coloured[job.key] = colour;
            } else if (r == 0)
                GS.misses++;
            else {
                GS.failures++;
                if (r == -2)
                    GS.capped++;
            }
            failures_now = GS.failures;
            if (GS.failures >= S.gpu_max_failures) {
                give_up = true;
                GS.on = false;
                GS.high.clear();
                GS.low.clear();
                GS.queued.clear();
            }
        }
        if (r < 0)
            say("GPU screen: call %ld %s (see %s/tool.log)", calls_now,
                r == -2 ? "reached --gpu-call-cap and was ended" : "failed", dir.c_str());
        if (give_up) {
            say("GPU screen: %ld failed calls (--gpu-max-failures=%d): switched off; the run goes on on the CPU only",
                failures_now, S.gpu_max_failures);
            return;
        }
        if (GS.metal && S.gpu_duty > 0 && S.gpu_duty < 1 && !gpu_rest(took * (1 - S.gpu_duty) / S.gpu_duty))
            return;
    }
}

// Start: find the tool, run the self-test (K_k plus a path: k-colourable), start the worker.  Returns false only for
// --gpu=on with a failed test.
bool gpu_start(const char *argv0) {
    namespace fs = std::filesystem;
    if (S.gpu_mode == "off") {
        say("GPU screen: off (--gpu=off): CPU only");
        return true;
    }
    std::string tool = S.gpu_tool;
    if (tool.empty()) {
        std::error_code ec;
        fs::path here = fs::path(argv0).parent_path();
        if (here.empty())
            here = fs::current_path(ec);
        for (const char *name : {"gpu_colour.exe", "gpu_colour"}) {
            if (fs::exists(here / name, ec)) {
                tool = (here / name).string();
                break;
            }
        }
    }
    if (tool.empty()) {
        say("GPU screen: not used (no gpu_colour beside fabgen, no --gpu-tool): CPU only");
        return S.gpu_mode != "on";
    }
    GS.tool = tool;
    GS.metal = fs::path(tool).filename().string().find("mtl") != std::string::npos;
    GpuJob test;
    test.key = 12345;
    test.n = U.k + 6;
    for (int a = 0; a < U.k; a++)
        for (int b = a + 1; b < U.k; b++)
            test.edges.push_back({a, b});
    for (int v = U.k - 1; v + 1 < test.n; v++)
        test.edges.push_back({v, v + 1});
    std::vector<uint8_t> colour;
    const auto t0 = std::chrono::steady_clock::now();
    const int r = gpu_call(test, U.k, std::min(3.0, S.gpu_seconds), S.out + "/gpu", colour);
    const double took = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (r != 1) {
        say("GPU screen: not used: the self-test of %s %s (see %s/gpu/tool.log): CPU only", tool.c_str(),
            r == 0 ? "found no colouring of K_k plus a path" : "failed", S.out.c_str());
        return S.gpu_mode != "on";
    }
    GS.on = true;
    GS.started = true;
    GS.worker = std::thread(gpu_worker);
    say("GPU screen: on (%s, %s; self-test %.1f s): candidates the walkers could not colour go to the GPU (at most %.0f s each) while the CPU works on others; every GPU colouring is checked here on every edge",
        tool.c_str(), GS.metal ? "Metal" : "CUDA", took, S.gpu_seconds);
    return true;
}

void gpu_stop() {
    if (!GS.worker.joinable())
        return;
    {
        std::lock_guard<std::mutex> lock(GS.guard);
        GS.stop = true;
    }
    GS.wake.notify_all();
    GS.worker.join();
}

void gpu_submit(uint64_t key, const Local &local, bool high) {
    if (!GS.on || local.edges.empty())
        return; // (a graph without edges: the tools refuse it; the CPU colours it)
    std::lock_guard<std::mutex> lock(GS.guard);
    if (!GS.on || GS.queued.count(key) || GS.done.count(key) || GS.coloured.count(key) || GS.tried.count(key)
        || GS.running == key)
        return;
    if (GS.tried.size() > 4000000)
        GS.tried.clear();
    GpuJob job{key, static_cast<int>(local.vertex.size()), local.edges};
    (high ? GS.high : GS.low).push_back(std::move(job));
    GS.queued.insert(key);
    GS.wake.notify_one();
}

void gpu_settled(uint64_t key) {
    if (!GS.on)
        return;
    std::lock_guard<std::mutex> lock(GS.guard);
    if (GS.done.size() > 4000000)
        GS.done.clear();
    GS.done.insert(key);
    GS.coloured.erase(key);
}

// A colouring the GPU found for this vertex set, checked again on every edge of `local`.
bool gpu_take(uint64_t key, const Local &local, std::vector<uint8_t> &colour) {
    if (!GS.started.load())
        return false; // the screen never ran: nothing to look up
    {
        std::lock_guard<std::mutex> lock(GS.guard);
        const auto it = GS.coloured.find(key);
        if (it == GS.coloured.end())
            return false;
        colour = it->second;
        GS.coloured.erase(it);
        GS.done.insert(key);
    }
    if (colour.size() != local.vertex.size() || !proper(local, colour, U.k)) {
        std::lock_guard<std::mutex> lock(GS.guard);
        GS.wrong++;
        return false;
    }
    std::lock_guard<std::mutex> lock(GS.guard);
    GS.used++;
    return true;
}

std::string gpu_status_line() {
    if (!GS.started.load())
        return "";
    std::lock_guard<std::mutex> lock(GS.guard);
    char text[400];
    snprintf(
        text, sizeof text,
        "%s: %ld calls (%.0f s busy), coloured %ld (used %ld), no colouring %ld, failed %ld (%ld at the cap); waiting %zu + %zu; heat rests %ld (%.0f s)",
        GS.on ? "on" : "SWITCHED OFF", GS.calls, GS.busy, GS.hits, GS.used, GS.misses, GS.failures, GS.capped,
        GS.high.size(), GS.low.size(), GS.rests, GS.rest_seconds);
    return text;
}

bool gpu_has(uint64_t key) {
    if (!GS.started.load())
        return false; // the screen never ran: nothing to look up
    std::lock_guard<std::mutex> lock(GS.guard);
    return GS.coloured.count(key) > 0;
}

// --test-gpu-first: wait until the GPU has answered for this key (or is off), at most the call cap plus 10 s.
void gpu_wait_for(uint64_t key) {
    if (!S.test_gpu_first || !GS.started.load())
        return;
    const double cap = (S.gpu_call_cap > 0 ? S.gpu_call_cap : S.gpu_seconds + 20) + 10;
    const auto t0 = std::chrono::steady_clock::now();
    for (;;) {
        {
            std::lock_guard<std::mutex> lock(GS.guard);
            if (!GS.on || GS.coloured.count(key) || GS.tried.count(key) || (!GS.queued.count(key) && GS.running != key))
                return;
        }
        if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > cap)
            return;
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
}

// The CPU takes a hard list from its end when the GPU screens it from its front.
template <class T> std::vector<T> cpu_order(const std::vector<T> &list) {
    if (!GS.on)
        return list;
    return std::vector<T>(list.rbegin(), list.rend());
}

// Tiers of the solver limit as callers name them: the quick limit (--quick, switched off for the rest of a stage when it
// rarely settles anything) and the middle limit (mid_for: follows the measured refusals).  The long limit is passed as
// seconds (S.hard).
const double kTierQuick = -1.0, kTierMid = -2.0;

bool probe_child(Base &child);
bool deferred_tick();
bool g_last_pending = false; // the last register_find kept the graph waiting (one refusal only, no second verdict)
void keep_waiting(Base *parent, const std::vector<int> &vertices, const char *move, const Verdict *first = nullptr,
                  bool local_exhausted = false, const std::string *preserve_name = nullptr);

// the solver limit for a tier (or the seconds given), and the bookkeeping of the quick tier after a call
double tier_limit(double tier, size_t n) {
    return tier == kTierQuick ? S.quick : tier == kTierMid ? mid_for(n) : tier;
}

void quick_tier_result(const Base &b, const char *move, const Verdict &verdict) {
    g_quick_calls++;
    if (verdict.code)
        g_quick_verdicts++;
    if (!g_quick_off && g_quick_calls >= 40 && g_quick_verdicts * 10 < g_quick_calls) {
        g_quick_off = true;
        say("%s: %s: the quick limit (%.0f s) settled %ld of %ld candidates in this stage: switched off for the rest of it (the others go to the middle limit directly)",
            b.name.c_str(), move, S.quick, g_quick_verdicts, g_quick_calls);
    }
}

// A candidate (or a hole of the bank) that got no verdict under a solver limit is not given a limit of that length
// again.  Without this, a stage that runs again (after a turn to a smaller graph, or after a restart) repeats the
// walkers, the quick, the middle and the long limit for every candidate that was still open.  Kept per base in memory
// and appended to <out>/tried.tsv (base name, key of the vertex set, seconds), which a later start in the folder reads
// back; state.fgs is not changed.  A longer limit (--hard raised, a larger middle limit) is still given.
FILE *g_tried = nullptr;

bool tried_already(const Base &b, uint64_t key, double limit) {
    // Always record attempts so --skip-tried can reuse the list on restart.
    // Leave the option off when changing the search budget or solver configuration.
    if (!S.skip_tried)
        return false;
    const auto it = b.tried.find(key);
    return it != b.tried.end() && it->second >= 0.999 * limit;
}

void note_no_verdict(Base &b, uint64_t key, double limit) {
    if (g_stop_asked.load())
        return; // the call was cut by a stop request: it says nothing
    double &longest = b.tried[key];
    if (limit <= longest)
        return;
    longest = limit;
    if (g_tried) {
        fprintf(g_tried, "%s\t%016llx\t%.3f\n", b.name.c_str(), static_cast<unsigned long long>(key), limit);
        fflush(g_tried);
    }
}

// Decide one candidate.  Returns 1 if it was coloured (rows learnt) or is settled otherwise (an image of a settled or
// listed candidate, a graph found elsewhere), 2 if it is a find, 0 if it went to the hard list.  `tier` is kTierQuick,
// kTierMid or a limit in seconds.
int decide(Base &b, const Candidate &c, const char *move, double tier, std::vector<Candidate> *hard) {
    quiet_point();
    deferred_tick();
    const uint64_t vkey = candidate_set_key(b, c.out, c.in);
    if (is_decided_candidate(b, c.out, c.in, vkey))
        return 1;
    const std::vector<int> vertices = candidate_vertices(b, c);
    const uint64_t canon = canonical(vertices);
    if (g_known.count(canon)) {
        b.decided.insert(vkey);
        return 1;
    }
    if (g_class_coloured.count(canon)) {
        b.decided.insert(vkey);
        g_class_skips++;
        return 1;
    }
    if (hard && class_listed_elsewhere(canon, vkey)) {
        g_class_skips++;
        return 3;
    } // an image is on this stage's hard list
    if (contains_smaller(vertices)) {
        b.decided.insert(vkey);
        return 1;
    } // holds a known smaller graph: nothing new
    const Local local = induce(vertices);
    if (found_elsewhere(vertices.size(), local.edges.size(), canon)) {
        b.decided.insert(vkey);
        g_outside_skips++;
        return 1;
    }
    { // coloured meanwhile by the GPU screen (checked on every edge in gpu_take)
        std::vector<uint8_t> colour;
        if (gpu_take(vkey, local, colour)) {
            learn(b, c, local, colour);
            class_coloured(canon);
            b.decided.insert(vkey);
            return 1;
        }
    }
#ifdef FABSOLVER_V7_BRIDGE
    if (S.word_oracle && g_word_bank_loaded && g_word_bank.k == U.k && b.vertex == g_word_bank_vertices) {
        std::vector<int> base_idx(U.n, -1);
        for (int i = 0; i < b.n(); i++)
            base_idx[b.vertex[i]] = i;
        sc::CandidateAttachment att;
        att.remove = c.out;
        att.vertices.resize(c.in.size());
        bool valid_sites = true;
        for (size_t i = 0; i < c.in.size(); i++) {
            const int si = c.in[i];
            if (si < 0 || si >= static_cast<int>(b.site.size())) {
                valid_sites = false;
                break;
            }
            const int u = b.site[si];
            for (int nb : U.adj[u]) {
                if (base_idx[nb] >= 0)
                    att.vertices[i].push_back(base_idx[nb]);
            }
            for (size_t j = i + 1; j < c.in.size(); j++) {
                const int sj = c.in[j];
                if (sj < 0 || sj >= static_cast<int>(b.site.size())) {
                    valid_sites = false;
                    break;
                }
                const int w = b.site[sj];
                if (std::find(U.adj[u].begin(), U.adj[u].end(), w) != U.adj[u].end()) {
                    att.internal_edges.emplace_back(static_cast<int>(i), static_cast<int>(j));
                }
            }
            if (!valid_sites)
                break;
        }
        if (valid_sites) {
            sc::OracleOptions oopt;
            oopt.short_circuit = true;
            oopt.node_limit = 16384;
            const sc::OracleResult ores = sc::eval_word_oracle(g_word_bank, att, oopt);
            if (ores.status == 1) {
                class_coloured(canon);
                b.decided.insert(vkey);
                g_oracle_pruned++;
                if ((g_oracle_pruned & 4095ULL) == 1ULL) {
                    say("word-oracle: pruned=%llu candidates", static_cast<unsigned long long>(g_oracle_pruned));
                }
                return 1;
            }
        }
    }
#endif
    // start colourings for the walkers: rows of the removed vertices
    std::vector<int> local_of(U.n, -1);
    for (size_t i = 0; i < local.vertex.size(); i++)
        local_of[local.vertex[i]] = static_cast<int>(i);
    const bool quick_tier = tier == kTierQuick;
    const double time_limit = tier_limit(tier, vertices.size());
    if (!S.test_gpu_first && tried_already(b, vkey, time_limit)) { // no verdict under such a limit before: not again
        if (hard) {
            hard->push_back(c);
            class_list(canon, vkey);
            gpu_submit(vkey, local, true);
        }
        return 0;
    }
    const bool solver_first = S.solver_first && quick_tier && !g_quick_off && !S.test_gpu_first; // fg37
    auto walk = [&]() -> bool {
        std::vector<std::vector<uint8_t>> starts;
        for (int hole : c.out) {
            for (int pick = 0; pick < 4 && !b.rows[hole].empty(); pick++) {
                const Row &row = b.rows[hole][g_rng.below(static_cast<int>(b.rows[hole].size()))];
                std::vector<uint8_t> start(local.vertex.size(), 255);
                for (int i = 0; i < b.n(); i++)
                    if (row[i] != 255 && local_of[b.vertex[i]] >= 0)
                        start[local_of[b.vertex[i]]] = row[i];
                starts.push_back(start);
            }
        }
        std::vector<uint8_t> colour;
        if (!S.test_gpu_first
            && walkers(local, U.k, starts, S.walk, colour)) { // (the test aid leaves colouring to the GPU)
            learn(b, c, local, colour);
            class_coloured(canon);
            b.decided.insert(vkey);
            return true;
        }
        return false;
    };
    if (!solver_first && walk())
        return 1;
    if (quick_tier && (g_quick_off || S.test_gpu_first) && hard) {
        hard->push_back(c);
        class_list(canon, vkey);
        gpu_submit(vkey, local, true);
        return 0;
    }
    if (tier == kTierMid && S.test_gpu_first) {
        gpu_wait_for(vkey);
        std::vector<uint8_t> colour;
        if (gpu_take(vkey, local, colour)) {
            learn(b, c, local, colour);
            class_coloured(canon);
            b.decided.insert(vkey);
            return 1;
        }
    }
    const Verdict verdict = exact(local, U.k, time_limit, 0);
    conclude(vertices, local.edges.size(), b.name, move, verdict, time_limit);
    if (quick_tier)
        quick_tier_result(b, move, verdict);
    if (verdict.code == 10) {
        learn(b, c, local, verdict.colour);
        class_coloured(canon);
        gpu_settled(vkey);
        b.decided.insert(vkey);
        b.tried.erase(vkey);
        return 1;
    }
    if (verdict.code == 0) {
        if (solver_first && walk())
            return 1; // no verdict under the quick limit: the walkers after all
        note_no_verdict(b, vkey, time_limit);
        if (hard) {
            hard->push_back(c);
            class_list(canon, vkey);
            gpu_submit(vkey, local, true);
        }
        return 0;
    }
    gpu_settled(vkey);
    b.decided.insert(vkey);
    b.tried.erase(vkey);
    Base *child = register_find(&b, vertices, move, verdict);
    if (g_last_pending)
        return 0; // refused once only: it waits in the long-limit queue
    // a relative with as many vertices and fewer edges is the better graph: its cheap stages (the ones that look for a
    // graph with one vertex fewer) run now, inside this stage, instead of after its long hard list
    if (child && child->n() == b.n() && child->graph.edges.size() < b.graph.edges.size())
        probe_child(*child);
    return 2;
}

Base *register_find(Base *parent, const std::vector<int> &vertices, const char *move, const Verdict &first,
                    const std::string *preserve_name) {
    g_last_pending = false;
    const uint64_t canon = canonical(vertices);
    if (first.code == 20 && first.seconds > 0)
        note_refusal(vertices.size(), first.seconds);
    if (g_known.count(canon))
        return nullptr; // reached before by another route
    const Local local = induce(vertices);
    if (found_elsewhere(vertices.size(), local.edges.size(), canon)) {
        say("    %zu vertices / %zu edges by \"%s\": refused here too, but known.tsv says another run found it: left to that run",
            vertices.size(), local.edges.size(), move);
        g_known.insert(canon);
        g_outside_skips++;
        return nullptr;
    }
    say("*** NOT_COLOURABLE: %zu vertices / %zu edges by \"%s\" from %s (%llu nodes, %.0f s); second run on a renumbered copy ...",
        vertices.size(), local.edges.size(), move, parent ? parent->name.c_str() : "-", first.nodes, first.seconds);
    const double second_limit = std::max(3 * first.seconds + 600, S.hard);
    {
        std::lock_guard<std::mutex> lock(P.guard);
        P.solver_what = "second run of a refusal, renumbered copy; first run "
                        + std::to_string(static_cast<long>(first.seconds)) + " s";
    }
    const Verdict second = exact(local, U.k, second_limit, 0x9E3779B97F4A7C15ULL ^ (g_rng.next() | 1ULL));
    {
        std::lock_guard<std::mutex> lock(P.guard);
        P.solver_what.clear();
    }
    conclude(vertices, local.edges.size(), parent ? parent->name : "-", "second run on a renumbered copy", second,
             second_limit);
    if (second.code == 10) {
        say("Inconsistent results on %zu vertices. A second search found a colouring. No result saved.",
            vertices.size());
        fflush(nullptr);
        _Exit(4); // without destructors: the ticker thread is still running
    }
    if (second.code != 20) {
        // Promote the candidate only after two completed negative decisions.
        const bool cut =
            g_stop_asked.load(); // ended by a stop request: the second run is still owed, here, after the restart
        say("    %zu vertices / %zu edges by \"%s\": the second run %s: kept as a waiting candidate (not a find, not a base)",
            vertices.size(), local.edges.size(), move,
            cut ? "was ended by the stop request" : ("gave no verdict within " + span(second_limit)).c_str());
        keep_waiting(parent, vertices, move, &first, !cut, preserve_name);
        g_last_pending = true;
        return nullptr;
    }
    if (found_elsewhere(vertices.size(), local.edges.size(), canon)) {
        // Another run may have reported this graph during the second solve.
        say("    %zu vertices / %zu edges by \"%s\": refused twice here, but known.tsv now says another run found it: left to that run",
            vertices.size(), local.edges.size(), move);
        g_known.insert(canon);
        g_outside_skips++;
        return nullptr;
    }
    char name[96];
    snprintf(name, sizeof name, "g%zu_%zu_%08llx", vertices.size(), local.edges.size(),
             static_cast<unsigned long long>(canon & 0xFFFFFFFFULL));
    { // two graphs with the same short name (32 bits of the class number): the later one gets a suffix
        std::string unique = name;
        for (int extra = 1;; extra++) {
            std::ifstream old(S.out + "/" + unique + ".vtx");
            if (!old)
                break;
            std::vector<int> there;
            int v;
            while (old >> v)
                there.push_back(v);
            std::sort(there.begin(), there.end());
            if (there == vertices)
                break; // the same graph (a restart): the same name
            unique = std::string(name) + "_" + std::to_string(extra);
        }
        snprintf(name, sizeof name, "%s", unique.c_str());
    }
    write_find(name, vertices, local, parent, move, first.nodes, second.nodes, canon);
    say("*** FOUND %s: %zu vertices / %zu edges (second run: %llu nodes, %.0f s)%s", name, vertices.size(),
        local.edges.size(), second.nodes, second.seconds,
        parent && vertices.size() < parent->vertex.size() ? "   <-- ONE VERTEX FEWER THAN ITS PARENT" : "");
    { // the unit edge mark, said gently; the graph is a base all the same
        std::pair<int, int> flaw{-1, -1};
        double flaw_length = 0;
        const long flaws = unit_flaws(vertices, &flaw, &flaw_length);
        if (flaws > 0) {
            g_finds_not_unit++;
            say("    note: %s contains %ld edge%s not of length 1 or vertices at one point (first: %d-%d, length %.6g): "
                "a graph result, not a unit-distance graph (unit=no); worked on as given",
                name, flaws, flaws == 1 ? "" : "s", flaw.first, flaw.second, flaw_length);
        } else if (flaws < 0 && !g_unchecked_noted.exchange(true)) {
            say("    note: the edges of the finds are not checked for unit length in this run (%s): unit=unchecked",
                g_unit.why_not.c_str());
        }
    }
    g_known.insert(canon);
    g_finds++;
    {
        std::lock_guard<std::mutex> lock(P.guard);
        g_finds_shown = g_finds;
    }
    Base *child = make_base(name, vertices, std::string(move) + " from " + (parent ? parent->name : "-"));
    if (parent && !S.solver_first)
        inherit_rows(
            *child,
            *parent); // with --solver-first a bank costs seconds; inherited rows cost about 5 MB per waiting base
    if (child->symmetric)
        say("   %s is a union of %zu orbits: it gets the orbit stages first", name, child->borbit.size());
    if (g_current && vertices.size() < g_current->vertex.size())
        g_turn_now = true;
    save_state_soon();
    return child;
}

// ---------------------------------------------------------------------------------------------------------------
// The stages of one base.  Each returns true if a graph with fewer vertices was found (the caller then turns to it).
// ---------------------------------------------------------------------------------------------------------------

// Stage 0: the bank.  Every hole gets rows; a hole whose graph has no colouring is a find one vertex below.
bool stage_bank(Base &b) {
    const int n = b.n();
    int by_tabu = 0, by_solver = 0, by_kempe = 0, missing = 0, not_critical = 0, left_open = 0;
    setup_base_group(b);
    std::vector<char> hole_rep;
    if (b.base_group.size() > 1) {
        // Expand any pre-loaded rows across U.group first, then solve only one representative hole per orbit.
        for (int hole = 0; hole < n; hole++) {
            const size_t existing = b.rows[hole].size();
            for (size_t r = 0; r < existing; r++) {
                Row copy = b.rows[hole][r];
                add_row_sym(b, hole, copy);
            }
        }
        hole_rep.assign(n, 1);
        for (int hole = 0; hole < n; hole++) {
            for (const auto &perm : b.base_group)
                if (perm[hole] < hole) {
                    hole_rep[hole] = 0;
                    break;
                }
        }
    }
    for (int hole = 0; hole < n; hole++)
        if (b.rows[hole].empty())
            missing++;
    StageScope scope(base_text(b), "bank", n, "holes", kBankLabels);
    if (missing)
        say("%s: bank: %d of %d holes have no row yet", b.name.c_str(), missing, n);
    std::vector<int> hard_holes, with_rows;
    for (int hole = 0; hole < n; hole++)
        if (!b.rows[hole].empty())
            with_rows.push_back(hole);
    int looked = 0;
    for (int pass = 0; pass < 2; pass++) {
        for (int hole = 0; hole < n; hole++) {
            if (!b.rows[hole].empty())
                continue;
            if (!hole_rep.empty() && !hole_rep[hole])
                continue;
            if (pass == 1 && std::find(hard_holes.begin(), hard_holes.end(), hole) == hard_holes.end())
                continue;
            if (pass == 0)
                stage_at(hole, by_tabu, by_solver,
                         static_cast<long>(hard_holes.size())); // progress goes to status.txt, not to the log
            (void)looked;
            quiet_point();
            std::vector<int> vertices;
            for (int i = 0; i < n; i++)
                if (i != hole)
                    vertices.push_back(b.vertex[i]);
            const Local local = induce(vertices);
            if (contains_smaller(vertices)) {
                not_critical++;
                continue;
            } // B - h holds a known smaller graph: no colouring
            const uint64_t hole_key = set_key(vertices);
            const double hole_limit = pass == 0 ? S.mid : S.hard;
            if (tried_already(b, hole_key, hole_limit)) { // no verdict under such a limit when this stage ran before
                if (pass == 0)
                    hard_holes.push_back(hole);
                else {
                    hard_step();
                    left_open++;
                }
                continue;
            }
            bool done = false;
            Verdict verdict;
            if (pass == 0 && S.solver_first)
                verdict = exact(local, U.k, S.quick, 0); // the solver before the walkers
            if (pass == 0 && verdict.code == 0) {
                // start colourings for the walkers: rows of other holes (neighbours of this hole first); each colours
                // everything but one vertex
                std::vector<int> donors;
                for (int w : b.graph.adj[hole])
                    if (!b.rows[w].empty())
                        donors.push_back(w);
                for (int extra = 0; extra < 6 && !with_rows.empty(); extra++)
                    donors.push_back(with_rows[g_rng.below(static_cast<int>(with_rows.size()))]);
                std::vector<std::vector<uint8_t>> starts;
                for (int donor : donors) {
                    if (starts.size() >= 12)
                        break;
                    const Row &row = b.rows[donor][g_rng.below(static_cast<int>(b.rows[donor].size()))];
                    std::vector<uint8_t> start(local.vertex.size(), 255);
                    for (int i = 0, j = 0; i < n; i++) {
                        if (i == hole)
                            continue;
                        if (row[i] != 255)
                            start[j] = row[i];
                        j++;
                    }
                    starts.push_back(start);
                }
                std::vector<uint8_t> colour;
                // five times the usual budget: a slow hole costs the walkers some tens of millions of moves, and the
                // exact solver is the dearer way to find a colouring of "base minus one vertex"
                if (walkers(local, U.k, starts, 5 * S.walk, colour)) {
                    Row row(n, 255);
                    for (int i = 0, j = 0; i < n; i++) {
                        if (i == hole)
                            continue;
                        row[i] = colour[j++];
                    }
                    const long added = add_row_sym(b, hole, row, &with_rows);
                    if (added > 0) {
                        by_tabu += static_cast<int>(added);
                        done = true;
                    }
                }
                if (done)
                    continue;
            }
            if (verdict.code == 0)
                verdict = exact(local, U.k, hole_limit, 0);
            if (verdict.code == 0)
                note_no_verdict(b, hole_key, hole_limit);
            if (pass == 1)
                hard_step();
            if (verdict.code == 10) {
                Row row(n, 255);
                for (int i = 0, j = 0; i < n; i++) {
                    if (i == hole)
                        continue;
                    row[i] = verdict.colour[j++];
                }
                const long added = add_row_sym(b, hole, row, &with_rows);
                by_solver += static_cast<int>(added);
            } else if (verdict.code == 20) {
                // B - h has no colouring: B is not vertex-critical and B - h is a graph of the wanted kind, one vertex
                // below.  It is written out unless it is known already; the other holes are still looked at (they may
                // give other graphs); afterwards this base is retired, because its smaller relatives take over.
                if (!g_known.count(canonical(vertices)))
                    register_find(&b, vertices, "1 out", verdict);
                if (!g_last_pending)
                    not_critical++; // a single refusal does not retire the base
                g_last_pending = false;
            } else if (pass == 0) {
                hard_holes.push_back(hole);
            } else {
                say("%s: hole %d (universe vertex %d): no verdict within %.0f s; the base is used without a row for it",
                    b.name.c_str(), hole, b.vertex[hole], S.hard);
            }
        }
        if (pass == 0 && !hard_holes.empty()) {
            say("%s: bank: %zu holes go to the long limit", b.name.c_str(), hard_holes.size());
            stage_at(n, by_tabu, by_solver, static_cast<long>(hard_holes.size()));
            hard_begin("long limit", static_cast<long>(hard_holes.size()));
        }
    }
    if (g_stop_asked.load())
        quiet_point(); // leaves before the base is retired or its bank counted as ready (the last call may have been cut)
    if (left_open)
        say("%s: bank: %d holes had no verdict within %.0f s when this stage ran before: left without a row (not tried again; tried.tsv)",
            b.name.c_str(), left_open, S.hard);
    if (not_critical) {
        say("%s: NOT vertex-critical: %d of its one-vertex-removed graphs have no colouring; this base is retired in favour of them",
            b.name.c_str(), not_critical);
        b.stage = 99;
        return true;
    }
    // more rows per hole by Kempe exchanges (symmetric bases expand each variant across the hole's orbit)
    for (int hole = 0; hole < n; hole++) {
        if (b.rows[hole].empty())
            continue;
        for (int tries = 0; tries < 6 * S.rows_wanted && static_cast<int>(b.rows[hole].size()) < S.rows_wanted;
             tries++) {
            const Row &from = b.rows[hole][g_rng.below(static_cast<int>(b.rows[hole].size()))];
            const long added = add_row_sym(b, hole, kempe_variant(b, from, hole));
            if (added > 0)
                by_kempe += static_cast<int>(added);
        }
    }
    long total = 0;
    for (int hole = 0; hole < n; hole++)
        total += static_cast<long>(b.rows[hole].size());
    say("%s: bank ready: %ld rows (new: %d by the walkers, %d by the solver, %d by Kempe exchange); the base is vertex-critical unless a hole was left open",
        b.name.c_str(), total, by_tabu, by_solver, by_kempe);
    return false;
}

void defer_candidate(Base &b, const std::vector<int> &vertices, const char *move, bool smaller);
void write_for_other_machines(const Base &b, const std::vector<int> &vertices, const char *move);
void write_inline_hard(const Base &b, const std::vector<int> &vertices, const char *move); // fg46, --frontier-files

// Prioritize a smaller graph, breaking ties by edge count.
const size_t kFrontierInline = 24; // at most this many frontier candidates of one list are solved inline

bool frontier_candidate(const std::vector<int> &vertices, size_t *out_edges = nullptr) {
    size_t best_n = SIZE_MAX, best_m = SIZE_MAX;
    for (const auto &x : g_bases) {
        const size_t n = x->vertex.size(), m = x->graph.edges.size();
        if (n < best_n || (n == best_n && m < best_m)) {
            best_n = n;
            best_m = m;
        }
    }
    if (vertices.size() != best_n) {
        if (vertices.size() < best_n && out_edges)
            *out_edges = count_induced_edges(vertices);
        return vertices.size() < best_n;
    }
    const size_t edges = count_induced_edges(vertices);
    if (out_edges)
        *out_edges = edges;
    return edges < best_m;
}

// fewer vertices than every base of the run (the queue's own priority: such a candidate is taken at once)
bool below_every_base(const std::vector<int> &vertices) {
    for (const auto &x : g_bases)
        if (x->vertex.size() <= vertices.size())
            return false;
    return true;
}

bool run_hard(Base &b, std::vector<Candidate> &hard, const char *move, bool smaller) {
    if (hard.empty())
        return false;
    // candidates with fewer vertices than the base, and candidates that would be the run's best graph, are solved now
    if (S.defer_long && !smaller) {
        // the frontier candidates with the fewest edges are solved now (at most kFrontierInline per list); the rest wait
        std::vector<std::pair<size_t, size_t>> front; // (edges, index)
        for (size_t i = 0; i < hard.size(); i++) {
            const std::vector<int> vs = candidate_vertices(b, hard[i]);
            size_t edges = 0;
            if (frontier_candidate(vs, &edges))
                front.push_back({edges, i});
        }
        std::sort(front.begin(), front.end());
        if (front.size() > kFrontierInline)
            front.resize(kFrontierInline);
        std::vector<char> now(hard.size(), 0);
        for (const auto &f : front)
            now[f.second] = 1;
        std::vector<Candidate> inline_list;
        size_t deferred = 0;
        for (size_t i = 0; i < hard.size(); i++) {
            if (now[i]) {
                inline_list.push_back(hard[i]);
                continue;
            }
            const std::vector<int> vs = candidate_vertices(b, hard[i]);
            defer_candidate(b, vs, move, smaller);
            b.decided.insert(set_key(vs));
            deferred++;
        }
        if (deferred)
            say("%s: %s: %zu candidates go to the long-limit queue (and to %s/hard/)", b.name.c_str(), move, deferred,
                S.out.c_str());
        if (inline_list.empty())
            return false;
        say("%s: %s: %zu candidates would be the best graphs of this run: solved now under the long limit",
            b.name.c_str(), move, inline_list.size());
        hard.swap(inline_list);
    }
    say("%s: %s: %zu candidates go to the long limit (%.0f s each at most)", b.name.c_str(), move, hard.size(), S.hard);
    if (S.frontier_files)
        for (const Candidate &c : hard)
            write_inline_hard(b, candidate_vertices(b, c), move);
    hard_begin("long limit", static_cast<long>(hard.size()));
    long refused = 0, coloured = 0, undecided = 0;
    for (const Candidate &c : cpu_order(hard)) {
        if (g_finds >= S.max_finds)
            return false;
        const int result = decide(b, c, move, S.hard, nullptr);
        hard_step();
        if (result == 2)
            refused++;
        else if (result == 1)
            coloured++;
        else
            undecided++;
        if (result == 0 && S.defer_long)
            write_for_other_machines(b, candidate_vertices(b, c), move);
        if ((result == 2 && smaller) || g_turn_now)
            return true;
    }
    say("%s: %s: long limit done: %ld coloured, %ld refused (written as finds), %ld without a verdict", b.name.c_str(),
        move, coloured, refused, undecided);
    return false;
}

// If every automorphism of the universe preserves the base, one representative
// per orbit of moves suffices. For rotations this applies to a union of orbits.
// Choose the smallest image in universe order for each incoming site (2 out,
// 1 in) or pair of sites (2 in). Each image gives an isomorphic graph. For each
// representative, enumerate all outgoing sets and skip only candidates known
// to be colourable.
bool base_invariant(const Base &b) {
    if (U.group.size() < 2)
        return false;
    std::vector<char> in(U.n, 0);
    for (int v : b.vertex)
        in[v] = 1;
    for (const auto &g : U.group)
        for (int v : b.vertex)
            if (!in[g[v]])
                return false;
    return true;
}

std::vector<char> site_representatives(const Base &b) { // empty: take every site
    if (!base_invariant(b))
        return {};
    std::vector<char> rep(b.site.size(), 1);
    for (size_t s = 0; s < b.site.size(); s++)
        for (const auto &g : U.group)
            if (g[b.site[s]] < b.site[s]) {
                rep[s] = 0;
                break;
            }
    return rep;
}

std::vector<char> pair_representatives(const Base &b) { // empty: take every site pair
    if (!base_invariant(b))
        return {};
    std::vector<char> rep(b.site_pair.size(), 1);
    for (size_t p = 0; p < b.site_pair.size(); p++) {
        int u = b.site[b.site_pair[p].first], v = b.site[b.site_pair[p].second];
        if (u > v)
            std::swap(u, v);
        for (const auto &g : U.group) {
            int x = g[u], y = g[v];
            if (x > y)
                std::swap(x, y);
            if (x < u || (x == u && y < v)) {
                rep[p] = 0;
                break;
            }
        }
    }
    return rep;
}

void say_representatives(const Base &b, const char *stage, const std::vector<char> &rep, const char *unit) {
    if (rep.empty())
        return;
    const long taken = std::count(rep.begin(), rep.end(), 1);
    say("%s: %s: the base is mapped onto itself by the %zu automorphisms: %ld of %zu %s are orbit representatives (the others give the same graphs turned)",
        b.name.c_str(), stage, U.group.size(), taken, rep.size(), unit);
}

// Stage 1: two out, one in.
bool stage_21(Base &b) {
    const int n = b.n(), k = U.k;
    if (b.site.empty())
        setup_sites(b);
    long open = 0, coloured = 0, skipped = 0;
    long ones = 0, ones_coloured = 0, ones_found = 0; // --one-one
    std::vector<Candidate> hard, hard1;
    const std::vector<char> rep = site_representatives(b);
    say_representatives(b, "2 out / 1 in", rep, "sites");
    StageScope scope(base_text(b), "2 out / 1 in", static_cast<long>(b.site.size()), "sites");
    for (size_t s = 0; s < b.site.size(); s++) {
        stage_at(static_cast<long>(s), open, coloured, static_cast<long>(hard.size()));
        if (!rep.empty() && !rep[s])
            continue;
        const auto &nb = b.site_nb[s];
        if (static_cast<int>(nb.size()) < k)
            continue;
        std::vector<char> is_nb(n, 0);
        for (int w : nb)
            is_nb[w] = 1;
        for (int a = 0; a < n; a++) {
            if (b.free21[s][a])
                continue;
            if (S.one_one && static_cast<int>(nb.size()) - is_nb[a] >= k) {
                // one out, one in.  No row of a leaves the site a colour, so (B - a) + s is an open question; if it has no
                // colouring it is a graph of the base's size that differs from it in one point (the stages 2/1, 3/2, 2/2, 1/2
                // never try that).  A colouring is learnt as a row of a and settles every pair with a at this site.
                ones++;
                Candidate one{{a}, {static_cast<int>(s)}};
                const int r1 = decide(b, one, "1 out, 1 in", kTierQuick, &hard1);
                if (r1 == 1)
                    ones_coloured++;
                if (r1 == 2)
                    ones_found++;
                if (g_turn_now)
                    return true;
                if (b.free21[s][a])
                    continue;
            }
            for (int c = a + 1; c < n; c++) {
                if (b.free21[s][a])
                    break; // a row learnt meanwhile settles the rest of this a
                if (b.free21[s][c])
                    continue;
                const size_t bit1 = static_cast<size_t>(a) * n + c, bit2 = static_cast<size_t>(c) * n + a;
                if (b.words21 && ((b.pair21[s][bit1 >> 6] >> (bit1 & 63)) & 1ULL))
                    continue;
                if (b.words21 && ((b.pair21[s][bit2 >> 6] >> (bit2 & 63)) & 1ULL))
                    continue;
                if (static_cast<int>(nb.size()) - is_nb[a] - is_nb[c] < k
                    && (!b.rows[a].empty() || !b.rows[c].empty())) {
                    skipped++;
                    continue;
                }
                open++;
                Candidate cand{{a, c}, {static_cast<int>(s)}};
                const int result = decide(b, cand, "2 out, 1 in", kTierQuick, &hard);
                if (result == 1)
                    coloured++;
                if (result == 2 || g_turn_now)
                    return true;
            }
        }
    }
    say("%s: 2 out / 1 in: %zu sites; after the bank %ld candidates were open: %ld coloured, %zu hard; %ld skipped (new vertex below degree %d)",
        b.name.c_str(), b.site.size(), open, coloured, hard.size(), skipped, k);
    if (S.one_one) {
        say("%s: 1 out / 1 in: %ld candidates open after the bank: %ld coloured, %ld finds of the same size, %zu hard",
            b.name.c_str(), ones, ones_coloured, ones_found, hard1.size());
        std::vector<Candidate> harder1;
        for (const Candidate &c : cpu_order(hard1)) {
            decide(b, c, "1 out, 1 in", kTierMid, &harder1);
            if (g_turn_now)
                return true;
        }
        if (run_hard(b, harder1, "1 out, 1 in", false) || g_turn_now)
            return true;
    }
    // the hard ones: a middle limit first, then the long one.  The fine table is freed
    // only when the stage is complete; a stage that ends early for a smaller find keeps it for its next turn
    stage_at(static_cast<long>(b.site.size()), open, coloured, static_cast<long>(hard.size()));
    hard_begin("middle limit", static_cast<long>(hard.size()));
    std::vector<Candidate> harder;
    for (const Candidate &c : cpu_order(hard)) {
        const int result = decide(b, c, "2 out, 1 in", kTierMid, &harder);
        hard_step();
        if (result == 2 || g_turn_now)
            return true;
    }
    const bool smaller = run_hard(b, harder, "2 out, 1 in", true);
    if (!smaller) { // the stage is complete: the fine table (site x pair of base vertices) is the large one, only it reads it
        b.pair21.clear();
        b.pair21.shrink_to_fit();
        b.words21 = 0;
    }
    return smaller;
}

// Does some row of `a` extend to both sites once the vertices in `also_gone` are removed as well?
bool row_extends(const Base &b, int a, std::initializer_list<int> also_gone, int x, int y) {
    const int k = U.k;
    const bool joined = U.adjacent(b.site[x], b.site[y]);
    for (const Row &row : b.rows[a]) {
        uint8_t free_mask[2];
        const int sites[2] = {x, y};
        for (int i = 0; i < 2; i++) {
            uint8_t used = 0;
            for (int w : b.site_nb[sites[i]]) {
                if (w == a || std::find(also_gone.begin(), also_gone.end(), w) != also_gone.end())
                    continue;
                used |= static_cast<uint8_t>(1u << row[w]);
            }
            free_mask[i] = static_cast<uint8_t>(~used & ((1u << k) - 1));
        }
        if (!free_mask[0] || !free_mask[1])
            continue;
        if (joined && free_mask[0] == free_mask[1] && (free_mask[0] & (free_mask[0] - 1)) == 0)
            continue;
        return true;
    }
    return false;
}

// Stages 2 and 3 share the site pairs.  For a pair, H = the holes none of whose rows extends to both sites.
// First the bank is made to learn: (B - a) + x + y is tried by tabu for a in H; a success is a new row of a.
void learn_pairs(Base &b) {
    if (b.pairs_ready)
        return;
    if (b.site.empty())
        setup_sites(b);
    setup_pairs(b);
    setup_base_group(b);
    const int n = b.n();
    std::atomic<long> probes{0}, learnt{0}, finished{0};
    std::atomic<int> next_hole{0};
    static const StageLabels learn_labels{"probes", "rows learnt", "(unused)"};
    StageScope scope(base_text(b), "pair learning", n, "holes", learn_labels);
    std::mutex bank_guard; // rows are added one at a time (the site tables are shared)
    std::vector<uint64_t> seeds(std::max(1, g_threads));
    for (auto &s : seeds)
        s = g_walker_seed += 0x9E3779B97F4A7C15ULL;
    // Start with the largest lists of unresolved pairs to balance the work across threads.
    std::vector<int> hole_order(n);
    {
        std::vector<long> open_pairs(n, 0);
        const size_t pairs = b.site_pair.size(), words = (pairs + 63) / 64;
        for (int a = 0; a < n; a++) {
            long settled = 0;
            for (size_t w = 0; w < words && w < b.joint[a].size(); w++)
                settled += fab_popcount64(b.joint[a][w]);
            open_pairs[a] = b.rows[a].empty() ? -1 : static_cast<long>(pairs) - settled;
        }
        for (int a = 0; a < n; a++)
            hole_order[a] = a;
        std::stable_sort(hole_order.begin(), hole_order.end(), [&](int x, int y) {
            return open_pairs[x] > open_pairs[y];
        });
    }
    // Hole by hole (one hole per thread at a time): a row learnt for a settles many of its later pairs.  The probe is
    // (B - a) + x + y with the lists of a row of a: only x and y are new, so the graph is built from the base's own
    // adjacency plus the two sites.
    auto worker = [&](int t) {
        Rng rng{seeds[t]};
        std::vector<std::vector<int>> base_adj, g; // reused (no allocation per probe: the heap lock)
        std::vector<uint8_t> colour;
        Row row, fresh;
        for (;;) {
            const int at = next_hole.fetch_add(1);
            if (at >= n)
                break;
            const int a = hole_order[at];
            stage_at(finished.fetch_add(1), probes.load(), learnt.load(), 0);
            {
                std::lock_guard<std::mutex> lock(bank_guard);
                if (b.rows[a].empty())
                    continue;
            }
            // local numbering: base vertices without a keep their order (i -> i or i - 1), then x, then y
            base_adj.resize(n - 1);
            for (auto &list : base_adj)
                list.clear();
            for (int i = 0; i < n; i++) {
                if (i == a)
                    continue;
                const int li = i < a ? i : i - 1;
                for (int w : b.graph.adj[i])
                    if (w != a)
                        base_adj[li].push_back(w < a ? w : w - 1);
            }
            g.resize(n + 1);
            uint64_t jword = 0;
            for (size_t p = 0; p < b.site_pair.size(); p++) {
                if ((p & 63) == 0) {
                    std::lock_guard<std::mutex> lock(bank_guard);
                    jword = b.joint[a][p >> 6];
                }
                if ((jword >> (p & 63)) & 1ULL)
                    continue;
                {
                    std::lock_guard<std::mutex> lock(bank_guard);
                    jword = b.joint[a][p >> 6];
                    if ((jword >> (p & 63)) & 1ULL)
                        continue;
                    row = b.rows[a][rng.below(static_cast<int>(b.rows[a].size()))];
                }
                const int x = b.site_pair[p].first, y = b.site_pair[p].second;
                for (int i = 0; i < n - 1; i++)
                    g[i].assign(base_adj[i].begin(), base_adj[i].end());
                g[n - 1].clear();
                g[n].clear();
                const int sites[2] = {x, y};
                for (int s = 0; s < 2; s++) {
                    for (int w : b.site_nb[sites[s]]) {
                        if (w == a)
                            continue;
                        const int lw = w < a ? w : w - 1;
                        g[n - 1 + s].push_back(lw);
                        g[lw].push_back(n - 1 + s);
                    }
                }
                if (U.adjacent(b.site[x], b.site[y])) {
                    g[n - 1].push_back(n);
                    g[n].push_back(n - 1);
                }
                colour.assign(n + 1, 255);
                for (int i = 0; i < n; i++)
                    if (i != a)
                        colour[i < a ? i : i - 1] = row[i];
                probes++;
                if (!tabu(g, U.k, colour, S.tabu_iterations / 4, rng))
                    continue;
                fresh.assign(n, 255);
                for (int i = 0; i < n; i++)
                    if (i != a)
                        fresh[i] = colour[i < a ? i : i - 1];
                std::lock_guard<std::mutex> lock(bank_guard);
                learnt += add_row_sym(b, a, fresh); // add_row checks every edge and expands across U.group
                jword = b.joint[a][p >> 6];
            }
        }
    };
    {
        std::vector<std::thread> pool;
        for (int t = 0; t < std::max(1, g_threads); t++)
            pool.emplace_back(worker, t);
        for (auto &thread : pool)
            thread.join();
    }
    long residue = 0;
    for (size_t p = 0; p < b.site_pair.size(); p++)
        for (int a = 0; a < n; a++)
            if (!((b.joint[a][p >> 6] >> (p & 63)) & 1ULL))
                residue++;
    say("%s: site pairs %zu; learning probes %ld, rows learnt %ld; (hole, pair) combinations no row settles: %ld of %lld",
        b.name.c_str(), b.site_pair.size(), probes.load(), learnt.load(), residue,
        static_cast<long long>(b.site_pair.size()) * n);
}

std::vector<int> unresolved_holes(const Base &b, size_t p) {
    std::vector<int> holes;
    for (int a = 0; a < b.n(); a++)
        if (!((b.joint[a][p >> 6] >> (p & 63)) & 1ULL))
            holes.push_back(a);
    return holes;
}

// A new vertex needs k neighbours in the candidate; otherwise the candidate reduces to one of another move.
bool sites_have_degree(const Base &b, std::initializer_list<int> gone, int x, int y) {
    const int joined = U.adjacent(b.site[x], b.site[y]) ? 1 : 0;
    const int sites[2] = {x, y};
    for (int i = 0; i < 2; i++) {
        int degree = joined;
        for (int w : b.site_nb[sites[i]])
            if (std::find(gone.begin(), gone.end(), w) == gone.end())
                degree++;
        if (degree < U.k)
            return false;
    }
    return true;
}

// The bank filter of the stages with two newcomers, on all threads.  Site pairs from `from` on are scanned against the
// bank, which is only read meanwhile; what no row settles comes back pair by pair in the order of the pairs.  The
// scan ends when about `cap` candidates are in hand; `to` gets the first pair not scanned.  The caller decides the
// candidates one after another on the main thread and tests each again first when rows were learnt since the scan
// (rows_version), so the candidates that reach decide(), and their order, are those of the one-thread loop.
// `scan(p, out)` returns false for a pair it leaves out for the moment (3 out / 2 in: too many unresolved holes); the
// caller looks at such a pair again when its turn comes.
struct PairOpen {
    size_t p = 0;
    bool left_out = false;
    std::vector<Candidate> open;
};

template <class Scan>
std::vector<PairOpen> scan_pairs(size_t from, size_t count, const std::vector<char> &rep, size_t cap, size_t &to,
                                 Scan scan) {
    const int workers = static_cast<int>(
        std::max<size_t>(1, std::min<size_t>(static_cast<size_t>(std::max(1, g_threads)), (count - from + 15) / 16)));
    std::vector<std::vector<PairOpen>> part(workers);
    std::atomic<size_t> next{from}, in_hand{0};
    auto work = [&](int t) {
        for (;;) {
            if (in_hand.load(std::memory_order_relaxed) >= cap)
                break;
            const size_t p = next.fetch_add(1);
            if (p >= count)
                break;
            if (!rep.empty() && !rep[p])
                continue;
            PairOpen item;
            item.p = p;
            item.left_out = !scan(p, item.open);
            if (!item.left_out && item.open.empty())
                continue;
            in_hand.fetch_add(item.open.size() + 1, std::memory_order_relaxed);
            part[t].push_back(std::move(item));
        }
    };
    if (workers == 1)
        work(0);
    else {
        std::vector<std::thread> pool;
        for (int t = 0; t < workers; t++)
            pool.emplace_back(work, t);
        for (auto &thread : pool)
            thread.join();
    }
    to = std::min(count, next.load());
    std::vector<PairOpen> all;
    for (auto &list : part)
        for (PairOpen &item : list)
            all.push_back(std::move(item));
    std::sort(all.begin(), all.end(), [](const PairOpen &a, const PairOpen &b) {
        return a.p < b.p;
    });
    return all;
}

const size_t kScanCap = 4096; // candidates in hand before the main thread decides them

inline bool joint_bit(const Base &b, int a, size_t p) {
    return (b.joint[a][p >> 6] >> (p & 63)) & 1ULL;
}

// 3 out / 2 in for one site pair: the triples of unresolved holes that no row settles.  False: more unresolved holes
// than --max-hset (the pair is left to the 2 / 2 stage).  Reads the base only.
bool open_32(const Base &b, size_t p, std::vector<Candidate> &out) {
    const int x = b.site_pair[p].first, y = b.site_pair[p].second;
    const std::vector<int> holes = unresolved_holes(b, p);
    if (holes.size() < 3)
        return true;
    if (static_cast<int>(holes.size()) > S.max_hset)
        return false;
    for (size_t i = 0; i < holes.size(); i++)
        for (size_t j = i + 1; j < holes.size(); j++)
            for (size_t l = j + 1; l < holes.size(); l++) {
                const int a = holes[i], c = holes[j], e = holes[l];
                if (!sites_have_degree(b, {a, c, e}, x, y))
                    continue;
                if (row_extends(b, a, {c, e}, x, y) || row_extends(b, c, {a, e}, x, y)
                    || row_extends(b, e, {a, c}, x, y))
                    continue;
                out.push_back(Candidate{{a, c, e}, {x, y}});
            }
    return true;
}

bool still_open_32(const Base &b, size_t p, const Candidate &cand) {
    const int a = cand.out[0], c = cand.out[1], e = cand.out[2], x = cand.in[0], y = cand.in[1];
    if (joint_bit(b, a, p) || joint_bit(b, c, p) || joint_bit(b, e, p))
        return false;
    return !(row_extends(b, a, {c, e}, x, y) || row_extends(b, c, {a, e}, x, y) || row_extends(b, e, {a, c}, x, y));
}

// 2 out / 2 in for one site pair: the pairs of unresolved holes that no row settles.  Reads the base only.
bool open_22(const Base &b, size_t p, std::vector<Candidate> &out) {
    const int x = b.site_pair[p].first, y = b.site_pair[p].second;
    const std::vector<int> holes = unresolved_holes(b, p);
    for (size_t i = 0; i < holes.size(); i++)
        for (size_t j = i + 1; j < holes.size(); j++) {
            const int a = holes[i], c = holes[j];
            if (!sites_have_degree(b, {a, c}, x, y))
                continue;
            if (row_extends(b, a, {c}, x, y) || row_extends(b, c, {a}, x, y))
                continue;
            out.push_back(Candidate{{a, c}, {x, y}});
        }
    return true;
}

bool still_open_22(const Base &b, size_t p, const Candidate &cand) {
    const int a = cand.out[0], c = cand.out[1], x = cand.in[0], y = cand.in[1];
    if (joint_bit(b, a, p) || joint_bit(b, c, p))
        return false;
    return !(row_extends(b, a, {c}, x, y) || row_extends(b, c, {a}, x, y));
}

// Stage 2: three out, two in (one vertex fewer).
bool stage_32(Base &b) {
    learn_pairs(b);
    long open = 0, coloured = 0, wide = 0;
    std::vector<Candidate> hard;
    const std::vector<char> rep = pair_representatives(b);
    say_representatives(b, "3 out / 2 in", rep, "site pairs");
    StageScope scope(base_text(b), "3 out / 2 in", static_cast<long>(b.site_pair.size()), "site pairs");
    for (size_t from = 0, to = 0; from < b.site_pair.size(); from = to) {
        stage_at(static_cast<long>(from), open, coloured, static_cast<long>(hard.size()));
        const uint64_t scanned = b.rows_version;
        std::vector<PairOpen> batch =
            scan_pairs(from, b.site_pair.size(), rep, kScanCap, to, [&](size_t p, std::vector<Candidate> &out) {
                return open_32(b, p, out);
            });
        for (PairOpen &item : batch) {
            if (item.left_out) { // too many unresolved holes at the scan: looked at again now
                item.open.clear();
                if (!open_32(b, item.p, item.open)) {
                    wide++;
                    continue;
                }
            }
            for (const Candidate &cand : item.open) {
                if (b.rows_version != scanned && !still_open_32(b, item.p, cand))
                    continue; // a row learnt since settles it
                open++;
                const int result = decide(b, cand, "3 out, 2 in", kTierQuick, &hard);
                if (result == 1)
                    coloured++;
                if (result == 2 || g_turn_now)
                    return true;
            }
        }
    }
    say("%s: 3 out / 2 in: %ld candidates open after the bank: %ld coloured, %zu hard; %ld site pairs with more than %d unresolved holes left to the 2 / 2 stage",
        b.name.c_str(), open, coloured, hard.size(), wide, S.max_hset);
    stage_at(static_cast<long>(b.site_pair.size()), open, coloured, static_cast<long>(hard.size()));
    hard_begin("middle limit", static_cast<long>(hard.size()));
    std::vector<Candidate> harder;
    for (const Candidate &c : cpu_order(hard)) {
        const int result = decide(b, c, "3 out, 2 in", kTierMid, &harder);
        hard_step();
        if (result == 2 || g_turn_now)
            return true;
    }
    return run_hard(b, harder, "3 out, 2 in", true);
}

// Try the short stages of a promising relative before finishing a long queue.
// Leave symmetric relatives for the orbit stages of the main loop.
bool g_in_probe = false;
void release_base(Base &b);

bool probe_child(Base &c) {
    if (g_in_probe || c.symmetric || c.stage > 2 || g_finds >= S.max_finds)
        return false;
    g_in_probe = true;
    say("%s: fewer edges than its parent: its cheap stages run now (bank, 2 out / 1 in, 3 out / 2 in)", c.name.c_str());
    bool smaller = false;
    {
        ProgressSave keep;
        while (!smaller && c.stage <= 2 && g_finds < S.max_finds) {
            if (c.stage == 0)
                smaller = stage_bank(c);
            else if (c.stage == 1)
                smaller = S.do21 && stage_21(c);
            else
                smaller = S.do32 && stage_32(c);
            if (g_stop_asked.load())
                quiet_point(); // leaves; the stage is not marked as done (its last solver call may have been cut)
            if (smaller || c.stage > 4)
                break;
            c.stage++;
        }
    }
    if (c.stage > 4)
        release_base(c);
    g_in_probe = false;
    return smaller; // a new smaller base has set g_turn_now in register_find
}

// Stage 3: two out, two in (same number of vertices): new graphs of the base's size.
bool stage_22(Base &b) {
    learn_pairs(b);
    long open = 0, coloured = 0;
    std::vector<Candidate> hard;
    const std::vector<char> rep = pair_representatives(b);
    say_representatives(b, "2 out / 2 in", rep, "site pairs");
    StageScope scope(base_text(b), "2 out / 2 in", static_cast<long>(b.site_pair.size()), "site pairs");
    for (size_t from = 0, to = 0; from < b.site_pair.size(); from = to) {
        stage_at(static_cast<long>(from), open, coloured, static_cast<long>(hard.size()));
        const uint64_t scanned = b.rows_version;
        const std::vector<PairOpen> batch =
            scan_pairs(from, b.site_pair.size(), rep, kScanCap, to, [&](size_t p, std::vector<Candidate> &out) {
                return open_22(b, p, out);
            });
        for (const PairOpen &item : batch) {
            for (const Candidate &cand : item.open) {
                if (b.rows_version != scanned && !still_open_22(b, item.p, cand))
                    continue; // a row learnt since settles it
                open++;
                const int result = decide(b, cand, "2 out, 2 in", kTierQuick, &hard);
                if (result == 1)
                    coloured++;
                if (g_turn_now)
                    return true;
            }
        }
    }
    say("%s: 2 out / 2 in: %ld candidates open after the bank: %ld coloured, %zu hard", b.name.c_str(), open, coloured,
        hard.size());
    stage_at(static_cast<long>(b.site_pair.size()), open, coloured, static_cast<long>(hard.size()));
    hard_begin("middle limit", static_cast<long>(hard.size()));
    std::vector<Candidate> harder;
    for (const Candidate &c : cpu_order(hard)) {
        decide(b, c, "2 out, 2 in", kTierMid, &harder);
        hard_step();
        if (g_turn_now)
            return true;
    }
    return run_hard(b, harder, "2 out, 2 in", false) || g_turn_now;
}

// Stage 4 (--plus): one out, two in (one vertex more): new bases for diversity.
bool stage_12(Base &b) {
    learn_pairs(b);
    long open = 0;
    std::vector<Candidate> hard;
    const std::vector<char> rep = pair_representatives(b);
    say_representatives(b, "1 out / 2 in", rep, "site pairs");
    StageScope scope(base_text(b), "1 out / 2 in", static_cast<long>(b.site_pair.size()), "site pairs");
    const long finds_before =
        g_finds; // --plus-cap: this stage gives graphs with one vertex MORE; a few are enough
    bool capped = false;
    for (size_t p = 0; p < b.site_pair.size() && !capped; p++) {
        if ((p & 255) == 0)
            stage_at(static_cast<long>(p), open, open - static_cast<long>(hard.size()), static_cast<long>(hard.size()));
        if (!rep.empty() && !rep[p])
            continue;
        const int x = b.site_pair[p].first, y = b.site_pair[p].second;
        for (int a : unresolved_holes(b, p)) {
            if (!sites_have_degree(b, {a}, x, y))
                continue;
            open++;
            Candidate cand{{a}, {x, y}};
            decide(b, cand, "1 out, 2 in", kTierQuick, &hard);
            if (g_turn_now)
                return true;
            if (S.plus_cap > 0 && g_finds - finds_before >= S.plus_cap) {
                capped = true;
                break;
            }
        }
    }
    if (capped)
        say("%s: 1 out / 2 in: ended after %ld finds (--plus-cap=%ld); the remaining site pairs of this base are left",
            b.name.c_str(), static_cast<long>(g_finds - finds_before), S.plus_cap);
    say("%s: 1 out / 2 in: %ld candidates open after the bank, %zu hard", b.name.c_str(), open, hard.size());
    hard_begin("middle limit", static_cast<long>(hard.size()));
    std::vector<Candidate> harder;
    for (const Candidate &c : cpu_order(hard)) {
        decide(b, c, "1 out, 2 in", kTierMid, &harder);
        hard_step();
        if (g_turn_now)
            return true;
    }
    return run_hard(b, harder, "1 out, 2 in", false) || g_turn_now;
}

// Orbit mode exchanges complete orbits of the supplied automorphism group.
// Only the point set must be invariant. The coloring is unrestricted.
//   bank   for every orbit O of B: colourings of B - O ("orbit rows"); a B - O without one is a find, 7 vertices below.
//   moves  for each set Y of j outside orbits: the base orbits O none of whose rows extends to Y form H(Y); only k-sets
//          X inside H(Y) can give a candidate that is not 4-colourable, and each of them is tested again with the rows
//          of its own orbits (the other orbits of X removed as well).  Unsettled (O, Y) pairs are first probed by a short
//          tabu search on (B - O) + Y from a row of O: a success is a new row and settles all later cases it covers.
//   then   walkers, exact solver (short, middle, long limit), second run on a renumbered copy, base at once.
// Extension tests are exact searches over the newcomers (at most a few dozen vertices) and give explicit colourings.
// ---------------------------------------------------------------------------------------------------------------

uint64_t row_hash(const Row &row) {
    uint64_t h = 1469598103934665603ULL;
    uint8_t name[8] = {255, 255, 255, 255, 255, 255, 255, 255}, next = 0;
    for (uint8_t c : row) {
        if (c == 255) {
            h = (h ^ 0xEEULL) * 1099511628211ULL;
            continue;
        }
        if (name[c] == 255)
            name[c] = next++;
        h = (h ^ name[c]) * 1099511628211ULL;
    }
    return h;
}

void setup_lof(Base &b) {
    if (!b.lof.empty())
        return;
    b.lof.assign(U.n, -1);
    for (int i = 0; i < b.n(); i++)
        b.lof[b.vertex[i]] = i;
}

// The outside orbits with a neighbour in the base (rebuilt whenever missing, e.g. after a restart).
void setup_osite(Base &b) {
    setup_lof(b);
    b.osite.clear();
    for (size_t o = 0; o < g_orbits.size(); o++) {
        if (b.lof[g_orbits[o][0]] >= 0)
            continue;
        bool touches = false;
        for (int w : U.adj[g_orbits[o][0]])
            if (b.lof[w] >= 0) {
                touches = true;
                break;
            }
        if (touches)
            b.osite.push_back(static_cast<int>(o));
    }
}

// conclusions.tsv: one line per exact-solver conclusion on a candidate (no colourings, no proofs): the candidate's
// canonical number, size, base, move, verdict, nodes, seconds.  Walker colourings are counted in the log only.
FILE *g_conclusions = nullptr;

void conclude(const std::vector<int> &vertices, size_t edges, const std::string &base, const char *move,
              const Verdict &v, double limit) {
    if (!g_conclusions)
        return;
    const char *word = v.code == 10 ? "COLOURABLE" : v.code == 20 ? "NOT_COLOURABLE" : "NO_VERDICT";
    fprintf(g_conclusions, "%016llx\t%zu\t%zu\t%s\t%s\t%s\t%llu\t%.1f\t%.0f\n",
            static_cast<unsigned long long>(canonical(vertices)), vertices.size(), edges, base.c_str(), move, word,
            v.nodes, v.seconds, limit);
    fflush(g_conclusions);
}

// A colouring of B minus base orbit `oi`: exactly that orbit's vertices are 255, all else proper.
// Unlike point holes B - h (where g(h) != h populates |G| distinct holes), B - O and every
// incoming orbit set Y are U.group-invariant, so g(row) extends to Y iff row extends to Y; rotating orbit rows
// through U.group adds redundant rows that slow down orow_extends() without increasing filtering power.
bool add_orow(Base &b, int oi, const Row &row) {
    if (static_cast<int>(row.size()) != b.n())
        return false;
    setup_lof(b);
    std::vector<char> in_orbit(b.n(), 0);
    for (int u : g_orbits[b.borbit[oi]])
        in_orbit[b.lof[u]] = 1;
    for (int v = 0; v < b.n(); v++) {
        if (in_orbit[v] != (row[v] == 255))
            return false;
        if (row[v] != 255 && row[v] >= U.k)
            return false;
    }
    for (const auto &e : b.graph.edges)
        if (row[e.first] != 255 && row[e.first] == row[e.second])
            return false;
    if (!b.orow_seen[oi].insert(row_hash(row)).second)
        return false;
    b.orows[oi].push_back(row);
    return true;
}

// Colours for the universe vertices `fresh` (not coloured in `row`; base vertices among them must be 255 in `row`)
// so that, together with the coloured base vertices of `row`, everything is proper.  Exact search with a node cap
// (a cap reached counts as "no extension", which only means "not settled").
bool extend(const Base &b, const Row &row, const std::vector<int> &fresh, std::vector<uint8_t> *out) {
    const int m = static_cast<int>(fresh.size());
    const uint8_t full = static_cast<uint8_t>((1u << U.k) - 1u);
    if (m == 0) {
        if (out)
            out->clear();
        return true;
    }
    if (m == 1) {
        uint8_t d0 = full;
        for (int w : U.adj[fresh[0]]) {
            const int l = b.lof[w];
            if (l >= 0 && row[l] != 255)
                d0 = static_cast<uint8_t>(d0 & ~(1u << row[l]));
        }
        if (!d0)
            return false;
        if (out) {
            out->resize(1);
            (*out)[0] = static_cast<uint8_t>(fab_ctz32(d0));
        }
        return true;
    }
    if (m == 2) {
        uint8_t d0 = full, d1 = full;
        for (int w : U.adj[fresh[0]]) {
            const int l = b.lof[w];
            if (l >= 0 && row[l] != 255)
                d0 = static_cast<uint8_t>(d0 & ~(1u << row[l]));
        }
        if (!d0)
            return false;
        for (int w : U.adj[fresh[1]]) {
            const int l = b.lof[w];
            if (l >= 0 && row[l] != 255)
                d1 = static_cast<uint8_t>(d1 & ~(1u << row[l]));
        }
        if (!d1)
            return false;
        if (!U.adjacent(fresh[0], fresh[1])) {
            if (out) {
                out->resize(2);
                (*out)[0] = static_cast<uint8_t>(fab_ctz32(d0));
                (*out)[1] = static_cast<uint8_t>(fab_ctz32(d1));
            }
            return true;
        }
        if (d0 == d1 && (d0 & (d0 - 1)) == 0)
            return false;
        if (out) {
            const uint8_t b0 = static_cast<uint8_t>(d0 & (~d0 + 1u));
            uint8_t rem1 = static_cast<uint8_t>(d1 & ~b0);
            uint8_t c0 = static_cast<uint8_t>(fab_ctz32(b0));
            if (!rem1) {
                const uint8_t b0_alt = static_cast<uint8_t>(d0 ^ b0);
                c0 = static_cast<uint8_t>(fab_ctz32(b0_alt));
                rem1 = static_cast<uint8_t>(d1 & ~(1u << c0));
            }
            out->resize(2);
            (*out)[0] = c0;
            (*out)[1] = static_cast<uint8_t>(fab_ctz32(rem1));
        }
        return true;
    }
    if (m <= 32) {
        uint8_t dom0[32];
        uint32_t nbm[32];
        for (int i = 0; i < m; i++) {
            uint8_t d = full;
            nbm[i] = 0;
            for (int w : U.adj[fresh[i]]) {
                const int l = b.lof[w];
                if (l >= 0 && row[l] != 255)
                    d = static_cast<uint8_t>(d & ~(1u << row[l]));
            }
            if (!d)
                return false;
            dom0[i] = d;
        }
        for (int i = 0; i < m; i++)
            for (int j = i + 1; j < m; j++)
                if (U.adjacent(fresh[i], fresh[j])) {
                    nbm[i] |= 1u << j;
                    nbm[j] |= 1u << i;
                }
        if (m <= 5) {
            // Flat stack backtracking without std::sort overhead for small point-chaos sets (m = 3..5)
            int order[5], colour[5], next_c[5];
            for (int i = 0; i < m; i++) {
                order[i] = i;
                colour[i] = -1;
            }
            for (int i = 1; i < m; i++) {
                const int x = order[i], dx = fab_popcount32(dom0[x]), gx = fab_popcount32(nbm[x]);
                int j = i;
                while (j > 0) {
                    const int y = order[j - 1], dy = fab_popcount32(dom0[y]), gy = fab_popcount32(nbm[y]);
                    if (dy < dx || (dy == dx && gy >= gx))
                        break;
                    order[j] = y;
                    j--;
                }
                order[j] = x;
            }
            int pos = 0;
            next_c[0] = 0;
            while (pos >= 0) {
                if (pos == m) {
                    if (out) {
                        out->resize(m);
                        for (int i = 0; i < m; i++)
                            (*out)[i] = static_cast<uint8_t>(colour[i]);
                    }
                    return true;
                }
                const int i = order[pos];
                unsigned allowed = dom0[i];
                for (uint32_t bits = nbm[i]; bits; bits &= bits - 1) {
                    const int j = fab_ctz32(bits);
                    if (colour[j] >= 0)
                        allowed &= ~(1u << colour[j]);
                }
                int c = next_c[pos];
                while (c < U.k && !((allowed >> c) & 1u))
                    c++;
                if (c >= U.k) {
                    colour[i] = -1;
                    pos--;
                    if (pos >= 0)
                        next_c[pos] = colour[order[pos]] + 1;
                    continue;
                }
                colour[i] = c;
                pos++;
                if (pos < m)
                    next_c[pos] = 0;
            }
            return false;
        }
        // For 6 to 32 additions, propagate singletons and branch on the smallest remaining domain.
        uint8_t colour[32];
        long nodes = 0;
        const uint32_t all_mask = m == 32 ? ~0u : ((1u << m) - 1u);
        auto search = [&](auto &&self, uint8_t dom[32], uint32_t unassigned) -> bool {
            for (;;) {
                bool progressed = false;
                for (uint32_t scan = unassigned; scan; scan &= scan - 1) {
                    const int u = fab_ctz32(scan);
                    const uint8_t d = dom[u];
                    if ((d & (d - 1)) != 0)
                        continue;
                    colour[u] = static_cast<uint8_t>(fab_ctz32(d));
                    unassigned &= ~(1u << u);
                    for (uint32_t nb = nbm[u] & unassigned; nb; nb &= nb - 1) {
                        const int v = fab_ctz32(nb);
                        dom[v] = static_cast<uint8_t>(dom[v] & ~d);
                        if (!dom[v])
                            return false;
                    }
                    progressed = true;
                }
                if (!progressed)
                    break;
            }
            if (unassigned == 0)
                return true;
            int pick = -1, best_dom = 100, best_deg = -1;
            for (uint32_t scan = unassigned; scan; scan &= scan - 1) {
                const int u = fab_ctz32(scan);
                const int ds = fab_popcount32(dom[u]);
                const int dg = fab_popcount32(nbm[u] & unassigned);
                if (ds < best_dom || (ds == best_dom && dg > best_deg)) {
                    pick = u;
                    best_dom = ds;
                    best_deg = dg;
                    if (ds == 2 && dg == 31)
                        break;
                }
            }
            const uint32_t next_unassigned = unassigned & ~(1u << pick);
            const uint32_t active_nb = nbm[pick] & next_unassigned;
            for (unsigned bits = dom[pick]; bits; bits &= bits - 1) {
                if (++nodes > 200000)
                    return false;
                const uint8_t bit = static_cast<uint8_t>(bits & (~bits + 1u));
                uint8_t next_dom[32];
                memcpy(next_dom, dom, static_cast<size_t>(m));
                bool ok = true;
                for (uint32_t nb = active_nb; nb; nb &= nb - 1) {
                    const int v = fab_ctz32(nb);
                    next_dom[v] = static_cast<uint8_t>(next_dom[v] & ~bit);
                    if (!next_dom[v]) {
                        ok = false;
                        break;
                    }
                }
                if (!ok)
                    continue;
                colour[pick] = static_cast<uint8_t>(fab_ctz32(bit));
                if (self(self, next_dom, next_unassigned))
                    return true;
            }
            return false;
        };
        if (!search(search, dom0, all_mask))
            return false;
        if (out) {
            out->resize(m);
            for (int i = 0; i < m; i++)
                (*out)[i] = colour[i];
        }
        return true;
    }
    std::vector<int> domain(m, full);
    for (int i = 0; i < m; i++) {
        for (int w : U.adj[fresh[i]]) {
            const int l = b.lof[w];
            if (l >= 0 && row[l] != 255)
                domain[i] &= ~(1 << row[l]);
        }
        if (!domain[i])
            return false;
    }
    std::vector<std::vector<int>> nb(m);
    for (int i = 0; i < m; i++)
        for (int j = i + 1; j < m; j++)
            if (U.adjacent(fresh[i], fresh[j])) {
                nb[i].push_back(j);
                nb[j].push_back(i);
            }
    std::vector<int> order(m);
    for (int i = 0; i < m; i++)
        order[i] = i;
    std::sort(order.begin(), order.end(), [&](int x, int y) {
        const int dx = fab_popcount32(static_cast<unsigned>(domain[x])),
                  dy = fab_popcount32(static_cast<unsigned>(domain[y]));
        return dx != dy ? dx < dy : nb[x].size() > nb[y].size();
    });
    std::vector<int> colour(m, -1);
    long nodes = 0;
    std::function<bool(int)> go = [&](int pos) {
        if (pos == m)
            return true;
        if (++nodes > 200000)
            return false;
        const int i = order[pos];
        int allowed = domain[i];
        for (int j : nb[i])
            if (colour[j] >= 0)
                allowed &= ~(1 << colour[j]);
        for (int c = 0; c < U.k; c++) {
            if (!(allowed & (1 << c)))
                continue;
            colour[i] = c;
            if (go(pos + 1))
                return true;
        }
        colour[i] = -1;
        return false;
    };
    if (!go(0))
        return false;
    if (out) {
        out->resize(m);
        for (int i = 0; i < m; i++)
            (*out)[i] = static_cast<uint8_t>(colour[i]);
    }
    return true;
}

std::vector<int> orbit_vertices(const std::vector<int> &orbit_ids) {
    std::vector<int> list;
    for (int o : orbit_ids)
        list.insert(list.end(), g_orbits[o].begin(), g_orbits[o].end());
    return list;
}

// Does a row of base orbit oi extend to the newcomers when the base orbits in `also` are removed too?
bool orow_extends(const Base &b, int oi, const std::vector<int> &also, const std::vector<int> &newcomers,
                  Row *used = nullptr) {
    for (const Row &row : b.orows[oi]) {
        if (also.empty()) {
            if (extend(b, row, newcomers, nullptr)) {
                if (used)
                    *used = row;
                return true;
            }
            continue;
        }
        thread_local Row r; // reused per thread (no allocation per row; the chaos stage)
        r = row;
        for (int a : also)
            for (int u : g_orbits[b.borbit[a]])
                r[b.lof[u]] = 255;
        if (extend(b, r, newcomers, nullptr)) {
            if (used)
                *used = r;
            return true;
        }
    }
    return false;
}

// From a proper colouring of B - X + Y (local graph `local`): rows of B - O for every O in X, and point rows of
// B - h for every vertex h of X, wherever the other removed vertices can be coloured.
void learn_orbit(Base &b, const std::vector<int> &xs, const Local &local, const std::vector<uint8_t> &colour) {
    setup_lof(b);
    Row partial(b.n(), 255);
    {
        std::vector<int> local_of(U.n, -1);
        for (size_t i = 0; i < local.vertex.size(); i++)
            local_of[local.vertex[i]] = static_cast<int>(i);
        for (int i = 0; i < b.n(); i++) {
            const int j = local_of[b.vertex[i]];
            if (j >= 0)
                partial[i] = colour[j];
        }
    }
    for (int oi : xs) {
        std::vector<int> fresh;
        for (int other : xs)
            if (other != oi)
                for (int u : g_orbits[b.borbit[other]])
                    fresh.push_back(u);
        std::vector<uint8_t> extra;
        if (!extend(b, partial, fresh, &extra))
            continue;
        Row row = partial;
        for (size_t i = 0; i < fresh.size(); i++)
            row[b.lof[fresh[i]]] = extra[i];
        add_orow(b, oi, row);
        // point rows for the vertices of this orbit: B - h needs the rest of the orbit coloured as well
        for (int h : g_orbits[b.borbit[oi]]) {
            std::vector<int> rest;
            for (int u : g_orbits[b.borbit[oi]])
                if (u != h)
                    rest.push_back(u);
            std::vector<uint8_t> more;
            if (!extend(b, row, rest, &more))
                continue;
            Row point = row;
            for (size_t i = 0; i < rest.size(); i++)
                point[b.lof[rest[i]]] = more[i];
            add_row_sym(b, b.lof[h], point);
        }
    }
}

// (B - O) + newcomers as an adjacency list: base vertices without O keep their order, then the newcomers.
void minus_plus_graph(const Base &b, int oi, const std::vector<int> &newcomers, std::vector<std::vector<int>> &adj,
                      std::vector<int> &pos_of_base) {
    std::vector<char> gone(b.n(), 0);
    for (int u : g_orbits[b.borbit[oi]])
        gone[b.lof[u]] = 1;
    pos_of_base.assign(b.n(), -1);
    int next = 0;
    for (int i = 0; i < b.n(); i++)
        if (!gone[i])
            pos_of_base[i] = next++;
    adj.assign(next + newcomers.size(), {});
    for (int i = 0; i < b.n(); i++) {
        if (gone[i])
            continue;
        for (int w : b.graph.adj[i])
            if (!gone[w])
                adj[pos_of_base[i]].push_back(pos_of_base[w]);
    }
    for (size_t s = 0; s < newcomers.size(); s++) {
        const int me = next + static_cast<int>(s);
        for (int w : U.adj[newcomers[s]]) {
            const int l = b.lof[w];
            if (l >= 0 && !gone[l]) {
                adj[me].push_back(pos_of_base[l]);
                adj[pos_of_base[l]].push_back(me);
            }
        }
        for (size_t t = s + 1; t < newcomers.size(); t++)
            if (U.adjacent(newcomers[s], newcomers[t])) {
                adj[me].push_back(next + static_cast<int>(t));
                adj[next + static_cast<int>(t)].push_back(me);
            }
    }
}

// Short tabu probes on (B - O) + Y for the given base orbits, in parallel: each success is a new orbit row.
long probe_orbits(Base &b, const std::vector<int> &ois, const std::vector<int> &newcomers) {
    if (ois.empty())
        return 0;
    std::atomic<long> learnt{0};
    std::atomic<int> next{0};
    std::mutex bank_guard;
    const int thread_count = std::max(1, std::min(g_threads, static_cast<int>(ois.size())));
    std::vector<uint64_t> seeds(thread_count);
    for (auto &s : seeds)
        s = g_walker_seed += 0x9E3779B97F4A7C15ULL;
    auto worker = [&](int t) {
        Rng rng{seeds[t]};
        for (;;) {
            const int at = next.fetch_add(1);
            if (at >= static_cast<int>(ois.size()))
                break;
            const int oi = ois[at];
            Row row;
            {
                std::lock_guard<std::mutex> lock(bank_guard);
                if (b.orows[oi].empty())
                    continue;
                row = b.orows[oi][rng.below(static_cast<int>(b.orows[oi].size()))];
            }
            std::vector<std::vector<int>> adj;
            std::vector<int> pos;
            minus_plus_graph(b, oi, newcomers, adj, pos);
            std::vector<uint8_t> colour(adj.size(), 255);
            for (int i = 0; i < b.n(); i++)
                if (pos[i] >= 0)
                    colour[pos[i]] = row[i];
            if (!tabu(adj, U.k, colour, S.tabu_iterations / 4, rng))
                continue;
            Row fresh(b.n(), 255);
            for (int i = 0; i < b.n(); i++)
                if (pos[i] >= 0)
                    fresh[i] = colour[pos[i]];
            std::lock_guard<std::mutex> lock(bank_guard);
            if (add_orow(b, oi, fresh))
                learnt++; // add_orow checks the row on every edge of the base
        }
    };
    std::vector<std::thread> pool;
    for (int t = 0; t < thread_count; t++)
        pool.emplace_back(worker, t);
    for (auto &thread : pool)
        thread.join();
    return learnt.load();
}

struct OCand {
    std::vector<int> xo; // base orbit indices that leave
    std::vector<int> yo; // universe orbits that come in
};

// A base with no work left keeps only its vertex list (for the containment check, novelty and the state file): its
// banks and tables are released, so a long run with many finds does not grow without bound.
void release_base(Base &b) {
    for (auto &list : b.rows) {
        list.clear();
        list.shrink_to_fit();
    }
    for (auto &seen : b.row_seen) {
        seen.clear();
        seen.rehash(0);
    }
    for (auto &list : b.orows) {
        list.clear();
        list.shrink_to_fit();
    }
    for (auto &seen : b.orow_seen) {
        seen.clear();
        seen.rehash(0);
    }
    b.decided.clear();
    b.decided.rehash(0);
    b.tried.clear();
    b.tried.rehash(0);
    b.site.clear();
    b.site.shrink_to_fit();
    b.site_nb.clear();
    b.site_nb.shrink_to_fit();
    b.free21.clear();
    b.free21.shrink_to_fit();
    b.pair21.clear();
    b.pair21.shrink_to_fit();
    b.site_pair.clear();
    b.site_pair.shrink_to_fit();
    b.joint.clear();
    b.joint.shrink_to_fit();
    b.pairs_ready = false;
    b.words21 = 0;
    b.lof.clear();
    b.lof.shrink_to_fit();
}

std::vector<int> ocand_vertices(const Base &b, const OCand &c) {
    std::vector<char> gone(b.n(), 0);
    for (int oi : c.xo)
        for (int u : g_orbits[b.borbit[oi]])
            gone[b.lof[u]] = 1;
    std::vector<int> list;
    for (int i = 0; i < b.n(); i++)
        if (!gone[i])
            list.push_back(b.vertex[i]);
    for (int u : orbit_vertices(c.yo))
        list.push_back(u);
    std::sort(list.begin(), list.end());
    return list;
}

void defer_candidate(Base &b, const std::vector<int> &vertices, const char *move, bool smaller);

// Decide one orbit candidate: 1 coloured (rows learnt), 2 a find, 0 to the hard list.
int decide_orbit(Base &b, const OCand &c, const char *move, double tier, std::vector<OCand> *hard) {
    quiet_point();
    deferred_tick();
    const std::vector<int> vertices = ocand_vertices(b, c);
    const uint64_t key = set_key(vertices);
    if (b.decided.count(key))
        return 1;
    const uint64_t canon = canonical(vertices);
    if (g_known.count(canon) || contains_smaller(vertices)) {
        b.decided.insert(key);
        return 1;
    }
    if (g_class_coloured.count(canon)) {
        b.decided.insert(key);
        g_class_skips++;
        return 1;
    }
    if (hard && class_listed_elsewhere(canon, key)) {
        g_class_skips++;
        return 3;
    } // an image is on this stage's hard list
    const Local local = induce(vertices);
    if (found_elsewhere(vertices.size(), local.edges.size(), canon)) {
        b.decided.insert(key);
        g_outside_skips++;
        return 1;
    }
    {
        std::vector<uint8_t> colour;
        if (gpu_take(key, local, colour)) {
            learn_orbit(b, c.xo, local, colour);
            class_coloured(canon);
            b.decided.insert(key);
            return 1;
        }
    }
    std::vector<int> local_of(U.n, -1);
    for (size_t i = 0; i < local.vertex.size(); i++)
        local_of[local.vertex[i]] = static_cast<int>(i);
    std::vector<std::vector<uint8_t>> starts;
    for (int oi : c.xo) {
        for (int pick = 0; pick < 4 && !b.orows[oi].empty(); pick++) {
            const Row &row = b.orows[oi][g_rng.below(static_cast<int>(b.orows[oi].size()))];
            std::vector<uint8_t> start(local.vertex.size(), 255);
            for (int i = 0; i < b.n(); i++)
                if (row[i] != 255 && local_of[b.vertex[i]] >= 0)
                    start[local_of[b.vertex[i]]] = row[i];
            starts.push_back(start);
        }
    }
    const bool quick_tier = tier == kTierQuick;
    const double time_limit = tier_limit(tier, vertices.size());
    if (!S.test_gpu_first && tried_already(b, key, time_limit)) { // no verdict under such a limit before: not again
        if (hard) {
            hard->push_back(c);
            class_list(canon, key);
            gpu_submit(key, local, true);
        }
        return 0;
    }
    const bool solver_first = S.solver_first && quick_tier && !g_quick_off && !S.test_gpu_first; // fg37
    auto walk = [&]() -> bool {
        std::vector<uint8_t> colour;
        if (!S.test_gpu_first && walkers(local, U.k, starts, S.walk, colour)) {
            learn_orbit(b, c.xo, local, colour);
            class_coloured(canon);
            b.decided.insert(key);
            return true;
        }
        return false;
    };
    if (!solver_first && walk())
        return 1;
    if (quick_tier && (g_quick_off || S.test_gpu_first) && hard) {
        hard->push_back(c);
        class_list(canon, key);
        gpu_submit(key, local, true);
        return 0;
    }
    if (tier == kTierMid && S.test_gpu_first) {
        gpu_wait_for(key);
        std::vector<uint8_t> colour;
        if (gpu_take(key, local, colour)) {
            learn_orbit(b, c.xo, local, colour);
            class_coloured(canon);
            b.decided.insert(key);
            return 1;
        }
    }
    const Verdict verdict = exact(local, U.k, time_limit, 0);
    conclude(vertices, local.edges.size(), b.name, move, verdict, time_limit);
    if (quick_tier)
        quick_tier_result(b, move, verdict);
    if (verdict.code == 10) {
        learn_orbit(b, c.xo, local, verdict.colour);
        class_coloured(canon);
        gpu_settled(key);
        b.decided.insert(key);
        b.tried.erase(key);
        return 1;
    }
    if (verdict.code == 0) {
        if (solver_first && walk())
            return 1; // no verdict under the quick limit: the walkers after all
        note_no_verdict(b, key, time_limit);
        if (hard) {
            hard->push_back(c);
            class_list(canon, key);
            gpu_submit(key, local, true);
        }
        return 0;
    }
    gpu_settled(key);
    b.decided.insert(key);
    b.tried.erase(key);
    register_find(&b, vertices, move, verdict);
    if (g_last_pending)
        return 0; // refused once only: it waits in the long-limit queue
    return 2;
}

bool run_hard_orbit(Base &b, std::vector<OCand> &hard, const char *move, bool smaller) {
    // orbits need not have equal sizes (the centre is an orbit of one point; the classic field
    // has orbits of 1, 2, 3, 6 and 12), so "fewer vertices" is decided per candidate by its vertex count, and a graph with
    // fewer vertices than the current base ends the stage through g_turn_now (register_find)
    (void)smaller;
    if (hard.empty())
        return false;
    hard_begin("middle limit", static_cast<long>(hard.size()));
    std::vector<OCand> harder;
    for (const OCand &c : cpu_order(hard)) {
        decide_orbit(b, c, move, kTierMid, &harder);
        hard_step();
        if (g_turn_now)
            return true;
    }
    if (harder.empty())
        return false;
    if (S.defer_long) {
        std::vector<std::pair<size_t, size_t>> front; // (edges, index) of same-size or larger frontier candidates
        std::vector<char> now(harder.size(), 0);
        for (size_t i = 0; i < harder.size(); i++) {
            const std::vector<int> vs = ocand_vertices(b, harder[i]);
            size_t edges = 0;
            if (vs.size() < b.vertex.size())
                now[i] = 1; // fewer vertices than the base: always at once
            else if (frontier_candidate(vs, &edges))
                front.push_back({edges, i});
        }
        std::sort(front.begin(), front.end());
        if (front.size() > kFrontierInline)
            front.resize(kFrontierInline);
        for (const auto &f : front)
            now[f.second] = 1;
        std::vector<OCand> inline_list;
        size_t deferred = 0;
        for (size_t i = 0; i < harder.size(); i++) {
            if (now[i]) {
                inline_list.push_back(harder[i]);
                continue;
            }
            defer_candidate(b, ocand_vertices(b, harder[i]), move, false);
            deferred++;
        }
        if (deferred)
            say("%s: %s: %zu candidates go to the long-limit queue (and to %s/hard/)", b.name.c_str(), move, deferred,
                S.out.c_str());
        if (inline_list.empty())
            return false;
        say("%s: %s: %zu candidates would be the best graphs of this run: solved now under the long limit",
            b.name.c_str(), move, inline_list.size());
        harder.swap(inline_list);
    }
    say("%s: %s: %zu candidates go to the long limit (%.0f s each at most)", b.name.c_str(), move, harder.size(),
        S.hard);
    if (S.frontier_files)
        for (const OCand &c : harder)
            write_inline_hard(b, ocand_vertices(b, c), move);
    hard_begin("long limit", static_cast<long>(harder.size()));
    long refused = 0, coloured = 0, undecided = 0;
    for (const OCand &c : cpu_order(harder)) {
        if (g_finds >= S.max_finds)
            return false;
        const int result = decide_orbit(b, c, move, S.hard, nullptr);
        hard_step();
        if (result == 2)
            refused++;
        else if (result == 1)
            coloured++;
        else
            undecided++;
        if (result == 0 && S.defer_long)
            write_for_other_machines(b, ocand_vertices(b, c), move);
        if (g_turn_now)
            return true;
    }
    say("%s: %s: long limit done: %ld coloured, %ld refused (written as finds), %ld without a verdict", b.name.c_str(),
        move, coloured, refused, undecided);
    return false;
}

// Orbit stage 0: the orbit bank.
bool stage_orbit_bank(Base &b) {
    setup_lof(b);
    const int m = static_cast<int>(b.borbit.size());
    StageScope scope(base_text(b), "orbit bank", m, "orbits", kBankLabels);
    int by_walkers = 0, by_solver = 0, not_critical = 0, from_points = 0;
    std::vector<int> hard;
    for (int pass = 0; pass < 2; pass++) {
        for (int oi = 0; oi < m; oi++) {
            if (!b.orows[oi].empty())
                continue;
            if (pass == 1 && std::find(hard.begin(), hard.end(), oi) == hard.end())
                continue;
            if (pass == 0)
                stage_at(oi, by_walkers, by_solver, static_cast<long>(hard.size()));
            quiet_point();
            const std::vector<int> &orbit = g_orbits[b.borbit[oi]];
            // point rows of any vertex of the orbit restrict to B - O at once
            for (int u : orbit)
                for (const Row &row : b.rows[b.lof[u]]) {
                    Row r = row;
                    for (int w : orbit)
                        r[b.lof[w]] = 255;
                    if (add_orow(b, oi, r))
                        from_points++;
                }
            if (!b.orows[oi].empty())
                continue;
            std::vector<int> vertices;
            std::vector<char> gone(b.n(), 0);
            for (int u : orbit)
                gone[b.lof[u]] = 1;
            for (int i = 0; i < b.n(); i++)
                if (!gone[i])
                    vertices.push_back(b.vertex[i]);
            if (contains_smaller(vertices)) {
                not_critical++;
                continue;
            }
            const Local local = induce(vertices);
            const uint64_t hole_key = set_key(vertices);
            const double hole_limit = pass == 0 ? S.mid : S.hard;
            if (tried_already(b, hole_key, hole_limit)) { // no verdict under such a limit when this stage ran before
                if (pass == 0)
                    hard.push_back(oi);
                else
                    hard_step();
                continue;
            }
            Verdict verdict;
            if (pass == 0 && S.solver_first)
                verdict = exact(local, U.k, S.quick, 0); // the solver before the walkers
            if (pass == 0 && verdict.code == 0) {
                std::vector<std::vector<uint8_t>> starts;
                for (int other = 0; other < m && starts.size() < 12; other++) {
                    if (other == oi || b.orows[other].empty())
                        continue;
                    const Row &row = b.orows[other][g_rng.below(static_cast<int>(b.orows[other].size()))];
                    std::vector<uint8_t> start;
                    for (int i = 0; i < b.n(); i++)
                        if (!gone[i])
                            start.push_back(row[i]);
                    starts.push_back(start);
                }
                std::vector<uint8_t> colour;
                if (walkers(local, U.k, starts, S.walk, colour)) {
                    Row row(b.n(), 255);
                    for (int i = 0, j = 0; i < b.n(); i++)
                        if (!gone[i])
                            row[i] = colour[j++];
                    if (add_orow(b, oi, row))
                        by_walkers++;
                    continue;
                }
            }
            if (verdict.code == 0)
                verdict = exact(local, U.k, hole_limit, 0);
            if (verdict.code == 0)
                note_no_verdict(b, hole_key, hole_limit);
            if (pass == 1)
                hard_step();
            if (verdict.code == 10) {
                Row row(b.n(), 255);
                for (int i = 0, j = 0; i < b.n(); i++)
                    if (!gone[i])
                        row[i] = verdict.colour[j++];
                add_orow(b, oi, row);
                by_solver++;
            } else if (verdict.code == 20) {
                if (!g_known.count(canonical(vertices)))
                    register_find(&b, vertices, "1 orbit out", verdict);
                if (!g_last_pending)
                    not_critical++; // a single refusal does not retire the base
                g_last_pending = false;
            } else if (pass == 0) {
                hard.push_back(oi);
            } else {
                say("%s: orbit of universe vertex %d: no verdict within %.0f s; used without a row", b.name.c_str(),
                    orbit[0], S.hard);
            }
        }
        if (pass == 0 && !hard.empty()) {
            say("%s: orbit bank: %zu orbits go to the long limit", b.name.c_str(), hard.size());
            hard_begin("long limit", static_cast<long>(hard.size()));
        }
    }
    if (g_stop_asked.load())
        quiet_point(); // leaves before the base is retired or its orbit bank counted as ready (the last call may have been cut)
    if (not_critical) {
        say("%s: %d of its orbits can go without losing the property: the base is retired in favour of the smaller graphs",
            b.name.c_str(), not_critical);
        b.stage = 99;
        b.ostage = 1 << 20;
        return true;
    }
    long kempe = 0;
    for (int oi = 0; oi < m; oi++) {
        // Removing the only orbit leaves no colours to exchange.
        if (static_cast<int>(g_orbits[b.borbit[oi]].size()) >= b.n())
            continue;
        for (int tries = 0;
             tries < 6 * S.rows_wanted && static_cast<int>(b.orows[oi].size()) < S.rows_wanted && !b.orows[oi].empty();
             tries++) {
            Row r = b.orows[oi][g_rng.below(static_cast<int>(b.orows[oi].size()))];
            int v;
            do
                v = g_rng.below(b.n());
            while (r[v] == 255);
            const uint8_t c1 = r[v];
            uint8_t c2;
            do
                c2 = static_cast<uint8_t>(g_rng.below(U.k));
            while (c2 == c1);
            std::vector<int> stack{v};
            std::vector<char> seen(b.n(), 0);
            seen[v] = 1;
            while (!stack.empty()) {
                const int x = stack.back();
                stack.pop_back();
                for (int w : b.graph.adj[x])
                    if (!seen[w] && r[w] != 255 && (r[w] == c1 || r[w] == c2)) {
                        seen[w] = 1;
                        stack.push_back(w);
                    }
            }
            for (int x = 0; x < b.n(); x++)
                if (seen[x])
                    r[x] = r[x] == c1 ? c2 : c1;
            if (add_orow(b, oi, r))
                kempe++;
        }
    }
    setup_osite(b);
    long total = 0;
    for (const auto &list : b.orows)
        total += static_cast<long>(list.size());
    say("%s: orbit bank ready: %d orbits, %ld orbit rows (from point rows %d, walkers %d, solver %d, Kempe %ld); %zu outside orbits touch it",
        b.name.c_str(), m, total, from_points, by_walkers, by_solver, kempe, b.osite.size());
    return false;
}

// One orbit move: kout orbits out, jin orbits in.
// Each bit denotes one actual row for a fixed omitted orbit. Disconnected
// additions can share that row only if the same bit survives every test.
// The bank only appends rows, including while probing this stage.
class OrbitScreen {
    struct Entry {
        uint64_t mask = 0;
        size_t checked = 0;
    };
    const Base &base;
    std::vector<Entry> entries;

  public:
    OrbitScreen(const Base &b, int width) : base(b) {
        const size_t count = b.osite.size() * b.borbit.size();
        if (width > 1 && count * sizeof(Entry) <= std::min(64.0, S.memory_mb) * 1e6)
            entries.resize(count);
    }

    bool independent(const std::vector<int> &sites) const {
        if (entries.empty())
            return false;
        // A group element sends either endpoint to its orbit's representative.
        // Its neighbour stays in the other orbit.
        for (size_t i = 0; i < sites.size(); ++i) {
            int rep = g_orbits[base.osite[sites[i]]].front();
            for (size_t j = 0; j < i; ++j)
                for (int v : g_orbits[base.osite[sites[j]]])
                    if (U.adjacent(rep, v))
                        return false;
        }
        return true;
    }

    bool extends(int oi, const std::vector<int> &sites) {
        const auto &rows = base.orows[oi];
        const size_t limit = std::min<size_t>(64, rows.size());
        uint64_t common = ~0ULL;
        for (int site : sites) {
            auto &entry = entries[site * base.borbit.size() + oi];
            const auto &orbit = g_orbits[base.osite[site]];
            for (; entry.checked < limit; ++entry.checked)
                if (extend(base, rows[entry.checked], orbit, nullptr))
                    entry.mask |= 1ULL << entry.checked;
            common &= entry.mask;
            if (!common)
                return false;
        }
        return true;
    }
};

// Advance a fixed-width subset in the same order as the nested loops.
bool next_subset(std::vector<int> &pick, int size) {
    const int width = static_cast<int>(pick.size());
    for (int i = width - 1; i >= 0; --i) {
        if (pick[i] < size - width + i) {
            ++pick[i];
            for (int j = i + 1; j < width; ++j)
                pick[j] = pick[j - 1] + 1;
            return true;
        }
    }
    return false;
}

bool stage_orbit_move(Base &b, int kout, int jin) {
    setup_lof(b);
    if (b.osite.empty())
        setup_osite(b);
    char move[48];
    snprintf(move, sizeof move, "%d orbit%s out, %d in", kout, kout == 1 ? "" : "s", jin);
    const bool smaller = kout > jin;
    const int sites = static_cast<int>(b.osite.size());
    if (jin < 1 || jin > sites)
        return false;
    // Stop the calculation at the stage limit, before the product can overflow.
    int64_t count = 1;
    for (int i = 1; i <= std::min(jin, sites - jin); ++i) {
        count = count * (sites - i + 1) / i;
        if (count > 3000000) {
            say("%s: %s: more than 3 million incoming sets (%d outside orbits), stage skipped",
                b.name.c_str(), move, sites);
            return false;
        }
    }
    const long total = static_cast<long>(count);
    StageScope scope(base_text(b), move, total, "incoming orbit sets");
    OrbitScreen screen(b, jin);
    std::vector<int> subset(jin), y(jin);
    std::iota(subset.begin(), subset.end(), 0);
    long open = 0, coloured = 0, wide = 0, reduced = 0, probes_learnt = 0;
    std::vector<OCand> hard;
    long at = 0;
    do {
        stage_at(at++, open, coloured, static_cast<long>(hard.size()));
        quiet_point();
        for (int i = 0; i < jin; ++i)
            y[i] = b.osite[subset[i]];
        const bool separate = screen.independent(subset);
        const std::vector<int> newcomers = orbit_vertices(y);
        auto unsettled = [&]() {
            std::vector<int> h;
            for (int oi = 0; oi < static_cast<int>(b.borbit.size()); oi++) {
                if (separate && screen.extends(oi, subset))
                    continue;
                // A cache miss proves nothing. Check all rows, including those
                // past the first word and any unresolved by the single-orbit cap.
                if (!orow_extends(b, oi, {}, newcomers))
                    h.push_back(oi);
            }
            return h;
        };
        std::vector<int> h = unsettled();
        if (static_cast<int>(h.size()) < kout)
            continue;
        const long learnt = probe_orbits(b, h, newcomers);
        if (learnt) {
            probes_learnt += learnt;
            h = unsettled();
        }
        if (static_cast<int>(h.size()) < kout)
            continue;
        if (static_cast<int>(h.size()) > S.max_ohset) {
            wide++;
            continue;
        }
        std::vector<int> pick(kout);
        bool found_smaller = false;
        std::function<void(int, int)> walk = [&](int from, int depth) {
            if (found_smaller)
                return;
            if (depth == kout) {
                std::vector<int> xs(kout);
                for (int i = 0; i < kout; i++)
                    xs[i] = h[pick[i]];
                for (int oi : xs) {
                    std::vector<int> also;
                    for (int other : xs)
                        if (other != oi)
                            also.push_back(other);
                    if (orow_extends(b, oi, also, newcomers))
                        return; // settled by a row
                }
                // an incoming orbit whose vertices see fewer than k vertices of the candidate changes nothing: drop it
                OCand cand{xs, y};
                for (bool again = true; again;) {
                    again = false;
                    const std::vector<int> vs = ocand_vertices(b, cand);
                    std::vector<char> in(U.n, 0);
                    for (int u : vs)
                        in[u] = 1;
                    for (size_t i = 0; i < cand.yo.size(); i++) {
                        int degree = 0;
                        for (int w : U.adj[g_orbits[cand.yo[i]][0]])
                            degree += in[w];
                        if (degree < U.k) {
                            cand.yo.erase(cand.yo.begin() + static_cast<long>(i));
                            again = true;
                            reduced++;
                            break;
                        }
                    }
                }
                // After dropping all additions, a saved row for any removed
                // orbit suffices. With no such row the deletion still needs a test.
                if (cand.yo.empty() && std::any_of(xs.begin(), xs.end(), [&](int oi) {
                        return !b.orows[oi].empty();
                    }))
                    return;
                open++;
                const int result = decide_orbit(b, cand, move, kTierQuick, &hard);
                if (result == 1)
                    coloured++;
                (void)result;
                if (g_turn_now)
                    found_smaller = true; // a graph with fewer vertices than the base
                return;
            }
            for (int i = from; i < static_cast<int>(h.size()); i++) {
                pick[depth] = i;
                walk(i + 1, depth + 1);
            }
        };
        walk(0, 0);
        if (found_smaller)
            return true;
    } while (next_subset(subset, sites));
    say("%s: %s: %ld incoming sets; after the bank %ld candidates were open: %ld coloured, %zu hard; rows learnt by probes %ld; sets with more than %d unsettled orbits %ld; newcomers dropped for low degree %ld",
        b.name.c_str(), move, total, open, coloured, hard.size(), probes_learnt, S.max_ohset, wide, reduced);
    stage_at(total, open, coloured, static_cast<long>(hard.size()));
    return run_hard_orbit(b, hard, move, smaller) || g_turn_now;
}

// Sample local exchanges near a random center. Try R additions against R + 1 removals,
// using either individual vertices or whole orbits. A small list-coloring search tests
// the stored rows before the more expensive local and exact searches.

const char *chaos_move(int r, bool orbits) {
    static std::string names[2][17];
    r = std::max(1, std::min(r, 16));
    std::string &name = names[orbits ? 1 : 0][r];
    if (name.empty())
        name = "chaos " + std::to_string(r + 1) + (orbits ? " orbits" : "") + " out, " + std::to_string(r) + " in";
    return name.c_str();
}

template <typename T>
std::vector<T> chaos_pick(std::vector<T> &from, int m, Rng &rng) { // m distinct random elements (partial Fisher-Yates)
    for (int i = 0; i < m; i++) {
        const int j = i + rng.below(static_cast<int>(from.size()) - i);
        std::swap(from[i], from[j]);
    }
    std::vector<T> picked(from.begin(), from.begin() + m);
    std::sort(picked.begin(), picked.end());
    return picked;
}

// The same into a reused vector (the chaos stage's hot path makes no allocation per move).
void chaos_pick_into(std::vector<int> &from, int m, Rng &rng, std::vector<int> &picked) {
    for (int i = 0; i < m; i++) {
        const int j = i + rng.below(static_cast<int>(from.size()) - i);
        std::swap(from[i], from[j]);
    }
    picked.assign(from.begin(), from.begin() + m);
    std::sort(picked.begin(), picked.end());
}

// The moves are drawn and tested against the bank by all threads at once (the bank is only read then); the moves that
// no row settles are then decided one after another by the main thread (decide() learns rows, so it runs alone).
struct ChaosCounters {
    std::atomic<long> tried{0}, low{0}, banked{0}, reduced{0}, repeats{0};
};

const double kChaosPhase = 1.0; // seconds of drawing per round (or until 4 open moves per thread)

struct ChaosScratch {
    std::vector<int> dist, region, rsites;
    std::vector<int> pool, ys, xs, fresh; // reused for every move (no allocation per move on the hot path)
    Row reduced;
    std::vector<char> site_seen, gone;

    ChaosScratch(int n, size_t sites) : dist(n, -1), site_seen(sites, 0) {}

    void reset() {
        for (int v : region)
            dist[v] = -1;
        for (int s : rsites)
            site_seen[s] = 0;
        region.clear();
        rsites.clear();
    }
};

// What every row of the bank leaves free at every site: free[h][r * sites + s] has bit c set when no neighbour of site s
// inside B - h has colour c in row r of hole h.  The chaos stage asks "does this row extend to these newcomers" for
// every row of every vertex near the centre, for every move; with the table that is one byte per newcomer instead of
// a walk over its neighbours.  Rows learnt by decide() are entered between two rounds (chaos_table_sync, main thread).
struct ChaosTable {
    bool on = false;
    size_t sites = 0;
    std::vector<std::vector<uint8_t>> free; // [hole]
    std::vector<size_t> rows_done;          // [hole]: rows of the hole entered so far
};

void chaos_table_sync(const Base &b, ChaosTable &t) {
    t.sites = b.site.size();
    size_t rows = 0;
    for (const auto &list : b.rows)
        rows += list.size();
    t.on = static_cast<double>(rows) * static_cast<double>(t.sites)
           <= S.memory_mb * 1.0e6 / 4; // else: the old way, by extend()
    if (!t.on) {
        t.free.clear();
        t.rows_done.clear();
        return;
    }
    t.free.resize(b.n());
    t.rows_done.resize(b.n(), 0);
    const unsigned full = (1u << U.k) - 1u;
    for (int h = 0; h < b.n(); h++) {
        std::vector<uint8_t> &f = t.free[h];
        f.resize(b.rows[h].size() * t.sites);
        for (size_t r = t.rows_done[h]; r < b.rows[h].size(); r++) {
            const Row &row = b.rows[h][r];
            uint8_t *cell = f.data() + r * t.sites;
            for (size_t s = 0; s < t.sites; s++) {
                unsigned used = 0;
                for (int x : b.site_nb[s])
                    if (row[x] != 255)
                        used |= 1u << row[x];
                cell[s] = static_cast<uint8_t>(~used & full);
            }
        }
        t.rows_done[h] = b.rows[h].size();
    }
}

// Can m vertices with these colour sets, joined among themselves as the bit masks say, be coloured?  m <= 32, no set
// empty on entry.  A node cap reached counts as "no" (not settled), as in extend().
bool colour_small(int m, const uint8_t *dom, const uint32_t *nbm, uint32_t unassigned, int &nodes) {
    if (!unassigned)
        return true;
    if (++nodes > 20000)
        return false;
    int pick = -1, fewest = 99;
    for (uint32_t scan = unassigned; scan; scan &= scan - 1) {
        const int u = fab_ctz32(scan), size = fab_popcount32(dom[u]);
        if (size < fewest) {
            fewest = size;
            pick = u;
        }
    }
    const uint32_t rest = unassigned & ~(1u << pick);
    for (unsigned bits = dom[pick]; bits; bits &= bits - 1) {
        const uint8_t bit = static_cast<uint8_t>(bits & (~bits + 1u));
        uint8_t next[32];
        memcpy(next, dom, static_cast<size_t>(m));
        bool fine = true;
        for (uint32_t nb = nbm[pick] & rest; nb; nb &= nb - 1) {
            const int v = fab_ctz32(nb);
            next[v] = static_cast<uint8_t>(next[v] & ~bit);
            if (!next[v]) {
                fine = false;
                break;
            }
        }
        if (fine && colour_small(m, next, nbm, rest, nodes))
            return true;
    }
    return false;
}

// One point move: true and `out` filled when no row of the bank settles it and it is not in b.decided.  Reads the base only.
bool chaos_point_try(const Base &b, const std::vector<std::vector<int>> &sites_of, const ChaosTable &table, Rng &rng,
                     ChaosScratch &w, Candidate &out, int &r_out, uint64_t &key_out, ChaosCounters &cnt) {
    const int n = b.n(), k = U.k;
    cnt.tried++;
    const int rmin = std::min(std::max(1, S.chaos_min), std::max(1, S.chaos_max));
    const int r = rmin + rng.below(std::max(1, S.chaos_max - rmin + 1));
    const int centre = rng.below(n);
    w.reset();
    w.region.push_back(centre);
    w.dist[centre] = 0;
    for (size_t at = 0; at < w.region.size(); at++) {
        const int v = w.region[at];
        if (w.dist[v] >= S.chaos_radius)
            continue;
        for (int x : b.graph.adj[v])
            if (w.dist[x] < 0) {
                w.dist[x] = w.dist[v] + 1;
                w.region.push_back(x);
            }
    }
    for (int v : w.region)
        for (int s : sites_of[v])
            if (!w.site_seen[s]) {
                w.site_seen[s] = 1;
                w.rsites.push_back(s);
            }
    if (static_cast<int>(w.rsites.size()) < r || static_cast<int>(w.region.size()) < r + 1) {
        cnt.low++;
        return false;
    }
    w.pool = w.rsites;
    chaos_pick_into(w.pool, r, rng, w.ys);
    const std::vector<int> &ys = w.ys;
    // the newcomers first, then the vertices that leave only among the "unresolved" ones: if a row of h (B minus h)
    // extends to the newcomers, every candidate that removes h (and more) is coloured by it, so h cannot leave
    w.fresh.clear();
    for (int y : ys)
        w.fresh.push_back(b.site[y]);
    w.pool.clear();
    const bool by_table = table.on && r <= 32;
    uint32_t nbm[32];
    bool joined = false; // some two newcomers are neighbours
    if (by_table) {
        for (int i = 0; i < r; i++)
            nbm[i] = 0;
        for (int i = 0; i < r; i++)
            for (int j = i + 1; j < r; j++)
                if (U.adjacent(w.fresh[i], w.fresh[j])) {
                    nbm[i] |= 1u << j;
                    nbm[j] |= 1u << i;
                    joined = true;
                }
    }
    const uint32_t all_new = r >= 32 ? ~0u : ((1u << r) - 1u);
    for (int h : w.region) {
        bool extends = false;
        if (by_table) {
            const uint8_t *cell = table.free[h].data();
            for (size_t row = 0, rows = b.rows[h].size(); row < rows && !extends; row++, cell += table.sites) {
                uint8_t dom[32];
                bool every = true;
                for (int i = 0; i < r; i++) {
                    dom[i] = cell[ys[i]];
                    if (!dom[i]) {
                        every = false;
                        break;
                    }
                }
                if (!every)
                    continue;
                int nodes = 0;
                extends = !joined || colour_small(r, dom, nbm, all_new, nodes);
            }
        } else {
            for (const Row &row : b.rows[h])
                if (extend(b, row, w.fresh, nullptr)) {
                    extends = true;
                    break;
                }
        }
        if (!extends)
            w.pool.push_back(h);
    }
    if (static_cast<int>(w.pool.size()) < r + 1) {
        cnt.banked++;
        return false;
    }
    chaos_pick_into(w.pool, r + 1, rng, w.xs);
    const std::vector<int> &xs = w.xs;
    // every newcomer needs k neighbours in the candidate (otherwise the candidate is a smaller one plus a vertex
    // that changes nothing)
    for (int y : ys) {
        int degree = 0;
        for (int x : b.site_nb[y])
            degree += !std::binary_search(xs.begin(), xs.end(), x);
        for (int z : ys)
            if (z != y && U.adjacent(b.site[y], b.site[z]))
                degree++;
        if (degree < k) {
            cnt.low++;
            return false;
        }
    }
    // b.decided is read-only during chaos_round: filter already-settled moves here so workers never fill the batch with repeats
    const uint64_t vkey = candidate_set_key(b, xs, ys);
    if (is_decided_candidate(b, xs, ys, vkey)) {
        cnt.repeats++;
        return false;
    }
    if (by_table) {
        // the rows of the vertices that leave, without the other ones that leave: the neighbours of each newcomer inside
        // the base are in site_nb, so no row is copied and no universe list is walked
        if (w.gone.size() != static_cast<size_t>(n))
            w.gone.assign(n, 0);
        for (int x : xs)
            w.gone[x] = 1;
        const unsigned full = (1u << k) - 1u;
        bool settled = false;
        for (size_t at = 0; at < xs.size() && !settled; at++) {
            for (const Row &row : b.rows[xs[at]]) {
                uint8_t dom[32];
                bool every = true;
                for (int i = 0; i < r && every; i++) {
                    unsigned used = 0;
                    for (int x : b.site_nb[ys[i]])
                        if (!w.gone[x])
                            used |= 1u << row[x];
                    dom[i] = static_cast<uint8_t>(~used & full);
                    every = dom[i] != 0;
                }
                if (!every)
                    continue;
                int nodes = 0;
                if (!joined || colour_small(r, dom, nbm, all_new, nodes)) {
                    settled = true;
                    break;
                }
            }
        }
        for (int x : xs)
            w.gone[x] = 0;
        if (settled) {
            cnt.banked++;
            return false;
        }
    } else {
        for (int h : xs) {
            for (const Row &row : b.rows[h]) {
                w.reduced = row;
                for (int x : xs)
                    w.reduced[x] = 255;
                if (extend(b, w.reduced, w.fresh, nullptr)) {
                    cnt.banked++;
                    return false;
                }
            }
        }
    }
    out = Candidate{xs, ys};
    r_out = r;
    key_out = vkey;
    return true;
}

// One orbit move: true and `out` filled when no orbit row settles it and it is not in b.decided.  Reads the base only.
bool chaos_orbit_try(const Base &b, const std::vector<std::vector<int>> &onb,
                     const std::vector<std::vector<int>> &osites_of, Rng &rng, ChaosScratch &w, OCand &out, int &r_out,
                     uint64_t &key_out, ChaosCounters &cnt) {
    const int nb = static_cast<int>(b.borbit.size()), k = U.k;
    cnt.tried++;
    const int r = 1 + rng.below(std::max(1, S.chaos_max_orbits));
    const int centre = rng.below(nb);
    w.reset();
    w.region.push_back(centre);
    w.dist[centre] = 0;
    for (size_t at = 0; at < w.region.size(); at++) {
        const int v = w.region[at];
        if (w.dist[v] >= S.chaos_radius)
            continue;
        for (int x : onb[v])
            if (w.dist[x] < 0) {
                w.dist[x] = w.dist[v] + 1;
                w.region.push_back(x);
            }
    }
    for (int v : w.region)
        for (int s : osites_of[v])
            if (!w.site_seen[s]) {
                w.site_seen[s] = 1;
                w.rsites.push_back(s);
            }
    if (static_cast<int>(w.rsites.size()) < r || static_cast<int>(w.region.size()) < r + 1) {
        cnt.low++;
        return false;
    }
    std::vector<int> pool_y = w.rsites;
    std::vector<int> ys;
    for (int s : chaos_pick(pool_y, r, rng))
        ys.push_back(b.osite[s]);
    const std::vector<int> newcomers = orbit_vertices(ys);
    std::vector<int> pool_x; // only orbits whose own rows do not extend (as for points)
    for (int oi : w.region)
        if (!orow_extends(b, oi, {}, newcomers))
            pool_x.push_back(oi);
    if (static_cast<int>(pool_x.size()) < r + 1) {
        cnt.banked++;
        return false;
    }
    const std::vector<int> xs = chaos_pick(pool_x, r + 1, rng);
    for (int oi : xs) {
        std::vector<int> also;
        for (int other : xs)
            if (other != oi)
                also.push_back(other);
        if (orow_extends(b, oi, also, newcomers)) {
            cnt.banked++;
            return false;
        }
    }
    OCand cand{xs, ys};
    std::vector<int> vs;
    for (bool again = true; again;) { // incoming orbits that see fewer than k vertices: dropped
        again = false;
        vs = ocand_vertices(b, cand);
        std::vector<char> in(U.n, 0);
        for (int u : vs)
            in[u] = 1;
        for (size_t i = 0; i < cand.yo.size(); i++) {
            int degree = 0;
            for (int x : U.adj[g_orbits[cand.yo[i]][0]])
                degree += in[x];
            if (degree < k) {
                cand.yo.erase(cand.yo.begin() + static_cast<long>(i));
                again = true;
                cnt.reduced++;
                break;
            }
        }
    }
    if (cand.yo.empty()) {
        cnt.banked++;
        return false;
    } // B minus orbits: coloured by the bank
    const uint64_t vkey = set_key(vs);
    if (b.decided.count(vkey)) {
        cnt.repeats++;
        return false;
    }
    out = cand;
    r_out = r;
    key_out = vkey;
    return true;
}

// Draws moves on all threads for one round; returns distinct fresh open ones (with their R).
template <typename C, typename Try>
std::vector<std::pair<C, int>> chaos_round(double until, int scratch_n, size_t scratch_sites, ChaosCounters &cnt,
                                           Try try_one) {
    const int workers = std::max(1, g_threads);
    const size_t want = 4 * static_cast<size_t>(workers);
    const double phase_end = std::min(until, elapsed_now() + kChaosPhase);
    std::vector<std::pair<C, int>> batch;
    std::unordered_set<uint64_t> batch_keys;
    std::mutex guard;
    std::atomic<bool> full{false};
    std::vector<uint64_t> seeds(workers);
    for (auto &x : seeds)
        x = g_rng.next();
    auto work = [&](int t) {
        Rng rng{seeds[t]};
        ChaosScratch w(scratch_n, scratch_sites);
        for (long it = 0; !full.load(); it++) {
            if ((it & 7) == 0 && elapsed_now() >= phase_end)
                break;
            C cand;
            int r = 0;
            uint64_t key = 0;
            if (!try_one(rng, w, cand, r, key))
                continue;
            std::lock_guard<std::mutex> lock(guard);
            if (!batch_keys.insert(key).second) {
                cnt.repeats++;
                continue;
            }
            batch.push_back({cand, r});
            if (batch.size() >= want)
                full = true;
        }
    };
    std::vector<std::thread> pool;
    for (int t = 0; t < workers; t++)
        pool.emplace_back(work, t);
    for (auto &th : pool)
        th.join();
    return batch;
}

bool stage_chaos(Base &b) {
    const int n = b.n(), k = U.k;
    setup_lof(b);
    if (b.site.empty())
        setup_sites(b);
    if (b.site.empty() || n < 2)
        return false;
    std::vector<std::vector<int>> sites_of(n); // base vertex -> sites next to it
    for (size_t s = 0; s < b.site.size(); s++)
        for (int w : b.site_nb[s])
            sites_of[w].push_back(static_cast<int>(s));
    const double began = elapsed_now(), until = began + S.chaos;
    ChaosCounters cnt;
    long open = 0, coloured = 0;
    std::map<int, std::pair<long, long>> by_r; // R -> (open after the bank, coloured by decide)
    std::vector<Candidate> hard;
    ChaosTable table;
    say("%s: chaos stage: %.0f s of random local moves \"R + 1 out, R in\" (R = %d..%d, within distance %d of a random centre), drawn on %d threads",
        b.name.c_str(), S.chaos, std::min(std::max(1, S.chaos_min), std::max(1, S.chaos_max)), S.chaos_max,
        S.chaos_radius, std::max(1, g_threads));
    StageScope scope(base_text(b), "chaos", static_cast<long>(S.chaos), "seconds");
    while (elapsed_now() < until && g_finds < S.max_finds) {
        stage_at(static_cast<long>(elapsed_now() - began), open, coloured, static_cast<long>(hard.size()));
        quiet_point();
        chaos_table_sync(b, table); // the rows learnt in the last round
        const auto batch = chaos_round<Candidate>(
            until, n, b.site.size(), cnt, [&](Rng &rng, ChaosScratch &w, Candidate &c, int &r, uint64_t &key) {
                return chaos_point_try(b, sites_of, table, rng, w, c, r, key, cnt);
            });
        for (const auto &mv : batch) {
            const uint64_t vkey = candidate_set_key(b, mv.first.out, mv.first.in);
            if (is_decided_candidate(b, mv.first.out, mv.first.in, vkey)) {
                cnt.repeats++;
                continue;
            }
            open++;
            by_r[mv.second].first++;
            const int result = decide(b, mv.first, chaos_move(mv.second, false), kTierQuick, &hard);
            if (result == 1) {
                coloured++;
                by_r[mv.second].second++;
            }
            if (result == 2 || g_turn_now) {
                say("%s: chaos stage: a graph with fewer vertices after %ld moves (%.0f s)", b.name.c_str(),
                    cnt.tried.load(), elapsed_now() - began);
                return true;
            }
            if (elapsed_now() >= until)
                break;
        }
    }
    std::string per_r;
    for (const auto &e : by_r)
        per_r += " R=" + std::to_string(e.first) + ": " + std::to_string(e.second.first) + "/"
                 + std::to_string(e.second.second) + ";";
    say("%s: chaos stage: %ld moves in %.0f s: %ld too few sites or newcomers below degree %d, %ld settled by the bank, %ld repeats, %ld open after the bank (open / coloured by R:%s), %ld coloured, %zu hard",
        b.name.c_str(), cnt.tried.load(), elapsed_now() - began, cnt.low.load(), k, cnt.banked.load(),
        cnt.repeats.load(), open, per_r.c_str(), coloured, hard.size());
    stage_at(static_cast<long>(S.chaos), open, coloured, static_cast<long>(hard.size()));
    hard_begin("middle limit", static_cast<long>(hard.size()));
    std::vector<Candidate> harder;
    for (const Candidate &c : cpu_order(hard)) {
        const int result = decide(b, c, "chaos (hard list)", kTierMid, &harder);
        hard_step();
        if (result == 2 || g_turn_now)
            return true;
    }
    return run_hard(b, harder, "chaos (hard list)", true);
}

bool stage_chaos_orbit(Base &b) {
    setup_lof(b);
    if (b.osite.empty())
        setup_osite(b);
    const int nb = static_cast<int>(b.borbit.size());
    if (nb < 2 || b.osite.empty())
        return false;
    // orbit graph: base orbits next to each base orbit, outside orbits (indices into osite) next to each base orbit
    std::unordered_map<int, int> base_index; // universe orbit -> base orbit index
    for (int oi = 0; oi < nb; oi++)
        base_index[b.borbit[oi]] = oi;
    std::unordered_map<int, int> site_index;
    for (size_t s = 0; s < b.osite.size(); s++)
        site_index[b.osite[s]] = static_cast<int>(s);
    std::vector<std::vector<int>> onb(nb), osites_of(nb);
    for (int oi = 0; oi < nb; oi++) {
        std::set<int> near_base, near_out;
        for (int u : g_orbits[b.borbit[oi]])
            for (int w : U.adj[u]) {
                const int o = g_orbit_of[w];
                if (o < 0)
                    continue;
                const auto in_base = base_index.find(o);
                if (in_base != base_index.end()) {
                    if (in_base->second != oi)
                        near_base.insert(in_base->second);
                    continue;
                }
                const auto out = site_index.find(o);
                if (out != site_index.end())
                    near_out.insert(out->second);
            }
        onb[oi].assign(near_base.begin(), near_base.end());
        osites_of[oi].assign(near_out.begin(), near_out.end());
    }
    const double began = elapsed_now(), until = began + S.chaos;
    ChaosCounters cnt;
    long open = 0, coloured = 0;
    std::map<int, std::pair<long, long>> by_r;
    std::vector<OCand> hard;
    say("%s: chaos stage (orbits): %.0f s of random local moves \"R + 1 orbits out, R in\" (R = 1..%d, within orbit distance %d of a random centre orbit), drawn on %d threads",
        b.name.c_str(), S.chaos, S.chaos_max_orbits, S.chaos_radius, std::max(1, g_threads));
    StageScope scope(base_text(b), "chaos (orbits)", static_cast<long>(S.chaos), "seconds");
    while (elapsed_now() < until && g_finds < S.max_finds) {
        stage_at(static_cast<long>(elapsed_now() - began), open, coloured, static_cast<long>(hard.size()));
        quiet_point();
        const auto batch = chaos_round<OCand>(until, nb, b.osite.size(), cnt,
                                              [&](Rng &rng, ChaosScratch &w, OCand &c, int &r, uint64_t &key) {
                                                  return chaos_orbit_try(b, onb, osites_of, rng, w, c, r, key, cnt);
                                              });
        for (const auto &mv : batch) {
            if (b.decided.count(set_key(ocand_vertices(b, mv.first)))) {
                cnt.repeats++;
                continue;
            }
            open++;
            by_r[mv.second].first++;
            const int result = decide_orbit(b, mv.first, chaos_move(mv.second, true), kTierQuick, &hard);
            if (result == 1) {
                coloured++;
                by_r[mv.second].second++;
            }
            if (g_turn_now) {
                say("%s: chaos stage (orbits): a graph with fewer vertices after %ld moves (%.0f s)", b.name.c_str(),
                    cnt.tried.load(), elapsed_now() - began);
                return true;
            }
            if (elapsed_now() >= until)
                break;
        }
    }
    std::string per_r;
    for (const auto &e : by_r)
        per_r += " R=" + std::to_string(e.first) + ": " + std::to_string(e.second.first) + "/"
                 + std::to_string(e.second.second) + ";";
    say("%s: chaos stage (orbits): %ld moves in %.0f s: %ld too few orbits nearby, %ld settled by the bank, %ld repeats, %ld open after the bank (open / coloured by R:%s), %ld coloured, %zu hard; newcomers dropped for low degree %ld",
        b.name.c_str(), cnt.tried.load(), elapsed_now() - began, cnt.low.load(), cnt.banked.load(), cnt.repeats.load(),
        open, per_r.c_str(), coloured, hard.size(), cnt.reduced.load());
    stage_at(static_cast<long>(S.chaos), open, coloured, static_cast<long>(hard.size()));
    return run_hard_orbit(b, hard, "chaos (orbits)", true) || g_turn_now;
}

// Deferred work. Export unresolved cases to hard/ and record them in hard.tsv.
// A returned negative result requires a second solve with permuted labels.
// Revisit queued cases after --defer-wait seconds or when no other work remains.

struct Deferred {
    std::string base, name, move;
    std::vector<int> vertices;
    bool smaller = false;
    double since = 0;
    bool has_first_refusal = false;
    unsigned long long first_nodes = 0;
    double first_seconds = 0;
    bool local_attempts_exhausted = false;
};

std::vector<Deferred> g_deferred;
std::unordered_set<uint64_t> g_deferred_keys;

size_t g_deferred_count() {
    return g_deferred.size();
}

bool has_local_deferred() {
    for (const Deferred &d : g_deferred)
        if (!d.local_attempts_exhausted)
            return true;
    return false;
}

// Include the active job in any checkpoint taken before or during its solve.
// The base already records the key, so losing the job would prevent a retry.
const Deferred *g_deferred_inflight = nullptr;

struct InflightScope {
    const Deferred *before;

    explicit InflightScope(const Deferred *d) : before(g_deferred_inflight) {
        g_deferred_inflight = d;
    }

    ~InflightScope() {
        g_deferred_inflight = before;
    }
};

void write_deferred(FILE *f) {
    std::vector<const Deferred *> all;
    for (const Deferred &d : g_deferred)
        all.push_back(&d);
    if (g_deferred_inflight && !g_deferred_inflight->vertices.empty())
        all.push_back(g_deferred_inflight);
    fprintf(f, "deferred %zu\n", all.size());
    for (const Deferred *dp : all) {
        const Deferred &d = *dp;
        std::string move = d.move.empty() ? std::string("-") : d.move;
        for (char &ch : move)
            if (ch == ' ')
                ch = '_';
        if (!d.has_first_refusal && !d.local_attempts_exhausted) {
            fprintf(f, "w %s %s %s %d %zu", d.name.c_str(), d.base.c_str(), move.c_str(), d.smaller ? 1 : 0,
                    d.vertices.size());
        } else {
            fprintf(f, "w2 %s %s %s %d %d %llu %.6f %d %zu", d.name.c_str(), d.base.c_str(), move.c_str(),
                    d.smaller ? 1 : 0, d.has_first_refusal ? 1 : 0, d.first_nodes, d.first_seconds,
                    d.local_attempts_exhausted ? 1 : 0, d.vertices.size());
        }
        for (int v : d.vertices)
            fprintf(f, " %d", v);
        fputc('\n', f);
    }
}

void write_hard_files(const Deferred &d) {
#ifdef _WIN32
    _mkdir((S.out + "/hard").c_str());
#else
    mkdir((S.out + "/hard").c_str(), 0775);
#endif
    const Local local = induce(d.vertices);
    const std::string stem = S.out + "/hard/" + d.name;
    {
        std::ofstream f(stem + ".vtx");
        for (int v : d.vertices)
            f << v << "\n";
    }
    if (!S.lean) {
        std::ofstream f(stem + ".edges");
        for (const auto &e : local.edges)
            f << e.first << " " << e.second << "\n";
    }
    FILE *t = fopen((S.out + "/hard/hard.tsv").c_str(), "a");
    if (t) {
        fprintf(t, "%s\t%zu\t%zu\t%s\t%s\n", d.name.c_str(), d.vertices.size(), local.edges.size(), d.base.c_str(),
                d.move.c_str());
        fclose(t);
    }
}

// (--frontier-files): a candidate the run is about to solve itself under the long limit, written to <out>/hard/ like a
// waiting one so that other machines can work on it at the same time.  It does not enter the queue: the run goes on as before.
void write_inline_hard(const Base &b, const std::vector<int> &vertices, const char *move) {
    const uint64_t canon = canonical(vertices);
    Deferred d;
    d.base = b.name;
    d.move = std::string((move && *move) ? move : "-") + " (inline)";
    d.vertices = vertices;
    char name[64];
    snprintf(name, sizeof name, "h%zu_%08llx", vertices.size(), static_cast<unsigned long long>(canon & 0xFFFFFFFFULL));
    d.name = name;
    if (std::ifstream(S.out + "/hard/" + d.name + ".vtx"))
        return;
    write_hard_files(d);
}

void defer_candidate(Base &b, const std::vector<int> &vertices, const char *move, bool smaller) {
    const uint64_t canon = canonical(vertices);
    if (g_known.count(canon) || !g_deferred_keys.insert(canon).second)
        return;
    Deferred d;
    d.base = b.name;
    d.move = (move && *move) ? move : "-";
    d.vertices = vertices;
    d.smaller = smaller;
    d.since = elapsed_now();
    char name[64];
    snprintf(name, sizeof name, "h%zu_%08llx", vertices.size(), static_cast<unsigned long long>(canon & 0xFFFFFFFFULL));
    d.name = name;
    write_hard_files(d);
    b.decided.insert(set_key(vertices));
    g_deferred.push_back(d);
    if (GS.on)
        gpu_submit(set_key(vertices), induce(vertices),
                   false); // the GPU screen takes the queue when the hard lists are empty
}

// a graph refused once whose second run gave no verdict (or an outside refusal not confirmed here) waits in
// the long-limit queue and in hard/ - it is not a find and not a base.  Called from register_find.
void keep_waiting(Base *parent, const std::vector<int> &vertices, const char *move, const Verdict *first,
                  bool local_exhausted, const std::string *preserve_name) {
    const uint64_t canon = canonical(vertices);
    for (Deferred &d : g_deferred) {
        if (canonical(d.vertices) == canon) {
            if (first && first->code == 20) {
                d.has_first_refusal = true;
                d.first_nodes = first->nodes;
                d.first_seconds = first->seconds;
            }
            if (local_exhausted)
                d.local_attempts_exhausted = true;
            return;
        }
    }
    Deferred d;
    d.base = parent ? parent->name : "-";
    d.move = (move && *move) ? move : "-";
    d.vertices = vertices;
    d.smaller = parent && vertices.size() < parent->vertex.size();
    d.since = elapsed_now();
    if (first && first->code == 20) {
        d.has_first_refusal = true;
        d.first_nodes = first->nodes;
        d.first_seconds = first->seconds;
    }
    d.local_attempts_exhausted = local_exhausted;
    if (preserve_name && !preserve_name->empty()) {
        d.name = *preserve_name;
    } else {
        char name[64];
        snprintf(name, sizeof name, "h%zu_%08llx", vertices.size(),
                 static_cast<unsigned long long>(canon & 0xFFFFFFFFULL));
        d.name = name;
    }
    if (!std::ifstream(S.out + "/hard/" + d.name + ".vtx"))
        write_hard_files(d);
    g_deferred_keys.insert(canon);
    g_deferred.push_back(std::move(d));
}

// An outside verdict for a waiting candidate: 10 COLOURABLE, 20 NOT_COLOURABLE, 0 none.
// COLOURABLE counts only with a colouring that is proper on every edge: "COLOURABLE <one digit per vertex, in .vtx
// order>" (the colours 0 .. k-1).  A bare word is logged once and ignored.  NOT_COLOURABLE counts as a first run only:
// the run's own second run must refuse too before the graph is written.
std::unordered_set<std::string> g_bare_verdicts_logged;
std::unordered_set<std::string> g_outside_used; // outside refusals already taken as a first run (each is used once)

int outside_verdict(const Deferred &d) {
    std::ifstream f(S.out + "/hard/" + d.name + ".verdict");
    std::string word;
    if (!(f >> word))
        return 0;
    if (word == "NOT_COLOURABLE")
        return 20;
    if (word != "COLOURABLE")
        return 0;
    std::string digits;
    const Local local = induce(d.vertices);
    std::vector<uint8_t> colour;
    if (f >> digits && digits.size() == local.vertex.size()) {
        for (char ch : digits) {
            if (ch < '0' || ch - '0' >= U.k) {
                colour.clear();
                break;
            }
            colour.push_back(static_cast<uint8_t>(ch - '0'));
        }
    }
    if (colour.size() == local.vertex.size() && proper(local, colour, U.k))
        return 10;
    if (g_bare_verdicts_logged.insert(d.name).second)
        say("waiting candidate %s: an outside COLOURABLE without a colouring that is proper on every edge: not taken (write \"COLOURABLE <%zu digits>\")",
            d.name.c_str(), local.vertex.size());
    return 0;
}

Base *find_base(const std::string &name) {
    for (auto &b : g_bases)
        if (b->name == name)
            return b.get();
    return nullptr;
}

// Keep unresolved candidates on disk for later processing.
void write_for_other_machines(const Base &b, const std::vector<int> &vertices, const char *move) {
    Deferred d;
    d.base = b.name;
    d.move = move;
    d.vertices = vertices;
    char name[64];
    snprintf(name, sizeof name, "h%zu_%08llx", vertices.size(),
             static_cast<unsigned long long>(canonical(vertices) & 0xFFFFFFFFULL));
    d.name = name;
    write_hard_files(d);
    say("%s: %s: %s (%zu vertices) has no verdict under the long limit: written to %s/hard/ for other machines",
        b.name.c_str(), move, name, vertices.size(), S.out.c_str());
}

// Outside verdicts (<out>/hard/<name>.verdict) for the waiting candidates.  Returns true if a graph was found.
bool take_outside_verdicts() {
    bool found = false;
    for (size_t i = 0; i < g_deferred.size();) {
        if (gpu_has(set_key(g_deferred[i].vertices))) { // coloured by the GPU screen (checked on every edge)
            const Local local = induce(g_deferred[i].vertices);
            std::vector<uint8_t> colour;
            if (gpu_take(set_key(g_deferred[i].vertices), local, colour)) {
                say("waiting candidate %s: coloured by the GPU screen: settled", g_deferred[i].name.c_str());
                class_coloured(canonical(g_deferred[i].vertices));
                g_deferred.erase(g_deferred.begin() + static_cast<long>(i));
                continue;
            }
        }
        const int outside = outside_verdict(g_deferred[i]);
        if (outside == 10) {
            say("waiting candidate %s: COLOURABLE by an outside verdict (its colouring checked on every edge): settled",
                g_deferred[i].name.c_str());
            class_coloured(canonical(g_deferred[i].vertices));
            gpu_settled(set_key(g_deferred[i].vertices));
            g_deferred.erase(g_deferred.begin() + static_cast<long>(i));
            continue;
        }
        if (outside == 20 && (g_deferred[i].has_first_refusal || g_outside_used.count(g_deferred[i].name))) {
            i++;
            continue;
        } // used once already
        if (outside == 20) {
            g_outside_used.insert(g_deferred[i].name);
            Deferred d = g_deferred[i];
            g_deferred.erase(g_deferred.begin() + static_cast<long>(i));
            InflightScope inflight(&d); // a state saved during the second run still holds it
            say("waiting candidate %s: NOT_COLOURABLE by an outside verdict; the run makes its own second run before writing it",
                d.name.c_str());
            Verdict first;
            first.code = 20;
            if (register_find(find_base(d.base), d.vertices, (d.move + " (outside first run)").c_str(), first, &d.name))
                found = true;
            continue;
        }
        i++;
    }
    return found;
}

// The run's own turn on waiting candidate number `pick` (long limit).  Returns true if a graph was found.
bool solve_deferred(size_t pick) {
    Deferred d = g_deferred[pick];
    g_deferred.erase(g_deferred.begin() + static_cast<long>(pick));
    InflightScope inflight(&d); // a state saved during the solver call still holds it
    const uint64_t canon = canonical(d.vertices);
    if (g_known.count(canon) || contains_smaller(d.vertices))
        return false;
    const Local local = induce(d.vertices);
    if (found_elsewhere(d.vertices.size(), local.edges.size(), canon)) {
        g_outside_skips++;
        return false;
    }
    const uint64_t vkey = set_key(d.vertices);
    {
        std::vector<uint8_t> colour;
        if (gpu_take(vkey, local, colour)) {
            say("waiting candidate %s: coloured by the GPU screen", d.name.c_str());
            class_coloured(canon);
            return false;
        }
    }
    bool found = false;
    {
        ProgressSave keep; // may run inside another stage (deferred_tick)
        StageScope scope("waiting candidate " + d.name + " (from " + d.base + ")", "long-limit queue",
                         static_cast<long>(g_deferred.size()) + 1, "candidates");
        hard_begin("long limit", 1);
        if (d.has_first_refusal) {
            say("waiting candidate %s (%zu vertices from %s, %s): first refusal already in hand (%llu nodes, %.0f s); running second run directly",
                d.name.c_str(), d.vertices.size(), d.base.c_str(), d.move.c_str(), d.first_nodes, d.first_seconds);
            Verdict first;
            first.code = 20;
            first.nodes = d.first_nodes;
            first.seconds = d.first_seconds;
            if (register_find(find_base(d.base), d.vertices, d.move.c_str(), first, &d.name))
                found = true;
            if (!g_last_pending)
                gpu_settled(vkey);
            hard_step();
        } else {
            const Verdict verdict = exact(local, U.k, S.hard, 0);
            conclude(d.vertices, local.edges.size(), d.base, d.move.c_str(), verdict, S.hard);
            hard_step();
            if (verdict.code == 20) {
                if (register_find(find_base(d.base), d.vertices, d.move.c_str(), verdict, &d.name))
                    found = true;
                if (!g_last_pending)
                    gpu_settled(vkey);
            } else if (verdict.code == 10) {
                say("waiting candidate %s: coloured under the long limit", d.name.c_str());
                class_coloured(canon);
                gpu_settled(vkey);
            } else {
                say("waiting candidate %s (%zu vertices from %s, %s): no verdict within %.0f s; left in %s/hard/ for other machines",
                    d.name.c_str(), d.vertices.size(), d.base.c_str(), d.move.c_str(), S.hard, S.out.c_str());
                d.local_attempts_exhausted = !g_stop_asked.load(); // (a call cut by a stop request was no attempt)
                g_deferred_inflight = nullptr;                     // it goes back into the queue itself
                g_deferred.push_back(std::move(d)); // keep waiting so take_outside_verdicts() / GPU can still settle it
                if (g_stop_asked.load()) {
                    g_deferred_inflight = nullptr;
                    quiet_point();
                } // Save the checkpoint before exiting on STOP.
            }
        }
    }
    if (g_stop_asked.load()) {
        g_deferred_inflight = nullptr;
        quiet_point();
    }
    return found;
}

// Work on the waiting candidates between stages: outside verdicts first; then (if allowed) one candidate under the
// long limit: one with fewer vertices than every base at once, else the smallest one if nothing else is left, else
// the oldest one past --defer-wait.  Locally exhausted candidates stay in g_deferred for outside/GPU verdicts only.
// Returns true if a graph was found.
bool work_deferred(bool take_any) {
    if (g_stop_asked.load())
        quiet_point();
    bool found = take_outside_verdicts();
    if (g_stop_asked.load())
        quiet_point();
    if (g_deferred.empty())
        return found;
    size_t pick = g_deferred.size();
    for (size_t i = 0; i < g_deferred.size() && pick == g_deferred.size(); i++) {
        if (!g_deferred[i].local_attempts_exhausted && below_every_base(g_deferred[i].vertices))
            pick = i;
    }
    if (pick == g_deferred.size()) {
        for (size_t i = 0; i < g_deferred.size(); i++) {
            if (g_deferred[i].local_attempts_exhausted)
                continue;
            if (take_any) {
                if (pick == g_deferred.size() || g_deferred[i].vertices.size() < g_deferred[pick].vertices.size())
                    pick = i;
            } else if (elapsed_now() - g_deferred[i].since >= S.defer_wait
                       && (pick == g_deferred.size() || g_deferred[i].since < g_deferred[pick].since))
                pick = i;
        }
    }
    if (pick == g_deferred.size())
        return found;
    return solve_deferred(pick) || found;
}

// Check the deferred queue between candidates, even during long stages.
double g_next_tick = 0;
bool g_in_tick = false;

bool deferred_tick() {
    if (g_stop_asked.load())
        quiet_point();
    if (g_in_tick || g_deferred.empty())
        return false;
    const double now = elapsed_now();
    if (now < g_next_tick)
        return false;
    g_next_tick = now + 60;
    g_in_tick = true;
    bool found = take_outside_verdicts();
    for (size_t i = 0; i < g_deferred.size(); i++) {
        if (g_deferred[i].local_attempts_exhausted || !below_every_base(g_deferred[i].vertices))
            continue;
        found = solve_deferred(i) || found;
        break; // one per tick
    }
    g_in_tick = false;
    return found;
}

// Try grouped deletions and retain reductions supported by completed solver decisions.

std::vector<int> descend(const std::vector<int> &start, const std::vector<std::vector<int>> &groups, const char *what,
                         Verdict &last) {
    std::vector<char> in(U.n, 0);
    for (int v : start)
        in[v] = 1;
    auto current = [&]() {
        std::vector<int> list;
        for (int v = 0; v < U.n; v++)
            if (in[v])
                list.push_back(v);
        return list;
    };
    {
        const Local whole = induce(current());
        std::vector<uint8_t> colour;
        if (walkers(whole, U.k, {}, S.walk, colour)) {
            say("%s: the start set (%zu vertices) HAS a %d-colouring: no descent", what, start.size(), U.k);
            return {};
        }
        last = exact(whole, U.k, S.hard, 0);
        if (last.code != 20) {
            say("%s: the start set (%zu vertices) was not refuted (%s): no descent", what, start.size(),
                last.code == 10 ? "colourable" : "time limit");
            return {};
        }
        say("%s: start set %zu vertices / %zu edges is NOT_COLOURABLE (%llu nodes, %.0f s); %zu groups to try", what,
            start.size(), whole.edges.size(), last.nodes, last.seconds, groups.size());
    }
    int removed = 0, needed = 0, aside = 0;
    long tried = 0;
    StageScope scope(std::string("start set of ") + std::to_string(start.size()) + " vertices", what,
                     static_cast<long>(groups.size()), "groups", kDescentLabels);
    for (const auto &group : groups) {
        stage_at(tried++, removed, needed, aside);
        if (g_stop_asked.load())
            quiet_point(); // a stop inside a descent: it starts over next time, as after any cut
        bool present = true;
        for (int v : group)
            if (!in[v]) {
                present = false;
                break;
            }
        if (!present || group.empty())
            continue;
        std::vector<char> trial = in;
        for (int v : group)
            trial[v] = 0;
        for (bool again = true; again;) { // peel
            again = false;
            for (int v = 0; v < U.n; v++) {
                if (!trial[v])
                    continue;
                int degree = 0;
                for (int w : U.adj[v])
                    degree += trial[w];
                if (degree < U.k) {
                    trial[v] = 0;
                    again = true;
                }
            }
        }
        std::vector<int> list;
        for (int v = 0; v < U.n; v++)
            if (trial[v])
                list.push_back(v);
        if (list.empty()) {
            needed++;
            continue;
        }
        const Local local = induce(list);
        std::vector<uint8_t> colour;
        if (walkers(local, U.k, {}, S.walk, colour)) {
            needed++;
            continue;
        }
        const Verdict verdict = exact(local, U.k, S.hard, 0);
        if (verdict.code == 20) {
            in = trial;
            removed++;
            last = verdict;
            say("%s: group of %zu removed -> %zu vertices (%llu nodes, %.0f s); removed %d, needed %d, set aside %d",
                what, group.size(), list.size(), verdict.nodes, verdict.seconds, removed, needed, aside);
        } else if (verdict.code == 10)
            needed++;
        else
            aside++;
    }
    const std::vector<int> end = current();
    say("%s: END %zu vertices; groups removed %d, needed %d, set aside %d", what, end.size(), removed, needed, aside);
    return end;
}

// Orbits of the automorphism group on the vertices.
std::vector<std::vector<int>> group_orbits() {
    std::vector<int> orbit_of(U.n, -1);
    std::vector<std::vector<int>> orbits;
    for (int v = 0; v < U.n; v++) {
        if (orbit_of[v] >= 0)
            continue;
        std::set<int> members;
        for (const auto &g : U.group)
            members.insert(g[v]);
        for (int w : members)
            orbit_of[w] = static_cast<int>(orbits.size());
        orbits.push_back(std::vector<int>(members.begin(), members.end()));
    }
    return orbits;
}

} // namespace

int main(int argc, char **argv) {
    if (argc >= 2 && (std::strcmp(argv[1], "--version") == 0 || std::strcmp(argv[1], "-V") == 0)) {
        printf("fabgen 5.3.1\n");
        return 0;
    }
    const bool help = argc == 2 && (!strcmp(argv[1], "--help") || !strcmp(argv[1], "-h"));
    if (argc < 2 || help) {
        fprintf(
            help ? stdout : stderr,
            "usage: fabgen (version 5.3.1) <universe.fgu> --out=<folder> [--threads=8] [--quick=4] "
            "[--mid=40] [--hard=1800] [--rows=10] [--tabu=200000]\n"
            "              [--walk=2000000] [--seed=1] [--plus] [--no21] [--no32] [--no22] [--max-finds=N] "
            "[--max-hset=60] [--only=<base name>]\n"
            "              [--orbit-descent] [--descents=N] [--from-universe] [--heartbeat=30] "
            "[--log-every=900] [--save-every=300]\n"
            "              [--orbit-mode] [--orbit-moves=2/1,1/1,3/2,2/2,3/1,4/2,4/3,3/3] [--orbit-only] "
            "[--max-ohset=40] [--defer-long] [--defer-wait=3600] [--frontier-files] "
            "[--priority=inherit|belownormal|normal]\n"
            "              [--lean] [--solve-only] [--known=<file>, default <out>/known.tsv]\n"
            "              "
            "[--coords=<.xy or .points.json>|none, default <universe stem>.xy or .points.json: the unit edge check]\n"
            "              "
            "[--chaos=SECONDS (off) --chaos-min=1 --chaos-max=7 --chaos-max-orbits=3 --chaos-radius=2: random moves on plateaued bases]\n"
            "              [--durable "
            "[--durable-gap=60]: files forced to disk, a state save before long solver calls]\n"
            "              [--sym|--no-sym: colour-symmetry breaking in exact() (default on for k >= 5)] "
            "[--solver-tabu=T] [--solver-tabu-seconds=<seconds>] "
            "[--solver-rule=impact|domwdeg|degree|dynamic (default impact)] [--solver-first] "
            "[--share=I/N: work only the given bases whose position is I modulo N (fresh --out folder)] "
            "[--plus-cap=K: at most K finds per base in the 1 out / 2 in stage] "
            "[--one-one: also try 1 out / 1 in (same size) in the 2 out / 1 in stage]"
            "\n"
            "              [--gpu=auto|on|off] [--gpu-tool=<path to screen helper>] [--gpu-args=\"...\"] [--gpu-seconds=6] [--gpu-call-cap=26]\n"
            "              [--gpu-duty=0.6] [--gpu-max-temp=85] [--gpu-max-failures=5] [--gpu-device=0]\n"
            "              "
            "[--solver-split=N: pieces per thread of the solver's first cut for calls under the quick limit (default 256)]\n"
            "              [--memory-mb=8000] [--skip-tried] [--word-oracle=<bank>] [--kempe-bank] [--bridges]\n"
            "              [--emit-lrat] [--compact-lrat] [--cnc] [--orbit-sb] [--hybrid=N]\n"
            "       See docs/native.md for option details and diagnostic modes.\n"
            "       Repeat the same command with the same --out folder to resume from state.fgs.\n"
            "       Create STOP in that folder to request a checkpoint and exit.\n");
        return help ? 0 : 2;
    }
    g_self_exe = argv[0];
    g_start = std::chrono::steady_clock::now();
    g_main_thread = std::this_thread::get_id();
    for (int i = 2; i < argc; i++) {
        const std::string a = argv[i];
        auto value = [&](const char *key) -> const char * {
            const size_t len = strlen(key);
            return a.compare(0, len, key) == 0 ? a.c_str() + len : nullptr;
        };
        auto parse_u64 = [&](const char *opt, const char *v, uint64_t &dst, uint64_t max_val) -> bool {
            uint64_t x = 0;
            if (!fab_cli::unsigned_integer(v, x) || x > max_val) {
                fprintf(stderr, "error: %s%s is not a valid non-negative integer\n", opt, v);
                return false;
            }
            dst = x;
            return true;
        };
        auto parse_dbl = [&](const char *opt, const char *v, double &dst) -> bool {
            double x = 0;
            if (!fab_cli::nonnegative_real(v, x)) {
                fprintf(stderr, "error: %s%s is not a valid non-negative number\n", opt, v);
                return false;
            }
            dst = x;
            return true;
        };
        uint64_t uval = 0;
        double dval = 0;
        if (const char *v = value("--out="))
            S.out = v;
        // At least one thread is required for a meaningful solver decision.
        else if (const char *v = value("--threads=")) {
            if (!fab_cli::count(v, g_threads, 1024)) {
                fprintf(stderr, "error: --threads must be in 1..1024\n");
                return 2;
            }
            g_threads_set = true;
        } else if (const char *v = value("--quick=")) {
            if (!parse_dbl("--quick=", v, dval))
                return 2;
            S.quick = std::max(0.01, dval);
        } else if (const char *v = value("--mid=")) {
            if (!parse_dbl("--mid=", v, dval))
                return 2;
            S.mid = std::max(0.01, dval);
        } else if (const char *v = value("--hard=")) {
            if (!parse_dbl("--hard=", v, dval))
                return 2;
            S.hard = std::max(0.01, dval);
        } else if (const char *v = value("--rows=")) {
            if (!parse_u64("--rows=", v, uval, static_cast<uint64_t>(INT_MAX / 6)))
                return 2;
            S.rows_wanted = static_cast<int>(uval);
        } else if (const char *v = value("--tabu=")) {
            if (!parse_u64("--tabu=", v, uval, static_cast<uint64_t>(LLONG_MAX / 8)))
                return 2;
            S.tabu_iterations = static_cast<long long>(uval);
        } else if (const char *v = value("--walk=")) {
            if (!parse_u64("--walk=", v, uval, static_cast<uint64_t>(LLONG_MAX / 8)))
                return 2;
            S.walk = static_cast<long long>(uval);
        } else if (const char *v = value("--memory-mb=")) {
            if (!parse_dbl("--memory-mb=", v, dval))
                return 2;
            S.memory_mb = dval;
        } else if (const char *v = value("--heartbeat=")) {
            if (!parse_dbl("--heartbeat=", v, dval))
                return 2;
            S.heartbeat = std::max(1.0, dval);
        } else if (const char *v = value("--log-every=")) {
            if (!parse_dbl("--log-every=", v, dval))
                return 2;
            S.log_every = dval;
        } else if (const char *v = value("--save-every=")) {
            if (!parse_dbl("--save-every=", v, dval))
                return 2;
            S.save_every = dval;
        } else if (const char *v = value("--stop-after=")) {
            if (!parse_u64("--stop-after=", v, uval, static_cast<uint64_t>(LONG_MAX)))
                return 2;
            S.stop_after = static_cast<long>(uval);
        } else if (const char *v = value("--max-ohset=")) {
            if (!parse_u64("--max-ohset=", v, uval, static_cast<uint64_t>(INT_MAX)))
                return 2;
            S.max_ohset = static_cast<int>(std::max<uint64_t>(1, uval));
        } else if (const char *v = value("--defer-wait=")) {
            if (!parse_dbl("--defer-wait=", v, dval))
                return 2;
            S.defer_wait = dval;
        } else if (const char *v = value("--orbit-moves=")) {
            S.orbit_moves.clear();
            S.orbit_mode = true;
            std::string list = v;
            if (list.empty()) {
                fprintf(stderr, "--orbit-moves: empty list\n");
                return 2;
            }
            size_t at = 0;
            while (at <= list.size()) {
                const size_t comma = list.find(',', at);
                const std::string item = list.substr(at, comma == std::string::npos ? std::string::npos : comma - at);
                const size_t slash = item.find('/');
                uint64_t out = 0, in = 0;
                if (slash == std::string::npos || item.find('/', slash + 1) != std::string::npos
                    || !fab_cli::unsigned_integer(item.substr(0, slash).c_str(), out)
                    || !fab_cli::unsigned_integer(item.substr(slash + 1).c_str(), in) || out < 1 || out > 8 || in < 1
                    || in > 6) {
                    fprintf(stderr, "--orbit-moves: \"%s\" is not out/in with out 1..8 and in 1..6\n", item.c_str());
                    return 2;
                }
                S.orbit_moves.push_back({static_cast<int>(out), static_cast<int>(in)});
                if (comma == std::string::npos)
                    break;
                at = comma + 1;
            }
        } else if (a == "--orbit-mode")
            S.orbit_mode = true;
        else if (a == "--orbit-only") {
            S.orbit_only = true;
            S.orbit_mode = true;
        } else if (a == "--defer-long")
            S.defer_long = true;
        else if (a == "--frontier-files")
            S.frontier_files = true;
        else if (const char *v = value("--priority=")) {
            S.priority = v;
        } else if (a == "--lean")
            S.lean = true;
        else if (a == "--solve-only")
            S.solve_only = true;
        else if (const char *v = value("--seed=")) {
            if (!parse_u64("--seed=", v, uval, UINT64_MAX))
                return 2;
            S.seed = uval;
        } else if (const char *v = value("--max-finds=")) {
            if (!parse_u64("--max-finds=", v, uval, static_cast<uint64_t>(INT_MAX)))
                return 2;
            S.max_finds = static_cast<int>(uval);
        } else if (const char *v = value("--max-hset=")) {
            if (!parse_u64("--max-hset=", v, uval, static_cast<uint64_t>(INT_MAX)))
                return 2;
            S.max_hset = static_cast<int>(uval);
        } else if (const char *v = value("--only="))
            S.only = v;
        else if (const char *v = value("--known="))
            g_known_path = v;
        else if (const char *v = value("--coords="))
            g_coords_option = v;
        else if (const char *v = value("--chaos=")) {
            if (!parse_dbl("--chaos=", v, dval))
                return 2;
            S.chaos = dval;
        } else if (const char *v = value("--chaos-max=")) {
            if (!parse_u64("--chaos-max=", v, uval, static_cast<uint64_t>(INT_MAX)))
                return 2;
            S.chaos_max = static_cast<int>(std::min<uint64_t>(16, std::max<uint64_t>(1, uval)));
        } else if (const char *v = value("--chaos-min=")) {
            if (!parse_u64("--chaos-min=", v, uval, static_cast<uint64_t>(INT_MAX)))
                return 2;
            S.chaos_min = static_cast<int>(std::min<uint64_t>(16, std::max<uint64_t>(1, uval)));
        } else if (const char *v = value("--chaos-max-orbits=")) {
            if (!parse_u64("--chaos-max-orbits=", v, uval, static_cast<uint64_t>(INT_MAX)))
                return 2;
            S.chaos_max_orbits = static_cast<int>(std::min<uint64_t>(8, std::max<uint64_t>(1, uval)));
        } else if (const char *v = value("--chaos-radius=")) {
            if (!parse_u64("--chaos-radius=", v, uval, static_cast<uint64_t>(INT_MAX)))
                return 2;
            S.chaos_radius = static_cast<int>(std::min<uint64_t>(8, std::max<uint64_t>(1, uval)));
        } else if (a == "--durable")
            S.durable = true;
        else if (a == "--skip-tried")
            S.skip_tried = true;
        else if (const char *v = value("--durable-gap=")) {
            if (!parse_dbl("--durable-gap=", v, dval))
                return 2;
            S.durable = true;
            S.durable_gap = std::max(1.0, dval);
        } else if (const char *v = value("--gpu=")) {
            S.gpu_mode = v;
            if (S.gpu_mode != "auto" && S.gpu_mode != "on" && S.gpu_mode != "off") {
                fprintf(stderr, "--gpu must be auto, on or off\n");
                return 2;
            }
        } else if (const char *v = value("--gpu-tool="))
            S.gpu_tool = v;
        else if (const char *v = value("--gpu-args="))
            S.gpu_args = v;
        else if (const char *v = value("--gpu-seconds=")) {
            if (!parse_dbl("--gpu-seconds=", v, dval))
                return 2;
            S.gpu_seconds = std::max(0.5, dval);
        } else if (const char *v = value("--gpu-call-cap=")) {
            if (!parse_dbl("--gpu-call-cap=", v, dval))
                return 2;
            S.gpu_call_cap = dval;
        } else if (const char *v = value("--gpu-duty=")) {
            if (!parse_dbl("--gpu-duty=", v, dval))
                return 2;
            S.gpu_duty = std::min(1.0, std::max(0.05, dval));
        } else if (const char *v = value("--gpu-max-temp=")) {
            if (!parse_u64("--gpu-max-temp=", v, uval, static_cast<uint64_t>(INT_MAX)))
                return 2;
            S.gpu_max_temp = static_cast<int>(uval);
        } else if (const char *v = value("--gpu-max-failures=")) {
            if (!parse_u64("--gpu-max-failures=", v, uval, static_cast<uint64_t>(INT_MAX)))
                return 2;
            S.gpu_max_failures = static_cast<int>(std::max<uint64_t>(1, uval));
        } else if (const char *v = value("--gpu-device=")) {
            if (!parse_u64("--gpu-device=", v, uval, static_cast<uint64_t>(INT_MAX)))
                return 2;
            S.gpu_device = static_cast<int>(uval);
        } else if (a == "--test-gpu-first")
            S.test_gpu_first = true;
        else if (const char *v = value("--descents=")) {
            if (!parse_u64("--descents=", v, uval, static_cast<uint64_t>(INT_MAX)))
                return 2;
            S.descents = static_cast<int>(uval);
        } else if (a == "--orbit-descent")
            S.orbit_descent = true;
        else if (a == "--from-universe")
            S.from_universe = true;
        else if (a == "--plus")
            S.plus = true;
        else if (a == "--no21")
            S.do21 = false;
        else if (a == "--no32")
            S.do32 = false;
        else if (a == "--no22")
            S.do22 = false;
        else if (a == "--sym")
            S.sym_mode = 1;
        else if (a == "--no-sym")
            S.sym_mode = 0;
        else if (const char *v = value("--solver-split=")) {
            if (!parse_u64("--solver-split=", v, uval, 65536))
                return 2;
            g_quick_split = static_cast<int>(std::max<uint64_t>(1, uval));
        } else if (a == "--solver-first")
            S.solver_first = true;
        else if (a == "--one-one")
            S.one_one = true;
        else if (const char *v = value("--plus-cap=")) {
            if (!parse_u64("--plus-cap=", v, uval, 1000000000ULL))
                return 2;
            S.plus_cap = static_cast<long>(uval);
        } else if (const char *v = value("--share=")) {
            int si = -1, sn = 0;
            char tail = 0;
            if (sscanf(v, "%d/%d%c", &si, &sn, &tail) != 2 || sn < 1 || sn > 4096 || si < 0 || si >= sn) {
                fprintf(stderr, "error: --share=%s: use I/N with 0 <= I < N <= 4096\n", v);
                return 2;
            }
            S.share_i = si;
            S.share_n = sn;
        } else if (const char *v = value("--solver-tabu=")) {
            if (!parse_u64("--solver-tabu=", v, uval, 512))
                return 2;
            S.tabu_threads = static_cast<int>(uval);
        } else if (const char *v = value("--solver-tabu-seconds=")) {
            if (!parse_dbl("--solver-tabu-seconds=", v, dval))
                return 2;
            S.tabu_seconds = dval;
        } else if (const char *v = value("--solver-rule=")) {
            const std::string r = v;
            if (r == "impact")
                S.solver_rule = 0;
            else if (r == "domwdeg")
                S.solver_rule = 1;
            else if (r == "degree")
                S.solver_rule = 2;
            else if (r == "dynamic")
                S.solver_rule = 3;
            else {
                fprintf(stderr, "error: --solver-rule=%s: use impact, domwdeg, degree or dynamic\n", v);
                return 2;
            }
        } else if (a == "--emit-lrat")
            S.emit_lrat = true;
        else if (a == "--compact-lrat")
            S.compact_lrat = true;
        else if (a == "--cnc")
            S.use_cnc = true;
        else if (a == "--orbit-sb")
            S.orbit_sb = true;
        else if (a == "--bridges")
            S.bridges = true;
        else if (a == "--kempe-bank")
            S.kempe_bank = true;
        else if (a == "--word-oracle") {
            fprintf(stderr, "error: --word-oracle requires =<bank_file>\n");
            return 2;
        } else if (const char *v = value("--word-oracle=")) {
            if (!v || !*v) {
                fprintf(stderr, "error: --word-oracle requires non-empty =<bank_file>\n");
                return 2;
            }
            S.word_oracle = true;
            S.word_oracle_file = v;
        } else if (const char *v = value("--hybrid=")) {
            if (!parse_u64("--hybrid=", v, uval, UINT64_MAX) || uval == 0) {
                fprintf(stderr, "error: --hybrid=%s is not a valid positive integer\n", v);
                return 2;
            }
#if defined(FABSOLVER_HYBRID) || defined(FABSOLVER_V7_BRIDGE)
            S.hybrid_nodes = uval;
#else
            fprintf(stderr, "error: --hybrid requires fabgen built with -DFABSOLVER_HYBRID or -DFABSOLVER_V7_BRIDGE\n");
            return 2;
#endif
        } else {
            fprintf(stderr, "unknown option %s\n", a.c_str());
            return 2;
        }
    }
    if (S.out.empty()) {
        fprintf(stderr, "error: --out requires a directory name\n");
        return 2;
    }
    if (S.chaos_min > S.chaos_max) {
        fprintf(stderr, "error: --chaos-min exceeds --chaos-max\n");
        return 2;
    }
    g_rng.state = S.seed * 0x9E3779B97F4A7C15ULL + 7;
    if (S.tabu_threads > 0) {
        if (!g_threads_set && g_threads <= S.tabu_threads) {
            g_threads = S.tabu_threads + 1;
        } else if (g_threads_set && g_threads <= S.tabu_threads) {
            fprintf(stderr,
                    "error: --solver-tabu=%d requires --threads >= %d so at least one thread searches the tree\n",
                    S.tabu_threads, S.tabu_threads + 1);
            return 2;
        }
    }
    if (S.orbit_sb && (S.sym_mode == 0 || S.hybrid_nodes)) {
        fprintf(stderr, "error: --orbit-sb cannot be combined with --no-sym or --hybrid\n");
        return 2;
    }
    if ((S.compact_lrat || S.use_cnc) && !S.emit_lrat) {
        fprintf(stderr, "error: --compact-lrat and --cnc require --emit-lrat\n");
        return 2;
    }
    g_orbit_sb = S.orbit_sb;
    g_sym_mode = S.sym_mode;
    g_hybrid_nodes = S.hybrid_nodes;
    g_tabu_threads = S.tabu_threads;
    g_tabu_seconds = S.tabu_seconds;
    g_solver_rule = S.solver_rule;
    if (g_known_path.empty())
        g_known_path = S.out + "/known.tsv"; // graphs found by other runs (optional file)
    {
        std::string perr;
        if (!sc::apply_priority_option(S.priority, perr)) {
            fprintf(stderr, "error: %s\n", perr.c_str());
            return 2;
        }
    }
#ifdef _WIN32
    _mkdir(S.out.c_str());
#else
    mkdir(S.out.c_str(), 0775);
#endif
    std::remove((S.out + "/STOP").c_str()); // a STOP file left by an earlier request does not end this start
    g_log = fopen((S.out + "/log.txt").c_str(), "a");
    bool cut_line = false;
    { // a last line of found.tsv that was cut short by an abrupt end must not run into the next one
        std::ifstream tail(S.out + "/found.tsv", std::ios::binary);
        if (tail && tail.seekg(0, std::ios::end) && tail.tellg() > 0) {
            tail.seekg(-1, std::ios::end);
            char last = '\n';
            tail.get(last);
            cut_line = last != '\n';
        }
    }
    g_found = fopen((S.out + "/found.tsv").c_str(), "a");
    if (g_found && cut_line) {
        fputc('\n', g_found);
        fflush(g_found);
    }
    g_conclusions = fopen((S.out + "/conclusions.tsv").c_str(), "a");
    if (S.lean)
        S.log_every = 0; // progress lives in status.txt only
    if (!g_log || !g_found) {
        fprintf(stderr, "cannot write into %s\n", S.out.c_str());
        return 2;
    }
    if (!load_universe(argv[1]))
        return 2;
#ifdef FABSOLVER_V7_BRIDGE
    if (S.word_oracle && !S.word_oracle_file.empty()) {
        std::string werr;
        if (!sc::load_word_bank(S.word_oracle_file, 0, U.k, nullptr, "", g_word_bank, werr)) {
            fprintf(stderr, "error: --word-oracle=%s: %s\n", S.word_oracle_file.c_str(), werr.c_str());
            return 2;
        }
        // Validate every base vertex id and bind bank to the exact validated base vertex list.
        g_word_bank_vertices.clear();
        for (const auto &entry : U.bases) {
            if (!S.only.empty() && entry.first != S.only)
                continue;
            std::vector<char> seen(static_cast<size_t>(U.n), 0);
            for (int v : entry.second) {
                if (v < 0 || v >= U.n || seen[static_cast<size_t>(v)]) {
                    fprintf(stderr, "error: invalid or duplicate base vertex %d in %s\n", v, entry.first.c_str());
                    return 2;
                }
                seen[static_cast<size_t>(v)] = 1;
            }
            if (static_cast<int>(entry.second.size()) == g_word_bank.n_base) {
                const Local loc = induce(entry.second);
                const sc::Graph bg = fab_bridge::build_sc_graph(static_cast<int>(entry.second.size()), loc.edges);
                if (!sc::validate_bank_edges(bg, g_word_bank, werr)) {
                    fprintf(stderr, "error: --word-oracle=%s invalid for base %s: %s\n", S.word_oracle_file.c_str(),
                            entry.first.c_str(), werr.c_str());
                    return 2;
                }
                if (g_word_bank_vertices.empty())
                    g_word_bank_vertices = entry.second;
            }
        }
        if (g_word_bank_vertices.empty()) {
            fprintf(stderr, "error: --word-oracle=%s (n_base=%d) matched no base in universe\n",
                    S.word_oracle_file.c_str(), g_word_bank.n_base);
            return 2;
        }
        g_word_bank_loaded = true;
        say("word-oracle: loaded & edge-verified %d words (n_base=%d k=%d) from %s", g_word_bank.M, g_word_bank.n_base,
            g_word_bank.k, S.word_oracle_file.c_str());
    }
#endif
    if (S.solve_only) {
        unit_check(argv[1]); // says what it found; never stops the run
        // --solve-only: a verdict for every given base and nothing else.  COLOURABLE comes with a colouring checked on
        // every edge (walkers or solver); NOT_COLOURABLE needs two refusals (the second on a renumbered copy).
        // exit code 0 = every base decided, 1 = some base without a verdict (time limit, or
        // more than the solver's 2^24 vertices), 2 = --only names no base, 4 = the two runs disagree; a colouring found
        // is written to <out>/<base>.col (one digit per vertex, in the base's sorted universe order), checked first
        int worst = 0, matched = 0;
        for (const auto &entry : U.bases) {
            if (!S.only.empty() && entry.first != S.only)
                continue;
            matched++;
            const Local local = induce(entry.second);
            std::vector<uint8_t> colour;
            const char *word = nullptr;
            unsigned long long nodes1 = 0, nodes2 = 0;
            double seconds = 0;
            if (!entry.second.empty() && walkers(local, U.k, {}, S.walk, colour))
                word = "COLOURABLE (walkers, checked)";
            else if (entry.second.empty())
                word = "COLOURABLE (empty)";
            else if (local.vertex.size() > static_cast<size_t>(kBigMaxVertices)) {
                word = "NO VERDICT: more vertices than the exact solver takes";
                worst = std::max(worst, 1);
            } else {
                const Verdict first = exact(local, U.k, S.hard, 0);
                nodes1 = first.nodes;
                seconds = first.seconds;
                if (first.code == 10) {
                    word = "COLOURABLE (solver, checked)";
                    colour = first.colour;
                } else if (first.code == 0) {
                    word = "NO VERDICT within the limit";
                    worst = std::max(worst, 1);
                } else {
                    const Verdict second = exact(local, U.k, std::max(3 * first.seconds + 600, S.hard),
                                                 0x9E3779B97F4A7C15ULL ^ (g_rng.next() | 1ULL));
                    nodes2 = second.nodes;
                    if (second.code == 20)
                        word = "NOT_COLOURABLE (two runs)";
                    else if (second.code == 10) {
                        word = "THE TWO RUNS DISAGREE";
                        worst = 4;
                    } else {
                        word = "NOT_COLOURABLE once, second run reached its limit";
                        worst = std::max(worst, 1);
                    }
                }
            }
            if (colour.size() == local.vertex.size() && !colour.empty() && proper(local, colour, U.k)) {
                std::ofstream f(S.out + "/" + entry.first + ".col");
                for (uint8_t c : colour)
                    f << static_cast<char>('0' + c);
                f << "\n";
            }
            say("verdict %s: %zu vertices, %zu edges, k = %d: %s (nodes %llu / %llu, first run %.0f s); unit=%s",
                entry.first.c_str(), entry.second.size(), local.edges.size(), U.k, word, nodes1, nodes2, seconds,
                unit_mark(unit_flaws(entry.second)).c_str());
        }
        if (!matched) {
            say("--solve-only: --only=%s names no base of the universe", S.only.c_str());
            return 2;
        }
        say("--solve-only: %d bases; exact solver calls %llu (%.3f s in all)", matched, g_exact_calls, g_exact_seconds);
        return worst;
    }
    long edges = 0;
    for (const auto &list : U.adj)
        edges += static_cast<long>(list.size());
    if (S.one_one)
        say("one-one: the 2 out / 1 in stage also tries 1 out / 1 in, a graph of the same size (--one-one)");
    if (S.plus_cap > 0)
        say("plus cap: the 1 out / 2 in stage of a base ends after %ld finds (--plus-cap)", S.plus_cap);
    if (S.solver_first)
        say("solver first: bank holes and quick-limit candidates go to the solver (%.0f s) before the walkers (--solver-first)",
            S.quick);
    if (g_solver_rule != 0)
        say("solver rule: %s (--solver-rule; the default is impact)", g_solver_rule == 1   ? "domwdeg"
                                                                      : g_solver_rule == 2 ? "degree"
                                                                                           : "dynamic");
    say("universe %s: %d vertices, %ld edges, k = %d, automorphism group of %zu elements, %zu bases; threads %d; limits %.0f / %.0f / %.0f s",
        argv[1], U.n, edges / 2, U.k, U.group.size(), U.bases.size(), g_threads, S.quick, S.mid, S.hard);
    unit_check(argv[1]); // says what it found; never stops the run

    // The saved state of an earlier run in this folder, if there is one (state.fgs; else the copy that was being
    // written; else the one before it).
    g_universe_mark = universe_mark();
    if (S.orbit_mode) {
        g_orbits = group_orbits();
        g_orbit_of.assign(U.n, -1);
        for (size_t i = 0; i < g_orbits.size(); i++)
            for (int v : g_orbits[i])
                g_orbit_of[v] = static_cast<int>(i);
        std::string moves;
        for (const auto &mv : S.orbit_moves)
            moves += (moves.empty() ? "" : ", ") + std::to_string(mv.first) + "/" + std::to_string(mv.second);
        say("orbit mode: %zu orbits of the automorphism group (%zu elements); orbit moves (out / in): %s%s",
            g_orbits.size(), U.group.size(), moves.c_str(),
            S.orbit_only ? "; symmetric bases skip the point stages" : "; then the point stages");
        if (U.group.size() < 2)
            say("orbit mode: the universe has no automorphism besides the identity: every base is worked by the point stages only");
    }
    std::unordered_map<uint64_t, Base *> from_state; // canonical number -> base taken from the saved state
    {
        const std::string path = S.out + "/state.fgs";
        SavedState state;
        std::string used;
        bool damaged = false;
        for (const char *suffix : {"", ".new", ".bak"}) {
            SavedState attempt;
            const int result = read_state(path + suffix, attempt);
            if (result == 1) {
                state = std::move(attempt);
                used = path + suffix;
                break;
            }
            if (result == -2) {
                say("%s%s was written for another universe (other vertex numbering): refusing to mix them; use another --out folder",
                    path.c_str(), suffix);
                return 2;
            }
            if (result == -1)
                damaged = true;
        }
        if (used.empty() && damaged) {
            say("the saved state in %s is damaged and no usable copy is beside it: refusing to guess; move the state files away to begin with the given bases",
                S.out.c_str());
            return 2;
        }
        if (!used.empty()) {
            if (damaged)
                say("a state file in %s is damaged or cut short: the usable copy %s is taken (found.tsv covers what it may lack)",
                    S.out.c_str(), used.c_str());
            long rows = 0, settled = 0;
            for (const SavedBase &sb : state.bases) {
                const uint64_t canon = canonical(sb.vertex);
                if (!g_known.insert(canon).second)
                    continue;
                Base *b = make_base(sb.name, sb.vertex, sb.origin);
                b->stage =
                    sb.stage == 5 && S.plus ? 4 : sb.stage; // --plus switched on since: the extra stage is still to run
                b->ostage = sb.ostage;
                b->decided.insert(sb.decided.begin(), sb.decided.end());
                settled += static_cast<long>(sb.decided.size());
                for (const auto &r : sb.rows)
                    rows += take_row(*b, r.first, r.second) ? 1 : 0;
                for (const auto &r : sb.orows)
                    rows += take_orow(*b, r.first, r.second) ? 1 : 0;
                if (sb.origin != "given")
                    g_finds_earlier++;
                from_state[canon] = b;
            }
            g_resumes = state.resumes + 1;
            g_orbit_descents_done = state.orbit_done;
            g_point_descents_done = state.points_done;
            for (const SavedDeferred &sd : state.deferred) {
                Deferred d;
                d.name = sd.name;
                d.base = sd.base;
                d.move = sd.move;
                d.smaller = sd.smaller;
                d.has_first_refusal = sd.has_first_refusal;
                d.first_nodes = sd.first_nodes;
                d.first_seconds = sd.first_seconds;
                d.local_attempts_exhausted = sd.local_attempts_exhausted;
                d.vertices = sd.vertices;
                d.since = 0;
                if (g_deferred_keys.insert(canonical(d.vertices)).second)
                    g_deferred.push_back(std::move(d));
            }
            if (!g_deferred.empty())
                say("%zu candidates wait in the long-limit queue (from the saved state)", g_deferred.size());
            g_rng.state +=
                0xD1B54A32D192ED03ULL * static_cast<uint64_t>(g_resumes); // other random choices than last time
            say("resumed from %s: %zu bases (%ld of them graphs found by earlier runs), %ld rows, %ld settled candidates; start number %d in this folder",
                used.c_str(), g_bases.size(), g_finds_earlier, rows, settled, g_resumes + 1);
        }
    }
    // found.tsv is the record of what went out.  A graph listed there that the state does not hold (the run ended
    // between the two writes, or the folder is from a build without a state file) becomes a base again, so nothing is
    // written twice.  It is taken only if its vertex list fits this universe: vertex and edge counts as in its line.
    // only lines refused twice are taken, and found.meta binds the folder's found.tsv to
    // one universe and palette (k); a folder of another universe or k gives no bases (a k = 4 refusal is no k = 5 one).
    bool found_belongs = true;
    {
        const std::string meta = S.out + "/found.meta";
        char expected[32];
        snprintf(expected, sizeof expected, "%016llx", static_cast<unsigned long long>(g_universe_mark));
        std::ifstream in(meta);
        if (!in) {
            std::ofstream(meta) << "k=" << U.k << " universe=" << expected << "\n";
        } else {
            std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            int k = -1;
            char mark[40] = {0};
            if (sscanf(text.c_str(), "k=%d universe=%39s", &k, mark) != 2 || k != U.k
                || std::string(mark) != expected) {
                found_belongs = false;
                say("found.tsv in %s belongs to another universe or palette (found.meta: %s; this run: k=%d universe=%s): its graphs are not taken as bases",
                    S.out.c_str(), text.substr(0, text.find('\n')).c_str(), U.k, expected);
            }
        }
    }
    if (found_belongs) {
        std::ifstream listed(S.out + "/found.tsv");
        std::string line;
        long taken = 0;
        while (std::getline(listed, line)) {
            std::vector<std::string> cell(1);
            for (char ch : line) {
                if (ch == '\t')
                    cell.emplace_back();
                else if (ch != '\r')
                    cell.back() += ch;
            }
            if (cell.size() < 5 || cell[0].empty() || cell[0].find_first_of("/\\:") != std::string::npos)
                continue;
            if (cell.size() >= 8 && cell[7] != "NOT_COLOURABLE twice")
                continue; // refused once only: not a base
            std::ifstream file(S.out + "/" + cell[0] + ".vtx");
            std::vector<int> vertices;
            long long v = 0;
            bool fine = static_cast<bool>(file);
            while (fine && file >> v) {
                if (v < 0 || v >= U.n)
                    fine = false;
                else
                    vertices.push_back(static_cast<int>(v));
            }
            std::sort(vertices.begin(), vertices.end());
            if (!fine || vertices.empty() || std::adjacent_find(vertices.begin(), vertices.end()) != vertices.end())
                continue;
            if (std::to_string(vertices.size()) != cell[1])
                continue;
            const uint64_t canon = canonical(vertices);
            if (g_known.count(canon))
                continue;
            if (std::to_string(induce(vertices).edges.size()) != cell[2])
                continue;
            g_known.insert(canon);
            make_base(cell[0], vertices, cell[4] + " from " + cell[3] + " (an earlier run)");
            g_finds_earlier++;
            taken++;
        }
        if (taken)
            say("%ld graphs listed in found.tsv by an earlier run and not in a saved state: bases again (bank to be rebuilt)",
                taken);
    }
    {
        std::lock_guard<std::mutex> lock(P.guard);
        g_resumes_shown = g_resumes;
        g_finds_earlier_shown = g_finds_earlier;
    }
    long in_state = 0, known_only = 0, base_index = -1;
    for (const auto &entry : U.bases) {
        if (entry.second.empty()) {
            say("base %s is empty: left out", entry.first.c_str());
            continue;
        }
        base_index++;
        // --share=I/N: the given bases are dealt out by their position in the universe file, so N runs on one
        // universe file work disjoint sets (and their own descendants) instead of the same ones
        const bool other_share = S.share_n > 1 && base_index % S.share_n != S.share_i;
        if ((!S.only.empty() && entry.first != S.only) || other_share) {
            // With --only, other bases may still rule out supersets.
            // Check them for a coloring before relying on that inference.
            {
                const Local probe = induce(entry.second);
                std::vector<uint8_t> colour;
                if (walkers(probe, U.k, {}, std::max(20000LL, S.walk / 4), colour)) {
                    say("base %s (not worked here) HAS a %d-colouring: it is not treated as a known graph",
                        entry.first.c_str(), U.k);
                    continue;
                }
            }
            const uint64_t canon = canonical(entry.second);
            if (g_known.insert(canon).second) {
                remember_images(entry.second);
                known_only++;
            }
            continue;
        }
        const uint64_t canon = canonical(entry.second);
        const auto saved = from_state.find(canon);
        if (saved != from_state.end()) {
            // in the saved state: bank, stage and settled candidates are kept; rows/orows given in the file for it are added
            if (saved->second->vertex == entry.second) {
                for (const auto &r : U.rows)
                    if (r.first == entry.first)
                        take_row(*saved->second, r.second.first, r.second.second);
                for (const auto &r : U.orows)
                    if (r.first == entry.first)
                        take_orow_by_vertex(*saved->second, r.second.first, r.second.second);
            }
            in_state++;
            continue;
        }
        { // input check: a "base" the walkers can colour is not a base (a cheap test; a real base costs it a moment)
            const Local probe = induce(entry.second);
            std::vector<uint8_t> colour;
            if (walkers(probe, U.k, {}, std::max(20000LL, S.walk / 4), colour)) {
                say("base %s HAS a %d-colouring (found by the walkers, checked on every edge): it is not a base; left out",
                    entry.first.c_str(), U.k);
                continue;
            }
        }
        if (!g_known.insert(canon).second) {
            say("base %s equals an earlier base up to an automorphism: left out", entry.first.c_str());
            continue;
        }
        Base *b = make_base(entry.first, entry.second, "given");
        long given = 0, taken = 0, ogiven = 0, otaken = 0;
        for (const auto &r : U.rows) {
            if (r.first != b->name)
                continue;
            given++;
            if (take_row(*b, r.second.first, r.second.second))
                taken++;
        }
        for (const auto &r : U.orows) {
            if (r.first != b->name)
                continue;
            ogiven++;
            if (take_orow_by_vertex(*b, r.second.first, r.second.second))
                otaken++;
        }
        {
            const long flaws = unit_flaws(b->vertex);
            if (flaws > 0)
                g_given_not_unit++;
            std::string orow_note =
                ogiven ? ("; orbit rows given " + std::to_string(ogiven) + ", accepted " + std::to_string(otaken)) : "";
            say("base %s: %d vertices, %zu edges; rows given %ld, accepted %ld%s%s", b->name.c_str(), b->n(),
                b->graph.edges.size(), given, taken, orow_note.c_str(),
                flaws > 0 ? ("; unit=" + unit_mark(flaws) + " (a graph, not a unit-distance graph: evaluated as given)")
                                .c_str()
                          : "");
        }
    }
    if (in_state)
        say("%ld given bases are in the saved state: taken from there with their banks", in_state);
    if (known_only && S.share_n > 1)
        say("--share=%d/%d%s%s: %ld other given bases are known graphs here (not worked, not reported again)",
            S.share_i, S.share_n, S.only.empty() ? "" : " with --only=", S.only.c_str(), known_only);
    else if (known_only)
        say("--only=%s: %ld other given bases are known graphs here (not worked, not reported again)", S.only.c_str(),
            known_only);
    if (g_bases.empty()) {
        say("no base to work on");
        return 2;
    }
    g_mid_limit = S.mid;
    g_long_limit = S.hard;
    std::thread ticker_thread(ticker);
    std::signal(SIGINT, stop_signal); // from here on the ticker acts on a signal or on <out>/STOP (ask_stop)
    std::signal(SIGTERM, stop_signal);
#ifdef SIGBREAK
    std::signal(SIGBREAK, stop_signal);
#endif
    struct TickerEnd { // stop the ticker on every way out of main
        std::thread &thread;

        ~TickerEnd() {
            g_ticker_stop = true;
            thread.join();
        }
    } ticker_end{ticker_thread};

    if (!gpu_start(argv[0])) {
        say("--gpu=on, but the GPU screen is not usable: stopping (use --gpu=auto to go on without it)");
        return 2;
    }

    struct GpuEnd {
        ~GpuEnd() {
            gpu_stop();
        }
    } gpu_end; // the worker ends on every way out of main

    // the waiting candidates taken over from a saved state go to the GPU screen as well
    for (const Deferred &d : g_deferred)
        gpu_submit(set_key(d.vertices), induce(d.vertices), false);
    refresh_known_file(); // known.tsv is read (and its k checked) at the start, then when it changes
    // A given base without rows takes over what fits from a given close relative that has rows (at most four vertices apart).
    for (auto &child : g_bases) {
        long have = 0;
        for (const auto &list : child->rows)
            have += static_cast<long>(list.size());
        if (have)
            continue;
        for (auto &parent : g_bases) {
            if (parent.get() == child.get())
                continue;
            long rows = 0;
            for (const auto &list : parent->rows)
                rows += static_cast<long>(list.size());
            if (!rows)
                continue;
            std::vector<int> common;
            std::set_intersection(child->vertex.begin(), child->vertex.end(), parent->vertex.begin(),
                                  parent->vertex.end(), std::back_inserter(common));
            if (static_cast<int>(common.size()) + 4 >= child->n()
                && static_cast<int>(common.size()) + 4 >= parent->n()) {
                if (!S.solver_first)
                    inherit_rows(*child, *parent);
                break;
            }
        }
    }

    { // tried.tsv: the solver limits that gave no verdict in earlier starts in this folder (see note_no_verdict).
        // Read only when found.meta binds the folder to this universe and k; then written again without stale lines.
        const std::string path = S.out + "/tried.tsv";
        long taken = 0;
        if (found_belongs) {
            std::ifstream in(path);
            std::string line;
            while (std::getline(in, line)) {
                char name[256];
                unsigned long long key = 0;
                double seconds = 0;
                if (sscanf(line.c_str(), "%255[^\t]\t%16llx\t%lf", name, &key, &seconds) != 3 || !(seconds > 0)
                    || !std::isfinite(seconds))
                    continue;
                Base *b = find_base(name);
                if (!b || b->stage > 4 || b->decided.count(key))
                    continue;
                double &longest = b->tried[key];
                if (seconds > longest)
                    longest = seconds;
                taken++;
            }
        }
        g_tried = fopen(path.c_str(), "w");
        if (g_tried) {
            for (const auto &b : g_bases)
                for (const auto &e : b->tried)
                    fprintf(g_tried, "%s\t%016llx\t%.3f\n", b->name.c_str(), static_cast<unsigned long long>(e.first),
                            e.second);
            fflush(g_tried);
        }
        if (taken)
            say("tried.tsv: %ld candidates and holes had no verdict in earlier starts: each is given only a longer limit than it had",
                taken);
    }
    g_stop_armed = true; // the bases are complete: a requested stop may save the state from here on

    // Optional descents before the exchange stages: from the union of the bases and all their turned copies (or from
    // the whole universe with --from-universe).  Their end graphs become bases like any other find.
    if (S.orbit_descent || S.descents > 0) {
        std::vector<char> in(U.n, 0);
        std::vector<int> use(U.n, 0);
        for (auto &b : g_bases) {
            if (b->origin != "given")
                continue; // the start set is the same on every start in this folder
            for (int v : b->vertex) {
                use[v]++;
                for (const auto &g : U.group)
                    in[g[v]] = 1;
            }
        }
        if (S.from_universe)
            std::fill(in.begin(), in.end(), 1);
        std::vector<int> start;
        for (int v = 0; v < U.n; v++)
            if (in[v])
                start.push_back(v);
        if (g_orbit_descents_done || g_point_descents_done)
            say("descents: an earlier run in this folder finished %s%d point descents: those are not repeated",
                g_orbit_descents_done ? "the orbit descent and " : "", g_point_descents_done);
        if (static_cast<int>(start.size()) > kBigMaxVertices) {
            say("descents: the start set has %zu vertices, more than the solver's %d: left out", start.size(),
                kBigMaxVertices);
        } else {
            if (S.orbit_descent && !g_orbit_descents_done) {
                std::vector<std::vector<int>> orbits = group_orbits();
                std::vector<std::pair<std::pair<int, uint64_t>, size_t>>
                    order; // fewest base vertices first, ties at random
                for (size_t i = 0; i < orbits.size(); i++) {
                    int held = 0;
                    for (int v : orbits[i])
                        held += use[v] > 0;
                    order.push_back({{held, g_rng.next()}, i});
                }
                std::sort(order.begin(), order.end());
                std::vector<std::vector<int>> groups;
                for (const auto &entry : order)
                    groups.push_back(orbits[entry.second]);
                Verdict last;
                const std::vector<int> end = descend(start, groups, "orbit descent", last);
                if (g_stop_asked.load())
                    quiet_point(); // leaves; the descent is not marked as done
                if (!end.empty())
                    register_find(nullptr, end, "orbit descent", last);
                g_orbit_descents_done = 1;
                save_state();
            }
            for (int d = g_point_descents_done; d < S.descents && g_finds < S.max_finds; d++) {
                std::vector<int> order = start;
                for (size_t i = order.size(); i > 1; i--)
                    std::swap(order[i - 1], order[g_rng.below(static_cast<int>(i))]);
                std::vector<std::vector<int>> groups;
                for (int v : order)
                    groups.push_back({v});
                char what[64];
                snprintf(what, sizeof what, "point descent %d", d + 1);
                Verdict last;
                const std::vector<int> end = descend(start, groups, what, last);
                if (g_stop_asked.load())
                    quiet_point(); // leaves; the descent is not marked as done
                if (!end.empty())
                    register_find(nullptr, end, what, last);
                g_point_descents_done = d + 1;
                save_state();
            }
        }
    }

    // Prioritize smaller bases, then fewer completed stages, less overlap and fewer edges.
    // Start with whole orbits when the base is symmetric and orbit mode is enabled.
    static const char *stage_names[5] = {"bank", "2 out / 1 in", "3 out / 2 in", "2 out / 2 in", "1 out / 2 in"};
    const bool stage_on[5] = {true, S.do21, S.do32, S.do22, S.plus};
    const int orbit_stages = 1 + static_cast<int>(S.orbit_moves.size());
    auto orbit_left = [&](const Base &b) {
        return b.symmetric && b.ostage < orbit_stages;
    };
    auto has_work = [&](const Base &b) {
        return b.stage <= 4 && (orbit_left(b) || !(b.symmetric && S.orbit_only));
    };
    auto done_count = [&](const Base &b) {
        return std::min(b.ostage, orbit_stages) + std::min(b.stage, 5);
    };
    std::unordered_map<const Base *, std::vector<uint64_t>> bits_of;
    auto bits = [&](const Base &b) -> const std::vector<uint64_t> & {
        auto &v = bits_of[&b];
        if (v.empty()) {
            v.assign(U.words, 0);
            for (int u : b.vertex)
                v[u >> 6] |= 1ULL << (u & 63);
        }
        return v;
    };
    auto common = [&](const Base &a, const Base &b) {
        const auto &x = bits(a), &y = bits(b);
        int c = 0;
        for (int i = 0; i < U.words; i++)
            c += fab_popcount64(x[i] & y[i]);
        return c;
    };
    // novelty = the most points a base shares with a base already worked on (two stages done); kept up to date
    // incrementally, so a run with thousands of small bases stays fast
    std::unordered_map<const Base *, int> overlap_by_base;
    std::vector<const Base *> worked;
    std::unordered_set<const Base *> is_worked;
    if (S.durable) {
        g_durable_armed = true; // from here on the state is complete at every save
        say("durable mode: state.fgs, found.tsv and the files of each find are forced to disk; the state is also saved before solver calls that may take %.0f s or more when the last save is older than that",
            S.durable_gap);
    }
    for (;;) {
        // a requested stop leaves here at the latest: with only the long-limit queue left, no other quiet point is passed
        // (a waiting candidate whose call was cut goes back into the queue and would be taken again at once)
        if (g_stop_asked.load())
            quiet_point();
        for (auto &b : g_bases) {
            if (overlap_by_base.count(b.get()))
                continue;
            int most = 0;
            for (const Base *w : worked)
                most = std::max(most, common(*b, *w));
            overlap_by_base[b.get()] = most;
        }
        for (auto &b : g_bases) {
            if (is_worked.count(b.get()) || done_count(*b) < 2)
                continue;
            is_worked.insert(b.get());
            worked.push_back(b.get());
            for (auto &x : g_bases)
                if (x.get() != b.get() && has_work(*x)) {
                    int &v = overlap_by_base[x.get()];
                    v = std::max(v, common(*x, *b));
                }
        }
        Base *next = nullptr;
        int next_done = 0, next_novelty = 0;
        for (auto &b : g_bases) {
            if (!has_work(*b))
                continue;
            const int d = done_count(*b);
            if (next && b->n() > next->n())
                continue;
            if (next && b->n() == next->n() && d > next_done)
                continue;
            const int overlap = overlap_by_base[b.get()];
            if (next && b->n() == next->n() && d == next_done) {
                if (overlap > next_novelty)
                    continue;
                if (overlap == next_novelty && b->graph.edges.size() >= next->graph.edges.size())
                    continue;
            }
            next = b.get();
            next_done = d;
            next_novelty = overlap;
        }
        { // the queue as it stands, for status.txt: bases by size with their next stage, and what the stages still
            // to run cost by this run's own measurements (stages not yet measured are counted, not guessed)
            std::map<int, std::vector<std::string>> by_size;
            long waiting = 0, unmeasured = 0;
            double known = 0;
            std::lock_guard<std::mutex> lock(P.guard);
            for (auto &b : g_bases) {
                if (!has_work(*b))
                    continue;
                waiting++;
                std::string next_name = stage_names[b->stage];
                if (orbit_left(*b)) {
                    if (b->ostage == 0)
                        next_name = "orbit bank";
                    else {
                        const auto &mv = S.orbit_moves[b->ostage - 1];
                        next_name = std::to_string(mv.first) + " orbits out / " + std::to_string(mv.second) + " in";
                    }
                }
                by_size[b->n()].push_back(b->name + " (next: " + next_name + ")");
                if (orbit_left(*b))
                    unmeasured += orbit_stages - b->ostage;
                if (b->symmetric && S.orbit_only)
                    continue;
                for (int s = b->stage; s < 5; s++) {
                    if (!stage_on[s])
                        continue;
                    const auto found = P.stage_seconds.find(stage_names[s]);
                    if (found != P.stage_seconds.end() && found->second.first > 0)
                        known += found->second.second / static_cast<double>(found->second.first);
                    else
                        unmeasured++;
                }
            }
            std::string text = std::to_string(waiting) + " bases with work left";
            for (const auto &entry : by_size) {
                text += "; " + std::to_string(entry.first) + " vertices: ";
                for (size_t i = 0; i < entry.second.size() && i < 3; i++)
                    text += (i ? ", " : "") + entry.second[i];
                if (entry.second.size() > 3)
                    text += " and " + std::to_string(entry.second.size() - 3) + " more";
            }
            text += "; by this run's own stage times the queue needs about " + span(known) + " more";
            if (unmeasured)
                text += " plus " + std::to_string(unmeasured) + " stage runs of kinds not yet measured";
            text += " (every find adds work)";
            if (!g_deferred.empty()) {
                size_t exhausted = 0;
                for (const Deferred &d : g_deferred)
                    if (d.local_attempts_exhausted)
                        exhausted++;
                text += "; long-limit queue: " + std::to_string(g_deferred.size()) + " candidates (files in hard/";
                if (exhausted)
                    text += ", " + std::to_string(exhausted) + " locally exhausted";
                text += ")";
            }
            P.queue = text;
        }
        if (g_finds >= S.max_finds)
            break;
        if (!next && S.chaos > 0) {
            // no stage work is left.  The bases of the run's smallest size that have not had their chaos stage
            // get it now, fewest edges first (also in a folder that plateaued in an earlier run and is started again with
            // --chaos); a bank released at the end of the base's stages is rebuilt first
            int smallest = 1 << 30;
            for (auto &x : g_bases)
                if (x->stage != 99)
                    smallest = std::min(smallest, x->n());
            Base *pick = nullptr;
            for (auto &x : g_bases) {
                if (x->chaos_done || x->stage == 99 || x->n() != smallest)
                    continue;
                if (!pick || x->graph.edges.size() < pick->graph.edges.size())
                    pick = x.get();
            }
            if (pick) {
                Base &c = *pick;
                c.chaos_done = true;
                g_current = &c;
                g_turn_now = false;
                say("%s: no stage work is left: its chaos stage runs now", c.name.c_str());
                const bool orbit_rows = c.symmetric && S.orbit_mode;
                const bool point_moves = !(c.symmetric && S.orbit_only);
                bool retired = false, smaller_c = false;
                auto empty_bank = [](const std::vector<std::vector<Row>> &lists) {
                    for (const auto &l : lists)
                        if (!l.empty())
                            return false;
                    return true;
                };
                if (orbit_rows && empty_bank(c.orows))
                    retired = stage_orbit_bank(c);
                if (!retired && point_moves && empty_bank(c.rows))
                    retired = stage_bank(c);
                if (!retired && !g_turn_now && orbit_rows)
                    smaller_c = stage_chaos_orbit(c);
                if (!retired && !smaller_c && !g_turn_now && point_moves && g_finds < S.max_finds)
                    smaller_c = stage_chaos(c);
                if (smaller_c || g_turn_now)
                    say("%s: the chaos stage found a graph with fewer vertices: turning to it now", c.name.c_str());
                release_base(c);
                save_state_soon();
                continue;
            }
        }
        // the long-limit queue: outside verdicts at every turn; the run's own turn when nothing else is left or a
        // candidate has waited --defer-wait seconds.  End cleanly when all bases are done and every waiting candidate
        // has exhausted local attempts (leaving them in g_deferred / state.fgs for outside verdicts on resume).
        if (!g_deferred.empty()) {
            if (work_deferred(next == nullptr)) {
                save_state_soon();
                continue;
            }
            if (!next) {
                if (!has_local_deferred()) {
                    if (!g_deferred.empty())
                        say("long-limit queue: all %zu waiting candidate%s exhausted local attempts (left in %s/hard/ for outside verdicts): ending run",
                            g_deferred.size(), g_deferred.size() == 1 ? "" : "s", S.out.c_str());
                    break;
                }
                save_state_soon();
                continue;
            }
        }
        if (!next)
            break;
        Base &b = *next;
        g_current = &b;
        g_turn_now = false;
        bool smaller = false;
        const bool in_orbit_stage = orbit_left(b);
        { // a bank that is missing (a restart with --lean, or a state without colourings) is rebuilt before its stage
            bool missing = true;
            if (in_orbit_stage) {
                for (const auto &list : b.orows)
                    if (!list.empty()) {
                        missing = false;
                        break;
                    }
            } else {
                for (const auto &list : b.rows)
                    if (!list.empty()) {
                        missing = false;
                        break;
                    }
            }
            if (missing && (in_orbit_stage ? b.ostage >= 1 : b.stage >= 1)) {
                say("%s: its %s is not in memory (restart): rebuilt first", b.name.c_str(),
                    in_orbit_stage ? "orbit bank" : "bank");
                const bool retired = in_orbit_stage ? stage_orbit_bank(b) : stage_bank(b);
                if (retired) {
                    if (b.stage > 4)
                        release_base(b);
                    save_state_soon();
                    continue;
                }
            }
        }
        if (in_orbit_stage) {
            if (b.ostage == 0)
                smaller = stage_orbit_bank(b);
            else
                smaller = stage_orbit_move(b, S.orbit_moves[b.ostage - 1].first, S.orbit_moves[b.ostage - 1].second);
        } else {
            switch (b.stage) {
            case 0:
                smaller = stage_bank(b);
                break;
            case 1:
                if (S.do21)
                    smaller = stage_21(b);
                break;
            case 2:
                if (S.do32)
                    smaller = stage_32(b);
                break;
            case 3:
                if (S.do22)
                    smaller = stage_22(b);
                break;
            case 4:
                if (S.plus)
                    smaller = stage_12(b);
                break;
            }
        }
        if (g_stop_asked.load())
            quiet_point(); // leaves; the stage is not marked as done (its last solver call may have been cut)
        if (smaller) {
            if (b.stage > 4)
                release_base(b); // retired in favour of its smaller relatives
            else
                say("%s: a graph with fewer vertices was found: turning to it now (this base is taken up again later, its bank is kept)",
                    b.name.c_str());
            save_state_soon();
            continue; // the same stage runs again later; settled candidates are remembered
        }
        if (g_finds >= S.max_finds)
            break; // --max-finds reached inside the stage: it may be cut short, so it is not marked as done
        if (b.stage > 4) {
            release_base(b);
            save_state_soon();
            continue;
        } // retired inside the stage
        if (in_orbit_stage)
            b.ostage++;
        else
            b.stage = b.stage == 4 && S.plus ? 6 : b.stage + 1; // 5 = all stages done without --plus, 6 = with it
        if (!has_work(b)) {
            // a base whose own stages are done (a plateau) gets the chaos stage once, while its bank is
            // still in memory: orbit moves for a symmetric base, point moves unless --orbit-only keeps it symmetric
            int smallest = 1 << 30; // only a base of the run's smallest size (the frontier)
            for (auto &x : g_bases)
                if (x->stage != 99)
                    smallest = std::min(smallest, x->n());
            if (S.chaos > 0 && !b.chaos_done && b.n() <= smallest && g_finds < S.max_finds) {
                b.chaos_done = true;
                bool smaller_c = false;
                if (b.symmetric)
                    smaller_c = stage_chaos_orbit(b);
                if (!smaller_c && !(b.symmetric && S.orbit_only) && g_finds < S.max_finds)
                    smaller_c = stage_chaos(b);
                if (smaller_c)
                    say("%s: the chaos stage found a graph with fewer vertices: turning to it now", b.name.c_str());
            }
            release_base(b);
        }
        save_state_soon();
    }
    save_state();
    say("ended: %d graphs written to %s/found.tsv in this run; exact solver calls %llu (%.0f s in all); candidates settled as turned copies %ld, as graphs of other runs %ld%s%s",
        g_finds, S.out.c_str(), g_exact_calls, g_exact_seconds, g_class_skips, g_outside_skips,
        GS.started ? "; GPU screen " : "", gpu_status_line().c_str());
    return 0;
}
