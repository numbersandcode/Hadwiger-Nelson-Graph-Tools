#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#ifdef _WIN32
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <io.h>
#  include <process.h>
#  include <windows.h>
#else
#  include <fcntl.h>
#  include <sys/stat.h>
#  include <unistd.h>
#endif

namespace lan {

// ---------------- Portable identity & atomic file helpers ----------------

inline int current_pid() {
#ifdef _WIN32
    return _getpid();
#else
    return static_cast<int>(getpid());
#endif
}

inline std::string sanitized_hostname() {
    // A stable label lets users share receipts without disclosing the host name.
    char buf[128] = {};
    const char *label = std::getenv("FAB_WORKER_ID");
    if (!label || !*label) {
#ifdef _WIN32
        DWORD sz = sizeof(buf) - 1;
        if (!GetComputerNameA(buf, &sz))
            std::snprintf(buf, sizeof(buf), "win");
#else
        if (gethostname(buf, sizeof(buf) - 1) != 0)
            std::snprintf(buf, sizeof(buf), "host");
#endif
        label = buf;
    }
    std::string out;
    out.reserve(24);
    for (char c : std::string(label)) {
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' || c == '_') {
            out.push_back(c);
        } else {
            out.push_back('_');
        }
        if (out.size() >= 24)
            break;
    }
    return out.empty() ? "node" : out;
}

inline bool file_exists_fast(const std::string &path) {
    if (path.empty())
        return false;
#ifdef _WIN32
    DWORD attr = GetFileAttributesA(path.c_str());
    return (attr != INVALID_FILE_ATTRIBUTES) && !(attr & FILE_ATTRIBUTE_DIRECTORY);
#else
    struct stat st{};
    return (::stat(path.c_str(), &st) == 0) && S_ISREG(st.st_mode);
#endif
}

inline bool sync_file(std::FILE *file) {
    if (!file || std::fflush(file) != 0)
        return false;
#ifdef _WIN32
    return _commit(_fileno(file)) == 0;
#else
    return fsync(fileno(file)) == 0;
#endif
}

#ifndef _WIN32
inline bool sync_directory(const std::filesystem::path &dir) {
    const int fd = open(dir.c_str(), O_RDONLY);
    if (fd < 0)
        return false;
    const bool synced = fsync(fd) == 0;
    return close(fd) == 0 && synced;
}
#endif

inline bool atomic_write_text(const std::string &final_path, const std::string &payload) {
    namespace fs = std::filesystem;
    if (final_path.empty())
        return false;
    std::error_code ec;
    fs::path dst(final_path);
    fs::path dir = dst.has_parent_path() ? dst.parent_path() : fs::path(".");
    if (!dir.empty() && dir != fs::path(".")) {
        fs::create_directories(dir, ec);
    }
    static std::atomic<uint64_t> seq{0};
    const uint64_t id = seq.fetch_add(1, std::memory_order_relaxed);
    const std::string tmp_name =
        ".tmp_" + sanitized_hostname() + "_" + std::to_string(current_pid()) + "_" + std::to_string(id) + ".part";
    const fs::path tmp = dir / tmp_name;

    std::FILE *f = std::fopen(tmp.string().c_str(), "wb");
    if (!f)
        return false;
    bool ok = (payload.empty() || std::fwrite(payload.data(), 1, payload.size(), f) == payload.size());
    if (ok && !sync_file(f))
        ok = false;
    if (std::fclose(f) != 0)
        ok = false;
    if (!ok) {
        fs::remove(tmp, ec);
        return false;
    }

#ifdef _WIN32
    if (!MoveFileExA(tmp.string().c_str(), dst.string().c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        fs::remove(tmp, ec);
        return false;
    }
    return true;
#else
    if (std::rename(tmp.string().c_str(), dst.string().c_str()) != 0) {
        fs::remove(tmp, ec);
        return false;
    }
    return sync_directory(dir);
#endif
}

// ---------------- Graph fingerprint & S_k-canonical basin hash ----------------

inline uint64_t fnv1a_mix(uint64_t h, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        h ^= (v & 0xFFu);
        h *= 0x100000001b3ULL;
        v >>= 8;
    }
    return h;
}

inline uint64_t graph_signature(int n, int k, const std::vector<std::pair<int, int>> &edges) {
    std::vector<uint64_t> canon;
    canon.reserve(edges.size());
    for (const auto &e : edges) {
        const int u = e.first < e.second ? e.first : e.second;
        const int v = e.first < e.second ? e.second : e.first;
        canon.push_back((static_cast<uint64_t>(static_cast<uint32_t>(u)) << 32) | static_cast<uint32_t>(v));
    }
    std::sort(canon.begin(), canon.end());
    canon.erase(std::unique(canon.begin(), canon.end()), canon.end());

    uint64_t h = 0xcbf29ce484222325ULL;
    h = fnv1a_mix(h, static_cast<uint64_t>(n));
    h = fnv1a_mix(h, static_cast<uint64_t>(k));
    h = fnv1a_mix(h, static_cast<uint64_t>(canon.size()));
    for (uint64_t ep : canon)
        h = fnv1a_mix(h, ep);
    return h;
}

inline uint64_t canonical_coloring_hash(const uint8_t *col, int n, int k) {
    if (n <= 0 || k <= 0 || k > 256 || !col)
        return 0;
    int16_t remap[256];
    std::fill_n(remap, k, int16_t(-1));
    int next_c = 0;
    uint64_t h = 0xcbf29ce484222325ULL;
    for (int i = 0; i < n; ++i) {
        const int c = col[i];
        if (c < 0 || c >= k)
            return 0;
        if (remap[c] < 0)
            remap[c] = static_cast<int16_t>(next_c++);
        h ^= static_cast<uint8_t>(remap[c]);
        h *= 0x100000001b3ULL;
    }
    return h;
}

inline std::string hex16(uint64_t v) {
    char b[20];
    std::snprintf(b, sizeof(b), "%016" PRIx64, v);
    return std::string(b);
}

inline std::string json_escape(const std::string &s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char ch : s) {
        if (ch == '"' || ch == '\\') {
            out.push_back('\\');
            out.push_back(ch);
        } else if (ch >= 0 && ch < 0x20) {
            char b[8];
            std::snprintf(b, sizeof(b), "\\u%04x", static_cast<unsigned>(static_cast<unsigned char>(ch)));
            out += b;
        } else {
            out.push_back(ch);
        }
    }
    return out;
}

// ---------------- Coordinator-free LAN sharding ----------------

struct ShardSpec {
    enum class Mode {
        None,
        Modulo,
        Range
    };
    Mode mode = Mode::None;
    size_t slice_lo = 0;
    size_t slice_hi = 0;
    size_t shard_total = 1;
    size_t range_begin = 0;
    size_t range_end = 0; // 0 means "to end"

    bool active() const {
        return mode != Mode::None;
    }

    static bool parse_u64_strict(const std::string &str, size_t &val) {
        if (str.empty())
            return false;
        for (char c : str) {
            if (c < '0' || c > '9')
                return false;
        }
        try {
            size_t pos = 0;
            const unsigned long long parsed = std::stoull(str, &pos, 10);
            if (pos != str.size())
                return false;
            val = static_cast<size_t>(parsed);
            return true;
        } catch (...) {
            return false;
        }
    }

    // Accepts "I/N" (0 <= I < N) or weighted range "A-B/N" (0 <= A <= B < N).
    static bool parse_shard(const std::string &s, ShardSpec &out, std::string &err) {
        const auto slash = s.find('/');
        if (slash == std::string::npos || s.find('/', slash + 1) != std::string::npos) {
            err = "expected --shard=I/N or --shard=A-B/N";
            return false;
        }
        const std::string lhs = s.substr(0, slash);
        const std::string rhs = s.substr(slash + 1);
        size_t n = 0, a = 0, b = 0;
        if (!parse_u64_strict(rhs, n)) {
            err = "invalid integer in --shard=" + s;
            return false;
        }
        const auto dash = lhs.find('-');
        if (dash == std::string::npos) {
            if (!parse_u64_strict(lhs, a)) {
                err = "invalid integer in --shard=" + s;
                return false;
            }
            b = a;
        } else {
            if (lhs.find('-', dash + 1) != std::string::npos || !parse_u64_strict(lhs.substr(0, dash), a)
                || !parse_u64_strict(lhs.substr(dash + 1), b)) {
                err = "invalid range in --shard=" + s;
                return false;
            }
        }
        if (n == 0 || a > b || b >= n) {
            err = "invalid shard bounds (require 0 <= A <= B < N, N >= 1)";
            return false;
        }
        out = ShardSpec{};
        out.mode = Mode::Modulo;
        out.slice_lo = a;
        out.slice_hi = b;
        out.shard_total = n;
        return true;
    }

    // Accepts "A:B" (half-open [A, B); "A:" means [A, total)).
    static bool parse_range(const std::string &s, ShardSpec &out, std::string &err) {
        const auto colon = s.find(':');
        if (colon == std::string::npos || s.find(':', colon + 1) != std::string::npos) {
            err = "expected --cube-range=A:B";
            return false;
        }
        size_t a = 0, b = 0;
        if (!parse_u64_strict(s.substr(0, colon), a)) {
            err = "invalid start in --cube-range=" + s;
            return false;
        }
        const std::string rhs = s.substr(colon + 1);
        if (!rhs.empty() && !parse_u64_strict(rhs, b)) {
            err = "invalid end in --cube-range=" + s;
            return false;
        }
        if (!rhs.empty() && b < a) {
            err = "invalid --cube-range (B < A)";
            return false;
        }
        out = ShardSpec{};
        out.mode = Mode::Range;
        out.range_begin = a;
        out.range_end = b;
        return true;
    }

    template <typename IndexT> std::vector<IndexT> select_indices(const std::vector<IndexT> &global_order) const {
        const size_t total = global_order.size();
        std::vector<IndexT> local;
        if (mode == Mode::None) {
            return global_order;
        }
        if (mode == Mode::Modulo) {
            local.reserve((total * (slice_hi - slice_lo + 1)) / shard_total + 4);
            for (size_t t = 0; t < total; ++t) {
                const size_t bucket = t % shard_total;
                if (bucket >= slice_lo && bucket <= slice_hi) {
                    local.push_back(global_order[t]);
                }
            }
            return local;
        }
        const size_t lo = std::min(range_begin, total);
        const size_t hi = (range_end == 0) ? total : std::min(range_end, total);
        if (lo < hi) {
            local.assign(global_order.begin() + static_cast<std::ptrdiff_t>(lo),
                         global_order.begin() + static_cast<std::ptrdiff_t>(hi));
        }
        return local;
    }

    bool write_receipt(const std::string &path, uint64_t graph_sig, uint64_t manifest_hash, size_t total_jobs,
                       size_t assigned_jobs, size_t closed_jobs, const std::string &status, bool stopped_early,
                       double wall_seconds) const {
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(3);
        const size_t effective_end = (mode == Mode::Range && range_end == 0)
                                         ? total_jobs
                                         : (mode == Mode::Range ? std::min(range_end, total_jobs) : total_jobs);
        oss << "{\n"
            << "  \"format\": \"fabshard-v1\",\n"
            << "  \"host\": \"" << json_escape(sanitized_hostname()) << "\",\n"
            << "  \"graph_sig\": \"" << hex16(graph_sig) << "\",\n"
            << "  \"manifest_hash\": \"" << hex16(manifest_hash) << "\",\n"
            << "  \"mode\": \"" << (mode == Mode::Modulo ? "modulo" : (mode == Mode::Range ? "range" : "full"))
            << "\",\n"
            << "  \"slice_lo\": " << slice_lo << ",\n"
            << "  \"slice_hi\": " << slice_hi << ",\n"
            << "  \"shard_total\": " << shard_total << ",\n"
            << "  \"range_begin\": " << range_begin << ",\n"
            << "  \"range_end\": " << effective_end << ",\n"
            << "  \"total_jobs\": " << total_jobs << ",\n"
            << "  \"assigned_jobs\": " << assigned_jobs << ",\n"
            << "  \"closed_jobs\": " << closed_jobs << ",\n"
            << "  \"stopped_early\": " << (stopped_early ? "true" : "false") << ",\n"
            << "  \"status\": \"" << json_escape(status) << "\",\n"
            << "  \"wall_seconds\": " << wall_seconds << "\n"
            << "}\n";
        return atomic_write_text(path, oss.str());
    }
};

// ---------------- Cluster-wide stop-file watcher ----------------

class StopFile {
  public:
    explicit StopFile(std::string path = "", int poll_ms = 250) : path_(std::move(path)), poll_ms_(poll_ms) {}

    bool enabled() const {
        return !path_.empty();
    }

    const std::string &path() const {
        return path_;
    }

    bool triggered() {
        if (path_.empty())
            return false;
        if (cached_)
            return true;
        const auto now = std::chrono::steady_clock::now();
        if (has_polled_ && std::chrono::duration_cast<std::chrono::milliseconds>(now - last_poll_).count() < poll_ms_) {
            return false;
        }
        has_polled_ = true;
        last_poll_ = now;
        cached_ = file_exists_fast(path_);
        return cached_;
    }

    bool triggered_now() {
        if (path_.empty())
            return false;
        cached_ = file_exists_fast(path_);
        return cached_;
    }

    bool signal_sat(const std::string &note = "") const {
        if (path_.empty())
            return false;
        std::ostringstream oss;
        oss << "SAT host=" << sanitized_hostname() << " pid=" << current_pid();
        if (!note.empty())
            oss << " " << note;
        oss << "\n";
        return atomic_write_text(path_, oss.str());
    }

  private:
    std::string path_;
    int poll_ms_;
    bool cached_ = false;
    bool has_polled_ = false;
    std::chrono::steady_clock::time_point last_poll_{};
};

// ---------------- Colouring files and shared assignments ----------------

inline int char_to_color(char ch) {
    if (ch >= '0' && ch <= '9')
        return ch - '0';
    if (ch >= 'a' && ch <= 'f')
        return 10 + (ch - 'a');
    if (ch >= 'A' && ch <= 'F')
        return 10 + (ch - 'A');
    return -1;
}

inline char color_to_char(int c) {
    static constexpr char kHex[] = "0123456789abcdef";
    return (c >= 0 && c < 16) ? kHex[c] : '?';
}

inline int count_conflicts_edges(const std::vector<uint8_t> &col, const std::vector<std::pair<int, int>> &edges) {
    int conf = 0;
    for (const auto &e : edges) {
        if (col[static_cast<size_t>(e.first)] == col[static_cast<size_t>(e.second)])
            ++conf;
    }
    return conf;
}

struct EliteEntry {
    int conf = 0;
    uint64_t hash = 0;
    std::string filename;
    std::vector<uint8_t> col;
};

// Loads raw digits, "COLOURING ...", "# FABELITE ...", or space-separated ints 0..k-1 with strict validation.
inline bool load_coloring_file(const std::string &path, int n, int k, std::vector<uint8_t> &out_col,
                               uint64_t expected_sig = 0) {
    if (n <= 0 || k <= 0 || k > 16)
        return false;
    std::ifstream in(path, std::ios::binary);
    if (!in)
        return false;

    std::string line;
    std::vector<std::string> payload_lines;
    while (std::getline(in, line)) {
        while (!line.empty()
               && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ' || line.back() == '\t'))
            line.pop_back();
        if (line.empty())
            continue;
        if (line[0] == '#') {
            if (expected_sig != 0) {
                const auto pos = line.find("sig=");
                if (line.rfind("# FABELITE ", 0) == 0 && pos != std::string::npos) {
                    const auto end = line.find_first_of(" \t", pos + 4);
                    if (line.substr(pos + 4, end - (pos + 4)) != hex16(expected_sig))
                        return false;
                }
            }
            continue;
        }
        payload_lines.push_back(std::move(line));
    }
    if (in.bad() || payload_lines.empty())
        return false;

    std::string first_line = payload_lines[0];
    if (first_line.rfind("COLOURING ", 0) == 0) {
        first_line.erase(0, 10);
        if (payload_lines.size() != 1 || static_cast<int>(first_line.size()) != n)
            return false;
    }
    if (payload_lines.size() == 1 && static_cast<int>(first_line.size()) == n
        && first_line.find(' ') == std::string::npos && first_line.find('\t') == std::string::npos) {
        out_col.resize(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
            const int c = char_to_color(first_line[static_cast<size_t>(i)]);
            if (c < 0 || c >= k)
                return false;
            out_col[static_cast<size_t>(i)] = static_cast<uint8_t>(c);
        }
        return true;
    }

    // Fallback: whitespace-separated integers 0..k-1 across non-comment lines.
    out_col.clear();
    out_col.reserve(static_cast<size_t>(n));
    for (const std::string &pl : payload_lines) {
        std::istringstream iss(pl);
        std::string tok;
        while (iss >> tok) {
            size_t parsed = 0;
            if (!ShardSpec::parse_u64_strict(tok, parsed) || parsed >= static_cast<size_t>(k))
                return false;
            out_col.push_back(static_cast<uint8_t>(parsed));
        }
    }
    return static_cast<int>(out_col.size()) == n;
}

inline bool write_coloring_file(const std::string &path, const std::vector<uint8_t> &col) {
    std::string payload;
    payload.reserve(col.size() + 1);
    for (uint8_t c : col) {
        const char ch = color_to_char(static_cast<int>(c));
        if (ch == '?')
            return false;
        payload.push_back(ch);
    }
    payload.push_back('\n');
    return atomic_write_text(path, payload);
}

inline bool write_coloring_file(const std::string &path, const std::vector<int> &col) {
    std::vector<uint8_t> u8(col.size());
    for (size_t i = 0; i < col.size(); ++i) {
        if (col[i] < 0 || col[i] >= 16)
            return false;
        u8[i] = static_cast<uint8_t>(col[i]);
    }
    return write_coloring_file(path, u8);
}

// Perturb kick_frac of vertices (biased toward conflicted endpoints) while obeying rootdom masks.
inline void perturb_coloring_ints(int *col, int n, int k, const uint16_t *rootdom,
                                  const std::vector<std::pair<int, int>> &edges, double kick_frac,
                                  uint64_t &rng_state) {
    if (!col || n <= 0 || k <= 1 || kick_frac <= 0.0)
        return;
    auto next_u64 = [&]() -> uint64_t {
        rng_state ^= rng_state << 13;
        rng_state ^= rng_state >> 7;
        rng_state ^= rng_state << 17;
        if (rng_state == 0ULL)
            rng_state = 0x9e3779b97f4a7c15ULL;
        return rng_state;
    };
    std::vector<int> pool;
    pool.reserve(static_cast<size_t>(n));
    for (const auto &e : edges) {
        if (col[e.first] == col[e.second]) {
            pool.push_back(e.first);
            pool.push_back(e.second);
        }
    }
    int flips = static_cast<int>(static_cast<double>(n) * kick_frac + 0.5);
    if (flips < 1)
        flips = 1;
    for (int i = 0; i < flips; ++i) {
        const int v = (!pool.empty() && (next_u64() & 1ULL) == 0ULL)
                          ? pool[next_u64() % pool.size()]
                          : static_cast<int>(next_u64() % static_cast<uint64_t>(n));
        const uint16_t dom = rootdom ? rootdom[v] : static_cast<uint16_t>((1u << k) - 1u);
        int opts[16];
        int nopts = 0;
        for (int c = 0; c < k; ++c) {
            if (c != col[v] && ((dom >> c) & 1u))
                opts[nopts++] = c;
        }
        if (nopts > 0) {
            col[v] = opts[next_u64() % static_cast<uint64_t>(nopts)];
        }
    }
}

class ElitePool {
  public:
    ElitePool(std::string dir = "", uint64_t graph_sig = 0, int n = 0, int k = 4, int max_keep = 12,
              int min_publish_sec = 15, int diversity_margin = 2)
        : dir_(std::move(dir)), sig_(graph_sig), sig_prefix_("g" + hex16(graph_sig) + "_e"), n_(n), k_(k),
          max_keep_(max_keep), min_publish_sec_(min_publish_sec), diversity_margin_(diversity_margin),
          host_(sanitized_hostname()) {}

    bool enabled() const {
        return !dir_.empty();
    }

    int fleet_best_conf() const {
        return fleet_best_;
    }

    const std::vector<EliteEntry> &elites() const {
        return pool_;
    }

    bool maybe_publish(const uint8_t *col, int conf, bool force = false) {
        if (dir_.empty() || !col || conf < 0 || n_ <= 0)
            return false;
        const uint64_t h = canonical_coloring_hash(col, n_, k_);
        if (h == 0)
            return false;
        if (!force && seen_hashes_contains(h))
            return false;

        const auto now = std::chrono::steady_clock::now();
        const bool is_strict_best = (conf == 0 || conf < fleet_best_);
        const bool is_diverse_near = (conf <= fleet_best_ + diversity_margin_);
        if (!force && !is_strict_best) {
            if (!is_diverse_near)
                return false;
            if (has_published_
                && std::chrono::duration_cast<std::chrono::seconds>(now - last_publish_).count() < min_publish_sec_) {
                return false;
            }
        }

        std::error_code ec;
        std::filesystem::create_directories(dir_, ec);

        char fname[160];
        std::snprintf(fname, sizeof(fname), "g%016" PRIx64 "_e%06d_h%016" PRIx64 "_%s.col", sig_, conf, h,
                      host_.c_str());
        const std::filesystem::path full = std::filesystem::path(dir_) / fname;

        std::string text;
        text.reserve(static_cast<size_t>(n_) + 160);
        text += "# FABELITE v1 sig=" + hex16(sig_) + " n=" + std::to_string(n_) + " k=" + std::to_string(k_)
                + " conf=" + std::to_string(conf) + " hash=" + hex16(h) + " host=" + host_ + "\n";
        text += "COLOURING ";
        for (int i = 0; i < n_; ++i)
            text.push_back(color_to_char(col[i]));
        text.push_back('\n');

        if (!atomic_write_text(full.string(), text))
            return false;
        has_published_ = true;
        last_publish_ = now;
        if (conf < fleet_best_)
            fleet_best_ = conf;
        seen_hashes_.push_back(h);
        if (conf > 0) {
            pool_.push_back({conf, h, fname, std::vector<uint8_t>(col, col + n_)});
            std::sort(pool_.begin(), pool_.end(), [](const EliteEntry &a, const EliteEntry &b) {
                return a.conf < b.conf;
            });
            if (static_cast<int>(pool_.size()) > max_keep_) {
                pool_.resize(static_cast<size_t>(max_keep_));
            }
        }
        prune_dir_best_effort();
        return true;
    }

    int poll(const std::vector<std::pair<int, int>> &edges, int poll_interval_sec = 20) {
        if (dir_.empty() || n_ <= 0)
            return 0;
        const auto now = std::chrono::steady_clock::now();
        if (poll_interval_sec > 0 && has_polled_
            && std::chrono::duration_cast<std::chrono::seconds>(now - last_poll_).count() < poll_interval_sec) {
            return 0;
        }
        has_polled_ = true;
        last_poll_ = now;

        namespace fs = std::filesystem;
        std::error_code ec;
        if (!fs::exists(dir_, ec))
            return 0;

        struct Cand {
            int hint_conf;
            std::string name;
            std::string full;
        };

        std::vector<Cand> cands;
        for (const auto &entry : fs::directory_iterator(dir_, ec)) {
            if (!entry.is_regular_file(ec))
                continue;
            const std::string name = entry.path().filename().string();
            if (name.rfind(sig_prefix_, 0) != 0)
                continue;
            if (name.size() < sig_prefix_.size() + 10 || name.substr(name.size() - 4) != ".col")
                continue;
            const int c = std::atoi(name.c_str() + sig_prefix_.size());
            cands.push_back({c, name, entry.path().string()});
        }
        std::sort(cands.begin(), cands.end(), [](const Cand &a, const Cand &b) {
            return a.hint_conf < b.hint_conf;
        });

        int added = 0;
        const size_t scan_limit = std::min(cands.size(), static_cast<size_t>(max_keep_ * 2));
        for (size_t i = 0; i < scan_limit; ++i) {
            if (seen_files_contains(cands[i].name))
                continue;
            std::vector<uint8_t> col;
            if (!load_coloring_file(cands[i].full, n_, k_, col, sig_))
                continue;
            const int exact_conf = count_conflicts_edges(col, edges);
            const uint64_t h = canonical_coloring_hash(col.data(), n_, k_);
            seen_files_.push_back(cands[i].name);
            if (exact_conf < fleet_best_)
                fleet_best_ = exact_conf;
            if (h == 0 || seen_hashes_contains(h))
                continue;

            seen_hashes_.push_back(h);
            pool_.push_back({exact_conf, h, cands[i].name, std::move(col)});
            ++added;
        }

        if (added > 0) {
            std::sort(pool_.begin(), pool_.end(), [](const EliteEntry &a, const EliteEntry &b) {
                return a.conf < b.conf;
            });
            if (static_cast<int>(pool_.size()) > max_keep_) {
                pool_.resize(static_cast<size_t>(max_keep_));
            }
        }
        return added;
    }

  private:
    bool seen_hashes_contains(uint64_t h) const {
        return std::find(seen_hashes_.begin(), seen_hashes_.end(), h) != seen_hashes_.end();
    }

    bool seen_files_contains(const std::string &f) const {
        return std::find(seen_files_.begin(), seen_files_.end(), f) != seen_files_.end();
    }

    void prune_dir_best_effort() {
        namespace fs = std::filesystem;
        std::error_code ec;
        std::vector<std::pair<int, fs::path>> files;
        for (const auto &entry : fs::directory_iterator(dir_, ec)) {
            if (!entry.is_regular_file(ec))
                continue;
            const std::string name = entry.path().filename().string();
            if (name.rfind(sig_prefix_, 0) != 0 || name.size() < 4 || name.substr(name.size() - 4) != ".col")
                continue;
            const int c = std::atoi(name.c_str() + sig_prefix_.size());
            files.emplace_back(c, entry.path());
        }
        if (static_cast<int>(files.size()) <= max_keep_ * 2)
            return;
        std::sort(files.begin(), files.end(), [](const auto &a, const auto &b) {
            return a.first < b.first;
        });
        for (size_t i = static_cast<size_t>(max_keep_ * 2); i < files.size(); ++i) {
            fs::remove(files[i].second, ec);
        }
    }

    std::string dir_;
    uint64_t sig_;
    std::string sig_prefix_;
    int n_;
    int k_;
    int max_keep_;
    int min_publish_sec_;
    int diversity_margin_;
    std::string host_;
    int fleet_best_ = 0x3fffffff;
    bool has_published_ = false;
    bool has_polled_ = false;
    std::chrono::steady_clock::time_point last_publish_{};
    std::chrono::steady_clock::time_point last_poll_{};
    std::vector<uint64_t> seen_hashes_;
    std::vector<std::string> seen_files_;
    std::vector<EliteEntry> pool_;
};

} // namespace lan
