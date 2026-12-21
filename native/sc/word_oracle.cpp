// AVX2 / Scalar bit-parallel Incompatible-Body-Word Oracle implementation.
#include "word_oracle.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace sc {

namespace {

const char *find_json_key(const char *s, size_t len, const char *key) {
    const size_t klen = std::strlen(key);
    const char *end = s + len;
    const char *p = s;
    while (p < end) {
        const char *q = static_cast<const char *>(std::memchr(p, '"', static_cast<size_t>(end - p)));
        if (!q || static_cast<size_t>(end - q) <= klen + 1)
            return nullptr;
        if (std::memcmp(q + 1, key, klen) == 0 && q[1 + klen] == '"') {
            const char *c = q + 2 + klen;
            while (c < end && (*c == ' ' || *c == '\t'))
                c++;
            if (c < end && *c == ':') {
                c++;
                while (c < end && (*c == ' ' || *c == '\t'))
                    c++;
                return c;
            }
        }
        p = q + 1;
    }
    return nullptr;
}

// Decode one four-digit escape in a word or a candidate identifier.
bool append_unicode_escape(const char *&c, const char *end, std::string &val) {
    if (end - c < 4)
        return false;
    unsigned cp = 0;
    for (int hi = 0; hi < 4; hi++) {
        const char hch = c[hi];
        unsigned nib = 0;
        if (hch >= '0' && hch <= '9')
            nib = static_cast<unsigned>(hch - '0');
        else if (hch >= 'a' && hch <= 'f')
            nib = static_cast<unsigned>(10 + (hch - 'a'));
        else if (hch >= 'A' && hch <= 'F')
            nib = static_cast<unsigned>(10 + (hch - 'A'));
        else
            return false;
        cp = (cp << 4) | nib;
    }
    c += 4;
    if (cp <= 0x7Fu) {
        val.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        val.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        val.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        val.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        val.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        val.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
    return true;
}

bool extract_json_string_field(const char *s, size_t len, const char *key, std::string &val) {
    const char *end = s + len;
    const char *c = find_json_key(s, len, key);
    if (!c || c == end || *c++ != '"')
        return false;
    val.clear();
    while (c < end && *c != '"') {
        if (*c == '\\') {
            c++;
            if (c >= end)
                return false;
            const char esc = *c++;
            switch (esc) {
            case '"':
                val.push_back('"');
                break;
            case '\\':
                val.push_back('\\');
                break;
            case '/':
                val.push_back('/');
                break;
            case 'b':
                val.push_back('\b');
                break;
            case 'f':
                val.push_back('\f');
                break;
            case 'n':
                val.push_back('\n');
                break;
            case 'r':
                val.push_back('\r');
                break;
            case 't':
                val.push_back('\t');
                break;
            case 'u': {
                if (!append_unicode_escape(c, end, val))
                    return false;
                break;
            }
            default:
                val.push_back(esc);
                break;
            }
        } else {
            val.push_back(*c++);
        }
    }
    return c < end;
}

bool parse_int_array(const char *&p, const char *end, std::vector<int> &out) {
    out.clear();
    while (p < end && (*p == ' ' || *p == '\t'))
        p++;
    if (p >= end || *p != '[')
        return false;
    p++;
    while (p < end) {
        while (p < end && (*p == ' ' || *p == '\t' || *p == ',' || *p == '\r' || *p == '\n'))
            p++;
        if (p >= end)
            return false;
        if (*p == ']') {
            p++;
            return true;
        }
        bool neg = false;
        if (*p == '-') {
            neg = true;
            p++;
        }
        if (p >= end || *p < '0' || *p > '9')
            return false;
        int v = 0;
        while (p < end && *p >= '0' && *p <= '9')
            v = v * 10 + (*p++ - '0');
        out.push_back(neg ? -v : v);
    }
    return false;
}

bool parse_int_2d_array(const char *p, const char *end, std::vector<std::vector<int>> &out) {
    out.clear();
    while (p < end && (*p == ' ' || *p == '\t'))
        p++;
    if (p >= end || *p != '[')
        return false;
    p++;
    while (p < end) {
        while (p < end && (*p == ' ' || *p == '\t' || *p == ',' || *p == '\r' || *p == '\n'))
            p++;
        if (p >= end)
            return false;
        if (*p == ']')
            return true;
        std::vector<int> row;
        if (!parse_int_array(p, end, row))
            return false;
        out.push_back(std::move(row));
    }
    return false;
}

int parse_col_char(char ch) {
    if (ch == '.' || ch == '-' || ch == '_')
        return -1;
    if (ch >= '0' && ch <= '9')
        return ch - '0';
    if (ch >= 'a' && ch <= 'f')
        return 10 + (ch - 'a');
    if (ch >= 'A' && ch <= 'F')
        return 10 + (ch - 'A');
    return -2;
}

} // namespace

bool validate_bank_edges(const Graph &g, const WordBank &bank, std::string &err) {
    if (g.n != bank.n_base) {
        err =
            "word bank/base vertex count mismatch (" + std::to_string(bank.n_base) + " vs " + std::to_string(g.n) + ")";
        return false;
    }
    for (const auto &[u, v] : g.edges) {
        for (int c = 0; c < bank.k; ++c) {
            const u64 *a = bank.col_planes.data() + (static_cast<size_t>(u) * bank.k + c) * bank.W;
            const u64 *b = bank.col_planes.data() + (static_cast<size_t>(v) * bank.k + c) * bank.W;
            for (int p = 0; p < bank.W; ++p) {
                const u64 clash = a[p] & b[p];
                if (clash) {
                    err = "word " + std::to_string(p * 64 + ctz64(clash)) + " violates base edge " + std::to_string(u)
                          + "-" + std::to_string(v);
                    return false;
                }
            }
        }
    }
    return true;
}

bool load_word_bank(const std::string &path, int n_base_hint, int k_hint, const Graph *base_graph,
                    const std::string &base_name, WordBank &bank, std::string &err) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        err = "cannot read word bank: " + path;
        return false;
    }
    std::vector<std::string> raw_words;
    std::string line;
    int max_col = -1;
    int fgu_k = 0;
    std::vector<int> fgu_base_verts;
    std::string chosen_base = base_name;

    if (!std::getline(in, line)) {
        err = "empty word bank: " + path;
        return false;
    }
    bool is_fgu = false;
    int fgu_n = 0;
    std::vector<std::pair<int, int>> fgu_edges;
    if (line.rfind("FABGEN-UNIVERSE", 0) == 0) {
        is_fgu = true;
        // Parse .fgu file edges, bases, and rows/orows directly.
        in.clear();
        in.seekg(0);
        std::string tok;
        int ver = 0, fn = 0;
        long fedges = 0;
        if (!(in >> tok >> ver) || tok != "FABGEN-UNIVERSE") {
            err = "bad FABGEN-UNIVERSE header";
            return false;
        }
        if (!(in >> tok >> fgu_k) || tok != "k") {
            err = "bad fgu k";
            return false;
        }
        if (!(in >> tok >> fn) || tok != "n" || fn < 0) {
            err = "bad fgu n";
            return false;
        }
        fgu_n = fn;
        if (!(in >> tok >> fedges) || tok != "edges" || fedges < 0) {
            err = "bad fgu edges";
            return false;
        }
        fgu_edges.reserve(static_cast<size_t>(fedges));
        for (long i = 0; i < fedges; i++) {
            int a, b;
            if (!(in >> a >> b) || a < 0 || a >= fn || b < 0 || b >= fn) {
                err = "bad fgu edge";
                return false;
            }
            fgu_edges.emplace_back(a, b);
        }
        int perms = 0, bases = 0;
        if (!(in >> tok >> perms) || tok != "perms" || perms < 0) {
            err = "bad fgu perms";
            return false;
        }
        for (int p = 0; p < perms; p++) {
            for (int i = 0; i < fn; i++) {
                int x;
                if (!(in >> x)) {
                    err = "bad fgu perm";
                    return false;
                }
            }
        }
        if (!(in >> tok >> bases) || tok != "bases" || bases < 0) {
            err = "bad fgu bases";
            return false;
        }
        bool matched_base = false;
        for (int b = 0; b < bases; b++) {
            std::string bname;
            int cnt = 0;
            if (!(in >> bname >> cnt) || cnt < 0 || cnt > fn) {
                err = "bad fgu base";
                return false;
            }
            std::vector<int> verts(static_cast<size_t>(cnt));
            for (int &v : verts) {
                if (!(in >> v)) {
                    err = "bad fgu base vert";
                    return false;
                }
            }
            if ((chosen_base.empty() && b == 0) || chosen_base == bname) {
                chosen_base = bname;
                fgu_base_verts = std::move(verts);
                matched_base = true;
            }
        }
        if (!matched_base) {
            err = "selected base not found in .fgu: " + chosen_base;
            return false;
        }
        std::vector<char> bseen(static_cast<size_t>(fn), 0);
        for (int v : fgu_base_verts) {
            if (v < 0 || v >= fn || bseen[static_cast<size_t>(v)]) {
                err = "invalid or duplicate base vertex " + std::to_string(v) + " in .fgu base " + chosen_base;
                return false;
            }
            bseen[static_cast<size_t>(v)] = 1;
        }
        int sec_cnt = 0;
        while (in >> tok >> sec_cnt) {
            if (tok == "rows" || tok == "orows") {
                for (int r = 0; r < sec_cnt; r++) {
                    std::string bname, text;
                    int hole = 0;
                    if (!(in >> bname >> hole >> text)) {
                        err = "bad fgu row";
                        return false;
                    }
                    if (bname == chosen_base)
                        raw_words.push_back(std::move(text));
                }
            } else {
                break;
            }
        }
    } else {
        auto process_line = [&](const std::string &ln) -> bool {
            const size_t first = ln.find_first_not_of(" \t\r\n");
            if (first == std::string::npos || ln[first] == '#')
                return true;
            if (ln[first] == '{') {
                std::string w;
                if (extract_json_string_field(ln.data(), ln.size(), "word", w)
                    || extract_json_string_field(ln.data(), ln.size(), "col", w)
                    || extract_json_string_field(ln.data(), ln.size(), "coloring", w)
                    || extract_json_string_field(ln.data(), ln.size(), "digits", w)) {
                    raw_words.push_back(std::move(w));
                    return true;
                }
                err = "JSONL word bank line missing \"word\" or \"col\" field";
                return false;
            }
            // Plain digit string (or whitespace-trimmed token)
            size_t end = ln.find_last_not_of(" \t\r\n");
            raw_words.push_back(ln.substr(first, end - first + 1));
            return true;
        };
        if (!process_line(line))
            return false;
        while (std::getline(in, line)) {
            if (!process_line(line))
                return false;
        }
    }

    if (raw_words.empty()) {
        err = "word bank contains 0 words for selected base";
        return false;
    }

    const int n_base =
        n_base_hint > 0 ? n_base_hint : (base_graph ? base_graph->n : static_cast<int>(raw_words[0].size()));
    for (size_t wi = 0; wi < raw_words.size(); wi++) {
        if (static_cast<int>(raw_words[wi].size()) != n_base) {
            err = "word #" + std::to_string(wi) + " length " + std::to_string(raw_words[wi].size()) + " != n_base "
                  + std::to_string(n_base);
            return false;
        }
        for (char ch : raw_words[wi]) {
            const int c = parse_col_char(ch);
            if (c < -1) {
                err = std::string("invalid colour char '") + ch + "' in word #" + std::to_string(wi);
                return false;
            }
            if (c > max_col)
                max_col = c;
        }
    }

    int k = k_hint > 0 ? k_hint : (fgu_k > 0 ? fgu_k : std::max(1, max_col + 1));
    if (k < 1 || k > kMaxColours || max_col >= k) {
        err = "colour value " + std::to_string(max_col) + " out of range for k=" + std::to_string(k);
        return false;
    }

    if (base_graph) {
        if (base_graph->n != n_base) {
            err = "base graph vertex count (" + std::to_string(base_graph->n) + ") does not match bank width ("
                  + std::to_string(n_base) + ")";
            return false;
        }
        for (size_t wi = 0; wi < raw_words.size(); wi++) {
            const std::string &w = raw_words[wi];
            for (const auto &[a, b] : base_graph->edges) {
                const int ca = parse_col_char(w[static_cast<size_t>(a)]);
                const int cb = parse_col_char(w[static_cast<size_t>(b)]);
                if (ca >= 0 && ca == cb) {
                    err = "word #" + std::to_string(wi) + " violates base edge " + std::to_string(a) + "-"
                          + std::to_string(b);
                    return false;
                }
            }
        }
    }

    bank = WordBank{};
    bank.n_base = n_base;
    bank.k = k;
    bank.M = static_cast<int>(raw_words.size());
    bank.W = padded_words(std::max(1, bank.M));
    bank.col_planes.assign(static_cast<size_t>(n_base) * k * bank.W, 0ULL);
    bank.full_word_mask.assign(static_cast<size_t>(bank.W), 0ULL);
    bank.all_words_mask.assign(static_cast<size_t>(bank.W), 0ULL);

    for (int wi = 0; wi < bank.M; wi++) {
        const std::string &w = raw_words[static_cast<size_t>(wi)];
        const int word_idx = wi >> 6;
        const u64 bit = 1ULL << (wi & 63);
        bank.all_words_mask[static_cast<size_t>(word_idx)] |= bit;
        bool hole = false;
        for (int u = 0; u < n_base; u++) {
            const int c = parse_col_char(w[static_cast<size_t>(u)]);
            if (c < 0) {
                hole = true;
                if (!bank.has_holes) {
                    bank.has_holes = true;
                    bank.hole_planes.assign(static_cast<size_t>(n_base) * bank.W, 0ULL);
                }
                bank.hole_planes[static_cast<size_t>(u) * bank.W + word_idx] |= bit;
            } else {
                bank.col_planes[(static_cast<size_t>(u) * k + c) * bank.W + word_idx] |= bit;
            }
        }
        if (!hole)
            bank.full_word_mask[static_cast<size_t>(word_idx)] |= bit;
    }

    if (is_fgu) {
        if (static_cast<int>(fgu_base_verts.size()) != n_base) {
            err = "fgu base vertex count (" + std::to_string(fgu_base_verts.size()) + ") != bank width ("
                  + std::to_string(n_base) + ")";
            return false;
        }
        std::vector<int> pos(static_cast<size_t>(fgu_n), -1);
        for (int i = 0; i < n_base; i++)
            pos[static_cast<size_t>(fgu_base_verts[static_cast<size_t>(i)])] = i;
        Graph fgu_base_g;
        fgu_base_g.n = n_base;
        for (const auto &[a, b] : fgu_edges) {
            const int pa = pos[static_cast<size_t>(a)];
            const int pb = pos[static_cast<size_t>(b)];
            if (pa >= 0 && pb >= 0 && pa != pb)
                fgu_base_g.edges.emplace_back(pa, pb);
        }
        if (!validate_bank_edges(fgu_base_g, bank, err))
            return false;
    }

    return true;
}

bool parse_candidate_jsonl(const char *line, size_t len, CandidateAttachment &cand, std::string &err) {
    cand = CandidateAttachment{};
    const char *end = line + len;
    if (!extract_json_string_field(line, len, "id", cand.id))
        cand.id = "";

    const char *rem = find_json_key(line, len, "remove");
    if (!rem)
        rem = find_json_key(line, len, "out");
    if (rem && !parse_int_array(rem, end, cand.remove)) {
        err = "bad \"remove\" array";
        return false;
    }

    const char *verts = find_json_key(line, len, "vertices");
    if (!verts)
        verts = find_json_key(line, len, "y_contacts");
    if (verts) {
        if (!parse_int_2d_array(verts, end, cand.vertices)) {
            err = "bad \"vertices\" 2D array";
            return false;
        }
    } else {
        const char *contacts = find_json_key(line, len, "contacts");
        if (!contacts)
            contacts = find_json_key(line, len, "attach_contacts");
        if (!contacts) {
            err = "candidate missing \"contacts\" or \"vertices\"";
            return false;
        }
        std::vector<int> row;
        if (!parse_int_array(contacts, end, row)) {
            err = "bad \"contacts\" array";
            return false;
        }
        cand.vertices.push_back(std::move(row));
    }

    const char *ie = find_json_key(line, len, "internal_edges");
    if (ie) {
        std::vector<std::vector<int>> pairs;
        if (!parse_int_2d_array(ie, end, pairs)) {
            err = "bad \"internal_edges\" array";
            return false;
        }
        for (const auto &pr : pairs) {
            if (pr.size() != 2) {
                err = "internal_edge must have 2 vertices";
                return false;
            }
            cand.internal_edges.push_back({pr[0], pr[1]});
        }
    }
    return true;
}

static std::string json_escape(std::string_view s) {
    static constexpr char hex[] = "0123456789abcdef";
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') {
            out.push_back('\\');
            out.push_back(static_cast<char>(c));
        } else if (c < 0x20) {
            out += "\\u00";
            out.push_back(hex[c >> 4]);
            out.push_back(hex[c & 15]);
        } else {
            out.push_back(static_cast<char>(c));
        }
    }
    return out;
}

template <class... Args> static void appendf(std::string &out, const char *fmt, Args... args) {
    char buf[512];
    const int n = std::snprintf(buf, sizeof(buf), fmt, args...);
    if (n < 0)
        throw std::runtime_error("JSON formatting failed");
    if (static_cast<size_t>(n) < sizeof(buf)) {
        out.append(buf, static_cast<size_t>(n));
        return;
    }
    std::vector<char> large(static_cast<size_t>(n) + 1);
    if (std::snprintf(large.data(), large.size(), fmt, args...) != n)
        throw std::runtime_error("JSON formatting size changed");
    out.append(large.data(), static_cast<size_t>(n));
}

void format_oracle_result_json(const OracleResult &r, const char *backend_name, std::string &out) {
    out.clear();
    out.reserve(256 + r.id.size());
    const char *st_str = r.status == 1 ? "EXTENDS" : (r.status == 0 ? "BLOCKED" : "INCONCLUSIVE");
    const std::string esc_id = json_escape(r.id);
    const std::string esc_be = json_escape(backend_name ? backend_name : "");
    appendf(out,
            "{\"id\":\"%s\",\"status\":\"%s\",\"blocked\":%s,\"blocked_pct\":%.4f,\"all_blocked\":%s,"
            "\"total_words\":%d,\"eligible_words\":%d,\"checked_words\":%d,\"blocked_words\":%d,"
            "\"valid_words\":%d,\"inconclusive_words\":%d,\"first_word\":%d,\"extension\":[",
            esc_id.c_str(), st_str, r.blocked ? "true" : "false", r.blocked_pct, r.all_blocked ? "true" : "false",
            r.total_words, r.eligible_words, r.checked_words, r.blocked_words, r.valid_words, r.inconclusive_words,
            r.first_word);
    for (size_t i = 0; i < r.extension.size(); i++) {
        if (i)
            out.push_back(',');
        out += std::to_string(r.extension[i]);
    }
    appendf(out, "],\"nodes\":%llu,\"short_circuited\":%s,\"backend\":\"%s\"}\n",
            static_cast<unsigned long long>(r.nodes), r.short_circuited ? "true" : "false", esc_be.c_str());
}

namespace {

inline void compute_chunk_avail(const WordBank &bank, const std::vector<std::vector<int>> &contacts,
                                const std::vector<u64> &eligible, int p_off, bool force_scalar,
                                std::vector<u64> &avail_flat) {
    // avail_flat layout: (i * k + c) * 4 + lane (lane 0..3)
    const int r = static_cast<int>(contacts.size());
    const int k = bank.k;
    const int W = bank.W;
#ifdef __AVX2__
    if (!force_scalar) {
        const __m256i elig = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(eligible.data() + p_off));
        for (int i = 0; i < r; i++) {
            for (int c = 0; c < k; c++) {
                __m256i used = _mm256_setzero_si256();
                for (int u : contacts[static_cast<size_t>(i)]) {
                    const u64 *cp = bank.col_planes.data() + (static_cast<size_t>(u) * k + c) * W + p_off;
                    used = _mm256_or_si256(used, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(cp)));
                }
                const __m256i av = _mm256_andnot_si256(used, elig);
                _mm256_storeu_si256(
                    reinterpret_cast<__m256i *>(avail_flat.data() + (static_cast<size_t>(i) * k + c) * 4), av);
            }
        }
        return;
    }
#endif
    (void)force_scalar;
    for (int i = 0; i < r; i++) {
        for (int c = 0; c < k; c++) {
            for (int lane = 0; lane < 4; lane++) {
                u64 used = 0;
                for (int u : contacts[static_cast<size_t>(i)]) {
                    used |= bank.col_planes[(static_cast<size_t>(u) * k + c) * W + p_off + lane];
                }
                avail_flat[(static_cast<size_t>(i) * k + c) * 4 + lane] =
                    (~used) & eligible[static_cast<size_t>(p_off + lane)];
            }
        }
    }
}

struct MultiDfs {
    int r, k;
    const std::vector<std::uint32_t> &adjY;
    std::vector<int> order;
    std::vector<int> cur_col;
    u64 node_limit;
    u64 nodes = 0;
    bool short_circuit;
    bool hit_limit = false;
    u64 found_mask = 0;
    int first_bit = -1;
    std::vector<int> first_cols;

    MultiDfs(int rr, int kk, const std::vector<std::uint32_t> &a, u64 nl, bool sc_flag)
        : r(rr), k(kk), adjY(a), cur_col(static_cast<size_t>(rr), -1), node_limit(nl), short_circuit(sc_flag) {
        order.resize(static_cast<size_t>(r));
        for (int i = 0; i < r; i++)
            order[static_cast<size_t>(i)] = i;
        std::stable_sort(order.begin(), order.end(), [&](int x, int y) {
            const int dx = popc32(adjY[static_cast<size_t>(x)]);
            const int dy = popc32(adjY[static_cast<size_t>(y)]);
            return dx > dy;
        });
    }

    void dfs(int depth, u64 rem, const std::vector<u64> &av) {
        if (rem == 0)
            return;
        if (short_circuit && found_mask != 0)
            return;
        if (node_limit > 0 && nodes >= node_limit) {
            hit_limit = true;
            return;
        }
        nodes++;
        if (depth == r) {
            found_mask |= rem;
            if (first_bit < 0) {
                first_bit = ctz64(rem);
                first_cols = cur_col;
            }
            return;
        }
        const int v = order[static_cast<size_t>(depth)];
        std::vector<u64> next_av(av);
        for (int c = 0; c < k; c++) {
            u64 sub = rem & av[static_cast<size_t>(v) * k + c];
            if (sub == 0)
                continue;
            // Forward-check neighbours of v in Y.
            const std::uint32_t nb_mask = adjY[static_cast<size_t>(v)];
            bool ok = true;
            for (int d2 = depth + 1; d2 < r; d2++) {
                const int u = order[static_cast<size_t>(d2)];
                if ((nb_mask >> u) & 1u) {
                    next_av[static_cast<size_t>(u) * k + c] = av[static_cast<size_t>(u) * k + c] & ~sub;
                    u64 any = 0;
                    for (int cc = 0; cc < k; cc++)
                        any |= next_av[static_cast<size_t>(u) * k + cc];
                    sub &= any;
                    if (sub == 0) {
                        ok = false;
                        break;
                    }
                }
            }
            if (ok) {
                cur_col[static_cast<size_t>(v)] = c;
                const u64 prev_found = found_mask;
                dfs(depth + 1, sub, next_av);
                rem &= ~(found_mask & ~prev_found);
                if (short_circuit && found_mask != 0)
                    return;
                if (hit_limit)
                    return;
            }
            // Restore modified entries for next colour.
            for (int d2 = depth + 1; d2 < r; d2++) {
                const int u = order[static_cast<size_t>(d2)];
                if ((nb_mask >> u) & 1u) {
                    next_av[static_cast<size_t>(u) * k + c] = av[static_cast<size_t>(u) * k + c];
                }
            }
        }
    }
};

// Exact branchless 64-word Hall feasibility for a 2-vertex edge attachment (two nonempty domains + union >= 2).
static u64 edge_feasible(const u64 *av, int k, int lane) {
    u64 a = 0, b = 0, one = 0, two = 0;
    for (int col = 0; col < k; ++col) {
        const u64 x = av[static_cast<size_t>(col) * 4 + lane];
        const u64 y = av[(static_cast<size_t>(k) + col) * 4 + lane];
        a |= x;
        b |= y;
        const u64 u = x | y;
        two |= one & u;
        one |= u;
    }
    return a & b & two;
}

// Exact branchless 64-word Hall feasibility for a 3-vertex triangle attachment (Hall's conditions for 3 distinct colors).
static u64 triangle_feasible(const u64 *av, int k, int lane) {
    struct Count {
        u64 one = 0, two = 0, three = 0;

        void add(u64 x) {
            three |= two & x;
            two |= one & x;
            one |= x;
        }
    } ab, ac, bc, abc;

    u64 a = 0, b = 0, c = 0;
    for (int col = 0; col < k; ++col) {
        const u64 x = av[static_cast<size_t>(col) * 4 + lane];
        const u64 y = av[(static_cast<size_t>(k) + col) * 4 + lane];
        const u64 z = av[(static_cast<size_t>(2 * k) + col) * 4 + lane];
        a |= x;
        b |= y;
        c |= z;
        ab.add(x | y);
        ac.add(x | z);
        bc.add(y | z);
        abc.add(x | y | z);
    }
    return a & b & c & ab.two & ac.two & bc.two & abc.three;
}

} // namespace

OracleResult eval_word_oracle(const WordBank &bank, const CandidateAttachment &cand, const OracleOptions &opt) {
    OracleResult res;
    res.id = cand.id;
    res.total_words = bank.M;
    const int r = static_cast<int>(cand.vertices.size());
    const int k = bank.k;
    const int W = bank.W;

    auto inconclusive = [&]() {
        res.status = 2;
        res.blocked = false;
        res.all_blocked = false;
        return res;
    };
    if (cand.vertices.size() > 32)
        return inconclusive();
    for (int u : cand.remove)
        if (u < 0 || u >= bank.n_base)
            return inconclusive();
    for (const auto &contacts : cand.vertices)
        for (int u : contacts)
            if (u < 0 || u >= bank.n_base)
                return inconclusive();
    for (const auto &[a, b] : cand.internal_edges)
        if (a < 0 || b < 0 || a >= r || b >= r || a == b)
            return inconclusive();

    // 1. Build eligible words bitset (taking holes and `remove` into account).
    std::vector<char> removed(static_cast<size_t>(bank.n_base), 0);
    for (int u : cand.remove) {
        if (u >= 0 && u < bank.n_base)
            removed[static_cast<size_t>(u)] = 1;
    }

    std::vector<u64> eligible(static_cast<size_t>(W), 0ULL);
    if (!bank.has_holes) {
        eligible = bank.all_words_mask;
    } else {
        // Word is eligible iff all its holes lie in `remove`:
        // equivalently, word does NOT have a hole at any u not in `remove`.
        eligible = bank.all_words_mask;
        for (int u = 0; u < bank.n_base; u++) {
            if (removed[static_cast<size_t>(u)])
                continue;
            const u64 *hp = bank.hole_planes.data() + static_cast<size_t>(u) * W;
            for (int p = 0; p < W; p++)
                eligible[static_cast<size_t>(p)] &= ~hp[p];
        }
    }

    int elig_cnt = 0;
    for (int p = 0; p < W; p++)
        elig_cnt += popc(eligible[static_cast<size_t>(p)]);
    res.eligible_words = elig_cnt;
    if (elig_cnt == 0) {
        res.status = 0;
        res.blocked = true;
        res.all_blocked = false;
        res.blocked_pct = 0.0;
        return res;
    }

    if (r == 0) {
        int first_w = -1;
        for (int p = 0; p < W; p++) {
            if (eligible[static_cast<size_t>(p)]) {
                first_w = p * 64 + ctz64(eligible[static_cast<size_t>(p)]);
                break;
            }
        }
        res.status = 1;
        res.blocked = false;
        res.all_blocked = false;
        res.checked_words = elig_cnt;
        res.valid_words = elig_cnt;
        res.blocked_words = 0;
        res.blocked_pct = 0.0;
        res.first_word = first_w;
        res.nodes = 1;
        return res;
    }

    // Filter contacts by `removed` and deduplicate.
    std::vector<std::vector<int>> clean_contacts(static_cast<size_t>(r));
    for (int i = 0; i < r; i++) {
        for (int u : cand.vertices[static_cast<size_t>(i)]) {
            if (u >= 0 && u < bank.n_base && !removed[static_cast<size_t>(u)]) {
                clean_contacts[static_cast<size_t>(i)].push_back(u);
            }
        }
        std::sort(clean_contacts[static_cast<size_t>(i)].begin(), clean_contacts[static_cast<size_t>(i)].end());
        clean_contacts[static_cast<size_t>(i)].erase(
            std::unique(clean_contacts[static_cast<size_t>(i)].begin(), clean_contacts[static_cast<size_t>(i)].end()),
            clean_contacts[static_cast<size_t>(i)].end());
    }

    std::vector<std::uint32_t> adjY(static_cast<size_t>(r), 0u);
    for (const auto &[a, b] : cand.internal_edges) {
        if (a >= 0 && a < r && b >= 0 && b < r && a != b) {
            adjY[static_cast<size_t>(a)] |= (1u << b);
            adjY[static_cast<size_t>(b)] |= (1u << a);
        }
    }

    std::vector<u64> avail_flat(static_cast<size_t>(r) * k * 4, 0ULL);
    if (opt.record_blocked_mask) {
        res.blocked_mask.assign(static_cast<size_t>(W), 0ULL);
    }

    for (int p_off = 0; p_off < W; p_off += 4) {
        u64 chunk_elig[4];
        int chunk_elig_cnt = 0;
        for (int lane = 0; lane < 4; lane++) {
            chunk_elig[lane] = eligible[static_cast<size_t>(p_off + lane)];
            chunk_elig_cnt += popc(chunk_elig[lane]);
        }
        if (chunk_elig_cnt == 0)
            continue;

        compute_chunk_avail(bank, clean_contacts, eligible, p_off, opt.force_scalar, avail_flat);
        res.nodes++;

        if (r == 1) {
            for (int lane = 0; lane < 4; lane++) {
                if (chunk_elig[lane] == 0)
                    continue;
                u64 ok = 0;
                for (int c = 0; c < k; c++)
                    ok |= avail_flat[static_cast<size_t>(c) * 4 + lane];
                ok &= chunk_elig[lane];
                const int ec = popc(chunk_elig[lane]);
                const int vc = popc(ok);
                res.checked_words += ec;
                res.valid_words += vc;
                res.blocked_words += (ec - vc);
                if (opt.record_blocked_mask)
                    res.blocked_mask[static_cast<size_t>(p_off + lane)] = chunk_elig[lane] & ~ok;
                if (vc > 0 && res.first_word < 0) {
                    const int bit = ctz64(ok);
                    res.first_word = (p_off + lane) * 64 + bit;
                    for (int c = 0; c < k; c++) {
                        if ((avail_flat[static_cast<size_t>(c) * 4 + lane] >> bit) & 1ULL) {
                            res.extension = {c};
                            break;
                        }
                    }
                }
            }
            if (opt.short_circuit && res.valid_words > 0 && p_off + 4 < W) {
                res.short_circuited = true;
                break;
            }
        } else if (r == 2 && (adjY[0] & 2u)) {
            for (int lane = 0; lane < 4; lane++) {
                if (chunk_elig[lane] == 0)
                    continue;
                const u64 ok = edge_feasible(avail_flat.data(), k, lane) & chunk_elig[lane];
                const int ec = popc(chunk_elig[lane]);
                const int vc = popc(ok);
                res.checked_words += ec;
                res.valid_words += vc;
                res.blocked_words += (ec - vc);
                if (opt.record_blocked_mask)
                    res.blocked_mask[static_cast<size_t>(p_off + lane)] = chunk_elig[lane] & ~ok;
                if (vc > 0 && res.first_word < 0) {
                    const int bit = ctz64(ok);
                    res.first_word = (p_off + lane) * 64 + bit;
                    for (int c0 = 0; c0 < k; c0++) {
                        if (!((avail_flat[static_cast<size_t>(c0) * 4 + lane] >> bit) & 1ULL))
                            continue;
                        for (int c1 = 0; c1 < k; c1++) {
                            if (c1 != c0 && ((avail_flat[(static_cast<size_t>(k) + c1) * 4 + lane] >> bit) & 1ULL)) {
                                res.extension = {c0, c1};
                                break;
                            }
                        }
                        if (!res.extension.empty())
                            break;
                    }
                }
            }
            if (opt.short_circuit && res.valid_words > 0) {
                if (p_off + 4 < W)
                    res.short_circuited = true;
                break;
            }
        } else if (r == 3 && adjY[0] == 6u && adjY[1] == 5u && adjY[2] == 3u) {
            for (int lane = 0; lane < 4; ++lane) {
                if (chunk_elig[lane] == 0)
                    continue;
                const u64 ok = triangle_feasible(avail_flat.data(), k, lane) & chunk_elig[lane];
                const int ec = popc(chunk_elig[lane]), vc = popc(ok);
                res.checked_words += ec;
                res.valid_words += vc;
                res.blocked_words += ec - vc;
                if (opt.record_blocked_mask)
                    res.blocked_mask[static_cast<size_t>(p_off + lane)] = chunk_elig[lane] & ~ok;
                if (ok && res.first_word < 0) {
                    const int bit = ctz64(ok);
                    res.first_word = (p_off + lane) * 64 + bit;
                    for (int a = 0; a < k && res.extension.empty(); ++a) {
                        if (!((avail_flat[static_cast<size_t>(a) * 4 + lane] >> bit) & 1ULL))
                            continue;
                        for (int b = 0; b < k && res.extension.empty(); ++b) {
                            if (b == a || !((avail_flat[(static_cast<size_t>(k) + b) * 4 + lane] >> bit) & 1ULL))
                                continue;
                            for (int c = 0; c < k; ++c) {
                                if (c != a && c != b
                                    && ((avail_flat[(static_cast<size_t>(2 * k) + c) * 4 + lane] >> bit) & 1ULL)) {
                                    res.extension = {a, b, c};
                                    break;
                                }
                            }
                        }
                    }
                }
            }
            if (opt.short_circuit && res.valid_words > 0) {
                if (p_off + 4 < W)
                    res.short_circuited = true;
                break;
            }
        } else {
            // General bit-parallel DFS per 64-word lane with configurable node cap (0 = unlimited).
            std::vector<u64> lane_av(static_cast<size_t>(r) * k);
            for (int lane = 0; lane < 4; lane++) {
                u64 rem = chunk_elig[lane];
                if (rem == 0)
                    continue;
                const int ec = popc(rem);
                for (int i = 0; i < r; i++) {
                    u64 any = 0;
                    for (int c = 0; c < k; c++) {
                        const u64 m = avail_flat[(static_cast<size_t>(i) * k + c) * 4 + lane];
                        lane_av[static_cast<size_t>(i) * k + c] = m;
                        any |= m;
                    }
                    rem &= any;
                }
                const u64 quick_blocked_mask = chunk_elig[lane] & ~rem;
                const int quick_blocked = ec - popc(rem);
                res.checked_words += ec;
                res.blocked_words += quick_blocked;
                if (opt.record_blocked_mask)
                    res.blocked_mask[static_cast<size_t>(p_off + lane)] = quick_blocked_mask;
                if (rem == 0)
                    continue;

                if (opt.node_limit && res.nodes >= opt.node_limit) {
                    res.inconclusive_words += popc(rem);
                    continue;
                }
                const u64 budget = opt.node_limit ? (opt.node_limit - res.nodes) : 0ULL;
                MultiDfs mdfs(r, k, adjY, budget, opt.short_circuit);
                mdfs.dfs(0, rem, lane_av);
                res.nodes += mdfs.nodes;
                const int vc = popc(mdfs.found_mask);
                res.valid_words += vc;
                if (vc > 0 && res.first_word < 0) {
                    res.first_word = (p_off + lane) * 64 + mdfs.first_bit;
                    res.extension = mdfs.first_cols;
                }
                const u64 unresolved = rem & ~mdfs.found_mask;
                if (mdfs.hit_limit || (opt.short_circuit && mdfs.found_mask != 0)) {
                    res.inconclusive_words += popc(unresolved);
                } else {
                    res.blocked_words += popc(unresolved);
                    if (opt.record_blocked_mask)
                        res.blocked_mask[static_cast<size_t>(p_off + lane)] |= unresolved;
                }
                if (opt.short_circuit && res.valid_words > 0) {
                    if (p_off + 4 < W || lane < 3)
                        res.short_circuited = true;
                    break;
                }
            }
            if (opt.short_circuit && res.valid_words > 0)
                break;
        }
    }

    if (res.valid_words > 0) {
        res.status = 1;
        res.blocked = false;
        res.all_blocked = false;
    } else if (res.inconclusive_words > 0) {
        res.status = 2;
        res.blocked = false;
        res.all_blocked = false;
    } else {
        res.status = 0;
        res.blocked = true;
        res.all_blocked = true;
    }
    res.blocked_pct = res.checked_words > 0
                          ? (100.0 * static_cast<double>(res.blocked_words) / static_cast<double>(res.checked_words))
                          : 0.0;
    return res;
}

} // namespace sc
