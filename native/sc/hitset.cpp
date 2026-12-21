// AVX2 and scalar bit-plane operations for the hitting-set search.
#include "hitset.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <numeric>
#include <sstream>
#include <unordered_map>

#ifdef __AVX2__
#include <immintrin.h>
#endif

namespace sc {

namespace {

// Minimal fail-closed JSON value representation for pool.json parsing.
struct JVal {
    enum Type {
        Null,
        Bool,
        Int,
        Str,
        Arr,
        Obj
    } type = Null;

    bool b = false;
    bool is_neg = false;
    long long i = 0;
    u64 u = 0;
    std::string s;
    std::vector<JVal> arr;
    std::vector<std::pair<std::string, JVal>> obj;

    const JVal *get(const std::string &key) const {
        if (type != Obj)
            return nullptr;
        for (const auto &kv : obj) {
            if (kv.first == key)
                return &kv.second;
        }
        return nullptr;
    }
};

struct JParser {
    const std::string &src;
    size_t pos = 0;
    std::string err;

    void skip_ws() {
        while (pos < src.size() && std::isspace(static_cast<unsigned char>(src[pos])))
            pos++;
    }

    bool parse_str(std::string &out) {
        if (pos >= src.size() || src[pos] != '"') {
            err = "expected string";
            return false;
        }
        pos++;
        out.clear();
        while (pos < src.size()) {
            char c = src[pos++];
            if (c == '"')
                return true;
            if (c == '\\') {
                if (pos >= src.size()) {
                    err = "unterminated escape";
                    return false;
                }
                char e = src[pos++];
                switch (e) {
                case '"':
                    out.push_back('"');
                    break;
                case '\\':
                    out.push_back('\\');
                    break;
                case '/':
                    out.push_back('/');
                    break;
                case 'b':
                    out.push_back('\b');
                    break;
                case 'f':
                    out.push_back('\f');
                    break;
                case 'n':
                    out.push_back('\n');
                    break;
                case 'r':
                    out.push_back('\r');
                    break;
                case 't':
                    out.push_back('\t');
                    break;
                case 'u': {
                    if (pos + 4 > src.size()) {
                        err = "truncated \\uXXXX escape";
                        return false;
                    }
                    unsigned cp = 0;
                    for (int k = 0; k < 4; k++) {
                        const char hc = src[pos++];
                        unsigned d = 0;
                        if (hc >= '0' && hc <= '9')
                            d = static_cast<unsigned>(hc - '0');
                        else if (hc >= 'a' && hc <= 'f')
                            d = static_cast<unsigned>(10 + hc - 'a');
                        else if (hc >= 'A' && hc <= 'F')
                            d = static_cast<unsigned>(10 + hc - 'A');
                        else {
                            err = "invalid hex digit in \\uXXXX escape";
                            return false;
                        }
                        cp = (cp << 4) | d;
                    }
                    if (cp < 0x80u) {
                        out.push_back(static_cast<char>(cp));
                    } else if (cp < 0x800u) {
                        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
                        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                    } else {
                        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
                        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
                        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                    }
                    break;
                }
                default:
                    out.push_back(e);
                    break;
                }
            } else {
                out.push_back(c);
            }
        }
        err = "unterminated string";
        return false;
    }

    bool parse_val(JVal &out) {
        skip_ws();
        if (pos >= src.size()) {
            err = "unexpected EOF";
            return false;
        }
        char c = src[pos];
        if (c == '"') {
            out.type = JVal::Str;
            return parse_str(out.s);
        }
        if (c == '{') {
            out.type = JVal::Obj;
            pos++;
            skip_ws();
            if (pos < src.size() && src[pos] == '}') {
                pos++;
                return true;
            }
            for (;;) {
                skip_ws();
                std::string k;
                if (!parse_str(k))
                    return false;
                skip_ws();
                if (pos >= src.size() || src[pos] != ':') {
                    err = "expected ':'";
                    return false;
                }
                pos++;
                JVal v;
                if (!parse_val(v))
                    return false;
                out.obj.emplace_back(std::move(k), std::move(v));
                skip_ws();
                if (pos >= src.size()) {
                    err = "unterminated object";
                    return false;
                }
                if (src[pos] == '}') {
                    pos++;
                    return true;
                }
                if (src[pos] != ',') {
                    err = "expected ',' or '}'";
                    return false;
                }
                pos++;
            }
        }
        if (c == '[') {
            out.type = JVal::Arr;
            pos++;
            skip_ws();
            if (pos < src.size() && src[pos] == ']') {
                pos++;
                return true;
            }
            for (;;) {
                JVal v;
                if (!parse_val(v))
                    return false;
                out.arr.push_back(std::move(v));
                skip_ws();
                if (pos >= src.size()) {
                    err = "unterminated array";
                    return false;
                }
                if (src[pos] == ']') {
                    pos++;
                    return true;
                }
                if (src[pos] != ',') {
                    err = "expected ',' or ']'";
                    return false;
                }
                pos++;
            }
        }
        if (c == 't' && src.compare(pos, 4, "true") == 0) {
            out.type = JVal::Bool;
            out.b = true;
            pos += 4;
            return true;
        }
        if (c == 'f' && src.compare(pos, 5, "false") == 0) {
            out.type = JVal::Bool;
            out.b = false;
            pos += 5;
            return true;
        }
        if (c == 'n' && src.compare(pos, 4, "null") == 0) {
            out.type = JVal::Null;
            pos += 4;
            return true;
        }
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
            size_t start = pos;
            const bool neg = (src[pos] == '-');
            if (neg)
                pos++;
            const size_t digits_start = pos;
            while (pos < src.size() && std::isdigit(static_cast<unsigned char>(src[pos])))
                pos++;
            if (pos == digits_start) {
                err = "malformed integer in JSON";
                return false;
            }
            if (pos < src.size() && (src[pos] == '.' || src[pos] == 'e' || src[pos] == 'E')) {
                err = "non-integer JSON number not allowed in pool.json";
                return false;
            }
            const std::string num_str = src.substr(start, pos - start);
            out.type = JVal::Int;
            out.is_neg = neg;
            errno = 0;
            char *endp = nullptr;
            if (neg) {
                out.i = std::strtoll(num_str.c_str(), &endp, 10);
                if (errno == ERANGE || endp != num_str.c_str() + num_str.size()) {
                    err = "signed 64-bit integer overflow in JSON: " + num_str;
                    return false;
                }
                out.u = static_cast<u64>(out.i);
            } else {
                out.u = static_cast<u64>(std::strtoull(num_str.c_str(), &endp, 10));
                if (errno == ERANGE || endp != num_str.c_str() + num_str.size()) {
                    err = "unsigned 64-bit integer overflow in JSON: " + num_str;
                    return false;
                }
                out.i = static_cast<long long>(out.u);
            }
            return true;
        }
        err = std::string("unexpected char '") + c + "'";
        return false;
    }
};

int hex_nibble(char c) {
    if (c >= '0' && c <= '9')
        return c - '0';
    if (c >= 'a' && c <= 'f')
        return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F')
        return 10 + (c - 'A');
    return -1;
}

bool parse_hex_bitmask(const std::string &hex, int n_words, int w64_pad, std::vector<u64> &mask, std::string &err) {
    mask.assign(static_cast<size_t>(w64_pad), 0ULL);
    size_t start = 0;
    if (hex.size() >= 2 && hex[0] == '0' && (hex[1] == 'x' || hex[1] == 'X'))
        start = 2;
    // Standard big-endian hex integer: rightmost hex digit holds bits [0..3].
    int bit_pos = 0;
    for (size_t idx = hex.size(); idx > start; idx--) {
        const char ch = hex[idx - 1];
        if (ch == '_' || std::isspace(static_cast<unsigned char>(ch)))
            continue;
        const int nib = hex_nibble(ch);
        if (nib < 0) {
            err = "invalid hex character in kill_words_hex";
            return false;
        }
        for (int b = 0; b < 4; b++) {
            if (((nib >> b) & 1) != 0) {
                const int w = bit_pos + b;
                if (w < n_words) {
                    mask[static_cast<size_t>(w >> 6)] |= (1ULL << (w & 63));
                }
            }
        }
        bit_pos += 4;
    }
    // Mask off any bits >= n_words
    const int rem = n_words & 63;
    if (rem != 0) {
        const size_t last = static_cast<size_t>(n_words >> 6);
        mask[last] &= ((1ULL << rem) - 1ULL);
    }
    return true;
}

inline int or_and_popc(const u64 *a, const u64 *b, u64 *dst, int w64, int w64_pad, bool force_scalar) {
    int total = 0;
#ifdef __AVX2__
    if (!force_scalar && w64_pad >= 4) {
        for (int i = 0; i < w64_pad; i += 4) {
            __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a + i));
            __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + i));
            __m256i vo = _mm256_or_si256(va, vb);
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + i), vo);
        }
        for (int i = 0; i < w64; i++)
            total += popc(dst[i]);
        return total;
    }
#else
    (void)w64_pad;
    (void)force_scalar;
#endif
    for (int i = 0; i < w64; i++) {
        const u64 v = a[i] | b[i];
        dst[i] = v;
        total += popc(v);
    }
    return total;
}

inline int popc_mask(const u64 *a, int w64) {
    int total = 0;
    for (int i = 0; i < w64; i++)
        total += popc(a[i]);
    return total;
}

inline bool is_superset(const u64 *a, const u64 *b, int w64) {
    for (int i = 0; i < w64; i++) {
        if ((b[i] & ~a[i]) != 0ULL)
            return false;
    }
    return true;
}

std::string json_escape(const std::string &s) {
    std::string out;
    out.reserve(s.size() + 4);
    for (unsigned char uc : s) {
        const char c = static_cast<char>(uc);
        if (c == '"' || c == '\\') {
            out.push_back('\\');
            out.push_back(c);
        } else if (c == '\n')
            out += "\\n";
        else if (c == '\r')
            out += "\\r";
        else if (c == '\t')
            out += "\\t";
        else if (uc < 0x20u) {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(uc));
            out += buf;
        } else {
            out.push_back(c);
        }
    }
    return out;
}

} // namespace

bool load_hitset_pool_json(const std::string &path, const WordBank *bank, const OracleOptions &oopt, HitsetProblem &out,
                           std::string &err) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        err = "cannot open hitset pool file: " + path;
        return false;
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();
    const std::string content = ss.str();

    JParser parser{content, 0, ""};
    JVal root;
    if (!parser.parse_val(root) || root.type != JVal::Obj) {
        err = "invalid hitset pool JSON: " + parser.err;
        return false;
    }
    parser.skip_ws();
    if (parser.pos != content.size()) {
        err = "trailing non-whitespace after root JSON object";
        return false;
    }

    int n_words = 0;
    if (const JVal *nw = root.get("n_words")) {
        if (nw->type != JVal::Int || nw->i <= 0 || nw->i > 8192) {
            err = "n_words must be integer in [1, 8192]";
            return false;
        }
        n_words = static_cast<int>(nw->i);
    } else if (bank != nullptr && bank->M > 0) {
        n_words = bank->M;
    } else {
        err = "pool.json missing n_words (and no --bank supplied)";
        return false;
    }
    if (n_words > 8192) {
        err = "n_words exceeds 8192 limit";
        return false;
    }

    const JVal *motifs_v = root.get("motifs");
    if (!motifs_v || motifs_v->type != JVal::Arr) {
        err = "pool.json missing motifs array";
        return false;
    }
    if (motifs_v->arr.size() > 4096) {
        err = "motifs count exceeds 4096 limit";
        return false;
    }

    out.n_words = n_words;
    out.w64 = (n_words + 63) / 64;
    out.w64_pad = ((out.w64 + 3) / 4) * 4;
    out.motifs.clear();
    out.motifs.reserve(motifs_v->arr.size());

    for (size_t mi = 0; mi < motifs_v->arr.size(); mi++) {
        const JVal &mv = motifs_v->arr[mi];
        if (mv.type != JVal::Obj) {
            err = "motif entry is not a JSON object";
            return false;
        }
        HitsetMotif m;
        if (const JVal *idv = mv.get("id")) {
            m.id = (idv->type == JVal::Str) ? idv->s : std::to_string(idv->i);
        } else {
            m.id = "m_" + std::to_string(mi);
        }
        if (const JVal *av = mv.get("added_vertices")) {
            if (av->type == JVal::Int)
                m.added_vertices = static_cast<int>(av->i);
        }
        auto read_keys = [&](const char *field) {
            if (const JVal *kv = mv.get(field)) {
                if (kv->type == JVal::Arr) {
                    for (const auto &el : kv->arr) {
                        if (el.type == JVal::Str)
                            m.conflict_keys.push_back(el.s);
                        else if (el.type == JVal::Int)
                            m.conflict_keys.push_back(std::to_string(el.i));
                    }
                }
            }
        };
        read_keys("conflict_keys");
        read_keys("new_coord_keys");
        std::sort(m.conflict_keys.begin(), m.conflict_keys.end());
        m.conflict_keys.erase(std::unique(m.conflict_keys.begin(), m.conflict_keys.end()), m.conflict_keys.end());

        m.coverage_mask.assign(static_cast<size_t>(out.w64_pad), 0ULL);
        if (const JVal *kh = mv.get("kill_words_hex")) {
            if (kh->type != JVal::Str) {
                err = "kill_words_hex must be string for motif " + m.id;
                return false;
            }
            if (!parse_hex_bitmask(kh->s, n_words, out.w64_pad, m.coverage_mask, err))
                return false;
            m.has_coverage_mask = true;
        } else if (const JVal *ku = mv.get("kill_words_u64")) {
            if (ku->type != JVal::Arr) {
                err = "kill_words_u64 must be array for motif " + m.id;
                return false;
            }
            for (size_t wi = 0; wi < ku->arr.size() && static_cast<int>(wi) < out.w64; wi++) {
                if (ku->arr[wi].type != JVal::Int || ku->arr[wi].is_neg) {
                    err = "kill_words_u64 entry must be unsigned 64-bit integer for motif " + m.id;
                    return false;
                }
                m.coverage_mask[wi] = ku->arr[wi].u;
            }
            const int rem = n_words & 63;
            if (rem != 0)
                m.coverage_mask[static_cast<size_t>(n_words >> 6)] &= ((1ULL << rem) - 1ULL);
            m.has_coverage_mask = true;
        } else if (const JVal *ki = mv.get("kill_indices")) {
            if (ki->type != JVal::Arr) {
                err = "kill_indices must be array for motif " + m.id;
                return false;
            }
            for (const auto &el : ki->arr) {
                if (el.type != JVal::Int || el.is_neg || el.u >= static_cast<u64>(n_words)) {
                    err = "kill_indices entry out of range for motif " + m.id;
                    return false;
                }
                m.coverage_mask[static_cast<size_t>(el.u >> 6)] |= (1ULL << (el.u & 63));
            }
            m.has_coverage_mask = true;
        } else if (bank != nullptr) {
            // Evaluate ports/vertices + remove + internal_edges against WordBank in ONE vectorized pass.
            CandidateAttachment cand;
            cand.id = m.id;
            const JVal *rmv = mv.get("remove");
            if (!rmv)
                rmv = mv.get("out");
            if (rmv) {
                if (rmv->type != JVal::Arr) {
                    err = "remove must be array for motif " + m.id;
                    return false;
                }
                for (const auto &el : rmv->arr) {
                    if (el.type != JVal::Int || el.is_neg || el.i < 0 || el.i >= bank->n_base) {
                        err = "remove vertex out of range for motif " + m.id;
                        return false;
                    }
                    cand.remove.push_back(static_cast<int>(el.i));
                }
            }
            const JVal *pv = mv.get("vertices");
            if (!pv)
                pv = mv.get("ports");
            if (!pv || pv->type != JVal::Arr || pv->arr.empty()) {
                err = "motif " + m.id + " missing non-empty vertices/ports array";
                return false;
            }
            if (pv->arr.size() > 32) {
                err = "motif " + m.id + " attachment size exceeds 32 vertices";
                return false;
            }
            for (const auto &row : pv->arr) {
                if (row.type != JVal::Arr) {
                    err = "motif " + m.id + " vertices/ports row must be array";
                    return false;
                }
                std::vector<int> contacts;
                for (const auto &el : row.arr) {
                    if (el.type != JVal::Int || el.is_neg || el.i < 0 || el.i >= bank->n_base) {
                        err = "contact vertex out of range for motif " + m.id;
                        return false;
                    }
                    contacts.push_back(static_cast<int>(el.i));
                }
                cand.vertices.push_back(std::move(contacts));
            }
            const int r_v = static_cast<int>(cand.vertices.size());
            if (const JVal *ie = mv.get("internal_edges")) {
                if (ie->type != JVal::Arr) {
                    err = "internal_edges must be array for motif " + m.id;
                    return false;
                }
                for (const auto &pairv : ie->arr) {
                    if (pairv.type != JVal::Arr || pairv.arr.size() != 2 || pairv.arr[0].type != JVal::Int
                        || pairv.arr[1].type != JVal::Int || pairv.arr[0].is_neg || pairv.arr[1].is_neg) {
                        err = "malformed internal_edge for motif " + m.id;
                        return false;
                    }
                    const int a = static_cast<int>(pairv.arr[0].i);
                    const int b = static_cast<int>(pairv.arr[1].i);
                    if (a < 0 || b < 0 || a >= r_v || b >= r_v || a == b) {
                        err = "internal_edge vertex out of range for motif " + m.id;
                        return false;
                    }
                    cand.internal_edges.emplace_back(a, b);
                }
            }
            if (!mv.get("added_vertices")) {
                m.added_vertices = r_v - static_cast<int>(cand.remove.size());
            }
            OracleOptions full_opt = oopt;
            full_opt.short_circuit = false;
            full_opt.record_blocked_mask = true;
            const OracleResult r = eval_word_oracle(*bank, cand, full_opt);
            if (r.status == 2 || r.inconclusive_words > 0) {
                err = "word_oracle returned INCONCLUSIVE for motif " + m.id;
                return false;
            }
            const int copy_w = std::min(out.w64, static_cast<int>(r.blocked_mask.size()));
            for (int wi = 0; wi < copy_w; wi++) {
                m.coverage_mask[static_cast<size_t>(wi)] = r.blocked_mask[static_cast<size_t>(wi)];
            }
            const int rem = n_words & 63;
            if (rem != 0)
                m.coverage_mask[static_cast<size_t>(n_words >> 6)] &= ((1ULL << rem) - 1ULL);
            m.has_coverage_mask = true;
        } else {
            err = "motif " + m.id + " has no kill_words_hex/kill_words_u64/kill_indices and no --bank supplied";
            return false;
        }
        m.coverage_count = popc_mask(m.coverage_mask.data(), out.w64);
        out.motifs.push_back(std::move(m));
    }
    return true;
}

HitsetResult solve_hitset(const HitsetProblem &prob, int max_comb, int top_k, bool force_scalar) {
    Timer timer;
    HitsetResult res;
#ifdef __AVX2__
    res.backend = force_scalar ? "cpu-scalar" : "cpu-avx2";
#else
    res.backend = "cpu-scalar";
#endif
    res.n_words = prob.n_words;
    res.n_motifs_in = static_cast<int>(prob.motifs.size());
    res.max_comb = std::max(1, std::min(6, max_comb));
    res.top_k = std::max(1, std::min(256, top_k));

    const int W = prob.n_words;
    const int W64 = prob.w64;
    const int W64P = prob.w64_pad;
    if (W <= 0 || prob.motifs.empty()) {
        res.elapsed_ms = static_cast<long long>(timer.seconds() * 1000.0);
        return res;
    }

    // 1. Sort indices by (coverage_count DESC, added_vertices ASC, id ASC) and drop motifs with no coverage
    std::vector<int> order;
    order.reserve(prob.motifs.size());
    for (int i = 0; i < static_cast<int>(prob.motifs.size()); i++) {
        if (prob.motifs[static_cast<size_t>(i)].coverage_count > 0)
            order.push_back(i);
    }
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        const auto &ma = prob.motifs[static_cast<size_t>(a)];
        const auto &mb = prob.motifs[static_cast<size_t>(b)];
        if (ma.coverage_count != mb.coverage_count)
            return ma.coverage_count > mb.coverage_count;
        if (ma.added_vertices != mb.added_vertices)
            return ma.added_vertices < mb.added_vertices;
        return ma.id < mb.id;
    });

    // 2. Map conflict keys to integer IDs and perform exact dominance pruning:
    //    motif A dominates B iff coverage(A) contains coverage(B) bitwise, added(A) <= added(B), and keys(A) subset keys(B).
    std::unordered_map<std::string, int> key_to_id;
    std::vector<std::vector<int>> key_ids(order.size());
    for (size_t idx = 0; idx < order.size(); idx++) {
        const auto &m = prob.motifs[static_cast<size_t>(order[idx])];
        for (const auto &k : m.conflict_keys) {
            auto it = key_to_id.find(k);
            int kid = 0;
            if (it == key_to_id.end()) {
                kid = static_cast<int>(key_to_id.size());
                key_to_id.emplace(k, kid);
            } else {
                kid = it->second;
            }
            key_ids[idx].push_back(kid);
        }
        std::sort(key_ids[idx].begin(), key_ids[idx].end());
    }

    auto keys_subset = [](const std::vector<int> &a, const std::vector<int> &b) -> bool {
        if (a.size() > b.size())
            return false;
        size_t j = 0;
        for (int x : a) {
            while (j < b.size() && b[j] < x)
                j++;
            if (j >= b.size() || b[j] != x)
                return false;
        }
        return true;
    };

    std::vector<int> active;
    std::vector<std::vector<int>> active_keys;
    active.reserve(order.size());
    active_keys.reserve(order.size());
    for (size_t idx = 0; idx < order.size(); idx++) {
        const auto &mb = prob.motifs[static_cast<size_t>(order[idx])];
        bool dominated = false;
        for (size_t ai = 0; ai < active.size(); ai++) {
            const auto &ma = prob.motifs[static_cast<size_t>(active[ai])];
            if (ma.coverage_count < mb.coverage_count)
                break;
            if (ma.added_vertices <= mb.added_vertices && keys_subset(active_keys[ai], key_ids[idx])
                && is_superset(ma.coverage_mask.data(), mb.coverage_mask.data(), W64)) {
                dominated = true;
                break;
            }
        }
        if (!dominated) {
            active.push_back(order[idx]);
            active_keys.push_back(key_ids[idx]);
        }
    }

    const int P = static_cast<int>(active.size());
    res.n_motifs_active = P;
    if (P == 0) {
        res.elapsed_ms = static_cast<long long>(timer.seconds() * 1000.0);
        return res;
    }

    // 3. Build pairwise compatibility bitsets (compat[i][j] = 1 iff i and j share 0 conflict keys and i != j)
    const int PW = (P + 63) / 64;
    std::vector<std::vector<u64>> compat(static_cast<size_t>(P), std::vector<u64>(static_cast<size_t>(PW), ~0ULL));
    {
        const int rem = P & 63;
        const u64 tail_mask = (rem == 0) ? ~0ULL : ((1ULL << rem) - 1ULL);
        for (int i = 0; i < P; i++) {
            compat[static_cast<size_t>(i)][static_cast<size_t>(PW - 1)] &= tail_mask;
            compat[static_cast<size_t>(i)][static_cast<size_t>(i >> 6)] &= ~(1ULL << (i & 63));
        }
        std::vector<std::vector<int>> key_to_motifs(key_to_id.size());
        for (int i = 0; i < P; i++) {
            for (int kid : active_keys[static_cast<size_t>(i)]) {
                key_to_motifs[static_cast<size_t>(kid)].push_back(i);
            }
        }
        for (const auto &bucket : key_to_motifs) {
            if (bucket.size() < 2)
                continue;
            for (size_t a = 0; a < bucket.size(); a++) {
                const int i = bucket[a];
                for (size_t b = a + 1; b < bucket.size(); b++) {
                    const int j = bucket[b];
                    compat[static_cast<size_t>(i)][static_cast<size_t>(j >> 6)] &= ~(1ULL << (j & 63));
                    compat[static_cast<size_t>(j)][static_cast<size_t>(i >> 6)] &= ~(1ULL << (i & 63));
                }
            }
        }
    }

    // Build flat contiguous mask array + inverted cover list cover_by_word[w]
    std::vector<u64> flat_masks(static_cast<size_t>(P) * static_cast<size_t>(W64P), 0ULL);
    std::vector<int> coverage_counts(static_cast<size_t>(P), 0);
    std::vector<int> added(static_cast<size_t>(P), 0);
    std::vector<std::vector<int>> cover_by_word(static_cast<size_t>(W));
    for (int i = 0; i < P; i++) {
        const auto &m = prob.motifs[static_cast<size_t>(active[static_cast<size_t>(i)])];
        coverage_counts[static_cast<size_t>(i)] = m.coverage_count;
        added[static_cast<size_t>(i)] = m.added_vertices;
        std::copy(m.coverage_mask.begin(), m.coverage_mask.end(),
                  flat_masks.begin() + static_cast<size_t>(i) * static_cast<size_t>(W64P));
        for (int wi = 0; wi < W64; wi++) {
            u64 bits = m.coverage_mask[static_cast<size_t>(wi)];
            while (bits) {
                const int b = ctz64(bits);
                bits &= bits - 1;
                const int w = (wi << 6) + b;
                if (w < W)
                    cover_by_word[static_cast<size_t>(w)].push_back(i);
            }
        }
    }

    auto is_compat = [&](int a, int b) -> bool {
        return ((compat[static_cast<size_t>(a)][static_cast<size_t>(b >> 6)] >> (b & 63)) & 1ULL) != 0ULL;
    };

    // Bounded top-K collector ordered by (covered_count DESC, comb_size ASC, added_vertices ASC, motif_ids ASC)
    struct RawHit {
        std::vector<int> idxs;
        int covered = 0;
        int comb_size = 0;
        int added_v = 0;
    };

    auto hit_better = [&](const RawHit &a, const RawHit &b) -> bool {
        if (a.covered != b.covered)
            return a.covered > b.covered;
        if (a.comb_size != b.comb_size)
            return a.comb_size < b.comb_size;
        if (a.added_v != b.added_v)
            return a.added_v < b.added_v;
        return a.idxs < b.idxs;
    };
    std::vector<RawHit> best_hits;
    best_hits.reserve(static_cast<size_t>(res.top_k + 1));

    auto record_hit = [&](const std::vector<int> &picked, int covered, int added_v) {
        RawHit h;
        h.idxs = picked;
        std::sort(h.idxs.begin(), h.idxs.end());
        h.covered = covered;
        h.comb_size = static_cast<int>(h.idxs.size());
        h.added_v = added_v;
        for (const auto &ex : best_hits) {
            if (ex.idxs == h.idxs)
                return;
        }
        if (static_cast<int>(best_hits.size()) < res.top_k) {
            best_hits.push_back(std::move(h));
            std::sort(best_hits.begin(), best_hits.end(), hit_better);
        } else if (hit_better(h, best_hits.back())) {
            best_hits.back() = std::move(h);
            std::sort(best_hits.begin(), best_hits.end(), hit_better);
        }
    };

    auto min_topk_covered = [&]() -> int {
        return (static_cast<int>(best_hits.size()) >= res.top_k) ? best_hits.back().covered : 0;
    };

    // 4. Phase A: Exact 1-motif hits
    for (int i = 0; i < P; i++) {
        record_hit({i}, coverage_counts[static_cast<size_t>(i)], added[static_cast<size_t>(i)]);
    }

    // For a full cover, branch on compatible motifs covering the rarest remaining word.
    std::vector<u64> mask_stack(static_cast<size_t>(res.max_comb + 1) * static_cast<size_t>(W64P), 0ULL);
    std::vector<int> picked;
    picked.reserve(static_cast<size_t>(res.max_comb));
    std::vector<char> forbidden(static_cast<size_t>(P), 0);

    // Check if union of all motifs even covers all W words
    bool all_words_coverable = true;
    for (int w = 0; w < W; w++) {
        if (cover_by_word[static_cast<size_t>(w)].empty()) {
            all_words_coverable = false;
            break;
        }
    }

    std::uint64_t exact_nodes = 0;
    const std::uint64_t exact_node_cap = 16000ULL;
    const u64 last_word_mask = ((W & 63) == 0) ? ~0ULL : ((1ULL << (W & 63)) - 1ULL);

    auto is_full_cover_fast = [&](const u64 *a, const u64 *b) -> bool {
        for (int wi = 0; wi < W64 - 1; wi++) {
            if ((a[wi] | b[wi]) != ~0ULL)
                return false;
        }
        return ((a[W64 - 1] | b[W64 - 1]) & last_word_mask) == last_word_mask;
    };

    auto find_rarest_uncovered = [&](const u64 *cur_mask, int &best_w, int &best_cnt) -> bool {
        best_w = -1;
        best_cnt = P + 1;
        for (int wi = 0; wi < W64; wi++) {
            u64 uncov = ~cur_mask[wi];
            if (wi == W64 - 1)
                uncov &= last_word_mask;
            while (uncov) {
                const int b = ctz64(uncov);
                uncov &= uncov - 1;
                const int w = (wi << 6) + b;
                const int sz = static_cast<int>(cover_by_word[static_cast<size_t>(w)].size());
                if (sz < best_cnt) {
                    best_cnt = sz;
                    best_w = w;
                    if (best_cnt <= 2)
                        return true;
                }
            }
        }
        return best_w >= 0;
    };

    int min_added_v = 0;
    for (int i = 0; i < P; i++) {
        if (added[static_cast<size_t>(i)] < min_added_v)
            min_added_v = added[static_cast<size_t>(i)];
    }

    auto dfs_full_cover = [&](auto &&self, int depth, int target_size, int cur_added) -> void {
        if (exact_nodes >= exact_node_cap)
            return;
        exact_nodes++;
        const u64 *cur_m = mask_stack.data() + static_cast<size_t>(depth) * static_cast<size_t>(W64P);
        int w_rare = -1, w_cnt = 0;
        if (!find_rarest_uncovered(cur_m, w_rare, w_cnt)) {
            record_hit(picked, W, cur_added);
            return;
        }
        if (depth >= target_size)
            return;
        // Prune if top-K is already full of full covers with strictly smaller size or better added_v
        if (static_cast<int>(best_hits.size()) >= res.top_k && best_hits.back().covered == W) {
            if (target_size > best_hits.back().comb_size)
                return;
            const int rem_slots = target_size - depth;
            if (target_size == best_hits.back().comb_size
                && cur_added + rem_slots * min_added_v > best_hits.back().added_v) {
                return;
            }
        }
        const auto &cands = cover_by_word[static_cast<size_t>(w_rare)];
        if (depth + 1 == target_size) {
            // Fast leaf check: 1-instruction early exit on first uncovered 64-bit word.
            for (int idx : cands) {
                if (forbidden[static_cast<size_t>(idx)])
                    continue;
                if (!is_full_cover_fast(cur_m,
                                        flat_masks.data() + static_cast<size_t>(idx) * static_cast<size_t>(W64P))) {
                    continue;
                }
                bool ok = true;
                for (int p : picked) {
                    if (!is_compat(p, idx)) {
                        ok = false;
                        break;
                    }
                }
                if (!ok)
                    continue;
                picked.push_back(idx);
                record_hit(picked, W, cur_added + added[static_cast<size_t>(idx)]);
                picked.pop_back();
            }
            return;
        }
        u64 *next_m = mask_stack.data() + static_cast<size_t>(depth + 1) * static_cast<size_t>(W64P);
        // Filter for compatibility and !forbidden BEFORE capping at 64, and mark tried siblings
        // forbidden so k! permutations are never re-explored.
        std::vector<int> local_tried;
        local_tried.reserve(64);
        size_t compat_tried = 0;
        for (int idx : cands) {
            if (exact_nodes >= exact_node_cap || compat_tried >= 64)
                break;
            if (forbidden[static_cast<size_t>(idx)])
                continue;
            bool ok = true;
            for (int p : picked) {
                if (!is_compat(p, idx)) {
                    ok = false;
                    break;
                }
            }
            if (!ok)
                continue;
            compat_tried++;
            forbidden[static_cast<size_t>(idx)] = 1;
            local_tried.push_back(idx);
            const int nk = or_and_popc(cur_m, flat_masks.data() + static_cast<size_t>(idx) * static_cast<size_t>(W64P),
                                       next_m, W64, W64P, force_scalar);
            picked.push_back(idx);
            if (nk == W) {
                record_hit(picked, W, cur_added + added[static_cast<size_t>(idx)]);
            } else {
                self(self, depth + 1, target_size, cur_added + added[static_cast<size_t>(idx)]);
            }
            picked.pop_back();
        }
        for (int idx : local_tried)
            forbidden[static_cast<size_t>(idx)] = 0;
    };

    if (all_words_coverable && res.max_comb >= 2) {
        // Iterative deepening on target_size = 2..max_comb so smallest full covers are found first.
        for (int sz = 2; sz <= res.max_comb; sz++) {
            if (static_cast<int>(best_hits.size()) >= res.top_k && best_hits.back().covered == W
                && best_hits.back().comb_size < sz) {
                break;
            }
            if (!best_hits.empty() && best_hits[0].covered == W && best_hits[0].comb_size < sz) {
                // Already found full covers of strictly smaller size; cap extra search tightly
                if (exact_nodes >= 2000ULL)
                    break;
            }
            std::fill(mask_stack.begin(), mask_stack.begin() + static_cast<size_t>(W64P), 0ULL);
            picked.clear();
            dfs_full_cover(dfs_full_cover, 0, sz, 0);
        }
    }

    // Without a full cover, use a bounded search for high-coverage combinations.
    const bool have_full_cover = (!best_hits.empty() && best_hits[0].covered == W);
    const bool need_partial =
        (!have_full_cover) && (static_cast<int>(best_hits.size()) < res.top_k || best_hits.back().covered < W);
    if (need_partial && res.max_comb >= 2) {
        const int beam_p = std::min(P, 64);
        std::vector<u64> tmp_m(static_cast<size_t>(W64P), 0ULL);
        // Exact pairs among top beam_p motifs
        for (int i = 0; i < beam_p; i++) {
            const u64 *mi = flat_masks.data() + static_cast<size_t>(i) * static_cast<size_t>(W64P);
            const int ki = coverage_counts[static_cast<size_t>(i)];
            const int ai = added[static_cast<size_t>(i)];
            for (int j = i + 1; j < P; j++) {
                if (ki + coverage_counts[static_cast<size_t>(j)] < min_topk_covered())
                    break;
                if (!is_compat(i, j))
                    continue;
                const int nk = or_and_popc(mi, flat_masks.data() + static_cast<size_t>(j) * static_cast<size_t>(W64P),
                                           tmp_m.data(), W64, W64P, force_scalar);
                if (nk >= min_topk_covered()) {
                    record_hit({i, j}, nk, ai + added[static_cast<size_t>(j)]);
                }
            }
        }
        // Greedy-seeded beam expansion for sizes 3..max_comb from top-K seeds
        if (res.max_comb >= 3) {
            std::vector<RawHit> frontier = best_hits;
            for (int sz = 3; sz <= res.max_comb; sz++) {
                std::vector<RawHit> next_frontier;
                const size_t lim = std::min<size_t>(frontier.size(), 48);
                for (size_t fi = 0; fi < lim; fi++) {
                    const auto &base = frontier[fi];
                    if (base.covered == W || base.comb_size >= sz)
                        continue;
                    std::fill(tmp_m.begin(), tmp_m.end(), 0ULL);
                    for (int idx : base.idxs) {
                        or_and_popc(tmp_m.data(),
                                    flat_masks.data() + static_cast<size_t>(idx) * static_cast<size_t>(W64P),
                                    tmp_m.data(), W64, W64P, force_scalar);
                    }
                    std::vector<u64> cand_m(static_cast<size_t>(W64P), 0ULL);
                    int best_local_k = base.covered;
                    std::vector<std::pair<int, int>> top_ext;
                    for (int j = 0; j < P; j++) {
                        if (base.covered + coverage_counts[static_cast<size_t>(j)] <= best_local_k
                            && base.covered + coverage_counts[static_cast<size_t>(j)] < min_topk_covered())
                            break;
                        bool ok = true;
                        for (int idx : base.idxs) {
                            if (idx == j || !is_compat(idx, j)) {
                                ok = false;
                                break;
                            }
                        }
                        if (!ok)
                            continue;
                        const int nk = or_and_popc(
                            tmp_m.data(), flat_masks.data() + static_cast<size_t>(j) * static_cast<size_t>(W64P),
                            cand_m.data(), W64, W64P, force_scalar);
                        if (nk > base.covered) {
                            if (nk > best_local_k)
                                best_local_k = nk;
                            top_ext.emplace_back(nk, j);
                        }
                    }
                    std::sort(top_ext.begin(), top_ext.end(), [](const auto &a, const auto &b) {
                        return a.first != b.first ? a.first > b.first : a.second < b.second;
                    });
                    const size_t keep = std::min<size_t>(top_ext.size(), 8);
                    for (size_t ei = 0; ei < keep; ei++) {
                        const int j = top_ext[ei].second;
                        const int nk = top_ext[ei].first;
                        std::vector<int> nxt = base.idxs;
                        nxt.push_back(j);
                        const int na = base.added_v + added[static_cast<size_t>(j)];
                        record_hit(nxt, nk, na);
                        RawHit nh;
                        std::sort(nxt.begin(), nxt.end());
                        nh.idxs = std::move(nxt);
                        nh.covered = nk;
                        nh.comb_size = static_cast<int>(nh.idxs.size());
                        nh.added_v = na;
                        next_frontier.push_back(std::move(nh));
                    }
                }
                std::sort(next_frontier.begin(), next_frontier.end(), hit_better);
                if (next_frontier.size() > 64)
                    next_frontier.resize(64);
                frontier = std::move(next_frontier);
                if (frontier.empty())
                    break;
            }
        }
    }

    // 7. Convert top-K hits to output structs
    res.hits.reserve(best_hits.size());
    for (const auto &h : best_hits) {
        HitsetCombo c;
        c.comb_size = h.comb_size;
        c.covered_count = h.covered;
        c.n_words = W;
        c.full_cover = (h.covered == W);
        c.added_vertices = h.added_v;
        if (c.full_cover)
            res.full_cover_count++;
        for (int idx : h.idxs) {
            c.motif_ids.push_back(prob.motifs[static_cast<size_t>(active[static_cast<size_t>(idx)])].id);
        }
        res.hits.push_back(std::move(c));
    }
    res.elapsed_ms = static_cast<long long>(timer.seconds() * 1000.0);
    return res;
}

void format_hitset_result_json(const HitsetResult &res, std::string &out) {
    std::ostringstream ss;
    ss << "{\n";
    ss << "  \"version\": \"8.2.1\",\n";
    ss << "  \"backend\": \"" << json_escape(res.backend) << "\",\n";
    ss << "  \"n_words\": " << res.n_words << ",\n";
    ss << "  \"n_motifs_in\": " << res.n_motifs_in << ",\n";
    ss << "  \"n_motifs_active\": " << res.n_motifs_active << ",\n";
    ss << "  \"max_comb\": " << res.max_comb << ",\n";
    ss << "  \"top_k\": " << res.top_k << ",\n";
    ss << "  \"full_kill_count\": " << res.full_cover_count << ",\n";
    ss << "  \"elapsed_ms\": " << res.elapsed_ms << ",\n";
    ss << "  \"hits\": [\n";
    for (size_t i = 0; i < res.hits.size(); i++) {
        const auto &h = res.hits[i];
        ss << "    {\"motif_ids\": [";
        for (size_t j = 0; j < h.motif_ids.size(); j++) {
            if (j)
                ss << ", ";
            ss << "\"" << json_escape(h.motif_ids[j]) << "\"";
        }
        ss << "], \"comb_size\": " << h.comb_size << ", \"killed_count\": " << h.covered_count
           << ", \"n_words\": " << h.n_words << ", \"full_kill\": " << (h.full_cover ? "true" : "false")
           << ", \"added_vertices\": " << h.added_vertices << "}";
        if (i + 1 < res.hits.size())
            ss << ",";
        ss << "\n";
    }
    ss << "  ]\n";
    ss << "}\n";
    out = ss.str();
}

} // namespace sc
