// CNF / LRAT output, local lemma prover, strict LRAT checker.
#include "proof.hpp"

#include <algorithm>
#include <fstream>
#include <sstream>

namespace sc {

bool write_cnf(const std::string &path, const Graph &g, const BaseCnf &cnf, std::string &err) {
    std::FILE *f = std::fopen(path.c_str(), "wb");
    if (!f) {
        err = "cannot write " + path;
        return false;
    }
    const int n = cnf.n, k = cnf.k;
    std::string out;
    out.reserve(1 << 20);
    bool io_failed = false;
    auto flush = [&]() {
        if (!out.empty()) {
            const size_t nw = std::fwrite(out.data(), 1, out.size(), f);
            io_failed |= (nw != out.size()) || (std::ferror(f) != 0);
            out.clear();
        }
    };
    out += "c SpecColor-v8 graph colouring CNF: var(v,c) = v*k + c + 1\n";
    out += "c n=" + std::to_string(n) + " k=" + std::to_string(k) + " m=" + std::to_string(g.edges.size())
           + " pins=" + std::to_string(cnf.pins.size()) + "\n";
    out += "p cnf " + std::to_string(static_cast<long long>(n) * k) + " " + std::to_string(cnf.total()) + "\n";
    for (int v = 0; v < n; v++) {
        for (int c = 0; c < k; c++) {
            out += std::to_string(v * k + c + 1);
            out += ' ';
        }
        out += "0\n";
        if (out.size() > (1 << 19))
            flush();
    }
    for (int v = 0; v < n; v++) {
        for (int a = 0; a < k; a++)
            for (int b = a + 1; b < k; b++) {
                out += std::to_string(-(v * k + a + 1)) + " " + std::to_string(-(v * k + b + 1)) + " 0\n";
            }
        if (out.size() > (1 << 19))
            flush();
    }
    for (const auto &[a, b] : g.edges) {
        for (int c = 0; c < k; c++)
            out += std::to_string(-(a * k + c + 1)) + " " + std::to_string(-(b * k + c + 1)) + " 0\n";
        if (out.size() > (1 << 19))
            flush();
    }
    for (int lit : cnf.pins)
        out += std::to_string(lit) + " 0\n";
    flush();
    const bool stream_err = std::ferror(f) != 0;
    const int close_rc = std::fclose(f);
    const bool ok = !io_failed && !stream_err && close_rc == 0;
    if (!ok)
        err = "error writing " + path;
    return ok;
}

// ------------------------------------------------------------------------------------------------
LratWriter::~LratWriter() {
    close();
}

bool LratWriter::open(const std::string &path, i64 first_free_id) {
    if (f_)
        return false;
    buf_.clear();
    io_failed_ = false;
    f_ = std::fopen(path.c_str(), "wb");
    first_free_ = first_free_id;
    next_ = first_free_id;
    lemmas_ = 0;
    dels_ = 0;
    deleted_dyn_.clear();
    deleted_base_.clear();
    buf_.reserve(kCap + 64);
    if (!f_)
        io_failed_ = true;
    return f_ != nullptr;
}

void LratWriter::put_i64(i64 x) {
    char tmp[24];
    int len = 0;
    const bool neg = x < 0;
    unsigned long long u = neg ? static_cast<unsigned long long>(-x) : static_cast<unsigned long long>(x);
    do {
        tmp[len++] = static_cast<char>('0' + u % 10);
        u /= 10;
    } while (u);
    if (buf_.size() + 26 > kCap)
        flush();
    if (neg)
        buf_.push_back('-');
    while (len)
        buf_.push_back(tmp[--len]);
}

i64 LratWriter::add(const std::vector<int> &lits, const std::vector<i64> &hints) {
    const i64 id = next_++;
    lemmas_++;
    deleted_dyn_.push_back(0);
    if (!f_)
        return id;
    put_i64(id);
    for (int l : lits) {
        put_char(' ');
        put_i64(dimacs(l));
    }
    put_char(' ');
    put_char('0');
    for (i64 h : hints) {
        put_char(' ');
        put_i64(h);
    }
    put_char(' ');
    put_char('0');
    put_char('\n');
    return id;
}

void LratWriter::del(const std::vector<i64> &ids) {
    if (!f_ || ids.empty())
        return;
    std::vector<i64> fresh;
    fresh.reserve(ids.size());
    for (i64 h : ids) {
        if (h <= 0 || h >= next_)
            continue;
        if (h >= first_free_) {
            const size_t idx = static_cast<size_t>(h - first_free_);
            if (idx >= deleted_dyn_.size() || deleted_dyn_[idx])
                continue;
            deleted_dyn_[idx] = 1;
            fresh.push_back(h);
        } else {
            if (deleted_base_.insert(h).second)
                fresh.push_back(h);
        }
    }
    if (fresh.empty())
        return;
    put_i64(next_ - 1);
    put_char(' ');
    put_char('d');
    for (i64 h : fresh) {
        put_char(' ');
        put_i64(h);
        dels_++;
    }
    put_char(' ');
    put_char('0');
    put_char('\n');
}

void LratWriter::flush() {
    if (!f_ || buf_.empty())
        return;
    const size_t n = std::fwrite(buf_.data(), 1, buf_.size(), f_);
    io_failed_ |= (n != buf_.size()) || (std::ferror(f_) != 0);
    buf_.clear();
}

bool LratWriter::close() {
    if (f_) {
        flush();
        const bool stream_failed = std::ferror(f_) != 0;
        const int close_rc = std::fclose(f_);
        f_ = nullptr;
        io_failed_ |= stream_failed || (close_rc != 0);
    }
    return !io_failed_;
}

// ------------------------------------------------------------------------------------------------
namespace {
struct LocalAssign {
    std::vector<std::pair<int, signed char>> vals;

    int value(int lit) const {
        const int var = litvar(lit);
        for (const auto &[v, s] : vals)
            if (v == var)
                return litneg(lit) ? -s : s;
        return 0;
    }

    void set(int lit) {
        vals.push_back({litvar(lit), static_cast<signed char>(litneg(lit) ? -1 : 1)});
    }
};
} // namespace

bool LocalProver::up_trace(const std::vector<LC> &cls, const std::vector<int> &assume, std::vector<i64> &hints,
                           int &split_var) {
    LocalAssign a;
    for (int l : assume) {
        const int v = a.value(l);
        if (v == 0)
            a.set(l);
    }
    std::vector<std::pair<int, int>> rec;
    int conflict = -1;
    std::vector<char> used(cls.size(), 0);
    bool changed = true;
    while (changed && conflict < 0) {
        changed = false;
        for (size_t i = 0; i < cls.size() && conflict < 0; i++) {
            if (used[i])
                continue;
            int unassigned = 0, last = -1;
            bool sat = false;
            for (int l : cls[i].lits) {
                const int v = a.value(l);
                if (v > 0) {
                    sat = true;
                    break;
                }
                if (v == 0) {
                    unassigned++;
                    last = l;
                }
            }
            if (sat)
                continue;
            if (unassigned == 0) {
                conflict = static_cast<int>(i);
            } else if (unassigned == 1) {
                a.set(last);
                used[i] = 1;
                rec.push_back({static_cast<int>(i), last});
                changed = true;
            }
        }
    }
    if (conflict < 0) {
        split_var = -1;
        size_t best = 1000;
        for (const auto &c : cls) {
            int open = 0, first = -1;
            bool sat = false;
            for (int l : c.lits) {
                const int v = a.value(l);
                if (v > 0)
                    sat = true;
                if (v == 0) {
                    open++;
                    if (first < 0)
                        first = l;
                }
            }
            if (!sat && open >= 2 && static_cast<size_t>(open) < best) {
                best = static_cast<size_t>(open);
                split_var = litvar(first);
            }
        }
        return false;
    }
    std::vector<int> needed_vars;
    auto need = [&](int var) {
        if (std::find(needed_vars.begin(), needed_vars.end(), var) == needed_vars.end())
            needed_vars.push_back(var);
    };
    for (int l : cls[static_cast<size_t>(conflict)].lits)
        need(litvar(l));
    std::vector<char> keep(rec.size(), 0);
    for (size_t r = rec.size(); r-- > 0;) {
        const int var = litvar(rec[r].second);
        if (std::find(needed_vars.begin(), needed_vars.end(), var) == needed_vars.end())
            continue;
        keep[r] = 1;
        for (int l : cls[static_cast<size_t>(rec[r].first)].lits)
            need(litvar(l));
    }
    hints.clear();
    for (size_t r = 0; r < rec.size(); r++)
        if (keep[r])
            hints.push_back(cls[static_cast<size_t>(rec[r].first)].id);
    hints.push_back(cls[static_cast<size_t>(conflict)].id);
    return true;
}

i64 LocalProver::prove_rec(const std::vector<LC> &cls, const std::vector<int> &clause, int depth) {
    std::vector<int> assume;
    for (int l : clause)
        assume.push_back(l ^ 1);
    std::vector<i64> hints;
    int split = -1;
    if (up_trace(cls, assume, hints, split))
        return w_.add(clause, hints);
    if (depth <= 0 || split < 0)
        return 0;
    std::vector<int> c1(clause), c2(clause);
    c1.push_back(mklit(split, false));
    c2.push_back(mklit(split, true));
    const i64 id1 = prove_rec(cls, c1, depth - 1);
    if (id1 == 0)
        return 0;
    const i64 id2 = prove_rec(cls, c2, depth - 1);
    if (id2 == 0) {
        w_.del({id1});
        return 0;
    }
    const i64 id = w_.add(clause, {id1, id2});
    w_.del({id1, id2});
    return id;
}

i64 LocalProver::prove(const std::vector<int> &clause, const std::vector<int> &verts) {
    const int k = cnf_.k;
    std::vector<LC> cls;
    for (int t : verts) {
        LC alo;
        for (int c = 0; c < k; c++)
            alo.lits.push_back(mklit(t * k + c, false));
        alo.id = cnf_.alo(t);
        cls.push_back(alo);
        for (int a = 0; a < k; a++)
            for (int b = a + 1; b < k; b++)
                cls.push_back({{mklit(t * k + a, true), mklit(t * k + b, true)}, cnf_.amo(t, a, b)});
    }
    for (size_t i = 0; i < verts.size(); i++)
        for (size_t j = i + 1; j < verts.size(); j++) {
            const int e = g_.edge_index(verts[i], verts[j]);
            if (e < 0)
                continue;
            for (int c = 0; c < k; c++)
                cls.push_back({{mklit(verts[i] * k + c, true), mklit(verts[j] * k + c, true)}, cnf_.edge(e, c)});
        }
    return prove_rec(cls, clause, 3);
}

// ------------------------------------------------------------------------------------------------
namespace {
struct Reader {
    std::string data;
    size_t pos = 0;

    bool load(const std::string &path) {
        std::ifstream in(path, std::ios::binary);
        if (!in)
            return false;
        std::ostringstream ss;
        ss << in.rdbuf();
        data = ss.str();
        return true;
    }

    void skip_ws() {
        while (pos < data.size()) {
            const char c = data[pos];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                pos++;
            } else if (c == 'c' && (pos == 0 || data[pos - 1] == '\n')) {
                while (pos < data.size() && data[pos] != '\n')
                    pos++;
            } else {
                break;
            }
        }
    }

    bool eof() {
        skip_ws();
        return pos >= data.size();
    }

    char peek() {
        skip_ws();
        return pos < data.size() ? data[pos] : '\0';
    }

    bool next_int(long long &x) {
        skip_ws();
        if (pos >= data.size())
            return false;
        bool neg = false;
        if (data[pos] == '-') {
            neg = true;
            pos++;
        }
        if (pos >= data.size() || data[pos] < '0' || data[pos] > '9')
            return false;
        long long v = 0;
        while (pos < data.size() && data[pos] >= '0' && data[pos] <= '9')
            v = v * 10 + (data[pos++] - '0');
        x = neg ? -v : v;
        return true;
    }
};
} // namespace

bool lrat_check(const std::string &cnf_path, const std::string &lrat_path, bool need_empty, std::string &msg) {
    Reader rc;
    if (!rc.load(cnf_path)) {
        msg = "cannot read " + cnf_path;
        return false;
    }
    long long nvars = 0, ncls = 0;
    {
        rc.skip_ws();
        if (rc.data.compare(rc.pos, 5, "p cnf") != 0) {
            msg = "missing p cnf header";
            return false;
        }
        rc.pos += 5;
        if (!rc.next_int(nvars) || !rc.next_int(ncls)) {
            msg = "bad header";
            return false;
        }
    }
    std::vector<std::vector<int>> clauses(static_cast<size_t>(ncls) + 1);
    std::vector<char> alive(static_cast<size_t>(ncls) + 1, 0);
    for (long long i = 1; i <= ncls; i++) {
        long long x;
        while (true) {
            if (!rc.next_int(x)) {
                msg = "truncated CNF";
                return false;
            }
            if (x == 0)
                break;
            if (x < -nvars || x > nvars) {
                msg = "CNF literal out of range";
                return false;
            }
            clauses[static_cast<size_t>(i)].push_back(static_cast<int>(x));
        }
        alive[static_cast<size_t>(i)] = 1;
    }
    Reader rl;
    if (!rl.load(lrat_path)) {
        msg = "cannot read " + lrat_path;
        return false;
    }
    std::vector<signed char> val(static_cast<size_t>(nvars) + 1, 0);
    std::vector<int> touched;
    auto litval = [&](int l) -> int {
        return l > 0 ? val[static_cast<size_t>(l)] : -val[static_cast<size_t>(-l)];
    };
    auto setlit = [&](int l) {
        if (l > 0)
            val[static_cast<size_t>(l)] = 1;
        else
            val[static_cast<size_t>(-l)] = -1;
        touched.push_back(l > 0 ? l : -l);
    };
    long long last_id = ncls, added = 0, deleted = 0;
    bool empty = false;
    std::vector<int> lits;
    while (!rl.eof()) {
        long long id;
        if (!rl.next_int(id)) {
            msg = "bad LRAT token near byte " + std::to_string(rl.pos);
            return false;
        }
        if (rl.peek() == 'd') {
            rl.pos++;
            long long x;
            while (true) {
                if (!rl.next_int(x)) {
                    msg = "truncated deletion";
                    return false;
                }
                if (x == 0)
                    break;
                if (x <= 0 || x >= static_cast<long long>(alive.size()) || !alive[static_cast<size_t>(x)]) {
                    msg = "deletion of unknown clause " + std::to_string(x);
                    return false;
                }
                alive[static_cast<size_t>(x)] = 0;
                std::vector<int>().swap(clauses[static_cast<size_t>(x)]);
                deleted++;
            }
            continue;
        }
        if (id <= last_id) {
            msg = "clause id " + std::to_string(id) + " not increasing";
            return false;
        }
        lits.clear();
        long long x;
        while (true) {
            if (!rl.next_int(x)) {
                msg = "truncated clause " + std::to_string(id);
                return false;
            }
            if (x == 0)
                break;
            if (x < -nvars || x > nvars) {
                msg = "literal out of range in clause " + std::to_string(id);
                return false;
            }
            lits.push_back(static_cast<int>(x));
        }
        touched.clear();
        bool taut = false;
        for (int l : lits) {
            const int v = litval(l);
            if (v < 0)
                continue;
            if (v > 0) {
                taut = true;
                continue;
            }
            setlit(-l);
        }
        bool conflict = taut;
        while (true) {
            if (!rl.next_int(x)) {
                msg = "truncated hints in clause " + std::to_string(id);
                return false;
            }
            if (x == 0)
                break;
            if (conflict)
                continue;
            if (x < 0) {
                msg = "RAT hints are not supported (clause " + std::to_string(id) + ")";
                return false;
            }
            if (x >= static_cast<long long>(alive.size()) || !alive[static_cast<size_t>(x)]) {
                msg = "clause " + std::to_string(id) + ": hint " + std::to_string(x) + " is not an active clause";
                return false;
            }
            int open = 0, last = 0;
            bool sat = false;
            for (int l : clauses[static_cast<size_t>(x)]) {
                const int v = litval(l);
                if (v > 0)
                    sat = true;
                else if (v == 0) {
                    open++;
                    last = l;
                }
            }
            if (sat) {
                msg = "clause " + std::to_string(id) + ": hint " + std::to_string(x) + " is satisfied";
                return false;
            }
            if (open == 0) {
                conflict = true;
            } else if (open == 1) {
                setlit(last);
            } else {
                msg = "clause " + std::to_string(id) + ": hint " + std::to_string(x) + " is not unit";
                return false;
            }
        }
        for (int v : touched)
            val[static_cast<size_t>(v)] = 0;
        if (!conflict) {
            msg = "clause " + std::to_string(id) + ": hints do not reach a conflict";
            return false;
        }
        if (static_cast<long long>(clauses.size()) <= id) {
            clauses.resize(static_cast<size_t>(id) + 1);
            alive.resize(static_cast<size_t>(id) + 1, 0);
        }
        clauses[static_cast<size_t>(id)] = lits;
        alive[static_cast<size_t>(id)] = 1;
        last_id = id;
        added++;
        if (lits.empty()) {
            empty = true;
            break;
        }
    }
    msg = "lemmas=" + std::to_string(added) + " deletions=" + std::to_string(deleted)
          + (empty ? " empty-clause" : " no-empty-clause");
    if (need_empty && !empty) {
        msg = "proof does not derive the empty clause (" + msg + ")";
        return false;
    }
    return true;
}

} // namespace sc
