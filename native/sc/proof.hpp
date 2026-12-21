// CNF encoding, streaming LRAT writer with eager deletion tracking, local prover, strict LRAT checker.
#pragma once

#include "common.hpp"
#include "graph.hpp"

#include <cstdio>
#include <string>
#include <unordered_set>
#include <vector>

namespace sc {

// Clause ids of the base CNF (1-based, fixed order):
//   ALO(v)                     v = 0..n-1
//   AMO(v, c1 < c2)            per vertex, pairs in lexicographic order
//   EDGE(e, c)                 per file edge, per colour
//   PIN(i)                     unit clauses (--lits, --assume, then solver clique pins)
struct BaseCnf {
    int n = 0, k = 0;
    long long m_edges = 0;
    int pairs = 0;               // k(k-1)/2
    std::vector<int> pair_index; // k*k -> index
    std::vector<int> pins;       // DIMACS literals of unit clauses

    void init(int n_, int k_, long long m_) {
        n = n_;
        k = k_;
        m_edges = m_;
        pairs = k * (k - 1) / 2;
        pair_index.assign(static_cast<size_t>(k * k), -1);
        int idx = 0;
        for (int a = 0; a < k; a++)
            for (int b = a + 1; b < k; b++) {
                pair_index[static_cast<size_t>(a * k + b)] = idx;
                pair_index[static_cast<size_t>(b * k + a)] = idx;
                idx++;
            }
    }

    i64 alo(int v) const {
        return 1 + v;
    }

    i64 amo(int v, int c1, int c2) const {
        return static_cast<i64>(n) + 1 + static_cast<i64>(v) * pairs + pair_index[static_cast<size_t>(c1 * k + c2)];
    }

    i64 edge(int e, int c) const {
        return static_cast<i64>(n) + static_cast<i64>(n) * pairs + 1 + static_cast<i64>(e) * k + c;
    }

    i64 pin(int i) const {
        return static_cast<i64>(n) + static_cast<i64>(n) * pairs + m_edges * k + 1 + i;
    }

    i64 total() const {
        return static_cast<i64>(n) + static_cast<i64>(n) * pairs + m_edges * k + static_cast<i64>(pins.size());
    }
};

bool write_cnf(const std::string &path, const Graph &g, const BaseCnf &cnf, std::string &err);

// Buffered LRAT writer with deduplicated eager deletion tracking.
class LratWriter {
  public:
    LratWriter() = default;
    ~LratWriter();
    LratWriter(const LratWriter &) = delete;
    LratWriter &operator=(const LratWriter &) = delete;
    bool open(const std::string &path, i64 first_free_id);

    bool is_open() const {
        return f_ != nullptr;
    }

    i64 add(const std::vector<int> &lits, const std::vector<i64> &hints);
    void del(const std::vector<i64> &ids);
    void flush();
    bool close();

    bool io_failed() const {
        return io_failed_;
    }

    i64 last_id() const {
        return next_ - 1;
    }

    i64 lemmas() const {
        return lemmas_;
    }

    i64 dels() const {
        return dels_;
    }

  private:
    void put_i64(i64 x);

    void put_char(char c) {
        if (buf_.size() + 1 > kCap)
            flush();
        buf_.push_back(c);
    }

    static constexpr size_t kCap = 1 << 20;
    std::FILE *f_ = nullptr;
    bool io_failed_ = false;
    std::string buf_;
    i64 first_free_ = 1;
    i64 next_ = 1;
    i64 lemmas_ = 0;
    i64 dels_ = 0;
    std::vector<std::uint8_t> deleted_dyn_;
    std::unordered_set<i64> deleted_base_;
};

class LocalProver {
  public:
    LocalProver(const Graph &g, const BaseCnf &cnf, LratWriter &w) : g_(g), cnf_(cnf), w_(w) {}

    i64 prove(const std::vector<int> &clause, const std::vector<int> &verts);

  private:
    struct LC {
        std::vector<int> lits;
        i64 id;
    };

    bool up_trace(const std::vector<LC> &cls, const std::vector<int> &assume, std::vector<i64> &hints, int &split_var);
    i64 prove_rec(const std::vector<LC> &cls, const std::vector<int> &clause, int depth);
    const Graph &g_;
    const BaseCnf &cnf_;
    LratWriter &w_;
};

bool lrat_check(const std::string &cnf_path, const std::string &lrat_path, bool need_empty, std::string &msg);

} // namespace sc
