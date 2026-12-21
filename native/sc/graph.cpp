// Graph input, structure, cliques, and automorphisms.
#include "graph.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <numeric>
#include <sstream>

namespace sc {

bool Graph::adjacent(int u, int v) const {
    if (u < 0 || v < 0 || u >= n || v >= n)
        return false;
    if (dense)
        return ((adj(u)[v >> 6] >> (v & 63)) & 1ULL) != 0;
    return edge_index(u, v) >= 0;
}

int Graph::edge_index(int u, int v) const {
    if (u < 0 || v < 0 || u >= n || v >= n)
        return -1;
    const int *b = nbr.data() + off[u], *e = nbr.data() + off[u + 1];
    const int *p = std::lower_bound(b, e, v);
    if (p != e && *p == v)
        return nbr_edge[static_cast<size_t>(p - nbr.data())];
    return -1;
}

bool read_edges(const std::string &path, Graph &g, std::string &err) {
    std::ifstream in(path);
    if (!in) {
        err = "cannot read " + path;
        return false;
    }
    g = Graph{};
    std::string line;
    long line_no = 0;
    while (std::getline(in, line)) {
        line_no++;
        const size_t first = line.find_first_not_of(" \t\r");
        if (first == std::string::npos || line[first] == '#' || line[first] == 'c' || line[first] == 'p')
            continue;
        std::istringstream fields(line);
        long long a, b;
        if (!(fields >> a >> b)) {
            err = path + " line " + std::to_string(line_no) + " is not an edge: " + line;
            return false;
        }
        std::string extra;
        if (fields >> extra && extra[0] != '#') {
            err = path + " line " + std::to_string(line_no) + " has a trailing token: " + line;
            return false;
        }
        if (a < 0 || b < 0 || a >= (1LL << 26) || b >= (1LL << 26) || a == b) {
            err = "bad edge " + std::to_string(a) + " " + std::to_string(b) + " (vertices must be 0.. and different)";
            return false;
        }
        g.edges.push_back({static_cast<int>(a), static_cast<int>(b)});
        g.n = std::max(g.n, static_cast<int>(std::max(a, b)) + 1);
    }
    if (in.bad() || !in.eof()) {
        err = "error reading " + path;
        return false;
    }
    return true;
}

void build_graph(Graph &g, size_t diamond_cap) {
    const int n = g.n;
    std::vector<std::vector<std::pair<int, int>>> lists(static_cast<size_t>(n));
    for (size_t e = 0; e < g.edges.size(); e++) {
        const auto [a, b] = g.edges[e];
        lists[static_cast<size_t>(a)].push_back({b, static_cast<int>(e)});
        lists[static_cast<size_t>(b)].push_back({a, static_cast<int>(e)});
    }
    g.off.assign(static_cast<size_t>(n) + 1, 0);
    g.nbr.clear();
    g.nbr_edge.clear();
    g.deg.assign(static_cast<size_t>(n), 0);
    for (int v = 0; v < n; v++) {
        auto &L = lists[static_cast<size_t>(v)];
        std::sort(L.begin(), L.end());
        int last = -1;
        for (const auto &[w, e] : L) {
            if (w == last)
                continue;
            last = w;
            g.nbr.push_back(w);
            g.nbr_edge.push_back(e);
        }
        g.off[static_cast<size_t>(v) + 1] = static_cast<int>(g.nbr.size());
        g.deg[static_cast<size_t>(v)] = g.off[static_cast<size_t>(v) + 1] - g.off[static_cast<size_t>(v)];
    }
    g.W = padded_words(std::max(n, 1));
    g.dense = n <= kDenseLimit;
    g.adjbits.clear();
    if (g.dense) {
        g.adjbits.assign(static_cast<size_t>(n) * static_cast<size_t>(g.W), 0);
        for (int v = 0; v < n; v++)
            for (int i = g.off[v]; i < g.off[v + 1]; i++) {
                const int w = g.nbr[static_cast<size_t>(i)];
                g.adjbits[static_cast<size_t>(v) * g.W + (w >> 6)] |= 1ULL << (w & 63);
            }
    }

    g.diamonds.clear();
    g.triangles = 0;
    g.tri_deg.assign(static_cast<size_t>(n), 0);
    std::vector<int> common;
    for (int a = 0; a < n; a++) {
        for (int i = g.off[a]; i < g.off[a + 1]; i++) {
            const int b = g.nbr[static_cast<size_t>(i)];
            if (b <= a)
                continue;
            common.clear();
            std::set_intersection(g.nbr.begin() + g.off[a], g.nbr.begin() + g.off[a + 1], g.nbr.begin() + g.off[b],
                                  g.nbr.begin() + g.off[b + 1], std::back_inserter(common));
            for (int x : common)
                if (x > b) {
                    g.triangles++;
                    g.tri_deg[static_cast<size_t>(a)]++;
                    g.tri_deg[static_cast<size_t>(b)]++;
                    g.tri_deg[static_cast<size_t>(x)]++;
                }
            for (size_t p = 0; p < common.size(); p++)
                for (size_t q = p + 1; q < common.size(); q++) {
                    if (g.diamonds.size() >= diamond_cap)
                        break;
                    if (!g.adjacent(common[p], common[q]))
                        g.diamonds.push_back({a, b, common[p], common[q]});
                }
        }
    }
    std::vector<int> cnt(static_cast<size_t>(n) + 1, 0);
    for (const auto &d : g.diamonds) {
        cnt[static_cast<size_t>(d.a)]++;
        cnt[static_cast<size_t>(d.b)]++;
        cnt[static_cast<size_t>(d.u)]++;
        cnt[static_cast<size_t>(d.v)]++;
    }
    g.dia_off.assign(static_cast<size_t>(n) + 1, 0);
    for (int v = 0; v < n; v++)
        g.dia_off[static_cast<size_t>(v) + 1] = g.dia_off[static_cast<size_t>(v)] + cnt[static_cast<size_t>(v)];
    g.dia_idx.assign(static_cast<size_t>(g.dia_off[static_cast<size_t>(n)]), 0);
    std::vector<int> fill(g.dia_off.begin(), g.dia_off.end() - 1);
    for (size_t i = 0; i < g.diamonds.size(); i++) {
        const auto &d = g.diamonds[i];
        for (int x : {d.a, d.b, d.u, d.v})
            g.dia_idx[static_cast<size_t>(fill[static_cast<size_t>(x)]++)] = static_cast<int>(i);
    }
}

bool read_lits(const std::string &path, int n, int k, std::vector<int> &out, std::string &err) {
    std::ifstream in(path);
    if (!in) {
        err = "cannot read " + path;
        return false;
    }
    const long long largest = static_cast<long long>(n) * k;
    std::string tok;
    while (in >> tok) {
        if (tok[0] == '#' || tok[0] == 'c') {
            std::string rest;
            std::getline(in, rest);
            continue;
        }
        char *end = nullptr;
        const long long lit = std::strtoll(tok.c_str(), &end, 10);
        if (*end != 0) {
            err = path + ": \"" + tok + "\" is not a literal";
            return false;
        }
        if (lit == 0)
            continue;
        if (lit < -largest || lit > largest) {
            err = "literal " + std::to_string(lit) + " is outside 1.." + std::to_string(largest);
            return false;
        }
        out.push_back(static_cast<int>(lit));
    }
    if (in.bad() || !in.eof()) {
        err = "error reading " + path;
        return false;
    }
    return true;
}

bool parse_lits_string(const std::string &text, int n, int k, std::vector<int> &out, std::string &err) {
    std::string norm = text;
    for (char &ch : norm)
        if (ch == ',' || ch == ';')
            ch = ' ';
    std::istringstream in(norm);
    const long long largest = static_cast<long long>(n) * k;
    std::string tok;
    while (in >> tok) {
        char *end = nullptr;
        const long long lit = std::strtoll(tok.c_str(), &end, 10);
        if (*end != 0) {
            err = "bad literal \"" + tok + "\"";
            return false;
        }
        if (lit == 0)
            continue;
        if (lit < -largest || lit > largest) {
            err = "literal " + std::to_string(lit) + " is outside 1.." + std::to_string(largest);
            return false;
        }
        out.push_back(static_cast<int>(lit));
    }
    if (in.bad() || !in.eof()) {
        err = "error parsing literal string";
        return false;
    }
    return true;
}

bool read_pin_groups(const std::string &path, int n, int k, std::vector<std::vector<int>> &groups, std::string &err) {
    std::ifstream in(path);
    if (!in) {
        err = "cannot read " + path;
        return false;
    }
    groups.clear();

    std::string line;
    while (std::getline(in, line)) {
        const size_t first = line.find_first_not_of(" \t\r");
        if (first == std::string::npos || line[first] == '#' || line[first] == 'c')
            continue;
        std::vector<int> g;
        if (!parse_lits_string(line, n, k, g, err))
            return false;
        if (!g.empty())
            groups.push_back(std::move(g));
    }
    return true;
}

// ----------------------------------------------------------------------------------------------
// Cliques
// ----------------------------------------------------------------------------------------------
namespace {
struct CliqueSearch {
    const Graph &g;
    const AutInfo *aut;
    std::vector<int> fixed_bonus;
    std::vector<int> best, cur;
    long long best_score = -1;
    // Deterministic integer work budget (zero wall-clock dependency for multi-host parity).
    long long work = 0;
    long long max_work;
    int cap;

    CliqueSearch(const Graph &gr, double budget_seconds, int c, const AutInfo *a) : g(gr), aut(a), cap(c) {
        max_work = std::clamp<long long>(static_cast<long long>(std::llround(budget_seconds * 40000000.0)), 1000000LL,
                                         50000000LL);
        fixed_bonus.assign(static_cast<size_t>(g.n), 0);
        if (aut && !aut->generators.empty()) {
            for (const auto &perm : aut->generators)
                for (int v = 0; v < g.n; v++)
                    if (perm[static_cast<size_t>(v)] == v)
                        fixed_bonus[static_cast<size_t>(v)]++;
        }
    }

    long long score(const std::vector<int> &c) const {
        long long fix = 0, degs = 0;
        for (int v : c) {
            fix += fixed_bonus[static_cast<size_t>(v)];
            degs += g.deg[static_cast<size_t>(v)];
        }
        return (static_cast<long long>(c.size()) << 40) + (fix << 22) + degs;
    }

    void expand(std::vector<int> &cand) {
        work += static_cast<long long>(cand.size()) + 1;
        if (work > max_work)
            return;
        if (cand.empty() || static_cast<int>(cur.size()) >= cap) {
            const long long s = score(cur);
            if (s > best_score) {
                best_score = s;
                best = cur;
            }
            return;
        }
        if (cur.size() + cand.size() < best.size())
            return;
        for (size_t i = 0; i < cand.size(); i++) {
            if (cur.size() + (cand.size() - i) < best.size())
                return;
            const int v = cand[i];
            std::vector<int> next;
            for (size_t j = i + 1; j < cand.size(); j++)
                if (g.adjacent(v, cand[j]))
                    next.push_back(cand[j]);
            cur.push_back(v);
            expand(next);
            cur.pop_back();
            if (work > max_work)
                return;
        }
    }
};
} // namespace

std::vector<int> find_clique(const Graph &g, int cap, double budget_seconds, const AutInfo *aut) {
    if (g.n == 0)
        return {};
    std::vector<int> order(static_cast<size_t>(g.n));
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        return g.deg[static_cast<size_t>(a)] > g.deg[static_cast<size_t>(b)];
    });
    CliqueSearch cs(g, budget_seconds, cap, aut);
    cs.best = {order[0]};
    cs.best_score = cs.score(cs.best);
    std::vector<int> rank(static_cast<size_t>(g.n));
    for (int i = 0; i < g.n; i++)
        rank[static_cast<size_t>(order[static_cast<size_t>(i)])] = i;
    for (int i = 0; i < g.n && cs.work <= cs.max_work; i++) {
        const int v = order[static_cast<size_t>(i)];
        if (g.deg[static_cast<size_t>(v)] + 1 < static_cast<int>(cs.best.size()))
            break;
        std::vector<int> cand;
        for (int j = g.off[v]; j < g.off[v + 1]; j++)
            cand.push_back(g.nbr[static_cast<size_t>(j)]);
        std::sort(cand.begin(), cand.end(), [&](int a, int b) {
            return rank[static_cast<size_t>(a)] < rank[static_cast<size_t>(b)];
        });
        cs.cur = {v};
        cs.expand(cand);
    }
    std::vector<int> c = cs.best;
    std::sort(c.begin(), c.end(), [&](int a, int b) {
        if (cs.fixed_bonus[static_cast<size_t>(a)] != cs.fixed_bonus[static_cast<size_t>(b)])
            return cs.fixed_bonus[static_cast<size_t>(a)] > cs.fixed_bonus[static_cast<size_t>(b)];
        return g.deg[static_cast<size_t>(a)] > g.deg[static_cast<size_t>(b)]
               || (g.deg[static_cast<size_t>(a)] == g.deg[static_cast<size_t>(b)] && a < b);
    });
    return c;
}

// ----------------------------------------------------------------------------------------------
// Automorphisms: 1-WL refinement + individualisation/refinement search for generators.
// ----------------------------------------------------------------------------------------------
bool is_automorphism(const Graph &g, const std::vector<int> &p) {
    if (static_cast<int>(p.size()) != g.n)
        return false;
    std::vector<char> hit(static_cast<size_t>(g.n), 0);
    for (int v = 0; v < g.n; v++) {
        const int x = p[static_cast<size_t>(v)];
        if (x < 0 || x >= g.n || hit[static_cast<size_t>(x)])
            return false;
        hit[static_cast<size_t>(x)] = 1;
    }
    for (int v = 0; v < g.n; v++) {
        const int pv = p[static_cast<size_t>(v)];
        if (g.deg[static_cast<size_t>(v)] != g.deg[static_cast<size_t>(pv)])
            return false;
        for (int i = g.off[v]; i < g.off[v + 1]; i++)
            if (!g.adjacent(pv, p[static_cast<size_t>(g.nbr[static_cast<size_t>(i)])]))
                return false;
    }
    return true;
}

namespace {
bool refine_pair(const Graph &g, std::vector<int> &c1, std::vector<int> &c2, long long *work = nullptr,
                 long long max_work = 0) {
    const int n = g.n;
    int cells = -1;
    // Store both sides in one buffer. Keep the old lexicographic ordering,
    // including the vertex tie-break, so the cell numbers are reproducible.
    struct Signature {
        const int *begin, *end;
        int who;
    };
    std::vector<int> storage(2 * (g.nbr.size() + static_cast<size_t>(n)));
    std::vector<Signature> sigs;
    sigs.reserve(2 * static_cast<size_t>(n));
    std::vector<int> n1(n), n2(n), count1, count2;
    for (int round = 0; round < n + 2; round++) {
        if (work != nullptr) {
            *work += static_cast<long long>(n) + static_cast<long long>(g.edges.size()) + 1;
            if (max_work > 0 && *work > max_work)
                return false;
        }
        sigs.clear();
        int *cursor = storage.data();
        for (int side = 0; side < 2; side++) {
            const std::vector<int> &c = side == 0 ? c1 : c2;
            for (int v = 0; v < n; v++) {
                int *begin = cursor;
                *cursor++ = c[v];
                for (int i = g.off[v]; i < g.off[v + 1]; i++)
                    *cursor++ = c[g.nbr[i]];
                std::sort(begin + 1, cursor);
                sigs.push_back({begin, cursor, side * n + v});
            }
        }
        std::sort(sigs.begin(), sigs.end(), [](const Signature &a, const Signature &b) {
            const auto [x, y] = std::mismatch(a.begin, a.end, b.begin, b.end);
            if (x == a.end || y == b.end)
                return x == a.end && (y != b.end || a.who < b.who);
            return *x < *y;
        });
        int id = -1;
        count1.clear();
        count2.clear();
        for (size_t i = 0; i < sigs.size(); i++) {
            if (i == 0 || !std::equal(sigs[i].begin, sigs[i].end, sigs[i-1].begin, sigs[i-1].end)) {
                id++;
                count1.push_back(0);
                count2.push_back(0);
            }
            const int who = sigs[i].who;
            if (who < n) {
                n1[static_cast<size_t>(who)] = id;
                count1[static_cast<size_t>(id)]++;
            } else {
                n2[static_cast<size_t>(who - n)] = id;
                count2[static_cast<size_t>(id)]++;
            }
        }
        if (count1 != count2)
            return false;
        c1.swap(n1);
        c2.swap(n2);
        if (id + 1 == cells)
            break;
        cells = id + 1;
    }
    return true;
}

int count_cells(const std::vector<int> &c) {
    std::vector<int> s(c);
    std::sort(s.begin(), s.end());
    return static_cast<int>(std::unique(s.begin(), s.end()) - s.begin());
}

struct AutSearch {
    const Graph &g;
    // Deterministic integer work budget (zero wall-clock dependency for multi-host parity).
    long long total_work = 0;
    long long max_work;
    long long nodes = 0;

    AutSearch(const Graph &gr, double budget_seconds) : g(gr) {
        max_work = std::clamp<long long>(static_cast<long long>(std::llround(budget_seconds * 15000000.0)), 500000LL,
                                         20000000LL);
    }

    bool search(std::vector<int> c1, std::vector<int> c2, std::vector<int> &perm, int depth) {
        total_work += static_cast<long long>(g.n) + 1;
        if (++nodes > 20000 || total_work > max_work || depth > 64)
            return false;
        if (!refine_pair(g, c1, c2, &total_work, max_work))
            return false;
        const int n = g.n;
        std::map<int, std::vector<int>> cells1, cells2;
        for (int v = 0; v < n; v++) {
            cells1[c1[static_cast<size_t>(v)]].push_back(v);
            cells2[c2[static_cast<size_t>(v)]].push_back(v);
        }
        int target = -1;
        for (const auto &[id, vs] : cells1)
            if (vs.size() > 1) {
                target = id;
                break;
            }
        if (target < 0) {
            perm.assign(static_cast<size_t>(n), -1);
            for (int v = 0; v < n; v++)
                perm[static_cast<size_t>(v)] = cells2[c1[static_cast<size_t>(v)]][0];
            return is_automorphism(g, perm);
        }
        const int x = cells1[target][0];
        const int fresh = 4 * n + 7 + depth;
        for (int y : cells2[target]) {
            std::vector<int> d1(c1), d2(c2);
            d1[static_cast<size_t>(x)] = fresh;
            d2[static_cast<size_t>(y)] = fresh;
            if (search(d1, d2, perm, depth + 1))
                return true;
            if (nodes > 20000 || total_work > max_work)
                return false;
        }
        return false;
    }
};

int find_root(std::vector<int> &uf, int x) {
    while (uf[static_cast<size_t>(x)] != x)
        x = uf[static_cast<size_t>(x)] = uf[static_cast<size_t>(uf[static_cast<size_t>(x)])];
    return x;
}

long long perm_order(const std::vector<int> &p) {
    std::vector<char> seen(p.size(), 0);
    long long order = 1;
    for (size_t v = 0; v < p.size(); v++) {
        if (seen[v])
            continue;
        long long len = 0;
        size_t x = v;
        while (!seen[x]) {
            seen[x] = 1;
            x = static_cast<size_t>(p[x]);
            len++;
        }
        order = std::lcm(order, len);
        if (order > (1LL << 40))
            return order;
    }
    return order;
}

void finish_info(const Graph &g, AutInfo &info) {
    std::vector<int> uf(static_cast<size_t>(g.n));
    std::iota(uf.begin(), uf.end(), 0);
    for (const auto &p : info.generators)
        for (int v = 0; v < g.n; v++) {
            const int a = find_root(uf, v), b = find_root(uf, p[static_cast<size_t>(v)]);
            if (a != b)
                uf[static_cast<size_t>(std::max(a, b))] = std::min(a, b);
        }
    info.orbit.assign(static_cast<size_t>(g.n), 0);
    info.orbits = 0;
    for (int v = 0; v < g.n; v++) {
        info.orbit[static_cast<size_t>(v)] = find_root(uf, v);
        if (info.orbit[static_cast<size_t>(v)] == v)
            info.orbits++;
    }
    if (info.generators.empty()) {
        info.kind = "trivial";
        info.group_order_estimate = 1;
        return;
    }
    long long maxord = 1;
    int involutions = 0;
    for (const auto &p : info.generators) {
        const long long o = perm_order(p);
        maxord = std::max(maxord, o);
        if (o == 2)
            involutions++;
    }
    std::map<int, int> osize;
    for (int v = 0; v < g.n; v++)
        osize[info.orbit[static_cast<size_t>(v)]]++;
    int largest = 1;
    for (const auto &[r, s] : osize)
        largest = std::max(largest, s);
    info.group_order_estimate = std::max<long long>(largest, maxord);
    if (info.generators.size() == 1) {
        info.kind = "C" + std::to_string(maxord);
    } else if (involutions >= 1 && maxord > 2 && info.group_order_estimate <= 2 * maxord) {
        info.kind = "D" + std::to_string(maxord);
    } else {
        info.kind = "gens=" + std::to_string(info.generators.size()) + ",maxorder=" + std::to_string(maxord);
    }
}
} // namespace

void recompute_aut_info(const Graph &g, AutInfo &info) {
    finish_info(g, info);
}

bool read_aut_file(const std::string &path, const Graph &g, AutInfo &info, std::string &err) {
    std::ifstream in(path);
    if (!in) {
        err = "cannot read " + path;
        return false;
    }

    std::string line;
    while (std::getline(in, line)) {
        const size_t first = line.find_first_not_of(" \t\r");
        if (first == std::string::npos || line[first] == '#')
            continue;
        std::istringstream f(line);
        std::vector<int> p;
        long long x;
        while (f >> x)
            p.push_back(static_cast<int>(x));
        if (!is_automorphism(g, p)) {
            err = "--aut: a line is not an automorphism of the graph";
            return false;
        }
        info.generators.push_back(std::move(p));
    }
    finish_info(g, info);
    return true;
}

void detect_automorphisms(const Graph &g, AutInfo &info, double budget_seconds) {
    if (g.n == 0) {
        finish_info(g, info);
        return;
    }
    std::vector<int> c1(static_cast<size_t>(g.n), 0), c2(static_cast<size_t>(g.n), 0);
    refine_pair(g, c1, c2);
    info.wl_cells = count_cells(c1);
    if (info.wl_cells == g.n) {
        finish_info(g, info);
        return;
    }
    AutSearch as(g, budget_seconds);
    std::vector<int> uf(static_cast<size_t>(g.n));
    std::iota(uf.begin(), uf.end(), 0);
    std::map<int, std::vector<int>> cells;
    for (int v = 0; v < g.n; v++)
        cells[c1[static_cast<size_t>(v)]].push_back(v);
    for (const auto &[id, vs] : cells) {
        if (vs.size() < 2)
            continue;
        const int x = vs[0];
        for (size_t i = 1; i < vs.size(); i++) {
            const int y = vs[i];
            if (find_root(uf, x) == find_root(uf, y))
                continue;
            if (as.total_work >= as.max_work)
                break;
            std::vector<int> d1(c1), d2(c1), perm;
            d1[static_cast<size_t>(x)] = 3 * g.n + 1;
            d2[static_cast<size_t>(y)] = 3 * g.n + 1;
            as.nodes = 0;
            if (as.search(d1, d2, perm, 0)) {
                info.generators.push_back(perm);
                for (int v = 0; v < g.n; v++) {
                    const int a = find_root(uf, v), b = find_root(uf, perm[static_cast<size_t>(v)]);
                    if (a != b)
                        uf[static_cast<size_t>(std::max(a, b))] = std::min(a, b);
                }
            }
        }
        if (info.generators.size() >= 16 || as.total_work >= as.max_work)
            break;
    }
    finish_info(g, info);
}

} // namespace sc
