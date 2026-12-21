// Randomised DFS lane.
#include "dfs.hpp"

#include <algorithm>
#include <cmath>

namespace sc {

namespace {

struct Dfs {
    const Graph &g;
    int n, k;
    std::vector<Mask> dom;
    std::vector<int> queue;
    std::vector<char> queued;
    SplitMix64 rng;
    std::atomic<bool> &stop;
    DfsStats &st;
    u64 budget = 0;
    bool aborted = false;

    Dfs(const Graph &gr, int kk, u64 seed, std::atomic<bool> &s, DfsStats &stats)
        : g(gr), n(gr.n), k(kk), rng(seed), stop(s), st(stats) {
        queued.assign(static_cast<size_t>(n), 0);
        by_degree.resize(static_cast<size_t>(n));
        for (int v = 0; v < n; v++)
            by_degree[static_cast<size_t>(v)] = v;
        std::stable_sort(by_degree.begin(), by_degree.end(), [&](int a, int b) {
            return g.deg[static_cast<size_t>(a)] > g.deg[static_cast<size_t>(b)];
        });
    }

    std::vector<int> by_degree;

    struct Change {
        int vertex;
        Mask previous;
    };

    std::vector<Change> undo;

    void set_dom(int v, Mask value) {
        undo.push_back({v, dom[static_cast<size_t>(v)]});
        dom[static_cast<size_t>(v)] = value;
    }

    void rollback(size_t mark) {
        while (undo.size() > mark) {
            const Change c = undo.back();
            undo.pop_back();
            dom[static_cast<size_t>(c.vertex)] = c.previous;
        }
    }

    bool remove(int w, int c) {
        const Mask m = dom[static_cast<size_t>(w)];
        if (!((m >> c) & 1u))
            return true;
        const Mask nm = static_cast<Mask>(m & ~(1u << c));
        if (nm == 0)
            return false;
        set_dom(w, nm);
        if ((pairs ? popc32(nm) <= 2 : (nm & (nm - 1)) == 0) && !queued[static_cast<size_t>(w)]) {
            queued[static_cast<size_t>(w)] = 1;
            queue.push_back(w);
        }
        return true;
    }

    bool propagate() {
        bool ok = true;
        size_t head = 0;
        while (ok && head < queue.size()) {
            const int v = queue[head++];
            queued[static_cast<size_t>(v)] = 0;
            const Mask d = dom[static_cast<size_t>(v)];
            const int cnt = popc32(d);
            if (cnt == 1) {
                const int c = ctz32(d);
                for (int i = g.off[v]; i < g.off[v + 1] && ok; i++)
                    ok = remove(g.nbr[static_cast<size_t>(i)], c);
            } else if (cnt == 2) {
                const int c1 = ctz32(d), c2 = ctz32(static_cast<unsigned>(d & (d - 1)));
                for (int i = g.off[v]; i < g.off[v + 1] && ok; i++) {
                    const int u = g.nbr[static_cast<size_t>(i)];
                    if (dom[static_cast<size_t>(u)] != d)
                        continue;
                    int a = g.off[v], b = g.off[u];
                    const int ae = g.off[v + 1], be = g.off[u + 1];
                    while (ok && a < ae && b < be) {
                        const int x = g.nbr[static_cast<size_t>(a)], y = g.nbr[static_cast<size_t>(b)];
                        if (x < y)
                            a++;
                        else if (y < x)
                            b++;
                        else {
                            ok = remove(x, c1) && remove(x, c2);
                            a++;
                            b++;
                        }
                    }
                }
            }
        }
        for (size_t i = head; i < queue.size(); i++)
            queued[static_cast<size_t>(queue[i])] = 0;
        queue.clear();
        return ok;
    }

    int choose() {
        if (deterministic) {
            int best = -1, best_sz = 1 << 20;
            for (int v : by_degree) {
                const int sz = popc32(dom[static_cast<size_t>(v)]);
                if (sz <= 1 || sz >= best_sz)
                    continue;
                best = v;
                best_sz = sz;
                if (sz == 2)
                    break;
            }
            return best;
        }
        int best = -1, best_sz = 1 << 20, best_deg = -1, ties = 0;
        for (int v = 0; v < n; v++) {
            const int sz = popc32(dom[static_cast<size_t>(v)]);
            if (sz <= 1)
                continue;
            const int dg = g.deg[static_cast<size_t>(v)];
            if (sz < best_sz || (sz == best_sz && dg > best_deg)) {
                best = v;
                best_sz = sz;
                best_deg = dg;
                ties = 1;
            } else if (!deterministic && sz == best_sz && dg == best_deg
                       && rng.below(static_cast<unsigned>(++ties)) == 0) {
                best = v;
            }
        }
        return best;
    }

    bool search(size_t depth = 0) {
        if (aborted)
            return false;
        st.nodes++;
        if ((st.nodes & 1023) == 0 && stop.load(std::memory_order_relaxed)) {
            aborted = true;
            return false;
        }
        if (budget && st.nodes >= budget) {
            aborted = true;
            return false;
        }
        const int v = choose();
        if (v < 0)
            return true;
        const Mask d = dom[static_cast<size_t>(v)];
        int colours[kMaxColours], nc = 0;
        for (unsigned m = d; m; m &= m - 1)
            colours[nc++] = ctz32(m);
        if (!deterministic)
            for (int i = nc - 1; i > 0; i--)
                std::swap(colours[i], colours[rng.below(static_cast<unsigned>(i + 1))]);
        const size_t mark = undo.size();
        for (int i = 0; i < nc; i++) {
            set_dom(v, static_cast<Mask>(1u << colours[i]));
            queue.push_back(v);
            queued[static_cast<size_t>(v)] = 1;
            if (propagate() && search(depth + 1))
                return true;
            rollback(mark);
            if (aborted)
                return false;
        }
        return false;
    }

    bool deterministic = false;
    bool pairs = false;
};

double luby_seq(int x) {
    int size = 1, seq = 0;
    while (size < x + 1) {
        seq++;
        size = 2 * size + 1;
    }
    while (size - 1 != x) {
        size = (size - 1) >> 1;
        seq--;
        x = x % size;
    }
    return std::pow(2.0, seq);
}

} // namespace

bool dfs_colour(const Graph &g, int k, const std::vector<Mask> &rootdom, u64 seed, std::atomic<bool> &stop,
                std::vector<int> &out, DfsStats &st, u64 restart_unit, u64 max_nodes, int lane, int lanes,
                std::atomic<size_t> *shared_next) {
    Dfs d(g, k, seed * 0x2545F4914F6CDD1DULL + 7, stop, st);
    auto extract = [&]() {
        out.assign(static_cast<size_t>(g.n), 0);
        for (int v = 0; v < g.n; v++)
            out[static_cast<size_t>(v)] = ctz32(d.dom[static_cast<size_t>(v)]);
    };
    auto load_root = [&]() -> bool {
        d.undo.clear();
        d.dom = rootdom;
        for (int v = 0; v < g.n; v++) {
            if (d.dom[static_cast<size_t>(v)] == 0)
                return false;
            if (popc32(d.dom[static_cast<size_t>(v)]) <= (d.pairs ? 2 : 1)) {
                d.queue.push_back(v);
                d.queued[static_cast<size_t>(v)] = 1;
            }
        }
        return d.propagate();
    };
    if (lanes > 0) {
        if (!load_root())
            return false;
        d.deterministic = true;
        std::vector<std::vector<Mask>> frontier{d.dom}, next;
        const size_t wanted = static_cast<size_t>(256) * static_cast<size_t>(lanes);
        while (frontier.size() < wanted && !frontier.empty()) {
            next.clear();
            bool expanded = false;
            for (auto &state : frontier) {
                d.undo.clear();
                d.dom = state;
                const int v = d.choose();
                if (v < 0) {
                    extract();
                    return true;
                }
                expanded = true;
                for (unsigned m = state[static_cast<size_t>(v)]; m; m &= m - 1) {
                    d.undo.clear();
                    d.dom = state;
                    d.dom[static_cast<size_t>(v)] = static_cast<Mask>(1u << ctz32(m));
                    d.queue.push_back(v);
                    d.queued[static_cast<size_t>(v)] = 1;
                    if (d.propagate())
                        next.push_back(d.dom);
                }
            }
            frontier.swap(next);
            if (!expanded || stop.load(std::memory_order_relaxed))
                break;
        }
        for (size_t j = shared_next ? shared_next->fetch_add(1) : static_cast<size_t>(lane); j < frontier.size();
             j = shared_next ? shared_next->fetch_add(1) : j + static_cast<size_t>(lanes)) {
            if (stop.load(std::memory_order_relaxed))
                return false;
            d.undo.clear();
            d.dom = frontier[j];
            d.aborted = false;
            d.budget = max_nodes;
            if (d.search()) {
                extract();
                return true;
            }
            if (d.aborted)
                return false;
        }
        d.deterministic = false;
    }
    for (int run = 0;; run++) {
        if (stop.load(std::memory_order_relaxed))
            return false;
        if (max_nodes && st.nodes >= max_nodes)
            return false;
        if (!load_root())
            return false;
        d.aborted = false;
        d.budget = st.nodes + static_cast<u64>(luby_seq(run) * static_cast<double>(restart_unit));
        if (max_nodes)
            d.budget = std::min(d.budget, max_nodes);
        if (d.search()) {
            extract();
            return true;
        }
        st.restarts++;
    }
}

} // namespace sc
