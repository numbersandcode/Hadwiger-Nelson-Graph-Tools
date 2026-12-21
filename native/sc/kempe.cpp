// Kempe-chain tabu local search.
#include "kempe.hpp"

#include <algorithm>

namespace sc {

bool kempe_tabu(const Graph &g, int k, const std::vector<Mask> &rootdom, u64 seed, std::atomic<bool> &stop,
                std::vector<int> &out, u64 &kempe_moves, u64 max_iters) {
    const int n = g.n;
    SplitMix64 rng(seed * 0xD1B54A32D192ED03ULL + 99);
    std::vector<int> col(static_cast<size_t>(n));
    for (int v = 0; v < n; v++) {
        const Mask d = rootdom[static_cast<size_t>(v)];
        if (d == 0)
            return false;
        std::vector<int> opts;
        for (int c = 0; c < k; c++)
            if ((d >> c) & 1u)
                opts.push_back(c);
        col[static_cast<size_t>(v)] = opts[rng.below(static_cast<unsigned>(opts.size()))];
    }
    std::vector<int> gamma(static_cast<size_t>(n) * k, 0);
    for (int v = 0; v < n; v++)
        for (int i = g.off[v]; i < g.off[v + 1]; i++)
            gamma[static_cast<size_t>(v) * k + col[static_cast<size_t>(g.nbr[static_cast<size_t>(i)])]]++;
    long long conf = 0;
    for (int v = 0; v < n; v++)
        conf += gamma[static_cast<size_t>(v) * k + col[static_cast<size_t>(v)]];
    conf /= 2;
    std::vector<u64> tabu(static_cast<size_t>(n) * k, 0);
    long long best = conf;
    u64 iter = 0, last_improve = 0;
    auto recolour = [&](int v, int c) {
        const int old = col[static_cast<size_t>(v)];
        for (int i = g.off[v]; i < g.off[v + 1]; i++) {
            const int w = g.nbr[static_cast<size_t>(i)];
            gamma[static_cast<size_t>(w) * k + old]--;
            gamma[static_cast<size_t>(w) * k + c]++;
        }
        conf += gamma[static_cast<size_t>(v) * k + c] - gamma[static_cast<size_t>(v) * k + old];
        col[static_cast<size_t>(v)] = c;
    };
    std::vector<int> conflicted, chain, stack;
    std::vector<char> inchain(static_cast<size_t>(n), 0);
    while (conf > 0) {
        if ((iter & 1023) == 0 && stop.load(std::memory_order_relaxed))
            return false;
        if (max_iters && iter >= max_iters)
            return false;
        iter++;
        conflicted.clear();
        for (int v = 0; v < n; v++)
            if (gamma[static_cast<size_t>(v) * k + col[static_cast<size_t>(v)]] > 0)
                conflicted.push_back(v);
        if (iter - last_improve > 20000 && !conflicted.empty()) {
            const int v = conflicted[rng.below(static_cast<unsigned>(conflicted.size()))];
            const int a = col[static_cast<size_t>(v)];
            const int b = static_cast<int>((a + 1 + rng.below(static_cast<unsigned>(k - 1))) % k);
            if (k >= 2) {
                chain.clear();
                stack.assign(1, v);
                inchain[static_cast<size_t>(v)] = 1;
                bool ok = true;
                while (!stack.empty()) {
                    const int x = stack.back();
                    stack.pop_back();
                    chain.push_back(x);
                    const int cx = col[static_cast<size_t>(x)];
                    const int nc = cx == a ? b : a;
                    if (!((rootdom[static_cast<size_t>(x)] >> nc) & 1u))
                        ok = false;
                    for (int i = g.off[x]; i < g.off[x + 1]; i++) {
                        const int w = g.nbr[static_cast<size_t>(i)];
                        const int cw = col[static_cast<size_t>(w)];
                        if ((cw == a || cw == b) && cw != cx && !inchain[static_cast<size_t>(w)]) {
                            inchain[static_cast<size_t>(w)] = 1;
                            stack.push_back(w);
                        }
                    }
                }
                for (int x : chain)
                    inchain[static_cast<size_t>(x)] = 0;
                if (ok) {
                    for (int x : chain)
                        recolour(x, col[static_cast<size_t>(x)] == a ? b : a);
                    kempe_moves++;
                }
            }
            last_improve = iter;
            continue;
        }
        long long best_delta = 1LL << 40;
        int bv = -1, bc = -1, ties = 0;
        for (int v : conflicted) {
            const int cv = col[static_cast<size_t>(v)];
            const int base = gamma[static_cast<size_t>(v) * k + cv];
            for (int c = 0; c < k; c++) {
                if (c == cv || !((rootdom[static_cast<size_t>(v)] >> c) & 1u))
                    continue;
                const long long delta = gamma[static_cast<size_t>(v) * k + c] - base;
                const bool is_tabu = tabu[static_cast<size_t>(v) * k + c] > iter;
                if (is_tabu && conf + delta >= best)
                    continue;
                if (delta < best_delta) {
                    best_delta = delta;
                    bv = v;
                    bc = c;
                    ties = 1;
                } else if (delta == best_delta && rng.below(static_cast<unsigned>(++ties)) == 0) {
                    bv = v;
                    bc = c;
                }
            }
        }
        if (bv < 0)
            continue;
        const int old = col[static_cast<size_t>(bv)];
        recolour(bv, bc);
        tabu[static_cast<size_t>(bv) * k + old] =
            iter + static_cast<u64>(0.6 * static_cast<double>(conf)) + rng.below(10);
        if (conf < best) {
            best = conf;
            last_improve = iter;
        }
    }
    out = col;
    return true;
}

} // namespace sc
