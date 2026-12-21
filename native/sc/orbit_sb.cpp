// Native vertex-orbit symmetry breaking via stabilizer-chain lex-leader clauses.
#include "orbit_sb.hpp"

#include <algorithm>
#include <numeric>
#include <set>

namespace sc {

namespace {
bool preserves_pins(const std::vector<int> &perm, int k, const std::vector<int> &sorted_pins) {
    if (sorted_pins.empty())
        return true;
    std::vector<int> img;
    img.reserve(sorted_pins.size());
    for (int d : sorted_pins) {
        const int var = std::abs(d) - 1;
        const int nv = perm[static_cast<size_t>(var / k)] * k + (var % k) + 1;
        img.push_back(d > 0 ? nv : -nv);
    }
    std::sort(img.begin(), img.end());
    return img == sorted_pins;
}

std::vector<int> compose_perm(const std::vector<int> &a, const std::vector<int> &b) {
    std::vector<int> c(a.size());
    for (size_t i = 0; i < a.size(); i++)
        c[i] = a[static_cast<size_t>(b[i])];
    return c;
}
} // namespace

OrbitBreakResult build_orbit_breaking(const Graph &g, int k, const AutInfo &aut, const std::vector<int> &pins,
                                      int max_orbits, int max_clauses) {
    OrbitBreakResult res;
    if (g.n <= 1 || k <= 1 || aut.generators.empty())
        return res;

    std::vector<int> sorted_pins(pins);
    std::sort(sorted_pins.begin(), sorted_pins.end());
    sorted_pins.erase(std::unique(sorted_pins.begin(), sorted_pins.end()), sorted_pins.end());

    std::vector<char> pinned_vertex(static_cast<size_t>(g.n), 0);
    for (int d : sorted_pins) {
        const int v = (std::abs(d) - 1) / k;
        if (v >= 0 && v < g.n)
            pinned_vertex[static_cast<size_t>(v)] = 1;
    }

    // Close the group up to 256 elements, then filter to the exact stabilizer of `pins`.
    std::vector<int> id(static_cast<size_t>(g.n));
    std::iota(id.begin(), id.end(), 0);
    std::set<std::vector<int>> seen{id};
    std::vector<std::vector<int>> group{id};
    for (size_t at = 0; at < group.size() && group.size() < 256; at++) {
        for (const auto &gen : aut.generators) {
            auto prod = compose_perm(gen, group[at]);
            if (seen.insert(prod).second) {
                group.push_back(std::move(prod));
                if (group.size() >= 256)
                    break;
            }
        }
    }

    // Extract elements preserving `pins` setwise.
    std::vector<std::vector<int>> stab;
    for (const auto &p : group) {
        if (preserves_pins(p, k, sorted_pins))
            stab.push_back(p);
    }
    if (stab.size() <= 1) {
        // Fallback when extra clique pins broke full pin-stabilizer:
        // If pins form a clique with distinct positive colours and pins[0]=(v0,c0) has nontrivial Stab(v0),
        // any automorphism g in Stab(v0) maps C to pi(C o g) preserving all clique pins (with pi(c0)=c0).
        // This permits symmetry breaking for colour c0 on the Stab(v0)-orbit of one unpinned non-neighbor x0 of v0.
        bool clique_pins_ok = (!pins.empty() && static_cast<int>(pins.size()) <= k);
        std::vector<int> pverts, pcols;
        if (clique_pins_ok) {
            for (int d : pins) {
                if (d <= 0) {
                    clique_pins_ok = false;
                    break;
                }
                int pv = (d - 1) / k;
                int pc = (d - 1) % k;
                if (pv < 0 || pv >= g.n || pc < 0 || pc >= k) {
                    clique_pins_ok = false;
                    break;
                }
                for (size_t i = 0; i < pverts.size(); i++) {
                    if (pverts[i] == pv || pcols[i] == pc || !g.adjacent(pverts[i], pv)) {
                        clique_pins_ok = false;
                        break;
                    }
                }
                if (!clique_pins_ok)
                    break;
                pverts.push_back(pv);
                pcols.push_back(pc);
            }
        }
        if (!clique_pins_ok)
            return res;

        const int v0 = pverts[0];
        const int c0 = pcols[0];
        std::vector<std::vector<int>> stab_v0;
        for (const auto &p : group) {
            if (p[static_cast<size_t>(v0)] == v0)
                stab_v0.push_back(p);
        }
        if (stab_v0.size() <= 1)
            return res;

        std::vector<int> order;
        order.reserve(static_cast<size_t>(g.n));
        for (int v = 0; v < g.n; v++) {
            if (!pinned_vertex[static_cast<size_t>(v)] && !g.adjacent(v0, v))
                order.push_back(v);
        }
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
            int adj_a = 0, adj_b = 0;
            for (size_t i = 1; i < pverts.size(); i++) {
                if (g.adjacent(pverts[i], a))
                    adj_a++;
                if (g.adjacent(pverts[i], b))
                    adj_b++;
            }
            if (adj_a != adj_b)
                return adj_a > adj_b;
            if (g.deg[static_cast<size_t>(a)] != g.deg[static_cast<size_t>(b)])
                return g.deg[static_cast<size_t>(a)] > g.deg[static_cast<size_t>(b)];
            return a < b;
        });

        for (int x0 : order) {
            std::vector<int> orbit;
            std::vector<char> in_orb(static_cast<size_t>(g.n), 0);
            bool any_pinned = false;
            for (const auto &perm : stab_v0) {
                const int u = perm[static_cast<size_t>(x0)];
                if (pinned_vertex[static_cast<size_t>(u)]) {
                    any_pinned = true;
                    break;
                }
                if (!in_orb[static_cast<size_t>(u)]) {
                    in_orb[static_cast<size_t>(u)] = 1;
                    orbit.push_back(u);
                }
            }
            if (any_pinned || orbit.size() <= 1)
                continue;

            res.group_size = static_cast<int>(stab_v0.size());
            res.orbits_broken = 1;
            const int cap = std::min(64, max_clauses);
            for (int u : orbit) {
                if (u == x0)
                    continue;
                if (static_cast<int>(res.clauses.size()) >= cap)
                    break;
                // col(u) == c0 => col(x0) == c0 (i.e. col(x0) == c0 OR col(u) != c0)
                res.clauses.push_back({mklit(x0 * k + c0, false), mklit(u * k + c0, true)});
            }
            return res;
        }
        return res;
    }
    res.group_size = static_cast<int>(stab.size());

    // Order unpinned vertices by highest degree + diamond involvement so breaking propagates hard.
    std::vector<int> order;
    order.reserve(static_cast<size_t>(g.n));
    for (int v = 0; v < g.n; v++) {
        if (!pinned_vertex[static_cast<size_t>(v)])
            order.push_back(v);
    }
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        const int da = g.dia_off[static_cast<size_t>(a) + 1] - g.dia_off[static_cast<size_t>(a)];
        const int db = g.dia_off[static_cast<size_t>(b) + 1] - g.dia_off[static_cast<size_t>(b)];
        if (g.deg[static_cast<size_t>(a)] != g.deg[static_cast<size_t>(b)])
            return g.deg[static_cast<size_t>(a)] > g.deg[static_cast<size_t>(b)];
        if (da != db)
            return da > db;
        return a < b;
    });

    // Stabilizer chain: at step i, pick the first vertex p with a non-trivial S-orbit O(p),
    // enforce col(p) <= col(u) for u in O(p) \ {p}, and restrict S <- Stab_S(p).
    for (int p : order) {
        if (stab.size() <= 1 || res.orbits_broken >= max_orbits || static_cast<int>(res.clauses.size()) >= max_clauses)
            break;
        std::vector<int> orbit;
        std::vector<char> in_orb(static_cast<size_t>(g.n), 0);
        for (const auto &perm : stab) {
            const int u = perm[static_cast<size_t>(p)];
            if (!in_orb[static_cast<size_t>(u)]) {
                in_orb[static_cast<size_t>(u)] = 1;
                orbit.push_back(u);
            }
        }
        if (orbit.size() <= 1)
            continue;

        bool any_pinned = false;
        for (int u : orbit) {
            if (pinned_vertex[static_cast<size_t>(u)]) {
                any_pinned = true;
                break;
            }
        }
        if (any_pinned)
            continue;

        res.orbits_broken++;
        int added_for_orb = 0;
        for (int u : orbit) {
            if (u == p)
                continue;
            if (added_for_orb >= 32 || static_cast<int>(res.clauses.size()) >= max_clauses)
                break;
            added_for_orb++;
            // Enforce col(p) <= col(u): for c1 < c2, forbid (u == c1 AND p == c2).
            for (int c1 = 0; c1 < k; c1++) {
                for (int c2 = c1 + 1; c2 < k; c2++) {
                    if (static_cast<int>(res.clauses.size()) >= max_clauses)
                        break;
                    res.clauses.push_back({mklit(u * k + c1, true), mklit(p * k + c2, true)});
                }
            }
        }

        // Restrict to pointwise stabilizer of p.
        std::vector<std::vector<int>> next_stab;
        next_stab.reserve(stab.size());
        for (auto &perm : stab) {
            if (perm[static_cast<size_t>(p)] == p)
                next_stab.push_back(std::move(perm));
        }
        stab.swap(next_stab);
    }

    return res;
}

} // namespace sc
