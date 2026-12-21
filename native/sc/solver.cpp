// The CDCL colouring engine with incremental assumptions and streaming LRAT deletions.
#include "solver.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>

namespace sc {

namespace {
double luby(double y, int x) {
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
    return std::pow(y, seq);
}
} // namespace

Solver::Solver(const Graph &gr, const BaseCnf &cn, const SolverOptions &o, LratWriter *p)
    : g(gr), cnf(cn), opt(o), proof(p), lrat(p != nullptr), rng(o.seed * 0x9E3779B97F4A7C15ULL + 12345) {
    n = g.n;
    k = opt.k;
    nvars = n * k;
    W = g.W;
    Wn = (n + 63) / 64;
    if (lrat)
        prover = std::make_unique<LocalProver>(g, cnf, *proof);
    val.assign(static_cast<size_t>(nvars), 0);
    lvl.assign(static_cast<size_t>(nvars), 0);
    tpos.assign(static_cast<size_t>(nvars), 0);
    rsn.assign(static_cast<size_t>(nvars), Reason{});
    vof.resize(static_cast<size_t>(nvars));
    cof.resize(static_cast<size_t>(nvars));
    for (int v = 0; v < n; v++)
        for (int c = 0; c < k; c++) {
            vof[static_cast<size_t>(v * k + c)] = v;
            cof[static_cast<size_t>(v * k + c)] = c;
        }
    dom.assign(static_cast<size_t>(n), static_cast<Mask>((1u << k) - 1u));
    colour.assign(static_cast<size_t>(n), -1);
    avail.assign(static_cast<size_t>(k) * static_cast<size_t>(W), 0);
    for (int c = 0; c < k; c++)
        for (int v = 0; v < n; v++)
            avail[static_cast<size_t>(c) * W + (v >> 6)] |= 1ULL << (v & 63);
    unit_id.assign(static_cast<size_t>(nvars), 0);
    watches.resize(static_cast<size_t>(2 * nvars));
    act.assign(static_cast<size_t>(nvars), 0.0);
    int maxdeg = 1;
    for (int v = 0; v < n; v++)
        maxdeg = std::max(maxdeg, g.deg[static_cast<size_t>(v)]);
    for (int var = 0; var < nvars; var++) {
        const int v = vof[static_cast<size_t>(var)];
        double a = 1e-3 * g.deg[static_cast<size_t>(v)] / maxdeg + 1e-6 * (k - cof[static_cast<size_t>(var)]);
        if (opt.seed != 0)
            a += 1e-4 * rng.uniform();
        act[static_cast<size_t>(var)] = a;
    }
    heap_pos.assign(static_cast<size_t>(nvars), -1);
    for (int var = 0; var < nvars; var++)
        heap_insert(var);
    phase.assign(static_cast<size_t>(nvars), 1);
    if (static_cast<int>(opt.init_col.size()) == n && k > 0) {
        opt.positive_phase = false;
        for (int v = 0; v < n; v++) {
            const int pref_c = opt.init_col[static_cast<size_t>(v)];
            if (pref_c >= 0 && pref_c < k) {
                for (int c = 0; c < k; c++) {
                    phase[static_cast<size_t>(v * k + c)] = (c == pref_c) ? 1 : 0;
                }
            }
        }
    }
    seen.assign(static_cast<size_t>(nvars), 0);
    scratch1.assign(static_cast<size_t>(W), 0);
    scratch2.assign(static_cast<size_t>(W), 0);
    branch_zero.assign(static_cast<size_t>(W), 0);
    branch_unit.assign(static_cast<size_t>(W), 0);
    branch_pair.assign(static_cast<size_t>(W), 0);
    branch_triple.assign(static_cast<size_t>(W), 0);
    max_learnts = static_cast<size_t>(std::max(4000, nvars));
}

// ------------------------------------------------------------------------------------------------
std::uint32_t Solver::alloc_clause(const std::vector<int> &lits, i64 id, std::uint32_t lbd) {
    const std::uint32_t cr = static_cast<std::uint32_t>(arena.size());
    arena.push_back(static_cast<std::uint32_t>(lits.size()));
    arena.push_back((lbd << 8) | 1u);
    arena.push_back(static_cast<std::uint32_t>(static_cast<u64>(id) & 0xFFFFFFFFULL));
    arena.push_back(static_cast<std::uint32_t>(static_cast<u64>(id) >> 32));
    float a = static_cast<float>(cla_inc);
    std::uint32_t bits;
    std::memcpy(&bits, &a, sizeof bits);
    arena.push_back(bits);
    for (int l : lits)
        arena.push_back(static_cast<std::uint32_t>(l));
    return cr;
}

void Solver::assign(int lit, Reason r) {
    const int var = litvar(lit);
    val[static_cast<size_t>(var)] = litneg(lit) ? -1 : 1;
    lvl[static_cast<size_t>(var)] = dl();
    rsn[static_cast<size_t>(var)] = r;
    tpos[static_cast<size_t>(var)] = static_cast<int>(trail.size());
    trail.push_back(lit);
    const int v = vof[static_cast<size_t>(var)], c = cof[static_cast<size_t>(var)];
    if (litneg(lit)) {
        dom[static_cast<size_t>(v)] = static_cast<Mask>(dom[static_cast<size_t>(v)] & ~(1u << c));
        avail[static_cast<size_t>(c) * W + (v >> 6)] &= ~(1ULL << (v & 63));
    } else {
        colour[static_cast<size_t>(v)] = c;
    }
}

void Solver::backtrack(int level) {
    if (dl() <= level)
        return;
    const size_t stop_at = static_cast<size_t>(trail_lim[static_cast<size_t>(level)]);
    for (size_t i = trail.size(); i-- > stop_at;) {
        const int lit = trail[i];
        const int var = litvar(lit);
        const int v = vof[static_cast<size_t>(var)], c = cof[static_cast<size_t>(var)];
        if (litneg(lit)) {
            dom[static_cast<size_t>(v)] = static_cast<Mask>(dom[static_cast<size_t>(v)] | (1u << c));
            avail[static_cast<size_t>(c) * W + (v >> 6)] |= 1ULL << (v & 63);
        } else {
            colour[static_cast<size_t>(v)] = -1;
        }
        phase[static_cast<size_t>(var)] = litneg(lit) ? 0 : 1;
        val[static_cast<size_t>(var)] = 0;
        if (heap_pos[static_cast<size_t>(var)] < 0)
            heap_insert(var);
    }
    trail.resize(stop_at);
    trail_lim.resize(static_cast<size_t>(level));
    qhead = trail.size();
}

// ------------------------------------------------------------------------------------------------
bool Solver::triangle(int v) {
    const Mask d = dom[static_cast<size_t>(v)];
    const int c1 = ctz32(d), c2 = ctz32(static_cast<unsigned>(d & (d - 1)));
    Reason r;
    r.kind = R_TRI;
    r.mask = d;
    r.a = v;
    auto strip = [&](int z) -> bool {
        for (int cc : {c1, c2}) {
            if (val[static_cast<size_t>(z * k + cc)] < 0)
                continue;
            st.tri_props++;
            if (!enqueue(mklit(z * k + cc, true), r))
                return false;
        }
        return true;
    };
    if (g.dense) {
        u64 *same = scratch1.data();
        and_words(g.adj(v), &avail[static_cast<size_t>(c1) * W], same, W);
        if (!and_words(same, &avail[static_cast<size_t>(c2) * W], same, W))
            return true;
        for (int e = 0; e < k; e++)
            if (!((d >> e) & 1u))
                andnot_words(same, &avail[static_cast<size_t>(e) * W], W);
        const u64 *av = g.adj(v);
        for (int i = 0; i < Wn; i++) {
            u64 m = same[i];
            while (m) {
                const int u = i * 64 + ctz64(m);
                m &= m - 1;
                r.b = u;
                const u64 *au = g.adj(u);
                const u64 *p1 = &avail[static_cast<size_t>(c1) * W], *p2 = &avail[static_cast<size_t>(c2) * W];
                for (int j = 0; j < Wn; j++) {
                    u64 cm = av[j] & au[j] & (p1[j] | p2[j]);
                    while (cm) {
                        const int z = j * 64 + ctz64(cm);
                        cm &= cm - 1;
                        if (!strip(z))
                            return false;
                    }
                }
            }
        }
    } else {
        for (int i = g.off[v]; i < g.off[v + 1]; i++) {
            const int u = g.nbr[static_cast<size_t>(i)];
            if (dom[static_cast<size_t>(u)] != d)
                continue;
            r.b = u;
            int a = g.off[v], b = g.off[u];
            const int ae = g.off[v + 1], be = g.off[u + 1];
            while (a < ae && b < be) {
                const int x = g.nbr[static_cast<size_t>(a)], y = g.nbr[static_cast<size_t>(b)];
                if (x < y)
                    a++;
                else if (y < x)
                    b++;
                else {
                    if (!strip(x))
                        return false;
                    a++;
                    b++;
                }
            }
        }
    }
    return true;
}

bool Solver::diamond_check(int t) {
    for (int i = g.dia_off[static_cast<size_t>(t)]; i < g.dia_off[static_cast<size_t>(t) + 1]; i++) {
        const int di = g.dia_idx[static_cast<size_t>(i)];
        const Diamond &D = g.diamonds[static_cast<size_t>(di)];
        const Mask du = dom[static_cast<size_t>(D.u)], dv = dom[static_cast<size_t>(D.v)];
        if (du == dv)
            continue;
        const Mask U = static_cast<Mask>(dom[static_cast<size_t>(D.a)] | dom[static_cast<size_t>(D.b)] | du | dv);
        if (popc32(U) != 3)
            continue;
        Reason r;
        r.kind = R_DIA;
        r.mask = U;
        r.a = di;
        unsigned ru = static_cast<unsigned>(du & ~dv), rv = static_cast<unsigned>(dv & ~du);
        while (ru) {
            const int cc = ctz32(ru);
            ru &= ru - 1;
            st.diamond_props++;
            if (!enqueue(mklit(D.u * k + cc, true), r))
                return false;
        }
        while (rv) {
            const int cc = ctz32(rv);
            rv &= rv - 1;
            st.diamond_props++;
            if (!enqueue(mklit(D.v * k + cc, true), r))
                return false;
        }
    }
    return true;
}

bool Solver::propagate() {
    while (qhead < trail.size()) {
        const int p = trail[qhead++];
        st.propagations++;
        const int var = litvar(p);
        const int v = vof[static_cast<size_t>(var)], c = cof[static_cast<size_t>(var)];
        if (!litneg(p)) {
            Reason amo;
            amo.kind = R_AMO;
            amo.a = c;
            for (int c2 = 0; c2 < k; c2++) {
                if (c2 == c)
                    continue;
                if (!enqueue(mklit(v * k + c2, true), amo))
                    return false;
            }
            Reason er;
            er.kind = R_EDGE;
            er.a = v;
            if (g.dense) {
                const u64 *ad = g.adj(v);
                const u64 *av = &avail[static_cast<size_t>(c) * W];
                for (int i = 0; i < Wn; i++) {
                    u64 m = ad[i] & av[i];
                    while (m) {
                        const int w = i * 64 + ctz64(m);
                        m &= m - 1;
                        if (!enqueue(mklit(w * k + c, true), er))
                            return false;
                    }
                }
            } else {
                for (int i = g.off[v]; i < g.off[v + 1]; i++) {
                    const int w = g.nbr[static_cast<size_t>(i)];
                    if (val[static_cast<size_t>(w * k + c)] < 0)
                        continue;
                    if (!enqueue(mklit(w * k + c, true), er))
                        return false;
                }
            }
        } else {
            const Mask d = dom[static_cast<size_t>(v)];
            const int cnt = popc32(d);
            if (cnt == 0) {
                conf_lit = mklit(var, false);
                conf_r = Reason{};
                conf_r.kind = R_ALO;
                return false;
            }
            if (cnt == 1) {
                Reason alo;
                alo.kind = R_ALO;
                if (!enqueue(mklit(v * k + ctz32(d), false), alo))
                    return false;
            } else if (cnt == 2 && opt.tri && colour[static_cast<size_t>(v)] < 0) {
                if (!triangle(v))
                    return false;
            }
            if (cnt <= opt.diamond_trigger && opt.diamond
                && g.dia_off[static_cast<size_t>(v)] != g.dia_off[static_cast<size_t>(v) + 1]) {
                if (!diamond_check(v))
                    return false;
            }
        }
        const int fl = p ^ 1;
        std::vector<Watch> &ws = watches[static_cast<size_t>(fl)];
        size_t i = 0, j = 0;
        const size_t end = ws.size();
        while (i < end) {
            const Watch w = ws[i];
            if (value(w.blocker) > 0) {
                ws[j++] = ws[i++];
                continue;
            }
            const std::uint32_t cr = w.cref;
            i++;
            if (cdeleted(cr))
                continue;
            std::uint32_t *L = clits(cr);
            const std::uint32_t sz = csize(cr);
            if (static_cast<int>(L[0]) == fl)
                std::swap(L[0], L[1]);
            const int first = static_cast<int>(L[0]);
            if (first != w.blocker && value(first) > 0) {
                ws[j++] = Watch{cr, first};
                continue;
            }
            bool moved = false;
            for (std::uint32_t u = 2; u < sz; u++) {
                if (value(static_cast<int>(L[u])) >= 0) {
                    std::swap(L[1], L[u]);
                    watches[static_cast<size_t>(L[1])].push_back(Watch{cr, first});
                    moved = true;
                    break;
                }
            }
            if (moved)
                continue;
            ws[j++] = Watch{cr, first};
            Reason cr_r;
            cr_r.kind = R_CLAUSE;
            cr_r.a = static_cast<std::int32_t>(cr);
            if (value(first) < 0) {
                conf_lit = first;
                conf_r = cr_r;
                while (i < end)
                    ws[j++] = ws[i++];
                ws.resize(j);
                return false;
            }
            assign(first, cr_r);
        }
        ws.resize(j);
    }
    return true;
}

// ------------------------------------------------------------------------------------------------
void Solver::reason_lits(int lit, const Reason &r, std::vector<int> &out) const {
    out.clear();
    const int var = litvar(lit);
    const int v = vof[static_cast<size_t>(var)], c = cof[static_cast<size_t>(var)];
    switch (r.kind) {
    case R_ALO:
        for (int cc = 0; cc < k; cc++)
            out.push_back(mklit(v * k + cc, false));
        break;
    case R_AMO:
        out.push_back(lit);
        out.push_back(mklit(v * k + r.a, true));
        break;
    case R_EDGE:
        out.push_back(lit);
        out.push_back(mklit(r.a * k + c, true));
        break;
    case R_CLAUSE: {
        const std::uint32_t cr = static_cast<std::uint32_t>(r.a);
        const std::uint32_t *L = clits(cr);
        for (std::uint32_t i = 0; i < csize(cr); i++)
            out.push_back(static_cast<int>(L[i]));
        break;
    }
    case R_TRI:
        out.push_back(lit);
        for (int e = 0; e < k; e++)
            if (!((r.mask >> e) & 1u)) {
                out.push_back(mklit(r.a * k + e, false));
                out.push_back(mklit(r.b * k + e, false));
            }
        break;
    case R_DIA: {
        const Diamond &D = g.diamonds[static_cast<size_t>(r.a)];
        const int other = v == D.u ? D.v : D.u;
        out.push_back(lit);
        out.push_back(mklit(other * k + c, false));
        for (int y : {D.a, D.b, D.u, D.v})
            for (int e = 0; e < k; e++)
                if (!((r.mask >> e) & 1u))
                    out.push_back(mklit(y * k + e, false));
        break;
    }
    default:
        out.push_back(lit);
        break;
    }
}

i64 Solver::reason_id(int lit, const Reason &r) {
    const int var = litvar(lit);
    const int v = vof[static_cast<size_t>(var)], c = cof[static_cast<size_t>(var)];
    switch (r.kind) {
    case R_ALO:
        return cnf.alo(v);
    case R_AMO:
        return cnf.amo(v, std::min(c, r.a), std::max(c, r.a));
    case R_EDGE: {
        const int e = g.edge_index(r.a, v);
        return cnf.edge(e, c);
    }
    case R_CLAUSE:
        return cid(static_cast<std::uint32_t>(r.a));
    case R_UNIT:
        return unit_id[static_cast<size_t>(var)];
    case R_PIN:
        return cnf.pin(r.a);
    case R_TRI:
    case R_DIA: {
        LemmaKey key{};
        std::vector<int> verts;
        if (r.kind == R_TRI) {
            key = LemmaKey{1, v, c, std::min(r.a, r.b), std::max(r.a, r.b), r.mask};
            verts = {v, r.a, r.b};
        } else {
            const Diamond &D = g.diamonds[static_cast<size_t>(r.a)];
            key = LemmaKey{2, v, c, r.a, 0, r.mask};
            verts = {D.a, D.b, D.u, D.v};
        }
        auto it = lemma_ids.find(key);
        if (it != lemma_ids.end())
            return it->second;
        std::vector<int> lits;
        reason_lits(lit, r, lits);
        const i64 id = prover->prove(lits, verts);
        if (id == 0) {
            proof_ok = false;
            proof_error = "local lemma could not be derived";
        }
        st.lemmas++;
        lemma_ids.emplace(key, id);
        return id;
    }
    default:
        proof_ok = false;
        proof_error = "decision literal used as a reason";
        return 0;
    }
}

void Solver::collect_hints(const std::vector<int> &vars_in_order, int conflict_lit, const Reason &conflict_r,
                           std::vector<i64> &hints) {
    hints.clear();
    std::vector<int> buf, zero_vars;
    auto scan = [&](int lit, const Reason &r) {
        reason_lits(lit, r, buf);
        for (int q : buf) {
            const int qv = litvar(q);
            if (lvl[static_cast<size_t>(qv)] == 0 && val[static_cast<size_t>(qv)] != 0
                && !(seen[static_cast<size_t>(qv)] & 8)) {
                seen[static_cast<size_t>(qv)] |= 8;
                zero_vars.push_back(qv);
            }
        }
    };
    scan(conflict_lit, conflict_r);
    for (int var : vars_in_order)
        scan(mklit(var, val[static_cast<size_t>(var)] < 0), rsn[static_cast<size_t>(var)]);
    for (int qv : zero_vars) {
        seen[static_cast<size_t>(qv)] &= ~8;
        hints.push_back(unit_id[static_cast<size_t>(qv)]);
        if (unit_id[static_cast<size_t>(qv)] == 0) {
            proof_ok = false;
            proof_error = "missing unit id for a level-0 literal";
        }
    }
    for (int var : vars_in_order)
        hints.push_back(reason_id(mklit(var, val[static_cast<size_t>(var)] < 0), rsn[static_cast<size_t>(var)]));
    hints.push_back(reason_id(conflict_lit, conflict_r));
}

bool Solver::lit_redundant(int lit, std::vector<int> &redundant_vars) {
    size_t depth = 0;
    auto push_reason = [&](int var) {
        if (depth == reason_stack.size())
            reason_stack.emplace_back();
        auto &frame = reason_stack[depth++];
        frame.var = var;
        frame.next = 0;
        reason_lits(mklit(var, val[var] < 0), rsn[var], frame.lits);
    };
    push_reason(litvar(lit));
    while (depth) {
        auto &f = reason_stack[depth - 1];
        bool descended = false;
        while (f.next < f.lits.size()) {
            const int q = f.lits[f.next++];
            const int qv = litvar(q);
            if (qv == f.var || lvl[static_cast<size_t>(qv)] == 0)
                continue;
            const int s = seen[static_cast<size_t>(qv)] & 7;
            if (s == 1 || s == 2)
                continue;
            if (s == 3 || rsn[static_cast<size_t>(qv)].kind == R_DEC || depth > 256
                || !((1u << (lvl[static_cast<size_t>(qv)] & 31)) & abstract_levels)) {
                for (size_t i = 0; i < depth; ++i) {
                    const auto &fr = reason_stack[i];
                    if ((seen[static_cast<size_t>(fr.var)] & 7) == 0) {
                        seen[static_cast<size_t>(fr.var)] =
                            static_cast<char>((seen[static_cast<size_t>(fr.var)] & 8) | 3);
                        redundant_vars.push_back(~fr.var);
                    }
                }
                return false;
            }
            push_reason(qv);
            descended = true;
            break;
        }
        if (descended)
            continue;
        const int done = reason_stack[--depth].var;
        if ((seen[static_cast<size_t>(done)] & 7) == 0)
            seen[static_cast<size_t>(done)] = static_cast<char>((seen[static_cast<size_t>(done)] & 8) | 2);
        redundant_vars.push_back(done);
    }
    return true;
}

void Solver::analyze(std::vector<int> &learnt, int &bt_level, std::uint32_t &lbd, std::vector<i64> &hints) {
    learnt.clear();
    learnt.push_back(-1);
    int pathC = 0, p = -1;
    int idx = static_cast<int>(trail.size()) - 1;
    auto &buf = analysis_lits;
    auto &resolved = analysis_resolved;
    resolved.clear();
    bool first = true;
    do {
        if (first) {
            reason_lits(conf_lit, conf_r, buf);
            if (conf_r.kind == R_CLAUSE)
                bump_cact(static_cast<std::uint32_t>(conf_r.a), static_cast<float>(cla_inc));
        } else {
            const Reason &r = rsn[static_cast<size_t>(litvar(p))];
            reason_lits(p, r, buf);
            if (r.kind == R_CLAUSE)
                bump_cact(static_cast<std::uint32_t>(r.a), static_cast<float>(cla_inc));
        }
        for (int q : buf) {
            const int var = litvar(q);
            if (!first && var == litvar(p))
                continue;
            if (!seen[static_cast<size_t>(var)] && lvl[static_cast<size_t>(var)] > 0) {
                seen[static_cast<size_t>(var)] = 1;
                bump(var);
                if (lvl[static_cast<size_t>(var)] >= dl())
                    pathC++;
                else
                    learnt.push_back(q);
            }
        }
        first = false;
        while (!seen[static_cast<size_t>(litvar(trail[static_cast<size_t>(idx)]))])
            idx--;
        p = trail[static_cast<size_t>(idx)];
        idx--;
        seen[static_cast<size_t>(litvar(p))] = 0;
        pathC--;
        if (pathC > 0 && lrat)
            resolved.push_back(litvar(p));
    } while (pathC > 0);
    learnt[0] = p ^ 1;
    seen[static_cast<size_t>(litvar(p))] = 1;

    auto &red = analysis_redundant;
    red.clear();
    abstract_levels = 0;
    for (int l : learnt)
        abstract_levels |= 1u << (lvl[static_cast<size_t>(litvar(l))] & 31);
    size_t j = 1;
    for (size_t i = 1; i < learnt.size(); i++) {
        const int var = litvar(learnt[i]);
        if (rsn[static_cast<size_t>(var)].kind == R_DEC || !lit_redundant(learnt[i], red)) {
            learnt[j++] = learnt[i];
        } else {
            st.minimised++;
            red.push_back(var);
        }
    }
    auto &cleared = analysis_clear;
    cleared.clear();
    for (size_t i = 0; i < learnt.size(); i++)
        cleared.push_back(litvar(learnt[i]));
    learnt.resize(j);

    if (lrat) {
        std::vector<int> vars = resolved;
        for (int x : red)
            if (x >= 0 && (seen[static_cast<size_t>(x)] & 7) != 3)
                vars.push_back(x);
        std::sort(vars.begin(), vars.end(), [&](int a, int b) {
            return tpos[static_cast<size_t>(a)] < tpos[static_cast<size_t>(b)];
        });
        vars.erase(std::unique(vars.begin(), vars.end()), vars.end());
        collect_hints(vars, conf_lit, conf_r, hints);
    }
    for (int x : red)
        seen[static_cast<size_t>(x >= 0 ? x : ~x)] = 0;
    for (int x : cleared)
        seen[static_cast<size_t>(x)] = 0;

    bt_level = 0;
    if (learnt.size() > 1) {
        size_t maxi = 1;
        for (size_t i = 2; i < learnt.size(); i++)
            if (lvl[static_cast<size_t>(litvar(learnt[i]))] > lvl[static_cast<size_t>(litvar(learnt[maxi]))])
                maxi = i;
        std::swap(learnt[1], learnt[maxi]);
        bt_level = lvl[static_cast<size_t>(litvar(learnt[1]))];
    }
    // LBD counts distinct decision levels. A wrap starts a new epoch.
    if (++stamp == 0) {
        std::fill(level_stamp.begin(), level_stamp.end(), 0);
        stamp = 1;
    }
    lbd = 0;
    for (int l : learnt) {
        const size_t level = static_cast<size_t>(lvl[litvar(l)]);
        if (level >= level_stamp.size())
            level_stamp.resize(level + 1);
        if (level_stamp[level] != stamp) {
            level_stamp[level] = stamp;
            ++lbd;
        }
    }
}

void Solver::analyze_final(int conflict_lit, const Reason &conflict_r, std::vector<int> &out, std::vector<i64> &hints) {
    out.clear();
    hints.clear();
    if (dl() == 0)
        return;
    std::vector<int> buf, resolved, marked;
    auto mark_clause = [&](int lit, const Reason &r, int skipvar) {
        reason_lits(lit, r, buf);
        for (int q : buf) {
            const int qv = litvar(q);
            if (qv == skipvar || lvl[static_cast<size_t>(qv)] == 0 || seen[static_cast<size_t>(qv)])
                continue;
            seen[static_cast<size_t>(qv)] = 1;
            marked.push_back(qv);
        }
    };
    mark_clause(conflict_lit, conflict_r, -1);
    const size_t start = static_cast<size_t>(trail_lim[0]);
    for (size_t i = trail.size(); i-- > start;) {
        const int var = litvar(trail[i]);
        if (!seen[static_cast<size_t>(var)])
            continue;
        if (rsn[static_cast<size_t>(var)].kind == R_DEC) {
            out.push_back(trail[i] ^ 1);
        } else {
            resolved.push_back(var);
            mark_clause(trail[i], rsn[static_cast<size_t>(var)], var);
        }
    }
    std::reverse(resolved.begin(), resolved.end());
    if (lrat)
        collect_hints(resolved, conflict_lit, conflict_r, hints);
    for (int x : marked)
        seen[static_cast<size_t>(x)] = 0;
}

void Solver::emit_level0_units() {
    if (!lrat || dl() > 0)
        return;
    std::vector<int> buf;
    std::vector<i64> hints;
    for (; units_done < trail.size(); units_done++) {
        const int lit = trail[units_done];
        const int var = litvar(lit);
        const Reason r = rsn[static_cast<size_t>(var)];
        if (r.kind == R_UNIT || r.kind == R_PIN)
            continue;
        reason_lits(lit, r, buf);
        hints.clear();
        for (int q : buf)
            if (litvar(q) != var)
                hints.push_back(unit_id[static_cast<size_t>(litvar(q))]);
        hints.push_back(reason_id(lit, r));
        unit_id[static_cast<size_t>(var)] = proof->add({lit}, hints);
    }
}

void Solver::final_empty() {
    if (!lrat)
        return;
    emit_level0_units();
    std::vector<int> buf;
    reason_lits(conf_lit, conf_r, buf);
    std::vector<i64> hints;
    for (int q : buf)
        hints.push_back(unit_id[static_cast<size_t>(litvar(q))]);
    hints.push_back(reason_id(conf_lit, conf_r));
    proof->add({}, hints);
}

bool Solver::add_clause_level0(std::vector<int> lits, i64 id, bool protect_lrat) {
    std::sort(lits.begin(), lits.end());
    lits.erase(std::unique(lits.begin(), lits.end()), lits.end());
    for (size_t i = 1; i < lits.size(); i++)
        if (lits[i] == (lits[i - 1] ^ 1)) {
            if (lrat && id > 0 && opt.eager_lrat_del) {
                proof->del({id});
                st.lrat_dels++;
            }
            return true;
        }
    size_t open = 0;
    for (size_t i = 0; i < lits.size(); i++) {
        const int v = value(lits[i]);
        if (v > 0) {
            if (lrat && id > 0 && opt.eager_lrat_del) {
                proof->del({id});
                st.lrat_dels++;
            }
            return true;
        }
        if (v == 0)
            std::swap(lits[open++], lits[i]);
    }
    if (lits.empty())
        return false;
    if (lits.size() == 1) {
        if (open == 0) {
            if (lrat) {
                std::vector<i64> hints{unit_id[static_cast<size_t>(litvar(lits[0]))], id};
                proof->add({}, hints);
            }
            return false;
        }
        unit_id[static_cast<size_t>(litvar(lits[0]))] = id;
        Reason r;
        r.kind = R_UNIT;
        assign(lits[0], r);
        return true;
    }
    const std::uint32_t cr = alloc_clause(lits, id, static_cast<std::uint32_t>(std::min<size_t>(lits.size(), 255)));
    if (protect_lrat)
        arena[cr + 1] |= 8u;
    learnts.push_back(cr);
    watches[static_cast<size_t>(lits[0])].push_back(Watch{cr, lits[1]});
    watches[static_cast<size_t>(lits[1])].push_back(Watch{cr, lits[0]});
    Reason r;
    r.kind = R_CLAUSE;
    r.a = static_cast<std::int32_t>(cr);
    if (open == 0) {
        conf_lit = lits[0];
        conf_r = r;
        final_empty();
        return false;
    }
    if (open == 1)
        assign(lits[0], r);
    return true;
}

bool Solver::probe_and_add(const std::vector<int> &cand, bool &unsat) {
    unsat = false;
    std::vector<int> open;
    for (int l : cand) {
        const int v = value(l);
        if (v > 0)
            return false;
        if (v == 0)
            open.push_back(l);
    }
    std::sort(open.begin(), open.end());
    open.erase(std::unique(open.begin(), open.end()), open.end());
    if (open.empty())
        return false;
    trail_lim.push_back(static_cast<int>(trail.size()));
    Reason dec;
    dec.kind = R_DEC;
    for (int l : open) {
        if (value(l) != 0)
            continue;
        assign(l ^ 1, dec);
    }
    if (propagate()) {
        backtrack(0);
        return false;
    }
    std::vector<int> subset;
    std::vector<i64> hints;
    analyze_final(conf_lit, conf_r, subset, hints);
    backtrack(0);
    const i64 id = proof->add(subset, hints);
    st.kempe_learned++;
    if (subset.empty()) {
        unsat = true;
        return true;
    }
    if (!add_clause_level0(subset, id))
        unsat = true;
    return true;
}

void Solver::generalise(const std::vector<int> &learnt, std::uint32_t lbd) {
    if (pending.size() > 4000 || lbd > 8 || learnt.size() > 48)
        return;
    std::vector<int> base(learnt);
    std::sort(base.begin(), base.end());
    auto push = [&](std::vector<int> img, bool kempe) {
        std::sort(img.begin(), img.end());
        if (img == base)
            return;
        if (!lrat) {
            if (kempe)
                st.kempe_learned++;
            else
                st.aut_learned++;
            size_t open = 0;
            for (size_t i = 0; i < img.size(); i++)
                if (value(img[i]) >= 0)
                    std::swap(img[open++], img[i]);
            if (open >= 2) {
                const std::uint32_t cr = alloc_clause(img, 0, lbd);
                learnts.push_back(cr);
                watches[static_cast<size_t>(img[0])].push_back(Watch{cr, img[1]});
                watches[static_cast<size_t>(img[1])].push_back(Watch{cr, img[0]});
                return;
            }
        }
        pending.push_back(std::move(img));
    };
    if (opt.kempe && opt.swap_colours.size() >= 2) {
        Mask used = 0;
        for (int l : learnt)
            used = static_cast<Mask>(used | (1u << cof[static_cast<size_t>(litvar(l))]));
        for (size_t x = 0; x < opt.swap_colours.size(); x++)
            for (size_t y = x + 1; y < opt.swap_colours.size(); y++) {
                const int a = opt.swap_colours[x], b = opt.swap_colours[y];
                if (!((used >> a) & 1u) && !((used >> b) & 1u))
                    continue;
                std::vector<int> img;
                for (int l : learnt) {
                    const int var = litvar(l);
                    int c = cof[static_cast<size_t>(var)];
                    c = c == a ? b : (c == b ? a : c);
                    img.push_back(mklit(vof[static_cast<size_t>(var)] * k + c, litneg(l)));
                }
                push(std::move(img), true);
            }
    }
    for (const auto &perm : opt.vertex_auts) {
        std::vector<int> img;
        for (int l : learnt) {
            const int var = litvar(l);
            img.push_back(
                mklit(perm[static_cast<size_t>(vof[static_cast<size_t>(var)])] * k + cof[static_cast<size_t>(var)],
                      litneg(l)));
        }
        push(std::move(img), false);
    }
}

void Solver::sweep_satisfied_level0() {
    if (dl() != 0)
        return;
    std::vector<i64> ids;
    bool any = false;
    for (std::uint32_t cr : learnts) {
        if (cdeleted(cr) || (arena[cr + 1] & 8u) != 0)
            continue;
        const int l0 = static_cast<int>(clits(cr)[0]);
        const Reason &r0 = rsn[static_cast<size_t>(litvar(l0))];
        if (value(l0) > 0 && r0.kind == R_CLAUSE && static_cast<std::uint32_t>(r0.a) == cr)
            continue;
        const std::uint32_t *L = clits(cr);
        const std::uint32_t sz = csize(cr);
        bool sat0 = false;
        for (std::uint32_t i = 0; i < sz; i++) {
            const int lit = static_cast<int>(L[i]);
            if (value(lit) > 0 && lvl[static_cast<size_t>(litvar(lit))] == 0) {
                sat0 = true;
                break;
            }
        }
        if (sat0) {
            arena[cr + 1] |= 2u;
            wasted += HDR + sz;
            any = true;
            if (lrat) {
                const i64 id = cid(cr);
                if (id > 0)
                    ids.push_back(id);
            }
        }
    }
    if (lrat && !ids.empty()) {
        proof->del(ids);
        st.lrat_dels += ids.size();
    }
    if (any) {
        learnts.erase(std::remove_if(learnts.begin(), learnts.end(),
                                     [&](std::uint32_t cr) {
                                         return cdeleted(cr);
                                     }),
                      learnts.end());
        for (auto &ws : watches)
            ws.erase(std::remove_if(ws.begin(), ws.end(),
                                    [&](const Watch &w) {
                                        return cdeleted(w.cref);
                                    }),
                     ws.end());
        if (wasted * 2 > arena.size())
            collect_garbage();
    }
}

bool Solver::restart_work(const std::vector<int> &assumptions) {
    (void)assumptions;
    if (opt.pool) {
        std::vector<std::vector<int>> in;
        {
            std::lock_guard<std::mutex> lock(opt.pool->m);
            for (; pool_read < opt.pool->clauses.size(); pool_read++)
                if (opt.pool->source_thread[pool_read] != opt.thread_id)
                    in.push_back(opt.pool->clauses[pool_read]);
        }
        for (auto &c : in) {
            st.imported++;
            if (!add_clause_level0(c, 0))
                return false;
        }
    }
    std::vector<std::vector<int>> work;
    work.swap(pending);
    for (auto &c : work) {
        if (lrat) {
            bool unsat = false;
            if (!propagate()) {
                final_empty();
                return false;
            }
            emit_level0_units();
            probe_and_add(c, unsat);
            if (unsat)
                return false;
        } else {
            if (!add_clause_level0(c, 0))
                return false;
        }
    }
    if (!propagate()) {
        final_empty();
        return false;
    }
    emit_level0_units();
    if (lrat && opt.eager_lrat_del)
        sweep_satisfied_level0();
    return true;
}

void Solver::reduce_db() {
    st.reductions++;
    if (lrat && opt.eager_lrat_del && dl() == 0)
        sweep_satisfied_level0();
    std::vector<std::uint32_t> cand;
    for (std::uint32_t cr : learnts) {
        if (cdeleted(cr) || (arena[cr + 1] & 8u) != 0)
            continue;
        const int l0 = static_cast<int>(clits(cr)[0]);
        const Reason &r = rsn[static_cast<size_t>(litvar(l0))];
        if (value(l0) > 0 && r.kind == R_CLAUSE && static_cast<std::uint32_t>(r.a) == cr)
            continue;
        if (clbd(cr) <= 2)
            continue;
        cand.push_back(cr);
    }
    std::sort(cand.begin(), cand.end(), [&](std::uint32_t a, std::uint32_t b) {
        if (clbd(a) != clbd(b))
            return clbd(a) > clbd(b);
        return cact(a) < cact(b);
    });
    const size_t target = cand.size() / 2;
    std::vector<i64> ids;
    for (size_t i = 0; i < target; i++) {
        const std::uint32_t cr = cand[i];
        arena[cr + 1] |= 2u;
        wasted += HDR + csize(cr);
        if (lrat)
            ids.push_back(cid(cr));
    }
    if (lrat && !ids.empty()) {
        proof->del(ids);
        st.lrat_dels += ids.size();
    }
    learnts.erase(std::remove_if(learnts.begin(), learnts.end(),
                                 [&](std::uint32_t cr) {
                                     return cdeleted(cr);
                                 }),
                  learnts.end());
    for (auto &ws : watches)
        ws.erase(std::remove_if(ws.begin(), ws.end(),
                                [&](const Watch &w) {
                                    return cdeleted(w.cref);
                                }),
                 ws.end());
    max_learnts = max_learnts + max_learnts / 10;
    if (wasted * 2 > arena.size())
        collect_garbage();
}

void Solver::collect_garbage() {
    std::vector<std::uint32_t> na;
    na.reserve(arena.size() - wasted + 16);
    for (std::uint32_t &cr : learnts) {
        const std::uint32_t ncr = static_cast<std::uint32_t>(na.size());
        na.insert(na.end(), arena.begin() + cr, arena.begin() + cr + HDR + csize(cr));
        arena[cr + 4] = ncr;
        arena[cr + 1] |= 4u;
        cr = ncr;
    }
    for (int lit : trail) {
        Reason &r = rsn[static_cast<size_t>(litvar(lit))];
        if (r.kind == R_CLAUSE) {
            const std::uint32_t old = static_cast<std::uint32_t>(r.a);
            r.a = static_cast<std::int32_t>(arena[old + 4]);
        }
    }
    arena.swap(na);
    wasted = 0;
    for (auto &ws : watches)
        ws.clear();
    for (std::uint32_t cr : learnts) {
        const std::uint32_t *L = clits(cr);
        watches[L[0]].push_back(Watch{cr, static_cast<int>(L[1])});
        watches[L[1]].push_back(Watch{cr, static_cast<int>(L[0])});
    }
}

// ------------------------------------------------------------------------------------------------
void Solver::heap_insert(int var) {
    heap_pos[static_cast<size_t>(var)] = static_cast<int>(heap.size());
    heap.push_back(var);
    heap_up(static_cast<int>(heap.size()) - 1);
}

void Solver::heap_up(int i) {
    const int x = heap[static_cast<size_t>(i)];
    while (i > 0) {
        const int p = (i - 1) >> 1;
        if (act[static_cast<size_t>(heap[static_cast<size_t>(p)])] >= act[static_cast<size_t>(x)])
            break;
        heap[static_cast<size_t>(i)] = heap[static_cast<size_t>(p)];
        heap_pos[static_cast<size_t>(heap[static_cast<size_t>(i)])] = i;
        i = p;
    }
    heap[static_cast<size_t>(i)] = x;
    heap_pos[static_cast<size_t>(x)] = i;
}

void Solver::heap_down(int i) {
    const int x = heap[static_cast<size_t>(i)];
    const int sz = static_cast<int>(heap.size());
    while (true) {
        int c = 2 * i + 1;
        if (c >= sz)
            break;
        if (c + 1 < sz
            && act[static_cast<size_t>(heap[static_cast<size_t>(c + 1)])]
                   > act[static_cast<size_t>(heap[static_cast<size_t>(c)])])
            c++;
        if (act[static_cast<size_t>(heap[static_cast<size_t>(c)])] <= act[static_cast<size_t>(x)])
            break;
        heap[static_cast<size_t>(i)] = heap[static_cast<size_t>(c)];
        heap_pos[static_cast<size_t>(heap[static_cast<size_t>(i)])] = i;
        i = c;
    }
    heap[static_cast<size_t>(i)] = x;
    heap_pos[static_cast<size_t>(x)] = i;
}

int Solver::heap_pop() {
    const int top = heap[0];
    heap_pos[static_cast<size_t>(top)] = -1;
    const int last = heap.back();
    heap.pop_back();
    if (!heap.empty()) {
        heap[0] = last;
        heap_pos[static_cast<size_t>(last)] = 0;
        heap_down(0);
    }
    return top;
}

void Solver::bump(int var) {
    double &a = act[static_cast<size_t>(var)];
    a += var_inc;
    if (a > 1e100) {
        for (double &x : act)
            x *= 1e-100;
        var_inc *= 1e-100;
    }
    if (heap_pos[static_cast<size_t>(var)] >= 0)
        heap_up(heap_pos[static_cast<size_t>(var)]);
}

int Solver::pick_branch() {
    if (opt.random_top > 0 && dl() < opt.random_top) {
        int best = 1 << 20;
        std::vector<int> cand;
        for (int v = 0; v < n; v++) {
            if (colour[static_cast<size_t>(v)] >= 0)
                continue;
            const int sz = popc32(dom[static_cast<size_t>(v)]);
            if (sz < best) {
                best = sz;
                cand.clear();
            }
            if (sz == best)
                cand.push_back(v);
        }
        if (!cand.empty()) {
            std::partial_sort(cand.begin(), cand.begin() + std::min<size_t>(8, cand.size()), cand.end(),
                              [&](int a, int b) {
                                  return g.deg[static_cast<size_t>(a)] > g.deg[static_cast<size_t>(b)];
                              });
            const int v = cand[rng.below(static_cast<unsigned>(std::min<size_t>(8, cand.size())))];
            unsigned d = dom[static_cast<size_t>(v)];
            int pick = static_cast<int>(rng.below(static_cast<unsigned>(popc32(d))));
            while (pick-- > 0)
                d &= d - 1;
            return mklit(v * k + ctz32(d), false);
        }
    }
    if (opt.branch == 1) {
        std::array<const u64 *, kMaxColours> planes{};
        for (int c = 0; c < k; c++)
            planes[static_cast<size_t>(c)] = &avail[static_cast<size_t>(c) * W];
        vertical_count(planes.data(), k, W, branch_zero.data(), branch_unit.data(), branch_pair.data(),
                       branch_triple.data());
        for (const std::vector<u64> *mask : {&branch_pair, &branch_triple}) {
            int best = -1;
            double best_score = -1;
            for (int i = 0; i < Wn; i++) {
                u64 m = (*mask)[static_cast<size_t>(i)];
                while (m) {
                    const int v = i * 64 + ctz64(m);
                    m &= m - 1;
                    if (colour[static_cast<size_t>(v)] >= 0)
                        continue;
                    for (unsigned d = dom[static_cast<size_t>(v)]; d; d &= d - 1) {
                        const int var = v * k + ctz32(d);
                        if (val[static_cast<size_t>(var)] == 0 && act[static_cast<size_t>(var)] > best_score) {
                            best_score = act[static_cast<size_t>(var)];
                            best = var;
                        }
                    }
                }
            }
            if (best >= 0) {
                const bool pos = opt.positive_phase || phase[static_cast<size_t>(best)];
                return mklit(best, !pos);
            }
        }
    }
    while (!heap.empty()) {
        const int var = heap[0];
        if (val[static_cast<size_t>(var)] != 0) {
            heap_pop();
            continue;
        }
        heap_pop();
        const bool pos = opt.positive_phase || phase[static_cast<size_t>(var)];
        return mklit(var, !pos);
    }
    return -1;
}

bool Solver::out_of_time() {
    if (opt.stop && opt.stop->load(std::memory_order_relaxed))
        return true;
    if (opt.time_limit > 0 && opt.timer && opt.timer->seconds() > opt.time_limit) {
        if (opt.stop)
            opt.stop->store(true);
        return true;
    }
    return false;
}

bool Solver::audit_planes() const {
    std::vector<const u64 *> planes(static_cast<size_t>(k));
    for (int c = 0; c < k; c++)
        planes[static_cast<size_t>(c)] = &avail[static_cast<size_t>(c) * W];
    std::vector<u64> z(static_cast<size_t>(W)), u1(static_cast<size_t>(W)), p2(static_cast<size_t>(W)),
        t3(static_cast<size_t>(W));
    vertical_count(planes.data(), k, W, z.data(), u1.data(), p2.data(), t3.data());
    for (int v = 0; v < n; v++) {
        Mask d = 0;
        for (int c = 0; c < k; c++)
            if (val[static_cast<size_t>(v * k + c)] >= 0)
                d = static_cast<Mask>(d | (1u << c));
        if (d != dom[static_cast<size_t>(v)])
            return false;
        const int cnt = popc32(d);
        const bool bz = (z[static_cast<size_t>(v >> 6)] >> (v & 63)) & 1ULL;
        const bool bu = (u1[static_cast<size_t>(v >> 6)] >> (v & 63)) & 1ULL;
        const bool bp = (p2[static_cast<size_t>(v >> 6)] >> (v & 63)) & 1ULL;
        const bool bt = (t3[static_cast<size_t>(v >> 6)] >> (v & 63)) & 1ULL;
        if (bz != (cnt == 0) || bu != (cnt == 1) || bp != (cnt == 2) || bt != (cnt == 3))
            return false;
    }
    return true;
}

// ------------------------------------------------------------------------------------------------
bool Solver::init_root(const std::vector<std::vector<int>> &extra_clauses) {
    if (root_initialized)
        return !root_unsat;
    root_initialized = true;
    Reason pin;
    pin.kind = R_PIN;
    for (size_t i = 0; i < cnf.pins.size(); i++) {
        const int d = cnf.pins[i];
        const int lit = mklit(std::abs(d) - 1, d < 0);
        pin.a = static_cast<std::int32_t>(i);
        const int v = value(lit);
        if (v > 0)
            continue;
        if (v < 0) {
            conf_lit = lit;
            conf_r = pin;
            final_empty();
            root_unsat = true;
            return false;
        }
        unit_id[static_cast<size_t>(litvar(lit))] = cnf.pin(static_cast<int>(i));
        assign(lit, pin);
    }
    if (!propagate()) {
        final_empty();
        root_unsat = true;
        return false;
    }
    emit_level0_units();
    if (!lrat) {
        for (const auto &c : extra_clauses) {
            if (!add_clause_level0(c, 0)) {
                root_unsat = true;
                return false;
            }
        }
        if (!propagate()) {
            root_unsat = true;
            return false;
        }
    }
    return true;
}

bool Solver::apply_assumptions(const std::vector<int> &assumptions, std::vector<int> &blocking_out, i64 *blocking_id) {
    assume_level = 0;
    for (size_t idx = 0; idx < assumptions.size(); idx++) {
        const int a = assumptions[idx];
        const int v = value(a);
        if (v > 0)
            continue;
        if (v < 0) {
            const int avar = litvar(a);
            if (lvl[static_cast<size_t>(avar)] == 0) {
                blocking_out = {a ^ 1};
                if (blocking_id)
                    *blocking_id = unit_id[static_cast<size_t>(avar)];
                backtrack(0);
                return false;
            }
            if (rsn[static_cast<size_t>(avar)].kind == R_DEC) {
                // Contradictory assumptions (both a and ~a in assumptions).
                blocking_out = {a ^ 1, a};
                backtrack(0);
                return false;
            }
            // Trace why ~a was implied at level > 0.
            std::vector<int> buf, resolved, marked;
            blocking_out.assign(1, a ^ 1);
            const Reason &ar = rsn[static_cast<size_t>(avar)];
            reason_lits(a ^ 1, ar, buf);
            for (int q : buf) {
                const int qv = litvar(q);
                if (qv == avar || lvl[static_cast<size_t>(qv)] == 0 || seen[static_cast<size_t>(qv)])
                    continue;
                seen[static_cast<size_t>(qv)] = 1;
                marked.push_back(qv);
            }
            const size_t start = static_cast<size_t>(trail_lim[0]);
            for (size_t i = static_cast<size_t>(tpos[static_cast<size_t>(avar)]); i-- > start;) {
                const int var = litvar(trail[i]);
                if (!seen[static_cast<size_t>(var)])
                    continue;
                if (rsn[static_cast<size_t>(var)].kind == R_DEC) {
                    blocking_out.push_back(trail[i] ^ 1);
                } else {
                    resolved.push_back(var);
                    reason_lits(trail[i], rsn[static_cast<size_t>(var)], buf);
                    for (int q : buf) {
                        const int qv = litvar(q);
                        if (qv == var || lvl[static_cast<size_t>(qv)] == 0 || seen[static_cast<size_t>(qv)])
                            continue;
                        seen[static_cast<size_t>(qv)] = 1;
                        marked.push_back(qv);
                    }
                }
            }
            std::reverse(resolved.begin(), resolved.end());
            std::vector<i64> hints;
            if (lrat)
                collect_hints(resolved, a ^ 1, ar, hints);
            for (int x : marked)
                seen[static_cast<size_t>(x)] = 0;
            backtrack(0);
            i64 bid = 0;
            if (lrat) {
                bid = proof->add(blocking_out, hints);
                if (blocking_id)
                    *blocking_id = bid;
            }
            if (!add_clause_level0(blocking_out, bid, lrat))
                blocking_out.clear();
            return false;
        }
        trail_lim.push_back(static_cast<int>(trail.size()));
        assume_level = dl();
        Reason dec;
        dec.kind = R_DEC;
        assign(a, dec);
        if (!propagate()) {
            std::vector<int> buf;
            reason_lits(conf_lit, conf_r, buf);
            int maxl = 0;
            for (int q : buf)
                maxl = std::max(maxl, lvl[static_cast<size_t>(litvar(q))]);
            if (maxl == 0) {
                backtrack(0);
                final_empty();
                blocking_out.clear();
                return false;
            }
            backtrack(maxl);
            std::vector<i64> hints;
            analyze_final(conf_lit, conf_r, blocking_out, hints);
            backtrack(0);
            i64 bid = 0;
            if (lrat) {
                bid = proof->add(blocking_out, hints);
                if (blocking_id)
                    *blocking_id = bid;
            }
            if (!add_clause_level0(blocking_out, bid, lrat))
                blocking_out.clear();
            return false;
        }
    }
    return true;
}

int Solver::solve() {
    std::vector<int> unused_core;
    return solve_assumptions({}, 0, unused_core, nullptr);
}

int Solver::solve_assumptions(const std::vector<int> &assumptions, u64 conflict_budget,
                              std::vector<int> &blocking_clause_out, i64 *blocking_id_out) {
    const int rc = solve_assumptions_impl(assumptions, conflict_budget, blocking_clause_out, blocking_id_out);
    if (rc == 20 && blocking_clause_out.empty())
        root_unsat = true;
    return rc;
}

int Solver::solve_assumptions_impl(const std::vector<int> &assumptions, u64 conflict_budget,
                                   std::vector<int> &blocking_clause_out, i64 *blocking_id_out) {
    blocking_clause_out.clear();
    if (blocking_id_out)
        *blocking_id_out = 0;
    if (!init_root())
        return 20;
    if (n == 0)
        return 10;

    backtrack(0);
    assume_level = 0;
    if (!restart_work(assumptions)) {
        final_empty();
        return 20;
    }
    if (!apply_assumptions(assumptions, blocking_clause_out, blocking_id_out))
        return 20;

    int luby_idx = 0;
    u64 restart_limit = static_cast<u64>(luby(2.0, luby_idx) * opt.restart_base);
    u64 since_restart = 0, local_conflicts = 0;
    constexpr int kQueue = 50;
    std::uint32_t lbd_queue[kQueue] = {};
    int queue_fill = 0, queue_pos = 0;
    u64 queue_sum = 0;
    double global_lbd_sum = 0;
    u64 next_reduce = st.conflicts + 2000;
    bool focused = opt.restart_mode == 1;
    u64 mode_switch_at = st.conflicts + 3000, mode_len = 3000;
    std::vector<int> learnt, buf;
    std::vector<i64> hints;

    for (;;) {
        if (!propagate()) {
            st.conflicts++;
            local_conflicts++;
            since_restart++;
            reason_lits(conf_lit, conf_r, buf);
            int maxl = 0;
            for (int q : buf)
                maxl = std::max(maxl, lvl[static_cast<size_t>(litvar(q))]);
            if (maxl == 0) {
                backtrack(0);
                final_empty();
                blocking_clause_out.clear();
                return 20;
            }
            if (maxl <= assume_level) {
                backtrack(maxl);
                analyze_final(conf_lit, conf_r, blocking_clause_out, hints);
                backtrack(0);
                i64 bid = 0;
                if (lrat) {
                    bid = proof->add(blocking_clause_out, hints);
                    if (blocking_id_out)
                        *blocking_id_out = bid;
                }
                if (!add_clause_level0(blocking_clause_out, bid, lrat))
                    blocking_clause_out.clear();
                return 20;
            }
            if (maxl < dl())
                backtrack(maxl);
            int bt = 0;
            std::uint32_t lbd = 0;
            analyze(learnt, bt, lbd, hints);
            global_lbd_sum += lbd;
            if (queue_fill == kQueue)
                queue_sum -= lbd_queue[queue_pos];
            else
                queue_fill++;
            lbd_queue[queue_pos] = lbd;
            queue_sum += lbd;
            queue_pos = (queue_pos + 1) % kQueue;
            if (opt.restart_mode == 2 && st.conflicts >= mode_switch_at) {
                focused = !focused;
                mode_len = mode_len + mode_len / 2;
                mode_switch_at = st.conflicts + mode_len;
            }
            // A unit clause is globally valid and uses the existing reapply path.
            // Nonunit learning must not remove the active assumption prefix.
            backtrack(learnt.size() == 1 ? 0 : std::max(bt, assume_level));
            i64 id = 0;
            if (lrat)
                id = proof->add(learnt, hints);
            st.learned++;
            if (learnt.size() == 1) {
                if (!add_clause_level0(learnt, id)) {
                    final_empty();
                    blocking_clause_out.clear();
                    return 20;
                }
                if (!propagate()) {
                    final_empty();
                    blocking_clause_out.clear();
                    return 20;
                }
                emit_level0_units();
                if (!apply_assumptions(assumptions, blocking_clause_out, blocking_id_out))
                    return 20;
            } else {
                const std::uint32_t cr = alloc_clause(learnt, id, lbd);
                learnts.push_back(cr);
                watches[static_cast<size_t>(learnt[0])].push_back(Watch{cr, learnt[1]});
                watches[static_cast<size_t>(learnt[1])].push_back(Watch{cr, learnt[0]});
                Reason r;
                r.kind = R_CLAUSE;
                r.a = static_cast<std::int32_t>(cr);
                assign(learnt[0], r);
            }
            var_inc *= 1.0 / 0.95;
            cla_inc *= 1.0 / 0.999;
            if (cla_inc > 1e20) {
                for (std::uint32_t cr : learnts)
                    set_cact(cr, cact(cr) * 1e-20f);
                cla_inc *= 1e-20;
            }
            generalise(learnt, lbd);
            if (opt.pool && !lrat && lbd <= 3 && learnt.size() <= 12) {
                std::lock_guard<std::mutex> lock(opt.pool->m);
                opt.pool->clauses.push_back(learnt);
                opt.pool->source_thread.push_back(opt.thread_id);
            }
            if (conflict_budget > 0 && local_conflicts >= conflict_budget) {
                backtrack(0);
                return 0;
            }
            if ((st.conflicts & 255) == 0 && out_of_time()) {
                backtrack(0);
                return 0;
            }
            continue;
        }
        if (dl() == 0)
            emit_level0_units();
        const bool due = focused ? (queue_fill == kQueue && since_restart >= kQueue
                                    && 0.8 * static_cast<double>(queue_sum) / kQueue
                                           > global_lbd_sum / static_cast<double>(local_conflicts))
                                 : (since_restart >= restart_limit);
        if (due || pending.size() > 2000) {
            backtrack(0);
            assume_level = 0;
            st.restarts++;
            since_restart = 0;
            queue_fill = 0;
            queue_pos = 0;
            queue_sum = 0;
            if (!focused) {
                luby_idx++;
                restart_limit = static_cast<u64>(luby(2.0, luby_idx) * opt.restart_base);
            }
            if (!restart_work(assumptions)) {
                final_empty();
                blocking_clause_out.clear();
                return 20;
            }
            if (!apply_assumptions(assumptions, blocking_clause_out, blocking_id_out))
                return 20;
            if (out_of_time()) {
                backtrack(0);
                return 0;
            }
            continue;
        }
        if (st.conflicts >= next_reduce) {
            reduce_db();
            next_reduce = st.conflicts + 2000 + 300 * st.reductions;
        }
        const int dec = pick_branch();
        if (dec < 0) {
            colouring = colour;
            backtrack(0);
            return 10;
        }
        st.decisions++;
        if ((st.decisions & 1023) == 0 && out_of_time()) {
            backtrack(0);
            return 0;
        }
        trail_lim.push_back(static_cast<int>(trail.size()));
        Reason r;
        r.kind = R_DEC;
        assign(dec, r);
    }
}

} // namespace sc
