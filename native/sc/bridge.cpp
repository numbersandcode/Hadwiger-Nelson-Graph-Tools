// Deg_B = 3 bridge / triangle site detector.
#include "bridge.hpp"

#include "run.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>

namespace sc {

bool read_vtx(const std::string &path, int universe_n, std::vector<int> &base, std::string &err) {
    std::ifstream in(path);
    if (!in) {
        err = "cannot read " + path;
        return false;
    }
    std::string tok;
    while (in >> tok) {
        if (tok[0] == '#') {
            std::string rest;
            std::getline(in, rest);
            continue;
        }
        char *end = nullptr;
        const long long x = std::strtoll(tok.c_str(), &end, 10);
        if (*end != 0 || x < 0 || x >= universe_n) {
            err = path + ": bad vertex \"" + tok + "\" (universe has " + std::to_string(universe_n) + " vertices)";
            return false;
        }
        base.push_back(static_cast<int>(x));
    }
    std::vector<int> s(base);
    std::sort(s.begin(), s.end());
    if (std::adjacent_find(s.begin(), s.end()) != s.end()) {
        err = path + ": duplicate vertex";
        return false;
    }
    return true;
}

BridgeReport detect_bridges(const Graph &U, const std::vector<int> &base, int min_contacts) {
    BridgeReport r;
    r.universe_n = U.n;
    r.base_n = static_cast<int>(base.size());
    std::vector<char> inB(static_cast<size_t>(U.n), 0);
    for (int b : base)
        inB[static_cast<size_t>(b)] = 1;
    r.degB.assign(static_cast<size_t>(U.n), 0);
    for (int x = 0; x < U.n; x++)
        for (int i = U.off[x]; i < U.off[x + 1]; i++)
            if (inB[static_cast<size_t>(U.nbr[static_cast<size_t>(i)])])
                r.degB[static_cast<size_t>(x)]++;
    std::vector<char> caught(static_cast<size_t>(U.n), 0);
    for (int x = 0; x < U.n; x++) {
        if (inB[static_cast<size_t>(x)])
            continue;
        const int d = r.degB[static_cast<size_t>(x)];
        if (d >= min_contacts)
            r.contacts4.push_back(x);
        if (d != 3)
            continue;
        r.deg3.push_back(x);
        std::vector<int> ext;
        for (int i = U.off[x]; i < U.off[x + 1]; i++) {
            const int y = U.nbr[static_cast<size_t>(i)];
            if (inB[static_cast<size_t>(y)])
                continue;
            if (r.degB[static_cast<size_t>(y)] >= 3) {
                r.bridges.push_back({x, y});
                caught[static_cast<size_t>(x)] = 1;
            }
            if (r.degB[static_cast<size_t>(y)] >= 2)
                ext.push_back(y);
        }
        for (size_t a = 0; a < ext.size(); a++)
            for (size_t b = a + 1; b < ext.size(); b++)
                if (U.adjacent(ext[a], ext[b])) {
                    r.triangles.push_back({x, ext[a], ext[b]});
                    caught[static_cast<size_t>(x)] = 1;
                }
    }
    for (int x = 0; x < U.n; x++)
        if (caught[static_cast<size_t>(x)])
            r.caught.push_back(x);
    return r;
}

Graph induced_subgraph(const Graph &U, const std::vector<int> &verts) {
    std::vector<int> id(static_cast<size_t>(U.n), -1);
    for (size_t i = 0; i < verts.size(); i++)
        id[static_cast<size_t>(verts[i])] = static_cast<int>(i);
    Graph g;
    g.n = static_cast<int>(verts.size());
    for (const auto &[a, b] : U.edges)
        if (id[static_cast<size_t>(a)] >= 0 && id[static_cast<size_t>(b)] >= 0)
            g.edges.push_back({id[static_cast<size_t>(a)], id[static_cast<size_t>(b)]});
    build_graph(g);
    return g;
}

int bridge_cli(const std::string &universe_path, const std::string &vtx_path, const BridgeCliOptions &opt) {
    Graph U;
    std::string err;
    if (!read_edges(universe_path, U, err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 2;
    }
    build_graph(U, 0);
    std::vector<int> base;
    if (!read_vtx(vtx_path, U.n, base, err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 2;
    }
    const BridgeReport r = detect_bridges(U, base);
    auto verdict = [&](const std::vector<int> &site) -> std::string {
        if (!opt.solve)
            return "";
        std::vector<int> verts(base);
        verts.insert(verts.end(), site.begin(), site.end());
        const Graph g = induced_subgraph(U, verts);
        RunConfig cfg;
        cfg.k = opt.k;
        cfg.threads = opt.threads;
        cfg.time_limit = opt.time_per_site;
        const RunResult res = run_solver(g, cfg);
        return std::string(" verdict=")
               + (res.status == 10   ? "COLOURABLE"
                  : res.status == 20 ? "NOT_COLOURABLE"
                                     : "TIMEOUT");
    };
    int printed = 0;
    if (!opt.quiet) {
        for (int x : r.deg3) {
            if (printed++ >= opt.max_print)
                break;
            std::printf("DEG3 x=%d deg_B=3 deg_U=%d\n", x, U.deg[static_cast<size_t>(x)]);
        }
        for (const auto &[x, y] : r.bridges) {
            if (printed++ >= opt.max_print)
                break;
            std::printf("BRIDGE x=%d y=%d deg_B(x)=3 deg_B(y)=%d deg_x_in_B+xy=4 cross_edges=%d%s\n", x, y,
                        r.degB[static_cast<size_t>(y)], 3 + r.degB[static_cast<size_t>(y)], verdict({x, y}).c_str());
        }
        for (const auto &t : r.triangles) {
            if (printed++ >= opt.max_print)
                break;
            std::printf("TRIANGLE x=%d y=%d z=%d deg_B=3,%d,%d deg_x_in_B+xyz=5 cross_edges=%d%s\n", t[0], t[1], t[2],
                        r.degB[static_cast<size_t>(t[1])], r.degB[static_cast<size_t>(t[2])],
                        3 + r.degB[static_cast<size_t>(t[1])] + r.degB[static_cast<size_t>(t[2])],
                        verdict({t[0], t[1], t[2]}).c_str());
        }
    }
    std::printf(
        "BRIDGES universe_n=%d universe_m=%zu base_n=%d contacts4=%zu deg3=%zu bridges=%zu triangles=%zu deg3_caught=%zu\n",
        r.universe_n, U.edges.size(), r.base_n, r.contacts4.size(), r.deg3.size(), r.bridges.size(), r.triangles.size(),
        r.caught.size());
    return 0;
}

} // namespace sc
