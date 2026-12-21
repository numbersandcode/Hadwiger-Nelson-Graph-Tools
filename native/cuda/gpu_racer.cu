// CUDA colouring search with one warp per walker. Check every candidate on the CPU.

#include "cli_numbers.hpp"
#include "common.hpp"
#include "graph.hpp"
#include "lan_coord.hpp"
#include "proc_priority.hpp"
#include "run.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace {

inline void store_stop_flag(int *p, int val) {
#ifdef _WIN32
    static_assert(sizeof(LONG) == sizeof(int), "LONG/int width mismatch");
    InterlockedExchange(reinterpret_cast<volatile LONG *>(p), static_cast<LONG>(val));
#else
    __atomic_store_n(p, val, __ATOMIC_RELEASE);
#endif
}

#define CUDA_CHECK(call)                                                                                               \
    do {                                                                                                               \
        cudaError_t err__ = (call);                                                                                    \
        if (err__ != cudaSuccess) {                                                                                    \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err__));             \
            std::exit(2);                                                                                              \
        }                                                                                                              \
    } while (0)

__device__ __forceinline__ uint64_t xorshift64(uint64_t &s) {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
}

struct MoveCand {
    int delta;
    int v;
    int c;
    uint32_t tie;
};

__device__ __forceinline__ void conf_add(int v, int *conf_verts, int *conf_pos, int &nconf) {
    if (conf_pos[v] < 0) {
        conf_pos[v] = nconf;
        conf_verts[nconf++] = v;
    }
}

__device__ __forceinline__ void conf_rem(int v, int *conf_verts, int *conf_pos, int &nconf) {
    const int p = conf_pos[v];
    if (p >= 0) {
        const int last = conf_verts[--nconf];
        conf_verts[p] = last;
        conf_pos[last] = p;
        conf_pos[v] = -1;
    }
}

__device__ __forceinline__ void record_zero_conflict(int wid, int n, const int *col, int harvest_cap,
                                                     int *d_found_walker, int *d_found_count, int *d_out_cols,
                                                     int *d_stop) {
    const int slot = atomicAdd(d_found_count, 1);
    if (slot < harvest_cap) {
        int *dst = d_out_cols + static_cast<size_t>(slot) * n;
        for (int v = 0; v < n; v++)
            dst[v] = col[v];
        if (slot == 0)
            atomicCAS(d_found_walker, -1, wid);
    }
    if (slot + 1 >= harvest_cap) {
        atomicExch_system(d_stop, 1);
    }
}

// A walker owns its row. The host selects the minimum after synchronization.
struct WalkerHistory {
    uint64_t since_improvement;
    uint32_t bumps, restarts;
    uint64_t rng[32];
};

__device__ __forceinline__ void save_best(int n, const int *col, int *best) {
    if (best)
        for (int v = 0; v < n; ++v)
            best[v] = col[v];
}

// 1 warp (32 threads) per walker block: zero __syncthreads() overhead, warp-shuffle reduction,
// exact O(nconf) conflicted-vertex queue (capped at 512 on high-conflict plateaus),
// DLS per-vertex penalty weights + 2-hop/3-hop Ruin-and-Recreate + 20% deep-basin shake + multi-seed --init-col.
__global__ void
kempe_tabu_kernel(int n, int k, uint64_t max_iters, uint64_t seed, int harvest_cap, int warm_walkers, int n_init_cols,
                  int dls_mode, bool wide_shake, const int *__restrict__ off, const int *__restrict__ nbr,
                  const uint16_t *__restrict__ rootdom, const int *__restrict__ d_init_cols, bool use_shmem,
                  int *__restrict__ g_col, int16_t *__restrict__ g_gamma, uint32_t *__restrict__ g_tabu,
                  int *__restrict__ g_bfs_q, uint8_t *__restrict__ g_inchain, int *__restrict__ g_conf_verts,
                  int *__restrict__ g_conf_pos, uint16_t *__restrict__ g_vweight, int *__restrict__ d_stop,
                  int *__restrict__ d_found_walker, int *__restrict__ d_found_count, int *__restrict__ d_out_cols,
                  WalkerHistory *__restrict__ history, int *__restrict__ d_best_col,
                  unsigned long long *__restrict__ d_total_moves, const int *__restrict__ d_reinit_mode,
                  int *__restrict__ d_walker_best_conf) {
    extern __shared__ int16_t shmem[];

    const int wid = blockIdx.x;
    const int lane = threadIdx.x; // 0..31 (single warp per walker)
    constexpr unsigned kFullMask = 0xffffffffu;

    int *col = g_col + static_cast<size_t>(wid) * n;
    int16_t *gamma = use_shmem ? shmem : (g_gamma + static_cast<size_t>(wid) * n * k);
    uint32_t *tabu = g_tabu + static_cast<size_t>(wid) * n * k;
    int *bfs_q = g_bfs_q + static_cast<size_t>(wid) * n;
    uint8_t *inchain = g_inchain + static_cast<size_t>(wid) * n;
    int *conf_verts = g_conf_verts + static_cast<size_t>(wid) * n;
    int *conf_pos = g_conf_pos + static_cast<size_t>(wid) * n;
    uint16_t *vweight = g_vweight + static_cast<size_t>(wid) * n;

    uint64_t rng = (seed + 1ULL) * 0x9E3779B97F4A7C15ULL + static_cast<uint64_t>(wid) * 0xBF58476D1CE4E5B9ULL +
                   static_cast<uint64_t>(lane) * 0x94D049BB133111EBULL + 1234567ULL;

    const bool warm_start = (d_init_cols != nullptr && n_init_cols > 0) && (wid < warm_walkers);
    const int *my_init_col = warm_start ? (d_init_cols + static_cast<size_t>(wid % n_init_cols) * n) : nullptr;
    // Varied perturbation radii: wid < n_init_cols exact copy of each seed; others span 0.05%..5% (+ 20% only when wide_shake).
    const int warm_p_denom = 2000;
    uint64_t warm_p_num = 0ULL;
    if (warm_start && wid >= n_init_cols) {
        const int tier = (wid / n_init_cols) % 10;
        if (tier < 4)
            warm_p_num = static_cast<uint64_t>(1 + tier * 2); // 0.05%..0.35%
        else if (tier < 7)
            warm_p_num = static_cast<uint64_t>(10 + (tier - 4) * 10); // 0.5%..1.5%
        else if (tier < 9 || !wide_shake)
            warm_p_num = static_cast<uint64_t>(40 + (tier - 7) * 30); // 2%..5%
        else
            warm_p_num = 400ULL; // 20% deep shake (n > 4096)
    }
    const bool use_dls = (dls_mode == 2) || (dls_mode == 1 && ((wid & 1) == 1));

    // Initialize colouring, tabu table, conf_pos, and vweight.
    const int rmode = d_reinit_mode[wid];
    auto &state = history[wid];
    int *own_best = d_best_col ? d_best_col + static_cast<size_t>(wid) * n : nullptr;
    if (rmode == 0)
        rng = state.rng[lane];
    for (int v = lane; v < n; v += 32) {
        const uint16_t d = rootdom[v];
        int opts[16], nopts = 0;
        for (int c = 0; c < k; c++) {
            if ((d >> c) & 1u)
                opts[nopts++] = c;
            if (rmode != 0)
                tabu[v * k + c] = 0;
        }
        int chosen = rmode == 2 ? 0 : col[v];
        if (rmode == 2) {
            if (warm_start && nopts > 0) {
                const int ic = my_init_col[v];
                if (ic >= 0 && ic < k && ((d >> ic) & 1u) &&
                    (nopts == 1 || warm_p_num == 0ULL ||
                     (xorshift64(rng) % static_cast<uint64_t>(warm_p_denom)) >= warm_p_num)) {
                    chosen = ic;
                } else {
                    chosen = opts[xorshift64(rng) % static_cast<uint64_t>(nopts)];
                }
            } else {
                chosen = nopts > 0 ? opts[xorshift64(rng) % static_cast<uint64_t>(nopts)] : 0;
            }
            vweight[v] = 1;
        } else if (rmode == 1) {
            if (chosen < 0 || chosen >= k || !((d >> chosen) & 1u)) {
                chosen = nopts > 0 ? opts[xorshift64(rng) % static_cast<uint64_t>(nopts)] : 0;
            }
            vweight[v] = 1;
        } else {
            if (chosen < 0 || chosen >= k || !((d >> chosen) & 1u)) {
                chosen = nopts > 0 ? opts[xorshift64(rng) % static_cast<uint64_t>(nopts)] : 0;
            }
        }
        col[v] = chosen;
        inchain[v] = 0;
        conf_pos[v] = -1;
    }
    for (int idx = lane; idx < n * k; idx += 32)
        gamma[idx] = 0;
    __syncwarp(kFullMask);

    // Compute initial gamma.
    for (int v = lane; v < n; v += 32) {
        for (int i = off[v]; i < off[v + 1]; i++) {
            const int w = nbr[i];
            gamma[v * k + col[w]]++;
        }
    }
    __syncwarp(kFullMask);

    int cur_conf = 0;
    int best_conf = 0;
    int nconf = 0;
    const uint64_t prior = rmode == 0 ? state.since_improvement : 0;
    uint64_t last_improve = 0;
    int stop_flag = 0;

    if (lane == 0) {
        // BFS-wave greedy initialization on large cold-start graphs (avoids random domain walls on geometric UDGs!).
        if (rmode == 2 && !warm_start && n > 1024) {
            for (int v = 0; v < n; v++) {
                inchain[v] = 0;
                const uint16_t d = rootdom[v];
                if ((d & (d - 1u)) == 0u) {
                    inchain[v] = 1; // pre-pinned singleton
                } else {
                    col[v] = -1;
                }
            }
            for (int idx = 0; idx < n * k; idx++)
                gamma[idx] = 0;
            for (int v = 0; v < n; v++) {
                if (col[v] >= 0) {
                    const int cv = col[v];
                    for (int i = off[v]; i < off[v + 1]; i++)
                        gamma[nbr[i] * k + cv]++;
                }
            }
            const int v_seed = static_cast<int>(xorshift64(rng) % static_cast<uint64_t>(n));
            for (int start_off = 0; start_off < n; start_off++) {
                int s = v_seed + start_off;
                if (s >= n)
                    s -= n;
                if (col[s] >= 0)
                    continue;
                int qh = 0, qt = 0;
                bfs_q[qt++] = s;
                inchain[s] = 1;
                while (qh < qt) {
                    const int v = bfs_q[qh++];
                    if (col[v] < 0) {
                        const uint16_t d = rootdom[v];
                        int best_g = 1 << 29;
                        int bc = 0;
                        uint32_t btie = 0xffffffffu;
                        for (int c = 0; c < k; c++) {
                            if (!((d >> c) & 1u))
                                continue;
                            const int gc = gamma[v * k + c];
                            const uint32_t tv = static_cast<uint32_t>(xorshift64(rng));
                            if (gc < best_g || (gc == best_g && tv < btie)) {
                                best_g = gc;
                                bc = c;
                                btie = tv;
                            }
                        }
                        col[v] = bc;
                        for (int i = off[v]; i < off[v + 1]; i++) {
                            const int w = nbr[i];
                            gamma[w * k + bc]++;
                            if (!inchain[w]) {
                                inchain[w] = 1;
                                bfs_q[qt++] = w;
                            }
                        }
                    } else {
                        for (int i = off[v]; i < off[v + 1]; i++) {
                            const int w = nbr[i];
                            if (!inchain[w]) {
                                inchain[w] = 1;
                                bfs_q[qt++] = w;
                            }
                        }
                    }
                }
            }
            for (int v = 0; v < n; v++)
                inchain[v] = 0;
        }
        int c2 = 0;
        for (int v = 0; v < n; v++) {
            const int gv = gamma[v * k + col[v]];
            if (gv > 0) {
                c2 += gv;
                conf_pos[v] = nconf;
                conf_verts[nconf++] = v;
            }
        }
        cur_conf = c2 / 2;
        best_conf = rmode == 0 ? d_walker_best_conf[wid] : INT_MAX;
        if (cur_conf < best_conf) {
            best_conf = cur_conf;
            save_best(n, col, own_best);
        }
        if (cur_conf == 0) {
            record_zero_conflict(wid, n, col, harvest_cap, d_found_walker, d_found_count, d_out_cols, d_stop);
            stop_flag = 1;
        }
    }
    cur_conf = __shfl_sync(kFullMask, cur_conf, 0);
    best_conf = __shfl_sync(kFullMask, best_conf, 0);
    nconf = __shfl_sync(kFullMask, nconf, 0);
    stop_flag = __shfl_sync(kFullMask, stop_flag, 0);

    const uint64_t stag_limit = (n / 4 < 500) ? 500ULL : ((n / 4 > 2500) ? 2500ULL : static_cast<uint64_t>(n / 4));
    uint32_t dls_bumps = rmode == 0 ? state.bumps : 0;
    uint32_t stag_count = rmode == 0 ? state.restarts : 0;

    uint64_t iter = 0;
    while (!stop_flag && (max_iters == 0 || iter < max_iters)) {
        __syncwarp(kFullMask);
        iter++;
        if ((iter & 255ULL) == 0) {
            if (lane == 0 && atomicAdd_system(d_stop, 0) != 0)
                stop_flag = 1;
            stop_flag = __shfl_sync(kFullMask, stop_flag, 0);
            if (stop_flag)
                break;
        }

        // Dynamic stagnation recovery: cycle 2-hop R&R, Kempe-chain, 3-hop wide-patch R&R (150..400v),
        // and 20% deep-basin BFS shake (jumps across r<=2 LRAT-locked basins!).
        int do_stag = 0;
        if (lane == 0 && (prior + iter - last_improve > stag_limit))
            do_stag = 1;
        do_stag = __shfl_sync(kFullMask, do_stag, 0);
        if (do_stag) {
            if (lane == 0) {
                stag_count++;
                if (nconf > 0 && k >= 2) {
                    const int v0 = conf_verts[xorshift64(rng) % static_cast<uint64_t>(nconf)];
                    const uint32_t smod = stag_count & 3u;
                    const bool do_rr = wide_shake ? (smod == 1u || smod == 3u ||
                                                     (smod == 0u && ((wid & 3) == 3 || (stag_count & 7u) == 0u)))
                                                  : ((stag_count & 1u) == 1u);
                    if (do_rr) {
                        // Ruin-and-Recreate:
                        //   !wide_shake (n <= 4096): two-hop neighbourhood capped at min(max(8, n/16), 96)
                        //   wide_shake  (n >  4096): smod==1 -> 2-hop (24..96v), smod==3 -> 3-hop (150..400v),
                        //                            smod==0 -> 20% deep-basin BFS shake (up to min(n/5, 4096)v)
                        const bool is_deep = wide_shake && (smod == 0u);
                        const bool is_wide = wide_shake && (smod == 3u);
                        int small_max = n / 16;
                        if (small_max < 8)
                            small_max = 8;
                        if (small_max > 96)
                            small_max = 96;
                        int patch_cap = wide_shake ? (24 + (wid % 73)) : (8 + (wid % (small_max - 7)));
                        int max_hops = 2;
                        if (is_wide) {
                            patch_cap =
                                150 + static_cast<int>((static_cast<uint32_t>(wid) * 37u + stag_count * 13u) % 251u);
                            max_hops = 3;
                        } else if (is_deep) {
                            int deep_cap = n / 5;
                            if (deep_cap < 256)
                                deep_cap = (n < 256) ? n : 256;
                            if (deep_cap > 4096)
                                deep_cap = 4096;
                            patch_cap = deep_cap;
                            max_hops = 6;
                        }
                        if (patch_cap > n)
                            patch_cap = n;
                        int qt = 0;
                        bfs_q[qt++] = v0;
                        inchain[v0] = 1;
                        int hop_start = 0;
                        int hop_end = 1;
                        for (int hop = 0; hop < max_hops && qt < patch_cap && hop_start < hop_end; hop++) {
                            const int hop_cap = (hop == 0 && !is_deep && !is_wide && patch_cap > 32) ? 32 : patch_cap;
                            for (int h = hop_start; h < hop_end && qt < hop_cap; h++) {
                                const int u = bfs_q[h];
                                for (int i = off[u]; i < off[u + 1] && qt < hop_cap; i++) {
                                    const int w = nbr[i];
                                    if (!inchain[w]) {
                                        inchain[w] = 1;
                                        bfs_q[qt++] = w;
                                    }
                                }
                            }
                            hop_start = hop_end;
                            hop_end = qt;
                        }
                        for (int i = 0; i < qt; i++)
                            inchain[bfs_q[i]] = 0;
                        // Shuffle patch order
                        for (int i = qt - 1; i > 0; i--) {
                            const int j = static_cast<int>(xorshift64(rng) % static_cast<uint64_t>(i + 1));
                            const int tmp = bfs_q[i];
                            bfs_q[i] = bfs_q[j];
                            bfs_q[j] = tmp;
                        }
                        // Ruin + greedy recreate: randomize non-pinned patch vertices, then greedy-repair.
                        for (int i = 0; i < qt; i++) {
                            const int x = bfs_q[i];
                            const uint16_t d = rootdom[x];
                            if ((d & (d - 1u)) == 0u)
                                continue;
                            int opts[16], nopts = 0;
                            for (int c = 0; c < k; c++) {
                                if ((d >> c) & 1u)
                                    opts[nopts++] = c;
                                if (is_deep)
                                    tabu[x * k + c] = 0;
                            }
                            if (is_deep)
                                vweight[x] = 1;
                            if (nopts > 1) {
                                const int old = col[x];
                                const int nc = opts[xorshift64(rng) % static_cast<uint64_t>(nopts)];
                                if (nc != old) {
                                    for (int ei = off[x]; ei < off[x + 1]; ei++) {
                                        const int w = nbr[ei];
                                        const int cw = col[w];
                                        const int g_o = --gamma[w * k + old];
                                        const int g_n = ++gamma[w * k + nc];
                                        if (cw == old && g_o == 0)
                                            conf_rem(w, conf_verts, conf_pos, nconf);
                                        if (cw == nc && g_n == 1)
                                            conf_add(w, conf_verts, conf_pos, nconf);
                                    }
                                    cur_conf +=
                                        static_cast<int>(gamma[x * k + nc]) - static_cast<int>(gamma[x * k + old]);
                                    col[x] = nc;
                                    if (gamma[x * k + nc] == 0)
                                        conf_rem(x, conf_verts, conf_pos, nconf);
                                    else
                                        conf_add(x, conf_verts, conf_pos, nconf);
                                }
                            }
                        }
                        const int rpasses = is_deep ? 1 : 2;
                        for (int rpass = 0; rpass < rpasses; rpass++) {
                            for (int i = 0; i < qt; i++) {
                                const int x = bfs_q[i];
                                const uint16_t d = rootdom[x];
                                if ((d & (d - 1u)) == 0u)
                                    continue;
                                const int old = col[x];
                                int best_g = gamma[x * k + old];
                                int nc = old;
                                uint32_t btie = 0xffffffffu;
                                for (int c = 0; c < k; c++) {
                                    if (!((d >> c) & 1u))
                                        continue;
                                    const int gc = gamma[x * k + c];
                                    const uint32_t tv = static_cast<uint32_t>(xorshift64(rng));
                                    if (gc < best_g || (gc == best_g && tv < btie)) {
                                        best_g = gc;
                                        nc = c;
                                        btie = tv;
                                    }
                                }
                                if (nc != old) {
                                    for (int ei = off[x]; ei < off[x + 1]; ei++) {
                                        const int w = nbr[ei];
                                        const int cw = col[w];
                                        const int g_o = --gamma[w * k + old];
                                        const int g_n = ++gamma[w * k + nc];
                                        if (cw == old && g_o == 0)
                                            conf_rem(w, conf_verts, conf_pos, nconf);
                                        if (cw == nc && g_n == 1)
                                            conf_add(w, conf_verts, conf_pos, nconf);
                                    }
                                    cur_conf +=
                                        static_cast<int>(gamma[x * k + nc]) - static_cast<int>(gamma[x * k + old]);
                                    col[x] = nc;
                                    if (gamma[x * k + nc] == 0)
                                        conf_rem(x, conf_verts, conf_pos, nconf);
                                    else
                                        conf_add(x, conf_verts, conf_pos, nconf);
                                }
                            }
                        }
                    } else {
                        // Bounded Kempe-chain interchange (cap 512 on large graphs to prevent lane-0 stalls).
                        const int a = col[v0];
                        const int b = (a + 1 + static_cast<int>(xorshift64(rng) % static_cast<uint64_t>(k - 1))) % k;
                        int qh = 0, qt = 0;
                        bfs_q[qt++] = v0;
                        inchain[v0] = 1;
                        bool ok = true;
                        const int chain_cap = (n > 4096) ? 512 : n;
                        while (qh < qt && qt < chain_cap) {
                            const int x = bfs_q[qh++];
                            const int cx = col[x];
                            const int nc = (cx == a) ? b : a;
                            if (!((rootdom[x] >> nc) & 1u)) {
                                ok = false;
                                break;
                            }
                            for (int i = off[x]; i < off[x + 1]; i++) {
                                const int w = nbr[i];
                                const int cw = col[w];
                                if ((cw == a || cw == b) && cw != cx && !inchain[w]) {
                                    if (qt >= chain_cap) {
                                        ok = false;
                                        break;
                                    }
                                    inchain[w] = 1;
                                    bfs_q[qt++] = w;
                                }
                            }
                        }
                        for (int i = 0; i < qt; i++)
                            inchain[bfs_q[i]] = 0;
                        if (ok && qt > 0 && qt < chain_cap) {
                            for (int i = 0; i < qt; i++) {
                                const int x = bfs_q[i];
                                const int old = col[x];
                                const int nc = (old == a) ? b : a;
                                for (int ei = off[x]; ei < off[x + 1]; ei++) {
                                    const int w = nbr[ei];
                                    const int cw = col[w];
                                    const int g_o = --gamma[w * k + old];
                                    const int g_n = ++gamma[w * k + nc];
                                    if (cw == old && g_o == 0)
                                        conf_rem(w, conf_verts, conf_pos, nconf);
                                    if (cw == nc && g_n == 1)
                                        conf_add(w, conf_verts, conf_pos, nconf);
                                }
                                cur_conf += static_cast<int>(gamma[x * k + nc]) - static_cast<int>(gamma[x * k + old]);
                                col[x] = nc;
                                if (gamma[x * k + nc] == 0)
                                    conf_rem(x, conf_verts, conf_pos, nconf);
                                else
                                    conf_add(x, conf_verts, conf_pos, nconf);
                            }
                        }
                    }
                }
                last_improve = prior + iter;
                if (cur_conf < best_conf) {
                    best_conf = cur_conf;
                    save_best(n, col, own_best);
                }
                if (cur_conf == 0) {
                    record_zero_conflict(wid, n, col, harvest_cap, d_found_walker, d_found_count, d_out_cols, d_stop);
                    stop_flag = 1;
                }
            }
            cur_conf = __shfl_sync(kFullMask, cur_conf, 0);
            best_conf = __shfl_sync(kFullMask, best_conf, 0);
            nconf = __shfl_sync(kFullMask, nconf, 0);
            stop_flag = __shfl_sync(kFullMask, stop_flag, 0);
            if (stop_flag)
                break;
            continue;
        }

        // Exact O(nconf) scan when nconf <= 512; capped 512-vertex random window on high-conflict plateaus
        // Stop this phase once a warp finds an improvement.
        MoveCand best{1 << 29, -1, -1, 0};
        const int scan_lim = (nconf > 512) ? 512 : nconf;
        int scan_off = 0;
        if (nconf > 512 || (cur_conf > 300 && nconf > 32)) {
            if (lane == 0)
                scan_off = static_cast<int>(xorshift64(rng) % static_cast<uint64_t>(nconf));
            scan_off = __shfl_sync(kFullMask, scan_off, 0);
        }
        const int scan_pad = (scan_lim + 31) & ~31;
        for (int step = lane; step < scan_pad; step += 32) {
            if (step < scan_lim) {
                int idx = scan_off + step;
                if (idx >= nconf)
                    idx -= nconf;
                const int v = conf_verts[idx];
                const int cv = col[v];
                const int base = gamma[v * k + cv];
                if (base > 0) {
                    const uint16_t d = rootdom[v];
                    const int vw = use_dls ? static_cast<int>(vweight[v]) : 1;
                    for (int c = 0; c < k; c++) {
                        if (c == cv || !((d >> c) & 1u))
                            continue;
                        const int delta = static_cast<int>(gamma[v * k + c]) - base;
                        const bool is_tabu = tabu[v * k + c] > iter;
                        if (is_tabu && cur_conf + delta >= best_conf)
                            continue;
                        // Prefer a repeatedly conflicted vertex when changes tie.
                        // Keep a one-conflict improvement ahead of every tie bonus.
                        const int bonus = vw < 8 ? vw - 1 : 7;
                        const int score = use_dls ? delta * 8 - bonus : delta;
                        const uint32_t tval = static_cast<uint32_t>(xorshift64(rng));
                        if (score < best.delta || (score == best.delta && tval < best.tie)) {
                            best = MoveCand{score, v, c, tval};
                        }
                    }
                }
            }
            if (cur_conf > 300 && __any_sync(kFullMask, best.delta < 0))
                break;
        }

        // Warp-shuffle reduction (5 steps, zero shared memory, zero __syncthreads!).
        for (int s = 16; s > 0; s >>= 1) {
            const int od = __shfl_down_sync(kFullMask, best.delta, s);
            const int ov = __shfl_down_sync(kFullMask, best.v, s);
            const int oc = __shfl_down_sync(kFullMask, best.c, s);
            const uint32_t ot = __shfl_down_sync(kFullMask, best.tie, s);
            if (od < best.delta || (od == best.delta && ot < best.tie)) {
                best = MoveCand{od, ov, oc, ot};
            }
        }

        __syncwarp(kFullMask);
        int bv = -1, old_c = 0, bc = 0;
        if (lane == 0 && best.v >= 0) {
            bv = best.v;
            bc = best.c;
            old_c = col[bv];
            const int true_delta = static_cast<int>(gamma[bv * k + bc]) - static_cast<int>(gamma[bv * k + old_c]);
            col[bv] = bc;
            cur_conf += true_delta;
            // DLS vertex-penalty bump on local minima (true_delta >= 0)
            if (use_dls && true_delta >= 0 && nconf > 0) {
                const int blim = (nconf < 32) ? nconf : 32;
                const int first = nconf > blim ? int(xorshift64(rng) % nconf) : 0;
                for (int bi = 0; bi < blim; bi++) {
                    const int u = conf_verts[(first + bi) % nconf];
                    if (vweight[u] < 255)
                        vweight[u]++;
                }
                dls_bumps++;
                if ((dls_bumps & 2047u) == 0u) {
                    for (int u = 0; u < n; u++) {
                        if (vweight[u] > 1)
                            vweight[u] = static_cast<uint16_t>((vweight[u] + 1u) >> 1);
                    }
                }
            }
            // Adaptive tabu tenure: min(600, max(5, cur_conf / 2)) + rand(0..9)
            int t_base = cur_conf >> 1;
            if (t_base < 5)
                t_base = 5;
            if (t_base > 600)
                t_base = 600;
            tabu[bv * k + old_c] = static_cast<uint32_t>(iter) + static_cast<uint32_t>(t_base) +
                                   static_cast<uint32_t>(xorshift64(rng) % 10ULL);
            if (gamma[bv * k + bc] == 0)
                conf_rem(bv, conf_verts, conf_pos, nconf);
            else
                conf_add(bv, conf_verts, conf_pos, nconf);
            if (cur_conf < best_conf) {
                best_conf = cur_conf;
                last_improve = prior + iter;
                save_best(n, col, own_best);
            }
        }
        bv = __shfl_sync(kFullMask, bv, 0);
        old_c = __shfl_sync(kFullMask, old_c, 0);
        bc = __shfl_sync(kFullMask, bc, 0);

        if (bv >= 0) {
            const int e_start = off[bv];
            const int e_end = off[bv + 1];
            for (int base_i = e_start; base_i < e_end; base_i += 32) {
                const int i = base_i + lane;
                bool rem_w = false;
                bool add_w = false;
                if (i < e_end) {
                    const int w = nbr[i];
                    const int cw = col[w];
                    const int g_o = --gamma[w * k + old_c];
                    const int g_n = ++gamma[w * k + bc];
                    rem_w = (cw == old_c && g_o == 0);
                    add_w = (cw == bc && g_n == 1);
                }
                unsigned rem_mask = __ballot_sync(kFullMask, rem_w);
                unsigned add_mask = __ballot_sync(kFullMask, add_w);
                if (lane == 0) {
                    while (rem_mask != 0u) {
                        const int b = __ffs(rem_mask) - 1;
                        rem_mask &= rem_mask - 1u;
                        conf_rem(nbr[base_i + b], conf_verts, conf_pos, nconf);
                    }
                    while (add_mask != 0u) {
                        const int b = __ffs(add_mask) - 1;
                        add_mask &= add_mask - 1u;
                        conf_add(nbr[base_i + b], conf_verts, conf_pos, nconf);
                    }
                }
            }
            if (lane == 0 && cur_conf == 0) {
                record_zero_conflict(wid, n, col, harvest_cap, d_found_walker, d_found_count, d_out_cols, d_stop);
                stop_flag = 1;
            }
            cur_conf = __shfl_sync(kFullMask, cur_conf, 0);
            best_conf = __shfl_sync(kFullMask, best_conf, 0);
            nconf = __shfl_sync(kFullMask, nconf, 0);
            stop_flag = __shfl_sync(kFullMask, stop_flag, 0);
            if (stop_flag)
                break;
        } else {
            // All moves tabu: jump on a random conflicted vertex from conf_verts.
            if (lane == 0) {
                if (nconf > 0) {
                    const int v = conf_verts[xorshift64(rng) % static_cast<uint64_t>(nconf)];
                    const uint16_t d = rootdom[v];
                    int opts[16], nopts = 0;
                    for (int c = 0; c < k; c++)
                        if (c != col[v] && ((d >> c) & 1u))
                            opts[nopts++] = c;
                    if (nopts > 0) {
                        const int old = col[v];
                        const int nc = opts[xorshift64(rng) % static_cast<uint64_t>(nopts)];
                        col[v] = nc;
                        for (int i = off[v]; i < off[v + 1]; i++) {
                            const int w = nbr[i];
                            const int cw = col[w];
                            const int g_o = --gamma[w * k + old];
                            const int g_n = ++gamma[w * k + nc];
                            if (cw == old && g_o == 0)
                                conf_rem(w, conf_verts, conf_pos, nconf);
                            if (cw == nc && g_n == 1)
                                conf_add(w, conf_verts, conf_pos, nconf);
                        }
                        cur_conf += static_cast<int>(gamma[v * k + nc]) - static_cast<int>(gamma[v * k + old]);
                        if (gamma[v * k + nc] == 0)
                            conf_rem(v, conf_verts, conf_pos, nconf);
                        else
                            conf_add(v, conf_verts, conf_pos, nconf);
                    }
                }
                last_improve = prior + iter;
                if (cur_conf < best_conf) {
                    best_conf = cur_conf;
                    save_best(n, col, own_best);
                }
                if (cur_conf == 0) {
                    record_zero_conflict(wid, n, col, harvest_cap, d_found_walker, d_found_count, d_out_cols, d_stop);
                    stop_flag = 1;
                }
            }
            cur_conf = __shfl_sync(kFullMask, cur_conf, 0);
            best_conf = __shfl_sync(kFullMask, best_conf, 0);
            nconf = __shfl_sync(kFullMask, nconf, 0);
            stop_flag = __shfl_sync(kFullMask, stop_flag, 0);
        }
    }

    const uint32_t it32 = static_cast<uint32_t>(iter);
    for (int idx = lane; idx < n * k; idx += 32) {
        const uint32_t tv = tabu[idx];
        tabu[idx] = (tv > it32) ? (tv - it32) : 0u;
    }
    state.rng[lane] = rng;
    if (lane == 0) {
        state.bumps = dls_bumps;
        state.restarts = stag_count;
        state.since_improvement = prior + iter - last_improve;
        d_walker_best_conf[wid] = best_conf;
        atomicAdd(d_total_moves, static_cast<unsigned long long>(iter));
    }
}

std::string format_digits(const std::vector<int> &col) {
    std::string digits;
    digits.reserve(col.size());
    for (int c : col)
        digits.push_back(static_cast<char>(c < 10 ? '0' + c : 'a' + (c - 10)));
    return digits;
}

bool write_harvest_jsonl(const std::string &path, int n, int k,
                         const std::vector<std::pair<std::string, std::string>> &witnesses) {
    if (path.empty())
        return true;
    std::FILE *hf = std::fopen(path.c_str(), "wb");
    if (!hf) {
        std::fprintf(stderr, "error: cannot write --harvest-out=%s\n", path.c_str());
        return false;
    }
    bool ok = true;
    for (size_t i = 0; i < witnesses.size(); i++) {
        if (std::fprintf(hf, "{\"index\":%zu,\"source\":\"%s\",\"k\":%d,\"n\":%d,\"colouring\":\"%s\"}\n", i,
                         witnesses[i].first.c_str(), k, n, witnesses[i].second.c_str()) <= 0) {
            ok = false;
            break;
        }
    }
    if (std::ferror(hf) != 0)
        ok = false;
    if (std::fclose(hf) != 0 || !ok) {
        std::fprintf(stderr, "error: failed writing --harvest-out=%s\n", path.c_str());
        return false;
    }
    return true;
}

int count_colouring_conflicts(const sc::Graph &g, int k, const std::vector<int> &col, const std::vector<int> &lits,
                              int &lit_viol_out) {
    lit_viol_out = 0;
    int mono = 0;
    for (const auto &[a, b] : g.edges) {
        if (col[static_cast<size_t>(a)] == col[static_cast<size_t>(b)])
            mono++;
    }
    for (int d : lits) {
        const int var = std::abs(d) - 1;
        const bool is = (col[static_cast<size_t>(var / k)] == var % k);
        if (is != (d > 0))
            lit_viol_out++;
    }
    return mono;
}

void usage() {
    std::fprintf(
        stderr,
        "usage: gpu_racer (version 8.6.1) <graph.edges> <k> [--lits=<file>] [--assume=<l1,l2,...>]\n"
        "                 [--init-col=<f1[,f2,...]>] [--warm-fraction=<0..1>] [--dls=mix|on|off]\n"
        "                 [--wide-shake=off|auto|on] [--best-out=<file>]\n"
        "                 [--stop-file=<path>] [--elite-dir=<dir>] [--elite-poll=<sec>] [--no-persist]\n"
        "                 [--time=<sec>] [--walkers=<W|auto>] [--max-iters=<N>] [--seed=<S>]\n"
        "                 [--harvest=<K>] [--harvest-out=<jsonl>] [--priority=inherit|belownormal|normal] [--quiet]\n");
}

} // namespace

int main(int argc, char **argv) {
    std::vector<std::string> pos;
    std::string lits_path, assume_str, init_col_path, harvest_out, best_out_path, stop_file_path, elite_dir;
    std::string priority_mode = "inherit";
    double time_limit = 5.0;
    double warm_fraction = 0.50;
    int elite_poll_sec = 20;
    bool persist = true;
    int dls_mode = 1;        // 0=off, 1=mix (50% DLS + 50% Tabu), 2=all DLS
    int wide_shake_mode = 0; // 0=off, 1=auto for n > 4096, 2=on
    int walkers = 0;         // 0 = auto (16*SM for shmem, 4*SM for large global-mem)
    int harvest_target = 1;
    uint64_t max_iters = 0;
    uint64_t seed = 42;
    bool quiet = false;

    auto take_val = [&](int &idx, std::string &val, bool has_eq) -> bool {
        if (has_eq)
            return !val.empty();
        if (idx + 1 < argc && std::strncmp(argv[idx + 1], "--", 2) != 0) {
            val = argv[++idx];
            return true;
        }
        return false;
    };

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--version" || a == "-V") {
            std::printf("gpu_racer 8.6.1\n");
            return 0;
        }
        if (a == "--help" || a == "-h") {
            usage();
            return 0;
        }
        if (a.rfind("--", 0) != 0) {
            pos.push_back(a);
            continue;
        }
        const size_t eq = a.find('=');
        const bool has_eq = (eq != std::string::npos);
        std::string key = has_eq ? a.substr(0, eq) : a;
        std::string val = has_eq ? a.substr(eq + 1) : "";
        bool ok = true;
        if (key == "--lits") {
            ok = take_val(i, val, has_eq);
            lits_path = val;
        } else if (key == "--assume") {
            ok = take_val(i, val, has_eq);
            assume_str = val;
        } else if (key == "--init-col") {
            ok = take_val(i, val, has_eq);
            init_col_path = val;
        } else if (key == "--warm-fraction") {
            ok = take_val(i, val, has_eq);
            ok = ok && fab_cli::nonnegative_real(val.c_str(), warm_fraction) && warm_fraction <= 1.0;
        } else if (key == "--dls") {
            if (!has_eq) {
                dls_mode = 2;
            } else if (val == "on" || val == "1" || val == "all")
                dls_mode = 2;
            else if (val == "mix")
                dls_mode = 1;
            else if (val == "off" || val == "0")
                dls_mode = 0;
            else
                ok = false;
        } else if (key == "--wide-shake") {
            if (!has_eq) {
                wide_shake_mode = 2;
            } else if (val == "on" || val == "1")
                wide_shake_mode = 2;
            else if (val == "auto")
                wide_shake_mode = 1;
            else if (val == "off" || val == "0")
                wide_shake_mode = 0;
            else
                ok = false;
        } else if (key == "--time") {
            ok = take_val(i, val, has_eq);
            ok = ok && fab_cli::nonnegative_real(val.c_str(), time_limit);
        } else if (key == "--walkers") {
            ok = take_val(i, val, has_eq);
            if (val == "auto")
                walkers = 0;
            else
                ok = ok && fab_cli::count(val, walkers, INT_MAX / 100);
        } else if (key == "--max-iters") {
            ok = take_val(i, val, has_eq);
            ok = ok && fab_cli::unsigned_integer(val.c_str(), max_iters);
        } else if (key == "--seed") {
            ok = take_val(i, val, has_eq);
            ok = ok && fab_cli::unsigned_integer(val.c_str(), seed);
        } else if (key == "--harvest") {
            ok = take_val(i, val, has_eq);
            ok = ok && fab_cli::count(val, harvest_target, 4096);
        } else if (key == "--harvest-out") {
            ok = take_val(i, val, has_eq);
            harvest_out = val;
        } else if (key == "--best-out") {
            ok = take_val(i, val, has_eq);
            best_out_path = val;
        } else if (key == "--stop-file") {
            ok = take_val(i, val, has_eq);
            stop_file_path = val;
        } else if (key == "--elite-dir") {
            ok = take_val(i, val, has_eq);
            elite_dir = val;
        } else if (key == "--elite-poll") {
            ok = take_val(i, val, has_eq);
            ok = ok && fab_cli::count(val, elite_poll_sec);
        } else if (key == "--no-persist") {
            persist = false;
        } else if (key == "--priority") {
            ok = take_val(i, val, has_eq);
            priority_mode = val;
        } else if (key == "--quiet")
            quiet = true;
        else
            ok = false;
        if (!ok) {
            std::fprintf(stderr, "bad option: %s\n", a.c_str());
            usage();
            return 2;
        }
    }

    if (pos.size() != 2 || (time_limit == 0 && max_iters == 0)) {
        usage();
        return 2;
    }
    {
        std::string perr;
        if (!sc::apply_priority_option(priority_mode, perr)) {
            std::fprintf(stderr, "error: %s\n", perr.c_str());
            return 2;
        }
    }
    lan::StopFile stop_file(stop_file_path, 250);
    if (stop_file.triggered_now()) {
        std::printf("RESULT STOPPED n=0 m=0 k=0 walkers=0 moves=0 harvested=0 seconds=0.000 backend=stopped\n");
        return 0;
    }
    int k = 0;
    if (!fab_cli::count(pos[1], k, sc::kMaxColours)) {
        std::fprintf(stderr, "k must be 1..%d\n", sc::kMaxColours);
        return 2;
    }

    sc::Timer timer;
    sc::Graph g;
    std::string err;
    if (!sc::read_edges(pos[0], g, err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 2;
    }
    sc::build_graph(g, 0);

    std::vector<int> lits;
    if (!lits_path.empty() && !sc::read_lits(lits_path, g.n, k, lits, err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 2;
    }
    if (!assume_str.empty() && !sc::parse_lits_string(assume_str, g.n, k, lits, err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 2;
    }

    std::vector<int> init_cols;
    int n_init_cols = 0;
    if (!init_col_path.empty()) {
        size_t pos_c = 0;
        while (pos_c <= init_col_path.size()) {
            const size_t comma = init_col_path.find(',', pos_c);
            const std::string item =
                (comma == std::string::npos) ? init_col_path.substr(pos_c) : init_col_path.substr(pos_c, comma - pos_c);
            if (!item.empty()) {
                std::vector<uint8_t> one;
                if (!lan::load_coloring_file(item, g.n, k, one, lan::graph_signature(g.n, k, g.edges))) {
                    std::fprintf(stderr, "error: invalid --init-col file %s for this graph\n", item.c_str());
                    return 2;
                }
                if (!lits.empty()) {
                    int lv = 0;
                    for (int d : lits) {
                        const int var = std::abs(d) - 1;
                        const bool is = (one[static_cast<size_t>(var / k)] == var % k);
                        if (is != (d > 0))
                            lv++;
                    }
                    if (lv > 0) {
                        std::fprintf(
                            stderr,
                            "WARNING: --init-col[%d] (%s) violates %d --lits pin(s); search must pay pin penalty (align colour palette to pins for zero-penalty warm start)\n",
                            n_init_cols, item.c_str(), lv);
                    }
                }
                init_cols.insert(init_cols.end(), one.begin(), one.end());
                n_init_cols++;
            }
            if (comma == std::string::npos)
                break;
            pos_c = comma + 1;
        }
    }

    // Root domain + singleton propagation on CPU (exits cleanly before any CUDA runtime call).
    std::vector<uint16_t> rootdom(static_cast<size_t>(g.n), static_cast<uint16_t>((1u << k) - 1u));
    for (int d : lits) {
        const int var = std::abs(d) - 1;
        const int v = var / k, c = var % k;
        if (d > 0)
            rootdom[static_cast<size_t>(v)] &= static_cast<uint16_t>(1u << c);
        else
            rootdom[static_cast<size_t>(v)] &= static_cast<uint16_t>(~(1u << c));
    }
    {
        std::vector<int> q;
        std::vector<char> queued(static_cast<size_t>(g.n), 0);
        for (int v = 0; v < g.n; v++) {
            if (rootdom[static_cast<size_t>(v)] == 0) {
                std::printf("RESULT NOT_COLOURABLE n=%d m=%zu k=%d walkers=0 moves=0 seconds=%.3f backend=cpu-root\n",
                            g.n, g.edges.size(), k, timer.seconds());
                return 20;
            }
            if ((rootdom[static_cast<size_t>(v)] & (rootdom[static_cast<size_t>(v)] - 1)) == 0) {
                q.push_back(v);
                queued[static_cast<size_t>(v)] = 1;
            }
        }
        for (size_t head = 0; head < q.size(); head++) {
            const int v = q[head];
            const uint16_t dv = rootdom[static_cast<size_t>(v)];
            if (dv == 0) {
                std::printf("RESULT NOT_COLOURABLE n=%d m=%zu k=%d walkers=0 moves=0 seconds=%.3f backend=cpu-root\n",
                            g.n, g.edges.size(), k, timer.seconds());
                return 20;
            }
            const int c = sc::ctz32(dv);
            for (int i = g.off[v]; i < g.off[v + 1]; i++) {
                const int w = g.nbr[static_cast<size_t>(i)];
                if ((rootdom[static_cast<size_t>(w)] >> c) & 1u) {
                    rootdom[static_cast<size_t>(w)] &= static_cast<uint16_t>(~(1u << c));
                    if (rootdom[static_cast<size_t>(w)] == 0) {
                        std::printf(
                            "RESULT NOT_COLOURABLE n=%d m=%zu k=%d walkers=0 moves=0 seconds=%.3f backend=cpu-root\n",
                            g.n, g.edges.size(), k, timer.seconds());
                        return 20;
                    }
                    if ((rootdom[static_cast<size_t>(w)] & (rootdom[static_cast<size_t>(w)] - 1)) == 0 &&
                        !queued[static_cast<size_t>(w)]) {
                        queued[static_cast<size_t>(w)] = 1;
                        q.push_back(w);
                    }
                }
            }
        }
        bool all_unit = true;
        std::vector<int> col(static_cast<size_t>(g.n), 0);
        for (int v = 0; v < g.n; v++) {
            const uint16_t d = rootdom[static_cast<size_t>(v)];
            if ((d & (d - 1)) != 0) {
                all_unit = false;
                break;
            }
            col[static_cast<size_t>(v)] = sc::ctz32(d);
        }
        if (all_unit) {
            std::string why;
            if (sc::verify_colouring(g, k, col, lits, why)) {
                stop_file.signal_sat("gpu_racer");
                if (!elite_dir.empty()) {
                    lan::ElitePool ep(elite_dir, lan::graph_signature(g.n, k, g.edges), g.n, k, 12, 15, 2);
                    std::vector<uint8_t> u8(static_cast<size_t>(g.n));
                    for (int v = 0; v < g.n; v++)
                        u8[static_cast<size_t>(v)] = static_cast<uint8_t>(col[static_cast<size_t>(v)]);
                    ep.maybe_publish(u8.data(), 0, true);
                }
                const std::string digits = format_digits(col);
                std::vector<std::pair<std::string, std::string>> harvested;
                harvested.emplace_back("cpu-root", digits);
                if (!write_harvest_jsonl(harvest_out, g.n, k, harvested))
                    return 2;
                if (!best_out_path.empty()) {
                    if (!lan::write_coloring_file(best_out_path, col))
                        return 2;
                    std::printf(
                        "RESULT COLOURABLE n=%d m=%zu k=%d walkers=0 moves=0 harvested=1 best_conf=0 best_conf_verified=0 best_out=%s seconds=%.3f backend=cpu-root\n",
                        g.n, g.edges.size(), k, best_out_path.c_str(), timer.seconds());
                } else {
                    std::printf(
                        "RESULT COLOURABLE n=%d m=%zu k=%d walkers=0 moves=0 harvested=1 best_conf=0 seconds=%.3f backend=cpu-root\n",
                        g.n, g.edges.size(), k, timer.seconds());
                }
                if (!quiet) {
                    std::printf("COLOURING %s\n", digits.c_str());
                }
                return 10;
            }
            std::printf("RESULT NOT_COLOURABLE n=%d m=%zu k=%d walkers=0 moves=0 seconds=%.3f backend=cpu-root\n", g.n,
                        g.edges.size(), k, timer.seconds());
            return 20;
        }
    }

    if (stop_file.triggered_now()) {
        std::printf("RESULT STOPPED n=%d m=%zu k=%d walkers=0 moves=0 harvested=0 seconds=%.3f backend=stopped\n", g.n,
                    g.edges.size(), k, timer.seconds());
        return 0;
    }

    if (!g.deg.empty() && *std::max_element(g.deg.begin(), g.deg.end()) > INT16_MAX) {
        std::fprintf(stderr, "error: GPU gamma16 requires max degree <= 32767\n");
        return 2;
    }

    lan::ElitePool elite_pool(elite_dir, lan::graph_signature(g.n, k, g.edges), g.n, k, 12, 15, 2);

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        std::fprintf(stderr, "No CUDA device available\n");
        return 2;
    }
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    const size_t shmem_bytes = static_cast<size_t>(g.n) * k * sizeof(int16_t);
    const size_t max_sh = prop.sharedMemPerBlock > 4096 ? (prop.sharedMemPerBlock - 2048) : 0;
    const bool use_shmem = (shmem_bytes <= max_sh && g.n <= 4096);
    if (walkers <= 0) {
        walkers = use_shmem ? std::max(64, prop.multiProcessorCount * 16) : std::max(64, prop.multiProcessorCount * 4);
    }
    const int warm_walkers =
        (n_init_cols == 0 || warm_fraction == 0) ? 0
            : std::max(1, std::min(walkers, static_cast<int>(walkers * warm_fraction + 0.5)));
    char backend_tag[32];
    std::snprintf(backend_tag, sizeof(backend_tag), "cuda-sm%d%d", prop.major, prop.minor);

    const int harvest_cap = std::min(harvest_target, walkers);

    int *d_off = nullptr, *d_nbr = nullptr, *d_col = nullptr, *d_bfs_q = nullptr;
    int *d_conf_verts = nullptr, *d_conf_pos = nullptr, *d_init_cols = nullptr;
    int *d_found = nullptr, *d_found_count = nullptr, *d_out_cols = nullptr, *d_best_col = nullptr;
    WalkerHistory *history = nullptr;
    int *d_reinit_mode = nullptr, *d_walker_best_conf = nullptr;
    int16_t *d_gamma = nullptr;
    uint16_t *d_rootdom = nullptr;
    uint16_t *d_vweight = nullptr;
    uint32_t *d_tabu = nullptr;
    uint8_t *d_inchain = nullptr;
    int *d_stop = nullptr;
    unsigned long long *d_total_moves = nullptr;

    CUDA_CHECK(cudaMalloc(&d_off, g.off.size() * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_nbr, std::max<size_t>(1, g.nbr.size()) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_rootdom, rootdom.size() * sizeof(uint16_t)));
    if (!init_cols.empty()) {
        CUDA_CHECK(cudaMalloc(&d_init_cols, init_cols.size() * sizeof(int)));
        CUDA_CHECK(cudaMemcpy(d_init_cols, init_cols.data(), init_cols.size() * sizeof(int), cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaMalloc(&d_col, static_cast<size_t>(walkers) * g.n * sizeof(int)));
    if (!use_shmem)
        CUDA_CHECK(cudaMalloc(&d_gamma, static_cast<size_t>(walkers) * g.n * k * sizeof(int16_t)));
    CUDA_CHECK(cudaMalloc(&d_tabu, static_cast<size_t>(walkers) * g.n * k * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_bfs_q, static_cast<size_t>(walkers) * g.n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_inchain, static_cast<size_t>(walkers) * g.n * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&d_conf_verts, static_cast<size_t>(walkers) * g.n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_conf_pos, static_cast<size_t>(walkers) * g.n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_vweight, static_cast<size_t>(walkers) * g.n * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_found, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_found_count, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_out_cols, static_cast<size_t>(harvest_cap) * g.n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&history, static_cast<size_t>(walkers) * sizeof(WalkerHistory)));
    if (!best_out_path.empty() || elite_pool.enabled())
        CUDA_CHECK(cudaMalloc(&d_best_col, static_cast<size_t>(walkers) * g.n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_reinit_mode, static_cast<size_t>(walkers) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_walker_best_conf, static_cast<size_t>(walkers) * sizeof(int)));
    std::vector<int> h_reinit_mode(static_cast<size_t>(walkers), 2);
    std::vector<int> h_walker_best(static_cast<size_t>(walkers), INT_MAX);
    CUDA_CHECK(cudaMemcpy(d_reinit_mode, h_reinit_mode.data(), static_cast<size_t>(walkers) * sizeof(int),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_total_moves, sizeof(unsigned long long)));
    CUDA_CHECK(cudaHostAlloc(&d_stop, sizeof(int), cudaHostAllocMapped));
    store_stop_flag(d_stop, 0);

    int *dev_stop = nullptr;
    CUDA_CHECK(cudaHostGetDevicePointer(&dev_stop, d_stop, 0));

    CUDA_CHECK(cudaMemcpy(d_off, g.off.data(), g.off.size() * sizeof(int), cudaMemcpyHostToDevice));
    if (!g.nbr.empty())
        CUDA_CHECK(cudaMemcpy(d_nbr, g.nbr.data(), g.nbr.size() * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rootdom, rootdom.data(), rootdom.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    int best_conf_out = INT_MAX;
    std::vector<int> best_col_host;
    CUDA_CHECK(cudaMemset(d_total_moves, 0, sizeof(unsigned long long)));

    const uint64_t slice_iters = max_iters > 0 ? max_iters : 10000000ULL;
    std::vector<std::pair<std::string, std::string>> harvested;
    std::unordered_set<std::string> hseen;
    std::vector<int> round_buf(static_cast<size_t>(harvest_cap) * g.n);
    uint64_t round = 0;
    int last_published_conf = INT_MAX;
    uint64_t host_rng = seed ^ 0x9e3779b97f4a7c15ULL;
    if (host_rng == 0ULL)
        host_rng = 1ULL;

    while (static_cast<int>(harvested.size()) < harvest_target) {
        if (stop_file.triggered())
            break;
        if (time_limit > 0 && timer.seconds() >= time_limit)
            break;
        const int need_now = std::min(harvest_cap, harvest_target - static_cast<int>(harvested.size()));
        const int neg1 = -1;
        const int zero = 0;
        CUDA_CHECK(cudaMemcpy(d_found, &neg1, sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_found_count, &zero, sizeof(int), cudaMemcpyHostToDevice));
        store_stop_flag(d_stop, 0);

        cudaStream_t stream = nullptr;
        CUDA_CHECK(cudaStreamCreate(&stream));
        const bool wide_shake = (wide_shake_mode == 2) || (wide_shake_mode == 1 && g.n > 4096);
        kempe_tabu_kernel<<<walkers, 32, use_shmem ? shmem_bytes : 0, stream>>>(
            g.n, k, slice_iters, seed + round * 100003ULL, need_now, warm_walkers, n_init_cols, dls_mode, wide_shake,
            d_off, d_nbr, d_rootdom, d_init_cols, use_shmem, d_col, d_gamma, d_tabu, d_bfs_q, d_inchain, d_conf_verts,
            d_conf_pos, d_vweight, dev_stop, d_found, d_found_count, d_out_cols, history, d_best_col,
            d_total_moves, d_reinit_mode, d_walker_best_conf);
        CUDA_CHECK(cudaGetLastError());

        while (cudaStreamQuery(stream) == cudaErrorNotReady) {
            if (stop_file.triggered() || (time_limit > 0 && timer.seconds() >= time_limit)) {
                store_stop_flag(d_stop, 1);
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaStreamDestroy(stream));

        CUDA_CHECK(cudaMemcpy(h_walker_best.data(), d_walker_best_conf, h_walker_best.size() * sizeof(int),
                              cudaMemcpyDeviceToHost));
        const auto best = std::min_element(h_walker_best.begin(), h_walker_best.end());
        if (*best < best_conf_out) {
            best_conf_out = *best;
            if (d_best_col) {
                const size_t offset = static_cast<size_t>(best - h_walker_best.begin()) * g.n;
                best_col_host.resize(static_cast<size_t>(g.n));
                CUDA_CHECK(cudaMemcpy(best_col_host.data(), d_best_col + offset, best_col_host.size() * sizeof(int),
                                      cudaMemcpyDeviceToHost));
            }
        }

        int found_cnt = 0;
        CUDA_CHECK(cudaMemcpy(&found_cnt, d_found_count, sizeof(int), cudaMemcpyDeviceToHost));
        const int take = std::min(found_cnt, need_now);
        if (take > 0) {
            CUDA_CHECK(cudaMemcpy(round_buf.data(), d_out_cols, static_cast<size_t>(take) * g.n * sizeof(int),
                                  cudaMemcpyDeviceToHost));
            for (int s = 0; s < take && static_cast<int>(harvested.size()) < harvest_target; s++) {
                std::vector<int> cand(round_buf.begin() + static_cast<ptrdiff_t>(s) * g.n,
                                      round_buf.begin() + static_cast<ptrdiff_t>(s + 1) * g.n);
                std::string why;
                if (!sc::verify_colouring(g, k, cand, lits, why)) {
                    std::fprintf(stderr, "INTERNAL ERROR: GPU colouring failed CPU verification: %s\n", why.c_str());
                    return 2;
                }
                const std::string digits = format_digits(cand);
                if (hseen.insert(digits).second) {
                    harvested.emplace_back(backend_tag, digits);
                }
            }
        }
        round++;
        if (max_iters > 0 || static_cast<int>(harvested.size()) >= harvest_target)
            break;
        if (stop_file.triggered() || (time_limit > 0 && timer.seconds() >= time_limit))
            break;

        if (elite_pool.enabled()) {
            if (d_best_col != nullptr) {
                if (best_conf_out < last_published_conf) {
                    const auto &best_tmp = best_col_host;
                    int lit_viol = 0;
                    const int vconf = count_colouring_conflicts(g, k, best_tmp, lits, lit_viol);
                    if (lit_viol == 0) {
                        std::vector<uint8_t> u8(static_cast<size_t>(g.n));
                        for (int v = 0; v < g.n; v++)
                            u8[static_cast<size_t>(v)] = static_cast<uint8_t>(best_tmp[static_cast<size_t>(v)]);
                        if (elite_pool.maybe_publish(u8.data(), vconf, vconf == 0)) {
                            last_published_conf = vconf;
                        }
                    }
                }
            }
            elite_pool.poll(g.edges, elite_poll_sec);
            if (elite_pool.fleet_best_conf() == 0) {
                bool accepted_peer_sat = false;
                for (const auto &el : elite_pool.elites()) {
                    if (el.conf != 0)
                        continue;
                    std::vector<int> cand(static_cast<size_t>(g.n));
                    for (int v = 0; v < g.n; v++)
                        cand[static_cast<size_t>(v)] = static_cast<int>(el.col[static_cast<size_t>(v)]);
                    std::string why;
                    if (sc::verify_colouring(g, k, cand, lits, why)) {
                        const std::string digits = format_digits(cand);
                        if (hseen.insert(digits).second)
                            harvested.emplace_back("elite-dir", digits);
                        accepted_peer_sat = true;
                        break;
                    }
                }
                if (accepted_peer_sat)
                    break;
            }
        }

        if (persist) {
            std::vector<int> order(static_cast<size_t>(walkers));
            for (int w = 0; w < walkers; w++)
                order[static_cast<size_t>(w)] = w;
            std::sort(order.begin(), order.end(), [&](int a, int b) {
                return h_walker_best[static_cast<size_t>(a)] < h_walker_best[static_cast<size_t>(b)];
            });
            const int keep_end = std::max(1, (walkers * 50) / 100);
            const int elite_end = std::min(walkers, (walkers * 80) / 100);
            const auto &elites = elite_pool.elites();
            std::vector<int> inj_col(static_cast<size_t>(g.n));
            for (int rank = 0; rank < walkers; rank++) {
                const int wid = order[static_cast<size_t>(rank)];
                if (rank < keep_end) {
                    h_reinit_mode[static_cast<size_t>(wid)] = 0;
                } else if (rank < elite_end) {
                    if (!elites.empty()) {
                        const auto &src = elites[static_cast<size_t>(rank - keep_end) % elites.size()];
                        for (int v = 0; v < g.n; v++)
                            inj_col[static_cast<size_t>(v)] = static_cast<int>(src.col[static_cast<size_t>(v)]);
                        lan::perturb_coloring_ints(inj_col.data(), g.n, k, rootdom.data(), g.edges, 0.015, host_rng);
                        CUDA_CHECK(cudaMemcpy(d_col + static_cast<size_t>(wid) * g.n, inj_col.data(),
                                              static_cast<size_t>(g.n) * sizeof(int), cudaMemcpyHostToDevice));
                        h_reinit_mode[static_cast<size_t>(wid)] = 1;
                    } else {
                        h_reinit_mode[static_cast<size_t>(wid)] = 0;
                    }
                } else {
                    h_reinit_mode[static_cast<size_t>(wid)] = 2;
                }
            }
        } else {
            std::fill(h_reinit_mode.begin(), h_reinit_mode.end(), 2);
        }
        CUDA_CHECK(cudaMemcpy(d_reinit_mode, h_reinit_mode.data(), static_cast<size_t>(walkers) * sizeof(int),
                              cudaMemcpyHostToDevice));
    }

    unsigned long long total_moves = 0;
    CUDA_CHECK(cudaMemcpy(&total_moves, d_total_moves, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFreeHost(d_stop));
    CUDA_CHECK(cudaFree(d_off));
    CUDA_CHECK(cudaFree(d_nbr));
    CUDA_CHECK(cudaFree(d_rootdom));
    if (d_init_cols)
        CUDA_CHECK(cudaFree(d_init_cols));
    CUDA_CHECK(cudaFree(d_col));
    if (d_gamma)
        CUDA_CHECK(cudaFree(d_gamma));
    CUDA_CHECK(cudaFree(d_tabu));
    CUDA_CHECK(cudaFree(d_bfs_q));
    CUDA_CHECK(cudaFree(d_inchain));
    CUDA_CHECK(cudaFree(d_conf_verts));
    CUDA_CHECK(cudaFree(d_conf_pos));
    CUDA_CHECK(cudaFree(d_vweight));
    CUDA_CHECK(cudaFree(d_found));
    CUDA_CHECK(cudaFree(d_found_count));
    CUDA_CHECK(cudaFree(d_out_cols));
    CUDA_CHECK(cudaFree(history));
    if (d_best_col)
        CUDA_CHECK(cudaFree(d_best_col));
    CUDA_CHECK(cudaFree(d_reinit_mode));
    CUDA_CHECK(cudaFree(d_walker_best_conf));
    CUDA_CHECK(cudaFree(d_total_moves));

    if (!harvested.empty()) {
        stop_file.signal_sat("gpu_racer");
        std::vector<int> sol(static_cast<size_t>(g.n), 0);
        for (int v = 0; v < g.n; v++) {
            const char ch = harvested[0].second[static_cast<size_t>(v)];
            sol[static_cast<size_t>(v)] = (ch >= '0' && ch <= '9') ? (ch - '0') : (10 + (ch - 'a'));
        }
        if (elite_pool.enabled()) {
            std::vector<uint8_t> u8(static_cast<size_t>(g.n));
            for (int v = 0; v < g.n; v++)
                u8[static_cast<size_t>(v)] = static_cast<uint8_t>(sol[static_cast<size_t>(v)]);
            elite_pool.maybe_publish(u8.data(), 0, true);
        }
        if (!write_harvest_jsonl(harvest_out, g.n, k, harvested))
            return 2;
        if (!best_out_path.empty()) {
            if (!lan::write_coloring_file(best_out_path, sol))
                return 2;
            std::printf(
                "RESULT COLOURABLE n=%d m=%zu k=%d walkers=%d moves=%llu harvested=%zu best_conf=0 best_conf_verified=0 best_out=%s seconds=%.3f backend=%s\n",
                g.n, g.edges.size(), k, walkers, total_moves, harvested.size(), best_out_path.c_str(), timer.seconds(),
                backend_tag);
        } else {
            std::printf(
                "RESULT COLOURABLE n=%d m=%zu k=%d walkers=%d moves=%llu harvested=%zu best_conf=0 seconds=%.3f backend=%s\n",
                g.n, g.edges.size(), k, walkers, total_moves, harvested.size(), timer.seconds(), backend_tag);
        }
        if (!quiet) {
            std::printf("COLOURING %s\n", harvested[0].second.c_str());
        }
        return 10;
    }

    if (!best_out_path.empty() && !best_col_host.empty()) {
        int lit_viol = 0;
        const int verified_conf = count_colouring_conflicts(g, k, best_col_host, lits, lit_viol);
        if (!lan::write_coloring_file(best_out_path, best_col_host))
            return 2;
        if (stop_file.triggered()) {
            std::printf(
                "RESULT STOPPED n=%d m=%zu k=%d walkers=%d moves=%llu harvested=0 best_conf=%d best_conf_verified=%d lit_viol=%d best_out=%s seconds=%.3f backend=%s\n",
                g.n, g.edges.size(), k, walkers, total_moves, (best_conf_out == INT_MAX ? -1 : best_conf_out),
                verified_conf, lit_viol, best_out_path.c_str(), timer.seconds(), backend_tag);
            return 0;
        }
        std::printf(
            "RESULT TIMEOUT n=%d m=%zu k=%d walkers=%d moves=%llu harvested=0 best_conf=%d best_conf_verified=%d lit_viol=%d best_out=%s seconds=%.3f backend=%s\n",
            g.n, g.edges.size(), k, walkers, total_moves, (best_conf_out == INT_MAX ? -1 : best_conf_out),
            verified_conf, lit_viol, best_out_path.c_str(), timer.seconds(), backend_tag);
        return 0;
    }

    if (stop_file.triggered()) {
        std::printf(
            "RESULT STOPPED n=%d m=%zu k=%d walkers=%d moves=%llu harvested=0 best_conf=%d seconds=%.3f backend=%s\n",
            g.n, g.edges.size(), k, walkers, total_moves, (best_conf_out == INT_MAX ? -1 : best_conf_out),
            timer.seconds(), backend_tag);
        return 0;
    }

    std::printf(
        "RESULT TIMEOUT n=%d m=%zu k=%d walkers=%d moves=%llu harvested=0 best_conf=%d seconds=%.3f backend=%s\n", g.n,
        g.edges.size(), k, walkers, total_moves, (best_conf_out == INT_MAX ? -1 : best_conf_out), timer.seconds(),
        backend_tag);
    return 0;
}
