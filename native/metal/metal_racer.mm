// Metal colouring search with one SIMD group per walker. Check every candidate on the CPU.
// The host compiles the Metal kernel at runtime and uses shared storage on Apple Silicon.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "cli_numbers.hpp"
#include "common.hpp"
#include "graph.hpp"
#include "lan_coord.hpp"
#include "proc_priority.hpp"
#include "run.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

struct RacerParams {
    int32_t n;
    int32_t k;
    uint32_t max_iters_lo;
    uint32_t max_iters_hi;
    uint32_t seed_lo;
    uint32_t seed_hi;
    int32_t harvest_cap;
    int32_t warm_walkers;
    int32_t n_init_cols;
    int32_t dls_mode;
    int32_t wide_shake;
    int32_t has_best_col;
    int32_t init_mode;
    uint32_t slice_iters;
    int32_t walker_base;
    int32_t _pad0;
};
static_assert(sizeof(RacerParams) == 64, "RacerParams must be 64 bytes");

struct WalkerState {
    uint64_t iter;
    uint64_t last_improve;
    int32_t cur_conf;
    int32_t best_conf;
    int32_t nconf;
    uint32_t dls_bumps;
    uint32_t stag_count;
    int32_t done;
};

static const char *kMetalRacerMSL = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct RacerParams {
    int n;
    int k;
    uint max_iters_lo;
    uint max_iters_hi;
    uint seed_lo;
    uint seed_hi;
    int harvest_cap;
    int warm_walkers;
    int n_init_cols;
    int dls_mode;
    int wide_shake;
    int has_best_col;
    int init_mode;
    uint slice_iters;
    int walker_base;
    int _pad0;
};

struct WalkerState {
    ulong iter;
    ulong last_improve;
    int cur_conf;
    int best_conf;
    int nconf;
    uint dls_bumps;
    uint stag_count;
    int done;
};

struct MoveCand {
    int delta;
    int v;
    int c;
    uint tie;
};

inline ulong xorshift64(thread ulong &s) {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
}

inline void conf_add(int v, device int *conf_verts, device int *conf_pos, thread int &nconf) {
    if (conf_pos[v] < 0) {
        conf_pos[v] = nconf;
        conf_verts[nconf++] = v;
    }
}

inline void conf_rem(int v, device int *conf_verts, device int *conf_pos, thread int &nconf) {
    const int p = conf_pos[v];
    if (p >= 0) {
        const int last = conf_verts[--nconf];
        conf_verts[p] = last;
        conf_pos[last] = p;
        conf_pos[v] = -1;
    }
}

inline void record_zero_conflict(
    int wid, int n, device const int *col, int harvest_cap,
    device atomic_int *d_found_walker, device atomic_int *d_found_count,
    device int *d_out_cols, device atomic_int *d_stop) {
    const int slot = atomic_fetch_add_explicit(d_found_count, 1, memory_order_relaxed);
    if (slot < harvest_cap) {
        device int *dst = d_out_cols + (ulong(slot) * ulong(n));
        for (int v = 0; v < n; v++) dst[v] = col[v];
        if (slot == 0) {
            int expected = -1;
            atomic_compare_exchange_weak_explicit(d_found_walker, &expected, wid, memory_order_relaxed, memory_order_relaxed);
        }
    }
    if (slot + 1 >= harvest_cap) {
        atomic_store_explicit(d_stop, 1, memory_order_relaxed);
    }
}

inline void maybe_record_best(
    int wid, int conf, int n, int has_best_col, device const int *col,
    device atomic_int *d_best_conf, device int *own_best_score, device int *own_best_col) {
    if (has_best_col == 0) {
        atomic_fetch_min_explicit(d_best_conf, conf, memory_order_relaxed);
        return;
    }
    if (conf < own_best_score[wid]) {
        const ulong base = ulong(wid) * ulong(n);
        for (int v = 0; v < n; v++) own_best_col[base + ulong(v)] = col[v];
        own_best_score[wid] = conf;
    }
}

kernel void kempe_tabu_kernel(
    constant RacerParams &P          [[buffer(0)]],
    device const int *off            [[buffer(1)]],
    device const int *nbr            [[buffer(2)]],
    device const ushort *rootdom     [[buffer(3)]],
    device const int *d_init_cols    [[buffer(4)]],
    device int *g_col                [[buffer(5)]],
    device short *g_gamma            [[buffer(6)]],
    device uint *g_tabu              [[buffer(7)]],
    device int *g_bfs_q              [[buffer(8)]],
    device uchar *g_inchain          [[buffer(9)]],
    device int *g_conf_verts         [[buffer(10)]],
    device int *g_conf_pos           [[buffer(11)]],
    device ushort *g_vweight         [[buffer(12)]],
    device atomic_int *d_stop        [[buffer(13)]],
    device atomic_int *d_found_w     [[buffer(14)]],
    device atomic_int *d_found_cnt   [[buffer(15)]],
    device int *d_out_cols           [[buffer(16)]],
    device atomic_int *d_best_conf   [[buffer(17)]],
    device int *own_best_score       [[buffer(18)]],
    device int *own_best_col         [[buffer(19)]],
    device ulong *d_walker_moves     [[buffer(20)]],
    device WalkerState *d_walker_state [[buffer(21)]],
    device ulong *d_lane_rng         [[buffer(22)]],
    device const int *d_reinit_mode  [[buffer(23)]],
    device int *d_walker_best_conf   [[buffer(24)]],
    uint wid_u                       [[threadgroup_position_in_grid]],
    uint lane_u                      [[thread_index_in_simdgroup]]) {

    const int wid = P.walker_base + int(wid_u);
    const int lane = int(lane_u);
    const int n = P.n;
    const int k = P.k;
    const ulong max_iters = (ulong(P.max_iters_hi) << 32) | ulong(P.max_iters_lo);
    const ulong seed = (ulong(P.seed_hi) << 32) | ulong(P.seed_lo);
    const bool wide_shake = (P.wide_shake != 0);

    const ulong base_n = ulong(wid) * ulong(n);
    const ulong base_nk = base_n * ulong(k);
    device int *col = g_col + base_n;
    device short *gamma = g_gamma + base_nk;
    device uint *tabu = g_tabu + base_nk;
    device int *bfs_q = g_bfs_q + base_n;
    device uchar *inchain = g_inchain + base_n;
    device int *conf_verts = g_conf_verts + base_n;
    device int *conf_pos = g_conf_pos + base_n;
    device ushort *vweight = g_vweight + base_n;

    const bool use_dls = (P.dls_mode == 2) || (P.dls_mode == 1 && ((wid & 1) == 1));
    const ulong rng_slot = ulong(wid) * 32UL + ulong(lane);
    ulong rng = 0UL;
    int cur_conf = 0;
    int best_conf = 0;
    int nconf = 0;
    ulong last_improve = 0UL;
    int stop_flag = 0;
    uint dls_bumps = 0u;
    uint stag_count = 0u;
    ulong iter = 0UL;

    if (P.init_mode != 0) {
        const int rmode = (d_reinit_mode != nullptr) ? d_reinit_mode[wid] : 2;
        const uint prev_it32 = (rmode == 0) ? uint(d_walker_state[wid].iter) : 0u;
        rng = (seed + 1UL) * 0x9E3779B97F4A7C15UL + ulong(wid) * 0xBF58476D1CE4E5B9UL +
              ulong(lane) * 0x94D049BB133111EBUL + 1234567UL;

        const bool warm_start = (P.n_init_cols > 0) && (wid < P.warm_walkers);
        device const int *my_init_col = warm_start ? (d_init_cols + ulong(wid % P.n_init_cols) * ulong(n)) : nullptr;
        const int warm_p_denom = 2000;
        ulong warm_p_num = 0UL;
        if (warm_start && wid >= P.n_init_cols) {
            const int tier = (wid / P.n_init_cols) % 10;
            if (tier < 4) warm_p_num = ulong(1 + tier * 2);
            else if (tier < 7) warm_p_num = ulong(10 + (tier - 4) * 10);
            else if (tier < 9 || !wide_shake) warm_p_num = ulong(40 + (tier - 7) * 30);
            else warm_p_num = 400UL;
        }

        for (int v = lane; v < n; v += 32) {
            const ushort d = rootdom[v];
            int opts[16];
            int nopts = 0;
            for (int c = 0; c < k; c++) {
                if ((d >> c) & 1u) opts[nopts++] = c;
                if (rmode == 0) {
                    const uint tv = tabu[v * k + c];
                    tabu[v * k + c] = (tv > prev_it32) ? (tv - prev_it32) : 0u;
                } else {
                    tabu[v * k + c] = 0u;
                }
            }
            int chosen = rmode == 2 ? 0 : col[v];
            if (rmode == 2) {
                if (warm_start && nopts > 0) {
                    const int ic = my_init_col[v];
                    if (ic >= 0 && ic < k && ((d >> ic) & 1u) &&
                        (nopts == 1 || warm_p_num == 0UL || (xorshift64(rng) % ulong(warm_p_denom)) >= warm_p_num)) {
                        chosen = ic;
                    } else {
                        chosen = opts[xorshift64(rng) % ulong(nopts)];
                    }
                } else {
                    chosen = nopts > 0 ? opts[xorshift64(rng) % ulong(nopts)] : 0;
                }
                vweight[v] = 1;
            } else if (rmode == 1) {
                if (chosen < 0 || chosen >= k || !((d >> chosen) & 1u)) {
                    chosen = nopts > 0 ? opts[xorshift64(rng) % ulong(nopts)] : 0;
                }
                vweight[v] = 1;
            } else {
                if (chosen < 0 || chosen >= k || !((d >> chosen) & 1u)) {
                    chosen = nopts > 0 ? opts[xorshift64(rng) % ulong(nopts)] : 0;
                }
            }
            col[v] = chosen;
            inchain[v] = 0;
            conf_pos[v] = -1;
        }
        for (int idx = lane; idx < n * k; idx += 32) gamma[idx] = 0;
        simdgroup_barrier(mem_flags::mem_device);

        for (int v = lane; v < n; v += 32) {
            for (int i = off[v]; i < off[v + 1]; i++) {
                const int w = nbr[i];
                gamma[v * k + col[w]]++;
            }
        }
        simdgroup_barrier(mem_flags::mem_device);

        if (lane == 0) {
            if (rmode == 2 && !warm_start && n > 1024) {
            for (int v = 0; v < n; v++) {
                inchain[v] = 0;
                const ushort d = rootdom[v];
                if ((d & (d - 1u)) == 0u) {
                    inchain[v] = 1;
                } else {
                    col[v] = -1;
                }
            }
            for (int idx = 0; idx < n * k; idx++) gamma[idx] = 0;
            for (int v = 0; v < n; v++) {
                if (col[v] >= 0) {
                    const int cv = col[v];
                    for (int i = off[v]; i < off[v + 1]; i++) gamma[nbr[i] * k + cv]++;
                }
            }
            const int v_seed = int(xorshift64(rng) % ulong(n));
            for (int start_off = 0; start_off < n; start_off++) {
                int s = v_seed + start_off;
                if (s >= n) s -= n;
                if (col[s] >= 0) continue;
                int qh = 0, qt = 0;
                bfs_q[qt++] = s;
                inchain[s] = 1;
                while (qh < qt) {
                    const int v = bfs_q[qh++];
                    if (col[v] < 0) {
                        const ushort d = rootdom[v];
                        int best_g = 1 << 29;
                        int bc = 0;
                        uint btie = 0xffffffffu;
                        for (int c = 0; c < k; c++) {
                            if (!((d >> c) & 1u)) continue;
                            const int gc = int(gamma[v * k + c]);
                            const uint tv = uint(xorshift64(rng));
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
            for (int v = 0; v < n; v++) inchain[v] = 0;
        }
        int c2 = 0;
        for (int v = 0; v < n; v++) {
            const int gv = int(gamma[v * k + col[v]]);
            if (gv > 0) {
                c2 += gv;
                conf_pos[v] = nconf;
                conf_verts[nconf++] = v;
            }
        }
        cur_conf = c2 / 2;
        best_conf = cur_conf;
        maybe_record_best(wid, best_conf, n, P.has_best_col, col, d_best_conf, own_best_score, own_best_col);
            if (cur_conf == 0) {
                record_zero_conflict(wid, n, col, P.harvest_cap, d_found_w, d_found_cnt, d_out_cols, d_stop);
                stop_flag = 1;
            }
        }
        simdgroup_barrier(mem_flags::mem_device);
        uint iter_lo = uint(iter & 0xffffffffUL);
        uint iter_hi = uint(iter >> 32);
        iter_lo = simd_shuffle(iter_lo, 0);
        iter_hi = simd_shuffle(iter_hi, 0);
        iter = (ulong(iter_hi) << 32) | ulong(iter_lo);
        cur_conf = simd_shuffle(cur_conf, 0);
        best_conf = simd_shuffle(best_conf, 0);
        nconf = simd_shuffle(nconf, 0);
        stop_flag = simd_shuffle(stop_flag, 0);
        if (stop_flag != 0) {
            d_lane_rng[rng_slot] = rng;
            if (lane == 0) {
                WalkerState ws;
                ws.iter = 0UL;
                ws.last_improve = 0UL;
                ws.cur_conf = cur_conf;
                ws.best_conf = best_conf;
                ws.nconf = nconf;
                ws.dls_bumps = 0u;
                ws.stag_count = 0u;
                ws.done = 1;
                d_walker_state[wid] = ws;
                d_walker_moves[wid] = 0UL;
            }
            return;
        }
    } else {
        rng = d_lane_rng[rng_slot];
        if (lane == 0) {
            const WalkerState ws = d_walker_state[wid];
            iter = ws.iter;
            last_improve = ws.last_improve;
            cur_conf = ws.cur_conf;
            best_conf = ws.best_conf;
            nconf = ws.nconf;
            dls_bumps = ws.dls_bumps;
            stag_count = ws.stag_count;
            stop_flag = ws.done;
            if (atomic_load_explicit(d_stop, memory_order_relaxed) != 0) stop_flag = 1;
        }
        uint iter_lo = uint(iter & 0xffffffffUL);
        uint iter_hi = uint(iter >> 32);
        iter_lo = simd_shuffle(iter_lo, 0);
        iter_hi = simd_shuffle(iter_hi, 0);
        iter = (ulong(iter_hi) << 32) | ulong(iter_lo);
        cur_conf = simd_shuffle(cur_conf, 0);
        best_conf = simd_shuffle(best_conf, 0);
        nconf = simd_shuffle(nconf, 0);
        stop_flag = simd_shuffle(stop_flag, 0);
        if (stop_flag != 0) {
            if (lane == 0) d_walker_moves[wid] = 0UL;
            return;
        }
    }

    const ulong stag_limit = (n / 4 < 500) ? 500UL : ((n / 4 > 2500) ? 2500UL : ulong(n / 4));
    const ulong slice_cap = ulong(P.slice_iters);
    ulong slice_done = 0UL;

    for (; slice_done < slice_cap && (max_iters == 0UL || iter < max_iters);) {
        iter++;
        slice_done++;
        if ((iter & 255UL) == 0UL) {
            if (lane == 0 && atomic_load_explicit(d_stop, memory_order_relaxed) != 0) stop_flag = 1;
            stop_flag = simd_shuffle(stop_flag, 0);
            if (stop_flag != 0) break;
        }

        int do_stag = 0;
        if (lane == 0 && (iter - last_improve > stag_limit)) do_stag = 1;
        do_stag = simd_shuffle(do_stag, 0);
        if (do_stag != 0) {
            if (lane == 0) {
                stag_count++;
                if (nconf > 0 && k >= 2) {
                    const int v0 = conf_verts[xorshift64(rng) % ulong(nconf)];
                    const uint smod = stag_count & 3u;
                    const bool do_rr = wide_shake
                        ? (smod == 1u || smod == 3u || (smod == 0u && ((wid & 3) == 3 || (stag_count & 7u) == 0u)))
                        : ((stag_count & 1u) == 1u);
                    if (do_rr) {
                        const bool is_deep = wide_shake && (smod == 0u);
                        const bool is_wide = wide_shake && (smod == 3u);
                        int small_max = n / 16;
                        if (small_max < 8) small_max = 8;
                        if (small_max > 96) small_max = 96;
                        int patch_cap = wide_shake ? (24 + (wid % 73))
                                                   : (8 + (wid % (small_max - 7)));
                        int max_hops = 2;
                        if (is_wide) {
                            patch_cap = 150 + int((uint(wid) * 37u + stag_count * 13u) % 251u);
                            max_hops = 3;
                        } else if (is_deep) {
                            int deep_cap = n / 5;
                            if (deep_cap < 256) deep_cap = (n < 256) ? n : 256;
                            if (deep_cap > 4096) deep_cap = 4096;
                            patch_cap = deep_cap;
                            max_hops = 6;
                        }
                        if (patch_cap > n) patch_cap = n;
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
                        for (int i = 0; i < qt; i++) inchain[bfs_q[i]] = 0;
                        for (int i = qt - 1; i > 0; i--) {
                            const int j = int(xorshift64(rng) % ulong(i + 1));
                            const int tmp = bfs_q[i];
                            bfs_q[i] = bfs_q[j];
                            bfs_q[j] = tmp;
                        }
                        for (int i = 0; i < qt; i++) {
                            const int x = bfs_q[i];
                            const ushort d = rootdom[x];
                            if ((d & (d - 1u)) == 0u) continue;
                            int opts[16];
                            int nopts = 0;
                            for (int c = 0; c < k; c++) {
                                if ((d >> c) & 1u) opts[nopts++] = c;
                                if (is_deep) tabu[x * k + c] = 0u;
                            }
                            if (is_deep) vweight[x] = 1;
                            if (nopts > 1) {
                                const int old = col[x];
                                const int nc = opts[xorshift64(rng) % ulong(nopts)];
                                if (nc != old) {
                                    for (int ei = off[x]; ei < off[x + 1]; ei++) {
                                        const int w = nbr[ei];
                                        const int cw = col[w];
                                        const int g_o = int(--gamma[w * k + old]);
                                        const int g_n = int(++gamma[w * k + nc]);
                                        if (cw == old && g_o == 0) conf_rem(w, conf_verts, conf_pos, nconf);
                                        if (cw == nc && g_n == 1) conf_add(w, conf_verts, conf_pos, nconf);
                                    }
                                    cur_conf += int(gamma[x * k + nc]) - int(gamma[x * k + old]);
                                    col[x] = nc;
                                    if (gamma[x * k + nc] == 0) conf_rem(x, conf_verts, conf_pos, nconf);
                                    else conf_add(x, conf_verts, conf_pos, nconf);
                                }
                            }
                        }
                        const int rpasses = is_deep ? 1 : 2;
                        for (int rpass = 0; rpass < rpasses; rpass++) {
                            for (int i = 0; i < qt; i++) {
                                const int x = bfs_q[i];
                                const ushort d = rootdom[x];
                                if ((d & (d - 1u)) == 0u) continue;
                                const int old = col[x];
                                int best_g = int(gamma[x * k + old]);
                                int nc = old;
                                uint btie = 0xffffffffu;
                                for (int c = 0; c < k; c++) {
                                    if (!((d >> c) & 1u)) continue;
                                    const int gc = int(gamma[x * k + c]);
                                    const uint tv = uint(xorshift64(rng));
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
                                        const int g_o = int(--gamma[w * k + old]);
                                        const int g_n = int(++gamma[w * k + nc]);
                                        if (cw == old && g_o == 0) conf_rem(w, conf_verts, conf_pos, nconf);
                                        if (cw == nc && g_n == 1) conf_add(w, conf_verts, conf_pos, nconf);
                                    }
                                    cur_conf += int(gamma[x * k + nc]) - int(gamma[x * k + old]);
                                    col[x] = nc;
                                    if (gamma[x * k + nc] == 0) conf_rem(x, conf_verts, conf_pos, nconf);
                                    else conf_add(x, conf_verts, conf_pos, nconf);
                                }
                            }
                        }
                    } else {
                        const int a = col[v0];
                        const int b = (a + 1 + int(xorshift64(rng) % ulong(k - 1))) % k;
                        int qh = 0, qt = 0;
                        bfs_q[qt++] = v0;
                        inchain[v0] = 1;
                        bool ok = true;
                        const int chain_cap = (n > 4096) ? 512 : n;
                        while (qh < qt && qt < chain_cap) {
                            const int x = bfs_q[qh++];
                            const int cx = col[x];
                            const int nc = (cx == a) ? b : a;
                            if (!((rootdom[x] >> nc) & 1u)) { ok = false; break; }
                            for (int i = off[x]; i < off[x + 1]; i++) {
                                const int w = nbr[i];
                                const int cw = col[w];
                                if ((cw == a || cw == b) && cw != cx && !inchain[w]) {
                                    if (qt >= chain_cap) { ok = false; break; }
                                    inchain[w] = 1;
                                    bfs_q[qt++] = w;
                                }
                            }
                        }
                        for (int i = 0; i < qt; i++) inchain[bfs_q[i]] = 0;
                        if (ok && qt > 0 && qt < chain_cap) {
                            for (int i = 0; i < qt; i++) {
                                const int x = bfs_q[i];
                                const int old = col[x];
                                const int nc = (old == a) ? b : a;
                                for (int ei = off[x]; ei < off[x + 1]; ei++) {
                                    const int w = nbr[ei];
                                    const int cw = col[w];
                                    const int g_o = int(--gamma[w * k + old]);
                                    const int g_n = int(++gamma[w * k + nc]);
                                    if (cw == old && g_o == 0) conf_rem(w, conf_verts, conf_pos, nconf);
                                    if (cw == nc && g_n == 1) conf_add(w, conf_verts, conf_pos, nconf);
                                }
                                cur_conf += int(gamma[x * k + nc]) - int(gamma[x * k + old]);
                                col[x] = nc;
                                if (gamma[x * k + nc] == 0) conf_rem(x, conf_verts, conf_pos, nconf);
                                else conf_add(x, conf_verts, conf_pos, nconf);
                            }
                        }
                    }
                }
                last_improve = iter;
                if (cur_conf < best_conf) {
                    best_conf = cur_conf;
                    maybe_record_best(wid, best_conf, n, P.has_best_col, col, d_best_conf, own_best_score, own_best_col);
                }
                if (cur_conf == 0) {
                    record_zero_conflict(wid, n, col, P.harvest_cap, d_found_w, d_found_cnt, d_out_cols, d_stop);
                    stop_flag = 1;
                }
            }
            simdgroup_barrier(mem_flags::mem_device);
            cur_conf = simd_shuffle(cur_conf, 0);
            best_conf = simd_shuffle(best_conf, 0);
            nconf = simd_shuffle(nconf, 0);
            stop_flag = simd_shuffle(stop_flag, 0);
            if (stop_flag != 0) break;
            continue;
        }

        MoveCand best{1 << 29, -1, -1, 0u};
        const int scan_lim = (nconf > 512) ? 512 : nconf;
        int scan_off = 0;
        if (nconf > 512 || (cur_conf > 300 && nconf > 32)) {
            if (lane == 0) scan_off = int(xorshift64(rng) % ulong(nconf));
            scan_off = simd_shuffle(scan_off, 0);
        }
        const int scan_pad = (scan_lim + 31) & ~31;
        for (int step = lane; step < scan_pad; step += 32) {
            if (step < scan_lim) {
                int idx = scan_off + step;
                if (idx >= nconf) idx -= nconf;
                const int v = conf_verts[idx];
                const int cv = col[v];
                const int base = int(gamma[v * k + cv]);
                if (base > 0) {
                    const ushort d = rootdom[v];
                    const int vw = use_dls ? int(vweight[v]) : 1;
                    for (int c = 0; c < k; c++) {
                        if (c == cv || !((d >> c) & 1u)) continue;
                        const int delta = int(gamma[v * k + c]) - base;
                        const bool is_tabu = tabu[v * k + c] > uint(iter);
                        if (is_tabu && cur_conf + delta >= best_conf) continue;
                        // Prefer a repeatedly conflicted vertex when changes tie.
                        // Keep a one-conflict improvement ahead of every tie bonus.
                        const int bonus = vw < 8 ? vw - 1 : 7;
                        const int score = use_dls ? delta * 8 - bonus : delta;
                        const uint tval = uint(xorshift64(rng));
                        if (score < best.delta || (score == best.delta && tval < best.tie)) {
                            best = MoveCand{score, v, c, tval};
                        }
                    }
                }
            }
            if (cur_conf > 300 && simd_any(best.delta < 0)) break;
        }

        for (ushort s = 16; s > 0; s >>= 1) {
            const int od = simd_shuffle_down(best.delta, s);
            const int ov = simd_shuffle_down(best.v, s);
            const int oc = simd_shuffle_down(best.c, s);
            const uint ot = simd_shuffle_down(best.tie, s);
            if (od < best.delta || (od == best.delta && ot < best.tie)) {
                best = MoveCand{od, ov, oc, ot};
            }
        }

        int bv = -1, old_c = 0, bc = 0;
        if (lane == 0 && best.v >= 0) {
            bv = best.v;
            bc = best.c;
            old_c = col[bv];
            const int true_delta = int(gamma[bv * k + bc]) - int(gamma[bv * k + old_c]);
            col[bv] = bc;
            cur_conf += true_delta;
            if (use_dls && true_delta >= 0 && nconf > 0) {
                const int blim = (nconf < 32) ? nconf : 32;
                const int first = nconf > blim ? int(xorshift64(rng) % nconf) : 0;
                for (int bi = 0; bi < blim; bi++) {
                    const int u = conf_verts[(first + bi) % nconf];
                    if (vweight[u] < 255) vweight[u]++;
                }
                dls_bumps++;
                if ((dls_bumps & 2047u) == 0u) {
                    for (int u = 0; u < n; u++) {
                        if (vweight[u] > 1) vweight[u] = ushort((vweight[u] + 1u) >> 1);
                    }
                }
            }
            int t_base = cur_conf >> 1;
            if (t_base < 5) t_base = 5;
            if (t_base > 600) t_base = 600;
            tabu[bv * k + old_c] = uint(iter) + uint(t_base) + uint(xorshift64(rng) % 10UL);
            if (gamma[bv * k + bc] == 0) conf_rem(bv, conf_verts, conf_pos, nconf);
            else conf_add(bv, conf_verts, conf_pos, nconf);
            if (cur_conf < best_conf) {
                best_conf = cur_conf;
                last_improve = iter;
                maybe_record_best(wid, best_conf, n, P.has_best_col, col, d_best_conf, own_best_score, own_best_col);
            }
        }
        simdgroup_barrier(mem_flags::mem_device);
        bv = simd_shuffle(bv, 0);
        old_c = simd_shuffle(old_c, 0);
        bc = simd_shuffle(bc, 0);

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
                    const int g_o = int(--gamma[w * k + old_c]);
                    const int g_n = int(++gamma[w * k + bc]);
                    rem_w = (cw == old_c && g_o == 0);
                    add_w = (cw == bc && g_n == 1);
                }
                uint rem_mask = uint(simd_vote::vote_t(simd_ballot(rem_w)));
                uint add_mask = uint(simd_vote::vote_t(simd_ballot(add_w)));
                if (lane == 0) {
                    while (rem_mask != 0u) {
                        const int b = int(ctz(rem_mask));
                        rem_mask &= rem_mask - 1u;
                        conf_rem(nbr[base_i + b], conf_verts, conf_pos, nconf);
                    }
                    while (add_mask != 0u) {
                        const int b = int(ctz(add_mask));
                        add_mask &= add_mask - 1u;
                        conf_add(nbr[base_i + b], conf_verts, conf_pos, nconf);
                    }
                }
            }
            if (lane == 0 && cur_conf == 0) {
                record_zero_conflict(wid, n, col, P.harvest_cap, d_found_w, d_found_cnt, d_out_cols, d_stop);
                stop_flag = 1;
            }
            simdgroup_barrier(mem_flags::mem_device);
            cur_conf = simd_shuffle(cur_conf, 0);
            best_conf = simd_shuffle(best_conf, 0);
            nconf = simd_shuffle(nconf, 0);
            stop_flag = simd_shuffle(stop_flag, 0);
            if (stop_flag != 0) break;
        } else {
            if (lane == 0) {
                if (nconf > 0) {
                    const int v = conf_verts[xorshift64(rng) % ulong(nconf)];
                    const ushort d = rootdom[v];
                    int opts[16];
                    int nopts = 0;
                    for (int c = 0; c < k; c++)
                        if (c != col[v] && ((d >> c) & 1u)) opts[nopts++] = c;
                    if (nopts > 0) {
                        const int old = col[v];
                        const int nc = opts[xorshift64(rng) % ulong(nopts)];
                        col[v] = nc;
                        for (int i = off[v]; i < off[v + 1]; i++) {
                            const int w = nbr[i];
                            const int cw = col[w];
                            const int g_o = int(--gamma[w * k + old]);
                            const int g_n = int(++gamma[w * k + nc]);
                            if (cw == old && g_o == 0) conf_rem(w, conf_verts, conf_pos, nconf);
                            if (cw == nc && g_n == 1) conf_add(w, conf_verts, conf_pos, nconf);
                        }
                        cur_conf += int(gamma[v * k + nc]) - int(gamma[v * k + old]);
                        if (gamma[v * k + nc] == 0) conf_rem(v, conf_verts, conf_pos, nconf);
                        else conf_add(v, conf_verts, conf_pos, nconf);
                    }
                }
                last_improve = iter;
                if (cur_conf < best_conf) {
                    best_conf = cur_conf;
                    maybe_record_best(wid, best_conf, n, P.has_best_col, col, d_best_conf, own_best_score, own_best_col);
                }
                if (cur_conf == 0) {
                    record_zero_conflict(wid, n, col, P.harvest_cap, d_found_w, d_found_cnt, d_out_cols, d_stop);
                    stop_flag = 1;
                }
            }
            simdgroup_barrier(mem_flags::mem_device);
            cur_conf = simd_shuffle(cur_conf, 0);
            best_conf = simd_shuffle(best_conf, 0);
            nconf = simd_shuffle(nconf, 0);
            stop_flag = simd_shuffle(stop_flag, 0);
            if (stop_flag != 0) break;
        }
    }

    d_lane_rng[rng_slot] = rng;
    if (lane == 0) {
        WalkerState ws;
        ws.iter = iter;
        ws.last_improve = last_improve;
        ws.cur_conf = cur_conf;
        ws.best_conf = best_conf;
        ws.nconf = nconf;
        ws.dls_bumps = dls_bumps;
        ws.stag_count = stag_count;
        ws.done = (cur_conf == 0) ? 1 : 0;
        d_walker_state[wid] = ws;
        if (d_walker_best_conf != nullptr) d_walker_best_conf[wid] = best_conf;
        if (P.has_best_col == 0) atomic_fetch_min_explicit(d_best_conf, best_conf, memory_order_relaxed);
        d_walker_moves[wid] = slice_done;
    }
}
)MSL";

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

std::string sanitize_metal_tag(const std::string &dev_name) {
    std::string slug = "metal-";
    bool prev_dash = true;
    for (unsigned char ch : dev_name) {
        if (std::isalnum(ch)) {
            slug.push_back(static_cast<char>(std::tolower(ch)));
            prev_dash = false;
        } else if (!prev_dash) {
            slug.push_back('-');
            prev_dash = true;
        }
    }
    while (!slug.empty() && slug.back() == '-')
        slug.pop_back();
    if (slug == "metal" || slug.empty())
        slug = "metal-gpu";
    return slug;
}

void usage() {
    std::fprintf(
        stderr,
        "usage: metal_racer (version 8.6.1) <graph.edges> <k> [--lits=<file>] [--assume=<l1,l2,...>]\n"
        "                   [--init-col=<f1[,f2,...]>] [--warm-fraction=<0..1>] [--dls=mix|on|off]\n"
        "                   [--wide-shake=off|auto|on] [--best-out=<file>]\n"
        "                   [--stop-file=<path>] [--elite-dir=<dir>] [--elite-poll=<sec>] [--no-persist]\n"
        "                   [--time=<sec>] [--walkers=<W|auto>] [--max-iters=<N>] [--seed=<S>]\n"
        "                   [--harvest=<K>] [--harvest-out=<jsonl>] [--priority=inherit|belownormal|normal] [--quiet]\n");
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
    int dls_mode = 1;
    int wide_shake_mode = 0; // 0=off, 1=auto for n > 4096, 2=on
    int walkers = 0;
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
            std::printf("metal_racer 8.6.1\n");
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

    // Root domain + singleton propagation on CPU (exits cleanly before any Metal API call).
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
                stop_file.signal_sat("metal_racer");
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
                if (!quiet)
                    std::printf("COLOURING %s\n", digits.c_str());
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
        std::fprintf(stderr, "error: Metal gamma16 requires max degree <= 32767\n");
        return 2;
    }

    lan::ElitePool elite_pool(elite_dir, lan::graph_signature(g.n, k, g.edges), g.n, k, 12, 15, 2);
    const bool track_best_col = !best_out_path.empty() || elite_pool.enabled();

    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            std::fprintf(stderr, "No Metal GPU device available\n");
            return 2;
        }
        const std::string backend_tag = sanitize_metal_tag([[device name] UTF8String]);

        NSError *compileErr = nil;
        NSString *src = [NSString stringWithUTF8String:kMetalRacerMSL];
        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
#if defined(__MAC_15_0)
        if (@available(macOS 15.0, *)) {
            opts.languageVersion = MTLLanguageVersion3_2;
        } else
#endif
#if defined(__MAC_14_0)
            if (@available(macOS 14.0, *)) {
            opts.languageVersion = MTLLanguageVersion3_1;
        } else
#endif
#if defined(__MAC_13_0)
            if (@available(macOS 13.0, *)) {
            opts.languageVersion = MTLLanguageVersion3_0;
        } else
#endif
        {
            opts.languageVersion = MTLLanguageVersion2_4;
        }
        id<MTLLibrary> library = [device newLibraryWithSource:src options:opts error:&compileErr];
        if (!library && opts.languageVersion != MTLLanguageVersion2_4) {
            opts.languageVersion = MTLLanguageVersion2_4;
            compileErr = nil;
            library = [device newLibraryWithSource:src options:opts error:&compileErr];
        }
        if (!library) {
            std::fprintf(stderr, "Metal shader compile error: %s\n",
                         compileErr ? [[compileErr localizedDescription] UTF8String] : "unknown");
            return 2;
        }
        id<MTLFunction> fn = [library newFunctionWithName:@"kempe_tabu_kernel"];
        if (!fn) {
            std::fprintf(stderr, "Metal kernel kempe_tabu_kernel not found\n");
            return 2;
        }
        id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&compileErr];
        if (!pso) {
            std::fprintf(stderr, "Metal pipeline error: %s\n",
                         compileErr ? [[compileErr localizedDescription] UTF8String] : "unknown");
            return 2;
        }
        if ([pso threadExecutionWidth] != 32) {
            std::fprintf(stderr, "unsupported Metal SIMD width: %lu (require 32)\n",
                         static_cast<unsigned long>([pso threadExecutionWidth]));
            return 2;
        }
        id<MTLCommandQueue> queue = [device newCommandQueue];
        if (!queue) {
            std::fprintf(stderr, "Metal command queue creation failed\n");
            return 2;
        }

        if (walkers <= 0) {
            const uint64_t gib = static_cast<uint64_t>([device recommendedMaxWorkingSetSize]) >> 30;
            int auto_w = 1024;
            if (g.n <= 4096) {
                if (gib >= 24)
                    auto_w = 2048;
                else
                    auto_w = 1024; // M1/M2 mini/air class
            } else {
                if (gib >= 64)
                    auto_w = 512;
                else if (gib >= 24)
                    auto_w = 512;
                else
                    auto_w = 256;
            }
            walkers = std::max(harvest_target, auto_w);
        }
        const int warm_walkers =
            (n_init_cols == 0 || warm_fraction == 0) ? 0
            : std::max(1, std::min(walkers, static_cast<int>(walkers * warm_fraction + 0.5)));
        const int harvest_cap = std::min(harvest_target, walkers);

        const MTLResourceOptions shared = MTLResourceStorageModeShared;
        auto mkBuf = [&](size_t bytes) -> id<MTLBuffer> {
            const size_t req = std::max<size_t>(bytes, 16);
            id<MTLBuffer> b = (req <= static_cast<size_t>([device maxBufferLength]))
                                  ? [device newBufferWithLength:req options:shared]
                                  : nil;
            if (!b) {
                std::fprintf(stderr, "Metal buffer allocation failed: %zu bytes (maxBufferLength=%llu)\n", req,
                             static_cast<unsigned long long>([device maxBufferLength]));
                std::exit(2);
            }
            return b;
        };

        id<MTLBuffer> b_off = mkBuf(g.off.size() * sizeof(int));
        std::memcpy([b_off contents], g.off.data(), g.off.size() * sizeof(int));
        id<MTLBuffer> b_nbr = mkBuf(std::max<size_t>(1, g.nbr.size()) * sizeof(int));
        if (!g.nbr.empty())
            std::memcpy([b_nbr contents], g.nbr.data(), g.nbr.size() * sizeof(int));
        id<MTLBuffer> b_rootdom = mkBuf(rootdom.size() * sizeof(uint16_t));
        std::memcpy([b_rootdom contents], rootdom.data(), rootdom.size() * sizeof(uint16_t));
        id<MTLBuffer> b_init = mkBuf(std::max<size_t>(1, init_cols.size()) * sizeof(int));
        if (!init_cols.empty())
            std::memcpy([b_init contents], init_cols.data(), init_cols.size() * sizeof(int));

        const size_t wn = static_cast<size_t>(walkers) * static_cast<size_t>(g.n);
        id<MTLBuffer> b_col = mkBuf(wn * sizeof(int));
        id<MTLBuffer> b_gamma = mkBuf(wn * static_cast<size_t>(k) * sizeof(int16_t));
        id<MTLBuffer> b_tabu = mkBuf(wn * static_cast<size_t>(k) * sizeof(uint32_t));
        id<MTLBuffer> b_bfs_q = mkBuf(wn * sizeof(int));
        id<MTLBuffer> b_inchain = mkBuf(wn * sizeof(uint8_t));
        id<MTLBuffer> b_conf_verts = mkBuf(wn * sizeof(int));
        id<MTLBuffer> b_conf_pos = mkBuf(wn * sizeof(int));
        id<MTLBuffer> b_vweight = mkBuf(wn * sizeof(uint16_t));
        id<MTLBuffer> b_stop = mkBuf(sizeof(int32_t));
        id<MTLBuffer> b_found_w = mkBuf(sizeof(int32_t));
        id<MTLBuffer> b_found_cnt = mkBuf(sizeof(int32_t));
        id<MTLBuffer> b_out_cols = mkBuf(static_cast<size_t>(harvest_cap) * static_cast<size_t>(g.n) * sizeof(int));
        id<MTLBuffer> b_best_conf = mkBuf(sizeof(int32_t));
        id<MTLBuffer> b_own_best_score = mkBuf(static_cast<size_t>(walkers) * sizeof(int32_t));
        id<MTLBuffer> b_own_best_col = mkBuf(!track_best_col ? 16 : wn * sizeof(int));
        id<MTLBuffer> b_walker_moves = mkBuf(static_cast<size_t>(walkers) * sizeof(uint64_t));
        id<MTLBuffer> b_walker_state = mkBuf(static_cast<size_t>(walkers) * sizeof(WalkerState));
        id<MTLBuffer> b_lane_rng = mkBuf(static_cast<size_t>(walkers) * 32ULL * sizeof(uint64_t));
        id<MTLBuffer> b_reinit_mode = mkBuf(static_cast<size_t>(walkers) * sizeof(int32_t));
        id<MTLBuffer> b_walker_best_conf = mkBuf(static_cast<size_t>(walkers) * sizeof(int32_t));

        *static_cast<int32_t *>([b_best_conf contents]) = INT_MAX;
        {
            int32_t *scores = static_cast<int32_t *>([b_own_best_score contents]);
            int32_t *rmodes = static_cast<int32_t *>([b_reinit_mode contents]);
            int32_t *wb = static_cast<int32_t *>([b_walker_best_conf contents]);
            for (int w = 0; w < walkers; w++) {
                scores[w] = INT_MAX;
                rmodes[w] = 2;
                wb[w] = INT_MAX;
            }
        }

        const uint64_t round_iters = max_iters > 0 ? max_iters : 2000000ULL;
        const uint64_t m_edges = std::max<uint64_t>(1ULL, static_cast<uint64_t>(g.edges.size()));
        const uint64_t work_scale =
            (g.n <= 4096) ? 1ULL : std::max<uint64_t>(4ULL, (uint64_t(g.n) + m_edges / 4ULL) / 2048ULL);
        const uint64_t target_walker_iters = std::max<uint64_t>(65536ULL, 600000ULL / work_scale);
        const uint64_t per_cb_iters =
            std::clamp<uint64_t>(target_walker_iters / uint64_t(std::max(1, walkers)), 16ULL, 8192ULL);

        const bool wide_shake = (wide_shake_mode == 2) || (wide_shake_mode == 1 && g.n > 4096);
        std::vector<std::pair<std::string, std::string>> harvested;
        std::unordered_set<std::string> hseen;
        uint64_t total_moves = 0;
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
            *static_cast<int32_t *>([b_found_w contents]) = -1;
            *static_cast<int32_t *>([b_found_cnt contents]) = 0;
            *static_cast<volatile int32_t *>([b_stop contents]) = 0;

            const uint64_t rseed = seed + round * 100003ULL;

            auto dispatch_cb = [&](int init_mode_arg, uint32_t slice_iters_arg, int walker_base_arg,
                                   int chunk_w) -> bool {
                RacerParams params{};
                params.n = g.n;
                params.k = k;
                params.max_iters_lo = static_cast<uint32_t>(round_iters & 0xffffffffULL);
                params.max_iters_hi = static_cast<uint32_t>(round_iters >> 32);
                params.seed_lo = static_cast<uint32_t>(rseed & 0xffffffffULL);
                params.seed_hi = static_cast<uint32_t>(rseed >> 32);
                params.harvest_cap = need_now;
                params.warm_walkers = warm_walkers;
                params.n_init_cols = n_init_cols;
                params.dls_mode = dls_mode;
                params.wide_shake = wide_shake ? 1 : 0;
                params.has_best_col = track_best_col ? 1 : 0;
                params.init_mode = init_mode_arg;
                params.slice_iters = slice_iters_arg;
                params.walker_base = walker_base_arg;
                params._pad0 = 0;

                id<MTLCommandBuffer> cmdBuf = [queue commandBuffer];
                if (!cmdBuf) {
                    std::fprintf(stderr, "Metal commandBuffer creation failed\n");
                    return false;
                }
                id<MTLComputeCommandEncoder> enc = [cmdBuf computeCommandEncoder];
                if (!enc) {
                    std::fprintf(stderr, "Metal computeCommandEncoder creation failed\n");
                    return false;
                }
                [enc setComputePipelineState:pso];
                [enc setBytes:&params length:sizeof(RacerParams) atIndex:0];
                [enc setBuffer:b_off offset:0 atIndex:1];
                [enc setBuffer:b_nbr offset:0 atIndex:2];
                [enc setBuffer:b_rootdom offset:0 atIndex:3];
                [enc setBuffer:b_init offset:0 atIndex:4];
                [enc setBuffer:b_col offset:0 atIndex:5];
                [enc setBuffer:b_gamma offset:0 atIndex:6];
                [enc setBuffer:b_tabu offset:0 atIndex:7];
                [enc setBuffer:b_bfs_q offset:0 atIndex:8];
                [enc setBuffer:b_inchain offset:0 atIndex:9];
                [enc setBuffer:b_conf_verts offset:0 atIndex:10];
                [enc setBuffer:b_conf_pos offset:0 atIndex:11];
                [enc setBuffer:b_vweight offset:0 atIndex:12];
                [enc setBuffer:b_stop offset:0 atIndex:13];
                [enc setBuffer:b_found_w offset:0 atIndex:14];
                [enc setBuffer:b_found_cnt offset:0 atIndex:15];
                [enc setBuffer:b_out_cols offset:0 atIndex:16];
                [enc setBuffer:b_best_conf offset:0 atIndex:17];
                [enc setBuffer:b_own_best_score offset:0 atIndex:18];
                [enc setBuffer:b_own_best_col offset:0 atIndex:19];
                [enc setBuffer:b_walker_moves offset:0 atIndex:20];
                [enc setBuffer:b_walker_state offset:0 atIndex:21];
                [enc setBuffer:b_lane_rng offset:0 atIndex:22];
                [enc setBuffer:b_reinit_mode offset:0 atIndex:23];
                [enc setBuffer:b_walker_best_conf offset:0 atIndex:24];
                [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(chunk_w), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [enc endEncoding];
                [cmdBuf commit];
                [cmdBuf waitUntilCompleted];
                if ([cmdBuf status] == MTLCommandBufferStatusError) {
                    std::fprintf(stderr, "Metal command buffer error: %s\n",
                                 [cmdBuf error] ? [[[cmdBuf error] localizedDescription] UTF8String] : "unknown");
                    return false;
                }
                return true;
            };

            uint64_t round_done = 0;
            bool need_init = true;
            if (g.n > 4096 || walkers > 512) {
                // Chunk init_mode=1, slice_iters=0 in 128-walker batches (< 6 ms per CB even on 21,590v).
                for (int wb = 0; wb < walkers; wb += 128) {
                    if (stop_file.triggered())
                        break;
                    if (time_limit > 0 && timer.seconds() >= time_limit)
                        break;
                    if (*static_cast<const int32_t *>([b_stop contents]) != 0)
                        break;
                    if (*static_cast<const int32_t *>([b_found_cnt contents]) >= need_now)
                        break;
                    const int chunk_w = std::min(128, walkers - wb);
                    if (!dispatch_cb(1, 0u, wb, chunk_w))
                        return 2;
                }
                need_init = false;
            }

            while (round_done < round_iters) {
                if (stop_file.triggered()) {
                    *static_cast<volatile int32_t *>([b_stop contents]) = 1;
                    break;
                }
                if (time_limit > 0 && timer.seconds() >= time_limit)
                    break;
                if (*static_cast<const int32_t *>([b_stop contents]) != 0)
                    break;
                if (*static_cast<const int32_t *>([b_found_cnt contents]) >= need_now)
                    break;

                const uint64_t this_slice = std::min(per_cb_iters, round_iters - round_done);
                std::memset([b_walker_moves contents], 0, static_cast<size_t>(walkers) * sizeof(uint64_t));
                if (!dispatch_cb(need_init ? 1 : 0, static_cast<uint32_t>(this_slice), 0, walkers))
                    return 2;

                const uint64_t *wm = static_cast<const uint64_t *>([b_walker_moves contents]);
                for (int w = 0; w < walkers; w++)
                    total_moves += wm[w];
                round_done += this_slice;
                need_init = false;
            }

            const int found_cnt = *static_cast<const int32_t *>([b_found_cnt contents]);
            const int take = std::min(found_cnt, need_now);
            if (take > 0) {
                const int *out_ptr = static_cast<const int *>([b_out_cols contents]);
                for (int s = 0; s < take && static_cast<int>(harvested.size()) < harvest_target; s++) {
                    std::vector<int> cand(out_ptr + static_cast<size_t>(s) * g.n,
                                          out_ptr + static_cast<size_t>(s + 1) * g.n);
                    std::string why;
                    if (!sc::verify_colouring(g, k, cand, lits, why)) {
                        std::fprintf(stderr, "INTERNAL ERROR: Metal colouring failed CPU verification: %s\n",
                                     why.c_str());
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
                const int32_t *scores = static_cast<const int32_t *>([b_own_best_score contents]);
                int bw = -1;
                int bs = INT_MAX;
                for (int w = 0; w < walkers; w++) {
                    if (scores[w] < bs) {
                        bs = scores[w];
                        bw = w;
                    }
                }
                if (bw >= 0 && bs < last_published_conf) {
                    const int *bptr = static_cast<const int *>([b_own_best_col contents]) +
                                      static_cast<size_t>(bw) * static_cast<size_t>(g.n);
                    std::vector<int> best_tmp(bptr, bptr + g.n);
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

            int32_t *rmodes = static_cast<int32_t *>([b_reinit_mode contents]);
            if (persist) {
                const int32_t *wb = static_cast<const int32_t *>([b_walker_best_conf contents]);
                std::vector<int> order(static_cast<size_t>(walkers));
                for (int w = 0; w < walkers; w++)
                    order[static_cast<size_t>(w)] = w;
                std::sort(order.begin(), order.end(), [&](int a, int b) { return wb[a] < wb[b]; });
                const int keep_end = std::max(1, (walkers * 50) / 100);
                const int elite_end = std::min(walkers, (walkers * 80) / 100);
                const auto &elites = elite_pool.elites();
                int *col_ptr = static_cast<int *>([b_col contents]);
                for (int rank = 0; rank < walkers; rank++) {
                    const int wid = order[static_cast<size_t>(rank)];
                    if (rank < keep_end) {
                        rmodes[wid] = 0;
                    } else if (rank < elite_end) {
                        if (!elites.empty()) {
                            const auto &src = elites[static_cast<size_t>(rank - keep_end) % elites.size()];
                            int *dst = col_ptr + static_cast<size_t>(wid) * static_cast<size_t>(g.n);
                            for (int v = 0; v < g.n; v++)
                                dst[v] = static_cast<int>(src.col[static_cast<size_t>(v)]);
                            lan::perturb_coloring_ints(dst, g.n, k, rootdom.data(), g.edges, 0.015, host_rng);
                            rmodes[wid] = 1;
                        } else {
                            rmodes[wid] = 0;
                        }
                    } else {
                        rmodes[wid] = 2;
                    }
                }
            } else {
                for (int w = 0; w < walkers; w++)
                    rmodes[w] = 2;
            }
        }

        int best_conf_out = *static_cast<const int32_t *>([b_best_conf contents]);
        int best_w_idx = -1;
        if (track_best_col) {
            const int32_t *scores = static_cast<const int32_t *>([b_own_best_score contents]);
            int best_s = INT_MAX;
            for (int w = 0; w < walkers; w++) {
                if (scores[w] < best_s) {
                    best_s = scores[w];
                    best_w_idx = w;
                }
            }
            best_conf_out = best_s;
        }
        if (!harvested.empty()) {
            stop_file.signal_sat("metal_racer");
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
                    g.n, g.edges.size(), k, walkers, static_cast<unsigned long long>(total_moves), harvested.size(),
                    best_out_path.c_str(), timer.seconds(), backend_tag.c_str());
            } else {
                std::printf(
                    "RESULT COLOURABLE n=%d m=%zu k=%d walkers=%d moves=%llu harvested=%zu best_conf=0 seconds=%.3f backend=%s\n",
                    g.n, g.edges.size(), k, walkers, static_cast<unsigned long long>(total_moves), harvested.size(),
                    timer.seconds(), backend_tag.c_str());
            }
            if (!quiet)
                std::printf("COLOURING %s\n", harvested[0].second.c_str());
            return 10;
        }

        if (!best_out_path.empty() && best_w_idx >= 0 && best_conf_out < INT_MAX) {
            const int *bptr = static_cast<const int *>([b_own_best_col contents]) +
                              static_cast<size_t>(best_w_idx) * static_cast<size_t>(g.n);
            std::vector<int> best_col_host(bptr, bptr + g.n);
            int lit_viol = 0;
            const int verified_conf = count_colouring_conflicts(g, k, best_col_host, lits, lit_viol);
            if (verified_conf != best_conf_out || lit_viol != 0) {
                std::fprintf(stderr, "INTERNAL ERROR: Metal best-out mismatch (reported=%d verified=%d lit_viol=%d)\n",
                             best_conf_out, verified_conf, lit_viol);
                return 2;
            }
            if (!lan::write_coloring_file(best_out_path, best_col_host))
                return 2;
            if (stop_file.triggered()) {
                std::printf(
                    "RESULT STOPPED n=%d m=%zu k=%d walkers=%d moves=%llu harvested=0 best_conf=%d best_conf_verified=%d lit_viol=%d best_out=%s seconds=%.3f backend=%s\n",
                    g.n, g.edges.size(), k, walkers, static_cast<unsigned long long>(total_moves), best_conf_out,
                    verified_conf, lit_viol, best_out_path.c_str(), timer.seconds(), backend_tag.c_str());
                return 0;
            }
            std::printf(
                "RESULT TIMEOUT n=%d m=%zu k=%d walkers=%d moves=%llu harvested=0 best_conf=%d best_conf_verified=%d lit_viol=%d best_out=%s seconds=%.3f backend=%s\n",
                g.n, g.edges.size(), k, walkers, static_cast<unsigned long long>(total_moves), best_conf_out,
                verified_conf, lit_viol, best_out_path.c_str(), timer.seconds(), backend_tag.c_str());
            return 0;
        }

        if (stop_file.triggered()) {
            std::printf(
                "RESULT STOPPED n=%d m=%zu k=%d walkers=%d moves=%llu harvested=0 best_conf=%d seconds=%.3f backend=%s\n",
                g.n, g.edges.size(), k, walkers, static_cast<unsigned long long>(total_moves),
                (best_conf_out == INT_MAX ? -1 : best_conf_out), timer.seconds(), backend_tag.c_str());
            return 0;
        }

        std::printf(
            "RESULT TIMEOUT n=%d m=%zu k=%d walkers=%d moves=%llu harvested=0 best_conf=%d seconds=%.3f backend=%s\n",
            g.n, g.edges.size(), k, walkers, static_cast<unsigned long long>(total_moves),
            (best_conf_out == INT_MAX ? -1 : best_conf_out), timer.seconds(), backend_tag.c_str());
        return 0;
    }
}
