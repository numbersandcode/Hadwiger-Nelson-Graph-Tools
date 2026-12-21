// GPU local search for proper colorings of unit-distance graphs.
//
// The GPU proposes colourings. Before accepting a row, the CPU checks the colour
// range, conflict count, conflicting edges and hash. Failure to find a colouring
// leaves the question open.
//
//   gpu_colour witness <H.edges> <out_dir> [--k=4] [--seconds=60] [options]
//   gpu_colour colour  <G.edges> <out_dir> [--k=5] [--pairs=<file> | --all-pairs-within=<d>] [--seconds=60] [options]
//   gpu_colour test    [--example=<edges>] [--big=<edges>] [--big-k=5]
//
// Many independent TabuCol walkers run on the GPU, one warp per walker. Each walker keeps a gamma table (neighbour
// colour counts), a tabu table, the list of conflicting vertices and the colour-permutation-invariant hash of its
// colouring. All randomness is counter-based (a hash of the walker seed, the iteration and the move), so the CPU
// reference implementation in this file follows exactly the same trajectory; `test` checks that bit for bit.
//
// Gamma counts use eight bits up to degree 255 and sixteen bits through 65,535.
// --gamma16 selects the wider counters even for low-degree graphs. The move key
// depends on the maximum degree, independently of the count type. Degrees above
// 2,047 require a wider delta field (see move_key_wide).

#include "cli_numbers.hpp"
#include "gpu_compat.h" // CUDA (nvcc) or HIP (AMD, clang -x hip) from this one source; see the header

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <ctime>
#include <functional>
#include <cstdint>
#include <cstdio>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_set>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#define POPEN _popen
#define PCLOSE _pclose
#else
#include <sched.h>
#include <unistd.h>
#define POPEN popen
#define PCLOSE pclose
#endif

namespace fs = std::filesystem;
typedef unsigned long long u64;

#define HD __host__ __device__ __forceinline__
#define CK(x)                                                                                                          \
    do {                                                                                                               \
        cudaError_t e_ = (x);                                                                                          \
        if (e_ != cudaSuccess) {                                                                                       \
            fprintf(stderr, GPU_API_NAME " error: %s at %s:%d: %s\n", #x, __FILE__, __LINE__, cudaGetErrorString(e_)); \
            exit(4);                                                                                                   \
        }                                                                                                              \
    } while (0)

static const int KMAX = 16;                    // largest supported k
static const gc_mask_t FULLMASK = 0xFFFFFFFFu; // 32 lanes (one warp per walker); 64-bit type on HIP
static const int HLL_P = 14;                   // HyperLogLog registers: 2^14
static const uint32_t NONE = 0xFFFFFFFFu;
static const uint32_t GAMMA8_MAXDEG = 255;      // the 8-bit gamma path's degree limit
static const uint32_t GAMMA16_MAXDEG = 65535;   // the 16-bit gamma path's degree limit
static const uint32_t NARROW_KEY_MAXDEG = 2047; // move_key's 12-bit delta field holds deltas in [-2048, 2047]
enum { MODE_WITNESS = 0, MODE_COLOUR = 1 };
enum {
    ST_RECORDS,
    ST_NEW,
    ST_DFULL,
    ST_PNEW,
    ST_PFULL,
    ST_EDGEERR,
    ST_RESV_WRITES,
    ST_RESV_LOCKFAIL,
    ST_CDROP,
    ST_PDROP,
    ST_N = 16
};

// ------------------------------------------------------------------------------------------------------------------
// Primitives shared by the GPU kernel and the CPU reference (they define the algorithm; both sides must agree).
// ------------------------------------------------------------------------------------------------------------------
HD u64 mix64(u64 z) {
    z += 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
HD uint32_t mix32(uint32_t h) {
    h ^= h >> 16;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    h *= 0xC2B2AE35u;
    h ^= h >> 16;
    return h;
}
// Reservoir sampling (Algorithm R). After the first R samples, replace a uniformly selected
// slot with probability R / (count + 1). Use a 64-bit count for long runs.
HD int reservoir_slot(u64 h, u64 cnt, uint32_t R) {
    if (cnt < R)
        return (int)cnt;
    const u64 r = mix64(h ^ (cnt * 0x9E3779B97F4A7C15ULL)) % (cnt + 1);
    return r < R ? (int)r : -1;
}
// Zobrist key of a vertex. A colour class's key is the XOR of its vertices' keys; the colouring's hash combines the
// class keys commutatively, so it is invariant under permutations of the colours (it hashes the partition).
HD u64 zob(uint32_t v) { return mix64(0x5851F42D4C957F2DULL ^ ((u64)v * 0x9E3779B97F4A7C15ULL)); }
HD u64 class_hash(const u64 *S, uint32_t k) {
    u64 h = 0;
    for (uint32_t c = 0; c < k; ++c)
        h += mix64(S[c] ^ 0xA0761D6478BD642FULL);
    return h ? h : 1ULL;
}
HD u64 iter_rand(u64 seed, u64 iter) { return mix64(seed ^ (iter * 0xD1B54A32D192ED03ULL)); }
HD uint32_t cand_rand(u64 ru, uint32_t v, uint32_t c) {
    return mix32((uint32_t)ru ^ (v * 0x9E3779B1u) ^ (c * 0x85EBCA77u + 0x27D4EB2Fu)) >> 12; // 20 bits
}
// A move's key: smaller is better. Delta first, then a random tie-break, then (v, c) to make keys unique.
HD u64 move_key(int d, uint32_t r20, uint32_t v, uint32_t c) {
    return ((u64)(uint32_t)(d + 2048) << 52) | ((u64)r20 << 32) | ((u64)v << 8) | (u64)c;
}
// The same order for deltas in [-65535, 65535] (maximum degree above NARROW_KEY_MAXDEG, 16-bit gamma only): a 17-bit
// delta field and the top 15 of the 20 random bits. The low 32 bits ((v, c)) are laid out as in move_key.
HD u64 move_key_wide(int d, uint32_t r20, uint32_t v, uint32_t c) {
    return ((u64)(uint32_t)(d + 65536) << 47) | ((u64)(r20 >> 5) << 32) | ((u64)v << 8) | (u64)c;
}
// The move key of the gamma count type GT: the 8-bit path always uses move_key; the 16-bit path uses move_key unless the
// graph's maximum degree exceeds NARROW_KEY_MAXDEG (wide), so both paths agree whenever both are valid.
template <typename GT> HD u64 move_key_t(bool wide, int d, uint32_t r20, uint32_t v, uint32_t c) {
    if constexpr (sizeof(GT) == 1) {
        return move_key(d, r20, v, c);
    } else {
        return wide ? move_key_wide(d, r20, v, c) : move_key(d, r20, v, c);
    }
}
HD uint32_t tenure_of(uint32_t nl, u64 ru, uint32_t alpha_milli, uint32_t tl_rand) {
    u64 t = ((u64)alpha_milli * nl) / 1000 + mix32((uint32_t)(ru >> 32)) % tl_rand;
    return t < 1 ? 1u : (t > 16000 ? 16000u : (uint32_t)t);
}
HD uint32_t init_key(uint32_t cnt, uint32_t rs32, uint32_t v, uint32_t c) {
    return (cnt << 24) | ((mix32(rs32 ^ (v * 0x9E3779B1u) ^ (c * 0x7FEB352Du)) >> 16) << 8) | c;
}
// The greedy start colouring's key for the gamma count type GT. init_key holds counts below 256 (8-bit path); the
// 16-bit path widens the same bits to 64, so the keys are equal whenever cnt < 256.
template <typename GT> struct InitKey {
    typedef uint32_t T;
};
template <> struct InitKey<uint16_t> {
    typedef u64 T;
};
template <typename GT> HD typename InitKey<GT>::T init_key_t(uint32_t cnt, uint32_t rs32, uint32_t v, uint32_t c) {
    if constexpr (sizeof(GT) == 1) {
        return init_key(cnt, rs32, v, c);
    } else {
        return ((u64)cnt << 24) | (u64)init_key(0, rs32, v, c);
    }
}
HD u64 restart_seed(u64 seed, uint32_t r) { return mix64(seed ^ (0x632BE59BD9B4E019ULL * (u64)(r + 1))); }
HD u64 sub_rand(u64 r, uint32_t j) { return mix64(r ^ (0xA24BAED4963EE407ULL * (u64)(j + 1))); }
HD uint32_t pick_other(uint32_t r, uint32_t k, uint32_t cur) {
    uint32_t c = r % (k - 1);
    return c >= cur ? c + 1 : c;
}
HD uint32_t gcd_u32(uint32_t a, uint32_t b) {
    while (b) {
        uint32_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}
HD void order_params(u64 rs, uint32_t n, uint32_t &start, uint32_t &step) {
    start = (uint32_t)(rs % n);
    step = 1;
    if (n > 2) {
        step = 1 + (uint32_t)((rs >> 32) % (n - 1));
        while (gcd_u32(step, n) != 1) {
            ++step;
            if (step >= n)
                step = 1;
        }
    }
}
HD u64 set_slot(u64 key, u64 mask) { return mix64(key ^ 0x2545F4914F6CDD1DULL) & mask; }
HD size_t al16(size_t x) { return (x + 15) & ~(size_t)15; }
static const u64 KEMPE_SALT = 0x94D049BB133111EBULL;
static u64 walker_seed(u64 base, uint32_t i) { return mix64(base * 0x9E3779B97F4A7C15ULL + 0x1234567ULL + i); }

// One stored colouring's claims, checked on the CPU.
struct RowMeta {
    u64 hash, iter;
    uint32_t e, g, walker, nconf;
};

// Persistent scalar state of one walker (identical layout on host and device).
struct WS {
    u64 iter, seed, S[KMAX], rec_count, rec_xor, tabu_moves, kempe_moves, kempe_size, perturbs, restarts;
    u64 target_hits, retargets;
    int nconf, best, minconf, pad0; // nconf and best count conflicts of H - target; minconf counts conflicts of H
    uint32_t itl, since_restart, restart_idx, proper_streak, needs_init, nl, err, target, target_since, pad1;
};

// The algorithm's parameters (identical meaning for GPU and CPU).
struct Algo {
    uint32_t k = 4, mode = MODE_WITNESS, rec_lo = 1, rec_hi = 2;
    uint32_t tl_alpha_milli = 600, tl_rand = 10, kempe_ppm = 0, kempe_proper = 4, perturb_n = 1, restart_iters = 0;
    uint32_t init_perturb = 0;
    uint32_t target_walkers = 0, target_budget = 50000; // walkers 0..target_walkers-1 search H - t for a target edge t
    u64 seed = 1;
    std::vector<uint8_t> init_col; // start colourings: init_nrows rows of n colours (empty = randomised greedy)
    uint32_t init_nrows = 0, init_walkers = 0xFFFFFFFFu; // walkers 0..init_walkers-1 start from the rows
    bool gamma16 = false; // force 16-bit gamma counts (chosen anyway when the maximum degree exceeds 255; use_gamma16)
};

// Kernel parameters, passed by value.
struct KP {
    uint32_t n, m, k, stride, nwalk, wpb, steps, mode, rec_lo, rec_hi;
    uint32_t tl_alpha_milli, tl_rand, kempe_ppm, kempe_proper, perturb_n, restart_iters, init_perturb, has_init;
    uint32_t shared_state, record, maxprobe, dsat, R, pcap, ccap, wide_key; // wide_key: move_key_wide (16-bit gamma)
    uint32_t target_walkers, target_budget, ntargets, init_walkers;
    size_t wbytes, n_pad, tabu_bytes;
    u64 dmask, pmask;
    const uint32_t *off, *nbr, *eid, *eu, *ev, *targets;
    const uint8_t *init_col;
    uint8_t *colG;
    uint8_t *tabuG;
    WS *ws;
    uint8_t *scratch;
    u64 *dset;
    uint32_t *hll;
    u64 *stat;
    u64 *edge_distinct;
    uint8_t *rrows;
    RowMeta *rmeta;
    uint32_t *rlock;
    u64 *pset;
    uint32_t *prow_n;
    uint8_t *prows;
    RowMeta *pmeta;
    uint32_t *crow_n;
    uint8_t *crows;
    RowMeta *cmeta;
};

// Per-walker working memory layout (in shared memory, or in a global scratch area for big graphs). isz is the index
// size (2 or 4 bytes), gsz the gamma count size (1 or 2 bytes); gamma rows hold `stride` counts and span a multiple of
// 4 bytes (gamma_stride).
struct Layout {
    size_t col, tabu, gam, L, pos, q, mark, S, tail, total;
};
HD Layout make_layout(uint32_t n, uint32_t k, uint32_t stride, bool shared, size_t isz, size_t gsz) {
    Layout l;
    size_t o = 0;
    l.col = l.tabu = 0;
    if (shared) {
        l.col = o;
        o += al16(n);
        l.tabu = o;
        o += al16((size_t)n * k * 2);
    }
    l.gam = o;
    o += al16((size_t)n * stride * gsz);
    l.L = o;
    o += al16((size_t)n * isz);
    l.pos = o;
    o += al16((size_t)n * isz);
    l.q = o;
    o += al16((size_t)n * isz);
    l.mark = o;
    o += al16((size_t)((n + 31) / 32) * 4);
    l.S = o;
    o += KMAX * 8;
    l.tail = o;
    o += 16;
    l.total = o;
    return l;
}
// Counts per gamma row: 8-bit rows hold k rounded up to a multiple of 4 (as before); 16-bit rows hold k rounded up to
// an even number, so every row spans a multiple of 4 bytes and k = 5, 6 cost 12 bytes per vertex, not 16.
static uint32_t gamma_stride(uint32_t k, bool g16) {
    if (g16)
        return (k + 1) & ~1u;
    return k <= 4 ? 4u : (uint32_t)((k + 3) / 4 * 4);
}

// ------------------------------------------------------------------------------------------------------------------
// GPU kernel: one warp = one walker.
// ------------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ u64 warp_min64(u64 x) {
    uint32_t hi = (uint32_t)(x >> 32);
    uint32_t mh = gc_reduce_min(FULLMASK, hi);
    uint32_t lo = (hi == mh) ? (uint32_t)x : 0xFFFFFFFFu;
    uint32_t ml = gc_reduce_min(FULLMASK, lo);
    return ((u64)mh << 32) | ml;
}
__device__ __forceinline__ u64 warp_xor64(u64 x) {
    for (int o = 16; o; o >>= 1)
        x ^= __shfl_xor_sync(FULLMASK, x, o);
    return x;
}

// One walker's working view. IdxT: vertex index type (uint16_t or uint32_t); GT: gamma count type (uint8_t or
// uint16_t). gam holds n rows of `stride` counts: gam[v * stride + c] = neighbours of v with colour c.
template <typename IdxT, typename GT> struct DW {
    uint32_t n, k, stride, lane;
    bool wide; // move_key_wide (16-bit gamma, maximum degree above NARROW_KEY_MAXDEG)
    uint8_t *col;
    GT *gam;
    uint16_t *tabu;
    IdxT *L;
    IdxT *pos;
    IdxT *q;
    uint32_t *mark;
    u64 *S;
    uint32_t *tail;
    const uint32_t *off, *nbr, *eid;
    uint32_t nl;
    int nconf;
    uint32_t tgt; // the edge left out of this walker's graph (targeted walkers), or NONE
};

// gamma, the conflict list and the conflict count from scratch.
template <typename IdxT, typename GT> __device__ void d_rebuild(DW<IdxT, GT> &w) {
    const uint32_t lane = w.lane;
    for (uint32_t v = lane; v < w.n; v += 32) {
        GT *g = w.gam + (size_t)v * w.stride;
        if constexpr (sizeof(GT) == 1) {
            // 8-bit rows (stride a multiple of 4): zeroed in 32-bit words (byte types may alias them)
            uint32_t *row = (uint32_t *)g;
            for (uint32_t i = 0; i < w.stride / 4; ++i)
                row[i] = 0;
        } else {
            // 16-bit rows: zeroed through the count type, so the increments below cannot be reordered across type-punned
            // stores
            for (uint32_t i = 0; i < w.stride; ++i)
                g[i] = 0;
        }
        for (uint32_t j = w.off[v]; j < w.off[v + 1]; ++j)
            if (w.tgt == NONE || w.eid[j] != w.tgt)
                g[w.col[w.nbr[j]]]++;
    }
    __syncwarp();
    uint32_t nl = 0, sum = 0;
    for (uint32_t base = 0; base < w.n; base += 32) {
        uint32_t v = base + lane;
        bool c = false;
        if (v < w.n) {
            uint32_t gv = w.gam[(size_t)v * w.stride + w.col[v]];
            sum += gv;
            c = gv > 0;
        }
        uint32_t bm = __ballot_sync(FULLMASK, c);
        if (c) {
            uint32_t i = nl + __popc(bm & ((1u << lane) - 1));
            w.L[i] = (IdxT)v;
            w.pos[v] = (IdxT)i;
        }
        nl += __popc(bm);
    }
    sum = gc_reduce_add(FULLMASK, sum);
    w.nl = nl;
    w.nconf = (int)(sum / 2);
    __syncwarp();
}

// Class keys S[c] from scratch, written to out[0..KMAX).
template <typename IdxT, typename GT> __device__ void d_classes(DW<IdxT, GT> &w, u64 *out) {
    u64 acc[KMAX];
#pragma unroll
    for (int c = 0; c < KMAX; ++c)
        acc[c] = 0;
    for (uint32_t v = w.lane; v < w.n; v += 32) {
        uint32_t cv = w.col[v];
        u64 z = zob(v);
#pragma unroll
        for (int c = 0; c < KMAX; ++c)
            if (cv == (uint32_t)c)
                acc[c] ^= z;
    }
#pragma unroll
    for (int c = 0; c < KMAX; ++c) {
        u64 x = warp_xor64(acc[c]);
        if (w.lane == 0)
            out[c] = x;
    }
    __syncwarp();
}

// Recolour v to c, updating gamma, the conflict list, the conflict count and the class keys.
template <typename IdxT, typename GT> __device__ void d_move(DW<IdxT, GT> &w, uint32_t v, uint32_t c) {
    const uint32_t lane = w.lane;
    const uint32_t old = w.col[v];
    const GT *gv = w.gam + (size_t)v * w.stride;
    const int gold = gv[old], gnew = gv[c];
    const uint32_t beg = w.off[v], end = w.off[v + 1];
    uint32_t nl = w.nl;
    for (uint32_t base = beg; base < end; base += 32) {
        uint32_t j = base + lane, x = 0;
        bool rem = false, add = false;
        if (j < end && (w.tgt == NONE || w.eid[j] != w.tgt)) {
            x = w.nbr[j];
            GT *g = w.gam + (size_t)x * w.stride;
            uint32_t cx = w.col[x];
            bool before = g[cx] > 0;
            g[old] = (GT)(g[old] - 1);
            g[c] = (GT)(g[c] + 1);
            bool after = g[cx] > 0;
            rem = before && !after;
            add = !before && after;
        }
        uint32_t rm = __ballot_sync(FULLMASK, rem), am = __ballot_sync(FULLMASK, add);
        while (rm) {
            int b = __ffs(rm) - 1;
            rm &= rm - 1;
            uint32_t y = __shfl_sync(FULLMASK, x, b);
            if (lane == 0) {
                uint32_t i = w.pos[y], last = w.L[nl - 1];
                w.L[i] = (IdxT)last;
                w.pos[last] = (IdxT)i;
            }
            --nl;
            __syncwarp();
        }
        if (add) {
            uint32_t i = nl + __popc(am & ((1u << lane) - 1));
            w.L[i] = (IdxT)x;
            w.pos[x] = (IdxT)i;
        }
        nl += __popc(am);
        __syncwarp();
    }
    const bool vb = gold > 0, va = gnew > 0;
    if (lane == 0) {
        w.col[v] = (uint8_t)c;
        u64 z = zob(v);
        w.S[old] ^= z;
        w.S[c] ^= z;
        if (vb && !va) {
            uint32_t i = w.pos[v], last = w.L[nl - 1];
            w.L[i] = (IdxT)last;
            w.pos[last] = (IdxT)i;
        } else if (!vb && va) {
            w.L[nl] = (IdxT)v;
            w.pos[v] = (IdxT)nl;
        }
    }
    if (vb && !va)
        --nl;
    else if (!vb && va)
        ++nl;
    w.nl = nl;
    w.nconf += gnew - gold;
    __syncwarp();
}

// TabuCol move choice: the best (delta, random tie-break) move of a conflicting vertex that is not tabu or aspirates;
// if every move is tabu, the best move overall.
template <typename IdxT, typename GT> __device__ u64 d_select(const DW<IdxT, GT> &w, u64 ru, uint32_t itl, int best) {
    u64 kok = ~0ULL, kall = ~0ULL;
    for (uint32_t i = w.lane; i < w.nl; i += 32) {
        uint32_t v = w.L[i], cv = w.col[v];
        const GT *g = w.gam + (size_t)v * w.stride;
        int gv = g[cv];
        const uint16_t *tb = w.tabu + (size_t)v * w.k;
        for (uint32_t c = 0; c < w.k; ++c) {
            if (c == cv)
                continue;
            int d = (int)g[c] - gv;
            u64 key = move_key_t<GT>(w.wide, d, cand_rand(ru, v, c), v, c);
            kall = key < kall ? key : kall;
            if (tb[c] <= itl || w.nconf + d < best)
                kok = key < kok ? key : kok;
        }
    }
    kok = warp_min64(kok);
    kall = warp_min64(kall);
    return kok != ~0ULL ? kok : kall;
}

// Kempe interchange: swap colours a = col[v] and b on v's component of the {a, b}-subgraph. The conflict edge set is
// unchanged (an a-a edge inside the component becomes b-b; edges leaving the component see a third colour), so the
// conflict list and count stay valid. Returns the component size.
//
// gamma is updated with 32-bit atomics on packed counts (4 x 8-bit or 2 x 16-bit lanes per word; a lane is the count's
// element index modulo 4 / sizeof(GT), little-endian). Adding 2^shift or 2^32 - 2^shift changes only that lane provided
// the lane neither overflows nor underflows, and it does neither at any point of the update, whatever the order of the
// atomics: a decrement of (y, o) comes from a neighbour of y that has colour o and is counted in gam[y][o], so at most
// gam[y][o] decrements reach it (no borrow into the next lane); an increment of (y, nw) comes from a neighbour of y that
// is not counted in gam[y][nw], so the count stays at most deg(y) <= 255 (8-bit) or 65535 (16-bit) (no carry out).
template <typename IdxT, typename GT> __device__ uint32_t d_kempe(DW<IdxT, GT> &w, uint32_t v, uint32_t b) {
    const uint32_t lane = w.lane, a = w.col[v], nwords = (w.n + 31) / 32;
    for (uint32_t i = lane; i < nwords; i += 32)
        w.mark[i] = 0;
    __syncwarp();
    if (lane == 0) {
        w.q[0] = (IdxT)v;
        w.mark[v >> 5] = 1u << (v & 31);
        *w.tail = 1;
    }
    __syncwarp();
    uint32_t head = 0;
    for (;;) {
        uint32_t tail = *(volatile uint32_t *)w.tail;
        if (head >= tail)
            break;
        uint32_t cnt = min(32u, tail - head);
        if (lane < cnt) {
            uint32_t x = w.q[head + lane];
            for (uint32_t j = w.off[x]; j < w.off[x + 1]; ++j) {
                uint32_t y = w.nbr[j], cy = w.col[y];
                if ((cy == a || cy == b) && (w.tgt == NONE || w.eid[j] != w.tgt)) {
                    uint32_t bit = 1u << (y & 31);
                    if (!(atomicOr(&w.mark[y >> 5], bit) & bit)) {
                        uint32_t t = atomicAdd(w.tail, 1u);
                        w.q[t] = (IdxT)y;
                    }
                }
            }
        }
        head += cnt;
        __syncwarp();
    }
    const uint32_t size = *(volatile uint32_t *)w.tail;
    constexpr size_t LM = 4 / sizeof(GT) - 1;         // lane mask: counts per 32-bit word - 1 (3 or 1)
    constexpr uint32_t LB = 8 * (uint32_t)sizeof(GT); // lane width in bits (8 or 16)
    u64 X = 0;
    for (uint32_t i = lane; i < size; i += 32) {
        uint32_t x = w.q[i], o = w.col[x], nw = (o == a) ? b : a;
        X ^= zob(x);
        for (uint32_t j = w.off[x]; j < w.off[x + 1]; ++j) {
            if (w.tgt != NONE && w.eid[j] == w.tgt)
                continue;
            size_t y = w.nbr[j];
            size_t bo = y * w.stride + o, bn = y * w.stride + nw; // element indices into gam
            atomicAdd((uint32_t *)(w.gam + (bo & ~LM)), 0u - (1u << ((uint32_t)(bo & LM) * LB)));
            atomicAdd((uint32_t *)(w.gam + (bn & ~LM)), 1u << ((uint32_t)(bn & LM) * LB));
        }
    }
    __syncwarp();
    for (uint32_t i = lane; i < size; i += 32) {
        uint32_t x = w.q[i];
        w.col[x] = (uint8_t)((w.col[x] == a) ? b : a);
    }
    X = warp_xor64(X);
    if (lane == 0) {
        w.S[a] ^= X;
        w.S[b] ^= X;
    }
    __syncwarp();
    return size;
}

// The start row of walker wid after `restart_idx` restarts: walkers 0..init_walkers-1 cycle through the given start
// colourings; the others (and every walker when none are given) start from a randomised greedy colouring (NONE).
HD uint32_t init_row_of(uint32_t wid, uint32_t restart_idx, uint32_t init_walkers, uint32_t nrows) {
    if (!nrows || wid >= init_walkers)
        return NONE;
    return (uint32_t)(((u64)restart_idx * init_walkers + wid) % nrows);
}

// A fresh colouring: start row `rowsel` with random recolourings, or (rowsel == NONE) a randomised greedy colouring.
template <typename IdxT, typename GT> __device__ void d_init(DW<IdxT, GT> &w, const KP &p, u64 rs, uint32_t rowsel) {
    const uint32_t lane = w.lane, n = w.n, k = w.k;
    if (rowsel != NONE) {
        const uint8_t *src = p.init_col + (size_t)rowsel * p.n_pad;
        for (uint32_t v = lane; v < n; v += 32)
            w.col[v] = src[v];
        __syncwarp();
        if (lane == 0)
            for (uint32_t j = 0; j < p.init_perturb; ++j) {
                u64 r = sub_rand(rs, j);
                uint32_t v = (uint32_t)(r % n);
                w.col[v] = (uint8_t)pick_other((uint32_t)(r >> 40), k, w.col[v]);
            }
        __syncwarp();
        return;
    }
    for (uint32_t v = lane; v < n; v += 32)
        w.col[v] = 0xFF;
    __syncwarp();
    uint32_t start, step;
    order_params(rs, n, start, step);
    const uint32_t rs32 = (uint32_t)(rs >> 16);
    uint32_t v = start;
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t cnt[KMAX];
#pragma unroll
        for (int c = 0; c < KMAX; ++c)
            cnt[c] = 0;
        const uint32_t beg = w.off[v], end = w.off[v + 1];
        for (uint32_t base = beg; base < end; base += 32) {
            uint32_t j = base + lane, cy = 0xFF;
            if (j < end)
                cy = w.col[w.nbr[j]];
#pragma unroll
            for (int c = 0; c < KMAX; ++c)
                if ((uint32_t)c < k)
                    cnt[c] += __popc(__ballot_sync(FULLMASK, cy == (uint32_t)c));
        }
        typedef typename InitKey<GT>::T KeyT;
        KeyT bk = ~(KeyT)0;
#pragma unroll
        for (int c = 0; c < KMAX; ++c)
            if ((uint32_t)c < k) {
                KeyT key = init_key_t<GT>(cnt[c], rs32, v, (uint32_t)c);
                bk = key < bk ? key : bk;
            }
        if (lane == 0)
            w.col[v] = (uint8_t)(bk & 0xFF);
        __syncwarp();
        v += step;
        if (v >= n)
            v -= n;
    }
}

// 1 = inserted, 0 = already present, 2 = table full (probe limit).
__device__ int d_set_insert(u64 *t, u64 mask, u64 key, uint32_t maxprobe) {
    u64 s = set_slot(key, mask);
    for (uint32_t i = 0; i < maxprobe; ++i) {
        u64 cur = gc_ldcg(t + s);
        if (cur == key)
            return 0;
        if (cur == 0) {
            u64 old = atomicCAS(t + s, 0ULL, key);
            if (old == 0)
                return 1;
            if (old == key)
                return 0;
        }
        s = (s + 1) & mask;
    }
    return 2;
}

template <typename IdxT, typename GT> __device__ void d_copy_row(const DW<IdxT, GT> &w, uint8_t *dst) {
    const uint32_t *src = (const uint32_t *)w.col;
    uint32_t *d = (uint32_t *)dst;
    for (uint32_t i = w.lane; i * 4 < w.n; i += 32)
        d[i] = src[i];
}

// Global bookkeeping of a recorded state (dedupe, rows, pair set). Never feeds back into the walker's trajectory.
// conf = conflicts on H; tm = the walker's target edge is monochromatic (it is then one of the conflicts).
template <typename IdxT, typename GT>
__device__ void d_record(DW<IdxT, GT> &w, const KP &p, u64 h, uint32_t wid, u64 iter, int conf, bool tm) {
    const uint32_t lane = w.lane;
    int isnew = 0;
    if (lane == 0) {
        atomicAdd(&p.stat[ST_RECORDS], 1ULL);
        uint32_t idx = (uint32_t)(h >> (64 - HLL_P));
        u64 rest = (h << HLL_P) | (1ULL << (HLL_P - 1));
        uint32_t rho = (uint32_t)__clzll((long long)rest) + 1;
        if (rho > gc_ldcg(p.hll + idx))
            atomicMax(p.hll + idx, rho);
        if (p.dsat) {
            isnew = 1;
        } else {
            int r = d_set_insert(p.dset, p.dmask, h, p.maxprobe);
            if (r == 1) {
                isnew = 1;
                atomicAdd(&p.stat[ST_NEW], 1ULL);
            } else if (r == 2) {
                isnew = 1;
                atomicAdd(&p.stat[ST_DFULL], 1ULL);
            }
        }
    }
    isnew = __shfl_sync(FULLMASK, isnew, 0);
    if (!isnew)
        return;
    if (p.mode == MODE_COLOUR) {
        uint32_t idx = 0;
        if (lane == 0)
            idx = atomicAdd(p.crow_n, 1u);
        idx = __shfl_sync(FULLMASK, idx, 0);
        if (idx < p.ccap) {
            d_copy_row(w, p.crows + (size_t)idx * p.n_pad);
            __syncwarp();
            if (lane == 0) {
                RowMeta *mt = p.cmeta + idx;
                mt->hash = h;
                mt->iter = iter;
                mt->e = NONE;
                mt->g = NONE;
                mt->walker = wid;
                mt->nconf = 0;
            }
        } else if (lane == 0) {
            atomicAdd(&p.stat[ST_CDROP], 1ULL);
        }
        return;
    }
    // witness: the conflict edges (nconf <= 2, so at most 4 conflicting vertices)
    uint32_t e1 = NONE, e2 = NONE;
    int found = 0;
    for (uint32_t i = 0; i < w.nl; ++i) {
        const uint32_t x = w.L[i], cx = w.col[x], beg = w.off[x], end = w.off[x + 1];
        for (uint32_t base = beg; base < end; base += 32) {
            uint32_t j = base + lane, ed = 0;
            bool hit = false;
            if (j < end) {
                uint32_t y = w.nbr[j];
                if (y > x && w.col[y] == cx && w.eid[j] != w.tgt) {
                    hit = true;
                    ed = w.eid[j];
                }
            }
            uint32_t hm = __ballot_sync(FULLMASK, hit);
            while (hm) {
                int b = __ffs(hm) - 1;
                hm &= hm - 1;
                uint32_t ee = __shfl_sync(FULLMASK, ed, b);
                if (found == 0)
                    e1 = ee;
                else if (found == 1)
                    e2 = ee;
                ++found;
            }
        }
    }
    if (found != w.nconf) {
        if (lane == 0)
            atomicAdd(&p.stat[ST_EDGEERR], 1ULL);
        return;
    }
    if (tm) {
        if (found == 0)
            e1 = w.tgt;
        else
            e2 = w.tgt;
        ++found;
    }
    if (found != conf) {
        if (lane == 0)
            atomicAdd(&p.stat[ST_EDGEERR], 1ULL);
        return;
    }
    if (found == 1) {
        int slot = -1;
        if (lane == 0) {
            const u64 cnt = atomicAdd(p.edge_distinct + e1, 1ULL);
            slot = reservoir_slot(h, cnt, p.R);
            if (slot >= 0 && atomicCAS(p.rlock + (size_t)e1 * p.R + slot, 0u, 1u) != 0u) {
                slot = -1;
                atomicAdd(&p.stat[ST_RESV_LOCKFAIL], 1ULL);
            }
        }
        slot = __shfl_sync(FULLMASK, slot, 0);
        if (slot >= 0) {
            const size_t si = (size_t)e1 * p.R + slot;
            d_copy_row(w, p.rrows + si * p.n_pad);
            __syncwarp();
            if (lane == 0) {
                RowMeta *mt = p.rmeta + si;
                mt->hash = h;
                mt->iter = iter;
                mt->e = e1;
                mt->g = NONE;
                mt->walker = wid;
                mt->nconf = 1;
                __threadfence();
                atomicExch(p.rlock + si, 0u);
                atomicAdd(&p.stat[ST_RESV_WRITES], 1ULL);
            }
        }
    } else {
        if (e1 > e2) {
            uint32_t t = e1;
            e1 = e2;
            e2 = t;
        }
        uint32_t idx = NONE;
        if (lane == 0) {
            u64 key = (u64)e1 * p.m + e2 + 1;
            int r = d_set_insert(p.pset, p.pmask, key, p.maxprobe);
            if (r == 1) {
                atomicAdd(&p.stat[ST_PNEW], 1ULL);
                idx = atomicAdd(p.prow_n, 1u);
                if (idx >= p.pcap) {
                    idx = NONE;
                    atomicAdd(&p.stat[ST_PDROP], 1ULL);
                }
            } else if (r == 2) {
                atomicAdd(&p.stat[ST_PFULL], 1ULL);
            }
        }
        idx = __shfl_sync(FULLMASK, idx, 0);
        if (idx != NONE) {
            d_copy_row(w, p.prows + (size_t)idx * p.n_pad);
            __syncwarp();
            if (lane == 0) {
                RowMeta *mt = p.pmeta + idx;
                mt->hash = h;
                mt->iter = iter;
                mt->e = e1;
                mt->g = e2;
                mt->walker = wid;
                mt->nconf = 2;
            }
        }
    }
}

template <typename IdxT, typename GT> __device__ void d_reset(DW<IdxT, GT> &w, const KP &p, u64 rs, uint32_t rowsel) {
    d_init(w, p, rs, rowsel);
    const uint32_t nk = p.n * p.k;
    for (uint32_t i = w.lane; i < nk; i += 32)
        w.tabu[i] = 0;
    __syncwarp();
    d_rebuild(w);
    d_classes(w, w.S);
}

template <typename IdxT, typename GT>
__global__ void __launch_bounds__(256) walk_kernel(KP p) { // at most 8 warps (walkers) per block
    extern __shared__ __align__(16) unsigned char smem[];
    const uint32_t lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const uint32_t wid = blockIdx.x * p.wpb + warp;
    if (wid >= p.nwalk)
        return;
    const Layout lay = make_layout(p.n, p.k, p.stride, p.shared_state != 0, sizeof(IdxT), sizeof(GT));
    unsigned char *base = p.shared_state ? smem + (size_t)warp * p.wbytes : p.scratch + (size_t)wid * p.wbytes;
    uint8_t *colG = p.colG + (size_t)wid * p.n_pad;
    uint16_t *tabuG = (uint16_t *)(p.tabuG + (size_t)wid * p.tabu_bytes);
    DW<IdxT, GT> w;
    w.n = p.n;
    w.k = p.k;
    w.stride = p.stride;
    w.lane = lane;
    w.wide = sizeof(GT) > 1 && p.wide_key != 0;
    w.col = p.shared_state ? base + lay.col : colG;
    w.tabu = p.shared_state ? (uint16_t *)(base + lay.tabu) : tabuG;
    w.gam = (GT *)(base + lay.gam);
    w.L = (IdxT *)(base + lay.L);
    w.pos = (IdxT *)(base + lay.pos);
    w.q = (IdxT *)(base + lay.q);
    w.mark = (uint32_t *)(base + lay.mark);
    w.S = (u64 *)(base + lay.S);
    w.tail = (uint32_t *)(base + lay.tail);
    w.off = p.off;
    w.nbr = p.nbr;
    w.eid = p.eid;
    w.nl = 0;
    w.nconf = 0;
    WS *ws = p.ws + wid;
    w.tgt = ws->target;
    uint32_t target_since = ws->target_since;
    u64 target_hits = ws->target_hits, retargets = ws->retargets;
    const bool targeted = wid < p.target_walkers && p.ntargets > 0;
    u64 iter = ws->iter, rec_count = ws->rec_count, rec_xor = ws->rec_xor, tabu_moves = ws->tabu_moves;
    u64 kempe_moves = ws->kempe_moves, kempe_size = ws->kempe_size, perturbs = ws->perturbs, restarts = ws->restarts;
    const u64 seed = ws->seed;
    int best = ws->best, minconf = ws->minconf;
    uint32_t itl = ws->itl, since_restart = ws->since_restart, restart_idx = ws->restart_idx;
    uint32_t proper_streak = ws->proper_streak, err = ws->err;
    const uint32_t nk = p.n * p.k;
    if (ws->needs_init) {
        d_reset(w, p, restart_seed(seed, restart_idx), init_row_of(wid, restart_idx, p.init_walkers, p.has_init));
        itl = 1;
        since_restart = 0;
        proper_streak = 0;
        best = w.nconf;
        const bool tm0 = w.tgt != NONE && w.col[p.eu[w.tgt]] == w.col[p.ev[w.tgt]];
        const int c0 = w.nconf + (tm0 ? 1 : 0);
        if (c0 < minconf)
            minconf = c0;
        if (c0 >= (int)p.rec_lo && c0 <= (int)p.rec_hi) { // the start colouring itself (e.g. a SAT seed)
            const u64 h = class_hash(w.S, p.k);
            ++rec_count;
            rec_xor ^= h;
            if (p.record)
                d_record(w, p, h, wid, iter, c0, tm0);
        }
    } else {
        if (p.shared_state) {
            const uint32_t *cs = (const uint32_t *)colG;
            uint32_t *cd = (uint32_t *)w.col;
            for (uint32_t i = lane; i < p.n_pad / 4; i += 32)
                cd[i] = cs[i];
            const uint32_t *ts = (const uint32_t *)tabuG;
            uint32_t *td = (uint32_t *)w.tabu;
            for (uint32_t i = lane; i < p.tabu_bytes / 4; i += 32)
                td[i] = ts[i];
            __syncwarp();
        }
        d_rebuild(w);
        d_classes(w, w.S);
        // consistency of the saved state with the colouring (a mismatch would be a bug; counted, never ignored)
        int bad = (w.nconf != ws->nconf);
        if (lane < p.k && w.S[lane] != ws->S[lane])
            bad = 1;
        if (__any_sync(FULLMASK, bad))
            ++err;
    }
    for (uint32_t s = 0; s < p.steps; ++s) {
        const u64 ru = iter_rand(seed, iter);
        if (p.restart_iters && since_restart >= p.restart_iters) {
            ++restart_idx;
            d_reset(w, p, restart_seed(seed, restart_idx), init_row_of(wid, restart_idx, p.init_walkers, p.has_init));
            itl = 1;
            since_restart = 0;
            proper_streak = 0;
            best = w.nconf;
            ++restarts;
        } else if (targeted ? (w.tgt == NONE || w.nconf == 0 || target_since >= p.target_budget) : (w.tgt != NONE)) {
            // (re)target: a new edge t from the host's list of unwitnessed edges; the walker's graph becomes H - t
            if (w.tgt != NONE && w.nconf == 0)
                ++target_hits;
            w.tgt = targeted ? p.targets[(uint32_t)(mix64(ru ^ 0x3C6EF372FE94F82AULL) % p.ntargets)] : NONE;
            d_rebuild(w);
            best = w.nconf;
            target_since = 0;
            ++retargets;
        } else {
            const u64 rk = mix64(ru ^ KEMPE_SALT);
            if (p.kempe_ppm && (uint32_t)(rk % 1000000ULL) < p.kempe_ppm) {
                uint32_t v = (uint32_t)((rk >> 20) % p.n);
                uint32_t b = pick_other((uint32_t)(rk >> 44), p.k, w.col[v]);
                kempe_size += d_kempe(w, v, b);
                ++kempe_moves;
            } else if (w.nconf == 0) {
                if (proper_streak < p.kempe_proper) {
                    uint32_t v = (uint32_t)((rk >> 20) % p.n);
                    uint32_t b = pick_other((uint32_t)(rk >> 44), p.k, w.col[v]);
                    kempe_size += d_kempe(w, v, b);
                    ++kempe_moves;
                    ++proper_streak;
                } else {
                    for (uint32_t j = 0; j < p.perturb_n; ++j) {
                        u64 r = sub_rand(ru, j);
                        uint32_t v = (uint32_t)(r % p.n);
                        d_move(w, v, pick_other((uint32_t)(r >> 40), p.k, w.col[v]));
                    }
                    proper_streak = 0;
                    best = w.nconf;
                    ++perturbs;
                }
            } else {
                const u64 key = d_select(w, ru, itl, best);
                const uint32_t v = (uint32_t)((key >> 8) & 0xFFFFFF), c = (uint32_t)(key & 0xFF);
                const uint32_t ten = tenure_of(w.nl, ru, p.tl_alpha_milli, p.tl_rand);
                if (lane == 0)
                    w.tabu[(size_t)v * p.k + w.col[v]] = (uint16_t)(itl + ten);
                __syncwarp();
                d_move(w, v, c);
                if (w.nconf < best)
                    best = w.nconf;
                ++tabu_moves;
            }
        }
        ++iter;
        ++since_restart;
        ++itl;
        if (w.tgt != NONE)
            ++target_since;
        if (itl >= 32768u) {
            for (uint32_t i = lane; i < nk; i += 32) {
                uint16_t t = w.tabu[i];
                w.tabu[i] = (uint16_t)(t > 16384 ? t - 16384 : 0);
            }
            itl -= 16384;
            __syncwarp();
        }
        const bool tm = w.tgt != NONE && w.col[p.eu[w.tgt]] == w.col[p.ev[w.tgt]];
        const int conf = w.nconf + (tm ? 1 : 0);
        if (conf < minconf)
            minconf = conf;
        if (conf >= (int)p.rec_lo && conf <= (int)p.rec_hi) {
            const u64 h = class_hash(w.S, p.k);
            ++rec_count;
            rec_xor ^= h;
            if (p.record)
                d_record(w, p, h, wid, iter, conf, tm);
        }
    }
    if (p.shared_state) {
        const uint32_t *cs = (const uint32_t *)w.col;
        uint32_t *cd = (uint32_t *)colG;
        for (uint32_t i = lane; i < p.n_pad / 4; i += 32)
            cd[i] = cs[i];
        const uint32_t *ts = (const uint32_t *)w.tabu;
        uint32_t *td = (uint32_t *)tabuG;
        for (uint32_t i = lane; i < p.tabu_bytes / 4; i += 32)
            td[i] = ts[i];
    }
    if (lane < p.k)
        ws->S[lane] = w.S[lane];
    if (lane == 0) {
        ws->iter = iter;
        ws->rec_count = rec_count;
        ws->rec_xor = rec_xor;
        ws->tabu_moves = tabu_moves;
        ws->kempe_moves = kempe_moves;
        ws->kempe_size = kempe_size;
        ws->perturbs = perturbs;
        ws->restarts = restarts;
        ws->nconf = w.nconf;
        ws->best = best;
        ws->minconf = minconf;
        ws->itl = itl;
        ws->since_restart = since_restart;
        ws->restart_idx = restart_idx;
        ws->proper_streak = proper_streak;
        ws->needs_init = 0;
        ws->nl = w.nl;
        ws->err = err;
        ws->target = w.tgt;
        ws->target_since = target_since;
        ws->target_hits = target_hits;
        ws->retargets = retargets;
    }
}

// ------------------------------------------------------------------------------------------------------------------
// Host side: graph, options, CPU checks.
// ------------------------------------------------------------------------------------------------------------------
struct Graph {
    uint32_t n = 0, m = 0, maxdeg = 0;
    std::vector<uint32_t> eu, ev, off, nbr, eid;
    std::string path;
    void build() {
        m = (uint32_t)eu.size();
        std::vector<uint32_t> deg(n, 0);
        for (uint32_t e = 0; e < m; ++e) {
            deg[eu[e]]++;
            deg[ev[e]]++;
        }
        off.assign(n + 1, 0);
        for (uint32_t v = 0; v < n; ++v)
            off[v + 1] = off[v] + deg[v];
        nbr.assign(2 * (size_t)m, 0);
        eid.assign(2 * (size_t)m, 0);
        std::vector<uint32_t> fill(off.begin(), off.end() - 1);
        for (uint32_t e = 0; e < m; ++e) {
            uint32_t u = eu[e], v = ev[e];
            nbr[fill[u]] = v;
            eid[fill[u]++] = e;
            nbr[fill[v]] = u;
            eid[fill[v]++] = e;
        }
        maxdeg = 0;
        for (uint32_t v = 0; v < n; ++v)
            maxdeg = std::max(maxdeg, deg[v]);
    }
};

// The gamma count width of a run: 16-bit when forced or when the maximum degree exceeds the 8-bit limit. Both the GPU
// engine and the CPU reference decide with this function. wide_move_keys: the 16-bit path's move_key_wide.
static bool use_gamma16(const Graph &g, const Algo &a) { return a.gamma16 || g.maxdeg > GAMMA8_MAXDEG; }
static bool wide_move_keys(const Graph &g) { return g.maxdeg > NARROW_KEY_MAXDEG; }
static bool gamma_degree_ok(const Graph &g, std::string &err) {
    if (g.maxdeg <= GAMMA16_MAXDEG)
        return true;
    err = "maximum degree " + std::to_string(g.maxdeg) + " exceeds " + std::to_string(GAMMA16_MAXDEG) +
          " (gamma counts are at most 16-bit)";
    return false;
}

static bool parse_uint(const std::string &s, u64 &out) {
    if (s.empty() || s.size() > 19)
        return false;
    u64 x = 0;
    for (char c : s) {
        if (c < '0' || c > '9')
            return false;
        x = x * 10 + (u64)(c - '0');
    }
    out = x;
    return true;
}

// Plain "u v" lines; an hn_tool header "n m t0 t1 t2" (first line, five integers) gives n. Lines starting with a non-number are
// skipped (for example the trailing "graph_id ..."); a numeric line that is not exactly "u v" is an error.
// Duplicate edges are merged; self-loops are an error.
static bool read_graph(const std::string &path, uint32_t n_override, Graph &g, std::string &err) {
    std::ifstream f(path);
    if (!f) {
        err = "cannot open " + path;
        return false;
    }
    std::string line;
    u64 hdr_n = 0, maxid = 0;
    bool any = false, first = true;
    std::vector<std::pair<uint32_t, uint32_t>> es;
    while (std::getline(f, line)) {
        std::istringstream is(line);
        std::vector<std::string> tok;
        std::string t;
        while (is >> t)
            tok.push_back(t);
        if (tok.empty())
            continue;
        std::vector<u64> num;
        bool allnum = true;
        for (auto &s : tok) {
            u64 x;
            if (!parse_uint(s, x)) {
                allnum = false;
                break;
            }
            num.push_back(x);
        }
        if (first && allnum && tok.size() == 5) {
            hdr_n = num[0];
            first = false;
            continue;
        }
        first = false;
        if (!allnum || tok.size() != 2) {
            // A line whose first token is not a number (a comment or keyword line such as "graph_id ...") is skipped as before.
            // A line that starts with a number but is not exactly "u v" would silently drop an edge: fail instead.
            u64 x0;
            if (!parse_uint(tok[0], x0))
                continue;
            err = "malformed edge line in " + path + ": '" + line + "'";
            return false;
        }
        if (num[0] == num[1]) {
            err = "self-loop in " + path;
            return false;
        }
        if (num[0] >= (1u << 24) || num[1] >= (1u << 24)) {
            err = "vertex id too large in " + path;
            return false;
        }
        uint32_t u = (uint32_t)std::min(num[0], num[1]), v = (uint32_t)std::max(num[0], num[1]);
        es.push_back({u, v});
        maxid = std::max<u64>(maxid, v);
        any = true;
    }
    if (!any) {
        err = "no edges in " + path;
        return false;
    }
    std::sort(es.begin(), es.end());
    es.erase(std::unique(es.begin(), es.end()), es.end());
    u64 n = std::max<u64>(hdr_n, maxid + 1);
    if (n_override) {
        if (n_override < maxid + 1) {
            err = "--n is smaller than the largest vertex id + 1";
            return false;
        }
        n = n_override;
    }
    // Adjacency offsets and edge ids are 32-bit and the offsets hold 2m, so refuse graphs with 2m >= 2^32.
    if (es.size() > (u64)0x7FFFFFFF) {
        err = "graph has " + std::to_string(es.size()) +
              " edges; at most 2147483647 are supported (32-bit offsets hold 2m)";
        return false;
    }
    g.n = (uint32_t)n;
    g.path = path;
    g.eu.clear();
    g.ev.clear();
    for (auto &e : es) {
        g.eu.push_back(e.first);
        g.ev.push_back(e.second);
    }
    g.build();
    return true;
}

struct Opts {
    std::map<std::string, std::string> kv;
    bool has(const std::string &k) const { return kv.count(k) > 0; }
    std::string str(const std::string &k, const std::string &d) const {
        auto it = kv.find(k);
        return it == kv.end() ? d : it->second;
    }
    double num(const std::string &k, double d) const {
        auto it = kv.find(k);
        if (it == kv.end())
            return d;
        double value = 0;
        if (!fab_cli::nonnegative_real(it->second.c_str(), value)) {
            fprintf(stderr, "error: --%s requires a finite nonnegative number\n", k.c_str());
            exit(2);
        }
        return value;
    }
    u64 u(const std::string &k, u64 d) const {
        auto it = kv.find(k);
        if (it == kv.end())
            return d;
        const std::string &text = it->second;
        if (k == "affinity" && (text.starts_with("0x") || text.starts_with("0X"))) {
            char *end = nullptr;
            errno = 0;
            const u64 mask = strtoull(text.c_str(), &end, 16);
            if (errno == 0 && *end == '\0')
                return mask;
        }
        uint64_t value = 0;
        const uint64_t limit = (k == "seed" || k == "affinity") ? UINT64_MAX : UINT32_MAX;
        if (!fab_cli::unsigned_integer(text.c_str(), value) || value > limit) {
            fprintf(stderr, "error: invalid integer for --%s\n", k.c_str());
            exit(2);
        }
        return value;
    }
};

// All monochromatic edges of a colouring (CPU, from scratch).
static uint32_t cpu_conflicts(const Graph &g, const uint8_t *row, uint32_t k, std::vector<uint32_t> *out,
                              bool *range_ok) {
    bool ok = true;
    for (uint32_t v = 0; v < g.n; ++v)
        if (row[v] >= k)
            ok = false;
    if (range_ok)
        *range_ok = ok;
    uint32_t c = 0;
    for (uint32_t e = 0; e < g.m; ++e)
        if (row[g.eu[e]] == row[g.ev[e]]) {
            ++c;
            if (out)
                out->push_back(e);
        }
    return c;
}
static u64 cpu_hash(const uint8_t *row, uint32_t n, uint32_t k) {
    u64 S[KMAX] = {0};
    for (uint32_t v = 0; v < n; ++v)
        S[row[v] % KMAX] ^= zob(v);
    return class_hash(S, k);
}
// The CPU re-check of one GPU row against its claims: colours < k, exactly the claimed conflict edges, and the hash.
static bool verify_row(const Graph &g, const uint8_t *row, uint32_t k, const RowMeta &mt, std::string *why) {
    bool ok;
    std::vector<uint32_t> cf;
    cpu_conflicts(g, row, k, &cf, &ok);
    if (!ok) {
        if (why)
            *why = "colour out of range";
        return false;
    }
    if (cf.size() != mt.nconf) {
        if (why)
            *why = "conflict count " + std::to_string(cf.size()) + " != claimed " + std::to_string(mt.nconf);
        return false;
    }
    if (mt.nconf >= 1 && cf[0] != mt.e) {
        if (why)
            *why = "first conflict edge differs";
        return false;
    }
    if (mt.nconf == 2 && cf[1] != mt.g) {
        if (why)
            *why = "second conflict edge differs";
        return false;
    }
    if (cpu_hash(row, g.n, k) != mt.hash) {
        if (why)
            *why = "hash differs";
        return false;
    }
    return true;
}
static std::vector<uint8_t> canon(const uint8_t *row, uint32_t n) {
    uint8_t map[256];
    memset(map, 0xFF, sizeof map);
    uint8_t next = 0;
    std::vector<uint8_t> r(n);
    for (uint32_t v = 0; v < n; ++v) {
        if (map[row[v]] == 0xFF)
            map[row[v]] = next++;
        r[v] = map[row[v]];
    }
    return r;
}
static uint32_t hamming(const std::vector<uint8_t> &a, const std::vector<uint8_t> &b) {
    uint32_t d = 0;
    for (size_t i = 0; i < a.size(); ++i)
        d += a[i] != b[i];
    return d;
}

// ------------------------------------------------------------------------------------------------------------------
// CPU Kempe moves on stored colourings (H not k-colourable; F = the colouring's conflict edges).
//  * repair: for a conflict f = (x, y) of colour a and a colour b, the {a,b}-component C of x in H - F. If y is not in
//    C, swapping a and b on C resolves every F-edge with exactly one endpoint in C and creates no new conflict (an edge
//    of H - F leaving C reaches a third colour). From a 2-conflict colouring this can leave one conflict.
//  * bridge transfer: for a 1-conflict colouring at e = (x, y) of colour a and a colour b, x and y lie in one
//    {a,b}-component of H - e. A bridge g of that component separating x from y gives a colouring whose only conflict
//    is g: swap a and b on y's side.
// Every result is re-checked from scratch (cpu_conflicts) before it is used.
// ------------------------------------------------------------------------------------------------------------------
struct KempeOut {
    uint32_t e;
    std::vector<uint8_t> row;
};
static void kempe_component(const Graph &g, const uint8_t *row, uint32_t a, uint32_t b, uint32_t start,
                            const std::vector<uint32_t> &skip_edges, uint32_t skip2, std::vector<uint32_t> &comp,
                            std::vector<uint32_t> &mark, uint32_t stamp) {
    comp.clear();
    comp.push_back(start);
    mark[start] = stamp;
    for (size_t h = 0; h < comp.size(); ++h) {
        uint32_t x = comp[h];
        for (uint32_t j = g.off[x]; j < g.off[x + 1]; ++j) {
            uint32_t y = g.nbr[j], ed = g.eid[j];
            if (mark[y] == stamp || (row[y] != a && row[y] != b) || ed == skip2)
                continue;
            if (std::find(skip_edges.begin(), skip_edges.end(), ed) != skip_edges.end())
                continue;
            mark[y] = stamp;
            comp.push_back(y);
        }
    }
}
struct KempeCtx {
    std::vector<uint32_t> mark, comp, comp2;
    uint32_t stamp = 0;
    std::vector<uint32_t> disc, low, parent_e;
};
static void kempe_repairs(const Graph &g, const uint8_t *row, uint32_t k, const std::vector<uint32_t> &F, KempeCtx &K,
                          std::vector<KempeOut> &out) {
    if (K.mark.size() != g.n)
        K.mark.assign(g.n, 0);
    for (uint32_t f : F) {
        const uint32_t x = g.eu[f], y = g.ev[f], a = row[x];
        for (uint32_t b = 0; b < k; ++b) {
            if (b == a)
                continue;
            ++K.stamp;
            kempe_component(g, row, a, b, x, F, NONE, K.comp, K.mark, K.stamp);
            if (K.mark[y] == K.stamp)
                continue;
            std::vector<uint8_t> nr(row, row + g.n);
            for (uint32_t v : K.comp)
                nr[v] = (uint8_t)(nr[v] == a ? b : a);
            std::vector<uint32_t> cf;
            if (cpu_conflicts(g, nr.data(), k, &cf, nullptr) == 1)
                out.push_back({cf[0], std::move(nr)});
        }
    }
}
static void kempe_transfers(const Graph &g, const uint8_t *row, uint32_t k, uint32_t e, KempeCtx &K,
                            std::vector<KempeOut> &out) {
    if (K.mark.size() != g.n) {
        K.mark.assign(g.n, 0);
    }
    if (K.disc.size() != g.n) {
        K.disc.assign(g.n, 0);
        K.low.assign(g.n, 0);
        K.parent_e.assign(g.n, NONE);
    }
    const uint32_t x = g.eu[e], y = g.ev[e], a = row[x];
    const std::vector<uint32_t> F{e};
    for (uint32_t b = 0; b < k; ++b) {
        if (b == a)
            continue;
        ++K.stamp;
        kempe_component(g, row, a, b, x, F, NONE, K.comp, K.mark, K.stamp);
        if (K.mark[y] != K.stamp)
            continue; // cannot happen when H is not k-colourable
        // bridges of the component (iterative Tarjan; disc stamps are local to this component)
        const uint32_t cs = K.stamp;
        for (uint32_t v : K.comp) {
            K.disc[v] = 0;
            K.parent_e[v] = NONE;
        }
        uint32_t t = 0;
        std::vector<std::pair<uint32_t, uint32_t>> st; // (vertex, next adjacency index)
        std::vector<uint32_t> bridges;
        K.disc[x] = K.low[x] = ++t;
        st.push_back({x, g.off[x]});
        while (!st.empty()) {
            uint32_t v = st.back().first;
            uint32_t &j = st.back().second;
            if (j < g.off[v + 1]) {
                uint32_t w = g.nbr[j], ed = g.eid[j];
                ++j;
                if (ed == e || K.mark[w] != cs || ed == K.parent_e[v])
                    continue;
                if (!K.disc[w]) {
                    K.parent_e[w] = ed;
                    K.disc[w] = K.low[w] = ++t;
                    st.push_back({w, g.off[w]});
                } else {
                    K.low[v] = std::min(K.low[v], K.disc[w]);
                }
            } else {
                st.pop_back();
                if (!st.empty()) {
                    uint32_t p = st.back().first;
                    K.low[p] = std::min(K.low[p], K.low[v]);
                    if (K.low[v] > K.disc[p])
                        bridges.push_back(K.parent_e[v]);
                }
            }
        }
        for (uint32_t br : bridges) {
            ++K.stamp;
            kempe_component(g, row, a, b, y, F, br, K.comp2, K.mark, K.stamp);
            if (K.mark[x] == K.stamp)
                continue; // br does not separate x from y
            std::vector<uint8_t> nr(row, row + g.n);
            for (uint32_t v : K.comp2)
                nr[v] = (uint8_t)(nr[v] == a ? b : a);
            std::vector<uint32_t> cf;
            if (cpu_conflicts(g, nr.data(), k, &cf, nullptr) == 1 && cf[0] == br)
                out.push_back({br, std::move(nr)});
        }
    }
}

// ------------------------------------------------------------------------------------------------------------------
// Host mirror of the tables (filled by device copies, or written directly by the CPU backend).
// ------------------------------------------------------------------------------------------------------------------
struct Tables {
    uint32_t n = 0, m = 0, k = 0, R = 0, pcap = 0, ccap = 0, maxprobe = 64;
    size_t n_pad = 0;
    u64 dmask = 0, pmask = 0;
    bool dsat = false;
    u64 stat[ST_N] = {0};
    std::vector<u64> dset, pset; // the CPU backend's sets (the GPU backend copies pset only at the end)
    std::vector<uint32_t> hll;
    std::vector<u64> edge_distinct;
    std::vector<uint8_t> rrows, prows, crows;
    std::vector<RowMeta> rmeta, pmeta, cmeta;
    uint32_t prow_n = 0, crow_n = 0;
};

static int h_set_insert(std::vector<u64> &t, u64 mask, u64 key, uint32_t maxprobe) {
    u64 s = set_slot(key, mask);
    for (uint32_t i = 0; i < maxprobe; ++i) {
        if (t[s] == key)
            return 0;
        if (t[s] == 0) {
            t[s] = key;
            return 1;
        }
        s = (s + 1) & mask;
    }
    return 2;
}

static double hll_estimate(const std::vector<uint32_t> &reg) {
    const double m = (double)reg.size();
    double sum = 0;
    uint32_t zeros = 0;
    for (uint32_t r : reg) {
        sum += std::ldexp(1.0, -(int)r);
        zeros += (r == 0);
    }
    double est = (0.7213 / (1.0 + 1.079 / m)) * m * m / sum;
    if (est <= 2.5 * m && zeros)
        est = m * std::log(m / zeros);
    return est;
}

// ------------------------------------------------------------------------------------------------------------------
// CPU reference walker: an independent serial implementation of the same algorithm. GT is the gamma count type
// (uint8_t or uint16_t, as on the GPU); gam has n rows of k counts.
// ------------------------------------------------------------------------------------------------------------------
template <typename GT> struct RefWalkerT {
    const Graph *G = nullptr;
    uint32_t n = 0, k = 0;
    bool wide = false; // move_key_wide (16-bit gamma, maximum degree above NARROW_KEY_MAXDEG)
    std::vector<uint8_t> col;
    std::vector<GT> gam;
    std::vector<uint16_t> tabu;
    std::vector<uint32_t> L, pos;
    u64 S[KMAX];
    WS ws;
    int nconf = 0; // conflicts of H - tgt
    uint32_t nl = 0;
    uint32_t tgt = NONE; // the edge left out (targeted walkers)
    uint32_t wid = 0, nwalk = 1;

    bool skip(uint32_t j) const { return tgt != NONE && G->eid[j] == tgt; }
    bool tmono() const { return tgt != NONE && col[G->eu[tgt]] == col[G->ev[tgt]]; }
    void setup(const Graph &g, uint32_t k_, u64 seed, uint32_t wid_ = 0, uint32_t nwalk_ = 1) {
        G = &g;
        n = g.n;
        k = k_;
        wid = wid_;
        nwalk = nwalk_;
        wide = sizeof(GT) > 1 && wide_move_keys(g);
        col.assign(n, 0);
        gam.assign((size_t)n * k, 0);
        tabu.assign((size_t)n * k, 0);
        L.assign(n, 0);
        pos.assign(n, 0);
        memset(&ws, 0, sizeof ws);
        memset(S, 0, sizeof S);
        ws.seed = seed;
        ws.needs_init = 1;
        ws.minconf = INT_MAX;
        ws.target = NONE;
        tgt = NONE;
    }
    void init(const Algo &P, u64 rs) {
        const uint32_t rowsel = init_row_of(wid, ws.restart_idx, P.init_walkers, P.init_col.empty() ? 0 : P.init_nrows);
        if (rowsel != NONE) {
            const size_t r = rowsel;
            col.assign(P.init_col.begin() + r * n, P.init_col.begin() + (r + 1) * n);
            for (uint32_t j = 0; j < P.init_perturb; ++j) {
                u64 r = sub_rand(rs, j);
                uint32_t v = (uint32_t)(r % n);
                col[v] = (uint8_t)pick_other((uint32_t)(r >> 40), k, col[v]);
            }
        } else {
            std::fill(col.begin(), col.end(), 0xFF);
            uint32_t start, step;
            order_params(rs, n, start, step);
            const uint32_t rs32 = (uint32_t)(rs >> 16);
            uint32_t v = start;
            for (uint32_t i = 0; i < n; ++i) {
                uint32_t cnt[KMAX] = {0};
                for (uint32_t j = G->off[v]; j < G->off[v + 1]; ++j) {
                    uint8_t cy = col[G->nbr[j]];
                    if (cy < k)
                        cnt[cy]++;
                }
                typedef typename InitKey<GT>::T KeyT;
                KeyT bk = ~(KeyT)0;
                for (uint32_t c = 0; c < k; ++c)
                    bk = std::min(bk, init_key_t<GT>(cnt[c], rs32, v, c));
                col[v] = (uint8_t)(bk & 0xFF);
                v += step;
                if (v >= n)
                    v -= n;
            }
        }
        std::fill(tabu.begin(), tabu.end(), 0);
    }
    void rebuild() {
        std::fill(gam.begin(), gam.end(), 0);
        for (uint32_t v = 0; v < n; ++v)
            for (uint32_t j = G->off[v]; j < G->off[v + 1]; ++j)
                if (!skip(j))
                    gam[(size_t)v * k + col[G->nbr[j]]]++;
        nl = 0;
        uint64_t sum = 0;
        for (uint32_t v = 0; v < n; ++v) {
            uint32_t gv = gam[(size_t)v * k + col[v]];
            sum += gv;
            if (gv) {
                L[nl] = v;
                pos[v] = nl++;
            }
        }
        nconf = (int)(sum / 2);
        memset(S, 0, sizeof S);
        for (uint32_t v = 0; v < n; ++v)
            S[col[v]] ^= zob(v);
    }
    void list_remove(uint32_t x) {
        uint32_t i = pos[x], last = L[nl - 1];
        L[i] = last;
        pos[last] = i;
        --nl;
    }
    void list_add(uint32_t x) {
        L[nl] = x;
        pos[x] = nl++;
    }
    void move(uint32_t v, uint32_t c) {
        const uint32_t old = col[v];
        const int gold = gam[(size_t)v * k + old], gnew = gam[(size_t)v * k + c];
        for (uint32_t j = G->off[v]; j < G->off[v + 1]; ++j) {
            if (skip(j))
                continue;
            uint32_t x = G->nbr[j];
            GT *g = &gam[(size_t)x * k];
            bool before = g[col[x]] > 0;
            g[old]--;
            g[c]++;
            bool after = g[col[x]] > 0;
            if (before && !after)
                list_remove(x);
            else if (!before && after)
                list_add(x);
        }
        col[v] = (uint8_t)c;
        S[old] ^= zob(v);
        S[c] ^= zob(v);
        if (gold > 0 && gnew == 0)
            list_remove(v);
        else if (gold == 0 && gnew > 0)
            list_add(v);
        nconf += gnew - gold;
    }
    u64 select(u64 ru, uint32_t itl, int best) const {
        u64 kok = ~0ULL, kall = ~0ULL;
        for (uint32_t i = 0; i < nl; ++i) {
            uint32_t v = L[i], cv = col[v];
            int gv = gam[(size_t)v * k + cv];
            for (uint32_t c = 0; c < k; ++c) {
                if (c == cv)
                    continue;
                int d = (int)gam[(size_t)v * k + c] - gv;
                u64 key = move_key_t<GT>(wide, d, cand_rand(ru, v, c), v, c);
                kall = std::min(kall, key);
                if (tabu[(size_t)v * k + c] <= itl || nconf + d < best)
                    kok = std::min(kok, key);
            }
        }
        return kok != ~0ULL ? kok : kall;
    }
    uint32_t kempe(uint32_t v, uint32_t b) {
        const uint32_t a = col[v];
        std::vector<char> seen(n, 0);
        std::vector<uint32_t> comp{v};
        seen[v] = 1;
        for (size_t h = 0; h < comp.size(); ++h) {
            uint32_t x = comp[h];
            for (uint32_t j = G->off[x]; j < G->off[x + 1]; ++j) {
                uint32_t y = G->nbr[j];
                if (!seen[y] && (col[y] == a || col[y] == b) && !skip(j)) {
                    seen[y] = 1;
                    comp.push_back(y);
                }
            }
        }
        u64 X = 0;
        for (uint32_t x : comp) {
            uint32_t o = col[x], nw = (o == a) ? b : a;
            X ^= zob(x);
            for (uint32_t j = G->off[x]; j < G->off[x + 1]; ++j) {
                if (skip(j))
                    continue;
                uint32_t y = G->nbr[j];
                gam[(size_t)y * k + o]--;
                gam[(size_t)y * k + nw]++;
            }
        }
        for (uint32_t x : comp)
            col[x] = (uint8_t)((col[x] == a) ? b : a);
        S[a] ^= X;
        S[b] ^= X;
        return (uint32_t)comp.size();
    }
    void reset(const Algo &P, u64 rs) {
        init(P, rs);
        rebuild();
    }

    // One launch's worth of steps; `rec(walker, hash, conflicts on H)` is called for every state in the record range.
    // `targets` is the host's list of target edges for this launch; this walker is targeted iff `targeted_walker`.
    template <typename F>
    void run(const Algo &P, uint32_t steps, bool targeted_walker, const std::vector<uint32_t> &targets, F &&rec) {
        const bool targeted = targeted_walker && !targets.empty();
        tgt = ws.target;
        if (ws.needs_init) {
            reset(P, restart_seed(ws.seed, ws.restart_idx));
            ws.itl = 1;
            ws.since_restart = 0;
            ws.proper_streak = 0;
            ws.best = nconf;
            const int c0 = nconf + (tmono() ? 1 : 0);
            ws.minconf = std::min(ws.minconf, c0);
            ws.needs_init = 0;
            if (c0 >= (int)P.rec_lo && c0 <= (int)P.rec_hi) { // the start colouring itself
                const u64 h = class_hash(S, k);
                ++ws.rec_count;
                ws.rec_xor ^= h;
                rec(*this, h, c0);
            }
        }
        for (uint32_t s = 0; s < steps; ++s) {
            const u64 ru = iter_rand(ws.seed, ws.iter);
            if (P.restart_iters && ws.since_restart >= P.restart_iters) {
                ++ws.restart_idx;
                reset(P, restart_seed(ws.seed, ws.restart_idx));
                ws.itl = 1;
                ws.since_restart = 0;
                ws.proper_streak = 0;
                ws.best = nconf;
                ++ws.restarts;
            } else if (targeted ? (tgt == NONE || nconf == 0 || ws.target_since >= P.target_budget) : (tgt != NONE)) {
                if (tgt != NONE && nconf == 0)
                    ++ws.target_hits;
                tgt = targeted ? targets[(uint32_t)(mix64(ru ^ 0x3C6EF372FE94F82AULL) % targets.size())] : NONE;
                rebuild();
                ws.best = nconf;
                ws.target_since = 0;
                ++ws.retargets;
            } else {
                const u64 rk = mix64(ru ^ KEMPE_SALT);
                if (P.kempe_ppm && (uint32_t)(rk % 1000000ULL) < P.kempe_ppm) {
                    uint32_t v = (uint32_t)((rk >> 20) % n);
                    ws.kempe_size += kempe(v, pick_other((uint32_t)(rk >> 44), k, col[v]));
                    ++ws.kempe_moves;
                } else if (nconf == 0) {
                    if (ws.proper_streak < P.kempe_proper) {
                        uint32_t v = (uint32_t)((rk >> 20) % n);
                        ws.kempe_size += kempe(v, pick_other((uint32_t)(rk >> 44), k, col[v]));
                        ++ws.kempe_moves;
                        ++ws.proper_streak;
                    } else {
                        for (uint32_t j = 0; j < P.perturb_n; ++j) {
                            u64 r = sub_rand(ru, j);
                            uint32_t v = (uint32_t)(r % n);
                            move(v, pick_other((uint32_t)(r >> 40), k, col[v]));
                        }
                        ws.proper_streak = 0;
                        ws.best = nconf;
                        ++ws.perturbs;
                    }
                } else {
                    const u64 key = select(ru, ws.itl, ws.best);
                    const uint32_t v = (uint32_t)((key >> 8) & 0xFFFFFF), c = (uint32_t)(key & 0xFF);
                    const uint32_t ten = tenure_of(nl, ru, P.tl_alpha_milli, P.tl_rand);
                    tabu[(size_t)v * k + col[v]] = (uint16_t)(ws.itl + ten);
                    move(v, c);
                    ws.best = std::min(ws.best, nconf);
                    ++ws.tabu_moves;
                }
            }
            ++ws.iter;
            ++ws.since_restart;
            ++ws.itl;
            if (tgt != NONE)
                ++ws.target_since;
            if (ws.itl >= 32768u) {
                for (auto &t : tabu)
                    t = (uint16_t)(t > 16384 ? t - 16384 : 0);
                ws.itl -= 16384;
            }
            const int conf = nconf + (tmono() ? 1 : 0);
            ws.minconf = std::min(ws.minconf, conf);
            if (conf >= (int)P.rec_lo && conf <= (int)P.rec_hi) {
                const u64 h = class_hash(S, k);
                ++ws.rec_count;
                ws.rec_xor ^= h;
                rec(*this, h, conf);
            }
        }
        ws.nconf = nconf;
        ws.nl = nl;
        ws.target = tgt;
        for (uint32_t c = 0; c < KMAX; ++c)
            ws.S[c] = c < k ? S[c] : 0;
    }
};

// The CPU backend's version of d_record (same table semantics).
template <typename GT>
static void cpu_record(Tables &T, uint32_t mode, const Graph &g, RefWalkerT<GT> &W, u64 h, int conf, uint32_t wid) {
    T.stat[ST_RECORDS]++;
    uint32_t idx = (uint32_t)(h >> (64 - HLL_P));
    u64 rest = (h << HLL_P) | (1ULL << (HLL_P - 1));
    uint32_t rho = 1;
    while (!(rest & (1ULL << 63))) {
        rest <<= 1;
        ++rho;
    }
    T.hll[idx] = std::max(T.hll[idx], rho);
    bool isnew = true;
    if (!T.dsat) {
        int r = h_set_insert(T.dset, T.dmask, h, T.maxprobe);
        if (r == 1)
            T.stat[ST_NEW]++;
        else if (r == 2)
            T.stat[ST_DFULL]++;
        else
            isnew = false;
    }
    if (!isnew)
        return;
    const size_t n = g.n;
    if (mode == MODE_COLOUR) {
        uint32_t i = T.crow_n++;
        if (i < T.ccap) {
            memcpy(&T.crows[i * T.n_pad], W.col.data(), n);
            T.cmeta[i] = RowMeta{h, W.ws.iter, NONE, NONE, wid, 0};
        } else {
            T.stat[ST_CDROP]++;
        }
        return;
    }
    std::vector<uint32_t> es;
    for (uint32_t i = 0; i < W.nl; ++i) {
        uint32_t x = W.L[i];
        for (uint32_t j = g.off[x]; j < g.off[x + 1]; ++j) {
            uint32_t y = g.nbr[j];
            if (y > x && W.col[y] == W.col[x] && g.eid[j] != W.tgt)
                es.push_back(g.eid[j]);
        }
    }
    if ((int)es.size() != W.nconf) {
        T.stat[ST_EDGEERR]++;
        return;
    }
    if (W.tmono())
        es.push_back(W.tgt);
    if ((int)es.size() != conf) {
        T.stat[ST_EDGEERR]++;
        return;
    }
    std::sort(es.begin(), es.end());
    if (es.size() == 1) {
        const uint32_t e = es[0];
        const u64 cnt = T.edge_distinct[e]++;
        int slot = reservoir_slot(h, cnt, T.R);
        if (slot >= 0) {
            size_t si = (size_t)e * T.R + slot;
            memcpy(&T.rrows[si * T.n_pad], W.col.data(), n);
            T.rmeta[si] = RowMeta{h, W.ws.iter, e, NONE, wid, 1};
            T.stat[ST_RESV_WRITES]++;
        }
    } else {
        u64 key = (u64)es[0] * g.m + es[1] + 1;
        int r = h_set_insert(T.pset, T.pmask, key, T.maxprobe);
        if (r == 1) {
            T.stat[ST_PNEW]++;
            uint32_t i = T.prow_n++;
            if (i < T.pcap) {
                memcpy(&T.prows[(size_t)i * T.n_pad], W.col.data(), n);
                T.pmeta[i] = RowMeta{h, W.ws.iter, es[0], es[1], wid, 2};
            } else {
                T.stat[ST_PDROP]++;
            }
        } else if (r == 2) {
            T.stat[ST_PFULL]++;
        }
    }
}

// ------------------------------------------------------------------------------------------------------------------
// GPU engine.
// ------------------------------------------------------------------------------------------------------------------
struct TableCfg {
    uint32_t R = 16, pcap = 1u << 20, ccap = 16384, dlog2 = 25, plog2 = 23, maxprobe = 64;
    bool record = true;
};

class GpuEngine {
  public:
    KP p{};
    bool idx32 = false, gamma16 = false;
    uint32_t blocks = 0, wpb = 0, nwalk = 0;
    size_t smem = 0;
    std::string info;
    const Graph *G = nullptr;
    Algo A;
    TableCfg TC;

    // state_mode: 0 auto, 1 shared, 2 global
    bool setup(const Graph &g, const Algo &a, const TableCfg &tc, uint32_t nblocks, uint32_t warps, int state_mode,
               bool force_idx32, int device, std::string &err) {
        G = &g;
        A = a;
        TC = tc;
        CK(cudaSetDevice(device));
        cudaDeviceProp prop;
        CK(cudaGetDeviceProperties(&prop, device));
        const uint32_t n = g.n, k = a.k;
        if (!gamma_degree_ok(g, err))
            return false;
        gamma16 = use_gamma16(g, a);
        const uint32_t stride = gamma_stride(k, gamma16);
        idx32 = force_idx32 || n > 65535;
        const size_t isz = idx32 ? 4 : 2, gsz = gamma16 ? 2 : 1;
        if (gc_warp_size(prop) != 32) {
            err = "this device runs " + std::to_string(gc_warp_size(prop)) +
                  "-lane warps; gpu_colour needs 32 (one warp per walker)";
            return false;
        }
        const size_t optin = gc_smem_optin(prop);
        Layout ls = make_layout(n, k, stride, true, isz, gsz), lg = make_layout(n, k, stride, false, isz, gsz);
        bool shared = state_mode == 1 || (state_mode == 0 && ls.total <= optin);
        if (shared && ls.total > optin) {
            err = "--state=shared: a walker needs " + std::to_string(ls.total) +
                  " bytes of shared memory, the device allows " + std::to_string(optin);
            return false;
        }
        warps = std::max(1u, std::min(warps, 8u));
        if (shared)
            warps = std::max(1u, std::min<uint32_t>(warps, (uint32_t)(optin / ls.total)));
        wpb = warps;
        blocks = std::max(1u, nblocks);
        nwalk = blocks * wpb;
        smem = shared ? (size_t)wpb * ls.total : 0;
        const size_t n_pad = al16(n), tabu_bytes = al16((size_t)n * k * 2);
        p.n = n;
        p.m = g.m;
        p.k = k;
        p.stride = stride;
        p.nwalk = nwalk;
        p.wpb = wpb;
        p.mode = a.mode;
        p.rec_lo = a.rec_lo;
        p.rec_hi = a.rec_hi;
        p.tl_alpha_milli = a.tl_alpha_milli;
        p.tl_rand = std::max(1u, a.tl_rand);
        p.kempe_ppm = a.kempe_ppm;
        p.kempe_proper = a.kempe_proper;
        p.perturb_n = std::max(1u, a.perturb_n);
        p.restart_iters = a.restart_iters;
        p.init_perturb = a.init_perturb;
        p.has_init = a.init_col.empty() ? 0 : a.init_nrows;
        p.init_walkers = a.init_walkers;
        p.shared_state = shared ? 1 : 0;
        p.record = tc.record ? 1 : 0;
        p.maxprobe = tc.maxprobe;
        p.dsat = 0;
        p.wide_key = (gamma16 && wide_move_keys(g)) ? 1 : 0;
        p.wbytes = shared ? ls.total : lg.total;
        p.n_pad = n_pad;
        p.tabu_bytes = tabu_bytes;
        // graph
        uint32_t *d_off, *d_nbr, *d_eid;
        CK(cudaMalloc(&d_off, (n + 1) * 4ULL));
        CK(cudaMalloc(&d_nbr, std::max<size_t>(4, g.nbr.size() * 4)));
        CK(cudaMalloc(&d_eid, std::max<size_t>(4, g.eid.size() * 4)));
        CK(cudaMemcpy(d_off, g.off.data(), (n + 1) * 4ULL, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_nbr, g.nbr.data(), g.nbr.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_eid, g.eid.data(), g.eid.size() * 4, cudaMemcpyHostToDevice));
        p.off = d_off;
        p.nbr = d_nbr;
        p.eid = d_eid;
        uint32_t *d_eu, *d_ev;
        CK(cudaMalloc(&d_eu, std::max<size_t>(4, g.m * 4ULL)));
        CK(cudaMalloc(&d_ev, std::max<size_t>(4, g.m * 4ULL)));
        CK(cudaMemcpy(d_eu, g.eu.data(), g.m * 4ULL, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_ev, g.ev.data(), g.m * 4ULL, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_targets, std::max<size_t>(4, g.m * 4ULL)));
        p.eu = d_eu;
        p.ev = d_ev;
        p.targets = d_targets;
        p.target_walkers = a.mode == MODE_WITNESS ? a.target_walkers : 0;
        p.target_budget = std::max(1u, a.target_budget);
        p.ntargets = 0;
        uint8_t *d_init = nullptr;
        if (p.has_init) {
            std::vector<uint8_t> padded((size_t)p.has_init * n_pad, 0);
            for (uint32_t r = 0; r < p.has_init; ++r)
                memcpy(&padded[(size_t)r * n_pad], &a.init_col[(size_t)r * n], n);
            CK(cudaMalloc(&d_init, padded.size()));
            CK(cudaMemcpy(d_init, padded.data(), padded.size(), cudaMemcpyHostToDevice));
        }
        p.init_col = d_init;
        // walkers
        CK(cudaMalloc(&p.colG, n_pad * nwalk));
        CK(cudaMemset(p.colG, 0, n_pad * nwalk));
        CK(cudaMalloc(&p.tabuG, tabu_bytes * nwalk));
        CK(cudaMemset(p.tabuG, 0, tabu_bytes * nwalk));
        std::vector<WS> ws(nwalk);
        for (uint32_t i = 0; i < nwalk; ++i) {
            memset(&ws[i], 0, sizeof(WS));
            ws[i].seed = walker_seed(a.seed, i);
            ws[i].needs_init = 1;
            ws[i].minconf = INT_MAX;
            ws[i].target = NONE;
        }
        CK(cudaMalloc(&p.ws, sizeof(WS) * nwalk));
        CK(cudaMemcpy(p.ws, ws.data(), sizeof(WS) * nwalk, cudaMemcpyHostToDevice));
        p.scratch = nullptr;
        if (!shared) {
            CK(cudaMalloc(&p.scratch, lg.total * nwalk));
            CK(cudaMemset(p.scratch, 0, lg.total * nwalk));
        }
        // tables
        const bool wit = a.mode == MODE_WITNESS;
        const size_t budget = (size_t)1 << 30; // at most 1 GB per row store
        p.R = wit ? (uint32_t)std::max<u64>(1, std::min<u64>(tc.R, budget / std::max<size_t>(1, (size_t)g.m * n_pad)))
                  : 0;
        p.pcap = wit ? (uint32_t)std::min<u64>(tc.pcap, budget / n_pad) : 0;
        p.ccap = wit ? 0 : (uint32_t)std::min<u64>(tc.ccap, budget / n_pad);
        const uint32_t dlog2 = tc.record ? tc.dlog2 : 4, plog2 = (tc.record && wit) ? tc.plog2 : 4;
        p.dmask = (1ULL << dlog2) - 1;
        p.pmask = (1ULL << plog2) - 1;
        CK(cudaMalloc(&p.dset, 8ULL << dlog2));
        CK(cudaMemset(p.dset, 0, 8ULL << dlog2));
        CK(cudaMalloc(&p.pset, 8ULL << plog2));
        CK(cudaMemset(p.pset, 0, 8ULL << plog2));
        CK(cudaMalloc(&p.hll, 4ULL << HLL_P));
        CK(cudaMemset(p.hll, 0, 4ULL << HLL_P));
        CK(cudaMalloc(&p.stat, 8ULL * ST_N));
        CK(cudaMemset(p.stat, 0, 8ULL * ST_N));
        const size_t rslots = (size_t)g.m * p.R;
        CK(cudaMalloc(&p.edge_distinct, 8ULL * std::max<size_t>(1, g.m)));
        CK(cudaMemset(p.edge_distinct, 0, 8ULL * std::max<size_t>(1, g.m)));
        CK(cudaMalloc(&p.rrows, std::max<size_t>(16, rslots * n_pad)));
        CK(cudaMalloc(&p.rmeta, std::max<size_t>(1, rslots) * sizeof(RowMeta)));
        CK(cudaMemset(p.rmeta, 0, std::max<size_t>(1, rslots) * sizeof(RowMeta)));
        CK(cudaMalloc(&p.rlock, 4ULL * std::max<size_t>(1, rslots)));
        CK(cudaMemset(p.rlock, 0, 4ULL * std::max<size_t>(1, rslots)));
        CK(cudaMalloc(&p.prow_n, 4));
        CK(cudaMemset(p.prow_n, 0, 4));
        CK(cudaMalloc(&p.prows, std::max<size_t>(16, (size_t)p.pcap * n_pad)));
        CK(cudaMalloc(&p.pmeta, std::max<size_t>(1, p.pcap) * sizeof(RowMeta)));
        CK(cudaMalloc(&p.crow_n, 4));
        CK(cudaMemset(p.crow_n, 0, 4));
        CK(cudaMalloc(&p.crows, std::max<size_t>(16, (size_t)p.ccap * n_pad)));
        CK(cudaMalloc(&p.cmeta, std::max<size_t>(1, p.ccap) * sizeof(RowMeta)));
        if (smem > 48 * 1024) {
            void (*kern)(KP) = gamma16 ? (idx32 ? walk_kernel<uint32_t, uint16_t> : walk_kernel<uint16_t, uint16_t>)
                                       : (idx32 ? walk_kernel<uint32_t, uint8_t> : walk_kernel<uint16_t, uint8_t>);
            CK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
        }
        char buf[512];
        snprintf(
            buf, sizeof buf,
            "device %s (sm_%d%d, %d SMs); %u blocks x %u warps = %u walkers; state in %s memory (%zu bytes per walker), %s indices, %s gamma%s",
            prop.name, prop.major, prop.minor, prop.multiProcessorCount, blocks, wpb, nwalk,
            shared ? "shared" : "global", (size_t)p.wbytes, idx32 ? "32-bit" : "16-bit", gamma16 ? "16-bit" : "8-bit",
            p.wide_key ? " (wide move keys)" : "");
        info = buf;
        return true;
    }
    uint32_t *d_targets = nullptr;
    // The target list for the next launches (edges still without a 1-conflict colouring).
    void set_targets(const std::vector<uint32_t> &t) {
        p.ntargets = (uint32_t)std::min<size_t>(t.size(), G->m);
        if (p.ntargets)
            CK(cudaMemcpy(d_targets, t.data(), p.ntargets * 4ULL, cudaMemcpyHostToDevice));
    }
    void launch(uint32_t steps) {
        p.steps = steps;
        if (gamma16) {
            if (idx32)
                walk_kernel<uint32_t, uint16_t><<<blocks, wpb * 32, smem>>>(p);
            else
                walk_kernel<uint16_t, uint16_t><<<blocks, wpb * 32, smem>>>(p);
        } else {
            if (idx32)
                walk_kernel<uint32_t, uint8_t><<<blocks, wpb * 32, smem>>>(p);
            else
                walk_kernel<uint16_t, uint8_t><<<blocks, wpb * 32, smem>>>(p);
        }
        CK(cudaGetLastError());
    }
    void sync() { CK(cudaDeviceSynchronize()); }
    void fetch_stats(u64 *st) { CK(cudaMemcpy(st, p.stat, 8ULL * ST_N, cudaMemcpyDeviceToHost)); }
    void fetch_ws(std::vector<WS> &ws) {
        ws.resize(nwalk);
        CK(cudaMemcpy(ws.data(), p.ws, sizeof(WS) * nwalk, cudaMemcpyDeviceToHost));
    }
    void fetch_cols(std::vector<uint8_t> &c) {
        c.resize(p.n_pad * nwalk);
        CK(cudaMemcpy(c.data(), p.colG, c.size(), cudaMemcpyDeviceToHost));
    }
    void fetch_tabu(std::vector<uint8_t> &t) {
        t.resize(p.tabu_bytes * nwalk);
        CK(cudaMemcpy(t.data(), p.tabuG, t.size(), cudaMemcpyDeviceToHost));
    }
    void fetch_edge_distinct(std::vector<u64> &e) {
        e.resize(G->m);
        CK(cudaMemcpy(e.data(), p.edge_distinct, 8ULL * G->m, cudaMemcpyDeviceToHost));
    }
    void fetch_hll(std::vector<uint32_t> &h) {
        h.resize(1u << HLL_P);
        CK(cudaMemcpy(h.data(), p.hll, 4ULL << HLL_P, cudaMemcpyDeviceToHost));
    }
    void fetch_reservoir(Tables &T) {
        const size_t rs = (size_t)G->m * p.R;
        T.edge_distinct.resize(G->m);
        CK(cudaMemcpy(T.edge_distinct.data(), p.edge_distinct, 8ULL * G->m, cudaMemcpyDeviceToHost));
        T.rmeta.resize(rs);
        T.rrows.resize(rs * p.n_pad);
        CK(cudaMemcpy(T.rmeta.data(), p.rmeta, rs * sizeof(RowMeta), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(T.rrows.data(), p.rrows, rs * p.n_pad, cudaMemcpyDeviceToHost));
    }
    void fetch_pairs(Tables &T) {
        CK(cudaMemcpy(&T.prow_n, p.prow_n, 4, cudaMemcpyDeviceToHost));
        uint32_t cnt = std::min(T.prow_n, p.pcap);
        T.pmeta.resize(cnt);
        T.prows.resize((size_t)cnt * p.n_pad);
        if (cnt) {
            CK(cudaMemcpy(T.pmeta.data(), p.pmeta, cnt * sizeof(RowMeta), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(T.prows.data(), p.prows, (size_t)cnt * p.n_pad, cudaMemcpyDeviceToHost));
        }
        T.pset.resize(p.pmask + 1);
        CK(cudaMemcpy(T.pset.data(), p.pset, 8ULL * (p.pmask + 1), cudaMemcpyDeviceToHost));
    }
    // Copies this batch's colour rows and resets the device counter.
    uint32_t fetch_colour_rows(Tables &T) {
        uint32_t cnt = 0;
        CK(cudaMemcpy(&cnt, p.crow_n, 4, cudaMemcpyDeviceToHost));
        uint32_t take = std::min(cnt, p.ccap);
        T.cmeta.resize(take);
        T.crows.resize((size_t)take * p.n_pad);
        if (take) {
            CK(cudaMemcpy(T.cmeta.data(), p.cmeta, take * sizeof(RowMeta), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(T.crows.data(), p.crows, (size_t)take * p.n_pad, cudaMemcpyDeviceToHost));
        }
        CK(cudaMemset(p.crow_n, 0, 4));
        T.crow_n = take;
        return take;
    }
};

// ------------------------------------------------------------------------------------------------------------------
// Utilities: timing, power, npz, affinity.
// ------------------------------------------------------------------------------------------------------------------
static double now_s() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

static bool read_power(int device, double &watts, double &util) {
    char cmd[256];
    snprintf(cmd, sizeof cmd, "nvidia-smi --query-gpu=power.draw,utilization.gpu --format=csv,noheader,nounits -i %d",
             device);
    FILE *f = POPEN(cmd, "r");
    if (!f)
        return false;
    char line[256] = {0};
    bool ok = fgets(line, sizeof line, f) != nullptr;
    PCLOSE(f);
    if (!ok)
        return false;
    return sscanf(line, "%lf, %lf", &watts, &util) == 2;
}

// A background sampler (the program's second CPU thread; it sleeps between nvidia-smi calls).
struct PowerSampler {
    std::thread th;
    std::atomic<bool> stop{false};
    std::mutex mu;
    std::vector<double> w, u;
    int device = 0;
    double every = 2.0;
    void start(int dev, double ev) {
        device = dev;
        every = ev;
        if (every <= 0)
            return;
        th = std::thread([this] {
            while (!stop.load()) {
                double a, b;
                if (read_power(device, a, b)) {
                    std::lock_guard<std::mutex> lk(mu);
                    w.push_back(a);
                    u.push_back(b);
                }
                for (double t = 0; t < every && !stop.load(); t += 0.1)
                    std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
        });
    }
    void finish() {
        stop = true;
        if (th.joinable())
            th.join();
    }
    // mean and max power, mean utilisation of the samples taken since index `from`
    void summary(size_t from, double &mean, double &mx, double &umean, size_t &cnt) {
        std::lock_guard<std::mutex> lk(mu);
        mean = mx = umean = 0;
        cnt = 0;
        for (size_t i = from; i < w.size(); ++i) {
            mean += w[i];
            umean += u[i];
            mx = std::max(mx, w[i]);
            ++cnt;
        }
        if (cnt) {
            mean /= cnt;
            umean /= cnt;
        }
    }
    size_t size() {
        std::lock_guard<std::mutex> lk(mu);
        return w.size();
    }
};

static uint32_t crc32_buf(uint32_t crc, const uint8_t *p, size_t n) {
    static uint32_t table[256];
    static bool init = false;
    if (!init) {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int j = 0; j < 8; ++j)
                c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            table[i] = c;
        }
        init = true;
    }
    crc = ~crc;
    for (size_t i = 0; i < n; ++i)
        crc = table[(crc ^ p[i]) & 0xFF] ^ (crc >> 8);
    return ~crc;
}
static void put16(std::string &s, uint32_t v) {
    s.push_back((char)(v & 0xFF));
    s.push_back((char)((v >> 8) & 0xFF));
}
static void put32(std::string &s, uint32_t v) {
    put16(s, v & 0xFFFF);
    put16(s, v >> 16);
}

// An uncompressed .npz (a stored zip with one member <name>.npy holding a uint8 matrix), written to a temporary name
// and renamed onto `path`.
static bool write_npz_u8(const std::string &path, const std::string &name, const std::vector<uint8_t> &data,
                         size_t rows, size_t cols) {
    std::string hdr = "{'descr': '|u1', 'fortran_order': False, 'shape': (" + std::to_string(rows) + ", " +
                      std::to_string(cols) + "), }";
    size_t total = 10 + hdr.size() + 1;
    hdr += std::string((64 - total % 64) % 64, ' ') + "\n";
    std::string npy = std::string("\x93NUMPY", 6);
    npy.push_back(1);
    npy.push_back(0);
    put16(npy, (uint32_t)hdr.size());
    npy += hdr;
    const size_t dsz = rows * cols;
    const u64 size = npy.size() + dsz;
    if (size >= 0xFFFFFFFFULL) {
        fprintf(stderr, "npz member too large for a plain zip\n");
        return false;
    }
    uint32_t crc = crc32_buf(0, (const uint8_t *)npy.data(), npy.size());
    crc = crc32_buf(crc, data.data(), dsz);
    const std::string member = name + ".npy";
    std::string lh;
    put32(lh, 0x04034b50);
    put16(lh, 20);
    put16(lh, 0);
    put16(lh, 0);
    put16(lh, 0);
    put16(lh, 0x21);
    put32(lh, crc);
    put32(lh, (uint32_t)size);
    put32(lh, (uint32_t)size);
    put16(lh, (uint32_t)member.size());
    put16(lh, 0);
    lh += member;
    std::string cd;
    put32(cd, 0x02014b50);
    put16(cd, 20);
    put16(cd, 20);
    put16(cd, 0);
    put16(cd, 0);
    put16(cd, 0);
    put16(cd, 0x21);
    put32(cd, crc);
    put32(cd, (uint32_t)size);
    put32(cd, (uint32_t)size);
    put16(cd, (uint32_t)member.size());
    put16(cd, 0);
    put16(cd, 0);
    put16(cd, 0);
    put16(cd, 0);
    put32(cd, 0);
    put32(cd, 0);
    cd += member;
    const u64 cd_off = lh.size() + size;
    std::string eo;
    put32(eo, 0x06054b50);
    put16(eo, 0);
    put16(eo, 0);
    put16(eo, 1);
    put16(eo, 1);
    put32(eo, (uint32_t)cd.size());
    put32(eo, (uint32_t)cd_off);
    put16(eo, 0);
    const std::string tmp = path + ".tmp";
    FILE *f = fopen(tmp.c_str(), "wb");
    if (!f)
        return false;
    bool ok = fwrite(lh.data(), 1, lh.size(), f) == lh.size() && fwrite(npy.data(), 1, npy.size(), f) == npy.size() &&
              (dsz == 0 || fwrite(data.data(), 1, dsz, f) == dsz) && fwrite(cd.data(), 1, cd.size(), f) == cd.size() &&
              fwrite(eo.data(), 1, eo.size(), f) == eo.size();
    ok = (fclose(f) == 0) && ok;
    if (!ok)
        return false;
    std::error_code ec;
    fs::rename(tmp, path, ec);
    return !ec;
}

// Reads member <member>.npy (uint8, 2-D, C order) from a stored (uncompressed) .npz: numpy's np.savez (zip64 local
// headers) or this program's writer.
static bool read_npz_u8(const std::string &path, const std::string &member, std::vector<uint8_t> &data, size_t &rows,
                        size_t &cols, std::string &err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "cannot open " + path;
        return false;
    }
    std::string buf((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    auto rd16 = [&](size_t o) -> uint32_t {
        return o + 2 <= buf.size() ? (uint8_t)buf[o] | ((uint32_t)(uint8_t)buf[o + 1] << 8) : 0;
    };
    auto rd32 = [&](size_t o) -> uint32_t { return rd16(o) | (rd16(o + 2) << 16); };
    auto rd64 = [&](size_t o) -> u64 { return rd32(o) | ((u64)rd32(o + 4) << 32); };
    size_t off = 0;
    while (off + 30 <= buf.size() && rd32(off) == 0x04034b50) {
        const uint32_t flags = rd16(off + 6), method = rd16(off + 8), nlen = rd16(off + 26), xlen = rd16(off + 28);
        u64 csize = rd32(off + 18);
        const std::string name = buf.substr(off + 30, nlen);
        const size_t xo = off + 30 + nlen, dat = xo + xlen;
        for (size_t e = xo; e + 4 <= dat;) { // zip64 extra: real sizes
            uint32_t id = rd16(e), sz = rd16(e + 2);
            if (id == 1 && sz >= 16 && csize == 0xFFFFFFFFu)
                csize = rd64(e + 4 + 8);
            e += 4 + sz;
        }
        if (name == member + ".npy") {
            if (method != 0) {
                err = "compressed npz members are not supported (use np.savez, not savez_compressed)";
                return false;
            }
            if (buf.compare(dat, 6, "\x93NUMPY") != 0) {
                err = "member is not an .npy";
                return false;
            }
            const uint32_t major = (uint8_t)buf[dat + 6];
            const size_t hl = major == 1 ? rd16(dat + 8) : rd32(dat + 8), ho = dat + (major == 1 ? 10 : 12);
            const std::string hdr = buf.substr(ho, hl);
            if (hdr.find("u1'") == std::string::npos || hdr.find("'fortran_order': False") == std::string::npos) {
                err = "cols must be a C-ordered uint8 matrix";
                return false;
            }
            size_t sp = hdr.find("'shape': (");
            if (sp == std::string::npos) {
                err = "no shape in the .npy header";
                return false;
            }
            unsigned long long r = 0, c = 0;
            if (sscanf(hdr.c_str() + sp + 10, "%llu, %llu", &r, &c) != 2) {
                err = "cols must be 2-D";
                return false;
            }
            rows = r;
            cols = c;
            const size_t d0 = ho + hl;
            if (d0 + rows * cols > buf.size()) {
                err = "truncated npz";
                return false;
            }
            data.assign(buf.begin() + d0, buf.begin() + d0 + rows * cols);
            return true;
        }
        if (flags & 8) {
            err = "npz member with a data descriptor before " + member;
            return false;
        }
        off = dat + csize;
    }
    err = "no member " + member + ".npy in " + path;
    return false;
}

static bool write_text(const std::string &path, const std::string &body) {
    const std::string tmp = path + ".tmp";
    FILE *f = fopen(tmp.c_str(), "wb");
    if (!f)
        return false;
    bool ok = fwrite(body.data(), 1, body.size(), f) == body.size();
    ok = (fclose(f) == 0) && ok;
    if (!ok)
        return false;
    std::error_code ec;
    fs::rename(tmp, path, ec);
    return !ec;
}

static void set_affinity(u64 mask) {
    if (!mask)
        return;
#ifdef _WIN32
    if (!SetProcessAffinityMask(GetCurrentProcess(), (DWORD_PTR)mask))
        fprintf(stderr, "warning: SetProcessAffinityMask failed\n");
#else
    cpu_set_t set;
    CPU_ZERO(&set);
    for (int i = 0; i < 64; ++i)
        if (mask >> i & 1)
            CPU_SET(i, &set);
    if (sched_setaffinity(0, sizeof set, &set))
        fprintf(stderr, "warning: sched_setaffinity failed\n");
#endif
}

static std::string fmt(double x) {
    char b[64];
    if (x >= 1e6)
        snprintf(b, sizeof b, "%.3g", x);
    else
        snprintf(b, sizeof b, "%.0f", x);
    return b;
}

// ------------------------------------------------------------------------------------------------------------------
// Pair statistics for colour mode (CPU, from verified colourings only).
// ------------------------------------------------------------------------------------------------------------------
struct PairStats {
    std::vector<uint32_t> a, b, dist;
    std::vector<uint8_t> bits; // 1 = seen equal, 2 = seen different
    std::vector<uint32_t> open;
    void finalize() {
        bits.assign(a.size(), 0);
        open.resize(a.size());
        for (uint32_t i = 0; i < a.size(); ++i)
            open[i] = i;
    }
    void update(const uint8_t *row) {
        size_t w = 0;
        for (size_t t = 0; t < open.size(); ++t) {
            uint32_t i = open[t];
            bits[i] |= (row[a[i]] == row[b[i]]) ? 1 : 2;
            if (bits[i] != 3)
                open[w++] = i;
        }
        open.resize(w);
    }
};

static bool load_pairs(const std::string &path, const Graph &g, PairStats &P, std::string &err) {
    std::ifstream f(path);
    if (!f) {
        err = "cannot open " + path;
        return false;
    }
    std::string line;
    std::set<std::pair<uint32_t, uint32_t>> seen;
    while (std::getline(f, line)) {
        std::istringstream is(line);
        std::string s1, s2, s3;
        if (!(is >> s1 >> s2) || (is >> s3))
            continue;
        u64 x, y;
        if (!parse_uint(s1, x) || !parse_uint(s2, y) || x == y)
            continue;
        if (x >= g.n || y >= g.n) {
            err = "pair vertex out of range in " + path;
            return false;
        }
        auto pr = std::make_pair((uint32_t)std::min(x, y), (uint32_t)std::max(x, y));
        if (seen.insert(pr).second) {
            P.a.push_back(pr.first);
            P.b.push_back(pr.second);
            P.dist.push_back(0);
        }
    }
    return true;
}

// Pairs at graph distance 2..d (edges are trivially different and are left out).
static void pairs_within(const Graph &g, uint32_t d, PairStats &P) {
    std::vector<uint32_t> dist(g.n, UINT32_MAX), touched, frontier, next;
    for (uint32_t s = 0; s < g.n; ++s) {
        touched.clear();
        frontier.assign(1, s);
        dist[s] = 0;
        touched.push_back(s);
        for (uint32_t lvl = 1; lvl <= d && !frontier.empty(); ++lvl) {
            next.clear();
            for (uint32_t x : frontier)
                for (uint32_t j = g.off[x]; j < g.off[x + 1]; ++j) {
                    uint32_t y = g.nbr[j];
                    if (dist[y] == UINT32_MAX) {
                        dist[y] = lvl;
                        touched.push_back(y);
                        next.push_back(y);
                    }
                }
            frontier.swap(next);
        }
        for (uint32_t t : touched)
            if (t > s && dist[t] >= 2) {
                P.a.push_back(s);
                P.b.push_back(t);
                P.dist.push_back(dist[t]);
            }
        for (uint32_t t : touched)
            dist[t] = UINT32_MAX;
    }
}

// ------------------------------------------------------------------------------------------------------------------
// The search driver (GPU or CPU backend).
// ------------------------------------------------------------------------------------------------------------------
struct RunCfg {
    uint32_t mode = MODE_WITNESS;
    double seconds = 60, duty = 1.0, batch_ms = 50, report = 10, power_every = 2;
    uint32_t max_batches = 0; // 0 = until --seconds
    uint32_t blocks = 32, warps = 8, cpu_walkers = 16, fixed_steps = 0;
    int state_mode = 0, device = 0;
    bool cpu = false, idx32 = false, quiet = false;
    uint32_t max_rows = 20000, rows_per_edge = 16;
    double kempe_seconds = 0; // witness: CPU Kempe stage after the GPU phase (0 = off)
    std::vector<double> checkpoints;
    std::string out_dir;
    bool write_files = true, write_pairs = true;
};

struct RunResult {
    bool ok = true;
    std::string error;
    double elapsed = 0, gpu_busy = 0;
    u64 iters = 0;
    u64 stat[ST_N] = {0};
    double hll = 0;
    // witness
    std::vector<u64> edge_distinct;           // GPU-reported distinct 1-conflict colourings per edge
    std::vector<uint32_t> edge_verified_rows; // CPU-verified rows per edge
    uint32_t witnessed_gpu = 0, witnessed_cpu = 0;
    std::set<std::pair<uint32_t, uint32_t>> pairs; // distinct conflict pairs (from the GPU pair set)
    uint64_t pair_rows_verified = 0, rows_failed = 0, rows_checked = 0;
    std::vector<std::pair<double, std::pair<uint32_t, uint32_t>>> checkpoint_log; // (t, (gpu, cpu-verified))
    uint32_t witnessed_after_kempe = 0;
    uint64_t kempe_new_repair = 0, kempe_new_transfer = 0, kempe_rows = 0, kempe_repair_rows = 0,
             kempe_transfer_rows = 0;
    uint64_t kempe_queue_left = 0;
    double kempe_repair_s = 0, kempe_transfer_s = 0;
    // colour
    uint64_t colourings_verified = 0, colourings_failed = 0;
    int best_conf = INT_MAX;
    std::vector<WS> ws;
    double power_mean = 0, power_max = 0, util_mean = 0, power_idle = 0;
    size_t power_samples = 0;
    uint32_t rows_written = 0, nwalk = 0;
    std::string engine_info;
};

// Verifies every valid reservoir row; returns the number of witnessed edges with at least one verified row.
static uint32_t verify_reservoir(const Graph &g, uint32_t k, const Tables &T, uint32_t R,
                                 std::vector<uint32_t> &per_edge, uint64_t &checked, uint64_t &failed, bool quiet) {
    per_edge.assign(g.m, 0);
    uint32_t wit = 0;
    for (uint32_t e = 0; e < g.m; ++e) {
        for (uint32_t s = 0; s < R; ++s) {
            const RowMeta &mt = T.rmeta[(size_t)e * R + s];
            if (mt.hash == 0)
                continue;
            ++checked;
            std::string why;
            if (mt.e == e && verify_row(g, &T.rrows[((size_t)e * R + s) * T.n_pad], k, mt, &why))
                per_edge[e]++;
            else {
                ++failed;
                if (!quiet && failed <= 10)
                    fprintf(stderr, "ROW CHECK FAILED: edge %u slot %u: %s\n", e, s, why.c_str());
            }
        }
        if (per_edge[e])
            ++wit;
    }
    return wit;
}

// GT: the CPU backend's gamma count type (the GPU engine chooses its own, with the same use_gamma16 rule).
template <typename GT>
static RunResult run_search_t(const Graph &g, const Algo &A, const TableCfg &TC, const RunCfg &C, PairStats *PS) {
    RunResult res;
    const bool wit = A.mode == MODE_WITNESS;
    const uint32_t k = A.k;
    PowerSampler pw;
    {
        double w0, u0;
        if (!C.cpu && C.power_every > 0 && read_power(C.device, w0, u0))
            res.power_idle = w0;
    }
    GpuEngine eng;
    Tables T;
    std::vector<RefWalkerT<GT>> cw;
    T.n = g.n;
    T.m = g.m;
    T.k = k;
    T.n_pad = al16(g.n);
    T.maxprobe = TC.maxprobe;
    if (!C.cpu) {
        std::string err;
        if (!eng.setup(g, A, TC, C.blocks, C.warps, C.state_mode, C.idx32, C.device, err)) {
            res.ok = false;
            res.error = err;
            return res;
        }
        res.engine_info = eng.info;
        res.nwalk = eng.nwalk;
        T.R = eng.p.R;
        T.pcap = eng.p.pcap;
        T.ccap = eng.p.ccap;
        T.dmask = eng.p.dmask;
        T.pmask = eng.p.pmask;
    } else {
        res.nwalk = C.cpu_walkers;
        cw.resize(C.cpu_walkers);
        for (uint32_t i = 0; i < C.cpu_walkers; ++i)
            cw[i].setup(g, k, walker_seed(A.seed, i), i, C.cpu_walkers);
        T.R = wit ? TC.R : 0;
        T.pcap = wit ? TC.pcap : 0;
        T.ccap = wit ? 0 : TC.ccap;
        T.dmask = (1ULL << TC.dlog2) - 1;
        T.pmask = (1ULL << (wit ? TC.plog2 : 4)) - 1;
        T.dset.assign(T.dmask + 1, 0);
        T.pset.assign(T.pmask + 1, 0);
        T.hll.assign(1u << HLL_P, 0);
        T.edge_distinct.assign(g.m, 0);
        T.rrows.assign((size_t)g.m * T.R * T.n_pad, 0);
        T.rmeta.assign((size_t)g.m * T.R, RowMeta{0, 0, 0, 0, 0, 0});
        T.prows.assign((size_t)T.pcap * T.n_pad, 0);
        T.pmeta.assign(T.pcap, RowMeta{0, 0, 0, 0, 0, 0});
        T.crows.assign((size_t)T.ccap * T.n_pad, 0);
        T.cmeta.assign(T.ccap, RowMeta{0, 0, 0, 0, 0, 0});
        char b[256];
        snprintf(b, sizeof b, "CPU reference backend, %u walkers (single thread), %s gamma%s", C.cpu_walkers,
                 sizeof(GT) > 1 ? "16-bit" : "8-bit", (sizeof(GT) > 1 && wide_move_keys(g)) ? " (wide move keys)" : "");
        res.engine_info = b;
    }
    if (!C.quiet)
        printf("gpu_colour: %s\n", res.engine_info.c_str()), fflush(stdout);
    pw.start(C.device, C.cpu ? 0 : C.power_every);
    const size_t pw_from = 0;

    // colour mode: CPU-side processing of verified rows
    std::vector<std::vector<std::vector<uint8_t>>> keep(res.nwalk); // per-walker reservoirs of verified colourings
    std::vector<uint64_t> keep_seen(res.nwalk, 0);
    const uint32_t keep_cap = std::max<uint32_t>(1, (C.max_rows + res.nwalk - 1) / std::max<uint32_t>(1, res.nwalk));
    uint64_t keep_rng = 0x1234567ULL;
    std::vector<uint8_t> pend_rows;
    std::vector<RowMeta> pend_meta;
    auto process_colour_rows = [&]() {
        for (size_t i = 0; i < pend_meta.size(); ++i) {
            const uint8_t *row = &pend_rows[i * T.n_pad];
            std::string why;
            if (!verify_row(g, row, k, pend_meta[i], &why)) {
                ++res.colourings_failed;
                if (!C.quiet && res.colourings_failed <= 10)
                    fprintf(stderr, "ROW CHECK FAILED (colour): %s\n", why.c_str());
                continue;
            }
            ++res.colourings_verified;
            if (PS)
                PS->update(row);
            uint32_t w = pend_meta[i].walker % res.nwalk;
            uint64_t seen = keep_seen[w]++;
            if (keep[w].size() < keep_cap)
                keep[w].emplace_back(row, row + g.n);
            else {
                keep_rng = mix64(keep_rng);
                uint64_t r = keep_rng % (seen + 1);
                if (r < keep_cap)
                    keep[w][r].assign(row, row + g.n);
            }
        }
        pend_meta.clear();
        pend_rows.clear();
    };

    uint32_t steps = C.fixed_steps ? C.fixed_steps : (C.cpu ? 500 : 1000);
    const double t0 = now_s();
    double next_report = C.report > 0 ? C.report : 1e300;
    size_t next_cp = 0;
    std::string progress =
        "elapsed_s\titerations\trecords\tdistinct\thll_distinct\twitnessed_gpu\twitnessed_cpu_verified\tpairs\tverified_colourings\tpower_w\tutil\n";
    uint32_t batch = 0;
    bool stop_req = false;
    // targeted walkers: the edges without a recorded 1-conflict colouring, refreshed after every batch
    const bool use_targets = wit && A.target_walkers > 0;
    std::vector<uint32_t> targets;
    std::vector<u64> ed_now;
    auto refresh_targets = [&]() {
        if (!use_targets)
            return;
        if (!C.cpu)
            eng.fetch_edge_distinct(ed_now);
        else
            ed_now = T.edge_distinct;
        targets.clear();
        for (uint32_t e = 0; e < g.m; ++e)
            if (ed_now[e] == 0)
                targets.push_back(e);
        if (!C.cpu)
            eng.set_targets(targets);
    };
    refresh_targets();
    for (;;) {
        const double tb = now_s();
        if (!C.cpu) {
            eng.launch(steps);
            if (!wit)
                process_colour_rows(); // overlaps with the kernel
            eng.sync();
        } else {
            for (uint32_t i = 0; i < res.nwalk; ++i) {
                uint32_t wid = i;
                cw[i].run(A, steps, i < A.target_walkers, targets,
                          [&](RefWalkerT<GT> &W, u64 h, int conf) { cpu_record(T, A.mode, g, W, h, conf, wid); });
            }
            if (!wit)
                process_colour_rows();
        }
        refresh_targets();
        const double dt = now_s() - tb;
        res.gpu_busy += dt;
        res.iters += (u64)steps * res.nwalk;
        ++batch;
        if (!wit) {
            if (!C.cpu)
                eng.fetch_colour_rows(T);
            uint32_t take = std::min(T.crow_n, T.ccap);
            pend_meta.assign(T.cmeta.begin(), T.cmeta.begin() + take);
            pend_rows.assign(T.crows.begin(), T.crows.begin() + (size_t)take * T.n_pad);
            T.crow_n = 0;
        }
        if (!C.cpu)
            eng.fetch_stats(T.stat);
        if (!C.fixed_steps) {
            double target = C.batch_ms / 1000.0;
            double f = dt > 1e-4 ? target / dt : 2.0;
            f = std::min(2.0, std::max(0.5, f));
            steps = (uint32_t)std::min(1e7, std::max(32.0, steps * f));
        }
        // saturation of the distinct set: from then on every recorded state counts as new (rows are deduplicated later)
        if (!T.dsat && T.stat[ST_NEW] > (u64)(0.7 * (double)(T.dmask + 1))) {
            T.dsat = true;
            if (!C.cpu)
                eng.p.dsat = 1;
            if (!C.quiet)
                printf("note: the distinct-colouring set is 70%% full; distinct counts continue by HyperLogLog only\n");
        }
        double el = now_s() - t0;
        if (C.out_dir.size() && fs::exists(fs::path(C.out_dir) / "STOP")) {
            std::error_code ec;
            fs::rename(fs::path(C.out_dir) / "STOP",
                       fs::path(C.out_dir) / ("STOP.handled." + std::to_string((long long)time(nullptr))), ec);
            stop_req = true;
            if (!C.quiet)
                printf("STOP file seen: stopping\n");
        }
        const bool finishing = stop_req || (C.max_batches ? batch >= C.max_batches : el >= C.seconds);
        const bool do_report = el >= next_report || (finishing && C.report > 0);
        const bool do_cp = next_cp < C.checkpoints.size() && el >= C.checkpoints[next_cp];
        if (do_report || do_cp) {
            uint32_t wgpu = 0, wcpu = 0;
            if (wit) {
                if (!C.cpu)
                    eng.fetch_reservoir(T);
                for (uint32_t e = 0; e < g.m; ++e)
                    wgpu += T.edge_distinct[e] > 0;
                std::vector<uint32_t> pe;
                uint64_t ch = 0, fl = 0;
                wcpu = verify_reservoir(g, k, T, T.R, pe, ch, fl, C.quiet);
            }
            std::vector<uint32_t> hl;
            if (!C.cpu)
                eng.fetch_hll(hl);
            else
                hl = T.hll;
            double hll = hll_estimate(hl);
            double pm = 0, pmx = 0, um = 0;
            size_t pc = 0;
            pw.summary(pw_from, pm, pmx, um, pc);
            double wlast = 0, ulast = 0;
            {
                std::lock_guard<std::mutex> lk(pw.mu);
                if (!pw.w.empty()) {
                    wlast = pw.w.back();
                    ulast = pw.u.back();
                }
            }
            while (do_cp && next_cp < C.checkpoints.size() && el >= C.checkpoints[next_cp]) {
                res.checkpoint_log.push_back({el, {wgpu, wcpu}});
                ++next_cp;
            }
            while (do_report && next_report <= el)
                next_report += C.report;
            u64 hits = 0;
            if (use_targets) {
                std::vector<WS> wsn;
                if (!C.cpu)
                    eng.fetch_ws(wsn);
                else
                    for (auto &w : cw)
                        wsn.push_back(w.ws);
                for (auto &w : wsn)
                    hits += w.target_hits;
            }
            const double drate = (T.dsat ? hll : (double)T.stat[ST_NEW]) / el;
            char line[512];
            if (wit)
                snprintf(
                    line, sizeof line,
                    "[%7.1f s] %s it/s | records %s | distinct %s%s (hll %s) %s/s | witnessed %u (CPU-verified %u) of %u, target hits %llu | pairs %llu | %.0f W %.0f%%",
                    el, fmt(res.iters / el).c_str(), fmt((double)T.stat[ST_RECORDS]).c_str(), T.dsat ? ">=" : "",
                    fmt((double)T.stat[ST_NEW]).c_str(), fmt(hll).c_str(), fmt(drate).c_str(), wgpu, wcpu, g.m,
                    (unsigned long long)hits, (unsigned long long)T.stat[ST_PNEW], wlast, ulast);
            else
                snprintf(
                    line, sizeof line,
                    "[%7.1f s] %s it/s | proper colourings: distinct %s (hll %s), CPU-verified %llu (%s/s) | open pairs %zu | %.0f W %.0f%%",
                    el, fmt(res.iters / el).c_str(), fmt((double)T.stat[ST_NEW]).c_str(), fmt(hll).c_str(),
                    (unsigned long long)res.colourings_verified, fmt(res.colourings_verified / el).c_str(),
                    PS ? PS->open.size() : (size_t)0, wlast, ulast);
            if (!C.quiet)
                printf("%s\n", line), fflush(stdout);
            char pl[512];
            snprintf(pl, sizeof pl, "%.1f\t%llu\t%llu\t%llu\t%.0f\t%u\t%u\t%llu\t%llu\t%.1f\t%.0f\n", el,
                     (unsigned long long)res.iters, (unsigned long long)T.stat[ST_RECORDS],
                     (unsigned long long)T.stat[ST_NEW], hll, wgpu, wcpu, (unsigned long long)T.stat[ST_PNEW],
                     (unsigned long long)res.colourings_verified, wlast, ulast);
            progress += pl;
            if (C.write_files && C.out_dir.size())
                write_text((fs::path(C.out_dir) / "progress.tsv").string(), progress);
        }
        if (finishing)
            break;
        if (C.duty < 1.0 && C.duty > 0) {
            double sl = dt * (1.0 - C.duty) / C.duty;
            std::this_thread::sleep_for(std::chrono::microseconds((long long)(sl * 1e6)));
        }
    }
    if (!wit)
        process_colour_rows();
    res.elapsed = now_s() - t0;
    pw.finish();
    pw.summary(pw_from, res.power_mean, res.power_max, res.util_mean, res.power_samples);
    if (!C.cpu) {
        eng.fetch_stats(T.stat);
        eng.fetch_ws(res.ws);
    } else {
        res.ws.clear();
        for (auto &w : cw)
            res.ws.push_back(w.ws);
    }
    memcpy(res.stat, T.stat, sizeof res.stat);
    {
        std::vector<uint32_t> hl;
        if (!C.cpu)
            eng.fetch_hll(hl);
        else
            hl = T.hll;
        res.hll = hll_estimate(hl);
    }
    for (auto &w : res.ws)
        res.best_conf = std::min(res.best_conf, w.minconf);
    std::string summary_extra;
    if (wit) {
        if (!C.cpu) {
            eng.fetch_reservoir(T);
            eng.fetch_pairs(T);
        }
        res.edge_distinct = T.edge_distinct;
        for (uint32_t e = 0; e < g.m; ++e)
            res.witnessed_gpu += T.edge_distinct[e] > 0;
        res.witnessed_cpu =
            verify_reservoir(g, k, T, T.R, res.edge_verified_rows, res.rows_checked, res.rows_failed, C.quiet);
        // pair rows
        const uint32_t pcnt = std::min(T.prow_n, T.pcap);
        std::vector<char> pair_ok(pcnt, 0);
        for (uint32_t i = 0; i < pcnt; ++i) {
            ++res.rows_checked;
            std::string why;
            if (T.pmeta[i].hash && verify_row(g, &T.prows[(size_t)i * T.n_pad], k, T.pmeta[i], &why)) {
                pair_ok[i] = 1;
                ++res.pair_rows_verified;
            } else {
                ++res.rows_failed;
                if (!C.quiet && res.rows_failed <= 10)
                    fprintf(stderr, "ROW CHECK FAILED (pair row %u): %s\n", i, why.c_str());
            }
        }
        for (u64 key : T.pset)
            if (key)
                res.pairs.insert({(uint32_t)((key - 1) / g.m), (uint32_t)((key - 1) % g.m)});
        // per-edge verified rows: GPU rows (farthest-first), then rows from the CPU Kempe stage
        std::vector<std::vector<std::vector<uint8_t>>> erows(g.m);
        std::vector<uint32_t> gpu_rows_of(g.m, 0);
        {
            std::vector<std::vector<size_t>> order(g.m);
            for (uint32_t e = 0; e < g.m; ++e) {
                std::vector<size_t> sl;
                std::vector<std::vector<uint8_t>> cf;
                for (uint32_t s = 0; s < T.R; ++s) {
                    size_t si = (size_t)e * T.R + s;
                    const RowMeta &mt = T.rmeta[si];
                    if (mt.hash == 0 || mt.e != e || !verify_row(g, &T.rrows[si * T.n_pad], k, mt, nullptr))
                        continue;
                    sl.push_back(si);
                    cf.push_back(canon(&T.rrows[si * T.n_pad], g.n));
                }
                std::vector<char> used(sl.size(), 0);
                std::vector<uint32_t> mind(sl.size(), UINT32_MAX);
                for (size_t t = 0; t < sl.size(); ++t) {
                    size_t bi = 0;
                    if (t > 0) {
                        uint32_t bd = 0;
                        bool any = false;
                        for (size_t i = 0; i < sl.size(); ++i)
                            if (!used[i] && (!any || mind[i] > bd)) {
                                bd = mind[i];
                                bi = i;
                                any = true;
                            }
                    }
                    used[bi] = 1;
                    order[e].push_back(sl[bi]);
                    for (size_t i = 0; i < sl.size(); ++i)
                        if (!used[i])
                            mind[i] = std::min(mind[i], hamming(cf[i], cf[bi]));
                }
                for (size_t si : order[e])
                    erows[e].emplace_back(&T.rrows[si * T.n_pad], &T.rrows[si * T.n_pad] + g.n);
                gpu_rows_of[e] = (uint32_t)erows[e].size();
            }
        }
        if (C.kempe_seconds > 0) {
            // CPU Kempe stage (single thread): repairs of the verified 2-conflict rows, then bridge transfers from every
            // 1-conflict row, breadth-first over newly witnessed edges. Each produced row is re-checked from scratch.
            const double tk0 = now_s(), tk_end = tk0 + C.kempe_seconds;
            const uint32_t cap = std::max<uint32_t>(1, C.rows_per_edge);
            KempeCtx K;
            std::vector<KempeOut> outv;
            std::vector<std::pair<uint32_t, uint32_t>> q;
            size_t qh = 0;
            for (uint32_t e = 0; e < g.m; ++e)
                for (uint32_t i = 0; i < erows[e].size(); ++i)
                    q.push_back({e, i});
            auto add = [&](KempeOut &o, bool from_repair) {
                if (erows[o.e].size() >= cap)
                    return;
                if (erows[o.e].empty())
                    ++(from_repair ? res.kempe_new_repair : res.kempe_new_transfer);
                erows[o.e].push_back(std::move(o.row));
                q.push_back({o.e, (uint32_t)erows[o.e].size() - 1});
                ++res.kempe_rows;
            };
            for (uint32_t i = 0; i < pcnt && now_s() < tk_end; ++i) {
                if (!pair_ok[i])
                    continue;
                outv.clear();
                kempe_repairs(g, &T.prows[(size_t)i * T.n_pad], k, {T.pmeta[i].e, T.pmeta[i].g}, K, outv);
                ++res.kempe_repair_rows;
                for (auto &o : outv)
                    add(o, true);
            }
            const double tk1 = now_s();
            while (qh < q.size() && now_s() < tk_end) {
                const auto it = q[qh++];
                const std::vector<uint8_t> src = erows[it.first][it.second];
                outv.clear();
                kempe_transfers(g, src.data(), k, it.first, K, outv);
                ++res.kempe_transfer_rows;
                for (auto &o : outv)
                    add(o, false);
            }
            res.kempe_repair_s = tk1 - tk0;
            res.kempe_transfer_s = now_s() - tk1;
            res.kempe_queue_left = (uint64_t)(q.size() - qh);
            for (uint32_t e = 0; e < g.m; ++e)
                res.witnessed_after_kempe += !erows[e].empty();
            if (!C.quiet)
                printf(
                    "CPU Kempe stage: %llu pair rows repaired in %.1f s (+%llu edges), %llu rows transferred in %.1f s (+%llu edges), queue left %llu; witnessed edges %u -> %u (all re-checked)\n",
                    (unsigned long long)res.kempe_repair_rows, res.kempe_repair_s,
                    (unsigned long long)res.kempe_new_repair, (unsigned long long)res.kempe_transfer_rows,
                    res.kempe_transfer_s, (unsigned long long)res.kempe_new_transfer,
                    (unsigned long long)res.kempe_queue_left, res.witnessed_cpu, res.witnessed_after_kempe),
                    fflush(stdout);
        } else {
            res.witnessed_after_kempe = res.witnessed_cpu;
        }
        if (C.write_files && C.out_dir.size()) {
            // seed store: verified rows, round-robin over edges, then pair rows
            std::vector<uint8_t> out;
            std::unordered_set<u64> seen_rows;
            uint32_t rows = 0;
            const uint32_t rpe = std::max<uint32_t>(1, C.rows_per_edge);
            for (uint32_t round = 0; round < rpe && rows < C.max_rows; ++round)
                for (uint32_t e = 0; e < g.m && rows < C.max_rows; ++e)
                    if (round < erows[e].size()) {
                        const std::vector<uint8_t> &r = erows[e][round];
                        if (!seen_rows.insert(cpu_hash(r.data(), g.n, k)).second)
                            continue;
                        out.insert(out.end(), r.begin(), r.end());
                        ++rows;
                    }
            for (uint32_t i = 0; i < pcnt && rows < C.max_rows; ++i)
                if (pair_ok[i] && seen_rows.insert(T.pmeta[i].hash).second) {
                    out.insert(out.end(), &T.prows[(size_t)i * T.n_pad], &T.prows[(size_t)i * T.n_pad] + g.n);
                    ++rows;
                }
            res.rows_written = rows;
            if (!write_npz_u8((fs::path(C.out_dir) / "seed_store.npz").string(), "cols", out, rows, g.n)) {
                res.ok = false;
                res.error = "cannot write seed_store.npz";
            }
            std::string we = "edge\tu\tv\tdistinct_1conflict_colourings_gpu\tverified_gpu_rows\tkempe_rows\n";
            for (uint32_t e = 0; e < g.m; ++e)
                we += std::to_string(e) + "\t" + std::to_string(g.eu[e]) + "\t" + std::to_string(g.ev[e]) + "\t" +
                      std::to_string(T.edge_distinct[e]) + "\t" + std::to_string(res.edge_verified_rows[e]) + "\t" +
                      std::to_string(erows[e].size() - gpu_rows_of[e]) + "\n";
            write_text((fs::path(C.out_dir) / "witnessed_edges.tsv").string(), we);
            if (C.write_pairs) {
                std::string pb = "e\tg\n";
                for (auto &pr : res.pairs)
                    pb += std::to_string(pr.first) + "\t" + std::to_string(pr.second) + "\n";
                write_text((fs::path(C.out_dir) / "pairs.tsv").string(), pb);
            }
        }
    } else if (C.write_files && C.out_dir.size()) {
        // colour rows, round-robin over walkers
        std::vector<uint8_t> out;
        uint32_t rows = 0;
        size_t maxk = 0;
        for (auto &v : keep)
            maxk = std::max(maxk, v.size());
        for (size_t r = 0; r < maxk && rows < C.max_rows; ++r)
            for (uint32_t w = 0; w < res.nwalk && rows < C.max_rows; ++w)
                if (r < keep[w].size()) {
                    out.insert(out.end(), keep[w][r].begin(), keep[w][r].end());
                    ++rows;
                }
        res.rows_written = rows;
        if (!write_npz_u8((fs::path(C.out_dir) / "colourings.npz").string(), "cols", out, rows, g.n)) {
            res.ok = false;
            res.error = "cannot write colourings.npz";
        }
        if (PS) {
            std::string fe, fd;
            for (size_t i = 0; i < PS->a.size(); ++i) {
                if (PS->bits[i] == 1)
                    fe += std::to_string(PS->a[i]) + " " + std::to_string(PS->b[i]) + "\n";
                if (PS->bits[i] == 2)
                    fd += std::to_string(PS->a[i]) + " " + std::to_string(PS->b[i]) + "\n";
            }
            write_text((fs::path(C.out_dir) / "forced_equal_candidates.txt").string(), fe);
            write_text((fs::path(C.out_dir) / "forced_different_candidates.txt").string(), fd);
        }
    }
    if (C.write_files && C.out_dir.size())
        write_text((fs::path(C.out_dir) / "progress.tsv").string(), progress);
    return res;
}

static RunResult run_search(const Graph &g, const Algo &A, const TableCfg &TC, const RunCfg &C, PairStats *PS) {
    RunResult res;
    if (!gamma_degree_ok(g, res.error)) {
        res.ok = false;
        return res;
    }
    return use_gamma16(g, A) ? run_search_t<uint16_t>(g, A, TC, C, PS) : run_search_t<uint8_t>(g, A, TC, C, PS);
}

// ------------------------------------------------------------------------------------------------------------------
// Test mode.
// ------------------------------------------------------------------------------------------------------------------
static int g_fail = 0, g_pass = 0, g_skip = 0;
static void check(bool ok, const std::string &what) {
    printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    fflush(stdout);
    if (ok)
        ++g_pass;
    else
        ++g_fail;
}
static void skip(const std::string &what) {
    printf("  [SKIP] %s\n", what.c_str());
    fflush(stdout);
    ++g_skip;
}

static Graph make_graph(uint32_t n, const std::vector<std::pair<uint32_t, uint32_t>> &es) {
    Graph g;
    g.n = n;
    std::set<std::pair<uint32_t, uint32_t>> s;
    for (auto &e : es)
        s.insert({std::min(e.first, e.second), std::max(e.first, e.second)});
    for (auto &e : s) {
        g.eu.push_back(e.first);
        g.ev.push_back(e.second);
    }
    g.build();
    return g;
}
static Graph moser_spindle() {
    // apex 0; rhombus 0-1-2-3 (triangles 012, 123); rhombus 0-4-5-6 (triangles 045, 456); tips joined by 3-6
    return make_graph(7, {{0, 1}, {0, 2}, {1, 2}, {1, 3}, {2, 3}, {0, 4}, {0, 5}, {4, 5}, {4, 6}, {5, 6}, {3, 6}});
}
static Graph random_graph(uint32_t n, double p, u64 seed) {
    std::vector<std::pair<uint32_t, uint32_t>> es;
    u64 r = seed;
    for (uint32_t u = 0; u < n; ++u)
        for (uint32_t v = u + 1; v < n; ++v) {
            r = mix64(r);
            if ((r >> 11) * (1.0 / 9007199254740992.0) < p)
                es.push_back({u, v});
        }
    return make_graph(n, es);
}
static Graph random_sparse(uint32_t n, uint32_t m, u64 seed) {
    std::set<std::pair<uint32_t, uint32_t>> s;
    u64 r = seed;
    while (s.size() < m) {
        r = mix64(r);
        uint32_t u = (uint32_t)(r % n), v = (uint32_t)((r >> 32) % n);
        if (u != v)
            s.insert({std::min(u, v), std::max(u, v)});
    }
    return make_graph(n, std::vector<std::pair<uint32_t, uint32_t>>(s.begin(), s.end()));
}
// m random edges, plus hub vertices 0..hubs-1 joined to each other vertex with probability hub_p (1 = universal). The
// hubs give high degrees and gamma counts far above 255 (about deg / k per colour).
static Graph random_with_hubs(uint32_t n, uint32_t m, uint32_t hubs, double hub_p, u64 seed) {
    std::set<std::pair<uint32_t, uint32_t>> s;
    u64 r = seed;
    while (s.size() < m) {
        r = mix64(r);
        uint32_t u = (uint32_t)(r % n), v = (uint32_t)((r >> 32) % n);
        if (u != v)
            s.insert({std::min(u, v), std::max(u, v)});
    }
    for (uint32_t h = 0; h < hubs; ++h)
        for (uint32_t v = 0; v < n; ++v) {
            r = mix64(r);
            if (v != h && (r >> 11) * (1.0 / 9007199254740992.0) < hub_p)
                s.insert({std::min(h, v), std::max(h, v)});
        }
    return make_graph(n, std::vector<std::pair<uint32_t, uint32_t>>(s.begin(), s.end()));
}

// Exhaustive enumeration of colourings up to colour permutation (restricted growth strings).
struct Exhaustive {
    std::set<uint32_t> wit_edges;
    std::set<std::pair<uint32_t, uint32_t>> pairs;
    uint64_t states12 = 0, proper = 0;
    std::vector<uint8_t> eq_seen, diff_seen; // per vertex pair (u*n+v), over proper colourings
};
static void exhaustive(const Graph &g, uint32_t k, Exhaustive &X) {
    const uint32_t n = g.n;
    std::vector<uint8_t> col(n, 0);
    X.eq_seen.assign((size_t)n * n, 0);
    X.diff_seen.assign((size_t)n * n, 0);
    std::vector<std::vector<std::pair<uint32_t, uint32_t>>> back(n); // earlier neighbours with edge ids
    for (uint32_t e = 0; e < g.m; ++e)
        back[g.ev[e]].push_back({g.eu[e], e});
    std::vector<uint32_t> conf;
    std::function<void(uint32_t, uint32_t)> rec = [&](uint32_t v, uint32_t used) {
        if (v == n) {
            if (conf.empty()) {
                ++X.proper;
                for (uint32_t a = 0; a < n; ++a)
                    for (uint32_t b = a + 1; b < n; ++b)
                        (col[a] == col[b] ? X.eq_seen : X.diff_seen)[(size_t)a * n + b] = 1;
            } else {
                ++X.states12;
                if (conf.size() == 1)
                    X.wit_edges.insert(conf[0]);
                else
                    X.pairs.insert({std::min(conf[0], conf[1]), std::max(conf[0], conf[1])});
            }
            return;
        }
        for (uint32_t c = 0; c < std::min(k, used + 1); ++c) {
            col[v] = (uint8_t)c;
            size_t before = conf.size();
            for (auto &be : back[v])
                if (col[be.first] == c)
                    conf.push_back(be.second);
            if (conf.size() <= 2)
                rec(v + 1, std::max(used, c + 1));
            conf.resize(before);
        }
    };
    rec(0, 0);
}

// Field-by-field equality of two walker states (the class keys of colours 0..k-1).
static bool ws_same(const WS &a, const WS &b, uint32_t k) {
    bool same = a.iter == b.iter && a.rec_count == b.rec_count && a.rec_xor == b.rec_xor &&
                a.tabu_moves == b.tabu_moves && a.kempe_moves == b.kempe_moves && a.kempe_size == b.kempe_size &&
                a.perturbs == b.perturbs && a.restarts == b.restarts && a.nconf == b.nconf && a.best == b.best &&
                a.minconf == b.minconf && a.itl == b.itl && a.since_restart == b.since_restart &&
                a.restart_idx == b.restart_idx && a.proper_streak == b.proper_streak && a.nl == b.nl &&
                a.target == b.target && a.target_since == b.target_since && a.target_hits == b.target_hits &&
                a.retargets == b.retargets;
    for (uint32_t c = 0; c < k; ++c)
        same = same && a.S[c] == b.S[c];
    return same;
}

// One walker's state after `launches` x `steps` iterations of the CPU reference with gamma count type GT.
struct RefState {
    WS ws;
    std::vector<uint8_t> col;
    std::vector<uint16_t> tabu;
    uint32_t gmax; // the largest gamma count of the final state
};
template <typename GT>
static RefState ref_trajectory(const Graph &g, const Algo &A, uint32_t i, uint32_t nwalk, uint32_t steps,
                               uint32_t launches, const std::vector<uint32_t> &targets) {
    RefWalkerT<GT> W;
    W.setup(g, A.k, walker_seed(A.seed, i), i, nwalk);
    for (uint32_t l = 0; l < launches; ++l)
        W.run(A, steps, i < A.target_walkers, targets, [](RefWalkerT<GT> &, u64, int) {});
    uint32_t gmax = 0;
    for (GT x : W.gam)
        gmax = std::max<uint32_t>(gmax, x);
    return RefState{W.ws, W.col, W.tabu, gmax};
}

// GPU trajectory == CPU reference trajectory, bit for bit, plus every GPU row passes the CPU re-check. The reference
// uses the GPU engine's gamma width; on the 16-bit path with a maximum degree of at most 255 the 8-bit reference must
// follow the same trajectory too (the 16-bit path then matches the 8-bit path exactly).
static void test_trajectory(const std::string &name, const Graph &g, const Algo &A, uint32_t blocks, uint32_t warps,
                            uint32_t steps, uint32_t launches, int state_mode, bool idx32) {
    GpuEngine eng;
    TableCfg tc;
    tc.dlog2 = 20;
    tc.plog2 = 18;
    tc.R = 4;
    tc.pcap = 4096;
    tc.ccap = 4096;
    std::string err;
    if (!eng.setup(g, A, tc, blocks, warps, state_mode, idx32, 0, err)) {
        // A forced shared-state case larger than this device's shared memory is a device limit (e.g. 64 KiB LDS on AMD RDNA),
        // not a defect; the same graph is also checked in global state.
        if (state_mode == 1 && err.find("bytes of shared memory, the device allows") != std::string::npos) {
            skip(name + ": shared state does not fit this device: " + err);
            return;
        }
        check(false, name + ": setup: " + err);
        return;
    }
    Tables T;
    T.n = g.n;
    T.m = g.m;
    T.k = A.k;
    T.n_pad = al16(g.n);
    T.R = eng.p.R;
    T.pcap = eng.p.pcap;
    T.ccap = eng.p.ccap;
    uint64_t colour_rows_failed = 0, colour_rows = 0;
    std::vector<uint32_t> targets; // a fixed target list (every third edge) when targeted walkers are on
    if (A.target_walkers)
        for (uint32_t e = 0; e < g.m; e += 3)
            targets.push_back(e);
    eng.set_targets(targets);
    for (uint32_t l = 0; l < launches; ++l) {
        eng.launch(steps);
        eng.sync();
        if (A.mode == MODE_COLOUR) {
            eng.fetch_colour_rows(T);
            for (uint32_t i = 0; i < T.crow_n; ++i) {
                ++colour_rows;
                if (!verify_row(g, &T.crows[(size_t)i * T.n_pad], A.k, T.cmeta[i], nullptr))
                    ++colour_rows_failed;
            }
        }
    }
    std::vector<WS> gws;
    std::vector<uint8_t> gcol, gtabu;
    eng.fetch_ws(gws);
    eng.fetch_cols(gcol);
    eng.fetch_tabu(gtabu);
    uint32_t mism = 0, errs = 0, mism8 = 0, gmax = 0;
    u64 recs = 0, kempes = 0, perturbs = 0, restarts = 0, hits = 0, retargets = 0;
    std::string first, first8;
    const bool cross8 = eng.gamma16 && g.maxdeg <= GAMMA8_MAXDEG;
    for (uint32_t i = 0; i < eng.nwalk; ++i) {
        const RefState R = eng.gamma16 ? ref_trajectory<uint16_t>(g, A, i, eng.nwalk, steps, launches, targets)
                                       : ref_trajectory<uint8_t>(g, A, i, eng.nwalk, steps, launches, targets);
        gmax = std::max(gmax, R.gmax);
        if (cross8) {
            const RefState R8 = ref_trajectory<uint8_t>(g, A, i, eng.nwalk, steps, launches, targets);
            if (!(ws_same(R.ws, R8.ws, A.k) && R.col == R8.col && R.tabu == R8.tabu)) {
                if (!mism8)
                    first8 = "walker " + std::to_string(i) + ": the 16-bit and 8-bit CPU references differ";
                ++mism8;
            }
        }
        const WS &a = gws[i];
        const WS &b = R.ws;
        bool same = ws_same(a, b, A.k);
        same = same && memcmp(&gcol[(size_t)i * eng.p.n_pad], R.col.data(), g.n) == 0;
        same = same && memcmp(&gtabu[(size_t)i * eng.p.tabu_bytes], R.tabu.data(), (size_t)g.n * A.k * 2) == 0;
        // the walker's final colouring has exactly the conflicts it claims (nconf counts H - target)
        {
            const uint8_t *fc = &gcol[(size_t)i * eng.p.n_pad];
            const int tm = (a.target != NONE && fc[g.eu[a.target]] == fc[g.ev[a.target]]) ? 1 : 0;
            const bool cf_ok = (int)cpu_conflicts(g, fc, A.k, nullptr, nullptr) == a.nconf + tm;
            if (!cf_ok && !mism)
                first = "walker " + std::to_string(i) + ": final conflict count differs from the CPU count";
            same = same && cf_ok;
        }
        if (!same) {
            if (!mism) {
                std::string f;
#define DIFF(x)                                                                                                        \
    if (a.x != b.x)                                                                                                    \
        f += std::string(" " #x "=") + std::to_string((long long)a.x) + "/" + std::to_string((long long)b.x);
                DIFF(iter)
                DIFF(rec_count) DIFF(rec_xor) DIFF(tabu_moves) DIFF(kempe_moves) DIFF(kempe_size) DIFF(perturbs)
                    DIFF(restarts) DIFF(nconf) DIFF(best) DIFF(minconf) DIFF(itl) DIFF(since_restart) DIFF(restart_idx)
                        DIFF(proper_streak) DIFF(nl) DIFF(target) DIFF(target_since) DIFF(target_hits) DIFF(retargets)
#undef DIFF
                            if (memcmp(&gcol[(size_t)i * eng.p.n_pad], R.col.data(), g.n)) f += " col";
                if (memcmp(&gtabu[(size_t)i * eng.p.tabu_bytes], R.tabu.data(), (size_t)g.n * A.k * 2))
                    f += " tabu";
                first = "walker " + std::to_string(i) + " differs (GPU/CPU):" + f;
            }
            ++mism;
        }
        errs += a.err;
        recs += a.rec_count;
        kempes += a.kempe_moves;
        perturbs += a.perturbs;
        restarts += a.restarts;
        hits += a.target_hits;
        retargets += a.retargets;
    }
    char b[1024];
    snprintf(
        b, sizeof b,
        "%s: %u walkers x %u steps (%u launches, %s state%s%s%s%s): GPU == CPU reference on %u/%u walkers; %llu recorded states, %llu Kempe moves, %llu perturbations, %llu restarts, %llu retargets, %llu target hits; %u consistency errors",
        name.c_str(), eng.nwalk, steps * launches, launches, eng.p.shared_state ? "shared" : "global",
        idx32 ? ", 32-bit indices" : "", eng.gamma16 ? ", 16-bit gamma" : "", eng.p.wide_key ? " (wide move keys)" : "",
        A.target_walkers ? ", targeted walkers" : "", eng.nwalk - mism, eng.nwalk, (unsigned long long)recs,
        (unsigned long long)kempes, (unsigned long long)perturbs, (unsigned long long)restarts,
        (unsigned long long)retargets, (unsigned long long)hits, errs);
    std::string msg = b;
    if (eng.gamma16)
        msg += "; largest final gamma count " + std::to_string(gmax);
    if (cross8)
        msg += "; 16-bit == 8-bit CPU reference on " + std::to_string(eng.nwalk - mism8) + "/" +
               std::to_string(eng.nwalk) + " walkers";
    if (mism)
        msg += " -- " + first;
    if (mism8)
        msg += " -- " + first8;
    check(mism == 0 && errs == 0 && mism8 == 0, msg);
    // rows
    u64 st[ST_N];
    eng.fetch_stats(st);
    if (A.mode == MODE_WITNESS) {
        eng.fetch_reservoir(T);
        eng.fetch_pairs(T);
        std::vector<uint32_t> pe;
        uint64_t chk = 0, fl = 0;
        verify_reservoir(g, A.k, T, T.R, pe, chk, fl, true);
        uint64_t pf = 0;
        for (uint32_t i = 0; i < std::min(T.prow_n, T.pcap); ++i)
            if (!verify_row(g, &T.prows[(size_t)i * T.n_pad], A.k, T.pmeta[i], nullptr))
                ++pf;
        snprintf(
            b, sizeof b,
            "%s: CPU re-check of GPU rows: %llu one-conflict rows, %llu failed; %u two-conflict rows, %llu failed; edge-identification errors %llu",
            name.c_str(), (unsigned long long)chk, (unsigned long long)fl, std::min(T.prow_n, T.pcap),
            (unsigned long long)pf, (unsigned long long)st[ST_EDGEERR]);
        check(fl == 0 && pf == 0 && st[ST_EDGEERR] == 0, b);
    } else {
        snprintf(b, sizeof b, "%s: CPU re-check of GPU proper colourings: %llu rows, %llu failed", name.c_str(),
                 (unsigned long long)colour_rows, (unsigned long long)colour_rows_failed);
        check(colour_rows_failed == 0, b);
    }
}

// Witness mode on a small graph against exhaustive enumeration.
static void test_exhaustive_witness(const std::string &name, const Graph &g, uint32_t k, uint32_t batches,
                                    bool require_equal, bool gamma16 = false) {
    Exhaustive X;
    exhaustive(g, k, X);
    Algo A;
    A.k = k;
    A.mode = MODE_WITNESS;
    A.rec_lo = 1;
    A.rec_hi = 2;
    A.kempe_ppm = 20000;
    A.restart_iters = 5000;
    A.seed = 7;
    A.gamma16 = gamma16;
    TableCfg tc;
    tc.dlog2 = 20;
    tc.plog2 = 16;
    tc.R = 4;
    tc.pcap = 1 << 14;
    RunCfg C;
    C.mode = MODE_WITNESS;
    C.blocks = 8;
    C.warps = 4;
    C.max_batches = batches;
    C.fixed_steps = 20000;
    C.quiet = true;
    C.write_files = false;
    C.report = 0;
    C.power_every = 0;
    RunResult r = run_search(g, A, tc, C, nullptr);
    if (!r.ok) {
        check(false, name + ": " + r.error);
        return;
    }
    std::set<uint32_t> gw;
    for (uint32_t e = 0; e < g.m; ++e)
        if (r.edge_verified_rows[e])
            gw.insert(e);
    bool sub_e = std::includes(X.wit_edges.begin(), X.wit_edges.end(), gw.begin(), gw.end());
    bool sub_p = std::includes(X.pairs.begin(), X.pairs.end(), r.pairs.begin(), r.pairs.end());
    bool sub_d = r.stat[ST_NEW] <= X.states12;
    char b[512];
    snprintf(
        b, sizeof b,
        "%s (k=%u): witnessed edges GPU %zu / exhaustive %zu; conflict pairs %zu / %zu; distinct 1-2-conflict colourings %llu / %llu; rows checked %llu, failed %llu",
        name.c_str(), k, gw.size(), X.wit_edges.size(), r.pairs.size(), X.pairs.size(),
        (unsigned long long)r.stat[ST_NEW], (unsigned long long)X.states12, (unsigned long long)r.rows_checked,
        (unsigned long long)r.rows_failed);
    bool eq = gw.size() == X.wit_edges.size() && r.pairs.size() == X.pairs.size() && r.stat[ST_NEW] == X.states12;
    check(sub_e && sub_p && sub_d && r.rows_failed == 0 && (!require_equal || eq),
          std::string(b) + (eq ? " (complete)" : " (subset)"));
}

// Colour mode on a small graph against exhaustive enumeration of the pair relations.
static void test_exhaustive_colour(const std::string &name, const Graph &g, uint32_t k, uint32_t batches,
                                   bool gamma16 = false) {
    Exhaustive X;
    exhaustive(g, k, X);
    Algo A;
    A.k = k;
    A.mode = MODE_COLOUR;
    A.rec_lo = 0;
    A.rec_hi = 0;
    A.kempe_proper = 3;
    A.perturb_n = std::max(1u, g.n / 3);
    A.restart_iters = 3000;
    A.seed = 11;
    A.gamma16 = gamma16;
    TableCfg tc;
    tc.dlog2 = 20;
    tc.ccap = 1 << 14;
    RunCfg C;
    C.mode = MODE_COLOUR;
    C.blocks = 8;
    C.warps = 4;
    C.max_batches = batches;
    C.fixed_steps = 20000;
    C.quiet = true;
    C.write_files = false;
    C.report = 0;
    C.power_every = 0;
    PairStats P;
    for (uint32_t a = 0; a < g.n; ++a)
        for (uint32_t b = a + 1; b < g.n; ++b) {
            P.a.push_back(a);
            P.b.push_back(b);
            P.dist.push_back(0);
        }
    P.finalize();
    RunResult r = run_search(g, A, tc, C, &P);
    if (!r.ok) {
        check(false, name + ": " + r.error);
        return;
    }
    uint32_t fe_x = 0, fd_x = 0, fe_g = 0, fd_g = 0, wrong = 0;
    for (size_t i = 0; i < P.a.size(); ++i) {
        size_t key = (size_t)P.a[i] * g.n + P.b[i];
        bool xe = X.proper && !X.diff_seen[key], xd = X.proper && !X.eq_seen[key];
        bool ge = P.bits[i] == 1, gd = P.bits[i] == 2;
        fe_x += xe;
        fd_x += xd;
        fe_g += ge;
        fd_g += gd;
        // soundness: the GPU may only see relations that some proper colouring realises
        if ((P.bits[i] & 1) && !X.eq_seen[key])
            ++wrong;
        if ((P.bits[i] & 2) && !X.diff_seen[key])
            ++wrong;
    }
    bool eq = X.proper == 0 ? r.colourings_verified == 0 : (fe_x == fe_g && fd_x == fd_g);
    char b[512];
    snprintf(
        b, sizeof b,
        "%s (k=%u): %llu proper colourings (up to permutation) exist, GPU found %llu distinct (%llu CPU-verified rows, %llu failed); forced-equal candidates GPU %u / exact %u; forced-different GPU %u / exact %u; impossible relations seen %u",
        name.c_str(), k, (unsigned long long)X.proper, (unsigned long long)r.stat[ST_NEW],
        (unsigned long long)r.colourings_verified, (unsigned long long)r.colourings_failed, fe_g, fe_x, fd_g, fd_x,
        wrong);
    check(eq && wrong == 0 && r.colourings_failed == 0 && r.stat[ST_NEW] <= X.proper, b);
}

static int run_tests(const Opts &o) {
    printf("gpu_colour test: GPU kernel against the CPU reference, and every GPU row against a CPU re-check\n");
    int dev = 0;
    if (cudaGetDeviceCount(&dev) != cudaSuccess || dev == 0) {
        printf("no CUDA device\n");
        return 2;
    }
    // 1. hash invariance under colour permutations
    {
        Graph g = random_sparse(300, 1200, 99);
        std::vector<uint8_t> row(g.n);
        u64 r = 5;
        bool ok = true;
        for (int t = 0; t < 50; ++t) {
            for (auto &c : row) {
                r = mix64(r);
                c = (uint8_t)(r % 5);
            }
            uint8_t perm[5] = {3, 0, 4, 1, 2};
            std::vector<uint8_t> pr(g.n);
            for (uint32_t v = 0; v < g.n; ++v)
                pr[v] = perm[row[v]];
            ok = ok && cpu_hash(row.data(), g.n, 5) == cpu_hash(pr.data(), g.n, 5);
            pr[t % g.n] = (uint8_t)((pr[t % g.n] + 1) % 5);
            ok = ok && cpu_hash(row.data(), g.n, 5) != cpu_hash(pr.data(), g.n, 5);
        }
        check(
            ok,
            "colouring hash is invariant under colour permutations and changes with the partition (50 random 5-colourings)");
    }
    // 1b. move keys and greedy start keys order correctly over the whole range of each gamma width
    {
        bool ok = true;
        for (int d = -2048; d < 2047 && ok; ++d)
            ok = move_key(d, 0xFFFFF, 0xFFFFFF, 0xFF) < move_key(d + 1, 0, 0, 0);
        for (int d = -65535; d < 65535 && ok; ++d)
            ok = move_key_wide(d, 0xFFFFF, 0xFFFFFF, 0xFF) < move_key_wide(d + 1, 0, 0, 0);
        for (int d = -2048; d <= 2047 && ok; ++d)
            ok = move_key_t<uint16_t>(false, d, 0x9ABCD, 1234567, 5) == move_key(d, 0x9ABCD, 1234567, 5) &&
                 move_key_t<uint8_t>(true, d, 0x9ABCD, 1234567, 5) == move_key(d, 0x9ABCD, 1234567, 5);
        const u64 kw = move_key_wide(-65535, 0xFFFFF, 0xABCDEF, 13);
        ok = ok && ((kw >> 8) & 0xFFFFFF) == 0xABCDEF && (kw & 0xFF) == 13;
        ok = ok &&
             move_key_wide(7, 0x00020, 0xFFFFFF, 15) < move_key_wide(7, 0x00040, 0, 0); // random bits before (v, c)
        for (uint32_t c = 0; c < 65535 && ok; ++c)
            ok = init_key_t<uint16_t>(c, 99, 7, 15) < init_key_t<uint16_t>(c + 1, 99, 7, 0);
        for (uint32_t c = 0; c < 256 && ok; ++c)
            ok = init_key_t<uint16_t>(c, 99, 7, 3) == (u64)init_key(c, 99, 7, 3) &&
                 init_key_t<uint8_t>(c, 99, 7, 3) == init_key(c, 99, 7, 3);
        check(
            ok,
            "move keys order deltas over [-2048, 2047] (narrow) and [-65535, 65535] (wide) and decode (v, c); greedy start keys order counts up to 65535; the 16-bit path's narrow and start keys equal the 8-bit ones");
    }
    Graph spindle = moser_spindle();
    Graph sp_e = spindle; // minus the tip edge 3-6
    {
        std::vector<std::pair<uint32_t, uint32_t>> es;
        for (uint32_t e = 0; e < spindle.m; ++e)
            if (!(spindle.eu[e] == 3 && spindle.ev[e] == 6))
                es.push_back({spindle.eu[e], spindle.ev[e]});
        sp_e = make_graph(7, es);
    }
    printf("Moser spindle (7 vertices, %u edges):\n", spindle.m);
    {
        Algo A;
        A.k = 3;
        A.mode = MODE_WITNESS;
        A.kempe_ppm = 50000;
        A.restart_iters = 3000;
        A.seed = 3;
        test_trajectory("spindle witness k=3", spindle, A, 4, 4, 9000, 5, 0, false);
        Algo At = A;
        At.target_walkers = 8;
        At.target_budget = 700;
        test_trajectory("spindle witness k=3", spindle, At, 4, 4, 9000, 5, 0, false);
        test_exhaustive_witness("spindle witness", spindle, 3, 4, true);
        Algo B;
        B.k = 3;
        B.mode = MODE_COLOUR;
        B.rec_lo = 0;
        B.rec_hi = 0;
        B.kempe_proper = 3;
        B.perturb_n = 2;
        B.restart_iters = 2500;
        B.seed = 4;
        test_trajectory("spindle-minus-tip-edge colour k=3", sp_e, B, 4, 4, 9000, 5, 0, false);
        test_exhaustive_colour("spindle-minus-tip-edge colour", sp_e, 3, 4);
        test_exhaustive_colour("spindle colour (4-chromatic, no 3-colouring)", spindle, 3, 2);
        test_exhaustive_colour("spindle colour", spindle, 4, 4);
    }
    printf("Random graphs:\n");
    for (int t = 0; t < 3; ++t) {
        Graph g3 = random_graph(13, 0.33, 100 + t), g4 = random_graph(11, 0.55, 200 + t);
        test_exhaustive_witness("G(13,0.33) #" + std::to_string(t), g3, 3, 4, false);
        test_exhaustive_colour("G(13,0.33) #" + std::to_string(t), g3, 3, 4);
        test_exhaustive_witness("G(11,0.55) #" + std::to_string(t), g4, 4, 4, false);
        test_exhaustive_colour("G(11,0.55) #" + std::to_string(t), g4, 4, 4);
    }
    {
        Graph g = random_sparse(300, 1300, 77);
        Algo A;
        A.k = 4;
        A.mode = MODE_WITNESS;
        A.kempe_ppm = 5000;
        A.restart_iters = 20000;
        A.seed = 5;
        test_trajectory("random n=300 m=1300 witness k=4", g, A, 8, 4, 12000, 4, 0, false);
        test_trajectory("random n=300 m=1300 witness k=4", g, A, 8, 4, 12000, 4, 2, false);
        test_trajectory("random n=300 m=1300 witness k=4", g, A, 4, 4, 12000, 4, 1, true);
        Algo B;
        B.k = 5;
        B.mode = MODE_COLOUR;
        B.rec_lo = 0;
        B.rec_hi = 0;
        B.kempe_proper = 4;
        B.perturb_n = 15;
        B.seed = 6;
        test_trajectory("random n=300 m=1300 colour k=5", g, B, 8, 4, 12000, 4, 0, false);
        Algo C6 = B;
        C6.k = 6;
        test_trajectory("random n=300 m=1300 colour k=6 (gamma stride 8)", g, C6, 4, 4, 8000, 3, 0, false);
    }
    // 16-bit gamma counts. (a) The tests above forced onto the 16-bit path: GPU == 16-bit CPU reference, and (maximum
    // degree <= 255) == 8-bit CPU reference, i.e. the 16-bit path follows the 8-bit path's trajectories exactly.
    printf("16-bit gamma, forced on small graphs:\n");
    {
        Algo A;
        A.k = 3;
        A.mode = MODE_WITNESS;
        A.kempe_ppm = 50000;
        A.restart_iters = 3000;
        A.seed = 3;
        A.gamma16 = true;
        test_trajectory("spindle witness k=3", spindle, A, 4, 4, 9000, 5, 0, false);
        Algo At = A;
        At.target_walkers = 8;
        At.target_budget = 700;
        test_trajectory("spindle witness k=3", spindle, At, 4, 4, 9000, 5, 0, false);
        test_exhaustive_witness("spindle witness (16-bit gamma)", spindle, 3, 4, true, true);
        Algo B;
        B.k = 3;
        B.mode = MODE_COLOUR;
        B.rec_lo = 0;
        B.rec_hi = 0;
        B.kempe_proper = 3;
        B.perturb_n = 2;
        B.restart_iters = 2500;
        B.seed = 4;
        B.gamma16 = true;
        test_trajectory("spindle-minus-tip-edge colour k=3", sp_e, B, 4, 4, 9000, 5, 0, false);
        test_exhaustive_colour("spindle-minus-tip-edge colour (16-bit gamma)", sp_e, 3, 4, true);
        Graph g = random_sparse(300, 1300, 77);
        Algo W;
        W.k = 4;
        W.mode = MODE_WITNESS;
        W.kempe_ppm = 5000;
        W.restart_iters = 20000;
        W.seed = 5;
        W.gamma16 = true;
        test_trajectory("random n=300 m=1300 witness k=4", g, W, 8, 4, 12000, 4, 0, false);
        test_trajectory("random n=300 m=1300 witness k=4", g, W, 8, 4, 12000, 4, 2, false);
        test_trajectory("random n=300 m=1300 witness k=4", g, W, 4, 4, 12000, 4, 1, true);
        Algo C5;
        C5.k = 5;
        C5.mode = MODE_COLOUR;
        C5.rec_lo = 0;
        C5.rec_hi = 0;
        C5.kempe_proper = 4;
        C5.perturb_n = 15;
        C5.seed = 6;
        C5.gamma16 = true;
        test_trajectory("random n=300 m=1300 colour k=5 (gamma stride 6)", g, C5, 8, 4, 12000, 4, 0, false);
        Algo C6 = C5;
        C6.k = 6;
        test_trajectory("random n=300 m=1300 colour k=6 (gamma stride 6)", g, C6, 4, 4, 8000, 3, 2, false);
    }
    // (b) Maximum degree above 255: 3000 vertices, 450,000 random edges (mean degree 300) plus 4 hubs joined to half of the
    // vertices (degree ~1700, so gamma counts far above 255). Restarts, frequent Kempe interchanges (packed 16-bit
    // atomics), shared and global state. (c) Above 2047 (wide move keys): 150,000 random edges plus 2 universal vertices.
    {
        Graph g = random_with_hubs(3000, 450000, 4, 0.5, 4242);
        printf("16-bit gamma, random graph with hubs (%u vertices, %u edges, max degree %u):\n", g.n, g.m, g.maxdeg);
        Algo C5;
        C5.k = 5;
        C5.mode = MODE_COLOUR;
        C5.rec_lo = 0;
        C5.rec_hi = 0;
        C5.kempe_proper = 4;
        C5.perturb_n = 60;
        C5.kempe_ppm = 20000;
        C5.restart_iters = 2000;
        C5.seed = 31;
        test_trajectory("hubs n=3000 colour k=5", g, C5, 4, 1, 1500, 3, 1, false);
        test_trajectory("hubs n=3000 colour k=5", g, C5, 2, 2, 1500, 3, 2, false);
        Algo C6 = C5;
        C6.k = 6;
        C6.seed = 32;
        test_trajectory("hubs n=3000 colour k=6", g, C6, 4, 1, 1500, 3, 1, false);
        test_trajectory("hubs n=3000 colour k=6", g, C6, 2, 2, 1500, 3, 2, false);
        Algo W5;
        W5.k = 5;
        W5.mode = MODE_WITNESS;
        W5.kempe_ppm = 20000;
        W5.restart_iters = 2000;
        W5.seed = 33;
        W5.target_walkers = 2;
        W5.target_budget = 700;
        test_trajectory("hubs n=3000 witness k=5", g, W5, 2, 2, 1500, 3, 2, true);
    }
    {
        Graph g = random_with_hubs(3000, 150000, 2, 1.0, 4343);
        printf("16-bit gamma, random graph with universal vertices (%u vertices, %u edges, max degree %u):\n", g.n, g.m,
               g.maxdeg);
        Algo C5;
        C5.k = 5;
        C5.mode = MODE_COLOUR;
        C5.rec_lo = 0;
        C5.rec_hi = 0;
        C5.kempe_proper = 4;
        C5.perturb_n = 60;
        C5.kempe_ppm = 20000;
        C5.restart_iters = 2000;
        C5.seed = 34;
        test_trajectory("universal n=3000 colour k=5", g, C5, 4, 1, 1500, 3, 1, false);
        test_trajectory("universal n=3000 colour k=5", g, C5, 2, 2, 1500, 3, 2, false);
    }
    const std::string example_path = o.str("example", o.str("r035", ""));
    Graph H;
    std::string err;
    if (read_graph(example_path, 0, H, err)) {
        printf("Example (%s: %u vertices, %u edges):\n", example_path.c_str(), H.n, H.m);
        Algo A;
        A.k = 4;
        A.mode = MODE_WITNESS;
        A.kempe_ppm = 2000;
        A.restart_iters = 30000;
        A.seed = 9;
        test_trajectory("Example witness k=4", H, A, 8, 4, 15000, 4, 0, false);
        test_trajectory("Example witness k=4", H, A, 8, 4, 15000, 4, 2, false);
        Algo At = A;
        At.target_walkers = 20;
        At.target_budget = 6000;
        test_trajectory("Example witness k=4", H, At, 8, 4, 15000, 4, 0, false);
        test_trajectory("Example witness k=4", H, At, 8, 4, 15000, 4, 2, false);
        {
            // start colourings (5 random rows, cycled on restarts), and the npz writer/reader round trip
            Algo Ai = A;
            Ai.restart_iters = 7000;
            Ai.init_nrows = 5;
            Ai.init_perturb = 20;
            Ai.init_walkers = 20;
            u64 r = 77;
            for (uint32_t i = 0; i < 5 * H.n; ++i) {
                r = mix64(r);
                Ai.init_col.push_back((uint8_t)(r % 4));
            }
            const std::string tmp = (fs::temp_directory_path() / "gpu_colour_test_rows.npz").string();
            std::vector<uint8_t> back;
            size_t rr = 0, cc = 0;
            std::string e2;
            bool rt = write_npz_u8(tmp, "cols", Ai.init_col, 5, H.n) && read_npz_u8(tmp, "cols", back, rr, cc, e2) &&
                      rr == 5 && cc == H.n && back == Ai.init_col;
            check(rt, "npz writer/reader round trip (5 x " + std::to_string(H.n) + " uint8)" +
                          (e2.empty() ? "" : ": " + e2));
            test_trajectory("Example witness k=4 from 5 start rows", H, Ai, 8, 4, 15000, 4, 0, false);
        }
        // the 16-bit gamma path forced (GPU == 16-bit CPU reference == 8-bit CPU reference)
        Algo A16 = A;
        A16.gamma16 = true;
        test_trajectory("Example witness k=4", H, A16, 8, 4, 15000, 4, 0, false);
        test_trajectory("Example witness k=4", H, A16, 8, 4, 15000, 4, 2, true);
        Algo At16 = At;
        At16.gamma16 = true;
        test_trajectory("Example witness k=4", H, At16, 8, 4, 15000, 4, 2, false);
        // a short production-style run (half the walkers targeted): every row the GPU stored is re-checked
        Algo P;
        P.k = 4;
        P.mode = MODE_WITNESS;
        P.seed = 21;
        P.target_walkers = 128;
        P.target_budget = 50000;
        TableCfg tc;
        RunCfg C;
        C.mode = MODE_WITNESS;
        C.blocks = 32;
        C.warps = 8;
        C.seconds = 5;
        C.quiet = true;
        C.write_files = false;
        C.report = 0;
        C.power_every = 0;
        RunResult r = run_search(H, P, tc, C, nullptr);
        char b[512];
        snprintf(
            b, sizeof b,
            "Example 5 s witness run: %u witnessed edges (GPU), %u with a CPU-verified row; %llu rows re-checked, %llu failed; %llu distinct colourings, %zu pairs, %llu edge-identification errors",
            r.witnessed_gpu, r.witnessed_cpu, (unsigned long long)r.rows_checked, (unsigned long long)r.rows_failed,
            (unsigned long long)r.stat[ST_NEW], r.pairs.size(), (unsigned long long)r.stat[ST_EDGEERR]);
        check(r.ok && r.rows_failed == 0 && r.witnessed_gpu == r.witnessed_cpu && r.stat[ST_EDGEERR] == 0 &&
                  r.best_conf >= 1,
              b);
    } else {
        printf("Example skipped (%s)\n", err.c_str());
    }
    std::string big = o.str("big", "");
    if (big.size()) {
        Graph B;
        if (read_graph(big, 0, B, err)) {
            uint32_t bk = (uint32_t)o.u("big-k", 5);
            printf("Large graph (%s: %u vertices, %u edges, max degree %u), k=%u:\n", big.c_str(), B.n, B.m, B.maxdeg,
                   bk);
            Algo A;
            A.k = bk;
            A.mode = MODE_COLOUR;
            A.rec_lo = 0;
            A.rec_hi = 0;
            A.kempe_proper = 4;
            A.perturb_n = std::max(1u, B.n / 50);
            A.kempe_ppm = 200;
            A.seed = 13;
            A.gamma16 = o.u("gamma16", 0) != 0;
            test_trajectory("large colour", B, A, 4, 4, 4000, 3, 0, false);
        } else {
            printf("large graph skipped (%s)\n", err.c_str());
        }
    }
    printf("test summary: %d passed, %d failed, %d skipped (device limits)\n", g_pass, g_fail, g_skip);
    return g_fail ? 1 : 0;
}

// ------------------------------------------------------------------------------------------------------------------
// main
// ------------------------------------------------------------------------------------------------------------------
static const char *USAGE =
    "gpu_colour: GPU colouring engine (UNTRUSTED SCREENING; every colouring is re-checked on the CPU)\n"
    "  gpu_colour witness <H.edges> <out_dir> [--k=4] [--seconds=60] [options]\n"
    "  gpu_colour colour  <G.edges> <out_dir> [--k=5] [--pairs=<file> | --all-pairs-within=<d>] [--seconds=60] [options]\n"
    "  gpu_colour test    [--example=<edges>] [--big=<edges> --big-k=5 [--gamma16]]\n"
    "options: --blocks=32 --warps=8 --duty=0.5 --batch-ms=50 --seed=1 --tl-alpha=0.6 --tl-rand=10 --kempe=0\n"
    "         --restart=200000 --target=0 --target-budget=50000 (witness: fraction of walkers searching H - t for\n"
    "         unwitnessed edges t) --kempe-proper=4 --perturb=0.05 --init=<file> --init-rows=<npz with cols> --init-max-rows=1048576\n"
    "         --init-frac=<fraction> --init-perturb=0 --kempe-post=0 (witness: seconds of CPU Kempe moves) --max-rows=20000\n"
    "         --rows-per-edge=16 --pair-rows=1048576 --colour-buf=16384 --hash-log2=25 --pair-hash-log2=23\n"
    "         --report=10 --checkpoints=10,60,300 --power-every=2 --affinity=0 --device=0 --state=auto|shared|global\n"
    "         --n=<vertices> --cpu (CPU reference backend) --cpu-walkers=16\n"
    "         --gamma16 (16-bit gamma counts; chosen automatically when the maximum degree exceeds 255, limit 65535)\n";

int main(int argc, char **argv) {
    std::vector<std::string> pos;
    Opts o;
    static const std::set<std::string> known = {
        "affinity", "all-pairs-within", "batch-ms", "big", "big-k", "blocks", "checkpoints", "colour-buf",
        "cpu", "cpu-walkers", "device", "duty", "example", "gamma16", "hash-log2", "init", "init-frac",
        "init-max-rows", "init-perturb", "init-rows", "k", "kempe", "kempe-post", "kempe-proper", "max-rows",
        "n", "pair-hash-log2", "pair-rows", "pairs", "perturb", "power-every", "r035", "report", "restart",
        "rows-per-edge", "seconds", "seed", "state", "target", "target-budget", "tl-alpha", "tl-rand", "warps"
    };
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--help" || a == "-h") {
            fputs(USAGE, stdout);
            return 0;
        }
        if (a.rfind("--", 0) == 0) {
            const size_t eq = a.find('=');
            const std::string key = a.substr(2, eq == std::string::npos ? eq : eq - 2);
            const bool flag = key == "cpu" || key == "gamma16";
            if (!known.count(key) || (!flag && eq == std::string::npos)
                || (key == "cpu" && eq != std::string::npos)) {
                fprintf(stderr, "error: unknown option or missing value: %s\n", a.c_str());
                return 2;
            }
            o.kv[key] = eq == std::string::npos ? "1" : a.substr(eq + 1);
        } else {
            pos.push_back(a);
        }
    }
    if ((o.has("init") && o.has("init-rows")) || (o.has("pairs") && o.has("all-pairs-within"))) {
        fprintf(stderr, "error: choose one source for initial rows and one for pairs\n");
        return 2;
    }
    const std::string state = o.str("state", "auto");
    if (state != "shared" && state != "global" && state != "auto") {
        fprintf(stderr, "error: --state must be shared, global or auto\n");
        return 2;
    }
    if (o.u("device", 0) > INT_MAX || !o.u("blocks", 32) || o.u("blocks", 32) > UINT32_MAX / 8
        || o.u("warps", 8) < 1 || o.u("warps", 8) > 8 || o.num("tl-alpha", 0.6) > INT_MAX / 1000.0) {
        fprintf(stderr, "error: invalid device, block count, warp count or tabu coefficient\n");
        return 2;
    }
    for (const char *key : {"init-perturb", "perturb", "init-frac", "kempe", "target", "duty"}) {
        if (o.num(key, 0) > 1.0) {
            fprintf(stderr, "error: --%s must be in [0,1]\n", key);
            return 2;
        }
    }
    set_affinity(o.u("affinity", 0));
    if (pos.empty()) {
        fputs(USAGE, stderr);
        return 2;
    }
    if (pos[0] == "test") {
        CK(cudaSetDevice((int)o.u("device", 0)));
        CK(cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync));
        return run_tests(o);
    }
    if ((pos[0] != "witness" && pos[0] != "colour" && pos[0] != "color") || pos.size() != 3) {
        fputs(USAGE, stderr);
        return 2;
    }
    const bool wit = pos[0] == "witness";
    Graph g;
    std::string err;
    if (!read_graph(pos[1], (uint32_t)o.u("n", 0), g, err)) {
        fprintf(stderr, "error: %s\n", err.c_str());
        return 2;
    }
    if (!gamma_degree_ok(g, err)) {
        fprintf(stderr, "error: %s\n", err.c_str());
        return 2;
    }
    Algo A;
    A.gamma16 = o.u("gamma16", 0) != 0; // forced; use_gamma16 also selects it when the maximum degree exceeds 255
    A.k = (uint32_t)o.u("k", wit ? 4 : 5);
    if (A.k < 2 || A.k > KMAX) {
        fprintf(stderr, "error: k must be in 2..%d\n", KMAX);
        return 2;
    }
    A.mode = wit ? MODE_WITNESS : MODE_COLOUR;
    A.rec_lo = wit ? 1 : 0;
    A.rec_hi = wit ? 2 : 0;
    A.tl_alpha_milli = (uint32_t)std::lround(o.num("tl-alpha", 0.6) * 1000);
    A.tl_rand = std::max<uint32_t>(1, (uint32_t)o.u("tl-rand", 10));
    A.kempe_ppm = (uint32_t)std::lround(std::min(1.0, std::max(0.0, o.num("kempe", 0.0))) * 1e6);
    A.kempe_proper = (uint32_t)o.u("kempe-proper", 4);
    A.perturb_n = std::max<uint32_t>(1, (uint32_t)std::lround(o.num("perturb", 0.05) * g.n));
    A.restart_iters = (uint32_t)o.u("restart", 200000);
    A.seed = o.u("seed", 1);
    const double target_frac = std::min(1.0, std::max(0.0, o.num("target", 0.0)));
    A.target_budget = std::max<uint32_t>(1, (uint32_t)o.u("target-budget", 50000));
    if (o.has("init")) {
        std::ifstream f(o.str("init", ""));
        if (!f) {
            fprintf(stderr, "error: cannot open --init file\n");
            return 2;
        }
        std::string token;
        while (f >> token) {
            uint64_t value = 0;
            if (!fab_cli::unsigned_integer(token.c_str(), value) || value >= A.k || A.init_col.size() >= g.n) {
                fprintf(stderr, "error: --init needs one valid colour per vertex\n");
                return 2;
            }
            A.init_col.push_back(static_cast<uint8_t>(value));
        }
        if (f.bad() || A.init_col.size() != g.n) {
            fprintf(stderr, "error: --init has %zu colours, the graph has %u vertices\n", A.init_col.size(), g.n);
            return 2;
        }
        A.init_nrows = 1;
    } else if (o.has("init-rows")) {
        size_t rows = 0, cols = 0;
        if (!read_npz_u8(o.str("init-rows", ""), "cols", A.init_col, rows, cols, err)) {
            fprintf(stderr, "error: --init-rows: %s\n", err.c_str());
            return 2;
        }
        if (cols != g.n || rows == 0) {
            fprintf(stderr, "error: --init-rows has %zu x %zu colours, the graph has %u vertices\n", rows, cols, g.n);
            return 2;
        }
        for (auto c : A.init_col)
            if (c >= A.k) {
                fprintf(stderr, "error: --init-rows colour out of range for k=%u\n", A.k);
                return 2;
            }
        const size_t maxr = std::max<u64>(1, o.u("init-max-rows", 1u << 20));
        if (rows > maxr) {
            rows = maxr;
            A.init_col.resize(rows * cols);
        }
        A.init_nrows = (uint32_t)rows;
        printf("start colourings: %zu rows from %s\n", rows, o.str("init-rows", "").c_str());
    }
    if (A.init_nrows)
        A.init_perturb = (uint32_t)std::lround(o.num("init-perturb", 0.0) * g.n);
    // mixed starts: a fraction of the walkers start from the given rows, the rest from randomised greedy colourings
    const double init_frac = std::min(1.0, std::max(0.0, o.num("init-frac", o.has("init-rows") ? 0.5 : 1.0)));
    const uint32_t req_walkers =
        o.has("cpu") ? std::max<uint32_t>(1, (uint32_t)o.u("cpu-walkers", 16))
                     : (uint32_t)o.u("blocks", 32) * std::min(8u, std::max(1u, (uint32_t)o.u("warps", 8)));
    if (A.init_nrows)
        A.init_walkers = (uint32_t)std::lround(init_frac * req_walkers);
    TableCfg tc;
    tc.R = std::max<uint32_t>(1, (uint32_t)o.u("rows-per-edge", 16));
    tc.pcap = (uint32_t)o.u("pair-rows", 1u << 20);
    tc.ccap = std::max<uint32_t>(16, (uint32_t)o.u("colour-buf", 16384));
    tc.dlog2 = std::min<uint32_t>(30, std::max<uint32_t>(10, (uint32_t)o.u("hash-log2", 25)));
    tc.plog2 = std::min<uint32_t>(28, std::max<uint32_t>(10, (uint32_t)o.u("pair-hash-log2", 23)));
    RunCfg C;
    C.mode = A.mode;
    C.seconds = o.num("seconds", 60);
    C.duty = std::min(1.0, std::max(0.05, o.num("duty", 0.5)));
    C.batch_ms = std::max(2.0, o.num("batch-ms", 50));
    C.report = o.num("report", 10);
    C.power_every = o.num("power-every", 2);
    C.blocks = (uint32_t)o.u("blocks", 32);
    C.warps = (uint32_t)o.u("warps", 8);
    C.cpu = o.has("cpu");
    C.cpu_walkers = std::max<uint32_t>(1, (uint32_t)o.u("cpu-walkers", 16));
    C.device = (int)o.u("device", 0);
    C.max_rows = (uint32_t)o.u("max-rows", 20000);
    C.rows_per_edge = tc.R;
    C.kempe_seconds = wit ? std::max(0.0, o.num("kempe-post", 0)) : 0;
    C.out_dir = pos[2];
    C.state_mode = state == "shared" ? 1 : (state == "global" ? 2 : 0);
    // walkers 0..target_walkers-1 are targeted; the GPU walker count is blocks x warps (warps may shrink to fit shared
    // memory, so the fraction is applied to the requested count and clamped by the kernel's own walker count)
    A.target_walkers = wit ? (uint32_t)std::lround(
                                 target_frac * (C.cpu ? C.cpu_walkers : C.blocks * std::min(8u, std::max(1u, C.warps))))
                           : 0;
    {
        std::stringstream ss(o.str("checkpoints", wit ? "10,60,300" : ""));
        std::string t;
        while (std::getline(ss, t, ',')) {
            double seconds = 0;
            if (!fab_cli::nonnegative_real(t.c_str(), seconds)) {
                fprintf(stderr, "error: invalid checkpoint time\n");
                return 2;
            }
            C.checkpoints.push_back(seconds);
        }
        std::sort(C.checkpoints.begin(), C.checkpoints.end());
    }
    std::error_code ec;
    fs::create_directories(C.out_dir, ec);
    if (!fs::is_directory(C.out_dir)) {
        fprintf(stderr, "error: cannot create %s\n", C.out_dir.c_str());
        return 2;
    }
    PairStats P;
    PairStats *PS = nullptr;
    if (!wit) {
        if (o.has("pairs")) {
            if (!load_pairs(o.str("pairs", ""), g, P, err)) {
                fprintf(stderr, "error: %s\n", err.c_str());
                return 2;
            }
            PS = &P;
        } else if (o.has("all-pairs-within")) {
            pairs_within(g, (uint32_t)o.u("all-pairs-within", 2), P);
            PS = &P;
        }
        if (PS)
            PS->finalize();
    }
    if (!C.cpu) {
        CK(cudaSetDevice(C.device));
        CK(cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync));
    }
    printf("gpu_colour %s: %s: %u vertices, %u edges, max degree %u, k=%u; %.0f s; UNTRUSTED SCREENING\n",
           wit ? "witness" : "colour", g.path.c_str(), g.n, g.m, g.maxdeg, A.k, C.seconds);
    if (PS)
        printf("pairs tracked: %zu\n", PS->a.size());
    fflush(stdout);
    RunResult r = run_search(g, A, tc, C, PS);
    if (!r.ok) {
        fprintf(stderr, "error: %s\n", r.error.c_str());
        return 3;
    }
    // summary
    std::ostringstream js;
    js << "{\n  \"tool\": \"gpu_colour\",\n  \"status\": \"UNTRUSTED SCREENING (rows re-checked on the CPU)\",\n";
    js << "  \"mode\": \"" << (wit ? "witness" : "colour") << "\",\n  \"graph\": \"";
    for (char c : g.path)
        js << (c == '\\' ? std::string("\\\\") : std::string(1, c));
    js << "\",\n  \"n\": " << g.n << ",\n  \"m\": " << g.m << ",\n  \"k\": " << A.k << ",\n";
    js << "  \"max_degree\": " << g.maxdeg << ",\n  \"gamma_bits\": " << (use_gamma16(g, A) ? 16 : 8) << ",\n";
    js << "  \"engine\": \"" << r.engine_info << "\",\n  \"walkers\": " << r.nwalk << ",\n";
    js << "  \"elapsed_s\": " << r.elapsed << ",\n  \"busy_s\": " << r.gpu_busy << ",\n  \"duty\": " << C.duty << ",\n";
    js << "  \"iterations\": " << r.iters << ",\n  \"iterations_per_s\": " << (r.iters / r.elapsed) << ",\n";
    js << "  \"recorded_states\": " << r.stat[ST_RECORDS] << ",\n  \"distinct_colourings\": " << r.stat[ST_NEW]
       << ",\n  \"distinct_set_saturated\": " << (r.stat[ST_DFULL] ? "true" : "false")
       << ",\n  \"distinct_colourings_hll\": " << (u64)r.hll << ",\n  \"distinct_per_s\": "
       << ((r.stat[ST_DFULL] || r.stat[ST_NEW] > 0.69 * (double)(1ULL << tc.dlog2) ? r.hll : (double)r.stat[ST_NEW]) /
           r.elapsed)
       << ",\n";
    js << "  \"min_conflicts_reached\": " << r.best_conf << ",\n";
    js << "  \"power_w_idle_before\": " << r.power_idle << ",\n  \"power_w_mean\": " << r.power_mean
       << ",\n  \"power_w_max\": " << r.power_max << ",\n  \"gpu_util_mean\": " << r.util_mean
       << ",\n  \"power_samples\": " << r.power_samples << ",\n";
    if (wit) {
        js << "  \"witnessed_edges_gpu\": " << r.witnessed_gpu
           << ",\n  \"witnessed_edges_cpu_verified\": " << r.witnessed_cpu << ",\n";
        js << "  \"conflict_pairs\": " << r.pairs.size() << ",\n  \"pair_rows_cpu_verified\": " << r.pair_rows_verified
           << ",\n";
        js << "  \"kempe_post_s\": " << C.kempe_seconds
           << ",\n  \"witnessed_edges_after_kempe\": " << r.witnessed_after_kempe
           << ",\n  \"kempe_new_edges_repair\": " << r.kempe_new_repair
           << ",\n  \"kempe_new_edges_transfer\": " << r.kempe_new_transfer << ",\n  \"kempe_rows\": " << r.kempe_rows
           << ",\n  \"kempe_pair_rows_repaired\": " << r.kempe_repair_rows
           << ",\n  \"kempe_rows_transferred\": " << r.kempe_transfer_rows
           << ",\n  \"kempe_repair_s\": " << r.kempe_repair_s << ",\n  \"kempe_transfer_s\": " << r.kempe_transfer_s
           << ",\n  \"kempe_queue_left\": " << r.kempe_queue_left << ",\n";
        js << "  \"rows_checked\": " << r.rows_checked << ",\n  \"rows_failed\": " << r.rows_failed << ",\n";
        js << "  \"edge_identification_errors\": " << r.stat[ST_EDGEERR]
           << ",\n  \"seed_store_rows\": " << r.rows_written << ",\n";
        u64 hits = 0, rets = 0;
        for (auto &w : r.ws) {
            hits += w.target_hits;
            rets += w.retargets;
        }
        js << "  \"targeted_walkers\": " << A.target_walkers << ",\n  \"target_budget\": " << A.target_budget
           << ",\n  \"target_hits\": " << hits << ",\n  \"retargets\": " << rets << ",\n";
        js << "  \"checkpoints\": [";
        for (size_t i = 0; i < r.checkpoint_log.size(); ++i)
            js << (i ? ", " : "") << "{\"t\": " << r.checkpoint_log[i].first
               << ", \"witnessed_gpu\": " << r.checkpoint_log[i].second.first
               << ", \"witnessed_cpu_verified\": " << r.checkpoint_log[i].second.second << "}";
        js << "]\n}\n";
    } else {
        size_t fe = 0, fd = 0;
        if (PS)
            for (auto b : PS->bits) {
                fe += b == 1;
                fd += b == 2;
            }
        js << "  \"proper_colourings_cpu_verified\": " << r.colourings_verified
           << ",\n  \"rows_failed\": " << r.colourings_failed << ",\n  \"colour_rows_dropped\": " << r.stat[ST_CDROP]
           << ",\n  \"colourings_written\": " << r.rows_written << ",\n";
        js << "  \"pairs_tracked\": " << (PS ? PS->a.size() : 0) << ",\n  \"forced_equal_candidates\": " << fe
           << ",\n  \"forced_different_candidates\": " << fd << "\n}\n";
    }
    write_text((fs::path(C.out_dir) / "summary.json").string(), js.str());
    printf("--- summary (UNTRUSTED SCREENING) ---\n%s", js.str().c_str());
    bool bad = wit ? (r.rows_failed || r.stat[ST_EDGEERR]) : r.colourings_failed;
    for (auto &w : r.ws)
        bad = bad || w.err;
    if (bad) {
        fprintf(stderr, "ERROR: a CPU re-check or a consistency check failed\n");
        return 5;
    }
    return 0;
}
