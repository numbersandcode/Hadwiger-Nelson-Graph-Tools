// Common types, bit helpers, and AVX2 / scalar bitboard primitives.
#pragma once

#if defined(_WIN32) && !defined(_CRT_SECURE_NO_WARNINGS)
#define _CRT_SECURE_NO_WARNINGS 1
#endif

#include <chrono>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#ifdef __AVX2__
#include <immintrin.h>
#elif defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#endif

namespace sc {

using u64 = std::uint64_t;
using i64 = std::int64_t;
using Mask = std::uint16_t; // colour domain of one vertex (k <= 16)

inline constexpr int kMaxColours = 16;
inline constexpr int kDenseLimit = 4096; // adjacency bitsets up to this many vertices, CSR beyond

#if defined(_MSC_VER) && !defined(__clang__)
inline int popc(u64 x) {
    return static_cast<int>(__popcnt64(x));
}

inline int popc32(unsigned x) {
    return static_cast<int>(__popcnt(x));
}

inline int ctz64(u64 x) {
    unsigned long idx = 0;
    _BitScanForward64(&idx, x);
    return static_cast<int>(idx);
}

inline int ctz32(unsigned x) {
    unsigned long idx = 0;
    _BitScanForward(&idx, x);
    return static_cast<int>(idx);
}
#else
inline int popc(u64 x) {
    return __builtin_popcountll(x);
}

inline int popc32(unsigned x) {
    return __builtin_popcount(x);
}

inline int ctz64(u64 x) {
    return __builtin_ctzll(x);
}

inline int ctz32(unsigned x) {
    return __builtin_ctz(x);
}
#endif

// Words per bitset: padded to a whole number of 256-bit AVX2 lanes (4 x 64 bit).
inline int padded_words(int n) {
    const int w = (n + 63) / 64;
    return ((w + 3) / 4) * 4;
}

class Timer {
  public:
    Timer() : start_(std::chrono::steady_clock::now()) {}

    double seconds() const {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - start_).count();
    }

  private:
    std::chrono::steady_clock::time_point start_;
};

struct SplitMix64 {
    u64 state;

    explicit SplitMix64(u64 s) : state(s) {}

    u64 next() {
        u64 z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    double uniform() {
        return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0);
    }

    unsigned below(unsigned m) {
        return m == 0 ? 0u : static_cast<unsigned>(next() % m);
    }
};

// out[i] = a[i] & b[i] for W words (W multiple of 4); returns true if any bit is set.
inline bool and_words(const u64 *a, const u64 *b, u64 *out, int W) {
#ifdef __AVX2__
    __m256i any = _mm256_setzero_si256();
    for (int i = 0; i < W; i += 4) {
        const __m256i x = _mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(a + i)),
                                           _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + i)));
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(out + i), x);
        any = _mm256_or_si256(any, x);
    }
    return !_mm256_testz_si256(any, any);
#elif defined(__ARM_NEON)
    uint64x2_t any = vdupq_n_u64(0);
    for (int i = 0; i < W; i += 2) {
        const uint64x2_t x = vandq_u64(vld1q_u64(a + i), vld1q_u64(b + i));
        vst1q_u64(out + i, x);
        any = vorrq_u64(any, x);
    }
    return (vgetq_lane_u64(any, 0) | vgetq_lane_u64(any, 1)) != 0;
#else
    u64 any = 0;
    for (int i = 0; i < W; i++) {
        out[i] = a[i] & b[i];
        any |= out[i];
    }
    return any != 0;
#endif
}

// a[i] |= b[i] for W words (W multiple of 4).
inline void or_words_into(u64 *a, const u64 *b, int W) {
#ifdef __AVX2__
    for (int i = 0; i < W; i += 4) {
        const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a + i));
        const __m256i y = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + i));
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(a + i), _mm256_or_si256(x, y));
    }
#elif defined(__ARM_NEON)
    for (int i = 0; i < W; i += 2) {
        vst1q_u64(a + i, vorrq_u64(vld1q_u64(a + i), vld1q_u64(b + i)));
    }
#else
    for (int i = 0; i < W; i++)
        a[i] |= b[i];
#endif
}

// a[i] &= ~b[i] for W words (W multiple of 4).
inline void andnot_words(u64 *a, const u64 *b, int W) {
#ifdef __AVX2__
    for (int i = 0; i < W; i += 4) {
        const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a + i));
        const __m256i y = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + i));
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(a + i), _mm256_andnot_si256(y, x));
    }
#elif defined(__ARM_NEON)
    for (int i = 0; i < W; i += 2) {
        vst1q_u64(a + i, vbicq_u64(vld1q_u64(a + i), vld1q_u64(b + i)));
    }
#else
    for (int i = 0; i < W; i++)
        a[i] &= ~b[i];
#endif
}

// Vertical (bit-sliced) population count over k colour planes for W words.
// For every vertex bit position: zero = no colour left (conflict), unit = exactly one colour,
// pair = exactly two colours, triple = exactly three colours.
// 256 vertices per AVX2 step, 128 vertices per ARM64 NEON step, 64 vertices scalar fallback.
inline void vertical_count(const u64 *const *planes, int k, int W, u64 *zero, u64 *unit, u64 *pair, u64 *triple) {
#ifdef __AVX2__
    for (int i = 0; i < W; i += 4) {
        __m256i s0 = _mm256_setzero_si256(), s1 = s0, s2 = s0, ovf = s0;
        for (int c = 0; c < k; c++) {
            const __m256i p = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(planes[c] + i));
            const __m256i c0 = _mm256_and_si256(s0, p);
            s0 = _mm256_xor_si256(s0, p);
            const __m256i c1 = _mm256_and_si256(s1, c0);
            s1 = _mm256_xor_si256(s1, c0);
            const __m256i c2 = _mm256_and_si256(s2, c1);
            s2 = _mm256_xor_si256(s2, c1);
            ovf = _mm256_or_si256(ovf, c2);
        }
        const __m256i hi = _mm256_or_si256(s2, ovf);
        const __m256i nhi = _mm256_andnot_si256(hi, _mm256_set1_epi64x(-1));
        const __m256i z = _mm256_andnot_si256(_mm256_or_si256(s0, s1), nhi);
        const __m256i u = _mm256_andnot_si256(s1, _mm256_and_si256(s0, nhi));
        const __m256i pr = _mm256_andnot_si256(s0, _mm256_and_si256(s1, nhi));
        const __m256i tr = _mm256_and_si256(_mm256_and_si256(s0, s1), nhi);
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(zero + i), z);
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(unit + i), u);
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(pair + i), pr);
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(triple + i), tr);
    }
#elif defined(__ARM_NEON)
    const uint64x2_t ones = vdupq_n_u64(~0ULL);
    for (int i = 0; i < W; i += 2) {
        uint64x2_t s0 = vdupq_n_u64(0), s1 = s0, s2 = s0, ovf = s0;
        for (int c = 0; c < k; c++) {
            const uint64x2_t p = vld1q_u64(planes[c] + i);
            const uint64x2_t c0 = vandq_u64(s0, p);
            s0 = veorq_u64(s0, p);
            const uint64x2_t c1 = vandq_u64(s1, c0);
            s1 = veorq_u64(s1, c0);
            const uint64x2_t c2 = vandq_u64(s2, c1);
            s2 = veorq_u64(s2, c1);
            ovf = vorrq_u64(ovf, c2);
        }
        const uint64x2_t hi = vorrq_u64(s2, ovf);
        const uint64x2_t nhi = vbicq_u64(ones, hi);
        const uint64x2_t z = vbicq_u64(nhi, vorrq_u64(s0, s1));
        const uint64x2_t u = vbicq_u64(vandq_u64(s0, nhi), s1);
        const uint64x2_t pr = vbicq_u64(vandq_u64(s1, nhi), s0);
        const uint64x2_t tr = vandq_u64(vandq_u64(s0, s1), nhi);
        vst1q_u64(zero + i, z);
        vst1q_u64(unit + i, u);
        vst1q_u64(pair + i, pr);
        vst1q_u64(triple + i, tr);
    }
#else
    for (int i = 0; i < W; i++) {
        u64 s0 = 0, s1 = 0, s2 = 0, ovf = 0;
        for (int c = 0; c < k; c++) {
            const u64 p = planes[c][i];
            const u64 c0 = s0 & p;
            s0 ^= p;
            const u64 c1 = s1 & c0;
            s1 ^= c0;
            const u64 c2 = s2 & c1;
            s2 ^= c1;
            ovf |= c2;
        }
        const u64 nhi = ~(s2 | ovf);
        zero[i] = ~(s0 | s1) & nhi;
        unit[i] = s0 & ~s1 & nhi;
        pair[i] = ~s0 & s1 & nhi;
        triple[i] = s0 & s1 & nhi;
    }
#endif
}

// Literal encoding inside the solver: var = v * k + c, lit = 2 * var + (negative ? 1 : 0).
inline int mklit(int var, bool negative) {
    return 2 * var + (negative ? 1 : 0);
}

inline int litvar(int lit) {
    return lit >> 1;
}

inline bool litneg(int lit) {
    return (lit & 1) != 0;
}

inline int dimacs(int lit) {
    return litneg(lit) ? -(litvar(lit) + 1) : (litvar(lit) + 1);
}

} // namespace sc
