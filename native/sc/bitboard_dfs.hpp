// Bit planes for the colour domains in depth-first search. Each bit represents
// one vertex in degree order. The propagation routines process several words
// at a time using AVX2 or ARM64 NEON when available.
#pragma once

#include "common.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <vector>

namespace sc {

// Count the remaining colours for each vertex when k == 4.
// Return false if any valid vertex has an empty domain.
inline bool vertical_count_k4(const u64 *p0, const u64 *p1, const u64 *p2, const u64 *p3, const u64 *valid, int W,
                              u64 *unit, u64 *pair, u64 *triple) {
#ifdef __AVX2__
    __m256i any_zero = _mm256_setzero_si256();
    for (int i = 0; i < W; i += 4) {
        const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p0 + i));
        const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p1 + i));
        const __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p2 + i));
        const __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p3 + i));
        const __m256i vld = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(valid + i));

        const __m256i or01 = _mm256_or_si256(a0, a1);
        const __m256i or23 = _mm256_or_si256(a2, a3);
        const __m256i or_all = _mm256_or_si256(or01, or23);
        const __m256i z = _mm256_andnot_si256(or_all, vld);
        any_zero = _mm256_or_si256(any_zero, z);

        const __m256i s0 = _mm256_xor_si256(a0, a1);
        const __m256i c0 = _mm256_and_si256(a0, a1);
        const __m256i s1 = _mm256_xor_si256(a2, a3);
        const __m256i c1 = _mm256_and_si256(a2, a3);

        const __m256i u =
            _mm256_and_si256(_mm256_or_si256(_mm256_andnot_si256(or23, s0), _mm256_andnot_si256(or01, s1)), vld);
        const __m256i pr = _mm256_and_si256(
            _mm256_or_si256(_mm256_or_si256(_mm256_andnot_si256(or23, c0), _mm256_andnot_si256(or01, c1)),
                            _mm256_and_si256(s0, s1)),
            vld);
        const __m256i tr = _mm256_and_si256(_mm256_or_si256(_mm256_and_si256(c0, s1), _mm256_and_si256(s0, c1)), vld);

        _mm256_storeu_si256(reinterpret_cast<__m256i *>(unit + i), u);
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(pair + i), pr);
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(triple + i), tr);
    }
    return _mm256_testz_si256(any_zero, any_zero) != 0;
#elif defined(__ARM_NEON)
    uint64x2_t any_zero = vdupq_n_u64(0);
    for (int i = 0; i < W; i += 2) {
        const uint64x2_t a0 = vld1q_u64(p0 + i);
        const uint64x2_t a1 = vld1q_u64(p1 + i);
        const uint64x2_t a2 = vld1q_u64(p2 + i);
        const uint64x2_t a3 = vld1q_u64(p3 + i);
        const uint64x2_t vld = vld1q_u64(valid + i);

        const uint64x2_t or01 = vorrq_u64(a0, a1);
        const uint64x2_t or23 = vorrq_u64(a2, a3);
        const uint64x2_t or_all = vorrq_u64(or01, or23);
        const uint64x2_t z = vbicq_u64(vld, or_all);
        any_zero = vorrq_u64(any_zero, z);

        const uint64x2_t s0 = veorq_u64(a0, a1);
        const uint64x2_t c0 = vandq_u64(a0, a1);
        const uint64x2_t s1 = veorq_u64(a2, a3);
        const uint64x2_t c1 = vandq_u64(a2, a3);

        const uint64x2_t u = vandq_u64(vorrq_u64(vbicq_u64(s0, or23), vbicq_u64(s1, or01)), vld);
        const uint64x2_t pr =
            vandq_u64(vorrq_u64(vorrq_u64(vbicq_u64(c0, or23), vbicq_u64(c1, or01)), vandq_u64(s0, s1)), vld);
        const uint64x2_t tr = vandq_u64(vorrq_u64(vandq_u64(c0, s1), vandq_u64(s0, c1)), vld);

        vst1q_u64(unit + i, u);
        vst1q_u64(pair + i, pr);
        vst1q_u64(triple + i, tr);
    }
    return (vgetq_lane_u64(any_zero, 0) | vgetq_lane_u64(any_zero, 1)) == 0;
#else
    u64 any_zero = 0;
    for (int i = 0; i < W; i++) {
        const u64 a0 = p0[i], a1 = p1[i], a2 = p2[i], a3 = p3[i], vld = valid[i];
        const u64 or01 = a0 | a1;
        const u64 or23 = a2 | a3;
        any_zero |= vld & ~(or01 | or23);
        const u64 s0 = a0 ^ a1, c0 = a0 & a1;
        const u64 s1 = a2 ^ a3, c1 = a2 & a3;
        unit[i] = ((s0 & ~or23) | (s1 & ~or01)) & vld;
        pair[i] = ((c0 & ~or23) | (c1 & ~or01) | (s0 & s1)) & vld;
        triple[i] = ((c0 & s1) | (s0 & c1)) & vld;
    }
    return any_zero == 0;
#endif
}

// Compute out[i] = a[i] & b[i] & c[i] & d[i] for W words; returns true if any bit is set.
inline bool and4_words(const u64 *a, const u64 *b, const u64 *c, const u64 *d, u64 *out, int W) {
#ifdef __AVX2__
    __m256i any = _mm256_setzero_si256();
    for (int i = 0; i < W; i += 4) {
        const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a + i));
        const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + i));
        const __m256i vc = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(c + i));
        const __m256i vd = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(d + i));
        const __m256i x = _mm256_and_si256(_mm256_and_si256(va, vb), _mm256_and_si256(vc, vd));
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(out + i), x);
        any = _mm256_or_si256(any, x);
    }
    return !_mm256_testz_si256(any, any);
#elif defined(__ARM_NEON)
    uint64x2_t any = vdupq_n_u64(0);
    for (int i = 0; i < W; i += 2) {
        const uint64x2_t x =
            vandq_u64(vandq_u64(vld1q_u64(a + i), vld1q_u64(b + i)), vandq_u64(vld1q_u64(c + i), vld1q_u64(d + i)));
        vst1q_u64(out + i, x);
        any = vorrq_u64(any, x);
    }
    return (vgetq_lane_u64(any, 0) | vgetq_lane_u64(any, 1)) != 0;
#else
    u64 any = 0;
    for (int i = 0; i < W; i++) {
        out[i] = a[i] & b[i] & c[i] & d[i];
        any |= out[i];
    }
    return any != 0;
#endif
}

// Subtract `mask` from `plane` (plane[i] &= ~mask[i]) and return true iff any bit actually changed.
inline bool andnot_words_changed(u64 *plane, const u64 *mask, int W) {
#ifdef __AVX2__
    __m256i any_hit = _mm256_setzero_si256();
    for (int i = 0; i < W; i += 4) {
        const __m256i p = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(plane + i));
        const __m256i m = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(mask + i));
        any_hit = _mm256_or_si256(any_hit, _mm256_and_si256(p, m));
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(plane + i), _mm256_andnot_si256(m, p));
    }
    return !_mm256_testz_si256(any_hit, any_hit);
#elif defined(__ARM_NEON)
    uint64x2_t any_hit = vdupq_n_u64(0);
    for (int i = 0; i < W; i += 2) {
        const uint64x2_t p = vld1q_u64(plane + i);
        const uint64x2_t m = vld1q_u64(mask + i);
        any_hit = vorrq_u64(any_hit, vandq_u64(p, m));
        vst1q_u64(plane + i, vbicq_u64(p, m));
    }
    return (vgetq_lane_u64(any_hit, 0) | vgetq_lane_u64(any_hit, 1)) != 0;
#else
    u64 any_hit = 0;
    for (int i = 0; i < W; i++) {
        any_hit |= (plane[i] & mask[i]);
        plane[i] &= ~mask[i];
    }
    return any_hit != 0;
#endif
}

} // namespace sc
