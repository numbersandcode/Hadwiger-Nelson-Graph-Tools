#pragma once

#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string>

namespace fab_cli {

// Parse decimal digits and an optional exponent without rounding through a
// floating-point value. For example, 1.5e6 is integral and 1.5 is not.
inline bool unsigned_integer(const char *s, uint64_t &out) {
    if (!s || !*s)
        return false;
    const char *p = s;
    std::string digits;
    bool seen_digit = false;
    while (*p >= '0' && *p <= '9') {
        digits.push_back(*p++);
        seen_digit = true;
    }
    int frac_digits = 0;
    if (*p == '.') {
        p++;
        while (*p >= '0' && *p <= '9') {
            digits.push_back(*p++);
            frac_digits++;
            seen_digit = true;
        }
    }
    if (!seen_digit)
        return false;
    long long exp10 = -frac_digits;
    if (*p == 'e' || *p == 'E') {
        p++;
        int sign = 1;
        if (*p == '+')
            p++;
        else if (*p == '-') {
            sign = -1;
            p++;
        }
        if (*p < '0' || *p > '9')
            return false;
        long long e = 0;
        while (*p >= '0' && *p <= '9') {
            if (e < 1000000LL)
                e = e * 10 + (*p - '0');
            p++;
        }
        exp10 += sign * e;
    }
    if (*p != '\0')
        return false;
    size_t start = 0;
    while (start < digits.size() && digits[start] == '0')
        start++;
    if (start == digits.size()) {
        out = 0;
        return true;
    }
    size_t end = digits.size();
    while (end > start && digits[end - 1] == '0') {
        end--;
        exp10++;
    }
    if (exp10 < 0)
        return false;
    uint64_t value = 0;
    for (size_t i = start; i < end; i++) {
        const uint64_t d = static_cast<uint64_t>(digits[i] - '0');
        if (value > (UINT64_MAX - d) / 10ULL)
            return false;
        value = value * 10ULL + d;
    }
    for (long long i = 0; i < exp10; i++) {
        if (value > UINT64_MAX / 10ULL)
            return false;
        value *= 10ULL;
    }
    out = value;
    return true;
}

inline bool count(const std::string &text, int &out, int maximum = INT_MAX) {
    uint64_t value = 0;
    if (!unsigned_integer(text.c_str(), value) || value == 0 || value > static_cast<uint64_t>(maximum))
        return false;
    out = static_cast<int>(value);
    return true;
}

inline bool nonnegative_real(const char *s, double &out) {
    if (!s || !*s)
        return false;
    const char *p = s;
    bool has_digit = false;
    while (*p >= '0' && *p <= '9') {
        has_digit = true;
        p++;
    }
    if (*p == '.') {
        p++;
        while (*p >= '0' && *p <= '9') {
            has_digit = true;
            p++;
        }
    }
    if (!has_digit)
        return false;
    if (*p == 'e' || *p == 'E') {
        p++;
        if (*p == '+' || *p == '-')
            p++;
        if (*p < '0' || *p > '9')
            return false;
        while (*p >= '0' && *p <= '9')
            p++;
    }
    if (*p != '\0')
        return false;
    errno = 0;
    char *end = nullptr;
    const double v = strtod(s, &end);
    if (errno == ERANGE || end != p || !std::isfinite(v) || v < 0.0)
        return false;
    out = v;
    return true;
}

} // namespace fab_cli
