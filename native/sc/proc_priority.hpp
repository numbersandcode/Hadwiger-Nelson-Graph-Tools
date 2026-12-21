// Portable process priorities for the native search tools.
// Default "inherit" strictly preserves the parent process PriorityClass (e.g. BelowNormal on Win11).
#pragma once

#include <string>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <sys/resource.h>
#ifdef __APPLE__
#include <pthread/qos.h>
#endif
#endif

namespace sc {

inline bool apply_priority_option(const std::string &mode, std::string &err) {
    if (mode.empty() || mode == "inherit") {
        return true;
    }
    if (mode == "belownormal") {
#ifdef _WIN32
        if (!SetPriorityClass(GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS)) {
            err = "SetPriorityClass(BELOW_NORMAL_PRIORITY_CLASS) failed";
            return false;
        }
#else
        (void)setpriority(PRIO_PROCESS, 0, 10);
#ifdef __APPLE__
        (void)pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0);
#endif
#endif
        return true;
    }
    if (mode == "normal") {
#ifdef _WIN32
        if (!SetPriorityClass(GetCurrentProcess(), NORMAL_PRIORITY_CLASS)) {
            err = "SetPriorityClass(NORMAL_PRIORITY_CLASS) failed";
            return false;
        }
#else
        (void)setpriority(PRIO_PROCESS, 0, 0);
#endif
        return true;
    }
    err = "invalid --priority value (use inherit, belownormal, or normal): " + mode;
    return false;
}

#ifdef _WIN32
inline unsigned long inherited_win32_priority_class() {
    const DWORD pc = GetPriorityClass(GetCurrentProcess());
    return pc ? static_cast<unsigned long>(pc) : static_cast<unsigned long>(NORMAL_PRIORITY_CLASS);
}
#endif

} // namespace sc
