// CUDA and HIP compatibility helpers for 32-lane local search.
//
// What differs, and how it is handled:
// - Runtime API: cuda* names map one-to-one to hip* names (only the calls gpu_colour.cu uses).
// - Lane masks: HIP's *_sync warp intrinsics take a 64-bit mask (ROCm 7 rejects a 32-bit literal), so gc_mask_t is 64-bit on HIP.
//   gpu_colour.cu uses one 32-lane warp per walker; RDNA runs wave32 natively, and the driver checks prop.warpSize == 32 at setup.
//   __ballot_sync returns 64 bits on HIP; with 32 lanes the upper half is zero, so the uint32_t assignments in the kernel are exact.
// - __reduce_min_sync / __reduce_add_sync (CUDA sm_80+) become a 5-step __shfl_xor_sync butterfly on HIP: the same unsigned min and
//   wrapping sum, so walker trajectories (and `gpu_colour test`, which compares them with the CPU reference bit for bit) are unchanged.
// - __ldcg (a cache hint on racy reads of the lock-free hash sets) becomes a relaxed device-scope atomic load on HIP; the following
//   atomicCAS / atomicMax decides the outcome either way.
// - Shared memory: CUDA's per-block opt-in limit (sharedMemPerBlockOptin) is the plain per-workgroup LDS limit (64 KiB) on AMD.
// On CUDA every macro below reduces to the original CUDA code.
#pragma once
#include <cstddef>
#include <cstdint>

#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
#ifndef HIP_ENABLE_WARP_SYNC_BUILTINS
#define HIP_ENABLE_WARP_SYNC_BUILTINS 1   // needed for __shfl_sync & co. on ROCm 6.2-6.4; harmless on 7.x
#endif
#include <hip/hip_runtime.h>
#define GPU_HIP 1
#define GPU_API_NAME "HIP"
#define cudaError_t hipError_t
#define cudaSuccess hipSuccess
#define cudaGetErrorString hipGetErrorString
#define cudaGetLastError hipGetLastError
#define cudaMalloc hipMalloc
#define cudaMemcpy hipMemcpy
#define cudaMemset hipMemset
#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
#define cudaSetDevice hipSetDevice
#define cudaSetDeviceFlags hipSetDeviceFlags
#define cudaDeviceScheduleBlockingSync hipDeviceScheduleBlockingSync
#define cudaGetDeviceProperties hipGetDeviceProperties
#define cudaGetDeviceCount hipGetDeviceCount
#define cudaDeviceSynchronize hipDeviceSynchronize
#define cudaDeviceProp hipDeviceProp_t
#define cudaFuncAttributeMaxDynamicSharedMemorySize hipFuncAttributeMaxDynamicSharedMemorySize
#define cudaFuncSetAttribute(f, a, v) hipFuncSetAttribute(reinterpret_cast<const void*>(f), a, v)
#ifndef __align__
#define __align__(n) __attribute__((aligned(n)))
#endif
typedef unsigned long long gc_mask_t;
static inline size_t gc_smem_optin(const hipDeviceProp_t& p) { return p.sharedMemPerBlock; }
static inline int gc_warp_size(const hipDeviceProp_t& p) { return p.warpSize; }
__device__ __forceinline__ uint32_t gc_reduce_min(gc_mask_t m, uint32_t v) {
  for (int o = 16; o; o >>= 1) {
    const uint32_t w = __shfl_xor_sync(m, v, o);
    v = w < v ? w : v;
  }
  return v;
}
__device__ __forceinline__ uint32_t gc_reduce_add(gc_mask_t m, uint32_t v) {
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(m, v, o);
  return v;
}
template <class T> __device__ __forceinline__ T gc_ldcg(const T* p) {
  return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
#else
#include <cuda_runtime.h>
#define GPU_HIP 0
#define GPU_API_NAME "CUDA"
typedef unsigned gc_mask_t;
static inline size_t gc_smem_optin(const cudaDeviceProp& p) { return p.sharedMemPerBlockOptin; }
static inline int gc_warp_size(const cudaDeviceProp& p) { return p.warpSize; }
#define gc_reduce_min(m, v) __reduce_min_sync((m), (v))
#define gc_reduce_add(m, v) __reduce_add_sync((m), (v))
#define gc_ldcg(p) __ldcg(p)
#endif
