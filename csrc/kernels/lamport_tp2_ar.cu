// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// TP2 Lamport one-shot all-reduce fused with residual add, RMSNorm and an
// optional dynamic per-token FP8 quant, for decode-sized batches.
//
// Each rank stores its bf16 partial straight into the peer's uncached receive
// slot. An empty slot holds the sentinel -0.0 (0x8000); a real -0.0 is sent as
// +0.0. The receiver polls its own slot with system-scope loads until no
// element is the sentinel, consumes it and writes the sentinel back. A device
// counter rotates NSLOT slots per call, so there is no barrier and the kernel
// replays inside CUDA graphs, provided both ranks issue the same call
// sequence. The two partials are added once in fp32 (commutative), so both
// ranks produce bit-identical outputs.
#include "lamport_tp2_ar.h"

#include <ATen/hip/HIPContext.h>
#include <ATen/hip/impl/HIPGuardImplMasqueradingAsCUDA.h>
#include <c10/util/Float8_e4m3fnuz.h>
#include <hip/hip_runtime.h>

namespace aiter {
namespace {

constexpr int kSlots         = LAMPORT_TP2_NUM_SLOTS;
constexpr int kThreads       = 256;
constexpr uint16_t kSentinel = 0x8000;
constexpr float kFp8Max      = 240.f; // e4m3fnuz

struct alignas(16) Vec8
{ uint16_t v[8]; };

__device__ __forceinline__ float bf2f(uint16_t v)
{ return __uint_as_float(static_cast<uint32_t>(v) << 16); }

__device__ __forceinline__ uint16_t f2bf(float f)
{
    uint32_t u = __float_as_uint(f);
    if((u & 0x7fffffff) > 0x7f800000)
        return 0x7fc0;
    u += 0x7fff + ((u >> 16) & 1); // round to nearest even
    return static_cast<uint16_t>(u >> 16);
}

// System-scope loads bypass the non-coherent caches, so the poller sees the
// peer's xGMI stores.
__device__ __forceinline__ Vec8 load_system(const Vec8* p)
{
    Vec8 r;
    const uint64_t* q = reinterpret_cast<const uint64_t*>(p);
    uint64_t* o       = reinterpret_cast<uint64_t*>(&r);
#pragma unroll
    for(int i = 0; i < 2; ++i)
        o[i] = __hip_atomic_load(q + i, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    return r;
}

__device__ __forceinline__ void store_nt(Vec8* p, const Vec8& v)
{
    uint32_t* q       = reinterpret_cast<uint32_t*>(p);
    const uint32_t* s = reinterpret_cast<const uint32_t*>(&v);
#pragma unroll
    for(int i = 0; i < 4; ++i)
        __builtin_nontemporal_store(s[i], q + i);
}

__device__ __forceinline__ float2 block_sum_max(float a, float m, float2* sh)
{
#pragma unroll
    for(int o = 32; o > 0; o >>= 1)
    {
        a += __shfl_xor(a, o);
        m = fmaxf(m, __shfl_xor(m, o));
    }
    const int lane = threadIdx.x & 63, wid = threadIdx.x >> 6;
    if(lane == 0)
        sh[wid] = make_float2(a, m);
    __syncthreads();
    float2 t = make_float2(0.f, 0.f);
#pragma unroll
    for(int i = 0; i < kThreads / 64; ++i)
    {
        t.x += sh[i].x;
        t.y = fmaxf(t.y, sh[i].y);
    }
    return t;
}

// One block per row; VPT 8-wide vectors per thread.
template <int VPT, bool QUANT>
__global__ void __launch_bounds__(kThreads)
    lamport_tp2_ar_rmsnorm_kernel(const Vec8* __restrict__ x,
                                  const Vec8* __restrict__ res_in,
                                  const Vec8* __restrict__ w,
                                  Vec8* __restrict__ out,
                                  Vec8* __restrict__ res_out,
                                  c10::Float8_e4m3fnuz* __restrict__ q_out,
                                  float* __restrict__ scale_out,
                                  Vec8* local_buf,
                                  Vec8* peer_buf,
                                  int* counter,
                                  int H,
                                  int slot_elems,
                                  float eps)
{
    __shared__ float2 sh[kThreads / 64];
    __shared__ int s_slot;
    const int row = blockIdx.x;
    const int nv  = H / 8;
    if(threadIdx.x == 0)
        s_slot = __atomic_load_n(counter, __ATOMIC_RELAXED) % kSlots;
    __syncthreads();
    const size_t base =
        static_cast<size_t>(s_slot) * (slot_elems / 8) + static_cast<size_t>(row) * nv;
    const size_t row_off = static_cast<size_t>(row) * nv;

    Vec8 mine[VPT];
#pragma unroll
    for(int k = 0; k < VPT; ++k)
    {
        const int i = threadIdx.x + k * kThreads;
        if(i < nv)
        {
            Vec8 v  = x[row_off + i];
            mine[k] = v;
#pragma unroll
            for(int j = 0; j < 8; ++j)
                if(v.v[j] == kSentinel)
                    v.v[j] = 0;
            store_nt(peer_buf + base + i, v);
        }
    }

    const Vec8 sentinel8 = {
        {kSentinel, kSentinel, kSentinel, kSentinel, kSentinel, kSentinel, kSentinel, kSentinel}};
    float r[VPT][8];
    float ss = 0.f;
#pragma unroll
    for(int k = 0; k < VPT; ++k)
    {
        const int i = threadIdx.x + k * kThreads;
        if(i < nv)
        {
            Vec8 p;
            bool ready;
            do
            {
                p     = load_system(local_buf + base + i);
                ready = true;
#pragma unroll
                for(int j = 0; j < 8; ++j)
                    ready &= (p.v[j] != kSentinel);
            } while(!ready);
            store_nt(local_buf + base + i, sentinel8);
            const Vec8 rv = res_in[row_off + i];
            Vec8 ro;
#pragma unroll
            for(int j = 0; j < 8; ++j)
            {
                // A peer value of +0.0 may stand for its -0.0; the sum is unaffected.
                const uint16_t ar = f2bf(bf2f(mine[k].v[j]) + bf2f(p.v[j]));
                ro.v[j]           = f2bf(bf2f(ar) + bf2f(rv.v[j]));
                r[k][j]           = bf2f(ro.v[j]);
                ss += r[k][j] * r[k][j];
            }
            res_out[row_off + i] = ro;
        }
    }

    // max|r * w| rides along with the sum of squares: amax(y) = inv_rms * max|r * w|.
    Vec8 wv[VPT];
    float wmax = 0.f;
#pragma unroll
    for(int k = 0; k < VPT; ++k)
    {
        const int i = threadIdx.x + k * kThreads;
        if(i < nv)
        {
            wv[k] = w[i];
            if constexpr(QUANT)
            {
#pragma unroll
                for(int j = 0; j < 8; ++j)
                    wmax = fmaxf(wmax, fabsf(r[k][j] * bf2f(wv[k].v[j])));
            }
        }
    }
    const float2 red  = block_sum_max(ss, wmax, sh);
    const float inv   = rsqrtf(red.x / H + eps);
    const float scale = fmaxf(red.y * inv, 1e-10f) / kFp8Max;
    const float rs    = 1.f / scale;
#pragma unroll
    for(int k = 0; k < VPT; ++k)
    {
        const int i = threadIdx.x + k * kThreads;
        if(i < nv)
        {
            Vec8 o;
            float y[8];
#pragma unroll
            for(int j = 0; j < 8; ++j)
            {
                y[j]   = r[k][j] * inv * bf2f(wv[k].v[j]);
                o.v[j] = f2bf(y[j]);
            }
            if(out != nullptr)
                out[row_off + i] = o;
            if constexpr(QUANT)
            {
                c10::Float8_e4m3fnuz q8[8];
#pragma unroll
                for(int j = 0; j < 8; ++j)
                    q8[j] = c10::Float8_e4m3fnuz(fminf(fmaxf(y[j] * rs, -kFp8Max), kFp8Max));
                *reinterpret_cast<uint2*>(q_out + static_cast<size_t>(row) * H + i * 8) =
                    *reinterpret_cast<uint2*>(q8);
            }
        }
    }
    if constexpr(QUANT)
    {
        if(threadIdx.x == 0)
            scale_out[row] = scale;
    }

    // The last block to finish advances the slot for the next call.
    if(gridDim.x == 1)
    {
        if(threadIdx.x == 0)
            counter[0] += 1;
        return;
    }
    __syncthreads();
    if(threadIdx.x == 0)
    {
        const int done = atomicAdd(counter + 1, 1);
        if(done == static_cast<int>(gridDim.x) - 1)
        {
            counter[1] = 0;
            __atomic_store_n(counter, counter[0] + 1, __ATOMIC_RELAXED);
        }
    }
}

} // namespace

int64_t lamport_tp2_alloc(int64_t bytes)
{
    void* p = nullptr;
    TORCH_CHECK(hipExtMallocWithFlags(&p, bytes, hipDeviceMallocUncached) == hipSuccess,
                "lamport_tp2_alloc failed");
    return reinterpret_cast<int64_t>(p);
}

void lamport_tp2_free(int64_t ptr) { (void)hipFree(reinterpret_cast<void*>(ptr)); }

torch::Tensor lamport_tp2_ipc_handle(int64_t ptr)
{
    hipIpcMemHandle_t h;
    TORCH_CHECK(hipIpcGetMemHandle(&h, reinterpret_cast<void*>(ptr)) == hipSuccess,
                "hipIpcGetMemHandle failed");
    auto t = torch::empty({static_cast<int64_t>(sizeof(h))}, torch::kUInt8);
    memcpy(t.data_ptr(), &h, sizeof(h));
    return t;
}

int64_t lamport_tp2_open_ipc_handle(torch::Tensor& handle)
{
    TORCH_CHECK(handle.numel() == static_cast<int64_t>(sizeof(hipIpcMemHandle_t)));
    hipIpcMemHandle_t h;
    memcpy(&h, handle.contiguous().data_ptr(), sizeof(h));
    void* p = nullptr;
    TORCH_CHECK(hipIpcOpenMemHandle(&p, h, hipIpcMemLazyEnablePeerAccess) == hipSuccess,
                "hipIpcOpenMemHandle failed");
    return reinterpret_cast<int64_t>(p);
}

void lamport_tp2_close_ipc_handle(int64_t ptr)
{ (void)hipIpcCloseMemHandle(reinterpret_cast<void*>(ptr)); }

void lamport_tp2_fill_sentinel(int64_t ptr, int64_t elems)
{
    hipStream_t stream = at::hip::getCurrentHIPStream();
    TORCH_CHECK(hipMemsetD16Async(
                    reinterpret_cast<hipDeviceptr_t>(ptr), kSentinel, elems, stream) == hipSuccess,
                "lamport_tp2_fill_sentinel failed");
}

void lamport_tp2_ar_rmsnorm(torch::Tensor& inp,
                            torch::Tensor& residual_in,
                            torch::Tensor& weight,
                            std::optional<torch::Tensor> out,
                            torch::Tensor& residual_out,
                            std::optional<torch::Tensor> q_out,
                            std::optional<torch::Tensor> scale_out,
                            int64_t local_buf,
                            int64_t peer_buf,
                            torch::Tensor& counter,
                            int64_t slot_elems,
                            double eps)
{
    TORCH_CHECK(inp.dim() == 2 && inp.scalar_type() == at::ScalarType::BFloat16,
                "lamport_tp2_ar_rmsnorm: 2-D bf16 input expected");
    const int M = inp.size(0), H = inp.size(1);
    TORCH_CHECK(H % 8 == 0 && H <= kThreads * 8 * 2, "unsupported hidden size ", H);
    TORCH_CHECK(static_cast<int64_t>(M) * H <= slot_elems, "batch exceeds the slot size");
    TORCH_CHECK(inp.is_contiguous() && residual_in.is_contiguous() &&
                    residual_out.is_contiguous() && weight.is_contiguous(),
                "contiguous tensors expected");
    TORCH_CHECK(weight.scalar_type() == at::ScalarType::BFloat16 && weight.numel() == H);
    TORCH_CHECK(counter.scalar_type() == at::ScalarType::Int && counter.numel() >= 2);
    const bool quant = q_out.has_value();
    TORCH_CHECK(quant == scale_out.has_value(), "q_out and scale_out go together");
    if(out.has_value())
        TORCH_CHECK(out->is_contiguous() && out->numel() == inp.numel());
    if(quant)
        TORCH_CHECK(
            q_out->scalar_type() == at::ScalarType::Float8_e4m3fnuz && q_out->is_contiguous() &&
                scale_out->scalar_type() == at::ScalarType::Float && scale_out->numel() == M,
            "q_out must be e4m3fnuz [M, H] and scale_out float32 [M]");
    if(M == 0)
        return;

    const at::hip::OptionalHIPGuardMasqueradingAsCUDA device_guard(device_of(inp));
    hipStream_t stream = at::hip::getCurrentHIPStream();
    const int vpt      = (H / 8 + kThreads - 1) / kThreads;

    auto* x  = reinterpret_cast<const Vec8*>(inp.data_ptr());
    auto* ri = reinterpret_cast<const Vec8*>(residual_in.data_ptr());
    auto* wp = reinterpret_cast<const Vec8*>(weight.data_ptr());
    auto* o  = out.has_value() ? reinterpret_cast<Vec8*>(out->data_ptr()) : nullptr;
    auto* ro = reinterpret_cast<Vec8*>(residual_out.data_ptr());
    auto* q  = quant ? reinterpret_cast<c10::Float8_e4m3fnuz*>(q_out->data_ptr()) : nullptr;
    auto* s  = quant ? scale_out->data_ptr<float>() : nullptr;
    auto* lb = reinterpret_cast<Vec8*>(local_buf);
    auto* pb = reinterpret_cast<Vec8*>(peer_buf);
    auto* c  = counter.data_ptr<int>();

#define LAMPORT_LAUNCH(V, Q)                                                                      \
    lamport_tp2_ar_rmsnorm_kernel<V, Q><<<M, kThreads, 0, stream>>>(x,                            \
                                                                    ri,                           \
                                                                    wp,                           \
                                                                    o,                            \
                                                                    ro,                           \
                                                                    q,                            \
                                                                    s,                            \
                                                                    lb,                           \
                                                                    pb,                           \
                                                                    c,                            \
                                                                    H,                            \
                                                                    static_cast<int>(slot_elems), \
                                                                    static_cast<float>(eps))
    if(vpt == 1)
    {
        if(quant)
            LAMPORT_LAUNCH(1, true);
        else
            LAMPORT_LAUNCH(1, false);
    }
    else
    {
        if(quant)
            LAMPORT_LAUNCH(2, true);
        else
            LAMPORT_LAUNCH(2, false);
    }
#undef LAMPORT_LAUNCH
}

} // namespace aiter
