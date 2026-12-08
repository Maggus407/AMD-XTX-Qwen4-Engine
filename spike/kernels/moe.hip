// C1/C2: one MoE FFN block for one decode token (HIP). Weights in the spike's 4-bit format:
// nib plane [rows][K/2], f16 scale per 32 weights [rows][K/32]; value = (nibble - 8) * scale.
// Router [256][2048]; gate/up [256 experts][1024 rows (gate j = 2j, up j = 2j+1)][2048]; down [256][2048][512].
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

#define D 2048
#define FF 512
#define NE 256
#define TOPK 8

struct Mat { const uint4* nib; const __half* sc; };

template <int TPR, int KD>
__device__ __forceinline__ float rowdot(const uint4* __restrict__ nib, const __half* __restrict__ sc, size_t row,
                                        const float* __restrict__ x, int lane) {
    constexpr int CH = KD / 32; // uint4 chunks per row
    const uint4* rn = nib + row * CH;
    const __half* rs = sc + row * CH;
    float acc = 0.f;
#pragma unroll
    for (int c = lane; c < CH; c += TPR) {
        uint4 q = rn[c];
        float s = __half2float(rs[c]);
        const float4* xv = (const float4*)(x + c * 32);
        uint32_t w[4] = {q.x, q.y, q.z, q.w};
        float part = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float4 xa = xv[2 * k], xb = xv[2 * k + 1];
            uint32_t b = w[k];
            part += ((float)((b >> 0) & 15) - 8.f) * xa.x + ((float)((b >> 4) & 15) - 8.f) * xa.y
                  + ((float)((b >> 8) & 15) - 8.f) * xa.z + ((float)((b >> 12) & 15) - 8.f) * xa.w
                  + ((float)((b >> 16) & 15) - 8.f) * xb.x + ((float)((b >> 20) & 15) - 8.f) * xb.y
                  + ((float)((b >> 24) & 15) - 8.f) * xb.z + ((float)((b >> 28) & 15) - 8.f) * xb.w;
        }
        acc += s * part;
    }
#pragma unroll
    for (int o = TPR / 2; o > 0; o >>= 1) acc += __shfl_xor(acc, o, TPR);
    return acc;
}

// top-8 of 256 logits + softmax over the 8 (one block of 256 threads)
__device__ void topk_softmax(const float* logits, int* sel, float* wts) {
    __shared__ float sv[256];
    __shared__ int si[256];
    __shared__ float best_v[TOPK];
    __shared__ int best_i[TOPK];
    int t = threadIdx.x;
    float mine = logits[t];
    for (int k = 0; k < TOPK; ++k) {
        sv[t] = mine; si[t] = t;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (t < s) {
                float a = sv[t], b = sv[t + s];
                int ia = si[t], ib = si[t + s];
                if (b > a || (b == a && ib < ia)) { sv[t] = b; si[t] = ib; }
            }
            __syncthreads();
        }
        if (t == 0) { best_v[k] = sv[0]; best_i[k] = si[0]; }
        __syncthreads();
        if (t == best_i[k]) mine = -INFINITY;
        __syncthreads();
    }
    if (t == 0) {
        float m = best_v[0], sum = 0.f, e[TOPK];
        for (int k = 0; k < TOPK; ++k) { e[k] = __expf(best_v[k] - m); sum += e[k]; }
        for (int k = 0; k < TOPK; ++k) { sel[k] = best_i[k]; wts[k] = e[k] / sum; }
    }
}

__device__ void rmsnorm_block(const float* y, float* out) {
    __shared__ float red[256];
    int t = threadIdx.x;
    float ss = 0.f;
    for (int i = t; i < D; i += 256) ss += y[i] * y[i];
    red[t] = ss;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (t < s) red[t] += red[t + s]; __syncthreads(); }
    float r = rsqrtf(red[0] / D + 1e-6f);
    for (int i = t; i < D; i += 256) out[i] = y[i] * r;
}

// ---------- C1: unfused, 7 launches ----------
extern "C" __global__ void __launch_bounds__(256) c1_router(Mat R, const float* x, float* logits) {
    int lane = threadIdx.x % 32, row = blockIdx.x * 8 + threadIdx.x / 32;
    float v = rowdot<32, D>(R.nib, R.sc, row, x, lane);
    if (lane == 0) logits[row] = v;
}
extern "C" __global__ void __launch_bounds__(256) c1_topk(const float* logits, int* sel, float* wts) { topk_softmax(logits, sel, wts); }
extern "C" __global__ void __launch_bounds__(256) c1_gateup(Mat GU, const int* sel, const float* x, float* gu) {
    int lane = threadIdx.x % 32, r = blockIdx.x * 8 + threadIdx.x / 32; // r in [0, 8*1024)
    int e = r / (2 * FF), lr = r % (2 * FF);
    float v = rowdot<32, D>(GU.nib, GU.sc, (size_t)sel[e] * 2 * FF + lr, x, lane);
    if (lane == 0) gu[r] = v;
}
extern "C" __global__ void __launch_bounds__(256) c1_silu(const float* gu, float* h) {
    int i = blockIdx.x * 256 + threadIdx.x; // [0, 8*512)
    int e = i / FF, j = i % FF;
    float g = gu[e * 2 * FF + 2 * j], u = gu[e * 2 * FF + 2 * j + 1];
    h[i] = g / (1.f + __expf(-g)) * u;
}
extern "C" __global__ void __launch_bounds__(256) c1_down(Mat DN, const int* sel, const float* h, float* dn) {
    int lane = threadIdx.x % 16, r = blockIdx.x * 16 + threadIdx.x / 16; // r in [0, 8*2048)
    int e = r / D, d = r % D;
    float v = rowdot<16, FF>(DN.nib, DN.sc, (size_t)sel[e] * D + d, h + e * FF, lane);
    if (lane == 0) dn[r] = v;
}
extern "C" __global__ void __launch_bounds__(256) c1_combine(const float* x, const float* dn, const float* wts, float* y) {
    int d = blockIdx.x * 256 + threadIdx.x;
    float acc = x[d];
    for (int e = 0; e < TOPK; ++e) acc += wts[e] * dn[e * D + d];
    y[d] = acc;
}
extern "C" __global__ void __launch_bounds__(256) c1_norm(const float* y, float* x) { rmsnorm_block(y, x); }

// ---------- C2: fused, 3 launches (last-block-done instead of grid sync) ----------
__device__ __forceinline__ bool last_block(unsigned* counter) {
    __shared__ bool am_last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned prev = atomicAdd(counter, 1u);
        am_last = (prev == gridDim.x - 1);
        if (am_last) *counter = 0;
    }
    __syncthreads();
    if (am_last) __threadfence();
    return am_last;
}

extern "C" __global__ void __launch_bounds__(256) c2_router_topk(Mat R, const float* x, float* logits, int* sel, float* wts, unsigned* counter) {
    int lane = threadIdx.x % 32, row = blockIdx.x * 8 + threadIdx.x / 32;
    float v = rowdot<32, D>(R.nib, R.sc, row, x, lane);
    if (lane == 0) logits[row] = v;
    if (last_block(counter)) {
        // re-read logits through L2 (volatile) after the fence
        __shared__ float lg[256];
        lg[threadIdx.x] = __builtin_nontemporal_load(logits + threadIdx.x);
        __syncthreads();
        topk_softmax(lg, sel, wts);
    }
}
// one wave per h element: gate row and up row share the input
extern "C" __global__ void __launch_bounds__(256) c2_gateup_silu(Mat GU, const int* sel, const float* x, float* h) {
    int lane = threadIdx.x % 32, i = blockIdx.x * 8 + threadIdx.x / 32; // [0, 8*512)
    int e = i / FF, j = i % FF;
    size_t base = (size_t)sel[e] * 2 * FF + 2 * j;
    float g = rowdot<32, D>(GU.nib, GU.sc, base, x, lane);
    float u = rowdot<32, D>(GU.nib, GU.sc, base + 1, x, lane);
    if (lane == 0) h[i] = g / (1.f + __expf(-g)) * u;
}
extern "C" __global__ void __launch_bounds__(256) c2_down_combine_norm(Mat DN, const int* sel, const float* wts, const float* h,
                                                                       float* x, float* y, unsigned* counter) {
    int lane = threadIdx.x % 16, d = blockIdx.x * 16 + threadIdx.x / 16; // [0, 2048)
    float acc = 0.f;
#pragma unroll
    for (int e = 0; e < TOPK; ++e) acc += wts[e] * rowdot<16, FF>(DN.nib, DN.sc, (size_t)sel[e] * D + d, h + e * FF, lane);
    if (lane == 0) y[d] = x[d] + acc;
    if (last_block(counter)) {
        __shared__ float yy[D];
        for (int i = threadIdx.x; i < D; i += 256) yy[i] = __builtin_nontemporal_load(y + i);
        __syncthreads();
        rmsnorm_block(yy, x);
    }
}

// ---------- C3: grid-wide barrier cost ----------
// (a) atomic-counter barrier (works on any backend when all blocks are resident)
extern "C" __global__ void __launch_bounds__(256) c3_atomic_barrier(unsigned* counter, int iters) {
    for (int it = 1; it <= iters; ++it) {
        __syncthreads();
        if (threadIdx.x == 0) {
            __threadfence();
            atomicAdd(counter, 1u);
            unsigned target = (unsigned)it * gridDim.x;
            while (__hip_atomic_load(counter, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < target) __builtin_amdgcn_s_sleep(1);
        }
        __syncthreads();
    }
}
// (b) cooperative-groups grid sync (needs hipModuleLaunchCooperativeKernel)
#include <hip/hip_cooperative_groups.h>
extern "C" __global__ void __launch_bounds__(256) c3_grid_sync(int iters, unsigned* out) {
    auto g = cooperative_groups::this_grid();
    for (int it = 0; it < iters; ++it) g.sync();
    if (blockIdx.x == 0 && threadIdx.x == 0) out[0] = iters;
}
