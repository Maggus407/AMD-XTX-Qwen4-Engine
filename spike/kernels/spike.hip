// Phase 1 spike kernels (HIP, gfx1100). Throw-away code.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

#define K 2048            // input width
#define ROW_NIB_BYTES (K / 2)   // 1024 B of nibbles per row
#define ROW_SCALES (K / 32)     // 64 f16 scales per row
#define ROW_U4 (ROW_NIB_BYTES / 16) // 64 uint4 chunks per row, one chunk = 32 weights = 1 block

extern "C" __global__ void k_empty() {}

// Dependent chain: one thread, reads a, writes b.
extern "C" __global__ void k_chain(const uint32_t* __restrict__ a, uint32_t* __restrict__ b) {
    if (threadIdx.x == 0) b[0] = a[0] + 1;
}

// Bandwidth roof: grid-stride read of n16 uint4, xor-sum, one write per block.
extern "C" __global__ void __launch_bounds__(256) k_bw(const uint4* __restrict__ p, size_t n16, uint32_t* __restrict__ out) {
    uint32_t acc = 0;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    for (; i + 3 * stride < n16; i += 4 * stride) {
        uint4 v0 = *(p + i);
        uint4 v1 = *(p + i + stride);
        uint4 v2 = *(p + i + 2 * stride);
        uint4 v3 = *(p + i + 3 * stride);
        acc ^= v0.x ^ v0.y ^ v0.z ^ v0.w ^ v1.x ^ v1.y ^ v1.z ^ v1.w ^ v2.x ^ v2.y ^ v2.z ^ v2.w ^ v3.x ^ v3.y ^ v3.z ^ v3.w;
    }
    for (; i < n16; i += stride) { uint4 v = p[i]; acc ^= v.x ^ v.y ^ v.z ^ v.w; }
    if (acc == 0x12345678u) out[blockIdx.x] = acc; // practically never; keeps loads alive
}

template <int W>
__device__ __forceinline__ float wave_sum(float v) {
#pragma unroll
    for (int o = W / 2; o > 0; o >>= 1) v += __shfl_xor(v, o, W);
    return v;
}

// 4-bit mat-vec. Weights: nib[row][1024 B], scales[row][64] f16, value = (nibble - 8) * scale.
// Byte j of a block holds weight 2j (low nibble) and 2j+1 (high nibble).
// TPR threads per row, 256 threads per block, rows = row0 + blockIdx.x * (256/TPR) + ...
template <int TPR>
__device__ __forceinline__ void matvec_f32(const uint4* __restrict__ nib, const __half* __restrict__ sc,
                                           const float* __restrict__ x, float* __restrict__ y,
                                           uint32_t row0, uint32_t nrows) {
    const int lane = threadIdx.x % TPR;
    const uint32_t row = row0 + blockIdx.x * (256 / TPR) + threadIdx.x / TPR;
    if (row >= nrows) return;
    const uint4* rn = nib + (size_t)row * ROW_U4;
    const __half* rs = sc + (size_t)row * ROW_SCALES;
    float acc = 0.f;
#pragma unroll
    for (int c = lane; c < ROW_U4; c += TPR) {
        uint4 q = *(rn + c);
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
    acc = wave_sum<TPR>(acc);
    if (lane == 0) y[row] = acc;
}

#define MV(TPR)                                                                                        \
    extern "C" __global__ void __launch_bounds__(256) k_mv_f32_t##TPR(const uint4* nib, const __half* sc, \
        const float* x, float* y, uint32_t row0, uint32_t nrows) { matvec_f32<TPR>(nib, sc, x, y, row0, nrows); }
MV(8) MV(16) MV(32) MV(64)

// Integer variant: x quantised to int8 per 32-block, xq[K] int8, xs[64] f32 scale, xsum[64] int (sum of xq per block).
// dot = sum_blocks s_w * s_x * (sum(u4 * x8) - 8 * sum(x8)), using sudot4 (unsigned weights, signed x).
template <int TPR>
__device__ __forceinline__ void matvec_i8(const uint4* __restrict__ nib, const __half* __restrict__ sc,
                                          const int8_t* __restrict__ xq, const float* __restrict__ xs,
                                          const int* __restrict__ xsum, float* __restrict__ y,
                                          uint32_t row0, uint32_t nrows) {
    const int lane = threadIdx.x % TPR;
    const uint32_t row = row0 + blockIdx.x * (256 / TPR) + threadIdx.x / TPR;
    if (row >= nrows) return;
    const uint4* rn = nib + (size_t)row * ROW_U4;
    const __half* rs = sc + (size_t)row * ROW_SCALES;
    float acc = 0.f;
#pragma unroll
    for (int c = lane; c < ROW_U4; c += TPR) {
        uint4 q = *(rn + c);
        const int* xv = (const int*)(xq + c * 32); // 8 ints = 32 int8, natural order
        uint32_t w[4] = {q.x, q.y, q.z, q.w};
        int d = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            // word k holds weights 8k..8k+7 interleaved lo/hi: bytes j -> weights (2j, 2j+1)
            uint32_t b = w[k];
            uint32_t lo = b & 0x0F0F0F0Fu;         // weights 8k+0,2,4,6
            uint32_t hi = (b >> 4) & 0x0F0F0F0Fu;  // weights 8k+1,3,5,7
            // x in natural order: xv[2k] = x[8k..8k+3], xv[2k+1] = x[8k+4..8k+7]
            // reorder to match: even = x0,x2,x4,x6 ; odd = x1,x3,x5,x7
            uint32_t xa = (uint32_t)xv[2 * k], xb = (uint32_t)xv[2 * k + 1];
            uint32_t xe = __builtin_amdgcn_perm(xb, xa, 0x06040200u);
            uint32_t xo = __builtin_amdgcn_perm(xb, xa, 0x07050301u);
            d = __builtin_amdgcn_sudot4(false, (int)lo, true, (int)xe, d, false);
            d = __builtin_amdgcn_sudot4(false, (int)hi, true, (int)xo, d, false);
        }
        acc += __half2float(rs[c]) * xs[c] * (float)(d - 8 * xsum[c]);
    }
    acc = wave_sum<TPR>(acc);
    if (lane == 0) y[row] = acc;
}

#define MVI(TPR)                                                                                        \
    extern "C" __global__ void __launch_bounds__(256) k_mv_i8_t##TPR(const uint4* nib, const __half* sc, \
        const int8_t* xq, const float* xs, const int* xsum, float* y, uint32_t row0, uint32_t nrows) {  \
        matvec_i8<TPR>(nib, sc, xq, xs, xsum, y, row0, nrows); }
MVI(16) MVI(32) MVI(64)

// ---------------- Day 2: WMMA ----------------
typedef _Float16 h16 __attribute__((ext_vector_type(16)));
typedef float f8v __attribute__((ext_vector_type(8)));
typedef int v2i __attribute__((ext_vector_type(2)));
typedef int v4i __attribute__((ext_vector_type(4)));
typedef int v8i __attribute__((ext_vector_type(8)));

// C[M][N] f32 = A[M][K] f16 * B[N][K]^T f16. 128 threads = 4 waves, block tile 64x64, wave tile 32x32.
// No LDS: identical structure to the GLSL coopmat kernel, so it compares codegen, not tuning effort.
extern "C" __global__ void __launch_bounds__(128) k_wmma_gemm(const _Float16* __restrict__ A, const _Float16* __restrict__ B,
                                                             float* __restrict__ C, int Mdim, int Ndim, int Kdim) {
    int wave = threadIdx.x / 32, lane = threadIdx.x % 32, r = lane % 16;
    int m0 = blockIdx.y * 64 + (wave / 2) * 32, n0 = blockIdx.x * 64 + (wave % 2) * 32;
    f8v c[2][2] = {};
    for (int k = 0; k < Kdim; k += 16) {
        h16 a[2], b[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) a[i] = *(const h16*)(A + (size_t)(m0 + 16 * i + r) * Kdim + k);
#pragma unroll
        for (int j = 0; j < 2; ++j) b[j] = *(const h16*)(B + (size_t)(n0 + 16 * j + r) * Kdim + k);
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int j = 0; j < 2; ++j) c[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a[i], b[j], c[i][j]);
    }
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int v = 0; v < 8; ++v) C[(size_t)(m0 + 16 * i + 2 * v + lane / 16) * Ndim + n0 + 16 * j + r] = c[i][j][v];
}

// Register-only WMMA issue rate: 4 independent accumulators, ITER iterations.
extern "C" __global__ void __launch_bounds__(256) k_wmma_peak_f16(float* out, int iters) {
    h16 a, b; for (int i = 0; i < 16; ++i) { a[i] = (_Float16)(threadIdx.x * 0.001f + i); b[i] = (_Float16)(i * 0.5f); }
    f8v c0 = {}, c1 = {}, c2 = {}, c3 = {};
    for (int it = 0; it < iters; ++it) {
        c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c0);
        c1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(b, a, c1);
        c2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, a, c2);
        c3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(b, b, c3);
    }
    float s = 0; for (int v = 0; v < 8; ++v) s += c0[v] + c1[v] + c2[v] + c3[v];
    if (s == 1234.5f) out[0] = s;
}
extern "C" __global__ void __launch_bounds__(256) k_wmma_peak_iu8(float* out, int iters) {
    v4i a = {(int)threadIdx.x, 3, 5, 7}, b = {1, 2, (int)threadIdx.x, 4};
    v8i c0 = {}, c1 = {}, c2 = {}, c3 = {};
    for (int it = 0; it < iters; ++it) {
        c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c0, false);
        c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, b, true, a, c1, false);
        c2 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, a, c2, false);
        c3 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, b, true, b, c3, false);
    }
    int s = 0; for (int v = 0; v < 8; ++v) s += c0[v] + c1[v] + c2[v] + c3[v];
    if (s == 12345) out[0] = s;
}
extern "C" __global__ void __launch_bounds__(256) k_wmma_peak_iu4(float* out, int iters) {
    v2i a = {(int)threadIdx.x, 3}, b = {1, (int)threadIdx.x};
    v8i c0 = {}, c1 = {}, c2 = {}, c3 = {};
    for (int it = 0; it < iters; ++it) {
        c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a, true, b, c0, false);
        c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, b, true, a, c1, false);
        c2 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a, true, a, c2, false);
        c3 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, b, true, b, c3, false);
    }
    int s = 0; for (int v = 0; v < 8; ++v) s += c0[v] + c1[v] + c2[v] + c3[v];
    if (s == 12345) out[0] = s;
}
