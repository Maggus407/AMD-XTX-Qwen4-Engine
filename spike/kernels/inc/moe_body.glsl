// C1/C2 MoE block (GLSL twin of moe.hip). STAGE selects the kernel. Pointers via buffer device address.
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_control_flow_attributes : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_KHR_memory_scope_semantics : require
#pragma use_vulkan_memory_model
layout(local_size_x = 256) in;
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer U4 { uvec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer SC { uint v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) buffer F4 { vec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer F32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) coherent buffer CF32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer I32 { int v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) coherent buffer CU32 { uint v[]; };
layout(push_constant) uniform P { uint64_t a0, a1, a2, a3, a4, a5, a6, a7, a8; };
#define D 2048u
#define FF 512u
#define TOPK 8

float dq8(uint b, vec4 xa, vec4 xb) {
    return (float((b      ) & 15u) - 8.0) * xa.x + (float((b >>  4) & 15u) - 8.0) * xa.y
         + (float((b >>  8) & 15u) - 8.0) * xa.z + (float((b >> 12) & 15u) - 8.0) * xa.w
         + (float((b >> 16) & 15u) - 8.0) * xb.x + (float((b >> 20) & 15u) - 8.0) * xb.y
         + (float((b >> 24) & 15u) - 8.0) * xb.z + (float((b >> 28) & 15u) - 8.0) * xb.w;
}
// x given as vec4 pointer + vec4 offset
#define DEF_ROWDOT(NAME, TPR, CH)                                                         \
float NAME(U4 nib, SC sc, uint row, F4 x, uint xo4, uint lane) {                          \
    float acc = 0.0;                                                                      \
    [[unroll]] for (uint c = lane; c < CH; c += TPR) {                                    \
        uvec4 q = nib.v[row * CH + c];                                                    \
        uint si = row * CH + c;                                                           \
        float s = unpackHalf2x16(sc.v[si >> 1])[si & 1u];                                 \
        uint o = xo4 + c * 8u;                                                            \
        acc += s * (dq8(q.x, x.v[o], x.v[o + 1u]) + dq8(q.y, x.v[o + 2u], x.v[o + 3u])     \
                  + dq8(q.z, x.v[o + 4u], x.v[o + 5u]) + dq8(q.w, x.v[o + 6u], x.v[o + 7u])); \
    }                                                                                     \
    [[unroll]] for (uint o = TPR / 2u; o > 0u; o >>= 1u) acc += subgroupShuffleXor(acc, o); \
    return acc;                                                                           \
}
DEF_ROWDOT(rowdot_d, 32u, 64u)
DEF_ROWDOT(rowdot_ff, 16u, 16u)

shared float sv[256];
shared int si_[256];
shared float best_v[TOPK];
shared int best_i[TOPK];
void topk_softmax(float mine, I32 sel, F32 wts) {
    uint t = gl_LocalInvocationID.x;
    for (int k = 0; k < TOPK; ++k) {
        sv[t] = mine; si_[t] = int(t);
        barrier();
        for (uint s = 128u; s > 0u; s >>= 1u) {
            if (t < s) {
                float a = sv[t], b = sv[t + s];
                int ia = si_[t], ib = si_[t + s];
                if (b > a || (b == a && ib < ia)) { sv[t] = b; si_[t] = ib; }
            }
            barrier();
        }
        if (t == 0u) { best_v[k] = sv[0]; best_i[k] = si_[0]; }
        barrier();
        if (int(t) == best_i[k]) mine = -1.0 / 0.0;
        barrier();
    }
    if (t == 0u) {
        float m = best_v[0], sum = 0.0; float e[TOPK];
        for (int k = 0; k < TOPK; ++k) { e[k] = exp(best_v[k] - m); sum += e[k]; }
        for (int k = 0; k < TOPK; ++k) { sel.v[k] = best_i[k]; wts.v[k] = e[k] / sum; }
    }
}
shared float red[256];
void rmsnorm_block(float yv[8], F32 outp) {   // thread t holds y[t + 256*i]
    uint t = gl_LocalInvocationID.x;
    float ss = 0.0;
    for (int i = 0; i < 8; ++i) ss += yv[i] * yv[i];
    red[t] = ss;
    barrier();
    for (uint s = 128u; s > 0u; s >>= 1u) { if (t < s) red[t] += red[t + s]; barrier(); }
    float r = inversesqrt(red[0] / float(D) + 1e-6);
    for (int i = 0; i < 8; ++i) outp.v[t + 256u * uint(i)] = yv[i] * r;
}
shared bool s_last;
bool last_block(CU32 ctr) {
    memoryBarrier(gl_ScopeQueueFamily, gl_StorageSemanticsBuffer, gl_SemanticsAcquireRelease);
    barrier();
    if (gl_LocalInvocationID.x == 0u) {
        uint prev = atomicAdd(ctr.v[0], 1u, gl_ScopeQueueFamily, gl_StorageSemanticsBuffer, gl_SemanticsAcquireRelease);
        s_last = prev == gl_NumWorkGroups.x - 1u;
        if (s_last) atomicStore(ctr.v[0], 0u, gl_ScopeQueueFamily, 0, 0);
    }
    barrier();
    if (s_last) memoryBarrier(gl_ScopeQueueFamily, gl_StorageSemanticsBuffer, gl_SemanticsAcquireRelease);
    return s_last;
}

void main() {
    uint t = gl_LocalInvocationID.x;
#if STAGE == 1   // c1_router: a0 nib a1 sc a2 x a3 logits
    uint lane = t % 32u, row = gl_WorkGroupID.x * 8u + t / 32u;
    float v = rowdot_d(U4(a0), SC(a1), row, F4(a2), 0u, lane);
    if (lane == 0u) F32(a3).v[row] = v;
#elif STAGE == 2 // c1_topk: a0 logits a1 sel a2 wts
    topk_softmax(F32(a0).v[t], I32(a1), F32(a2));
#elif STAGE == 3 // c1_gateup: a0 nib a1 sc a2 sel a3 x a4 gu
    uint lane = t % 32u, r = gl_WorkGroupID.x * 8u + t / 32u;
    uint e = r / (2u * FF), lr = r % (2u * FF);
    float v = rowdot_d(U4(a0), SC(a1), uint(I32(a2).v[e]) * 2u * FF + lr, F4(a3), 0u, lane);
    if (lane == 0u) F32(a4).v[r] = v;
#elif STAGE == 4 // c1_silu: a0 gu a1 h
    uint i = gl_GlobalInvocationID.x; uint e = i / FF, j = i % FF;
    float g = F32(a0).v[e * 2u * FF + 2u * j], u = F32(a0).v[e * 2u * FF + 2u * j + 1u];
    F32(a1).v[i] = g / (1.0 + exp(-g)) * u;
#elif STAGE == 5 // c1_down: a0 nib a1 sc a2 sel a3 h a4 dn
    uint lane = t % 16u, r = gl_WorkGroupID.x * 16u + t / 16u;
    uint e = r / D, d = r % D;
    float v = rowdot_ff(U4(a0), SC(a1), uint(I32(a2).v[e]) * D + d, F4(a3), e * FF / 4u, lane);
    if (lane == 0u) F32(a4).v[r] = v;
#elif STAGE == 6 // c1_combine: a0 x a1 dn a2 wts a3 y
    uint d = gl_GlobalInvocationID.x;
    float acc = F32(a0).v[d];
    for (uint e = 0u; e < 8u; ++e) acc += F32(a2).v[e] * F32(a1).v[e * D + d];
    F32(a3).v[d] = acc;
#elif STAGE == 7 // c1_norm: a0 y a1 x
    float yv[8]; for (int i = 0; i < 8; ++i) yv[i] = F32(a0).v[t + 256u * uint(i)];
    rmsnorm_block(yv, F32(a1));
#elif STAGE == 8 // c2_router_topk: a0 nib a1 sc a2 x a3 logits a4 sel a5 wts a6 counter
    uint lane = t % 32u, row = gl_WorkGroupID.x * 8u + t / 32u;
    float v = rowdot_d(U4(a0), SC(a1), row, F4(a2), 0u, lane);
    if (lane == 0u) CF32(a3).v[row] = v;
    if (last_block(CU32(a6))) topk_softmax(CF32(a3).v[t], I32(a4), F32(a5));
#elif STAGE == 9 // c2_gateup_silu: a0 nib a1 sc a2 sel a3 x a4 h
    uint lane = t % 32u, i = gl_WorkGroupID.x * 8u + t / 32u;
    uint e = i / FF, j = i % FF;
    uint base = uint(I32(a2).v[e]) * 2u * FF + 2u * j;
    float g = rowdot_d(U4(a0), SC(a1), base, F4(a3), 0u, lane);
    float u = rowdot_d(U4(a0), SC(a1), base + 1u, F4(a3), 0u, lane);
    if (lane == 0u) F32(a4).v[i] = g / (1.0 + exp(-g)) * u;
#elif STAGE == 10 // c2_down_combine_norm: a0 nib a1 sc a2 sel a3 wts a4 h a5 x a6 y a7 counter
    uint lane = t % 16u, d = gl_WorkGroupID.x * 16u + t / 16u;
    float acc = 0.0;
    [[unroll]] for (uint e = 0u; e < 8u; ++e)
        acc += F32(a3).v[e] * rowdot_ff(U4(a0), SC(a1), uint(I32(a2).v[e]) * D + d, F4(a4), e * FF / 4u, lane);
    if (lane == 0u) CF32(a6).v[d] = F32(a5).v[d] + acc;
    if (last_block(CU32(a7))) {
        float yv[8]; for (int i = 0; i < 8; ++i) yv[i] = CF32(a6).v[t + 256u * uint(i)];
        rmsnorm_block(yv, F32(a5));
    }
#elif STAGE == 11 // c3 atomic barrier: a0 counter, a1 iters
    uint iters = uint(a1);
    for (uint it = 1u; it <= iters; ++it) {
        barrier();
        if (t == 0u) {
            atomicAdd(CU32(a0).v[0], 1u, gl_ScopeQueueFamily, gl_StorageSemanticsBuffer, gl_SemanticsAcquireRelease);
            uint target = it * gl_NumWorkGroups.x;
            while (atomicLoad(CU32(a0).v[0], gl_ScopeQueueFamily, gl_StorageSemanticsBuffer, gl_SemanticsAcquire) < target) {}
        }
        barrier();
    }
#endif
}
