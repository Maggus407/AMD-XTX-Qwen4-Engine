// Expert GEMM for the prefill (TODO 7.3): C[pair][m] = Σ_k W_e[m][k] · B[pair][k] for the pairs of one
// work item (one expert, ≤ 128 pairs in runs of 16), f16 operands on the WMMA path, f32 accumulation.
// Workgroup (item, row tile of 64 rows) = 8 waves; wave w owns 16 rows and up to 4 pair tiles (see main).
// The expert's weights are decoded once per workgroup, 256 columns at a time, into shared memory
// ([k-step][row][16] f16 = 32 KB; thread = one row × 64 columns), and every wave multiplies from there:
// nothing decoded goes through DRAM, and an expert is decoded once for all of its tokens.
// Weight type from an `inc/w16_*.glsl` included after this file. B = pair tiles from pf_moe_gather / pack16.
// SPLIT (spec constant 0): operands in two f16 parts (inc/f16split.glsl), 3 products, lo products in their
// own accumulators; the shared tile then holds 128 columns of hi and of lo parts.
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#include "wbuf.glsl"
layout(local_size_x = 256) in;
layout(constant_id = 0) const uint SPLIT = 0;
const bool WEIGHT_LO = SPLIT == 1u || SPLIT == 2u;
const bool ACTIVATION_LO = SPLIT == 1u || SPLIT == 3u;
// k-steps (16 columns each) per decoded block, and groups of 16 columns a thread decodes per block
const uint KS = WEIGHT_LO ? 8u : 16u;
const uint GPT = KS / 4u;
layout(push_constant, scalar) uniform P {
    uint64_t w;        // expert 0, row 0
    uint64_t w_stride; // bytes per expert
    U32Buf items;      // u32[items][4] from pf_moe_sort
    uint64_t b;        // f16 pair tiles
    uint64_t c;        // f32[pair][c_stride]
    uint row_bytes;
    uint K;            // multiple of 256
    uint c_stride;
    uint pad;
    uint64_t b_lo;     // lo pair tiles (SPLIT)
} p;
layout(buffer_reference, scalar, buffer_reference_align = 2) readonly buffer A16 { float16_t v[]; };
shared float16_t lds[KS * 64 * 16];
shared float16_t lds_lo[WEIGHT_LO ? KS * 64u * 16u : 1u];
#include "f16split.glsl"
float wq[16];
void w16(uint64_t ra, uint g);
void main() {
    uint item = gl_WorkGroupID.x, mt = gl_WorkGroupID.y;
    uint e = p.items.v[4u * item], first = p.items.v[4u * item + 1u], cnt = p.items.v[4u * item + 2u];
    if (cnt == 0u) return;                      // uniform per workgroup
    uint L = gl_LocalInvocationIndex, wave = L / 32u;
    // Jobs = (pair tile of 16, row tile of 16); wave w takes row tile w % 4 and the pair tiles w / 4,
    // w / 4 + 2, .. of the item, so an item of 16 pairs keeps 4 waves busy and one of 32 all 8 (one wave
    // per pair tile left 6 or 7 of the 8 idle through the products). Every accumulator still sums its
    // k-steps in order: results are bit-identical to that layout.
    uint it = wave & 3u, pb = wave >> 2, npt = cnt / 16u;
    uint nacc = npt > pb ? (npt - pb + 1u) / 2u : 0u;   // uniform per wave
    bool live = nacc != 0u;
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc[4], acl[4];
    [[unroll]] for (uint i = 0u; i < 4u; i++) {
        acc[i] = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
        acl[i] = acc[i];
    }
    uint64_t ra = p.w + uint64_t(e) * p.w_stride + uint64_t(mt * 64u + L / 4u) * uint64_t(p.row_bytes);
    A16 B = A16(p.b), BL = A16(p.b_lo);
    uint kg = p.K / 16u;
    uint pq[4], bo[4];
    [[unroll]] for (uint i = 0u; i < 4u; i++) {
        pq[i] = first + 16u * (pb + 2u * i);
        bo[i] = (pq[i] / 64u) * kg * 1024u + ((pq[i] % 64u) / 16u) * 256u;
    }
    for (uint kb = 0u; kb < kg / KS; kb++) {
        [[unroll]] for (uint j = 0u; j < GPT; j++) {
            uint ks = (L % 4u) * GPT + j;
            w16(ra, kb * KS + ks);
            [[unroll]] for (uint i = 0u; i < 8u; i++) {
                vec2 v = vec2(wq[2u * i], wq[2u * i + 1u]);
                vec2 hs = SPLIT != 0u ? split_hi(v) : v;
                precise vec2 r = v - hs;
                f16vec2 h = f16vec2(hs), l = f16vec2(r * LO_SCALE);
                uint o = (ks * 64u + L / 4u) * 16u + 2u * i;
                lds[o] = h.x;
                lds[o + 1u] = h.y;
                if (WEIGHT_LO) {
                    lds_lo[o] = l.x;
                    lds_lo[o + 1u] = l.y;
                }
            }
        }
        barrier();
        if (live) {
            for (uint ks = 0u; ks < KS; ks++) {
                coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> am, al;
                coopMatLoad(am, lds, (ks * 64u + 16u * it) * 16u, 16u, gl_CooperativeMatrixLayoutRowMajor);
                if (WEIGHT_LO)
                    coopMatLoad(al, lds_lo, (ks * 64u + 16u * it) * 16u, 16u, gl_CooperativeMatrixLayoutRowMajor);
                [[unroll]] for (uint i = 0u; i < 4u; i++) {
                    if (i < nacc) {
                        coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> bm, bl;
                        coopMatLoad(bm, B.v, bo[i] + (kb * KS + ks) * 1024u, 16u, gl_CooperativeMatrixLayoutColumnMajor);
                        acc[i] = coopMatMulAdd(am, bm, acc[i]);
                        if (ACTIVATION_LO) {
                            coopMatLoad(bl, BL.v, bo[i] + (kb * KS + ks) * 1024u, 16u, gl_CooperativeMatrixLayoutColumnMajor);
                            acl[i] = coopMatMulAdd(am, bl, acl[i]);
                        }
                        if (WEIGHT_LO) acl[i] = coopMatMulAdd(al, bm, acl[i]);
                    }
                }
            }
        }
        barrier();
    }
    if (live) {
        F32Buf C = F32Buf(p.c);
        [[unroll]] for (uint i = 0u; i < 4u; i++) {
            if (i < nacc) {
                if (SPLIT != 0u) acc[i] = acc[i] + acl[i] * (1.0 / LO_SCALE);
                coopMatStore(acc[i], C.v, pq[i] * p.c_stride + mt * 64u + 16u * it, p.c_stride, gl_CooperativeMatrixLayoutColumnMajor);
            }
        }
    }
}
