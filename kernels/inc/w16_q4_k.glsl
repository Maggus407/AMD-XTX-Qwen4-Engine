// Q4_K {f16 d, dmin; u8 scales[12]; u8 qs[128]} = 144 B per 256; groups as in w16_q5_k.glsl.
#include "kquant.glsl"
void w16(uint64_t ra, uint g) {
    uint sb = g >> 4, sg = g & 15u, P = sg >> 2, hi = (sg >> 1) & 1u, lh = sg & 1u;
    W128 w = W128(ra + uint64_t(144u * sb));
    uvec4 h = w.v[0], qs = w.v[1u + 2u * P + lh];
    vec2 dm = unpackHalf2x16(h.x);
    uint sc[3] = uint[3](h.y, h.z, h.w);
    uvec2 sm = scale_min_k4(2u * P + hi, sc);
    precise float d1 = dm.x * float(sm.x);
    precise float m1 = dm.y * float(sm.y);
    [[unroll]] for (uint i = 0u; i < 16u; i++) {
        uint by = (qs[i >> 2] >> (8u * (i & 3u))) & 255u;
        uint q = hi == 0u ? (by & 15u) : (by >> 4);
        precise float y = d1 * float(q) - m1;
        wq[i] = y;
    }
}
