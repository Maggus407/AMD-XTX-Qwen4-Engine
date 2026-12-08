// Shared pieces of the sampler kernels (TODO 4.10).
// A candidate is a u64 key: order-preserving f32 bits of the logit in the high word, ~token in the low word,
// so a larger key = a larger logit, and the lower token id on ties. Key 0 = empty slot (below -inf).
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

#define SAMPLE_SLICE 4096u  // logits per stage-1 workgroup, and candidates sorted by stage 2
#define SAMPLE_KEEP 64u     // candidates kept per workgroup (= the largest supported top_k)

uint64_t sample_key(float l, uint tok) {
    if (isnan(l)) return 0ul;
    uint b = floatBitsToUint(l);
    uint o = (b & 0x80000000u) != 0u ? ~b : (b | 0x80000000u);
    return (uint64_t(o) << 32) | uint64_t(~tok);
}
float sample_logit(uint64_t k) {
    uint o = uint(k >> 32);
    uint b = (o & 0x80000000u) != 0u ? (o & 0x7fffffffu) : ~o;
    return uintBitsToFloat(b);
}
uint sample_tok(uint64_t k) { return ~uint(k); }

shared uint64_t skeys[SAMPLE_SLICE];

// Bitonic sort of skeys, descending, by a 1024-thread workgroup. Ends with a barrier.
void sample_sort(uint lid) {
    for (uint k = 2u; k <= SAMPLE_SLICE; k <<= 1) {
        for (uint j = k >> 1; j > 0u; j >>= 1) {
            for (uint t = lid; t < SAMPLE_SLICE / 2u; t += 1024u) {
                uint i = 2u * j * (t / j) + (t % j);
                uint l = i + j;
                uint64_t a = skeys[i], b = skeys[l];
                bool desc = (i & k) == 0u;
                if ((a < b) == desc) { skeys[i] = b; skeys[l] = a; }
            }
            barrier();
        }
    }
}
