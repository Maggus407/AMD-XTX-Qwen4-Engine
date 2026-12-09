"""Verify an IQ4 byte lookup on the CPU. With --emit-c, print gfx1100 compiler probes."""

import argparse
import re
from itertools import product
from pathlib import Path


def codebook():
    root = Path(__file__).resolve().parents[2]
    source = (root / "kernels/mvr_iq4_xs.comp").read_text()
    match = re.search(r"const float KV\[16\] = float\[16\]\(([^)]+)\)", source)
    if not match:
        raise ValueError("could not locate the shader's IQ4 codebook")
    values = [float(item) for item in match[1].split(",")]
    if len(values) != 16 or any(not v.is_integer() or not -128 <= v <= 127 for v in values):
        raise ValueError("expected 16 signed byte values")
    return [int(v) & 255 for v in values]


def encode_halves(table):
    halves = [[0] * 8 for _ in range(2)]
    for i in reversed(range(8)):
        for half in range(2):
            if i < 4:
                other = halves[1 - half][2 * i + 1]
                mask = 255 if other & 128 else 0
            else:
                mask = 0 if i == 4 else 255
            halves[half][i] = table[8 * half + i] ^ mask
    return halves


def perm(hi, lo, selectors):
    """Model the four independent byte selectors in AMD V_PERM_B32."""
    data = (hi << 32) | lo
    out = 0
    for shift in range(0, 32, 8):
        index = (selectors >> shift) & 255
        if index < 8:
            value = (data >> (8 * index)) & 255
        elif index < 12:
            sign_bit = 16 * (index - 8) + 15
            value = 255 * ((data >> sign_bit) & 1)
        else:
            value = 0 if index == 12 else 255
        out |= value << shift
    return out


def words(table):
    return [int.from_bytes(bytes(table[i:i + 4]), "little") for i in range(0, len(table), 4)]


def c_functions(encoded, plain):
    a, b, c, d = (f"0x{x:08x}u" for x in encoded)
    w, x, y, z = (f"0x{v:08x}u" for v in plain)
    return f"""// Each input byte contains an index 0..15.
typedef unsigned int u32;
u32 xor_lookup(u32 q) {{
    return __builtin_amdgcn_perm({b}, {a}, q)
         ^ __builtin_amdgcn_perm({d}, {c}, q ^ 0x08080808u);
}}

u32 select_lookup(u32 q) {{
    u32 index = q & 0x07070707u;
    u32 low = __builtin_amdgcn_perm({x}, {w}, index);
    u32 high = __builtin_amdgcn_perm({z}, {y}, index);
    u32 mask = ((q >> 3) & 0x01010101u) * 255u;
    return (high & mask) | (low & ~mask);
}}

typedef float f32x4 __attribute__((ext_vector_type(4)));
typedef signed char i8x4 __attribute__((ext_vector_type(4)));
typedef const __attribute__((address_space(3))) float shared_float;

f32x4 xor_floats(u32 weights) {{
    u32 packed = xor_lookup(weights & 0x0f0f0f0fu);
    return __builtin_convertvector(__builtin_bit_cast(i8x4, packed), f32x4);
}}

f32x4 shared_floats(u32 weights, shared_float *table) {{
    return (f32x4){{table[weights & 15u], table[(weights >> 8) & 15u],
                    table[(weights >> 16) & 15u], table[(weights >> 24) & 15u]}};
}}"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emit-c", action="store_true", help="emit C for offline AMDGPU compilation")
    args = parser.parse_args()
    table = codebook()
    low, high = encode_halves(table)
    a, b, c, d = words(low + high)
    if args.emit_c:
        print(c_functions([a, b, c, d], words(table)))
        return
    for indices in product(range(16), repeat=4):
        q = int.from_bytes(bytes(indices), "little")
        actual = perm(b, a, q) ^ perm(d, c, q ^ 0x08080808)
        expected = int.from_bytes(bytes(table[i] for i in indices), "little")
        if actual != expected:
            raise AssertionError((indices, hex(actual), hex(expected)))
    print("65,536 of 65,536 packed index vectors matched the shader codebook.")
    print("Encoded words:", " ".join(f"{word:08x}" for word in (a, b, c, d)))


if __name__ == "__main__":
    main()
