"""Check the final RADV NIR expressions that fill the prefill shader's FP16 weight tile."""

import argparse
import re
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from iq4_perm import codebook, perm

TABLE = [value if value < 128 else value - 256 for value in codebook()]
HALF = {n: int.from_bytes(struct.pack('<e', n), 'little') for n in TABLE}
STORES = [0, 16, 2048, 2064]
# Only these NIR operations are supported in the backward slice of the four stores.
EXPR = {
    'iand': '{} & {}', 'ixor': '{} ^ {}', 'ishl': '({} << {}) & 0xffffffff',
    'ushr': '{} >> {}', 'ubfe': '({} >> {}) & ((1 << {}) - 1)',
    'extract_u8': '({} >> (8 * {})) & 255', 'extract_u16': '({} >> (16 * {})) & 65535',
    'extract_i8': 'signed(({} >> (8 * {})) & 255)', '@load_constant': 'table[{} // 4]',
    'f2f16': 'half[{}]', 'i2f16': 'half[{}]', 'pack_32_2x16_split': '{} | ({} << 16)',
    'vec4': '({}, {}, {}, {})', 'byte_perm_amd': 'perm({}, {}, {})',
}


def evaluator(path, expected_lookups, expected_permutes):
    definitions, stores, inputs = {}, {}, {}
    nir = path.read_text().split('disasm:')[0]
    if (nir.count(' = @load_constant '), nir.count(' = byte_perm_amd ')) != (expected_lookups, expected_permutes):
        raise ValueError(f'{path}: compiled lookup did not match the expected control or candidate')
    for line in nir.splitlines():
        definition = re.search(r'^\s*\d+(?:x\d+)?\s+%(\d+) = (\S+) (.*)', line)
        if definition:
            name, op, args = definition.groups()
            definitions[name] = op, args
            if op == '@load_global_amd' and '32x4' in line and '(base=8,' in args:
                inputs[name] = len(inputs)
        store = re.search(r'@store_shared \(%(\d+), %\d+\) \(base=(\d+), .*wrmask=xyzw', line)
        if store:
            stores[int(store[2])] = store[1]
    if sorted(stores) != STORES or len(inputs) != 2:
        raise ValueError(f'{path}: unexpected weight-tile layout')

    statements, visited = [], set()

    def emit(name):
        if name in visited:
            return
        visited.add(name)
        op, args = definitions[name]
        if name in inputs:
            expression = f'words[{inputs[name]}]'
        elif op == 'load_const':
            expression = str(int(re.search(r'\(0x([\da-f]+)', args)[1], 16))
        else:
            values = []
            for source, channel in re.findall(r'%(\d+)(?:\.([xyzw]))?', args):
                emit(source)
                subscript = f'[{"xyzw".index(channel)}]' if channel else ''
                values.append(f'v{source}{subscript}')
            expression = EXPR[op].format(*values)
        statements.append(f'    v{name} = {expression}')

    for offset in STORES:
        emit(stores[offset])
    statements.append('    return ' + ', '.join('v' + stores[k] for k in STORES))
    # Generate straight-line code once. All expressions come from the whitelist
    # above, and dump-derived variable names are decimal SSA IDs only.
    scope = {'half': HALF, 'table': TABLE, 'perm': perm, 'signed': lambda x: x - 256 if x & 128 else x}
    exec('def run(words):\n' + '\n'.join(statements), scope)
    return scope['run']


def fixture(index):
    inputs, expected = [], []
    for half in range(2):
        words, weights = [], []
        for lane in range(4):
            # Odd multiplier gives each word all 16^4 active nibble vectors.
            n = (index * 40503 + 7919 * lane + 2129 * half) & 65535
            active = [(n >> (4 * i)) & 15 for i in range(4)]
            noise = n * 17 + 911 * lane + 3
            inactive = [(noise >> (4 * (3 - i))) & 15 for i in range(4)]
            byte_values = [(a << (4 * half)) | (b << (4 * (1 - half))) for a, b in zip(active, inactive)]
            words.append(int.from_bytes(bytes(byte_values), 'little'))
            weights.extend(HALF[TABLE[a]] for a in active)
        inputs.append(words)
        packed = [a | (b << 16) for a, b in zip(weights[::2], weights[1::2])]
        expected.extend((tuple(packed[:4]), tuple(packed[4:])))
    return inputs, tuple(expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    out = parser.parse_args().directory
    shaders = {
        'baseline': evaluator(out / 'baseline.log', 32, 0),
        'signed bytes': evaluator(out / 'byte.log', 0, 16),
        'direct FP16': evaluator(out / 'candidate.log', 0, 48),
    }
    for i in range(65536):
        inputs, expected = fixture(i)
        for name, run in shaders.items():
            if run(inputs) != expected:
                raise AssertionError(f'{name}: FP16 tile mismatch at input {i}')
    print('Control and both compiler variants each matched the reference on 2,097,152 FP16 weight values.')


if __name__ == '__main__':
    main()
