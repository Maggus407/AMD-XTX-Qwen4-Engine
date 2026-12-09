"""Summarize the two order-balanced pairs of physical prefill runs."""

import json
import math
import sys
from pathlib import Path

DEPTHS = list(range(0, 6144, 1024))


def read_run(path):
    env, *rows, end = map(json.loads, path.read_text().splitlines())
    if env['type'] != 'env' or end['type'] != 'end' or end['error'] or end['rows'] != len(rows):
        raise ValueError(f'{path}: incomplete profile')
    times = {'wall': {}, 'gpu': {}}
    for row in rows:
        depth, profile = row['populated_tokens'], row['profile']
        if row['type'] != 'row' or row['prompt_n'] != 1024 or depth in times[profile]:
            raise ValueError(f'{path}: unexpected sample')
        if profile == 'wall':
            ms = row['wall_ms']
        else:
            target, = [k for k in row['kernels'] if k['label'] == 'gemm_exps_iq4_xs']
            if target['count'] <= 0:
                raise ValueError(f'{path}: missing IQ4 dispatches')
            ms = target['us'] / 1000
        if not (math.isfinite(ms) and ms > 0):
            raise ValueError(f'{path}: invalid duration')
        times[profile][depth] = ms
    if any(sorted(measured) != DEPTHS for measured in times.values()):
        raise ValueError(f'{path}: missing sample depth')
    return times


def main(directory):
    paths = sorted(directory.glob('[1-4]-*.jsonl'))
    arms = {'baseline': 'A', 'candidate': 'B'}
    labels = [arms[p.stem.split('-')[1]] for p in paths]
    if ''.join(labels) not in ('ABBA', 'BAAB'):
        raise ValueError(f'{directory}: expected a four-run balanced timing block')
    runs = [read_run(p) for p in paths]
    names = [f'{arm}{i}' for i, arm in enumerate(labels, 1)]
    pairs = [(labels.index('B', i, i+2), labels.index('A', i, i+2)) for i in (0, 2)]
    print('Each column is one process. A = baseline, B = candidate. Lower time is faster.')
    print('metric         depth ' + ''.join(f'{name + " ms":>11}' for name in names)
          + ''.join(f'{names[b] + "/" + names[a]:>10}' for b, a in pairs))
    for profile, label in [('wall', 'prefill wall'), ('gpu', 'IQ4 kernel')]:
        for depth in [*DEPTHS, 'sum']:
            ms = [sum(r[profile].values()) if depth == 'sum' else r[profile][depth] for r in runs]
            print(f'{label:<12} {depth:>7} ' + ''.join(f'{v:11.3f}' for v in ms)
                  + ''.join(f'{ms[b] / ms[a]:10.4f}' for b, a in pairs))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
