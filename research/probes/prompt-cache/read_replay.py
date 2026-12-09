"""Count exact repeated read payloads in the G2 stream and tokenize a reference-policy replay."""

import itertools
import json
import subprocess
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TRACE = ROOT / 'bench/results/G2-20261208'
CLI = ROOT / 'target/release/amd-engine'


def segmented_counts(texts):
    # The checked marker from the tokenizer replay separates BPE spans for one CLI invocation.
    marker = '<|im_start|>'
    assert all(marker not in s for s in texts)
    cmd = [CLI, 'tokenize', '--special', '-']
    def encode(s):
        return json.loads(subprocess.check_output(cmd, input=s, text=True))
    marker_id, = encode(marker)
    ids = encode(marker.join(texts))
    counts = [0]
    for token in ids:
        if token == marker_id:
            counts.append(0)
        else:
            counts[-1] += 1
    assert len(counts) == len(texts)
    return counts


def main():
    stream = list(map(json.loads, (TRACE / 'qwen.jsonl').read_text().splitlines()))
    requests = [r for r in map(json.loads, (TRACE / 'requests.jsonl').read_text().splitlines()) if 'usage' in r]
    calls = {b['id']: b for r in stream for b in r.get('message', {}).get('content', []) if b['type'] == 'tool_use'}
    batches = [list(g) for k, g in itertools.groupby(stream, key=lambda r: r['type']) if k == 'user']
    assert len(requests) == len(batches) + 1
    first = {}
    seen_in_epoch = set()
    duplicates = []
    summary = Counter()
    clear_turns = []
    for turn, (before, after, batch) in enumerate(zip(requests, requests[1:], batches), 2):
        assert after['messages'] - before['messages'] == 1 + len(batch)
        if after['cleared'] != before['cleared']:
            clear_turns.append(turn)
            seen_in_epoch.clear()
        for event in batch:
            result, = event['message']['content']
            call = calls[result['tool_use_id']]
            if call['name'] != 'read_file' or result['is_error']:
                continue
            body = result['content']
            summary['successful_reads'] += 1
            key = (json.dumps(call['input'], sort_keys=True), body)
            if key in first:
                summary['identical_repeats'] += 1
                summary['same_epoch_repeats'] += int(key in seen_in_epoch)
                summary['repeated_chars'] += len(body)
                prior = first[key]
                ref = f'Unchanged from read {prior}. Retrieve read {prior} for the full text.'
                duplicates.append((body, ref))
            else:
                first[key] = call['id']
            seen_in_epoch.add(key)
    counts = segmented_counts([s for pair in duplicates for s in pair])
    summary['original_repeat_body_tokens'] = sum(counts[::2])
    summary['reference_body_tokens'] = sum(counts[1::2])
    summary['net_body_tokens_if_originals_retained'] = sum(counts[::2]) - sum(counts[1::2])
    replies = [list(g) for k, g in itertools.groupby(stream, key=lambda r: r['type']) if k == 'assistant']
    assert len(replies) == len(requests)
    thinking = [(turn, block['thinking']) for turn, group in enumerate(replies, 1)
                for event in group for block in event['message']['content'] if block['type'] == 'thinking']
    by_turn = Counter()
    for (turn, _), n in zip(thinking, segmented_counts([body for _, body in thinking])):
        by_turn[turn] += n
    print(json.dumps({'matched_tool_batches': len(batches), 'history_clears_at_request': clear_turns, **summary,
                      'visible_thinking_body_tokens': sum(by_turn.values()),
                      'server_completion_tokens': sum(r['usage']['completion_tokens'] for r in requests),
                      'longest_visible_thinking': [
                          {'turn': t, 'body_tokens': n, 'request_s': requests[t-1]['total_s'],
                           'server_completion_tokens': requests[t-1]['usage']['completion_tokens']}
                          for t,n in by_turn.most_common(3)]}, indent=2))


if __name__ == '__main__':
    main()
