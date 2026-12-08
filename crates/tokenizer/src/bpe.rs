//! Ranked BPE merges over byte ranges in the encoded word.
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

pub(super) fn symbols<'a>(
    word: &'a str,
    ranks: &HashMap<String, HashMap<String, u32>>,
) -> impl Iterator<Item = &'a str> {
    let offsets: Vec<_> = word
        .char_indices()
        .map(|(i, _)| i)
        .chain(std::iter::once(word.len()))
        .collect();
    let n = offsets.len() - 1;
    let mut next: Vec<_> = (1..=n).collect();
    let mut prev: Vec<_> = (0..n).map(|i| i.wrapping_sub(1)).collect();
    let mut queue = BinaryHeap::new();
    let offer = |i: usize, next: &[usize], queue: &mut BinaryHeap<_>| {
        let j = next[i];
        if j < n {
            let end = next[j];
            if let Some(rank) = ranks
                .get(&word[offsets[i]..offsets[j]])
                .and_then(|r| r.get(&word[offsets[j]..offsets[end]]))
            {
                queue.push(Reverse((*rank, i, j, end)));
            }
        }
    };
    for i in 0..n {
        offer(i, &next, &mut queue);
    }
    while let Some(Reverse((_, i, j, end))) = queue.pop() {
        // Both queued ranges must still be live and unchanged.
        if next[i] != j || next[j] != end {
            continue;
        }
        next[i] = end;
        next[j] = usize::MAX;
        if end < n {
            prev[end] = i;
        }
        if i > 0 {
            offer(prev[i], &next, &mut queue);
        }
        offer(i, &next, &mut queue);
    }
    let mut i = 0;
    std::iter::from_fn(move || {
        let start = i;
        i = *next.get(i)?;
        Some(&word[offsets[start]..offsets[i]])
    })
}
