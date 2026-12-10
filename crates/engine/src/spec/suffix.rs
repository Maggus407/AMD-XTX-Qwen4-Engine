//! Request-local suffix index (TODO C2): proposes the continuation of the longest earlier occurrence of
//! the sequence's last 3–8 tokens, for the trunk to verify like MTP drafts.
//!
//! Fed with prompt tokens and committed tokens only — never with drafts that were not accepted (there is
//! no API for them). One hash map per gram length from the hash of the gram to the position of its last
//! token, most recent occurrence wins. Bounded by the sequence: at most one entry per position and gram
//! length; a proposal costs one lookup per gram length plus a comparison of at most [`KMAX`] tokens.
//! The grams ending at the last position are indexed lazily, so the sequence never matches itself.

use std::collections::HashMap;

/// Shortest and longest gram looked up.
pub const KMIN: usize = 3;
pub const KMAX: usize = 8;

/// A proposal: the matched gram length and the tokens that followed its earlier occurrence.
#[derive(Clone, Debug, PartialEq)]
pub struct Proposal {
    pub k: usize,
    pub tokens: Vec<u32>,
}

#[derive(Default)]
pub struct SuffixIndex {
    toks: Vec<u32>,
    /// `maps[k - KMIN]`: hash of the k tokens ending at e → e.
    maps: [HashMap<u64, u32>; KMAX - KMIN + 1],
    /// Grams ending before this position are in the maps.
    done: usize,
}

fn hash(t: &[u32]) -> u64 {
    t.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &x| {
        (h ^ x as u64).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

impl SuffixIndex {
    /// An index over `toks` with the work of its first proposal done (TODO C7: for a prompt, on a host
    /// thread beside the GPU). Proposals are those of an index fed the same tokens.
    pub fn over(toks: Vec<u32>) -> SuffixIndex {
        let mut s = SuffixIndex {
            toks,
            ..Default::default()
        };
        s.catch_up(s.toks.len().saturating_sub(1));
        s
    }

    /// Appends tokens that are part of the sequence (prompt or committed).
    pub fn feed(&mut self, toks: &[u32]) {
        self.toks.extend_from_slice(toks);
    }

    /// The sequence indexed so far.
    pub fn tokens(&self) -> &[u32] {
        &self.toks
    }

    pub fn len(&self) -> usize {
        self.toks.len()
    }

    pub fn is_empty(&self) -> bool {
        self.toks.is_empty()
    }

    /// Cuts the sequence back to `len` tokens (a request that resumes inside the old one). The maps are
    /// rebuilt on the next proposal.
    pub fn truncate(&mut self, len: usize) {
        if len < self.toks.len() {
            self.toks.truncate(len);
            if self.done > len.saturating_sub(1) {
                for m in &mut self.maps {
                    m.clear();
                }
                self.done = 0;
            }
        }
    }

    /// Indexes the grams ending at positions `done .. upto`.
    fn catch_up(&mut self, upto: usize) {
        for e in self.done..upto {
            for k in KMIN..=KMAX.min(e + 1) {
                self.maps[k - KMIN].insert(hash(&self.toks[e + 1 - k..=e]), e as u32);
            }
        }
        self.done = self.done.max(upto);
    }

    /// Up to `max` tokens that followed the most recent earlier occurrence of the longest suffix of
    /// [`KMIN`] ..= [`KMAX`] tokens; `None` without one.
    pub fn propose(&mut self, max: usize) -> Option<Proposal> {
        let n = self.toks.len();
        if n < KMIN + 1 || max == 0 {
            return None;
        }
        // everything but the grams ending at the last token, which would match themselves
        self.catch_up(n - 1);
        for k in (KMIN..=KMAX.min(n - 1)).rev() {
            let gram = &self.toks[n - k..];
            if let Some(&e) = self.maps[k - KMIN].get(&hash(gram)) {
                let e = e as usize;
                if self.toks[e + 1 - k..=e] == *gram {
                    let end = (e + 1 + max).min(n);
                    return Some(Proposal {
                        k,
                        tokens: self.toks[e + 1..end].to_vec(),
                    });
                }
            }
        }
        None
    }
}

/// Where the next token falls (TODO C4): copies pay off inside tool calls, rarely in thinking.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Region {
    Think = 0,
    Answer = 1,
    Call = 2,
}

impl Region {
    pub fn as_str(self) -> &'static str {
        match self {
            Region::Think => "think",
            Region::Answer => "answer",
            Region::Call => "call",
        }
    }
}

/// When a suffix proposal replaces the MTP drafts of a round (TODO C4).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SuffixPolicy {
    /// Shortest match that is used, per [`Region`] (thinking, answer, tool call); `None` = never.
    pub min_k: [Option<usize>; 3],
    /// Token ids of `<think>`, `</think>`, `<tool_call>`, `</tool_call>`; without them every position is
    /// [`Region::Answer`].
    pub marks: Option<[u32; 4]>,
    /// Depth policy of MTP rounds inside a tool call ([`Region::Call`]) instead of the request's (TODO Z6);
    /// `None` = the same everywhere. Z5: depth 3 + 0.5 / 1 / 2 commits 9.8–9.9 % more tokens per ms than
    /// depth 2 + 0.5 / 1 in MTP rounds of tool calls, −1 … +0.2 % in thinking, −2.5 % in answer text.
    pub call_depth: Option<super::Depth>,
}

impl SuffixPolicy {
    /// Thinking never, answer text from 8 matched tokens, tool calls from 6. First from C1's replay and
    /// C3's costs (a 3-draft suffix round must commit more tokens than MTP does in the same ≈ 11 ms), then
    /// measured per class against the MTP time of the same tokens on the MTP block of 2026-12-07 (TODO M2,
    /// `bench/results/M2-20261207/`): tool calls from 6 take 0.86–0.90 of MTP's time, 4 ties, 3 and 5
    /// lose; thinking loses at every length. Answer text had too few rounds to move its bar.
    pub const AUTO: [Option<usize>; 3] = [None, Some(8), Some(6)];

    /// The same match length everywhere, no regions (`--suffix K`).
    pub fn uniform(k: usize) -> SuffixPolicy {
        SuffixPolicy {
            min_k: [Some(k); 3],
            marks: None,
            call_depth: None,
        }
    }

    /// Inside a tool call MTP rounds draft 3 and verify them by these margins (TODO Z6, part of `auto`
    /// since 2026-12-10): through the endpoint qwen-toolcall +1.6 %, qwen-patch +0.9 %, prose unchanged,
    /// the same text (`bench/results/Z6-20261210/`).
    pub const CALL_MARGINS: [f32; 3] = [0.5, 1.0, 2.0];

    /// [`SuffixPolicy::AUTO`] and [`SuffixPolicy::CALL_MARGINS`] with the marker ids.
    pub fn auto(marks: [u32; 4]) -> SuffixPolicy {
        SuffixPolicy {
            min_k: Self::AUTO,
            marks: Some(marks),
            call_depth: Some(super::Depth::Margins3(Self::CALL_MARGINS)),
        }
    }

    /// The depth policy of an MTP round in `region` ([`SuffixPolicy::call_depth`] inside a tool call, TODO
    /// Z6), else `base`.
    pub fn depth(&self, region: Region, base: super::Depth) -> super::Depth {
        self.call_depth
            .filter(|_| region == Region::Call)
            .unwrap_or(base)
    }

    /// The region after `toks`, starting from `r`.
    pub fn track(&self, mut r: Region, toks: &[u32]) -> Region {
        if let Some([think, think_end, call, call_end]) = self.marks {
            for &t in toks {
                if t == think {
                    r = Region::Think;
                } else if t == call {
                    r = Region::Call;
                } else if t == think_end || t == call_end {
                    r = Region::Answer;
                }
            }
        }
        r
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn regions() {
        let p = SuffixPolicy::auto([10, 11, 12, 13]);
        let r = |toks: &[u32]| p.track(Region::Answer, toks);
        // a thinking prompt ends inside <think>; thinking off renders an empty block
        assert_eq!(r(&[1, 10, 2]), Region::Think);
        assert_eq!(r(&[1, 10, 11, 2]), Region::Answer);
        assert_eq!(r(&[10, 11, 5, 12, 6, 6]), Region::Call);
        assert_eq!(r(&[10, 11, 12, 6, 13, 7]), Region::Answer);
        // earlier turns do not count, the last marker does
        assert_eq!(r(&[12, 13, 10]), Region::Think);
        assert_eq!(p.min_k[Region::Think as usize], None);
        assert_eq!(p.min_k[Region::Call as usize], Some(6));
        let u = SuffixPolicy::uniform(5);
        assert_eq!(u.track(Region::Answer, &[10, 12]), Region::Answer);
        assert_eq!(u.min_k, [Some(5); 3]);
    }

    #[test]
    fn longest_most_recent_match() {
        let mut s = SuffixIndex::default();
        // "1 2 3 4 9" then "5 2 3 4 7", then "2 3 4": the 3-gram 2 3 4 last continued with 7
        s.feed(&[1, 2, 3, 4, 9, 5, 2, 3, 4, 7, 6, 2, 3, 4]);
        assert_eq!(
            s.propose(3),
            Some(Proposal {
                k: 3,
                tokens: vec![7, 6, 2]
            })
        );
        // a longer suffix wins over a more recent short one: "1 2 3 4" only occurs at the start
        let mut s = SuffixIndex::default();
        s.feed(&[1, 2, 3, 4, 9, 8, 5, 2, 3, 4, 7, 0, 1, 2, 3, 4]);
        assert_eq!(
            s.propose(2),
            Some(Proposal {
                k: 4,
                tokens: vec![9, 8]
            })
        );
    }

    #[test]
    fn no_self_match_and_bounds() {
        let mut s = SuffixIndex::default();
        s.feed(&[1, 2, 3]);
        assert_eq!(s.propose(4), None);
        s.feed(&[4]);
        assert_eq!(
            s.propose(4),
            None,
            "the suffix itself is not an earlier occurrence"
        );
        // a repeated token: 5 5 5 5 → the gram 5 5 5 ending at position 2 continues with one 5
        let mut s = SuffixIndex::default();
        s.feed(&[5, 5, 5, 5]);
        assert_eq!(
            s.propose(8),
            Some(Proposal {
                k: 3,
                tokens: vec![5]
            })
        );
        assert_eq!(s.propose(0), None);
    }

    /// Cost at the serving context: 131,072 tokens of a repetitive stream fed one by one with a
    /// proposal after each (`--release -- --ignored --nocapture`).
    #[test]
    #[ignore = "timing"]
    fn cost_at_full_context() {
        let n = 131_072usize;
        let toks: Vec<u32> = (0..n as u64)
            .map(|i| ((i * 2_654_435_761) >> 7) as u32 % 4000)
            .collect();
        let mut s = SuffixIndex::default();
        let t = std::time::Instant::now();
        let mut hits = 0;
        for &x in &toks {
            s.feed(&[x]);
            hits += s.propose(8).is_some() as usize;
        }
        let per = t.elapsed().as_secs_f64() / n as f64;
        for m in [12_557, n] {
            let t = std::time::Instant::now();
            let ix = SuffixIndex::over(toks[..m].to_vec());
            let ms = 1e3 * t.elapsed().as_secs_f64();
            println!("index over {} tokens: {ms:.2} ms", ix.len());
        }
        let t = std::time::Instant::now();
        s.truncate(n / 2);
        s.propose(8);
        println!(
            "{:.2} µs per token (feed + propose), {hits} hits; rebuild of {} tokens after a cut {:.1} ms",
            1e6 * per,
            n / 2,
            1e3 * t.elapsed().as_secs_f64()
        );
    }

    #[test]
    fn over_equals_feed() {
        let toks: Vec<u32> = (0..3000u64)
            .map(|i| ((i * 2_654_435_761) >> 7) as u32 % 12)
            .collect();
        for cut in [0, 1, 3, 4, 9, 1500, 2999] {
            let (mut a, mut b) = (
                SuffixIndex::over(toks[..cut].to_vec()),
                SuffixIndex::default(),
            );
            b.feed(&toks[..cut]);
            let mut hits = 0;
            for &t in &toks[cut..] {
                let (pa, pb) = (a.propose(3), b.propose(3));
                assert_eq!(pa, pb, "cut {cut}, length {}", a.len());
                hits += pa.is_some() as usize;
                a.feed(&[t]);
                b.feed(&[t]);
            }
            assert!(cut > 2000 || hits > 1000, "cut {cut}: {hits} proposals");
        }
    }

    #[test]
    fn feed_after_propose_and_truncate() {
        let mut s = SuffixIndex::default();
        s.feed(&[1, 2, 3, 4, 5, 6]);
        assert_eq!(s.propose(2), None);
        s.feed(&[1, 2, 3]);
        assert_eq!(
            s.propose(2),
            Some(Proposal {
                k: 3,
                tokens: vec![4, 5]
            })
        );
        s.feed(&[4]);
        assert_eq!(
            s.propose(9),
            Some(Proposal {
                k: 4,
                tokens: vec![5, 6, 1, 2, 3, 4]
            })
        );
        // back to before the repeat: nothing to match, and the old grams are gone
        s.truncate(6);
        assert_eq!(s.propose(2), None);
        s.feed(&[9, 1, 2, 3]);
        assert_eq!(
            s.propose(1),
            Some(Proposal {
                k: 3,
                tokens: vec![4]
            })
        );
    }
}
