//! Prefill chunks of a prompt: their sizes, and how far they reach near the context's end.

use crate::decode::pf_max;

/// Text chunks below this many cells are left to quiet windows and steps. About 74 ms of a chunk do
/// not depend on its size (expert and dense weight decode, TODO 7.7), so few large chunks beat many
/// small, and below this the quiet windows are cheaper (≈ 2.3 ms per token).
pub(super) const CHUNK_MIN: usize = 40;

/// The chunks of a prompt of `np` tokens in a context of `ctx` cells, at most `pf` cells each.
pub(super) struct Chunks {
    np: usize,
    pf: usize,
    ctx: usize,
}

impl Chunks {
    pub(super) fn new(np: usize, ctx: usize) -> Chunks {
        Chunks {
            np,
            pf: pf_max() as usize,
            ctx,
        }
    }

    /// Cells of the chunk at `pos` ([`len`]).
    pub(super) fn at(&self, pos: usize) -> usize {
        len(pos, self.np, self.pf, self.ctx)
    }

    /// The fewest cells for which the chunk of `n` cells at `pos` goes through prefill: [`CHUNK_MIN`]
    /// — but a cut chunk whatever its size: it ends where the next one must start.
    pub(super) fn min(&self, pos: usize, n: usize) -> usize {
        let whole = (self.np - 1).saturating_sub(pos).min(self.pf);
        if n < whole { 1 } else { CHUNK_MIN }
    }

    /// How far chunks reach from `start` ([`end`]).
    pub(super) fn end(&self, start: usize) -> usize {
        end(start, self.np, self.pf, self.ctx)
    }
}

/// Whether a prefill chunk of `n` cells at `pos` fits a context of `ctx` cells: it is padded to 64
/// tokens and the padding must end inside the context (`Decoder::prefill_fits` without the size
/// limit).
fn fits(pos: usize, n: usize, ctx: usize) -> bool {
    n > 0 && pos + n.next_multiple_of(64) <= ctx
}

/// Cells of the chunk at `pos` of a prompt of `np` tokens: everything up to the last prompt token,
/// at most `pf` (a multiple of 64). Every later chunk then starts at `pos` modulo 64 and the last one
/// is padded to the same; where that padding would end beyond the context (a start that is no
/// multiple of 64 — a warm resume — and a prompt that ends near the context's end), the chunk is cut
/// at a multiple of 64 instead, from where everything fits.
fn len(pos: usize, np: usize, pf: usize, ctx: usize) -> usize {
    let n = (np - 1).saturating_sub(pos).min(pf);
    let last_end = np - 1 + (pos + 64 - (np - 1) % 64) % 64;
    match n.checked_sub((pos + n) % 64) {
        Some(cut) if cut > 0 && last_end > ctx => cut,
        _ => n,
    }
}

/// How far chunks reach from `start`: `np - 1`, or the cell from which none fits — fewer cells left
/// than reach the next multiple of 64, all of them in the context's last 63. Image cells go through
/// chunks only, so one behind that point cannot be decoded from this start.
fn end(start: usize, np: usize, pf: usize, ctx: usize) -> usize {
    let mut pos = start;
    while pos < np - 1 && fits(pos, len(pos, np, pf, ctx), ctx) {
        pos += len(pos, np, pf, ctx);
    }
    pos
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Chunks near the context's end (a warm resume starts anywhere): every chunk taken fits, and
    /// only a rest inside the context's last 63 cells is left to windows and steps.
    #[test]
    fn chunks_near_the_limit() {
        let (ctx, pf) = (4096, 1024);
        for np in [ctx - 200, ctx - 65, ctx - 64, ctx - 63, ctx - 1, ctx] {
            for start in (0..np - 1).filter(|s| s % 64 < 3 || s % 64 > 61 || s % 7 == 0) {
                let mut pos = start;
                while pos < np - 1 {
                    let n = len(pos, np, pf, ctx);
                    assert!((1..=pf).contains(&n) && pos + n < np);
                    if !fits(pos, n, ctx) {
                        break;
                    }
                    pos += n;
                }
                assert_eq!(pos, end(start, np, pf, ctx));
                // what no chunk takes: a start inside the context's last block
                assert!(pos == np - 1 || start > ctx - 64, "{start} {np}");
                // from a multiple of 64 everything goes through chunks, uncut
                if start % 64 == 0 {
                    assert_eq!(pos, np - 1);
                    assert_eq!(len(start, np, pf, ctx), (np - 1 - start).min(pf));
                }
            }
        }
        // the audit's case: 30 cells left from a start whose padding passes the end
        assert!(!fits(4096 - 42, 30, 4096));
        assert_eq!(end(4096 - 42, 4096 - 11, 1024, 4096), 4096 - 42);
        // further back the chunk is cut at a multiple of 64 and the rest fits
        assert_eq!(len(3900, 4095, 1024, 4096), 132);
        assert_eq!(end(3900, 4095, 1024, 4096), 4094);
        // a prompt that ends well inside the context: never cut
        assert_eq!(len(3900, 4000, 1024, 4096), 99);
    }
}
