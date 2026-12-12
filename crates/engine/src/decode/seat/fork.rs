//! A sequence that starts as a copy of another resident sequence's prefix.

use super::*;

impl<'g> Decoder<'g> {
    /// Makes the decoder's sequence the first `len` positions of resident sequence `from`, which
    /// keeps everything it has: `len` must be one of its checkpoints ([`Decoder::seq_checkpoint_at`]).
    /// The cells and pooled keys are copied on the card (tiered: host block to host block, the ring
    /// fills on demand) and the state comes from the checkpoint; the decoder then stands at `len`
    /// with no checkpoints of its own, as after [`Decoder::unpark`] + [`Decoder::restore`].
    pub fn seq_fork(&mut self, from: usize, len: u32) -> Result<()> {
        assert!(len > 0 && from != self.seat);
        let mut src = self.seats[from].take().expect("a resident sequence");
        let r = self.fork_from(&mut src, len);
        self.seats[from] = Some(src);
        r
    }

    fn fork_from(&mut self, src: &mut Seat<'g>, len: u32) -> Result<()> {
        let c = self.cache_layout();
        let cell = AttnCache::cell_bytes(self.kv_q8);
        let (cells, pooled) = (u64::from(len) * cell, u64::from(len).div_ceil(4) * 256);
        let s = (src.slots.iter())
            .find(|s| s.len == len)
            .expect("no checkpoint at this length");
        let mut r = Ok(());
        if c.tiered() {
            // the source's host blocks are made to hold all of the prefix first
            for which in [tier::TRUNK, tier::MTP] {
                let mut t = src.tier[which];
                if let Some((a, b)) = t.sync(len) {
                    r = r.and_then(|_| {
                        self.tier_copy_on(&src.caches, &src.hosts, which, a, b, true)
                    });
                }
                src.tier[which] = t;
            }
        }
        let r = r.and_then(|_| {
            self.gpu.once(|r| {
                for (i, (dst, from)) in self.caches.iter().zip(&src.caches).enumerate() {
                    if c.tiered() {
                        r.copy(&src.hosts[i], c.hk(), &self.hosts[i], c.hk(), cells);
                        r.copy(&src.hosts[i], c.hv(), &self.hosts[i], c.hv(), cells);
                    } else {
                        r.copy(from, c.k(), dst, c.k(), cells);
                        r.copy(from, c.v(), dst, c.v(), cells);
                    }
                    r.copy(from, c.pooled(), dst, c.pooled(), pooled);
                }
            })
        });
        if c.tiered() {
            // whatever the copy did, the rings hold nothing of the sequence in host memory
            self.tier_replaced(len);
        }
        // the decoder's own checkpoints belong to the sequence that was replaced
        self.checkpoint_trim(0, true);
        (self.commit, self.awaiting) = (0, 0);
        self.step_first = None;
        self.h_src = HSrc::Lost;
        r?;
        Self::restore_slot(self.gpu, &self.ckpt_parts(), s)?;
        self.h_src = s.h_src;
        self.mtp_pos = s.mtp_pos;
        Ok(())
    }
}
