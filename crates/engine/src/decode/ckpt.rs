//! Checkpoints of the sequence state and parking in host memory.

use super::*;

/// Checkpoint slots per sequence ([`Decoder::checkpoint`]; 66 MB of host memory each).
pub const CKPT_SLOTS: usize = 48;
/// Host memory left free by checkpoints, parked sequences and the host blocks of a tiered cache.
pub(super) const HOST_KEEP: u64 = 4 << 30;

/// One checkpoint: the copies of [`Decoder::ckpt_parts`] and the bookkeeping that goes with them.
pub(super) struct Slot {
    len: u32,
    h_src: HSrc,
    mtp_pos: u32,
    pub(super) buf: Buffer,
}

/// A sequence moved out of the decoder ([`Decoder::park`]). Give it back to [`Decoder::unpark`] or
/// [`Decoder::unpark_drop`]: it owns host memory.
pub struct Parked {
    len: u32,
    kv: Vec<Buffer>,
    slots: Vec<Slot>,
}

impl Parked {
    /// Positions held.
    pub fn len(&self) -> u32 {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    /// Sequence length of the latest checkpoint at or before `max`, if any.
    pub fn checkpoint_at(&self, max: u32) -> Option<u32> {
        self.slots.iter().rev().map(|s| s.len).find(|&l| l <= max)
    }
    /// Host bytes held.
    pub fn bytes(&self) -> u64 {
        self.kv
            .iter()
            .chain(self.slots.iter().map(|s| &s.buf))
            .map(|b| b.size)
            .sum()
    }
}

impl<'g> Decoder<'g> {
    /// (source buffer, offset, bytes) of everything that cannot be cut back to an earlier sequence
    /// length: GDN states + conv windows, the PLE conv history, the final residual (the MTP block's
    /// hidden row of the last position) and the raw-key ring of every attention cache (trunk + MTP).
    /// K/V cells and pooled indexer keys need no copy: what lies beyond the sequence is rewritten
    /// before it is read, and a pooled key is rebuilt from the ring when its block closes.
    pub(super) fn ckpt_parts(&self) -> Vec<(&Buffer, u64, u64)> {
        let sc = &self.scratch.buffer;
        let mut v = vec![
            (&self.states.buffer, 0, self.states.buffer.size),
            (sc, self.ple_win - sc.addr, WIN_BYTES),
            (sc, self.res_final - sc.addr, 8192 * 4),
        ];
        let c = self.cache_layout();
        for b in &self.caches {
            v.push((b, c.ring(), 8 * 128 * 2));
        }
        v
    }

    /// Saves the recurrent state of the sequence as it is now (TODO 7.0 / 7.6) in a checkpoint slot
    /// (66 MB of host memory, one GPU copy). `len` = the sequence length, i.e. the position the next step
    /// decodes. [`Decoder::restore`] brings the decoder back to this point however far the sequence has
    /// grown since. At most [`CKPT_SLOTS`] are kept: when they are full, the one whose loss leaves the
    /// smallest gap goes (never the newest).
    ///
    /// Works after a reset, a step, a prefill chunk or an accepted window. The decoder is left in the
    /// form a plain step leaves it in — window columns committed, the hidden row of position `len - 1`
    /// in the step's final residual — which is also what `restore` re-creates, so decoding continues
    /// the same way from here whether or not a restore happened in between. After a window the MTP cache
    /// is one catch-up behind: `mtp_tok` = the token at position `len` if the MTP cache is in use (its
    /// cell is written as a by-product and rewritten by the next draft), `None` if it is not.
    pub fn checkpoint(&mut self, len: u32, mtp_tok: Option<u32>) -> Result<()> {
        assert_eq!(self.awaiting, 0, "accept() the last window first");
        let sc = &self.scratch.buffer;
        let dst = self.res_final - sc.addr;
        match self.h_src {
            HSrc::Zero => assert_eq!(len, 0),
            HSrc::Plain { next } => assert_eq!(len, next, "checkpoint at the sequence end"),
            HSrc::Chunk { next } => {
                assert_eq!(len, next, "checkpoint at the sequence end");
                let pf = self.pf.as_ref().unwrap();
                let src = self.pf_last.1 + (self.pf_last.0 as u64 - 1) * 8192 * 4 - pf.buf.addr;
                self.gpu.once(|r| r.copy(&pf.buf, src, sc, dst, 8192 * 4))?;
                self.h_src = HSrc::Plain { next };
            }
            HSrc::Win { pos0, n } => {
                assert_eq!(len, pos0 + n, "checkpoint at the sequence end");
                if let Some(tok) = mtp_tok {
                    self.draft(tok, len, 0)?;
                    self.mtp_pos = len;
                }
                let (sc, ws) = (&self.scratch.buffer, &self.wscratch.buffer);
                let src = self.win_last.1 + (n as u64 - 1) * 8192 * 4 - ws.addr;
                self.gpu.once(|r| r.copy(ws, src, sc, dst, 8192 * 4))?;
                self.h_src = HSrc::Plain { next: len };
            }
            // no hidden row (a chunk without MTP cells): fine as long as nobody drafts
            HSrc::Lost => {}
        }
        self.flush()?;
        let buf = match self.slots.iter().position(|s| s.len == len) {
            Some(i) => self.slots.remove(i).buf,
            None => {
                if self.slots.len() >= CKPT_SLOTS {
                    // the slot whose removal joins the two smallest neighbouring gaps
                    let l = |i: usize| self.slots[i].len;
                    let i = (0..self.slots.len() - 1)
                        .min_by_key(|&i| l(i + 1) - if i == 0 { 0 } else { l(i - 1) })
                        .unwrap();
                    let b = self.slots.remove(i).buf;
                    self.slot_free.push(b);
                }
                match self.slot_free.pop() {
                    Some(b) => b,
                    None => {
                        let n: u64 = self.ckpt_parts().iter().map(|p| p.2).sum();
                        self.gpu.check_budget(Heap::Host, n, HOST_KEEP)?;
                        self.gpu.buffer(Heap::Host, n)?
                    }
                }
            }
        };
        let parts = self.ckpt_parts();
        let r = self.gpu.once(|r| {
            let mut o = 0;
            for (b, off, n) in &parts {
                r.copy(b, *off, &buf, o, *n);
                o += n;
            }
        });
        if let Err(e) = r {
            self.slot_free.push(buf);
            return Err(e);
        }
        let s = Slot {
            len,
            h_src: self.h_src,
            mtp_pos: self.mtp_pos,
            buf,
        };
        let at = self.slots.partition_point(|x| x.len < len);
        self.slots.insert(at, s);
        Ok(())
    }

    /// Sequence length of the latest checkpoint at or before `max`, if any.
    pub fn checkpoint_at(&self, max: u32) -> Option<u32> {
        self.slots.iter().rev().map(|s| s.len).find(|&l| l <= max)
    }

    /// Sequence lengths of the checkpoints held, ascending.
    pub fn checkpoints(&self) -> Vec<u32> {
        self.slots.iter().map(|s| s.len).collect()
    }

    /// Drops the checkpoints beyond `len` (with `at`: the one at `len` too): call it when the sequence
    /// leaves the old one at `len`, they are no longer prefixes of it.
    pub fn checkpoint_trim(&mut self, len: u32, at: bool) {
        let keep = self
            .slots
            .partition_point(|s| s.len < len || (!at && s.len == len));
        for s in self.slots.drain(keep..) {
            self.slot_free.push(s.buf);
        }
    }

    /// Drops the checkpoint at `len`, if there is one.
    pub fn checkpoint_drop(&mut self, len: u32) {
        if let Some(i) = self.slots.iter().position(|s| s.len == len) {
            let b = self.slots.remove(i).buf;
            self.slot_free.push(b);
        }
    }

    /// Cuts the sequence back to the checkpoint at `len` ([`Decoder::checkpoint_at`]): the next step
    /// decodes that position, exactly as if the later tokens had never been decoded (pending window
    /// columns are dropped). Checkpoints stay; drop the later ones with [`Decoder::checkpoint_trim`] if
    /// the sequence continues differently.
    pub fn restore(&mut self, len: u32) -> Result<()> {
        let s = self
            .slots
            .iter()
            .find(|s| s.len == len)
            .expect("no checkpoint at this length");
        Self::restore_slot(self.gpu, &self.ckpt_parts(), s)?;
        self.commit = 0;
        self.awaiting = 0;
        self.h_src = s.h_src;
        self.mtp_pos = s.mtp_pos;
        Ok(())
    }

    /// [`Decoder::restore`] from a checkpoint of a sequence that was just parked: the decoder still
    /// holds its cells, so a new sequence that shares the first `len` tokens can start there.
    pub fn restore_from(&mut self, p: &Parked, len: u32) -> Result<()> {
        let s = p
            .slots
            .iter()
            .find(|s| s.len == len)
            .expect("no checkpoint at this length");
        Self::restore_slot(self.gpu, &self.ckpt_parts(), s)?;
        self.commit = 0;
        self.awaiting = 0;
        self.h_src = s.h_src;
        self.mtp_pos = s.mtp_pos;
        Ok(())
    }

    pub(super) fn restore_slot(gpu: &Gpu, parts: &[(&Buffer, u64, u64)], s: &Slot) -> Result<()> {
        gpu.once(|r| {
            let mut o = 0;
            for (b, off, n) in parts {
                r.copy(&s.buf, o, b, *off, *n);
                o += n;
            }
        })
    }

    /// Bytes per sequence position that [`Decoder::park`] copies (K/V cells and pooled keys of all caches).
    pub fn park_bytes_per_token(&self) -> u64 {
        self.caches.len() as u64 * (2 * AttnCache::cell_bytes(self.kv_q8) + 64)
    }

    fn parked_cache_layout(&self, len: u32) -> (u64, u64) {
        (
            u64::from(len) * AttnCache::cell_bytes(self.kv_q8),
            u64::from(len).div_ceil(4) * 256,
        )
    }

    pub(crate) fn park_size(&self, len: u32) -> u64 {
        let (cells, pooled) = self.parked_cache_layout(len);
        (2 * cells + pooled) * self.caches.len() as u64
            + self
                .slots
                .iter()
                .filter(|s| s.len <= len)
                .map(|s| s.buf.size)
                .sum::<u64>()
    }

    /// Copies everything the decoder holds of the first `len` positions into host memory (TODO 7.6): the
    /// K/V cells and pooled indexer keys of every attention cache (trunk and MTP, 12.7 KB per position
    /// with Q8_0 cells) — and hands over the checkpoints up to `len`, which carry the rest (recurrent
    /// state, raw-key rings). The decoder keeps its state but has no checkpoints afterwards. A parked
    /// sequence can be resumed at any of its checkpoints, so take one at `len` first if its end matters.
    /// Fails with `OutOfBudget` when host memory is short; nothing is changed then.
    pub fn park(&mut self, len: u32) -> Result<Parked> {
        assert!(len > 0);
        let c = self.cache_layout();
        let (cells, pooled) = self.parked_cache_layout(len);
        let n = 2 * cells + pooled;
        self.gpu
            .check_budget(Heap::Host, n * self.caches.len() as u64, HOST_KEEP)?;
        let mut kv = Vec::new();
        for _ in &self.caches {
            match self.gpu.buffer(Heap::Host, n) {
                Ok(b) => kv.push(b),
                Err(e) => {
                    for b in kv {
                        self.gpu.free(b);
                    }
                    return Err(e);
                }
            }
        }
        // tiered: the cells come from host memory, which is made to hold all of them first
        let synced = if c.tiered() {
            self.tier_sync(len)
        } else {
            Ok(())
        };
        let r = synced.and_then(|_| {
            self.gpu.once(|r| {
                for (i, (src, dst)) in self.caches.iter().zip(&kv).enumerate() {
                    if c.tiered() {
                        r.copy(&self.hosts[i], c.hk(), dst, 0, cells);
                        r.copy(&self.hosts[i], c.hv(), dst, cells, cells);
                    } else {
                        r.copy(src, c.k(), dst, 0, cells);
                        r.copy(src, c.v(), dst, cells, cells);
                    }
                    r.copy(src, c.pooled(), dst, 2 * cells, pooled);
                }
            })
        });
        if let Err(e) = r {
            for b in kv {
                self.gpu.free(b);
            }
            return Err(e);
        }
        self.checkpoint_trim(len, false);
        Ok(Parked {
            len,
            kv,
            slots: std::mem::take(&mut self.slots),
        })
    }

    /// Puts a parked sequence back in place of the current one, whose checkpoints are dropped. The
    /// decoder then stands nowhere: [`Decoder::restore`] one of the parked checkpoints next.
    pub fn unpark(&mut self, p: Parked) -> Result<()> {
        let len = p.len;
        self.unpark_prefix(p, len)
    }

    pub(crate) fn unpark_prefix(&mut self, p: Parked, len: u32) -> Result<()> {
        assert!(len > 0 && len <= p.len);
        let c = self.cache_layout();
        let (stride, full_pooled) = self.parked_cache_layout(p.len);
        let (cells, pooled) = self.parked_cache_layout(len);
        assert_eq!(p.kv.len(), self.caches.len());
        assert_eq!(
            p.kv[0].size,
            2 * stride + full_pooled,
            "parked by another decoder"
        );
        let r = self.gpu.once(|r| {
            for (i, (dst, src)) in self.caches.iter().zip(&p.kv).enumerate() {
                if c.tiered() {
                    r.copy(src, 0, &self.hosts[i], c.hk(), cells);
                    r.copy(src, stride, &self.hosts[i], c.hv(), cells);
                } else {
                    r.copy(src, 0, dst, c.k(), cells);
                    r.copy(src, stride, dst, c.v(), cells);
                }
                r.copy(src, 2 * stride, dst, c.pooled(), pooled);
            }
        });
        if c.tiered() {
            // whatever the copy did, the rings hold nothing of the sequence in host memory
            self.tier_replaced(len);
        }
        self.checkpoint_trim(0, true);
        self.commit = 0;
        self.awaiting = 0;
        self.h_src = HSrc::Lost;
        for b in p.kv {
            self.gpu.free(b);
        }
        self.slots = p.slots;
        // A failed copy can leave a mixture of the two sequences in VRAM.
        self.checkpoint_trim(if r.is_ok() { len } else { 0 }, r.is_err());
        self.trim_free_slots();
        r
    }

    /// Releases the memory of a parked sequence that will not come back.
    pub fn unpark_drop(&mut self, p: Parked) {
        for b in p.kv {
            self.gpu.free(b);
        }
        self.slot_free.extend(p.slots.into_iter().map(|s| s.buf));
        self.trim_free_slots();
    }

    fn trim_free_slots(&mut self) {
        while self.slot_free.len() + self.slots.len() > CKPT_SLOTS {
            let b = self.slot_free.pop().unwrap();
            self.gpu.free(b);
        }
    }
}
