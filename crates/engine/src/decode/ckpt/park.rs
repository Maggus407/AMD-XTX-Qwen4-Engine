//! Parking a sequence: its caches leave the card (or are handed over) and come back.

use super::*;

impl<'g> Decoder<'g> {
    /// Bytes per sequence position that [`Decoder::park`] copies (K/V cells and pooled keys of all
    /// caches; the pooled keys alone, 64 B per cache, when the sequence is handed over).
    pub fn park_bytes_per_token(&self) -> u64 {
        self.caches.len() as u64 * (2 * AttnCache::cell_bytes(self.kv_q8) + 64)
    }

    fn parked_cache_layout(&self, len: u32) -> (u64, u64) {
        (
            u64::from(len) * AttnCache::cell_bytes(self.kv_q8),
            u64::from(len).div_ceil(4) * 256,
        )
    }

    /// Whether [`Decoder::park`] hands the host blocks over at this length instead of copying the
    /// cells: a tiered cache and a sequence longer than its ring (TODO T5).
    pub fn parks_handed(&self, len: u32) -> bool {
        self.kv_hot < self.ctx && len > self.kv_hot
    }

    /// Host bytes [`Decoder::park`] takes for the first `len` positions, without the host blocks
    /// of a handed-over sequence.
    pub(crate) fn park_size(&self, len: u32) -> u64 {
        let (cells, pooled) = self.parked_cache_layout(len);
        let cells = if self.parks_handed(len) { 0 } else { cells };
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
    ///
    /// A sequence longer than the ring of a tiered cache is handed over instead (TODO T5): it takes
    /// the decoder's host blocks along, which hold all its cells, and only the pooled keys are
    /// copied. The decoder goes on with the spare host blocks or new ones (`OutOfBudget` as above)
    /// and keeps of the sequence what the ring holds: go on with [`Decoder::restore_from`],
    /// [`Decoder::reset`] or [`Decoder::unpark`].
    pub fn park(&mut self, len: u32) -> Result<Parked> {
        self.park_for(len, None)
    }

    /// [`Decoder::park`] when `next` is the parked sequence that [`Decoder::unpark`] brings back
    /// right after it: if both are handed over, the decoder takes `next`'s host blocks at once and
    /// needs no others in between.
    pub fn park_for(&mut self, len: u32, next: Option<&mut Parked>) -> Result<Parked> {
        assert!(len > 0);
        if self.parks_handed(len) {
            return self.park_handed(len, next);
        }
        let c = self.cache_layout();
        let (cells, pooled) = self.parked_cache_layout(len);
        let n = 2 * cells + pooled;
        self.gpu
            .check_budget(Heap::Host, n * self.caches.len() as u64, self.park_keep)?;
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
            handed: false,
            host: Vec::new(),
            slots: std::mem::take(&mut self.slots),
        })
    }

    /// `n` host buffers of `size` bytes, or none.
    fn host_buffers(&self, size: u64, n: usize) -> Result<Vec<Buffer>> {
        let mut v = Vec::new();
        for _ in 0..n {
            match self.gpu.buffer(Heap::Host, size) {
                Ok(b) => v.push(b),
                Err(e) => {
                    for b in v {
                        self.gpu.free(b);
                    }
                    return Err(e);
                }
            }
        }
        Ok(v)
    }

    /// [`Decoder::park`] by handing the host blocks over.
    fn park_handed(&mut self, len: u32, next: Option<&mut Parked>) -> Result<Parked> {
        let c = self.cache_layout();
        let n = self.caches.len();
        let (_, pooled) = self.parked_cache_layout(len);
        // the blocks the decoder goes on with: those of the sequence that comes back, the spare
        // ones, or new ones
        let next = next.filter(|p| p.handed && !p.host.is_empty());
        let fresh = next.is_none() && self.host_spare.is_empty();
        let block = AttnCache::host_bytes(self.ctx, self.kv_q8);
        let need = (pooled + if fresh { block } else { 0 }) * n as u64;
        self.gpu.check_budget(Heap::Host, need, self.park_keep)?;
        let kv = self.host_buffers(pooled, n)?;
        let free = |g: &Gpu, v: Vec<Buffer>| v.into_iter().for_each(|b| g.free(b));
        let mut set = Vec::new();
        if fresh {
            match self.host_buffers(block, n) {
                Ok(s) => set = s,
                Err(e) => {
                    free(self.gpu, kv);
                    return Err(e);
                }
            }
        }
        let r = self.tier_sync(len).and_then(|_| {
            self.gpu.once(|r| {
                for (src, dst) in self.caches.iter().zip(&kv) {
                    r.copy(src, c.pooled(), dst, 0, pooled);
                }
            })
        });
        if let Err(e) = r {
            free(self.gpu, kv);
            free(self.gpu, set);
            return Err(e);
        }
        let came_back = match next {
            Some(p) => {
                set = std::mem::take(&mut p.host);
                Some(p.len)
            }
            None if !fresh => {
                set = std::mem::take(&mut self.host_spare);
                None
            }
            None => None,
        };
        let host = self.hosts_swap(set);
        match came_back {
            // host memory holds the other sequence, as `unpark` will find it
            Some(l) => self.tier_replaced(l),
            None => self.tier_handed(),
        }
        self.checkpoint_trim(len, false);
        let p = Parked {
            len,
            kv,
            handed: true,
            host,
            slots: std::mem::take(&mut self.slots),
        };
        match self.rerecord_all() {
            Ok(()) => Ok(p),
            Err(e) => {
                self.unpark_drop(p);
                Err(e)
            }
        }
    }

    /// Puts a parked sequence back in place of the current one, whose checkpoints are dropped. The
    /// decoder then stands nowhere: [`Decoder::restore`] one of the parked checkpoints next.
    pub fn unpark(&mut self, p: Parked) -> Result<()> {
        let len = p.len;
        self.unpark_prefix(p, len)
    }

    pub(crate) fn unpark_prefix(&mut self, mut p: Parked, len: u32) -> Result<()> {
        assert!(len > 0 && len <= p.len);
        let c = self.cache_layout();
        let (stride, full_pooled) = self.parked_cache_layout(p.len);
        let (cells, pooled) = self.parked_cache_layout(len);
        assert_eq!(p.kv.len(), self.caches.len());
        if p.handed {
            // Handed over (TODO T5): its host blocks take the place of the decoder's, which become
            // the spare ones. Nothing but the pooled keys is copied; the cells come back into the
            // ring when the next submission asks for them (`tier_before`).
            assert!(c.tiered(), "parked by another decoder");
            assert_eq!(p.kv[0].size, full_pooled, "parked by another decoder");
            let mut r = Ok(());
            if !p.host.is_empty() {
                let old = self.hosts_swap(std::mem::take(&mut p.host));
                if self.host_spare.is_empty() {
                    self.host_spare = old;
                } else {
                    for b in old {
                        self.gpu.free(b);
                    }
                }
                r = self.rerecord_all();
            }
            let r = r.and_then(|_| {
                self.gpu.once(|r| {
                    for (dst, src) in self.caches.iter().zip(&p.kv) {
                        r.copy(src, 0, dst, c.pooled(), pooled);
                    }
                })
            });
            return self.unparked(p, len, r);
        }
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
        self.unparked(p, len, r)
    }

    /// Brings the first `len` positions of a parked sequence back and leaves `p` as it is: for a
    /// request that shares only a prefix with it, so that the rest of the parked sequence can
    /// still be resumed later. `len` must be one of `p`'s checkpoints; the decoder stands there
    /// afterwards (as after [`Decoder::unpark`] + [`Decoder::restore`]) and has no checkpoints of
    /// its own. The cells are copied (of a handed-over sequence host → host into the decoder's
    /// own blocks: `p` must hold its blocks).
    pub(crate) fn unpark_copy(&mut self, p: &Parked, len: u32) -> Result<()> {
        assert!(len > 0 && len <= p.len);
        let c = self.cache_layout();
        let (stride, full_pooled) = self.parked_cache_layout(p.len);
        let (cells, pooled) = self.parked_cache_layout(len);
        assert_eq!(p.kv.len(), self.caches.len());
        let s = (p.slots.iter())
            .find(|s| s.len == len)
            .expect("no checkpoint at this length");
        let r = if p.handed {
            assert!(c.tiered(), "parked by another decoder");
            assert_eq!(p.kv[0].size, full_pooled, "parked by another decoder");
            assert!(
                !p.host.is_empty(),
                "the decoder runs on this sequence's blocks"
            );
            self.gpu.once(|r| {
                for (i, (dst, src)) in self.caches.iter().zip(&p.kv).enumerate() {
                    r.copy(&p.host[i], c.hk(), &self.hosts[i], c.hk(), cells);
                    r.copy(&p.host[i], c.hv(), &self.hosts[i], c.hv(), cells);
                    r.copy(src, 0, dst, c.pooled(), pooled);
                }
            })
        } else {
            assert_eq!(
                p.kv[0].size,
                2 * stride + full_pooled,
                "parked by another decoder"
            );
            self.gpu.once(|r| {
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
            })
        };
        if self.kv_hot < self.ctx {
            // whatever the copy did, the rings hold nothing of the sequence in host memory
            self.tier_replaced(len);
        }
        // the decoder's own checkpoints belong to the sequence that was replaced
        self.checkpoint_trim(0, true);
        self.commit = 0;
        self.awaiting = 0;
        self.h_src = HSrc::Lost;
        r?;
        Self::restore_slot(self.gpu, &self.ckpt_parts(), s)?;
        self.h_src = s.h_src;
        self.mtp_pos = s.mtp_pos;
        Ok(())
    }

    /// Whether [`Decoder::park_for`] would find its host memory for the first `len` positions
    /// once `freed` more bytes are free there — `next`: a handed-over sequence gives its host
    /// blocks, `spare`: a set of spare host blocks will be at hand. For deciding, before parked
    /// sequences are released to make room, that the release is not in vain.
    pub(crate) fn park_fits(&self, len: u32, next: bool, spare: bool, freed: u64) -> bool {
        let (cells, pooled) = self.parked_cache_layout(len);
        let per_cache = if self.parks_handed(len) {
            let fresh = !next && !spare && self.host_spare.is_empty();
            pooled
                + if fresh {
                    AttnCache::host_bytes(self.ctx, self.kv_q8)
                } else {
                    0
                }
        } else {
            2 * cells + pooled
        };
        let need = per_cache * self.caches.len() as u64 + self.park_keep;
        (self.gpu.budget(Heap::Host)).is_ok_and(|b| need <= b.free().saturating_add(freed))
    }

    /// Test hook: host memory that parking leaves free (default [`HOST_KEEP`]); a value above
    /// the machine's memory makes every park fail with `OutOfBudget`.
    #[doc(hidden)]
    pub fn set_park_keep(&mut self, bytes: u64) {
        self.park_keep = bytes;
    }

    /// The end of [`Decoder::unpark`]: `r` = how its copies went.
    fn unparked(&mut self, p: Parked, len: u32, r: Result<()>) -> Result<()> {
        if self.kv_hot < self.ctx {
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
    /// The host blocks of a handed-over sequence become the spare ones if there are none.
    pub fn unpark_drop(&mut self, p: Parked) {
        for b in p.kv {
            self.gpu.free(b);
        }
        if self.host_spare.is_empty() {
            self.host_spare = p.host;
        } else {
            for b in p.host {
                self.gpu.free(b);
            }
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
