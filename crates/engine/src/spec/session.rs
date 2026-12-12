//! What the decoder holds between requests: the live sequence, its checkpoints, parked sequences.

use super::*;

/// What the decoder still holds from the last requests (TODO 7.0 / 7.6): give the same one to every
/// [`generate_in`] call on a decoder and a request whose prompt starts like an earlier one only decodes
/// the rest.
///
/// A request resumes from the end of the last sequence (prompt + produced tokens) when its prompt
/// contains all of it, otherwise from the latest of the decoder's checkpoints inside the common prefix.
/// Checkpoints are taken at the end of every prompt (all but its final token), every
/// [`Config::ckpt_every`] prompt tokens and every [`Config::ckpt_gen`] produced tokens. They matter
/// because the recurrent state (GDN, conv windows, PLE history) cannot be cut back, and the normal next
/// request does leave the old sequence early: the chat template re-renders an assistant turn with its
/// thinking and content trimmed.
///
/// Besides the live sequence the session keeps up to [`Config::park`] older ones in host memory
/// ([`Decoder::park`]): when a request shares little with the live sequence (another conversation, a
/// sub-agent, a rewritten history) the live one is parked instead of lost, and a request that
/// continues a parked one gets it back for the cost of a copy.
///
/// With a tiered K/V cache (contexts above 131072) a live sequence longer than the ring is not
/// copied: it takes the decoder's host blocks along and gives them back when it returns (TODO T5,
/// [`Decoder::park`]), for the cost of a ring refill. Such blocks are whole planes (2,992 MiB for
/// the 11 caches at 262144) whatever the sequence's length, so the shelf holds one sequence of this
/// kind at most, outside the byte budget below: the engine then has two sets of host blocks, the
/// decoder's and the parked one's (or a spare set once the parked one is back).
#[derive(Default)]
pub struct Session {
    /// Every token of the last sequence with a known id.
    pub(super) seq: Vec<u32>,
    /// The decoder holds the state of `seq[..fed]`.
    pub(super) fed: usize,
    /// The MTP cache was kept in step (speculation on).
    pub(super) spec: bool,
    /// Length of the last prompt.
    pub(super) np: usize,
    pub(super) shelf: Vec<Shelved>,
    pub(super) clock: u64,
    /// The ends of the last two prompts (TODO DC9): their checkpoints are where a rewritten turn
    /// resumes, so eviction keeps them.
    pub(super) pins: Vec<usize>,
    /// Where the system part of the next prompt ends ([`Session::set_headers`]), ascending; empty =
    /// unknown or too short to be worth a checkpoint.
    pub(super) headers: Vec<usize>,
    /// The suffix index of the last prompt (TODO DC11), for the next request to extend.
    pub(super) index: Option<suffix::SuffixIndex>,
    /// The shelf's byte budget; `None` = [`Config::PARK_BUDGET`].
    pub(super) budget: Option<u64>,
}

/// A sequence in host memory.
pub(super) struct Shelved {
    /// The tokens whose state is parked.
    pub(super) seq: Vec<u32>,
    pub(super) spec: bool,
    /// Length of its last prompt: a request that leaves the sequence before that point is another
    /// branch of the conversation, not its continuation (see [`resume`]).
    pub(super) np: usize,
    pub(super) p: Parked,
    pub(super) used: u64,
}

impl Shelved {
    pub(super) fn bytes(&self) -> u64 {
        self.p.bytes() + self.seq.capacity() as u64 * 4
    }
}

/// A parked sequence must reach this much further into the prompt than the live one to be swapped in,
/// and a live sequence must lose this many tokens to be worth parking (a swap costs two copies of
/// 12.7 KB per token; a prefill chunk decodes about 2,400 tokens per second).
pub(super) const SWAP_MIN: usize = 1024;

impl Session {
    /// Sets the shelf's byte budget ([`Config::PARK_BUDGET`] unless set). It counts parked token IDs,
    /// checkpoint buffers and the packed attention caches (of a handed-over sequence the pooled keys);
    /// not the host blocks of a handed-over sequence, of which the shelf holds one set. Host memory is
    /// checked besides ([`Decoder::park_fits`]): a budget above what is free does not park more.
    pub fn set_park_budget(&mut self, bytes: u64) {
        self.budget = Some(bytes);
    }

    fn park_budget(&self) -> u64 {
        self.budget.unwrap_or(Config::PARK_BUDGET)
    }

    /// Makes room on the shelf for the first `len` positions of the live sequence, which
    /// [`Decoder::park_for`] is about to move there: the least recently used sequences go until
    /// the count (`limit`) and the byte budget hold. `keep` = a parked sequence this request
    /// resumes: it is never released, and unless it `stays` (only a prefix of it is copied back)
    /// it leaves the shelf right after and gives a handed-over live sequence its host blocks.
    ///
    /// Returns `false` and releases nothing when the live sequence cannot be parked: the budget
    /// or the count cannot be met, or host memory would still be short after the releases.
    pub(super) fn make_room(
        &mut self,
        dec: &mut Decoder,
        limit: usize,
        len: u32,
        keep: Option<u64>,
        stays: bool,
    ) -> bool {
        let bytes = dec.park_size(len) + u64::from(len) * 4;
        let handed = dec.parks_handed(len);
        let shelf: Vec<Entry> = (self.shelf.iter())
            .map(|s| Entry {
                bytes: s.bytes(),
                used: s.used,
                handed: s.p.handed(),
            })
            .collect();
        let budget = self.park_budget();
        let Some(gone) = victims(&shelf, limit, budget, bytes, keep, stays, handed) else {
            return false;
        };
        let kept = self.shelf.iter().find(|s| Some(s.used) == keep);
        let next = !stays && kept.is_some_and(|s| s.p.handed() && s.p.holds_host());
        let spare = gone.iter().any(|&i| self.shelf[i].p.handed());
        let freed = gone.iter().map(|&i| self.shelf[i].p.kv_bytes()).sum();
        if !dec.park_fits(len, next, spare, freed) {
            return false;
        }
        for i in gone.into_iter().rev() {
            dec.unpark_drop(self.shelf.remove(i).p);
        }
        true
    }

    /// Where the system part of the next prompt ends: `marks` = the positions of its message starts
    /// that can be such a point, ascending — the server passes the prompt's second `<|im_start|>`
    /// (the template's own system block with the tool list ends there) and the first one that opens
    /// a turn other than `system`. A prompt chunk ends at each and its checkpoint is kept, so a new
    /// conversation, a compacted or a rewritten history on the same system part resumes behind it
    /// (TODO DC9, TT1). A mark closer than [`header::MIN`] tokens to the one before (or to the
    /// prompt's start) is left out: the chunk that would end there costs more than the tokens.
    pub fn set_headers(&mut self, marks: &[usize]) {
        self.headers = header::points(marks, header::min());
    }

    /// The checkpoints eviction keeps for a prompt ending at `pin`, and the header positions (none
    /// when checkpoints are off: `every` = 0).
    pub(super) fn keep(&self, pin: usize, every: usize) -> (Vec<usize>, Vec<usize>) {
        let hdrs = if every > 0 {
            self.headers.clone()
        } else {
            Vec::new()
        };
        let mut k = vec![pin];
        k.extend(&hdrs);
        k.extend(&self.pins);
        (k, hdrs)
    }

    /// A prompt ended at `pin`: one of the two kept prompt ends.
    pub(super) fn pin(&mut self, pin: usize) {
        self.pins.push(pin);
        if self.pins.len() > 2 {
            self.pins.remove(0);
        }
    }

    /// Forgets the live sequence: the next request decodes its whole prompt (or resumes a parked one).
    pub fn clear(&mut self) {
        self.seq.clear();
        self.fed = 0;
        self.np = 0;
    }

    /// Moves the live sequence to host memory before a request that resets the decoder
    /// (`cache_prompt: false`) loses it: a later request sharing its prefix unparks it instead
    /// of re-prefilling. Returns whether the sequence was parked; the caller must
    /// [`Session::clear`] either way, because after the reset the bookkeeping no longer matches
    /// what the decoder holds.
    pub fn park_live(&mut self, dec: &mut Decoder, limit: usize) -> bool {
        let fed = self.fed;
        let mut st = Stats::default();
        if fed < SWAP_MIN {
            return false;
        }
        // A parked sequence resumes at checkpoints only, so give its end one first.
        let mtp_tok = self.spec.then(|| self.seq[fed]);
        if checkpoint(dec, &mut st, fed, mtp_tok, &[fed]).is_err() {
            return false;
        }
        if dec.checkpoint_at(fed as u32) != Some(fed as u32) {
            return false; // no host memory for the end checkpoint
        }
        if !self.make_room(dec, limit, fed as u32, None, false) {
            return false;
        }
        self.clock += 1;
        match dec.park(fed as u32) {
            Ok(p) => {
                self.shelf.push(Shelved {
                    seq: self.seq[..fed].to_vec(),
                    spec: self.spec,
                    np: self.np,
                    p,
                    used: self.clock,
                });
                true
            }
            // No host memory (or another failure): the live sequence is lost as before.
            Err(_) => false,
        }
    }

    /// Releases the parked sequences. Call it before the decoder is destroyed.
    pub fn destroy(mut self, dec: &mut Decoder) {
        for s in self.shelf.drain(..) {
            dec.unpark_drop(s.p);
        }
    }

    /// Number of parked sequences.
    pub fn parked(&self) -> usize {
        self.shelf.len()
    }

    /// Host bytes of the parked sequences, without the host blocks of a handed-over one
    /// ([`Session::parked_host_bytes`]).
    pub fn parked_bytes(&self) -> u64 {
        self.shelf.iter().map(Shelved::bytes).sum()
    }

    /// Bytes of the host blocks that handed-over sequences hold (TODO T5).
    pub fn parked_host_bytes(&self) -> u64 {
        self.shelf.iter().map(|s| s.p.host_bytes()).sum()
    }
}

/// A parked sequence as [`victims`] sees it.
#[derive(Clone, Copy)]
struct Entry {
    bytes: u64,
    used: u64,
    handed: bool,
}

/// The shelf entries (ascending indices) that go so that a sequence of `bytes` (handed over:
/// `handed`) can be parked within `limit` sequences and `budget` bytes — the least recently used
/// first, never the one used at `keep` — or `None` if no choice of them makes room. `stays`: the
/// kept sequence remains on the shelf (otherwise it is about to leave and does not count).
fn victims(
    shelf: &[Entry],
    limit: usize,
    budget: u64,
    bytes: u64,
    keep: Option<u64>,
    stays: bool,
    handed: bool,
) -> Option<Vec<usize>> {
    let kept = shelf.iter().position(|s| Some(s.used) == keep);
    if bytes + kept.map_or(0, |i| shelf[i].bytes) > budget {
        return None;
    }
    let mut gone = Vec::new();
    if handed {
        // One handed-over sequence at most: an older one goes, and its host blocks are the spare
        // ones the decoder goes on with.
        if stays && kept.is_some_and(|i| shelf[i].handed) {
            return None;
        }
        gone.extend((0..shelf.len()).filter(|&i| Some(i) != kept && shelf[i].handed));
    }
    let cap = limit + usize::from(kept.is_some() && !stays);
    loop {
        let left = (0..shelf.len()).filter(|i| !gone.contains(i));
        let held: u64 = left.clone().map(|i| shelf[i].bytes).sum();
        if held + bytes <= budget && left.clone().count() < cap {
            break;
        }
        let i = left
            .filter(|&i| Some(i) != kept)
            .min_by_key(|&i| shelf[i].used)?;
        gone.push(i);
    }
    gone.sort_unstable();
    Some(gone)
}

/// [`Decoder::checkpoint`] with the bookkeeping; a checkpoint that finds no host memory is skipped.
/// When the slots are full, the checkpoint whose loss joins the two smallest neighbouring gaps makes
/// room — but never one in `keep` (the end of this request's prompt, the most likely place for the next
/// request to resume, and since DC9 the ends of the two prompts before and the end of the system
/// message) and never the newest.
pub(super) fn checkpoint(
    dec: &mut Decoder,
    st: &mut Stats,
    len: usize,
    mtp_tok: Option<u32>,
    keep: &[usize],
) -> Result<()> {
    let t = Instant::now();
    let t0 = crate::decode::trace::mono();
    let l = dec.checkpoints();
    let held = l.len();
    if l.len() >= CKPT_SLOTS && !l.contains(&(len as u32)) {
        let gone = (0..l.len() - 1)
            .filter(|&i| !keep.contains(&(l[i] as usize)))
            .min_by_key(|&i| l[i + 1] - if i == 0 { 0 } else { l[i - 1] });
        if let Some(i) = gone {
            dec.checkpoint_drop(l[i]);
        }
    }
    match dec.checkpoint(len as u32, mtp_tok) {
        Ok(()) => st.ckpts += 1,
        Err(gpu::Error::OutOfBudget { .. }) => {}
        Err(e) => return Err(e),
    }
    st.ckpt_s += t.elapsed().as_secs_f64();
    if crate::decode::trace::on() {
        let ms = 1e3 * t.elapsed().as_secs_f64();
        crate::decode::trace::emit("ckpt", t0, &format!("len={len} held={held}"), ms);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const B: u64 = Config::PARK_BUDGET;

    fn e(gib: u64, used: u64, handed: bool) -> Entry {
        Entry {
            bytes: gib << 30,
            used,
            handed,
        }
    }

    #[test]
    fn room() {
        let shelf = [e(1, 1, false), e(1, 2, false), e(1, 3, false)];
        // full shelf: the least recently used goes
        assert_eq!(
            victims(&shelf, 3, B, 1 << 30, None, false, false),
            Some(vec![0])
        );
        // the sequence that comes back whole leaves the shelf: nothing has to go for the count
        assert_eq!(
            victims(&shelf, 3, B, 1 << 30, Some(1), false, false),
            Some(vec![])
        );
        // it stays (only a prefix is copied back): another one goes, never the kept one
        assert_eq!(
            victims(&shelf, 3, B, 1 << 30, Some(1), true, false),
            Some(vec![1])
        );
        assert_eq!(
            victims(&shelf, 3, B, 1 << 30, Some(3), true, false),
            Some(vec![0])
        );
        // the byte budget (4 GiB): two go for 3 GiB, the kept one is not among them
        assert_eq!(
            victims(&shelf, 3, B, 3 << 30, Some(2), true, false),
            Some(vec![0, 2])
        );
        // a larger budget (--park-budget): only the count makes one go
        assert_eq!(
            victims(&shelf, 3, 8 << 30, 3 << 30, Some(2), true, false),
            Some(vec![0])
        );
        // no room beside the kept one: nothing goes
        assert_eq!(victims(&shelf, 3, B, 4 << 30, Some(2), true, false), None);
        // a smaller one: everything goes for a sequence of the whole budget
        assert_eq!(
            victims(&shelf, 3, 2 << 30, 2 << 30, None, false, false),
            Some(vec![0, 1, 2])
        );
        assert_eq!(
            victims(&shelf[..1], 1, B, 1 << 30, Some(1), true, false),
            None
        );
        assert_eq!(
            victims(&shelf[..1], 1, B, 1 << 30, Some(1), false, false),
            Some(vec![])
        );
        // handed over: an older handed-over sequence goes whatever the count ...
        let shelf = [e(0, 1, true), e(1, 2, false)];
        assert_eq!(
            victims(&shelf, 3, B, 1 << 20, None, false, true),
            Some(vec![0])
        );
        // ... unless it is the one that comes back (it gives its blocks) — and two cannot stay
        assert_eq!(
            victims(&shelf, 3, B, 1 << 20, Some(1), false, true),
            Some(vec![])
        );
        assert_eq!(victims(&shelf, 3, B, 1 << 20, Some(1), true, true), None);
        // a copied live sequence beside a handed-over one that stays
        assert_eq!(
            victims(&shelf, 3, B, 1 << 20, Some(1), true, false),
            Some(vec![])
        );
    }
}
