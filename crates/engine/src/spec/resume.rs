//! Where a request starts: the state the decoder holds, a checkpoint of it, or a parked sequence.

use super::*;

/// Brings the decoder to the longest prefix of `prompt` whose state is still at hand — the live
/// sequence, one of its checkpoints, or a parked sequence (which is brought back, or whose prefix
/// is copied back when the request branches off it early) — and parks the live
/// sequence first when this request leaves it early and `park` > 0. Returns the number of prompt
/// tokens whose state is kept (0 = the decoder was reset); `sess` is cleared for the new sequence.
pub(super) fn resume(
    dec: &mut Decoder,
    sess: &mut Session,
    st: &mut Stats,
    prompt: &[u32],
    spec: bool,
    park: usize,
) -> Result<usize> {
    let np = prompt.len();
    // Positions whose state can be kept: the common prefix with what the decoder holds, and never the
    // last prompt token (its step produces the first prediction). `r_live` = where the live sequence
    // can be resumed inside it.
    let same = common(prompt, &sess.seq[..sess.fed]).min(np - 1);
    let r_live = if sess.spec != spec {
        0
    } else if sess.fed > 0 && sess.fed <= same {
        sess.fed
    } else {
        dec.checkpoint_at(same as u32).map_or(0, |c| c as usize)
    };
    // The same for the parked sequences: is one of them the better start?
    let mut shared = if sess.spec == spec { same } else { 0 };
    let best = sess
        .shelf
        .iter()
        .filter(|s| s.spec == spec)
        .filter_map(|s| {
            let c = common(prompt, &s.seq).min(np - 1);
            shared = shared.max(c);
            s.p.checkpoint_at(c as u32).map(|r| (r as usize, s.used))
        })
        .max()
        .filter(|&(r, _)| r >= r_live + SWAP_MIN);
    st.prefix = shared;
    // A request that leaves the parked sequence before the end of that sequence's own prompt is
    // another branch of it (a sub-agent on the shared system prompt, an edited history): the
    // prefix is copied back and the sequence stays parked, so its own continuation still finds
    // all of it. A request that reaches the end of its prompt continues it: it comes back whole.
    // Two handed-over sequences cannot both stay (the shelf holds one set of host blocks): the
    // parked one then comes back whole as before.
    let stays = best.is_some_and(|(r, used)| {
        let s = sess.shelf.iter().find(|s| s.used == used).unwrap();
        common(prompt, &s.seq) + 1 < s.np
            && s.seq.len() >= r + SWAP_MIN
            && !(s.p.handed() && sess.fed > 0 && dec.parks_handed(sess.fed as u32))
    });
    // The live sequence goes to host memory when this request leaves it before the end of its own
    // prompt (not the usual case of a re-rendered answer) and that costs at least SWAP_MIN tokens of
    // state. Its end gets a checkpoint first: a parked sequence resumes at checkpoints only.
    let t_swap = Instant::now();
    let leaves = sess.fed > 0 && same + 1 < sess.np && sess.fed >= r_live + SWAP_MIN;
    if park > 0 && (leaves || (best.is_some() && sess.fed >= SWAP_MIN)) {
        let fed = sess.fed as u32;
        checkpoint(
            dec,
            st,
            sess.fed,
            sess.spec.then(|| sess.seq[sess.fed]),
            &[r_live],
        )?;
        let keep = best.map(|(_, used)| used);
        if dec.checkpoint_at(fed) == Some(fed) && sess.make_room(dec, park, fed, keep, stays) {
            // the sequence that comes back whole below: a handed-over one gives its host blocks
            // at once
            let next = (sess.shelf.iter_mut())
                .find(|s| Some(s.used) == keep && !stays)
                .map(|s| &mut s.p);
            match dec.park_for(fed, next) {
                Ok(p) => {
                    sess.clock += 1;
                    sess.shelf.push(Shelved {
                        seq: sess.seq[..sess.fed].to_vec(),
                        spec: sess.spec,
                        np: sess.np,
                        p,
                        used: sess.clock,
                    });
                    st.parked = true;
                }
                // no host memory: the live sequence is lost as before
                Err(gpu::Error::OutOfBudget { .. }) => {}
                Err(e) => return Err(e),
            }
        }
    }
    let (same, r_live) = match best {
        Some((resume, used)) => {
            let i = sess.shelf.iter().position(|s| s.used == used).unwrap();
            if stays {
                // used just now: the last to go when room is needed
                sess.clock += 1;
                sess.shelf[i].used = sess.clock;
                dec.unpark_copy(&sess.shelf[i].p, resume as u32)?;
            } else {
                let s = sess.shelf.remove(i);
                dec.unpark_prefix(s.p, resume as u32)?;
            }
            st.unparked = true;
            (resume, resume)
        }
        None => (same, r_live),
    };
    if st.parked || st.unparked {
        st.swap_s = t_swap.elapsed().as_secs_f64();
    }
    let at_end = !st.unparked && sess.fed > 0 && sess.fed == r_live;
    let start = if r_live == 0 {
        dec.reset()?;
        0
    } else {
        // later checkpoints are no prefixes of this prompt (none exist when resuming at the end)
        dec.checkpoint_trim(same as u32, false);
        if st.unparked && stays {
            // the copy left the decoder at the parked checkpoint
        } else if st.parked && !st.unparked {
            // the live sequence was parked just now: the decoder still holds its cells, the
            // checkpoints went along with it
            dec.restore_from(&sess.shelf.last().unwrap().p, r_live as u32)?;
        } else if !at_end {
            dec.restore(r_live as u32)?;
        }
        r_live
    };
    // one sequence too many: the least recently used goes (after the restore above, which may read it)
    while sess.shelf.len() > park {
        let i = (0..sess.shelf.len())
            .min_by_key(|&i| sess.shelf[i].used)
            .unwrap();
        dec.unpark_drop(sess.shelf.remove(i).p);
    }
    sess.clear();
    st.reused = start;
    st.resume = match () {
        _ if start == 0 => Resume::Reset,
        _ if st.unparked => Resume::Parked,
        _ if at_end => Resume::Live,
        _ => Resume::Checkpoint,
    };
    Ok(start)
}

/// The start of [`generate_in`]: [`resume`], a reset when an image cell lies where no chunk
/// reaches from that start, the image cells placed, and the prompt added to the draft shortlist,
/// each timed into `st` (TODO DC2). Returns the first position to decode.
pub(super) fn begin(
    dec: &mut Decoder,
    sess: &mut Session,
    st: &mut Stats,
    prompt: &[u32],
    plan: &images::Plan<'_>,
    spec: bool,
    cfg: &Config<'_>,
) -> Result<usize> {
    let (park, prefill) = (cfg.park, cfg.prefill);
    let (np, t) = (prompt.len(), Instant::now());
    let mut start = resume(dec, sess, st, plan.ident(prompt), spec, park)?;
    let ch = Chunks::new(np, dec.ctx as usize);
    // image cells that no chunk reaches from this start: the prompt is decoded from its beginning
    if start > 0 && prefill && (ch.end(start)..np - 1).any(|c| plan.is_image(c)) {
        dec.reset()?;
        (start, st.reused, st.resume) = (0, 0, Resume::Reset);
    }
    st.pre_resume_s = t.elapsed().as_secs_f64();
    plan.place(dec, start, np, prefill);
    let t = Instant::now();
    // whatever is in the context is likely to be produced again: make it draftable
    for &tok in prompt {
        dec.shortlist_add(tok);
    }
    st.pre_short_s = t.elapsed().as_secs_f64();
    Ok(start)
}
