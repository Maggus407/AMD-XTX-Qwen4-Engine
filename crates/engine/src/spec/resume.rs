//! Where a request starts: the state the decoder holds, a checkpoint of it, or a parked sequence.

use super::*;

/// Brings the decoder to the longest prefix of `prompt` whose state is still at hand — the live
/// sequence, one of its checkpoints, or a parked sequence (which is brought back) — and parks the live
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
    let best = sess
        .shelf
        .iter()
        .filter(|s| s.spec == spec)
        .filter_map(|s| {
            let c = common(prompt, &s.seq).min(np - 1) as u32;
            s.p.checkpoint_at(c).map(|r| (r as usize, s.used))
        })
        .max()
        .filter(|&(r, _)| r >= r_live + SWAP_MIN);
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
            r_live,
        )?;
        let bytes = dec.park_size(fed) + u64::from(fed) * 4;
        let keep = best.map(|(_, used)| used);
        if dec.checkpoint_at(fed) == Some(fed)
            && sess.make_room(dec, park, bytes, keep, dec.parks_handed(fed))
        {
            // the sequence that comes back below: a handed-over one gives its host blocks at once
            let next = (sess.shelf.iter_mut())
                .find(|s| Some(s.used) == keep)
                .map(|s| &mut s.p);
            match dec.park_for(fed, next) {
                Ok(p) => {
                    sess.clock += 1;
                    sess.shelf.push(Shelved {
                        seq: sess.seq[..sess.fed].to_vec(),
                        spec: sess.spec,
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
            let s = sess.shelf.remove(i);
            dec.unpark_prefix(s.p, resume as u32)?;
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
        if st.parked && !st.unparked {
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
    Ok(start)
}
