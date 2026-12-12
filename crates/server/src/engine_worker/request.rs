//! A request's session and the statistics its sink gets.

use crate::worker::{GenRequest, GenStats, SessionTimes};
use engine::decode::Decoder;
use engine::spec::{self, Session};
use std::time::Instant;

/// The session a request runs on, and its checkpoint / parking settings (`cold` unused when
/// `cache_prompt`); `park` = parked sequences kept besides the live one.
#[allow(clippy::too_many_arguments)]
pub(super) fn session_for<'a>(
    sess: &'a mut Session,
    dec: &mut Decoder,
    park: usize,
    cache_prompt: bool,
    cold: &'a mut Session,
    cold_parked: &mut bool,
    cold_park_s: &mut f64,
) -> (&'a mut Session, usize, usize, usize) {
    if cache_prompt {
        return (sess, spec::Config::CKPT_EVERY, spec::Config::CKPT_GEN, park);
    }
    // This request resets the decoder: park the live sequence first so a later
    // cache_prompt:true request resumes it instead of re-prefilling (SWAP_MIN gate inside).
    let t = Instant::now();
    *cold_parked = sess.park_live(dec, park);
    *cold_park_s = t.elapsed().as_secs_f64();
    sess.clear();
    // a cold session: no checkpoints, no parking
    (cold, 0, 0, 0)
}

/// What the sink reports of `g`: `image` = (encoded, seconds), `parked` / `park_s` are the
/// cache_prompt reset's.
#[allow(clippy::too_many_arguments)]
pub(super) fn gen_stats(
    g: &spec::Generated,
    req: &GenRequest,
    load_s: f64,
    t_req: Instant,
    image: (usize, f64),
    parked: bool,
    park_s: f64,
    session: SessionTimes,
) -> GenStats {
    let s = &g.stats;
    GenStats {
        prompt_n: req.prompt.len() - s.reused,
        cache_n: s.reused,
        prefix_n: s.prefix,
        prompt_s: s.prompt_s,
        predicted_n: g.tokens.len(),
        predicted_s: s.gen_s,
        draft_n: s.drafted,
        draft_n_accepted: s.accepted,
        eog: g.eog,
        load_s,
        first_s: s.first_s,
        total_s: t_req.elapsed().as_secs_f64(),
        round_ms: s.round_s.iter().map(|x| x * 1e3).collect(),
        host_us: s.host.per_round_us(s.gen_s, s.rounds + s.plain_steps),
        short_miss: s.short_miss,
        image_n: req.images.len(),
        image_encoded: image.0,
        image_s: image.1,
        parked: s.parked || parked,
        unparked: s.unparked,
        swap_s: s.swap_s + park_s,
        session,
    }
}
