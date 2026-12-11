//! The per-round log of the engine thread (TODO B6).

use engine::spec;
use std::path::Path;

/// The log file of [`Options::round_log`], appended to; `None` (reported, not fatal) if it cannot be
/// opened.
pub fn open(p: &Path) -> Option<std::io::BufWriter<std::fs::File>> {
    std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(p)
        .map_err(|e| eprintln!("engine: round log {}: {e}", p.display()))
        .ok()
        .map(std::io::BufWriter::new)
}

/// One JSON line per round of `g`: request time (Unix seconds), prompt length, seed, then the
/// fields of [`spec::RoundLog`]. Write errors are reported once per request and otherwise ignored.
pub fn write_rounds(f: &mut impl std::io::Write, prompt: &[u32], seed: u32, g: &spec::Generated) {
    let t = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64());
    let r3 = |x: f32| (x as f64 * 1e3).round() / 1e3;
    let mut r = Ok(());
    for l in &g.stats.log {
        let line = serde_json::json!({
            "t": (t * 1e3).round() / 1e3, "prompt_n": prompt.len(), "seed": seed,
            "pos": l.pos, "source": l.source.as_str(),
            "drafted": l.drafted, "verified": l.verified, "accepted": l.accepted,
            "match_k": l.match_k, "region": l.region.map(|r| r.as_str()),
            "margins": l.margins.iter().map(|&m| (m as f64 * 1e4).round() / 1e4).collect::<Vec<_>>(),
            "short_miss": l.short_miss,
            "draft_ms": r3(l.draft_ms), "verify_ms": r3(l.verify_ms), "round_ms": r3(l.round_ms),
        });
        r = r.and_then(|_| writeln!(f, "{line}"));
    }
    if let Err(e) = r.and_then(|_| f.flush()) {
        eprintln!("engine: round log: {e}");
    }
}
