//! What a reply reports besides the text (timings, usage, tool calls) and the metrics endpoint.

use super::*;

pub(super) fn timings(s: &GenStats) -> Value {
    let per = |n: usize, secs: f64| {
        let (ms, n) = (secs * 1e3, n as f64);
        (
            ms,
            if n > 0.0 { ms / n } else { 0.0 },
            if secs > 0.0 { n / secs } else { 0.0 },
        )
    };
    let (pm, ppt, pps) = per(s.prompt_n, s.prompt_s);
    let (gm, gpt, gps) = per(s.predicted_n, s.predicted_s);
    json!({
        "cache_n": s.cache_n,
        "prefix_n": s.prefix_n,
        "prompt_n": s.prompt_n,
        "prompt_ms": pm,
        "prompt_per_token_ms": ppt,
        "prompt_per_second": pps,
        "predicted_n": s.predicted_n,
        "predicted_ms": gm,
        "predicted_per_token_ms": gpt,
        "predicted_per_second": gps,
        "draft_n": s.draft_n,
        "draft_n_accepted": s.draft_n_accepted,
        "draft_n_short_miss": s.short_miss,
        "image_n": s.image_n,
        "image_encoded_n": s.image_encoded,
        "image_ms": s.image_s * 1e3,
        "parked": s.parked,
        "unparked": s.unparked,
        "swap_ms": s.swap_s * 1e3,
        "resume": (!s.session.resume.is_empty()).then_some(s.session.resume),
        "ckpt_n": s.session.ckpt_n,
        "ckpt_ms": s.session.ckpt_s * 1e3,
        "flip_n": s.session.flip_n,
        "flip_ms": s.session.flip_s * 1e3,
        "tier_ms": s.session.tier_s * 1e3,
        "pre_ms": {
            "resume": s.session.pre_resume_s * 1e3,
            "shortlist": s.session.pre_short_s * 1e3,
            "suffix_join": s.session.pre_join_s * 1e3,
        },
        "slot_promotions": s.session.slot_promotions.map(|[t, m]| json!({"trunk": t, "mtp": m})),
        "load_ms": s.load_s * 1e3,
        "ttft_ms": s.first_s * 1e3,
        "total_ms": s.total_s * 1e3,
        "rounds": s.round_ms.len(),
        "round_ms": spread(&s.round_ms),
        "host_us": (!s.host_us.is_empty()).then(|| {
            s.host_us
                .iter()
                .map(|&(k, us)| (k.to_string(), json!((10.0 * us).round() / 10.0)))
                .collect::<serde_json::Map<_, _>>()
        }),
    })
}

/// min / p10 / median / p90 / max, linear between the closest ranks (numpy's default; the same
/// definition as `benchrun::spread`). `null` without values.
pub(super) fn spread(v: &[f32]) -> Value {
    if v.is_empty() {
        return Value::Null;
    }
    let mut v: Vec<f64> = v.iter().map(|&x| x as f64).collect();
    v.sort_by(f64::total_cmp);
    let q = |q: f64| {
        let h = (v.len() - 1) as f64 * q;
        let (lo, f) = (h.floor() as usize, h.fract());
        v[lo] + f * (v[(lo + 1).min(v.len() - 1)] - v[lo])
    };
    json!({"min": v[0], "p10": q(0.1), "median": q(0.5), "p90": q(0.9), "max": v[v.len() - 1]})
}

pub(super) fn usage(s: &GenStats) -> Value {
    let prompt = s.prompt_n + s.cache_n;
    json!({
        "prompt_tokens": prompt,
        "completion_tokens": s.predicted_n,
        "total_tokens": prompt + s.predicted_n,
        "prompt_tokens_details": {"cached_tokens": s.cache_n},
    })
}

pub(super) fn finish_reason(stats: &GenStats, stopped: bool, calls: bool) -> &'static str {
    match (stats.eog || stopped, calls) {
        (true, true) => "tool_calls",
        (true, false) => "stop",
        (false, _) => "length",
    }
}

fn call_id(id: &str, n: usize) -> String {
    format!("call_{}_{n}", id.trim_start_matches("chatcmpl-"))
}

/// OpenAI's shape of the tool calls of a whole answer.
pub(super) fn tool_calls_json(id: &str, calls: &[ToolCall]) -> Value {
    Value::Array(
        calls
            .iter()
            .enumerate()
            .map(|(i, c)| {
                json!({
                    "id": call_id(id, i),
                    "type": "function",
                    "function": {"name": c.name, "arguments": c.arguments},
                })
            })
            .collect(),
    )
}

/// The streaming fragments of one delta. A call starts with its index, id and name; what follows
/// carries the index and more of the arguments' text. `n` = calls started so far.
pub(super) fn call_parts_json(id: &str, n: &mut usize, parts: Vec<CallPart>) -> Value {
    let mut frags: Vec<Value> = Vec::new();
    for p in parts {
        match p {
            CallPart::Start(name) => {
                frags.push(json!({
                    "index": *n,
                    "id": call_id(id, *n),
                    "type": "function",
                    "function": {"name": name, "arguments": ""},
                }));
                *n += 1;
            }
            CallPart::Args(a) => match frags.last_mut() {
                Some(f) => {
                    let s = f["function"]["arguments"]
                        .as_str()
                        .unwrap_or("")
                        .to_string()
                        + &a;
                    f["function"]["arguments"] = Value::String(s);
                }
                None => frags.push(json!({
                    "index": n.saturating_sub(1),
                    "function": {"arguments": a},
                })),
            },
        }
    }
    Value::Array(frags)
}

pub(super) async fn metrics(State(app): State<Arc<App>>) -> String {
    let m = &app.metrics;
    let g = |a: &AtomicU64| a.load(Ordering::Relaxed);
    let rows: [(&str, &str, &str, f64); 11] = [
        (
            "requests_total",
            "counter",
            "Chat requests accepted.",
            g(&m.requests) as f64,
        ),
        (
            "request_failures_total",
            "counter",
            "Requests that ended in an engine error.",
            g(&m.failures) as f64,
        ),
        (
            "requests_pending",
            "gauge",
            "Requests queued or running.",
            g(&m.pending) as f64,
        ),
        (
            "prompt_tokens_total",
            "counter",
            "Prompt tokens decoded.",
            g(&m.prompt_tokens) as f64,
        ),
        (
            "prompt_tokens_cached_total",
            "counter",
            "Prompt tokens taken from kept state.",
            g(&m.cached_tokens) as f64,
        ),
        (
            "prompt_seconds_total",
            "counter",
            "Prompt processing time.",
            g(&m.prompt_us) as f64 * 1e-6,
        ),
        (
            "tokens_predicted_total",
            "counter",
            "Generated tokens.",
            g(&m.predicted_tokens) as f64,
        ),
        (
            "tokens_predicted_seconds_total",
            "counter",
            "Generation time.",
            g(&m.predicted_us) as f64 * 1e-6,
        ),
        (
            "draft_tokens_total",
            "counter",
            "MTP drafts offered to the trunk.",
            g(&m.drafted) as f64,
        ),
        (
            "draft_tokens_accepted_total",
            "counter",
            "MTP drafts the trunk confirmed.",
            g(&m.accepted) as f64,
        ),
        (
            "model_loaded",
            "gauge",
            "1 while the model sits in VRAM.",
            app.loaded.load(Ordering::Relaxed) as u8 as f64,
        ),
    ];
    let mut s = String::new();
    for (name, ty, help, v) in rows {
        s += &format!(
            "# HELP amd_engine_{name} {help}\n# TYPE amd_engine_{name} {ty}\namd_engine_{name} {v}\n"
        );
    }
    s
}
