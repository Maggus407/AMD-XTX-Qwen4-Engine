//! `response_format`: nothing constrains the sampler, so a JSON answer can arrive inside a markdown
//! code fence or with text after it. A non-streaming answer is cut down to the JSON itself.

use serde_json::Value;

/// Whether the request asks for a JSON answer.
pub(super) fn wanted(req: &Value) -> bool {
    req.pointer("/response_format/type")
        .and_then(Value::as_str)
        .is_some_and(|t| t == "json_object" || t == "json_schema")
}

/// A JSON-mode answer without its code fence and without anything written after the JSON value (a
/// system prompt that asks for citations gets them appended). An answer that does not start with a
/// complete object or array is only unfenced.
pub(super) fn json_only(s: &str) -> &str {
    let t = strip_code_fence(s);
    let body = t.trim_start();
    if !body.starts_with(['{', '[']) {
        return t;
    }
    let mut values = serde_json::Deserializer::from_str(body).into_iter::<serde_json::Value>();
    match values.next() {
        Some(Ok(_)) => &body[..values.byte_offset()],
        _ => t,
    }
}

/// Removes a markdown code fence around a JSON answer (`response_format`): the whole answer must be
/// the fence, nothing may come before it. An answer cut off before the closing fence keeps its
/// content.
fn strip_code_fence(s: &str) -> &str {
    let t = s.trim_start();
    let Some(rest) = t.strip_prefix("```") else {
        return s;
    };
    // the language tag ("json") ends the opening line; a lone "```" is no fence
    let Some((_, rest)) = rest.split_once('\n') else {
        return s;
    };
    match rest.trim_end().strip_suffix("```") {
        // an answer cut off before the closing fence
        None => rest.trim(),
        Some(inner) => inner.trim(),
    }
}

#[cfg(test)]
mod tests {
    use super::{json_only, strip_code_fence};

    #[test]
    fn drops_text_after_the_json() {
        assert_eq!(json_only("{\"fee\": 41}\n\n(fee.txt:2)"), "{\"fee\": 41}");
        assert_eq!(json_only("```json\n[1]\n```\n\nThat is all."), "[1]");
    }

    #[test]
    fn keeps_a_cut_off_or_non_json_answer() {
        assert_eq!(json_only("{\"a\":"), "{\"a\":");
        assert_eq!(json_only("No idea."), "No idea.");
    }

    #[test]
    fn strips_a_json_fence() {
        assert_eq!(strip_code_fence("```json\n{\"a\":1}\n```"), "{\"a\":1}");
    }

    #[test]
    fn strips_a_bare_fence() {
        assert_eq!(strip_code_fence("```\n[1,2]\n```"), "[1,2]");
    }

    #[test]
    fn strips_whitespace_around_the_fence() {
        assert_eq!(
            strip_code_fence("  ```JSON\n{\"a\":1}\n```  \n"),
            "{\"a\":1}"
        );
    }

    #[test]
    fn keeps_plain_json() {
        assert_eq!(strip_code_fence("{\"a\":1}"), "{\"a\":1}");
    }

    #[test]
    fn keeps_the_content_of_a_cut_off_fence() {
        assert_eq!(strip_code_fence("```json\n{\"a\":1}"), "{\"a\":1}");
    }

    #[test]
    fn keeps_text_before_the_fence() {
        let s = "Here you go:\n```json\n{}\n```";
        assert_eq!(strip_code_fence(s), s);
    }

    #[test]
    fn keeps_backticks_inside_the_json() {
        let s = "{\"code\":\"```x```\"}";
        assert_eq!(strip_code_fence(s), s);
    }
}
