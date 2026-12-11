//! Which thinking level a chat request asks for.

use super::ApiError;
use serde_json::Value;
use template::Effort;

/// The request's level, `None` when it names none. In order: `chat_template_kwargs.enable_thinking:
/// false` (llama-server's switch; Qwen Code sends it with its side queries) wins over an effort that a
/// client's configuration adds to every request; then the top-level `reasoning_effort`, which takes
/// only the template's levels; then the nested `chat_template_kwargs.reasoning_effort`
/// (llama-server's form) and `reasoning.effort`, where "medium", which the template lacks, is high.
pub(super) fn from_request(req: &Value) -> Result<Option<Effort>, ApiError> {
    if req.pointer("/chat_template_kwargs/enable_thinking") == Some(&Value::Bool(false)) {
        return Ok(Some(Effort::Off));
    }
    let parse = |s: &str| Effort::parse(s).map_err(ApiError::bad);
    match req.get("reasoning_effort") {
        Some(Value::String(s)) => parse(s).map(Some),
        Some(Value::Null) | None => {
            let nested = req
                .pointer("/chat_template_kwargs/reasoning_effort")
                .or_else(|| req.pointer("/reasoning/effort"));
            match nested.and_then(Value::as_str) {
                Some("medium") => Ok(Some(Effort::High)),
                Some(s) => parse(s).map(Some),
                None => Ok(None),
            }
        }
        Some(_) => Err(ApiError::bad("\"reasoning_effort\" must be a string")),
    }
}

#[cfg(test)]
mod tests {
    use super::from_request;
    use serde_json::{Value, json};
    use template::Effort;

    fn level(req: Value) -> Option<Effort> {
        match from_request(&req) {
            Ok(e) => e,
            Err(_) => panic!("refused: {req}"),
        }
    }

    fn is(req: Value, want: &str) {
        let want = Effort::parse(want).ok();
        assert!(level(req.clone()) == want, "{req}");
    }

    #[test]
    fn reads_every_form() {
        is(json!({"reasoning_effort": "low"}), "low");
        is(
            json!({"chat_template_kwargs": {"reasoning_effort": "low"}}),
            "low",
        );
        is(
            json!({"chat_template_kwargs": {"reasoning_effort": "medium"}}),
            "high",
        );
        is(json!({"reasoning": {"effort": "xhigh"}}), "xhigh");
        assert!(level(json!({})).is_none());
    }

    #[test]
    fn thinking_off_wins() {
        let req =
            json!({"reasoning_effort": "high", "chat_template_kwargs": {"enable_thinking": false}});
        is(req, "off");
    }

    #[test]
    fn refuses_an_unknown_level() {
        assert!(from_request(&json!({"reasoning_effort": "medium"})).is_err());
        assert!(from_request(&json!({"reasoning_effort": 3})).is_err());
    }
}
