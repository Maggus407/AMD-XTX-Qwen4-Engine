//! What the server adds to a request that leaves it out: a thinking budget (`--reasoning-budget`)
//! and a system message for a request without tools (`--no-tools-note`).

use serde_json::{Value, json};
use std::borrow::Cow;

/// Without it the model now and then acts as an agent that has none: it writes "let me read the
/// files", makes up a call and its output as text, and never does the task.
const NO_TOOLS_NOTE: &str = "You have no tools in this conversation: you cannot open files, run \
commands or browse. Do not write tool calls or invent their output. Do the task from the text in this \
conversation, and say what you could not check.";

/// The messages with [`NO_TOOLS_NOTE`] in front, if the note is `wanted` and the request has no
/// system message of its own; else the messages as they are.
pub(super) fn with_note(msgs: &[Value], wanted: bool) -> Cow<'_, [Value]> {
    let system = |m: &Value| {
        matches!(
            m.get("role").and_then(Value::as_str),
            Some("system" | "developer")
        )
    };
    if !wanted || msgs.iter().any(system) {
        return Cow::Borrowed(msgs);
    }
    let note = json!({"role": "system", "content": NO_TOOLS_NOTE});
    Cow::Owned(std::iter::once(note).chain(msgs.iter().cloned()).collect())
}

/// The thinking budget of a request: its own `thinking_budget_tokens` (negative: unlimited), else the
/// server's `default`, cut to three quarters of `max_tokens`.
pub(super) fn think_budget(
    req: &Value,
    default: Option<usize>,
    max_tokens: usize,
) -> Result<Option<usize>, &'static str> {
    match req.get("thinking_budget_tokens") {
        None | Some(Value::Null) => Ok(default.map(|n| n.min(max_tokens - max_tokens / 4))),
        v => crate::budget::parse(v),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_budget_leaves_room() {
        let none = json!({});
        assert_eq!(think_budget(&none, Some(32768), 32768), Ok(Some(24576)));
        assert_eq!(think_budget(&none, Some(32768), 200_000), Ok(Some(32768)));
        assert_eq!(think_budget(&none, Some(32768), 1), Ok(Some(1)));
        assert_eq!(think_budget(&none, None, 32768), Ok(None));
        // the request's own value wins, also one that asks for no limit
        let own = json!({"thinking_budget_tokens": 30000});
        assert_eq!(think_budget(&own, Some(32768), 32768), Ok(Some(30000)));
        let off = json!({"thinking_budget_tokens": -1});
        assert_eq!(think_budget(&off, Some(32768), 32768), Ok(None));
    }

    #[test]
    fn note_only_when_wanted_and_without_a_system_message() {
        let user = [json!({"role": "user", "content": "hi"})];
        let got = with_note(&user, true);
        assert_eq!(got[0]["content"], NO_TOOLS_NOTE);
        assert_eq!(got[1], user[0]);
        assert_eq!(*with_note(&user, false), user);
        for role in ["system", "developer"] {
            let msgs = [json!({"role": role, "content": "x"}), user[0].clone()];
            assert_eq!(*with_note(&msgs, true), msgs);
        }
    }
}
