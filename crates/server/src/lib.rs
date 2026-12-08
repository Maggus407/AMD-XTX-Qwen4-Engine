//! OpenAI-compatible server for the engine (TODO Phase 8).
//!
//! * [`api`]: the HTTP routes; a chat request becomes a rendered, tokenized prompt and a [`worker::Job`].
//! * [`worker`]: the job a request hands to the GPU thread, and what comes back.
//! * [`engine_worker`]: that thread — lazy load, one request at a time on one session, idle unload.
//! * [`text`]: token bytes → reasoning / content deltas, stop strings.

pub mod api;
pub mod engine_worker;
pub mod text;
pub mod worker;
