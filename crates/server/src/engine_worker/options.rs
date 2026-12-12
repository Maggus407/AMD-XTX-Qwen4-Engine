//! How the engine thread is set up.

use crate::tower::VisionOptions;
use engine::spec;
use std::time::Duration;

pub struct Options {
    /// 65536, 131072 or 262144 (tiered K/V cache).
    pub ctx: u32,
    /// Q8_0 K/V cells (the serving format at 131072) instead of F16.
    pub kv_q8: bool,
    /// MTP drafts per round (0 = no speculation) and the margin gate of the second draft.
    pub depth: spec::Depth,
    /// Suffix drafts (TODO C3 / C4); `None` = off.
    pub suffix: Option<spec::suffix::SuffixPolicy>,
    /// Static draft-head shortlist size (0 = full head) on top of a ring of 8,192 recent tokens.
    pub shortlist: usize,
    /// Free the card after this long without a request (`None` = keep the model loaded).
    pub idle: Option<Duration>,
    /// Load the model when the thread starts instead of with the first request (TODO TT5): that
    /// request then does not wait for the load. A load the card refuses is reported and tried again
    /// by the first request.
    pub preload: bool,
    /// Bytes that must stay free in each heap on top of the weights when loading.
    pub reserve: u64,
    /// Conversations kept in host memory besides the live one, and their byte budget
    /// ([`spec::Config::PARK`], [`spec::Config::PARK_BUDGET`]; `--park`, `--park-budget`).
    pub park: usize,
    pub park_budget: u64,
    /// Append one JSON line per generation round to this file (TODO B6); `None` = off.
    pub round_log: Option<std::path::PathBuf>,
    /// Image input (TODO V7): the mmproj file; `None` = text only, nothing of vision is built.
    pub vision: Option<VisionOptions>,
    /// `<|im_start|>` and the token of the role `system` behind it: where a prompt's system part ends,
    /// a checkpoint is kept ([`super::marks::header_marks`], TODO DC9 / TT1); `None` = unknown.
    pub turn_start: Option<u32>,
    pub system_role: Option<u32>,
}

impl Options {
    /// The measured serving configuration (TODO 6.6 / 7.7): 131072 cells in Q8_0, depth 2 with the
    /// margin gate 0.5 / 1, shortlist 40,960.
    pub fn serving() -> Options {
        Options {
            ctx: 131072,
            kv_q8: true,
            depth: spec::Depth::SERVING,
            suffix: None,
            shortlist: 40960,
            idle: None,
            preload: false,
            reserve: 1 << 30,
            park: spec::Config::PARK,
            park_budget: spec::Config::PARK_BUDGET,
            round_log: None,
            vision: None,
            turn_start: None,
            system_role: None,
        }
    }
}
