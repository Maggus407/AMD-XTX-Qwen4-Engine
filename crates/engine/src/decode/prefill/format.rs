//! Chunk size and number format of the prefill, per process.

/// Hard limit on the configured prefill chunk size.
pub const PF_MAX: u32 = if cfg!(feature = "kernel-tuning") {
    4096
} else {
    2048
};

/// Largest chunk of this process. `PF_MAX_TOK` sets a multiple of 64 up to [`PF_MAX`].
/// The default fits the serving configuration beside the desktop.
pub fn pf_max() -> u32 {
    static M: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *M.get_or_init(|| {
        let n = std::env::var("PF_MAX_TOK")
            .ok()
            .map_or(1024u32, |v| v.parse().expect("PF_MAX_TOK"));
        assert!(
            n.is_multiple_of(64) && (64..=PF_MAX).contains(&n),
            "PF_MAX_TOK = {n}"
        );
        n
    })
}
/// Number format of the prefill products (TODO F7).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefillFormat {
    /// Operands in two f16 parts (about 22 bits): two or three products per multiply.
    Split,
    /// Dense products on single f16 operands, routed experts in two products.
    Dense,
    /// Single f16 operands everywhere: one product per multiply.
    F16,
}

impl PrefillFormat {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "0" | "split" => Some(Self::Split),
            "dense" => Some(Self::Dense),
            "1" | "f16" => Some(Self::F16),
            _ => None,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Split => "split",
            Self::Dense => "dense",
            Self::F16 => "f16",
        }
    }
}

static PF_FORMAT: std::sync::OnceLock<PrefillFormat> = std::sync::OnceLock::new();

/// Sets this process's format where `PF_F16` does not name one; before the first use, once.
pub fn set_prefill_format(f: PrefillFormat) {
    PF_FORMAT.set(f).expect("the prefill format is already set");
}

/// The format of this process: `PF_F16` (`0` / `split`, `dense`, `1` / `f16`), else what
/// [`set_prefill_format`] gave (the server: `f16`), else split (tests, gates, benchmarks).
pub fn prefill_format() -> PrefillFormat {
    match std::env::var("PF_F16") {
        Ok(v) => PrefillFormat::parse(&v).unwrap_or_else(|| panic!("PF_F16 = {v}")),
        Err(_) => PF_FORMAT.get().copied().unwrap_or(PrefillFormat::Split),
    }
}

/// Check the tuning paths before allocating buffers. Return whether D3 was requested.
#[cfg(feature = "kernel-tuning")]
pub(super) fn check_experiments(t: u64, split: bool, hot: u32, family: u64) -> gpu::Result<bool> {
    use super::{exp_fuse, gdn, gdn_s};
    // A ring shader assumes at most 2048 cells of lookahead. Without
    // fused packing the routed SwiGLU grid can exceed 65535 workgroups.
    let enabled = |key| std::env::var(key).is_ok_and(|v| v == "1");
    if t > 2048 && (hot != 0 || !exp_fuse(split) || enabled("PF_MOE_MV") || enabled("PF_EXACT")) {
        return Err(gpu::Error::Shader(
            "chunks above 2048 require an untiered cache, single f16 and fused expert packing"
                .into(),
        ));
    }
    if !enabled("PF_GDN_PREP") {
        return Ok(false);
    }
    if split || enabled("PF_EXACT") {
        return Err(gpu::Error::Shader(
            "PF_GDN_PREP requires single f16 prefill".into(),
        ));
    }
    let used = gdn_s(0, t, 0, split).1;
    if used + t / 16 * gdn::PREP_BYTES > family {
        return Err(gpu::Error::Shader("GDN prep exceeds family scratch".into()));
    }
    Ok(true)
}

#[cfg(all(test, feature = "kernel-tuning"))]
#[test]
fn large_chunks_require_full_cache_and_single_f16() {
    assert!(check_experiments(4096, false, 8192, u64::MAX).is_err());
    assert!(check_experiments(4096, true, 0, u64::MAX).is_err());
}
