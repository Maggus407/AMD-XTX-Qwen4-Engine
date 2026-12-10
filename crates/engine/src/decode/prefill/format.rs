//! Chunk size and number format of the prefill, per process.

/// Hard limit on the configured prefill chunk size.
pub const PF_MAX: u32 = 2048;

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
