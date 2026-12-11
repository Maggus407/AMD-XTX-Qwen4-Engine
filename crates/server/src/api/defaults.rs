//! Sampling defaults set on the command line, for requests that leave a field out.

use crate::worker::Sampling;

/// `--temp`, `--top-p`, `--top-k`, `--presence-penalty`; `None` keeps the model card's default.
#[derive(Clone, Copy, Debug, Default)]
pub struct SamplingOverrides {
    pub temp: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<i32>,
    pub present: Option<f32>,
}

impl SamplingOverrides {
    /// `d` with every set value in its place. A value in the request still wins over the result.
    pub(super) fn apply(&self, d: Sampling) -> Sampling {
        Sampling {
            temp: self.temp.unwrap_or(d.temp),
            top_p: self.top_p.unwrap_or(d.top_p),
            top_k: self.top_k.unwrap_or(d.top_k),
            present: self.present.unwrap_or(d.present),
            ..d
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unset_keeps_the_default() {
        let d = SamplingOverrides::default().apply(Sampling::PLAIN);
        assert_eq!(d.temp, Sampling::PLAIN.temp);
        assert_eq!(d.top_k, Sampling::PLAIN.top_k);
        assert_eq!(d.present, Sampling::PLAIN.present);
    }

    #[test]
    fn set_replaces_only_that_field() {
        let o = SamplingOverrides {
            present: Some(0.0),
            top_k: Some(40),
            ..Default::default()
        };
        let d = o.apply(Sampling::PLAIN);
        assert_eq!((d.present, d.top_k), (0.0, 40));
        assert_eq!(d.temp, Sampling::PLAIN.temp);
        assert_eq!(d.top_p, Sampling::PLAIN.top_p);
    }
}
