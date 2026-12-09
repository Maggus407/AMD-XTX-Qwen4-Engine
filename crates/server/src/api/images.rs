//! Image parts of a chat request (TODO V7): from `image_url` to preprocessed pixels, and their cells in
//! the prompt.
//!
//! Accepted: `{"type": "image_url", "image_url": {"url": U}}` (or `"image_url": U`) with `U` a
//! `data:<mime>;base64,<data>` URI or bare base64; PNG, JPEG, WebP, GIF (first frame) and BMP. Nothing
//! is fetched: an `http(s)://` or `file://` URL is refused. The chat template renders an image part as
//! `<|vision_start|><|image_pad|><|vision_end|>`; after tokenization each pad becomes the image's
//! `nx · ny` cells (`research/01` §13.3).

use super::*;
use crate::worker::ImageInput;
use vision::{IMAGE_PAD, prep};

/// What the API side needs of the vision tower: its geometry and the token limits per image.
pub struct VisionApi {
    pub cfg: vision::Config,
    pub min_tokens: u32,
    pub max_tokens: u32,
    /// The largest image the tower is built for, in embeddings. Above `max_tokens`: an image below
    /// `min_tokens` is scaled up with both sides rounded up to whole cells, which can pass `max_tokens`
    /// (1000 × 620 at 1024 / 1024 gives 41 × 26 = 1066; a long strip far more), as in llama.cpp.
    pub cap: u32,
}

/// Largest decoded image taken, in pixels (a 16 K × 6 K scan; the tower sees at most 4 M of them).
const MAX_PIXELS: u64 = 100_000_000;

fn base64(s: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(s.len() / 4 * 3);
    let (mut acc, mut bits) = (0u32, 0u32);
    for c in s.bytes() {
        let v = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            b'=' | b'\r' | b'\n' | b' ' => continue,
            _ => return None,
        };
        acc = acc << 6 | v as u32;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
        }
    }
    Some(out)
}

/// FNV-1a over the pixels the tower will see: the image's identity for the session and the cache.
fn content_id(px: &prep::Pixels) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64 ^ ((px.w as u64) << 32 | px.h as u64);
    for v in &px.data {
        h = (h ^ v.to_bits() as u64).wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn load(v: &VisionApi, part: &Value) -> Result<(prep::Pixels, u64), ApiError> {
    let url = part
        .get("image_url")
        .and_then(|u| u.as_str().or_else(|| u.get("url").and_then(Value::as_str)))
        .ok_or_else(|| ApiError::bad("an image_url part needs \"image_url\": {\"url\": ...}"))?;
    if ["http://", "https://", "file://"]
        .iter()
        .any(|p| url.starts_with(p))
    {
        return Err(ApiError::bad(
            "image URLs are not fetched: send the image as a data: URI (base64)",
        ));
    }
    let data = match url.strip_prefix("data:") {
        Some(rest) => rest
            .split_once(";base64,")
            .map(|(_, d)| d)
            .ok_or_else(|| ApiError::bad("a data: URI must be base64 encoded"))?,
        None => url,
    };
    let bytes = base64(data).ok_or_else(|| ApiError::bad("the image is not valid base64"))?;
    let mut reader = image::ImageReader::new(std::io::Cursor::new(&bytes))
        .with_guessed_format()
        .map_err(|e| ApiError::bad(format!("cannot read the image: {e}")))?;
    let mut limits = image::Limits::default();
    limits.max_alloc = Some(MAX_PIXELS * 4);
    reader.limits(limits);
    let (w, h) = reader
        .into_dimensions()
        .map_err(|e| ApiError::bad(format!("cannot decode the image: {e}")))?;
    if w == 0 || h == 0 || w as u64 * h as u64 > MAX_PIXELS {
        return Err(ApiError::bad(format!(
            "an image of {w} x {h} pixels is not accepted"
        )));
    }
    let rgb = image::load_from_memory(&bytes)
        .map_err(|e| ApiError::bad(format!("cannot decode the image: {e}")))?
        .to_rgb8();
    let px = prep::preprocess(&v.cfg, rgb.as_raw(), w, h, v.min_tokens, v.max_tokens);
    if px.grid.tokens() > v.cap {
        return Err(ApiError::bad(format!(
            "the image ({w} x {h}) becomes {} x {} = {} embeddings, more than the {} this server takes per image",
            px.grid.nx,
            px.grid.ny,
            px.grid.tokens(),
            v.cap
        )));
    }
    let id = content_id(&px);
    Ok((px, id))
}

/// Checks the content parts of `msgs` and returns the images in the order the template renders them
/// (message by message, part by part). Without `vision` an image part is refused.
pub(super) fn collect(
    vision: Option<&VisionApi>,
    msgs: &[Value],
) -> Result<Vec<(prep::Pixels, u64)>, ApiError> {
    let mut images = Vec::new();
    for m in msgs {
        for p in m
            .get("content")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            match (p.get("type").and_then(Value::as_str), vision) {
                (Some("text"), _) => {}
                (Some("image_url"), Some(v)) => images.push(load(v, p)?),
                (Some("image_url"), None) => {
                    return Err(ApiError::bad(
                        "image input is not supported: the server runs without --mmproj (got a part of type \"image_url\")",
                    ));
                }
                _ => {
                    return Err(ApiError::bad(format!(
                        "only text and image_url content is supported (got a part of type {})",
                        p.get("type").unwrap_or(&Value::Null)
                    )));
                }
            }
        }
    }
    Ok(images)
}

/// Replaces the k-th `<|image_pad|>` of `ids` by the cells of the k-th image.
pub(super) fn expand(
    ids: Vec<u32>,
    images: Vec<(prep::Pixels, u64)>,
) -> Result<(Vec<u32>, Vec<ImageInput>), ApiError> {
    let pads = ids.iter().filter(|&&t| t == IMAGE_PAD).count();
    if pads != images.len() {
        return Err(ApiError::bad(format!(
            "the prompt holds {pads} <|image_pad|> tokens for {} images: the token must not appear in text",
            images.len()
        )));
    }
    let extra: usize = images
        .iter()
        .map(|(px, _)| px.grid.tokens() as usize - 1)
        .sum();
    let mut out = Vec::with_capacity(ids.len() + extra);
    let mut inputs = Vec::with_capacity(images.len());
    let mut images = images.into_iter();
    for t in ids {
        if t == IMAGE_PAD {
            let (px, id) = images.next().unwrap();
            let n = px.grid.tokens() as usize;
            inputs.push(ImageInput {
                at: out.len(),
                id,
                px,
            });
            out.resize(out.len() + n, IMAGE_PAD);
        } else {
            out.push(t);
        }
    }
    Ok((out, inputs))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_decodes() {
        assert_eq!(base64("aGVsbG8=").unwrap(), b"hello");
        assert_eq!(base64("aGVs\nbG8").unwrap(), b"hello");
        assert_eq!(base64("-_8=").unwrap(), [0xfb, 0xff]);
        assert!(base64("a*b").is_none());
    }
}
