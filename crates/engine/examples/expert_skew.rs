use engine::decode::{Decoder, N_LAYER};
use engine::sample::SampleParams;
use engine::weights::load;
use gpu::Gpu;

fn main() {
    let path = std::env::var("AMD_ENGINE_MODEL").expect("AMD_ENGINE_MODEL");
    let w = model::Weights::open(&path).unwrap();
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &w.model, 3000 << 20).unwrap();
    let mut dec = Decoder::with_vision(&g, &dw, 65536, w.cfg.rms_eps, w.cfg.rope_freq_base as f32, false, true, 65536, false).unwrap();
    dec.set_expert_log(1).unwrap();

    let tok_lib = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    let prompt = "Explain how a modern GPU executes a mixture-of-experts transformer layer, including token routing, memory coalescing, and speculative decoding.";
    let ids = tok_lib.encode(prompt, true);
    let mut seq = ids.clone();

    // Feed prompt tokens using window_quiet + accept, then generate 300 tokens with window(1) + take_expert_ids.
    let mut pos = 0u32;
    for &t in &ids[..ids.len() - 1] {
        let prev = [
            pos.checked_sub(1).map(|i| seq[i as usize]),
            pos.checked_sub(2).map(|i| seq[i as usize]),
        ];
        let ple = model::ple::embedding(&w, &model::ple::rows(&w.cfg, t, prev));
        dec.step_quiet(t, pos, &ple).unwrap();
        pos += 1;
    }

    let mut counts = [[0u32; 256]; N_LAYER];
    let mut cur = *ids.last().unwrap();
    let p = [SampleParams::greedy()];
    for _ in 0..300 {
        let prev = [
            pos.checked_sub(1).map(|i| seq[i as usize]),
            pos.checked_sub(2).map(|i| seq[i as usize]),
        ];
        let ple = model::ple::embedding(&w, &model::ple::rows(&w.cfg, cur, prev));
        let (picks, _) = dec.window(&[cur], pos, &ple, &p).unwrap();
        dec.accept(1);
        if let Some(ex) = dec.take_expert_ids() {
            for il in 0..N_LAYER {
                for &e in &ex.ids[il * 8..(il + 1) * 8] {
                    counts[il][e as usize] += 1;
                }
            }
        }
        cur = picks[0].token;
        seq.push(cur);
        pos += 1;
    }

    println!("Layer | Unique/256 | Top-64 % | Top-128 % | Top-192 %");
    println!("------+------------+----------+-----------+----------");
    for il in 0..N_LAYER {
        let mut c = counts[il].to_vec();
        c.sort_unstable_by(|a, b| b.cmp(a));
        let total: u32 = c.iter().sum();
        let uniq = c.iter().filter(|&&x| x > 0).count();
        let pct = |k: usize| 100.0 * c[..k].iter().sum::<u32>() as f64 / total as f64;
        println!(
            "L{:02}   | {:3}/256    |  {:5.1}%  |   {:5.1}%  |   {:5.1}%",
            il,
            uniq,
            pct(64),
            pct(128),
            pct(192)
        );
    }

    dec.destroy();
    dw.free(&g);
}
