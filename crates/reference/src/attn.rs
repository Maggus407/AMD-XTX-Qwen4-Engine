//! Full-attention layer with the sparse block indexer.

use super::*;

impl Reference<'_> {
    /// Full-attention layer with the sparse block indexer (section 6). `pos` holds the M-RoPE position of
    /// every cell of the sequence including this chunk's, which are its last `x.len() / 2048`.
    pub(crate) fn attn(
        &self,
        cache: &mut AttnCache,
        a: &Attn,
        il: usize,
        pos: &[[u32; 3]],
        x: &[f32],
        tr: &mut Trace,
    ) -> Vec<f32> {
        let w = self.w;
        let c = &w.cfg;
        let t_n = x.len() / D;
        let pos0 = pos.len() - t_n;
        let eps = self.eps();
        let (nh, nkv, hd) = (c.n_head, c.n_head_kv, c.head_dim);
        let (ih, ihd) = (c.idx_heads, c.idx_head_dim);
        let base = c.rope_freq_base as f32;
        let ratio = c.compress_ratio;
        let n_top = c.idx_top_k / ratio;

        let qf = self.mm(&a.q_gate, x); // T × 8192
        tr.put_l("Qcur_full", il, &qf);
        let kf = self.mm(&a.k, x); // T × 512
        let vf = self.mm(&a.v, x); // T × 512
        tr.put_l("Kcur", il, &kf);
        tr.put_l("Vcur", il, &vf);
        let qn = vecf(w, &a.q_norm);
        let kn = vecf(w, &a.k_norm);
        let mut q = vec![0f32; t_n * nh * hd];
        let mut gate = vec![0f32; t_n * nh * hd];
        let mut k = vec![0f32; t_n * nkv * hd];
        for t in 0..t_n {
            for h in 0..nh {
                let src = &qf[t * 2 * nh * hd + 2 * h * hd..];
                q[(t * nh + h) * hd..(t * nh + h + 1) * hd].copy_from_slice(&rms_norm(
                    &src[..hd],
                    Some(&qn),
                    eps,
                ));
                gate[(t * nh + h) * hd..(t * nh + h + 1) * hd].copy_from_slice(&src[hd..2 * hd]);
            }
            for j in 0..nkv {
                let o = (t * nkv + j) * hd;
                k[o..o + hd].copy_from_slice(&rms_norm(&kf[o..o + hd], Some(&kn), eps));
            }
        }
        tr.put_l("Qcur_normed", il, &q);
        tr.put_l("Kcur_normed", il, &k);
        for t in 0..t_n {
            let rc = mrope_cache(pos[pos0 + t], c.rope_dims, base);
            for h in 0..nh {
                rope_apply(&mut q[(t * nh + h) * hd..(t * nh + h + 1) * hd], &rc);
            }
            for j in 0..nkv {
                rope_apply(&mut k[(t * nkv + j) * hd..(t * nkv + j + 1) * hd], &rc);
            }
        }
        tr.put_l("Qcur", il, &q);
        tr.put_l("Kcur", il, &k);
        tr.put_l("Vcur", il, &vf);
        let (mut kc, mut vc) = (k.clone(), vf.clone());
        self.kv_round(&mut kc);
        self.kv_round(&mut vc);
        cache.k.extend_from_slice(&kc);
        cache.v.extend_from_slice(&vc);

        // indexer keys: raw keys cached, complete blocks pooled
        let mut kraw = self.mm(&a.idx_k, x); // T × 128
        tr.put_l("indexer_k_raw", il, &kraw);
        self.kv_round(&mut kraw);
        cache.idx_raw.extend_from_slice(&kraw);
        let ikn = vecf(w, &a.idx_k_norm);
        let n_tok = pos0 + t_n;
        let mut new_pooled = Vec::new();
        for b in cache.idx_pooled.len() / ihd..n_tok / ratio {
            let mut m = vec![0f32; ihd];
            for r in 0..ratio {
                let row = &cache.idx_raw[(b * ratio + r) * ihd..(b * ratio + r + 1) * ihd];
                for i in 0..ihd {
                    m[i] += row[i];
                }
            }
            m.iter_mut().for_each(|v| *v /= ratio as f32);
            let mut p = rms_norm(&m, Some(&ikn), eps);
            // roped at the block's first member
            rope_apply(&mut p, &mrope_cache(pos[b * ratio], c.rope_dims, base));
            new_pooled.extend_from_slice(&p);
            self.kv_round(&mut p);
            cache.idx_pooled.extend_from_slice(&p);
        }
        tr.put_l("indexer_pool_k_new", il, &new_pooled);

        let iqf = self.mm(&a.idx_q, x); // T × 512
        let iqn = vecf(w, &a.idx_q_norm);
        let mut iq = vec![0f32; t_n * ih * ihd];
        for t in 0..t_n {
            let rc = mrope_cache(pos[pos0 + t], c.rope_dims, base);
            for hh in 0..ih {
                let o = (t * ih + hh) * ihd;
                let mut v = rms_norm(&iqf[o..o + ihd], Some(&iqn), eps);
                rope_apply(&mut v, &rc);
                iq[o..o + ihd].copy_from_slice(&v);
            }
        }
        tr.put_l("indexer_q", il, &iq);

        // per query token: block scores, selection, attention over the selected cells
        let iscale = 1.0 / (ihd as f32).sqrt();
        let kq_scale = 1.0 / (hd as f32).sqrt();
        let n_rep = nh / nkv;
        let per_tok: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)> = (0..t_n)
            .into_par_iter()
            .map(|t| {
                let r = pos0 + t;
                let nv = (r + 1) / ratio;
                let scores: Vec<f32> = (0..nv)
                    .map(|b| {
                        let pb = &cache.idx_pooled[b * ihd..(b + 1) * ihd];
                        let mut s = 0f32;
                        for hh in 0..ih {
                            let qv = &iq[(t * ih + hh) * ihd..(t * ih + hh + 1) * ihd];
                            s += ops::dot(qv, pb).max(0.0);
                        }
                        s * iscale
                    })
                    .collect();
                let mut chosen = Vec::new();
                let mut cells: Vec<usize> = if nv <= n_top {
                    (0..nv * ratio).collect()
                } else {
                    let mut idx: Vec<usize> = (0..nv).collect();
                    idx.sort_by(|&x, &y| scores[y].total_cmp(&scores[x]).then(x.cmp(&y)));
                    chosen = idx[..n_top].iter().map(|&b| b as f32).collect();
                    chosen.sort_by(f32::total_cmp);
                    let mut cl: Vec<usize> = idx[..n_top]
                        .iter()
                        .flat_map(|&b| b * ratio..(b + 1) * ratio)
                        .collect();
                    cl.sort_unstable();
                    cl
                };
                cells.extend(nv * ratio..=r); // tail: the incomplete block of the token
                let mut o = vec![0f32; nh * hd];
                for h in 0..nh {
                    let j = h / n_rep;
                    let qh = &q[(t * nh + h) * hd..(t * nh + h + 1) * hd];
                    let s: Vec<f32> = cells
                        .iter()
                        .map(|&cc| {
                            ops::dot(qh, &cache.k[(cc * nkv + j) * hd..(cc * nkv + j + 1) * hd])
                                * kq_scale
                        })
                        .collect();
                    let mx = s.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
                    let e: Vec<f64> = s.iter().map(|&v| ((v - mx) as f64).exp()).collect();
                    let sum: f64 = e.iter().sum();
                    let oh = &mut o[h * hd..(h + 1) * hd];
                    let mut acc = vec![0f64; hd];
                    for (&cc, &p) in cells.iter().zip(&e) {
                        let vr = &cache.v[(cc * nkv + j) * hd..(cc * nkv + j + 1) * hd];
                        for i in 0..hd {
                            acc[i] += p * vr[i] as f64;
                        }
                    }
                    for i in 0..hd {
                        oh[i] = (acc[i] / sum) as f32;
                    }
                }
                (scores, o, chosen)
            })
            .collect();
        let mut o = Vec::with_capacity(t_n * nh * hd);
        let mut all_scores = Vec::new();
        let mut all_chosen = Vec::new();
        for (s, ot, ch) in per_tok {
            all_scores.extend(s);
            o.extend(ot);
            all_chosen.extend(ch);
        }
        tr.put_l("indexer_score_ours", il, &all_scores);
        // sorted ids of the n_top picked blocks, for every token that has more than n_top visible blocks
        tr.put_l("indexer_topk_ours", il, &all_chosen);
        tr.put_l("attn_pregate", il, &o);
        let gs: Vec<f32> = gate.iter().map(|&v| sigmoid(v)).collect();
        tr.put_l("gate_sigmoid", il, &gs);
        for (ov, g) in o.iter_mut().zip(&gs) {
            *ov *= g;
        }
        tr.put_l("attn_gated", il, &o);
        let out = self.mm(&a.out, &o);
        tr.put_l("attn_output", il, &out);
        out
    }
}
