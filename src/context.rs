//! Stage 3: Pure-Rust, zero-dependency Contextual All-Valid-Vowels Stress Resolver (`#![forbid(unsafe_code)]`).
//! Bit-exact arithmetic parity with Python `phase3/stage3_model.py`.
//!
//! Architecture:
//!   - Deterministic greedy longest-match WordPiece + 6 morphological affixes + 12 word-shape features
//!   - Pre-LN Transformer with half-split RoPE and GELU-tanh (or 2L BiGRU)
//!   - Universal All-Valid-Vowels Pointer Head scoring EVERY valid vowel `0..nv-1`
//!     (supports registered homographs, unregistered homographs, and calibrated Stage 2 OOV correction!)

use std::collections::{HashMap, HashSet};

use crate::char_cnn::{char_to_id, dot_f32, gelu_tanh};
use crate::dict::HomographTable;
use crate::normalize::is_uk_vowel;

pub const MAX_TOKS: usize = 64;
pub const MAX_PIECES: usize = 4;
pub const MAX_VOWELS: usize = 12;
pub const CHAR_WIN: usize = 7;

const UK_PREPOSITIONS: &[&str] = &[
    "в", "у", "на", "до", "від", "із", "з", "зі", "за", "під", "над", "при", "про",
    "для", "без", "через", "після", "перед", "між", "по", "біля", "коло", "крізь",
    "проти", "серед", "понад", "попід", "поза", "ради", "заради", "о", "об", "к", "поміж",
];

const UK_CONJ_PART: &[&str] = &[
    "і", "й", "та", "але", "а", "бо", "що", "щоб", "як", "якщо", "коли", "чи", "або",
    "не", "ні", "би", "б", "же", "ж", "ось", "от", "це", "то", "таки", "навіть", "лише", "тільки",
];

const PUNCT_TOKENS: &[&str] = &[
    ".", ",", "!", "?", ";", ":", "(", ")", "«", "»", "\"", "—", "–", "-", "<num>", "<other>",
];

#[derive(Clone, Debug)]
pub struct RoutingConfig {
    pub stage2_temp: f32,
    pub stage3_temp: f32,
    pub homograph_soft_beta: f32,
    pub oov_margin_tau: f32,
    pub oov_ctx_lambda: f32,
    pub unambig_override_tau: f32,
}

impl Default for RoutingConfig {
    fn default() -> Self {
        Self {
            stage2_temp: 1.2,
            stage3_temp: 1.0,
            homograph_soft_beta: 999.0,
            oov_margin_tau: 0.7,
            oov_ctx_lambda: 0.75,
            unambig_override_tau: 1.01,
        }
    }
}

#[derive(Clone, Debug)]
pub struct LinearLayer {
    pub out_dim: usize,
    pub in_dim: usize,
    /// Dequantized `[out_dim, in_dim]` row-major weights
    pub w: Vec<f32>,
    pub bias: Option<Vec<f32>>,
}

impl LinearLayer {
    #[inline]
    pub fn apply_vec(&self, x: &[f32], out: &mut [f32]) {
        debug_assert_eq!(x.len(), self.in_dim);
        debug_assert_eq!(out.len(), self.out_dim);
        let mut o = 0usize;
        while o + 4 <= self.out_dim {
            let r0 = &self.w[o * self.in_dim..(o + 1) * self.in_dim];
            let r1 = &self.w[(o + 1) * self.in_dim..(o + 2) * self.in_dim];
            let r2 = &self.w[(o + 2) * self.in_dim..(o + 3) * self.in_dim];
            let r3 = &self.w[(o + 3) * self.in_dim..(o + 4) * self.in_dim];
            out[o] = dot_f32(x, r0);
            out[o + 1] = dot_f32(x, r1);
            out[o + 2] = dot_f32(x, r2);
            out[o + 3] = dot_f32(x, r3);
            o += 4;
        }
        while o < self.out_dim {
            let r = &self.w[o * self.in_dim..(o + 1) * self.in_dim];
            out[o] = dot_f32(x, r);
            o += 1;
        }
        if let Some(ref b) = self.bias {
            for i in 0..self.out_dim {
                out[i] += b[i];
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct Ln1d {
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

impl Ln1d {
    #[inline]
    pub fn apply_row(&self, x: &[f32], out: &mut [f32]) {
        let d = x.len();
        let inv_d = 1.0f32 / (d as f32);
        let mut mean = 0.0f32;
        for &v in x {
            mean += v;
        }
        mean *= inv_d;
        let mut var = 0.0f32;
        for &v in x {
            let diff = v - mean;
            var += diff * diff;
        }
        let inv_std = 1.0f32 / (var * inv_d + 1e-5f32).sqrt();
        for i in 0..d {
            out[i] = (x[i] - mean) * inv_std * self.weight[i] + self.bias[i];
        }
    }
}

#[derive(Clone, Debug)]
pub struct TxBlock {
    pub n_heads: usize,
    pub head_dim: usize,
    pub norm1: Ln1d,
    pub qkv: LinearLayer,
    pub out_proj: LinearLayer,
    pub norm2: Ln1d,
    pub fc1: LinearLayer,
    pub fc2: LinearLayer,
}

#[derive(Clone, Debug)]
pub struct GruDirWeights {
    pub hidden: usize,
    pub in_dim: usize,
    pub w_ih: Vec<f32>, // [3*hidden, in_dim]
    pub w_hh: Vec<f32>, // [3*hidden, hidden]
    pub b_ih: Vec<f32>, // [3*hidden]
    pub b_hh: Vec<f32>, // [3*hidden]
}

#[derive(Clone, Debug)]
pub struct BiGruLayer {
    pub fwd: GruDirWeights,
    pub bwd: GruDirWeights,
}

#[derive(Clone, Debug)]
pub enum Backbone {
    Transformer {
        blocks: Vec<TxBlock>,
        rope_cos: Vec<f32>, // [128, head_dim/2]
        rope_sin: Vec<f32>,
    },
    BiGru {
        layers: Vec<BiGruLayer>,
        gru_proj: LinearLayer,
    },
}

#[derive(Clone, Debug)]
pub struct Stage3Vocab {
    pub sub_map: HashMap<String, usize>,
    pub aff_map: HashMap<String, usize>,
    pub prep_set: HashSet<&'static str>,
    pub conj_set: HashSet<&'static str>,
    pub punct_set: HashSet<&'static str>,
}

impl Stage3Vocab {
    pub fn new(subwords: Vec<String>, affixes: Vec<String>) -> Self {
        let mut sub_map = HashMap::with_capacity(subwords.len() * 2);
        for (i, s) in subwords.into_iter().enumerate() {
            sub_map.insert(s, i);
        }
        let mut aff_map = HashMap::with_capacity(affixes.len() * 2);
        for (i, a) in affixes.into_iter().enumerate() {
            aff_map.insert(a, i);
        }
        Self {
            sub_map,
            aff_map,
            prep_set: UK_PREPOSITIONS.iter().copied().collect(),
            conj_set: UK_CONJ_PART.iter().copied().collect(),
            punct_set: PUNCT_TOKENS.iter().copied().collect(),
        }
    }

    pub fn wordpiece_encode(&self, word: &str) -> [usize; MAX_PIECES] {
        let mut out = [0usize; MAX_PIECES];
        if let Some(&id) = self.sub_map.get(word) {
            out[0] = id;
            return out;
        }
        let chars: Vec<char> = word.chars().collect();
        let n = chars.len();
        let mut start = 0usize;
        let mut count = 0usize;
        let mut buf = String::with_capacity(word.len() + 2);
        while start < n && count < MAX_PIECES {
            let mut end = n;
            let mut found = None;
            while start < end {
                buf.clear();
                if start > 0 {
                    buf.push_str("##");
                }
                for &c in &chars[start..end] {
                    buf.push(c);
                }
                if let Some(&tid) = self.sub_map.get(buf.as_str()) {
                    found = Some(tid);
                    break;
                }
                end -= 1;
            }
            if let Some(tid) = found {
                out[count] = tid;
                count += 1;
                start = end;
            } else {
                out[0] = 1; // <unk>
                out[1] = 0;
                out[2] = 0;
                out[3] = 0;
                return out;
            }
        }
        if count == 0 {
            out[0] = 1;
        }
        out
    }

    pub fn affix_encode(&self, word: &str) -> [usize; 6] {
        let chars: Vec<char> = word.chars().collect();
        let n = chars.len();
        let mut ids = [0usize; 6];
        let mut buf = String::with_capacity(16);
        let specs: [(bool, usize, &str); 6] = [
            (true, 1, "s1:"),
            (true, 2, "s2:"),
            (true, 3, "s3:"),
            (true, 4, "s4:"),
            (false, 2, "p2:"),
            (false, 3, "p3:"),
        ];
        for (slot, &(is_suf, k, pref)) in specs.iter().enumerate() {
            let min_len = if is_suf { k + 1 } else { k + 2 };
            if n >= min_len {
                buf.clear();
                buf.push_str(pref);
                if is_suf {
                    for &c in &chars[n - k..n] {
                        buf.push(c);
                    }
                } else {
                    for &c in &chars[0..k] {
                        buf.push(c);
                    }
                }
                if let Some(&id) = self.aff_map.get(buf.as_str()) {
                    ids[slot] = id;
                }
            }
        }
        ids
    }
}

#[inline]
pub fn is_uk_word_token(raw: &str) -> bool {
    if raw.is_empty() {
        return false;
    }
    raw.chars().all(|c| {
        matches!(
            c,
            'А'..='Я' | 'а'..='я' | 'Є' | 'є' | 'І' | 'і' | 'Ї' | 'ї' | 'Ґ' | 'ґ'
                | '\'' | '’' | 'ʼ' | '-'
        )
    })
}

pub fn norm_uk_word(raw: &str) -> String {
    let mut s = String::with_capacity(raw.len());
    for c in raw.chars() {
        let c = match c {
            '’' | 'ʼ' | '`' | '‘' => '\'',
            _ => c,
        };
        for lc in c.to_lowercase() {
            s.push(lc);
        }
    }
    s.trim_matches(|c| c == '-' || c == '\'').to_string()
}

pub fn extract_vowel_windows(nw: &str) -> ([[usize; CHAR_WIN]; MAX_VOWELS], usize) {
    let mut cids = Vec::with_capacity(48);
    cids.push(1usize); // <bos>
    let mut vpos = Vec::with_capacity(MAX_VOWELS);
    for (idx, ch) in nw.chars().take(46).enumerate() {
        cids.push(char_to_id(ch));
        if is_uk_vowel(ch) && vpos.len() < MAX_VOWELS {
            vpos.push(idx + 1);
        }
    }
    cids.push(2usize); // <eos>
    let nv = vpos.len();
    let mut wins = [[0usize; CHAR_WIN]; MAX_VOWELS];
    let len = cids.len() as isize;
    for (vi, &p) in vpos.iter().enumerate() {
        for (k, off) in [-3isize, -2, -1, 0, 1, 2, 3].iter().enumerate() {
            let idx = p as isize + *off;
            if idx >= 0 && idx < len {
                wins[vi][k] = cids[idx as usize];
            }
        }
    }
    (wins, nv)
}

#[derive(Clone, Debug)]
pub struct Stage3ContextualModel {
    pub d_model: usize,
    pub sub_dim: usize,
    pub aff_dim: usize,
    pub head_dim: usize,
    pub vocab: Stage3Vocab,
    pub routing: RoutingConfig,

    // Input embeddings
    pub sub_emb: Vec<f32>, // [vocab_size, sub_dim]
    pub sub_proj: LinearLayer,
    pub aff_emb: Vec<f32>, // [affix_size, aff_dim]
    pub aff_proj: LinearLayer,
    pub shape_proj: LinearLayer,
    pub in_norm: Ln1d,

    // Sequence backbone
    pub backbone: Backbone,
    pub out_norm: Ln1d,

    // Universal All-Valid-Vowels Pointer Head
    pub char_emb: Vec<f32>, // [40, 24]
    pub vpos_emb: Vec<f32>, // [12, 16]
    pub vrev_emb: Vec<f32>, // [12, 16]
    pub nv_emb: Vec<f32>,   // [13, 16]
    pub vowel_mlp: LinearLayer,
    pub vowel_bias: LinearLayer,
    pub ctx_query: LinearLayer,
    pub ctx_abs_bias: LinearLayer,
    pub ctx_rev_bias: LinearLayer,
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn run_gru_dir(g: &GruDirWeights, input: &[f32], seq_len: usize, reverse: bool, out: &mut [f32], out_stride: usize, out_offset: usize) {
    let h = g.hidden;
    let in_d = g.in_dim;
    let mut state = vec![0.0f32; h];
    let mut gi = vec![0.0f32; 3 * h];
    let mut gh = vec![0.0f32; 3 * h];

    for step in 0..seq_len {
        let t = if reverse { seq_len - 1 - step } else { step };
        let x = &input[t * in_d..(t + 1) * in_d];
        for r in 0..3 * h {
            gi[r] = dot_f32(x, &g.w_ih[r * in_d..(r + 1) * in_d]) + g.b_ih[r];
            gh[r] = dot_f32(&state, &g.w_hh[r * h..(r + 1) * h]) + g.b_hh[r];
        }
        let dst = &mut out[t * out_stride + out_offset..t * out_stride + out_offset + h];
        for j in 0..h {
            let r_gate = sigmoid(gi[j] + gh[j]);
            let z_gate = sigmoid(gi[h + j] + gh[h + j]);
            let n_gate = (gi[2 * h + j] + r_gate * gh[2 * h + j]).tanh();
            let next_h = (1.0 - z_gate) * n_gate + z_gate * state[j];
            state[j] = next_h;
            dst[j] = next_h;
        }
    }
}

impl Stage3ContextualModel {
    /// Score ALL valid vowels for every token in `raw_tokens` (automatically handles sentences > 64 tokens via sliding window).
    /// Returns a `Vec<Vec<f32>>` of length `raw_tokens.len()`, where entry `t` has length `nvowels(t)` (empty if `< 2` vowels or non-word).
    pub fn score_tokens(&self, raw_tokens: &[String], homographs: &HomographTable) -> Vec<Vec<f32>> {
        let n = raw_tokens.len();
        if n == 0 {
            return Vec::new();
        }
        if n <= MAX_TOKS {
            return self.score_window(raw_tokens, homographs);
        }
        // Sliding window with stride 32, preferring center context for interior tokens
        let mut results: Vec<Vec<f32>> = vec![Vec::new(); n];
        let mut best_dist: Vec<usize> = vec![0; n];
        let mut start = 0usize;
        while start < n {
            let end = (start + MAX_TOKS).min(n);
            let win_res = self.score_window(&raw_tokens[start..end], homographs);
            let wlen = end - start;
            for local in 0..wlen {
                let global = start + local;
                let dist_edge = local.min(wlen - 1 - local) + 1;
                if results[global].is_empty() || dist_edge >= best_dist[global] {
                    results[global] = win_res[local].clone();
                    best_dist[global] = dist_edge;
                }
            }
            if end == n {
                break;
            }
            start += 32;
        }
        results
    }

    fn score_window(&self, toks: &[String], homographs: &HomographTable) -> Vec<Vec<f32>> {
        let t_len = toks.len();
        let d = self.d_model;
        let mut x = vec![0.0f32; t_len * d];
        let mut wins_all: Vec<([[usize; CHAR_WIN]; MAX_VOWELS], usize, bool)> = Vec::with_capacity(t_len);

        let mut se_mean = vec![0.0f32; self.sub_dim];
        let mut ae_sum = vec![0.0f32; self.aff_dim];
        let mut p_sub = vec![0.0f32; d];
        let mut p_aff = vec![0.0f32; d];
        let mut p_shp = vec![0.0f32; d];
        let mut row_tmp = vec![0.0f32; d];
        let inv_sqrt6 = 1.0f32 / 6.0f32.sqrt();

        for (t, raw) in toks.iter().enumerate() {
            let is_word_raw = is_uk_word_token(raw);
            let ctok = if is_word_raw {
                let nw = norm_uk_word(raw);
                if nw.is_empty() { "<other>".to_string() } else { nw }
            } else if raw.chars().all(|c| c.is_ascii_digit()) {
                "<num>".to_string()
            } else if self.vocab.punct_set.contains(raw.as_str()) {
                raw.clone()
            } else {
                "<other>".to_string()
            };
            let is_word = is_word_raw && ctok != "<other>" && ctok != "<num>";

            // Subword masked mean
            let pids = self.vocab.wordpiece_encode(&ctok);
            se_mean.fill(0.0);
            let mut pcnt = 0.0f32;
            for &pid in &pids {
                if pid != 0 {
                    let src = &self.sub_emb[pid * self.sub_dim..(pid + 1) * self.sub_dim];
                    for c in 0..self.sub_dim {
                        se_mean[c] += src[c];
                    }
                    pcnt += 1.0;
                }
            }
            if pcnt > 0.0 {
                let inv_p = 1.0 / pcnt;
                for v in &mut se_mean {
                    *v *= inv_p;
                }
            }

            // Affixes + vowel windows
            ae_sum.fill(0.0);
            let (wins, nv) = if is_word {
                let aids = self.vocab.affix_encode(&ctok);
                for &aid in &aids {
                    if aid != 0 {
                        let src = &self.aff_emb[aid * self.aff_dim..(aid + 1) * self.aff_dim];
                        for c in 0..self.aff_dim {
                            ae_sum[c] += src[c];
                        }
                    }
                }
                for v in &mut ae_sum {
                    *v *= inv_sqrt6;
                }
                extract_vowel_windows(&ctok)
            } else {
                ([[0usize; CHAR_WIN]; MAX_VOWELS], 0usize)
            };
            wins_all.push((wins, nv, is_word));

            // 12 word-shape floats
            let letters: Vec<char> = raw.chars().filter(|c| c.is_alphabetic()).collect();
            let is_title = !letters.is_empty()
                && letters[0].is_uppercase()
                && letters[1..].iter().any(|c| c.is_lowercase());
            let is_allcaps = letters.len() >= 2 && letters.iter().all(|c| c.is_uppercase());
            let mut shp = [0.0f32; 12];
            shp[0] = if t == 0 { 1.0 } else { 0.0 };
            shp[1] = if is_title { 1.0 } else { 0.0 };
            shp[2] = if is_allcaps { 1.0 } else { 0.0 };
            shp[3] = if is_word || ctok == "<num>" { 0.0 } else { 1.0 };
            shp[4] = if ctok == "<num>" { 1.0 } else { 0.0 };
            shp[5] = if is_word && ctok.contains('-') { 1.0 } else { 0.0 };
            shp[6] = if is_word && ctok.contains('\'') { 1.0 } else { 0.0 };
            shp[7] = (nv.min(8) as f32) / 8.0;
            shp[8] = if is_word { (ctok.chars().count().min(16) as f32) / 16.0 } else { 0.0 };
            shp[9] = if is_word && homographs.get(&ctok).is_some() { 1.0 } else { 0.0 };
            shp[10] = if is_word && self.vocab.prep_set.contains(ctok.as_str()) { 1.0 } else { 0.0 };
            shp[11] = if is_word && self.vocab.conj_set.contains(ctok.as_str()) { 1.0 } else { 0.0 };

            self.sub_proj.apply_vec(&se_mean, &mut p_sub);
            self.aff_proj.apply_vec(&ae_sum, &mut p_aff);
            self.shape_proj.apply_vec(&shp, &mut p_shp);
            for c in 0..d {
                row_tmp[c] = p_sub[c] + p_aff[c] + p_shp[c];
            }
            self.in_norm.apply_row(&row_tmp, &mut x[t * d..(t + 1) * d]);
        }

        // Backbone forward
        let mut h = vec![0.0f32; t_len * d];
        match &self.backbone {
            Backbone::Transformer { blocks, rope_cos, rope_sin } => {
                let mut cur = x;
                let mut norm_buf = vec![0.0f32; t_len * d];
                let mut qkv_buf = vec![0.0f32; t_len * 3 * d];
                let mut ctx_buf = vec![0.0f32; t_len * d];
                let mut proj_buf = vec![0.0f32; d];
                let mut scores = vec![0.0f32; t_len];

                for blk in blocks {
                    let nh = blk.n_heads;
                    let dh = blk.head_dim;
                    let half = dh / 2;
                    let scale = 1.0f32 / (dh as f32).sqrt();

                    // Norm1 + QKV
                    for t in 0..t_len {
                        blk.norm1.apply_row(&cur[t * d..(t + 1) * d], &mut norm_buf[t * d..(t + 1) * d]);
                        blk.qkv.apply_vec(&norm_buf[t * d..(t + 1) * d], &mut qkv_buf[t * 3 * d..(t + 1) * 3 * d]);
                    }
                    // Apply RoPE to Q and K in-place inside qkv_buf
                    for t in 0..t_len {
                        let cos = &rope_cos[t * half..(t + 1) * half];
                        let sin = &rope_sin[t * half..(t + 1) * half];
                        let base = t * 3 * d;
                        for hi in 0..nh {
                            // Q
                            let qb = base + hi * dh;
                            for j in 0..half {
                                let x1 = qkv_buf[qb + j];
                                let x2 = qkv_buf[qb + half + j];
                                qkv_buf[qb + j] = x1 * cos[j] - x2 * sin[j];
                                qkv_buf[qb + half + j] = x1 * sin[j] + x2 * cos[j];
                            }
                            // K
                            let kb = base + d + hi * dh;
                            for j in 0..half {
                                let x1 = qkv_buf[kb + j];
                                let x2 = qkv_buf[kb + half + j];
                                qkv_buf[kb + j] = x1 * cos[j] - x2 * sin[j];
                                qkv_buf[kb + half + j] = x1 * sin[j] + x2 * cos[j];
                            }
                        }
                    }

                    // Multi-head self-attention
                    ctx_buf.fill(0.0);
                    for hi in 0..nh {
                        for ti in 0..t_len {
                            let q = &qkv_buf[ti * 3 * d + hi * dh..ti * 3 * d + (hi + 1) * dh];
                            let mut max_s = f32::NEG_INFINITY;
                            for tj in 0..t_len {
                                let k = &qkv_buf[tj * 3 * d + d + hi * dh..tj * 3 * d + d + (hi + 1) * dh];
                                let s = dot_f32(q, k) * scale;
                                scores[tj] = s;
                                if s > max_s {
                                    max_s = s;
                                }
                            }
                            let mut sum_e = 0.0f32;
                            for tj in 0..t_len {
                                let e = (scores[tj] - max_s).exp();
                                scores[tj] = e;
                                sum_e += e;
                            }
                            let inv_e = 1.0 / sum_e;
                            let dst = &mut ctx_buf[ti * d + hi * dh..ti * d + (hi + 1) * dh];
                            for tj in 0..t_len {
                                let w = scores[tj] * inv_e;
                                let v = &qkv_buf[tj * 3 * d + 2 * d + hi * dh..tj * 3 * d + 2 * d + (hi + 1) * dh];
                                for c in 0..dh {
                                    dst[c] += w * v[c];
                                }
                            }
                        }
                    }

                    // Out proj + residual
                    for t in 0..t_len {
                        blk.out_proj.apply_vec(&ctx_buf[t * d..(t + 1) * d], &mut proj_buf);
                        for c in 0..d {
                            cur[t * d + c] += proj_buf[c];
                        }
                    }

                    // FFN: norm2 -> fc1 -> gelu_tanh -> fc2 + residual
                    let ffn_d = blk.fc1.out_dim;
                    let mut ffn_buf = vec![0.0f32; ffn_d];
                    for t in 0..t_len {
                        blk.norm2.apply_row(&cur[t * d..(t + 1) * d], &mut row_tmp);
                        blk.fc1.apply_vec(&row_tmp, &mut ffn_buf);
                        for v in &mut ffn_buf {
                            *v = gelu_tanh(*v);
                        }
                        blk.fc2.apply_vec(&ffn_buf, &mut proj_buf);
                        for c in 0..d {
                            cur[t * d + c] += proj_buf[c];
                        }
                    }
                }
                for t in 0..t_len {
                    self.out_norm.apply_row(&cur[t * d..(t + 1) * d], &mut h[t * d..(t + 1) * d]);
                }
            }
            Backbone::BiGru { layers, gru_proj } => {
                let mut cur_in = x.clone();
                let mut cur_dim = d;
                for lay in layers {
                    let hid = lay.fwd.hidden;
                    let mut next_buf = vec![0.0f32; t_len * 2 * hid];
                    run_gru_dir(&lay.fwd, &cur_in, t_len, false, &mut next_buf, 2 * hid, 0);
                    run_gru_dir(&lay.bwd, &cur_in, t_len, true, &mut next_buf, 2 * hid, hid);
                    cur_in = next_buf;
                    cur_dim = 2 * hid;
                }
                let mut proj_buf = vec![0.0f32; d];
                for t in 0..t_len {
                    gru_proj.apply_vec(&cur_in[t * cur_dim..(t + 1) * cur_dim], &mut proj_buf);
                    for c in 0..d {
                        row_tmp[c] = x[t * d + c] + proj_buf[c];
                    }
                    self.out_norm.apply_row(&row_tmp, &mut h[t * d..(t + 1) * d]);
                }
            }
        }

        // Universal All-Valid-Vowels Pointer Head
        let hd = self.head_dim;
        let inv_sqrt_hd = 1.0f32 / (hd as f32).sqrt();
        let mut q = vec![0.0f32; hd];
        let mut b_abs = [0.0f32; MAX_VOWELS];
        let mut b_rev = [0.0f32; MAX_VOWELS];
        let mut v_feat = vec![0.0f32; CHAR_WIN * 24 + 48];
        let mut u = vec![0.0f32; hd];
        let mut b_u = [0.0f32; 1];

        let mut results = Vec::with_capacity(t_len);
        for t in 0..t_len {
            let (ref wins, nv, is_word) = wins_all[t];
            if !is_word || nv < 2 {
                results.push(Vec::new());
                continue;
            }
            let ht = &h[t * d..(t + 1) * d];
            self.ctx_query.apply_vec(ht, &mut q);
            self.ctx_abs_bias.apply_vec(ht, &mut b_abs);
            self.ctx_rev_bias.apply_vec(ht, &mut b_rev);

            let nv_c = nv.min(MAX_VOWELS);
            let nv_e = &self.nv_emb[nv_c * 16..(nv_c + 1) * 16];
            let mut logits = Vec::with_capacity(nv);

            for vi in 0..nv {
                // 7 char embeddings [7 * 24 = 168]
                for k in 0..CHAR_WIN {
                    let cid = wins[vi][k].min(39);
                    v_feat[k * 24..(k + 1) * 24].copy_from_slice(&self.char_emb[cid * 24..(cid + 1) * 24]);
                }
                let rev_i = (nv - 1 - vi).min(MAX_VOWELS - 1);
                v_feat[168..184].copy_from_slice(&self.vpos_emb[vi * 16..(vi + 1) * 16]);
                v_feat[184..200].copy_from_slice(&self.vrev_emb[rev_i * 16..(rev_i + 1) * 16]);
                v_feat[200..216].copy_from_slice(nv_e);

                self.vowel_mlp.apply_vec(&v_feat, &mut u);
                for val in &mut u {
                    *val = gelu_tanh(*val);
                }
                self.vowel_bias.apply_vec(&u, &mut b_u);
                let l = dot_f32(&q, &u) * inv_sqrt_hd + b_abs[vi] + b_rev[rev_i] + b_u[0];
                logits.push(l);
            }
            results.push(logits);
        }
        results
    }
}
