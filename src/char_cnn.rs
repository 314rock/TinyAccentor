//! Stage 2: Pure-Rust per-channel INT8 Dilated Residual 1D Char-CNN (`std` only, safe Rust).
//! Bit-exact arithmetic parity with Python `train_stage2.py`.

use crate::normalize::is_uk_vowel;

pub const MAX_LEN: usize = 48;

const UK_ALPHABET: [char; 33] = [
    'а', 'б', 'в', 'г', 'ґ', 'д', 'е', 'є', 'ж', 'з', 'и', 'і', 'ї', 'й', 'к', 'л', 'м', 'н', 'о',
    'п', 'р', 'с', 'т', 'у', 'ф', 'х', 'ц', 'ч', 'ш', 'щ', 'ь', 'ю', 'я',
];

#[inline]
pub fn char_to_id(ch: char) -> usize {
    if ch == '\'' {
        return 37;
    }
    if ch == '-' {
        return 38;
    }
    for (i, &c) in UK_ALPHABET.iter().enumerate() {
        if c == ch {
            return 4 + i;
        }
    }
    3 // <unk>
}

#[derive(Clone, Debug)]
pub struct QConv1d {
    pub out_ch: usize,
    pub in_ch: usize,
    pub kernel: usize,
    pub dilation: usize,
    pub pad: usize,
    /// Dequantized per-channel INT8 weights laid out as `[out_ch, in_ch, kernel]` (or `[out_ch, kernel, in_ch]` for fast channel-last dot!).
    /// Storing `[out_ch, kernel, in_ch]` lets every inner dot product stride contiguously over `in_ch`!
    pub w_oki: Vec<f32>,
    pub bias: Vec<f32>,
}

impl QConv1d {
    pub fn from_q8(
        q_oik: &[i8],
        scale: &[f32],
        bias: &[f32],
        out_ch: usize,
        in_ch: usize,
        kernel: usize,
        dilation: usize,
    ) -> Result<Self, String> {
        if q_oik.len() != out_ch * in_ch * kernel || scale.len() != out_ch || bias.len() != out_ch {
            return Err("QConv1d shape mismatch".to_string());
        }
        // Transpose [out_ch, in_ch, kernel] -> [out_ch, kernel, in_ch] while dequantizing
        let mut w_oki = vec![0.0f32; out_ch * kernel * in_ch];
        for o in 0..out_ch {
            let s = scale[o];
            for i in 0..in_ch {
                for k in 0..kernel {
                    let q = q_oik[(o * in_ch + i) * kernel + k];
                    w_oki[(o * kernel + k) * in_ch + i] = (q as f32) * s;
                }
            }
        }
        let pad = (kernel - 1) * dilation / 2;
        Ok(Self {
            out_ch,
            in_ch,
            kernel,
            dilation,
            pad,
            w_oki,
            bias: bias.to_vec(),
        })
    }
}

#[derive(Clone, Debug)]
pub struct LayerNorm1d {
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

#[derive(Clone, Debug)]
pub struct ResBlock {
    pub conv: QConv1d,
    pub norm: LayerNorm1d,
}

#[derive(Clone, Debug)]
pub struct CharPrediction {
    /// 0-based index among Ukrainian vowels of the word.
    pub vowel_idx: u8,
    /// Calibrated/softmax top-1 probability.
    pub top1_prob: f32,
    /// `p_top1 - p_top2` confidence margin (for Phase 3 soft uncertainty routing).
    pub margin: f32,
    /// Raw Stage 2 logits for every vowel in the word.
    pub vowel_logits: Vec<f32>,
    /// Softmax probability for every vowel in the word.
    pub vowel_probs: Vec<f32>,
}

#[derive(Clone, Debug)]
pub struct CharStressCnn {
    pub emb_dim: usize,
    pub channels: usize,
    /// Dequantized `[vocab_size, emb_dim]`
    pub emb: Vec<f32>,
    pub vocab_size: usize,
    pub stem: QConv1d,
    pub stem_norm: LayerNorm1d,
    pub blocks: Vec<ResBlock>,
    /// Head linear `[channels]` + scalar bias
    pub head_w: Vec<f32>,
    pub head_b: f32,
}

#[inline]
pub(crate) fn gelu_tanh(x: f32) -> f32 {
    // Matches torch.nn.functional.gelu(x, approximate="tanh")
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    const COEFF: f32 = 0.044_715;
    0.5 * x * (1.0 + (SQRT_2_OVER_PI * (x + COEFF * x * x * x)).tanh())
}

#[inline(always)]
pub(crate) fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    // 8-lane explicit chunking lets LLVM emit full 256-bit AVX2 / 128-bit WASM SIMD128 FMA
    // with zero unsafe code (`#![forbid(unsafe_code)]`).
    let mut acc = [0.0f32; 8];
    let mut a_chunks = a.chunks_exact(8);
    let mut b_chunks = b.chunks_exact(8);
    for (ac, bc) in (&mut a_chunks).zip(&mut b_chunks) {
        acc[0] += ac[0] * bc[0];
        acc[1] += ac[1] * bc[1];
        acc[2] += ac[2] * bc[2];
        acc[3] += ac[3] * bc[3];
        acc[4] += ac[4] * bc[4];
        acc[5] += ac[5] * bc[5];
        acc[6] += ac[6] * bc[6];
        acc[7] += ac[7] * bc[7];
    }
    let mut sum = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
    for (&x, &y) in a_chunks.remainder().iter().zip(b_chunks.remainder().iter()) {
        sum += x * y;
    }
    sum
}

/// Apply channel-last 1D conv: `input` is `[len, in_ch]`, writes `[len, out_ch]` into `out`.
/// Processes 4 output channels together per input slice so both `input` and `w_oki` stay hot in L1!
fn conv1d_cl(conv: &QConv1d, input: &[f32], len: usize, out: &mut [f32]) {
    let in_ch = conv.in_ch;
    let out_ch = conv.out_ch;
    let k = conv.kernel;
    let dil = conv.dilation;
    let pad = conv.pad;

    for t in 0..len {
        out[t * out_ch..(t + 1) * out_ch].copy_from_slice(&conv.bias);
    }

    for ki in 0..k {
        let shift = (ki * dil) as isize - pad as isize;
        let t_start = (-shift).max(0) as usize;
        let t_end = ((len as isize - shift).min(len as isize)).max(0) as usize;
        let mut o = 0usize;
        while o + 4 <= out_ch {
            let w0 = &conv.w_oki[((o) * k + ki) * in_ch..((o) * k + ki + 1) * in_ch];
            let w1 = &conv.w_oki[((o + 1) * k + ki) * in_ch..((o + 1) * k + ki + 1) * in_ch];
            let w2 = &conv.w_oki[((o + 2) * k + ki) * in_ch..((o + 2) * k + ki + 1) * in_ch];
            let w3 = &conv.w_oki[((o + 3) * k + ki) * in_ch..((o + 3) * k + ki + 1) * in_ch];
            for t in t_start..t_end {
                let src_pos = (t as isize + shift) as usize;
                let x = &input[src_pos * in_ch..(src_pos + 1) * in_ch];
                let dst = &mut out[t * out_ch + o..t * out_ch + o + 4];
                dst[0] += dot_f32(x, w0);
                dst[1] += dot_f32(x, w1);
                dst[2] += dot_f32(x, w2);
                dst[3] += dot_f32(x, w3);
            }
            o += 4;
        }
        while o < out_ch {
            let w = &conv.w_oki[(o * k + ki) * in_ch..(o * k + ki + 1) * in_ch];
            for t in t_start..t_end {
                let src_pos = (t as isize + shift) as usize;
                let x = &input[src_pos * in_ch..(src_pos + 1) * in_ch];
                out[t * out_ch + o] += dot_f32(x, w);
            }
            o += 1;
        }
    }
}

fn layer_norm_gelu_inplace(buf: &mut [f32], len: usize, ch: usize, ln: &LayerNorm1d) {
    let inv_c = 1.0f32 / (ch as f32);
    for t in 0..len {
        let row = &mut buf[t * ch..(t + 1) * ch];
        let mut mean = 0.0f32;
        for &v in row.iter() {
            mean += v;
        }
        mean *= inv_c;
        let mut var = 0.0f32;
        for &v in row.iter() {
            let d = v - mean;
            var += d * d;
        }
        let inv_std = 1.0f32 / (var * inv_c + 1e-5f32).sqrt();
        for c in 0..ch {
            let norm = (row[c] - mean) * inv_std * ln.weight[c] + ln.bias[c];
            row[c] = gelu_tanh(norm);
        }
    }
}

impl CharStressCnn {
    /// Predict stressed vowel index and uncertainty margin for a normalized lowercase Ukrainian word.
    /// Uses `L = MAX_LEN` (`48`) to match Python `train_stage2.py` padding bit-for-bit.
    pub fn predict(&self, norm_word: &str) -> Option<CharPrediction> {
        let mut ids = [0usize; MAX_LEN];
        let mut vowel_positions = [0usize; MAX_LEN];
        let mut n_vowels = 0usize;

        ids[0] = 1; // <bos>
        let mut len = 1usize;
        for ch in norm_word.chars() {
            if len >= MAX_LEN - 1 {
                break;
            }
            ids[len] = char_to_id(ch);
            if is_uk_vowel(ch) {
                vowel_positions[n_vowels] = len;
                n_vowels += 1;
            }
            len += 1;
        }
        ids[len] = 2; // <eos>
        if n_vowels < 2 {
            return None;
        }

        // Embed [MAX_LEN, emb_dim]
        let mut emb_buf = vec![0.0f32; MAX_LEN * self.emb_dim];
        for t in 0..MAX_LEN {
            let cid = ids[t].min(self.vocab_size - 1);
            let src = &self.emb[cid * self.emb_dim..(cid + 1) * self.emb_dim];
            emb_buf[t * self.emb_dim..(t + 1) * self.emb_dim].copy_from_slice(src);
        }

        // Stem: Conv1d + LayerNorm + GELU
        let mut x = vec![0.0f32; MAX_LEN * self.channels];
        conv1d_cl(&self.stem, &emb_buf, MAX_LEN, &mut x);
        layer_norm_gelu_inplace(&mut x, MAX_LEN, self.channels, &self.stem_norm);

        // Residual dilated blocks
        let mut h = vec![0.0f32; MAX_LEN * self.channels];
        for blk in &self.blocks {
            conv1d_cl(&blk.conv, &x, MAX_LEN, &mut h);
            layer_norm_gelu_inplace(&mut h, MAX_LEN, self.channels, &blk.norm);
            for i in 0..x.len() {
                x[i] += h[i];
            }
        }

        // Linear head ONLY on vowel positions -> softmax
        let mut logits = Vec::with_capacity(n_vowels);
        let mut max_logit = f32::NEG_INFINITY;
        for &pos in &vowel_positions[..n_vowels] {
            let row = &x[pos * self.channels..(pos + 1) * self.channels];
            let l = dot_f32(row, &self.head_w) + self.head_b;
            if l > max_logit {
                max_logit = l;
            }
            logits.push(l);
        }

        let mut probs = Vec::with_capacity(n_vowels);
        let mut sum_exp = 0.0f32;
        for &l in &logits {
            let e = (l - max_logit).exp();
            probs.push(e);
            sum_exp += e;
        }
        let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
        let mut best_idx = 0usize;
        let mut top1 = -1.0f32;
        let mut top2 = -1.0f32;
        for (i, p) in probs.iter_mut().enumerate() {
            *p *= inv_sum;
            if *p > top1 {
                top2 = top1;
                top1 = *p;
                best_idx = i;
            } else if *p > top2 {
                top2 = *p;
            }
        }
        let margin = (top1 - top2.max(0.0)).max(0.0);

        Some(CharPrediction {
            vowel_idx: best_idx as u8,
            top1_prob: top1,
            margin,
            vowel_logits: logits,
            vowel_probs: probs,
        })
    }
}
