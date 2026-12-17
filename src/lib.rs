//! `tinyaccent` — Ultra-compact, offline Ukrainian contextual lexical stress engine
//! in pure Rust/WASM with zero external runtime dependencies.

#![cfg_attr(not(feature = "simd"), forbid(unsafe_code))]

pub mod char_cnn;
pub mod context;
pub mod dict;
pub mod format;
pub mod normalize;
#[cfg(feature = "simd")]
mod simd_kernels;

pub use char_cnn::CharPrediction;
pub use context::{RoutingConfig, Stage3ContextualModel};
pub use dict::HomographEntry;
pub use format::Stage2Bundle;
pub use normalize::{HomographFallback, Options, SpanKind, StressFormat, TokenSpan};

use normalize::{is_uk_vowel, is_unstressed_hyphen_affix, render_word, tokenize_spans};

#[derive(Clone, Debug, PartialEq)]
pub enum DecisionSource {
    ManualLocked,
    MonosyllableSkipped,
    HomographPrior,
    ContextHomograph,
    ContextOovFusion,
    ContextOverride,
    ExceptionTable,
    CharCnn,
    CompoundSplit,
    Unstressed,
}

#[derive(Clone, Debug)]
pub struct TokenAnalysis {
    pub clean_raw: String,
    pub norm: String,
    pub output: String,
    pub primary_vowels: Vec<u8>,
    pub secondary_vowels: Vec<u8>,
    pub source: DecisionSource,
    /// Candidate bitmask if token is a known Stage-1 homograph (0 otherwise).
    pub homograph_mask: u16,
    /// Calibrated confidence score/margin.
    pub confidence: f32,
}

#[derive(Clone, Debug)]
pub struct Analysis {
    pub text: String,
    pub tokens: Vec<TokenAnalysis>,
}

pub struct Accentuator {
    bundle: Stage2Bundle,
}

fn softmax_temp(logits: &[f32], temp: f32) -> Vec<f32> {
    let inv_t = 1.0f32 / temp.max(1e-4);
    let mut max_z = f32::NEG_INFINITY;
    for &l in logits {
        let z = l * inv_t;
        if z > max_z {
            max_z = z;
        }
    }
    let mut probs = Vec::with_capacity(logits.len());
    let mut sum = 0.0f32;
    for &l in logits {
        let e = (l * inv_t - max_z).exp();
        probs.push(e);
        sum += e;
    }
    let inv_s = if sum > 0.0 { 1.0 / sum } else { 0.0 };
    for p in &mut probs {
        *p *= inv_s;
    }
    probs
}

fn top1_and_margin(probs: &[f32]) -> (usize, f32, f32) {
    let mut best = 0usize;
    let mut top1 = -1.0f32;
    let mut top2 = -1.0f32;
    for (i, &p) in probs.iter().enumerate() {
        if p > top1 {
            top2 = top1;
            top1 = p;
            best = i;
        } else if p > top2 {
            top2 = p;
        }
    }
    (best, top1, (top1 - top2.max(0.0)).max(0.0))
}

fn build_context_tokens(spans: &[TokenSpan]) -> (Vec<String>, Vec<Option<usize>>) {
    let mut ctx_toks = Vec::with_capacity(spans.len());
    let mut span_to_ctx = vec![None; spans.len()];
    for (i, sp) in spans.iter().enumerate() {
        if sp.kind == SpanKind::Word {
            span_to_ctx[i] = Some(ctx_toks.len());
            ctx_toks.push(sp.clean_raw.clone());
        } else {
            // Extract digit runs and standard punctuation tokens matching Python TOK_RE
            let mut num_buf = String::new();
            for ch in sp.clean_raw.chars() {
                if ch.is_ascii_digit() {
                    num_buf.push(ch);
                } else {
                    if !num_buf.is_empty() {
                        ctx_toks.push(std::mem::take(&mut num_buf));
                    }
                    if matches!(
                        ch,
                        '.' | ',' | '!' | '?' | ';' | ':' | '(' | ')' | '«' | '»' | '"' | '—' | '–' | '-'
                    ) {
                        ctx_toks.push(ch.to_string());
                    }
                }
            }
            if !num_buf.is_empty() {
                ctx_toks.push(num_buf);
            }
        }
    }
    (ctx_toks, span_to_ctx)
}

impl Accentuator {
    /// Load either a Stage 1+2 `.tacc2` bundle or a unified Stage 1+2+3 `.tacc` bundle.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        Ok(Self {
            bundle: Stage2Bundle::from_bytes(bytes)?,
        })
    }

    /// Backward-compatible alias for `from_bytes`.
    pub fn from_tacc2_bytes(bytes: &[u8]) -> Result<Self, String> {
        Self::from_bytes(bytes)
    }

    pub fn bundle(&self) -> &Stage2Bundle {
        &self.bundle
    }

    pub fn has_context(&self) -> bool {
        self.bundle.context.is_some()
    }

    /// Resolve stress for a single normalized multi-syllable lowercase Ukrainian word without sentence context.
    pub fn resolve_single_word(&self, norm: &str, opts: &Options) -> (Vec<u8>, DecisionSource, u16, f32) {
        if let Some(hom) = self.bundle.homographs.get(norm) {
            let pick = match opts.homograph_fallback {
                HomographFallback::FrequencyPrior => vec![hom.prior_v],
                HomographFallback::Abstain => Vec::new(),
            };
            return (pick, DecisionSource::HomographPrior, hom.cand_mask, 0.5);
        }
        if let Some(v) = self.bundle.exceptions.get(norm) {
            return (vec![v], DecisionSource::ExceptionTable, 0, 1.0);
        }
        if let Some(pred) = self.bundle.cnn.predict(norm) {
            return (vec![pred.vowel_idx], DecisionSource::CharCnn, 0, pred.margin);
        }
        (Vec::new(), DecisionSource::Unstressed, 0, 0.0)
    }

    fn resolve_word(
        &self,
        sp: &TokenSpan,
        opts: &Options,
        ctx_logits: Option<&[f32]>,
        routing: Option<&RoutingConfig>,
        cached_cnn: Option<&CharPrediction>,
    ) -> (Vec<u8>, Vec<u8>, DecisionSource, u16, f32) {
        if sp.locked {
            return (sp.manual_stresses.clone(), Vec::new(), DecisionSource::ManualLocked, 0, 1.0);
        }
        if sp.vowel_count <= 1 {
            if opts.mark_monosyllables && sp.vowel_count == 1 {
                return (vec![0], Vec::new(), DecisionSource::CharCnn, 0, 1.0);
            }
            return (Vec::new(), Vec::new(), DecisionSource::MonosyllableSkipped, 0, 1.0);
        }

        let valid_ctx = ctx_logits.filter(|l| l.len() == sp.vowel_count);

        // Mode A: Known Stage 1 Homograph
        if let Some(hom) = self.bundle.homographs.get(&sp.norm) {
            if let (Some(s3_l), Some(rt)) = (valid_ctx, routing) {
                let mut adj = s3_l.to_vec();
                if rt.homograph_soft_beta >= 100.0 {
                    for (v, val) in adj.iter_mut().enumerate() {
                        if ((hom.cand_mask >> v) & 1) == 0 {
                            *val = -1e4;
                        }
                    }
                } else {
                    for (v, val) in adj.iter_mut().enumerate() {
                        if ((hom.cand_mask >> v) & 1) != 0 {
                            *val += rt.homograph_soft_beta;
                        }
                    }
                }
                let probs = softmax_temp(&adj, rt.stage3_temp);
                let (best, _, margin) = top1_and_margin(&probs);
                return (
                    vec![best as u8],
                    Vec::new(),
                    DecisionSource::ContextHomograph,
                    hom.cand_mask,
                    margin,
                );
            }
            let pick = match opts.homograph_fallback {
                HomographFallback::FrequencyPrior => vec![hom.prior_v],
                HomographFallback::Abstain => Vec::new(),
            };
            return (pick, Vec::new(), DecisionSource::HomographPrior, hom.cand_mask, 0.5);
        }

        // Mode C: Fast-Path / Post-INT8 Unambiguous Table (+ optional high-confidence unregistered homograph override)
        if let Some(v_dict) = self.bundle.exceptions.get(&sp.norm) {
            if let (Some(s3_l), Some(rt)) = (valid_ctx, routing) {
                if rt.unambig_override_tau <= 1.0 {
                    let probs = softmax_temp(s3_l, rt.stage3_temp);
                    let (best, top1, _) = top1_and_margin(&probs);
                    if best as u8 != v_dict && top1 >= rt.unambig_override_tau {
                        return (vec![best as u8], Vec::new(), DecisionSource::ContextOverride, 0, top1);
                    }
                }
            }
            return (vec![v_dict], Vec::new(), DecisionSource::ExceptionTable, 0, 1.0);
        }

        // Hyphenated compound handling
        if sp.norm.contains('-') {
            let parts: Vec<&str> = sp.norm.split('-').collect();
            if parts.len() >= 2 && parts.iter().all(|p| !p.is_empty()) {
                let mut part_stresses: Vec<(u8, f32)> = Vec::new();
                let mut v_offset: usize = 0;
                for part in &parts {
                    let pv = part.chars().filter(|&c| is_uk_vowel(c)).count();
                    if pv >= 2 && !is_unstressed_hyphen_affix(part) {
                        let (picks, _, _, conf) = self.resolve_single_word(part, opts);
                        if let Some(&v) = picks.first() {
                            part_stresses.push(((v_offset + v as usize) as u8, conf));
                        }
                    }
                    v_offset += pv;
                }
                if !part_stresses.is_empty() {
                    let min_conf = part_stresses.iter().map(|x| x.1).fold(1.0f32, f32::min);
                    if part_stresses.len() >= 2 && opts.compound_secondary_stress {
                        let primary = vec![part_stresses.last().unwrap().0];
                        let secondary = part_stresses[..part_stresses.len() - 1]
                            .iter()
                            .map(|x| x.0)
                            .collect();
                        return (primary, secondary, DecisionSource::CompoundSplit, 0, min_conf);
                    } else {
                        let primary = part_stresses.iter().map(|x| x.0).collect();
                        return (primary, Vec::new(), DecisionSource::CompoundSplit, 0, min_conf);
                    }
                }
            }
        }

        // Mode B: Stage 2 Char-CNN + Calibrated Stage 3 OOV/Low-Margin Fusion & Unregistered Override
        let owned_pred;
        let pred_opt = match cached_cnn {
            Some(p) => Some(p),
            None => {
                owned_pred = self.bundle.cnn.predict(&sp.norm);
                owned_pred.as_ref()
            }
        };
        if let Some(pred) = pred_opt {
            if let (Some(s3_l), Some(rt)) = (valid_ctx, routing) {
                let p2 = softmax_temp(&pred.vowel_logits, rt.stage2_temp);
                let (_, _, s2_margin_cal) = top1_and_margin(&p2);
                if s2_margin_cal < rt.oov_margin_tau && rt.oov_ctx_lambda > 0.0 {
                    let p3 = softmax_temp(s3_l, rt.stage3_temp);
                    let mut best = 0usize;
                    let mut best_sc = f32::NEG_INFINITY;
                    for v in 0..p2.len() {
                        let sc = p2[v].max(1e-7).ln() + rt.oov_ctx_lambda * p3[v].max(1e-7).ln();
                        if sc > best_sc {
                            best_sc = sc;
                            best = v;
                        }
                    }
                    return (
                        vec![best as u8],
                        Vec::new(),
                        DecisionSource::ContextOovFusion,
                        0,
                        s2_margin_cal,
                    );
                } else if rt.unambig_override_tau <= 1.0 {
                    let p3 = softmax_temp(s3_l, rt.stage3_temp);
                    let (best3, top1_3, _) = top1_and_margin(&p3);
                    if best3 as u8 != pred.vowel_idx && top1_3 >= rt.unambig_override_tau {
                        return (vec![best3 as u8], Vec::new(), DecisionSource::ContextOverride, 0, top1_3);
                    }
                }
            }
            return (vec![pred.vowel_idx], Vec::new(), DecisionSource::CharCnn, 0, pred.margin);
        }
        (Vec::new(), Vec::new(), DecisionSource::Unstressed, 0, 0.0)
    }

    fn maybe_run_context(
        &self,
        spans: &[TokenSpan],
        opts: &Options,
    ) -> (Option<Vec<Vec<f32>>>, Vec<Option<usize>>, Vec<Option<CharPrediction>>) {
        let mut cached_cnn: Vec<Option<CharPrediction>> = vec![None; spans.len()];
        let Some(ref ctx) = self.bundle.context else {
            return (None, Vec::new(), cached_cnn);
        };
        let rt = &ctx.routing;

        // Identify exactly which spans actually require Stage 3 logits.
        // For OOV words (when `unambig_override_tau > 1.0`), run Stage 2 CNN first and cache
        // the result so Stage 3 is skipped completely whenever all OOV words are already confident!
        let mut span_needs_ctx = vec![false; spans.len()];
        let mut any_need = false;
        let check_all = rt.unambig_override_tau <= 1.0;

        for (i, sp) in spans.iter().enumerate() {
            if sp.kind != SpanKind::Word || sp.locked || sp.vowel_count < 2 {
                continue;
            }
            if check_all {
                span_needs_ctx[i] = true;
                any_need = true;
                continue;
            }
            if self.bundle.homographs.get(&sp.norm).is_some() {
                span_needs_ctx[i] = true;
                any_need = true;
                continue;
            }
            if self.bundle.exceptions.get(&sp.norm).is_some() {
                continue;
            }
            // Hyphenated compound check: if all parts are non-empty and at least one part has >= 2 vowels
            // (and is not an unstressed hyphen affix), resolve_word handles it via CompoundSplit without Stage 3.
            if sp.norm.contains('-') && opts.homograph_fallback == HomographFallback::FrequencyPrior {
                let parts: Vec<&str> = sp.norm.split('-').collect();
                let handled_by_compound = parts.len() >= 2
                    && parts.iter().all(|p| !p.is_empty())
                    && parts.iter().any(|part| {
                        let pv = part.chars().filter(|&c| is_uk_vowel(c)).count();
                        pv >= 2 && !is_unstressed_hyphen_affix(part)
                    });
                if handled_by_compound {
                    continue;
                }
            }
            if rt.oov_ctx_lambda > 0.0 && rt.oov_margin_tau > 0.0 {
                if let Some(pred) = self.bundle.cnn.predict(&sp.norm) {
                    let p2 = softmax_temp(&pred.vowel_logits, rt.stage2_temp);
                    let (_, _, s2_margin_cal) = top1_and_margin(&p2);
                    if s2_margin_cal < rt.oov_margin_tau {
                        span_needs_ctx[i] = true;
                        any_need = true;
                    }
                    cached_cnn[i] = Some(pred);
                }
            }
        }

        if !any_need {
            return (None, Vec::new(), cached_cnn);
        }

        let (ctx_toks, span_to_ctx) = build_context_tokens(spans);
        let mut ctx_needed = vec![false; ctx_toks.len()];
        for (i, &need) in span_needs_ctx.iter().enumerate() {
            if need {
                if let Some(ci) = span_to_ctx[i] {
                    ctx_needed[ci] = true;
                }
            }
        }
        let scores = ctx.score_tokens_masked(&ctx_toks, &self.bundle.homographs, Some(&ctx_needed));
        (Some(scores), span_to_ctx, cached_cnn)
    }

    pub fn accentuate(&self, text: &str, opts: &Options) -> String {
        let spans = tokenize_spans(text);
        let (ctx_scores, span_to_ctx, cached_cnn) = self.maybe_run_context(&spans, opts);
        let routing = self.bundle.context.as_ref().map(|c| &c.routing);

        let mut out = String::with_capacity(text.len() + spans.len() * 2);
        for (i, sp) in spans.iter().enumerate() {
            if sp.kind == SpanKind::Other {
                out.push_str(&sp.clean_raw);
            } else {
                let s3_l = ctx_scores
                    .as_ref()
                    .and_then(|v| span_to_ctx.get(i).and_then(|&ci| ci.map(|idx| v[idx].as_slice())));
                let (prim, sec, _, _, _) =
                    self.resolve_word(sp, opts, s3_l, routing, cached_cnn[i].as_ref());
                out.push_str(&render_word(&sp.clean_raw, &prim, &sec, opts));
            }
        }
        out
    }

    pub fn analyze(&self, text: &str, opts: &Options) -> Analysis {
        let spans = tokenize_spans(text);
        let (ctx_scores, span_to_ctx, cached_cnn) = self.maybe_run_context(&spans, opts);
        let routing = self.bundle.context.as_ref().map(|c| &c.routing);

        let mut out = String::with_capacity(text.len() + spans.len() * 2);
        let mut tokens = Vec::new();
        for (i, sp) in spans.iter().enumerate() {
            if sp.kind == SpanKind::Other {
                out.push_str(&sp.clean_raw);
            } else {
                let s3_l = ctx_scores
                    .as_ref()
                    .and_then(|v| span_to_ctx.get(i).and_then(|&ci| ci.map(|idx| v[idx].as_slice())));
                let (prim, sec, src, mask, conf) =
                    self.resolve_word(sp, opts, s3_l, routing, cached_cnn[i].as_ref());
                let rendered = render_word(&sp.clean_raw, &prim, &sec, opts);
                out.push_str(&rendered);
                tokens.push(TokenAnalysis {
                    clean_raw: sp.clean_raw.clone(),
                    norm: sp.norm.clone(),
                    output: rendered,
                    primary_vowels: prim,
                    secondary_vowels: sec,
                    source: src,
                    homograph_mask: mask,
                    confidence: conf,
                });
            }
        }
        Analysis { text: out, tokens }
    }
}
