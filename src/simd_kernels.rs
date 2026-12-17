//! Optional SIMD acceleration kernels enabled via `--features simd` (exact `W8A32` `K5`)
//! or `--features simd-w8a7` (experimental x86-64 AVX2 group-32 `W8A7` `K6`).
//!
//! Default builds do not compile this module and enforce `#![forbid(unsafe_code)]`.
//! Supported `K5` (`W8A32`) backends:
//!   - `x86_64`: runtime-dispatched AVX2 + FMA (`8x8` microkernel)
//!   - `aarch64`: ARM64 NEON (`8x8` microkernel via `vfmaq_n_f32`)
//!   - `wasm32` (`+simd128`): WebAssembly SIMD128 (`8x4` microkernel via `f32x4`)
//!
//! Every entry point validates all slice lengths before entering `unsafe` code and returns
//! `false` whenever the hardware/target feature is unavailable so the caller falls back to
//! the portable safe Rust `K3` kernel.

#![cfg(feature = "simd")]

#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
use crate::char_cnn::{dot_f32_i8, QConv1d};
#[cfg(not(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
)))]
use crate::char_cnn::QConv1d;

#[cfg(target_arch = "x86_64")]
#[inline]
pub fn has_avx2_fma() -> bool {
    std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
}

/// Dispatch exact `W8A32` `K5` batched linear kernel on x86-64 AVX2+FMA, ARM64 NEON,
/// or WASM SIMD128. Returns `true` if handled, `false` to fall back to portable safe `K3`.
#[allow(clippy::too_many_arguments)]
pub fn try_linear_w8a32(
    q: &[i8],
    scale: &[f32],
    bias: Option<&[f32]>,
    m: usize,
    k: usize,
    x: &[f32],
    t_len: usize,
    out: &mut [f32],
    add_to_out: bool,
) -> bool {
    if k > 768 {
        return false;
    }

    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        linear_avx2_tile_w8a32(q, scale, bias, m, k, x, t_len, out, add_to_out);
        return true;
    }

    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("neon") {
        linear_neon_tile_w8a32(q, scale, bias, m, k, x, t_len, out, add_to_out);
        return true;
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        linear_wasm_simd128_tile_w8a32(q, scale, bias, m, k, x, t_len, out, add_to_out);
        return true;
    }

    #[allow(unreachable_code)]
    {
        let _ = (q, scale, bias, m, k, x, t_len, out, add_to_out);
        false
    }
}

/// Dispatch exact `W8A32` `K5` Stage 2 `QConv1d` kernel on x86-64 AVX2+FMA, ARM64 NEON,
/// or WASM SIMD128. Assumes `out` is already bias-initialized by caller.
pub fn try_conv1d_w8a32(conv: &QConv1d, input: &[f32], len: usize, out: &mut [f32]) -> bool {
    if conv.in_ch > 256 {
        return false;
    }

    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        conv1d_avx2_w8a32(conv, input, len, out);
        return true;
    }

    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("neon") {
        conv1d_neon_w8a32(conv, input, len, out);
        return true;
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        conv1d_wasm_simd128_w8a32(conv, input, len, out);
        return true;
    }

    #[allow(unreachable_code)]
    {
        let _ = (conv, input, len, out);
        false
    }
}

// ============================================================================
// 1. x86-64 AVX2 + FMA K5 (exact W8A32)
// ============================================================================

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
fn linear_avx2_tile_w8a32(
    q: &[i8],
    scale: &[f32],
    bias: Option<&[f32]>,
    m: usize,
    k: usize,
    x: &[f32],
    t_len: usize,
    out: &mut [f32],
    add_to_out: bool,
) {
    assert!(k <= 768);
    assert_eq!(q.len(), m * k);
    assert_eq!(scale.len(), m);
    assert_eq!(x.len(), t_len * k);
    assert_eq!(out.len(), t_len * m);
    if let Some(b) = bias {
        assert_eq!(b.len(), m);
    }
    // SAFETY: Caller verified `has_avx2_fma()` and all slice bounds are asserted above.
    unsafe {
        linear_avx2_tile_w8a32_inner(q, scale, bias, m, k, x, t_len, out, add_to_out);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn linear_avx2_tile_w8a32_inner(
    q: &[i8],
    scale: &[f32],
    bias: Option<&[f32]>,
    m: usize,
    k: usize,
    x: &[f32],
    t_len: usize,
    out: &mut [f32],
    add_to_out: bool,
) {
    use std::arch::x86_64::*;

    // L1-resident transposed [k, 8] FP32 weight tile (<= 24 KiB).
    let mut wt = [0.0f32; 768 * 8];
    let mut o = 0usize;

    while o + 8 <= m {
        for r in 0..8 {
            let s = *scale.get_unchecked(o + r);
            let src = q.as_ptr().add((o + r) * k);
            for i in 0..k {
                *wt.get_unchecked_mut(i * 8 + r) = (*src.add(i) as f32) * s;
            }
        }

        let bv = match bias {
            Some(b) => _mm256_loadu_ps(b.as_ptr().add(o)),
            None => _mm256_setzero_ps(),
        };
        let wp = wt.as_ptr();
        let mut t = 0usize;

        while t + 8 <= t_len {
            let mut c0 = bv;
            let mut c1 = bv;
            let mut c2 = bv;
            let mut c3 = bv;
            let mut c4 = bv;
            let mut c5 = bv;
            let mut c6 = bv;
            let mut c7 = bv;
            let x0 = x.as_ptr().add(t * k);
            let x1 = x0.add(k);
            let x2 = x1.add(k);
            let x3 = x2.add(k);
            let x4 = x3.add(k);
            let x5 = x4.add(k);
            let x6 = x5.add(k);
            let x7 = x6.add(k);
            for i in 0..k {
                let wv = _mm256_loadu_ps(wp.add(i * 8));
                c0 = _mm256_fmadd_ps(_mm256_broadcast_ss(&*x0.add(i)), wv, c0);
                c1 = _mm256_fmadd_ps(_mm256_broadcast_ss(&*x1.add(i)), wv, c1);
                c2 = _mm256_fmadd_ps(_mm256_broadcast_ss(&*x2.add(i)), wv, c2);
                c3 = _mm256_fmadd_ps(_mm256_broadcast_ss(&*x3.add(i)), wv, c3);
                c4 = _mm256_fmadd_ps(_mm256_broadcast_ss(&*x4.add(i)), wv, c4);
                c5 = _mm256_fmadd_ps(_mm256_broadcast_ss(&*x5.add(i)), wv, c5);
                c6 = _mm256_fmadd_ps(_mm256_broadcast_ss(&*x6.add(i)), wv, c6);
                c7 = _mm256_fmadd_ps(_mm256_broadcast_ss(&*x7.add(i)), wv, c7);
            }
            let op = out.as_mut_ptr().add(t * m + o);
            if add_to_out {
                _mm256_storeu_ps(op, _mm256_add_ps(_mm256_loadu_ps(op), c0));
                _mm256_storeu_ps(op.add(m), _mm256_add_ps(_mm256_loadu_ps(op.add(m)), c1));
                _mm256_storeu_ps(op.add(2 * m), _mm256_add_ps(_mm256_loadu_ps(op.add(2 * m)), c2));
                _mm256_storeu_ps(op.add(3 * m), _mm256_add_ps(_mm256_loadu_ps(op.add(3 * m)), c3));
                _mm256_storeu_ps(op.add(4 * m), _mm256_add_ps(_mm256_loadu_ps(op.add(4 * m)), c4));
                _mm256_storeu_ps(op.add(5 * m), _mm256_add_ps(_mm256_loadu_ps(op.add(5 * m)), c5));
                _mm256_storeu_ps(op.add(6 * m), _mm256_add_ps(_mm256_loadu_ps(op.add(6 * m)), c6));
                _mm256_storeu_ps(op.add(7 * m), _mm256_add_ps(_mm256_loadu_ps(op.add(7 * m)), c7));
            } else {
                _mm256_storeu_ps(op, c0);
                _mm256_storeu_ps(op.add(m), c1);
                _mm256_storeu_ps(op.add(2 * m), c2);
                _mm256_storeu_ps(op.add(3 * m), c3);
                _mm256_storeu_ps(op.add(4 * m), c4);
                _mm256_storeu_ps(op.add(5 * m), c5);
                _mm256_storeu_ps(op.add(6 * m), c6);
                _mm256_storeu_ps(op.add(7 * m), c7);
            }
            t += 8;
        }

        while t + 4 <= t_len {
            let mut c0 = bv;
            let mut c1 = bv;
            let mut c2 = bv;
            let mut c3 = bv;
            let x0 = x.as_ptr().add(t * k);
            let x1 = x0.add(k);
            let x2 = x1.add(k);
            let x3 = x2.add(k);
            for i in 0..k {
                let wv = _mm256_loadu_ps(wp.add(i * 8));
                c0 = _mm256_fmadd_ps(_mm256_broadcast_ss(&*x0.add(i)), wv, c0);
                c1 = _mm256_fmadd_ps(_mm256_broadcast_ss(&*x1.add(i)), wv, c1);
                c2 = _mm256_fmadd_ps(_mm256_broadcast_ss(&*x2.add(i)), wv, c2);
                c3 = _mm256_fmadd_ps(_mm256_broadcast_ss(&*x3.add(i)), wv, c3);
            }
            let op = out.as_mut_ptr().add(t * m + o);
            if add_to_out {
                _mm256_storeu_ps(op, _mm256_add_ps(_mm256_loadu_ps(op), c0));
                _mm256_storeu_ps(op.add(m), _mm256_add_ps(_mm256_loadu_ps(op.add(m)), c1));
                _mm256_storeu_ps(op.add(2 * m), _mm256_add_ps(_mm256_loadu_ps(op.add(2 * m)), c2));
                _mm256_storeu_ps(op.add(3 * m), _mm256_add_ps(_mm256_loadu_ps(op.add(3 * m)), c3));
            } else {
                _mm256_storeu_ps(op, c0);
                _mm256_storeu_ps(op.add(m), c1);
                _mm256_storeu_ps(op.add(2 * m), c2);
                _mm256_storeu_ps(op.add(3 * m), c3);
            }
            t += 4;
        }

        while t < t_len {
            let mut c0 = bv;
            let x0 = x.as_ptr().add(t * k);
            for i in 0..k {
                let wv = _mm256_loadu_ps(wp.add(i * 8));
                c0 = _mm256_fmadd_ps(_mm256_broadcast_ss(&*x0.add(i)), wv, c0);
            }
            let op = out.as_mut_ptr().add(t * m + o);
            if add_to_out {
                _mm256_storeu_ps(op, _mm256_add_ps(_mm256_loadu_ps(op), c0));
            } else {
                _mm256_storeu_ps(op, c0);
            }
            t += 1;
        }

        o += 8;
    }

    while o < m {
        let s = scale[o];
        let row = &q[o * k..(o + 1) * k];
        let bo = bias.map_or(0.0, |b| b[o]);
        for t in 0..t_len {
            let xt = &x[t * k..(t + 1) * k];
            let val = dot_f32_i8(xt, row) * s + bo;
            if add_to_out {
                out[t * m + o] += val;
            } else {
                out[t * m + o] = val;
            }
        }
        o += 1;
    }
}

#[cfg(target_arch = "x86_64")]
fn conv1d_avx2_w8a32(conv: &QConv1d, input: &[f32], len: usize, out: &mut [f32]) {
    assert!(conv.in_ch <= 256);
    assert_eq!(input.len(), len * conv.in_ch);
    assert_eq!(out.len(), len * conv.out_ch);
    assert_eq!(conv.w_oki_q.len(), conv.out_ch * conv.kernel * conv.in_ch);
    assert_eq!(conv.scale.len(), conv.out_ch);
    // SAFETY: Caller verified `has_avx2_fma()` and all slice bounds are asserted above.
    unsafe {
        conv1d_avx2_w8a32_inner(conv, input, len, out);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn conv1d_avx2_w8a32_inner(conv: &QConv1d, input: &[f32], len: usize, out: &mut [f32]) {
    use std::arch::x86_64::*;

    let in_ch = conv.in_ch;
    let out_ch = conv.out_ch;
    let k = conv.kernel;
    let dil = conv.dilation;
    let pad = conv.pad;
    let mut wt = [0.0f32; 256 * 8];

    for ki in 0..k {
        let shift = (ki * dil) as isize - pad as isize;
        let t_start = (-shift).max(0) as usize;
        let t_end = ((len as isize - shift).min(len as isize)).max(0) as usize;
        let mut o = 0usize;

        while o + 8 <= out_ch {
            for r in 0..8 {
                let s = *conv.scale.get_unchecked(o + r);
                let src = conv.w_oki_q.as_ptr().add(((o + r) * k + ki) * in_ch);
                for i in 0..in_ch {
                    *wt.get_unchecked_mut(i * 8 + r) = (*src.add(i) as f32) * s;
                }
            }
            let wp = wt.as_ptr();
            let mut t = t_start;

            while t + 8 <= t_end {
                let s0 = (t as isize + shift) as usize * in_ch;
                let x0 = input.as_ptr().add(s0);
                let x1 = x0.add(in_ch);
                let x2 = x1.add(in_ch);
                let x3 = x2.add(in_ch);
                let x4 = x3.add(in_ch);
                let x5 = x4.add(in_ch);
                let x6 = x5.add(in_ch);
                let x7 = x6.add(in_ch);
                let mut c0 = _mm256_setzero_ps();
                let mut c1 = _mm256_setzero_ps();
                let mut c2 = _mm256_setzero_ps();
                let mut c3 = _mm256_setzero_ps();
                let mut c4 = _mm256_setzero_ps();
                let mut c5 = _mm256_setzero_ps();
                let mut c6 = _mm256_setzero_ps();
                let mut c7 = _mm256_setzero_ps();
                for i in 0..in_ch {
                    let wv = _mm256_loadu_ps(wp.add(i * 8));
                    c0 = _mm256_fmadd_ps(_mm256_broadcast_ss(&*x0.add(i)), wv, c0);
                    c1 = _mm256_fmadd_ps(_mm256_broadcast_ss(&*x1.add(i)), wv, c1);
                    c2 = _mm256_fmadd_ps(_mm256_broadcast_ss(&*x2.add(i)), wv, c2);
                    c3 = _mm256_fmadd_ps(_mm256_broadcast_ss(&*x3.add(i)), wv, c3);
                    c4 = _mm256_fmadd_ps(_mm256_broadcast_ss(&*x4.add(i)), wv, c4);
                    c5 = _mm256_fmadd_ps(_mm256_broadcast_ss(&*x5.add(i)), wv, c5);
                    c6 = _mm256_fmadd_ps(_mm256_broadcast_ss(&*x6.add(i)), wv, c6);
                    c7 = _mm256_fmadd_ps(_mm256_broadcast_ss(&*x7.add(i)), wv, c7);
                }
                let op = out.as_mut_ptr().add(t * out_ch + o);
                _mm256_storeu_ps(op, _mm256_add_ps(_mm256_loadu_ps(op), c0));
                _mm256_storeu_ps(op.add(out_ch), _mm256_add_ps(_mm256_loadu_ps(op.add(out_ch)), c1));
                _mm256_storeu_ps(op.add(2 * out_ch), _mm256_add_ps(_mm256_loadu_ps(op.add(2 * out_ch)), c2));
                _mm256_storeu_ps(op.add(3 * out_ch), _mm256_add_ps(_mm256_loadu_ps(op.add(3 * out_ch)), c3));
                _mm256_storeu_ps(op.add(4 * out_ch), _mm256_add_ps(_mm256_loadu_ps(op.add(4 * out_ch)), c4));
                _mm256_storeu_ps(op.add(5 * out_ch), _mm256_add_ps(_mm256_loadu_ps(op.add(5 * out_ch)), c5));
                _mm256_storeu_ps(op.add(6 * out_ch), _mm256_add_ps(_mm256_loadu_ps(op.add(6 * out_ch)), c6));
                _mm256_storeu_ps(op.add(7 * out_ch), _mm256_add_ps(_mm256_loadu_ps(op.add(7 * out_ch)), c7));
                t += 8;
            }

            while t + 4 <= t_end {
                let s0 = (t as isize + shift) as usize * in_ch;
                let x0 = input.as_ptr().add(s0);
                let x1 = x0.add(in_ch);
                let x2 = x1.add(in_ch);
                let x3 = x2.add(in_ch);
                let mut c0 = _mm256_setzero_ps();
                let mut c1 = _mm256_setzero_ps();
                let mut c2 = _mm256_setzero_ps();
                let mut c3 = _mm256_setzero_ps();
                for i in 0..in_ch {
                    let wv = _mm256_loadu_ps(wp.add(i * 8));
                    c0 = _mm256_fmadd_ps(_mm256_broadcast_ss(&*x0.add(i)), wv, c0);
                    c1 = _mm256_fmadd_ps(_mm256_broadcast_ss(&*x1.add(i)), wv, c1);
                    c2 = _mm256_fmadd_ps(_mm256_broadcast_ss(&*x2.add(i)), wv, c2);
                    c3 = _mm256_fmadd_ps(_mm256_broadcast_ss(&*x3.add(i)), wv, c3);
                }
                let op = out.as_mut_ptr().add(t * out_ch + o);
                _mm256_storeu_ps(op, _mm256_add_ps(_mm256_loadu_ps(op), c0));
                _mm256_storeu_ps(op.add(out_ch), _mm256_add_ps(_mm256_loadu_ps(op.add(out_ch)), c1));
                _mm256_storeu_ps(op.add(2 * out_ch), _mm256_add_ps(_mm256_loadu_ps(op.add(2 * out_ch)), c2));
                _mm256_storeu_ps(op.add(3 * out_ch), _mm256_add_ps(_mm256_loadu_ps(op.add(3 * out_ch)), c3));
                t += 4;
            }

            while t < t_end {
                let s0 = (t as isize + shift) as usize * in_ch;
                let x0 = input.as_ptr().add(s0);
                let mut c0 = _mm256_setzero_ps();
                for i in 0..in_ch {
                    let wv = _mm256_loadu_ps(wp.add(i * 8));
                    c0 = _mm256_fmadd_ps(_mm256_broadcast_ss(&*x0.add(i)), wv, c0);
                }
                let op = out.as_mut_ptr().add(t * out_ch + o);
                _mm256_storeu_ps(op, _mm256_add_ps(_mm256_loadu_ps(op), c0));
                t += 1;
            }

            o += 8;
        }

        while o < out_ch {
            let s = conv.scale[o];
            let w = &conv.w_oki_q[(o * k + ki) * in_ch..(o * k + ki + 1) * in_ch];
            for t in t_start..t_end {
                let src_pos = (t as isize + shift) as usize;
                let x = &input[src_pos * in_ch..(src_pos + 1) * in_ch];
                out[t * out_ch + o] += dot_f32_i8(x, w) * s;
            }
            o += 1;
        }
    }
}

// ============================================================================
// 2. ARM64 NEON K5 (exact W8A32: 8 output rows x 8 tokens via vfmaq_n_f32)
// ============================================================================

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
fn linear_neon_tile_w8a32(
    q: &[i8],
    scale: &[f32],
    bias: Option<&[f32]>,
    m: usize,
    k: usize,
    x: &[f32],
    t_len: usize,
    out: &mut [f32],
    add_to_out: bool,
) {
    assert!(k <= 768);
    assert_eq!(q.len(), m * k);
    assert_eq!(scale.len(), m);
    assert_eq!(x.len(), t_len * k);
    assert_eq!(out.len(), t_len * m);
    if let Some(b) = bias {
        assert_eq!(b.len(), m);
    }
    // SAFETY: Caller verified NEON feature and all slice bounds are asserted above.
    unsafe {
        linear_neon_tile_w8a32_inner(q, scale, bias, m, k, x, t_len, out, add_to_out);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
unsafe fn linear_neon_tile_w8a32_inner(
    q: &[i8],
    scale: &[f32],
    bias: Option<&[f32]>,
    m: usize,
    k: usize,
    x: &[f32],
    t_len: usize,
    out: &mut [f32],
    add_to_out: bool,
) {
    use std::arch::aarch64::*;

    #[target_feature(enable = "neon")]
    #[inline]
    unsafe fn store_pair(ptr: *mut f32, lo: float32x4_t, hi: float32x4_t, add: bool) {
        if add {
            vst1q_f32(ptr, vaddq_f32(vld1q_f32(ptr), lo));
            vst1q_f32(ptr.add(4), vaddq_f32(vld1q_f32(ptr.add(4)), hi));
        } else {
            vst1q_f32(ptr, lo);
            vst1q_f32(ptr.add(4), hi);
        }
    }

    let mut wt = [0.0f32; 768 * 8];
    let mut o = 0usize;

    while o + 8 <= m {
        for r in 0..8 {
            let s = *scale.get_unchecked(o + r);
            let src = q.as_ptr().add((o + r) * k);
            for i in 0..k {
                *wt.get_unchecked_mut(i * 8 + r) = (*src.add(i) as f32) * s;
            }
        }

        let (bl, bh) = match bias {
            Some(b) => (vld1q_f32(b.as_ptr().add(o)), vld1q_f32(b.as_ptr().add(o + 4))),
            None => (vdupq_n_f32(0.0), vdupq_n_f32(0.0)),
        };
        let wp = wt.as_ptr();
        let mut t = 0usize;

        // 8 output rows x 8 tokens = 16 NEON accumulators + 2 weight regs (18 / 32 regs, zero spills).
        while t + 8 <= t_len {
            let (mut c0l, mut c0h) = (bl, bh);
            let (mut c1l, mut c1h) = (bl, bh);
            let (mut c2l, mut c2h) = (bl, bh);
            let (mut c3l, mut c3h) = (bl, bh);
            let (mut c4l, mut c4h) = (bl, bh);
            let (mut c5l, mut c5h) = (bl, bh);
            let (mut c6l, mut c6h) = (bl, bh);
            let (mut c7l, mut c7h) = (bl, bh);
            let x0 = x.as_ptr().add(t * k);
            let x1 = x0.add(k);
            let x2 = x1.add(k);
            let x3 = x2.add(k);
            let x4 = x3.add(k);
            let x5 = x4.add(k);
            let x6 = x5.add(k);
            let x7 = x6.add(k);
            for i in 0..k {
                let wl = vld1q_f32(wp.add(i * 8));
                let wh = vld1q_f32(wp.add(i * 8 + 4));
                let a0 = *x0.add(i);
                let a1 = *x1.add(i);
                let a2 = *x2.add(i);
                let a3 = *x3.add(i);
                let a4 = *x4.add(i);
                let a5 = *x5.add(i);
                let a6 = *x6.add(i);
                let a7 = *x7.add(i);
                c0l = vfmaq_n_f32(c0l, wl, a0);
                c0h = vfmaq_n_f32(c0h, wh, a0);
                c1l = vfmaq_n_f32(c1l, wl, a1);
                c1h = vfmaq_n_f32(c1h, wh, a1);
                c2l = vfmaq_n_f32(c2l, wl, a2);
                c2h = vfmaq_n_f32(c2h, wh, a2);
                c3l = vfmaq_n_f32(c3l, wl, a3);
                c3h = vfmaq_n_f32(c3h, wh, a3);
                c4l = vfmaq_n_f32(c4l, wl, a4);
                c4h = vfmaq_n_f32(c4h, wh, a4);
                c5l = vfmaq_n_f32(c5l, wl, a5);
                c5h = vfmaq_n_f32(c5h, wh, a5);
                c6l = vfmaq_n_f32(c6l, wl, a6);
                c6h = vfmaq_n_f32(c6h, wh, a6);
                c7l = vfmaq_n_f32(c7l, wl, a7);
                c7h = vfmaq_n_f32(c7h, wh, a7);
            }
            let op = out.as_mut_ptr().add(t * m + o);
            store_pair(op, c0l, c0h, add_to_out);
            store_pair(op.add(m), c1l, c1h, add_to_out);
            store_pair(op.add(2 * m), c2l, c2h, add_to_out);
            store_pair(op.add(3 * m), c3l, c3h, add_to_out);
            store_pair(op.add(4 * m), c4l, c4h, add_to_out);
            store_pair(op.add(5 * m), c5l, c5h, add_to_out);
            store_pair(op.add(6 * m), c6l, c6h, add_to_out);
            store_pair(op.add(7 * m), c7l, c7h, add_to_out);
            t += 8;
        }

        while t + 4 <= t_len {
            let (mut c0l, mut c0h) = (bl, bh);
            let (mut c1l, mut c1h) = (bl, bh);
            let (mut c2l, mut c2h) = (bl, bh);
            let (mut c3l, mut c3h) = (bl, bh);
            let x0 = x.as_ptr().add(t * k);
            let x1 = x0.add(k);
            let x2 = x1.add(k);
            let x3 = x2.add(k);
            for i in 0..k {
                let wl = vld1q_f32(wp.add(i * 8));
                let wh = vld1q_f32(wp.add(i * 8 + 4));
                let a0 = *x0.add(i);
                let a1 = *x1.add(i);
                let a2 = *x2.add(i);
                let a3 = *x3.add(i);
                c0l = vfmaq_n_f32(c0l, wl, a0);
                c0h = vfmaq_n_f32(c0h, wh, a0);
                c1l = vfmaq_n_f32(c1l, wl, a1);
                c1h = vfmaq_n_f32(c1h, wh, a1);
                c2l = vfmaq_n_f32(c2l, wl, a2);
                c2h = vfmaq_n_f32(c2h, wh, a2);
                c3l = vfmaq_n_f32(c3l, wl, a3);
                c3h = vfmaq_n_f32(c3h, wh, a3);
            }
            let op = out.as_mut_ptr().add(t * m + o);
            store_pair(op, c0l, c0h, add_to_out);
            store_pair(op.add(m), c1l, c1h, add_to_out);
            store_pair(op.add(2 * m), c2l, c2h, add_to_out);
            store_pair(op.add(3 * m), c3l, c3h, add_to_out);
            t += 4;
        }

        while t < t_len {
            let (mut c0l, mut c0h) = (bl, bh);
            let x0 = x.as_ptr().add(t * k);
            for i in 0..k {
                let wl = vld1q_f32(wp.add(i * 8));
                let wh = vld1q_f32(wp.add(i * 8 + 4));
                let a0 = *x0.add(i);
                c0l = vfmaq_n_f32(c0l, wl, a0);
                c0h = vfmaq_n_f32(c0h, wh, a0);
            }
            store_pair(out.as_mut_ptr().add(t * m + o), c0l, c0h, add_to_out);
            t += 1;
        }

        o += 8;
    }

    while o < m {
        let s = scale[o];
        let row = &q[o * k..(o + 1) * k];
        let bo = bias.map_or(0.0, |b| b[o]);
        for t in 0..t_len {
            let xt = &x[t * k..(t + 1) * k];
            let val = dot_f32_i8(xt, row) * s + bo;
            if add_to_out {
                out[t * m + o] += val;
            } else {
                out[t * m + o] = val;
            }
        }
        o += 1;
    }
}

#[cfg(target_arch = "aarch64")]
fn conv1d_neon_w8a32(conv: &QConv1d, input: &[f32], len: usize, out: &mut [f32]) {
    assert!(conv.in_ch <= 256);
    assert_eq!(input.len(), len * conv.in_ch);
    assert_eq!(out.len(), len * conv.out_ch);
    assert_eq!(conv.w_oki_q.len(), conv.out_ch * conv.kernel * conv.in_ch);
    assert_eq!(conv.scale.len(), conv.out_ch);
    // SAFETY: Caller verified NEON feature and all slice bounds are asserted above.
    unsafe {
        conv1d_neon_w8a32_inner(conv, input, len, out);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn conv1d_neon_w8a32_inner(conv: &QConv1d, input: &[f32], len: usize, out: &mut [f32]) {
    use std::arch::aarch64::*;

    #[target_feature(enable = "neon")]
    #[inline]
    unsafe fn add_store_pair(ptr: *mut f32, lo: float32x4_t, hi: float32x4_t) {
        vst1q_f32(ptr, vaddq_f32(vld1q_f32(ptr), lo));
        vst1q_f32(ptr.add(4), vaddq_f32(vld1q_f32(ptr.add(4)), hi));
    }

    let in_ch = conv.in_ch;
    let out_ch = conv.out_ch;
    let k = conv.kernel;
    let dil = conv.dilation;
    let pad = conv.pad;
    let mut wt = [0.0f32; 256 * 8];
    let z = vdupq_n_f32(0.0);

    for ki in 0..k {
        let shift = (ki * dil) as isize - pad as isize;
        let t_start = (-shift).max(0) as usize;
        let t_end = ((len as isize - shift).min(len as isize)).max(0) as usize;
        let mut o = 0usize;

        while o + 8 <= out_ch {
            for r in 0..8 {
                let s = *conv.scale.get_unchecked(o + r);
                let src = conv.w_oki_q.as_ptr().add(((o + r) * k + ki) * in_ch);
                for i in 0..in_ch {
                    *wt.get_unchecked_mut(i * 8 + r) = (*src.add(i) as f32) * s;
                }
            }
            let wp = wt.as_ptr();
            let mut t = t_start;

            while t + 8 <= t_end {
                let s0 = (t as isize + shift) as usize * in_ch;
                let x0 = input.as_ptr().add(s0);
                let x1 = x0.add(in_ch);
                let x2 = x1.add(in_ch);
                let x3 = x2.add(in_ch);
                let x4 = x3.add(in_ch);
                let x5 = x4.add(in_ch);
                let x6 = x5.add(in_ch);
                let x7 = x6.add(in_ch);
                let (mut c0l, mut c0h) = (z, z);
                let (mut c1l, mut c1h) = (z, z);
                let (mut c2l, mut c2h) = (z, z);
                let (mut c3l, mut c3h) = (z, z);
                let (mut c4l, mut c4h) = (z, z);
                let (mut c5l, mut c5h) = (z, z);
                let (mut c6l, mut c6h) = (z, z);
                let (mut c7l, mut c7h) = (z, z);
                for i in 0..in_ch {
                    let wl = vld1q_f32(wp.add(i * 8));
                    let wh = vld1q_f32(wp.add(i * 8 + 4));
                    let a0 = *x0.add(i);
                    let a1 = *x1.add(i);
                    let a2 = *x2.add(i);
                    let a3 = *x3.add(i);
                    let a4 = *x4.add(i);
                    let a5 = *x5.add(i);
                    let a6 = *x6.add(i);
                    let a7 = *x7.add(i);
                    c0l = vfmaq_n_f32(c0l, wl, a0);
                    c0h = vfmaq_n_f32(c0h, wh, a0);
                    c1l = vfmaq_n_f32(c1l, wl, a1);
                    c1h = vfmaq_n_f32(c1h, wh, a1);
                    c2l = vfmaq_n_f32(c2l, wl, a2);
                    c2h = vfmaq_n_f32(c2h, wh, a2);
                    c3l = vfmaq_n_f32(c3l, wl, a3);
                    c3h = vfmaq_n_f32(c3h, wh, a3);
                    c4l = vfmaq_n_f32(c4l, wl, a4);
                    c4h = vfmaq_n_f32(c4h, wh, a4);
                    c5l = vfmaq_n_f32(c5l, wl, a5);
                    c5h = vfmaq_n_f32(c5h, wh, a5);
                    c6l = vfmaq_n_f32(c6l, wl, a6);
                    c6h = vfmaq_n_f32(c6h, wh, a6);
                    c7l = vfmaq_n_f32(c7l, wl, a7);
                    c7h = vfmaq_n_f32(c7h, wh, a7);
                }
                let op = out.as_mut_ptr().add(t * out_ch + o);
                add_store_pair(op, c0l, c0h);
                add_store_pair(op.add(out_ch), c1l, c1h);
                add_store_pair(op.add(2 * out_ch), c2l, c2h);
                add_store_pair(op.add(3 * out_ch), c3l, c3h);
                add_store_pair(op.add(4 * out_ch), c4l, c4h);
                add_store_pair(op.add(5 * out_ch), c5l, c5h);
                add_store_pair(op.add(6 * out_ch), c6l, c6h);
                add_store_pair(op.add(7 * out_ch), c7l, c7h);
                t += 8;
            }

            while t + 4 <= t_end {
                let s0 = (t as isize + shift) as usize * in_ch;
                let x0 = input.as_ptr().add(s0);
                let x1 = x0.add(in_ch);
                let x2 = x1.add(in_ch);
                let x3 = x2.add(in_ch);
                let (mut c0l, mut c0h) = (z, z);
                let (mut c1l, mut c1h) = (z, z);
                let (mut c2l, mut c2h) = (z, z);
                let (mut c3l, mut c3h) = (z, z);
                for i in 0..in_ch {
                    let wl = vld1q_f32(wp.add(i * 8));
                    let wh = vld1q_f32(wp.add(i * 8 + 4));
                    let a0 = *x0.add(i);
                    let a1 = *x1.add(i);
                    let a2 = *x2.add(i);
                    let a3 = *x3.add(i);
                    c0l = vfmaq_n_f32(c0l, wl, a0);
                    c0h = vfmaq_n_f32(c0h, wh, a0);
                    c1l = vfmaq_n_f32(c1l, wl, a1);
                    c1h = vfmaq_n_f32(c1h, wh, a1);
                    c2l = vfmaq_n_f32(c2l, wl, a2);
                    c2h = vfmaq_n_f32(c2h, wh, a2);
                    c3l = vfmaq_n_f32(c3l, wl, a3);
                    c3h = vfmaq_n_f32(c3h, wh, a3);
                }
                let op = out.as_mut_ptr().add(t * out_ch + o);
                add_store_pair(op, c0l, c0h);
                add_store_pair(op.add(out_ch), c1l, c1h);
                add_store_pair(op.add(2 * out_ch), c2l, c2h);
                add_store_pair(op.add(3 * out_ch), c3l, c3h);
                t += 4;
            }

            while t < t_end {
                let s0 = (t as isize + shift) as usize * in_ch;
                let x0 = input.as_ptr().add(s0);
                let (mut c0l, mut c0h) = (z, z);
                for i in 0..in_ch {
                    let wl = vld1q_f32(wp.add(i * 8));
                    let wh = vld1q_f32(wp.add(i * 8 + 4));
                    let a0 = *x0.add(i);
                    c0l = vfmaq_n_f32(c0l, wl, a0);
                    c0h = vfmaq_n_f32(c0h, wh, a0);
                }
                add_store_pair(out.as_mut_ptr().add(t * out_ch + o), c0l, c0h);
                t += 1;
            }

            o += 8;
        }

        while o < out_ch {
            let s = conv.scale[o];
            let w = &conv.w_oki_q[(o * k + ki) * in_ch..(o * k + ki + 1) * in_ch];
            for t in t_start..t_end {
                let src_pos = (t as isize + shift) as usize;
                let x = &input[src_pos * in_ch..(src_pos + 1) * in_ch];
                out[t * out_ch + o] += dot_f32_i8(x, w) * s;
            }
            o += 1;
        }
    }
}

// ============================================================================
// 3. WebAssembly SIMD128 K5 (exact W8A32: 8 output rows x 4 tokens via f32x4)
// ============================================================================

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[allow(clippy::too_many_arguments)]
fn linear_wasm_simd128_tile_w8a32(
    q: &[i8],
    scale: &[f32],
    bias: Option<&[f32]>,
    m: usize,
    k: usize,
    x: &[f32],
    t_len: usize,
    out: &mut [f32],
    add_to_out: bool,
) {
    assert!(k <= 768);
    assert_eq!(q.len(), m * k);
    assert_eq!(scale.len(), m);
    assert_eq!(x.len(), t_len * k);
    assert_eq!(out.len(), t_len * m);
    if let Some(b) = bias {
        assert_eq!(b.len(), m);
    }
    // SAFETY: Compiled with `+simd128` and all slice bounds are asserted above.
    unsafe {
        linear_wasm_simd128_tile_w8a32_inner(q, scale, bias, m, k, x, t_len, out, add_to_out);
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[allow(clippy::too_many_arguments)]
unsafe fn linear_wasm_simd128_tile_w8a32_inner(
    q: &[i8],
    scale: &[f32],
    bias: Option<&[f32]>,
    m: usize,
    k: usize,
    x: &[f32],
    t_len: usize,
    out: &mut [f32],
    add_to_out: bool,
) {
    use core::arch::wasm32::*;

    #[inline(always)]
    unsafe fn store_pair(ptr: *mut f32, lo: v128, hi: v128, add: bool) {
        if add {
            let p0 = ptr as *mut v128;
            let p1 = ptr.add(4) as *mut v128;
            v128_store(p0, f32x4_add(v128_load(p0 as *const v128), lo));
            v128_store(p1, f32x4_add(v128_load(p1 as *const v128), hi));
        } else {
            v128_store(ptr as *mut v128, lo);
            v128_store(ptr.add(4) as *mut v128, hi);
        }
    }

    let mut wt = [0.0f32; 768 * 8];
    let mut o = 0usize;

    while o + 8 <= m {
        for r in 0..8 {
            let s = *scale.get_unchecked(o + r);
            let src = q.as_ptr().add((o + r) * k);
            for i in 0..k {
                *wt.get_unchecked_mut(i * 8 + r) = (*src.add(i) as f32) * s;
            }
        }

        let (bl, bh) = match bias {
            Some(b) => (
                v128_load(b.as_ptr().add(o) as *const v128),
                v128_load(b.as_ptr().add(o + 4) as *const v128),
            ),
            None => (f32x4_splat(0.0), f32x4_splat(0.0)),
        };
        let wp = wt.as_ptr();
        let mut t = 0usize;

        while t + 4 <= t_len {
            let (mut c0l, mut c0h) = (bl, bh);
            let (mut c1l, mut c1h) = (bl, bh);
            let (mut c2l, mut c2h) = (bl, bh);
            let (mut c3l, mut c3h) = (bl, bh);
            let x0 = x.as_ptr().add(t * k);
            let x1 = x0.add(k);
            let x2 = x1.add(k);
            let x3 = x2.add(k);
            for i in 0..k {
                let wl = v128_load(wp.add(i * 8) as *const v128);
                let wh = v128_load(wp.add(i * 8 + 4) as *const v128);
                let a0 = f32x4_splat(*x0.add(i));
                let a1 = f32x4_splat(*x1.add(i));
                let a2 = f32x4_splat(*x2.add(i));
                let a3 = f32x4_splat(*x3.add(i));
                c0l = f32x4_add(c0l, f32x4_mul(a0, wl));
                c0h = f32x4_add(c0h, f32x4_mul(a0, wh));
                c1l = f32x4_add(c1l, f32x4_mul(a1, wl));
                c1h = f32x4_add(c1h, f32x4_mul(a1, wh));
                c2l = f32x4_add(c2l, f32x4_mul(a2, wl));
                c2h = f32x4_add(c2h, f32x4_mul(a2, wh));
                c3l = f32x4_add(c3l, f32x4_mul(a3, wl));
                c3h = f32x4_add(c3h, f32x4_mul(a3, wh));
            }
            let op = out.as_mut_ptr().add(t * m + o);
            store_pair(op, c0l, c0h, add_to_out);
            store_pair(op.add(m), c1l, c1h, add_to_out);
            store_pair(op.add(2 * m), c2l, c2h, add_to_out);
            store_pair(op.add(3 * m), c3l, c3h, add_to_out);
            t += 4;
        }

        while t < t_len {
            let (mut c0l, mut c0h) = (bl, bh);
            let x0 = x.as_ptr().add(t * k);
            for i in 0..k {
                let wl = v128_load(wp.add(i * 8) as *const v128);
                let wh = v128_load(wp.add(i * 8 + 4) as *const v128);
                let a0 = f32x4_splat(*x0.add(i));
                c0l = f32x4_add(c0l, f32x4_mul(a0, wl));
                c0h = f32x4_add(c0h, f32x4_mul(a0, wh));
            }
            store_pair(out.as_mut_ptr().add(t * m + o), c0l, c0h, add_to_out);
            t += 1;
        }

        o += 8;
    }

    while o < m {
        let s = scale[o];
        let row = &q[o * k..(o + 1) * k];
        let bo = bias.map_or(0.0, |b| b[o]);
        for t in 0..t_len {
            let xt = &x[t * k..(t + 1) * k];
            let val = dot_f32_i8(xt, row) * s + bo;
            if add_to_out {
                out[t * m + o] += val;
            } else {
                out[t * m + o] = val;
            }
        }
        o += 1;
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
fn conv1d_wasm_simd128_w8a32(conv: &QConv1d, input: &[f32], len: usize, out: &mut [f32]) {
    assert!(conv.in_ch <= 256);
    assert_eq!(input.len(), len * conv.in_ch);
    assert_eq!(out.len(), len * conv.out_ch);
    assert_eq!(conv.w_oki_q.len(), conv.out_ch * conv.kernel * conv.in_ch);
    assert_eq!(conv.scale.len(), conv.out_ch);
    // SAFETY: Compiled with `+simd128` and all slice bounds are asserted above.
    unsafe {
        conv1d_wasm_simd128_w8a32_inner(conv, input, len, out);
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
unsafe fn conv1d_wasm_simd128_w8a32_inner(
    conv: &QConv1d,
    input: &[f32],
    len: usize,
    out: &mut [f32],
) {
    use core::arch::wasm32::*;

    #[inline(always)]
    unsafe fn add_store_pair(ptr: *mut f32, lo: v128, hi: v128) {
        let p0 = ptr as *mut v128;
        let p1 = ptr.add(4) as *mut v128;
        v128_store(p0, f32x4_add(v128_load(p0 as *const v128), lo));
        v128_store(p1, f32x4_add(v128_load(p1 as *const v128), hi));
    }

    let in_ch = conv.in_ch;
    let out_ch = conv.out_ch;
    let k = conv.kernel;
    let dil = conv.dilation;
    let pad = conv.pad;
    let mut wt = [0.0f32; 256 * 8];
    let z = f32x4_splat(0.0);

    for ki in 0..k {
        let shift = (ki * dil) as isize - pad as isize;
        let t_start = (-shift).max(0) as usize;
        let t_end = ((len as isize - shift).min(len as isize)).max(0) as usize;
        let mut o = 0usize;

        while o + 8 <= out_ch {
            for r in 0..8 {
                let s = *conv.scale.get_unchecked(o + r);
                let src = conv.w_oki_q.as_ptr().add(((o + r) * k + ki) * in_ch);
                for i in 0..in_ch {
                    *wt.get_unchecked_mut(i * 8 + r) = (*src.add(i) as f32) * s;
                }
            }
            let wp = wt.as_ptr();
            let mut t = t_start;

            while t + 4 <= t_end {
                let s0 = (t as isize + shift) as usize * in_ch;
                let x0 = input.as_ptr().add(s0);
                let x1 = x0.add(in_ch);
                let x2 = x1.add(in_ch);
                let x3 = x2.add(in_ch);
                let (mut c0l, mut c0h) = (z, z);
                let (mut c1l, mut c1h) = (z, z);
                let (mut c2l, mut c2h) = (z, z);
                let (mut c3l, mut c3h) = (z, z);
                for i in 0..in_ch {
                    let wl = v128_load(wp.add(i * 8) as *const v128);
                    let wh = v128_load(wp.add(i * 8 + 4) as *const v128);
                    let a0 = f32x4_splat(*x0.add(i));
                    let a1 = f32x4_splat(*x1.add(i));
                    let a2 = f32x4_splat(*x2.add(i));
                    let a3 = f32x4_splat(*x3.add(i));
                    c0l = f32x4_add(c0l, f32x4_mul(a0, wl));
                    c0h = f32x4_add(c0h, f32x4_mul(a0, wh));
                    c1l = f32x4_add(c1l, f32x4_mul(a1, wl));
                    c1h = f32x4_add(c1h, f32x4_mul(a1, wh));
                    c2l = f32x4_add(c2l, f32x4_mul(a2, wl));
                    c2h = f32x4_add(c2h, f32x4_mul(a2, wh));
                    c3l = f32x4_add(c3l, f32x4_mul(a3, wl));
                    c3h = f32x4_add(c3h, f32x4_mul(a3, wh));
                }
                let op = out.as_mut_ptr().add(t * out_ch + o);
                add_store_pair(op, c0l, c0h);
                add_store_pair(op.add(out_ch), c1l, c1h);
                add_store_pair(op.add(2 * out_ch), c2l, c2h);
                add_store_pair(op.add(3 * out_ch), c3l, c3h);
                t += 4;
            }

            while t < t_end {
                let s0 = (t as isize + shift) as usize * in_ch;
                let x0 = input.as_ptr().add(s0);
                let (mut c0l, mut c0h) = (z, z);
                for i in 0..in_ch {
                    let wl = v128_load(wp.add(i * 8) as *const v128);
                    let wh = v128_load(wp.add(i * 8 + 4) as *const v128);
                    let a0 = f32x4_splat(*x0.add(i));
                    c0l = f32x4_add(c0l, f32x4_mul(a0, wl));
                    c0h = f32x4_add(c0h, f32x4_mul(a0, wh));
                }
                add_store_pair(out.as_mut_ptr().add(t * out_ch + o), c0l, c0h);
                t += 1;
            }

            o += 8;
        }

        while o < out_ch {
            let s = conv.scale[o];
            let w = &conv.w_oki_q[(o * k + ki) * in_ch..(o * k + ki + 1) * in_ch];
            for t in t_start..t_end {
                let src_pos = (t as isize + shift) as usize;
                let x = &input[src_pos * in_ch..(src_pos + 1) * in_ch];
                out[t * out_ch + o] += dot_f32_i8(x, w) * s;
            }
            o += 1;
        }
    }
}

// ============================================================================
// 4. Optional experimental x86-64 AVX2 K6 (group-32 W8A7, `--features simd-w8a7`)
// ============================================================================

/// Optional AVX2 group-32 integer `W8A7` batched linear layer (`--features simd-w8a7`).
/// Quantizes each 32-channel activation group to asymmetric `u7` `[0..127]`, guaranteeing zero
/// `i16` saturation in `_mm256_maddubs_epi16` (`127 * 128 * 2 = 32,512 <= 32,768`) while
/// isolating activation outliers per 32-channel group.
#[cfg(all(feature = "simd-w8a7", target_arch = "x86_64"))]
#[allow(clippy::too_many_arguments)]
pub fn linear_avx2_w8a7_g32(
    q: &[i8],
    scale: &[f32],
    g32_sum: &[i16],
    bias: Option<&[f32]>,
    m: usize,
    k: usize,
    x: &[f32],
    t_len: usize,
    out: &mut [f32],
    add_to_out: bool,
) {
    let ng = k / 32;
    assert_eq!(k % 32, 0);
    assert_eq!(q.len(), m * k);
    assert_eq!(scale.len(), m);
    assert_eq!(g32_sum.len(), m * ng);
    assert_eq!(x.len(), t_len * k);
    assert_eq!(out.len(), t_len * m);
    if let Some(b) = bias {
        assert_eq!(b.len(), m);
    }
    // SAFETY: Caller verified `has_avx2_fma()` and all bounds are asserted above.
    unsafe {
        linear_avx2_w8a7_g32_inner(q, scale, g32_sum, bias, m, k, ng, x, t_len, out, add_to_out);
    }
}

#[cfg(all(feature = "simd-w8a7", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn linear_avx2_w8a7_g32_inner(
    q: &[i8],
    scale: &[f32],
    g32_sum: &[i16],
    bias: Option<&[f32]>,
    m: usize,
    k: usize,
    ng: usize,
    x: &[f32],
    t_len: usize,
    out: &mut [f32],
    add_to_out: bool,
) {
    use std::arch::x86_64::*;

    #[inline(always)]
    unsafe fn hsum_ps(v: __m256) -> f32 {
        let lo = _mm256_castps256_ps128(v);
        let hi = _mm256_extractf128_ps(v, 1);
        let s = _mm_add_ps(lo, hi);
        let sh = _mm_movehl_ps(s, s);
        let s2 = _mm_add_ps(s, sh);
        let sh2 = _mm_shuffle_ps(s2, s2, 0x55);
        _mm_cvtss_f32(_mm_add_ss(s2, sh2))
    }

    // Group-32 asymmetric u7 quantization of activations: x_j ≈ mn + q_j * step
    let mut xq = vec![0u8; t_len * k];
    let mut x_min = vec![0.0f32; t_len * ng];
    let mut x_step = vec![0.0f32; t_len * ng];
    for t in 0..t_len {
        let xt = &x[t * k..(t + 1) * k];
        let xq_t = &mut xq[t * k..(t + 1) * k];
        for g in 0..ng {
            let grp = &xt[g * 32..(g + 1) * 32];
            let mut mn = f32::INFINITY;
            let mut mx = f32::NEG_INFINITY;
            for &v in grp {
                if v < mn {
                    mn = v;
                }
                if v > mx {
                    mx = v;
                }
            }
            let rng = (mx - mn).max(1e-8);
            let step = rng / 127.0;
            let inv = 127.0 / rng;
            x_min[t * ng + g] = mn;
            x_step[t * ng + g] = step;
            let dst = &mut xq_t[g * 32..(g + 1) * 32];
            for j in 0..32 {
                dst[j] = ((grp[j] - mn) * inv).round().clamp(0.0, 127.0) as u8;
            }
        }
    }

    let ones16 = _mm256_set1_epi16(1);
    let mut o = 0usize;

    while o + 4 <= m {
        let w0 = q.as_ptr().add(o * k);
        let w1 = w0.add(k);
        let w2 = w1.add(k);
        let w3 = w2.add(k);
        let gs0 = g32_sum.as_ptr().add(o * ng);
        let gs1 = gs0.add(ng);
        let gs2 = gs1.add(ng);
        let gs3 = gs2.add(ng);
        let (s0, s1, s2, s3) = (scale[o], scale[o + 1], scale[o + 2], scale[o + 3]);
        let (b0, b1, b2, b3) = match bias {
            Some(b) => (b[o], b[o + 1], b[o + 2], b[o + 3]),
            None => (0.0, 0.0, 0.0, 0.0),
        };

        let mut t = 0usize;
        while t + 2 <= t_len {
            let xp0 = xq.as_ptr().add(t * k);
            let xp1 = xp0.add(k);
            let st_p0 = x_step.as_ptr().add(t * ng);
            let st_p1 = st_p0.add(ng);
            let mn_p0 = x_min.as_ptr().add(t * ng);
            let mn_p1 = mn_p0.add(ng);

            let mut a00 = _mm256_setzero_ps();
            let mut a01 = _mm256_setzero_ps();
            let mut a02 = _mm256_setzero_ps();
            let mut a03 = _mm256_setzero_ps();
            let mut a10 = _mm256_setzero_ps();
            let mut a11 = _mm256_setzero_ps();
            let mut a12 = _mm256_setzero_ps();
            let mut a13 = _mm256_setzero_ps();

            let (mut c00, mut c01, mut c02, mut c03) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            let (mut c10, mut c11, mut c12, mut c13) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);

            for g in 0..ng {
                let off = g * 32;
                let xv0 = _mm256_loadu_si256(xp0.add(off) as *const __m256i);
                let xv1 = _mm256_loadu_si256(xp1.add(off) as *const __m256i);
                let sv0 = _mm256_broadcast_ss(&*st_p0.add(g));
                let sv1 = _mm256_broadcast_ss(&*st_p1.add(g));
                let mn0 = *mn_p0.add(g);
                let mn1 = *mn_p1.add(g);

                let wv0 = _mm256_loadu_si256(w0.add(off) as *const __m256i);
                let wv1 = _mm256_loadu_si256(w1.add(off) as *const __m256i);
                let wv2 = _mm256_loadu_si256(w2.add(off) as *const __m256i);
                let wv3 = _mm256_loadu_si256(w3.add(off) as *const __m256i);

                a00 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(xv0, wv0), ones16)), sv0, a00);
                a01 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(xv0, wv1), ones16)), sv0, a01);
                a02 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(xv0, wv2), ones16)), sv0, a02);
                a03 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(xv0, wv3), ones16)), sv0, a03);

                a10 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(xv1, wv0), ones16)), sv1, a10);
                a11 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(xv1, wv1), ones16)), sv1, a11);
                a12 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(xv1, wv2), ones16)), sv1, a12);
                a13 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(xv1, wv3), ones16)), sv1, a13);

                let g0 = *gs0.add(g) as f32;
                let g1 = *gs1.add(g) as f32;
                let g2 = *gs2.add(g) as f32;
                let g3 = *gs3.add(g) as f32;
                c00 += mn0 * g0;
                c01 += mn0 * g1;
                c02 += mn0 * g2;
                c03 += mn0 * g3;
                c10 += mn1 * g0;
                c11 += mn1 * g1;
                c12 += mn1 * g2;
                c13 += mn1 * g3;
            }

            let v00 = (hsum_ps(a00) + c00) * s0 + b0;
            let v01 = (hsum_ps(a01) + c01) * s1 + b1;
            let v02 = (hsum_ps(a02) + c02) * s2 + b2;
            let v03 = (hsum_ps(a03) + c03) * s3 + b3;

            let v10 = (hsum_ps(a10) + c10) * s0 + b0;
            let v11 = (hsum_ps(a11) + c11) * s1 + b1;
            let v12 = (hsum_ps(a12) + c12) * s2 + b2;
            let v13 = (hsum_ps(a13) + c13) * s3 + b3;

            let base0 = t * m + o;
            let base1 = (t + 1) * m + o;
            if add_to_out {
                out[base0] += v00;
                out[base0 + 1] += v01;
                out[base0 + 2] += v02;
                out[base0 + 3] += v03;
                out[base1] += v10;
                out[base1 + 1] += v11;
                out[base1 + 2] += v12;
                out[base1 + 3] += v13;
            } else {
                out[base0] = v00;
                out[base0 + 1] = v01;
                out[base0 + 2] = v02;
                out[base0 + 3] = v03;
                out[base1] = v10;
                out[base1 + 1] = v11;
                out[base1 + 2] = v12;
                out[base1 + 3] = v13;
            }
            t += 2;
        }

        while t < t_len {
            let xp0 = xq.as_ptr().add(t * k);
            let st_p0 = x_step.as_ptr().add(t * ng);
            let mn_p0 = x_min.as_ptr().add(t * ng);
            let mut a00 = _mm256_setzero_ps();
            let mut a01 = _mm256_setzero_ps();
            let mut a02 = _mm256_setzero_ps();
            let mut a03 = _mm256_setzero_ps();
            let (mut c00, mut c01, mut c02, mut c03) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);

            for g in 0..ng {
                let off = g * 32;
                let xv0 = _mm256_loadu_si256(xp0.add(off) as *const __m256i);
                let sv0 = _mm256_broadcast_ss(&*st_p0.add(g));
                let mn0 = *mn_p0.add(g);
                a00 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(xv0, _mm256_loadu_si256(w0.add(off) as *const __m256i)), ones16)), sv0, a00);
                a01 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(xv0, _mm256_loadu_si256(w1.add(off) as *const __m256i)), ones16)), sv0, a01);
                a02 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(xv0, _mm256_loadu_si256(w2.add(off) as *const __m256i)), ones16)), sv0, a02);
                a03 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(xv0, _mm256_loadu_si256(w3.add(off) as *const __m256i)), ones16)), sv0, a03);
                c00 += mn0 * (*gs0.add(g) as f32);
                c01 += mn0 * (*gs1.add(g) as f32);
                c02 += mn0 * (*gs2.add(g) as f32);
                c03 += mn0 * (*gs3.add(g) as f32);
            }

            let v00 = (hsum_ps(a00) + c00) * s0 + b0;
            let v01 = (hsum_ps(a01) + c01) * s1 + b1;
            let v02 = (hsum_ps(a02) + c02) * s2 + b2;
            let v03 = (hsum_ps(a03) + c03) * s3 + b3;
            let base0 = t * m + o;
            if add_to_out {
                out[base0] += v00;
                out[base0 + 1] += v01;
                out[base0 + 2] += v02;
                out[base0 + 3] += v03;
            } else {
                out[base0] = v00;
                out[base0 + 1] = v01;
                out[base0 + 2] = v02;
                out[base0 + 3] = v03;
            }
            t += 1;
        }
        o += 4;
    }

    while o < m {
        let s = scale[o];
        let row = &q[o * k..(o + 1) * k];
        let bo = bias.map_or(0.0, |b| b[o]);
        for t in 0..t_len {
            let xt = &x[t * k..(t + 1) * k];
            let val = dot_f32_i8(xt, row) * s + bo;
            if add_to_out {
                out[t * m + o] += val;
            } else {
                out[t * m + o] = val;
            }
        }
        o += 1;
    }
}
