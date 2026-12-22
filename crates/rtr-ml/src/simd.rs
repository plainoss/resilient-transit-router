//! Portable safe-Rust SIMD math and vector kernels.
//!
//! All clamp operations preserve IEEE-754 NaNs explicitly via comparison
//! selection instead of relying on x86 `minps`/`maxps` operand order or ARM
//! `FMAX`/`FMIN` semantics. Trig uses portable `f32::sin_cos` (never macOS-only
//! `vvsincosf`).

use pulp::{Arch, Simd, WithSimd};

/// IEEE-754 NaN-preserving clamp: returns `NaN` if `x` is `NaN`, otherwise
/// restricts `x` to `[lo, hi]`.
#[inline]
pub fn clamp_nan_safe(x: f32, lo: f32, hi: f32) -> f32 {
    if x.is_nan() {
        x
    } else if x < lo {
        lo
    } else if x > hi {
        hi
    } else {
        x
    }
}

/// Fast degree-5 polynomial `exp(x)` matching `services/rtrm-cpu`.
///
/// Explicitly NaN-preserving (`NaN -> NaN`) and safe for all finite inputs.
#[inline]
pub fn fast_expf(x: f32) -> f32 {
    if x.is_nan() {
        return x;
    }
    let xc = clamp_nan_safe(x, -87.0, 88.0);
    const LOG2E: f32 = std::f32::consts::LOG2_E;
    const LN2_HI: f32 = 0.693_359_4;
    const LN2_LO: f32 = -2.121_944_4e-4;
    let fx = (xc * LOG2E + 0.5).floor();
    let r = (xc - fx * LN2_HI) - fx * LN2_LO;
    let r2 = r * r;
    let p = 1.0 + r + r2 * (0.5 + r * (0.166_666_67 + r * (0.041_666_668 + r * 0.008_333_334)));
    let k = fx as i32;
    let pow2k = f32::from_bits(((k + 127) as u32) << 23);
    p * pow2k
}

#[inline]
pub fn fast_silu(x: f32) -> f32 {
    if x.is_infinite() {
        if x.is_sign_negative() { 0.0 } else { x }
    } else {
        x / (1.0 + fast_expf(-x))
    }
}

#[inline]
pub fn fast_sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + fast_expf(-x))
}

#[inline]
pub fn fast_softplus(x: f32) -> f32 {
    if x.is_nan() || x > 20.0 {
        x
    } else {
        fast_expf(x).ln_1p()
    }
}

/// NaN-preserving LeakyReLU with slope `0.2`.
#[inline]
pub fn leaky_relu_02(z: f32) -> f32 {
    if z.is_nan() || z > 0.0 { z } else { 0.2 * z }
}

/// Portable vectorized-friendly `sin`/`cos` over slices (`sv.len() == cv.len() == ang.len()`).
#[inline]
pub fn sincos_slice(sv: &mut [f32], cv: &mut [f32], ang: &[f32]) {
    for ((s, c), &a) in sv.iter_mut().zip(cv.iter_mut()).zip(ang.iter()) {
        let (sa, ca) = a.sin_cos();
        *s = sa;
        *c = ca;
    }
}

struct AddInplace<'a> {
    dst: &'a mut [f32],
    src: &'a [f32],
}

impl WithSimd for AddInplace<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) {
        let (dst_chunks, dst_rem) = S::f32s_as_mut_simd(self.dst);
        let (src_chunks, src_rem) = S::f32s_as_simd(self.src);
        for (d, &s) in dst_chunks.iter_mut().zip(src_chunks.iter()) {
            *d = simd.f32s_add(*d, s);
        }
        for (d, &s) in dst_rem.iter_mut().zip(src_rem.iter()) {
            *d += s;
        }
    }
}

/// Computes `dst[i] += src[i]` using runtime-dispatched `pulp` SIMD.
#[inline]
pub fn vec_add_inplace(dst: &mut [f32], src: &[f32]) {
    let n = dst.len().min(src.len());
    Arch::new().dispatch(AddInplace {
        dst: &mut dst[..n],
        src: &src[..n],
    });
}

#[inline]
pub fn vec_add_bias_rows(mat: &mut [f32], rows: usize, cols: usize, bias: &[f32]) {
    if cols == 0 || rows == 0 {
        return;
    }
    let arch = Arch::new();
    for row in mat.chunks_exact_mut(cols).take(rows) {
        arch.dispatch(AddInplace {
            dst: row,
            src: &bias[..cols],
        });
    }
}

#[inline]
pub fn vec_silu_inplace(x: &mut [f32]) {
    for chunk in x.chunks_exact_mut(8) {
        for v in chunk.iter_mut() {
            *v = fast_silu(*v);
        }
    }
    let rem = x.len() % 8;
    if rem > 0 {
        let start = x.len() - rem;
        for v in &mut x[start..] {
            *v = fast_silu(*v);
        }
    }
}

#[inline]
pub fn vec_silu_copy(dst: &mut [f32], src: &[f32]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = fast_silu(s);
    }
}

#[inline]
pub fn vec_add_silu_inplace(dst: &mut [f32], src: &[f32]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += fast_silu(s);
    }
}

#[inline]
pub fn vec_swiglu_inplace(gate: &mut [f32], up: &[f32]) {
    for (g, &u) in gate.iter_mut().zip(up.iter()) {
        *g = fast_silu(*g) * u;
    }
}

/// Computes LayerNorm with `eps = 1e-5` across `rows` contiguous vectors of width `d`.
pub fn layer_norm_rows(x: &[f32], w: &[f32], b: &[f32], y: &mut [f32], rows: usize, d: usize) {
    const EPS_LN: f32 = 1e-5;
    if d == 0 || rows == 0 {
        return;
    }
    let inv_d = 1.0 / d as f32;
    for (xr, yr) in x.chunks_exact(d).zip(y.chunks_exact_mut(d)).take(rows) {
        let mut sum = 0.0f32;
        for &v in xr {
            sum += v;
        }
        let mean = sum * inv_d;

        let mut var_sum = 0.0f32;
        for &v in xr {
            let df = v - mean;
            var_sum += df * df;
        }
        let inv_std = 1.0 / (var_sum * inv_d + EPS_LN).sqrt();

        for (((yv, &xv), &wv), &bv) in yr.iter_mut().zip(xr.iter()).zip(w.iter()).zip(b.iter()) {
            *yv = (xv - mean) * inv_std * wv + bv;
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    #[test]
    fn clamp_and_exp_preserve_nan() {
        assert!(clamp_nan_safe(f32::NAN, -1.0, 1.0).is_nan());
        assert!(fast_expf(f32::NAN).is_nan());
        assert!(fast_silu(f32::NAN).is_nan());
        assert!(fast_sigmoid(f32::NAN).is_nan());
        assert!(fast_softplus(f32::NAN).is_nan());
        assert!(leaky_relu_02(f32::NAN).is_nan());

        assert_eq!(clamp_nan_safe(-5.0, -2.0, 3.0), -2.0);
        assert_eq!(clamp_nan_safe(5.0, -2.0, 3.0), 3.0);
        assert_eq!(clamp_nan_safe(1.5, -2.0, 3.0), 1.5);
        assert_eq!(fast_silu(f32::NEG_INFINITY), 0.0);
        assert_eq!(fast_silu(f32::INFINITY), f32::INFINITY);
    }

    #[test]
    fn fast_expf_matches_libm() {
        for i in -100..=100 {
            let x = i as f32 * 0.2;
            let got = fast_expf(x);
            let exp = x.exp();
            let rel = ((got - exp) / exp.max(1e-30)).abs();
            assert!(rel < 2e-5, "x={x}: got={got}, exp={exp}, rel={rel}");
        }
    }

    #[test]
    fn layer_norm_zero_mean_unit_var() {
        let x = [1.0f32, 2.0, 3.0, 4.0];
        let w = [1.0f32; 4];
        let b = [0.0f32; 4];
        let mut y = [0.0f32; 4];
        layer_norm_rows(&x, &w, &b, &mut y, 1, 4);
        let mean: f32 = y.iter().sum::<f32>() / 4.0;
        let var: f32 = y.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / 4.0;
        assert!(mean.abs() < 1e-6);
        assert!((var - 1.0).abs() < 1e-4);
    }
}
