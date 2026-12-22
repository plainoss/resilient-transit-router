//! GEMM trait abstraction backed by `faer` 0.20 (safe wrapper over SIMD/micro-kernels)
//! plus a pure-Rust cache-blocked reference implementation.

use faer::Parallelism;
use faer::linalg::matmul::matmul;
use faer::mat::{from_row_major_slice, from_row_major_slice_mut};

/// Row-major `C = A * B^T` (`A: [m, k]`, `B: [n, k]`, `C: [m, n]`) linear kernel.
pub trait Gemm: Send + Sync {
    /// Computes `C[0..m, 0..n] = A[0..m, 0..k] * B[0..n, 0..k]^T`.
    fn gemm_nt(&self, a: &[f32], b: &[f32], c: &mut [f32], m: usize, n: usize, k: usize);

    /// Computes strided `C[r * ldc .. r * ldc + n] = sum_p A[r * k + p] * B[c * k + p]`.
    #[allow(clippy::too_many_arguments)]
    fn gemm_nt_strided(
        &self,
        a: &[f32],
        lda: usize,
        b: &[f32],
        ldb: usize,
        c: &mut [f32],
        ldc: usize,
        m: usize,
        n: usize,
        k: usize,
    );
}

/// Safe `faer` 0.20 GEMM backend (single-threaded inside outer `rayon` regions
/// so nested thread pools never oversubscribe P-cores).
#[derive(Debug, Default, Clone, Copy)]
pub struct FaerGemm;

impl Gemm for FaerGemm {
    #[inline]
    fn gemm_nt(&self, a: &[f32], b: &[f32], c: &mut [f32], m: usize, n: usize, k: usize) {
        if m == 0 || n == 0 || k == 0 {
            return;
        }
        let a_mat = from_row_major_slice(&a[..m * k], m, k);
        let b_mat = from_row_major_slice(&b[..n * k], n, k);
        let c_mat = from_row_major_slice_mut(&mut c[..m * n], m, n);
        matmul(
            c_mat,
            a_mat,
            b_mat.transpose(),
            None,
            1.0f32,
            Parallelism::None,
        );
    }

    #[inline]
    fn gemm_nt_strided(
        &self,
        a: &[f32],
        lda: usize,
        b: &[f32],
        ldb: usize,
        c: &mut [f32],
        ldc: usize,
        m: usize,
        n: usize,
        k: usize,
    ) {
        if m == 0 || n == 0 || k == 0 {
            return;
        }
        let a_full = from_row_major_slice(&a[..m * lda], m, lda);
        let a_mat = a_full.subcols(0, k);
        let b_full = from_row_major_slice(&b[..n * ldb], n, ldb);
        let b_mat = b_full.subcols(0, k);
        let c_full = from_row_major_slice_mut(&mut c[..m * ldc], m, ldc);
        let c_mat = c_full.subcols_mut(0, n);
        matmul(
            c_mat,
            a_mat,
            b_mat.transpose(),
            None,
            1.0f32,
            Parallelism::None,
        );
    }
}

/// Pure safe-Rust cache-blocked fallback GEMM (8-wide chunk accumulation).
#[derive(Debug, Default, Clone, Copy)]
pub struct BlockedGemm;

impl Gemm for BlockedGemm {
    fn gemm_nt(&self, a: &[f32], b: &[f32], c: &mut [f32], m: usize, n: usize, k: usize) {
        self.gemm_nt_strided(a, k, b, k, c, n, m, n, k);
    }

    fn gemm_nt_strided(
        &self,
        a: &[f32],
        lda: usize,
        b: &[f32],
        ldb: usize,
        c: &mut [f32],
        ldc: usize,
        m: usize,
        n: usize,
        k: usize,
    ) {
        if m == 0 || n == 0 || k == 0 {
            return;
        }
        const BM: usize = 32;
        const BN: usize = 32;
        const BK: usize = 64;
        for row in c.chunks_exact_mut(ldc).take(m) {
            row[..n].fill(0.0);
        }
        for i0 in (0..m).step_by(BM) {
            let i1 = (i0 + BM).min(m);
            for j0 in (0..n).step_by(BN) {
                let j1 = (j0 + BN).min(n);
                for p0 in (0..k).step_by(BK) {
                    let p1 = (p0 + BK).min(k);
                    for i in i0..i1 {
                        let a_row = &a[i * lda + p0..i * lda + p1];
                        let c_row = &mut c[i * ldc + j0..i * ldc + j1];
                        for (jj, cv) in c_row.iter_mut().enumerate() {
                            let j = j0 + jj;
                            let b_row = &b[j * ldb + p0..j * ldb + p1];
                            let mut acc = 0.0f32;
                            let mut a_chunks = a_row.chunks_exact(8);
                            let mut b_chunks = b_row.chunks_exact(8);
                            for (ac, bc) in (&mut a_chunks).zip(&mut b_chunks) {
                                let mut s0 = 0.0f32;
                                let mut s1 = 0.0f32;
                                s0 += ac[0] * bc[0] + ac[1] * bc[1];
                                s1 += ac[2] * bc[2] + ac[3] * bc[3];
                                s0 += ac[4] * bc[4] + ac[5] * bc[5];
                                s1 += ac[6] * bc[6] + ac[7] * bc[7];
                                acc += s0 + s1;
                            }
                            for (&av, &bv) in a_chunks.remainder().iter().zip(b_chunks.remainder())
                            {
                                acc += av * bv;
                            }
                            *cv += acc;
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    #[test]
    fn faer_matches_blocked_gemm() {
        let (m, n, k) = (17, 23, 31);
        let a: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.13).sin()).collect();
        let b: Vec<f32> = (0..n * k).map(|i| ((i as f32) * 0.07).cos()).collect();
        let mut c_faer = vec![0.0f32; m * n];
        let mut c_blk = vec![0.0f32; m * n];
        FaerGemm.gemm_nt(&a, &b, &mut c_faer, m, n, k);
        BlockedGemm.gemm_nt(&a, &b, &mut c_blk, m, n, k);
        let max_diff = c_faer
            .iter()
            .zip(&c_blk)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-4, "max_diff={max_diff}");
    }
}
