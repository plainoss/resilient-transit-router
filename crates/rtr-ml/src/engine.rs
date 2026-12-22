//! Pure safe-Rust `.rtrm` v2 DF-ST-GSN inference engine.
//!
//! Mirrors `services/rtrm-cpu/src/rtrm_cpu.cpp` v3:
//! - Tiled PLR stem with portable `sin_cos` + optional GBDT prior injection
//! - AxialTripTransformer with precomputed RoPE and deterministic parallel direct writes
//! - Lock-free dst-sorted CSR max-subtracted softmax attention (`FactorizedEdgeGATv2`),
//!   zero `[E, d]` materialization, inline transposed `e_proj`, optional `fp16_ecsr` gather
//! - Tiled packed SwiGLUFFN
//! - Head: LayerNorm, FiLM, delay MLP, Hurdle-MoLN (`f64` CDF/quantile/mean),
//!   dual-mode cancel head, factor loadings (`FactorVec`), continuous `StudentNu`
//! - Explicit P-core `rayon` pool sizing (default `min(8, available_parallelism)`)
//! - Fixed-tile execution ensuring `t=1` vs `t=N` determinism `<= 1e-6`
//! - Reusable `LatestWinsTrigger` single-flight coalescer

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use rayon::ThreadPool;
use rayon::prelude::*;
use rtr_core::{FactorVec, StudentNu};

use crate::container::{LoadedWeights, RtrmBundle};
use crate::error::{MlError, Result};
use crate::gemm::{FaerGemm, Gemm};
use crate::simd::{
    clamp_nan_safe, fast_expf, fast_sigmoid, fast_silu, fast_softplus, layer_norm_rows,
    leaky_relu_02, sincos_slice, vec_add_bias_rows, vec_add_inplace, vec_add_silu_inplace,
    vec_silu_copy, vec_silu_inplace, vec_swiglu_inplace,
};

const TWO_PI: f32 = std::f32::consts::TAU;
const NU_MIN: f32 = 3.0;
const NU_MAX: f32 = 30.0;
const MAX_HEADS: usize = 64;
/// Fixed tile size independent of thread count (guarantees `t=1` vs `t=N` determinism).
pub const KTILE: usize = 1024;
/// Node threshold above which tiled subgraph inference is enforced to bound RSS.
pub const TILED_NODE_THRESHOLD: usize = 250_000;
/// Hurdle-MoLN left shift (minutes) matching `train_rtrm_bakeoff`.
pub const HURDLE_DELTA_F64: f64 = -15.0;
/// Hurdle-MoLN right-censor cap (minutes) matching `train_rtrm_bakeoff`.
pub const HURDLE_T_MAX_F64: f64 = 240.0;
/// Default P-core cap matching M1 Max benchmark (avoiding slow E-cores).
pub const DEFAULT_MAX_PCORES: usize = 8;

/// Computes the exact theoretical activation workspace RSS budget (`7 * N * d * 4` bytes).
#[inline]
pub const fn activation_workspace_bytes(n_nodes: usize, d_model: usize) -> usize {
    n_nodes
        .saturating_mul(d_model)
        .saturating_mul(7)
        .saturating_mul(4)
}

/// Reusable lock-free latest-wins single-flight trigger for coalescing bursty RT frames.
#[derive(Debug, Default)]
pub struct LatestWinsTrigger {
    requested_gen: AtomicU64,
    completed_gen: AtomicU64,
    in_flight: AtomicBool,
}

impl LatestWinsTrigger {
    pub const fn new() -> Self {
        Self {
            requested_gen: AtomicU64::new(0),
            completed_gen: AtomicU64::new(0),
            in_flight: AtomicBool::new(false),
        }
    }

    /// Signals a new input frame generation.
    /// Returns `Some(gen)` if this caller acquired the single-flight slot, or
    /// `None` if another worker is already running (it will pick up the latest gen).
    pub fn request(&self) -> Option<u64> {
        let generation = self.requested_gen.fetch_add(1, Ordering::SeqCst) + 1;
        if self
            .in_flight
            .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
            .is_ok()
        {
            Some(generation)
        } else {
            None
        }
    }

    /// Marks `ran_gen` complete. Returns `Some(latest_gen)` if a newer frame arrived
    /// while running (so the worker immediately re-runs with latest-wins semantics),
    /// or `None` once idle.
    pub fn complete(&self, ran_gen: u64) -> Option<u64> {
        self.completed_gen.fetch_max(ran_gen, Ordering::AcqRel);
        let latest = self.requested_gen.load(Ordering::SeqCst);
        if latest > ran_gen {
            return Some(latest);
        }
        self.in_flight.store(false, Ordering::SeqCst);
        // Double-check after releasing in_flight to avoid lost wakeups.
        let latest_after = self.requested_gen.load(Ordering::SeqCst);
        if latest_after > self.completed_gen.load(Ordering::Acquire)
            && self
                .in_flight
                .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
                .is_ok()
        {
            Some(latest_after)
        } else {
            None
        }
    }

    pub fn requested_gen(&self) -> u64 {
        self.requested_gen.load(Ordering::Acquire)
    }

    pub fn completed_gen(&self) -> u64 {
        self.completed_gen.load(Ordering::Acquire)
    }

    pub fn is_in_flight(&self) -> bool {
        self.in_flight.load(Ordering::Acquire)
    }
}

/// Borrowed graph + feature tensors for one forward inference pass.
pub struct RtrmInputs<'a> {
    pub n_nodes: usize,
    pub n_trips: usize,
    pub trip_len: usize,
    pub n_edges: usize,
    pub x_num: &'a [f32],
    pub x_mask: &'a [f32],
    pub x_cat: &'a [i64],
    pub trip_node_idx: &'a [i64],
    pub trip_valid: &'a [f32],
    pub edge_src: &'a [i64],
    pub edge_dst: &'a [i64],
    pub edge_type: &'a [i64],
    pub edge_attr: &'a [f32],
    pub feed_id: &'a [i64],
    pub floor_bias: &'a [f32],
    pub prior_vec: Option<&'a [f32]>,
    pub fp16_ecsr: bool,
}

/// Owned output buffers returned by one forward pass.
#[derive(Debug, Clone)]
pub struct RtrmOutputs {
    pub w0: Vec<f32>,
    pub w_mix: Vec<f32>,
    pub mu: Vec<f32>,
    pub sigma: Vec<f32>,
    pub p_cancel: Vec<f32>,
    pub factors: Vec<f32>,
    pub factor_dim: usize,
    /// Continuous Student-`t` degrees of freedom computed from `raw_nu`.
    pub nu: f32,
}

impl RtrmOutputs {
    /// Extracts typed `FactorVec` entries when `factor_dim == 16`.
    pub fn factor_vecs(&self) -> Option<Vec<FactorVec>> {
        if self.factor_dim != FactorVec::DIM {
            return None;
        }
        let mut out = Vec::with_capacity(self.factors.len() / FactorVec::DIM);
        for chunk in self.factors.chunks_exact(FactorVec::DIM) {
            let mut arr = [0.0f32; FactorVec::DIM];
            arr.copy_from_slice(chunk);
            out.push(FactorVec(arr));
        }
        Some(out)
    }

    /// Returns validated continuous `StudentNu`.
    pub fn student_nu(&self) -> Result<StudentNu> {
        Ok(StudentNu::new(self.nu)?)
    }
}

/// Pure safe-Rust inference engine backed by a P-core-sized `rayon::ThreadPool`.
pub struct RtrmEngine {
    weights: LoadedWeights,
    pool: ThreadPool,
    n_threads: usize,
    bundle_sha256: [u8; 32],
    header_nu: StudentNu,
}

impl RtrmEngine {
    /// Builds an engine from a verified [`RtrmBundle`] with explicit P-core sizing.
    pub fn new(bundle: RtrmBundle, n_threads: usize) -> Result<Self> {
        let nt = n_threads.clamp(1, 64);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(nt)
            .thread_name(|i| format!("rtr-ml-{i}"))
            .build()
            .map_err(|e| MlError::Input(format!("failed to build rayon pool: {e}")))?;
        Ok(Self {
            weights: bundle.weights,
            pool,
            n_threads: nt,
            bundle_sha256: bundle.bundle_sha256,
            header_nu: bundle.header.student_nu,
        })
    }

    /// Default thread count capped at `DEFAULT_MAX_PCORES` (`8`) to avoid E-core stalling.
    pub fn recommended_threads() -> usize {
        std::thread::available_parallelism()
            .map(|n| n.get().min(DEFAULT_MAX_PCORES))
            .unwrap_or(1)
            .max(1)
    }

    pub fn n_threads(&self) -> usize {
        self.n_threads
    }

    pub fn spec(&self) -> &crate::container::ModelSpec {
        &self.weights.spec
    }

    pub fn bundle_sha256(&self) -> [u8; 32] {
        self.bundle_sha256
    }

    pub fn header_nu(&self) -> StudentNu {
        self.header_nu
    }

    /// Runs full-graph inference using the default safe `FaerGemm` backend.
    pub fn forward(&self, inputs: &RtrmInputs<'_>) -> Result<RtrmOutputs> {
        self.forward_with_gemm(inputs, &FaerGemm)
    }

    /// Runs inference enforcing tiled subgraph execution whenever `n_nodes > TILED_NODE_THRESHOLD`
    /// or `activation_workspace_bytes(n_nodes, d_model) > max_workspace_bytes`.
    pub fn forward_budgeted(
        &self,
        inputs: &RtrmInputs<'_>,
        max_workspace_bytes: usize,
        tile_nodes: usize,
    ) -> Result<RtrmOutputs> {
        let ws_bytes = activation_workspace_bytes(inputs.n_nodes, self.weights.spec.d_model);
        if inputs.n_nodes <= TILED_NODE_THRESHOLD && ws_bytes <= max_workspace_bytes {
            return self.forward(inputs);
        }
        let tile = tile_nodes.max(1).min(inputs.n_nodes.max(1));
        let tile_ws = activation_workspace_bytes(tile, self.weights.spec.d_model);
        if tile_ws > max_workspace_bytes {
            return Err(MlError::Input(format!(
                "tile workspace {tile_ws}B exceeds RSS budget {max_workspace_bytes}B"
            )));
        }
        self.forward_tiled_nodes(inputs, tile)
    }

    /// Tiled subgraph inference partitioning nodes into contiguous `[start..end)` slabs
    /// and retaining intra-tile edges & trips so activation RSS stays bounded.
    pub fn forward_tiled_nodes(
        &self,
        inputs: &RtrmInputs<'_>,
        tile_nodes: usize,
    ) -> Result<RtrmOutputs> {
        let s = &self.weights.spec;
        validate_inputs(s, inputs)?;
        let n = inputs.n_nodes;
        let mm = s.n_moln_components;
        let fd = s.factor_dim;
        let tile = tile_nodes.max(1);

        let mut w0 = Vec::with_capacity(n);
        let mut w_mix = Vec::with_capacity(n * mm);
        let mut mu = Vec::with_capacity(n * mm);
        let mut sigma = Vec::with_capacity(n * mm);
        let mut p_cancel = Vec::with_capacity(n);
        let mut factors = Vec::with_capacity(n * fd);
        let mut nu = NU_MIN + (NU_MAX - NU_MIN) * fast_sigmoid(self.weights.raw_nu);

        for start in (0..n).step_by(tile) {
            let end = (start + tile).min(n);
            let m = end - start;
            let start_i = start as i64;
            let end_i = end as i64;

            let mut e_src = Vec::new();
            let mut e_dst = Vec::new();
            let mut e_typ = Vec::new();
            let mut e_att = Vec::new();
            for ei in 0..inputs.n_edges {
                let src = inputs.edge_src[ei];
                let dst = inputs.edge_dst[ei];
                if src >= start_i && src < end_i && dst >= start_i && dst < end_i {
                    e_src.push(src - start_i);
                    e_dst.push(dst - start_i);
                    e_typ.push(inputs.edge_type[ei]);
                    let a0 = ei * s.n_edge_features;
                    e_att.extend_from_slice(&inputs.edge_attr[a0..a0 + s.n_edge_features]);
                }
            }

            let mut t_idx = Vec::new();
            let mut t_val = Vec::new();
            let mut n_trips = 0usize;
            if inputs.n_trips > 0 && inputs.trip_len > 0 {
                let slen = inputs.trip_len;
                for t in 0..inputs.n_trips {
                    let row_idx = &inputs.trip_node_idx[t * slen..(t + 1) * slen];
                    let row_val = &inputs.trip_valid[t * slen..(t + 1) * slen];
                    let any_in = row_idx
                        .iter()
                        .zip(row_val.iter())
                        .any(|(&ni, &tv)| tv > 0.0 && ni >= start_i && ni < end_i);
                    if any_in {
                        for (&ni, &tv) in row_idx.iter().zip(row_val.iter()) {
                            if tv > 0.0 && ni >= start_i && ni < end_i {
                                t_idx.push(ni - start_i);
                                t_val.push(tv);
                            } else {
                                t_idx.push(0);
                                t_val.push(0.0);
                            }
                        }
                        n_trips += 1;
                    }
                }
            }

            let prior_owned: Option<&[f32]> = inputs
                .prior_vec
                .map(|pv| &pv[start * s.prior_in_dim..end * s.prior_in_dim]);

            let sub_in = RtrmInputs {
                n_nodes: m,
                n_trips,
                trip_len: inputs.trip_len,
                n_edges: e_src.len(),
                x_num: &inputs.x_num[start * s.n_num_features..end * s.n_num_features],
                x_mask: &inputs.x_mask[start * s.n_mask_features..end * s.n_mask_features],
                x_cat: &inputs.x_cat[start * 3..end * 3],
                trip_node_idx: &t_idx,
                trip_valid: &t_val,
                edge_src: &e_src,
                edge_dst: &e_dst,
                edge_type: &e_typ,
                edge_attr: &e_att,
                feed_id: &inputs.feed_id[start..end],
                floor_bias: &inputs.floor_bias[start..end],
                prior_vec: prior_owned,
                fp16_ecsr: inputs.fp16_ecsr,
            };
            let sub_out = self.forward(&sub_in)?;
            w0.extend_from_slice(&sub_out.w0);
            w_mix.extend_from_slice(&sub_out.w_mix);
            mu.extend_from_slice(&sub_out.mu);
            sigma.extend_from_slice(&sub_out.sigma);
            p_cancel.extend_from_slice(&sub_out.p_cancel);
            factors.extend_from_slice(&sub_out.factors);
            nu = sub_out.nu;
        }

        Ok(RtrmOutputs {
            w0,
            w_mix,
            mu,
            sigma,
            p_cancel,
            factors,
            factor_dim: fd,
            nu,
        })
    }

    /// Runs full-graph inference using a caller-supplied [`Gemm`] implementation.
    pub fn forward_with_gemm(&self, inp: &RtrmInputs<'_>, gemm: &dyn Gemm) -> Result<RtrmOutputs> {
        let w = &self.weights;
        let s = &w.spec;
        let n = inp.n_nodes;
        let t_cnt = inp.n_trips;
        let s_len = inp.trip_len;
        let e_cnt = inp.n_edges;
        let d = s.d_model;
        let ff = s.d_ff;
        let hh = s.n_heads;
        let dh = s.d_head();
        let half = dh / 2;
        let mm = s.n_moln_components;
        let fd = s.factor_dim;
        let n_ef = s.n_edge_features;
        let nf = s.n_num_features * s.n_plr_freqs;
        let plr_dim = nf * 2;
        let enc_d = d + s.n_mask_features + 28;

        validate_inputs(s, inp)?;

        let nu = NU_MIN + (NU_MAX - NU_MIN) * fast_sigmoid(w.raw_nu);
        if n == 0 {
            return Ok(RtrmOutputs {
                w0: Vec::new(),
                w_mix: Vec::new(),
                mu: Vec::new(),
                sigma: Vec::new(),
                p_cancel: Vec::new(),
                factors: Vec::new(),
                factor_dim: fd,
                nu,
            });
        }

        // Build dst-sorted CSR (lock-free edge gather).
        let (row_ptr, csr_src, csr_type, csr_attr) =
            build_dst_csr(n, e_cnt, n_ef, s.n_rel_types, inp)?;

        // Build node -> (trip, pos) CSR for deterministic parallel trip attention writeback.
        let (nt_ptr, nt_slot, nt_weight) = build_node_trip_csr(n, t_cnt, s_len, inp)?;

        // Precompute RoPE tables once.
        let (rope_cos, rope_sin) = if t_cnt > 0 && s_len > 0 {
            build_rope(s_len, half)
        } else {
            (Vec::new(), Vec::new())
        };

        // 1. Tiled fused PLR stem + optional prior injection (fixed KTILE chunks for determinism).
        let mut h = vec![0.0f32; n * d];
        let tile_ranges: Vec<(usize, usize)> = (0..n)
            .step_by(KTILE)
            .map(|b| (b, (b + KTILE).min(n)))
            .collect();

        self.pool.install(|| {
            // Each tile writes exclusively to its disjoint slice of `h`.
            let h_chunks: Vec<&mut [f32]> = h.chunks_mut(KTILE * d).collect();
            tile_ranges
                .par_iter()
                .zip(h_chunks.into_par_iter())
                .for_each(|(&(base, end), hdst)| {
                    let m = end - base;
                    let mut ang = vec![0.0f32; nf];
                    let mut sv = vec![0.0f32; nf];
                    let mut cv = vec![0.0f32; nf];
                    let mut plr = vec![0.0f32; m * plr_dim];
                    for r in 0..m {
                        let i = base + r;
                        let xr = &inp.x_num[i * s.n_num_features..(i + 1) * s.n_num_features];
                        let pr = &mut plr[r * plr_dim..(r + 1) * plr_dim];
                        let mut idx = 0;
                        for (j, &xval) in xr.iter().enumerate() {
                            let xv = clamp_nan_safe(xval, -10.0, 10.0) * TWO_PI;
                            let fr = &w.stem_freqs[j * s.n_plr_freqs..(j + 1) * s.n_plr_freqs];
                            for &fk in fr {
                                ang[idx] = xv * fk;
                                idx += 1;
                            }
                        }
                        sincos_slice(&mut sv, &mut cv, &ang);
                        for j in 0..s.n_num_features {
                            let s0 = j * s.n_plr_freqs;
                            let dst0 = j * (2 * s.n_plr_freqs);
                            pr[dst0..dst0 + s.n_plr_freqs]
                                .copy_from_slice(&sv[s0..s0 + s.n_plr_freqs]);
                            pr[dst0 + s.n_plr_freqs..dst0 + 2 * s.n_plr_freqs]
                                .copy_from_slice(&cv[s0..s0 + s.n_plr_freqs]);
                        }
                    }

                    let mut h_num = vec![0.0f32; m * d];
                    gemm.gemm_nt(&plr, &w.stem_plr_w, &mut h_num, m, d, plr_dim);
                    vec_add_bias_rows(&mut h_num, m, d, &w.stem_plr_b);

                    let mut enc_in = vec![0.0f32; m * enc_d];
                    for r in 0..m {
                        let i = base + r;
                        let hr = &h_num[r * d..(r + 1) * d];
                        let er = &mut enc_in[r * enc_d..(r + 1) * enc_d];
                        vec_silu_copy(&mut er[..d], hr);
                        if s.n_mask_features > 0 {
                            let m0 = i * s.n_mask_features;
                            er[d..d + s.n_mask_features]
                                .copy_from_slice(&inp.x_mask[m0..m0 + s.n_mask_features]);
                        }
                        let c0 = inp.x_cat[i * 3].clamp(0, s.n_cat_vocab as i64 - 1) as usize;
                        let c1 = inp.x_cat[i * 3 + 1].clamp(0, s.n_owner_vocab as i64 - 1) as usize;
                        let c2 = inp.x_cat[i * 3 + 2].clamp(0, s.n_tod_vocab as i64 - 1) as usize;
                        let e_off = d + s.n_mask_features;
                        er[e_off..e_off + 8].copy_from_slice(&w.stem_emb_cat[c0 * 8..(c0 + 1) * 8]);
                        er[e_off + 8..e_off + 24]
                            .copy_from_slice(&w.stem_emb_owner[c1 * 16..(c1 + 1) * 16]);
                        er[e_off + 24..e_off + 28]
                            .copy_from_slice(&w.stem_emb_tod[c2 * 4..(c2 + 1) * 4]);
                    }

                    let mut h_tmp = vec![0.0f32; m * d];
                    gemm.gemm_nt(&enc_in, &w.stem_mlp0_w, &mut h_tmp, m, d, enc_d);
                    vec_add_bias_rows(&mut h_tmp, m, d, &w.stem_mlp0_b);
                    let mut h_n = vec![0.0f32; m * d];
                    layer_norm_rows(&h_tmp, &w.stem_ln_w, &w.stem_ln_b, &mut h_n, m, d);
                    vec_silu_inplace(&mut h_n);
                    gemm.gemm_nt(&h_n, &w.stem_mlp3_w, hdst, m, d, d);
                    vec_add_bias_rows(hdst, m, d, &w.stem_mlp3_b);

                    if s.use_prior
                        && let Some(pv) = inp.prior_vec
                    {
                        let pslice = &pv[base * s.prior_in_dim..end * s.prior_in_dim];
                        gemm.gemm_nt(pslice, &w.prior0_w, &mut h_tmp, m, d, s.prior_in_dim);
                        vec_add_bias_rows(&mut h_tmp, m, d, &w.prior0_b);
                        let mut prior_h = vec![0.0f32; m * d];
                        layer_norm_rows(&h_tmp, &w.prior_ln_w, &w.prior_ln_b, &mut prior_h, m, d);
                        vec_add_silu_inplace(hdst, &prior_h);
                    }
                });
        });

        let mut h_n_buf = vec![0.0f32; n * d];
        let mut eg_qkv = if e_cnt > 0 {
            vec![0.0f32; n * 3 * d]
        } else {
            Vec::new()
        };
        let mut eg_msg = if e_cnt > 0 {
            vec![0.0f32; n * d]
        } else {
            Vec::new()
        };
        #[cfg(feature = "fp16_ecsr")]
        let mut eg_qkv_f16 = if e_cnt > 0 && inp.fp16_ecsr {
            vec![half::f16::ZERO; n * 3 * d]
        } else {
            Vec::new()
        };

        let mut ta_proj = if t_cnt > 0 && s_len > 0 {
            vec![0.0f32; t_cnt * s_len * d]
        } else {
            Vec::new()
        };

        let ta_scale = 1.0f32 / (dh as f32).sqrt();
        let trip_tile = 64usize;

        // 2. DF-ST-GSN blocks.
        for b in &w.blocks {
            // 2a. AxialTripTransformer.
            if t_cnt > 0 && s_len > 0 {
                self.pool.install(|| {
                    h.par_chunks_mut(KTILE * d)
                        .zip(h_n_buf.par_chunks_mut(KTILE * d))
                        .for_each(|(h_blk, hn_blk)| {
                            let m = h_blk.len() / d;
                            layer_norm_rows(h_blk, &b.ta_norm_w, &b.ta_norm_b, hn_blk, m, d);
                        });

                    ta_proj
                        .par_chunks_mut(trip_tile * s_len * d)
                        .enumerate()
                        .for_each_init(
                            || {
                                let max_m = trip_tile * s_len;
                                (
                                    vec![0.0f32; max_m * d],
                                    vec![0.0f32; max_m * 3 * d],
                                    vec![0.0f32; max_m * d],
                                    vec![0.0f32; s_len * dh],
                                    vec![0.0f32; s_len * dh],
                                    vec![0.0f32; s_len],
                                )
                            },
                            |(seq, qkv, ta_out, q_rot, k_rot, scores), (ti, proj_blk)| {
                                let t_lo = ti * trip_tile;
                                let t_hi = (t_lo + trip_tile).min(t_cnt);
                                let nt_blk = t_hi - t_lo;
                                let m_rows = nt_blk * s_len;
                                for t_local in 0..nt_blk {
                                    let t = t_lo + t_local;
                                    for pos in 0..s_len {
                                        let ni = inp.trip_node_idx[t * s_len + pos] as usize;
                                        let dst = (t_local * s_len + pos) * d;
                                        seq[dst..dst + d]
                                            .copy_from_slice(&h_n_buf[ni * d..(ni + 1) * d]);
                                    }
                                }
                                gemm.gemm_nt(
                                    &seq[..m_rows * d],
                                    &b.ta_qkv_w,
                                    &mut qkv[..m_rows * 3 * d],
                                    m_rows,
                                    3 * d,
                                    d,
                                );

                                for t_local in 0..nt_blk {
                                    let t = t_lo + t_local;
                                    let bqkv = &qkv
                                        [t_local * s_len * 3 * d..(t_local + 1) * s_len * 3 * d];
                                    let tval = &inp.trip_valid[t * s_len..(t + 1) * s_len];
                                    let bout =
                                        &mut ta_out[t_local * s_len * d..(t_local + 1) * s_len * d];

                                    for h_i in 0..hh {
                                        for p in 0..s_len {
                                            let q0 = p * 3 * d + h_i * dh;
                                            let k0 = q0 + d;
                                            let rc = &rope_cos[p * half..(p + 1) * half];
                                            let rs = &rope_sin[p * half..(p + 1) * half];
                                            let qr = &mut q_rot[p * dh..(p + 1) * dh];
                                            let kr = &mut k_rot[p * dh..(p + 1) * dh];
                                            for j in 0..half {
                                                let q1 = bqkv[q0 + j];
                                                let q2 = bqkv[q0 + half + j];
                                                let k1 = bqkv[k0 + j];
                                                let k2 = bqkv[k0 + half + j];
                                                qr[j] = q1 * rc[j] - q2 * rs[j];
                                                qr[half + j] = q1 * rs[j] + q2 * rc[j];
                                                kr[j] = k1 * rc[j] - k2 * rs[j];
                                                kr[half + j] = k1 * rs[j] + k2 * rc[j];
                                            }
                                        }

                                        for pi in 0..s_len {
                                            let qi = &q_rot[pi * dh..(pi + 1) * dh];
                                            let mut mx = f32::NEG_INFINITY;
                                            for pj in 0..s_len {
                                                let kj = &k_rot[pj * dh..(pj + 1) * dh];
                                                let mut dot = 0.0f32;
                                                for (&qv, &kv) in qi.iter().zip(kj.iter()) {
                                                    dot += qv * kv;
                                                }
                                                let sc = dot * ta_scale + (1.0 - tval[pj]) * (-1e4);
                                                scores[pj] = sc;
                                                if sc > mx || mx == f32::NEG_INFINITY {
                                                    mx = sc;
                                                }
                                            }
                                            let mut denom = 0.0f32;
                                            for sc in scores.iter_mut() {
                                                let ev = fast_expf(*sc - mx);
                                                *sc = ev;
                                                denom += ev;
                                            }
                                            let inv_d = 1.0 / denom;
                                            let dst_o = &mut bout
                                                [pi * d + h_i * dh..pi * d + (h_i + 1) * dh];
                                            dst_o.fill(0.0);
                                            for (k, &sc) in scores.iter().enumerate() {
                                                let wt = sc * inv_d;
                                                let v0 = k * 3 * d + 2 * d + h_i * dh;
                                                let vj = &bqkv[v0..v0 + dh];
                                                for (od, &vv) in dst_o.iter_mut().zip(vj.iter()) {
                                                    *od += wt * vv;
                                                }
                                            }
                                        }
                                    }
                                }
                                gemm.gemm_nt(
                                    &ta_out[..m_rows * d],
                                    &b.ta_o_w,
                                    proj_blk,
                                    m_rows,
                                    d,
                                    d,
                                );
                            },
                        );

                    // Deterministic parallel writeback via node -> (trip, pos) CSR.
                    h.par_chunks_mut(KTILE * d)
                        .enumerate()
                        .for_each(|(ti, h_blk)| {
                            let base = ti * KTILE;
                            let m = h_blk.len() / d;
                            for r in 0..m {
                                let ni = base + r;
                                let hr = &mut h_blk[r * d..(r + 1) * d];
                                let p0 = nt_ptr[ni];
                                let p1 = nt_ptr[ni + 1];
                                for idx in p0..p1 {
                                    let slot = nt_slot[idx];
                                    let tv = nt_weight[idx];
                                    let pr = &ta_proj[slot * d..(slot + 1) * d];
                                    if tv == 1.0 {
                                        vec_add_inplace(hr, pr);
                                    } else {
                                        for (hv, &pv) in hr.iter_mut().zip(pr.iter()) {
                                            *hv += tv * pv;
                                        }
                                    }
                                }
                            }
                        });
                });
            }

            // 2b. Lock-free dst-sorted CSR FactorizedEdgeGATv2 (ZERO [E, d] allocation).
            if e_cnt > 0 {
                self.pool.install(|| {
                    h.par_chunks(KTILE * d)
                        .zip(h_n_buf.par_chunks_mut(KTILE * d))
                        .zip(eg_qkv.par_chunks_mut(KTILE * 3 * d))
                        .for_each(|((h_blk, hn_blk), qkv_blk)| {
                            let m = h_blk.len() / d;
                            layer_norm_rows(h_blk, &b.eg_norm_w, &b.eg_norm_b, hn_blk, m, d);
                            gemm.gemm_nt(hn_blk, &b.eg_qkv_w, qkv_blk, m, 3 * d, d);
                        });

                    #[cfg(feature = "fp16_ecsr")]
                    if inp.fp16_ecsr {
                        eg_qkv_f16
                            .par_chunks_mut(KTILE * 3 * d)
                            .zip(eg_qkv.par_chunks(KTILE * 3 * d))
                            .for_each(|(d16, s32)| {
                                for (o, &v) in d16.iter_mut().zip(s32.iter()) {
                                    *o = half::f16::from_f32(v);
                                }
                            });
                    }

                    eg_msg
                        .par_chunks_mut(KTILE * d)
                        .enumerate()
                        .for_each(|(ti, msg_blk)| {
                            let base = ti * KTILE;
                            let m = msg_blk.len() / d;
                            let mut logits = Vec::new();
                            let mut weights = Vec::new();
                            let mut mx = [f32::NEG_INFINITY; MAX_HEADS];
                            let mut inv_den = [0.0f32; MAX_HEADS];
                            let mut ee = vec![0.0f32; dh];

                            for r in 0..m {
                                let dst = base + r;
                                let msg_dst = &mut msg_blk[r * d..(r + 1) * d];
                                msg_dst.fill(0.0);
                                let e0 = row_ptr[dst];
                                let e1 = row_ptr[dst + 1];
                                let deg = e1 - e0;
                                if deg == 0 {
                                    continue;
                                }
                                let lw_need = deg * hh;
                                if logits.len() < lw_need {
                                    logits.resize(lw_need, 0.0f32);
                                    weights.resize(lw_need, 0.0f32);
                                }
                                for mv in &mut mx[..hh] {
                                    *mv = f32::NEG_INFINITY;
                                }

                                #[cfg(feature = "fp16_ecsr")]
                                let used_fp16 = if inp.fp16_ecsr {
                                    let qd16 = &eg_qkv_f16[dst * 3 * d..dst * 3 * d + d];
                                    for p in 0..deg {
                                        let ei = e0 + p;
                                        let src = csr_src[ei];
                                        let rel = csr_type[ei];
                                        let ks16 =
                                            &eg_qkv_f16[src * 3 * d + d..src * 3 * d + 2 * d];
                                        let re = &b.eg_rel_plus_eb[rel * d..(rel + 1) * d];
                                        let ea = &csr_attr[ei * n_ef..(ei + 1) * n_ef];
                                        for h_i in 0..hh {
                                            let off = h_i * dh;
                                            let av = &b.eg_attn_vec[off..off + dh];
                                            ee.copy_from_slice(&re[off..off + dh]);
                                            for (k, &eak) in ea.iter().enumerate() {
                                                let wt_row =
                                                    &b.eg_e_w_t[k * d + off..k * d + off + dh];
                                                for (ev, &wv) in ee.iter_mut().zip(wt_row.iter()) {
                                                    *ev += eak * wv;
                                                }
                                            }
                                            let mut lgt = 0.0f32;
                                            for j in 0..dh {
                                                let z = qd16[off + j].to_f32()
                                                    + ks16[off + j].to_f32()
                                                    + ee[j];
                                                lgt += leaky_relu_02(z) * av[j];
                                            }
                                            logits[p * hh + h_i] = lgt;
                                            if lgt > mx[h_i] {
                                                mx[h_i] = lgt;
                                            }
                                        }
                                    }
                                    true
                                } else {
                                    false
                                };
                                #[cfg(not(feature = "fp16_ecsr"))]
                                let used_fp16 = false;

                                if !used_fp16 {
                                    let qd = &eg_qkv[dst * 3 * d..dst * 3 * d + d];
                                    for p in 0..deg {
                                        let ei = e0 + p;
                                        let src = csr_src[ei];
                                        let rel = csr_type[ei];
                                        let ks = &eg_qkv[src * 3 * d + d..src * 3 * d + 2 * d];
                                        let re = &b.eg_rel_plus_eb[rel * d..(rel + 1) * d];
                                        let ea = &csr_attr[ei * n_ef..(ei + 1) * n_ef];
                                        for h_i in 0..hh {
                                            let off = h_i * dh;
                                            let av = &b.eg_attn_vec[off..off + dh];
                                            ee.copy_from_slice(&re[off..off + dh]);
                                            for (k, &eak) in ea.iter().enumerate() {
                                                let wt_row =
                                                    &b.eg_e_w_t[k * d + off..k * d + off + dh];
                                                for (ev, &wv) in ee.iter_mut().zip(wt_row.iter()) {
                                                    *ev += eak * wv;
                                                }
                                            }
                                            let mut lgt = 0.0f32;
                                            for j in 0..dh {
                                                let z = qd[off + j] + ks[off + j] + ee[j];
                                                lgt += leaky_relu_02(z) * av[j];
                                            }
                                            logits[p * hh + h_i] = lgt;
                                            if lgt > mx[h_i] {
                                                mx[h_i] = lgt;
                                            }
                                        }
                                    }
                                }

                                for dv in &mut inv_den[..hh] {
                                    *dv = 0.0f32;
                                }
                                for p in 0..deg {
                                    for h_i in 0..hh {
                                        let ew = fast_expf(clamp_nan_safe(
                                            logits[p * hh + h_i] - mx[h_i],
                                            -30.0,
                                            20.0,
                                        ));
                                        weights[p * hh + h_i] = ew;
                                        inv_den[h_i] += ew;
                                    }
                                }
                                for dv in &mut inv_den[..hh] {
                                    *dv = 1.0 / (*dv + 1e-6);
                                }

                                #[cfg(feature = "fp16_ecsr")]
                                if used_fp16 {
                                    for p in 0..deg {
                                        let src = csr_src[e0 + p];
                                        let vs16 =
                                            &eg_qkv_f16[src * 3 * d + 2 * d..(src + 1) * 3 * d];
                                        for h_i in 0..hh {
                                            let alpha = weights[p * hh + h_i] * inv_den[h_i];
                                            let off = h_i * dh;
                                            for (md, &vv) in msg_dst[off..off + dh]
                                                .iter_mut()
                                                .zip(vs16[off..off + dh].iter())
                                            {
                                                *md += alpha * vv.to_f32();
                                            }
                                        }
                                    }
                                    continue;
                                }

                                for p in 0..deg {
                                    let src = csr_src[e0 + p];
                                    let vs = &eg_qkv[src * 3 * d + 2 * d..(src + 1) * 3 * d];
                                    for h_i in 0..hh {
                                        let alpha = weights[p * hh + h_i] * inv_den[h_i];
                                        let off = h_i * dh;
                                        for (md, &vv) in msg_dst[off..off + dh]
                                            .iter_mut()
                                            .zip(vs[off..off + dh].iter())
                                        {
                                            *md += alpha * vv;
                                        }
                                    }
                                }
                            }
                        });

                    h.par_chunks_mut(KTILE * d)
                        .zip(eg_msg.par_chunks(KTILE * d))
                        .for_each_init(
                            || vec![0.0f32; KTILE * d],
                            |out_blk, (h_blk, msg_blk)| {
                                let m = h_blk.len() / d;
                                gemm.gemm_nt(msg_blk, &b.eg_o_w, &mut out_blk[..m * d], m, d, d);
                                vec_add_inplace(h_blk, &out_blk[..m * d]);
                            },
                        );
                });
            }

            // 2c. Tiled SwiGLUFFN.
            self.pool.install(|| {
                h.par_chunks_mut(KTILE * d).for_each_init(
                    || {
                        (
                            vec![0.0f32; KTILE * d],
                            vec![0.0f32; KTILE * 2 * ff],
                            vec![0.0f32; KTILE * d],
                        )
                    },
                    |(hn, gu, ff_out), h_blk| {
                        let m = h_blk.len() / d;
                        layer_norm_rows(
                            h_blk,
                            &b.ffn_norm_w,
                            &b.ffn_norm_b,
                            &mut hn[..m * d],
                            m,
                            d,
                        );
                        gemm.gemm_nt(
                            &hn[..m * d],
                            &b.ffn_gu_w,
                            &mut gu[..m * 2 * ff],
                            m,
                            2 * ff,
                            d,
                        );
                        for row in gu[..m * 2 * ff].chunks_exact_mut(2 * ff) {
                            let (gate, up) = row.split_at_mut(ff);
                            vec_swiglu_inplace(gate, up);
                        }
                        gemm.gemm_nt_strided(
                            &gu[..m * 2 * ff],
                            2 * ff,
                            &b.ffn_down_w,
                            ff,
                            &mut ff_out[..m * d],
                            d,
                            m,
                            d,
                            ff,
                        );
                        vec_add_inplace(h_blk, &ff_out[..m * d]);
                    },
                );
            });
        }

        // 3. Tiled final norm + FiLM + Heads.
        let mut w0_out = vec![0.0f32; n];
        let mut w_mix_out = vec![0.0f32; n * mm];
        let mut mu_out = vec![0.0f32; n * mm];
        let mut sigma_out = vec![0.0f32; n * mm];
        let mut p_cancel_out = vec![0.0f32; n];
        let mut factors_out = vec![0.0f32; n * fd];

        self.pool.install(|| {
            let h_tiles: Vec<&[f32]> = h.chunks(KTILE * d).collect();
            let w0_tiles: Vec<&mut [f32]> = w0_out.chunks_mut(KTILE).collect();
            let wm_tiles: Vec<&mut [f32]> = w_mix_out.chunks_mut(KTILE * mm).collect();
            let mu_tiles: Vec<&mut [f32]> = mu_out.chunks_mut(KTILE * mm).collect();
            let sg_tiles: Vec<&mut [f32]> = sigma_out.chunks_mut(KTILE * mm).collect();
            let pc_tiles: Vec<&mut [f32]> = p_cancel_out.chunks_mut(KTILE).collect();
            let fc_tiles: Vec<&mut [f32]> = factors_out.chunks_mut(KTILE * fd).collect();

            (0..h_tiles.len())
                .into_par_iter()
                .zip(h_tiles.into_par_iter())
                .zip(w0_tiles.into_par_iter())
                .zip(wm_tiles.into_par_iter())
                .zip(mu_tiles.into_par_iter())
                .zip(sg_tiles.into_par_iter())
                .zip(pc_tiles.into_par_iter())
                .zip(fc_tiles.into_par_iter())
                .for_each(
                    |(((((((ti, h_blk), w0_t), wm_t), mu_t), sg_t), pc_t), fc_t)| {
                        let base = ti * KTILE;
                        let m = h_blk.len() / d;
                        let mut hn = vec![0.0f32; m * d];
                        layer_norm_rows(h_blk, &w.norm_out_w, &w.norm_out_b, &mut hn, m, d);

                        let mut fi_in = [0.0f32; 9];
                        let mut fi_hid = [0.0f32; 16];
                        for r in 0..m {
                            let i = base + r;
                            let fid = inp.feed_id[i].clamp(0, s.n_feeds as i64 - 1) as usize;
                            fi_in[..8].copy_from_slice(&w.film_emb[fid * 8..(fid + 1) * 8]);
                            fi_in[8] = inp.floor_bias[i];
                            for (o, hid_v) in fi_hid.iter_mut().enumerate() {
                                let mut acc = w.film0_b[o];
                                let fw = &w.film0_w[o * 9..(o + 1) * 9];
                                for (&wv, &iv) in fw.iter().zip(fi_in.iter()) {
                                    acc += wv * iv;
                                }
                                *hid_v = fast_silu(acc);
                            }
                            let hr = &mut hn[r * d..(r + 1) * d];
                            for (j, hv) in hr.iter_mut().enumerate() {
                                let mut gam = w.film2_b[j];
                                let mut bet = w.film2_b[d + j];
                                let gw = &w.film2_w[j * 16..(j + 1) * 16];
                                let bw = &w.film2_w[(d + j) * 16..(d + j + 1) * 16];
                                for k in 0..16 {
                                    gam += gw[k] * fi_hid[k];
                                    bet += bw[k] * fi_hid[k];
                                }
                                *hv = (1.0 + gam) * *hv + bet;
                            }
                        }

                        let mut dz = vec![0.0f32; m * d];
                        gemm.gemm_nt(&hn, &w.delay_w, &mut dz, m, d, d);
                        vec_add_bias_rows(&mut dz, m, d, &w.delay_b);
                        vec_silu_inplace(&mut dz);

                        let moln_out = 1 + 3 * mm;
                        let mut mr = vec![0.0f32; m * moln_out];
                        gemm.gemm_nt(&dz, &w.moln_w, &mut mr, m, moln_out, d);
                        vec_add_bias_rows(&mut mr, m, moln_out, &w.moln_b);

                        let mut fz = vec![0.0f32; m * d];
                        gemm.gemm_nt(&hn, &w.fac0_w, &mut fz, m, d, d);
                        vec_add_bias_rows(&mut fz, m, d, &w.fac0_b);
                        vec_silu_inplace(&mut fz);

                        let mut fr = vec![0.0f32; m * fd];
                        gemm.gemm_nt(&fz, &w.fac2_w, &mut fr, m, fd, d);
                        vec_add_bias_rows(&mut fr, m, fd, &w.fac2_b);

                        for r in 0..m {
                            let mr_r = &mr[r * moln_out..(r + 1) * moln_out];
                            let w0 = fast_sigmoid(mr_r[0]);
                            w0_t[r] = w0;
                            let mut mx = f32::NEG_INFINITY;
                            for k in 0..mm {
                                if mr_r[1 + k] > mx || mx == f32::NEG_INFINITY {
                                    mx = mr_r[1 + k];
                                }
                            }
                            let mut sum = 0.0f32;
                            for k in 0..mm {
                                let ev = fast_expf(mr_r[1 + k] - mx);
                                wm_t[r * mm + k] = ev;
                                sum += ev;
                            }
                            let scale_w = (1.0 - w0) / sum;
                            for k in 0..mm {
                                wm_t[r * mm + k] *= scale_w;
                                mu_t[r * mm + k] = clamp_nan_safe(mr_r[1 + mm + k], -3.0, 7.0);
                                let sp = fast_softplus(mr_r[1 + 2 * mm + k]);
                                sg_t[r * mm + k] =
                                    clamp_nan_safe(sp + s.sigma_min, s.sigma_min, 1.5);
                            }

                            let zr = &dz[r * d..(r + 1) * d];
                            let mut zi = w.can_intr_b[0];
                            let mut zf = w.can_feed_b[0];
                            let mut zg = w.can_gate_b[0];
                            for (j, &zv) in zr.iter().enumerate().take(d) {
                                zi += w.can_intr_w[j] * zv;
                                zf += w.can_feed_w[j] * zv;
                                zg += w.can_gate_w[j] * zv;
                            }
                            pc_t[r] = fast_sigmoid(zi + fast_sigmoid(zg) * zf);

                            let fr_r = &fr[r * fd..(r + 1) * fd];
                            let mut n2 = 1e-8f32;
                            for &v in fr_r {
                                n2 += v * v;
                            }
                            if n2.is_finite() {
                                let denom = clamp_nan_safe(n2.sqrt(), s.max_factor_norm, f32::MAX);
                                let sc = s.max_factor_norm / denom;
                                for j in 0..fd {
                                    fc_t[r * fd + j] = fr_r[j] * sc;
                                }
                            } else if n2.is_nan() {
                                for j in 0..fd {
                                    fc_t[r * fd + j] = f32::NAN;
                                }
                            } else {
                                let max_abs = fr_r.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                                if max_abs.is_finite() && max_abs > 0.0 {
                                    let inv = 1.0 / max_abs;
                                    let mut scaled_n2 = 0.0f32;
                                    for &v in fr_r {
                                        let sv = v * inv;
                                        scaled_n2 += sv * sv;
                                    }
                                    let sc = (s.max_factor_norm / max_abs) / scaled_n2.sqrt();
                                    for j in 0..fd {
                                        fc_t[r * fd + j] = fr_r[j] * sc;
                                    }
                                } else {
                                    for j in 0..fd {
                                        fc_t[r * fd + j] = 0.0;
                                    }
                                }
                            }
                        }
                    },
                );
        });

        Ok(RtrmOutputs {
            w0: w0_out,
            w_mix: w_mix_out,
            mu: mu_out,
            sigma: sigma_out,
            p_cancel: p_cancel_out,
            factors: factors_out,
            factor_dim: fd,
            nu,
        })
    }
}

fn validate_inputs(s: &crate::container::ModelSpec, inp: &RtrmInputs<'_>) -> Result<()> {
    let n = inp.n_nodes;
    let e = inp.n_edges;
    let t = inp.n_trips;
    let slen = inp.trip_len;
    let x_num_need = n
        .checked_mul(s.n_num_features)
        .ok_or(MlError::Overflow("n_nodes * n_num_features"))?;
    let x_mask_need = n
        .checked_mul(s.n_mask_features)
        .ok_or(MlError::Overflow("n_nodes * n_mask_features"))?;
    let x_cat_need = n.checked_mul(3).ok_or(MlError::Overflow("n_nodes * 3"))?;
    let trip_need = t
        .checked_mul(slen)
        .ok_or(MlError::Overflow("n_trips * trip_len"))?;
    let edge_attr_need = e
        .checked_mul(s.n_edge_features)
        .ok_or(MlError::Overflow("n_edges * n_edge_features"))?;
    if inp.x_num.len() != x_num_need {
        return Err(MlError::Input("x_num length mismatch".into()));
    }
    if inp.x_mask.len() != x_mask_need {
        return Err(MlError::Input("x_mask length mismatch".into()));
    }
    if inp.x_cat.len() != x_cat_need {
        return Err(MlError::Input("x_cat length mismatch".into()));
    }
    if inp.feed_id.len() != n || inp.floor_bias.len() != n {
        return Err(MlError::Input("feed_id/floor_bias length mismatch".into()));
    }
    if s.use_prior {
        let prior_need = n
            .checked_mul(s.prior_in_dim)
            .ok_or(MlError::Overflow("n_nodes * prior_in_dim"))?;
        match inp.prior_vec {
            Some(pv) if pv.len() == prior_need => {}
            _ => return Err(MlError::Input("prior_vec missing or wrong length".into())),
        }
    } else if let Some(pv) = inp.prior_vec {
        let prior_need = n
            .checked_mul(s.prior_in_dim)
            .ok_or(MlError::Overflow("n_nodes * prior_in_dim"))?;
        if pv.len() != prior_need {
            return Err(MlError::Input("prior_vec wrong length".into()));
        }
    }
    if inp.trip_node_idx.len() != trip_need || inp.trip_valid.len() != trip_need {
        return Err(MlError::Input(
            "trip_node_idx/trip_valid length mismatch".into(),
        ));
    }
    if inp.edge_src.len() != e
        || inp.edge_dst.len() != e
        || inp.edge_type.len() != e
        || inp.edge_attr.len() != edge_attr_need
    {
        return Err(MlError::Input("edge array length mismatch".into()));
    }
    let n_i64 = i64::try_from(n).map_err(|_| MlError::Overflow("n_nodes as i64"))?;
    for (&src, &dst) in inp.edge_src.iter().zip(inp.edge_dst.iter()) {
        if src < 0 || src >= n_i64 || dst < 0 || dst >= n_i64 {
            return Err(MlError::Input("edge_src/edge_dst out of bounds".into()));
        }
    }
    for &ni in inp.trip_node_idx {
        if ni < 0 || ni >= n_i64 {
            return Err(MlError::Input("trip_node_idx out of bounds".into()));
        }
    }
    Ok(())
}

type DstCsr = (Vec<usize>, Vec<usize>, Vec<usize>, Vec<f32>);

fn build_dst_csr(
    n: usize,
    e: usize,
    n_ef: usize,
    n_rel: usize,
    inp: &RtrmInputs<'_>,
) -> Result<DstCsr> {
    let mut row_ptr = vec![0usize; n + 1];
    for i in 0..e {
        let src = inp.edge_src[i];
        let dst = inp.edge_dst[i];
        if src < 0 || src >= n as i64 || dst < 0 || dst >= n as i64 {
            return Err(MlError::Input("edge_src/edge_dst out of bounds".into()));
        }
        row_ptr[dst as usize + 1] += 1;
    }
    for i in 0..n {
        row_ptr[i + 1] += row_ptr[i];
    }
    let mut cursor = row_ptr.clone();
    let mut csr_src = vec![0usize; e];
    let mut csr_type = vec![0usize; e];
    let mut csr_attr = vec![0.0f32; e * n_ef];
    for i in 0..e {
        let dst = inp.edge_dst[i] as usize;
        let pos = cursor[dst];
        cursor[dst] += 1;
        csr_src[pos] = inp.edge_src[i] as usize;
        csr_type[pos] = inp.edge_type[i].clamp(0, n_rel as i64 - 1) as usize;
        csr_attr[pos * n_ef..(pos + 1) * n_ef]
            .copy_from_slice(&inp.edge_attr[i * n_ef..(i + 1) * n_ef]);
    }
    Ok((row_ptr, csr_src, csr_type, csr_attr))
}

fn build_node_trip_csr(
    n: usize,
    t: usize,
    s_len: usize,
    inp: &RtrmInputs<'_>,
) -> Result<(Vec<usize>, Vec<usize>, Vec<f32>)> {
    let mut ptr = vec![0usize; n + 1];
    let total = t * s_len;
    for idx in 0..total {
        let ni = inp.trip_node_idx[idx];
        if ni < 0 || ni >= n as i64 {
            return Err(MlError::Input("trip_node_idx out of bounds".into()));
        }
        if inp.trip_valid[idx] > 0.0 {
            ptr[ni as usize + 1] += 1;
        }
    }
    for i in 0..n {
        ptr[i + 1] += ptr[i];
    }
    let m = ptr[n];
    let mut cursor = ptr.clone();
    let mut slot = vec![0usize; m];
    let mut weight = vec![0.0f32; m];
    for idx in 0..total {
        let tv = inp.trip_valid[idx];
        if tv > 0.0 {
            let ni = inp.trip_node_idx[idx] as usize;
            let pos = cursor[ni];
            cursor[ni] += 1;
            slot[pos] = idx;
            weight[pos] = tv;
        }
    }
    Ok((ptr, slot, weight))
}

fn build_rope(s_len: usize, half: usize) -> (Vec<f32>, Vec<f32>) {
    let mut cos_t = vec![0.0f32; s_len * half];
    let mut sin_t = vec![0.0f32; s_len * half];
    for pos in 0..s_len {
        for k in 0..half {
            let ang = pos as f32 * 10_000.0f32.powf(-(k as f32) / half as f32);
            let (s, c) = ang.sin_cos();
            sin_t[pos * half + k] = s;
            cos_t[pos * half + k] = c;
        }
    }
    (cos_t, sin_t)
}

/// `f64` standard normal CDF via Abramowitz-Stegun 7.1.26 (~1.5e-7 max error).
#[inline]
pub fn normal_cdf_f64(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x.is_infinite() {
        return if x.is_sign_positive() { 1.0 } else { 0.0 };
    }
    0.5 * (1.0 + erf_f64(x * std::f64::consts::FRAC_1_SQRT_2))
}

#[inline]
fn erf_f64(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * ax);
    let y = 1.0
        - (((((1.061_405_429 * t - 1.453_152_027) * t) + 1.421_413_741) * t - 0.284_496_736) * t
            + 0.254_829_592)
            * t
            * (-ax * ax).exp();
    sign * y
}

/// Hurdle-MoLN `f64` expected value matching `moln_expected_value_np`.
pub fn moln_mean_f64(w_mix: &[f32], mu: &[f32], sigma: &[f32]) -> f64 {
    let b = (HURDLE_T_MAX_F64 - HURDLE_DELTA_F64).max(1e-3);
    let log_b = b.ln();
    let mut sum = 0.0f64;
    for ((&w, &m), &s) in w_mix.iter().zip(mu.iter()).zip(sigma.iter()) {
        let wf = f64::from(w);
        let mf = f64::from(m);
        let raw_sf = f64::from(s);
        let sf = if raw_sf.is_nan() {
            raw_sf
        } else {
            raw_sf.max(1e-6)
        };
        let z_max = (log_b - mf) / sf;
        let p_cens = 1.0 - normal_cdf_f64(z_max);
        let m_trunc = (mf + 0.5 * sf * sf).clamp(-40.0, 40.0).exp() * normal_cdf_f64(z_max - sf);
        let e_v = m_trunc + b * p_cens;
        sum += wf * (e_v + HURDLE_DELTA_F64);
    }
    sum
}

/// Hurdle-MoLN `f64` CDF `P(Y <= y)` with exact Dirac spike at `0.0`.
pub fn moln_cdf_f64(w0: f32, w_mix: &[f32], mu: &[f32], sigma: &[f32], y: f64) -> f64 {
    if y >= HURDLE_T_MAX_F64 {
        return 1.0;
    }
    let u0 = if y >= 0.0 { 1.0 } else { 0.0 };
    let y_t = y - HURDLE_DELTA_F64;
    let ln_cdf = if y_t <= 0.0 {
        0.0
    } else {
        let log_y = y_t.ln();
        let mut s = 0.0f64;
        for ((&w, &m), &sg) in w_mix.iter().zip(mu.iter()).zip(sigma.iter()) {
            let raw_sg = f64::from(sg);
            let sg_safe = if raw_sg.is_nan() {
                raw_sg
            } else {
                raw_sg.max(1e-6)
            };
            let z = (log_y - f64::from(m)) / sg_safe;
            s += f64::from(w) * normal_cdf_f64(z);
        }
        s
    };
    (f64::from(w0) * u0 + ln_cdf).clamp(0.0, 1.0)
}

/// Hurdle-MoLN `f64` quantile via 40-step bisection matching `moln_quantile_np`.
pub fn moln_quantile_f64(w0: f32, w_mix: &[f32], mu: &[f32], sigma: &[f32], q: f64) -> f64 {
    if q.is_nan() {
        return q;
    }
    let mut lo = HURDLE_DELTA_F64;
    let mut hi = HURDLE_T_MAX_F64;
    let qc = q.clamp(0.0, 1.0);
    for _ in 0..40 {
        let mid = 0.5 * (lo + hi);
        let cdf = moln_cdf_f64(w0, w_mix, mu, sigma, mid);
        if cdf.is_nan() {
            return cdf;
        }
        if cdf >= qc {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    0.5 * (lo + hi)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    #[test]
    fn latest_wins_trigger_coalesces_bursts() {
        let trig = LatestWinsTrigger::new();
        assert!(!trig.is_in_flight());
        let g1 = trig.request().expect("first request acquires slot");
        assert_eq!(g1, 1);
        assert!(trig.request().is_none());
        assert!(trig.request().is_none());
        assert_eq!(trig.requested_gen(), 3);
        let next = trig.complete(g1).expect("coalesced rerun expected");
        assert_eq!(next, 3);
        assert!(trig.complete(next).is_none());
        assert!(!trig.is_in_flight());
        assert_eq!(trig.completed_gen(), 3);
    }

    #[test]
    fn moln_f64_cdf_and_quantile_roundtrip() {
        let w0 = 0.35f32;
        let w_mix = [0.40f32, 0.25f32];
        let mu = [2.8f32, 3.3f32];
        let sigma = [0.25f32, 0.45f32];
        assert!(moln_cdf_f64(w0, &w_mix, &mu, &sigma, -16.0) == 0.0);
        assert!(moln_cdf_f64(w0, &w_mix, &mu, &sigma, 241.0) == 1.0);
        let q90 = moln_quantile_f64(w0, &w_mix, &mu, &sigma, 0.90);
        let c90 = moln_cdf_f64(w0, &w_mix, &mu, &sigma, q90);
        assert!((c90 - 0.90).abs() < 1e-5, "c90={c90}");
        let mean = moln_mean_f64(&w_mix, &mu, &sigma);
        assert!(mean.is_finite() && mean > HURDLE_DELTA_F64);
    }

    #[test]
    fn moln_f64_propagates_nan() {
        assert!(moln_mean_f64(&[1.0], &[1.0], &[f32::NAN]).is_nan());
        assert!(moln_cdf_f64(0.1, &[0.9], &[1.0], &[f32::NAN], 5.0).is_nan());
        assert!(moln_quantile_f64(0.1, &[0.9], &[1.0], &[0.5], f64::NAN).is_nan());
        assert!(moln_quantile_f64(0.1, &[0.9], &[1.0], &[f32::NAN], 0.5).is_nan());
    }

    #[test]
    fn validate_inputs_checks_overflow_prior_and_indices() {
        let spec = crate::container::ModelSpec {
            n_layers: 1,
            d_model: 4,
            n_heads: 2,
            d_ff: 8,
            n_num_features: 2,
            n_mask_features: 1,
            n_edge_features: 2,
            n_rel_types: 2,
            n_plr_freqs: 2,
            n_moln_components: 1,
            factor_dim: 2,
            n_cat_vocab: 2,
            n_owner_vocab: 2,
            n_tod_vocab: 2,
            n_feeds: 1,
            use_prior: false,
            prior_in_dim: 3,
            sigma_min: 0.05,
            max_factor_norm: 1.0,
        };
        let empty = RtrmInputs {
            n_nodes: usize::MAX,
            n_trips: 0,
            trip_len: 0,
            n_edges: 0,
            x_num: &[],
            x_mask: &[],
            x_cat: &[],
            trip_node_idx: &[],
            trip_valid: &[],
            edge_src: &[],
            edge_dst: &[],
            edge_type: &[],
            edge_attr: &[],
            feed_id: &[],
            floor_bias: &[],
            prior_vec: None,
            fp16_ecsr: false,
        };
        assert!(matches!(
            validate_inputs(&spec, &empty),
            Err(MlError::Overflow(_))
        ));

        let bad_prior = RtrmInputs {
            n_nodes: 2,
            x_num: &[0.0; 4],
            x_mask: &[0.0; 2],
            x_cat: &[0; 6],
            feed_id: &[0; 2],
            floor_bias: &[0.0; 2],
            prior_vec: Some(&[0.0; 1]),
            ..empty
        };
        assert!(matches!(
            validate_inputs(&spec, &bad_prior),
            Err(MlError::Input(_))
        ));

        let bad_edge = RtrmInputs {
            n_nodes: 2,
            n_edges: 1,
            x_num: &[0.0; 4],
            x_mask: &[0.0; 2],
            x_cat: &[0; 6],
            edge_src: &[0],
            edge_dst: &[5],
            edge_type: &[0],
            edge_attr: &[0.0; 2],
            feed_id: &[0; 2],
            floor_bias: &[0.0; 2],
            prior_vec: None,
            ..empty
        };
        assert!(matches!(
            validate_inputs(&spec, &bad_edge),
            Err(MlError::Input(_))
        ));

        let bad_trip = RtrmInputs {
            n_nodes: 2,
            n_trips: 1,
            trip_len: 1,
            x_num: &[0.0; 4],
            x_mask: &[0.0; 2],
            x_cat: &[0; 6],
            trip_node_idx: &[-1],
            trip_valid: &[1.0],
            feed_id: &[0; 2],
            floor_bias: &[0.0; 2],
            prior_vec: None,
            ..empty
        };
        assert!(matches!(
            validate_inputs(&spec, &bad_trip),
            Err(MlError::Input(_))
        ));
    }

    #[test]
    fn latest_wins_trigger_stress_no_lost_wakeup() {
        use std::sync::Arc;
        use std::thread;

        let trig = Arc::new(LatestWinsTrigger::new());
        let workers = Arc::new(AtomicU64::new(0));
        let mut handles = Vec::new();
        for _ in 0..4 {
            let t = Arc::clone(&trig);
            let w = Arc::clone(&workers);
            handles.push(thread::spawn(move || {
                for _ in 0..500 {
                    if let Some(mut g) = t.request() {
                        w.fetch_add(1, Ordering::Relaxed);
                        while let Some(next) = t.complete(g) {
                            g = next;
                        }
                    }
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        assert!(!trig.is_in_flight());
        assert_eq!(trig.completed_gen(), trig.requested_gen());
        assert_eq!(trig.requested_gen(), 2000);
    }

    #[test]
    fn workspace_rss_formula_matches_plan() {
        assert_eq!(activation_workspace_bytes(125_000, 128), 448_000_000);
        assert_eq!(activation_workspace_bytes(125_000, 256), 896_000_000);
        assert_eq!(activation_workspace_bytes(1_000_000, 256), 7_168_000_000);
    }
}
