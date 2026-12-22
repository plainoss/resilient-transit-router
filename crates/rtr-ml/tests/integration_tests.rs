//! Integration tests for `rtr-ml`: `.rtrm` v2 verification, tile-packing latency,
//! `t=1` vs `t=N` determinism, tiled inference, and optional real-checkpoint parity/bench.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::time::Instant;

use ed25519_dalek::{SigningKey, VerifyingKey};
use rtr_core::{FeatureField, FeatureSchema, FieldDtype, StudentNu, XMaskPolarity};
use rtr_ml::{
    ModelSpec, RtrmEngine, RtrmInputs, activation_workspace_bytes, load_rtrm_v2, pack_rtrm_v2,
    parse_signing_key, parse_verifying_key,
};

fn tiny_spec(use_prior: bool) -> ModelSpec {
    ModelSpec {
        n_layers: 2,
        d_model: 16,
        n_heads: 4,
        d_ff: 32,
        n_num_features: 6,
        n_mask_features: 3,
        n_edge_features: 6,
        n_rel_types: 4,
        n_plr_freqs: 2,
        n_moln_components: 4,
        factor_dim: 16,
        n_cat_vocab: 8,
        n_owner_vocab: 8,
        n_tod_vocab: 4,
        n_feeds: 4,
        use_prior,
        prior_in_dim: 5,
        sigma_min: 0.02,
        max_factor_norm: 0.98,
    }
}

fn build_synthetic_schema(s: &ModelSpec) -> FeatureSchema {
    let num_fields: Vec<FeatureField> = (0..s.n_num_features)
        .map(|i| FeatureField {
            name: format!("num_{i}"),
            dtype: FieldDtype::F32,
            nullable: i < s.n_mask_features,
        })
        .collect();
    let mask_fields: Vec<String> = (0..s.n_mask_features).map(|i| format!("num_{i}")).collect();
    FeatureSchema {
        schema_version: 2,
        x_mask_polarity: XMaskPolarity::OneIsPresentZeroIsMissing,
        num_fields,
        mask_fields,
        cat_fields: vec!["cat_idx".into(), "owner_idx".into(), "tod_bucket".into()],
    }
}

fn deterministic_vec(len: usize, seed: u32, scale: f32) -> Vec<f32> {
    let mut state = seed.wrapping_add(0x9E37_79B9);
    (0..len)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            let u = (state as f32) / (u32::MAX as f32);
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

fn build_model_tensors(s: &ModelSpec, seed: u32) -> Vec<(String, Vec<u64>, Vec<f32>)> {
    let d = s.d_model;
    let ff = s.d_ff;
    let nf = s.n_num_features * s.n_plr_freqs;
    let plr_dim = nf * 2;
    let enc_in = d + s.n_mask_features + 28;
    let mut out = Vec::new();
    let mut k = seed;
    let mut push = |name: &str, shape: Vec<u64>, elems: usize, scale: f32| {
        k = k.wrapping_add(17);
        out.push((name.to_string(), shape, deterministic_vec(elems, k, scale)));
    };
    push(
        "stem.freqs",
        vec![s.n_num_features as u64, s.n_plr_freqs as u64],
        nf,
        0.3,
    );
    push(
        "stem.plr_proj.weight",
        vec![d as u64, plr_dim as u64],
        d * plr_dim,
        0.1,
    );
    push("stem.plr_proj.bias", vec![d as u64], d, 0.05);
    push(
        "stem.emb_cat.weight",
        vec![s.n_cat_vocab as u64, 8],
        s.n_cat_vocab * 8,
        0.1,
    );
    push(
        "stem.emb_owner.weight",
        vec![s.n_owner_vocab as u64, 16],
        s.n_owner_vocab * 16,
        0.1,
    );
    push(
        "stem.emb_tod.weight",
        vec![s.n_tod_vocab as u64, 4],
        s.n_tod_vocab * 4,
        0.1,
    );
    push(
        "stem.out_mlp.0.weight",
        vec![d as u64, enc_in as u64],
        d * enc_in,
        0.1,
    );
    push("stem.out_mlp.0.bias", vec![d as u64], d, 0.05);
    push("stem.out_mlp.1.weight", vec![d as u64], d, 0.5);
    push("stem.out_mlp.1.bias", vec![d as u64], d, 0.05);
    push(
        "stem.out_mlp.3.weight",
        vec![d as u64, d as u64],
        d * d,
        0.1,
    );
    push("stem.out_mlp.3.bias", vec![d as u64], d, 0.05);
    if s.use_prior {
        push(
            "prior_proj.0.weight",
            vec![d as u64, s.prior_in_dim as u64],
            d * s.prior_in_dim,
            0.1,
        );
        push("prior_proj.0.bias", vec![d as u64], d, 0.05);
        push("prior_proj.1.weight", vec![d as u64], d, 0.5);
        push("prior_proj.1.bias", vec![d as u64], d, 0.05);
    }
    for i in 0..s.n_layers {
        let p = format!("blocks.{i}.");
        push(&format!("{p}trip_attn.norm.weight"), vec![d as u64], d, 0.5);
        push(&format!("{p}trip_attn.norm.bias"), vec![d as u64], d, 0.05);
        push(
            &format!("{p}trip_attn.qkv_proj.weight"),
            vec![3 * d as u64, d as u64],
            3 * d * d,
            0.1,
        );
        push(
            &format!("{p}trip_attn.o_proj.weight"),
            vec![d as u64, d as u64],
            d * d,
            0.1,
        );
        push(&format!("{p}edge_gat.attn_vec"), vec![d as u64], d, 0.1);
        push(&format!("{p}edge_gat.norm.weight"), vec![d as u64], d, 0.5);
        push(&format!("{p}edge_gat.norm.bias"), vec![d as u64], d, 0.05);
        push(
            &format!("{p}edge_gat.q_proj.weight"),
            vec![d as u64, d as u64],
            d * d,
            0.1,
        );
        push(
            &format!("{p}edge_gat.k_proj.weight"),
            vec![d as u64, d as u64],
            d * d,
            0.1,
        );
        push(
            &format!("{p}edge_gat.v_proj.weight"),
            vec![d as u64, d as u64],
            d * d,
            0.1,
        );
        push(
            &format!("{p}edge_gat.e_proj.weight"),
            vec![d as u64, s.n_edge_features as u64],
            d * s.n_edge_features,
            0.1,
        );
        push(&format!("{p}edge_gat.e_proj.bias"), vec![d as u64], d, 0.05);
        push(
            &format!("{p}edge_gat.rel_emb.weight"),
            vec![s.n_rel_types as u64, d as u64],
            s.n_rel_types * d,
            0.1,
        );
        push(
            &format!("{p}edge_gat.o_proj.weight"),
            vec![d as u64, d as u64],
            d * d,
            0.1,
        );
        push(&format!("{p}ffn.norm.weight"), vec![d as u64], d, 0.5);
        push(&format!("{p}ffn.norm.bias"), vec![d as u64], d, 0.05);
        push(
            &format!("{p}ffn.w_gate.weight"),
            vec![ff as u64, d as u64],
            ff * d,
            0.1,
        );
        push(
            &format!("{p}ffn.w_up.weight"),
            vec![ff as u64, d as u64],
            ff * d,
            0.1,
        );
        push(
            &format!("{p}ffn.w_down.weight"),
            vec![d as u64, ff as u64],
            d * ff,
            0.1,
        );
    }
    push("norm_out.weight", vec![d as u64], d, 0.5);
    push("norm_out.bias", vec![d as u64], d, 0.05);
    push(
        "film.feed_emb.weight",
        vec![s.n_feeds as u64, 8],
        s.n_feeds * 8,
        0.1,
    );
    push("film.net.0.weight", vec![16, 9], 16 * 9, 0.1);
    push("film.net.0.bias", vec![16], 16, 0.05);
    push("film.net.2.weight", vec![2 * d as u64, 16], 2 * d * 16, 0.1);
    push("film.net.2.bias", vec![2 * d as u64], 2 * d, 0.05);
    push("delay_mlp.0.weight", vec![d as u64, d as u64], d * d, 0.1);
    push("delay_mlp.0.bias", vec![d as u64], d, 0.05);
    let moln_out = 1 + 3 * s.n_moln_components;
    push(
        "moln_head.weight",
        vec![moln_out as u64, d as u64],
        moln_out * d,
        0.1,
    );
    push("moln_head.bias", vec![moln_out as u64], moln_out, 0.05);
    push("cancel_intr_head.weight", vec![d as u64], d, 0.1);
    push("cancel_intr_head.bias", vec![1], 1, 0.05);
    push("cancel_feed_head.weight", vec![d as u64], d, 0.1);
    push("cancel_feed_head.bias", vec![1], 1, 0.05);
    push("cancel_gate_head.weight", vec![d as u64], d, 0.1);
    push("cancel_gate_head.bias", vec![1], 1, 0.05);
    push("factor_head.0.weight", vec![d as u64, d as u64], d * d, 0.1);
    push("factor_head.0.bias", vec![d as u64], d, 0.05);
    push(
        "factor_head.2.weight",
        vec![s.factor_dim as u64, d as u64],
        s.factor_dim * d,
        0.1,
    );
    push(
        "factor_head.2.bias",
        vec![s.factor_dim as u64],
        s.factor_dim,
        0.05,
    );
    out.push(("raw_nu".to_string(), vec![1], vec![-1.35]));
    out
}

fn ephemeral_keys() -> (SigningKey, VerifyingKey) {
    let seed = [0x5Au8; 32];
    let sk = parse_signing_key(&seed).expect("seed");
    let vk = sk.verifying_key();
    let vk_hex = hex::encode(vk.to_bytes());
    let vk2 = parse_verifying_key(vk_hex.as_bytes()).expect("hex vk");
    assert_eq!(vk, vk2);
    (sk, vk)
}

#[test]
fn container_verifies_sig_crc_sha_schema_polarity_and_rejects_tampering() {
    let s = tiny_spec(true);
    let schema = build_synthetic_schema(&s);
    let schema_hash = schema.schema_hash_hex().expect("hash");
    let tensors = build_model_tensors(&s, 11);
    let refs: Vec<(&str, Vec<u64>, &[f32])> = tensors
        .iter()
        .map(|(n, sh, v)| (n.as_str(), sh.clone(), v.as_slice()))
        .collect();
    let (sk, vk) = ephemeral_keys();
    let bundle_bytes = pack_rtrm_v2(
        "tiny_test",
        &s,
        Some(&schema),
        &schema_hash,
        XMaskPolarity::OneIsPresentZeroIsMissing,
        StudentNu::new(8.54691).expect("nu"),
        "CC BY-SA 4.0 / ODbL v1.0",
        "unit test",
        false,
        &refs,
        &sk,
    )
    .expect("pack");

    // Valid load.
    let loaded = load_rtrm_v2(
        &bundle_bytes,
        &vk,
        Some(&schema),
        Some(XMaskPolarity::OneIsPresentZeroIsMissing),
    )
    .expect("valid load");
    assert_eq!(loaded.student_nu().get(), 8.54691);

    // Wrong polarity rejected.
    assert!(
        load_rtrm_v2(
            &bundle_bytes,
            &vk,
            Some(&schema),
            Some(XMaskPolarity::OneIsMissingZeroIsPresent),
        )
        .is_err()
    );

    // Wrong schema rejected.
    let mut bad_schema = schema.clone();
    bad_schema.schema_version = 9;
    assert!(load_rtrm_v2(&bundle_bytes, &vk, Some(&bad_schema), None).is_err());

    // Tampered payload byte rejected (signature + CRC + SHA).
    let mut tampered = bundle_bytes.clone();
    let mid = tampered.len() / 2;
    tampered[mid] ^= 0x01;
    assert!(load_rtrm_v2(&tampered, &vk, None, None).is_err());

    // Wrong verifying key rejected.
    let wrong_vk = SigningKey::from_bytes(&[0x33u8; 32]).verifying_key();
    assert!(load_rtrm_v2(&bundle_bytes, &wrong_vk, None, None).is_err());
}

#[test]
fn l3_sized_bundle_loads_and_packs_under_5ms_or_measured() {
    let s = ModelSpec {
        n_layers: 3,
        d_model: 128,
        n_heads: 8,
        d_ff: 342,
        n_num_features: 197,
        n_mask_features: 38,
        n_edge_features: 6,
        n_rel_types: 4,
        n_plr_freqs: 8,
        n_moln_components: 4,
        factor_dim: 16,
        n_cat_vocab: 8,
        n_owner_vocab: 64,
        n_tod_vocab: 8,
        n_feeds: 8,
        use_prior: true,
        prior_in_dim: 30,
        sigma_min: 0.02,
        max_factor_norm: 0.98,
    };
    let schema = build_synthetic_schema(&s);
    let schema_hash = schema.schema_hash_hex().expect("hash");
    let tensors = build_model_tensors(&s, 23);
    let refs: Vec<(&str, Vec<u64>, &[f32])> = tensors
        .iter()
        .map(|(n, sh, v)| (n.as_str(), sh.clone(), v.as_slice()))
        .collect();
    let (sk, vk) = ephemeral_keys();
    let bytes = pack_rtrm_v2(
        "s2_l3_synth",
        &s,
        Some(&schema),
        &schema_hash,
        XMaskPolarity::OneIsPresentZeroIsMissing,
        StudentNu::new(8.54691).expect("nu"),
        "CC BY-SA 4.0 / ODbL v1.0",
        "load-time test",
        false,
        &refs,
        &sk,
    )
    .expect("pack");

    // Warm once, measure best of 5 full verify+load+pack runs with real unpack/tile-pack timing.
    let _ = load_rtrm_v2(&bytes, &vk, Some(&schema), None).expect("warmup");
    let mut best_verify_ms = f64::MAX;
    let mut best_pack_ms = f64::MAX;
    let mut best_total_ms = f64::MAX;
    for _ in 0..5 {
        let (_b, t) =
            rtr_ml::container::load_rtrm_v2_timed(&bytes, &vk, Some(&schema), None).expect("load");
        best_verify_ms = best_verify_ms.min(t.verify_ms);
        best_pack_ms = best_pack_ms.min(t.pack_ms);
        best_total_ms = best_total_ms.min(t.total_ms);
    }
    eprintln!(
        "L3-sized bundle ({:.2} MB) total={best_total_ms:.2} ms (verify={best_verify_ms:.2} ms, tile-pack={best_pack_ms:.2} ms)",
        bytes.len() as f64 / 1e6
    );
    #[cfg(not(debug_assertions))]
    assert!(
        best_pack_ms < 5.0,
        "L3 tile-pack exceeded 5ms: {best_pack_ms:.2}ms"
    );
    #[cfg(debug_assertions)]
    assert!(
        best_total_ms < 5000.0,
        "debug L3 load+pack unexpectedly slow: {best_total_ms:.2}ms"
    );
}

#[test]
fn inference_determinism_t1_vs_t4_and_invariants() {
    let s = tiny_spec(true);
    let schema = build_synthetic_schema(&s);
    let schema_hash = schema.schema_hash_hex().expect("hash");
    let tensors = build_model_tensors(&s, 99);
    let refs: Vec<(&str, Vec<u64>, &[f32])> = tensors
        .iter()
        .map(|(n, sh, v)| (n.as_str(), sh.clone(), v.as_slice()))
        .collect();
    let (sk, vk) = ephemeral_keys();
    let bytes = pack_rtrm_v2(
        "det_test",
        &s,
        Some(&schema),
        &schema_hash,
        XMaskPolarity::OneIsPresentZeroIsMissing,
        StudentNu::new(8.5).expect("nu"),
        "CC BY-SA 4.0 / ODbL v1.0",
        "determinism test",
        false,
        &refs,
        &sk,
    )
    .expect("pack");

    let bundle = load_rtrm_v2(&bytes, &vk, Some(&schema), None).expect("load");
    let e1 = RtrmEngine::new(bundle.clone(), 1).expect("e1");
    let e4 = RtrmEngine::new(bundle, 4).expect("e4");

    let n = 160usize;
    let e = 480usize;
    let t = 6usize;
    let slen = 8usize;
    let x_num = deterministic_vec(n * s.n_num_features, 1, 1.0);
    let x_mask: Vec<f32> = (0..n * s.n_mask_features)
        .map(|i| if i % 5 == 0 { 0.0 } else { 1.0 })
        .collect();
    let x_cat: Vec<i64> = (0..n * 3).map(|i| (i % 4) as i64).collect();
    // Overlapping trips test deterministic node-CSR writeback.
    let mut trip_node_idx = Vec::with_capacity(t * slen);
    let mut trip_valid = vec![1.0f32; t * slen];
    for ti in 0..t {
        for p in 0..slen {
            trip_node_idx.push(((ti * 3 + p) % n) as i64);
        }
    }
    let edge_src: Vec<i64> = (0..e).map(|i| ((i * 7 + 3) % n) as i64).collect();
    let edge_dst: Vec<i64> = (0..e).map(|i| ((i * 13 + 1) % n) as i64).collect();
    let edge_type: Vec<i64> = (0..e).map(|i| (i % s.n_rel_types) as i64).collect();
    let edge_attr = deterministic_vec(e * s.n_edge_features, 77, 1.0);
    let feed_id: Vec<i64> = (0..n).map(|i| (i % s.n_feeds) as i64).collect();
    let floor_bias = vec![0.0f32; n];
    let prior_vec = deterministic_vec(n * s.prior_in_dim, 55, 0.5);

    let inp = RtrmInputs {
        n_nodes: n,
        n_trips: t,
        trip_len: slen,
        n_edges: e,
        x_num: &x_num,
        x_mask: &x_mask,
        x_cat: &x_cat,
        trip_node_idx: &trip_node_idx,
        trip_valid: &trip_valid,
        edge_src: &edge_src,
        edge_dst: &edge_dst,
        edge_type: &edge_type,
        edge_attr: &edge_attr,
        feed_id: &feed_id,
        floor_bias: &floor_bias,
        prior_vec: Some(&prior_vec),
        fp16_ecsr: false,
    };

    let o1 = e1.forward(&inp).expect("o1");
    let o4 = e4.forward(&inp).expect("o4");

    for (name, a, b) in [
        ("w0", &o1.w0, &o4.w0),
        ("w_mix", &o1.w_mix, &o4.w_mix),
        ("mu", &o1.mu, &o4.mu),
        ("sigma", &o1.sigma, &o4.sigma),
        ("p_cancel", &o1.p_cancel, &o4.p_cancel),
        ("factors", &o1.factors, &o4.factors),
    ] {
        let max_d = a
            .iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_d <= 1e-6,
            "determinism mismatch on {name}: max_d={max_d}"
        );
    }

    // Simplex & FactorVec norm invariants.
    let mm = s.n_moln_components;
    for i in 0..n {
        let wsum: f32 = o1.w0[i] + o1.w_mix[i * mm..(i + 1) * mm].iter().sum::<f32>();
        assert!((wsum - 1.0).abs() < 1e-5, "simplex violated at {i}: {wsum}");
    }
    let fvecs = o1.factor_vecs().expect("factor_dim == 16");
    assert_eq!(fvecs.len(), n);
    for fv in &fvecs {
        assert!(fv.is_finite());
        let norm = fv.0.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!(norm <= s.max_factor_norm + 1e-5, "factor norm {norm}");
    }

    // Tiled budgeted inference covers the forced tiling path.
    let tiled = e4
        .forward_budgeted(&inp, activation_workspace_bytes(64, s.d_model), 64)
        .expect("tiled");
    assert_eq!(tiled.w0.len(), n);
    assert!(e4.forward_budgeted(&inp, 1, 64).is_err());
    // Invalid slice length must return Err(MlError::Input), never panic on the tiled path.
    let mut bad_inp = RtrmInputs {
        n_nodes: n,
        n_trips: t,
        trip_len: slen,
        n_edges: e,
        x_num: &x_num[..x_num.len() - 1],
        x_mask: &x_mask,
        x_cat: &x_cat,
        trip_node_idx: &trip_node_idx,
        trip_valid: &trip_valid,
        edge_src: &edge_src,
        edge_dst: &edge_dst,
        edge_type: &edge_type,
        edge_attr: &edge_attr,
        feed_id: &feed_id,
        floor_bias: &floor_bias,
        prior_vec: Some(&prior_vec),
        fp16_ecsr: false,
    };
    assert!(e4.forward_tiled_nodes(&bad_inp, 64).is_err());
    bad_inp.x_num = &x_num;
    bad_inp.edge_attr = &edge_attr[..edge_attr.len() - 1];
    assert!(e4.forward_tiled_nodes(&bad_inp, 64).is_err());
    trip_valid[0] = 1.0;
}

/// Real-checkpoint parity & benchmark harness driven by `RTR_PARITY_DIR`
/// (created read-only from `$RTR_STAGE2_DIR` via `pipeline/rtrm_v2/verify_parity.py`).
/// Skips cleanly when `RTR_PARITY_DIR` is unset.
#[test]
#[ignore]
fn real_checkpoint_parity_and_bench() {
    let Ok(dir) = std::env::var("RTR_PARITY_DIR") else {
        eprintln!("RTR_PARITY_DIR unset; skipping real checkpoint parity/bench");
        return;
    };
    let dir = std::path::PathBuf::from(dir);
    let tag = std::env::var("RTR_PARITY_TAG").unwrap_or_else(|_| "s2_l3_lgb_prior".into());
    let mode = std::env::var("RTR_PARITY_MODE").unwrap_or_else(|_| "bench".into());

    let bundle_bytes = std::fs::read(dir.join(format!("{tag}.rtrm"))).expect("read .rtrm");
    let pub_bytes = std::fs::read(dir.join("ephemeral.pub")).expect("read .pub");
    let vk = parse_verifying_key(&pub_bytes).expect("vk");

    let t_load = Instant::now();
    let bundle = load_rtrm_v2(&bundle_bytes, &vk, None, None).expect("load real bundle");
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
    eprintln!(
        "[{tag}] load+verify+pack = {load_ms:.2} ms ({:.2} MB)",
        bundle_bytes.len() as f64 / 1e6
    );

    let in_bytes = std::fs::read(dir.join(format!("{tag}_in.bin"))).expect("read input bin");
    let mut off = 0usize;
    let take_i32 = |buf: &[u8], off: &mut usize| -> i32 {
        let v = i32::from_le_bytes(buf[*off..*off + 4].try_into().unwrap());
        *off += 4;
        v
    };
    let n = take_i32(&in_bytes, &mut off) as usize;
    let t = take_i32(&in_bytes, &mut off) as usize;
    let slen = take_i32(&in_bytes, &mut off) as usize;
    let e = take_i32(&in_bytes, &mut off) as usize;
    let take_f32 = |buf: &[u8], off: &mut usize, count: usize| -> Vec<f32> {
        let end = *off + count * 4;
        let out: Vec<f32> = buf[*off..end]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        *off = end;
        out
    };
    let take_i64 = |buf: &[u8], off: &mut usize, count: usize| -> Vec<i64> {
        let end = *off + count * 8;
        let out: Vec<i64> = buf[*off..end]
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        *off = end;
        out
    };

    let s = bundle.weights.spec.clone();
    let x_num = take_f32(&in_bytes, &mut off, n * s.n_num_features);
    let x_mask = take_f32(&in_bytes, &mut off, n * s.n_mask_features);
    let x_cat = take_i64(&in_bytes, &mut off, n * 3);
    let trip_node_idx = take_i64(&in_bytes, &mut off, t * slen);
    let trip_valid = take_f32(&in_bytes, &mut off, t * slen);
    let edge_src = take_i64(&in_bytes, &mut off, e);
    let edge_dst = take_i64(&in_bytes, &mut off, e);
    let edge_type = take_i64(&in_bytes, &mut off, e);
    let edge_attr = take_f32(&in_bytes, &mut off, e * s.n_edge_features);
    let feed_id = take_i64(&in_bytes, &mut off, n);
    let floor_bias = take_f32(&in_bytes, &mut off, n);
    let prior_vec = if s.use_prior {
        Some(take_f32(&in_bytes, &mut off, n * s.prior_in_dim))
    } else {
        None
    };

    let inp = RtrmInputs {
        n_nodes: n,
        n_trips: t,
        trip_len: slen,
        n_edges: e,
        x_num: &x_num,
        x_mask: &x_mask,
        x_cat: &x_cat,
        trip_node_idx: &trip_node_idx,
        trip_valid: &trip_valid,
        edge_src: &edge_src,
        edge_dst: &edge_dst,
        edge_type: &edge_type,
        edge_attr: &edge_attr,
        feed_id: &feed_id,
        floor_bias: &floor_bias,
        prior_vec: prior_vec.as_deref(),
        fp16_ecsr: false,
    };

    let nt = RtrmEngine::recommended_threads();
    let eng = RtrmEngine::new(bundle.clone(), nt).expect("engine");
    let _warm = eng.forward(&inp).expect("warmup");
    let mut times = Vec::new();
    let n_runs = if mode == "parity" { 1 } else { 5 };
    let mut out = _warm;
    for _ in 0..n_runs {
        let t0 = Instant::now();
        out = eng.forward(&inp).expect("forward");
        times.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    times.sort_by(|a, b| a.total_cmp(b));
    let med = times[times.len() / 2];
    eprintln!(
        "[{tag}] N={n} E={e} t={nt} median={med:.2} ms min={:.2} ms",
        times[0]
    );

    let ref_path = dir.join(format!("{tag}_ref.bin"));
    if ref_path.exists() {
        let ref_bytes = std::fs::read(&ref_path).expect("read ref");
        let mut roff = 0usize;
        let mm = s.n_moln_components;
        let fd = s.factor_dim;
        let ref_w0 = take_f32(&ref_bytes, &mut roff, n);
        let ref_wm = take_f32(&ref_bytes, &mut roff, n * mm);
        let ref_mu = take_f32(&ref_bytes, &mut roff, n * mm);
        let ref_sg = take_f32(&ref_bytes, &mut roff, n * mm);
        let ref_pc = take_f32(&ref_bytes, &mut roff, n);
        let ref_fc = take_f32(&ref_bytes, &mut roff, n * fd);
        let ref_nu = take_f32(&ref_bytes, &mut roff, 1);

        let stats = |name: &str, a: &[f32], b: &[f32]| {
            let mut diffs: Vec<f32> = a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).collect();
            diffs.sort_by(|x, y| x.total_cmp(y));
            let max_abs = *diffs.last().unwrap_or(&0.0);
            let p99 = diffs[(diffs.len() * 99) / 100];
            eprintln!("  parity {name:10} max_abs={max_abs:.3e} p99={p99:.3e}");
            assert!(max_abs < 1e-4, "{name} max_abs={max_abs} >= 1e-4");
            assert!(p99 <= 1e-5, "{name} p99={p99} > 1e-5");
        };
        stats("w0", &out.w0, &ref_w0);
        stats("w_mix", &out.w_mix, &ref_wm);
        stats("mu", &out.mu, &ref_mu);
        stats("sigma", &out.sigma, &ref_sg);
        stats("p_cancel", &out.p_cancel, &ref_pc);
        stats("factors", &out.factors, &ref_fc);
        stats("nu", &[out.nu], &ref_nu);
    }

    if mode == "det" {
        let e1 = RtrmEngine::new(bundle, 1).expect("e1");
        let o1 = e1.forward(&inp).expect("o1");
        for (name, a, b) in [
            ("w0", &o1.w0, &out.w0),
            ("w_mix", &o1.w_mix, &out.w_mix),
            ("mu", &o1.mu, &out.mu),
            ("sigma", &o1.sigma, &out.sigma),
            ("p_cancel", &o1.p_cancel, &out.p_cancel),
            ("factors", &o1.factors, &out.factors),
        ] {
            let max_d = a
                .iter()
                .zip(b.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            eprintln!("  det t=1 vs t={nt} {name:10} max_abs={max_d:.3e}");
            assert!(max_d <= 1e-6, "det mismatch {name}: {max_d}");
        }
    }
}
