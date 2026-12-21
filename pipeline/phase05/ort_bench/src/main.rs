use std::env;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::TensorRef;
use serde::Serialize;

#[repr(C)]
struct Rusage {
    ru_utime: [i64; 2],
    ru_stime: [i64; 2],
    ru_maxrss: i64, // bytes on macOS
    _rest: [i64; 13],
}

extern "C" {
    fn getrusage(who: i32, usage: *mut Rusage) -> i32;
}

fn peak_rss_mb() -> f64 {
    let mut ru = std::mem::MaybeUninit::<Rusage>::zeroed();
    let rc = unsafe { getrusage(0, ru.as_mut_ptr()) };
    if rc != 0 {
        return 0.0;
    }
    let ru = unsafe { ru.assume_init() };
    (ru.ru_maxrss as f64) / (1024.0 * 1024.0)
}

/// Deterministic xorshift64* PRNG (no extra crate dependency).
struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn next_f32(&mut self) -> f32 {
        // [-1, 1] uniform
        let u = (self.next_u64() >> 40) as f32 / ((1u64 << 24) as f32);
        u * 2.0 - 1.0
    }
    fn next_range(&mut self, n: usize) -> i64 {
        (self.next_u64() as usize % n) as i64
    }
}

#[derive(Serialize)]
struct SizeBench {
    n_nodes: usize,
    n_edges: usize,
    trip_len: usize,
    measured: bool,
    n_iters: usize,
    p50_ms: f64,
    p95_ms: f64,
    min_ms: f64,
    peak_rss_mb: f64,
    boot_checks_ok: bool,
    all_finite: bool,
    simplex_max_err: f32,
    w0_in_unit: bool,
    sigma_pos: bool,
    p_cancel_in_unit: bool,
    factor_norm_max: f32,
    note: Option<String>,
}

#[derive(Serialize)]
struct ModelBench {
    onnx_path: String,
    agg_mode: String,
    provider: String,
    threads: usize,
    load_ms: f64,
    rss_after_load_mb: f64,
    peak_rss_mb: f64,
    load_ok: bool,
    error: Option<String>,
    rows: Vec<SizeBench>,
}

#[derive(Serialize)]
struct FullReport {
    ort_dylib: String,
    ort_version_crate: String,
    models: Vec<ModelBench>,
}

struct SyntheticInputs {
    n_nodes: usize,
    n_edges: usize,
    n_trips: usize,
    trip_len: usize,
    deg_max: usize,
    x_num: Vec<f32>,
    x_mask: Vec<f32>,
    x_cat: Vec<i64>,
    trip_node_idx: Vec<i64>,
    trip_valid: Vec<f32>,
    edge_a_i64: Vec<i64>,
    edge_b_i64: Vec<i64>,
    edge_c_i64: Vec<i64>,
    edge_d_f32: Vec<f32>,
    nbr_mask_f32: Vec<f32>,
}

fn gen_inputs(n_nodes: usize, n_edges: usize, trip_len: usize, deg_max: usize, padded: bool) -> SyntheticInputs {
    let mut rng = Rng(0xDEAD_BEEF_CAFE_BABEu64 ^ (n_nodes as u64));
    let n_num = 128usize;
    let n_mask = 12usize;
    let n_edge_f = 8usize;

    let x_num: Vec<f32> = (0..n_nodes * n_num).map(|_| rng.next_f32()).collect();
    let x_mask: Vec<f32> = (0..n_nodes * n_mask).map(|_| if rng.next_f32() > -0.8 { 1.0 } else { 0.0 }).collect();
    let mut x_cat = Vec::with_capacity(n_nodes * 3);
    for _ in 0..n_nodes {
        x_cat.push(rng.next_range(8));
        x_cat.push(rng.next_range(256));
        x_cat.push(rng.next_range(8));
    }

    let n_trips = (n_nodes + trip_len - 1) / trip_len;
    let padded_total = n_trips * trip_len;
    let mut trip_node_idx = Vec::with_capacity(padded_total);
    let mut trip_valid = Vec::with_capacity(padded_total);
    for i in 0..padded_total {
        if i < n_nodes {
            trip_node_idx.push(i as i64);
            trip_valid.push(1.0);
        } else {
            trip_node_idx.push((n_nodes - 1) as i64);
            trip_valid.push(0.0);
        }
    }

    if padded {
        let m = n_nodes * deg_max;
        let edge_a_i64: Vec<i64> = (0..m).map(|_| rng.next_range(n_nodes)).collect();
        let edge_b_i64: Vec<i64> = (0..m).map(|_| rng.next_range(4)).collect();
        let edge_d_f32: Vec<f32> = (0..m * n_edge_f).map(|_| rng.next_f32()).collect();
        let mut nbr_mask_f32 = Vec::with_capacity(m);
        for _ in 0..n_nodes {
            nbr_mask_f32.push(1.0);
            for _ in 1..deg_max {
                nbr_mask_f32.push(if rng.next_f32() < 0.1 { 1.0 } else { 0.0 });
            }
        }
        SyntheticInputs {
            n_nodes,
            n_edges,
            n_trips,
            trip_len,
            deg_max,
            x_num,
            x_mask,
            x_cat,
            trip_node_idx,
            trip_valid,
            edge_a_i64,
            edge_b_i64,
            edge_c_i64: Vec::new(),
            edge_d_f32,
            nbr_mask_f32,
        }
    } else {
        let edge_a_i64: Vec<i64> = (0..n_edges).map(|_| rng.next_range(n_nodes)).collect();
        let edge_b_i64: Vec<i64> = (0..n_edges).map(|_| rng.next_range(n_nodes)).collect();
        let edge_c_i64: Vec<i64> = (0..n_edges).map(|_| rng.next_range(4)).collect();
        let edge_d_f32: Vec<f32> = (0..n_edges * n_edge_f).map(|_| rng.next_f32()).collect();
        SyntheticInputs {
            n_nodes,
            n_edges,
            n_trips,
            trip_len,
            deg_max,
            x_num,
            x_mask,
            x_cat,
            trip_node_idx,
            trip_valid,
            edge_a_i64,
            edge_b_i64,
            edge_c_i64,
            edge_d_f32,
            nbr_mask_f32: Vec::new(),
        }
    }
}

struct CheckStats {
    all_finite: bool,
    simplex_max_err: f32,
    w0_in_unit: bool,
    sigma_pos: bool,
    p_cancel_in_unit: bool,
    factor_norm_max: f32,
}

fn run_once_and_check(
    sess: &mut Session,
    inp: &SyntheticInputs,
    padded: bool,
) -> Result<CheckStats, Box<dyn std::error::Error>> {
    let t_x_num = TensorRef::from_array_view(([inp.n_nodes, 128usize], inp.x_num.as_slice()))?;
    let t_x_mask = TensorRef::from_array_view(([inp.n_nodes, 12usize], inp.x_mask.as_slice()))?;
    let t_x_cat = TensorRef::from_array_view(([inp.n_nodes, 3usize], inp.x_cat.as_slice()))?;
    let t_trip_idx = TensorRef::from_array_view(([inp.n_trips, inp.trip_len], inp.trip_node_idx.as_slice()))?;
    let t_trip_val = TensorRef::from_array_view(([inp.n_trips, inp.trip_len], inp.trip_valid.as_slice()))?;

    let outputs = if padded {
        let t_a = TensorRef::from_array_view(([inp.n_nodes, inp.deg_max], inp.edge_a_i64.as_slice()))?;
        let t_b = TensorRef::from_array_view(([inp.n_nodes, inp.deg_max], inp.edge_b_i64.as_slice()))?;
        let t_c = TensorRef::from_array_view(([inp.n_nodes, inp.deg_max, 8usize], inp.edge_d_f32.as_slice()))?;
        let t_d = TensorRef::from_array_view(([inp.n_nodes, inp.deg_max], inp.nbr_mask_f32.as_slice()))?;
        sess.run(ort::inputs![t_x_num, t_x_mask, t_x_cat, t_trip_idx, t_trip_val, t_a, t_b, t_c, t_d])?
    } else {
        let t_a = TensorRef::from_array_view(([inp.n_edges], inp.edge_a_i64.as_slice()))?;
        let t_b = TensorRef::from_array_view(([inp.n_edges], inp.edge_b_i64.as_slice()))?;
        let t_c = TensorRef::from_array_view(([inp.n_edges], inp.edge_c_i64.as_slice()))?;
        let t_d = TensorRef::from_array_view(([inp.n_edges, 8usize], inp.edge_d_f32.as_slice()))?;
        sess.run(ort::inputs![t_x_num, t_x_mask, t_x_cat, t_trip_idx, t_trip_val, t_a, t_b, t_c, t_d])?
    };

    let mut all_finite = true;
    let (_, w0) = outputs[0].try_extract_tensor::<f32>()?;
    let (_, w_mix) = outputs[1].try_extract_tensor::<f32>()?;
    let (_, mu) = outputs[2].try_extract_tensor::<f32>()?;
    let (_, sigma) = outputs[3].try_extract_tensor::<f32>()?;
    let (_, cancel_logits) = outputs[4].try_extract_tensor::<f32>()?;
    let (_, p_cancel) = outputs[5].try_extract_tensor::<f32>()?;
    let (_, factors) = outputs[6].try_extract_tensor::<f32>()?;

    for s in [w0, w_mix, mu, sigma, cancel_logits, p_cancel, factors] {
        if !s.iter().all(|v| v.is_finite()) {
            all_finite = false;
        }
    }

    let w0_in_unit = w0.iter().all(|&v| v >= 0.0 && v <= 1.0);
    let p_cancel_in_unit = p_cancel.iter().all(|&v| v >= 0.0 && v <= 1.0);
    let sigma_pos = sigma.iter().all(|&v| v > 0.0);

    let mut simplex_max_err = 0.0f32;
    for chunk in w_mix.chunks_exact(3) {
        let err = (chunk[0] + chunk[1] + chunk[2] - 1.0).abs();
        if err > simplex_max_err {
            simplex_max_err = err;
        }
    }

    let mut factor_norm_max = 0.0f32;
    for chunk in factors.chunks_exact(16) {
        let norm = chunk.iter().map(|v| v * v).sum::<f32>().sqrt();
        if norm > factor_norm_max {
            factor_norm_max = norm;
        }
    }

    Ok(CheckStats {
        all_finite,
        simplex_max_err,
        w0_in_unit,
        sigma_pos,
        p_cancel_in_unit,
        factor_norm_max,
    })
}

fn bench_model(onnx_path: &str, agg_mode: &str, use_coreml: bool, threads: usize, max_single_sec: f64) -> ModelBench {
    let provider = if use_coreml { "coreml+cpu" } else { "cpu" }.to_string();
    let padded = agg_mode == "padded_reducemax";
    let t0 = Instant::now();

    let builder_res = (|| -> Result<Session, Box<dyn std::error::Error>> {
        let mut b = Session::builder()?
            .with_optimization_level(GraphOptimizationLevel::Level3)?
            .with_intra_threads(threads)?
            .with_inter_threads(1)?;
        if use_coreml {
            b = b.with_execution_providers([
                ort::ep::CoreML::default().build(),
                ort::ep::CPU::default().build(),
            ])?;
        }
        Ok(b.commit_from_file(onnx_path)?)
    })();

    let mut sess = match builder_res {
        Ok(s) => s,
        Err(e) => {
            return ModelBench {
                onnx_path: onnx_path.to_string(),
                agg_mode: agg_mode.to_string(),
                provider,
                threads,
                load_ms: t0.elapsed().as_secs_f64() * 1000.0,
                rss_after_load_mb: peak_rss_mb(),
                peak_rss_mb: peak_rss_mb(),
                load_ok: false,
                error: Some(e.to_string()),
                rows: Vec::new(),
            };
        }
    };

    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let rss_after_load_mb = peak_rss_mb();

    // Dynamic shape reuse check + scaling benchmarks
    let sizes: Vec<(usize, usize, usize)> = if use_coreml {
        // Test CoreML on small & medium first to verify EP execution
        vec![(128, 768, 16), (20_000, 100_000, 16)]
    } else {
        vec![
            (128, 768, 16),
            (550, 3_300, 22),
            (20_000, 100_000, 16),
            (50_000, 300_000, 16),
            (100_000, 600_000, 16),
            (250_000, 1_500_000, 16),
        ]
    };

    let mut rows = Vec::new();
    let mut skip_reason: Option<String> = None;

    for (n_nodes, n_edges, trip_len) in sizes {
        if let Some(ref reason) = skip_reason {
            rows.push(SizeBench {
                n_nodes,
                n_edges,
                trip_len,
                measured: false,
                n_iters: 0,
                p50_ms: 0.0,
                p95_ms: 0.0,
                min_ms: 0.0,
                peak_rss_mb: peak_rss_mb(),
                boot_checks_ok: false,
                all_finite: false,
                simplex_max_err: 0.0,
                w0_in_unit: false,
                sigma_pos: false,
                p_cancel_in_unit: false,
                factor_norm_max: 0.0,
                note: Some(format!("Skipped: {reason}")),
            });
            continue;
        }

        let inp = gen_inputs(n_nodes, n_edges, trip_len, 10, padded);
        let tw = Instant::now();
        let stats = match run_once_and_check(&mut sess, &inp, padded) {
            Ok(st) => st,
            Err(e) => {
                skip_reason = Some(format!("run error: {e}"));
                rows.push(SizeBench {
                    n_nodes,
                    n_edges,
                    trip_len,
                    measured: false,
                    n_iters: 0,
                    p50_ms: 0.0,
                    p95_ms: 0.0,
                    min_ms: 0.0,
                    peak_rss_mb: peak_rss_mb(),
                    boot_checks_ok: false,
                    all_finite: false,
                    simplex_max_err: 0.0,
                    w0_in_unit: false,
                    sigma_pos: false,
                    p_cancel_in_unit: false,
                    factor_norm_max: 0.0,
                    note: skip_reason.clone(),
                });
                continue;
            }
        };
        let warmup_sec = tw.elapsed().as_secs_f64();
        let boot_checks_ok = stats.all_finite
            && stats.simplex_max_err < 1e-4
            && stats.w0_in_unit
            && stats.sigma_pos
            && stats.p_cancel_in_unit
            && stats.factor_norm_max <= 0.9805;

        if warmup_sec > max_single_sec {
            let ms = warmup_sec * 1000.0;
            rows.push(SizeBench {
                n_nodes,
                n_edges,
                trip_len,
                measured: true,
                n_iters: 1,
                p50_ms: ms,
                p95_ms: ms,
                min_ms: ms,
                peak_rss_mb: peak_rss_mb(),
                boot_checks_ok,
                all_finite: stats.all_finite,
                simplex_max_err: stats.simplex_max_err,
                w0_in_unit: stats.w0_in_unit,
                sigma_pos: stats.sigma_pos,
                p_cancel_in_unit: stats.p_cancel_in_unit,
                factor_norm_max: stats.factor_norm_max,
                note: Some(format!("Exceeded {max_single_sec:.1}s cap on warmup")),
            });
            skip_reason = Some(format!("prev warmup {warmup_sec:.1}s > {max_single_sec:.1}s cap"));
            continue;
        }

        let n_iters = if warmup_sec < 1.5 { 5 } else if warmup_sec < 6.0 { 3 } else { 2 };
        let mut times = Vec::with_capacity(n_iters);
        for _ in 0..n_iters {
            let t1 = Instant::now();
            let _ = run_once_and_check(&mut sess, &inp, padded).expect("iter run failed");
            times.push(t1.elapsed().as_secs_f64() * 1000.0);
        }
        times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let p50 = times[times.len() / 2];
        let p95 = times[(times.len() - 1).min(((times.len() as f64) * 0.95) as usize)];
        let min_ms = times[0];

        eprintln!(
            "  [{provider}] {agg_mode} N={n_nodes:>7} E={n_edges:>9} S={trip_len:>2}: p50={p50:>9.2}ms p95={p95:>9.2}ms rss={:.1}MB checks={boot_checks_ok}",
            peak_rss_mb()
        );

        rows.push(SizeBench {
            n_nodes,
            n_edges,
            trip_len,
            measured: true,
            n_iters,
            p50_ms: (p50 * 100.0).round() / 100.0,
            p95_ms: (p95 * 100.0).round() / 100.0,
            min_ms: (min_ms * 100.0).round() / 100.0,
            peak_rss_mb: (peak_rss_mb() * 10.0).round() / 10.0,
            boot_checks_ok,
            all_finite: stats.all_finite,
            simplex_max_err: stats.simplex_max_err,
            w0_in_unit: stats.w0_in_unit,
            sigma_pos: stats.sigma_pos,
            p_cancel_in_unit: stats.p_cancel_in_unit,
            factor_norm_max: stats.factor_norm_max,
            note: None,
        });
    }

    ModelBench {
        onnx_path: onnx_path.to_string(),
        agg_mode: agg_mode.to_string(),
        provider,
        threads,
        load_ms: (load_ms * 100.0).round() / 100.0,
        rss_after_load_mb: (rss_after_load_mb * 10.0).round() / 10.0,
        peak_rss_mb: (peak_rss_mb() * 10.0).round() / 10.0,
        load_ok: true,
        error: None,
        rows,
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().collect();
    let mut dylib = String::new();
    let mut model_dir = PathBuf::from(".tmp/onnx_spike_models");
    let mut out_path = PathBuf::from("data/processed/phase05_spikes/rust_ort_bench.json");
    let mut threads = 8usize;
    let mut max_single_sec = 30.0f64;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--dylib" => { i += 1; dylib = args[i].clone(); }
            "--model-dir" => { i += 1; model_dir = PathBuf::from(&args[i]); }
            "--out" => { i += 1; out_path = PathBuf::from(&args[i]); }
            "--threads" => { i += 1; threads = args[i].parse()?; }
            "--max-single-sec" => { i += 1; max_single_sec = args[i].parse()?; }
            other => { return Err(format!("unknown arg: {other}").into()); }
        }
        i += 1;
    }

    if dylib.is_empty() {
        return Err("--dylib /path/to/libonnxruntime.dylib is required".into());
    }

    eprintln!("Initializing ort from dylib: {dylib}");
    let _ = ort::init_from(&dylib)?.commit();

    let targets = vec![
        ("dfstgsn_small_scatter_max_fp32_dynamo_op18.onnx", "scatter_max", false),
        ("dfstgsn_small_softcap_add_fp32_dynamo_op18.onnx", "softcap_add", false),
        ("dfstgsn_small_padded_reducemax_fp32_dynamo_op18.onnx", "padded_reducemax", false),
        ("dfstgsn_large_scatter_max_fp32_dynamo_op18.onnx", "scatter_max", false),
        ("dfstgsn_large_padded_reducemax_fp32_dynamo_op18.onnx", "padded_reducemax", false),
        // CoreML EP smoke tests (small shapes)
        ("dfstgsn_small_scatter_max_fp32_dynamo_op18.onnx", "scatter_max", true),
        ("dfstgsn_small_padded_reducemax_fp32_dynamo_op18.onnx", "padded_reducemax", true),
    ];

    let mut models = Vec::new();
    for (fname, agg_mode, use_coreml) in targets {
        let p = model_dir.join(fname);
        if !p.exists() {
            eprintln!("[SKIP] missing {}", p.display());
            continue;
        }
        eprintln!("\n=== Rust ort bench: {} (coreml={}) ===", fname, use_coreml);
        let mb = bench_model(p.to_str().unwrap(), agg_mode, use_coreml, threads, max_single_sec);
        if !mb.load_ok {
            eprintln!("  LOAD ERR: {:?}", mb.error);
        }
        models.push(mb);
    }

    let report = FullReport {
        ort_dylib: dylib,
        ort_version_crate: "2.0.0-rc.13".to_string(),
        models,
    };
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&out_path, serde_json::to_string_pretty(&report)?)?;
    eprintln!("\nSaved Rust ort benchmark to {}", out_path.display());
    Ok(())
}
