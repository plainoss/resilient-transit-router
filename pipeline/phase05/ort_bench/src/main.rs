use std::env;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use ort::session::builder::{AutoDevicePolicy, GraphOptimizationLevel};
use ort::session::Session;
use ort::value::{TensorRef, ValueType};
use serde::Serialize;

#[cfg(all(unix, target_pointer_width = "64"))]
#[repr(C)]
struct Rusage {
    ru_utime: [i64; 2],
    ru_stime: [i64; 2],
    ru_maxrss: i64, // bytes on macOS, KB on Linux
    _rest: [i64; 13],
}

#[cfg(all(unix, target_pointer_width = "64"))]
extern "C" {
    fn getrusage(who: i32, usage: *mut Rusage) -> i32;
}

fn peak_rss_mb() -> f64 {
    #[cfg(all(unix, target_pointer_width = "64"))]
    {
        let mut ru = std::mem::MaybeUninit::<Rusage>::zeroed();
        let rc = unsafe { getrusage(0, ru.as_mut_ptr()) };
        if rc != 0 {
            return 0.0;
        }
        let ru = unsafe { ru.assume_init() };
        #[cfg(target_os = "macos")]
        {
            (ru.ru_maxrss as f64) / (1024.0 * 1024.0)
        }
        #[cfg(not(target_os = "macos"))]
        {
            (ru.ru_maxrss as f64) / 1024.0
        }
    }
    #[cfg(not(all(unix, target_pointer_width = "64")))]
    {
        0.0
    }
}

#[cfg(target_os = "macos")]
#[repr(C)]
struct MachTaskBasicInfo {
    virtual_size: u64,
    resident_size: u64,
    resident_size_max: u64,
    user_time: [i32; 2],
    system_time: [i32; 2],
    policy: i32,
    suspend_count: i32,
}

#[cfg(target_os = "macos")]
extern "C" {
    fn mach_task_self() -> u32;
    fn task_info(
        target_task: u32,
        flavor: u32,
        task_info_out: *mut MachTaskBasicInfo,
        task_info_out_cnt: *mut u32,
    ) -> i32;
}

fn current_rss_mb() -> f64 {
    #[cfg(target_os = "macos")]
    {
        const MACH_TASK_BASIC_INFO: u32 = 20;
        let mut info = std::mem::MaybeUninit::<MachTaskBasicInfo>::zeroed();
        let mut count = (std::mem::size_of::<MachTaskBasicInfo>() / std::mem::size_of::<u32>()) as u32;
        let kr = unsafe { task_info(mach_task_self(), MACH_TASK_BASIC_INFO, info.as_mut_ptr(), &mut count) };
        if kr != 0 || count < 4 {
            return 0.0;
        }
        let info = unsafe { info.assume_init() };
        (info.resident_size as f64) / (1024.0 * 1024.0)
    }
    #[cfg(target_os = "linux")]
    {
        if let Ok(status) = fs::read_to_string("/proc/self/status") {
            for line in status.lines() {
                if let Some(rest) = line.strip_prefix("VmRSS:") {
                    if let Some(kb_str) = rest.split_whitespace().next() {
                        if let Ok(kb) = kb_str.parse::<f64>() {
                            return kb / 1024.0;
                        }
                    }
                }
            }
        }
        0.0
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        0.0
    }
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

#[derive(Clone, Debug, Serialize)]
struct AbiSpec {
    is_rtrm: bool,
    n_num: usize,
    n_mask: usize,
    n_cat: usize,
    n_edge_attr: usize,
    has_feed_id: bool,
    has_floor_bias: bool,
    has_student_nu: bool,
    n_mix_components: usize,
    n_factors: usize,
    input_names: Vec<String>,
    output_names: Vec<String>,
}

fn input_dim(sess: &Session, name: &str, axis: usize) -> Option<usize> {
    for inp in sess.inputs() {
        if inp.name() == name {
            if let ValueType::Tensor { shape, .. } = inp.dtype() {
                if let Some(&d) = shape.get(axis) {
                    if d > 0 {
                        return Some(d as usize);
                    }
                }
            }
        }
    }
    None
}

fn output_dim(sess: &Session, name: &str, axis: usize) -> Option<usize> {
    for out in sess.outputs() {
        if out.name() == name {
            if let ValueType::Tensor { shape, .. } = out.dtype() {
                if let Some(&d) = shape.get(axis) {
                    if d > 0 {
                        return Some(d as usize);
                    }
                }
            }
        }
    }
    None
}

fn detect_abi(sess: &Session, force_rtrm: bool) -> Result<AbiSpec, Box<dyn std::error::Error>> {
    let input_names: Vec<String> = sess.inputs().iter().map(|i| i.name().to_string()).collect();
    let output_names: Vec<String> = sess.outputs().iter().map(|o| o.name().to_string()).collect();

    let has_feed_id = input_names.iter().any(|n| n == "feed_id");
    let has_floor_bias = input_names.iter().any(|n| n == "floor_bias_indicator");
    let has_student_nu = output_names.iter().any(|n| n == "student_nu");

    if has_feed_id != has_floor_bias {
        return Err(format!(
            "incomplete RTRM ABI in model inputs {:?}: found feed_id={has_feed_id}, floor_bias_indicator={has_floor_bias}",
            input_names
        )
        .into());
    }
    let is_rtrm = force_rtrm || (has_feed_id && has_floor_bias);

    if force_rtrm && !(has_feed_id && has_floor_bias) {
        return Err(format!(
            "--rtrm-abi specified, but model inputs {:?} are missing feed_id/floor_bias_indicator",
            input_names
        )
        .into());
    }

    let n_num = input_dim(sess, "x_num", 1).unwrap_or(if is_rtrm { 136 } else { 128 });
    let n_mask = input_dim(sess, "x_mask", 1).unwrap_or(if is_rtrm { 27 } else { 12 });
    let n_cat = input_dim(sess, "x_cat", 1).unwrap_or(3);
    let n_edge_attr = input_dim(sess, "edge_attr", 1)
        .or_else(|| input_dim(sess, "nbr_attr", 2))
        .unwrap_or(if is_rtrm { 6 } else { 8 });
    let n_mix_components = output_dim(sess, "w_mix", 1).unwrap_or(if is_rtrm { 4 } else { 3 });
    let n_factors = output_dim(sess, "factors", 1).unwrap_or(16);

    Ok(AbiSpec {
        is_rtrm,
        n_num,
        n_mask,
        n_cat,
        n_edge_attr,
        has_feed_id,
        has_floor_bias,
        has_student_nu,
        n_mix_components,
        n_factors,
        input_names,
        output_names,
    })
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
    curr_rss_after_warmup_mb: f64,
    curr_rss_mb: f64,
    peak_rss_mb: f64,
    boot_checks_ok: bool,
    all_finite: bool,
    simplex_max_err: f32,
    w0_in_unit: bool,
    sigma_pos: bool,
    p_cancel_in_unit: bool,
    factor_norm_max: f32,
    student_nu: Option<f32>,
    note: Option<String>,
}

#[derive(Serialize)]
struct ModelBench {
    onnx_path: String,
    agg_mode: String,
    provider: String,
    threads: usize,
    arena_enabled: bool,
    memory_pattern_enabled: bool,
    opt_level: u8,
    abi: Option<AbiSpec>,
    load_ms: f64,
    curr_rss_after_load_mb: f64,
    rss_after_load_mb: f64,
    curr_rss_mb: f64,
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
    n_num: usize,
    n_mask: usize,
    n_cat: usize,
    n_edge_attr: usize,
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
    feed_id: Vec<i64>,
    floor_bias_indicator: Vec<f32>,
}

fn gen_inputs(
    n_nodes: usize,
    n_edges: usize,
    trip_len: usize,
    deg_max: usize,
    padded: bool,
    abi: &AbiSpec,
) -> SyntheticInputs {
    let mut rng = Rng(0xDEAD_BEEF_CAFE_BABEu64 ^ (n_nodes as u64));
    let n_num = abi.n_num;
    let n_mask = abi.n_mask;
    let n_cat = abi.n_cat;
    let n_edge_attr = abi.n_edge_attr;

    let x_num: Vec<f32> = (0..n_nodes * n_num).map(|_| rng.next_f32()).collect();
    let x_mask: Vec<f32> = (0..n_nodes * n_mask)
        .map(|_| if rng.next_f32() > -0.8 { 1.0 } else { 0.0 })
        .collect();
    let mut x_cat = Vec::with_capacity(n_nodes * n_cat);
    for _ in 0..n_nodes {
        for c in 0..n_cat {
            let card = match c {
                0 => 8,
                1 => 256,
                _ => 8,
            };
            x_cat.push(rng.next_range(card));
        }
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

    let feed_id: Vec<i64> = if abi.has_feed_id {
        (0..n_nodes).map(|_| rng.next_range(8)).collect()
    } else {
        Vec::new()
    };
    let floor_bias_indicator: Vec<f32> = if abi.has_floor_bias {
        (0..n_nodes)
            .map(|_| if rng.next_f32() > 0.0 { 1.0 } else { 0.0 })
            .collect()
    } else {
        Vec::new()
    };

    if padded {
        let m = n_nodes * deg_max;
        let edge_a_i64: Vec<i64> = (0..m).map(|_| rng.next_range(n_nodes)).collect();
        let edge_b_i64: Vec<i64> = (0..m).map(|_| rng.next_range(4)).collect();
        let edge_d_f32: Vec<f32> = (0..m * n_edge_attr).map(|_| rng.next_f32()).collect();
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
            n_num,
            n_mask,
            n_cat,
            n_edge_attr,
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
            feed_id,
            floor_bias_indicator,
        }
    } else {
        let edge_a_i64: Vec<i64> = (0..n_edges).map(|_| rng.next_range(n_nodes)).collect();
        let edge_b_i64: Vec<i64> = (0..n_edges).map(|_| rng.next_range(n_nodes)).collect();
        let edge_c_i64: Vec<i64> = (0..n_edges).map(|_| rng.next_range(4)).collect();
        let edge_d_f32: Vec<f32> = (0..n_edges * n_edge_attr).map(|_| rng.next_f32()).collect();
        SyntheticInputs {
            n_nodes,
            n_edges,
            n_trips,
            trip_len,
            deg_max,
            n_num,
            n_mask,
            n_cat,
            n_edge_attr,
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
            feed_id,
            floor_bias_indicator,
        }
    }
}

struct CheckStats {
    all_finite: bool,
    simplex_max_err: f32,
    simplex_shape_ok: bool,
    w_mix_nonneg: bool,
    w0_in_unit: bool,
    sigma_pos: bool,
    p_cancel_in_unit: bool,
    factor_norm_max: f32,
    student_nu: Option<f32>,
}

fn run_once_and_check(
    sess: &mut Session,
    inp: &SyntheticInputs,
    padded: bool,
    abi: &AbiSpec,
) -> Result<CheckStats, Box<dyn std::error::Error>> {
    let t_x_num = TensorRef::from_array_view(([inp.n_nodes, inp.n_num], inp.x_num.as_slice()))?;
    let t_x_mask = TensorRef::from_array_view(([inp.n_nodes, inp.n_mask], inp.x_mask.as_slice()))?;
    let t_x_cat = TensorRef::from_array_view(([inp.n_nodes, inp.n_cat], inp.x_cat.as_slice()))?;
    let t_trip_idx =
        TensorRef::from_array_view(([inp.n_trips, inp.trip_len], inp.trip_node_idx.as_slice()))?;
    let t_trip_val =
        TensorRef::from_array_view(([inp.n_trips, inp.trip_len], inp.trip_valid.as_slice()))?;

    let outputs = if abi.is_rtrm && padded {
        let t_nbr_src =
            TensorRef::from_array_view(([inp.n_nodes, inp.deg_max], inp.edge_a_i64.as_slice()))?;
        let t_nbr_type =
            TensorRef::from_array_view(([inp.n_nodes, inp.deg_max], inp.edge_b_i64.as_slice()))?;
        let t_nbr_attr = TensorRef::from_array_view((
            [inp.n_nodes, inp.deg_max, inp.n_edge_attr],
            inp.edge_d_f32.as_slice(),
        ))?;
        let t_nbr_mask =
            TensorRef::from_array_view(([inp.n_nodes, inp.deg_max], inp.nbr_mask_f32.as_slice()))?;
        let t_feed = TensorRef::from_array_view(([inp.n_nodes], inp.feed_id.as_slice()))?;
        let t_floor =
            TensorRef::from_array_view(([inp.n_nodes], inp.floor_bias_indicator.as_slice()))?;
        sess.run(ort::inputs![
            "x_num" => t_x_num,
            "x_mask" => t_x_mask,
            "x_cat" => t_x_cat,
            "trip_node_idx" => t_trip_idx,
            "trip_valid" => t_trip_val,
            "nbr_src" => t_nbr_src,
            "nbr_type" => t_nbr_type,
            "nbr_attr" => t_nbr_attr,
            "nbr_mask" => t_nbr_mask,
            "feed_id" => t_feed,
            "floor_bias_indicator" => t_floor,
        ])?
    } else if abi.is_rtrm {
        let t_src = TensorRef::from_array_view(([inp.n_edges], inp.edge_a_i64.as_slice()))?;
        let t_dst = TensorRef::from_array_view(([inp.n_edges], inp.edge_b_i64.as_slice()))?;
        let t_etype = TensorRef::from_array_view(([inp.n_edges], inp.edge_c_i64.as_slice()))?;
        let t_eattr =
            TensorRef::from_array_view(([inp.n_edges, inp.n_edge_attr], inp.edge_d_f32.as_slice()))?;
        let t_feed = TensorRef::from_array_view(([inp.n_nodes], inp.feed_id.as_slice()))?;
        let t_floor =
            TensorRef::from_array_view(([inp.n_nodes], inp.floor_bias_indicator.as_slice()))?;
        sess.run(ort::inputs![
            "x_num" => t_x_num,
            "x_mask" => t_x_mask,
            "x_cat" => t_x_cat,
            "trip_node_idx" => t_trip_idx,
            "trip_valid" => t_trip_val,
            "edge_src" => t_src,
            "edge_dst" => t_dst,
            "edge_type" => t_etype,
            "edge_attr" => t_eattr,
            "feed_id" => t_feed,
            "floor_bias_indicator" => t_floor,
        ])?
    } else if padded {
        let t_a =
            TensorRef::from_array_view(([inp.n_nodes, inp.deg_max], inp.edge_a_i64.as_slice()))?;
        let t_b =
            TensorRef::from_array_view(([inp.n_nodes, inp.deg_max], inp.edge_b_i64.as_slice()))?;
        let t_c = TensorRef::from_array_view((
            [inp.n_nodes, inp.deg_max, inp.n_edge_attr],
            inp.edge_d_f32.as_slice(),
        ))?;
        let t_d =
            TensorRef::from_array_view(([inp.n_nodes, inp.deg_max], inp.nbr_mask_f32.as_slice()))?;
        sess.run(ort::inputs![
            t_x_num, t_x_mask, t_x_cat, t_trip_idx, t_trip_val, t_a, t_b, t_c, t_d
        ])?
    } else {
        let t_a = TensorRef::from_array_view(([inp.n_edges], inp.edge_a_i64.as_slice()))?;
        let t_b = TensorRef::from_array_view(([inp.n_edges], inp.edge_b_i64.as_slice()))?;
        let t_c = TensorRef::from_array_view(([inp.n_edges], inp.edge_c_i64.as_slice()))?;
        let t_d =
            TensorRef::from_array_view(([inp.n_edges, inp.n_edge_attr], inp.edge_d_f32.as_slice()))?;
        sess.run(ort::inputs![
            t_x_num, t_x_mask, t_x_cat, t_trip_idx, t_trip_val, t_a, t_b, t_c, t_d
        ])?
    };

    let mut all_finite = true;
    for i in 0..outputs.len() {
        let (_, s) = outputs[i].try_extract_tensor::<f32>()?;
        if !s.iter().all(|v| v.is_finite()) {
            all_finite = false;
        }
    }

    let (_, w0) = if let Some(v) = outputs.get("w0") {
        v.try_extract_tensor::<f32>()?
    } else {
        outputs[0].try_extract_tensor::<f32>()?
    };
    let (_, w_mix) = if let Some(v) = outputs.get("w_mix") {
        v.try_extract_tensor::<f32>()?
    } else {
        outputs[1].try_extract_tensor::<f32>()?
    };
    let (_, sigma) = if let Some(v) = outputs.get("sigma") {
        v.try_extract_tensor::<f32>()?
    } else {
        outputs[3].try_extract_tensor::<f32>()?
    };
    let (_, p_cancel) = if let Some(v) = outputs.get("p_cancel") {
        v.try_extract_tensor::<f32>()?
    } else {
        outputs[5].try_extract_tensor::<f32>()?
    };
    let (_, factors) = if let Some(v) = outputs.get("factors") {
        v.try_extract_tensor::<f32>()?
    } else {
        outputs[6].try_extract_tensor::<f32>()?
    };
    let student_nu = if let Some(v) = outputs.get("student_nu") {
        let (_, nu) = v.try_extract_tensor::<f32>()?;
        nu.first().copied()
    } else {
        None
    };

    let w0_in_unit = w0.iter().all(|&v| v >= 0.0 && v <= 1.0);
    let p_cancel_in_unit = p_cancel.iter().all(|&v| v >= 0.0 && v <= 1.0);
    let sigma_pos = sigma.iter().all(|&v| v > 0.0);

    let k = abi.n_mix_components.max(1);
    let w_mix_nonneg = w_mix.iter().all(|&v| v >= -1e-6);
    let simplex_shape_ok = !w_mix.is_empty()
        && w_mix.len() % k == 0
        && (!abi.is_rtrm || w0.len() == w_mix.len() / k);
    let mut simplex_max_err = if simplex_shape_ok { 0.0f32 } else { f32::INFINITY };
    if simplex_shape_ok {
        if abi.is_rtrm {
            for (row_idx, chunk) in w_mix.chunks_exact(k).enumerate() {
                let total = w0[row_idx] + chunk.iter().sum::<f32>();
                let err = (total - 1.0).abs();
                if err > simplex_max_err {
                    simplex_max_err = err;
                }
            }
        } else {
            for chunk in w_mix.chunks_exact(k) {
                let err = (chunk.iter().sum::<f32>() - 1.0).abs();
                if err > simplex_max_err {
                    simplex_max_err = err;
                }
            }
        }
    }

    let f_dim = abi.n_factors.max(1);
    let mut factor_norm_max = 0.0f32;
    for chunk in factors.chunks_exact(f_dim) {
        let norm = chunk.iter().map(|v| v * v).sum::<f32>().sqrt();
        if norm > factor_norm_max {
            factor_norm_max = norm;
        }
    }

    Ok(CheckStats {
        all_finite,
        simplex_max_err,
        simplex_shape_ok,
        w_mix_nonneg,
        w0_in_unit,
        sigma_pos,
        p_cancel_in_unit,
        factor_norm_max,
        student_nu,
    })
}

fn round1(x: f64) -> f64 {
    (x * 10.0).round() / 10.0
}

fn round2(x: f64) -> f64 {
    (x * 100.0).round() / 100.0
}

#[allow(clippy::too_many_arguments)]
fn bench_model(
    onnx_path: &str,
    agg_mode: &str,
    use_coreml: bool,
    threads: usize,
    max_single_sec: f64,
    custom_sizes: Option<&[(usize, usize, usize)]>,
    no_arena: bool,
    opt_level_num: u8,
    force_rtrm: bool,
    iters_override: Option<usize>,
) -> ModelBench {
    let provider = if use_coreml { "coreml+cpu" } else { "cpu" }.to_string();
    let padded = agg_mode == "padded_reducemax";
    let arena_enabled = !no_arena;
    let memory_pattern_enabled = !no_arena;
    let opt_level = match opt_level_num {
        0 => GraphOptimizationLevel::Disable,
        1 => GraphOptimizationLevel::Level1,
        2 => GraphOptimizationLevel::Level2,
        // Note: in ort 2.0.0-rc.13, Level3 maps to ORT_ENABLE_LAYOUT (3),
        // while All maps to ORT_ENABLE_ALL (4), matching Python's ORT_ENABLE_ALL.
        _ => GraphOptimizationLevel::All,
    };
    let t0 = Instant::now();

    let builder_res = (|| -> Result<Session, Box<dyn std::error::Error>> {
        let mut b = Session::builder()?
            .with_optimization_level(opt_level)?
            .with_intra_threads(threads)?
            .with_inter_threads(1)?
            .with_memory_pattern(memory_pattern_enabled)?;
        if let Ok(v) = env::var("ORT_BENCH_VERBOSE") {
            let lvl = if v == "2" {
                ort::logging::LogLevel::Verbose
            } else {
                ort::logging::LogLevel::Info
            };
            b = b.with_log_level(lvl)?;
            if v == "2" {
                b = b.with_log_verbosity(1)?;
            }
        }
        if use_coreml {
            b = b.with_execution_providers([
                ort::ep::CoreML::default().build(),
                ort::ep::CPU::default()
                    .with_arena_allocator(arena_enabled)
                    .build(),
            ])?;
        } else {
            // In ort 2.0.0-rc.13 (feature api-22), SessionBuilder::new() sets
            // ep_selection_policy = MaxEfficiency (5), which silently enables
            // CoreML on macOS even when only CPU EP is passed! Explicitly reset
            // it to PreferCPU/Default so pure CPU benchmarks never invoke CoreML.
            b = b
                .with_auto_device(AutoDevicePolicy::Default)?
                .with_execution_providers([ort::ep::CPU::default()
                    .with_arena_allocator(arena_enabled)
                    .build()])?;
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
                arena_enabled,
                memory_pattern_enabled,
                opt_level: opt_level_num,
                abi: None,
                load_ms: t0.elapsed().as_secs_f64() * 1000.0,
                curr_rss_after_load_mb: round1(current_rss_mb()),
                rss_after_load_mb: round1(peak_rss_mb()),
                curr_rss_mb: round1(current_rss_mb()),
                peak_rss_mb: round1(peak_rss_mb()),
                load_ok: false,
                error: Some(e.to_string()),
                rows: Vec::new(),
            };
        }
    };

    let abi = match detect_abi(&sess, force_rtrm) {
        Ok(a) => a,
        Err(e) => {
            return ModelBench {
                onnx_path: onnx_path.to_string(),
                agg_mode: agg_mode.to_string(),
                provider,
                threads,
                arena_enabled,
                memory_pattern_enabled,
                opt_level: opt_level_num,
                abi: None,
                load_ms: round2(t0.elapsed().as_secs_f64() * 1000.0),
                curr_rss_after_load_mb: round1(current_rss_mb()),
                rss_after_load_mb: round1(peak_rss_mb()),
                curr_rss_mb: round1(current_rss_mb()),
                peak_rss_mb: round1(peak_rss_mb()),
                load_ok: false,
                error: Some(e.to_string()),
                rows: Vec::new(),
            };
        }
    };

    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let curr_rss_after_load_mb = current_rss_mb();
    let rss_after_load_mb = peak_rss_mb();

    eprintln!(
        "  ABI: rtrm={} n_num={} n_mask={} n_cat={} n_edge_attr={} K={} feed_id={} floor_bias={} student_nu={} | load={:.1}ms curr_rss={:.1}MB peak_rss={:.1}MB",
        abi.is_rtrm,
        abi.n_num,
        abi.n_mask,
        abi.n_cat,
        abi.n_edge_attr,
        abi.n_mix_components,
        abi.has_feed_id,
        abi.has_floor_bias,
        abi.has_student_nu,
        load_ms,
        curr_rss_after_load_mb,
        rss_after_load_mb,
    );

    // Dynamic shape reuse check + scaling benchmarks (bounded default avoids OOM)
    let sizes: Vec<(usize, usize, usize)> = if let Some(cs) = custom_sizes {
        cs.to_vec()
    } else if use_coreml {
        vec![(128, 768, 16), (2_000, 10_000, 7)]
    } else {
        vec![
            (128, 768, 16),
            (550, 3_300, 22),
            (2_000, 10_000, 7),
            (8_000, 40_000, 7),
            (10_000, 50_000, 7),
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
                curr_rss_after_warmup_mb: round1(current_rss_mb()),
                curr_rss_mb: round1(current_rss_mb()),
                peak_rss_mb: round1(peak_rss_mb()),
                boot_checks_ok: false,
                all_finite: false,
                simplex_max_err: 0.0,
                w0_in_unit: false,
                sigma_pos: false,
                p_cancel_in_unit: false,
                factor_norm_max: 0.0,
                student_nu: None,
                note: Some(format!("Skipped: {reason}")),
            });
            continue;
        }

        let inp = gen_inputs(n_nodes, n_edges, trip_len, 10, padded, &abi);
        let tw = Instant::now();
        let stats = match run_once_and_check(&mut sess, &inp, padded, &abi) {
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
                    curr_rss_after_warmup_mb: round1(current_rss_mb()),
                    curr_rss_mb: round1(current_rss_mb()),
                    peak_rss_mb: round1(peak_rss_mb()),
                    boot_checks_ok: false,
                    all_finite: false,
                    simplex_max_err: 0.0,
                    w0_in_unit: false,
                    sigma_pos: false,
                    p_cancel_in_unit: false,
                    factor_norm_max: 0.0,
                    student_nu: None,
                    note: skip_reason.clone(),
                });
                continue;
            }
        };
        let warmup_sec = tw.elapsed().as_secs_f64();
        let curr_rss_after_warmup_mb = current_rss_mb();
        let boot_checks_ok = stats.all_finite
            && stats.simplex_shape_ok
            && stats.w_mix_nonneg
            && stats.simplex_max_err < 1e-4
            && stats.w0_in_unit
            && stats.sigma_pos
            && stats.p_cancel_in_unit
            && stats.factor_norm_max <= 1.0001
            && stats.student_nu.map_or(true, |nu| nu.is_finite() && nu > 0.0);

        if warmup_sec > max_single_sec {
            let ms = warmup_sec * 1000.0;
            rows.push(SizeBench {
                n_nodes,
                n_edges,
                trip_len,
                measured: true,
                n_iters: 1,
                p50_ms: round2(ms),
                p95_ms: round2(ms),
                min_ms: round2(ms),
                curr_rss_after_warmup_mb: round1(curr_rss_after_warmup_mb),
                curr_rss_mb: round1(current_rss_mb()),
                peak_rss_mb: round1(peak_rss_mb()),
                boot_checks_ok,
                all_finite: stats.all_finite,
                simplex_max_err: stats.simplex_max_err,
                w0_in_unit: stats.w0_in_unit,
                sigma_pos: stats.sigma_pos,
                p_cancel_in_unit: stats.p_cancel_in_unit,
                factor_norm_max: stats.factor_norm_max,
                student_nu: stats.student_nu,
                note: Some(format!("Exceeded {max_single_sec:.1}s cap on warmup")),
            });
            skip_reason = Some(format!("prev warmup {warmup_sec:.1}s > {max_single_sec:.1}s cap"));
            continue;
        }

        let n_iters = iters_override.unwrap_or_else(|| {
            if warmup_sec < 1.5 {
                5
            } else if warmup_sec < 6.0 {
                3
            } else {
                2
            }
        });
        let mut times = Vec::with_capacity(n_iters);
        let mut iter_err: Option<String> = None;
        for it in 0..n_iters {
            let t1 = Instant::now();
            if let Err(e) = run_once_and_check(&mut sess, &inp, padded, &abi) {
                iter_err = Some(format!("iter {it} run error: {e}"));
                break;
            }
            times.push(t1.elapsed().as_secs_f64() * 1000.0);
            if env::var("ORT_BENCH_TRACE_RSS").is_ok() {
                eprintln!(
                    "    iter {it}: {:.1}ms curr_rss={:.1}MB peak_rss={:.1}MB",
                    times[it],
                    current_rss_mb(),
                    peak_rss_mb()
                );
            }
        }
        if let Some(reason) = iter_err {
            skip_reason = Some(reason);
            rows.push(SizeBench {
                n_nodes,
                n_edges,
                trip_len,
                measured: false,
                n_iters: times.len(),
                p50_ms: 0.0,
                p95_ms: 0.0,
                min_ms: 0.0,
                curr_rss_after_warmup_mb: round1(curr_rss_after_warmup_mb),
                curr_rss_mb: round1(current_rss_mb()),
                peak_rss_mb: round1(peak_rss_mb()),
                boot_checks_ok,
                all_finite: stats.all_finite,
                simplex_max_err: stats.simplex_max_err,
                w0_in_unit: stats.w0_in_unit,
                sigma_pos: stats.sigma_pos,
                p_cancel_in_unit: stats.p_cancel_in_unit,
                factor_norm_max: stats.factor_norm_max,
                student_nu: stats.student_nu,
                note: skip_reason.clone(),
            });
            continue;
        }
        times.sort_by(|a, b| a.total_cmp(b));
        let p50 = times[times.len() / 2];
        let p95 = times[(times.len() - 1).min(((times.len() as f64) * 0.95) as usize)];
        let min_ms = times[0];
        let curr_rss = current_rss_mb();
        let peak_rss = peak_rss_mb();

        eprintln!(
            "  [{provider} arena={} opt={opt_level_num}] {agg_mode} N={n_nodes:>6} E={n_edges:>7} S={trip_len:>2}: p50={p50:>8.2}ms p95={p95:>8.2}ms min={min_ms:>8.2}ms curr_rss={curr_rss:>7.1}MB peak_rss={peak_rss:>7.1}MB checks={boot_checks_ok} f_max={:.4}",
            arena_enabled,
            stats.factor_norm_max,
        );

        rows.push(SizeBench {
            n_nodes,
            n_edges,
            trip_len,
            measured: true,
            n_iters,
            p50_ms: round2(p50),
            p95_ms: round2(p95),
            min_ms: round2(min_ms),
            curr_rss_after_warmup_mb: round1(curr_rss_after_warmup_mb),
            curr_rss_mb: round1(curr_rss),
            peak_rss_mb: round1(peak_rss),
            boot_checks_ok,
            all_finite: stats.all_finite,
            simplex_max_err: stats.simplex_max_err,
            w0_in_unit: stats.w0_in_unit,
            sigma_pos: stats.sigma_pos,
            p_cancel_in_unit: stats.p_cancel_in_unit,
            factor_norm_max: stats.factor_norm_max,
            student_nu: stats.student_nu,
            note: None,
        });
    }

    ModelBench {
        onnx_path: onnx_path.to_string(),
        agg_mode: agg_mode.to_string(),
        provider,
        threads,
        arena_enabled,
        memory_pattern_enabled,
        opt_level: opt_level_num,
        abi: Some(abi),
        load_ms: round2(load_ms),
        curr_rss_after_load_mb: round1(curr_rss_after_load_mb),
        rss_after_load_mb: round1(rss_after_load_mb),
        curr_rss_mb: round1(current_rss_mb()),
        peak_rss_mb: round1(peak_rss_mb()),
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
    let mut threads = 4usize;
    let mut max_single_sec = 30.0f64;
    let mut single_model: Option<PathBuf> = None;
    let mut single_agg: Option<String> = None;
    let mut single_sizes: Option<Vec<(usize, usize, usize)>> = None;
    let mut no_arena = false;
    let mut opt_level_num = 3u8;
    let mut force_rtrm = false;
    let mut iters_override: Option<usize> = None;

    fn next_arg<'a>(
        args: &'a [String],
        i: &mut usize,
        flag: &str,
    ) -> Result<&'a str, Box<dyn std::error::Error>> {
        *i += 1;
        args.get(*i)
            .map(String::as_str)
            .ok_or_else(|| format!("missing value for flag {flag}").into())
    }

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--dylib" => {
                dylib = next_arg(&args, &mut i, "--dylib")?.to_string();
            }
            "--model-dir" => {
                model_dir = PathBuf::from(next_arg(&args, &mut i, "--model-dir")?);
            }
            "--out" => {
                out_path = PathBuf::from(next_arg(&args, &mut i, "--out")?);
            }
            "--threads" => {
                threads = next_arg(&args, &mut i, "--threads")?.parse()?;
            }
            "--max-single-sec" => {
                max_single_sec = next_arg(&args, &mut i, "--max-single-sec")?.parse()?;
            }
            "--single-model" => {
                single_model = Some(PathBuf::from(next_arg(&args, &mut i, "--single-model")?));
            }
            "--agg" => {
                single_agg = Some(next_arg(&args, &mut i, "--agg")?.to_string());
            }
            "--no-arena" => {
                no_arena = true;
            }
            "--opt-level" => {
                opt_level_num = next_arg(&args, &mut i, "--opt-level")?.parse()?;
                if opt_level_num != 1 && opt_level_num != 3 {
                    return Err(format!("--opt-level must be 1 or 3, got {opt_level_num}").into());
                }
            }
            "--rtrm-abi" => {
                force_rtrm = true;
            }
            "--iters" => {
                iters_override = Some(next_arg(&args, &mut i, "--iters")?.parse()?);
            }
            "--sizes" => {
                let raw = next_arg(&args, &mut i, "--sizes")?;
                let mut parsed = Vec::new();
                for part in raw.split(',') {
                    let nums: Vec<usize> = part
                        .split(':')
                        .map(|x| {
                            x.parse::<usize>()
                                .map_err(|e| format!("invalid --sizes entry '{part}': {e}"))
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    if nums.len() != 3 {
                        return Err(
                            format!("invalid --sizes entry '{part}': expected N:E:S").into()
                        );
                    }
                    parsed.push((nums[0], nums[1], nums[2]));
                }
                single_sizes = Some(parsed);
            }
            other => {
                return Err(format!("unknown arg: {other}").into());
            }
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
        ("dfstgsn_small_scatter_max_fp32_dynamo_op18.onnx", "scatter_max", true),
        ("dfstgsn_small_padded_reducemax_fp32_dynamo_op18.onnx", "padded_reducemax", true),
    ];

    let mut models = Vec::new();
    if let Some(p) = single_model {
        let agg_mode = single_agg.unwrap_or_else(|| "scatter_max".to_string());
        if !p.exists() {
            return Err(format!("missing single model {}", p.display()).into());
        }
        eprintln!(
            "\n=== Rust ort isolated bench: {} (agg={}, arena={}, opt={}, threads={}) ===",
            p.display(),
            agg_mode,
            !no_arena,
            opt_level_num,
            threads
        );
        let mb = bench_model(
            p.to_str().unwrap(),
            &agg_mode,
            false,
            threads,
            max_single_sec,
            single_sizes.as_deref(),
            no_arena,
            opt_level_num,
            force_rtrm,
            iters_override,
        );
        if !mb.load_ok {
            eprintln!("  LOAD ERR: {:?}", mb.error);
        }
        models.push(mb);
    } else {
        for (fname, agg_mode, use_coreml) in targets {
            let p = model_dir.join(fname);
            if !p.exists() {
                eprintln!("[SKIP] missing {}", p.display());
                continue;
            }
            eprintln!(
                "\n=== Rust ort bench: {} (coreml={}, arena={}, opt={}, threads={}) ===",
                fname, use_coreml, !no_arena, opt_level_num, threads
            );
            let mb = bench_model(
                p.to_str().unwrap(),
                agg_mode,
                use_coreml,
                threads,
                max_single_sec,
                single_sizes.as_deref(),
                no_arena,
                opt_level_num,
                force_rtrm,
                iters_override,
            );
            if !mb.load_ok {
                eprintln!("  LOAD ERR: {:?}", mb.error);
            }
            models.push(mb);
        }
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
