//! Checked `.rtrm` v2 container loader, verifier, and SIMD-friendly packer.
//!
//! Enforces `clippy::indexing_slicing = "deny"` across all untrusted container
//! parsing and section decoding.
//!
//! File layout (aligned with `rtr-core::schema` and `rtr-cli`):
//! `header[128] || manifest_json[manifest_len] || payload[payload_len] || trailer[100]`
//! where `manifest_len % 64 == 0` (space-padded JSON) and Ed25519 signature
//! covers `header[0..128] || manifest_bytes || payload_bytes`.

#![deny(clippy::indexing_slicing)]

use std::collections::BTreeMap;

use ed25519_dalek::{Signature, SigningKey, VerifyingKey};
use rtr_core::{
    FeatureSchema, FieldDtype, RTRM_ALIGNMENT, RTRM_HEADER_SIZE, RTRM_TRAILER_SIZE, RTRM_VERSION,
    RtrmHeader, RtrmManifest, RtrmSection, RtrmTrailer, StudentNu, XMaskPolarity, sha256_bytes,
};
use serde::{Deserialize, Serialize};

use crate::error::{MlError, Result};

const MAX_HEADS: usize = 64;
const MAX_BUNDLE_BYTES: usize = 2 * 1024 * 1024 * 1024;

/// Architecture hyperparameters matching PyTorch `ModelSpec` + `use_prior`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelSpec {
    pub n_layers: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub d_ff: usize,
    pub n_num_features: usize,
    pub n_mask_features: usize,
    pub n_edge_features: usize,
    pub n_rel_types: usize,
    pub n_plr_freqs: usize,
    pub n_moln_components: usize,
    pub factor_dim: usize,
    pub n_cat_vocab: usize,
    pub n_owner_vocab: usize,
    pub n_tod_vocab: usize,
    pub n_feeds: usize,
    pub use_prior: bool,
    pub prior_in_dim: usize,
    pub sigma_min: f32,
    pub max_factor_norm: f32,
}

impl ModelSpec {
    pub fn d_head(&self) -> usize {
        self.d_model / self.n_heads.max(1)
    }

    pub fn validate(&self) -> Result<()> {
        if !(1..=64).contains(&self.n_layers) {
            return Err(MlError::Spec("n_layers must be in 1..=64".into()));
        }
        if !(4..=4096).contains(&self.d_model) {
            return Err(MlError::Spec("d_model must be in 4..=4096".into()));
        }
        if !(1..=MAX_HEADS).contains(&self.n_heads) {
            return Err(MlError::Spec("n_heads must be in 1..=64".into()));
        }
        if !self.d_model.is_multiple_of(self.n_heads) {
            return Err(MlError::Spec("d_model must be divisible by n_heads".into()));
        }
        let dh = self.d_model / self.n_heads;
        if dh < 2 || !dh.is_multiple_of(2) {
            return Err(MlError::Spec("d_head must be even and >= 2".into()));
        }
        if !(1..=16384).contains(&self.d_ff) {
            return Err(MlError::Spec("d_ff must be in 1..=16384".into()));
        }
        if !(1..=4096).contains(&self.n_num_features) || self.n_mask_features > 4096 {
            return Err(MlError::Spec(
                "invalid n_num_features/n_mask_features".into(),
            ));
        }
        if !(1..=64).contains(&self.n_edge_features)
            || !(1..=64).contains(&self.n_rel_types)
            || !(1..=64).contains(&self.n_plr_freqs)
            || !(1..=32).contains(&self.n_moln_components)
            || !(1..=256).contains(&self.factor_dim)
        {
            return Err(MlError::Spec("invalid edge/rel/plr/moln/factor dim".into()));
        }
        for (label, v) in [
            ("n_cat_vocab", self.n_cat_vocab),
            ("n_owner_vocab", self.n_owner_vocab),
            ("n_tod_vocab", self.n_tod_vocab),
            ("n_feeds", self.n_feeds),
        ] {
            if !(1..=65536).contains(&v) {
                return Err(MlError::Spec(format!("{label} must be in 1..=65536")));
            }
        }
        if self.use_prior && !(1..=1024).contains(&self.prior_in_dim) {
            return Err(MlError::Spec(
                "prior_in_dim must be in 1..=1024 when use_prior".into(),
            ));
        }
        if !self.sigma_min.is_finite() || self.sigma_min < 0.0 || self.sigma_min > 1.5 {
            return Err(MlError::Spec(
                "sigma_min must be finite in [0.0, 1.5]".into(),
            ));
        }
        if !self.max_factor_norm.is_finite() || self.max_factor_norm <= 0.0 {
            return Err(MlError::Spec(
                "max_factor_norm must be finite and > 0".into(),
            ));
        }
        Ok(())
    }
}

/// Extended manifest wrapper carrying `model_spec` and optional full `feature_schema`.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct ExtendedManifest {
    #[serde(flatten)]
    base: RtrmManifest,
    model_spec: ModelSpec,
    #[serde(default)]
    feature_schema: Option<FeatureSchema>,
}

/// Pre-packed per-block weights ready for SIMD-friendly tiled inference.
#[derive(Debug, Clone)]
pub struct BlockWeights {
    pub ta_norm_w: Vec<f32>,
    pub ta_norm_b: Vec<f32>,
    pub ta_qkv_w: Vec<f32>,
    pub ta_o_w: Vec<f32>,
    pub eg_attn_vec: Vec<f32>,
    pub eg_norm_w: Vec<f32>,
    pub eg_norm_b: Vec<f32>,
    pub eg_qkv_w: Vec<f32>,
    pub eg_e_w_t: Vec<f32>,
    pub eg_rel_plus_eb: Vec<f32>,
    pub eg_o_w: Vec<f32>,
    pub ffn_norm_w: Vec<f32>,
    pub ffn_norm_b: Vec<f32>,
    pub ffn_gu_w: Vec<f32>,
    pub ffn_down_w: Vec<f32>,
}

/// Full unpacked and tile-packed weights for inference.
#[derive(Debug, Clone)]
pub struct LoadedWeights {
    pub spec: ModelSpec,
    pub stem_freqs: Vec<f32>,
    pub stem_plr_w: Vec<f32>,
    pub stem_plr_b: Vec<f32>,
    pub stem_emb_cat: Vec<f32>,
    pub stem_emb_owner: Vec<f32>,
    pub stem_emb_tod: Vec<f32>,
    pub stem_mlp0_w: Vec<f32>,
    pub stem_mlp0_b: Vec<f32>,
    pub stem_ln_w: Vec<f32>,
    pub stem_ln_b: Vec<f32>,
    pub stem_mlp3_w: Vec<f32>,
    pub stem_mlp3_b: Vec<f32>,
    pub prior0_w: Vec<f32>,
    pub prior0_b: Vec<f32>,
    pub prior_ln_w: Vec<f32>,
    pub prior_ln_b: Vec<f32>,
    pub blocks: Vec<BlockWeights>,
    pub norm_out_w: Vec<f32>,
    pub norm_out_b: Vec<f32>,
    pub film_emb: Vec<f32>,
    pub film0_w: Vec<f32>,
    pub film0_b: Vec<f32>,
    pub film2_w: Vec<f32>,
    pub film2_b: Vec<f32>,
    pub delay_w: Vec<f32>,
    pub delay_b: Vec<f32>,
    pub moln_w: Vec<f32>,
    pub moln_b: Vec<f32>,
    pub can_intr_w: Vec<f32>,
    pub can_intr_b: Vec<f32>,
    pub can_feed_w: Vec<f32>,
    pub can_feed_b: Vec<f32>,
    pub can_gate_w: Vec<f32>,
    pub can_gate_b: Vec<f32>,
    pub fac0_w: Vec<f32>,
    pub fac0_b: Vec<f32>,
    pub fac2_w: Vec<f32>,
    pub fac2_b: Vec<f32>,
    pub raw_nu: f32,
}

/// Fast table-driven Castagnoli CRC32C (polynomial `0x82F6_3B78`, reflected).
/// Matches `rtr_core::crc32c` and RFC 3720 test vector `0xE306_9283` for `"123456789"`.
fn crc32c_fast(data: &[u8]) -> u32 {
    #[allow(clippy::indexing_slicing)]
    const TABLE: [u32; 256] = {
        let poly: u32 = 0x82F6_3B78;
        let mut t = [0u32; 256];
        let mut i = 0usize;
        while i < 256 {
            let mut c = i as u32;
            let mut j = 0;
            while j < 8 {
                let mask = 0u32.wrapping_sub(c & 1);
                c = (c >> 1) ^ (poly & mask);
                j += 1;
            }
            t[i] = c;
            i += 1;
        }
        t
    };
    let mut crc: u32 = 0xFFFF_FFFF;
    for &b in data {
        let idx = ((crc ^ u32::from(b)) & 0xFF) as usize;
        let lut = TABLE.get(idx).copied().unwrap_or(0);
        crc = (crc >> 8) ^ lut;
    }
    !crc
}

/// Verified `.rtrm` v2 bundle with header, manifest, optional schema, and packed weights.
#[derive(Debug, Clone)]
pub struct RtrmBundle {
    pub header: RtrmHeader,
    pub manifest: RtrmManifest,
    pub feature_schema: Option<FeatureSchema>,
    pub bundle_sha256: [u8; 32],
    pub weights: LoadedWeights,
}

impl RtrmBundle {
    pub fn bundle_sha256_hex(&self) -> String {
        hex::encode(self.bundle_sha256)
    }

    pub fn student_nu(&self) -> StudentNu {
        self.header.student_nu
    }
}

/// Parses an Ed25519 public key from either 32 raw bytes or 64 hex chars (trimmed).
pub fn parse_verifying_key(raw: &[u8]) -> Result<VerifyingKey> {
    let key_bytes = parse_key_32(raw, "public")?;
    VerifyingKey::from_bytes(&key_bytes)
        .map_err(|e| MlError::Signature(format!("invalid Ed25519 public key: {e}")))
}

/// Parses an Ed25519 signing seed from either 32 raw bytes or 64 hex chars (trimmed).
pub fn parse_signing_key(raw: &[u8]) -> Result<SigningKey> {
    let seed = parse_key_32(raw, "secret")?;
    Ok(SigningKey::from_bytes(&seed))
}

fn parse_key_32(raw: &[u8], kind: &str) -> Result<[u8; 32]> {
    if raw.len() == 32 {
        let arr: [u8; 32] = raw
            .try_into()
            .map_err(|_| MlError::Signature(format!("bad 32-byte {kind} key")))?;
        return Ok(arr);
    }
    let text = std::str::from_utf8(raw)
        .map_err(|_| {
            MlError::Signature(format!("{kind} key must be 32 raw bytes or 64 hex chars"))
        })?
        .trim();
    if text.len() != 64 {
        return Err(MlError::Signature(format!(
            "{kind} key must be 32 raw bytes or 64 hex chars, got {} bytes",
            raw.len()
        )));
    }
    let decoded = hex::decode(text)
        .map_err(|e| MlError::Signature(format!("invalid hex in {kind} key: {e}")))?;
    decoded
        .as_slice()
        .try_into()
        .map_err(|_| MlError::Signature(format!("decoded {kind} key length != 32")))
}

/// Breakdown of `.rtrm` v2 load latency (crypto/integrity verify vs section decode + tile-pack).
#[derive(Debug, Clone, Copy, Default)]
pub struct LoadTimings {
    pub verify_ms: f64,
    pub pack_ms: f64,
    pub total_ms: f64,
}

/// Loads, verifies, and SIMD-packs a `.rtrm` v2 bundle while recording timing breakdown.
pub fn load_rtrm_v2_timed(
    bytes: &[u8],
    verifying_key: &VerifyingKey,
    expected_schema: Option<&FeatureSchema>,
    expected_polarity: Option<XMaskPolarity>,
) -> Result<(RtrmBundle, LoadTimings)> {
    let t_start = std::time::Instant::now();
    if bytes.len() > MAX_BUNDLE_BYTES {
        return Err(MlError::Container("bundle exceeds 2 GiB safety cap".into()));
    }
    let min_len = RTRM_HEADER_SIZE
        .checked_add(RTRM_TRAILER_SIZE)
        .ok_or(MlError::Overflow("min_len"))?;
    if bytes.len() < min_len {
        return Err(MlError::Container(format!(
            "bundle too short: {} < {min_len}",
            bytes.len()
        )));
    }

    let header_bytes = bytes
        .get(0..RTRM_HEADER_SIZE)
        .ok_or_else(|| MlError::Container("header slice out of bounds".into()))?;
    let header = RtrmHeader::decode(header_bytes)?;

    let manifest_len = usize::try_from(header.manifest_len)
        .map_err(|_| MlError::Container("manifest_len overflows usize".into()))?;
    let payload_len = usize::try_from(header.payload_len)
        .map_err(|_| MlError::Container("payload_len overflows usize".into()))?;

    if !manifest_len.is_multiple_of(RTRM_ALIGNMENT) {
        return Err(MlError::Container(format!(
            "manifest_len {manifest_len} is not {RTRM_ALIGNMENT}-byte aligned"
        )));
    }
    if !payload_len.is_multiple_of(RTRM_ALIGNMENT) {
        return Err(MlError::Container(format!(
            "payload_len {payload_len} is not {RTRM_ALIGNMENT}-byte aligned"
        )));
    }

    let manifest_start = RTRM_HEADER_SIZE;
    let payload_start = manifest_start
        .checked_add(manifest_len)
        .ok_or(MlError::Overflow("payload_start"))?;
    let trailer_start = payload_start
        .checked_add(payload_len)
        .ok_or(MlError::Overflow("trailer_start"))?;
    let total_expected = trailer_start
        .checked_add(RTRM_TRAILER_SIZE)
        .ok_or(MlError::Overflow("total_expected"))?;

    if bytes.len() != total_expected {
        return Err(MlError::Container(format!(
            "bundle length mismatch: got {}, expected {total_expected}",
            bytes.len()
        )));
    }

    let manifest_bytes = bytes
        .get(manifest_start..payload_start)
        .ok_or_else(|| MlError::Container("manifest slice out of bounds".into()))?;
    let payload_bytes = bytes
        .get(payload_start..trailer_start)
        .ok_or_else(|| MlError::Container("payload slice out of bounds".into()))?;
    let trailer_bytes = bytes
        .get(trailer_start..total_expected)
        .ok_or_else(|| MlError::Container("trailer slice out of bounds".into()))?;
    let signed_region = bytes
        .get(0..trailer_start)
        .ok_or_else(|| MlError::Container("signed region slice out of bounds".into()))?;

    let trailer = RtrmTrailer::decode(trailer_bytes)?;

    // 1. Verify trailer mirrors header integrity digests.
    if trailer.payload_crc32c != header.payload_crc32c {
        return Err(MlError::Container("trailer/header CRC32C mismatch".into()));
    }
    if trailer.payload_sha256 != header.payload_sha256 {
        return Err(MlError::Container("trailer/header SHA-256 mismatch".into()));
    }
    // 2. Verify Ed25519 signature strictly over header || manifest || payload.
    let sig = Signature::from_bytes(&trailer.ed25519_sig);
    verifying_key
        .verify_strict(signed_region, &sig)
        .map_err(|e| MlError::Signature(e.to_string()))?;

    // 3. Verify CRC32C (fast LUT) and SHA-256 over payload bytes.
    if payload_bytes.len() as u64 != header.payload_len {
        return Err(MlError::Container("payload length mismatch".into()));
    }
    let actual_crc = crc32c_fast(payload_bytes);
    if actual_crc != header.payload_crc32c {
        return Err(MlError::Container(format!(
            "payload CRC32C mismatch: got {actual_crc:#010x}, expected {:#010x}",
            header.payload_crc32c
        )));
    }
    let actual_sha = sha256_bytes(payload_bytes);
    if actual_sha != header.payload_sha256 {
        return Err(MlError::Container("payload SHA-256 mismatch".into()));
    }

    // 4. Parse & validate manifest JSON (trimming trailing ASCII spaces only).
    let trimmed_manifest = trim_trailing_ascii_spaces(manifest_bytes);
    let ext: ExtendedManifest = serde_json::from_slice(trimmed_manifest)?;
    header.verify_manifest_consistency(&ext.base, manifest_bytes)?;
    ext.model_spec.validate()?;

    if let Some(pol) = expected_polarity
        && ext.base.x_mask_polarity != pol
    {
        return Err(MlError::Container(format!(
            "x_mask polarity mismatch: bundle={:?}, expected={pol:?}",
            ext.base.x_mask_polarity
        )));
    }

    if let Some(ref embedded_schema) = ext.feature_schema {
        let embedded_hash = embedded_schema.schema_hash_hex()?;
        if embedded_hash != ext.base.feature_schema_hash.to_ascii_lowercase() {
            return Err(MlError::Container(format!(
                "embedded feature_schema hash mismatch: computed={embedded_hash}, manifest={}",
                ext.base.feature_schema_hash
            )));
        }
        if embedded_schema.x_mask_polarity != ext.base.x_mask_polarity {
            return Err(MlError::Container(
                "embedded feature_schema x_mask_polarity mismatches manifest".into(),
            ));
        }
    }

    if let Some(exp_schema) = expected_schema {
        let exp_hash = exp_schema.schema_hash_hex()?;
        if exp_hash != ext.base.feature_schema_hash.to_ascii_lowercase() {
            return Err(MlError::Container(format!(
                "feature_schema hash mismatch: bundle={}, expected={exp_hash}",
                ext.base.feature_schema_hash
            )));
        }
        if exp_schema.x_mask_polarity != ext.base.x_mask_polarity {
            return Err(MlError::Container(
                "x_mask polarity mismatches expected feature schema".into(),
            ));
        }
    }

    // 5. Validate sections for bounds, alignment, uniqueness, and non-overlap.
    let section_map = index_and_validate_sections(&ext.base.sections, payload_len)?;
    let verify_ms = t_start.elapsed().as_secs_f64() * 1000.0;

    // 6. Decode and tile-pack weights safely via bytemuck / checked slices.
    let t_pack = std::time::Instant::now();
    let weights = unpack_and_pack_weights(&ext.model_spec, payload_bytes, &section_map)?;
    let pack_ms = t_pack.elapsed().as_secs_f64() * 1000.0;
    let bundle_sha256 = sha256_bytes(bytes);
    let total_ms = t_start.elapsed().as_secs_f64() * 1000.0;

    Ok((
        RtrmBundle {
            header,
            manifest: ext.base,
            feature_schema: ext.feature_schema,
            bundle_sha256,
            weights,
        },
        LoadTimings {
            verify_ms,
            pack_ms,
            total_ms,
        },
    ))
}

/// Safely loads, verifies, and SIMD-packs a `.rtrm` v2 bundle.
///
/// Verifies:
/// - Magic, version, flags=0, reserved=0, continuous `StudentNu`
/// - Exact container size and 64-byte alignment of manifest & payload sections
/// - CRC32C and SHA-256 against BOTH header and trailer
/// - Ed25519 signature over `header[0..128] || manifest || payload`
/// - `FeatureSchema` canonical SHA-256 hash and explicit `x_mask` polarity
/// - Non-overlapping section ranges and exact tensor element counts
pub fn load_rtrm_v2(
    bytes: &[u8],
    verifying_key: &VerifyingKey,
    expected_schema: Option<&FeatureSchema>,
    expected_polarity: Option<XMaskPolarity>,
) -> Result<RtrmBundle> {
    let (bundle, _timings) =
        load_rtrm_v2_timed(bytes, verifying_key, expected_schema, expected_polarity)?;
    Ok(bundle)
}

fn trim_trailing_ascii_spaces(bytes: &[u8]) -> &[u8] {
    let mut end = bytes.len();
    while end > 0 {
        let prev = end - 1;
        if bytes.get(prev) == Some(&b' ') {
            end = prev;
        } else {
            break;
        }
    }
    bytes.get(0..end).unwrap_or(&[])
}

fn index_and_validate_sections(
    sections: &[RtrmSection],
    payload_len: usize,
) -> Result<BTreeMap<&str, &RtrmSection>> {
    let mut map = BTreeMap::new();
    let mut spans: Vec<(usize, usize, &str)> = Vec::with_capacity(sections.len());
    for sec in sections {
        sec.validate()?;
        if map.insert(sec.name.as_str(), sec).is_some() {
            return Err(MlError::Container(format!(
                "duplicate section name {:?}",
                sec.name
            )));
        }
        let off = usize::try_from(sec.byte_offset)
            .map_err(|_| MlError::Container(format!("section {:?} offset overflow", sec.name)))?;
        let len = usize::try_from(sec.byte_len)
            .map_err(|_| MlError::Container(format!("section {:?} len overflow", sec.name)))?;
        let end = off
            .checked_add(len)
            .ok_or(MlError::Overflow("section end"))?;
        if end > payload_len {
            return Err(MlError::Container(format!(
                "section {:?} [{off}..{end}] exceeds payload_len {payload_len}",
                sec.name
            )));
        }
        if sec.dtype == FieldDtype::F32 && len % 4 != 0 {
            return Err(MlError::Container(format!(
                "f32 section {:?} byte_len {len} not divisible by 4",
                sec.name
            )));
        }
        spans.push((off, end, sec.name.as_str()));
    }
    spans.sort_unstable_by_key(|&(start, _, _)| start);
    let mut prev_end = 0usize;
    for (start, end, name) in spans {
        if start < prev_end {
            return Err(MlError::Container(format!(
                "section {name:?} overlaps previous section ({start} < {prev_end})"
            )));
        }
        prev_end = end;
    }
    Ok(map)
}

fn checked_mul(a: usize, b: usize, what: &'static str) -> Result<usize> {
    a.checked_mul(b).ok_or(MlError::Overflow(what))
}

fn checked_add(a: usize, b: usize, what: &'static str) -> Result<usize> {
    a.checked_add(b).ok_or(MlError::Overflow(what))
}

fn read_f32_section(
    payload: &[u8],
    sections: &BTreeMap<&str, &RtrmSection>,
    name: &str,
    expected_elems: usize,
) -> Result<Vec<f32>> {
    let sec = sections
        .get(name)
        .ok_or_else(|| MlError::Container(format!("missing required section {name:?}")))?;
    if sec.dtype != FieldDtype::F32 {
        return Err(MlError::Container(format!(
            "section {name:?} expected dtype f32, got {:?}",
            sec.dtype
        )));
    }
    let expected_bytes = checked_mul(expected_elems, 4, "f32 section bytes")?;
    let actual_bytes = usize::try_from(sec.byte_len)
        .map_err(|_| MlError::Container(format!("section {name:?} len overflow")))?;
    if actual_bytes != expected_bytes {
        return Err(MlError::Container(format!(
            "section {name:?} size mismatch: got {actual_bytes} bytes, expected {expected_bytes}"
        )));
    }
    let off = usize::try_from(sec.byte_offset)
        .map_err(|_| MlError::Container(format!("section {name:?} offset overflow")))?;
    let end = checked_add(off, actual_bytes, "f32 section end")?;
    let raw = payload
        .get(off..end)
        .ok_or_else(|| MlError::Container(format!("section {name:?} slice out of bounds")))?;

    // Zero-copy cast when buffer happens to be 4-byte aligned on LE; checked fallback otherwise.
    #[cfg(target_endian = "little")]
    if let Ok(typed) = bytemuck::try_cast_slice::<u8, f32>(raw) {
        return Ok(typed.to_vec());
    }

    let mut out = Vec::with_capacity(expected_elems);
    for chunk in raw.chunks_exact(4) {
        let arr: [u8; 4] = chunk
            .try_into()
            .map_err(|_| MlError::Container(format!("section {name:?} bad chunk")))?;
        out.push(f32::from_le_bytes(arr));
    }
    Ok(out)
}

fn unpack_and_pack_weights(
    s: &ModelSpec,
    payload: &[u8],
    sections: &BTreeMap<&str, &RtrmSection>,
) -> Result<LoadedWeights> {
    let d = s.d_model;
    let ff = s.d_ff;
    let nf = checked_mul(s.n_num_features, s.n_plr_freqs, "nf")?;
    let plr_dim = checked_mul(nf, 2, "plr_dim")?;
    let enc_in = checked_add(
        d,
        checked_add(s.n_mask_features, 28, "enc_in_tail")?,
        "enc_in",
    )?;

    let rf = |name: &str, elems: usize| read_f32_section(payload, sections, name, elems);

    let stem_freqs = rf("stem.freqs", nf)?;
    let stem_plr_w = rf("stem.plr_proj.weight", checked_mul(d, plr_dim, "plr_w")?)?;
    let stem_plr_b = rf("stem.plr_proj.bias", d)?;
    let stem_emb_cat = rf(
        "stem.emb_cat.weight",
        checked_mul(s.n_cat_vocab, 8, "emb_cat")?,
    )?;
    let stem_emb_owner = rf(
        "stem.emb_owner.weight",
        checked_mul(s.n_owner_vocab, 16, "emb_owner")?,
    )?;
    let stem_emb_tod = rf(
        "stem.emb_tod.weight",
        checked_mul(s.n_tod_vocab, 4, "emb_tod")?,
    )?;
    let stem_mlp0_w = rf("stem.out_mlp.0.weight", checked_mul(d, enc_in, "mlp0_w")?)?;
    let stem_mlp0_b = rf("stem.out_mlp.0.bias", d)?;
    let stem_ln_w = rf("stem.out_mlp.1.weight", d)?;
    let stem_ln_b = rf("stem.out_mlp.1.bias", d)?;
    let stem_mlp3_w = rf("stem.out_mlp.3.weight", checked_mul(d, d, "mlp3_w")?)?;
    let stem_mlp3_b = rf("stem.out_mlp.3.bias", d)?;

    let (prior0_w, prior0_b, prior_ln_w, prior_ln_b) = if s.use_prior {
        (
            rf(
                "prior_proj.0.weight",
                checked_mul(d, s.prior_in_dim, "prior0_w")?,
            )?,
            rf("prior_proj.0.bias", d)?,
            rf("prior_proj.1.weight", d)?,
            rf("prior_proj.1.bias", d)?,
        )
    } else {
        (Vec::new(), Vec::new(), Vec::new(), Vec::new())
    };

    let mut blocks = Vec::with_capacity(s.n_layers);
    for i in 0..s.n_layers {
        let p = format!("blocks.{i}.");
        let ta_norm_w = rf(&format!("{p}trip_attn.norm.weight"), d)?;
        let ta_norm_b = rf(&format!("{p}trip_attn.norm.bias"), d)?;
        let ta_qkv_w = rf(
            &format!("{p}trip_attn.qkv_proj.weight"),
            checked_mul(3 * d, d, "ta_qkv")?,
        )?;
        let ta_o_w = rf(
            &format!("{p}trip_attn.o_proj.weight"),
            checked_mul(d, d, "ta_o")?,
        )?;
        let eg_attn_vec = rf(&format!("{p}edge_gat.attn_vec"), d)?;
        let eg_norm_w = rf(&format!("{p}edge_gat.norm.weight"), d)?;
        let eg_norm_b = rf(&format!("{p}edge_gat.norm.bias"), d)?;
        let eg_q_w = rf(
            &format!("{p}edge_gat.q_proj.weight"),
            checked_mul(d, d, "eg_q")?,
        )?;
        let eg_k_w = rf(
            &format!("{p}edge_gat.k_proj.weight"),
            checked_mul(d, d, "eg_k")?,
        )?;
        let eg_v_w = rf(
            &format!("{p}edge_gat.v_proj.weight"),
            checked_mul(d, d, "eg_v")?,
        )?;
        let eg_e_w = rf(
            &format!("{p}edge_gat.e_proj.weight"),
            checked_mul(d, s.n_edge_features, "eg_e")?,
        )?;
        let eg_e_b = rf(&format!("{p}edge_gat.e_proj.bias"), d)?;
        let eg_rel_emb = rf(
            &format!("{p}edge_gat.rel_emb.weight"),
            checked_mul(s.n_rel_types, d, "eg_rel")?,
        )?;
        let eg_o_w = rf(
            &format!("{p}edge_gat.o_proj.weight"),
            checked_mul(d, d, "eg_o")?,
        )?;
        let ffn_norm_w = rf(&format!("{p}ffn.norm.weight"), d)?;
        let ffn_norm_b = rf(&format!("{p}ffn.norm.bias"), d)?;
        let ffn_gate_w = rf(
            &format!("{p}ffn.w_gate.weight"),
            checked_mul(ff, d, "ffn_gate")?,
        )?;
        let ffn_up_w = rf(
            &format!("{p}ffn.w_up.weight"),
            checked_mul(ff, d, "ffn_up")?,
        )?;
        let ffn_down_w = rf(
            &format!("{p}ffn.w_down.weight"),
            checked_mul(d, ff, "ffn_down")?,
        )?;

        // SIMD-friendly tile-pack:
        // 1. Pre-transpose e_proj [d, n_edge] -> [n_edge, d] for contiguous inline L1 FMAs.
        let mut eg_e_w_t = vec![0.0f32; checked_mul(s.n_edge_features, d, "eg_e_w_t")?];
        for (j, src_row) in eg_e_w.chunks_exact(s.n_edge_features).enumerate() {
            for (k, &val) in src_row.iter().enumerate() {
                if let Some(dst_slot) = eg_e_w_t.get_mut(k * d + j) {
                    *dst_slot = val;
                }
            }
        }

        // 2. Pre-fuse rel_emb + eg_e_b.
        let mut eg_rel_plus_eb = vec![0.0f32; checked_mul(s.n_rel_types, d, "eg_rel_plus_eb")?];
        for (src_row, dst_row) in eg_rel_emb
            .chunks_exact(d)
            .zip(eg_rel_plus_eb.chunks_exact_mut(d))
        {
            for ((dst_v, &r_v), &b_v) in dst_row.iter_mut().zip(src_row.iter()).zip(eg_e_b.iter()) {
                *dst_v = r_v + b_v;
            }
        }

        // 3. Pre-pack QKV [3*d, d] and gate+up [2*ff, d].
        let mut eg_qkv_w = Vec::with_capacity(eg_q_w.len() + eg_k_w.len() + eg_v_w.len());
        eg_qkv_w.extend_from_slice(&eg_q_w);
        eg_qkv_w.extend_from_slice(&eg_k_w);
        eg_qkv_w.extend_from_slice(&eg_v_w);

        let mut ffn_gu_w = Vec::with_capacity(ffn_gate_w.len() + ffn_up_w.len());
        ffn_gu_w.extend_from_slice(&ffn_gate_w);
        ffn_gu_w.extend_from_slice(&ffn_up_w);

        blocks.push(BlockWeights {
            ta_norm_w,
            ta_norm_b,
            ta_qkv_w,
            ta_o_w,
            eg_attn_vec,
            eg_norm_w,
            eg_norm_b,
            eg_qkv_w,
            eg_e_w_t,
            eg_rel_plus_eb,
            eg_o_w,
            ffn_norm_w,
            ffn_norm_b,
            ffn_gu_w,
            ffn_down_w,
        });
    }

    let norm_out_w = rf("norm_out.weight", d)?;
    let norm_out_b = rf("norm_out.bias", d)?;
    let film_emb = rf(
        "film.feed_emb.weight",
        checked_mul(s.n_feeds, 8, "film_emb")?,
    )?;
    let film0_w = rf("film.net.0.weight", 16 * 9)?;
    let film0_b = rf("film.net.0.bias", 16)?;
    let film2_w = rf("film.net.2.weight", checked_mul(2 * d, 16, "film2_w")?)?;
    let film2_b = rf("film.net.2.bias", 2 * d)?;
    let delay_w = rf("delay_mlp.0.weight", checked_mul(d, d, "delay_w")?)?;
    let delay_b = rf("delay_mlp.0.bias", d)?;
    let moln_out = checked_add(
        1,
        checked_mul(3, s.n_moln_components, "3*moln")?,
        "moln_out",
    )?;
    let moln_w = rf("moln_head.weight", checked_mul(moln_out, d, "moln_w")?)?;
    let moln_b = rf("moln_head.bias", moln_out)?;
    let can_intr_w = rf("cancel_intr_head.weight", d)?;
    let can_intr_b = rf("cancel_intr_head.bias", 1)?;
    let can_feed_w = rf("cancel_feed_head.weight", d)?;
    let can_feed_b = rf("cancel_feed_head.bias", 1)?;
    let can_gate_w = rf("cancel_gate_head.weight", d)?;
    let can_gate_b = rf("cancel_gate_head.bias", 1)?;
    let fac0_w = rf("factor_head.0.weight", checked_mul(d, d, "fac0_w")?)?;
    let fac0_b = rf("factor_head.0.bias", d)?;
    let fac2_w = rf(
        "factor_head.2.weight",
        checked_mul(s.factor_dim, d, "fac2_w")?,
    )?;
    let fac2_b = rf("factor_head.2.bias", s.factor_dim)?;
    let raw_nu_vec = rf("raw_nu", 1)?;
    let raw_nu = raw_nu_vec
        .first()
        .copied()
        .ok_or_else(|| MlError::Container("raw_nu empty".into()))?;
    if !raw_nu.is_finite() {
        return Err(MlError::Container("raw_nu is not finite".into()));
    }

    Ok(LoadedWeights {
        spec: s.clone(),
        stem_freqs,
        stem_plr_w,
        stem_plr_b,
        stem_emb_cat,
        stem_emb_owner,
        stem_emb_tod,
        stem_mlp0_w,
        stem_mlp0_b,
        stem_ln_w,
        stem_ln_b,
        stem_mlp3_w,
        stem_mlp3_b,
        prior0_w,
        prior0_b,
        prior_ln_w,
        prior_ln_b,
        blocks,
        norm_out_w,
        norm_out_b,
        film_emb,
        film0_w,
        film0_b,
        film2_w,
        film2_b,
        delay_w,
        delay_b,
        moln_w,
        moln_b,
        can_intr_w,
        can_intr_b,
        can_feed_w,
        can_feed_b,
        can_gate_w,
        can_gate_b,
        fac0_w,
        fac0_b,
        fac2_w,
        fac2_b,
        raw_nu,
    })
}

/// Packs tensors + manifest into a signed `.rtrm` v2 byte buffer (64B-aligned).
#[allow(clippy::too_many_arguments)]
pub fn pack_rtrm_v2(
    model_name: &str,
    model_spec: &ModelSpec,
    feature_schema: Option<&FeatureSchema>,
    feature_schema_hash: &str,
    x_mask_polarity: XMaskPolarity,
    student_nu: StudentNu,
    attribution: &str,
    model_card: &str,
    has_cancel_lgbm_ast: bool,
    tensors: &[(&str, Vec<u64>, &[f32])],
    signing_key: &SigningKey,
) -> Result<Vec<u8>> {
    use ed25519_dalek::Signer;

    model_spec.validate()?;
    let mut payload = Vec::new();
    let mut sections = Vec::with_capacity(tensors.len());
    for &(name, ref shape, data) in tensors {
        let pad = (RTRM_ALIGNMENT - (payload.len() % RTRM_ALIGNMENT)) % RTRM_ALIGNMENT;
        payload.resize(payload.len() + pad, 0u8);
        let offset = payload.len() as u64;
        for &val in data {
            payload.extend_from_slice(&val.to_le_bytes());
        }
        sections.push(RtrmSection {
            name: name.to_string(),
            dtype: FieldDtype::F32,
            shape: shape.clone(),
            byte_offset: offset,
            byte_len: (data.len() * 4) as u64,
        });
    }
    let payload_pad = (RTRM_ALIGNMENT - (payload.len() % RTRM_ALIGNMENT)) % RTRM_ALIGNMENT;
    payload.resize(payload.len() + payload_pad, 0u8);

    let ext = ExtendedManifest {
        base: RtrmManifest {
            model_name: model_name.to_string(),
            feature_schema_hash: feature_schema_hash.to_string(),
            x_mask_polarity,
            student_nu,
            attribution: attribution.to_string(),
            model_card: model_card.to_string(),
            has_cancel_lgbm_ast,
            sections,
        },
        model_spec: model_spec.clone(),
        feature_schema: feature_schema.cloned(),
    };
    let mut manifest_bytes = serde_json::to_vec(&ext)?;
    let man_pad = (RTRM_ALIGNMENT - (manifest_bytes.len() % RTRM_ALIGNMENT)) % RTRM_ALIGNMENT;
    manifest_bytes.resize(manifest_bytes.len() + man_pad, b' ');

    let payload_crc32c = crc32c_fast(&payload);
    let payload_sha256 = sha256_bytes(&payload);
    let header = RtrmHeader {
        version: RTRM_VERSION,
        student_nu,
        manifest_len: manifest_bytes.len() as u64,
        payload_len: payload.len() as u64,
        payload_crc32c,
        flags: 0,
        payload_sha256,
    };
    let header_bytes = header.encode()?;

    let mut out = Vec::with_capacity(
        RTRM_HEADER_SIZE + manifest_bytes.len() + payload.len() + RTRM_TRAILER_SIZE,
    );
    out.extend_from_slice(&header_bytes);
    out.extend_from_slice(&manifest_bytes);
    out.extend_from_slice(&payload);

    let sig = signing_key.sign(&out);
    let trailer = RtrmTrailer {
        ed25519_sig: sig.to_bytes(),
        payload_crc32c,
        payload_sha256,
    };
    out.extend_from_slice(&trailer.encode());
    Ok(out)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    #[test]
    fn crc32c_fast_matches_rtr_core() {
        assert_eq!(crc32c_fast(b"123456789"), 0xE306_9283);
        let sample = b"resilient transit router castagnoli crc32c lut check 12345";
        assert_eq!(crc32c_fast(sample), rtr_core::crc32c(sample));
    }

    #[test]
    fn unaligned_payload_len_rejected() {
        let sk = SigningKey::from_bytes(&[7u8; 32]);
        let vk = sk.verifying_key();
        let manifest_bytes = vec![b' '; RTRM_ALIGNMENT];
        let payload = vec![0u8; 63]; // not 64-byte aligned
        let crc = crc32c_fast(&payload);
        let sha = sha256_bytes(&payload);
        let header = RtrmHeader {
            version: RTRM_VERSION,
            student_nu: StudentNu::GAUSSIAN_SENTINEL,
            manifest_len: manifest_bytes.len() as u64,
            payload_len: payload.len() as u64,
            payload_crc32c: crc,
            flags: 0,
            payload_sha256: sha,
        };
        let mut buf = Vec::new();
        buf.extend_from_slice(&header.encode().unwrap());
        buf.extend_from_slice(&manifest_bytes);
        buf.extend_from_slice(&payload);
        let trailer = RtrmTrailer {
            ed25519_sig: [0u8; 64],
            payload_crc32c: crc,
            payload_sha256: sha,
        };
        buf.extend_from_slice(&trailer.encode());
        let err = load_rtrm_v2(&buf, &vk, None, None).unwrap_err();
        assert!(err.to_string().contains("64-byte aligned"), "got: {err}");
    }
}
