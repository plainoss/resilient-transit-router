//! `.rtrm` v2 container packing, Ed25519 signing/verification, and leak checking.
//!
//! Binary layout (matches `rtr-core::schema` and `rtr-ml`'s loader):
//! `header[128] || manifest_json[manifest_len] || payload[payload_len] || trailer[100]`
//!
//! - `manifest_len % 64 == 0` when packed (padded with trailing ASCII spaces).
//! - `RtrmSection.byte_offset` and `byte_len` are relative to the start of
//!   `payload`, with `byte_offset % 64 == 0` and `byte_offset + byte_len <= payload_len`.
//! - Signature is plain RFC 8032 Ed25519 (not prehashed) over
//!   `header[0..128] || manifest_bytes || payload_bytes`.
//! - Key files contain a raw 32-byte key OR 64 hex chars (whitespace trimmed).
//! - Key material is never logged or included in error messages.

use std::collections::BTreeSet;
use std::path::Path;

use ed25519_dalek::{Signature, Signer, SigningKey, VerifyingKey};
use serde::Serialize;

use rtr_core::{
    COMMERCIAL_GATED_TAG, RTRM_ALIGNMENT, RTRM_HEADER_SIZE, RTRM_TRAILER_SIZE, RTRM_VERSION,
    RtrmHeader, RtrmManifest, RtrmTrailer, crc32c, sha256_bytes, sha256_hex,
};

use crate::error::{CliError, CliResult};
use crate::util::{read_file, write_file, write_secret_file};

/// Required attribution substrings for open `.rtrm` v2 release bundles.
pub const REQUIRED_ATTRIBUTION_TOKENS: &[&str] = &["CC BY-SA 4.0", "ODbL"];

/// Parsed zero-copy view over a complete `.rtrm` v2 bundle (with trailer).
#[derive(Debug)]
pub struct ParsedBundle<'a> {
    pub header: RtrmHeader,
    pub header_bytes: &'a [u8],
    pub manifest: RtrmManifest,
    pub manifest_bytes: &'a [u8],
    pub payload_bytes: &'a [u8],
    pub trailer: RtrmTrailer,
}

/// Summary returned by [`verify_bundle`].
#[derive(Debug, Clone, Serialize)]
pub struct VerifyReport {
    pub valid: bool,
    pub model_name: String,
    pub feature_schema_hash: String,
    pub manifest_len: u64,
    pub payload_len: u64,
    pub payload_sha256: String,
    pub section_count: usize,
    pub student_nu: f32,
}

/// A single leak-check finding. Never contains matched secret values.
#[derive(Debug, Clone, Serialize)]
pub struct LeakFinding {
    pub rule: String,
    pub location: String,
    pub byte_offset: Option<usize>,
    pub detail: String,
}

/// Result of running `leak-check` against a bundle or manifest.
#[derive(Debug, Clone, Serialize)]
pub struct LeakReport {
    pub clean: bool,
    pub attribution_ok: bool,
    pub scanned_bytes: usize,
    pub findings: Vec<LeakFinding>,
}

/// Parses and validates an `.rtrm` v2 bundle including its 100-byte trailer.
pub fn parse_bundle(bytes: &[u8]) -> CliResult<ParsedBundle<'_>> {
    let header_bytes = bytes
        .get(..RTRM_HEADER_SIZE)
        .ok_or_else(|| CliError::Verify("bundle shorter than 128-byte header".into()))?;
    let header = RtrmHeader::decode(header_bytes)?;

    let manifest_len = usize::try_from(header.manifest_len)
        .map_err(|_| CliError::Verify("manifest_len overflows usize".into()))?;
    let payload_len = usize::try_from(header.payload_len)
        .map_err(|_| CliError::Verify("payload_len overflows usize".into()))?;
    if !manifest_len.is_multiple_of(RTRM_ALIGNMENT) {
        return Err(CliError::Verify(format!(
            "manifest_len {manifest_len} is not {RTRM_ALIGNMENT}-byte aligned"
        )));
    }

    let manifest_end = RTRM_HEADER_SIZE
        .checked_add(manifest_len)
        .ok_or_else(|| CliError::Verify("manifest_end overflow".into()))?;
    let payload_end = manifest_end
        .checked_add(payload_len)
        .ok_or_else(|| CliError::Verify("payload_end overflow".into()))?;
    let expected_total = payload_end
        .checked_add(RTRM_TRAILER_SIZE)
        .ok_or_else(|| CliError::Verify("bundle length overflow".into()))?;

    if bytes.len() != expected_total {
        return Err(CliError::Verify(format!(
            "bundle length mismatch: got {}, expected {expected_total}",
            bytes.len()
        )));
    }

    let manifest_bytes = bytes
        .get(RTRM_HEADER_SIZE..manifest_end)
        .ok_or_else(|| CliError::Verify("manifest section truncated".into()))?;
    let payload_bytes = bytes
        .get(manifest_end..payload_end)
        .ok_or_else(|| CliError::Verify("payload section truncated".into()))?;
    let trailer_bytes = bytes
        .get(payload_end..expected_total)
        .ok_or_else(|| CliError::Verify("trailer section truncated".into()))?;

    let manifest: RtrmManifest = serde_json::from_slice(manifest_bytes)?;
    header.verify_manifest_consistency(&manifest, manifest_bytes)?;
    validate_sections(&manifest, header.payload_len)?;
    header.verify_payload_integrity(payload_bytes)?;

    let trailer = RtrmTrailer::decode(trailer_bytes)?;
    if trailer.payload_crc32c != header.payload_crc32c {
        return Err(CliError::Verify(
            "trailer payload_crc32c does not match header".into(),
        ));
    }
    if trailer.payload_sha256 != header.payload_sha256 {
        return Err(CliError::Verify(
            "trailer payload_sha256 does not match header".into(),
        ));
    }

    Ok(ParsedBundle {
        header,
        header_bytes,
        manifest,
        manifest_bytes,
        payload_bytes,
        trailer,
    })
}

fn validate_sections(manifest: &RtrmManifest, payload_len: u64) -> CliResult<()> {
    let mut seen_names = BTreeSet::new();
    let mut spans: Vec<(u64, u64, &str)> = Vec::with_capacity(manifest.sections.len());
    for section in &manifest.sections {
        section.validate()?;
        if !seen_names.insert(section.name.as_str()) {
            return Err(CliError::Verify(format!(
                "duplicate section name {:?}",
                section.name
            )));
        }
        let end = section
            .byte_offset
            .checked_add(section.byte_len)
            .ok_or_else(|| {
                CliError::Verify(format!("section {:?} offset+len overflows", section.name))
            })?;
        if end > payload_len {
            return Err(CliError::Verify(format!(
                "section {:?} range {}..{} exceeds payload_len {payload_len}",
                section.name, section.byte_offset, end
            )));
        }
        spans.push((section.byte_offset, end, section.name.as_str()));
    }
    spans.sort_unstable_by_key(|&(start, _, _)| start);
    let mut prev_end = 0u64;
    for (start, end, name) in spans {
        if start < prev_end {
            return Err(CliError::Verify(format!(
                "section {name:?} overlaps previous section ({start} < {prev_end})"
            )));
        }
        prev_end = end;
    }
    Ok(())
}

/// Validates and packs a manifest JSON buffer (preserving extra keys such as
/// `model_spec` and `feature_schema`) and a payload buffer into an `.rtrm` v2
/// bundle. Manifest bytes are right-padded with ASCII spaces to a 64-byte
/// boundary so the payload always starts 64-byte aligned.
pub fn pack_bundle(
    manifest_json: &[u8],
    payload: &[u8],
    signing_key: Option<&SigningKey>,
) -> CliResult<Vec<u8>> {
    let manifest: RtrmManifest = serde_json::from_slice(manifest_json)?;
    manifest.validate()?;
    validate_sections(&manifest, payload.len() as u64)?;

    let mut manifest_padded = manifest_json.to_vec();
    let rem = manifest_padded.len() % RTRM_ALIGNMENT;
    if rem != 0 {
        let pad = RTRM_ALIGNMENT - rem;
        manifest_padded.resize(manifest_padded.len() + pad, b' ');
    }

    let crc = crc32c(payload);
    let sha = sha256_bytes(payload);
    let header = RtrmHeader {
        version: RTRM_VERSION,
        student_nu: manifest.student_nu,
        manifest_len: manifest_padded.len() as u64,
        payload_len: payload.len() as u64,
        payload_crc32c: crc,
        flags: 0,
        payload_sha256: sha,
    };
    let header_bytes = header.encode()?;
    header.verify_manifest_consistency(&manifest, &manifest_padded)?;

    let sig_bytes = match signing_key {
        Some(sk) => sign_message(sk, &header_bytes, &manifest_padded, payload),
        None => [0u8; 64],
    };
    let trailer = RtrmTrailer {
        ed25519_sig: sig_bytes,
        payload_crc32c: crc,
        payload_sha256: sha,
    };

    let total = RTRM_HEADER_SIZE
        .checked_add(manifest_padded.len())
        .and_then(|n| n.checked_add(payload.len()))
        .and_then(|n| n.checked_add(RTRM_TRAILER_SIZE))
        .ok_or_else(|| CliError::invalid("bundle size overflow"))?;

    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(&header_bytes);
    out.extend_from_slice(&manifest_padded);
    out.extend_from_slice(payload);
    out.extend_from_slice(&trailer.encode());
    Ok(out)
}

/// Computes plain RFC 8032 Ed25519 signature over `header[0..128] || manifest || payload`.
fn sign_message(sk: &SigningKey, header: &[u8], manifest: &[u8], payload: &[u8]) -> [u8; 64] {
    let mut msg = Vec::with_capacity(header.len() + manifest.len() + payload.len());
    msg.extend_from_slice(header);
    msg.extend_from_slice(manifest);
    msg.extend_from_slice(payload);
    sk.sign(&msg).to_bytes()
}

/// Signs an existing `.rtrm` v2 bundle (with or without an existing trailer).
pub fn sign_bundle_bytes(input: &[u8], sk: &SigningKey) -> CliResult<Vec<u8>> {
    let header_bytes = input
        .get(..RTRM_HEADER_SIZE)
        .ok_or_else(|| CliError::Verify("bundle shorter than 128-byte header".into()))?;
    let header = RtrmHeader::decode(header_bytes)?;

    let manifest_len = usize::try_from(header.manifest_len)
        .map_err(|_| CliError::Verify("manifest_len overflows usize".into()))?;
    let payload_len = usize::try_from(header.payload_len)
        .map_err(|_| CliError::Verify("payload_len overflows usize".into()))?;
    if !manifest_len.is_multiple_of(RTRM_ALIGNMENT) {
        return Err(CliError::Verify(format!(
            "manifest_len {manifest_len} is not {RTRM_ALIGNMENT}-byte aligned"
        )));
    }
    let manifest_end = RTRM_HEADER_SIZE
        .checked_add(manifest_len)
        .ok_or_else(|| CliError::Verify("manifest_end overflow".into()))?;
    let payload_end = manifest_end
        .checked_add(payload_len)
        .ok_or_else(|| CliError::Verify("payload_end overflow".into()))?;
    let with_trailer = payload_end
        .checked_add(RTRM_TRAILER_SIZE)
        .ok_or_else(|| CliError::Verify("bundle length overflow".into()))?;

    if input.len() != payload_end && input.len() != with_trailer {
        return Err(CliError::Verify(format!(
            "unexpected bundle length {}: expected {payload_end} (unsigned) or {with_trailer} (with trailer)",
            input.len()
        )));
    }

    let manifest_bytes = input
        .get(RTRM_HEADER_SIZE..manifest_end)
        .ok_or_else(|| CliError::Verify("manifest truncated".into()))?;
    let payload_bytes = input
        .get(manifest_end..payload_end)
        .ok_or_else(|| CliError::Verify("payload truncated".into()))?;

    let manifest: RtrmManifest = serde_json::from_slice(manifest_bytes)?;
    header.verify_manifest_consistency(&manifest, manifest_bytes)?;
    validate_sections(&manifest, header.payload_len)?;
    header.verify_payload_integrity(payload_bytes)?;

    let sig = sign_message(sk, header_bytes, manifest_bytes, payload_bytes);
    let trailer = RtrmTrailer {
        ed25519_sig: sig,
        payload_crc32c: header.payload_crc32c,
        payload_sha256: header.payload_sha256,
    };

    let mut out = Vec::with_capacity(with_trailer);
    out.extend_from_slice(header_bytes);
    out.extend_from_slice(manifest_bytes);
    out.extend_from_slice(payload_bytes);
    out.extend_from_slice(&trailer.encode());
    Ok(out)
}

/// Verifies integrity and strict RFC 8032 Ed25519 signature of a bundle.
pub fn verify_bundle_bytes(bytes: &[u8], pk: &VerifyingKey) -> CliResult<VerifyReport> {
    let parsed = parse_bundle(bytes)?;
    let mut msg = Vec::with_capacity(
        parsed.header_bytes.len() + parsed.manifest_bytes.len() + parsed.payload_bytes.len(),
    );
    msg.extend_from_slice(parsed.header_bytes);
    msg.extend_from_slice(parsed.manifest_bytes);
    msg.extend_from_slice(parsed.payload_bytes);

    let sig = Signature::from_bytes(&parsed.trailer.ed25519_sig);
    pk.verify_strict(&msg, &sig)
        .map_err(|_| CliError::Signature("Ed25519 signature does not verify".into()))?;

    Ok(VerifyReport {
        valid: true,
        model_name: parsed.manifest.model_name,
        feature_schema_hash: parsed.manifest.feature_schema_hash,
        manifest_len: parsed.header.manifest_len,
        payload_len: parsed.header.payload_len,
        payload_sha256: sha256_hex(parsed.payload_bytes),
        section_count: parsed.manifest.sections.len(),
        student_nu: parsed.header.student_nu.get(),
    })
}

/// Signs bundle file at `input` and writes signed bundle to `output`.
pub fn sign_bundle_file(input: &Path, output: &Path, sk: &SigningKey) -> CliResult<()> {
    let data = read_file(input)?;
    let signed = sign_bundle_bytes(&data, sk)?;
    write_file(output, &signed)
}

/// Verifies bundle file at `input` against `pk`.
pub fn verify_bundle_file(input: &Path, pk: &VerifyingKey) -> CliResult<VerifyReport> {
    let data = read_file(input)?;
    verify_bundle_bytes(&data, pk)
}

/// Parses a 32-byte Ed25519 key from raw bytes or trimmed 64-char hex.
/// Error messages never echo the input bytes.
pub fn decode_key_32(raw: &[u8], kind: &str) -> CliResult<[u8; 32]> {
    if raw.len() == 32 {
        let arr: [u8; 32] = raw
            .try_into()
            .map_err(|_| CliError::Key(format!("invalid {kind} key length")))?;
        return Ok(arr);
    }
    let text = std::str::from_utf8(raw)
        .map_err(|_| CliError::Key(format!("{kind} key must be 32 raw bytes or 64 hex chars")))?;
    let trimmed = text.trim();
    if trimmed.len() != 64 {
        return Err(CliError::Key(format!(
            "{kind} key must be 32 raw bytes or 64 hex chars"
        )));
    }
    let decoded =
        hex::decode(trimmed).map_err(|_| CliError::Key(format!("{kind} key is not valid hex")))?;
    let arr: [u8; 32] = decoded
        .try_into()
        .map_err(|_| CliError::Key(format!("invalid decoded {kind} key length")))?;
    Ok(arr)
}

/// Loads a key from either `key_file` or env var `key_env` (never both logged).
pub fn load_key_bytes(
    key_file: Option<&Path>,
    key_env: Option<&str>,
    kind: &str,
) -> CliResult<[u8; 32]> {
    match (key_file, key_env) {
        (Some(path), None) => {
            let raw = read_file(path)?;
            decode_key_32(&raw, kind)
        }
        (None, Some(var_name)) => {
            let val = std::env::var(var_name)
                .map_err(|_| CliError::Key(format!("env var {var_name} is not set")))?;
            decode_key_32(val.as_bytes(), kind)
        }
        (Some(_), Some(_)) => Err(CliError::Key(
            "pass either key file or key env var, not both".into(),
        )),
        (None, None) => Err(CliError::Key(format!(
            "missing {kind} key: pass --key-file or --key-env"
        ))),
    }
}

/// Loads an Ed25519 signing key (32-byte seed) without logging key material.
pub fn load_signing_key(key_file: Option<&Path>, key_env: Option<&str>) -> CliResult<SigningKey> {
    let seed = load_key_bytes(key_file, key_env, "signing")?;
    Ok(SigningKey::from_bytes(&seed))
}

/// Loads an Ed25519 verifying (public) key without logging key material.
pub fn load_verifying_key(
    key_file: Option<&Path>,
    key_env: Option<&str>,
) -> CliResult<VerifyingKey> {
    let bytes = load_key_bytes(key_file, key_env, "public")?;
    VerifyingKey::from_bytes(&bytes)
        .map_err(|_| CliError::Key("invalid Ed25519 public key point".into()))
}

/// Generates a test-only Ed25519 keypair and writes secret (32-byte seed) and
/// public key files. Uses hex encoding when `hex_format` is true, raw bytes otherwise.
pub fn keygen_to_files(secret_out: &Path, public_out: &Path, hex_format: bool) -> CliResult<()> {
    let mut seed = [0u8; 32];
    getrandom::getrandom(&mut seed)
        .map_err(|e| CliError::Key(format!("OS randomness failed: {e}")))?;
    let sk = SigningKey::from_bytes(&seed);
    let pk = sk.verifying_key();

    if hex_format {
        let mut s_hex = hex::encode(seed);
        s_hex.push('\n');
        let mut p_hex = hex::encode(pk.to_bytes());
        p_hex.push('\n');
        write_secret_file(secret_out, s_hex.as_bytes())?;
        write_file(public_out, p_hex.as_bytes())?;
    } else {
        write_secret_file(secret_out, &seed)?;
        write_file(public_out, &pk.to_bytes())?;
    }
    Ok(())
}

/// Scans manifest JSON (or raw bundle bytes) for leaked local paths, secret
/// markers, private bucket references, `commercial_gated`, and missing
/// `CC BY-SA 4.0 / ODbL` attribution.
pub fn leak_check_file(path: &Path) -> CliResult<LeakReport> {
    let bytes = read_file(path)?;
    leak_check_bytes(&bytes)
}

/// Scans either a full `.rtrm` v2 bundle (extracting its manifest) or raw
/// manifest UTF-8 text.
pub fn leak_check_bytes(bytes: &[u8]) -> CliResult<LeakReport> {
    let (manifest_bytes, is_bundle) = if bytes.get(..8) == Some(&rtr_core::RTRM_MAGIC[..]) {
        let parsed = parse_bundle(bytes)?;
        (parsed.manifest_bytes, true)
    } else {
        (bytes, false)
    };

    let text = std::str::from_utf8(manifest_bytes)
        .map_err(|_| CliError::Verify("manifest bytes are not valid UTF-8".into()))?;
    let mut findings = Vec::new();

    match serde_json::from_str::<serde_json::Value>(text) {
        Ok(val) => scan_json_value_for_leaks(&val, "manifest", &mut findings),
        Err(e) if is_bundle => return Err(CliError::Json(e.to_string())),
        Err(_) => scan_text_for_leaks(text, "manifest", &mut findings),
    }

    let attribution_ok = match serde_json::from_str::<RtrmManifest>(text) {
        Ok(manifest) => {
            let missing: Vec<&str> = REQUIRED_ATTRIBUTION_TOKENS
                .iter()
                .copied()
                .filter(|tok| !manifest.attribution.contains(tok))
                .collect();
            if missing.is_empty() {
                true
            } else {
                findings.push(LeakFinding {
                    rule: "missing_attribution".into(),
                    location: "manifest.attribution".into(),
                    byte_offset: None,
                    detail: format!(
                        "attribution must contain CC BY-SA 4.0 and ODbL; missing: {}",
                        missing.join(", ")
                    ),
                });
                false
            }
        }
        Err(e) if is_bundle => {
            return Err(CliError::Json(e.to_string()));
        }
        Err(_) => {
            let missing: Vec<&str> = REQUIRED_ATTRIBUTION_TOKENS
                .iter()
                .copied()
                .filter(|tok| !text.contains(tok))
                .collect();
            if missing.is_empty() {
                true
            } else {
                findings.push(LeakFinding {
                    rule: "missing_attribution".into(),
                    location: "manifest".into(),
                    byte_offset: None,
                    detail: format!(
                        "text must contain CC BY-SA 4.0 and ODbL; missing: {}",
                        missing.join(", ")
                    ),
                });
                false
            }
        }
    };

    Ok(LeakReport {
        clean: findings.is_empty(),
        attribution_ok,
        scanned_bytes: manifest_bytes.len(),
        findings,
    })
}

fn scan_json_value_for_leaks(
    val: &serde_json::Value,
    location: &str,
    findings: &mut Vec<LeakFinding>,
) {
    match val {
        serde_json::Value::String(s) => scan_text_for_leaks(s, location, findings),
        serde_json::Value::Array(items) => {
            for (i, item) in items.iter().enumerate() {
                scan_json_value_for_leaks(item, &format!("{location}[{i}]"), findings);
            }
        }
        serde_json::Value::Object(map) => {
            for (k, v) in map {
                let before = findings.len();
                scan_text_for_leaks(k, &format!("{location}[key]"), findings);
                let key_loc = if findings.len() > before {
                    format!("{location}.<redacted-key>")
                } else {
                    format!("{location}.{k}")
                };
                scan_json_value_for_leaks(v, &key_loc, findings);
            }
        }
        serde_json::Value::Null | serde_json::Value::Bool(_) | serde_json::Value::Number(_) => {}
    }
}

fn scan_text_for_leaks(text: &str, location: &str, findings: &mut Vec<LeakFinding>) {
    // Derived from pipeline/release/package_rtrm.py and pipeline/eu_feeds/registry.py:433.
    const EXACT_RULES: &[(&str, &str)] = &[
        ("local_path_macos", "/Users/"),
        ("local_path_linux", "/home/"),
        ("aws_access_key_prefix", "AKIA"),
        ("secret_marker", "SECRET"),
        ("aws_secret_env", "AWS_SECRET_ACCESS_KEY"),
        ("cloudflare_token_env", "CLOUDFLARE_API_TOKEN"),
        ("commercial_gated", COMMERCIAL_GATED_TAG),
    ];

    for &(rule, pattern) in EXACT_RULES {
        if let Some(offset) = text.find(pattern) {
            findings.push(LeakFinding {
                rule: rule.into(),
                location: location.into(),
                byte_offset: Some(offset),
                detail: format!("forbidden token {pattern:?} present"),
            });
        }
    }

    let lower = text.to_ascii_lowercase();
    const CASE_INSENSITIVE_BUCKET_RULES: &[(&str, &str)] = &[
        ("private_bucket_r2_private", "r2_private"),
        ("private_bucket_r2_endpoint", "r2.cloudflarestorage.com"),
        ("private_bucket_s3_uri", "s3://"),
        ("private_bucket_gs_uri", "gs://"),
        ("private_bucket_r2_uri", "r2://"),
        ("private_bucket_name", "private-bucket"),
        ("private_bucket_name", "private_bucket"),
    ];
    for &(rule, pattern) in CASE_INSENSITIVE_BUCKET_RULES {
        if let Some(offset) = lower.find(pattern) {
            findings.push(LeakFinding {
                rule: rule.into(),
                location: location.into(),
                byte_offset: Some(offset),
                detail: format!("private bucket pattern {pattern:?} present"),
            });
        }
    }

    if lower.contains(COMMERCIAL_GATED_TAG) && !text.contains(COMMERCIAL_GATED_TAG) {
        findings.push(LeakFinding {
            rule: "commercial_gated".into(),
            location: location.into(),
            byte_offset: lower.find(COMMERCIAL_GATED_TAG),
            detail: "forbidden case-variant of commercial_gated present".into(),
        });
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]
mod tests {
    use super::*;
    use rtr_core::{FieldDtype, RtrmSection, StudentNu, XMaskPolarity};

    fn sample_manifest_json(attribution: &str, extra: Option<(&str, &str)>) -> Vec<u8> {
        let mut obj = serde_json::json!({
            "model_name": "rtrm_v2_test",
            "feature_schema_hash": sha256_hex(b"schema-v2"),
            "x_mask_polarity": XMaskPolarity::OneIsPresentZeroIsMissing,
            "student_nu": 4.5_f32,
            "attribution": attribution,
            "model_card": "synthetic test card",
            "has_cancel_lgbm_ast": false,
            "sections": [
                {
                    "name": "w0",
                    "dtype": FieldDtype::F32,
                    "shape": [16],
                    "byte_offset": 0,
                    "byte_len": 64
                }
            ],
            "model_spec": {"layers": 3, "hidden": 64}
        });
        if let Some((k, v)) = extra {
            obj[k] = serde_json::Value::String(v.to_string());
        }
        serde_json::to_vec(&obj).unwrap()
    }

    fn fixed_signing_key(byte: u8) -> SigningKey {
        SigningKey::from_bytes(&[byte; 32])
    }

    #[test]
    fn pack_sign_verify_roundtrip_and_tamper_rejection() {
        let sk = fixed_signing_key(7);
        let pk = sk.verifying_key();
        let manifest = sample_manifest_json("CC BY-SA 4.0 / ODbL v1.0", None);
        let payload = vec![0xABu8; 64];

        let bundle = pack_bundle(&manifest, &payload, Some(&sk)).unwrap();
        let parsed = parse_bundle(&bundle).unwrap();
        assert_eq!(parsed.header.manifest_len as usize % RTRM_ALIGNMENT, 0);
        // Extra manifest key from @ml is preserved untouched.
        let val: serde_json::Value = serde_json::from_slice(parsed.manifest_bytes).unwrap();
        assert_eq!(val["model_spec"]["layers"], 3);

        let report = verify_bundle_bytes(&bundle, &pk).unwrap();
        assert!(report.valid);
        assert_eq!(report.model_name, "rtrm_v2_test");
        assert_eq!(report.section_count, 1);

        // Wrong key fails.
        let other_pk = fixed_signing_key(8).verifying_key();
        assert!(verify_bundle_bytes(&bundle, &other_pk).is_err());

        // Flip 1 bit in payload -> fails.
        let mut bad_payload = bundle.clone();
        let idx = RTRM_HEADER_SIZE + parsed.header.manifest_len as usize + 5;
        bad_payload[idx] ^= 0x01;
        assert!(verify_bundle_bytes(&bad_payload, &pk).is_err());

        // Flip 1 bit in manifest padding -> fails signature even though JSON still parses.
        let mut bad_manifest = bundle.clone();
        bad_manifest[RTRM_HEADER_SIZE + parsed.header.manifest_len as usize - 1] = b'\n';
        assert!(verify_bundle_bytes(&bad_manifest, &pk).is_err());

        // Flip 1 bit in header student_nu -> fails.
        let mut bad_header = bundle.clone();
        bad_header[12] ^= 0x01;
        assert!(verify_bundle_bytes(&bad_header, &pk).is_err());
    }

    #[test]
    fn sign_unsigned_bundle_and_re_sign() {
        let sk = fixed_signing_key(11);
        let pk = sk.verifying_key();
        let manifest = sample_manifest_json("CC BY-SA 4.0 / ODbL", None);
        let payload = vec![1u8; 64];

        let zero_signed = pack_bundle(&manifest, &payload, None).unwrap();
        assert!(verify_bundle_bytes(&zero_signed, &pk).is_err());

        let signed = sign_bundle_bytes(&zero_signed, &sk).unwrap();
        assert!(verify_bundle_bytes(&signed, &pk).unwrap().valid);

        // Also accepts trailer-less input.
        let no_trailer = &zero_signed[..zero_signed.len() - RTRM_TRAILER_SIZE];
        let signed2 = sign_bundle_bytes(no_trailer, &sk).unwrap();
        assert_eq!(signed, signed2);
    }

    #[test]
    fn key_decoding_supports_raw_and_hex_and_never_leaks_value() {
        let seed = [0x5Au8; 32];
        assert_eq!(decode_key_32(&seed, "signing").unwrap(), seed);
        let hex_with_ws = format!("  {}\n", hex::encode(seed));
        assert_eq!(
            decode_key_32(hex_with_ws.as_bytes(), "signing").unwrap(),
            seed
        );
        let bad = b"super-secret-bad-key-value-1234567";
        let err = decode_key_32(bad, "signing").unwrap_err().to_string();
        assert!(!err.contains("super-secret"));
    }

    #[test]
    fn keygen_roundtrip_hex_and_raw() {
        let dir = crate::util::testutil::TempDir::new("keygen");
        for is_hex in [false, true] {
            let sk_p = dir.path().join(format!("sk_{is_hex}.key"));
            let pk_p = dir.path().join(format!("pk_{is_hex}.key"));
            keygen_to_files(&sk_p, &pk_p, is_hex).unwrap();
            let sk = load_signing_key(Some(&sk_p), None).unwrap();
            let pk = load_verifying_key(Some(&pk_p), None).unwrap();
            assert_eq!(sk.verifying_key(), pk);
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let mode = std::fs::metadata(&sk_p).unwrap().permissions().mode() & 0o777;
                assert_eq!(mode, 0o600);
            }
        }
    }

    #[test]
    fn unaligned_manifest_and_duplicate_or_overlapping_sections_rejected() {
        // Duplicate section names.
        let dup = RtrmManifest {
            model_name: "dup".into(),
            feature_schema_hash: sha256_hex(b"s"),
            x_mask_polarity: XMaskPolarity::OneIsPresentZeroIsMissing,
            student_nu: StudentNu::GAUSSIAN_SENTINEL,
            attribution: "CC BY-SA 4.0 / ODbL".into(),
            model_card: "x".into(),
            has_cancel_lgbm_ast: false,
            sections: vec![
                RtrmSection {
                    name: "w0".into(),
                    dtype: FieldDtype::F32,
                    shape: vec![16],
                    byte_offset: 0,
                    byte_len: 64,
                },
                RtrmSection {
                    name: "w0".into(),
                    dtype: FieldDtype::F32,
                    shape: vec![16],
                    byte_offset: 64,
                    byte_len: 64,
                },
            ],
        };
        let dup_bytes = serde_json::to_vec(&dup).unwrap();
        assert!(pack_bundle(&dup_bytes, &[0u8; 128], None).is_err());

        // Overlapping section spans.
        let ov = RtrmManifest {
            sections: vec![
                RtrmSection {
                    name: "a".into(),
                    dtype: FieldDtype::F32,
                    shape: vec![32],
                    byte_offset: 0,
                    byte_len: 128,
                },
                RtrmSection {
                    name: "b".into(),
                    dtype: FieldDtype::F32,
                    shape: vec![16],
                    byte_offset: 64,
                    byte_len: 64,
                },
            ],
            ..dup
        };
        let ov_bytes = serde_json::to_vec(&ov).unwrap();
        assert!(pack_bundle(&ov_bytes, &[0u8; 128], None).is_err());

        // Unaligned manifest_len rejected by parse_bundle and sign_bundle_bytes.
        let sk = fixed_signing_key(3);
        let manifest_raw = sample_manifest_json("CC BY-SA 4.0 / ODbL", None);
        let mut unaligned = manifest_raw.clone();
        if unaligned.len().is_multiple_of(RTRM_ALIGNMENT) {
            unaligned.push(b' ');
        }
        let payload = vec![0u8; 64];
        let crc = crc32c(&payload);
        let sha = sha256_bytes(&payload);
        let hdr = RtrmHeader {
            version: RTRM_VERSION,
            student_nu: StudentNu::new(4.5).unwrap(),
            manifest_len: unaligned.len() as u64,
            payload_len: payload.len() as u64,
            payload_crc32c: crc,
            flags: 0,
            payload_sha256: sha,
        };
        let mut raw_bundle = Vec::new();
        raw_bundle.extend_from_slice(&hdr.encode().unwrap());
        raw_bundle.extend_from_slice(&unaligned);
        raw_bundle.extend_from_slice(&payload);
        let trailer = RtrmTrailer {
            ed25519_sig: [0u8; 64],
            payload_crc32c: crc,
            payload_sha256: sha,
        };
        raw_bundle.extend_from_slice(&trailer.encode());
        assert!(parse_bundle(&raw_bundle).is_err());
        assert!(sign_bundle_bytes(&raw_bundle, &sk).is_err());
    }

    #[test]
    fn leak_check_detects_json_escaped_values_and_keys() {
        let escaped_cases = [
            (
                r#"{"attribution":"CC BY-SA 4.0 / ODbL","model_card":"\/Users\/alice\/file"}"#,
                "local_path_macos",
            ),
            (
                r#"{"attribution":"CC BY-SA 4.0 / ODbL","model_card":"\u002fhome/bob/data"}"#,
                "local_path_linux",
            ),
            (
                r#"{"attribution":"CC BY-SA 4.0 / ODbL","model_card":"commercial\u005fgated"}"#,
                "commercial_gated",
            ),
            (
                r#"{"attribution":"CC BY-SA 4.0 / ODbL","commercial\u005fgated":"x"}"#,
                "commercial_gated",
            ),
            (
                r#"{"attribution":"CC BY-SA 4.0 / ODbL","nested":[{"k":"\u002fUsers\u002fsecret"}]}"#,
                "local_path_macos",
            ),
        ];
        for (raw, expected_rule) in escaped_cases {
            let r = leak_check_bytes(raw.as_bytes()).unwrap();
            assert!(!r.clean, "expected escaped leak for {raw}");
            assert!(
                r.findings.iter().any(|f| f.rule == expected_rule),
                "expected {expected_rule} in {:?} for {raw}",
                r.findings
            );
        }
        // Secret in an object key must not leak into nested finding location strings.
        let nested_key =
            r#"{"attribution":"CC BY-SA 4.0 / ODbL","AKIA1234567890EXAMPLE":"\/Users\/alice"}"#;
        let nr = leak_check_bytes(nested_key.as_bytes()).unwrap();
        assert!(!nr.clean);
        for f in &nr.findings {
            assert!(!f.location.contains("1234567890"));
        }
    }

    #[test]
    fn section_out_of_bounds_rejected() {
        let m = RtrmManifest {
            model_name: "bad".into(),
            feature_schema_hash: sha256_hex(b"s"),
            x_mask_polarity: XMaskPolarity::OneIsPresentZeroIsMissing,
            student_nu: StudentNu::GAUSSIAN_SENTINEL,
            attribution: "CC BY-SA 4.0 / ODbL".into(),
            model_card: "x".into(),
            has_cancel_lgbm_ast: false,
            sections: vec![RtrmSection {
                name: "too_big".into(),
                dtype: FieldDtype::F32,
                shape: vec![64],
                byte_offset: 64,
                byte_len: 128,
            }],
        };
        let bytes = serde_json::to_vec(&m).unwrap();
        assert!(pack_bundle(&bytes, &[0u8; 64], None).is_err());
    }

    #[test]
    fn leak_check_accepts_clean_and_flags_all_patterns() {
        let clean = sample_manifest_json("CC BY-SA 4.0 / ODbL v1.0", None);
        let rep = leak_check_bytes(&clean).unwrap();
        assert!(rep.clean, "{:?}", rep.findings);
        assert!(rep.attribution_ok);

        let cases = [
            ("/Users/alice/data", "local_path_macos"),
            ("/home/bob/models", "local_path_linux"),
            ("AKIA1234567890EXAMPLE", "aws_access_key_prefix"),
            ("MY_SECRET_VAL", "secret_marker"),
            ("r2_private/models", "private_bucket_r2_private"),
            (
                "https://acct.r2.cloudflarestorage.com/x",
                "private_bucket_r2_endpoint",
            ),
            ("s3://my-bucket/key", "private_bucket_s3_uri"),
            ("gs://my-bucket/key", "private_bucket_gs_uri"),
            ("commercial_gated payload", "commercial_gated"),
        ];
        for (val, expected_rule) in cases {
            let m = sample_manifest_json("CC BY-SA 4.0 / ODbL", Some(("model_card", val)));
            let r = leak_check_bytes(&m).unwrap();
            assert!(!r.clean, "expected leak for {val}");
            assert!(
                r.findings.iter().any(|f| f.rule == expected_rule),
                "expected {expected_rule} in {:?}",
                r.findings
            );
            // Findings must never echo raw secret text.
            for f in &r.findings {
                assert!(!f.detail.contains("1234567890"));
            }
        }

        // Missing attribution flagged.
        let no_attr = sample_manifest_json("MIT", None);
        let r = leak_check_bytes(&no_attr).unwrap();
        assert!(!r.clean);
        assert!(!r.attribution_ok);
    }
}
