use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::{Result, RtrError};
use crate::time::EpochSec;

/// `.rtrm` v2 fixed magic bytes (`"RTRMV2\0\0"`).
pub const RTRM_MAGIC: [u8; 8] = *b"RTRMV2\0\0";
/// Current `.rtrm` container format version.
pub const RTRM_VERSION: u32 = 2;
/// Mandatory byte alignment for all `.rtrm` v2 tensor sections.
pub const RTRM_ALIGNMENT: usize = 64;
/// Fixed little-endian `.rtrm` v2 header size (exact multiple of 64 bytes).
pub const RTRM_HEADER_SIZE: usize = 128;
/// Fixed trailing envelope size: `ed25519_sig[64] || payload_crc32c[4] || payload_sha256[32]`.
pub const RTRM_TRAILER_SIZE: usize = 100;

/// Computes SHA-256 digest bytes using the pure-Rust `sha2` crate.
pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let digest = Sha256::digest(data);
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest);
    out
}

/// Computes lowercase hex-encoded SHA-256 digest string.
pub fn sha256_hex(data: &[u8]) -> String {
    hex::encode(sha256_bytes(data))
}

/// Pure-Rust CRC32C (Castagnoli, polynomial `0x82F63B78`, reflected).
///
/// Matches RFC 3720 check value `0xE3069283` for `"123456789"`.
pub fn crc32c(data: &[u8]) -> u32 {
    const POLY: u32 = 0x82F6_3B78;
    let mut crc: u32 = 0xFFFF_FFFF;
    for &byte in data {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            let mask = 0u32.wrapping_sub(crc & 1);
            crc = (crc >> 1) ^ (POLY & mask);
        }
    }
    !crc
}

/// Explicit `x_mask` polarity eliminating silent train/serve mask inversions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum XMaskPolarity {
    /// `train_rtrm_bakeoff` convention: `1.0` = finite/present, `0.0` = missing/NaN.
    OneIsPresentZeroIsMissing,
    /// Inverted convention: `1.0` = missing/NaN, `0.0` = finite/present.
    OneIsMissingZeroIsPresent,
}

/// Canonical scalar dtype shared by `FeatureSchema` and `SILVER_SCHEMA`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FieldDtype {
    F32,
    F16,
    I8,
    I32,
    I64,
    Bool,
    Utf8,
}

/// Single feature descriptor inside a [`FeatureSchema`].
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct FeatureField {
    pub name: String,
    pub dtype: FieldDtype,
    pub nullable: bool,
}

/// Versioned model feature schema with deterministic SHA-256 hash.
///
/// Canonical hash input (for Python exporter parity in Stage 3) is compact
/// UTF-8 JSON with no extra whitespace and exact field order:
/// `{"schema_version":<u32>,"x_mask_polarity":"<snake_case>","num_fields":[...],"mask_fields":[...],"cat_fields":[...]}`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FeatureSchema {
    pub schema_version: u32,
    pub x_mask_polarity: XMaskPolarity,
    pub num_fields: Vec<FeatureField>,
    pub mask_fields: Vec<String>,
    pub cat_fields: Vec<String>,
}

impl FeatureSchema {
    pub fn validate(&self) -> Result<()> {
        if self.schema_version == 0 {
            return Err(RtrError::InvalidSchema {
                reason: "schema_version must be >= 1".to_string(),
            });
        }
        let mut seen = BTreeSet::new();
        for f in &self.num_fields {
            if f.name.trim().is_empty() {
                return Err(RtrError::InvalidSchema {
                    reason: "feature field name must not be empty".to_string(),
                });
            }
            if !seen.insert(f.name.as_str()) {
                return Err(RtrError::InvalidSchema {
                    reason: format!("duplicate feature field {:?}", f.name),
                });
            }
        }
        let mut seen_mask = BTreeSet::new();
        for m in &self.mask_fields {
            if m.trim().is_empty() || !seen_mask.insert(m.as_str()) {
                return Err(RtrError::InvalidSchema {
                    reason: format!("invalid or duplicate mask field {m:?}"),
                });
            }
            if !seen.contains(m.as_str()) {
                return Err(RtrError::InvalidSchema {
                    reason: format!("mask field {m:?} must reference a field in num_fields"),
                });
            }
        }
        let mut seen_cat = BTreeSet::new();
        for c in &self.cat_fields {
            if c.trim().is_empty() || !seen_cat.insert(c.as_str()) {
                return Err(RtrError::InvalidSchema {
                    reason: format!("invalid or duplicate cat field {c:?}"),
                });
            }
        }
        Ok(())
    }

    /// Computes a canonical deterministic SHA-256 hash of the validated schema.
    pub fn schema_hash(&self) -> Result<[u8; 32]> {
        self.validate()?;
        let canonical =
            serde_json::to_vec(self).map_err(|e| RtrError::Serialization(e.to_string()))?;
        Ok(sha256_bytes(&canonical))
    }

    pub fn schema_hash_hex(&self) -> Result<String> {
        Ok(hex::encode(self.schema_hash()?))
    }
}

/// Static column descriptor for Silver Parquet (`rt_deltas`, `zstd-3`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SilverField {
    pub name: &'static str,
    pub dtype: FieldDtype,
    pub nullable: bool,
}

/// Exact 17-column Silver schema matching `pipeline/archiver/schema.py::SILVER_SCHEMA`.
pub const SILVER_SCHEMA: &[SilverField] = &[
    SilverField {
        name: "pred_sec",
        dtype: FieldDtype::I32,
        nullable: true,
    },
    SilverField {
        name: "actual_sec",
        dtype: FieldDtype::I32,
        nullable: true,
    },
    SilverField {
        name: "delay_mod60_sec",
        dtype: FieldDtype::I8,
        nullable: true,
    },
    SilverField {
        name: "obs_age_sec",
        dtype: FieldDtype::I32,
        nullable: false,
    },
    SilverField {
        name: "is_no_data",
        dtype: FieldDtype::Bool,
        nullable: false,
    },
    SilverField {
        name: "journey_uid",
        dtype: FieldDtype::Utf8,
        nullable: false,
    },
    SilverField {
        name: "operator_uid",
        dtype: FieldDtype::Utf8,
        nullable: false,
    },
    SilverField {
        name: "split_role",
        dtype: FieldDtype::Utf8,
        nullable: false,
    },
    SilverField {
        name: "lineage_parent_uid",
        dtype: FieldDtype::Utf8,
        nullable: true,
    },
    SilverField {
        name: "split_group_id",
        dtype: FieldDtype::Utf8,
        nullable: true,
    },
    SilverField {
        name: "level_tag",
        dtype: FieldDtype::Utf8,
        nullable: false,
    },
    SilverField {
        name: "stop_cluster_id",
        dtype: FieldDtype::Utf8,
        nullable: false,
    },
    SilverField {
        name: "ifopt_id",
        dtype: FieldDtype::Utf8,
        nullable: true,
    },
    SilverField {
        name: "license_tag",
        dtype: FieldDtype::Utf8,
        nullable: false,
    },
    SilverField {
        name: "source_frame_ts_ms",
        dtype: FieldDtype::I64,
        nullable: false,
    },
    SilverField {
        name: "stop_sequence",
        dtype: FieldDtype::I32,
        nullable: false,
    },
    SilverField {
        name: "event_kind",
        dtype: FieldDtype::Utf8,
        nullable: false,
    },
];

/// Validated continuous Student-`t` degrees-of-freedom parameter for `.rtrm` v2.
///
/// Allows either exact `0.0` (Gaussian sentinel) or finite `nu >= 3.0`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "f32", into = "f32")]
pub struct StudentNu(f32);

impl TryFrom<f32> for StudentNu {
    type Error = RtrError;

    fn try_from(value: f32) -> Result<Self> {
        Self::new(value)
    }
}

impl From<StudentNu> for f32 {
    fn from(value: StudentNu) -> Self {
        value.0
    }
}

impl StudentNu {
    pub const GAUSSIAN_SENTINEL: Self = Self(0.0);

    pub fn new(nu: f32) -> Result<Self> {
        if !nu.is_finite() {
            return Err(RtrError::InvalidStudentNu { nu });
        }
        if nu == 0.0 {
            return Ok(Self::GAUSSIAN_SENTINEL);
        }
        if nu >= 3.0 {
            return Ok(Self(nu));
        }
        Err(RtrError::InvalidStudentNu { nu })
    }

    pub const fn get(self) -> f32 {
        self.0
    }

    pub const fn is_gaussian(self) -> bool {
        self.0 == 0.0
    }
}

/// 64-byte-aligned tensor section entry inside an `.rtrm` v2 manifest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RtrmSection {
    pub name: String,
    pub dtype: FieldDtype,
    pub shape: Vec<u64>,
    pub byte_offset: u64,
    pub byte_len: u64,
}

impl RtrmSection {
    pub fn validate(&self) -> Result<()> {
        if self.name.trim().is_empty() {
            return Err(RtrError::InvalidRtrm {
                reason: "section name must not be empty".to_string(),
            });
        }
        if !self.byte_offset.is_multiple_of(RTRM_ALIGNMENT as u64) {
            return Err(RtrError::InvalidRtrm {
                reason: format!(
                    "section {:?} offset {} is not {RTRM_ALIGNMENT}-byte aligned",
                    self.name, self.byte_offset
                ),
            });
        }
        Ok(())
    }
}

/// JSON/CBOR manifest embedded inside an `.rtrm` v2 container.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RtrmManifest {
    pub model_name: String,
    pub feature_schema_hash: String,
    pub x_mask_polarity: XMaskPolarity,
    pub student_nu: StudentNu,
    pub attribution: String,
    pub model_card: String,
    pub has_cancel_lgbm_ast: bool,
    pub sections: Vec<RtrmSection>,
}

impl RtrmManifest {
    pub fn validate(&self) -> Result<()> {
        if self.model_name.trim().is_empty() {
            return Err(RtrError::InvalidRtrm {
                reason: "model_name must not be empty".to_string(),
            });
        }
        // Re-validate student_nu even after serde deserialization.
        let _ = StudentNu::new(self.student_nu.get())?;
        if self.feature_schema_hash.len() != 64
            || !self
                .feature_schema_hash
                .bytes()
                .all(|b| b.is_ascii_hexdigit())
        {
            return Err(RtrError::InvalidRtrm {
                reason: "feature_schema_hash must be 64 hex chars (SHA-256)".to_string(),
            });
        }
        let mut names = std::collections::HashSet::with_capacity(self.sections.len());
        let mut ranges: Vec<(u64, u64, &str)> = Vec::with_capacity(self.sections.len());
        for section in &self.sections {
            section.validate()?;
            if !names.insert(section.name.as_str()) {
                return Err(RtrError::InvalidRtrm {
                    reason: format!("duplicate section name {:?}", section.name),
                });
            }
            let end = section
                .byte_offset
                .checked_add(section.byte_len)
                .ok_or_else(|| RtrError::InvalidRtrm {
                    reason: format!("section {:?} offset+len overflows u64", section.name),
                })?;
            if section.byte_len > 0 {
                ranges.push((section.byte_offset, end, section.name.as_str()));
            }
        }
        ranges.sort_by_key(|&(start, end, _)| (start, end));
        for pair in ranges.windows(2) {
            if let (Some(prev), Some(curr)) = (pair.first(), pair.get(1))
                && prev.1 > curr.0
            {
                return Err(RtrError::InvalidRtrm {
                    reason: format!(
                        "sections {:?} ({}..{}) and {:?} ({}..{}) overlap",
                        prev.2, prev.0, prev.1, curr.2, curr.0, curr.1
                    ),
                });
            }
        }
        Ok(())
    }
}

/// Fixed 128-byte little-endian `.rtrm` v2 header (exact multiple of 64 bytes).
///
/// Layout:
/// - `[0..8]`    magic (`"RTRMV2\0\0"`)
/// - `[8..12]`   version (`u32 == 2`)
/// - `[12..16]`  student_nu (`f32`, `0.0` Gaussian sentinel or `>= 3.0`)
/// - `[16..24]`  manifest_len (`u64`)
/// - `[24..32]`  payload_len (`u64`)
/// - `[32..36]`  payload_crc32c (`u32`)
/// - `[36..40]`  flags (`u32`, reserved = 0)
/// - `[40..72]`  payload_sha256 (`[u8; 32]`)
/// - `[72..128]` reserved zero padding (56 bytes)
///
/// Note: The detached/trailing 64-byte Ed25519 signature sits directly in the
/// trailer immediately following the payload (never truncated inside the header).
#[derive(Debug, Clone, PartialEq)]
pub struct RtrmHeader {
    pub version: u32,
    pub student_nu: StudentNu,
    pub manifest_len: u64,
    pub payload_len: u64,
    pub payload_crc32c: u32,
    pub flags: u32,
    pub payload_sha256: [u8; 32],
}

impl RtrmHeader {
    pub fn encode(&self) -> Result<[u8; RTRM_HEADER_SIZE]> {
        if self.version != RTRM_VERSION {
            return Err(RtrError::InvalidRtrm {
                reason: format!(
                    "unsupported version {}; expected {RTRM_VERSION}",
                    self.version
                ),
            });
        }
        let _ = StudentNu::new(self.student_nu.get())?;

        let mut buf = [0u8; RTRM_HEADER_SIZE];
        buf[0..8].copy_from_slice(&RTRM_MAGIC);
        buf[8..12].copy_from_slice(&self.version.to_le_bytes());
        buf[12..16].copy_from_slice(&self.student_nu.get().to_le_bytes());
        buf[16..24].copy_from_slice(&self.manifest_len.to_le_bytes());
        buf[24..32].copy_from_slice(&self.payload_len.to_le_bytes());
        buf[32..36].copy_from_slice(&self.payload_crc32c.to_le_bytes());
        buf[36..40].copy_from_slice(&self.flags.to_le_bytes());
        buf[40..72].copy_from_slice(&self.payload_sha256);
        Ok(buf)
    }

    pub fn decode(bytes: &[u8]) -> Result<Self> {
        let header_slice = bytes
            .get(0..RTRM_HEADER_SIZE)
            .ok_or_else(|| RtrError::InvalidRtrm {
                reason: format!("header too short: {} < {RTRM_HEADER_SIZE}", bytes.len()),
            })?;
        if header_slice.get(0..8) != Some(&RTRM_MAGIC[..]) {
            return Err(RtrError::InvalidRtrm {
                reason: "bad .rtrm v2 magic bytes".to_string(),
            });
        }
        let read_u32 = |start: usize| -> Result<u32> {
            let s = header_slice
                .get(start..start + 4)
                .ok_or_else(|| RtrError::InvalidRtrm {
                    reason: "header truncated".to_string(),
                })?;
            let arr: [u8; 4] = s.try_into().map_err(|_| RtrError::InvalidRtrm {
                reason: "header u32 slice mismatch".to_string(),
            })?;
            Ok(u32::from_le_bytes(arr))
        };
        let read_u64 = |start: usize| -> Result<u64> {
            let s = header_slice
                .get(start..start + 8)
                .ok_or_else(|| RtrError::InvalidRtrm {
                    reason: "header truncated".to_string(),
                })?;
            let arr: [u8; 8] = s.try_into().map_err(|_| RtrError::InvalidRtrm {
                reason: "header u64 slice mismatch".to_string(),
            })?;
            Ok(u64::from_le_bytes(arr))
        };

        let version = read_u32(8)?;
        if version != RTRM_VERSION {
            return Err(RtrError::InvalidRtrm {
                reason: format!("unsupported version {version}; expected {RTRM_VERSION}"),
            });
        }
        let student_nu = StudentNu::new(f32::from_bits(read_u32(12)?))?;
        let manifest_len = read_u64(16)?;
        let payload_len = read_u64(24)?;
        let payload_crc32c = read_u32(32)?;
        let flags = read_u32(36)?;
        if flags != 0 {
            return Err(RtrError::InvalidRtrm {
                reason: format!("reserved header flags must be 0, got {flags:#010x}"),
            });
        }
        let sha_slice = header_slice
            .get(40..72)
            .ok_or_else(|| RtrError::InvalidRtrm {
                reason: "header sha256 truncated".to_string(),
            })?;
        let payload_sha256: [u8; 32] = sha_slice.try_into().map_err(|_| RtrError::InvalidRtrm {
            reason: "header sha256 slice mismatch".to_string(),
        })?;
        let reserved =
            header_slice
                .get(72..RTRM_HEADER_SIZE)
                .ok_or_else(|| RtrError::InvalidRtrm {
                    reason: "header reserved padding truncated".to_string(),
                })?;
        if reserved.iter().any(|&b| b != 0) {
            return Err(RtrError::InvalidRtrm {
                reason: "reserved header bytes [72..128] must be zero".to_string(),
            });
        }

        Ok(Self {
            version,
            student_nu,
            manifest_len,
            payload_len,
            payload_crc32c,
            flags,
            payload_sha256,
        })
    }

    /// Validates that `manifest_bytes` and parsed `manifest` match this header.
    pub fn verify_manifest_consistency(
        &self,
        manifest: &RtrmManifest,
        manifest_bytes: &[u8],
    ) -> Result<()> {
        if manifest_bytes.len() as u64 != self.manifest_len {
            return Err(RtrError::InvalidRtrm {
                reason: format!(
                    "manifest length mismatch: got {}, expected {}",
                    manifest_bytes.len(),
                    self.manifest_len
                ),
            });
        }
        manifest.validate()?;
        if manifest.student_nu != self.student_nu {
            return Err(RtrError::InvalidRtrm {
                reason: format!(
                    "header/manifest student_nu mismatch: header={}, manifest={}",
                    self.student_nu.get(),
                    manifest.student_nu.get()
                ),
            });
        }
        for section in &manifest.sections {
            let end = section
                .byte_offset
                .checked_add(section.byte_len)
                .ok_or_else(|| RtrError::InvalidRtrm {
                    reason: format!("section {:?} offset+len overflows u64", section.name),
                })?;
            if end > self.payload_len {
                return Err(RtrError::InvalidRtrm {
                    reason: format!(
                        "section {:?} range {}..{} exceeds payload_len {}",
                        section.name, section.byte_offset, end, self.payload_len
                    ),
                });
            }
        }
        Ok(())
    }

    /// Validates both CRC32C and SHA-256 trailers against the payload bytes.
    pub fn verify_payload_integrity(&self, payload: &[u8]) -> Result<()> {
        if payload.len() as u64 != self.payload_len {
            return Err(RtrError::InvalidRtrm {
                reason: format!(
                    "payload length mismatch: got {}, expected {}",
                    payload.len(),
                    self.payload_len
                ),
            });
        }
        let actual_crc = crc32c(payload);
        if actual_crc != self.payload_crc32c {
            return Err(RtrError::InvalidRtrm {
                reason: format!(
                    "payload CRC32C mismatch: got {actual_crc:#010x}, expected {:#010x}",
                    self.payload_crc32c
                ),
            });
        }
        let actual_sha = sha256_bytes(payload);
        if actual_sha != self.payload_sha256 {
            return Err(RtrError::InvalidRtrm {
                reason: "payload SHA-256 mismatch".to_string(),
            });
        }
        Ok(())
    }
}

/// Trailing integrity and Ed25519 signature envelope appended after `.rtrm` v2 payload.
///
/// Layout (100 bytes little-endian):
/// - `[0..64]`   `ed25519_sig` covering `header[0..128] || manifest_bytes || payload_bytes`
/// - `[64..68]`  `payload_crc32c` (`u32`, mirrors header for streaming tail checks)
/// - `[68..100]` `payload_sha256` (`[u8; 32]`, mirrors header for streaming tail checks)
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RtrmTrailer {
    pub ed25519_sig: [u8; 64],
    pub payload_crc32c: u32,
    pub payload_sha256: [u8; 32],
}

impl RtrmTrailer {
    pub fn encode(&self) -> [u8; RTRM_TRAILER_SIZE] {
        let mut buf = [0u8; RTRM_TRAILER_SIZE];
        buf[0..64].copy_from_slice(&self.ed25519_sig);
        buf[64..68].copy_from_slice(&self.payload_crc32c.to_le_bytes());
        buf[68..100].copy_from_slice(&self.payload_sha256);
        buf
    }

    pub fn decode(bytes: &[u8]) -> Result<Self> {
        let s = bytes
            .get(0..RTRM_TRAILER_SIZE)
            .ok_or_else(|| RtrError::InvalidRtrm {
                reason: format!("trailer too short: {} < {RTRM_TRAILER_SIZE}", bytes.len()),
            })?;
        let ed25519_sig: [u8; 64] =
            s.get(0..64)
                .and_then(|b| b.try_into().ok())
                .ok_or_else(|| RtrError::InvalidRtrm {
                    reason: "trailer ed25519_sig truncated".to_string(),
                })?;
        let crc_arr: [u8; 4] = s
            .get(64..68)
            .and_then(|b| b.try_into().ok())
            .ok_or_else(|| RtrError::InvalidRtrm {
                reason: "trailer crc32c truncated".to_string(),
            })?;
        let payload_sha256: [u8; 32] =
            s.get(68..100)
                .and_then(|b| b.try_into().ok())
                .ok_or_else(|| RtrError::InvalidRtrm {
                    reason: "trailer sha256 truncated".to_string(),
                })?;
        Ok(Self {
            ed25519_sig,
            payload_crc32c: u32::from_le_bytes(crc_arr),
            payload_sha256,
        })
    }
}

/// Full 6-input determinism stamp attached to every `/api/*` response and audit event.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplayManifest {
    /// 1. Content hashes of all loaded feeds (`feed_id -> sha256 hex`).
    pub feed_content_hashes: Vec<(String, String)>,
    /// 2. SHA-256 hash of the active `.rtrm` v2 bundle.
    pub rtrm_bundle_hash: String,
    /// 3. Exact UTC wall-clock timestamp used to evaluate the request.
    pub wall_clock_now: EpochSec,
    /// 4. Calibration WAL segment/byte offset.
    pub calib_wal_offset: u64,
    /// 5. Static config hashes (`transfer_times`, `systemanschluss_holds`, `hub_platforms`, `calendar_ferien_de`).
    pub static_config_hashes: Vec<(String, String)>,
    /// 6. RNG algorithm + seed + ISA/thread execution mode.
    pub rng_algo_and_seed: String,
    pub isa_thread_mode: String,
}

impl ReplayManifest {
    /// Computes a deterministic SHA-256 stamp across all 6 inputs, independent
    /// of input vector ordering for the hash maps.
    pub fn stamp_sha256(&self) -> Result<String> {
        let mut feeds = self.feed_content_hashes.clone();
        feeds.sort();
        let mut configs = self.static_config_hashes.clone();
        configs.sort();

        #[derive(Serialize)]
        struct Canonical<'a> {
            feed_content_hashes: &'a [(String, String)],
            rtrm_bundle_hash: &'a str,
            wall_clock_now: EpochSec,
            calib_wal_offset: u64,
            static_config_hashes: &'a [(String, String)],
            rng_algo_and_seed: &'a str,
            isa_thread_mode: &'a str,
        }

        let bytes = serde_json::to_vec(&Canonical {
            feed_content_hashes: &feeds,
            rtrm_bundle_hash: &self.rtrm_bundle_hash,
            wall_clock_now: self.wall_clock_now,
            calib_wal_offset: self.calib_wal_offset,
            static_config_hashes: &configs,
            rng_algo_and_seed: &self.rng_algo_and_seed,
            isa_thread_mode: &self.isa_thread_mode,
        })
        .map_err(|e| RtrError::Serialization(e.to_string()))?;

        Ok(sha256_hex(&bytes))
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    #[test]
    fn crc32c_matches_rfc3720_test_vector() {
        assert_eq!(crc32c(b"123456789"), 0xE306_9283);
        assert_eq!(crc32c(b""), 0x0000_0000);
    }

    #[test]
    fn silver_schema_has_all_17_canonical_columns() {
        assert_eq!(SILVER_SCHEMA.len(), 17);
        assert_eq!(SILVER_SCHEMA[0].name, "pred_sec");
        assert_eq!(SILVER_SCHEMA[5].name, "journey_uid");
        assert_eq!(SILVER_SCHEMA[10].name, "level_tag");
        assert_eq!(SILVER_SCHEMA[13].name, "license_tag");
        assert_eq!(SILVER_SCHEMA[16].name, "event_kind");
    }

    #[test]
    fn feature_schema_hash_is_deterministic_and_rejects_dups() {
        let schema = FeatureSchema {
            schema_version: 2,
            x_mask_polarity: XMaskPolarity::OneIsPresentZeroIsMissing,
            num_fields: vec![
                FeatureField {
                    name: "h_arr_min".to_string(),
                    dtype: FieldDtype::F32,
                    nullable: false,
                },
                FeatureField {
                    name: "d_obs_upstream".to_string(),
                    dtype: FieldDtype::F32,
                    nullable: true,
                },
            ],
            mask_fields: vec!["d_obs_upstream".to_string()],
            cat_fields: vec!["service_class".to_string()],
        };
        let h1 = schema.schema_hash_hex().unwrap();
        let h2 = schema.schema_hash_hex().unwrap();
        assert_eq!(h1, h2);
        assert_eq!(h1.len(), 64);

        let mut dup = schema.clone();
        dup.num_fields.push(FeatureField {
            name: "h_arr_min".to_string(),
            dtype: FieldDtype::F32,
            nullable: false,
        });
        assert!(dup.schema_hash().is_err());

        let mut bad_mask = schema.clone();
        bad_mask.mask_fields.push("nonexistent_col".to_string());
        assert!(bad_mask.validate().is_err());

        let mut dup_cat = schema;
        dup_cat.cat_fields.push("service_class".to_string());
        assert!(dup_cat.validate().is_err());
    }

    #[test]
    fn student_nu_accepts_gaussian_sentinel_or_ge_3() {
        assert!(StudentNu::new(0.0).unwrap().is_gaussian());
        assert_eq!(StudentNu::new(3.0).unwrap().get(), 3.0);
        assert_eq!(StudentNu::new(4.25).unwrap().get(), 4.25);
        assert!(StudentNu::new(2.99).is_err());
        assert!(StudentNu::new(-1.0).is_err());
        assert!(StudentNu::new(f32::NAN).is_err());
        assert!(StudentNu::new(f32::INFINITY).is_err());
        assert!(serde_json::from_str::<StudentNu>("2.0").is_err());
        assert_eq!(serde_json::from_str::<StudentNu>("4.5").unwrap().get(), 4.5);
    }

    #[test]
    fn rtrm_header_roundtrip_alignment_and_integrity_checks() {
        assert_eq!(RTRM_HEADER_SIZE % RTRM_ALIGNMENT, 0);
        let payload = b"aligned tensor payload bytes";
        let header = RtrmHeader {
            version: RTRM_VERSION,
            student_nu: StudentNu::new(5.5).unwrap(),
            manifest_len: 256,
            payload_len: payload.len() as u64,
            payload_crc32c: crc32c(payload),
            flags: 0,
            payload_sha256: sha256_bytes(payload),
        };
        let encoded = header.encode().unwrap();
        assert_eq!(encoded.len(), RTRM_HEADER_SIZE);
        let decoded = RtrmHeader::decode(&encoded).unwrap();
        assert_eq!(decoded, header);
        assert!(decoded.verify_payload_integrity(payload).is_ok());
        assert!(
            decoded
                .verify_payload_integrity(b"corrupted tensor payload byte!")
                .is_err()
        );

        let mut bad_magic = encoded;
        bad_magic[0] = b'X';
        assert!(RtrmHeader::decode(&bad_magic).is_err());

        let mut bad_ver = encoded;
        bad_ver[8..12].copy_from_slice(&1u32.to_le_bytes());
        assert!(RtrmHeader::decode(&bad_ver).is_err());

        let mut bad_flags = encoded;
        bad_flags[36..40].copy_from_slice(&1u32.to_le_bytes());
        assert!(RtrmHeader::decode(&bad_flags).is_err());

        let mut bad_reserved = encoded;
        bad_reserved[100] = 0xAA;
        assert!(RtrmHeader::decode(&bad_reserved).is_err());

        let trailer = RtrmTrailer {
            ed25519_sig: [0x42; 64],
            payload_crc32c: header.payload_crc32c,
            payload_sha256: header.payload_sha256,
        };
        assert_eq!(RtrmTrailer::decode(&trailer.encode()).unwrap(), trailer);

        let manifest = RtrmManifest {
            model_name: "s2_l3_lgb_prior".to_string(),
            feature_schema_hash: sha256_hex(b"schema"),
            x_mask_polarity: XMaskPolarity::OneIsPresentZeroIsMissing,
            student_nu: StudentNu::new(5.5).unwrap(),
            attribution: "CC BY-SA 4.0 / ODbL v1.0".to_string(),
            model_card: "synthetic test card".to_string(),
            has_cancel_lgbm_ast: true,
            sections: vec![RtrmSection {
                name: "stem_w".to_string(),
                dtype: FieldDtype::F32,
                shape: vec![7],
                byte_offset: 0,
                byte_len: payload.len() as u64,
            }],
        };
        assert!(manifest.validate().is_ok());
        let manifest_bytes = vec![0u8; 256];
        assert!(
            decoded
                .verify_manifest_consistency(&manifest, &manifest_bytes)
                .is_ok()
        );
        let mut oob = manifest.clone();
        oob.sections[0].byte_len = payload.len() as u64 + 1;
        assert!(
            decoded
                .verify_manifest_consistency(&oob, &manifest_bytes)
                .is_err()
        );
        let mut overflow = manifest.clone();
        overflow.sections[0].byte_offset = u64::MAX - 63;
        overflow.sections[0].byte_len = 128;
        assert!(overflow.validate().is_err());

        let mut dup_name = manifest.clone();
        dup_name.sections.push(RtrmSection {
            name: "stem_w".to_string(),
            dtype: FieldDtype::F32,
            shape: vec![1],
            byte_offset: 64,
            byte_len: 4,
        });
        assert!(dup_name.validate().is_err());

        let mut overlap = manifest.clone();
        overlap.sections[0].byte_offset = 0;
        overlap.sections[0].byte_len = 128;
        overlap.sections.push(RtrmSection {
            name: "head_w".to_string(),
            dtype: FieldDtype::F32,
            shape: vec![1],
            byte_offset: 64,
            byte_len: 64,
        });
        assert!(overlap.validate().is_err());

        let mut adjacent = manifest.clone();
        adjacent.sections[0].byte_offset = 0;
        adjacent.sections[0].byte_len = 64;
        adjacent.sections.push(RtrmSection {
            name: "head_w".to_string(),
            dtype: FieldDtype::F32,
            shape: vec![1],
            byte_offset: 64,
            byte_len: 64,
        });
        assert!(adjacent.validate().is_ok());

        let mut wrong_nu = manifest.clone();
        wrong_nu.student_nu = StudentNu::new(0.0).unwrap();
        assert!(
            decoded
                .verify_manifest_consistency(&wrong_nu, &manifest_bytes)
                .is_err()
        );

        let mut unaligned = manifest;
        unaligned.sections[0].byte_offset = 60;
        assert!(unaligned.validate().is_err());
    }

    #[test]
    fn replay_manifest_stamp_is_order_independent_across_maps() {
        let m1 = ReplayManifest {
            feed_content_hashes: vec![
                ("rv_free".to_string(), "bbb".to_string()),
                ("fv_free".to_string(), "aaa".to_string()),
            ],
            rtrm_bundle_hash: sha256_hex(b"bundle"),
            wall_clock_now: EpochSec::new(1_766_397_600),
            calib_wal_offset: 4096,
            static_config_hashes: vec![
                ("hub_platforms.json".to_string(), "222".to_string()),
                ("transfer_times.json".to_string(), "111".to_string()),
            ],
            rng_algo_and_seed: "chacha8:42".to_string(),
            isa_thread_mode: "neon:t8".to_string(),
        };
        let mut m2 = m1.clone();
        m2.feed_content_hashes.reverse();
        m2.static_config_hashes.reverse();
        assert_eq!(m1.stamp_sha256().unwrap(), m2.stamp_sha256().unwrap());

        let mut m3 = m1;
        m3.calib_wal_offset = 4097;
        assert_ne!(m2.stamp_sha256().unwrap(), m3.stamp_sha256().unwrap());
    }
}
