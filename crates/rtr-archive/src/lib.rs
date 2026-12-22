#![forbid(unsafe_code)]
//! Control/monolith-only Bronze + Silver archiver (`zstd`).
//!
//! `rtr-archive` is the **only** crate in the workspace permitted to depend on
//! `zstd`/`zstd-sys` and is completely excluded from `bins/rtr --features edge`.
//!
//! License isolation is enforced by Rust's type system:
//! - [`ArchiveWriter::write_silver`] accepts **only** [`OpenPayload`].
//! - [`ArchiveWriter::write_gated`] accepts **only** [`GatedPayload`].
//! - DELFI-RT default license is [`DELFI_RT_DEFAULT_LICENSE`] (`OpenLicense::CcBySa4`).
//!
//! ```compile_fail
//! use rtr_archive::{ArchiveWriter, ZstdNdjsonCodec};
//! use rtr_core::GatedPayload;
//! let writer = ArchiveWriter::new("/tmp/nope", ZstdNdjsonCodec::default());
//! let gated = GatedPayload::new_commercial_gated(&[][..]);
//! let _ = writer.write_silver(&gated, 1_766_397_600);
//! ```

use std::fs;
use std::io::{Cursor, Read, Write};
use std::path::{Path, PathBuf};

use rtr_core::{
    COMMERCIAL_GATED_TAG, GatedPayload, OpenLicense, OpenPayload, SILVER_SCHEMA, sha256_hex,
};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Canonical DELFI-RT (`realtime.gtfs.de/realtime-free.pb`) license tag.
pub const DELFI_RT_DEFAULT_LICENSE: OpenLicense = OpenLicense::CcBySa4;
/// Default Bronze frame zstd compression level.
pub const DEFAULT_BRONZE_ZSTD_LEVEL: i32 = 9;
/// Default Silver zstd compression level (matching `SILVER_SCHEMA` spec).
pub const DEFAULT_SILVER_ZSTD_LEVEL: i32 = 3;

#[derive(Debug, Error)]
pub enum ArchiveError {
    #[error("schema validation failed: {0}")]
    Schema(String),

    #[error("license isolation violation: {0}")]
    License(String),

    #[error("codec error: {0}")]
    Codec(String),

    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),

    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
}

pub type Result<T> = std::result::Result<T, ArchiveError>;

/// Exact 17-column Silver record mirroring `rtr_core::SILVER_SCHEMA`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SilverRecord {
    pub pred_sec: Option<i32>,
    pub actual_sec: Option<i32>,
    pub delay_mod60_sec: Option<i8>,
    pub obs_age_sec: i32,
    pub is_no_data: bool,
    pub journey_uid: String,
    pub operator_uid: String,
    pub split_role: String,
    pub lineage_parent_uid: Option<String>,
    pub split_group_id: Option<String>,
    pub level_tag: String,
    pub stop_cluster_id: String,
    pub ifopt_id: Option<String>,
    pub license_tag: String,
    pub source_frame_ts_ms: i64,
    pub stop_sequence: i32,
    pub event_kind: String,
}

impl SilverRecord {
    /// Validates non-null required strings and checks exact `license_tag` matches expectation.
    pub fn validate(&self, expected_license: &str) -> Result<()> {
        if self.license_tag != expected_license {
            return Err(ArchiveError::License(format!(
                "record license_tag {:?} != expected {expected_license:?}",
                self.license_tag
            )));
        }
        for (col, val) in [
            ("journey_uid", &self.journey_uid),
            ("operator_uid", &self.operator_uid),
            ("split_role", &self.split_role),
            ("level_tag", &self.level_tag),
            ("stop_cluster_id", &self.stop_cluster_id),
            ("event_kind", &self.event_kind),
        ] {
            if val.trim().is_empty() {
                return Err(ArchiveError::Schema(format!(
                    "required Silver column {col:?} must not be empty"
                )));
            }
        }
        Ok(())
    }
}

/// Pluggable Silver serialization codec (default: zstd-framed NDJSON; optional: `parquet`).
pub trait ArchiveCodec: Send + Sync {
    fn extension(&self) -> &'static str;
    fn encode(&self, records: &[SilverRecord]) -> Result<Vec<u8>>;
    fn decode(&self, bytes: &[u8]) -> Result<Vec<SilverRecord>>;
}

/// Pure-Rust + `zstd` NDJSON fallback codec with strict 17-column `SILVER_SCHEMA` header check.
#[derive(Debug, Clone, Copy)]
pub struct ZstdNdjsonCodec {
    level: i32,
}

impl Default for ZstdNdjsonCodec {
    fn default() -> Self {
        Self::new(DEFAULT_SILVER_ZSTD_LEVEL)
    }
}

impl ZstdNdjsonCodec {
    pub fn new(level: i32) -> Self {
        Self {
            level: level.clamp(1, 22),
        }
    }
}

#[derive(Serialize, Deserialize)]
struct SchemaHeader {
    columns: Vec<String>,
    row_count: usize,
}

fn canonical_column_names() -> Vec<String> {
    SILVER_SCHEMA.iter().map(|f| f.name.to_string()).collect()
}

impl ArchiveCodec for ZstdNdjsonCodec {
    fn extension(&self) -> &'static str {
        "ndjson.zst"
    }

    fn encode(&self, records: &[SilverRecord]) -> Result<Vec<u8>> {
        let mut raw = Vec::new();
        let hdr = SchemaHeader {
            columns: canonical_column_names(),
            row_count: records.len(),
        };
        serde_json::to_writer(&mut raw, &hdr)?;
        raw.push(b'\n');
        for rec in records {
            serde_json::to_writer(&mut raw, rec)?;
            raw.push(b'\n');
        }
        let mut enc = zstd::Encoder::new(Vec::new(), self.level)
            .map_err(|e| ArchiveError::Codec(format!("zstd encoder init failed: {e}")))?;
        enc.write_all(&raw)?;
        enc.finish()
            .map_err(|e| ArchiveError::Codec(format!("zstd finish failed: {e}")))
    }

    fn decode(&self, bytes: &[u8]) -> Result<Vec<SilverRecord>> {
        const MAX_DECODED_BYTES: u64 = 64 * 1024 * 1024;
        let dec = zstd::Decoder::new(Cursor::new(bytes))
            .map_err(|e| ArchiveError::Codec(format!("zstd decoder init failed: {e}")))?;
        let mut raw = String::new();
        dec.take(MAX_DECODED_BYTES + 1).read_to_string(&mut raw)?;
        if raw.len() as u64 > MAX_DECODED_BYTES {
            return Err(ArchiveError::Codec(
                "decoded Silver NDJSON exceeds 64 MiB safety cap".into(),
            ));
        }
        let mut lines = raw.lines();
        let hdr_line = lines
            .next()
            .ok_or_else(|| ArchiveError::Schema("missing schema header line".into()))?;
        let hdr: SchemaHeader = serde_json::from_str(hdr_line)?;
        if hdr.columns != canonical_column_names() {
            return Err(ArchiveError::Schema(
                "Silver column header mismatch against SILVER_SCHEMA".into(),
            ));
        }
        let cap = hdr.row_count.min(raw.len() / 64 + 1);
        let mut out = Vec::with_capacity(cap);
        for line in lines {
            if line.trim().is_empty() {
                continue;
            }
            let rec: SilverRecord = serde_json::from_str(line)?;
            out.push(rec);
        }
        if out.len() != hdr.row_count {
            return Err(ArchiveError::Schema(format!(
                "row count mismatch: header={}, decoded={}",
                hdr.row_count,
                out.len()
            )));
        }
        Ok(out)
    }
}

/// Apache Parquet (`zstd-3`) codec backed by cached `arrow`/`parquet` 53.x.
#[cfg(feature = "parquet")]
#[derive(Debug, Clone, Copy)]
pub struct ParquetCodec {
    level: i32,
}

#[cfg(feature = "parquet")]
impl Default for ParquetCodec {
    fn default() -> Self {
        Self::new(DEFAULT_SILVER_ZSTD_LEVEL)
    }
}

#[cfg(feature = "parquet")]
impl ParquetCodec {
    pub fn new(level: i32) -> Self {
        Self {
            level: level.clamp(1, 22),
        }
    }

    pub fn arrow_schema() -> std::sync::Arc<arrow_schema::Schema> {
        use arrow_schema::{DataType, Field, Schema};
        let fields: Vec<Field> = SILVER_SCHEMA
            .iter()
            .map(|f| {
                let dt = match f.dtype {
                    rtr_core::FieldDtype::I32 => DataType::Int32,
                    rtr_core::FieldDtype::I64 => DataType::Int64,
                    rtr_core::FieldDtype::I8 => DataType::Int8,
                    rtr_core::FieldDtype::Bool => DataType::Boolean,
                    rtr_core::FieldDtype::Utf8 => DataType::Utf8,
                    rtr_core::FieldDtype::F32 => DataType::Float32,
                    rtr_core::FieldDtype::F16 => DataType::Float16,
                };
                Field::new(f.name, dt, f.nullable)
            })
            .collect();
        std::sync::Arc::new(Schema::new(fields))
    }
}

#[cfg(feature = "parquet")]
impl ArchiveCodec for ParquetCodec {
    fn extension(&self) -> &'static str {
        "parquet"
    }

    fn encode(&self, records: &[SilverRecord]) -> Result<Vec<u8>> {
        use std::sync::Arc;

        use arrow_array::{
            ArrayRef, BooleanArray, Int8Array, Int32Array, Int64Array, RecordBatch, StringArray,
        };
        use parquet::arrow::ArrowWriter;
        use parquet::basic::{Compression, ZstdLevel};
        use parquet::file::properties::WriterProperties;

        let schema = Self::arrow_schema();
        let cols: Vec<ArrayRef> = vec![
            Arc::new(Int32Array::from(
                records.iter().map(|r| r.pred_sec).collect::<Vec<_>>(),
            )),
            Arc::new(Int32Array::from(
                records.iter().map(|r| r.actual_sec).collect::<Vec<_>>(),
            )),
            Arc::new(Int8Array::from(
                records
                    .iter()
                    .map(|r| r.delay_mod60_sec)
                    .collect::<Vec<_>>(),
            )),
            Arc::new(Int32Array::from(
                records.iter().map(|r| r.obs_age_sec).collect::<Vec<_>>(),
            )),
            Arc::new(BooleanArray::from(
                records.iter().map(|r| r.is_no_data).collect::<Vec<_>>(),
            )),
            Arc::new(StringArray::from(
                records
                    .iter()
                    .map(|r| r.journey_uid.as_str())
                    .collect::<Vec<_>>(),
            )),
            Arc::new(StringArray::from(
                records
                    .iter()
                    .map(|r| r.operator_uid.as_str())
                    .collect::<Vec<_>>(),
            )),
            Arc::new(StringArray::from(
                records
                    .iter()
                    .map(|r| r.split_role.as_str())
                    .collect::<Vec<_>>(),
            )),
            Arc::new(StringArray::from(
                records
                    .iter()
                    .map(|r| r.lineage_parent_uid.as_deref())
                    .collect::<Vec<_>>(),
            )),
            Arc::new(StringArray::from(
                records
                    .iter()
                    .map(|r| r.split_group_id.as_deref())
                    .collect::<Vec<_>>(),
            )),
            Arc::new(StringArray::from(
                records
                    .iter()
                    .map(|r| r.level_tag.as_str())
                    .collect::<Vec<_>>(),
            )),
            Arc::new(StringArray::from(
                records
                    .iter()
                    .map(|r| r.stop_cluster_id.as_str())
                    .collect::<Vec<_>>(),
            )),
            Arc::new(StringArray::from(
                records
                    .iter()
                    .map(|r| r.ifopt_id.as_deref())
                    .collect::<Vec<_>>(),
            )),
            Arc::new(StringArray::from(
                records
                    .iter()
                    .map(|r| r.license_tag.as_str())
                    .collect::<Vec<_>>(),
            )),
            Arc::new(Int64Array::from(
                records
                    .iter()
                    .map(|r| r.source_frame_ts_ms)
                    .collect::<Vec<_>>(),
            )),
            Arc::new(Int32Array::from(
                records.iter().map(|r| r.stop_sequence).collect::<Vec<_>>(),
            )),
            Arc::new(StringArray::from(
                records
                    .iter()
                    .map(|r| r.event_kind.as_str())
                    .collect::<Vec<_>>(),
            )),
        ];
        let batch = RecordBatch::try_new(schema.clone(), cols)
            .map_err(|e| ArchiveError::Schema(e.to_string()))?;
        let zlevel =
            ZstdLevel::try_new(self.level).map_err(|e| ArchiveError::Codec(e.to_string()))?;
        let props = WriterProperties::builder()
            .set_compression(Compression::ZSTD(zlevel))
            .build();
        let mut buf = Vec::new();
        {
            let mut writer = ArrowWriter::try_new(&mut buf, schema, Some(props))
                .map_err(|e| ArchiveError::Codec(e.to_string()))?;
            writer
                .write(&batch)
                .map_err(|e| ArchiveError::Codec(e.to_string()))?;
            writer
                .close()
                .map_err(|e| ArchiveError::Codec(e.to_string()))?;
        }
        Ok(buf)
    }

    fn decode(&self, _bytes: &[u8]) -> Result<Vec<SilverRecord>> {
        Err(ArchiveError::Codec(
            "parquet decode not needed in write-only archive path".into(),
        ))
    }
}

/// Result metadata returned by Bronze or Silver archive writes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WriteResult {
    pub path: PathBuf,
    pub sha256: String,
    pub rows: usize,
    pub license_tag: String,
    pub deduplicated: bool,
}

/// Bronze + Silver archiver enforcing `OpenPayload` vs `GatedPayload` isolation at compile time.
pub struct ArchiveWriter<C: ArchiveCodec> {
    root: PathBuf,
    codec: C,
    bronze_zstd_level: i32,
}

impl<C: ArchiveCodec> ArchiveWriter<C> {
    pub fn new(root: impl Into<PathBuf>, codec: C) -> Self {
        Self {
            root: root.into(),
            codec,
            bronze_zstd_level: DEFAULT_BRONZE_ZSTD_LEVEL,
        }
    }

    pub fn with_bronze_level(mut self, level: i32) -> Self {
        self.bronze_zstd_level = level.clamp(1, 22);
        self
    }

    /// Writes an open-licensed raw Bronze frame (`zstd`) under `bronze/license=<tag>/dt=.../hr=...`.
    pub fn write_bronze_open(
        &self,
        payload: &OpenPayload<&[u8]>,
        fmt: &str,
        captured_ts_sec: i64,
    ) -> Result<WriteResult> {
        self.write_bronze_inner(
            payload.inner(),
            payload.license().as_tag(),
            fmt,
            captured_ts_sec,
        )
    }

    /// Writes a commercial-gated raw Bronze frame (`zstd`) under `bronze/license=commercial_gated/...`.
    pub fn write_bronze_gated(
        &self,
        payload: &GatedPayload<&[u8]>,
        fmt: &str,
        captured_ts_sec: i64,
    ) -> Result<WriteResult> {
        self.write_bronze_inner(payload.inner(), payload.license_tag(), fmt, captured_ts_sec)
    }

    fn write_bronze_inner(
        &self,
        raw: &[u8],
        license_tag: &str,
        fmt: &str,
        captured_ts_sec: i64,
    ) -> Result<WriteResult> {
        let clean_fmt = fmt.trim_start_matches('.');
        if clean_fmt.is_empty()
            || clean_fmt.len() > 16
            || !clean_fmt
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
        {
            return Err(ArchiveError::Schema(format!(
                "invalid Bronze format extension {fmt:?}"
            )));
        }
        let sha = sha256_hex(raw);
        let (date, hour) = utc_date_hour(captured_ts_sec);
        let dir = self
            .root
            .join("bronze")
            .join(format!("license={license_tag}"))
            .join(format!("dt={date}"))
            .join(format!("hr={hour:02}"));
        fs::create_dir_all(&dir)?;
        let path = dir.join(format!("{}.{}.zst", &sha[..16], clean_fmt));
        if path.exists() {
            return Ok(WriteResult {
                path,
                sha256: sha,
                rows: 1,
                license_tag: license_tag.to_string(),
                deduplicated: true,
            });
        }
        let mut enc = zstd::Encoder::new(Vec::new(), self.bronze_zstd_level)
            .map_err(|e| ArchiveError::Codec(e.to_string()))?;
        enc.write_all(raw)?;
        let compressed = enc
            .finish()
            .map_err(|e| ArchiveError::Codec(e.to_string()))?;
        atomic_write(&path, &compressed)?;
        Ok(WriteResult {
            path,
            sha256: sha,
            rows: 1,
            license_tag: license_tag.to_string(),
            deduplicated: false,
        })
    }

    /// Writes open-licensed Silver records. Compile-time rejects [`GatedPayload`].
    pub fn write_silver(
        &self,
        payload: &OpenPayload<&[SilverRecord]>,
        bucket_ts_sec: i64,
    ) -> Result<WriteResult> {
        let tag = payload.license().as_tag();
        self.write_silver_inner(payload.inner(), tag, bucket_ts_sec)
    }

    /// Writes commercial-gated Silver records into the isolated `commercial_gated` partition.
    pub fn write_gated(
        &self,
        payload: &GatedPayload<&[SilverRecord]>,
        bucket_ts_sec: i64,
    ) -> Result<WriteResult> {
        self.write_silver_inner(payload.inner(), COMMERCIAL_GATED_TAG, bucket_ts_sec)
    }

    fn write_silver_inner(
        &self,
        records: &[SilverRecord],
        license_tag: &str,
        bucket_ts_sec: i64,
    ) -> Result<WriteResult> {
        for rec in records {
            rec.validate(license_tag)?;
        }
        let encoded = self.codec.encode(records)?;
        let sha = sha256_hex(&encoded);
        let (date, hour) = utc_date_hour(bucket_ts_sec);
        let dir = self
            .root
            .join("silver")
            .join(format!("license={license_tag}"))
            .join(format!("dt={date}"))
            .join(format!("hr={hour:02}"));
        fs::create_dir_all(&dir)?;
        let path = dir.join(format!(
            "rt_deltas_part-{}.{}",
            &sha[..16],
            self.codec.extension()
        ));
        atomic_write(&path, &encoded)?;
        Ok(WriteResult {
            path,
            sha256: sha,
            rows: records.len(),
            license_tag: license_tag.to_string(),
            deduplicated: false,
        })
    }

    pub fn codec(&self) -> &C {
        &self.codec
    }
}

fn atomic_write(path: &Path, data: &[u8]) -> Result<()> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static TMP_NONCE: AtomicU64 = AtomicU64::new(0);

    let (tmp, mut file) = {
        let mut attempt = 0u32;
        loop {
            let nonce = TMP_NONCE.fetch_add(1, Ordering::Relaxed);
            let mut tmp_name = path.as_os_str().to_owned();
            tmp_name.push(format!(".tmp.{}.{nonce}", std::process::id()));
            let candidate = PathBuf::from(tmp_name);
            match fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&candidate)
            {
                Ok(f) => break (candidate, f),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists && attempt < 64 => {
                    attempt += 1;
                }
                Err(e) => return Err(ArchiveError::Io(e)),
            }
        }
    };
    if let Err(e) = file.write_all(data).and_then(|()| file.sync_all()) {
        drop(file);
        let _ = fs::remove_file(&tmp);
        return Err(ArchiveError::Io(e));
    }
    drop(file);
    if let Err(e) = fs::rename(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        return Err(ArchiveError::Io(e));
    }
    Ok(())
}

/// Converts UTC Unix epoch seconds into `(YYYY-MM-DD, HH)` without extra date crates.
fn utc_date_hour(ts_sec: i64) -> (String, u32) {
    let days = ts_sec.div_euclid(86_400);
    let sec_of_day = ts_sec.rem_euclid(86_400);
    let hour = (sec_of_day / 3600) as u32;
    // Howard Hinnant civil-from-days algorithm.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };
    (format!("{year:04}-{m:02}-{d:02}"), hour)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    fn sample_record(license_tag: &str) -> SilverRecord {
        SilverRecord {
            pred_sec: Some(120),
            actual_sec: Some(180),
            delay_mod60_sec: Some(0),
            obs_age_sec: 15,
            is_no_data: false,
            journey_uid: "jv2_0123456789abcdef".to_string(),
            operator_uid: "de_fv:DB".to_string(),
            split_role: "none".to_string(),
            lineage_parent_uid: None,
            split_group_id: None,
            level_tag: "surface".to_string(),
            stop_cluster_id: "sc_surface_1".to_string(),
            ifopt_id: Some("de:06412:10".to_string()),
            license_tag: license_tag.to_string(),
            source_frame_ts_ms: 1_766_397_600_000,
            stop_sequence: 1,
            event_kind: "dep".to_string(),
        }
    }

    #[test]
    fn delfi_default_license_is_cc_by_sa_4() {
        assert_eq!(DELFI_RT_DEFAULT_LICENSE, OpenLicense::CcBySa4);
        assert_eq!(DELFI_RT_DEFAULT_LICENSE.as_tag(), "cc_by_sa_4");
    }

    #[test]
    fn bronze_and_silver_isolate_open_vs_gated_and_roundtrip() {
        let dir = tempfile::tempdir().unwrap();
        let writer = ArchiveWriter::new(dir.path(), ZstdNdjsonCodec::default());
        let ts = 1_766_397_600i64; // 2025-12-22 10:00:00Z

        let open_raw = OpenPayload::new(DELFI_RT_DEFAULT_LICENSE, b"protobuf-frame".as_slice());
        let b1 = writer.write_bronze_open(&open_raw, "pb", ts).unwrap();
        assert!(!b1.deduplicated);
        assert!(b1.path.to_string_lossy().contains("license=cc_by_sa_4"));
        let b2 = writer.write_bronze_open(&open_raw, "pb", ts).unwrap();
        assert!(b2.deduplicated);

        let gated_raw = GatedPayload::new_commercial_gated(b"{}".as_slice());
        let bg = writer.write_bronze_gated(&gated_raw, "json", ts).unwrap();
        assert!(
            bg.path
                .to_string_lossy()
                .contains("license=commercial_gated")
        );

        let open_recs = vec![sample_record("cc_by_sa_4")];
        let sr = writer
            .write_silver(
                &OpenPayload::new(DELFI_RT_DEFAULT_LICENSE, open_recs.as_slice()),
                ts,
            )
            .unwrap();
        assert!(sr.path.to_string_lossy().contains("license=cc_by_sa_4"));
        let decoded = writer.codec().decode(&fs::read(&sr.path).unwrap()).unwrap();
        assert_eq!(decoded, open_recs);

        // Reject smuggled commercial_gated tag inside OpenPayload.
        let bad = vec![sample_record("commercial_gated")];
        assert!(
            writer
                .write_silver(
                    &OpenPayload::new(DELFI_RT_DEFAULT_LICENSE, bad.as_slice()),
                    ts
                )
                .is_err()
        );

        let gated_recs = vec![sample_record("commercial_gated")];
        let gr = writer
            .write_gated(
                &GatedPayload::new_commercial_gated(gated_recs.as_slice()),
                ts,
            )
            .unwrap();
        assert!(
            gr.path
                .to_string_lossy()
                .contains("license=commercial_gated")
        );
    }

    #[test]
    fn zstd_ndjson_rejects_inflated_row_count_without_oom() {
        let hdr = SchemaHeader {
            columns: canonical_column_names(),
            row_count: usize::MAX,
        };
        let mut raw = serde_json::to_vec(&hdr).unwrap();
        raw.push(b'\n');
        let mut enc = zstd::Encoder::new(Vec::new(), 1).unwrap();
        enc.write_all(&raw).unwrap();
        let compressed = enc.finish().unwrap();
        let err = ZstdNdjsonCodec::default().decode(&compressed);
        assert!(matches!(err, Err(ArchiveError::Schema(_))));
    }

    #[test]
    fn bronze_rejects_invalid_fmt_extension() {
        let dir = tempfile::tempdir().unwrap();
        let writer = ArchiveWriter::new(dir.path(), ZstdNdjsonCodec::default());
        let open_raw = OpenPayload::new(DELFI_RT_DEFAULT_LICENSE, b"payload".as_slice());
        for bad in ["", ".", "../pb", "a/b", "a\\b", "..", "a.b.c"] {
            assert!(
                writer
                    .write_bronze_open(&open_raw, bad, 1_766_397_600)
                    .is_err(),
                "expected rejection for fmt={bad:?}"
            );
        }
        assert!(
            writer
                .write_bronze_open(&open_raw, ".pb", 1_766_397_600)
                .is_ok()
        );
    }

    #[cfg(feature = "parquet")]
    #[test]
    fn parquet_codec_encodes_exact_silver_schema_with_zstd() {
        let codec = ParquetCodec::default();
        let recs = vec![sample_record("cc_by_sa_4")];
        let bytes = codec.encode(&recs).unwrap();
        assert!(bytes.starts_with(b"PAR1") && bytes.ends_with(b"PAR1"));
        assert_eq!(ParquetCodec::arrow_schema().fields().len(), 17);
    }
}
