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

/// Silver record mirroring `rtr_core::SILVER_SCHEMA` (17 canonical columns)
/// plus the optional 18th provenance column `source_id` so `cc_by_4` vs
/// `cc_by_sa_4` feed provenance is preserved per row.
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
    /// Optional feed/source identifier distinguishing e.g. `siri_has_a_name` (`cc_by_4`)
    /// from `delfi_gtfs_rt` (`cc_by_sa_4`).
    #[serde(default)]
    pub source_id: Option<String>,
}

impl SilverRecord {
    /// Validates non-null required strings, optional `source_id`, and checks exact
    /// `license_tag` matches expectation.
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
        if let Some(sid) = &self.source_id
            && sid.trim().is_empty()
        {
            return Err(ArchiveError::Schema(
                "optional Silver column \"source_id\" must not be empty when present".into(),
            ));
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

/// Optional provenance column appended by `rtr-archive` beyond the 17 canonical
/// `rtr_core::SILVER_SCHEMA` columns.
pub const SILVER_SOURCE_ID_COLUMN: &str = "source_id";

fn canonical_column_names() -> Vec<String> {
    SILVER_SCHEMA.iter().map(|f| f.name.to_string()).collect()
}

fn archive_column_names() -> Vec<String> {
    let mut cols = canonical_column_names();
    cols.push(SILVER_SOURCE_ID_COLUMN.to_string());
    cols
}

impl ArchiveCodec for ZstdNdjsonCodec {
    fn extension(&self) -> &'static str {
        "ndjson.zst"
    }

    fn encode(&self, records: &[SilverRecord]) -> Result<Vec<u8>> {
        let mut raw = Vec::new();
        let hdr = SchemaHeader {
            columns: archive_column_names(),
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
        if hdr.columns != archive_column_names() && hdr.columns != canonical_column_names() {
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
        let mut fields: Vec<Field> = SILVER_SCHEMA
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
        fields.push(Field::new(SILVER_SOURCE_ID_COLUMN, DataType::Utf8, true));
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
            Arc::new(StringArray::from(
                records
                    .iter()
                    .map(|r| r.source_id.as_deref())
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

    fn decode(&self, bytes: &[u8]) -> Result<Vec<SilverRecord>> {
        use std::sync::atomic::{AtomicU64, Ordering};

        use arrow_array::{
            Array, BooleanArray, Int8Array, Int32Array, Int64Array, RecordBatch, StringArray,
        };
        use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

        // parquet 53.x implements ChunkReader for std::fs::File and bytes::Bytes;
        // materialize through an ephemeral temp file to avoid adding a direct `bytes` dep.
        struct TempParquetGuard(PathBuf);
        impl Drop for TempParquetGuard {
            fn drop(&mut self) {
                let _ = fs::remove_file(&self.0);
            }
        }
        static DECODE_NONCE: AtomicU64 = AtomicU64::new(0);
        let (tmp_path, mut tmp_file) = {
            let mut attempt = 0u32;
            loop {
                let nonce = DECODE_NONCE.fetch_add(1, Ordering::Relaxed);
                let candidate = std::env::temp_dir().join(format!(
                    "rtr_archive_decode_{}_{nonce}.parquet",
                    std::process::id()
                ));
                let mut opts = fs::OpenOptions::new();
                opts.read(true).write(true).create_new(true);
                #[cfg(unix)]
                {
                    use std::os::unix::fs::OpenOptionsExt;
                    opts.mode(0o600);
                }
                match opts.open(&candidate) {
                    Ok(f) => break (candidate, f),
                    Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists && attempt < 64 => {
                        attempt += 1;
                    }
                    Err(e) => return Err(ArchiveError::Io(e)),
                }
            }
        };
        let _guard = TempParquetGuard(tmp_path.clone());
        // Unlink immediately on Unix so even SIGKILL cannot leak the ephemeral file.
        #[cfg(unix)]
        let _ = fs::remove_file(&tmp_path);
        tmp_file.write_all(bytes)?;
        tmp_file.flush()?;
        use std::io::Seek;
        tmp_file.rewind()?;

        fn req_col<'a>(batch: &'a RecordBatch, name: &str) -> Result<&'a dyn Array> {
            batch
                .column_by_name(name)
                .map(|c| c.as_ref())
                .ok_or_else(|| ArchiveError::Schema(format!("missing Parquet column {name:?}")))
        }
        fn as_i32<'a>(batch: &'a RecordBatch, name: &str) -> Result<&'a Int32Array> {
            req_col(batch, name)?
                .as_any()
                .downcast_ref::<Int32Array>()
                .ok_or_else(|| ArchiveError::Schema(format!("column {name:?} is not Int32")))
        }
        fn as_i64<'a>(batch: &'a RecordBatch, name: &str) -> Result<&'a Int64Array> {
            req_col(batch, name)?
                .as_any()
                .downcast_ref::<Int64Array>()
                .ok_or_else(|| ArchiveError::Schema(format!("column {name:?} is not Int64")))
        }
        fn as_i8<'a>(batch: &'a RecordBatch, name: &str) -> Result<&'a Int8Array> {
            req_col(batch, name)?
                .as_any()
                .downcast_ref::<Int8Array>()
                .ok_or_else(|| ArchiveError::Schema(format!("column {name:?} is not Int8")))
        }
        fn as_bool<'a>(batch: &'a RecordBatch, name: &str) -> Result<&'a BooleanArray> {
            req_col(batch, name)?
                .as_any()
                .downcast_ref::<BooleanArray>()
                .ok_or_else(|| ArchiveError::Schema(format!("column {name:?} is not Boolean")))
        }
        fn as_utf8<'a>(batch: &'a RecordBatch, name: &str) -> Result<&'a StringArray> {
            req_col(batch, name)?
                .as_any()
                .downcast_ref::<StringArray>()
                .ok_or_else(|| ArchiveError::Schema(format!("column {name:?} is not Utf8")))
        }
        fn req_str(arr: &StringArray, row: usize, name: &str) -> Result<String> {
            if arr.is_null(row) {
                return Err(ArchiveError::Schema(format!(
                    "null value in required Parquet column {name:?} row {row}"
                )));
            }
            Ok(arr.value(row).to_string())
        }
        fn opt_str(arr: &StringArray, row: usize) -> Option<String> {
            (!arr.is_null(row)).then(|| arr.value(row).to_string())
        }

        let reader = ParquetRecordBatchReaderBuilder::try_new(tmp_file)
            .map_err(|e| ArchiveError::Codec(e.to_string()))?
            .build()
            .map_err(|e| ArchiveError::Codec(e.to_string()))?;

        let mut out = Vec::new();
        for batch_res in reader {
            let batch = batch_res.map_err(|e| ArchiveError::Codec(e.to_string()))?;
            let pred_sec = as_i32(&batch, "pred_sec")?;
            let actual_sec = as_i32(&batch, "actual_sec")?;
            let delay_mod60_sec = as_i8(&batch, "delay_mod60_sec")?;
            let obs_age_sec = as_i32(&batch, "obs_age_sec")?;
            let is_no_data = as_bool(&batch, "is_no_data")?;
            let journey_uid = as_utf8(&batch, "journey_uid")?;
            let operator_uid = as_utf8(&batch, "operator_uid")?;
            let split_role = as_utf8(&batch, "split_role")?;
            let lineage_parent_uid = as_utf8(&batch, "lineage_parent_uid")?;
            let split_group_id = as_utf8(&batch, "split_group_id")?;
            let level_tag = as_utf8(&batch, "level_tag")?;
            let stop_cluster_id = as_utf8(&batch, "stop_cluster_id")?;
            let ifopt_id = as_utf8(&batch, "ifopt_id")?;
            let license_tag = as_utf8(&batch, "license_tag")?;
            let source_frame_ts_ms = as_i64(&batch, "source_frame_ts_ms")?;
            let stop_sequence = as_i32(&batch, "stop_sequence")?;
            let event_kind = as_utf8(&batch, "event_kind")?;
            // Optional for backward compatibility with legacy 17-column Parquet files.
            let source_id = match batch.column_by_name(SILVER_SOURCE_ID_COLUMN) {
                Some(col) => Some(col.as_any().downcast_ref::<StringArray>().ok_or_else(|| {
                    ArchiveError::Schema("column \"source_id\" is not Utf8".into())
                })?),
                None => None,
            };

            for row in 0..batch.num_rows() {
                if obs_age_sec.is_null(row)
                    || is_no_data.is_null(row)
                    || source_frame_ts_ms.is_null(row)
                    || stop_sequence.is_null(row)
                {
                    return Err(ArchiveError::Schema(format!(
                        "null value in required Parquet numeric/bool column at row {row}"
                    )));
                }
                out.push(SilverRecord {
                    pred_sec: (!pred_sec.is_null(row)).then(|| pred_sec.value(row)),
                    actual_sec: (!actual_sec.is_null(row)).then(|| actual_sec.value(row)),
                    delay_mod60_sec: (!delay_mod60_sec.is_null(row))
                        .then(|| delay_mod60_sec.value(row)),
                    obs_age_sec: obs_age_sec.value(row),
                    is_no_data: is_no_data.value(row),
                    journey_uid: req_str(journey_uid, row, "journey_uid")?,
                    operator_uid: req_str(operator_uid, row, "operator_uid")?,
                    split_role: req_str(split_role, row, "split_role")?,
                    lineage_parent_uid: opt_str(lineage_parent_uid, row),
                    split_group_id: opt_str(split_group_id, row),
                    level_tag: req_str(level_tag, row, "level_tag")?,
                    stop_cluster_id: req_str(stop_cluster_id, row, "stop_cluster_id")?,
                    ifopt_id: opt_str(ifopt_id, row),
                    license_tag: req_str(license_tag, row, "license_tag")?,
                    source_frame_ts_ms: source_frame_ts_ms.value(row),
                    stop_sequence: stop_sequence.value(row),
                    event_kind: req_str(event_kind, row, "event_kind")?,
                    source_id: source_id.and_then(|arr| opt_str(arr, row)),
                });
            }
        }
        Ok(out)
    }
}

/// Metadata sidecar persisted alongside each Bronze frame written via
/// [`ArchiveWriter::write_bronze_open_with_meta`] / [`ArchiveWriter::write_bronze_gated_with_meta`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BronzeFrameMeta {
    pub feed_id: String,
    pub license_tag: String,
    pub fmt: String,
    pub cadence: String,
    pub captured_ts_sec: i64,
    pub sha256: String,
    pub raw_bytes: usize,
    pub compressed_bytes: usize,
    pub etag: Option<String>,
    pub last_modified: Option<String>,
    pub header_ts_sec: Option<i64>,
}

/// Request metadata for writing a feed-partitioned Bronze frame + `.meta.json` sidecar.
#[derive(Debug, Clone, Copy)]
pub struct BronzeFrameRequest<'a> {
    pub feed_id: &'a str,
    pub fmt: &'a str,
    pub cadence: &'a str,
    pub captured_ts_sec: i64,
    pub etag: Option<&'a str>,
    pub last_modified: Option<&'a str>,
    pub header_ts_sec: Option<i64>,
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

    /// Writes an open-licensed raw Bronze frame (`zstd`) plus `.meta.json` sidecar under
    /// `bronze/license=<tag>/feed=<feed_id>/dt=YYYY-MM-DD/hr=HH/<cadence>_<ts>_<sha12>.<fmt>.zst`.
    pub fn write_bronze_open_with_meta(
        &self,
        payload: &OpenPayload<&[u8]>,
        req: &BronzeFrameRequest<'_>,
    ) -> Result<WriteResult> {
        self.write_bronze_with_meta_inner(payload.inner(), payload.license().as_tag(), req)
    }

    /// Writes a commercial-gated raw Bronze frame (`zstd`) plus `.meta.json` sidecar under
    /// `bronze/license=commercial_gated/feed=<feed_id>/dt=YYYY-MM-DD/hr=HH/<cadence>_<ts>_<sha12>.<fmt>.zst`.
    #[allow(dead_code)]
    pub fn write_bronze_gated_with_meta(
        &self,
        payload: &GatedPayload<&[u8]>,
        req: &BronzeFrameRequest<'_>,
    ) -> Result<WriteResult> {
        self.write_bronze_with_meta_inner(payload.inner(), payload.license_tag(), req)
    }

    fn write_bronze_with_meta_inner(
        &self,
        raw: &[u8],
        license_tag: &str,
        req: &BronzeFrameRequest<'_>,
    ) -> Result<WriteResult> {
        let clean_fmt = validate_segment(req.fmt.trim_start_matches('.'), 16, "format extension")?;
        let feed_id = validate_segment(req.feed_id, 64, "feed_id")?;
        let cadence = validate_segment(req.cadence, 32, "cadence")?;
        let sha = sha256_hex(raw);
        let (date, hour) = utc_date_hour(req.captured_ts_sec);
        let dir = self
            .root
            .join("bronze")
            .join(format!("license={license_tag}"))
            .join(format!("feed={feed_id}"))
            .join(format!("dt={date}"))
            .join(format!("hr={hour:02}"));
        fs::create_dir_all(&dir)?;
        let stem = format!(
            "{cadence}_{}_{}.{clean_fmt}.zst",
            req.captured_ts_sec,
            &sha[..12]
        );
        let path = dir.join(&stem);
        let meta_path = dir.join(format!("{stem}.meta.json"));
        if path.exists() && meta_path.exists() {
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
        let meta = BronzeFrameMeta {
            feed_id: feed_id.to_string(),
            license_tag: license_tag.to_string(),
            fmt: clean_fmt.to_string(),
            cadence: cadence.to_string(),
            captured_ts_sec: req.captured_ts_sec,
            sha256: sha.clone(),
            raw_bytes: raw.len(),
            compressed_bytes: compressed.len(),
            etag: req.etag.map(str::to_string),
            last_modified: req.last_modified.map(str::to_string),
            header_ts_sec: req.header_ts_sec,
        };
        let meta_bytes = serde_json::to_vec(&meta)?;
        // Write sidecar before the data file so uploaders never observe a new data
        // file (and advance ACK watermarks) before its `.meta.json` exists.
        atomic_write(&meta_path, &meta_bytes)?;
        if !path.exists() {
            atomic_write(&path, &compressed)?;
        }
        Ok(WriteResult {
            path,
            sha256: sha,
            rows: 1,
            license_tag: license_tag.to_string(),
            deduplicated: false,
        })
    }

    fn write_bronze_inner(
        &self,
        raw: &[u8],
        license_tag: &str,
        fmt: &str,
        captured_ts_sec: i64,
    ) -> Result<WriteResult> {
        let clean_fmt = validate_segment(fmt.trim_start_matches('.'), 16, "format extension")?;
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

fn validate_segment<'a>(raw: &'a str, max_len: usize, label: &str) -> Result<&'a str> {
    if raw.is_empty()
        || raw.len() > max_len
        || !raw
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        return Err(ArchiveError::Schema(format!(
            "invalid Bronze {label} {raw:?}"
        )));
    }
    Ok(raw)
}

/// Per-`(license_tag, feed_id)` max uploaded frame timestamp (epoch seconds).
pub type UploadAckWatermarks = std::collections::HashMap<(String, String), i64>;

/// Parses an optional `.upload_ack.json` watermark map (`"<license>/<feed>": max_uploaded_ts_sec`).
/// Returns `Ok(None)` when the file does not exist (no uploader active),
/// `Ok(Some(map))` when present and valid, or `Err(msg)` if present but unreadable/corrupt.
pub fn try_load_upload_ack_watermarks(
    ack_path: &Path,
) -> std::result::Result<Option<UploadAckWatermarks>, String> {
    let raw = match fs::read(ack_path) {
        Ok(bytes) => bytes,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(format!("failed to read {}: {err}", ack_path.display())),
    };
    let map = serde_json::from_slice::<std::collections::HashMap<String, i64>>(&raw)
        .map_err(|err| format!("failed to parse {}: {err}", ack_path.display()))?;
    let mut out = UploadAckWatermarks::new();
    for (k, ts) in map {
        if let Some((lic, feed)) = k.split_once('/') {
            out.insert((lic.to_string(), feed.to_string()), ts);
        }
    }
    Ok(Some(out))
}

/// Parses an optional `.upload_ack.json` watermark map, returning an empty map if missing or invalid.
pub fn load_upload_ack_watermarks(ack_path: &Path) -> UploadAckWatermarks {
    try_load_upload_ack_watermarks(ack_path)
        .ok()
        .flatten()
        .unwrap_or_default()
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
        sample_record_with_source(license_tag, Some("delfi_gtfs_rt"))
    }

    fn sample_record_with_source(license_tag: &str, source_id: Option<&str>) -> SilverRecord {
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
            source_id: source_id.map(str::to_string),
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
    fn bronze_with_meta_writes_feed_partition_and_sidecar() {
        let dir = tempfile::tempdir().unwrap();
        let writer = ArchiveWriter::new(dir.path(), ZstdNdjsonCodec::default());
        let ts = 1_766_397_600i64;
        let payload_bytes = b"<Siri><ServiceDelivery/></Siri>";
        let open_raw = OpenPayload::new(OpenLicense::CcBy4, payload_bytes.as_slice());
        let req = BronzeFrameRequest {
            feed_id: "siri_hasaname",
            fmt: "xml",
            cadence: "raw_5min",
            captured_ts_sec: ts,
            etag: Some("W/\"abc\""),
            last_modified: Some("Tue, 22 Dec 2026 10:00:00 GMT"),
            header_ts_sec: Some(ts - 5),
        };
        let r1 = writer.write_bronze_open_with_meta(&open_raw, &req).unwrap();
        assert!(!r1.deduplicated);
        let p_str = r1.path.to_string_lossy();
        assert!(p_str.contains("license=cc_by_4/feed=siri_hasaname/dt=2025-12-22/hr=10/"));
        assert!(p_str.contains("raw_5min_1766397600_"));
        assert!(p_str.ends_with(".xml.zst"));

        let meta_path = PathBuf::from(format!("{}.meta.json", r1.path.display()));
        assert!(meta_path.is_file());
        let meta: BronzeFrameMeta = serde_json::from_slice(&fs::read(&meta_path).unwrap()).unwrap();
        assert_eq!(meta.feed_id, "siri_hasaname");
        assert_eq!(meta.license_tag, "cc_by_4");
        assert_eq!(meta.fmt, "xml");
        assert_eq!(meta.cadence, "raw_5min");
        assert_eq!(meta.captured_ts_sec, ts);
        assert_eq!(meta.sha256, r1.sha256);
        assert_eq!(meta.sha256.len(), 64);
        assert_eq!(meta.raw_bytes, payload_bytes.len());
        assert!(meta.compressed_bytes > 0);
        assert_eq!(meta.etag.as_deref(), Some("W/\"abc\""));
        assert_eq!(
            meta.last_modified.as_deref(),
            Some("Tue, 22 Dec 2026 10:00:00 GMT")
        );
        assert_eq!(meta.header_ts_sec, Some(ts - 5));

        let r2 = writer.write_bronze_open_with_meta(&open_raw, &req).unwrap();
        assert!(r2.deduplicated);

        // Reject path traversal / invalid feed_id and cadence.
        for bad in ["", "../evil", "a/b", "a.b", "bad feed"] {
            let bad_req = BronzeFrameRequest {
                feed_id: bad,
                ..req
            };
            assert!(
                writer
                    .write_bronze_open_with_meta(&open_raw, &bad_req)
                    .is_err()
            );
            let bad_cad = BronzeFrameRequest {
                cadence: bad,
                ..req
            };
            assert!(
                writer
                    .write_bronze_open_with_meta(&open_raw, &bad_cad)
                    .is_err()
            );
        }

        // Upload ACK checked loader distinguishes absent vs valid vs corrupt.
        let ack_path = dir.path().join(".upload_ack.json");
        assert!(matches!(
            try_load_upload_ack_watermarks(&ack_path),
            Ok(None)
        ));
        fs::write(&ack_path, br#"{"cc_by_4/siri_hasaname": 123}"#).unwrap();
        let loaded = try_load_upload_ack_watermarks(&ack_path).unwrap().unwrap();
        assert_eq!(
            loaded.get(&("cc_by_4".to_string(), "siri_hasaname".to_string())),
            Some(&123)
        );
        fs::write(&ack_path, b"{corrupt").unwrap();
        assert!(try_load_upload_ack_watermarks(&ack_path).is_err());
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

    #[test]
    fn ndjson_preserves_source_id_and_reads_legacy_17_col() {
        let dir = tempfile::tempdir().unwrap();
        let writer = ArchiveWriter::new(dir.path(), ZstdNdjsonCodec::default());
        let ts = 1_766_397_600i64;

        let cc_by_recs = vec![sample_record_with_source(
            "cc_by_4",
            Some("siri_has_a_name"),
        )];
        let cc_by_sa_recs = vec![sample_record_with_source(
            "cc_by_sa_4",
            Some("delfi_gtfs_rt"),
        )];
        let r1 = writer
            .write_silver(
                &OpenPayload::new(OpenLicense::CcBy4, cc_by_recs.as_slice()),
                ts,
            )
            .unwrap();
        let r2 = writer
            .write_silver(
                &OpenPayload::new(OpenLicense::CcBySa4, cc_by_sa_recs.as_slice()),
                ts,
            )
            .unwrap();
        assert!(r1.path.to_string_lossy().contains("license=cc_by_4"));
        assert!(r2.path.to_string_lossy().contains("license=cc_by_sa_4"));
        let d1 = writer.codec().decode(&fs::read(&r1.path).unwrap()).unwrap();
        let d2 = writer.codec().decode(&fs::read(&r2.path).unwrap()).unwrap();
        assert_eq!(d1, cc_by_recs);
        assert_eq!(d2, cc_by_sa_recs);

        // Reject empty source_id.
        let bad = vec![sample_record_with_source("cc_by_4", Some("   "))];
        assert!(
            writer
                .write_silver(&OpenPayload::new(OpenLicense::CcBy4, bad.as_slice()), ts)
                .is_err()
        );

        // Legacy 17-column NDJSON without source_id decodes cleanly with source_id = None.
        let hdr = SchemaHeader {
            columns: canonical_column_names(),
            row_count: 1,
        };
        let mut legacy_rec = serde_json::to_value(sample_record("cc_by_sa_4")).unwrap();
        legacy_rec.as_object_mut().unwrap().remove("source_id");
        let mut raw = serde_json::to_vec(&hdr).unwrap();
        raw.push(b'\n');
        raw.extend_from_slice(&serde_json::to_vec(&legacy_rec).unwrap());
        raw.push(b'\n');
        let mut enc = zstd::Encoder::new(Vec::new(), 1).unwrap();
        enc.write_all(&raw).unwrap();
        let compressed = enc.finish().unwrap();
        let decoded = ZstdNdjsonCodec::default().decode(&compressed).unwrap();
        assert_eq!(decoded.len(), 1);
        assert_eq!(decoded.first().unwrap().source_id, None);
    }

    #[cfg(feature = "parquet")]
    #[test]
    fn parquet_codec_encodes_exact_silver_schema_with_zstd() {
        let codec = ParquetCodec::default();
        let recs = vec![
            sample_record_with_source("cc_by_4", Some("siri_has_a_name")),
            sample_record_with_source("cc_by_sa_4", None),
        ];
        let bytes = codec.encode(&recs).unwrap();
        assert!(bytes.starts_with(b"PAR1") && bytes.ends_with(b"PAR1"));
        assert_eq!(ParquetCodec::arrow_schema().fields().len(), 18);
        let decoded = codec.decode(&bytes).unwrap();
        assert_eq!(decoded, recs);
    }

    #[cfg(feature = "parquet")]
    #[test]
    fn parquet_codec_decodes_legacy_17_col_without_source_id() {
        use std::sync::Arc;

        use arrow_array::{
            ArrayRef, BooleanArray, Int8Array, Int32Array, Int64Array, RecordBatch, StringArray,
        };
        use arrow_schema::{DataType, Field, Schema};
        use parquet::arrow::ArrowWriter;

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
        let schema = Arc::new(Schema::new(fields));
        assert_eq!(schema.fields().len(), 17);

        let rec = sample_record_with_source("cc_by_sa_4", None);
        let cols: Vec<ArrayRef> = vec![
            Arc::new(Int32Array::from(vec![rec.pred_sec])),
            Arc::new(Int32Array::from(vec![rec.actual_sec])),
            Arc::new(Int8Array::from(vec![rec.delay_mod60_sec])),
            Arc::new(Int32Array::from(vec![rec.obs_age_sec])),
            Arc::new(BooleanArray::from(vec![rec.is_no_data])),
            Arc::new(StringArray::from(vec![rec.journey_uid.as_str()])),
            Arc::new(StringArray::from(vec![rec.operator_uid.as_str()])),
            Arc::new(StringArray::from(vec![rec.split_role.as_str()])),
            Arc::new(StringArray::from(vec![rec.lineage_parent_uid.as_deref()])),
            Arc::new(StringArray::from(vec![rec.split_group_id.as_deref()])),
            Arc::new(StringArray::from(vec![rec.level_tag.as_str()])),
            Arc::new(StringArray::from(vec![rec.stop_cluster_id.as_str()])),
            Arc::new(StringArray::from(vec![rec.ifopt_id.as_deref()])),
            Arc::new(StringArray::from(vec![rec.license_tag.as_str()])),
            Arc::new(Int64Array::from(vec![rec.source_frame_ts_ms])),
            Arc::new(Int32Array::from(vec![rec.stop_sequence])),
            Arc::new(StringArray::from(vec![rec.event_kind.as_str()])),
        ];
        let batch = RecordBatch::try_new(schema.clone(), cols).unwrap();
        let mut buf = Vec::new();
        {
            let mut writer = ArrowWriter::try_new(&mut buf, schema, None).unwrap();
            writer.write(&batch).unwrap();
            writer.close().unwrap();
        }
        let decoded = ParquetCodec::default().decode(&buf).unwrap();
        assert_eq!(decoded, vec![rec]);
    }
}
