//! One-shot read-only `eval_audit.sqlite` → NDJSON exporter built on
//! [`crate::sqlite::SqliteReader`].

use std::collections::BTreeSet;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use serde::Serialize;

use crate::error::{CliError, CliResult};
use crate::sqlite::{ColumnDef, SqliteReader, Value, parse_create_table_columns};
use crate::util::write_file;

/// Per-table export stats.
#[derive(Debug, Clone, Serialize)]
pub struct ExportedTable {
    pub table: String,
    pub output_file: String,
    pub rows_exported: u64,
    pub columns: Vec<String>,
    pub skipped_reason: Option<String>,
}

/// Summary written to `<out_dir>/export_manifest.json`.
#[derive(Debug, Clone, Serialize)]
pub struct ImportSummary {
    pub source_file: String,
    pub page_size: usize,
    pub wal_ignored: bool,
    pub total_rows: u64,
    pub tables: Vec<ExportedTable>,
}

/// Options for [`export_sqlite_to_ndjson`].
#[derive(Debug, Clone, Default)]
pub struct ImportOptions {
    pub allow_wal_ignore: bool,
    pub table_filter: Option<BTreeSet<String>>,
    pub limit_per_table: Option<u64>,
}

/// Exports user tables from a read-only SQLite database to `<out_dir>/<table>.ndjson`.
/// Never opens the source file for writing.
pub fn export_sqlite_to_ndjson(
    db_path: &Path,
    out_dir: &Path,
    opts: &ImportOptions,
) -> CliResult<ImportSummary> {
    let mut reader = SqliteReader::open_read_only(db_path, opts.allow_wal_ignore)?;
    std::fs::create_dir_all(out_dir).map_err(|e| CliError::io(out_dir, e))?;

    let schema = reader.read_schema()?;
    let mut exported = Vec::new();
    let mut total_rows = 0u64;

    for entry in schema {
        if entry.entry_type != "table" {
            continue;
        }
        if entry.name.starts_with("sqlite_") {
            continue;
        }
        if let Some(ref filter) = opts.table_filter
            && !filter.contains(&entry.name)
        {
            continue;
        }
        if !is_safe_table_name(&entry.name) {
            exported.push(ExportedTable {
                table: entry.name,
                output_file: String::new(),
                rows_exported: 0,
                columns: Vec::new(),
                skipped_reason: Some("unsafe characters in table name".into()),
            });
            continue;
        }
        let Some(sql) = entry.sql.as_deref() else {
            exported.push(ExportedTable {
                table: entry.name,
                output_file: String::new(),
                rows_exported: 0,
                columns: Vec::new(),
                skipped_reason: Some("missing CREATE TABLE sql".into()),
            });
            continue;
        };

        let (cols, is_without_rowid) = parse_create_table_columns(sql)?;
        if is_without_rowid {
            exported.push(ExportedTable {
                table: entry.name,
                output_file: String::new(),
                rows_exported: 0,
                columns: cols.iter().map(|c| c.name.clone()).collect(),
                skipped_reason: Some("WITHOUT ROWID tables are unsupported".into()),
            });
            continue;
        }

        let file_name = format!("{}.ndjson", entry.name);
        let out_path = out_dir.join(&file_name);
        let f = File::create(&out_path).map_err(|e| CliError::io(&out_path, e))?;
        let mut writer = BufWriter::with_capacity(1 << 16, f);

        let mut rows_written = 0u64;
        let limit = opts.limit_per_table;
        let mut write_err: Option<CliError> = None;

        reader.visit_table_btree(entry.rootpage, |row| {
            if let Some(max_rows) = limit
                && rows_written >= max_rows
            {
                return Ok(());
            }
            if write_err.is_some() {
                return Ok(());
            }
            let obj = row_to_json_object(&cols, row.rowid, &row.values);
            if let Err(e) = serde_json::to_writer(&mut writer, &obj)
                .map_err(CliError::from)
                .and_then(|()| {
                    writer
                        .write_all(b"\n")
                        .map_err(|e| CliError::io(&out_path, e))
                })
            {
                write_err = Some(e);
                return Ok(());
            }
            rows_written += 1;
            Ok(())
        })?;

        if let Some(e) = write_err {
            return Err(e);
        }
        writer.flush().map_err(|e| CliError::io(&out_path, e))?;

        total_rows += rows_written;
        exported.push(ExportedTable {
            table: entry.name,
            output_file: file_name,
            rows_exported: rows_written,
            columns: cols.iter().map(|c| c.name.clone()).collect(),
            skipped_reason: None,
        });
    }

    let summary = ImportSummary {
        source_file: db_path.display().to_string(),
        page_size: reader.header.page_size,
        wal_ignored: opts.allow_wal_ignore,
        total_rows,
        tables: exported,
    };
    let manifest_path = out_dir.join("export_manifest.json");
    let manifest_json = crate::util::to_pretty_json(&summary)?;
    write_file(&manifest_path, manifest_json.as_bytes())?;
    Ok(summary)
}

fn is_safe_table_name(name: &str) -> bool {
    !name.is_empty()
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

fn row_to_json_object(cols: &[ColumnDef], rowid: i64, values: &[Value]) -> serde_json::Value {
    let mut map = serde_json::Map::with_capacity(cols.len().max(values.len()));
    for (idx, col) in cols.iter().enumerate() {
        let json_val = match values.get(idx) {
            Some(Value::Null) if col.is_integer_pk_alias => serde_json::json!(rowid),
            Some(v) => v.to_json(),
            None if col.is_integer_pk_alias => serde_json::json!(rowid),
            None => serde_json::Value::Null,
        };
        map.insert(col.name.clone(), json_val);
    }
    // Preserve trailing columns added via ALTER TABLE if not present in CREATE TABLE body.
    if values.len() > cols.len() {
        for idx in cols.len()..values.len() {
            if let Some(v) = values.get(idx) {
                map.insert(format!("_col_{idx}"), v.to_json());
            }
        }
    }
    serde_json::Value::Object(map)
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
    use crate::util::testutil::TempDir;

    #[test]
    fn exports_synthetic_sqlite_to_ndjson_without_mutating_source() {
        let mut src = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        src.push("../../fixtures/synthetic/eval_audit_synthetic.sqlite");
        let before = std::fs::read(&src).unwrap();

        let out = TempDir::new("export-ndjson");
        let summary = export_sqlite_to_ndjson(&src, out.path(), &ImportOptions::default()).unwrap();
        assert_eq!(summary.total_rows, 85); // 60 frames + 25 leg_snapshots
        assert!(out.path().join("frames.ndjson").is_file());
        assert!(out.path().join("leg_snapshots.ndjson").is_file());
        assert!(out.path().join("export_manifest.json").is_file());

        let frames_txt = std::fs::read_to_string(out.path().join("frames.ndjson")).unwrap();
        let lines: Vec<&str> = frames_txt.lines().collect();
        assert_eq!(lines.len(), 60);
        let first: serde_json::Value = serde_json::from_str(lines[0]).unwrap();
        // INTEGER PRIMARY KEY alias substituted from rowid.
        assert_eq!(first["frame_id"], 1);
        assert!(first["payload"].as_str().unwrap().len() > 1200);

        // Source file is byte-for-byte untouched.
        let after = std::fs::read(&src).unwrap();
        assert_eq!(before, after);
    }

    #[test]
    fn supports_table_filter_and_row_limit() {
        let mut src = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        src.push("../../fixtures/synthetic/eval_audit_synthetic.sqlite");
        let out = TempDir::new("export-limit");
        let mut filter = BTreeSet::new();
        filter.insert("leg_snapshots".to_string());
        let opts = ImportOptions {
            allow_wal_ignore: false,
            table_filter: Some(filter),
            limit_per_table: Some(5),
        };
        let summary = export_sqlite_to_ndjson(&src, out.path(), &opts).unwrap();
        assert_eq!(summary.tables.len(), 1);
        assert_eq!(summary.total_rows, 5);
        assert!(!out.path().join("frames.ndjson").exists());
    }
}
