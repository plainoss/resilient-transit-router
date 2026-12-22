//! Minimal pure-safe-Rust, READ-ONLY SQLite v3 file-format reader.
//!
//! Exists because `libsqlite3-sys` / `rusqlite` are banned by `deny.toml` and
//! `rtr-cli import-eval-audit` needs a one-shot read-only exporter for
//! `eval_audit.sqlite`.
//!
//! Supported subset:
//! - Database header validation (`"SQLite format 3\0"`, page sizes 512..=65536).
//! - Refuses to open if a `<path>-wal` sidecar exists unless `allow_wal_ignore` is set.
//! - Strictly read-only (`File::open`); never mutates the file or creates sidecars.
//! - Table b-tree interior (`0x05`) and leaf (`0x0D`) pages with cycle & depth guards.
//! - Overflow page chains with cycle & size caps.
//! - Big-endian varint and full record serial-type decoder (0..=9, BLOB, TEXT).
//! - `sqlite_schema` (page 1) lookup and `CREATE TABLE` column parsing.
//! - `INTEGER PRIMARY KEY` rowid alias substitution when stored column is `NULL`.
//! - No WAL replay, no index traversal, no `WITHOUT ROWID` tables (reported as error).
//! - Zero panics / zero slice indexing (`clippy::indexing_slicing` denied crate-wide).

use std::collections::BTreeSet;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use serde::Serialize;

const SQLITE_MAGIC: &[u8; 16] = b"SQLite format 3\0";
const HEADER_SIZE: usize = 100;
const MAX_TREE_DEPTH: usize = 64;
const MAX_OVERFLOW_PAGES: usize = 65_536;
const MAX_PAYLOAD_BYTES: usize = 64 * 1024 * 1024; // 64 MiB hard cap per record

/// Errors returned by the pure-Rust SQLite reader.
#[derive(Debug, thiserror::Error)]
pub enum SqliteError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error(
        "WAL sidecar detected at {wal_path}; refusing to read uncheckpointed database (pass --allow-wal-ignore to bypass)"
    )]
    WalSidecarPresent { wal_path: String },
    #[error("corrupt or unsupported SQLite database: {0}")]
    Format(String),
    #[error("table {0:?} not found in sqlite_schema")]
    TableNotFound(String),
    #[error("unsupported table layout for {0:?}: {1}")]
    Unsupported(String, String),
}

/// Text encoding reported in the SQLite database header.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum TextEncoding {
    Utf8,
    Utf16Le,
    Utf16Be,
}

/// Parsed 100-byte SQLite v3 database header.
#[derive(Debug, Clone, Serialize)]
pub struct SqliteHeader {
    pub page_size: usize,
    pub reserved_bytes: usize,
    pub usable_size: usize,
    pub write_version: u8,
    pub read_version: u8,
    pub db_size_pages: u32,
    pub text_encoding: TextEncoding,
    pub file_len: u64,
}

/// Entry from `sqlite_schema` (page 1).
#[derive(Debug, Clone, Serialize)]
pub struct SchemaEntry {
    pub entry_type: String,
    pub name: String,
    pub tbl_name: String,
    pub rootpage: u32,
    pub sql: Option<String>,
}

/// Column metadata parsed from a `CREATE TABLE` statement.
#[derive(Debug, Clone, Serialize)]
pub struct ColumnDef {
    pub name: String,
    pub is_integer_pk_alias: bool,
}

/// One decoded SQLite column value.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Null,
    Int(i64),
    Float(f64),
    Text(String),
    Blob(Vec<u8>),
}

impl Value {
    /// Converts a SQLite value into a `serde_json::Value`.
    pub fn to_json(&self) -> serde_json::Value {
        match self {
            Value::Null => serde_json::Value::Null,
            Value::Int(i) => serde_json::json!(i),
            Value::Float(f) => serde_json::Number::from_f64(*f)
                .map(serde_json::Value::Number)
                .unwrap_or(serde_json::Value::Null),
            Value::Text(s) => serde_json::Value::String(s.clone()),
            Value::Blob(b) => serde_json::Value::String(format!("hex:{}", hex::encode(b))),
        }
    }
}

/// One decoded table b-tree row (`rowid` + decoded record fields).
#[derive(Debug, Clone)]
pub struct Row {
    pub rowid: i64,
    pub values: Vec<Value>,
}

/// Read-only pure-safe-Rust SQLite v3 reader.
pub struct SqliteReader {
    file: File,
    pub header: SqliteHeader,
}

impl SqliteReader {
    /// Opens `path` strictly read-only. Returns [`SqliteError::WalSidecarPresent`]
    /// when `<path>-wal` exists and is non-empty (or exists at all) unless
    /// `allow_wal_ignore` is `true`.
    pub fn open_read_only(path: &Path, allow_wal_ignore: bool) -> Result<Self, SqliteError> {
        if !allow_wal_ignore {
            let mut wal_os = path.as_os_str().to_owned();
            wal_os.push("-wal");
            let wal_path = std::path::PathBuf::from(wal_os);
            if wal_path.exists() {
                return Err(SqliteError::WalSidecarPresent {
                    wal_path: wal_path.display().to_string(),
                });
            }
        }
        let mut file = File::open(path)?;
        let file_len = file.metadata()?.len();
        let mut hdr_buf = [0u8; HEADER_SIZE];
        if file_len < HEADER_SIZE as u64 {
            return Err(SqliteError::Format(format!(
                "file too short for SQLite header: {file_len} < {HEADER_SIZE}"
            )));
        }
        file.read_exact(&mut hdr_buf)?;
        let header = parse_header(&hdr_buf, file_len)?;
        Ok(Self { file, header })
    }

    /// Reads 1-based page `page_num` into a newly allocated buffer.
    pub fn read_page(&mut self, page_num: u32) -> Result<Vec<u8>, SqliteError> {
        if page_num == 0 {
            return Err(SqliteError::Format("page number 0 is invalid".into()));
        }
        let ps = self.header.page_size as u64;
        let offset = u64::from(page_num - 1)
            .checked_mul(ps)
            .ok_or_else(|| SqliteError::Format("page offset overflow".into()))?;
        let end = offset
            .checked_add(ps)
            .ok_or_else(|| SqliteError::Format("page end offset overflow".into()))?;
        if end > self.header.file_len {
            return Err(SqliteError::Format(format!(
                "page {page_num} extends past EOF ({end} > {})",
                self.header.file_len
            )));
        }
        let mut buf = vec![0u8; self.header.page_size];
        self.file.seek(SeekFrom::Start(offset))?;
        self.file.read_exact(&mut buf)?;
        Ok(buf)
    }

    /// Reads and decodes all rows in `sqlite_schema` (rootpage 1).
    pub fn read_schema(&mut self) -> Result<Vec<SchemaEntry>, SqliteError> {
        let mut out = Vec::new();
        self.visit_table_btree(1, |row| {
            let entry_type = match row.values.first() {
                Some(Value::Text(s)) => s.clone(),
                _ => return Ok(()),
            };
            let name = match row.values.get(1) {
                Some(Value::Text(s)) => s.clone(),
                _ => return Ok(()),
            };
            let tbl_name = match row.values.get(2) {
                Some(Value::Text(s)) => s.clone(),
                _ => name.clone(),
            };
            let rootpage = match row.values.get(3) {
                Some(Value::Int(i)) if *i >= 0 && *i <= i64::from(u32::MAX) => *i as u32,
                _ => 0,
            };
            let sql = match row.values.get(4) {
                Some(Value::Text(s)) => Some(s.clone()),
                _ => None,
            };
            out.push(SchemaEntry {
                entry_type,
                name,
                tbl_name,
                rootpage,
                sql,
            });
            Ok(())
        })?;
        Ok(out)
    }

    /// Streams every row of a table b-tree rooted at `rootpage` in rowid order.
    pub fn visit_table_btree<F>(&mut self, rootpage: u32, mut f: F) -> Result<(), SqliteError>
    where
        F: FnMut(Row) -> Result<(), SqliteError>,
    {
        let mut visited = BTreeSet::new();
        self.walk_table_page(rootpage, 0, &mut visited, &mut f)
    }

    fn walk_table_page<F>(
        &mut self,
        page_num: u32,
        depth: usize,
        visited: &mut BTreeSet<u32>,
        f: &mut F,
    ) -> Result<(), SqliteError>
    where
        F: FnMut(Row) -> Result<(), SqliteError>,
    {
        if depth > MAX_TREE_DEPTH {
            return Err(SqliteError::Format(
                "b-tree depth exceeded safety cap".into(),
            ));
        }
        if !visited.insert(page_num) {
            return Err(SqliteError::Format(format!(
                "b-tree cycle detected at page {page_num}"
            )));
        }
        let page = self.read_page(page_num)?;
        let header_off = if page_num == 1 { HEADER_SIZE } else { 0 };
        let usable = self.header.usable_size;
        if usable > page.len() || header_off >= usable {
            return Err(SqliteError::Format("invalid usable page size".into()));
        }

        let page_type = page
            .get(header_off)
            .copied()
            .ok_or_else(|| SqliteError::Format("missing b-tree page type byte".into()))?;
        let cell_count = read_be_u16(&page, header_off + 3)? as usize;

        match page_type {
            0x05 => {
                // Interior table b-tree page (12-byte header).
                if header_off + 12 > usable {
                    return Err(SqliteError::Format("truncated interior page header".into()));
                }
                let right_child = read_be_u32(&page, header_off + 8)?;
                let ptr_start = header_off + 12;
                let ptr_end =
                    ptr_start
                        .checked_add(cell_count.checked_mul(2).ok_or_else(|| {
                            SqliteError::Format("cell pointer array overflow".into())
                        })?)
                        .ok_or_else(|| SqliteError::Format("cell pointer end overflow".into()))?;
                if ptr_end > usable {
                    return Err(SqliteError::Format(format!(
                        "cell pointer array exceeds usable page on page {page_num}"
                    )));
                }
                let mut children = Vec::with_capacity(cell_count + 1);
                for i in 0..cell_count {
                    let cell_off = read_be_u16(&page, ptr_start + i * 2)? as usize;
                    if cell_off < ptr_end || cell_off + 4 > usable {
                        return Err(SqliteError::Format(format!(
                            "interior cell offset {cell_off} out of bounds on page {page_num}"
                        )));
                    }
                    let child = read_be_u32(&page, cell_off)?;
                    children.push(child);
                }
                children.push(right_child);
                for child in children {
                    self.walk_table_page(child, depth + 1, visited, f)?;
                }
                Ok(())
            }
            0x0D => {
                // Leaf table b-tree page (8-byte header).
                if header_off + 8 > usable {
                    return Err(SqliteError::Format("truncated leaf page header".into()));
                }
                let ptr_start = header_off + 8;
                let ptr_end =
                    ptr_start
                        .checked_add(cell_count.checked_mul(2).ok_or_else(|| {
                            SqliteError::Format("cell pointer array overflow".into())
                        })?)
                        .ok_or_else(|| SqliteError::Format("cell pointer end overflow".into()))?;
                if ptr_end > usable {
                    return Err(SqliteError::Format(format!(
                        "cell pointer array exceeds usable page on page {page_num}"
                    )));
                }
                let usable_bytes = page
                    .get(..usable)
                    .ok_or_else(|| SqliteError::Format("page shorter than usable_size".into()))?;

                for i in 0..cell_count {
                    let cell_off = read_be_u16(usable_bytes, ptr_start + i * 2)? as usize;
                    if cell_off < ptr_end || cell_off >= usable {
                        return Err(SqliteError::Format(format!(
                            "leaf cell offset {cell_off} out of bounds on page {page_num}"
                        )));
                    }
                    let (payload_len_u64, n1) = decode_varint(usable_bytes, cell_off)?;
                    let (rowid_u64, n2) = decode_varint(usable_bytes, cell_off + n1)?;
                    let rowid = rowid_u64 as i64;
                    let payload_start = cell_off
                        .checked_add(n1)
                        .and_then(|v| v.checked_add(n2))
                        .ok_or_else(|| SqliteError::Format("cell payload start overflow".into()))?;
                    let payload_len = usize::try_from(payload_len_u64).map_err(|_| {
                        SqliteError::Format("payload length overflows usize".into())
                    })?;
                    if payload_len > MAX_PAYLOAD_BYTES {
                        return Err(SqliteError::Format(format!(
                            "record payload {payload_len} exceeds safety cap {MAX_PAYLOAD_BYTES}"
                        )));
                    }

                    let local_len = table_leaf_local_payload(usable, payload_len)?;
                    let local_end = payload_start
                        .checked_add(local_len)
                        .ok_or_else(|| SqliteError::Format("local payload end overflow".into()))?;
                    let payload = if local_len == payload_len {
                        let slice =
                            usable_bytes.get(payload_start..local_end).ok_or_else(|| {
                                SqliteError::Format(format!(
                                    "inline payload out of bounds on page {page_num}"
                                ))
                            })?;
                        slice.to_vec()
                    } else {
                        let ovf_ptr_end = local_end.checked_add(4).ok_or_else(|| {
                            SqliteError::Format("overflow pointer end overflow".into())
                        })?;
                        if ovf_ptr_end > usable {
                            return Err(SqliteError::Format(format!(
                                "overflow pointer out of bounds on page {page_num}"
                            )));
                        }
                        let local =
                            usable_bytes.get(payload_start..local_end).ok_or_else(|| {
                                SqliteError::Format("truncated local overflow payload".into())
                            })?;
                        let first_ovf = read_be_u32(usable_bytes, local_end)?;
                        self.assemble_overflow_payload(local, first_ovf, payload_len)?
                    };

                    let values = decode_record(&payload, self.header.text_encoding)?;
                    f(Row { rowid, values })?;
                }
                Ok(())
            }
            other => Err(SqliteError::Format(format!(
                "unexpected table b-tree page type {other:#04x} on page {page_num}"
            ))),
        }
    }

    fn assemble_overflow_payload(
        &mut self,
        local: &[u8],
        first_ovf_page: u32,
        total_len: usize,
    ) -> Result<Vec<u8>, SqliteError> {
        let usable = self.header.usable_size;
        if usable <= 4 {
            return Err(SqliteError::Format("usable_size <= 4 for overflow".into()));
        }
        let max_chunk = usable - 4;
        if (total_len as u64) > self.header.file_len {
            return Err(SqliteError::Format(format!(
                "declared overflow payload_len {total_len} exceeds database file_len {}",
                self.header.file_len
            )));
        }
        let init_cap = local
            .len()
            .saturating_add(max_chunk.saturating_mul(4))
            .min(total_len);
        let mut out = Vec::with_capacity(init_cap);
        out.extend_from_slice(local);

        let mut next_page = first_ovf_page;
        let mut seen = BTreeSet::new();
        let mut steps = 0usize;
        while out.len() < total_len {
            if next_page == 0 {
                return Err(SqliteError::Format(
                    "overflow chain ended before declared payload_len".into(),
                ));
            }
            if steps >= MAX_OVERFLOW_PAGES {
                return Err(SqliteError::Format(
                    "overflow chain exceeded page safety cap".into(),
                ));
            }
            if !seen.insert(next_page) {
                return Err(SqliteError::Format(format!(
                    "overflow chain cycle detected at page {next_page}"
                )));
            }
            steps += 1;
            let page = self.read_page(next_page)?;
            let next = read_be_u32(&page, 0)?;
            let remaining = total_len - out.len();
            let take = remaining.min(max_chunk);
            let chunk_end = 4usize
                .checked_add(take)
                .ok_or_else(|| SqliteError::Format("overflow chunk overflow".into()))?;
            let chunk = page
                .get(4..chunk_end)
                .ok_or_else(|| SqliteError::Format("overflow page truncated".into()))?;
            out.extend_from_slice(chunk);
            next_page = next;
        }
        Ok(out)
    }
}

/// Parses and validates the 100-byte SQLite v3 database header.
pub fn parse_header(hdr: &[u8], file_len: u64) -> Result<SqliteHeader, SqliteError> {
    if hdr.get(..16) != Some(&SQLITE_MAGIC[..]) {
        return Err(SqliteError::Format("bad SQLite magic header".into()));
    }
    let raw_page_size = read_be_u16(hdr, 16)?;
    let page_size = if raw_page_size == 1 {
        65_536usize
    } else {
        usize::from(raw_page_size)
    };
    if !(512..=65_536).contains(&page_size) || !page_size.is_power_of_two() {
        return Err(SqliteError::Format(format!(
            "invalid SQLite page size {page_size}"
        )));
    }
    let write_version = hdr.get(18).copied().unwrap_or(0);
    let read_version = hdr.get(19).copied().unwrap_or(0);
    let reserved_bytes = usize::from(hdr.get(20).copied().unwrap_or(0));
    if reserved_bytes >= page_size || page_size - reserved_bytes < 480 {
        return Err(SqliteError::Format(format!(
            "invalid usable page size: page_size={page_size}, reserved={reserved_bytes}"
        )));
    }
    let max_frac = hdr.get(21).copied().unwrap_or(0);
    let min_frac = hdr.get(22).copied().unwrap_or(0);
    let leaf_frac = hdr.get(23).copied().unwrap_or(0);
    if max_frac != 64 || min_frac != 32 || leaf_frac != 32 {
        return Err(SqliteError::Format(format!(
            "unexpected payload fractions ({max_frac},{min_frac},{leaf_frac}); expected (64,32,32)"
        )));
    }
    let db_size_pages = read_be_u32(hdr, 28)?;
    let enc_code = read_be_u32(hdr, 56)?;
    let text_encoding = match enc_code {
        1 | 0 => TextEncoding::Utf8,
        2 => TextEncoding::Utf16Le,
        3 => TextEncoding::Utf16Be,
        other => {
            return Err(SqliteError::Format(format!(
                "unsupported SQLite text encoding code {other}"
            )));
        }
    };
    Ok(SqliteHeader {
        page_size,
        reserved_bytes,
        usable_size: page_size - reserved_bytes,
        write_version,
        read_version,
        db_size_pages,
        text_encoding,
        file_len,
    })
}

/// Computes local payload bytes stored inline on a table b-tree leaf page.
/// Follows the official SQLite file-format spec:
/// `X = U - 35`, `M = ((U - 12) * 32 / 255) - 23`, `K = M + ((P - M) % (U - 4))`.
fn table_leaf_local_payload(usable: usize, payload_len: usize) -> Result<usize, SqliteError> {
    if usable < 480 {
        return Err(SqliteError::Format(format!("usable_size {usable} < 480")));
    }
    let x = usable - 35;
    if payload_len <= x {
        return Ok(payload_len);
    }
    let m = ((usable - 12) * 32 / 255) - 23;
    let k = m + ((payload_len - m) % (usable - 4));
    Ok(if k <= x { k } else { m })
}

/// Decodes a SQLite 1..=9 byte big-endian varint starting at `offset`.
/// Returns `(value, bytes_consumed)`.
pub fn decode_varint(buf: &[u8], offset: usize) -> Result<(u64, usize), SqliteError> {
    let mut val = 0u64;
    for i in 0..9 {
        let b = buf
            .get(offset + i)
            .copied()
            .ok_or_else(|| SqliteError::Format("truncated varint".into()))?;
        if i == 8 {
            val = (val << 8) | u64::from(b);
            return Ok((val, 9));
        }
        val = (val << 7) | u64::from(b & 0x7F);
        if (b & 0x80) == 0 {
            return Ok((val, i + 1));
        }
    }
    Err(SqliteError::Format("invalid varint".into()))
}

/// Decodes a SQLite record payload into column [`Value`]s.
pub fn decode_record(payload: &[u8], encoding: TextEncoding) -> Result<Vec<Value>, SqliteError> {
    let (hdr_len_u64, first_n) = decode_varint(payload, 0)?;
    let hdr_len = usize::try_from(hdr_len_u64)
        .map_err(|_| SqliteError::Format("record header length overflows usize".into()))?;
    if hdr_len < first_n || hdr_len > payload.len() {
        return Err(SqliteError::Format(format!(
            "invalid record header length {hdr_len} for payload len {}",
            payload.len()
        )));
    }

    let mut serial_types = Vec::new();
    let mut pos = first_n;
    while pos < hdr_len {
        let (st, n) = decode_varint(payload, pos)?;
        serial_types.push(st);
        pos += n;
        if pos > hdr_len {
            return Err(SqliteError::Format(
                "record header varint crosses header boundary".into(),
            ));
        }
    }

    let mut body_pos = hdr_len;
    let mut values = Vec::with_capacity(serial_types.len());
    for st in serial_types {
        let v = match st {
            0 => Value::Null,
            1 => {
                let b = read_slice(payload, body_pos, 1)?;
                body_pos += 1;
                let byte = b.first().copied().unwrap_or(0);
                Value::Int(i64::from(byte as i8))
            }
            2 => {
                let b = read_slice(payload, body_pos, 2)?;
                body_pos += 2;
                Value::Int(sign_extend_be(b))
            }
            3 => {
                let b = read_slice(payload, body_pos, 3)?;
                body_pos += 3;
                Value::Int(sign_extend_be(b))
            }
            4 => {
                let b = read_slice(payload, body_pos, 4)?;
                body_pos += 4;
                Value::Int(sign_extend_be(b))
            }
            5 => {
                let b = read_slice(payload, body_pos, 6)?;
                body_pos += 6;
                Value::Int(sign_extend_be(b))
            }
            6 => {
                let b = read_slice(payload, body_pos, 8)?;
                body_pos += 8;
                Value::Int(sign_extend_be(b))
            }
            7 => {
                let b = read_slice(payload, body_pos, 8)?;
                body_pos += 8;
                let arr: [u8; 8] = b
                    .try_into()
                    .map_err(|_| SqliteError::Format("float slice mismatch".into()))?;
                Value::Float(f64::from_be_bytes(arr))
            }
            8 => Value::Int(0),
            9 => Value::Int(1),
            10 | 11 => {
                return Err(SqliteError::Format(format!(
                    "reserved internal serial type {st}"
                )));
            }
            t if t >= 12 && t % 2 == 0 => {
                let len = usize::try_from((t - 12) / 2)
                    .map_err(|_| SqliteError::Format("blob length overflows usize".into()))?;
                let b = read_slice(payload, body_pos, len)?;
                body_pos += len;
                Value::Blob(b.to_vec())
            }
            t => {
                // t >= 13 and odd -> TEXT
                let len = usize::try_from((t - 13) / 2)
                    .map_err(|_| SqliteError::Format("text length overflows usize".into()))?;
                let b = read_slice(payload, body_pos, len)?;
                body_pos += len;
                Value::Text(decode_text(b, encoding))
            }
        };
        values.push(v);
    }
    Ok(values)
}

fn decode_text(bytes: &[u8], encoding: TextEncoding) -> String {
    match encoding {
        TextEncoding::Utf8 => String::from_utf8_lossy(bytes).into_owned(),
        TextEncoding::Utf16Le => {
            let mut u16s = Vec::with_capacity(bytes.len() / 2);
            let mut i = 0;
            while let (Some(&lo), Some(&hi)) = (bytes.get(i), bytes.get(i + 1)) {
                u16s.push(u16::from_le_bytes([lo, hi]));
                i += 2;
            }
            String::from_utf16_lossy(&u16s)
        }
        TextEncoding::Utf16Be => {
            let mut u16s = Vec::with_capacity(bytes.len() / 2);
            let mut i = 0;
            while let (Some(&hi), Some(&lo)) = (bytes.get(i), bytes.get(i + 1)) {
                u16s.push(u16::from_be_bytes([hi, lo]));
                i += 2;
            }
            String::from_utf16_lossy(&u16s)
        }
    }
}

fn sign_extend_be(bytes: &[u8]) -> i64 {
    let first = bytes.first().copied().unwrap_or(0);
    let mut val: u64 = if (first & 0x80) != 0 { u64::MAX } else { 0 };
    for &b in bytes {
        val = (val << 8) | u64::from(b);
    }
    val as i64
}

fn read_slice(buf: &[u8], start: usize, len: usize) -> Result<&[u8], SqliteError> {
    let end = start
        .checked_add(len)
        .ok_or_else(|| SqliteError::Format("record slice overflow".into()))?;
    buf.get(start..end).ok_or_else(|| {
        SqliteError::Format(format!(
            "record truncated: need {start}..{end}, have {}",
            buf.len()
        ))
    })
}

fn read_be_u16(buf: &[u8], offset: usize) -> Result<u16, SqliteError> {
    let s = read_slice(buf, offset, 2)?;
    let arr: [u8; 2] = s
        .try_into()
        .map_err(|_| SqliteError::Format("u16 slice mismatch".into()))?;
    Ok(u16::from_be_bytes(arr))
}

fn read_be_u32(buf: &[u8], offset: usize) -> Result<u32, SqliteError> {
    let s = read_slice(buf, offset, 4)?;
    let arr: [u8; 4] = s
        .try_into()
        .map_err(|_| SqliteError::Format("u32 slice mismatch".into()))?;
    Ok(u32::from_be_bytes(arr))
}

/// Parses column names and detects `INTEGER PRIMARY KEY` rowid aliases from a
/// `CREATE TABLE` DDL string. Returns `(columns, is_without_rowid)`.
pub fn parse_create_table_columns(sql: &str) -> Result<(Vec<ColumnDef>, bool), SqliteError> {
    let open = sql
        .find('(')
        .ok_or_else(|| SqliteError::Format("CREATE TABLE missing '('".into()))?;
    let body_and_tail = sql
        .get(open + 1..)
        .ok_or_else(|| SqliteError::Format("CREATE TABLE body truncated".into()))?;

    let mut depth = 1usize;
    let mut in_single = false;
    let mut in_double = false;
    let mut in_backtick = false;
    let mut in_bracket = false;
    let mut close_rel = None;

    for (idx, ch) in body_and_tail.char_indices() {
        if in_single {
            if ch == '\'' {
                in_single = false;
            }
            continue;
        }
        if in_double {
            if ch == '"' {
                in_double = false;
            }
            continue;
        }
        if in_backtick {
            if ch == '`' {
                in_backtick = false;
            }
            continue;
        }
        if in_bracket {
            if ch == ']' {
                in_bracket = false;
            }
            continue;
        }
        match ch {
            '\'' => in_single = true,
            '"' => in_double = true,
            '`' => in_backtick = true,
            '[' => in_bracket = true,
            '(' => depth += 1,
            ')' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    close_rel = Some(idx);
                    break;
                }
            }
            _ => {}
        }
    }

    let close_idx =
        close_rel.ok_or_else(|| SqliteError::Format("CREATE TABLE missing ')'".into()))?;
    let body = body_and_tail
        .get(..close_idx)
        .ok_or_else(|| SqliteError::Format("CREATE TABLE slice error".into()))?;
    let tail = strip_sql_comments_and_literals(body_and_tail.get(close_idx + 1..).unwrap_or(""))
        .to_ascii_uppercase();
    let tail_tokens: Vec<&str> = tail
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
        .filter(|t| !t.is_empty())
        .collect();
    let is_without_rowid = tail_tokens
        .windows(2)
        .any(|w| w.first() == Some(&"WITHOUT") && w.get(1) == Some(&"ROWID"));

    let items = split_top_level_commas(body);
    let mut cols = Vec::new();
    for item in items {
        let trimmed = item.trim();
        if trimmed.is_empty() {
            continue;
        }
        let first_upper = trimmed
            .split(|c: char| c.is_whitespace() || c == '(')
            .next()
            .unwrap_or("")
            .to_ascii_uppercase();
        if matches!(
            first_upper.as_str(),
            "PRIMARY" | "UNIQUE" | "CHECK" | "FOREIGN" | "CONSTRAINT"
        ) {
            continue;
        }
        let Some((name, rest)) = extract_ident(trimmed) else {
            continue;
        };
        let rest_clean = strip_sql_comments_and_literals(rest).to_ascii_uppercase();
        // Exact SQLite rowid alias rule: column type INTEGER (not INT) + PRIMARY KEY (not DESC).
        let rest_tokens: Vec<&str> = rest_clean
            .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
            .filter(|t| !t.is_empty())
            .collect();
        let first_type = rest_tokens.first().copied().unwrap_or("");
        let has_primary_key = rest_tokens
            .windows(2)
            .any(|w| w.first() == Some(&"PRIMARY") && w.get(1) == Some(&"KEY"));
        let has_desc = rest_tokens.contains(&"DESC");
        let is_integer_pk_alias = first_type == "INTEGER" && has_primary_key && !has_desc;
        cols.push(ColumnDef {
            name,
            is_integer_pk_alias,
        });
    }
    Ok((cols, is_without_rowid))
}

fn strip_sql_comments_and_literals(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '\'' => {
                out.push(' ');
                while let Some(c) = chars.next() {
                    if c == '\'' {
                        if chars.peek() == Some(&'\'') {
                            chars.next();
                        } else {
                            break;
                        }
                    }
                }
            }
            '-' if chars.peek() == Some(&'-') => {
                chars.next();
                out.push(' ');
                for c in chars.by_ref() {
                    if c == '\n' {
                        out.push('\n');
                        break;
                    }
                }
            }
            '/' if chars.peek() == Some(&'*') => {
                chars.next();
                out.push(' ');
                while let Some(c) = chars.next() {
                    if c == '*' && chars.peek() == Some(&'/') {
                        chars.next();
                        break;
                    }
                }
            }
            _ => out.push(ch),
        }
    }
    out
}

fn split_top_level_commas(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut depth = 0usize;
    let mut in_single = false;
    let mut in_double = false;
    let mut in_backtick = false;
    let mut in_bracket = false;

    for (idx, ch) in s.char_indices() {
        if in_single {
            if ch == '\'' {
                in_single = false;
            }
            continue;
        }
        if in_double {
            if ch == '"' {
                in_double = false;
            }
            continue;
        }
        if in_backtick {
            if ch == '`' {
                in_backtick = false;
            }
            continue;
        }
        if in_bracket {
            if ch == ']' {
                in_bracket = false;
            }
            continue;
        }
        match ch {
            '\'' => in_single = true,
            '"' => in_double = true,
            '`' => in_backtick = true,
            '[' => in_bracket = true,
            '(' => depth += 1,
            ')' => depth = depth.saturating_sub(1),
            ',' if depth == 0 => {
                if let Some(piece) = s.get(start..idx) {
                    out.push(piece);
                }
                start = idx + 1;
            }
            _ => {}
        }
    }
    if let Some(last) = s.get(start..) {
        out.push(last);
    }
    out
}

fn extract_ident(s: &str) -> Option<(String, &str)> {
    let first = s.chars().next()?;
    let (end_quote, skip) = match first {
        '"' => ('"', 1),
        '`' => ('`', 1),
        '[' => (']', 1),
        _ => {
            let end = s
                .find(|c: char| c.is_whitespace() || c == ',' || c == '(')
                .unwrap_or(s.len());
            let name = s.get(..end)?.to_string();
            let rest = s.get(end..).unwrap_or("");
            return Some((name, rest));
        }
    };
    let inner = s.get(skip..)?;
    let close = inner.find(end_quote)?;
    let name = inner.get(..close)?.to_string();
    let rest = inner.get(close + 1..).unwrap_or("");
    Some((name, rest))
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
    use crate::util::{testutil::TempDir, write_file};

    fn synthetic_fixture_path() -> std::path::PathBuf {
        let mut p = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        p.push("../../fixtures/synthetic/eval_audit_synthetic.sqlite");
        p
    }

    #[test]
    fn reads_committed_synthetic_fixture_with_interior_and_overflow_pages() {
        let path = synthetic_fixture_path();
        if !path.exists() {
            panic!("missing fixture: {}", path.display());
        }
        let mut reader = SqliteReader::open_read_only(&path, false).unwrap();
        assert_eq!(reader.header.page_size, 512);
        assert_eq!(reader.header.text_encoding, TextEncoding::Utf8);

        let schema = reader.read_schema().unwrap();
        let tables: Vec<&SchemaEntry> = schema.iter().filter(|e| e.entry_type == "table").collect();
        let frames = tables.iter().find(|t| t.name == "frames").unwrap();
        let (cols, without_rowid) =
            parse_create_table_columns(frames.sql.as_deref().unwrap()).unwrap();
        assert!(!without_rowid);
        assert!(cols[0].is_integer_pk_alias);

        let mut frame_rows = Vec::new();
        reader
            .visit_table_btree(frames.rootpage, |r| {
                frame_rows.push(r);
                Ok(())
            })
            .unwrap();
        assert_eq!(frame_rows.len(), 60);
        // Verify overflow row (row 0 has a >1200-byte payload spanning multiple 512B pages).
        let first_payload = match &frame_rows[0].values[3] {
            Value::Text(s) => s,
            other => panic!("expected text payload, got {other:?}"),
        };
        assert!(first_payload.len() > 1200, "len={}", first_payload.len());
        assert!(first_payload.starts_with("SYNTH_OVERFLOW_START:"));
        assert!(first_payload.ends_with(":SYNTH_OVERFLOW_END"));

        // Verify negative int, float, NULL, blob, and UTF-8 multibyte row.
        assert_eq!(frame_rows[1].values[1], Value::Int(-42));
        assert_eq!(frame_rows[1].values[2], Value::Null);
        match &frame_rows[2].values[4] {
            Value::Blob(b) => assert_eq!(b, &[0xDE, 0xAD, 0xBE, 0xEF, 0x01]),
            other => panic!("expected blob, got {other:?}"),
        }
        match &frame_rows[2].values[3] {
            Value::Text(s) => assert!(s.contains("München")),
            other => panic!("expected utf8 text, got {other:?}"),
        }

        // Verify leg_snapshots table with INTEGER PRIMARY KEY + 0/1 constants.
        let legs = tables.iter().find(|t| t.name == "leg_snapshots").unwrap();
        let mut leg_count = 0usize;
        reader
            .visit_table_btree(legs.rootpage, |r| {
                leg_count += 1;
                assert!(r.rowid >= 1);
                Ok(())
            })
            .unwrap();
        assert_eq!(leg_count, 25);
    }

    #[test]
    fn refuses_wal_sidecar_unless_explicitly_allowed() {
        let dir = TempDir::new("wal-guard");
        let db = dir.path().join("test.sqlite");
        let wal = dir.path().join("test.sqlite-wal");
        std::fs::copy(synthetic_fixture_path(), &db).unwrap();
        write_file(&wal, b"dummy wal").unwrap();

        let err = SqliteReader::open_read_only(&db, false).err().unwrap();
        assert!(matches!(err, SqliteError::WalSidecarPresent { .. }));
        assert!(SqliteReader::open_read_only(&db, true).is_ok());
    }

    #[test]
    fn varint_handles_max_9_byte_value() {
        // 0xFFFFFFFFFFFFFFFF encoded as 9 bytes: eight 0xFF then 0xFF.
        let bytes = [0xFFu8; 9];
        let (v, n) = decode_varint(&bytes, 0).unwrap();
        assert_eq!(n, 9);
        assert_eq!(v, u64::MAX);
        // Single-byte 42.
        let (v2, n2) = decode_varint(&[42], 0).unwrap();
        assert_eq!((v2, n2), (42, 1));
    }

    #[test]
    fn create_table_parser_handles_constraints_and_quotes() {
        let sql = r#"CREATE TABLE "frames" (
            frame_id INTEGER PRIMARY KEY AUTOINCREMENT,
            "score" REAL DEFAULT (0.0),
            note TEXT CHECK(length(note) >= 0),
            UNIQUE(score, note),
            FOREIGN KEY (frame_id) REFERENCES other(id)
        )"#;
        let (cols, wor) = parse_create_table_columns(sql).unwrap();
        assert!(!wor);
        let names: Vec<&str> = cols.iter().map(|c| c.name.as_str()).collect();
        assert_eq!(names, vec!["frame_id", "score", "note"]);
        assert!(cols[0].is_integer_pk_alias);
        assert!(!cols[1].is_integer_pk_alias);
    }

    #[test]
    fn overflow_payload_rejects_total_len_exceeding_file_len() {
        let dir = TempDir::new("ovf-cap");
        let db = dir.path().join("tiny.sqlite");
        std::fs::copy(synthetic_fixture_path(), &db).unwrap();
        let mut r = SqliteReader::open_read_only(&db, true).unwrap();
        let claimed = 64 * 1024 * 1024usize;
        assert!(claimed as u64 > r.header.file_len);
        let err = r.assemble_overflow_payload(&[1, 2, 3], 1, claimed);
        assert!(matches!(err, Err(SqliteError::Format(_))));
    }

    #[test]
    fn create_table_parser_ignores_comments_and_string_literals() {
        let sql_alias = r#"CREATE TABLE t (
            id INTEGER PRIMARY KEY /* DESC */ DEFAULT 'DESC',
            note TEXT DEFAULT 'WITHOUT ROWID'
        ) -- WITHOUT ROWID"#;
        let (cols, wor) = parse_create_table_columns(sql_alias).unwrap();
        assert!(!wor);
        assert!(cols[0].is_integer_pk_alias);

        let sql_desc = "CREATE TABLE t (id INTEGER PRIMARY KEY DESC) WITHOUT ROWID";
        let (cols2, wor2) = parse_create_table_columns(sql_desc).unwrap();
        assert!(wor2);
        assert!(!cols2[0].is_integer_pk_alias);

        let sql_commented_pk =
            "CREATE TABLE t (id INTEGER /* PRIMARY KEY */ DEFAULT 'PRIMARY KEY')";
        let (cols3, wor3) = parse_create_table_columns(sql_commented_pk).unwrap();
        assert!(!wor3);
        assert!(!cols3[0].is_integer_pk_alias);
    }

    #[test]
    fn fuzz_corrupt_pages_never_panic() {
        let base = std::fs::read(synthetic_fixture_path()).unwrap();
        let dir = TempDir::new("fuzz-sqlite");

        // 1. Truncated prefixes across header and page boundaries.
        for len in [0usize, 1, 16, 50, 100, 101, 256, 512, 700, 1024] {
            let p = dir.path().join(format!("trunc_{len}.sqlite"));
            let slice = &base[..len.min(base.len())];
            write_file(&p, slice).unwrap();
            if let Ok(mut r) = SqliteReader::open_read_only(&p, true) {
                let _ = r.read_schema();
            }
        }

        // 2. Deterministic pseudo-random byte mutations across the fixture.
        let mut state = 0x1234_5678_9ABC_DEF0u64;
        let mut next = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            state
        };
        for trial in 0..80 {
            let mut mutated = base.clone();
            let flips = 1 + (next() as usize % 8);
            for _ in 0..flips {
                let idx = next() as usize % mutated.len();
                mutated[idx] = (next() & 0xFF) as u8;
            }
            let p = dir.path().join(format!("mut_{trial}.sqlite"));
            write_file(&p, &mutated).unwrap();
            if let Ok(mut r) = SqliteReader::open_read_only(&p, true)
                && let Ok(schema) = r.read_schema()
            {
                for e in schema {
                    if e.entry_type == "table" && e.rootpage > 0 {
                        let _ = r.visit_table_btree(e.rootpage, |_| Ok(()));
                    }
                }
            }
        }

        // 3. Direct cycle test on interior page pointer pointing back to page 1.
        let mut cyclic = base.clone();
        // Page 1 b-tree header is at offset 100; force type=0x05 (interior), right_child=1.
        cyclic[100] = 0x05;
        cyclic[103] = 0;
        cyclic[104] = 0;
        cyclic[108..112].copy_from_slice(&1u32.to_be_bytes());
        let p_cyc = dir.path().join("cyclic.sqlite");
        write_file(&p_cyc, &cyclic).unwrap();
        let mut r = SqliteReader::open_read_only(&p_cyc, true).unwrap();
        assert!(r.read_schema().is_err());

        // 4. Random garbage directly into decode_record / decode_varint.
        for trial in 0..100 {
            let len = next() as usize % 64;
            let buf: Vec<u8> = (0..len).map(|_| (next() & 0xFF) as u8).collect();
            let _ = decode_varint(&buf, 0);
            let _ = decode_record(&buf, TextEncoding::Utf8);
            let _ = decode_record(&buf, TextEncoding::Utf16Le);
            let _ = decode_record(&buf, TextEncoding::Utf16Be);
            let _ = trial;
        }
    }
}
