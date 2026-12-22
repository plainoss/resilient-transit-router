//! Small shared helpers: file IO with path-tagged errors, hashing, hex checks.

use std::fs::File;
use std::io::{BufReader, Read, Write};
use std::path::Path;

use sha2::{Digest, Sha256};

use crate::error::{CliError, CliResult};

/// Reads a whole file, tagging errors with the path.
pub fn read_file(path: &Path) -> CliResult<Vec<u8>> {
    std::fs::read(path).map_err(|e| CliError::io(path, e))
}

/// Writes a whole file atomically-ish (write to `<path>.tmp`, then rename).
pub fn write_file(path: &Path, data: &[u8]) -> CliResult<()> {
    let mut tmp_name = path.as_os_str().to_owned();
    tmp_name.push(".tmp");
    let tmp = std::path::PathBuf::from(tmp_name);
    {
        let mut f = File::create(&tmp).map_err(|e| CliError::io(&tmp, e))?;
        f.write_all(data).map_err(|e| CliError::io(&tmp, e))?;
        f.sync_all().map_err(|e| CliError::io(&tmp, e))?;
    }
    std::fs::rename(&tmp, path).map_err(|e| CliError::io(path, e))
}

/// Streams a file through SHA-256 and returns the lowercase hex digest.
pub fn sha256_file_hex(path: &Path) -> CliResult<String> {
    let f = File::open(path).map_err(|e| CliError::io(path, e))?;
    let mut reader = BufReader::with_capacity(1 << 16, f);
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 16];
    loop {
        let n = reader.read(&mut buf).map_err(|e| CliError::io(path, e))?;
        if n == 0 {
            break;
        }
        hasher.update(buf.get(..n).unwrap_or_default());
    }
    Ok(hex::encode(hasher.finalize()))
}

/// True when `s` is exactly 64 lowercase hex characters (a SHA-256 digest).
pub fn is_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// Serializes `value` as pretty JSON with a trailing newline.
pub fn to_pretty_json<T: serde::Serialize>(value: &T) -> CliResult<String> {
    let mut s = serde_json::to_string_pretty(value)?;
    s.push('\n');
    Ok(s)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
pub(crate) mod testutil {
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    /// Self-cleaning unique temp directory (no `tempfile` dependency).
    pub struct TempDir(pub PathBuf);

    impl TempDir {
        pub fn new(tag: &str) -> Self {
            static N: AtomicU64 = AtomicU64::new(0);
            let n = N.fetch_add(1, Ordering::Relaxed);
            let dir =
                std::env::temp_dir().join(format!("rtr-cli-test-{tag}-{}-{n}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }

        pub fn path(&self) -> &std::path::Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    #[test]
    fn sha256_hex_shape_check() {
        assert!(is_sha256_hex(&rtr_core::sha256_hex(b"x")));
        assert!(!is_sha256_hex("ABCDEF"));
        assert!(!is_sha256_hex(&"A".repeat(64)));
    }

    #[test]
    fn file_hash_matches_in_memory_hash() {
        let dir = testutil::TempDir::new("util");
        let p = dir.path().join("f.bin");
        write_file(&p, b"hello world").unwrap();
        assert_eq!(
            sha256_file_hex(&p).unwrap(),
            rtr_core::sha256_hex(b"hello world")
        );
    }
}
