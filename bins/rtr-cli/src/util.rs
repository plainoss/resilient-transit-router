//! Small shared helpers: file IO with path-tagged errors, hashing, hex checks.

use std::fs::{File, OpenOptions};
use std::io::{BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use sha2::{Digest, Sha256};

use crate::error::{CliError, CliResult};

static TMP_NONCE: AtomicU64 = AtomicU64::new(0);

/// Reads a whole file, tagging errors with the path.
pub fn read_file(path: &Path) -> CliResult<Vec<u8>> {
    std::fs::read(path).map_err(|e| CliError::io(path, e))
}

fn temp_sibling_path(path: &Path, nonce: u64) -> PathBuf {
    let mut tmp_name = path.as_os_str().to_owned();
    tmp_name.push(format!(".tmp.{}.{nonce}", std::process::id()));
    PathBuf::from(tmp_name)
}

fn write_file_inner(path: &Path, data: &[u8], secret_mode: bool) -> CliResult<()> {
    let (tmp, mut f) = {
        let mut attempt = 0u32;
        loop {
            let nonce = TMP_NONCE.fetch_add(1, Ordering::Relaxed);
            let candidate = temp_sibling_path(path, nonce);
            let mut opts = OpenOptions::new();
            opts.write(true).create_new(true);
            #[cfg(unix)]
            if secret_mode {
                use std::os::unix::fs::OpenOptionsExt;
                opts.mode(0o600);
            }
            match opts.open(&candidate) {
                Ok(file) => break (candidate, file),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists && attempt < 64 => {
                    attempt += 1;
                }
                Err(e) => return Err(CliError::io(&candidate, e)),
            }
        }
    };
    #[cfg(not(unix))]
    let _ = secret_mode;

    if let Err(e) = f.write_all(data).and_then(|()| f.sync_all()) {
        drop(f);
        let _ = std::fs::remove_file(&tmp);
        return Err(CliError::io(&tmp, e));
    }
    drop(f);
    if let Err(e) = std::fs::rename(&tmp, path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(CliError::io(path, e));
    }
    Ok(())
}

/// Writes a whole file atomically via a unique PID/nonce sibling temp file, then renames.
pub fn write_file(path: &Path, data: &[u8]) -> CliResult<()> {
    write_file_inner(path, data, false)
}

/// Writes a secret file atomically with mode `0o600` set on creation before any bytes are written.
pub fn write_secret_file(path: &Path, data: &[u8]) -> CliResult<()> {
    write_file_inner(path, data, true)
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

    #[cfg(unix)]
    #[test]
    fn write_secret_file_sets_mode_0600_on_create() {
        use std::os::unix::fs::PermissionsExt;
        let dir = testutil::TempDir::new("secret-mode");
        let p = dir.path().join("secret.key");
        write_secret_file(&p, b"top-secret-seed-bytes").unwrap();
        let mode = std::fs::metadata(&p).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600, "expected 0o600, got {mode:#o}");
        assert_eq!(std::fs::read(&p).unwrap(), b"top-secret-seed-bytes");
    }
}
