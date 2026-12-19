use std::path::{Path, PathBuf};
use std::process::Command;

fn resolve_git_path(manifest_dir: &Path, git_arg: &str) -> Option<PathBuf> {
    let out = Command::new("git")
        .arg("-C")
        .arg(manifest_dir)
        .args(["rev-parse", "--git-path", git_arg])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let raw = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if raw.is_empty() {
        return None;
    }
    let p = PathBuf::from(&raw);
    if p.is_absolute() {
        Some(p)
    } else {
        Some(manifest_dir.join(p))
    }
}

fn compute_git_sha(manifest_dir: &Path) -> Option<String> {
    let git_dir_out = Command::new("git")
        .arg("-C")
        .arg(manifest_dir)
        .args(["rev-parse", "--git-dir"])
        .output()
        .ok()?;
    if !git_dir_out.status.success() {
        return None;
    }
    let git_dir_raw = String::from_utf8_lossy(&git_dir_out.stdout).trim().to_string();
    if git_dir_raw.is_empty() {
        return None;
    }
    let git_dir = {
        let p = PathBuf::from(&git_dir_raw);
        if p.is_absolute() {
            p
        } else {
            manifest_dir.join(p)
        }
    };

    let head_path = resolve_git_path(manifest_dir, "HEAD").unwrap_or_else(|| git_dir.join("HEAD"));
    println!("cargo:rerun-if-changed={}", head_path.display());

    if let Ok(head_contents) = std::fs::read_to_string(&head_path) {
        let trimmed = head_contents.trim();
        if let Some(target_ref) = trimmed.strip_prefix("ref:") {
            let target_ref = target_ref.trim();
            if !target_ref.is_empty() {
                if let Some(ref_path) = resolve_git_path(manifest_dir, target_ref) {
                    if ref_path.exists() {
                        println!("cargo:rerun-if-changed={}", ref_path.display());
                    }
                }
                if let Some(packed) = resolve_git_path(manifest_dir, "packed-refs") {
                    if packed.exists() {
                        println!("cargo:rerun-if-changed={}", packed.display());
                    }
                }
            }
        }
    }

    let sha_out = Command::new("git")
        .arg("-C")
        .arg(manifest_dir)
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()?;
    if !sha_out.status.success() {
        return None;
    }
    let full_sha = String::from_utf8_lossy(&sha_out.stdout).trim().to_string();
    if full_sha.is_empty() {
        return None;
    }
    let short_sha: String = full_sha.chars().take(12).collect();

    let dirty_out = Command::new("git")
        .arg("-C")
        .arg(manifest_dir)
        .args(["status", "--porcelain", "--untracked-files=no"])
        .output()
        .ok();
    let is_dirty = dirty_out
        .is_some_and(|o| o.status.success() && !String::from_utf8_lossy(&o.stdout).trim().is_empty());

    if is_dirty {
        Some(format!("{short_sha}-dirty"))
    } else {
        Some(short_sha)
    }
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let sha = std::env::var_os("CARGO_MANIFEST_DIR")
        .map(PathBuf::from)
        .and_then(|dir| compute_git_sha(&dir))
        .unwrap_or_else(|| "unknown".to_string());
    println!("cargo:rustc-env=RTR_GIT_SHA={sha}");
}
