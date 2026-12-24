use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn emit_git_rerun_hints() {
    let git_dir_out = Command::new("git")
        .args(["rev-parse", "--git-dir"])
        .output()
        .ok();
    let common_dir_out = Command::new("git")
        .args(["rev-parse", "--git-common-dir"])
        .output()
        .ok();
    let (Some(gd), Some(cd)) = (git_dir_out, common_dir_out) else {
        return;
    };
    if !gd.status.success() || !cd.status.success() {
        return;
    }
    let git_dir = PathBuf::from(String::from_utf8_lossy(&gd.stdout).trim());
    let common_dir = PathBuf::from(String::from_utf8_lossy(&cd.stdout).trim());
    let head_path = git_dir.join("HEAD");
    if head_path.exists() {
        println!("cargo:rerun-if-changed={}", head_path.display());
        if let Ok(head) = fs::read_to_string(&head_path)
            && let Some(sym_ref) = head.trim().strip_prefix("ref: ")
        {
            let ref_path = common_dir.join(sym_ref.trim());
            if ref_path.exists() {
                println!("cargo:rerun-if-changed={}", ref_path.display());
            }
            let packed = common_dir.join("packed-refs");
            if packed.exists() {
                println!("cargo:rerun-if-changed={}", packed.display());
            }
        }
    }
}

fn main() {
    println!("cargo:rerun-if-env-changed=RTR_BUILD_SHA");
    emit_git_rerun_hints();
    let sha = std::env::var("RTR_BUILD_SHA")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .or_else(|| {
            let out = Command::new("git")
                .args(["rev-parse", "--short=7", "HEAD"])
                .output()
                .ok()?;
            if !out.status.success() {
                return None;
            }
            let s = String::from_utf8(out.stdout).ok()?.trim().to_string();
            (!s.is_empty()).then_some(s)
        })
        .unwrap_or_else(|| "unknown".to_string());
    println!("cargo:rustc-env=RTR_BUILD_SHA={sha}");
}
