use std::process::Command;

fn main() {
    println!("cargo:rerun-if-env-changed=RTR_BUILD_SHA");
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
