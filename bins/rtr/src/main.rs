#![forbid(unsafe_code)]
//! Unified Resilient Transit Router server binary (`--role monolith | control | edge`).
//!
//! Stage 1 scaffold — full CLI and role wiring land in Stage 5.

fn main() {
    let role = std::env::args()
        .skip_while(|arg| arg != "--role")
        .nth(1)
        .unwrap_or_else(|| default_role().to_string());
    println!("rtr v{} (role={role}): Stage 1 scaffold", env!("CARGO_PKG_VERSION"));
}

const fn default_role() -> &'static str {
    if cfg!(feature = "monolith") {
        "monolith"
    } else if cfg!(feature = "control") {
        "control"
    } else if cfg!(feature = "edge") {
        "edge"
    } else {
        "edge"
    }
}
