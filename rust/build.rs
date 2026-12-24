//! The prebuilt ONNX Runtime for macOS uses a helper from clang's own runtime
//! library, which rustc does not link by default.

use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let is_macos = std::env::var("CARGO_CFG_TARGET_OS").is_ok_and(|os| os == "macos");
    let is_static = std::env::var_os("CARGO_FEATURE_DOWNLOAD_BINARIES").is_some();
    if !(is_macos && is_static) {
        return;
    }
    let output = Command::new("clang").arg("--print-runtime-dir").output();
    if let Ok(dir) = output.map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string()) {
        println!("cargo:rustc-link-search=native={dir}");
        println!("cargo:rustc-link-lib=static=clang_rt.osx");
    }
}
