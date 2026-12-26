//! Linker settings the prebuilt ONNX Runtime needs.

use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if std::env::var_os("CARGO_FEATURE_DOWNLOAD_BINARIES").is_none() {
        return;
    }
    let is = |key, value| std::env::var(key).is_ok_and(|v| v == value);
    if is("CARGO_CFG_TARGET_OS", "macos") {
        link_clang_runtime();
    } else if is("CARGO_CFG_TARGET_OS", "windows") && is("CARGO_CFG_TARGET_ENV", "msvc") {
        delay_load_directml();
    }
}

/// On Windows it imports DirectML.dll, which `cargo install` does not put next to
/// the program: without this, the program can die before `main`, printing nothing.
/// Everything here runs on the CPU, so a DLL loaded on first use is never needed.
fn delay_load_directml() {
    println!("cargo:rustc-link-arg-bins=/DELAYLOAD:DirectML.dll");
    println!("cargo:rustc-link-arg-bins=delayimp.lib");
}

/// On macOS it uses a helper from clang's own runtime library, which rustc does
/// not link by default.
fn link_clang_runtime() {
    let output = Command::new("clang").arg("--print-runtime-dir").output();
    if let Ok(dir) = output.map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string()) {
        println!("cargo:rustc-link-search=native={dir}");
        println!("cargo:rustc-link-lib=static=clang_rt.osx");
    }
}
