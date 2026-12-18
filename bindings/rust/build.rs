use std::env;
use std::path::PathBuf;

fn main() {
    let dir = env::var_os("CONTEXT_ASM_LIBDIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../build"));
    let archive = dir.join("libcontext-paged.a");
    assert!(
        archive.is_file(),
        "run make paged or set CONTEXT_ASM_LIBDIR"
    );
    println!("cargo:rerun-if-env-changed=CONTEXT_ASM_LIBDIR");
    println!("cargo:rerun-if-changed={}", archive.display());
    println!("cargo:rustc-link-search=native={}", dir.display());
    println!("cargo:rustc-link-lib=static=context-paged");
}
