use std::path::PathBuf;

fn main() {
    use std::{env, fs};
    println!("cargo:rerun-if-env-changed=OPENVINO_HOME");
    let home = env::var_os("OPENVINO_HOME")
        .expect("Set OPENVINO_HOME to the OpenVINO package directory (include/ and libs/).");
    let root = PathBuf::from(home)
        .canonicalize()
        .expect("OpenVINO kurulumu");
    let libdir = root.join("libs");
    let mut libs: Vec<_> = fs::read_dir(&libdir)
        .unwrap()
        .flatten()
        .map(|p| p.path())
        .filter(|p| {
            p.file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with("libopenvino.so")
        })
        .collect();
    libs.sort();
    let lib = libs.first().expect("libopenvino.so bulunamadı");
    let cpp = PathBuf::from("src/arif_ov.cpp");
    println!("cargo:rerun-if-changed={}", cpp.display());
    cc::Build::new()
        .cpp(true)
        .file(cpp)
        .include(root.join("include"))
        .flag("-std=c++17")
        .flag_if_supported("-Wno-unused-parameter")
        .flag("-O3")
        .compile("arif_ov");
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let link = out.join("libopenvino.so");
    if link.is_symlink() {
        fs::remove_file(&link).unwrap();
    }
    #[cfg(unix)]
    std::os::unix::fs::symlink(lib, link).unwrap();
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=dylib=openvino");
    println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN/libs");
}
