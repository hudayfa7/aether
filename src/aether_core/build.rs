// SPDX-License-Identifier: Apache-2.0

use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let crate_dir = env::var("CARGO_MANIFEST_DIR").unwrap();
    let header_dir = PathBuf::from(&crate_dir)
        .parent().unwrap()
        .join("aether_ros_bridge/include/aether_ros_bridge");

    std::fs::create_dir_all(&header_dir)
        .expect("Failed to create header destination directory");

    let status = Command::new("cbindgen")
        .arg("--config").arg(format!("{}/cbindgen.toml", crate_dir))
        .arg("--crate").arg("aether_core")
        .arg("--output").arg(header_dir.join("aether_core_ffi.h"))
        .current_dir(&crate_dir)
        .status()
        .expect("Failed to run cbindgen — is it installed? Run: cargo install cbindgen");

    if !status.success() {
        panic!("cbindgen failed with exit code: {:?}", status.code());
    }

    println!("cargo:rerun-if-changed=src/lib.rs");
    println!("cargo:rerun-if-changed=src/planner.rs");
    println!("cargo:rerun-if-changed=src/voxel_grid.rs");
    println!("cargo:rerun-if-changed=cbindgen.toml");
}
