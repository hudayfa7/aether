// SPDX-License-Identifier: Apache-2.0
// Generates the C FFI header with cbindgen and builds the CUDA raycast kernel with nvcc.
// Default GPU targets: sm_87 (Jetson Orin), sm_120 (RTX 50-series), compute_120 PTX.
// AETHER_CUDA_ARCH overrides them with comma-separated compute capabilities, e.g. "87,120".

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    let crate_dir = env::var("CARGO_MANIFEST_DIR").unwrap();
    let header_dir = PathBuf::from(&crate_dir)
        .parent()
        .unwrap()
        .join("aether_ros_bridge/include/aether_ros_bridge");

    std::fs::create_dir_all(&header_dir).expect("Failed to create header destination directory");

    let status = Command::new("cbindgen")
        .arg("--config")
        .arg(format!("{}/cbindgen.toml", crate_dir))
        .arg("--crate")
        .arg("aether_core")
        .arg("--output")
        .arg(header_dir.join("aether_core_ffi.h"))
        .current_dir(&crate_dir)
        .status()
        .expect("Failed to run cbindgen — is it installed? Run: cargo install cbindgen");

    if !status.success() {
        panic!("cbindgen failed with exit code: {:?}", status.code());
    }

    build_cuda_kernel(&crate_dir);

    println!("cargo:rerun-if-changed=src/lib.rs");
    println!("cargo:rerun-if-changed=src/planner.rs");
    println!("cargo:rerun-if-changed=src/planner");
    println!("cargo:rerun-if-changed=src/voxel_grid.rs");
    println!("cargo:rerun-if-changed=src/sampler.rs");
    println!("cargo:rerun-if-changed=src/cuda_bridge.rs");
    println!("cargo:rerun-if-changed=src/graph.rs");
    println!("cargo:rerun-if-changed=src/gridpath.rs");
    println!("cargo:rerun-if-changed=src/swarm.rs");
    println!("cargo:rerun-if-changed=src/world_memory.rs");
    println!("cargo:rerun-if-changed=src/frontier.rs");
    println!("cargo:rerun-if-changed=src/viewpoint.rs");
    println!("cargo:rerun-if-changed=src/residue.rs");
    println!("cargo:rerun-if-changed=cbindgen.toml");
    println!("cargo:rerun-if-changed=cuda/raycast_kernel.cu");
    println!("cargo:rerun-if-changed=cuda/cuda_wrapper.h");
    println!("cargo:rerun-if-changed=build.rs");
}

fn build_cuda_kernel(crate_dir: &str) {
    let nvcc = locate_nvcc();
    let cuda_root = nvcc
        .parent()
        .and_then(Path::parent)
        .map(PathBuf::from)
        .expect("Could not derive CUDA root from nvcc path");
    let cuda_lib_dir = cuda_root.join("lib64");

    let cuda_src = format!("{}/cuda/raycast_kernel.cu", crate_dir);
    let cuda_out_dir = format!("{}/target/cuda", crate_dir);
    let cuda_obj = format!("{}/raycast_kernel.o", cuda_out_dir);
    let cuda_lib = format!("{}/libraycast_kernel.a", cuda_out_dir);

    std::fs::create_dir_all(&cuda_out_dir).expect("Failed to create CUDA output dir");

    println!("cargo:rerun-if-env-changed=AETHER_CUDA_ARCH");
    let gencode_flags = resolve_gencode_flags();
    let mut nvcc_args: Vec<&str> = vec![
        "-c",
        &cuda_src,
        "-o",
        &cuda_obj,
        "-O3",
        "-Xcompiler",
        "-fPIC",
    ];
    for flag in &gencode_flags {
        nvcc_args.push("-gencode");
        nvcc_args.push(flag);
    }

    let nvcc_status = Command::new(&nvcc)
        .args(&nvcc_args)
        .status()
        .expect("Failed to invoke nvcc");

    if !nvcc_status.success() {
        panic!(
            "nvcc compilation failed with exit code: {:?}",
            nvcc_status.code()
        );
    }

    let _ = std::fs::remove_file(&cuda_lib); // ar appends to existing archives
    let ar_status = Command::new("ar")
        .args(["rcs", &cuda_lib, &cuda_obj])
        .status()
        .expect("Failed to invoke ar");

    if !ar_status.success() {
        panic!(
            "ar archive creation failed with exit code: {:?}",
            ar_status.code()
        );
    }

    println!("cargo:rustc-link-search=native={}", cuda_out_dir);
    println!("cargo:rustc-link-search=native={}", cuda_lib_dir.display());
    println!("cargo:rustc-link-lib=static=raycast_kernel");
    println!("cargo:rustc-link-lib=dylib=cudart");
    // nvcc-generated objects need cudart's C++ runtime symbols.
    println!("cargo:rustc-link-lib=dylib=stdc++");
}

fn resolve_gencode_flags() -> Vec<String> {
    let default = vec![
        "arch=compute_87,code=sm_87".to_string(),
        "arch=compute_120,code=sm_120".to_string(),
        "arch=compute_120,code=compute_120".to_string(),
    ];

    let Ok(raw) = env::var("AETHER_CUDA_ARCH") else {
        return default;
    };
    let archs: Vec<&str> = raw
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    if archs.is_empty() {
        return default;
    }

    let mut flags: Vec<String> = archs
        .iter()
        .map(|a| format!("arch=compute_{a},code=sm_{a}"))
        .collect();
    let last = archs.last().unwrap();
    flags.push(format!("arch=compute_{last},code=compute_{last}"));
    flags
}

fn locate_nvcc() -> PathBuf {
    if let Ok(output) = Command::new("which").arg("nvcc").output() {
        if output.status.success() {
            let path = String::from_utf8_lossy(&output.stdout).trim().to_string();
            if !path.is_empty() {
                return PathBuf::from(path);
            }
        }
    }
    let fallback = PathBuf::from("/usr/local/cuda/bin/nvcc");
    if fallback.exists() {
        return fallback;
    }
    panic!(
        "nvcc not found. Install CUDA toolkit and ensure it is on PATH \
         or available at /usr/local/cuda/bin/nvcc"
    );
}
