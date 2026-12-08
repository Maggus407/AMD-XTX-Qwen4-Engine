use std::process::Command;
fn main() {
    let out = std::env::var("OUT_DIR").unwrap();
    println!("cargo:rerun-if-changed=kernels");
    for (src, dst) in [("kernels/spike.hip", "spike.hsaco"), ("kernels/moe.hip", "moe.hsaco")] {
        println!("cargo:rerun-if-changed={src}");
        let st = Command::new("/opt/rocm/lib/llvm/bin/amdclang++")
            .args(["-x", "hip", "--offload-arch=gfx1100", "--offload-device-only", "--no-gpu-bundle-output", "-O3", "-std=c++17", "-o"])
            .arg(format!("{out}/{dst}")).arg(src).status().unwrap();
        assert!(st.success(), "hip compile failed");
    }
    for f in std::fs::read_dir("kernels").unwrap() {
        let p = f.unwrap().path();
        if p.extension().map_or(false, |e| e == "comp") {
            println!("cargo:rerun-if-changed={}", p.display());
            let stem = p.file_stem().unwrap().to_str().unwrap();
            let st = Command::new("glslangValidator")
                .args(["--target-env", "vulkan1.3", "-O", "-V"]).arg(&p)
                .arg("-o").arg(format!("{out}/{stem}.spv")).status().unwrap();
            assert!(st.success(), "glsl compile failed: {}", p.display());
        }
    }
}
