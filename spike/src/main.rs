mod common;
mod hip;
mod hip_tests;
mod vk;
mod moe_tests;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let backend = args.get(1).map(String::as_str).unwrap_or("hip");
    let which = args.get(2).map(String::as_str).unwrap_or("all");
    match backend {
        "hip" => hip_tests::run(which),
        "vk" => vk::run(which),
        "moe-hip" => moe_tests::hip(),
        "moe-vk" => moe_tests::vulkan(),
        _ => panic!("usage: spike hip|vk [all|a|a5|b1|b]"),
    }
}
