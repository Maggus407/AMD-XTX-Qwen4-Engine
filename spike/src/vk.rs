//! Vulkan side of the spike (ash): compute-only queue, pre-recorded command buffers, timestamps.
use crate::common::*;
use ash::vk;
use std::ffi::CStr;
use std::time::Instant;

const SAMPLES: usize = 7;

#[macro_export]
macro_rules! spv {
    ($n:literal) => { include_bytes!(concat!(env!("OUT_DIR"), "/", $n, ".spv")) };
}

pub struct Buf { pub buf: vk::Buffer, pub mem: vk::DeviceMemory, pub size: u64, pub ptr: *mut u8 }

pub struct Vk {
    _entry: ash::Entry,
    inst: ash::Instance,
    pub dev: ash::Device,
    pdev: vk::PhysicalDevice,
    pub queue: vk::Queue,
    pool: vk::CommandPool,
    qpool: vk::QueryPool,
    ts_ns: f64,
    mem_props: vk::PhysicalDeviceMemoryProperties,
    dpool: vk::DescriptorPool,
}

pub struct Pipe { pub pipe: vk::Pipeline, pub layout: vk::PipelineLayout, pub set: vk::DescriptorSet, dsl: vk::DescriptorSetLayout }

impl Vk {
    pub fn new() -> Vk {
        unsafe {
            let entry = ash::Entry::load().expect("vulkan loader");
            let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
            let inst = entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None).unwrap();
            let pdevs = inst.enumerate_physical_devices().unwrap();
            let pdev = *pdevs.iter().find(|&&p| {
                let pr = inst.get_physical_device_properties(p);
                CStr::from_ptr(pr.device_name.as_ptr()).to_string_lossy().contains("7900 XTX")
            }).expect("no 7900 XTX");
            let props = inst.get_physical_device_properties(pdev);
            eprintln!("vk device: {}", CStr::from_ptr(props.device_name.as_ptr()).to_string_lossy());
            let qf = inst.get_physical_device_queue_family_properties(pdev);
            let qfi = qf.iter().position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE) && !q.queue_flags.contains(vk::QueueFlags::GRAPHICS)).expect("compute-only queue") as u32;
            eprintln!("compute-only queue family {qfi}, timestamp bits {}", qf[qfi as usize].timestamp_valid_bits);
            let prio = [1.0f32];
            let qci = [vk::DeviceQueueCreateInfo::default().queue_family_index(qfi).queue_priorities(&prio)];
            let mut f13 = vk::PhysicalDeviceVulkan13Features::default().subgroup_size_control(true).compute_full_subgroups(true).shader_integer_dot_product(true).synchronization2(true);
            let mut f11 = vk::PhysicalDeviceVulkan11Features::default().storage_buffer16_bit_access(true);
            let mut f12 = vk::PhysicalDeviceVulkan12Features::default().buffer_device_address(true).vulkan_memory_model_device_scope(true).host_query_reset(true).shader_float16(true).vulkan_memory_model(true);
            let exts = [c"VK_KHR_cooperative_matrix".as_ptr()];
            let mut fcm = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default().cooperative_matrix(true);
            let dci = vk::DeviceCreateInfo::default().queue_create_infos(&qci).enabled_extension_names(&exts)
                .push_next(&mut f13).push_next(&mut f12).push_next(&mut f11).push_next(&mut fcm);
            let dev = inst.create_device(pdev, &dci, None).unwrap();
            let queue = dev.get_device_queue(qfi, 0);
            let pool = dev.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(qfi).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None).unwrap();
            let qpool = dev.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(64), None).unwrap();
            let sizes = [vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: 256 }];
            let dpool = dev.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(64).pool_sizes(&sizes), None).unwrap();
            let mem_props = inst.get_physical_device_memory_properties(pdev);
            Vk { _entry: entry, inst, dev, pdev, queue, pool, qpool, ts_ns: props.limits.timestamp_period as f64, mem_props, dpool }
        }
    }

    fn mem_type(&self, bits: u32, want: vk::MemoryPropertyFlags) -> u32 {
        (0..self.mem_props.memory_type_count).find(|&i| bits & (1 << i) != 0 && self.mem_props.memory_types[i as usize].property_flags.contains(want)).expect("mem type")
    }

    pub fn buffer(&self, size: u64, host: bool) -> Buf {
        unsafe {
            let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
            let buf = self.dev.create_buffer(&vk::BufferCreateInfo::default().size(size).usage(usage), None).unwrap();
            let req = self.dev.get_buffer_memory_requirements(buf);
            let want = if host { vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT | vk::MemoryPropertyFlags::HOST_CACHED } else { vk::MemoryPropertyFlags::DEVICE_LOCAL };
            let mt = self.mem_type(req.memory_type_bits, want);
            let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let mem = self.dev.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(mt).push_next(&mut flags), None).unwrap();
            self.dev.bind_buffer_memory(buf, mem, 0).unwrap();
            let ptr = if host { self.dev.map_memory(mem, 0, size, vk::MemoryMapFlags::empty()).unwrap() as *mut u8 } else { std::ptr::null_mut() };
            Buf { buf, mem, size, ptr }
        }
    }

    /// Device-local + host-visible (ReBAR) mapped buffer.
    pub fn bar_buffer(&self, size: u64) -> Buf {
        unsafe {
            let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
            let buf = self.dev.create_buffer(&vk::BufferCreateInfo::default().size(size).usage(usage), None).unwrap();
            let req = self.dev.get_buffer_memory_requirements(buf);
            let mt = self.mem_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT);
            let mem = self.dev.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(mt), None).unwrap();
            self.dev.bind_buffer_memory(buf, mem, 0).unwrap();
            let ptr = self.dev.map_memory(mem, 0, size, vk::MemoryMapFlags::empty()).unwrap() as *mut u8;
            Buf { buf, mem, size, ptr }
        }
    }

    pub fn cmd(&self) -> vk::CommandBuffer {
        unsafe { self.dev.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(self.pool).command_buffer_count(1)).unwrap()[0] }
    }
    pub fn begin(&self, cb: vk::CommandBuffer) {
        unsafe {
            self.dev.reset_command_buffer(cb, vk::CommandBufferResetFlags::empty()).unwrap();
            self.dev.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default()).unwrap();
        }
    }
    pub fn end(&self, cb: vk::CommandBuffer) { unsafe { self.dev.end_command_buffer(cb).unwrap() } }
    pub fn fence(&self) -> vk::Fence { unsafe { self.dev.create_fence(&vk::FenceCreateInfo::default(), None).unwrap() } }
    pub fn submit(&self, cbs: &[vk::CommandBuffer], f: vk::Fence) {
        unsafe { self.dev.queue_submit(self.queue, &[vk::SubmitInfo::default().command_buffers(cbs)], f).unwrap() }
    }
    pub fn wait_spin(&self, f: vk::Fence) {
        unsafe {
            while !self.dev.get_fence_status(f).unwrap() { std::hint::spin_loop(); }
            self.dev.reset_fences(&[f]).unwrap();
        }
    }
    pub fn run(&self, cb: vk::CommandBuffer) {
        let f = self.fence();
        self.submit(&[cb], f);
        self.wait_spin(f);
        unsafe { self.dev.destroy_fence(f, None) };
    }
    pub fn ts_reset(&self, cb: vk::CommandBuffer) { unsafe { self.dev.cmd_reset_query_pool(cb, self.qpool, 0, 64) } }
    pub fn ts(&self, cb: vk::CommandBuffer, i: u32) {
        unsafe { self.dev.cmd_write_timestamp2(cb, vk::PipelineStageFlags2::ALL_COMMANDS, self.qpool, i) }
    }
    pub fn ts_read(&self, n: u32) -> Vec<u64> {
        let mut v = vec![0u64; n as usize];
        unsafe { self.dev.get_query_pool_results(self.qpool, 0, &mut v, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT).unwrap() };
        v
    }
    pub fn ts_us(&self, a: u64, b: u64) -> f64 { (b - a) as f64 * self.ts_ns / 1000.0 }

    pub fn pipe(&self, spv: &[u8], nbind: u32, push: u32, subgroup: u32, spec: Option<u32>, bufs: &[&Buf]) -> Pipe {
        unsafe {
            let code: Vec<u32> = spv.chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let sm = self.dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None).unwrap();
            let binds: Vec<_> = (0..nbind).map(|i| vk::DescriptorSetLayoutBinding::default().binding(i).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE)).collect();
            let dsl = self.dev.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&binds), None).unwrap();
            let pcr = [vk::PushConstantRange { stage_flags: vk::ShaderStageFlags::COMPUTE, offset: 0, size: push.max(4) }];
            let dsls = [dsl];
            let layout = self.dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&dsls).push_constant_ranges(&pcr), None).unwrap();
            let spec_val = spec.unwrap_or(0).to_le_bytes();
            let entries = [vk::SpecializationMapEntry { constant_id: 0, offset: 0, size: 4 }];
            let si = vk::SpecializationInfo::default().map_entries(&entries).data(&spec_val);
            let mut rss = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default().required_subgroup_size(subgroup);
            let mut stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(sm).name(c"main")
                .push_next(&mut rss);
            if spec.is_some() { stage = stage.specialization_info(&si); }
            let cpci = [vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)];
            let pipe = self.dev.create_compute_pipelines(vk::PipelineCache::null(), &cpci, None).unwrap()[0];
            let set = self.dev.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(self.dpool).set_layouts(&dsls)).unwrap()[0];
            let infos: Vec<[vk::DescriptorBufferInfo; 1]> = bufs.iter().map(|b| [vk::DescriptorBufferInfo { buffer: b.buf, offset: 0, range: vk::WHOLE_SIZE }]).collect();
            let writes: Vec<_> = infos.iter().enumerate().map(|(i, inf)| vk::WriteDescriptorSet::default().dst_set(set).dst_binding(i as u32).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(inf)).collect();
            self.dev.update_descriptor_sets(&writes, &[]);
            Pipe { pipe, layout, set, dsl }
        }
    }

    pub fn bind(&self, cb: vk::CommandBuffer, p: &Pipe) {
        unsafe {
            self.dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p.pipe);
            self.dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, p.layout, 0, &[p.set], &[]);
        }
    }
    pub fn push(&self, cb: vk::CommandBuffer, p: &Pipe, data: &[u32]) {
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        unsafe { self.dev.cmd_push_constants(cb, p.layout, vk::ShaderStageFlags::COMPUTE, 0, &bytes) }
    }
    pub fn dispatch(&self, cb: vk::CommandBuffer, x: u32) { unsafe { self.dev.cmd_dispatch(cb, x, 1, 1) } }
    pub fn barrier_all(&self, cb: vk::CommandBuffer) {
        let mb = [vk::MemoryBarrier2::default().src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS).src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS).dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
        unsafe { self.dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&mb)) }
    }
    pub fn barrier_cs(&self, cb: vk::CommandBuffer) {
        let mb = [vk::MemoryBarrier2::default().src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER).src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER).dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE)];
        unsafe { self.dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&mb)) }
    }
    pub fn barrier_buf(&self, cb: vk::CommandBuffer, b: &Buf) {
        let bb = [vk::BufferMemoryBarrier2::default().src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER).src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER).dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE)
            .buffer(b.buf).offset(0).size(vk::WHOLE_SIZE)];
        unsafe { self.dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().buffer_memory_barriers(&bb)) }
    }

    /// Upload bytes to a device-local buffer via a 256 MiB staging buffer.
    pub fn upload(&self, dst: &Buf, data: &[u8]) {
        let chunk = 256usize << 20;
        let st = self.buffer(chunk as u64, true);
        let cb = self.cmd();
        for (i, c) in data.chunks(chunk).enumerate() {
            unsafe { std::ptr::copy_nonoverlapping(c.as_ptr(), st.ptr, c.len()) };
            self.begin(cb);
            unsafe { self.dev.cmd_copy_buffer(cb, st.buf, dst.buf, &[vk::BufferCopy { src_offset: 0, dst_offset: (i * chunk) as u64, size: c.len() as u64 }]) };
            self.end(cb);
            self.run(cb);
        }
        self.free(st);
    }
    pub fn download(&self, src: &Buf, out: &mut [u8]) {
        let st = self.buffer(out.len() as u64, true);
        let cb = self.cmd();
        self.begin(cb);
        unsafe { self.dev.cmd_copy_buffer(cb, src.buf, st.buf, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: out.len() as u64 }]) };
        self.end(cb);
        self.run(cb);
        unsafe { std::ptr::copy_nonoverlapping(st.ptr, out.as_mut_ptr(), out.len()) };
        self.free(st);
    }
    pub fn addr(&self, b: &Buf) -> u64 {
        unsafe { self.dev.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(b.buf)) }
    }
    pub fn push_u64(&self, cb: vk::CommandBuffer, p: &Pipe, data: &[u64]) {
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        unsafe { self.dev.cmd_push_constants(cb, p.layout, vk::ShaderStageFlags::COMPUTE, 0, &bytes) }
    }
    pub fn free(&self, b: Buf) {
        unsafe { self.dev.destroy_buffer(b.buf, None); self.dev.free_memory(b.mem, None); }
    }
    pub fn coop_props(&self) {
        unsafe {
            let ext = ash::khr::cooperative_matrix::Instance::new(&self._entry, &self.inst);
            let props = ext.get_physical_device_cooperative_matrix_properties(self.pdev).unwrap();
            for p in props {
                println!("COOPMAT\tvk\tM{} N{} K{}\tA={:?} B={:?} C={:?} R={:?} sat={} scope={:?}", p.m_size, p.n_size, p.k_size, p.a_type, p.b_type, p.c_type, p.result_type, p.saturating_accumulation, p.scope);
            }
        }
    }
}

pub fn as_bytes<T>(v: &[T]) -> &[u8] { unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) } }

pub fn run(which: &str) {
    let v = Vk::new();
    let all = which == "all";
    if all || which == "coop" { v.coop_props(); }
    if all || which == "a" { launch_tests(&v); }
    if all || which == "a5" { copy_tests(&v); }
    if all || which == "b1" { bandwidth(&v); }
    if all || which == "b" { matvec(&v); }
    if all || which == "d" { coop(&v); }
}

fn launch_tests(v: &Vk) {
    let dummy = v.buffer(256, false);
    let pe = v.pipe(spv!("empty"), 0, 0, 32, None, &[]);
    let pe2 = v.pipe(spv!("empty"), 0, 0, 32, None, &[]);
    let pc = v.pipe(spv!("chain"), 1, 8, 32, None, &[&dummy]);
    let pc2 = v.pipe(spv!("chain"), 1, 8, 32, None, &[&dummy]);
    let cb = v.cmd();
    let f = v.fence();

    // A1: 1,000 empty dispatches pre-recorded, resubmitted; also host recording cost
    let t = Instant::now();
    v.begin(cb);
    v.ts_reset(cb);
    v.ts(cb, 0);
    v.bind(cb, &pe);
    for _ in 0..1000 { v.dispatch(cb, 1); }
    v.ts(cb, 1);
    v.end(cb);
    let rec_us = t.elapsed().as_secs_f64() * 1e6 / 1000.0;
    for _ in 0..20 { v.submit(&[cb], f); v.wait_spin(f); }
    let mut gpu = vec![];
    let mut wall = vec![];
    for _ in 0..SAMPLES {
        let t = Instant::now();
        v.submit(&[cb], f); v.wait_spin(f);
        wall.push(t.elapsed().as_secs_f64() * 1e6 / 1000.0);
        let ts = v.ts_read(2);
        gpu.push(v.ts_us(ts[0], ts[1]) / 1000.0);
    }
    println!("A1\tvk\tempty record (host)\tus/dispatch\t{rec_us:.3}\t{rec_us:.3}\t{rec_us:.3}");
    row("A1", "vk", "empty no-barrier gpu", "us/dispatch", &stats(&mut gpu));
    row("A1", "vk", "empty no-barrier wall", "us/dispatch", &stats(&mut wall));

    // A2: submit + fence spin round trip of a single dispatch
    let cb1 = v.cmd();
    v.begin(cb1); v.bind(cb1, &pe); v.dispatch(cb1, 1); v.end(cb1);
    let mut rt = vec![];
    for i in 0..2100 {
        let t = Instant::now();
        v.submit(&[cb1], f); v.wait_spin(f);
        if i >= 100 { rt.push(t.elapsed().as_secs_f64() * 1e6); }
    }
    let s = stats(&mut rt);
    println!("A2\tvk\tround trip\tus (min/med/p99)\t{:.2}\t{:.2}\t{:.2}", s.min, s.med, s.p99);

    // A4: dependent chain variants
    let variants: [(&str, u8, bool, bool); 9] = [
        ("empty rebind no-barrier", 0, false, true),
        ("empty rebind barrier-cs", 1, false, true),
        ("empty barrier-cs", 1, false, false),
        ("chain no-barrier", 0, true, false),
        ("chain barrier-buf", 2, true, false),
        ("chain barrier-cs", 1, true, false),
        ("chain barrier-all", 3, true, false),
        ("chain barrier-cs rebind", 1, true, true),
        ("empty barrier-all", 3, false, false),
    ];
    for (name, bar, chain, rebind) in variants {
        v.begin(cb);
        v.ts_reset(cb);
        v.ts(cb, 0);
        let (p1, p2) = if chain { (&pc, &pc2) } else { (&pe, &pe2) };
        v.bind(cb, p1);
        for i in 0..1000u32 {
            let p = if rebind && i % 2 == 1 { p2 } else { p1 };
            if rebind { v.bind(cb, p); }
            if chain { v.push(cb, p, &[i % 2, (i + 1) % 2]); }
            v.dispatch(cb, 1);
            match bar { 1 => v.barrier_cs(cb), 2 => v.barrier_buf(cb, &dummy), 3 => v.barrier_all(cb), _ => {} }
        }
        v.ts(cb, 1);
        v.end(cb);
        for _ in 0..5 { v.submit(&[cb], f); v.wait_spin(f); }
        let mut gpu = vec![];
        for _ in 0..SAMPLES {
            v.submit(&[cb], f); v.wait_spin(f);
            let ts = v.ts_read(2);
            gpu.push(v.ts_us(ts[0], ts[1]) / 1000.0);
        }
        row("A4", "vk", name, "us/dispatch", &stats(&mut gpu));
    }
}

fn copy_tests(v: &Vk) {
    let f = v.fence();
    let cb = v.cmd();
    for &sz in &[4096usize, 1 << 20] {
        let tag = if sz == 4096 { "4KiB" } else { "1MiB" };
        let host = v.buffer(sz as u64, true);
        let dev = v.buffer(sz as u64, false);
        let bar = v.bar_buffer(sz as u64);
        let src = vec![7u8; sz];
        let mut dst = vec![0u8; sz];
        // copy command round trips (host cached memory <-> device)
        for (name, a, b) in [("copy h2d", &host, &dev), ("copy d2h", &dev, &host)] {
            v.begin(cb);
            unsafe { v.dev.cmd_copy_buffer(cb, a.buf, b.buf, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: sz as u64 }]) };
            v.end(cb);
            let mut t = vec![];
            for i in 0..1100 {
                let s = Instant::now();
                v.submit(&[cb], f); v.wait_spin(f);
                if i >= 100 { t.push(s.elapsed().as_secs_f64() * 1e6); }
            }
            let s = stats(&mut t);
            println!("A5\tvk\t{name} {tag} submit+fence\tus (min/med/p99)\t{:.2}\t{:.2}\t{:.2}", s.min, s.med, s.p99);
        }
        // mapped ReBAR writes / reads by the CPU
        for name in ["bar write", "bar read"] {
            let mut t = vec![];
            for i in 0..1100 {
                let s = Instant::now();
                unsafe {
                    if name == "bar write" { std::ptr::copy_nonoverlapping(src.as_ptr(), bar.ptr, sz); }
                    else { std::ptr::copy_nonoverlapping(bar.ptr, dst.as_mut_ptr(), sz); }
                }
                if i >= 100 { t.push(s.elapsed().as_secs_f64() * 1e6); }
            }
            let s = stats(&mut t);
            println!("A5\tvk\t{name} {tag} memcpy\tus (min/med/p99)\t{:.2}\t{:.2}\t{:.2}", s.min, s.med, s.p99);
        }
        std::hint::black_box(&dst);
    }
}

fn bandwidth(v: &Vk) {
    let bytes = (N_ROWS * ROW_BYTES) as u64;
    let inb = v.buffer(bytes, false);
    let out = v.buffer(1 << 20, false);
    let cb = v.cmd();
    v.begin(cb);
    unsafe { v.dev.cmd_fill_buffer(cb, inb.buf, 0, vk::WHOLE_SIZE, 0x01010101) };
    v.end(cb);
    v.run(cb);
    let p = v.pipe(spv!("bw"), 2, 4, 32, None, &[&inb, &out]);
    let f = v.fence();
    for &grid in &[96u32 * 4, 96 * 8, 96 * 16, 96 * 32, 96 * 64] {
        v.begin(cb);
        v.ts_reset(cb);
        v.ts(cb, 0);
        v.bind(cb, &p);
        v.push(cb, &p, &[(bytes / 16) as u32]);
        v.dispatch(cb, grid);
        v.ts(cb, 1);
        v.end(cb);
        let t = Instant::now();
        while t.elapsed().as_secs_f64() < 1.0 { v.submit(&[cb], f); v.wait_spin(f); }
        let mut s = vec![];
        for _ in 0..SAMPLES {
            v.submit(&[cb], f); v.wait_spin(f);
            let ts = v.ts_read(2);
            s.push(bytes as f64 / (v.ts_us(ts[0], ts[1]) * 1e-6) / 1e9);
        }
        row("B1", "vk", &format!("stream-sum grid={grid}"), "GB/s", &stats(&mut s));
    }
    v.free(inb);
    v.free(out);
}

fn matvec(v: &Vk) {
    let d = make_data(N_ROWS);
    let nib = v.buffer(d.nib.len() as u64, false);
    let sc = v.buffer((d.sc.len() * 2) as u64, false);
    let x = v.buffer((K * 4) as u64, false);
    // xq reordered per 8 weights: (x0,x2,x4,x6),(x1,x3,x5,x7)
    let mut xr = vec![0i8; K];
    for g in 0..K / 8 {
        for j in 0..4 { xr[g * 8 + j] = d.xq[g * 8 + 2 * j]; xr[g * 8 + 4 + j] = d.xq[g * 8 + 2 * j + 1]; }
    }
    let xq = v.buffer(K as u64, false);
    let xs = v.buffer((K / 32 * 4) as u64, false);
    let xsum = v.buffer((K / 32 * 4) as u64, false);
    let y = v.buffer((N_ROWS * 4) as u64, false);
    v.upload(&nib, &d.nib);
    v.upload(&sc, as_bytes(&d.sc));
    v.upload(&x, as_bytes(&d.x));
    v.upload(&xq, as_bytes(&xr));
    v.upload(&xs, as_bytes(&d.xs));
    v.upload(&xsum, as_bytes(&d.xsum));
    let bytes = (N_ROWS * ROW_BYTES) as f64;
    let cb = v.cmd();
    let f = v.fence();
    let mut yh = vec![0f32; N_ROWS];
    let nrows = N_ROWS as u32;

    let configs: Vec<(&str, u32, u32)> = vec![
        ("f32", 32, 8), ("f32", 32, 16), ("f32", 32, 32), ("f32", 64, 16), ("f32", 64, 32), ("f32", 64, 64),
        ("i8", 32, 16), ("i8", 32, 32), ("i8", 64, 32), ("i8", 64, 64),
    ];
    for (kind, wave, tpr) in configs {
        let p = if kind == "f32" { v.pipe(spv!("mv_f32"), 4, 8, wave, Some(tpr), &[&nib, &sc, &x, &y]) }
                else { v.pipe(spv!("mv_i8"), 6, 8, wave, Some(tpr), &[&nib, &sc, &xq, &xs, &xsum, &y]) };
        let rpb = 256 / tpr;
        let name = format!("mv_{kind}_w{wave}_t{tpr}");
        let timed = |v: &Vk, cb: vk::CommandBuffer| -> Vec<f64> {
            for _ in 0..3 { v.submit(&[cb], f); v.wait_spin(f); }
            let t = Instant::now();
            while t.elapsed().as_secs_f64() < 1.0 { v.submit(&[cb], f); v.wait_spin(f); }
            (0..SAMPLES).map(|_| { v.submit(&[cb], f); v.wait_spin(f); let ts = v.ts_read(2); bytes / (v.ts_us(ts[0], ts[1]) * 1e-6) / 1e9 }).collect()
        };
        // B2/B3: one dispatch
        v.begin(cb);
        unsafe { v.dev.cmd_fill_buffer(cb, y.buf, 0, vk::WHOLE_SIZE, 0) };
        v.barrier_all(cb);
        v.ts_reset(cb);
        v.ts(cb, 0);
        v.bind(cb, &p);
        v.push(cb, &p, &[0, nrows]);
        v.dispatch(cb, nrows.div_ceil(rpb));
        v.ts(cb, 1);
        v.end(cb);
        v.run(cb);
        v.download(&y, unsafe { std::slice::from_raw_parts_mut(yh.as_mut_ptr() as *mut u8, N_ROWS * 4) });
        let ok = check_rows(&name, &yh, &d, kind == "i8");
        let mut s = timed(v, cb);
        row(if kind == "f32" { "B2" } else { "B3" }, "vk", &format!("{name}{}", if ok { "" } else { " WRONG" }), "GB/s", &stats(&mut s));
        // B4: 800 dispatches, without and with a compute barrier between them
        for bar in [false, true] {
            v.begin(cb);
            v.ts_reset(cb);
            v.ts(cb, 0);
            v.bind(cb, &p);
            let per = (N_ROWS / N_SPLIT) as u32;
            for i in 0..N_SPLIT as u32 {
                let r0 = i * per;
                let end = if i == N_SPLIT as u32 - 1 { nrows } else { r0 + per };
                v.push(cb, &p, &[r0, end]);
                v.dispatch(cb, (end - r0).div_ceil(rpb));
                if bar { v.barrier_cs(cb); }
            }
            v.ts(cb, 1);
            v.end(cb);
            let mut s = timed(v, cb);
            row("B4", "vk", &format!("{name} x800 {}", if bar { "barrier" } else { "no-barrier" }), "GB/s", &stats(&mut s));
        }
        let _ = &p.dsl;
    }
    // B4 alt: every dispatch uses a different pipeline than the previous (t16 / t32 alternate), barrier between
    for (kind, wave) in [("f32", 32u32), ("i8", 32), ("i8", 64)] {
        let mk = |tpr: u32| if kind == "f32" { v.pipe(spv!("mv_f32"), 4, 8, wave, Some(tpr), &[&nib, &sc, &x, &y]) }
                 else { v.pipe(spv!("mv_i8"), 6, 8, wave, Some(tpr), &[&nib, &sc, &xq, &xs, &xsum, &y]) };
        let pa = mk(16);
        let pb = mk(32);
        v.begin(cb);
        v.ts_reset(cb);
        v.ts(cb, 0);
        let per = (N_ROWS / N_SPLIT) as u32;
        for i in 0..N_SPLIT as u32 {
            let (p, rpb) = if i % 2 == 0 { (&pa, 16u32) } else { (&pb, 8u32) };
            v.bind(cb, p);
            let r0 = i * per;
            let end = if i == N_SPLIT as u32 - 1 { nrows } else { r0 + per };
            v.push(cb, p, &[r0, end]);
            v.dispatch(cb, (end - r0).div_ceil(rpb));
            v.barrier_cs(cb);
        }
        v.ts(cb, 1);
        v.end(cb);
        for _ in 0..3 { v.submit(&[cb], f); v.wait_spin(f); }
        let t = Instant::now();
        while t.elapsed().as_secs_f64() < 1.0 { v.submit(&[cb], f); v.wait_spin(f); }
        let mut s: Vec<f64> = (0..SAMPLES).map(|_| { v.submit(&[cb], f); v.wait_spin(f); let ts = v.ts_read(2); bytes / (v.ts_us(ts[0], ts[1]) * 1e-6) / 1e9 }).collect();
        row("B4", "vk", &format!("mv_{kind}_w{wave} t16/t32 alternating x800 barrier"), "GB/s", &stats(&mut s));
    }
}

fn coop(v: &Vk) {
    let cb = v.cmd();
    let f = v.fence();
    let out = v.buffer(1024, false);
    let p = v.pipe(spv!("coop_peak"), 1, 4, 32, None, &[&out]);
    let iters = 20000u32;
    let grid = 96 * 2 * 8u32;
    v.begin(cb); v.ts_reset(cb); v.ts(cb, 0); v.bind(cb, &p); v.push(cb, &p, &[iters]); v.dispatch(cb, grid); v.ts(cb, 1); v.end(cb);
    v.run(cb);
    let mut s: Vec<f64> = (0..SAMPLES).map(|_| { v.submit(&[cb], f); v.wait_spin(f); let ts = v.ts_read(2);
        2.0 * 4096.0 * 4.0 * iters as f64 * (grid as f64 * 8.0) / (v.ts_us(ts[0], ts[1]) * 1e-6) / 1e12 }).collect();
    row("D3", "vk", "coop_peak f16 (register only)", "TFLOPS", &stats(&mut s));

    let g = make_gemm();
    let a = v.buffer((g.a.len() * 2) as u64, false);
    let b = v.buffer((g.b.len() * 2) as u64, false);
    let c = v.buffer((GM * GN * 4) as u64, false);
    v.upload(&a, as_bytes(&g.a));
    v.upload(&b, as_bytes(&g.b));
    let p = v.pipe(spv!("coop_gemm"), 3, 12, 32, None, &[&a, &b, &c]);
    v.begin(cb); v.ts_reset(cb); v.ts(cb, 0); v.bind(cb, &p); v.push(cb, &p, &[GM as u32, GN as u32, GK as u32]);
    unsafe { v.dev.cmd_dispatch(cb, (GN / 64) as u32, (GM / 64) as u32, 1) };
    v.ts(cb, 1); v.end(cb);
    v.run(cb);
    let mut ch = vec![0f32; GM * GN];
    v.download(&c, unsafe { std::slice::from_raw_parts_mut(ch.as_mut_ptr() as *mut u8, GM * GN * 4) });
    let ok = check_gemm("vk", &ch, &g);
    for _ in 0..3 { v.submit(&[cb], f); v.wait_spin(f); }
    let mut s: Vec<f64> = (0..SAMPLES).map(|_| { v.submit(&[cb], f); v.wait_spin(f); let ts = v.ts_read(2);
        2.0 * (GM * GN * GK) as f64 / (v.ts_us(ts[0], ts[1]) * 1e-6) / 1e12 }).collect();
    row("D3", "vk", &format!("coop_gemm 512x8192x2048 no-LDS{}", if ok { "" } else { " WRONG" }), "TFLOPS", &stats(&mut s));
}
