//! Vulkan compute layer for exactly one device: the RX 7900 XTX (RADV, gfx1100).
//!
//! Design (see `research/05-memory-plan.md`):
//! - One compute-only queue, one thread. [`Gpu`] is neither `Send` nor `Sync`.
//! - No descriptor sets: every kernel gets its buffers as 64-bit device addresses in a push-constant
//!   block of at most 256 bytes. All pipelines share one pipeline layout.
//! - Memory comes from three heaps ([`Heap`]). Big allocations are carved from arenas of ≤ 2 GiB
//!   (the device limit per allocation is < 4 GiB), every sub-allocation is 256-byte aligned.
//! - Before allocating, the caller checks [`Gpu::budget`] (`VK_EXT_memory_budget`).
//! - Commands are recorded once ([`Recorder`]) and may be replayed; optional timestamps after every
//!   dispatch give a per-kernel time breakdown.

pub use ash::vk;
use std::ffi::CStr;
use std::fmt;
use std::marker::PhantomData;

/// SPIR-V of every shader in `kernels/`, one `pub const NAME: &[u8]` each.
pub mod kernels {
    include!(concat!(env!("OUT_DIR"), "/kernels.rs"));
}

mod memory;
pub use memory::*;
mod exec;
pub use exec::ReusableCmd;
mod staging;
pub use staging::*;
mod record;
pub use record::*;

// ---------------------------------------------------------------------------------------------
// Errors

#[derive(Debug)]
pub enum Error {
    /// A Vulkan call failed.
    Vk {
        call: &'static str,
        result: vk::Result,
    },
    /// The Vulkan loader could not be opened.
    Loader(String),
    /// No RX 7900 XTX among the physical devices.
    NoDevice,
    /// The device has no compute-only queue family.
    NoComputeQueue,
    /// No memory type with the wanted properties.
    NoMemoryType(Heap),
    /// An allocation would exceed the heap's budget.
    OutOfBudget { heap: Heap, need: u64, free: u64 },
    /// An arena allocation did not fit.
    ArenaFull { need: u64, left: u64 },
    /// Invalid SPIR-V bytes.
    Shader(String),
    /// Reading the data of an upload failed.
    Io(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Vk { call, result } => write!(f, "{call} failed: {result:?}"),
            Error::Loader(e) => write!(f, "cannot load the Vulkan loader: {e}"),
            Error::NoDevice => write!(f, "no AMD Radeon RX 7900 XTX found"),
            Error::NoComputeQueue => write!(f, "no compute-only queue family"),
            Error::NoMemoryType(h) => write!(f, "no memory type for heap {h:?}"),
            Error::OutOfBudget { heap, need, free } => write!(
                f,
                "heap {heap:?}: need {:.3} GiB, only {:.3} GiB free in the budget",
                gib(*need),
                gib(*free)
            ),
            Error::ArenaFull { need, left } => {
                write!(f, "arena full: need {need} B, {left} B left")
            }
            Error::Shader(e) => write!(f, "bad shader: {e}"),
            Error::Io(e) => write!(f, "io: {e}"),
        }
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

trait VkCtx<T> {
    fn ctx(self, call: &'static str) -> Result<T>;
}
impl<T> VkCtx<T> for std::result::Result<T, vk::Result> {
    fn ctx(self, call: &'static str) -> Result<T> {
        self.map_err(|result| Error::Vk { call, result })
    }
}

pub fn gib(b: u64) -> f64 {
    b as f64 / (1u64 << 30) as f64
}

// ---------------------------------------------------------------------------------------------
// Device

/// Which memory a buffer lives in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Heap {
    /// Device-local, not host visible (the 23 GiB heap). Weights, KV, state, scratch.
    Device,
    /// Device-local and host-visible (1 GiB BAR, no Resizable BAR on this machine). Mapped, coherent.
    Bar,
    /// Host memory (GTT), host-visible, cached, coherent. Staging and read-back.
    Host,
}

impl Heap {
    fn flags(self) -> vk::MemoryPropertyFlags {
        use vk::MemoryPropertyFlags as F;
        match self {
            Heap::Device => F::DEVICE_LOCAL,
            Heap::Bar => F::DEVICE_LOCAL | F::HOST_VISIBLE | F::HOST_COHERENT,
            Heap::Host => F::HOST_VISIBLE | F::HOST_COHERENT | F::HOST_CACHED,
        }
    }
    fn mapped(self) -> bool {
        self != Heap::Device
    }
}

/// Budget of one heap as reported by `VK_EXT_memory_budget` (whole process view of the driver).
#[derive(Clone, Copy, Debug)]
pub struct HeapBudget {
    pub size: u64,
    pub budget: u64,
    pub usage: u64,
}
impl HeapBudget {
    pub fn free(&self) -> u64 {
        self.budget.saturating_sub(self.usage)
    }
}

pub const MAX_PUSH: usize = 256;
const QUERY_COUNT: u32 = 8192;

pub struct Gpu {
    _entry: ash::Entry,
    instance: ash::Instance,
    pub device: ash::Device,
    pdev: vk::PhysicalDevice,
    queue: vk::Queue,
    dma_queue: vk::Queue,
    pub queue_family: u32,
    cmd_pool: vk::CommandPool,
    query_pool: vk::QueryPool,
    layout: vk::PipelineLayout,
    mem_props: vk::PhysicalDeviceMemoryProperties,
    memory_types: [Option<u32>; 3],
    /// Nanoseconds per timestamp tick.
    pub ts_period_ns: f64,
    pub name: String,
    priority: bool,
    /// `/sys/bus/pci/devices/<address>` of this card (from `VK_EXT_pci_bus_info`): the kernel's VRAM
    /// counters, which bound [`Gpu::budget`] for the device heap.
    sysfs: Option<std::path::PathBuf>,
    /// Host time spent in [`Gpu::run`] so far (TODO B4).
    clock: std::cell::Cell<HostClock>,
    /// Bytes held per heap ([`Gpu::held`], TODO B9).
    held: std::cell::Cell<[Held; 3]>,
    _single_thread: PhantomData<*const ()>,
}

/// Host-side time of every [`Gpu::run`] (and so of [`Gpu::once`]) since the device was opened
/// (TODO B4). Cumulative: callers take the difference of two readings.
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct HostClock {
    /// Submissions.
    pub runs: u64,
    /// Fence creation, `vkQueueSubmit` and fence destruction.
    pub submit_s: f64,
    /// Spinning on the fence: the GPU's execution as the host sees it, plus the wake-up.
    pub wait_s: f64,
    /// Reading the timestamps back after a timed or spanned run (profiling only).
    pub stamps_s: f64,
}

impl std::ops::Sub for HostClock {
    type Output = HostClock;
    fn sub(self, o: HostClock) -> HostClock {
        HostClock {
            runs: self.runs - o.runs,
            submit_s: self.submit_s - o.submit_s,
            wait_s: self.wait_s - o.wait_s,
            stamps_s: self.stamps_s - o.stamps_s,
        }
    }
}

impl std::ops::AddAssign for HostClock {
    fn add_assign(&mut self, o: HostClock) {
        self.runs += o.runs;
        self.submit_s += o.submit_s;
        self.wait_s += o.wait_s;
        self.stamps_s += o.stamps_s;
    }
}

impl Gpu {
    /// Opens the RX 7900 XTX with a compute-only queue.
    pub fn new() -> Result<Gpu> {
        unsafe {
            let entry = ash::Entry::load().map_err(|e| Error::Loader(e.to_string()))?;
            let app = vk::ApplicationInfo::default()
                .application_name(c"amd-engine")
                .api_version(vk::API_VERSION_1_3);
            let instance = entry
                .create_instance(
                    &vk::InstanceCreateInfo::default().application_info(&app),
                    None,
                )
                .ctx("vkCreateInstance")?;
            let pdev = instance
                .enumerate_physical_devices()
                .ctx("vkEnumeratePhysicalDevices")?
                .into_iter()
                .find(|&p| {
                    let pr = instance.get_physical_device_properties(p);
                    CStr::from_ptr(pr.device_name.as_ptr())
                        .to_string_lossy()
                        .contains("7900")
                })
                .ok_or(Error::NoDevice)?;
            let props = instance.get_physical_device_properties(pdev);
            let name = CStr::from_ptr(props.device_name.as_ptr())
                .to_string_lossy()
                .into_owned();
            let qf = instance.get_physical_device_queue_family_properties(pdev);
            let queue_family = qf
                .iter()
                .position(|q| {
                    q.queue_flags.contains(vk::QueueFlags::COMPUTE)
                        && !q.queue_flags.contains(vk::QueueFlags::GRAPHICS)
                })
                .ok_or(Error::NoComputeQueue)? as u32;

            let ext_props = instance
                .enumerate_device_extension_properties(pdev)
                .ctx("vkEnumerateDeviceExtensionProperties")?;
            let has = |n: &CStr| {
                ext_props
                    .iter()
                    .any(|e| CStr::from_ptr(e.extension_name.as_ptr()) == n)
            };
            let sysfs = has(c"VK_EXT_pci_bus_info").then(|| {
                let mut pci = vk::PhysicalDevicePCIBusInfoPropertiesEXT::default();
                let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut pci);
                instance.get_physical_device_properties2(pdev, &mut p2);
                std::path::PathBuf::from(format!(
                    "/sys/bus/pci/devices/{:04x}:{:02x}:{:02x}.{:x}",
                    pci.pci_domain, pci.pci_bus, pci.pci_device, pci.pci_function
                ))
            });
            let mut exts = vec![c"VK_EXT_memory_budget".as_ptr()];
            let priority = has(c"VK_EXT_memory_priority");
            if priority {
                exts.push(c"VK_EXT_memory_priority".as_ptr());
            }
            let coop = has(c"VK_KHR_cooperative_matrix");
            if coop {
                exts.push(c"VK_KHR_cooperative_matrix".as_ptr());
            }

            let n_queues = if qf[queue_family as usize].queue_count >= 2 {
                2
            } else {
                1
            };
            let prio = [1.0f32, 0.5f32];
            let qci = [vk::DeviceQueueCreateInfo::default()
                .queue_family_index(queue_family)
                .queue_priorities(&prio[..n_queues])];
            let f10 = vk::PhysicalDeviceFeatures::default()
                .shader_int64(true)
                .shader_int16(true)
                .shader_float64(true);
            let mut f11 = vk::PhysicalDeviceVulkan11Features::default()
                .storage_buffer16_bit_access(true)
                .uniform_and_storage_buffer16_bit_access(true);
            let mut f12 = vk::PhysicalDeviceVulkan12Features::default()
                .buffer_device_address(true)
                .storage_buffer8_bit_access(true)
                .uniform_and_storage_buffer8_bit_access(true)
                .shader_int8(true)
                .shader_float16(true)
                .scalar_block_layout(true)
                .vulkan_memory_model(true)
                .vulkan_memory_model_device_scope(true)
                .host_query_reset(true)
                .timeline_semaphore(true)
                .shader_buffer_int64_atomics(true);
            let mut f13 = vk::PhysicalDeviceVulkan13Features::default()
                .subgroup_size_control(true)
                .compute_full_subgroups(true)
                .shader_integer_dot_product(true)
                .synchronization2(true)
                .maintenance4(true);
            let mut fprio =
                vk::PhysicalDeviceMemoryPriorityFeaturesEXT::default().memory_priority(true);
            let mut fcm =
                vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default().cooperative_matrix(true);
            let mut dci = vk::DeviceCreateInfo::default()
                .queue_create_infos(&qci)
                .enabled_extension_names(&exts)
                .enabled_features(&f10)
                .push_next(&mut f11)
                .push_next(&mut f12)
                .push_next(&mut f13);
            if priority {
                dci = dci.push_next(&mut fprio);
            }
            if coop {
                dci = dci.push_next(&mut fcm);
            }
            let device = instance
                .create_device(pdev, &dci, None)
                .ctx("vkCreateDevice")?;
            let queue = device.get_device_queue(queue_family, 0);
            let dma_queue = if qf[queue_family as usize].queue_count >= 2 {
                device.get_device_queue(queue_family, 1)
            } else {
                queue
            };
            let cmd_pool = device
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .queue_family_index(queue_family)
                        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                    None,
                )
                .ctx("vkCreateCommandPool")?;
            let query_pool = device
                .create_query_pool(
                    &vk::QueryPoolCreateInfo::default()
                        .query_type(vk::QueryType::TIMESTAMP)
                        .query_count(QUERY_COUNT),
                    None,
                )
                .ctx("vkCreateQueryPool")?;
            let pcr = [vk::PushConstantRange {
                stage_flags: vk::ShaderStageFlags::COMPUTE,
                offset: 0,
                size: MAX_PUSH as u32,
            }];
            let layout = device
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&pcr),
                    None,
                )
                .ctx("vkCreatePipelineLayout")?;
            let mem_props = instance.get_physical_device_memory_properties(pdev);
            let find = |h: Heap| {
                (0..mem_props.memory_type_count).find(|&i| {
                    mem_props.memory_types[i as usize]
                        .property_flags
                        .contains(h.flags())
                })
            };
            let memory_types = [find(Heap::Device), find(Heap::Bar), find(Heap::Host)];
            Ok(Gpu {
                _entry: entry,
                instance,
                device,
                pdev,
                queue,
                dma_queue,
                queue_family,
                cmd_pool,
                query_pool,
                layout,
                mem_props,
                memory_types,
                ts_period_ns: props.limits.timestamp_period as f64,
                name,
                priority,
                sysfs,
                clock: Default::default(),
                held: Default::default(),
                _single_thread: PhantomData,
            })
        }
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_pipeline_layout(self.layout, None);
            self.device.destroy_query_pool(self.query_pool, None);
            self.device.destroy_command_pool(self.cmd_pool, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}
