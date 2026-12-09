//! Which physical device the engine opens.

use crate::{Error, Result, VkCtx};
use ash::vk;
use std::ffi::CStr;

/// RADV family tags of the RDNA3 desktop chips (LLVM names gfx1100, gfx1101, gfx1102): RX 7900,
/// RX 7800 / 7700 and RX 7600 series and their Pro siblings. Only Navi31 as the RX 7900 XTX has
/// ever run this code.
const RDNA3_FAMILIES: [&str; 3] = ["(RADV NAVI31)", "(RADV NAVI32)", "(RADV NAVI33)"];

/// RADV names a device "<marketing name> (RADV <FAMILY>)". Any RDNA3 desktop chip is accepted; with
/// several in the machine the one with the largest device-local heap wins.
///
/// # Safety
/// `instance` must be a live instance.
pub(crate) unsafe fn rdna3(instance: &ash::Instance) -> Result<vk::PhysicalDevice> {
    unsafe {
        instance
            .enumerate_physical_devices()
            .ctx("vkEnumeratePhysicalDevices")?
            .into_iter()
            .filter(|&p| {
                let pr = instance.get_physical_device_properties(p);
                let name = CStr::from_ptr(pr.device_name.as_ptr()).to_string_lossy();
                pr.vendor_id == 0x1002 && RDNA3_FAMILIES.iter().any(|f| name.contains(f))
            })
            .max_by_key(|&p| {
                let mp = instance.get_physical_device_memory_properties(p);
                mp.memory_heaps[..mp.memory_heap_count as usize]
                    .iter()
                    .filter(|h| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
                    .map(|h| h.size)
                    .max()
                    .unwrap_or(0)
            })
            .ok_or(Error::NoDevice)
    }
}
