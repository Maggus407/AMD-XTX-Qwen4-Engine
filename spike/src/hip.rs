//! Minimal HIP runtime FFI through libloading (spike only).
#![allow(non_camel_case_types, clippy::missing_safety_doc)]
use libloading::{Library, Symbol};
use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::ptr::null_mut;

pub type Err = c_int;
pub type Ptr = *mut c_void;

macro_rules! api {
    ($($name:ident : fn($($a:ty),*) ;)*) => {
        #[allow(non_snake_case)]
        pub struct Api { _lib: Library, $(pub $name: unsafe extern "C" fn($($a),*) -> Err,)* }
        impl Api {
            pub fn load() -> Api {
                unsafe {
                    let lib = Library::new("/opt/rocm/lib/libamdhip64.so").expect("libamdhip64");
                    $(let $name = *{ let s: Symbol<unsafe extern "C" fn($($a),*) -> Err> =
                        lib.get(concat!(stringify!($name), "\0").as_bytes()).expect(stringify!($name)); s };)*
                    Api { _lib: lib, $($name,)* }
                }
            }
        }
    };
}

api! {
    hipInit: fn(c_uint);
    hipSetDevice: fn(c_int);
    hipSetDeviceFlags: fn(c_uint);
    hipGetDeviceCount: fn(*mut c_int);
    hipDeviceGetName: fn(*mut c_char, c_int, c_int);
    hipMalloc: fn(*mut Ptr, usize);
    hipFree: fn(Ptr);
    hipHostMalloc: fn(*mut Ptr, usize, c_uint);
    hipHostFree: fn(Ptr);
    hipMemcpy: fn(Ptr, *const c_void, usize, c_int);
    hipMemcpyAsync: fn(Ptr, *const c_void, usize, c_int, Ptr);
    hipMemsetAsync: fn(Ptr, c_int, usize, Ptr);
    hipModuleLoadData: fn(*mut Ptr, *const c_void);
    hipModuleGetFunction: fn(*mut Ptr, Ptr, *const c_char);
    hipModuleLaunchKernel: fn(Ptr, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, Ptr, *mut *mut c_void, *mut *mut c_void);
    hipModuleLaunchCooperativeKernel: fn(Ptr, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, Ptr, *mut *mut c_void);
    hipStreamCreateWithFlags: fn(*mut Ptr, c_uint);
    hipStreamSynchronize: fn(Ptr);
    hipDeviceSynchronize: fn();
    hipEventCreateWithFlags: fn(*mut Ptr, c_uint);
    hipEventRecord: fn(Ptr, Ptr);
    hipEventSynchronize: fn(Ptr);
    hipEventElapsedTime: fn(*mut f32, Ptr, Ptr);
    hipStreamBeginCapture: fn(Ptr, c_int);
    hipStreamEndCapture: fn(Ptr, *mut Ptr);
    hipGraphInstantiate: fn(*mut Ptr, Ptr, *mut Ptr, *mut c_char, usize);
    hipGraphLaunch: fn(Ptr, Ptr);
}

pub const H2D: c_int = 1;
pub const D2H: c_int = 2;

pub struct Hip {
    pub a: Api,
    pub stream: Ptr,
}

pub fn ck(e: Err, what: &str) {
    if e != 0 {
        panic!("HIP error {e} in {what}");
    }
}

impl Hip {
    pub fn new() -> Hip {
        let a = Api::load();
        unsafe {
            ck((a.hipInit)(0), "init");
            let mut n = 0;
            ck((a.hipGetDeviceCount)(&mut n), "count");
            let mut dev = -1;
            for i in 0..n {
                let mut name = [0 as c_char; 256];
                ck((a.hipDeviceGetName)(name.as_mut_ptr(), 256, i), "name");
                let s = CStr::from_ptr(name.as_ptr()).to_string_lossy();
                if s.contains("7900 XTX") && dev < 0 {
                    dev = i;
                }
                eprintln!("hip device {i}: {s}");
            }
            assert!(dev >= 0, "no 7900 XTX");
            ck((a.hipSetDevice)(dev), "setdev");
            ck((a.hipSetDeviceFlags)(1), "flags spin"); // hipDeviceScheduleSpin
            let mut s = null_mut();
            ck((a.hipStreamCreateWithFlags)(&mut s, 1), "stream");
            Hip { a, stream: s }
        }
    }
    pub fn malloc(&self, n: usize) -> Ptr {
        let mut p = null_mut();
        unsafe { ck((self.a.hipMalloc)(&mut p, n), "malloc") };
        p
    }
    pub fn host_malloc(&self, n: usize) -> Ptr {
        let mut p = null_mut();
        unsafe { ck((self.a.hipHostMalloc)(&mut p, n, 0), "hostmalloc") };
        p
    }
    pub fn h2d<T>(&self, d: Ptr, h: &[T]) {
        unsafe { ck((self.a.hipMemcpy)(d, h.as_ptr() as _, std::mem::size_of_val(h), H2D), "h2d") };
    }
    pub fn d2h<T>(&self, h: &mut [T], d: Ptr) {
        unsafe { ck((self.a.hipMemcpy)(h.as_mut_ptr() as _, d, std::mem::size_of_val(h), D2H), "d2h") };
    }
    pub fn module(&self, bytes: &[u8]) -> Ptr {
        let mut m = null_mut();
        unsafe { ck((self.a.hipModuleLoadData)(&mut m, bytes.as_ptr() as _), "modload") };
        m
    }
    pub fn func(&self, m: Ptr, name: &str) -> Ptr {
        let mut f = null_mut();
        let c = CString::new(name).unwrap();
        unsafe { ck((self.a.hipModuleGetFunction)(&mut f, m, c.as_ptr()), name) };
        f
    }
    /// Launch with kernel args packed as a byte buffer (HIP_LAUNCH_PARAM_BUFFER_POINTER style is avoided;
    /// we pass an array of pointers to each argument).
    #[inline]
    pub fn launch(&self, f: Ptr, grid: u32, block: u32, args: &mut [*mut c_void]) {
        unsafe {
            ck((self.a.hipModuleLaunchKernel)(f, grid, 1, 1, block, 1, 1, 0, self.stream, args.as_mut_ptr(), null_mut()), "launch")
        };
    }
    pub fn sync(&self) {
        unsafe { ck((self.a.hipStreamSynchronize)(self.stream), "sync") };
    }
    pub fn event(&self) -> Ptr {
        let mut e = null_mut();
        unsafe { ck((self.a.hipEventCreateWithFlags)(&mut e, 0), "event") };
        e
    }
    pub fn record(&self, e: Ptr) {
        unsafe { ck((self.a.hipEventRecord)(e, self.stream), "record") };
    }
    pub fn elapsed_ms(&self, a: Ptr, b: Ptr) -> f64 {
        let mut ms = 0f32;
        unsafe {
            ck((self.a.hipEventSynchronize)(b), "evsync");
            ck((self.a.hipEventElapsedTime)(&mut ms, a, b), "elapsed");
        }
        ms as f64
    }
}

/// Helper: a pointer to an argument value, for the kernelParams array.
#[macro_export]
macro_rules! kargs {
    ($($v:expr),* $(,)?) => { [$( &$v as *const _ as *mut std::ffi::c_void ),*] };
}
