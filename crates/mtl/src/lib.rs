//! A thin Metal compute runtime: what an inference engine needs from the GPU and nothing more.
//!
//! - [`Gpu`]: the device, one command queue, and a cache of compiled kernels.
//! - [`Buffer`]: a typed `MTLBuffer` in shared storage. Apple GPUs share memory with the CPU, so the
//!   CPU reads and writes it in place; no uploads or downloads.
//! - [`Mapped`]: memory the GPU reads in place without owning it, such as a mapped weights file,
//!   with read-only [`Buffer`] views into it.
//! - Kernels are Metal Shading Language source compiled at run time (no Xcode needed), specialized
//!   with `#define`s (dtype, head counts, tile sizes), and cached by (source, function, defines).
//! - [`Batch`]: one command buffer and one compute encoder. A forward pass encodes all its kernels
//!   into one batch and commits once, so the CPU cost per kernel is just its encoding.

use std::any::Any;
use std::collections::HashMap;
use std::ffi::c_void;
use std::marker::PhantomData;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex};

use anyhow::{anyhow, Result};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue, MTLCompileOptions, MTLComputeCommandEncoder,
    MTLComputePipelineState, MTLCreateSystemDefaultDevice, MTLDevice, MTLLibrary, MTLResourceOptions, MTLSize,
};

pub use bytemuck::Pod;
pub use half::{bf16, f16};

type Device = ProtocolObject<dyn MTLDevice>;
type Queue = ProtocolObject<dyn MTLCommandQueue>;
type RawBuffer = ProtocolObject<dyn MTLBuffer>;
type Pso = ProtocolObject<dyn MTLComputePipelineState>;
type Library = ProtocolObject<dyn MTLLibrary>;

/// A compiled kernel.
#[derive(Clone)]
pub struct Pipeline {
    pso: Retained<Pso>,
    pub name: String,
}

impl Pipeline {
    pub fn max_threads(&self) -> usize {
        self.pso.maxTotalThreadsPerThreadgroup()
    }
    pub fn simd_width(&self) -> usize {
        self.pso.threadExecutionWidth()
    }
}

pub struct Gpu {
    device: Retained<Device>,
    queue: Retained<Queue>,
    pipelines: Mutex<HashMap<String, Pipeline>>,
    /// compiled sources, so several kernels of one source compile it once
    libraries: Mutex<HashMap<String, Retained<Library>>>,
}

// Metal devices, queues and pipeline states are thread-safe.
unsafe impl Send for Gpu {}
unsafe impl Sync for Gpu {}

impl Gpu {
    pub fn new() -> Result<Self> {
        let device = MTLCreateSystemDefaultDevice().ok_or_else(|| anyhow!("no Metal device"))?;
        let queue = device.newCommandQueue().ok_or_else(|| anyhow!("no command queue"))?;
        Ok(Self { device, queue, pipelines: Mutex::new(HashMap::new()), libraries: Mutex::new(HashMap::new()) })
    }

    pub fn name(&self) -> String {
        self.device.name().to_string()
    }

    /// Bytes the GPU should keep resident at once (Metal's recommended working set).
    pub fn working_set_bytes(&self) -> u64 {
        self.device.recommendedMaxWorkingSetSize()
    }

    /// Wraps `bytes` for the GPU without copying them, or None if it can't: they must start on a
    /// page (as a mapped file does) and fit in one Metal buffer.
    ///
    /// # Safety
    /// The memory from `bytes` to the end of its last page must stay readable and unchanged while
    /// `owner` lives (a mapped file is readable to the end of its last page).
    pub unsafe fn map(&self, bytes: &[u8], owner: Arc<dyn Any + Send + Sync>) -> Option<Mapped> {
        let ptr = bytes.as_ptr();
        let len = bytes.len().div_ceil(PAGE) * PAGE;
        if (ptr as usize) % PAGE != 0 || len == 0 || len > self.device.maxBufferLength() {
            return None;
        }
        let raw = unsafe {
            self.device.newBufferWithBytesNoCopy_length_options_deallocator(
                NonNull::new(ptr as *mut c_void)?,
                len,
                MTLResourceOptions::StorageModeShared,
                None,
            )
        }?;
        Some(Mapped { raw, len: bytes.len(), owner })
    }

    /// A buffer holding a copy of `data`.
    pub fn buffer<T: Pod>(&self, data: &[T]) -> Buffer<T> {
        let mut b = self.zeros::<T>(data.len());
        b.as_mut_slice().copy_from_slice(data);
        b
    }

    /// A zero-filled buffer of `len` elements (at least one byte is allocated).
    pub fn zeros<T: Pod>(&self, len: usize) -> Buffer<T> {
        let bytes = (len * std::mem::size_of::<T>()).max(1);
        let raw = self
            .device
            .newBufferWithLength_options(bytes, MTLResourceOptions::StorageModeShared)
            .expect("Metal buffer allocation failed");
        let mut b = Buffer { raw, offset: 0, len, owner: None, _t: PhantomData };
        b.as_mut_slice().fill(T::zeroed());
        b
    }

    /// Compile `function` from MSL `source`, with `#define NAME VALUE` lines prepended. Cached.
    pub fn pipeline(&self, source: &str, function: &str, defines: &[(&str, String)]) -> Result<Pipeline> {
        let prelude: String = defines.iter().map(|(k, v)| format!("#define {k} {v}\n")).collect();
        let key = format!("{function}\u{0}{prelude}\u{0}{:x}", fxhash(source));
        if let Some(p) = self.pipelines.lock().unwrap().get(&key) {
            return Ok(p.clone());
        }
        let lib_key = format!("{prelude}\u{0}{:x}", fxhash(source));
        let cached = self.libraries.lock().unwrap().get(&lib_key).cloned();
        let lib = match cached {
            Some(l) => l,
            None => {
                let full = format!("#include <metal_stdlib>\nusing namespace metal;\n{prelude}{source}");
                let options = MTLCompileOptions::new();
                let l = self
                    .device
                    .newLibraryWithSource_options_error(&NSString::from_str(&full), Some(&options))
                    .map_err(|e| anyhow!("compiling {function}: {}", e.localizedDescription()))?;
                self.libraries.lock().unwrap().insert(lib_key, l.clone());
                l
            }
        };
        let func = lib
            .newFunctionWithName(&NSString::from_str(function))
            .ok_or_else(|| anyhow!("no kernel named {function}"))?;
        let pso = self
            .device
            .newComputePipelineStateWithFunction_error(&func)
            .map_err(|e| anyhow!("pipeline {function}: {}", e.localizedDescription()))?;
        let p = Pipeline { pso, name: function.to_string() };
        self.pipelines.lock().unwrap().insert(key, p.clone());
        Ok(p)
    }

    /// Start encoding a batch of kernels.
    pub fn batch(&self) -> Batch {
        let cmd = self.queue.commandBuffer().expect("no command buffer");
        let enc = cmd.computeCommandEncoder().expect("no compute encoder");
        Batch { cmd, enc, dispatches: 0 }
    }
}

fn fxhash(s: &str) -> u64 {
    s.bytes().fold(0xcbf29ce484222325u64, |h, b| (h ^ b as u64).wrapping_mul(0x100000001b3))
}

/// Apple silicon's page size: what memory wrapped without a copy must be aligned to.
const PAGE: usize = 16384;

/// Memory the GPU reads in place without owning it (Gpu::map), kept alive by `owner`.
pub struct Mapped {
    raw: Retained<RawBuffer>,
    len: usize,
    owner: Arc<dyn Any + Send + Sync>,
}

unsafe impl Send for Mapped {}
unsafe impl Sync for Mapped {}

impl Mapped {
    /// `len` elements of T from byte `offset` on, read-only. Panics if they don't fit or `offset`
    /// isn't aligned for T.
    pub fn view<T: Pod>(&self, offset: usize, len: usize) -> Buffer<T> {
        assert!(offset + len * std::mem::size_of::<T>() <= self.len, "a view past the end of a mapped buffer");
        assert!(offset % std::mem::align_of::<T>() == 0, "a misaligned view of a mapped buffer");
        Buffer { raw: self.raw.clone(), offset, len, owner: Some(self.owner.clone()), _t: PhantomData }
    }
}

/// A typed buffer in shared memory: its own, or a read-only view of a [`Mapped`] one.
pub struct Buffer<T> {
    raw: Retained<RawBuffer>,
    /// bytes into `raw` (views)
    offset: usize,
    len: usize,
    /// for a view: what keeps the memory alive; the view is never written
    owner: Option<Arc<dyn Any + Send + Sync>>,
    _t: PhantomData<T>,
}

unsafe impl<T: Send> Send for Buffer<T> {}
unsafe impl<T: Sync> Sync for Buffer<T> {}

impl<T: Pod> Buffer<T> {
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn bytes(&self) -> usize {
        self.len * std::mem::size_of::<T>()
    }
    /// Whether this is a view of memory it doesn't own (a mapped file), not a copy.
    pub fn is_mapped(&self) -> bool {
        self.owner.is_some()
    }
    /// The contents. Only valid when no batch that writes this buffer is in flight.
    pub fn as_slice(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.raw.contents().as_ptr().add(self.offset) as *const T, self.len) }
    }
    /// Panics for a view: mapped memory is read-only.
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        assert!(self.owner.is_none(), "a mapped buffer is read-only");
        unsafe { std::slice::from_raw_parts_mut(self.raw.contents().as_ptr().add(self.offset) as *mut T, self.len) }
    }
    pub fn to_vec(&self) -> Vec<T> {
        self.as_slice().to_vec()
    }
    /// This buffer as a kernel argument.
    pub fn arg(&self) -> Arg<'_> {
        Arg::Buf(&self.raw, self.offset)
    }
    /// From element `offset` on.
    pub fn arg_at(&self, offset: usize) -> Arg<'_> {
        Arg::Buf(&self.raw, self.offset + offset * std::mem::size_of::<T>())
    }
}

/// A kernel argument: a buffer (with a byte offset) or a small constant copied into the command.
#[derive(Clone)]
pub enum Arg<'a> {
    Buf(&'a RawBuffer, usize),
    Bytes(Vec<u8>),
}

impl Arg<'_> {
    pub fn u32(v: u32) -> Self {
        Arg::Bytes(v.to_le_bytes().to_vec())
    }
    pub fn i32(v: i32) -> Self {
        Arg::Bytes(v.to_le_bytes().to_vec())
    }
    pub fn f32(v: f32) -> Self {
        Arg::Bytes(v.to_le_bytes().to_vec())
    }
    pub fn pod<T: Pod>(v: &[T]) -> Self {
        Arg::Bytes(bytemuck::cast_slice(v).to_vec())
    }
}

/// Kernels encoded into one command buffer, run in order.
pub struct Batch {
    cmd: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    enc: Retained<ProtocolObject<dyn objc2_metal::MTLComputeCommandEncoder>>,
    pub dispatches: usize,
}

fn size(s: [usize; 3]) -> MTLSize {
    MTLSize { width: s[0], height: s[1], depth: s[2] }
}

impl Batch {
    fn bind(&mut self, p: &Pipeline, args: &[Arg]) {
        self.enc.setComputePipelineState(&p.pso);
        for (i, a) in args.iter().enumerate() {
            unsafe {
                match a {
                    Arg::Buf(b, off) => self.enc.setBuffer_offset_atIndex(Some(b), *off, i),
                    Arg::Bytes(v) => self.enc.setBytes_length_atIndex(
                        NonNull::new(v.as_ptr() as *mut c_void).unwrap(),
                        v.len(),
                        i,
                    ),
                }
            }
        }
        self.dispatches += 1;
    }

    /// `groups` threadgroups of `threads` threads each.
    pub fn groups(&mut self, p: &Pipeline, args: &[Arg], groups: [usize; 3], threads: [usize; 3]) {
        self.bind(p, args);
        self.enc.dispatchThreadgroups_threadsPerThreadgroup(size(groups), size(threads));
    }

    /// `grid` threads in total, in threadgroups of `threads` (the last ones may be partial).
    pub fn threads(&mut self, p: &Pipeline, args: &[Arg], grid: [usize; 3], threads: [usize; 3]) {
        self.bind(p, args);
        self.enc.dispatchThreads_threadsPerThreadgroup(size(grid), size(threads));
    }

    /// Run everything encoded and wait. Returns the GPU's own time for the batch, in seconds.
    pub fn run(self) -> Result<f64> {
        self.enc.endEncoding();
        self.cmd.commit();
        self.cmd.waitUntilCompleted();
        if let Some(e) = self.cmd.error() {
            return Err(anyhow!("GPU error: {}", e.localizedDescription()));
        }
        Ok(self.cmd.GPUEndTime() - self.cmd.GPUStartTime())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Page-aligned memory standing in for a mapped file.
    struct Pages(*mut u8, std::alloc::Layout);
    unsafe impl Send for Pages {}
    unsafe impl Sync for Pages {}
    impl Drop for Pages {
        fn drop(&mut self) {
            unsafe { std::alloc::dealloc(self.0, self.1) }
        }
    }

    #[test]
    fn views_read_from_their_offset_on_the_gpu_and_the_cpu() {
        let gpu = Gpu::new().unwrap();
        let n = 3000; // floats: not a whole number of pages
        let layout = std::alloc::Layout::from_size_align(n * 4, PAGE).unwrap();
        let pages = unsafe { Pages(std::alloc::alloc(layout), layout) };
        let data = unsafe { std::slice::from_raw_parts_mut(pages.0 as *mut f32, n) };
        data.iter_mut().enumerate().for_each(|(i, x)| *x = i as f32);
        let bytes = unsafe { std::slice::from_raw_parts(pages.0, n * 4) };
        let owner: Arc<dyn Any + Send + Sync> = Arc::new(pages);
        let m = unsafe { gpu.map(bytes, owner) }.expect("page-aligned memory wraps");
        let v = m.view::<f32>(64, 100); // floats 16 .. 116
        assert!(v.is_mapped());
        assert_eq!(v.as_slice()[0], 16.0);
        let src = "kernel void copy(device const float* a [[buffer(0)]], device float* b [[buffer(1)]], uint i [[thread_position_in_grid]]) { b[i] = a[i]; }";
        let p = gpu.pipeline(src, "copy", &[]).unwrap();
        let out = gpu.zeros::<f32>(8);
        for (arg, first) in [(v.arg(), 16.0), (v.arg_at(5), 21.0)] {
            let mut b = gpu.batch();
            b.threads(&p, &[arg, out.arg()], [8, 1, 1], [8, 1, 1]);
            b.run().unwrap();
            assert_eq!(out.to_vec(), (0..8).map(|i| first + i as f32).collect::<Vec<_>>());
        }
        assert!(unsafe { gpu.map(&bytes[4..], Arc::new(())) }.is_none(), "not on a page: no view");
    }

    #[test]
    #[should_panic(expected = "read-only")]
    fn views_cannot_be_written() {
        let gpu = Gpu::new().unwrap();
        let layout = std::alloc::Layout::from_size_align(PAGE, PAGE).unwrap();
        let pages = unsafe { Pages(std::alloc::alloc_zeroed(layout), layout) };
        let bytes = unsafe { std::slice::from_raw_parts(pages.0, PAGE) };
        let m = unsafe { gpu.map(bytes, Arc::new(pages)) }.unwrap();
        m.view::<f32>(0, 4).as_mut_slice()[0] = 1.0;
    }
}
