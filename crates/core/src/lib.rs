//! Arani's shared engine core: what more than one model's engine uses. The traits a model, its
//! sequence state and its drafter implement (model.rs) and the speculative loop over them
//! (spec.rs); MLX's 4-bit matmul kernels (mlx.rs, vendored) and their port to half group
//! parameters (qmv16.rs), the small-batch 4-bit matmuls (smallbatch.rs), attention over a
//! ring-buffer KV cache (attention.rs), safetensors read through mmap (checkpoint.rs), and the KV
//! cache's storage type. Each kernel source string here is compiled as it is: a new
//! instantiation goes into a new string.

pub mod attention;
pub mod checkpoint;
pub mod mlx;
pub mod model;
pub mod qmv16;
pub mod smallbatch;
pub mod spec;

pub use model::{DraftState, Drafter, Model, SeqState, StateDump, Tap};

/// The index of the largest value, the first of equals.
pub fn argmax(x: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &v) in x.iter().enumerate() {
        if v > x[best] {
            best = i;
        }
    }
    best as u32
}

/// How the KV cache stores keys and values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvType {
    F32,
    BF16,
}

impl KvType {
    pub fn size(self) -> usize {
        match self {
            KvType::F32 => 4,
            KvType::BF16 => 2,
        }
    }
    pub fn index(self) -> usize {
        self as usize
    }
    pub fn msl(self) -> &'static str {
        match self {
            KvType::F32 => "float",
            KvType::BF16 => "bfloat",
        }
    }
}
