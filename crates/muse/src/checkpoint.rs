//! Reading safetensors shards through mmap: the format is an 8-byte header length, a JSON header
//! (dtype, shape, byte range per tensor), then the raw bytes.
//!
//! [`Checkpoint::buffer`] hands a tensor to the GPU without copying it: each shard is wrapped in
//! one Metal buffer over its mapping, and a tensor is a view at its offset. The weights then stay
//! file-backed pages, which the system can drop under memory pressure and read again, rather than
//! process memory it would have to swap; they don't count in the process's footprint.

use std::collections::HashMap;
use std::fs::File;
use std::path::Path;
use std::sync::{Arc, OnceLock};

use anyhow::{anyhow, bail, Context, Result};
use memmap2::Mmap;
use mtl::{Buffer, Gpu, Mapped, Pod};
use serde_json::Value;

/// Kernels read weights at most 8 bytes at a time (4-bit codes as uint, scales as half, the
/// drafter's bf16 weights as bfloat4), so a view needs this alignment, which safetensors gives.
/// (Float32 weights read as float4 need 16: Checkpoint::buffer_aligned.)
pub const VIEW_ALIGN: usize = 8;

pub struct Tensor<'a> {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub bytes: &'a [u8],
}

pub struct Checkpoint {
    maps: Vec<Arc<Mmap>>,
    /// each shard wrapped for the GPU, made on first use (None: it can't be, so tensors are copied)
    mapped: Vec<OnceLock<Option<Mapped>>>,
    /// text-model name ("model.layers.0...", "lm_head...") -> (shard, dtype, shape, start, end)
    index: HashMap<String, (usize, String, Vec<usize>, usize, usize)>,
}

/// Checkpoint names -> the text decoder's names; None for the vision tower and projector.
fn rename(key: &str) -> Option<String> {
    if let Some(rest) = key.strip_prefix("model.language_model.") {
        return Some(format!("model.{rest}"));
    }
    key.starts_with("lm_head.").then(|| key.to_string())
}

impl Checkpoint {
    /// Opens the shards that hold text weights (all of model.safetensors for a single file).
    pub fn open(dir: &Path) -> Result<Self> {
        let shards: Vec<String> = match std::fs::read_to_string(dir.join("model.safetensors.index.json")) {
            Ok(s) => {
                let v: Value = serde_json::from_str(&s)?;
                let map = v["weight_map"].as_object().ok_or_else(|| anyhow!("index has no weight_map"))?;
                let mut files: Vec<String> = map
                    .iter()
                    .filter(|(k, _)| rename(k).is_some())
                    .filter_map(|(_, f)| f.as_str().map(String::from))
                    .collect();
                files.sort();
                files.dedup();
                files
            }
            Err(_) => vec!["model.safetensors".into()],
        };
        let (mut maps, mut index) = (vec![], HashMap::new());
        for (i, name) in shards.iter().enumerate() {
            let file = File::open(dir.join(name)).with_context(|| format!("opening {name}"))?;
            let map = unsafe { Mmap::map(&file)? };
            let n = u64::from_le_bytes(map[..8].try_into()?) as usize;
            let header: Value = serde_json::from_slice(&map[8..8 + n])?;
            for (key, info) in header.as_object().ok_or_else(|| anyhow!("{name}: bad header"))? {
                let Some(new) = rename(key) else { continue };
                let off = info["data_offsets"].as_array().ok_or_else(|| anyhow!("{key}: no offsets"))?;
                let (a, b) = (off[0].as_u64().unwrap() as usize, off[1].as_u64().unwrap() as usize);
                let shape = info["shape"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
                index.insert(new, (i, info["dtype"].as_str().unwrap_or("").to_string(), shape, 8 + n + a, 8 + n + b));
            }
            maps.push(Arc::new(map));
        }
        let mapped = maps.iter().map(|_| OnceLock::new()).collect();
        Ok(Self { maps, mapped, index })
    }

    /// One safetensors file, every tensor under its own name.
    pub fn open_file(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        let map = unsafe { Mmap::map(&file)? };
        let n = u64::from_le_bytes(map[..8].try_into()?) as usize;
        let header: Value = serde_json::from_slice(&map[8..8 + n])?;
        let mut index = HashMap::new();
        for (key, info) in header.as_object().ok_or_else(|| anyhow!("bad header"))? {
            let Some(off) = info.get("data_offsets").and_then(Value::as_array) else { continue };
            let (a, b) = (off[0].as_u64().unwrap() as usize, off[1].as_u64().unwrap() as usize);
            let shape = info["shape"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
            index.insert(key.clone(), (0, info["dtype"].as_str().unwrap_or("").to_string(), shape, 8 + n + a, 8 + n + b));
        }
        Ok(Self { maps: vec![Arc::new(map)], mapped: vec![OnceLock::new()], index })
    }

    pub fn get(&self, name: &str) -> Result<Tensor<'_>> {
        let (i, dtype, shape, a, b) = self.index.get(name).ok_or_else(|| anyhow!("checkpoint has no {name}"))?;
        Ok(Tensor { dtype: dtype.clone(), shape: shape.clone(), bytes: &self.maps[*i][*a..*b] })
    }

    /// A tensor's raw bytes as a GPU buffer of T: a read-only view of the mapped file when its
    /// offset is aligned to VIEW_ALIGN (always, in the checkpoints seen so far), else a copy.
    pub fn buffer<T: Pod>(&self, gpu: &Gpu, name: &str) -> Result<Buffer<T>> {
        self.buffer_aligned(gpu, name, VIEW_ALIGN)
    }

    /// buffer, for kernels that need the tensor aligned to `align` bytes.
    pub fn buffer_aligned<T: Pod>(&self, gpu: &Gpu, name: &str, align: usize) -> Result<Buffer<T>> {
        let (i, _, _, a, b) = self.index.get(name).ok_or_else(|| anyhow!("checkpoint has no {name}"))?;
        let (i, a, b) = (*i, *a, *b);
        let size = std::mem::size_of::<T>();
        if (b - a) % size != 0 {
            bail!("{name}: {} bytes aren't a whole number of {size}-byte elements", b - a);
        }
        let align = align.max(std::mem::align_of::<T>());
        if a % align == 0 {
            let map = &self.maps[i];
            let owner: Arc<dyn std::any::Any + Send + Sync> = map.clone();
            // safe: the mapping is read-only, readable to the end of its last page, and lives as
            // long as any view holds `owner`
            if let Some(m) = self.mapped[i].get_or_init(|| unsafe { gpu.map(&map[..], owner) }) {
                return Ok(m.view(a, (b - a) / size));
            }
        }
        let mut copy = gpu.zeros::<T>((b - a) / size);
        bytemuck::cast_slice_mut::<T, u8>(copy.as_mut_slice()).copy_from_slice(&self.maps[i][a..b]);
        Ok(copy)
    }

    /// A 1-D float tensor (BF16, F16 or F32) as f32.
    pub fn f32s(&self, name: &str) -> Result<Vec<f32>> {
        let t = self.get(name)?;
        Ok(match t.dtype.as_str() {
            "F32" => t.bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
            "BF16" => t.bytes.chunks_exact(2).map(|c| half::bf16::from_le_bytes([c[0], c[1]]).to_f32()).collect(),
            "F16" => t.bytes.chunks_exact(2).map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32()).collect(),
            d => bail!("{name}: expected a float tensor, got {d}"),
        })
    }

    /// An integer tensor (I32 or I64) as i64.
    pub fn ints(&self, name: &str) -> Result<Vec<i64>> {
        let t = self.get(name)?;
        Ok(match t.dtype.as_str() {
            "I32" => t.bytes.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as i64).collect(),
            "I64" => t.bytes.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect(),
            d => bail!("{name}: expected an integer tensor, got {d}"),
        })
    }

    pub fn names(&self) -> impl Iterator<Item = &String> {
        self.index.keys()
    }
}
