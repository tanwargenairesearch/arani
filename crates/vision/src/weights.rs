//! The vision weights of checkpoint shard 4, kept as stored and dequantized row by row with
//! packed_quant_config.json's vision_encoder formulas (mirrored from
//! scripts/make_vision_fixture.py's dequant_int4 / dequant_int8):
//!
//! - int4_affine (q_proj, k_proj, attn.proj, fc1): byte j of a row holds column 2j in its low
//!   nibble and column 2j + 1 in its high nibble; w = bf16(code * scale + min), float32 math, one
//!   f16 scale and min per 32 columns;
//! - int8_symmetric (v_proj, fc2): w = bf16(int8 * scale), int8 read signed;
//! - everything else (patch embedder, position table, norms, biases, adapter, projection) is bf16.
//!
//! q_proj and k_proj rows (and their scales, mins and biases) are stored in half-split order,
//! which is what rotate_half RoPE expects: they are used as stored.

use anyhow::{bail, Result};
use muse::checkpoint::Checkpoint;

use crate::ops::{bf16_round, layer_norm, matmul, par_rows, threads, Act};
use crate::{ADAPTER, GROUP, HIDDEN, LAYERS, LN_EPS, MERGED, MLP, PATCH_DIM, POS_SIDE, TEXT_HIDDEN};

/// A weight matrix [n, k] as the checkpoint stores it.
pub enum Weight {
    /// bfloat16 bits
    Bf16(Vec<u16>),
    /// codes packed two per byte [n, k / 2]; scale and min [n, k / 32] (f16 in the file, exact here)
    Int4 { packed: Vec<u8>, scale: Vec<f32>, min: Vec<f32> },
    /// [n, k] signed; scale [n, k / 32]
    Int8 { q: Vec<i8>, scale: Vec<f32> },
}

/// nn.Linear: y = x . W^T + b, W [n = out, k = in].
pub struct Linear {
    pub n: usize,
    pub k: usize,
    pub weight: Weight,
    pub bias: Option<Vec<f32>>,
}

impl Linear {
    /// Row r of W as float32: the bfloat16 values the reference loads.
    pub fn dequant_row(&self, r: usize, out: &mut [f32]) {
        let k = self.k;
        assert!(r < self.n && out.len() == k, "row {r} of a {} x {k} weight", self.n);
        let groups = k / GROUP;
        match &self.weight {
            Weight::Bf16(bits) => {
                for (o, &b) in out.iter_mut().zip(&bits[r * k..(r + 1) * k]) {
                    *o = f32::from_bits((b as u32) << 16);
                }
            }
            Weight::Int4 { packed, scale, min } => {
                let (s, m) = (&scale[r * groups..(r + 1) * groups], &min[r * groups..(r + 1) * groups]);
                for (j, &byte) in packed[r * k / 2..(r + 1) * k / 2].iter().enumerate() {
                    let g = 2 * j / GROUP;
                    let (even, odd) = (byte & 0x0F, byte >> 4);
                    out[2 * j] = bf16_round(even as f32 * s[g] + m[g]);
                    out[2 * j + 1] = bf16_round(odd as f32 * s[g] + m[g]);
                }
            }
            Weight::Int8 { q, scale } => {
                let s = &scale[r * groups..(r + 1) * groups];
                for (c, (o, &v)) in out.iter_mut().zip(&q[r * k..(r + 1) * k]).enumerate() {
                    *o = bf16_round(v as f32 * s[c / GROUP]);
                }
            }
        }
    }

    /// One dequantized entry (for checks; dequantizes its whole row).
    pub fn at(&self, r: usize, c: usize) -> f32 {
        let mut row = vec![0f32; self.k];
        self.dequant_row(r, &mut row);
        row[c]
    }

    /// The whole of W as float32 [n, k].
    pub fn to_f32(&self) -> Vec<f32> {
        let mut out = vec![0f32; self.n * self.k];
        par_rows(&mut out, self.k, 1, |r0, chunk| {
            for (r, row) in chunk.chunks_exact_mut(self.k).enumerate() {
                self.dequant_row(r0 + r, row);
            }
        });
        out
    }

    /// act(x . W^T + b) for x [m, k].
    pub fn forward(&self, x: &[f32], m: usize, act: Act) -> Vec<f32> {
        let w = self.to_f32();
        matmul(x, m, self.k, &w, self.n, self.bias.as_deref(), act)
    }

    fn bf16(ck: &Checkpoint, base: &str, n: usize, k: usize) -> Result<Self> {
        let weight = Weight::Bf16(bf16_bits(ck, &format!("{base}.weight"), &[n, k])?);
        Ok(Self { n, k, weight, bias: None })
    }

    fn int4(ck: &Checkpoint, base: &str, n: usize, k: usize) -> Result<Self> {
        let weight = Weight::Int4 {
            packed: raw(ck, &format!("{base}.weight_packed"), "U8", &[n, k / 2])?.to_vec(),
            scale: f16s(ck, &format!("{base}.weight_scale"), &[n, k / GROUP])?,
            min: f16s(ck, &format!("{base}.weight_min"), &[n, k / GROUP])?,
        };
        Ok(Self { n, k, weight, bias: Some(bf16s(ck, &format!("{base}.bias"), &[n])?) })
    }

    fn int8(ck: &Checkpoint, base: &str, n: usize, k: usize) -> Result<Self> {
        let weight = Weight::Int8 {
            q: raw(ck, &format!("{base}.weight"), "I8", &[n, k])?.iter().map(|&b| b as i8).collect(),
            scale: f16s(ck, &format!("{base}.weight_scale"), &[n, k / GROUP])?,
        };
        Ok(Self { n, k, weight, bias: Some(bf16s(ck, &format!("{base}.bias"), &[n])?) })
    }
}

/// nn.LayerNorm(1536, eps 1e-5) with its weight and bias.
pub struct Norm {
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

impl Norm {
    pub fn forward(&self, x: &[f32]) -> Vec<f32> {
        layer_norm(x, &self.weight, &self.bias, LN_EPS)
    }

    fn load(ck: &Checkpoint, base: &str) -> Result<Self> {
        Ok(Self { weight: bf16s(ck, &format!("{base}.weight"), &[HIDDEN])?, bias: bf16s(ck, &format!("{base}.bias"), &[HIDDEN])? })
    }
}

/// One encoder layer.
pub struct Layer {
    pub norm1: Norm,
    pub q: Linear,
    pub k: Linear,
    pub v: Linear,
    pub proj: Linear,
    pub norm2: Norm,
    pub fc1: Linear,
    pub fc2: Linear,
}

impl Layer {
    fn load(ck: &Checkpoint, i: usize) -> Result<Self> {
        let p = format!("model.vision_tower.layers.{i}");
        Ok(Self {
            norm1: Norm::load(ck, &format!("{p}.norm1"))?,
            q: Linear::int4(ck, &format!("{p}.attn.q_proj"), HIDDEN, HIDDEN)?,
            k: Linear::int4(ck, &format!("{p}.attn.k_proj"), HIDDEN, HIDDEN)?,
            v: Linear::int8(ck, &format!("{p}.attn.v_proj"), HIDDEN, HIDDEN)?,
            proj: Linear::int4(ck, &format!("{p}.attn.proj"), HIDDEN, HIDDEN)?,
            norm2: Norm::load(ck, &format!("{p}.norm2"))?,
            fc1: Linear::int4(ck, &format!("{p}.mlp.fc1"), MLP, HIDDEN)?,
            fc2: Linear::int8(ck, &format!("{p}.mlp.fc2"), HIDDEN, MLP)?,
        })
    }
}

/// The vision tower, adapter and projection: about 1.7 GB in memory (the codes as stored, scales
/// as f32).
pub struct VisionWeights {
    /// Linear 1176 -> 1536, no bias
    pub patch: Linear,
    /// [1024, 1536]: 32 x 32, row * 32 + col
    pub pos_table: Vec<f32>,
    pub ln_pre: Norm,
    pub layers: Vec<Layer>,
    pub ln_post: Norm,
    /// 6144 -> 4096, no bias
    pub adapter_fc1: Linear,
    /// 4096 -> 4096, no bias
    pub adapter_fc2: Linear,
    /// 4096 -> 6656, no bias
    pub projection: Linear,
}

impl VisionWeights {
    /// From the shard that holds the vision tensors, opened with `Checkpoint::open_file` (which
    /// indexes every tensor under its own name; `Checkpoint::open` keeps only the text model's).
    /// Shapes and dtypes are checked against the spec.
    pub fn load(ck: &Checkpoint) -> Result<Self> {
        let t = threads().min(LAYERS);
        let mut slots: Vec<Option<Layer>> = (0..LAYERS).map(|_| None).collect();
        std::thread::scope(|s| -> Result<()> {
            let handles: Vec<_> = (0..t)
                .map(|first| {
                    s.spawn(move || -> Result<Vec<(usize, Layer)>> {
                        let mut out = Vec::new();
                        for i in (first..LAYERS).step_by(t) {
                            out.push((i, Layer::load(ck, i)?));
                        }
                        Ok(out)
                    })
                })
                .collect();
            for h in handles {
                for (i, layer) in h.join().expect("a weight-loading thread panicked")? {
                    slots[i] = Some(layer);
                }
            }
            Ok(())
        })?;
        let layers: Vec<Layer> = slots.into_iter().map(|l| l.expect("every layer is loaded")).collect();
        let tower = "model.vision_tower";
        Ok(Self {
            patch: Linear::bf16(ck, &format!("{tower}.patch_embedder.patch_embedding"), HIDDEN, PATCH_DIM)?,
            pos_table: bf16s(ck, &format!("{tower}.patch_embedder.position_embedding_table.weight"), &[POS_SIDE * POS_SIDE, HIDDEN])?,
            ln_pre: Norm::load(ck, &format!("{tower}.ln_pre"))?,
            layers,
            ln_post: Norm::load(ck, &format!("{tower}.ln_post"))?,
            adapter_fc1: Linear::bf16(ck, "model.vision_adapter.fc1", ADAPTER, MERGED)?,
            adapter_fc2: Linear::bf16(ck, "model.vision_adapter.fc2", ADAPTER, ADAPTER)?,
            projection: Linear::bf16(ck, "model.vision_projection", TEXT_HIDDEN, ADAPTER)?,
        })
    }
}

/// A tensor's bytes, after checking its dtype and shape.
fn raw<'a>(ck: &'a Checkpoint, name: &str, dtype: &str, shape: &[usize]) -> Result<&'a [u8]> {
    let t = ck.get(name)?;
    if t.dtype != dtype || t.shape != shape {
        bail!("{name}: expected {dtype} {shape:?}, the checkpoint has {} {:?}", t.dtype, t.shape);
    }
    Ok(t.bytes)
}

fn bf16_bits(ck: &Checkpoint, name: &str, shape: &[usize]) -> Result<Vec<u16>> {
    Ok(raw(ck, name, "BF16", shape)?.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect())
}

fn bf16s(ck: &Checkpoint, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
    Ok(bf16_bits(ck, name, shape)?.into_iter().map(|b| f32::from_bits((b as u32) << 16)).collect())
}

fn f16s(ck: &Checkpoint, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
    Ok(raw(ck, name, "F16", shape)?.chunks_exact(2).map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32()).collect())
}
