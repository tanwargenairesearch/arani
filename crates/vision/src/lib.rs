//! Muse Glimmer 1.5's vision encoder on the CPU in float32: slow and plain, written to reproduce
//! transformers' `MuseGlimmerModel.get_image_features` stage by stage (the architecture is in
//! research/vision-spec.md, the reference tensors come from scripts/make_vision_fixture.py).
//!
//! ```text
//! pixel_values [patches, 1176]
//!  -> patch embedding (Linear 1176 -> 1536, no bias) + the 32 x 32 position table, resampled
//!     bilinearly with zero padding -> ln_pre                                         (raster order)
//!  -> window order -> 50 pre-LN layers: x += attn(norm1(x)); x += fc2(gelu(fc1(norm2(x))))
//!     2D RoPE on q and k (theta 10000, positions (w+1, h+1)); window attention over 32 x 32
//!     patches, full attention at layers 3, 7, ..., 47 and 49                         (window order)
//!  -> raster order -> ln_post -> 2 x 2 merge, feature-major [tokens, 6144]
//!  -> adapter gelu(fc2(gelu(fc1(.)))) [tokens, 4096] -> projection [tokens, 6656]
//!  -> scale-free RMSNorm (perception_emb_norm)
//! ```
//!
//! Precision follows the fixtures: each quantized weight is dequantized with the checkpoint's
//! formula in float32 and rounded to bfloat16, as packed_quant_config.json's formulas end; bf16
//! tensors are used as stored; activations, cos/sin and the residual stream are float32 (layer 49
//! reaches |x| of about 2e5, past f16's range). GELU is the exact erf form everywhere.
//!
//! Weights are kept as stored (4-bit codes, int8, bf16) and dequantized to float32 for each matmul.

mod encoder;
mod geometry;
mod ops;
mod weights;

pub use encoder::{embed, encode, Layer0, Stages, KEEP_LAYERS};
pub use geometry::{merge_index, patchify, pos_interp, rope_tables, window_index, Geometry, Grid};
pub use ops::{bf16_round, gelu, threads, Act};
pub use weights::{Layer, Linear, Norm, VisionWeights, Weight};

pub const HIDDEN: usize = 1536;
pub const HEADS: usize = 16;
pub const HEAD_DIM: usize = HIDDEN / HEADS;
pub const MLP: usize = 8960;
pub const LAYERS: usize = 50;
/// pixels per patch side
pub const PATCH: usize = 14;
/// an image is duplicated into two frames, folded into one patch
pub const TEMPORAL: usize = 2;
/// features per patch: t * 588 + channel * 196 + y * 14 + x
pub const PATCH_DIM: usize = TEMPORAL * 3 * PATCH * PATCH;
pub const MERGE: usize = 2;
/// a merged token: the 2 x 2 block's four patch vectors, feature-major
pub const MERGED: usize = HIDDEN * MERGE * MERGE;
pub const ADAPTER: usize = 4096;
/// the text decoder's hidden size
pub const TEXT_HIDDEN: usize = 6656;
/// the learned position table is POS_SIDE x POS_SIDE
pub const POS_SIDE: usize = 32;
/// window side in patches: pos_emb_height * patch_size / patch_size with spatial_merge_size 1
/// (transformers passes 1 on purpose: windows are 32 x 32 patches, 16 x 16 merged tokens)
pub const WINDOW: usize = POS_SIDE;
pub const ROPE_THETA: f64 = 10000.0;
/// every LayerNorm (ln_pre, norm1, norm2, ln_post)
pub const LN_EPS: f64 = 1e-5;
/// perception_emb_norm: the text model's rms_norm_eps
pub const RMS_EPS: f32 = 1e-5;
/// quantization group along the input axis, for both the 4-bit and the int8 weights
pub const GROUP: usize = 32;
/// the checkpoint shard that holds all 1,309 vision tensors
pub const SHARD: &str = "model-00004-of-00004.safetensors";

/// Layer types from config.json's vision_config.layer_types: `(i + 1) % 4 == 0 or i == 49`.
pub fn is_full_attention(layer: usize) -> bool {
    (layer + 1) % 4 == 0 || layer == LAYERS - 1
}
