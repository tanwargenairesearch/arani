//! Muse Glimmer 1.5's text decoder on raw Metal (see the workspace README).

pub mod config;
pub mod drafter;
pub mod env;
pub mod model;
pub mod spec;

// The shared kernels and the checkpoint reader live in arani_core; these keep their muse paths.
pub use arani_core::{attention, checkpoint, mlx, qmv16, smallbatch};

pub use arani_core::attention::{AttnKind, Attention, PREFILL_MIN_TOKENS};
pub use config::Config;
pub use drafter::{DraftCache, Drafter, DrafterConfig};
pub use spec::{Dist, Sampling, SpecPolicy, SpecStats};
pub use model::{argmax, kernel_defines, Cache, KvType, Matmul, Muse, Prefill, Snapshot, Tap, CHUNK, QMM, SRC};
