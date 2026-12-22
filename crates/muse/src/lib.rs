//! Muse Glimmer 1.5's text decoder on raw Metal (see the workspace README).

pub mod config;
pub mod drafter;
pub mod env;
pub mod model;

// The shared kernels and the checkpoint reader live in arani_core; these keep their muse paths.
pub use arani_core::{attention, checkpoint, mlx, qmv16, smallbatch};
// The speculative loop, generic over arani_core's Model and Drafter: Muse's calls infer M = Muse
// and D = Drafter.
pub use arani_core::spec;

pub use arani_core::attention::{AttnKind, Attention, PREFILL_MIN_TOKENS};
pub use config::Config;
pub use drafter::{DraftCache, Drafter, DrafterConfig};
pub use arani_core::spec::{Dist, Sampling, SpecPolicy, SpecStats};
pub use model::{argmax, kernel_defines, Cache, KvType, Matmul, Muse, Prefill, Snapshot, Tap, CHUNK, QMM, SRC};
