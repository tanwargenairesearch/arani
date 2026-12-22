//! Muse Glimmer 1.5's text decoder on raw Metal (see the workspace README).

pub mod attention;
pub mod checkpoint;
pub mod config;
pub mod drafter;
pub mod env;
pub mod mlx;
pub mod model;
pub mod qmv16;
pub mod smallbatch;
pub mod spec;

pub use attention::{AttnKind, Attention, PREFILL_MIN_TOKENS};
pub use config::Config;
pub use drafter::{DraftCache, Drafter, DrafterConfig};
pub use spec::{Dist, Sampling, SpecPolicy, SpecStats};
pub use model::{argmax, kernel_defines, Cache, KvType, Matmul, Muse, Prefill, Snapshot, Tap, CHUNK, QMM, SRC};
