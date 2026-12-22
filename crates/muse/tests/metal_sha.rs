//! Muse's Metal sources stay byte-identical while other models join the workspace: the SHA-256 of
//! every source string a Muse or drafter pipeline compiles from, exactly as compiled (a concat! of
//! files and literals hashed whole). A change to a kernel source fails here by name; a new kernel
//! goes into a new source string, so these don't move.
//!
//! Each expected hash was computed with `shasum -a 256` over the same bytes in the same order, from
//! the repository root.

use sha2::{Digest, Sha256};

/// `shasum -a 256 crates/muse/src/kernels.metal`
const KERNELS: &str = "54c43aa7ee54a386531172f2140bce92f587c95bc41a7d0f4c1eebf94e3fdf43";
/// `shasum -a 256 crates/muse/src/drafter.metal`
const DRAFTER: &str = "23399b17b4afa60a932f4278e7f5ecece39a12958f4d55b947297abd80bd90f8";
/// `shasum -a 256 crates/core/src/attention.metal`
const ATTENTION: &str = "e2dafc1785ab9b7e268e3993a73a774c9abd3cb49021dfe5df39b215758fdfd8";
/// `shasum -a 256 crates/core/src/smallbatch.metal`
const SMALLBATCH: &str = "1dc9cc783fa87d1916371499682e77ede7b2b8128dcf250d2d24a414cf29db89";
/// `cat crates/core/src/mlx/quantized.metal crates/core/src/qmv16.metal | shasum -a 256`
const QMV16: &str = "24a4f613597a7c80fb47bafa7248107e5adcfec8b9b97d1db7a7a92bf03358d2";
/// `cat crates/core/src/mlx/quantized.metal tail.metal | shasum -a 256`, where tail.metal holds the
/// raw string literal of mlx.rs's SRC (after quantized.metal in its concat!) byte for byte: from
/// the newline right after `r#"` up to and including the newline before `"#` (1,355 bytes, the
/// MUSE_KERNEL macro and its instantiations)
const MLX: &str = "c1a32f51114ce9a727f02a70fcf40b6178c8a3dc9d16cc6cb95ab7079520266a";

fn sha256(src: &str) -> String {
    Sha256::digest(src.as_bytes()).iter().map(|b| format!("{b:02x}")).collect()
}

fn check(name: &str, src: &str, want: &str) {
    assert_eq!(sha256(src), want, "{name}: the Metal source a pipeline compiles from changed (Rule 1: it stays byte-identical)");
}

#[test]
fn kernels_metal_is_pinned() {
    check("muse::SRC (kernels.metal)", muse::SRC, KERNELS);
}

#[test]
fn drafter_metal_is_pinned() {
    check("muse::drafter::DSRC (drafter.metal)", muse::drafter::DSRC, DRAFTER);
}

#[test]
fn attention_metal_is_pinned() {
    check("muse::attention::SRC (attention.metal)", muse::attention::SRC, ATTENTION);
}

#[test]
fn smallbatch_metal_is_pinned() {
    check("muse::smallbatch::SRC (smallbatch.metal)", muse::smallbatch::SRC, SMALLBATCH);
}

#[test]
fn qmv16_source_is_pinned() {
    check("muse::qmv16::SRC (mlx/quantized.metal + qmv16.metal)", muse::qmv16::SRC, QMV16);
}

#[test]
fn mlx_source_is_pinned() {
    check("muse::mlx::SRC (mlx/quantized.metal + mlx.rs's MUSE_KERNEL instantiations)", muse::mlx::SRC, MLX);
}
