//! Weights read in place from the mapped checkpoint (checkpoint::Checkpoint::buffer) against the
//! same weights at other alignments. Real checkpoints put whole files 8 bytes off a 16-byte
//! boundary (Muse's shard 3, the drafter), so the tiny model and drafter are loaded from copies
//! whose headers are padded by 8 bytes (every tensor still a view) and by 4 (every tensor copied):
//! logits and the drafter's hidden states must not change at all.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use muse::{Drafter, KvType, Matmul, Muse};

fn fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny_int4")
}

/// A safetensors file with `pad` spaces added to its JSON header: same tensors, data `pad` bytes
/// further into the file.
fn padded(src: &Path, dst: &Path, pad: usize) {
    let b = std::fs::read(src).unwrap();
    let n = u64::from_le_bytes(b[..8].try_into().unwrap()) as usize;
    let mut out = ((n + pad) as u64).to_le_bytes().to_vec();
    out.extend_from_slice(&b[8..8 + n]);
    out.extend(std::iter::repeat_n(b' ', pad));
    out.extend_from_slice(&b[8 + n..]);
    std::fs::write(dst, out).unwrap();
}

/// The tiny model and its drafter, with both weights files shifted by `pad` bytes.
fn shifted(pad: usize) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("muse-mapped-{}-{pad}", std::process::id()));
    std::fs::create_dir_all(dir.join("drafter")).unwrap();
    for f in ["config.json", "drafter/config.json"] {
        std::fs::copy(fixture().join(f), dir.join(f)).unwrap();
    }
    for f in ["model.safetensors", "drafter/model.safetensors"] {
        padded(&fixture().join(f), &dir.join(f), pad);
    }
    dir
}

/// Prompt logits with both matmul paths, and the drafter's block hidden states after the prompt.
fn run(dir: &Path) -> (Vec<f32>, Vec<f32>, Vec<f32>, usize, usize, usize, usize) {
    let gpu = Arc::new(mtl::Gpu::new().unwrap());
    let mut m = Muse::load(gpu, dir).unwrap();
    let d = Drafter::load(&m, &dir.join("drafter")).unwrap();
    let ids: Vec<u32> = (0..19).map(|i| (i * 37 + 5) % 500).collect();
    let mut out = vec![];
    for mm in [Matmul::Ours, Matmul::Mlx] {
        m.matmul = mm;
        let mut c = m.new_cache(64, KvType::F32);
        out.push(m.forward(&ids, &mut c, true).unwrap());
    }
    let mut c = m.new_cache(64, KvType::F32);
    let mut dc = d.new_cache();
    m.prefill_tap(&mut c, &ids, Some(&mut d.context(&mut dc, 0))).unwrap();
    let h = d.hidden(&m, &dc, 7, ids.len()).unwrap();
    (out.remove(0), out.remove(0), h, m.weight_bytes(), m.mapped_bytes(), d.weight_bytes(), d.mapped_bytes())
}

#[test]
fn mapped_weights_give_the_same_results_at_any_alignment() {
    let (ours, mlx, hidden, total, mapped, dtotal, dmapped) = run(&fixture());
    assert_eq!(mapped, total, "every Muse weight read in place");
    assert!(dmapped > 0 && dmapped <= dtotal);
    for (pad, views) in [(8, true), (4, false)] {
        let dir = shifted(pad);
        let (o, x, h, t, mp, _, dmp) = run(&dir);
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(t, total);
        assert_eq!(mp == total, views, "shifted by {pad}: {mp} of {t} bytes mapped");
        assert!(views || (mp == 0 && dmp == 0), "shifted by {pad}: nothing can be a view");
        assert!(o == ours && x == mlx, "shifted by {pad}: logits changed");
        assert!(h == hidden, "shifted by {pad}: drafter states changed");
    }
}
