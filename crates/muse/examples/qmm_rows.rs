//! Item 8c's sweep and gate: the tile of Muse's 16-bit prefill matmuls (MLX's qmm_t on half
//! activations, scales and biases: MlxMatmul::encode16_tiled, what Muse::qmv runs with
//! Prefill::F16 past the small-batch kernel's 16 rows) by row count, for mlx::BY_ROWS.
//!
//! qmm_t multiplies whole BM-row tiles of x, so a t-row matmul costs the multiply-adds of t rounded
//! up to the tile's BM rows: at t = 17-32 a 64-row tile does twice a 32-row tile's, for the same
//! one dequantization of each weight, while at 512 rows both do the same and 64 rows dequantize
//! each weight half as often. So the best tile depends on t, and Muse picks one per 32-row block
//! (TileChoice::ByRows, from BY_ROWS); this measures each tile at each row count.
//!
//! The groups as Muse runs them past 16 rows, one dispatch per matrix: the target's q, k, v and
//! gate (4096, 256, 256 and 4096 of 6656), o (6656 of 4096), the MLP's gate and up (19968 of 6656
//! each) and down (6656 of 19968), LAYERS layers a pass cycling 8 distinct weight sets, each pass
//! counted 52 / LAYERS times in a forward (Muse's 52 layers); and the drafter's context matmuls
//! (drafter.rs, at every chunk the drafter reads), fc (6656 of 33280) once a pass, and its 5
//! layers' k and v (1024 of 6656 each) with 5 weight sets, each pass counted once. Not lm_head (a
//! prefill's last row only), nor the half <-> float32 conversions around each matmul: the same in
//! every arm.
//!
//! Random 4-bit codes and half scales and biases as examples/qmm64.rs makes them; x random half in
//! [-1, 1]. Per group, one command buffer per pass per arm, its GPU time: one warm-up pass per arm,
//! then PASSES passes with the arms interleaved pass by pass; the median per arm. An arm's time per
//! forward at t: each group's median times its count, summed. Then every weight set once more in
//! each arm, every output compared with 32x32's bit for bit.
//!
//! sweep (LAYERS 8, PASSES 3): all four tiles at the first and last row count of each 32-row block
//! (17, 32, 33, 64, ..., 481, 512); per block, the tile with the least time per forward summed over
//! the block's measured row counts, and the BY_ROWS those make. gate (LAYERS 16, PASSES 7): 32x32,
//! 64x64 and ByRows's tile at a row count inside each block (24, 48, 80, ..., 496, 512). A row
//! count passes when ByRows's tile is at most 1% slower than the faster of 32x32 and 64x64 and its
//! outputs are 32x32's bit for bit; the gate passes when every row count does.
//!
//!     cargo run --release -p muse --example qmm_rows -- sweep|gate [rows, comma-separated]

use mtl::{f16, Batch, Buffer, Gpu};
use muse::mlx::{scales_and_biases, MlxMatmul, QmmTile, TileChoice, BY_ROWS};

const USAGE: &str = "usage: qmm_rows sweep|gate [rows, comma-separated]";
/// (LAYERS, PASSES) of each mode
const SWEEP: (usize, usize) = (8, 3);
const GATE: (usize, usize) = (16, 7);
/// distinct weight sets a pass of the target's layers cycles
const SETS: usize = 8;
const MUSE_LAYERS: usize = 52;
const DRAFTER_LAYERS: usize = 5;
/// the gate: ByRows's tile at most this times the faster of 32x32 and 64x64
const TOLERANCE: f64 = 1.01;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn bytes(&mut self, len: usize) -> Vec<u8> {
        let mut v = vec![0u8; len];
        for c in v.chunks_mut(8) {
            let w = self.next().to_le_bytes();
            c.copy_from_slice(&w[..c.len()]);
        }
        v
    }
}

/// W [n, k]: codes, and MLX's half scales and biases per group of 256.
struct Mat {
    codes: Buffer<u8>,
    scales: Buffer<u16>,
    biases: Buffer<u16>,
    n: usize,
}

fn mat(gpu: &Gpu, r: &mut Rng, n: usize, k: usize) -> Mat {
    let g = n * k / 256;
    let s16: Vec<f16> = (0..g).map(|_| f16::from_f32(0.01 + (r.next() % 100) as f32 * 1e-4)).collect();
    let o16: Vec<f16> = (0..g).map(|_| f16::from_f32(-8.0 + (r.next() % 65536) as f32 / 65536.0)).collect();
    let (s, b) = scales_and_biases(&s16, &o16);
    let half = |v: &[f32]| -> Vec<u16> { v.iter().map(|&x| f16::from_f32(x).to_bits()).collect() };
    Mat { codes: gpu.buffer(&r.bytes(n * k / 2)), scales: gpu.buffer(&half(&s)), biases: gpu.buffer(&half(&b)), n }
}

/// Matmuls that read the same x [t, k], one dispatch each: a pass runs `layers` layers, layer l
/// with sets[l % sets.len()]; a forward counts a pass `weight` times.
struct Group {
    name: &'static str,
    k: usize,
    ns: Vec<usize>,
    layers: usize,
    sets: Vec<Vec<Mat>>,
    weight: f64,
}

fn median(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    (s[(s.len() - 1) / 2] + s[s.len() / 2]) / 2.0
}

/// the index of the least, the first of equals
fn least(v: &[f64]) -> usize {
    (0..v.len()).min_by(|&a, &b| v[a].partial_cmp(&v[b]).unwrap()).unwrap()
}

/// as BY_ROWS is written in mlx.rs
fn table(tiles: &[QmmTile]) -> String {
    format!("[{}]", tiles.iter().map(|t| format!("QmmTile::{t:?}")).collect::<Vec<_>>().join(", "))
}

/// At t rows, per arm: ms per forward (each group's median pass times its weight, summed) and the
/// outputs that differ from arms[0]'s (32x32's) bit for bit.
fn measure(
    gpu: &Gpu,
    mlx: &MlxMatmul,
    r: &mut Rng,
    groups: &[Group],
    arms: &[QmmTile],
    t: usize,
    passes: usize,
) -> anyhow::Result<(Vec<f64>, Vec<usize>)> {
    assert_eq!(arms[0], QmmTile::T32x32, "outputs are compared with arms[0]'s");
    let mut ms = vec![0.0f64; arms.len()];
    let mut differ = vec![0usize; arms.len()];
    for g in groups {
        let k = g.k;
        let x: Vec<u16> = (0..t * k).map(|_| f16::from_f32((r.next() % 2001) as f32 / 1000.0 - 1.0).to_bits()).collect();
        let xb = gpu.buffer(&x);
        // by arm, by matrix: rewritten by every layer, as Muse's scratch is
        let ys: Vec<Vec<Buffer<u16>>> = arms.iter().map(|_| g.ns.iter().map(|&n| gpu.zeros::<u16>(t * n)).collect()).collect();
        let encode = |b: &mut Batch, arm: usize, set: &[Mat]| {
            for (m, y) in set.iter().zip(&ys[arm]) {
                mlx.encode16_tiled(b, m.codes.arg(), m.scales.arg(), m.biases.arg(), xb.arg(), y.arg(), m.n, k, t, arms[arm]);
            }
        };
        let pass = |arm: usize| -> anyhow::Result<f64> {
            let mut b = gpu.batch();
            for l in 0..g.layers {
                encode(&mut b, arm, &g.sets[l % g.sets.len()][..]);
            }
            Ok(b.run()? * 1e3)
        };
        for arm in 0..arms.len() {
            pass(arm)?; // warm-up
        }
        let mut times = vec![Vec::with_capacity(passes); arms.len()];
        for _ in 0..passes {
            // interleaved, so drift hits every arm
            for (arm, v) in times.iter_mut().enumerate() {
                v.push(pass(arm)?);
            }
        }
        for (arm, v) in times.iter().enumerate() {
            ms[arm] += g.weight * median(v);
        }

        // every set once more in each arm; compare with 32x32's
        for set in &g.sets {
            let mut b = gpu.batch();
            for arm in 0..arms.len() {
                encode(&mut b, arm, &set[..]);
            }
            b.run()?;
            for i in 0..g.ns.len() {
                let want = ys[0][i].as_slice();
                assert!(want.iter().any(|&h| (h & 0x7fff) != 0), "{}, {t} rows: 32x32 gave no output", g.name);
                for arm in 1..arms.len() {
                    differ[arm] += want.iter().zip(ys[arm][i].as_slice()).filter(|(a, b)| a != b).count();
                }
            }
        }
    }
    Ok((ms, differ))
}

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let mode = args.next().ok_or_else(|| anyhow::anyhow!(USAGE))?;
    let sweep = match mode.as_str() {
        "sweep" => true,
        "gate" => false,
        _ => anyhow::bail!(USAGE),
    };
    let rows: Vec<usize> = match args.next() {
        Some(s) => s.split(',').map(|x| x.trim().parse()).collect::<Result<Vec<usize>, _>>()?,
        // the first and last row count of each 32-row block that reaches qmm_t
        None if sweep => (0..16usize).flat_map(|j| [(32 * j + 1).max(17), 32 * j + 32]).collect(),
        // one inside each block
        None => std::iter::once(24usize).chain((1..16).map(|j| 32 * j + 16)).chain([512]).collect(),
    };
    anyhow::ensure!(!rows.is_empty() && !rows.contains(&0), "rows: want counts of 1 or more");
    let (layers, passes) = if sweep { SWEEP } else { GATE };
    println!(
        "qmm_rows {mode}: rows {}, LAYERS {layers}, PASSES {passes}, compiled BY_ROWS {}",
        rows.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(","),
        table(&BY_ROWS)
    );
    for &t in rows.iter().filter(|&&t| t <= 16) {
        println!("note: {t} rows: Muse never sends 16 rows or fewer to qmm_t (the small-batch kernels take them)");
    }

    let gpu = Gpu::new()?;
    let mlx = MlxMatmul::new(&gpu)?;
    let mut r = Rng(0x9e37_79b9_7f4a_7c15);
    let target = MUSE_LAYERS as f64 / layers as f64;
    // (name, K, N of each dispatch, layers a pass, distinct weight sets, passes a forward)
    let spec: [(&'static str, usize, Vec<usize>, usize, usize, f64); 6] = [
        ("q k v gate", 6656, vec![4096, 256, 256, 4096], layers, SETS, target),
        ("o", 4096, vec![6656], layers, SETS, target),
        ("mlp gate up", 6656, vec![19968, 19968], layers, SETS, target),
        ("mlp down", 19968, vec![6656], layers, SETS, target),
        ("drafter fc", 33280, vec![6656], 1, 1, 1.0),
        ("drafter k v", 6656, vec![1024, 1024], DRAFTER_LAYERS, DRAFTER_LAYERS, 1.0),
    ];
    let mut groups = Vec::with_capacity(spec.len());
    for (name, k, ns, layers, nsets, weight) in spec {
        let sets: Vec<Vec<Mat>> = (0..nsets).map(|_| ns.iter().map(|&n| mat(&gpu, &mut r, n, k)).collect()).collect();
        let shape = ns.iter().map(|n| n.to_string()).collect::<Vec<_>>().join(", ");
        println!("  {name}: {shape} of {k}, {layers} layer(s) a pass over {nsets} weight set(s), x{weight} a forward");
        groups.push(Group { name, k, ns, layers, sets, weight });
    }

    if sweep {
        run_sweep(&gpu, &mlx, &mut r, &groups, &rows, passes)
    } else {
        run_gate(&gpu, &mlx, &mut r, &groups, &rows, passes)
    }
}

fn run_sweep(gpu: &Gpu, mlx: &MlxMatmul, r: &mut Rng, groups: &[Group], rows: &[usize], passes: usize) -> anyhow::Result<()> {
    let arms = QmmTile::ALL;
    let mut by_t: Vec<(usize, Vec<f64>)> = Vec::with_capacity(rows.len());
    for &t in rows {
        let (ms, differ) = measure(gpu, mlx, r, groups, &arms, t, passes)?;
        let fastest = least(&ms);
        println!("\n{t} rows, ms a forward:");
        for (arm, tile) in arms.iter().enumerate() {
            let bits = if arm == 0 {
                "reference".to_string()
            } else if differ[arm] == 0 {
                "bit-identical".to_string()
            } else {
                format!("{} outputs differ", differ[arm])
            };
            let star = if arm == fastest { "  *fastest" } else { "" };
            println!("  {:5}  {:9.3} ms  ({:+5.1}%)  {bits}{star}", tile.name(), ms[arm], 100.0 * (ms[arm] / ms[0] - 1.0));
        }
        for (arm, tile) in arms.iter().enumerate() {
            println!("sweep,{t},{tile},{:.4},{}", ms[arm], differ[arm]);
        }
        by_t.push((t, ms));
    }

    // per block: the tile with the least ms summed over the block's measured row counts
    println!();
    let mut proposed = BY_ROWS;
    for (j, entry) in proposed.iter_mut().enumerate() {
        let (lo, hi) = ((32 * j + 1).max(17), 32 * j + 32);
        let measured: Vec<&Vec<f64>> = by_t.iter().filter(|(t, _)| (lo..=hi).contains(t)).map(|(_, ms)| ms).collect();
        if measured.is_empty() {
            println!("block,{j},{lo}-{hi},-{}", ",-".repeat(arms.len()));
            continue;
        }
        let sums: Vec<f64> = (0..arms.len()).map(|arm| measured.iter().map(|ms| ms[arm]).sum::<f64>()).collect();
        *entry = arms[least(&sums)];
        println!("block,{j},{lo}-{hi},{entry},{}", sums.iter().map(|s| format!("{s:.4}")).collect::<Vec<_>>().join(","));
    }
    println!("proposed BY_ROWS: {}", table(&proposed));
    println!("compiled BY_ROWS: {}", table(&BY_ROWS));
    println!("same: {}", if proposed == BY_ROWS { "yes" } else { "no" });
    Ok(())
}

fn run_gate(gpu: &Gpu, mlx: &MlxMatmul, r: &mut Rng, groups: &[Group], rows: &[usize], passes: usize) -> anyhow::Result<()> {
    println!("\nformat: gate,<rows>,<32x32 ms>,<64x64 ms>,<ByRows's tile>,<its ms>,<pass|FAIL>,<its outputs against 32x32's>");
    let mut passed = 0usize;
    for &t in rows {
        let chosen = TileChoice::ByRows.tile(t);
        let mut arms = vec![QmmTile::T32x32, QmmTile::T64x64];
        if !arms.contains(&chosen) {
            arms.push(chosen);
        }
        let c = arms.iter().position(|&a| a == chosen).unwrap();
        let (ms, differ) = measure(gpu, mlx, r, groups, &arms, t, passes)?;
        let ok = ms[c] <= TOLERANCE * ms[0].min(ms[1]) && differ[c] == 0;
        passed += ok as usize;
        let bits = if differ[c] == 0 { "identical".to_string() } else { format!("{} differ", differ[c]) };
        println!("gate,{t},{:.4},{:.4},{chosen},{:.4},{},{bits}", ms[0], ms[1], ms[c], if ok { "pass" } else { "FAIL" });
    }
    println!("gate: {} ({passed} of {} row counts)", if passed == rows.len() { "pass" } else { "FAIL" }, rows.len());
    Ok(())
}
