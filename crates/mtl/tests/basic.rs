use mtl::{Arg, Gpu};

const SRC: &str = r#"
kernel void axpy(device const T* x [[buffer(0)]], device T* y [[buffer(1)]], constant float& a [[buffer(2)]],
                 constant uint& n [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i < n) y[i] = T(a * float(x[i]) + float(y[i]));
}

// one SIMD group per row: row sums with simd_sum
kernel void row_sum(device const float* x [[buffer(0)]], device float* out [[buffer(1)]],
                    constant uint& cols [[buffer(2)]], uint row [[threadgroup_position_in_grid]],
                    uint lane [[thread_index_in_simdgroup]]) {
    float s = 0.0f;
    for (uint c = lane; c < cols; c += 32) s += x[row * cols + c];
    s = simd_sum(s);
    if (lane == 0) out[row] = s;
}
"#;

#[test]
fn axpy_in_float_and_half() {
    let gpu = Gpu::new().unwrap();
    let n = 1000;
    let x: Vec<f32> = (0..n).map(|i| i as f32 * 0.5).collect();
    let y: Vec<f32> = (0..n).map(|i| 1.0 - i as f32).collect();
    let (xb, yb) = (gpu.buffer(&x), gpu.buffer(&y));
    let p = gpu.pipeline(SRC, "axpy", &[("T", "float".into())]).unwrap();
    let mut b = gpu.batch();
    b.threads(&p, &[xb.arg(), yb.arg(), Arg::f32(2.0), Arg::u32(n as u32)], [n, 1, 1], [256, 1, 1]);
    b.run().unwrap();
    for i in 0..n {
        assert_eq!(yb.as_slice()[i], 2.0 * x[i] + y[i]);
    }

    let xh: Vec<mtl::f16> = x.iter().map(|&v| mtl::f16::from_f32(v)).collect();
    let yh = gpu.buffer(&vec![mtl::f16::from_f32(1.0); n]);
    let ph = gpu.pipeline(SRC, "axpy", &[("T", "half".into())]).unwrap();
    assert_ne!(ph.name, "", "a second specialization of the same source");
    let mut b = gpu.batch();
    b.threads(&ph, &[gpu.buffer(&xh).arg(), yh.arg(), Arg::f32(-1.0), Arg::u32(n as u32)], [n, 1, 1], [128, 1, 1]);
    b.run().unwrap();
    assert_eq!(yh.as_slice()[10].to_f32(), 1.0 - 5.0);
}

#[test]
fn simd_reductions_and_offsets() {
    let gpu = Gpu::new().unwrap();
    let (rows, cols) = (7, 300);
    let x: Vec<f32> = (0..rows * cols).map(|i| (i % 13) as f32).collect();
    let xb = gpu.buffer(&x);
    let out = gpu.zeros::<f32>(rows);
    let p = gpu.pipeline(SRC, "row_sum", &[("T", "float".into())]).unwrap();
    let mut b = gpu.batch();
    // rows 1.. only, through a buffer offset
    b.groups(&p, &[xb.arg_at(cols), out.arg(), Arg::u32(cols as u32)], [rows - 1, 1, 1], [32, 1, 1]);
    b.run().unwrap();
    for r in 0..rows - 1 {
        let want: f32 = x[(r + 1) * cols..(r + 2) * cols].iter().sum();
        assert_eq!(out.as_slice()[r], want);
    }
}

#[test]
fn compile_errors_are_reported() {
    let gpu = Gpu::new().unwrap();
    let err = gpu.pipeline("kernel void broken() { undefined_thing(); }", "broken", &[]).err().unwrap();
    assert!(err.to_string().contains("compiling broken"), "{err}");
    assert!(gpu.pipeline(SRC, "missing", &[("T", "float".into())]).is_err());
}
