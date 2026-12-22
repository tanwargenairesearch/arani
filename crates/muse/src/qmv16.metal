
// ---- muse: qmv16.metal (compiled after mlx/quantized.metal, whose helpers it calls)
//
// Adapted from MLX (https://github.com/ml-explore/mlx, mlx/backend/metal/kernels/quantized.h):
// Copyright © 2023-2024 Apple Inc., MIT License (mlx/LICENSE in this directory). See NOTICE.
//
// MLX's 4-bit matrix-vector kernels, qmv_fast_impl and qmv_impl (mlx/quantized.metal), for float
// activations and groups of 256, reading the checkpoint's own group parameters: Meta's half scale s
// and offset o per group (w = (q + o) * s), mapped, instead of MLX's float32 tables scale = float(s)
// and bias = float(s) * float(o) computed from them at load (mlx.rs, scales_and_biases). The rest is
// MLX's code line for line, calling MLX's own load_vector, qdot, load_vector_safe and qdot_safe, so
// each output is bit for bit what MLX computes from the tables:
// - scale = float(s): exact (every half is a float), the table's scale.
// - s * o, one float multiply: exact (two 11-bit significands fit float's 24, and no product of two
//   halves is subnormal as a float: the smallest is 2^-48), so the table's bias whatever the
//   rounding and whatever fast-math does to a single multiply.
// - qdot's scale * accum + sum * bias then sees the same two values, in the same expression, as from
//   the tables. What fast-math could do with them that it can't do with two loaded floats is factor
//   scale * accum + sum * (scale * o) into scale * (accum + sum * o), which rounds differently. It
//   can't: each lane uses the bias its neighbour formed (qmv16_bias: simd_shuffle_xor(s * o, 1)).
//   Lanes 2i and 2i + 1 read the same group of the same row (a lane's group is simd_lid / 16 in
//   qmv_fast, the same for all 32 lanes in qmv), hence the same bits, but the compiler can't see
//   through the exchange to a product of scale. The trick of smallbatch.metal's kperm_rows16.
// Every lane is active at the exchange: qmv_fast has no lane-dependent branch, and qmv's last block
// (`remaining > 0`) holds every lane when K is a multiple of 256 (the group; the host asserts it).
//
// x [T, K] and y [T, N] float32. Grid [T, ceil(N / 8)] threadgroups of 64 threads, 2 SIMD groups
// of 4 rows, as MLX launches qmv (mlx.rs); qmv16_fast takes K % 512 == 0 and N % 8 == 0, as MLX's
// qmv_fast. The *_many kernels run up to four matrices of the same x in one dispatch: their rows end
// to end, Ns[0] + Ns[1] + Ns[2] + Ns[3] of them (0 for a missing one), each a multiple of 8 so that
// a threadgroup's rows lie in one matrix, and each computed by the one-matrix kernel's code with the
// threadgroup's position in that matrix: the same values, bit for bit. k and v alone (N 256) are 32
// threadgroups each; with q and gate the grid fills the GPU.

#define QMV16_GROUP 256

// The bias of this lane's group, s * o, as lane ^ 1 formed it: the same bits (lanes 2i and 2i + 1
// share their group), out of the compiler's sight.
METAL_FUNC float qmv16_bias(float s, half o) {
  return simd_shuffle_xor(s * static_cast<float>(o), ushort(1));
}

// qmv_fast_impl<float, 256, 4> with half scales and offsets.
METAL_FUNC void qmv16_fast_impl(
    const device uint32_t* w,
    const device half* scales,
    const device half* offsets,
    const device float* x,
    device float* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    uint3 tid,
    uint simd_gid,
    uint simd_lid) {
  constexpr int group_size = QMV16_GROUP;
  constexpr int bits = 4;
  constexpr int packs_per_thread = bits == 2 ? 1 : 2;
  constexpr int num_simdgroups = 2;
  constexpr int results_per_simdgroup = 4;
  constexpr int pack_factor = get_pack_factor<bits, 32>();
  constexpr int bytes_per_pack = get_bytes_per_pack<bits, 32>();
  constexpr int values_per_thread = pack_factor * packs_per_thread;
  constexpr int block_size = values_per_thread * SIMD_SIZE;
  constexpr int scale_step_per_thread = group_size / values_per_thread;

  const device uint8_t* ws = (const device uint8_t*)w;

  typedef float U;

  thread U x_thread[values_per_thread];
  thread U result[results_per_simdgroup] = {0};

  // Adjust positions
  const int in_vec_size_w = in_vec_size * bytes_per_pack / pack_factor;
  const int in_vec_size_g = in_vec_size / group_size;
  const int out_row = tid.y * (num_simdgroups * results_per_simdgroup) +
      simd_gid * results_per_simdgroup;

  ws += out_row * in_vec_size_w + simd_lid * packs_per_thread * bytes_per_pack;
  scales += out_row * in_vec_size_g + simd_lid / scale_step_per_thread;
  offsets += out_row * in_vec_size_g + simd_lid / scale_step_per_thread;
  x += tid.x * in_vec_size + simd_lid * values_per_thread;
  y += tid.x * out_vec_size + out_row;

  for (int k = 0; k < in_vec_size; k += block_size) {
    U sum = load_vector<float, U, values_per_thread, bits>(x, x_thread);

    for (int row = 0; row < results_per_simdgroup; row++) {
      auto wl = (const device uint8_t*)(ws + row * in_vec_size_w);
      const device half* sl = scales + row * in_vec_size_g;
      const device half* ol = offsets + row * in_vec_size_g;

      U s = static_cast<U>(sl[0]);
      U b = qmv16_bias(s, ol[0]);
      result[row] += qdot<U, values_per_thread, bits>(wl, x_thread, s, b, sum);
    }

    ws += block_size * bytes_per_pack / pack_factor;
    scales += block_size / group_size;
    offsets += block_size / group_size;
    x += block_size;
  }

  for (int row = 0; row < results_per_simdgroup; row++) {
    result[row] = simd_sum(result[row]);
    if (simd_lid == 0) {
      y[row] = static_cast<float>(result[row]);
    }
  }
}

// qmv_impl<float, 256, 4> with half scales and offsets: any N (the last SIMD group's rows moved
// back to end at N; guarded rows below 8), K a multiple of the group.
METAL_FUNC void qmv16_impl(
    const device uint32_t* w,
    const device half* scales,
    const device half* offsets,
    const device float* x,
    device float* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    uint3 tid,
    uint simd_gid,
    uint simd_lid) {
  constexpr int group_size = QMV16_GROUP;
  constexpr int bits = 4;
  constexpr int num_simdgroups = 2;
  constexpr int results_per_simdgroup = 4;
  constexpr int packs_per_thread = 1;
  constexpr int pack_factor = get_pack_factor<bits, 32>();
  constexpr int bytes_per_pack = get_bytes_per_pack<bits, 32>();

  constexpr int values_per_thread = pack_factor * packs_per_thread;
  constexpr int block_size = values_per_thread * SIMD_SIZE;
  constexpr int scale_step_per_thread = group_size / values_per_thread;

  const device uint8_t* ws = (const device uint8_t*)w;

  typedef float U;

  thread U x_thread[values_per_thread];
  thread U result[results_per_simdgroup] = {0};

  // Adjust positions
  const int in_vec_size_w = in_vec_size * bytes_per_pack / pack_factor;
  const int in_vec_size_g = in_vec_size / group_size;
  const int out_row = tid.y * (num_simdgroups * results_per_simdgroup) +
      simd_gid * results_per_simdgroup;
  const int used_out_row = min(out_vec_size - results_per_simdgroup, out_row);

  if (out_row >= out_vec_size) {
    return;
  }

  // In this case we need to properly guard all our reads because there isn't
  // even 1 tile in the matrix
  if (out_vec_size < (num_simdgroups * results_per_simdgroup)) {
    ws +=
        out_row * in_vec_size_w + simd_lid * packs_per_thread * bytes_per_pack;
    scales += out_row * in_vec_size_g + simd_lid / scale_step_per_thread;
    offsets += out_row * in_vec_size_g + simd_lid / scale_step_per_thread;
    x += tid.x * in_vec_size + simd_lid * values_per_thread;
    y += tid.x * out_vec_size + out_row;

    int k = 0;
    for (; k < in_vec_size - block_size; k += block_size) {
      U sum = load_vector<float, U, values_per_thread, bits>(x, x_thread);

      for (int row = 0;
           row < results_per_simdgroup && out_row + row < out_vec_size;
           row++) {
        auto wl = (const device uint8_t*)(ws + row * in_vec_size_w);
        const device half* sl = scales + row * in_vec_size_g;
        const device half* ol = offsets + row * in_vec_size_g;

        U s = static_cast<U>(sl[0]);
        U b = qmv16_bias(s, ol[0]);
        result[row] +=
            qdot<U, values_per_thread, bits>(wl, x_thread, s, b, sum);
      }

      ws += block_size * bytes_per_pack / pack_factor;
      scales += block_size / group_size;
      offsets += block_size / group_size;
      x += block_size;
    }
    const int remaining = clamp(
        static_cast<int>(in_vec_size - k - simd_lid * values_per_thread),
        0,
        values_per_thread);
    if (remaining > 0) {
      U sum = load_vector_safe<float, U, values_per_thread, bits>(
          x, x_thread, remaining);

      for (int row = 0;
           row < results_per_simdgroup && out_row + row < out_vec_size;
           row++) {
        auto wl = (const device uint8_t*)(ws + row * in_vec_size_w);
        const device half* sl = scales + row * in_vec_size_g;
        const device half* ol = offsets + row * in_vec_size_g;

        U s = static_cast<U>(sl[0]);
        U b = qmv16_bias(s, ol[0]);
        result[row] += qdot_safe<U, values_per_thread, bits>(
            wl, x_thread, s, b, sum, remaining);
      }
    }

    for (int row = 0;
         row < results_per_simdgroup && out_row + row < out_vec_size;
         row++) {
      result[row] = simd_sum(result[row]);
      if (simd_lid == 0) {
        y[row] = static_cast<float>(result[row]);
      }
    }
  }

  // In this case the last tile is moved back to redo some output values
  else {
    ws += used_out_row * in_vec_size_w +
        simd_lid * packs_per_thread * bytes_per_pack;
    scales += used_out_row * in_vec_size_g + simd_lid / scale_step_per_thread;
    offsets += used_out_row * in_vec_size_g + simd_lid / scale_step_per_thread;
    x += tid.x * in_vec_size + simd_lid * values_per_thread;
    y += tid.x * out_vec_size + used_out_row;

    int k = 0;
    for (; k < in_vec_size - block_size; k += block_size) {
      U sum = load_vector<float, U, values_per_thread, bits>(x, x_thread);

      for (int row = 0; row < results_per_simdgroup; row++) {
        auto wl = (const device uint8_t*)(ws + row * in_vec_size_w);
        const device half* sl = scales + row * in_vec_size_g;
        const device half* ol = offsets + row * in_vec_size_g;

        U s = static_cast<U>(sl[0]);
        U b = qmv16_bias(s, ol[0]);
        result[row] +=
            qdot<U, values_per_thread, bits>(wl, x_thread, s, b, sum);
      }

      ws += block_size * bytes_per_pack / pack_factor;
      scales += block_size / group_size;
      offsets += block_size / group_size;
      x += block_size;
    }
    const int remaining = clamp(
        static_cast<int>(in_vec_size - k - simd_lid * values_per_thread),
        0,
        values_per_thread);
    if (remaining > 0) {
      U sum = load_vector_safe<float, U, values_per_thread, bits>(
          x, x_thread, remaining);

      for (int row = 0; row < results_per_simdgroup; row++) {
        auto wl = (const device uint8_t*)(ws + row * in_vec_size_w);
        const device half* sl = scales + row * in_vec_size_g;
        const device half* ol = offsets + row * in_vec_size_g;

        U s = static_cast<U>(sl[0]);
        U b = qmv16_bias(s, ol[0]);
        result[row] += qdot_safe<U, values_per_thread, bits>(
            wl, x_thread, s, b, sum, remaining);
      }
    }
    for (int row = 0; row < results_per_simdgroup; row++) {
      result[row] = simd_sum(result[row]);
      if (simd_lid == 0) {
        y[row] = static_cast<float>(result[row]);
      }
    }
  }
}

// One matrix: MLX's affine_qmv_fast / affine_qmv (batched = false) with half parameters in
// buffers 1 and 2.
#define QMV16_ONE(name, impl)                                                \
  [[kernel]] void name(                                                      \
      const device uint32_t* w [[buffer(0)]],                                \
      const device half* scales [[buffer(1)]],                               \
      const device half* offsets [[buffer(2)]],                              \
      const device float* x [[buffer(3)]],                                   \
      device float* y [[buffer(4)]],                                         \
      const constant int& in_vec_size [[buffer(5)]],                         \
      const constant int& out_vec_size [[buffer(6)]],                        \
      uint3 tid [[threadgroup_position_in_grid]],                            \
      uint simd_gid [[simdgroup_index_in_threadgroup]],                      \
      uint simd_lid [[thread_index_in_simdgroup]]) {                         \
    impl(w, scales, offsets, x, y, in_vec_size, out_vec_size, tid, simd_gid, \
         simd_lid);                                                          \
  }

// Up to four matrices of the same x: tid.y counts threadgroups of 8 rows over the matrices' rows end
// to end; g is the threadgroup's position in its matrix, as the one-matrix kernel would have it.
#define QMV16_MANY(name, impl)                                                   \
  [[kernel]] void name(                                                          \
      const device float* x [[buffer(0)]],                                       \
      const device uint32_t* w0 [[buffer(1)]],                                   \
      const device half* s0 [[buffer(2)]],                                       \
      const device half* o0 [[buffer(3)]],                                       \
      device float* y0 [[buffer(4)]],                                            \
      const device uint32_t* w1 [[buffer(5)]],                                   \
      const device half* s1 [[buffer(6)]],                                       \
      const device half* o1 [[buffer(7)]],                                       \
      device float* y1 [[buffer(8)]],                                            \
      const device uint32_t* w2 [[buffer(9)]],                                   \
      const device half* s2 [[buffer(10)]],                                      \
      const device half* o2 [[buffer(11)]],                                      \
      device float* y2 [[buffer(12)]],                                           \
      const device uint32_t* w3 [[buffer(13)]],                                  \
      const device half* s3 [[buffer(14)]],                                      \
      const device half* o3 [[buffer(15)]],                                      \
      device float* y3 [[buffer(16)]],                                           \
      const constant int& in_vec_size [[buffer(17)]],                            \
      const constant int* Ns [[buffer(18)]],                                     \
      uint3 tid [[threadgroup_position_in_grid]],                                \
      uint simd_gid [[simdgroup_index_in_threadgroup]],                          \
      uint simd_lid [[thread_index_in_simdgroup]]) {                             \
    uint3 g = tid;                                                               \
    if (g.y < uint(Ns[0]) / 8) {                                                 \
      impl(w0, s0, o0, x, y0, in_vec_size, Ns[0], g, simd_gid, simd_lid);        \
      return;                                                                    \
    }                                                                            \
    g.y -= uint(Ns[0]) / 8;                                                      \
    if (g.y < uint(Ns[1]) / 8) {                                                 \
      impl(w1, s1, o1, x, y1, in_vec_size, Ns[1], g, simd_gid, simd_lid);        \
      return;                                                                    \
    }                                                                            \
    g.y -= uint(Ns[1]) / 8;                                                      \
    if (g.y < uint(Ns[2]) / 8) {                                                 \
      impl(w2, s2, o2, x, y2, in_vec_size, Ns[2], g, simd_gid, simd_lid);        \
      return;                                                                    \
    }                                                                            \
    g.y -= uint(Ns[2]) / 8;                                                      \
    if (g.y < uint(Ns[3]) / 8) {                                                 \
      impl(w3, s3, o3, x, y3, in_vec_size, Ns[3], g, simd_gid, simd_lid);        \
    }                                                                            \
  }

QMV16_ONE(qmv16_fast, qmv16_fast_impl)
QMV16_ONE(qmv16, qmv16_impl)
QMV16_MANY(qmv16_fast_many, qmv16_fast_impl)
QMV16_MANY(qmv16_many, qmv16_impl)
