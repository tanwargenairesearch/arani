// 4-bit matmul for 5-16 rows (speculative verify, the drafter's block), ported from the Python
// engine's tinyengine/metal/qmv.py (README A9). y^T = W x^T in 8x8 tiles on the matrix units. In
// an 8x8 simdgroup matrix lane (fm, fn) holds row fm, columns fn and fn+1, which for a W tile are
// two adjacent 4-bit values of ONE weight word: each lane reads a word, unpacks two nibbles and
// writes them straight into its fragment. No threadgroup memory, no barriers.
//
// W in MLX's form (w = q * scale + bias, float32 scale and bias per group of GS; the *16 kernels
// take Meta's half scale and offset instead and compute the same values, kperm_rows16). x [M, K] and
// y [M, N] float32; M <= 8 * MT. Rows past M reuse row M-1: column m of C depends only on column
// m of x, and padding columns are never written (FULL: M is a multiple of 8, no padding).
// N must be a multiple of 8 * TN. Grid: ceil(N / (8 * TN * NSG)) threadgroups of NSG * 32 threads
// (sbmm_kperm4: of the summed N).
//
// Defines: MT (8-row tiles of x), FULL, NSG, TN (8-row tiles of W per SIMD group), GS.

#define LANE_LAYOUT                                              \
    uint qid = lane / 4;                                         \
    uint fm = (qid & 4) + ((lane / 2) % 4); /* fragment row */   \
    uint fn = (qid & 2) * 2 + (lane % 2) * 2; /* columns fn, fn+1 */

#define STORE                                                                   \
    for (int t = 0; t < TN; t++)                                                \
        for (int a = 0; a < MT; a++) {                                          \
            uint n = nbase + t * 8 + fm, m0 = a * 8 + fn;                       \
            if (m0 < M) y[ulong(m0) * N + n] = C[t][a].thread_elements()[0];    \
            if (m0 + 1 < M) y[ulong(m0 + 1) * N + n] = C[t][a].thread_elements()[1]; \
        }

// K in steps of 8: A[n][k] = W[n][k0 + k], B[k][m] = x[m][k0 + k]. For 9-16 rows.
kernel void sbmm(device const float* x [[buffer(0)]], device const uint* w [[buffer(1)]],
                 device const float* scales [[buffer(2)]], device const float* biases [[buffer(3)]],
                 device float* y [[buffer(4)]], constant uint& K [[buffer(5)]], constant uint& N [[buffer(6)]],
                 constant uint& M [[buffer(7)]], uint tg [[threadgroup_position_in_grid]],
                 uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    LANE_LAYOUT
    uint KW = K / 8, NG = K / GS;
    uint nbase = (tg * NSG + sg) * TN * 8;
    if (nbase >= N) return;
    simdgroup_float8x8 C[TN][MT];
    for (int t = 0; t < TN; t++) for (int a = 0; a < MT; a++) C[t][a] = simdgroup_float8x8(0.0f);
    ulong xo0[MT], xo1[MT];
    for (int a = 0; a < MT; a++) {
        uint m0 = a * 8 + fn;
        xo0[a] = ulong(FULL ? m0 : min(m0, M - 1)) * K + fm;
        xo1[a] = ulong(FULL ? m0 + 1 : min(m0 + 1, M - 1)) * K + fm;
    }
    for (uint k0 = 0; k0 < K; k0 += 8) {
        simdgroup_float8x8 Bx[MT];
        for (int a = 0; a < MT; a++) {
            Bx[a].thread_elements()[0] = x[xo0[a] + k0];
            Bx[a].thread_elements()[1] = x[xo1[a] + k0];
        }
        uint g = k0 / GS;
        for (int t = 0; t < TN; t++) {
            uint n = nbase + t * 8 + fm;
            uint wv = w[ulong(n) * KW + k0 / 8];
            float s = scales[n * NG + g], b = biases[n * NG + g];
            simdgroup_float8x8 Aw;
            Aw.thread_elements()[0] = float((wv >> (4 * fn)) & 0xFu) * s + b;
            Aw.thread_elements()[1] = float((wv >> (4 * (fn + 1))) & 0xFu) * s + b;
            for (int a = 0; a < MT; a++) simdgroup_multiply_accumulate(C[t][a], Aw, Bx[a], C[t][a]);
        }
    }
    STORE
}

// The same with K permuted inside 32-value chunks: MMA step j of chunk c uses k = c + 4 kk + j for
// fragment index kk, in both W and x. A lane then reads one weight word per chunk (nibbles j and
// 4+j over the 4 steps), one float4 of x per row, and one scale and bias. For 5-8 rows.
// One SIMD group's TN * 8 rows of W from nbase. Inlined into sbmm_kperm and sbmm_kperm4, so one
// matrix computes the same values the same way in either.
inline void kperm_rows(device const float* x, device const uint* w, device const float* scales,
                       device const float* biases, device float* y, uint K, uint N, uint M, uint nbase, uint lane) {
    LANE_LAYOUT
    uint KW = K / 8, NG = K / GS;
    simdgroup_float8x8 C[TN][MT];
    for (int t = 0; t < TN; t++) for (int a = 0; a < MT; a++) C[t][a] = simdgroup_float8x8(0.0f);
    ulong xo0[MT], xo1[MT];
    for (int a = 0; a < MT; a++) {
        uint m0 = a * 8 + fn;
        xo0[a] = ulong(FULL ? m0 : min(m0, M - 1)) * K + 4 * fm;
        xo1[a] = ulong(FULL ? m0 + 1 : min(m0 + 1, M - 1)) * K + 4 * fm;
    }
    for (uint c = 0; c < K; c += 32) {
        uint g = c / GS; // a chunk never straddles a group (GS % 32 == 0)
        uint wv[TN];
        float s[TN], b[TN];
        for (int t = 0; t < TN; t++) {
            uint n = nbase + t * 8 + fm;
            wv[t] = w[ulong(n) * KW + c / 8 + fn / 2];
            s[t] = scales[n * NG + g];
            b[t] = biases[n * NG + g];
        }
        float4 xa[MT], xb[MT];
        for (int a = 0; a < MT; a++) {
            xa[a] = *(device const float4*)(x + xo0[a] + c);
            xb[a] = *(device const float4*)(x + xo1[a] + c);
        }
        for (int j = 0; j < 4; j++) {
            simdgroup_float8x8 Bx[MT];
            for (int a = 0; a < MT; a++) {
                Bx[a].thread_elements()[0] = xa[a][j];
                Bx[a].thread_elements()[1] = xb[a][j];
            }
            for (int t = 0; t < TN; t++) {
                simdgroup_float8x8 Aw;
                Aw.thread_elements()[0] = float((wv[t] >> (4 * j)) & 0xFu) * s[t] + b[t];
                Aw.thread_elements()[1] = float((wv[t] >> (16 + 4 * j)) & 0xFu) * s[t] + b[t];
                for (int a = 0; a < MT; a++) simdgroup_multiply_accumulate(C[t][a], Aw, Bx[a], C[t][a]);
            }
        }
    }
    STORE
}

kernel void sbmm_kperm(device const float* x [[buffer(0)]], device const uint* w [[buffer(1)]],
                       device const float* scales [[buffer(2)]], device const float* biases [[buffer(3)]],
                       device float* y [[buffer(4)]], constant uint& K [[buffer(5)]], constant uint& N [[buffer(6)]],
                       constant uint& M [[buffer(7)]], uint tg [[threadgroup_position_in_grid]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint nbase = (tg * NSG + sg) * TN * 8;
    if (nbase >= N) return;
    kperm_rows(x, w, scales, biases, y, K, N, M, nbase, lane);
}

// Up to four matrices of the same x in one dispatch (an attention layer's q, k, v and gate; an
// MLP's gate and up): their rows end to end, Ns.x + Ns.y + Ns.z + Ns.w of them (0 for a missing
// one), each a multiple of 8 * TN so that a SIMD group's rows lie in one matrix. k and v alone are
// 8 threadgroups each for 20 GPU cores; together with q and gate the grid is full.
kernel void sbmm_kperm4(device const float* x [[buffer(0)]],
                        device const uint* w0 [[buffer(1)]], device const float* s0 [[buffer(2)]],
                        device const float* b0 [[buffer(3)]], device float* y0 [[buffer(4)]],
                        device const uint* w1 [[buffer(5)]], device const float* s1 [[buffer(6)]],
                        device const float* b1 [[buffer(7)]], device float* y1 [[buffer(8)]],
                        device const uint* w2 [[buffer(9)]], device const float* s2 [[buffer(10)]],
                        device const float* b2 [[buffer(11)]], device float* y2 [[buffer(12)]],
                        device const uint* w3 [[buffer(13)]], device const float* s3 [[buffer(14)]],
                        device const float* b3 [[buffer(15)]], device float* y3 [[buffer(16)]],
                        constant uint& K [[buffer(17)]], constant uint4& Ns [[buffer(18)]], constant uint& M [[buffer(19)]],
                        uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    uint n = (tg * NSG + sg) * TN * 8;
    if (n < Ns.x) { kperm_rows(x, w0, s0, b0, y0, K, Ns.x, M, n, lane); return; }
    n -= Ns.x;
    if (n < Ns.y) { kperm_rows(x, w1, s1, b1, y1, K, Ns.y, M, n, lane); return; }
    n -= Ns.y;
    if (n < Ns.z) { kperm_rows(x, w2, s2, b2, y2, K, Ns.z, M, n, lane); return; }
    n -= Ns.z;
    if (n < Ns.w) kperm_rows(x, w3, s3, b3, y3, K, Ns.w, M, n, lane);
}

// kperm_rows from the checkpoint's own group parameters: Meta's half scale and offset (w = (q +
// offset) * scale), mapped, instead of MLX's float32 scale and bias tables computed from them at
// load. Half the bytes, and read once per group of GS columns rather than once per 32-column chunk.
// Each value is bit for bit what kperm_rows computes from the tables (mlx.rs scales_and_biases):
// - scale: float(half) is exact, the table's scale.
// - bias = scale * offset, one float multiply: exact (two 11-bit significands fit float's 24, and
//   no product of halves is subnormal as a float), so the table's bias whatever the rounding.
// - weight = q * scale + bias, written as kperm_rows writes it. q * scale is exact too (4 bits by
//   11), so fusing the two into an fma (fast-math may) gives the same rounded sum. What fast-math
//   could also do is factor q * s + s * o into (q + o) * s, which rounds q + o first (inexact for a
//   small offset with low bits set). It can't: the bias each lane uses is the one lane ^ 1
//   computed (simd_shuffle_xor), from the same row (lanes 2i and 2i + 1 differ only in fn), hence
//   the same bits, but the compiler can't see through the exchange to a product of s.
// The rest, chunk for chunk, is kperm_rows's: the same MMAs in the same order. K % GS == 0.
inline void kperm_rows16(device const float* x, device const uint* w, device const half* scales,
                         device const half* offsets, device float* y, uint K, uint N, uint M, uint nbase,
                         uint lane) {
    LANE_LAYOUT
    uint KW = K / 8, NG = K / GS;
    simdgroup_float8x8 C[TN][MT];
    for (int t = 0; t < TN; t++) for (int a = 0; a < MT; a++) C[t][a] = simdgroup_float8x8(0.0f);
    ulong xo0[MT], xo1[MT];
    for (int a = 0; a < MT; a++) {
        uint m0 = a * 8 + fn;
        xo0[a] = ulong(FULL ? m0 : min(m0, M - 1)) * K + 4 * fm;
        xo1[a] = ulong(FULL ? m0 + 1 : min(m0 + 1, M - 1)) * K + 4 * fm;
    }
    for (uint g = 0; g < NG; g++) {
        float s[TN], b[TN];
        for (int t = 0; t < TN; t++) {
            uint i = (nbase + t * 8 + fm) * NG + g;
            s[t] = float(scales[i]);
            b[t] = simd_shuffle_xor(s[t] * float(offsets[i]), 1);
        }
        for (uint c = g * GS; c < g * GS + GS; c += 32) {
            uint wv[TN];
            for (int t = 0; t < TN; t++) {
                uint n = nbase + t * 8 + fm;
                wv[t] = w[ulong(n) * KW + c / 8 + fn / 2];
            }
            float4 xa[MT], xb[MT];
            for (int a = 0; a < MT; a++) {
                xa[a] = *(device const float4*)(x + xo0[a] + c);
                xb[a] = *(device const float4*)(x + xo1[a] + c);
            }
            for (int j = 0; j < 4; j++) {
                simdgroup_float8x8 Bx[MT];
                for (int a = 0; a < MT; a++) {
                    Bx[a].thread_elements()[0] = xa[a][j];
                    Bx[a].thread_elements()[1] = xb[a][j];
                }
                for (int t = 0; t < TN; t++) {
                    simdgroup_float8x8 Aw;
                    Aw.thread_elements()[0] = float((wv[t] >> (4 * j)) & 0xFu) * s[t] + b[t];
                    Aw.thread_elements()[1] = float((wv[t] >> (16 + 4 * j)) & 0xFu) * s[t] + b[t];
                    for (int a = 0; a < MT; a++) simdgroup_multiply_accumulate(C[t][a], Aw, Bx[a], C[t][a]);
                }
            }
        }
    }
    STORE
}

// sbmm_kperm and sbmm_kperm4 from half scales and offsets (buffers 2 and 3, 6 and 7, ...).
kernel void sbmm_kperm16(device const float* x [[buffer(0)]], device const uint* w [[buffer(1)]],
                         device const half* scales [[buffer(2)]], device const half* offsets [[buffer(3)]],
                         device float* y [[buffer(4)]], constant uint& K [[buffer(5)]], constant uint& N [[buffer(6)]],
                         constant uint& M [[buffer(7)]], uint tg [[threadgroup_position_in_grid]],
                         uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint nbase = (tg * NSG + sg) * TN * 8;
    if (nbase >= N) return;
    kperm_rows16(x, w, scales, offsets, y, K, N, M, nbase, lane);
}

kernel void sbmm_kperm4_16(device const float* x [[buffer(0)]],
                           device const uint* w0 [[buffer(1)]], device const half* s0 [[buffer(2)]],
                           device const half* o0 [[buffer(3)]], device float* y0 [[buffer(4)]],
                           device const uint* w1 [[buffer(5)]], device const half* s1 [[buffer(6)]],
                           device const half* o1 [[buffer(7)]], device float* y1 [[buffer(8)]],
                           device const uint* w2 [[buffer(9)]], device const half* s2 [[buffer(10)]],
                           device const half* o2 [[buffer(11)]], device float* y2 [[buffer(12)]],
                           device const uint* w3 [[buffer(13)]], device const half* s3 [[buffer(14)]],
                           device const half* o3 [[buffer(15)]], device float* y3 [[buffer(16)]],
                           constant uint& K [[buffer(17)]], constant uint4& Ns [[buffer(18)]], constant uint& M [[buffer(19)]],
                           uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    uint n = (tg * NSG + sg) * TN * 8;
    if (n < Ns.x) { kperm_rows16(x, w0, s0, o0, y0, K, Ns.x, M, n, lane); return; }
    n -= Ns.x;
    if (n < Ns.y) { kperm_rows16(x, w1, s1, o1, y1, K, Ns.y, M, n, lane); return; }
    n -= Ns.y;
    if (n < Ns.z) { kperm_rows16(x, w2, s2, o2, y2, K, Ns.z, M, n, lane); return; }
    n -= Ns.z;
    if (n < Ns.w) kperm_rows16(x, w3, s3, o3, y3, K, Ns.w, M, n, lane);
}
