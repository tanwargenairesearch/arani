// 4-bit matmul for 5-16 rows (speculative verify, the drafter's block), ported from the Python
// engine's tinyengine/metal/qmv.py (README A9). y^T = W x^T in 8x8 tiles on the matrix units. In
// an 8x8 simdgroup matrix lane (fm, fn) holds row fm, columns fn and fn+1, which for a W tile are
// two adjacent 4-bit values of ONE weight word: each lane reads a word, unpacks two nibbles and
// writes them straight into its fragment. No threadgroup memory, no barriers.
//
// W in MLX's form (w = q * scale + bias, float32 scale and bias per group of GS). x [M, K] and
// y [M, N] float32; M <= 8 * MT. Rows past M reuse row M-1: column m of C depends only on column
// m of x, and padding columns are never written (FULL: M is a multiple of 8, no padding).
// N must be a multiple of 8 * TN. Grid: ceil(N / (8 * TN * NSG)) threadgroups of NSG * 32 threads.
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
kernel void sbmm_kperm(device const float* x [[buffer(0)]], device const uint* w [[buffer(1)]],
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
