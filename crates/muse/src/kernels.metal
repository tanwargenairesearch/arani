// Muse decoder kernels. Activations are float32; weights are Meta's packed INT4 as stored in the
// checkpoint: codes two per byte (low nibble = even column), fp16 scale and offset per group of 256
// along K, w = (q + offset) * scale.
//
// Defines: D (head_dim, a multiple of 64), R, NSG and TB (qmv), SGM, SGN, FM and FN (qmm), MODE and
// RESID (rms_norm), NU (rms_norm_add_norm: elements per step of its elementwise passes), KVT (the
// KV cache's element type: float or bfloat), EMBED_NORM (embed), QKW (qk_norm_rope: a weight per
// element, the DFlash drafter's q/k norms), T16 (to16, from16: half or bfloat).
//
// The fused kernels (rms_norm_add_norm, qk_norm_rope_store; Muse::fuse_norms) must give the bits of
// the kernels they replace. Fast math may reassociate a product of three or more factors, ordering
// them by where each value is loaded or computed. So they share those kernels' reductions and
// per-row code (norm_inv, qk_row), and where they compute an element themselves they load it as
// the kernel it replaces does: after the row's 1 / rms, the activation before the weight.

#define GROUP 256  // one group = 32 uint32 words = one word per lane of a SIMD group

// Sum over a threadgroup of `nsg` SIMD groups; every thread gets the total.
inline float tg_sum(float v, threadgroup float* scratch, uint sg, uint lane, uint nsg) {
    v = simd_sum(v);
    if (lane == 0) scratch[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint i = 0; i < nsg; i++) total += scratch[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

// Row ids[t] of the 4-bit embedding table, dequantized, then with EMBED_NORM RMS-normalized (no
// weight). The DFlash drafter embeds its block with the same table, without the norm.
kernel void embed(device const uchar* codes [[buffer(0)]], device const half* scales [[buffer(1)]],
                  device const half* offsets [[buffer(2)]], device const int* ids [[buffer(3)]],
                  device float* out [[buffer(4)]], constant uint& K [[buffer(5)]], constant float& eps [[buffer(6)]],
                  uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                  uint nt [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                  uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scratch[32];
    ulong row = ulong(ids[t]);
    uint G = K / GROUP;
    device const uchar* c = codes + row * (K / 2);
    device float* o = out + ulong(t) * K;
    float ss = 0.0f;
    for (uint k = tid; k < K; k += nt) {
        float q = float((c[k / 2] >> ((k & 1) * 4)) & 0xF);
        float w = (q + float(offsets[row * G + k / GROUP])) * float(scales[row * G + k / GROUP]);
        o[k] = w;
        ss += w * w;
    }
    if (!EMBED_NORM) return;
    float inv = rsqrt(tg_sum(ss, scratch, sg, lane, nt / 32) / float(K) + eps);
    for (uint k = tid; k < K; k += nt) o[k] *= inv;
}

// rms_norm's 1 / rms of the row xr: each thread sums the squares of elements tid, tid + nt, ... in
// that order, then tg_sum. rms_norm_add_norm runs it too, so its sums are rms_norm's bits. n and eps
// by reference, so they load where rms_norm loaded them.
inline float norm_inv(device const float* xr, constant uint& n, constant float& eps, threadgroup float* scratch,
                      uint tid, uint nt, uint sg, uint lane) {
    float ss = 0.0f;
    for (uint k = tid; k < n; k += nt) ss += xr[k] * xr[k];
    return rsqrt(tg_sum(ss, scratch, sg, lane, nt / 32) / float(n) + eps);
}

// out = norm(x) [* weight], or with RESID: out += norm(x) [* weight] (out holds the residual stream).
// MODE 0: no weight; 1: (1 + w), Muse's centered norms; 2: w.
kernel void rms_norm(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]],
                     device float* out [[buffer(2)]], constant uint& n [[buffer(3)]], constant float& eps [[buffer(4)]],
                     uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                     uint nt [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scratch[32];
    device const float* xr = x + ulong(t) * n;
    device float* o = out + ulong(t) * n;
    float inv = norm_inv(xr, n, eps, scratch, tid, nt, sg, lane);
    for (uint k = tid; k < n; k += nt) {
        float y = xr[k] * inv;
        if (MODE == 1) y *= 1.0f + w[k];
        if (MODE == 2) y *= w[k];
        o[k] = RESID ? o[k] + y : y;
    }
}

// x += norm(a) * (1 + w1), then h = norm(x) * (1 + w2): rms_norm with MODE 1 and RESID, then with
// MODE 1, as one dispatch (Muse::fuse_norms: a post-norm's residual add and the norm after it). One
// threadgroup per row, as many threads as rms_norm's (the sums depend on it); the same bits as the
// two dispatches. A thread takes the same elements in both halves, so it reads back only the x it
// wrote. The elementwise passes take NU elements a step, loading them all before computing any, so
// a step waits on memory once where rms_norm waits per element; the sums are norm_inv's, unchanged.
kernel void rms_norm_add_norm(device const float* a [[buffer(0)]], device const float* w1 [[buffer(1)]],
                              device float* x [[buffer(2)]], device const float* w2 [[buffer(3)]],
                              device float* h [[buffer(4)]], constant uint& n [[buffer(5)]],
                              constant float& eps1 [[buffer(6)]], constant float& eps2 [[buffer(7)]],
                              uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                              uint nt [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scratch[32];
    device const float* ar = a + ulong(t) * n;
    device float* xr = x + ulong(t) * n;
    device float* hr = h + ulong(t) * n;
    float inv = norm_inv(ar, n, eps1, scratch, tid, nt, sg, lane);
    uint k = tid;
    for (; k + (NU - 1) * nt < n; k += NU * nt) {
        float av[NU], wv[NU], xv[NU];
        for (int u = 0; u < NU; u++) av[u] = ar[k + u * nt];
        for (int u = 0; u < NU; u++) wv[u] = w1[k + u * nt];
        for (int u = 0; u < NU; u++) xv[u] = xr[k + u * nt];
        for (int u = 0; u < NU; u++) {
            float y = av[u] * inv;
            y *= 1.0f + wv[u];
            xr[k + u * nt] = xv[u] + y;
        }
    }
    for (; k < n; k += nt) {
        float y = ar[k] * inv;
        y *= 1.0f + w1[k];
        xr[k] = xr[k] + y;
    }
    inv = norm_inv(xr, n, eps2, scratch, tid, nt, sg, lane);
    k = tid;
    for (; k + (NU - 1) * nt < n; k += NU * nt) {
        float xv[NU], wv[NU];
        for (int u = 0; u < NU; u++) xv[u] = xr[k + u * nt];
        for (int u = 0; u < NU; u++) wv[u] = w2[k + u * nt];
        for (int u = 0; u < NU; u++) {
            float y = xv[u] * inv;
            y *= 1.0f + wv[u];
            hr[k + u * nt] = y;
        }
    }
    for (; k < n; k += nt) {
        float y = xr[k] * inv;
        y *= 1.0f + w2[k];
        hr[k] = y;
    }
}

// y[t][n] = sum_k W[n][k] x[t][k], W in Meta's 4-bit format. A SIMD group computes R rows for TB
// tokens: in each 256-wide group, lane l reads code word l of every row (8 codes), decodes it once,
// and applies it to x[t][8l .. 8l+7] of all TB tokens. So weights are read once per TB tokens.
// The group's scale and offset are the same across the SIMD group: acc += s * (sum q x + o * sum x).
// Grid: (ceil(N / (R * NSG)), ceil(T / TB)) threadgroups of NSG * 32 threads.
kernel void qmv(device const uint* codes [[buffer(0)]], device const half* scales [[buffer(1)]],
                device const half* offsets [[buffer(2)]], device const float* x [[buffer(3)]],
                device float* y [[buffer(4)]], constant uint& N [[buffer(5)]], constant uint& K [[buffer(6)]],
                constant uint& T [[buffer(7)]], uint2 tg [[threadgroup_position_in_grid]],
                uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint n0 = (tg.x * NSG + sg) * R;
    if (n0 >= N) return;
    uint t0 = tg.y * TB;
    uint KW = K / 8, G = K / GROUP;
    float acc[R][TB];
    for (int r = 0; r < R; r++) for (int b = 0; b < TB; b++) acc[r][b] = 0.0f;
    for (uint g = 0; g < G; g++) {
        uint w = g * 32 + lane;
        float4 xa[TB], xb[TB];
        float xs[TB];
        for (int b = 0; b < TB; b++) {
            device const float* xt = x + ulong(min(t0 + b, T - 1)) * K + w * 8;  // rows past T: computed, not written
            xa[b] = *(device const float4*)xt;
            xb[b] = *(device const float4*)(xt + 4);
            xs[b] = xa[b].x + xa[b].y + xa[b].z + xa[b].w + xb[b].x + xb[b].y + xb[b].z + xb[b].w;
        }
        for (int r = 0; r < R; r++) {
            uint n = n0 + r;
            if (n >= N) break;
            uint c = codes[ulong(n) * KW + w];
            float4 qa = float4(float(c & 0xF), float((c >> 4) & 0xF), float((c >> 8) & 0xF), float((c >> 12) & 0xF));
            float4 qb = float4(float((c >> 16) & 0xF), float((c >> 20) & 0xF), float((c >> 24) & 0xF), float(c >> 28));
            float s = float(scales[ulong(n) * G + g]), o = float(offsets[ulong(n) * G + g]);
            for (int b = 0; b < TB; b++) acc[r][b] += s * (dot(qa, xa[b]) + dot(qb, xb[b]) + o * xs[b]);
        }
    }
    for (int r = 0; r < R; r++) {
        for (int b = 0; b < TB; b++) {
            float v = simd_sum(acc[r][b]);
            if (lane == 0 && n0 + r < N && t0 + b < T) y[ulong(t0 + b) * N + n0 + r] = v;
        }
    }
}

// y = x W^T for many tokens (prefill): tiles of BM tokens x BN rows of W, BK = 32 of K at a time.
// The threads copy the x tile and the dequantized W tile into threadgroup memory, then each of the
// SGM x SGN SIMD groups multiplies its FM x FN 8x8 fragments with the matrix units. A weight is
// read once per BM tokens (qmv: once per TB). Rows past T are computed from row T-1 and dropped.
// Grid: (ceil(N / BN), ceil(T / BM)) threadgroups of SGM * SGN * 32 threads.
kernel void qmm(device const uint* codes [[buffer(0)]], device const half* scales [[buffer(1)]],
                device const half* offsets [[buffer(2)]], device const float* x [[buffer(3)]],
                device float* y [[buffer(4)]], constant uint& N [[buffer(5)]], constant uint& K [[buffer(6)]],
                constant uint& T [[buffer(7)]], uint2 tg [[threadgroup_position_in_grid]],
                uint sg [[simdgroup_index_in_threadgroup]], uint tid [[thread_index_in_threadgroup]]) {
    constexpr int BM = SGM * FM * 8, BN = SGN * FN * 8, BK = 32, NT = SGM * SGN * 32, LD = BK + 4;
    constexpr int TILES = (BM + BN) * LD, OUT = BM * BN;
    threadgroup float smem[TILES > OUT ? TILES : OUT];
    threadgroup float* xs = smem;           // [BM][LD]
    threadgroup float* ws = smem + BM * LD; // [BN][LD]
    uint n0 = tg.x * BN, t0 = tg.y * BM;
    uint KW = K / 8, G = K / GROUP;
    int sm = int(sg) / SGN, sn = int(sg) % SGN;
    simdgroup_float8x8 acc[FM][FN];
    for (int i = 0; i < FM; i++)
        for (int j = 0; j < FN; j++) acc[i][j] = simdgroup_float8x8(0.0f);
    for (uint k0 = 0; k0 < K; k0 += BK) {
        for (int i = int(tid); i < BM * BK / 4; i += NT) {
            int r = i / (BK / 4), c = (i % (BK / 4)) * 4;
            uint t = min(t0 + uint(r), T - 1);
            *(threadgroup float4*)(xs + r * LD + c) = *(device const float4*)(x + ulong(t) * K + k0 + c);
        }
        uint g = k0 / GROUP;
        for (int i = int(tid); i < BN * BK / 8; i += NT) {
            int r = i / (BK / 8), wd = i % (BK / 8);
            uint n = min(n0 + uint(r), N - 1);
            uint c = codes[ulong(n) * KW + k0 / 8 + wd];
            float s = float(scales[ulong(n) * G + g]), o = float(offsets[ulong(n) * G + g]) * s;
            threadgroup float* dst = ws + r * LD + wd * 8;
            for (int j = 0; j < 8; j++) dst[j] = fma(float((c >> (4 * j)) & 0xF), s, o);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int kk = 0; kk < BK; kk += 8) {
            simdgroup_float8x8 a[FM], b[FN];
            for (int i = 0; i < FM; i++) simdgroup_load(a[i], xs + (sm * FM * 8 + i * 8) * LD + kk, LD);
            for (int j = 0; j < FN; j++) simdgroup_load(b[j], ws + (sn * FN * 8 + j * 8) * LD + kk, LD, ulong2(0, 0), true);
            for (int i = 0; i < FM; i++)
                for (int j = 0; j < FN; j++) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int i = 0; i < FM; i++)
        for (int j = 0; j < FN; j++) simdgroup_store(acc[i][j], smem + (sm * FM * 8 + i * 8) * BN + sn * FN * 8 + j * 8, BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = int(tid); i < OUT; i += NT) {
        int r = i / BN, c = i % BN;
        if (t0 + uint(r) < T && n0 + uint(c) < N) y[ulong(t0 + r) * N + n0 + c] = smem[i];
    }
}

// One (token, head) row of D at p, in place: qk_norm_rope's work (below) for the head of token
// `tok`. qk_norm_rope_store runs it too, so its heads are qk_norm_rope's bits; the scalars come by
// reference so they load where qk_norm_rope loaded them. Leaves the row in v as well. QW: times w.
template <int QW>
inline void qk_row(device float* p, thread float* v, device const float* w, constant float& eps, constant float& mult,
                   constant float& theta, constant int& pos0, uint tok, uint lane) {
    constexpr int PER = D / 32;
    float ss = 0.0f;
    for (int j = 0; j < PER; j++) { v[j] = p[lane + 32 * j]; ss += v[j] * v[j]; }
    float inv = rsqrt(simd_sum(ss) / float(D) + eps) * mult;
    for (int j = 0; j < PER; j++) v[j] *= inv;
    if (QW) for (int j = 0; j < PER; j++) v[j] *= w[lane + 32 * j];
    if (theta > 0.0f) {
        float pos = float(pos0 + int(tok));
        for (int j = 0; j < PER / 2; j++) {
            float i = float(lane + 32 * j);
            float ang = pos * (1.0f / precise::pow(theta, 2.0f * i / float(D)));
            float c = precise::cos(ang), s = precise::sin(ang);
            float a = v[j], b = v[j + PER / 2];
            v[j] = a * c - b * s;
            v[j + PER / 2] = b * c + a * s;
        }
    }
    for (int j = 0; j < PER; j++) p[lane + 32 * j] = v[j];
}

// x [T, NH, D] in place: each head RMS-normalized (with QKW, times a weight per element) and
// multiplied by `mult`, then rotate-half RoPE at position pos0 + t when theta > 0. One SIMD group per
// (t, head); lane l holds elements l + 32j, so RoPE's partners (i, i + D/2) sit in the same lane.
kernel void qk_norm_rope(device float* x [[buffer(0)]], constant uint& NH [[buffer(1)]], constant float& eps [[buffer(2)]],
                         constant float& mult [[buffer(3)]], constant float& theta [[buffer(4)]],
                         constant int& pos0 [[buffer(5)]],
#if QKW
                         device const float* w [[buffer(6)]],
#endif
                         uint gid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    float v[D / 32];
#if QKW
    qk_row<1>(x + ulong(gid) * D, v, w, eps, mult, theta, pos0, gid / NH, lane);
#else
    qk_row<0>(x + ulong(gid) * D, v, x, eps, mult, theta, pos0, gid / NH, lane);
#endif
}

// The step's k, v [T, row] into a cache of `ring` slots: position p lives in slot p % ring. Global
// layers have a slot per position (ring = max_len); sliding-window layers keep window + chunk slots.
kernel void kv_store(device const float* k [[buffer(0)]], device const float* v [[buffer(1)]],
                     device KVT* kc [[buffer(2)]], device KVT* vc [[buffer(3)]], constant uint& n [[buffer(4)]],
                     constant uint& row [[buffer(5)]], constant int& pos0 [[buffer(6)]], constant uint& ring [[buffer(7)]],
                     uint i [[thread_position_in_grid]]) {
    if (i < n) {
        ulong slot = ulong(uint(pos0) + i / row) % ring;
        kc[slot * row + i % row] = KVT(k[i]);
        vc[slot * row + i % row] = KVT(v[i]);
    }
}

// qk_norm_rope on q's NQ heads (times qmult) and on k's NK heads (times kmult) of T tokens, then
// kv_store of those k rows and v's: three dispatches as one (Muse::fuse_norms), with their bits.
// One SIMD group per (token, head), q's heads first. A k head's group also stores its row of k and
// of v in the cache, slot (pos0 + token) % ring; v's loads go out before the norm.
kernel void qk_norm_rope_store(device float* q [[buffer(0)]], device float* k [[buffer(1)]],
                               device const float* v [[buffer(2)]], device KVT* kc [[buffer(3)]],
                               device KVT* vc [[buffer(4)]], constant uint& NQ [[buffer(5)]],
                               constant uint& NK [[buffer(6)]], constant uint& T [[buffer(7)]],
                               constant float& eps [[buffer(8)]], constant float& qmult [[buffer(9)]],
                               constant float& kmult [[buffer(10)]], constant float& theta [[buffer(11)]],
                               constant int& pos0 [[buffer(12)]], constant uint& ring [[buffer(13)]],
                               uint gid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr int PER = D / 32;
    float r[PER];
    if (gid < T * NQ) {
        qk_row<0>(q + ulong(gid) * D, r, q, eps, qmult, theta, pos0, gid / NQ, lane);
        return;
    }
    uint g = gid - T * NQ;  // k head g % NK of token g / NK
    device const float* vr = v + ulong(g) * D;
    float vv[PER];
    for (int j = 0; j < PER; j++) vv[j] = vr[lane + 32 * j];
    qk_row<0>(k + ulong(g) * D, r, k, eps, kmult, theta, pos0, g / NK, lane);
    ulong base = (ulong(uint(pos0) + g / NK) % ring) * (ulong(NK) * D) + ulong(g % NK) * D;
    for (int j = 0; j < PER; j++) {
        kc[base + lane + 32 * j] = KVT(r[j]);
        vc[base + lane + 32 * j] = KVT(vv[j]);
    }
}

// o *= sigmoid(g): Muse's gated attention output
kernel void gate_mul(device float* o [[buffer(0)]], device const float* g [[buffer(1)]], constant uint& n [[buffer(2)]],
                     uint i [[thread_position_in_grid]]) {
    if (i < n) o[i] *= 1.0f / (1.0f + exp(-g[i]));
}

// g = silu(g) * u: the SwiGLU MLP's activation
kernel void swiglu(device float* g [[buffer(0)]], device const float* u [[buffer(1)]], constant uint& n [[buffer(2)]],
                   uint i [[thread_position_in_grid]]) {
    if (i < n) g[i] = g[i] / (1.0f + exp(-g[i])) * u[i];
}

// logits = cap * tanh(logits * mult / cap)
kernel void softcap(device float* x [[buffer(0)]], constant uint& n [[buffer(1)]], constant float& cap [[buffer(2)]],
                    constant float& mult [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i < n) x[i] = cap * precise::tanh(x[i] * mult / cap);
}

// dst[t][c] = src[t][c] for rows of n floats into rows of `stride` floats: a layer's output into
// the hidden states the DFlash drafter reads (several layers side by side; dst starts at the
// layer's columns).
kernel void copy_cols(device const float* src [[buffer(0)]], device float* dst [[buffer(1)]], constant uint& n [[buffer(2)]],
                      constant uint& stride [[buffer(3)]], constant uint& total [[buffer(4)]],
                      uint i [[thread_position_in_grid]]) {
    if (i < total) dst[ulong(i / n) * stride + i % n] = src[i];
}

// float32 <-> 16-bit (T16): the inputs and outputs of the 16-bit prefill matmuls
kernel void to16(device const float* x [[buffer(0)]], device T16* y [[buffer(1)]], constant uint& n [[buffer(2)]],
                 uint i [[thread_position_in_grid]]) {
    if (i < n) y[i] = T16(x[i]);
}
kernel void from16(device const T16* x [[buffer(0)]], device float* y [[buffer(1)]], constant uint& n [[buffer(2)]],
                   uint i [[thread_position_in_grid]]) {
    if (i < n) y[i] = float(x[i]);
}
