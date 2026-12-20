// Attention over a ring-buffer KV cache: q [T, H, D] float, the T tokens at positions pos0 .. pos0+T-1;
// K and V [ring, KVH, D] of KVT (float or bfloat), position p in slot p % ring; out [T, H, D] float.
// Token t sees keys max(0, L - window) .. L - 1, L = pos0 + t + 1 (window 0: all).
//
// Defines: D (head_dim, a multiple of 32), H and KVH (query and KV heads), KVT, NSG (SIMD groups per
// threadgroup in attn_v5), PARTIAL (attn_v5 writes per-split partials for attn_merge), TQ, KT and
// NSGP (attn_prefill: tokens per threadgroup, keys per staged tile, SIMD groups).

#define KDIM(n) (32 * ((n) % G) + (n) / G)  // head_dim element at position n of v5's orders
// fragments stay in registers only if every loop over them is unrolled
#define UNROLL _Pragma("clang loop unroll(full)")

// The reference: one SIMD group per (token, query head), one key at a time, online softmax.
kernel void attn(device const float* q [[buffer(0)]], device const KVT* kc [[buffer(1)]],
                 device const KVT* vc [[buffer(2)]], device float* out [[buffer(3)]], constant uint& Hn [[buffer(4)]],
                 constant uint& KVHn [[buffer(5)]], constant int& pos0 [[buffer(6)]], constant int& window [[buffer(7)]],
                 constant float& scale [[buffer(8)]], constant uint& ring [[buffer(9)]],
                 uint gid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr int PER = D / 32;
    uint t = gid / Hn, h = gid % Hn, kvh = h / (Hn / KVHn);
    int L = pos0 + int(t) + 1;
    int t0 = (window > 0 && L > window) ? L - window : 0;
    float qv[PER], acc[PER], m = -INFINITY, l = 0.0f;
    for (int j = 0; j < PER; j++) { qv[j] = q[ulong(gid) * D + lane + 32 * j] * scale; acc[j] = 0.0f; }
    for (int s = t0; s < L; s++) {
        ulong base = (ulong(uint(s) % ring) * KVHn + kvh) * D + lane;
        float part = 0.0f;
        for (int j = 0; j < PER; j++) part += qv[j] * float(kc[base + 32 * j]);
        float dot = simd_sum(part);
        float m_new = max(m, dot), corr = exp(m - m_new), p = exp(dot - m_new);
        l = l * corr + p;
        for (int j = 0; j < PER; j++) acc[j] = acc[j] * corr + p * float(vc[base + 32 * j]);
        m = m_new;
    }
    for (int j = 0; j < PER; j++) out[ulong(gid) * D + lane + 32 * j] = acc[j] / l;
}

// v5, from the Python engine (tinyengine/metal/paged_attention.py): S [heads x keys] = Q K^T and
// O += P V as 8x8 simdgroup MMAs, 8 query heads of one KV head by 8 keys per tile, so a key is read
// once for all the heads that share it.
//
// In an 8x8 fragment lane (fm, fn) holds row fm, columns fn and fn+1. Laid out this way:
//   S = sum over dt of Q_dt (A: heads x contraction) x K_dt (B: contraction x keys)
//       -> lane holds S[head fm][keys t+fn, t+fn+1]: exactly the A operand layout P needs, so
//   O_dt += P (A: heads x keys) x V_dt (B: keys x out-columns)
// runs with no transposes. The contraction and output-column orders are free permutations of
// head_dim (undone when q is read and o written), picked so a lane's share of a key is a few
// contiguous vec4 runs: K at 32i + 4fm + [0, 4), V at 32i + 4fn + [0, 8).
//
// Threadgroup = (token, KV head, split) with NSG = RT x NK SIMD groups: RT row tiles of 8 heads
// (rows past H/KVH padded with q = 0, never written) times NK key streams (stream k takes the
// split's tiles k, k+NK, ...). Online softmax in the log2 domain; the streams merge through
// threadgroup memory. With PARTIAL, a split writes its unnormalized output, max and sum for
// attn_merge.
kernel void attn_v5(device const float* q [[buffer(0)]], device const KVT* kc [[buffer(1)]],
                    device const KVT* vc [[buffer(2)]], device float* out [[buffer(3)]],
                    device float* part_m [[buffer(4)]], device float* part_l [[buffer(5)]],
                    constant int& pos0 [[buffer(6)]], constant int& window [[buffer(7)]],
                    constant float& scale [[buffer(8)]], constant uint& ring [[buffer(9)]],
                    constant uint& NSPLIT [[buffer(10)]], uint tg [[threadgroup_position_in_grid]],
                    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr int REP = H / KVH, NDT = D / 8, G = D / 32, RT = (REP + 7) / 8, NK = NSG / RT;
    uint split = tg % NSPLIT, rest = tg / NSPLIT;
    uint kvh = rest % KVH, s = rest / KVH;  // s: the token
    int rt = int(sg) % RT, ks = int(sg) / RT;
    int qid = int(lane) / 4;
    int fm = (qid & 4) + ((int(lane) / 2) % 4);   // fragment row
    int fn = (qid & 2) * 2 + (int(lane) % 2) * 2;  // fragment columns fn, fn + 1
    int L = pos0 + int(s) + 1;
    int t0 = (window > 0 && L > window) ? L - window : 0;
    int per_split = (L - t0 + int(NSPLIT) - 1) / int(NSPLIT);
    int a = t0 + int(split) * per_split, b = min(L, a + per_split);
    int row = rt * 8 + fm;
    bool row_ok = row < REP;
    uint h = kvh * REP + uint(row_ok ? row : 0);
    float sc = scale * 1.4426950408889634f;  // log2(e): softmax with exp2
    simdgroup_float8x8 qf[NDT], of[NDT];
    UNROLL for (int dt = 0; dt < NDT; dt++) {
        UNROLL for (int e = 0; e < 2; e++) {
            int n = (fn + e) * NDT + dt;
            qf[dt].thread_elements()[e] = row_ok ? q[(ulong(s) * H + h) * D + KDIM(n)] * sc : 0.0f;
        }
        of[dt] = simdgroup_float8x8(0.0f);
    }
    float m = -INFINITY, l = 0.0f;
    for (int t = a + 8 * ks; t < b; t += 8 * NK) {
        // a key past the split's end is clamped to its last key (valid memory), and its score masked
        int k0 = min(t + fn, b - 1), k1 = min(t + fn + 1, b - 1);
        ulong kth0 = ulong(uint(k0) % ring) * KVH + kvh, kth1 = ulong(uint(k1) % ring) * KVH + kvh;
        vec<KVT, 4> kr0[G], kr1[G];
        UNROLL for (int i = 0; i < G; i++) {
            kr0[i] = *(device const vec<KVT, 4>*)(kc + kth0 * D + 32 * i + 4 * fm);
            kr1[i] = *(device const vec<KVT, 4>*)(kc + kth1 * D + 32 * i + 4 * fm);
        }
        simdgroup_float8x8 sf = simdgroup_float8x8(0.0f);
        UNROLL for (int dt = 0; dt < NDT; dt++) {  // K[key t+fn+e][KDIM(fm*NDT + dt)]
            simdgroup_float8x8 kf;
            kf.thread_elements()[0] = float(kr0[dt % G][dt / G]);
            kf.thread_elements()[1] = float(kr1[dt % G][dt / G]);
            simdgroup_multiply_accumulate(sf, qf[dt], kf, sf);
        }
        if (t + fn >= b) sf.thread_elements()[0] = -INFINITY;
        if (t + fn + 1 >= b) sf.thread_elements()[1] = -INFINITY;
        float mt = max(sf.thread_elements()[0], sf.thread_elements()[1]);
        mt = max(mt, simd_shuffle_xor(mt, 1));  // the 4 lanes of row fm differ in bits 0 and 3
        mt = max(mt, simd_shuffle_xor(mt, 8));
        float m_new = max(m, mt), corr = exp2(m - m_new);
        m = m_new;
        l *= corr;
        UNROLL for (int dt = 0; dt < NDT; dt++) {
            of[dt].thread_elements()[0] *= corr;
            of[dt].thread_elements()[1] *= corr;
        }
        simdgroup_float8x8 pf;
        pf.thread_elements()[0] = exp2(sf.thread_elements()[0] - m);
        pf.thread_elements()[1] = exp2(sf.thread_elements()[1] - m);
        l += pf.thread_elements()[0] + pf.thread_elements()[1];  // this lane's share of row fm's sum
        int kv = min(t + fm, b - 1);
        ulong vth = ulong(uint(kv) % ring) * KVH + kvh;
        vec<KVT, 4> vr[2 * G];
        UNROLL for (int i = 0; i < 2 * G; i++) vr[i] = *(device const vec<KVT, 4>*)(vc + vth * D + 32 * (i / 2) + 4 * fn + 4 * (i % 2));
        UNROLL for (int dt = 0; dt < NDT; dt++) {  // V[key t+fm][KDIM((fn/2)*D/4 + 2dt + e)]
            simdgroup_float8x8 vf;
            vf.thread_elements()[0] = float(vr[2 * ((2 * dt) % G) + ((2 * dt) / G) / 4][((2 * dt) / G) % 4]);
            vf.thread_elements()[1] = float(vr[2 * ((2 * dt + 1) % G) + ((2 * dt + 1) / G) / 4][((2 * dt + 1) / G) % 4]);
            simdgroup_multiply_accumulate(of[dt], pf, vf, of[dt]);
        }
    }
    l += simd_shuffle_xor(l, 1);
    l += simd_shuffle_xor(l, 8);
    threadgroup float tm[NSG * 8], tl[NSG * 8], tacc[RT * 32 * 2 * NDT];
    if ((lane & 9) == 0) { tm[sg * 8 + fm] = m; tl[sg * 8 + fm] = l; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float M = -INFINITY, den = 0.0f;
    UNROLL for (int k = 0; k < NK; k++) M = max(M, tm[(k * RT + rt) * 8 + fm]);
    UNROLL for (int k = 0; k < NK; k++) {
        float mk = tm[(k * RT + rt) * 8 + fm];
        den += (mk == -INFINITY ? 0.0f : exp2(mk - M)) * tl[(k * RT + rt) * 8 + fm];  // no keys: weight 0
    }
    float w = m == -INFINITY ? 0.0f : exp2(m - M);
    threadgroup float* acc = tacc + (rt * 32 + lane) * 2 * NDT;  // same lane layout in every stream
    UNROLL for (int k = 0; k < NK - 1; k++) {
        if (ks == k)
            UNROLL for (int dt = 0; dt < NDT; dt++)
                UNROLL for (int e = 0; e < 2; e++) acc[2 * dt + e] = (k ? acc[2 * dt + e] : 0.0f) + w * of[dt].thread_elements()[e];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (ks == NK - 1 && row_ok) {
        UNROLL for (int dt = 0; dt < NDT; dt++) {
            UNROLL for (int e = 0; e < 2; e++) {
                float o = w * of[dt].thread_elements()[e] + (NK > 1 ? acc[2 * dt + e] : 0.0f);
                int c = fn + e, n = (c / 2) * (D / 4) + 2 * dt + c % 2;
#if PARTIAL
                out[((ulong(s) * H + h) * NSPLIT + split) * D + KDIM(n)] = o;
#else
                out[(ulong(s) * H + h) * D + KDIM(n)] = o / den;
#endif
            }
        }
#if PARTIAL
        if ((lane & 9) == 0) {
            ulong po = (ulong(s) * H + h) * NSPLIT + split;
            part_m[po] = M;  // log2 units
            part_l[po] = den;
        }
#endif
    }
}

// The splits of one (token, head) rescaled to their common max and summed; one SIMD group each.
// An empty split has m = -inf, so its weight is exactly 0.
kernel void attn_merge(device const float* part_acc [[buffer(0)]], device const float* part_m [[buffer(1)]],
                       device const float* part_l [[buffer(2)]], device float* out [[buffer(3)]],
                       constant uint& NSPLIT [[buffer(4)]], uint gid [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
    constexpr int PER = D / 32;
    ulong base = ulong(gid) * NSPLIT;
    float M = -INFINITY;
    for (uint j = 0; j < NSPLIT; j++) M = max(M, part_m[base + j]);
    float den = 0.0f, acc[PER];
    for (int i = 0; i < PER; i++) acc[i] = 0.0f;
    for (uint j = 0; j < NSPLIT; j++) {
        float w = exp2(part_m[base + j] - M);
        den += w * part_l[base + j];
        for (int i = 0; i < PER; i++) acc[i] += w * part_acc[(base + j) * D + i * 32 + lane];
    }
    for (int i = 0; i < PER; i++) out[ulong(gid) * D + i * 32 + lane] = acc[i] / den;
}

// Prefill attention: v5's fragments and online softmax, but a threadgroup takes TQ tokens of one
// KV head. Its rows are (token, query head) pairs, row j = token s0 + j / REP and head
// kvh * REP + j % REP, in 8-row tiles, one per SIMD group (NSGP = ceil(TQ * REP / 8)). The keys
// all those rows need are staged KT at a time in threadgroup memory, K and V as stored, once for
// all of them: v5 reads every key once per token, this once per TQ tokens. Each row keeps its own
// range (causal, and the window), so the masks are per row. Rows past the block's tokens are
// computed from the last token and not written.
// Grid: ceil(T / TQ) * KVH threadgroups of NSGP * 32 threads.
kernel void attn_prefill(device const float* q [[buffer(0)]], device const KVT* kc [[buffer(1)]],
                         device const KVT* vc [[buffer(2)]], device float* out [[buffer(3)]],
                         constant int& pos0 [[buffer(4)]], constant int& window [[buffer(5)]],
                         constant float& scale [[buffer(6)]], constant uint& ring [[buffer(7)]],
                         constant uint& T [[buffer(8)]], uint tg [[threadgroup_position_in_grid]],
                         uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                         uint tid [[thread_index_in_threadgroup]]) {
    constexpr int REP = H / KVH, NDT = D / 8, G = D / 32, ROWS = TQ * REP, NT = NSGP * 32;
    uint kvh = tg % KVH, s0 = (tg / KVH) * TQ;
    int qid = int(lane) / 4;
    int fm = (qid & 4) + ((int(lane) / 2) % 4);   // fragment row
    int fn = (qid & 2) * 2 + (int(lane) % 2) * 2;  // fragment columns fn, fn + 1
    int j = int(sg) * 8 + fm;                      // this lane's row
    bool row_ok = j < ROWS && s0 + uint(j / REP) < T;
    int jc = min(j, ROWS - 1);
    uint s = min(s0 + uint(jc / REP), T - 1);      // its token
    uint h = kvh * REP + uint(jc % REP);
    int L = pos0 + int(s) + 1;                     // the row sees keys lo .. L - 1
    int lo = (window > 0 && L > window) ? L - window : 0;
    int Lf = pos0 + int(s0) + 1;                   // the block's keys: the first token's lo ..
    int a = (window > 0 && Lf > window) ? Lf - window : 0;
    int Lb = pos0 + int(min(s0 + TQ, T));          // .. the last token's L - 1
    float sc = scale * 1.4426950408889634f;        // log2(e): softmax with exp2
    simdgroup_float8x8 qf[NDT], of[NDT];
    UNROLL for (int dt = 0; dt < NDT; dt++) {
        UNROLL for (int e = 0; e < 2; e++) {
            int n = (fn + e) * NDT + dt;
            qf[dt].thread_elements()[e] = row_ok ? q[(ulong(s) * H + h) * D + KDIM(n)] * sc : 0.0f;
        }
        of[dt] = simdgroup_float8x8(0.0f);
    }
    float m = -INFINITY, l = 0.0f;
    threadgroup KVT kt[KT * D], vt[KT * D];
    for (int t0 = a; t0 < Lb; t0 += KT) {
        threadgroup_barrier(mem_flags::mem_threadgroup);  // the last tile is read
        for (uint i = tid; i < KT * D / 4; i += NT) {     // keys past Lb repeat Lb - 1 (masked)
            int key = min(t0 + int(i / (D / 4)), Lb - 1);
            ulong src = (ulong(uint(key) % ring) * KVH + kvh) * D + (i % (D / 4)) * 4;
            *(threadgroup vec<KVT, 4>*)(kt + 4 * i) = *(device const vec<KVT, 4>*)(kc + src);
            *(threadgroup vec<KVT, 4>*)(vt + 4 * i) = *(device const vec<KVT, 4>*)(vc + src);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // scores for the whole tile first, then one softmax update for its KT keys
        constexpr int NU = KT / 8;
        simdgroup_float8x8 sf[NU];
        float mt = -INFINITY;
        UNROLL for (int u = 0; u < NU; u++) {
            threadgroup const KVT* kp0 = kt + (8 * u + fn) * D + 4 * fm;
            threadgroup const KVT* kp1 = kp0 + D;
            vec<KVT, 4> kr0[G], kr1[G];
            UNROLL for (int i = 0; i < G; i++) {
                kr0[i] = *(threadgroup const vec<KVT, 4>*)(kp0 + 32 * i);
                kr1[i] = *(threadgroup const vec<KVT, 4>*)(kp1 + 32 * i);
            }
            sf[u] = simdgroup_float8x8(0.0f);
            UNROLL for (int dt = 0; dt < NDT; dt++) {  // K[key k0 + e][KDIM(fm*NDT + dt)]
                simdgroup_float8x8 kf;
                kf.thread_elements()[0] = float(kr0[dt % G][dt / G]);
                kf.thread_elements()[1] = float(kr1[dt % G][dt / G]);
                simdgroup_multiply_accumulate(sf[u], qf[dt], kf, sf[u]);
            }
            int k0 = t0 + 8 * u + fn, k1 = k0 + 1;  // keys past Lb are past every row's L: masked
            if (k0 < lo || k0 >= L) sf[u].thread_elements()[0] = -INFINITY;
            if (k1 < lo || k1 >= L) sf[u].thread_elements()[1] = -INFINITY;
            mt = max(mt, max(sf[u].thread_elements()[0], sf[u].thread_elements()[1]));
        }
        mt = max(mt, simd_shuffle_xor(mt, 1));  // the 4 lanes of row fm differ in bits 0 and 3
        mt = max(mt, simd_shuffle_xor(mt, 8));
        float m_new = max(m, mt);
        float corr = m_new == -INFINITY ? 1.0f : exp2(m - m_new);  // a row with no keys yet
        m = m_new;
        l *= corr;
        UNROLL for (int dt = 0; dt < NDT; dt++) {
            of[dt].thread_elements()[0] *= corr;
            of[dt].thread_elements()[1] *= corr;
        }
        UNROLL for (int u = 0; u < NU; u++) {
            simdgroup_float8x8 pf;
            UNROLL for (int e = 0; e < 2; e++) {
                float x = sf[u].thread_elements()[e];
                pf.thread_elements()[e] = x == -INFINITY ? 0.0f : exp2(x - m);
            }
            l += pf.thread_elements()[0] + pf.thread_elements()[1];
            threadgroup const KVT* vp = vt + (8 * u + fm) * D + 4 * fn;
            vec<KVT, 4> vr[2 * G];
            UNROLL for (int i = 0; i < 2 * G; i++) vr[i] = *(threadgroup const vec<KVT, 4>*)(vp + 32 * (i / 2) + 4 * (i % 2));
            UNROLL for (int dt = 0; dt < NDT; dt++) {  // V[key t0+8u+fm][KDIM((fn/2)*D/4 + 2dt + e)]
                simdgroup_float8x8 vf;
                vf.thread_elements()[0] = float(vr[2 * ((2 * dt) % G) + ((2 * dt) / G) / 4][((2 * dt) / G) % 4]);
                vf.thread_elements()[1] = float(vr[2 * ((2 * dt + 1) % G) + ((2 * dt + 1) / G) / 4][((2 * dt + 1) / G) % 4]);
                simdgroup_multiply_accumulate(of[dt], pf, vf, of[dt]);
            }
        }
    }
    l += simd_shuffle_xor(l, 1);
    l += simd_shuffle_xor(l, 8);
    if (row_ok) {
        UNROLL for (int dt = 0; dt < NDT; dt++) {
            UNROLL for (int e = 0; e < 2; e++) {
                int c = fn + e, n = (c / 2) * (D / 4) + 2 * dt + c % 2;
                out[(ulong(s) * H + h) * D + KDIM(n)] = of[dt].thread_elements()[e] / l;
            }
        }
    }
}
