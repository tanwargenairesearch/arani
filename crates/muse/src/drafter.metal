// The DFlash-2 drafter's own kernels (drafter.rs); it shares the rest with Muse (kernels.metal).
// Activations are float32.
//
// Defines: D (head_dim), WT (dense weights' type: float or bfloat), GS (convolution channels per
// coefficient), DR (dmv rows per SIMD group), DTB (dmv tokens per weight read), TOPK (the selector's
// candidates per slot, at most 32).

// y[t][n] = sum_k W[n][k] x[t][k], W dense [N, K] (K a multiple of 128): the convolutions'
// coefficient projections and the selector's hidden projection. A SIMD group computes DR rows for
// DTB tokens; lane l reads W[n][4l + 128i .. +3], so a weight is read once per DTB tokens.
// Grid: (ceil(N / (4 * DR)), ceil(T / DTB)) threadgroups of 128 threads.
kernel void dmv(device const WT* w [[buffer(0)]], device const float* x [[buffer(1)]], device float* y [[buffer(2)]],
                constant uint& N [[buffer(3)]], constant uint& K [[buffer(4)]], constant uint& T [[buffer(5)]],
                uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                uint lane [[thread_index_in_simdgroup]]) {
    uint n0 = (tg.x * 4 + sg) * DR;
    if (n0 >= N) return;
    uint t0 = tg.y * DTB;
    float acc[DR][DTB];
    for (int r = 0; r < DR; r++) for (int b = 0; b < DTB; b++) acc[r][b] = 0.0f;
    for (uint k = lane * 4; k < K; k += 128) {
        float4 xv[DTB];
        for (int b = 0; b < DTB; b++) xv[b] = *(device const float4*)(x + ulong(min(t0 + b, T - 1)) * K + k);
        for (int r = 0; r < DR; r++) {
            uint n = n0 + r;
            if (n >= N) break;
            float4 wv = float4(*(device const vec<WT, 4>*)(w + ulong(n) * K + k));
            for (int b = 0; b < DTB; b++) acc[r][b] += dot(wv, xv[b]);
        }
    }
    for (int r = 0; r < DR; r++) {
        for (int b = 0; b < DTB; b++) {
            float v = simd_sum(acc[r][b]);
            if (lane == 0 && n0 + r < N && t0 + b < T) y[ulong(t0 + b) * N + n0 + r] = v;
        }
    }
}

// The dynamic convolution over a block's rows: for channel c of row t, with g = c / GS,
//   y = (base[c] + delta[t][g]) * x[t][c] + (base[hid + c] + delta[t][G + g]) * x[t-1][c]
// (no second term on the block's first row). base: one side's [taps = 2, hid] kernel; delta: one
// side's [2, G] coefficients of row t, rows `dstride` floats apart. out = y, or out += y with `add`
// (the residual stream). out must not be x.
kernel void dconv(device const float* x [[buffer(0)]], device const float* delta [[buffer(1)]],
                  device const float* base [[buffer(2)]], device float* out [[buffer(3)]], constant uint& hid [[buffer(4)]],
                  constant uint& dstride [[buffer(5)]], constant uint& add [[buffer(6)]], constant uint& n [[buffer(7)]],
                  uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    uint t = i / hid, c = i % hid, G = hid / GS, g = c / GS;
    device const float* d = delta + ulong(t) * dstride;
    float y = (base[c] + d[g]) * x[i];
    if (t > 0) y += (base[hid + c] + d[G + g]) * x[i - hid];
    out[i] = add ? out[i] + y : y;
}

// A block's attention. Row r (position P + r) sees the context keys at positions
// max(lo, P + r + 1 - W) .. P - 1, read from the ring (position p in slot p % ring), then all T keys
// of the block itself (bidirectional). One SIMD group per (row, head); online softmax.
kernel void dattn(device const float* q [[buffer(0)]], device const float* kb [[buffer(1)]], device const float* vb [[buffer(2)]],
                  device const float* kc [[buffer(3)]], device const float* vc [[buffer(4)]], device float* out [[buffer(5)]],
                  constant uint& H [[buffer(6)]], constant uint& KVH [[buffer(7)]], constant uint& T [[buffer(8)]],
                  constant int& P [[buffer(9)]], constant int& lo [[buffer(10)]], constant int& W [[buffer(11)]],
                  constant uint& ring [[buffer(12)]], constant float& scale [[buffer(13)]],
                  uint gid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr int PER = D / 32;
    uint r = gid / H, h = gid % H, kvh = h / (H / KVH);
    float qv[PER], acc[PER], m = -INFINITY, l = 0.0f;
    for (int j = 0; j < PER; j++) { qv[j] = q[ulong(gid) * D + lane + 32 * j] * scale; acc[j] = 0.0f; }
    int end = P + int(T);
    for (int s = max(lo, P + int(r) + 1 - W); s < end; s++) {
        bool ctx = s < P;
        ulong base = ((ctx ? ulong(uint(s) % ring) : ulong(s - P)) * KVH + kvh) * D + lane;
        device const float* kp = (ctx ? kc : kb) + base;
        device const float* vp = (ctx ? vc : vb) + base;
        float part = 0.0f;
        for (int j = 0; j < PER; j++) part += qv[j] * kp[32 * j];
        float dot = simd_sum(part);
        float m_new = max(m, dot), corr = exp(m - m_new), p = exp(dot - m_new);
        l = l * corr + p;
        for (int j = 0; j < PER; j++) acc[j] = acc[j] * corr + p * vp[32 * j];
        m = m_new;
    }
    for (int j = 0; j < PER; j++) out[ulong(gid) * D + lane + 32 * j] = acc[j] / l;
}

// Each row's TOPK largest values (TOPK <= 32), largest first, ties to the lower index: the
// selector's candidates and their logits. One threadgroup of up to 32 SIMD groups per row. Each lane
// keeps the best TOPK of its strided share, each SIMD group merges its lanes' lists in TOPK rounds
// of simd_max, and SIMD group 0 merges the 32 groups' lists the same way.
#define EMPTY 0xFFFFFFFFu

// One round of a SIMD group's merge: the best entry left among the lanes' lists, removed from the
// list it came from. Returns its value and index (EMPTY when none is left).
inline float take_best(thread float* bv, thread uint* bi, thread uint& idx) {
    float mv = -INFINITY;
    int mj = -1;
    for (int j = 0; j < TOPK; j++) {
        if (bi[j] != EMPTY && (mj < 0 || bv[j] > mv || (bv[j] == mv && bi[j] < bi[mj]))) {
            mv = bv[j];
            mj = j;
        }
    }
    float key = mj < 0 ? -INFINITY : mv;
    float m = simd_max(key);
    uint mine = (mj >= 0 && key == m) ? bi[mj] : EMPTY;
    uint win = simd_min(mine);
    if (win != EMPTY && mine == win) bi[mj] = EMPTY;  // indices are unique: one lane takes it
    idx = win;
    return m;
}

kernel void topk(device const float* x [[buffer(0)]], device uint* cand [[buffer(1)]], device float* val [[buffer(2)]],
                 constant uint& V [[buffer(3)]], uint row [[threadgroup_position_in_grid]],
                 uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                 uint tid [[thread_index_in_threadgroup]], uint nt [[threads_per_threadgroup]]) {
    threadgroup float tv[32 * TOPK];
    threadgroup uint ti[32 * TOPK];
    device const float* r = x + ulong(row) * V;
    float bv[TOPK];
    uint bi[TOPK];
    for (int j = 0; j < TOPK; j++) { bv[j] = -INFINITY; bi[j] = EMPTY; }
    float lo = -INFINITY;
    int lo_at = 0;
    bool full = false;
    for (uint i = tid; i < V; i += nt) {
        float v = r[i];
        if (!full || v > lo) {  // fill the list, then replace its smallest
            bv[lo_at] = v;
            bi[lo_at] = i;
            lo = INFINITY;
            full = true;
            for (int j = 0; j < TOPK; j++) {
                if (bi[j] == EMPTY) { full = false; lo_at = j; break; }
                if (bv[j] < lo || (bv[j] == lo && bi[j] > bi[lo_at])) { lo = bv[j]; lo_at = j; }
            }
        }
    }
    for (int k = 0; k < TOPK; k++) {
        uint idx;
        float v = take_best(bv, bi, idx);
        if (lane == 0) { tv[sg * TOPK + k] = v; ti[sg * TOPK + k] = idx; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    bool has = lane < nt / 32;
    for (int j = 0; j < TOPK; j++) { bv[j] = has ? tv[lane * TOPK + j] : -INFINITY; bi[j] = has ? ti[lane * TOPK + j] : EMPTY; }
    for (int k = 0; k < TOPK; k++) {
        uint idx;
        float v = take_best(bv, bi, idx);
        if (lane == 0) { cand[row * TOPK + k] = idx; val[row * TOPK + k] = v; }
    }
}

// The selector's greedy walk: slot e's score for candidate j is
//   val[e][j] + sum_r predecessor[prev][r] * hp[e][r] * successor[cand[e][j]][r]
// where prev is the previous slot's pick (the anchor for slot 0); the best (the first, on ties)
// is slot e's draft. One threadgroup of TOPK SIMD groups, one per candidate; slots in turn.
kernel void walk(device const uint* cand [[buffer(0)]], device const float* val [[buffer(1)]],
                 device const float* hp [[buffer(2)]], device const WT* pred [[buffer(3)]],
                 device const WT* succ [[buffer(4)]], device uint* drafts [[buffer(5)]],
                 constant uint& anchor [[buffer(6)]], constant uint& k [[buffer(7)]], constant uint& R [[buffer(8)]],
                 uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float score[TOPK];
    threadgroup uint pick[1];
    uint prev = anchor;
    for (uint e = 0; e < k; e++) {
        uint c = cand[e * TOPK + sg];
        uint cr = c == EMPTY ? 0 : c;
        float part = 0.0f;
        for (uint r = lane; r < R; r += 32) part += float(pred[ulong(prev) * R + r]) * hp[e * R + r] * float(succ[ulong(cr) * R + r]);
        float s = simd_sum(part);
        if (lane == 0) score[sg] = c == EMPTY ? -INFINITY : val[e * TOPK + sg] + s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0 && lane == 0) {
            int best = 0;
            for (int j = 1; j < TOPK; j++) if (score[j] > score[best]) best = j;
            pick[0] = cand[e * TOPK + best];
            drafts[e] = pick[0];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prev = pick[0];
    }
}
