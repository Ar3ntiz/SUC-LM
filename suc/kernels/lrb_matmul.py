"""Direct low-rank binary (lrb) matmul y = x Ŵᵀ from packed sign bits (docs/littlebit_plan.md §3 L3).

Ŵ = Σ_p diag(h_p) S_U,p diag(l_p) S_Vt,p diag(g_p) (suc.quant.lowrank_binary), P = 1 or 2 paths, rank r per path.
Execution layout = research layout (zero copy): u_sign (P, OUT, WR) and vt_sign (P, r, WIN) uint32 rows of sign
bits (rows_u32le_bitstream, bit 1 = +1), WR = ceil(r/32), WIN = IN/32; h (P, OUT), g (P, IN), l (P, r) fp16.

Two launches per call (both paths fused in each):
  stage 1  t[b, p·RP + k] = l_p[k] · Σ_i sign(Vt_p[k, i]) · g_p[i] x[b, i]       rows q = p·RP + k of P·RP
           (RP = 32·WR; rows k ≥ r write 0, so stage 2 needs no masking: padded U bits meet t = 0)
  stage 2  y[b, o]       = Σ_p h_p[o] · Σ_k sign(U_p[o, k]) · t[b, p·RP + k]
t is float32. With rotate_in the caller rotates x (Ŵ is the factorization of W V_inᵀ).

Kernel "vec" (batch tiles BT ≤ VEC_MAX_BT): a simdgroup owns R rows (R | RP, so its rows share one path); per word
w = lane + 32 j each lane reads one uint32 of every row and the 32 matching inputs (8 at a time, shared by the R
rows), and adds each input with its sign bit XOR-ed into the float sign bit (no multiply, no select): the sign bit of
x_i is flipped iff the stored bit is 0. simd_sum at the end; the scales l / h are applied once per row.
Kernel "mma" (prefill): threadgroup tile of 32 rows × 32 batch rows, 4 simdgroups; per 32-wide K step the row words
are unpacked to ±scale half (stage 1: ±g_p[i], stage 2: ±h_p[o]) in threadgroup memory, the x / t tile is staged as
TT, and each simdgroup multiplies its 8 rows × 4 batch blocks with simdgroup_matrix 8×8 (float accumulators).
Switch variant (expert stacks): grid.z = tile t uses expert eidx[t] and rows x[t·BT : (t+1)·BT]; every array gets
a leading expert axis E. Reference: lrb_matmul_reference (decode_lrb, then matmul).
"""
from __future__ import annotations

from functools import lru_cache

import mlx.core as mx
import mlx.nn as nn
import numpy as np

LANES = 32
VEC_MAX_BT = 8            # largest batch tile of the vec kernel
MMA_MIN_BATCH = 32        # default batch from which the mma kernel is used (autotuned: lrb "mma_min_batch")
MMA_TILE = 32             # rows and batch rows per mma threadgroup
PREFILL_KIND = "mma2"     # prefill kernel for 16-bit activations ("mma": the first 32 × 32 version)

_HEADER = """
// 4 / 2 consecutive sign words (16 / 8-byte aligned) from device or constant memory
inline uint4 suc_ldw4(const device uint* p) { return *(const device uint4*)p; }
inline uint4 suc_ldw4(const constant uint* p) { return *(const constant uint4*)p; }
inline uint2 suc_ldw2(const device uint* p) { return *(const device uint2*)p; }
inline uint2 suc_ldw2(const constant uint* p) { return *(const constant uint2*)p; }
// x_i with its sign flipped iff bit e of the row word m is 0 (bit 1 = +1): one shift/and, one xor, no multiply
template <uint E>
inline float suc_sflip(float v, uint m) {
    return as_type<float>(as_type<uint>(v) ^ (((~m) << (31u - E)) & 0x80000000u));
}
"""

# ---------------------------------------------------------------------------------------------- vec (decode)
# Template: STAGE (1 / 2), NP paths, RANK, RP (= 32·WR), IN, OUT, W (words per bit row), XW (row stride of x),
# YW (row stride of y), BT, R, SG, TO. Inputs: x, bits, sc (stage 1: g (NP, IN); stage 2: h (NP, OUT)),
# post (stage 1: l (NP, RANK); stage 2: unused copy of h).
_VEC_SRC = """
    constexpr uint NROWS = STAGE == 1 ? NP * RP : OUT;
    constexpr uint NT = STAGE == 1 ? 1 : NP;         // terms (paths) summed per row
    // MODE 1: byte -> four half2 sign masks (bit 15 / 31 set where the stored bit is 0), in threadgroup memory
    threadgroup uint4 lut[MODE == 1 ? 256 : 1];
    if (MODE == 1) {
        for (uint v = thread_index_in_threadgroup; v < 256; v += SG * 32) {
            uint nv = ~v, q[4];
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; ++j) q[j] = (((nv >> (2 * j)) & 1u) << 15) | (((nv >> (2 * j + 1)) & 1u) << 31);
            lut[v] = uint4(q[0], q[1], q[2], q[3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint lane = thread_index_in_simdgroup;
    uint sgi = simdgroup_index_in_threadgroup;
    uint ks = sgi % KS;                              // K slice of this simdgroup (KS simdgroups share R rows)
    uint row0 = (threadgroup_position_in_grid.x * (SG / KS) + sgi / KS) * R;
    threadgroup float red[KS > 1 ? SG * R * BT : 1];
    if (row0 >= NROWS) return;                       // uniform over the KS simdgroups of a row group
    float tot[R][BT];
    #pragma clang loop unroll(full)
    for (int rr = 0; rr < R; ++rr) for (int b = 0; b < BT; ++b) tot[rr][b] = 0.0f;
    for (uint p0 = 0; p0 < NT; ++p0) {
        uint p = STAGE == 1 ? row0 / RP : p0;
        decltype(bits + 0) brow[R];
        #pragma clang loop unroll(full)
        for (int rr = 0; rr < R; ++rr) {
            uint row = row0 + rr;
            if (STAGE == 1) {
                uint k = min(row % RP, uint(RANK - 1));
                brow[rr] = bits + (ulong(p) * RANK + k) * W;
            } else {
                brow[rr] = bits + (ulong(p) * OUT + min(row, uint(OUT - 1))) * W;
            }
        }
        auto xp = x + (STAGE == 1 ? 0 : p * RP);
        float acc[R][BT];
        #pragma clang loop unroll(full)
        for (int rr = 0; rr < R; ++rr) for (int b = 0; b < BT; ++b) acc[rr][b] = 0.0f;
        for (uint wb = (lane + 32 * ks) * NWL; wb < W; wb += 32 * KS * NWL) {
            uint wv[R][NWL];
            #pragma clang loop unroll(full)
            for (int rr = 0; rr < R; ++rr) {
                if (NWL == 4) { uint4 q4 = suc_ldw4(brow[rr] + wb); wv[rr][0] = q4.x; wv[rr][1 % NWL] = q4.y;
                                wv[rr][2 % NWL] = q4.z; wv[rr][3 % NWL] = q4.w; }
                else if (NWL == 2) { uint2 q2 = suc_ldw2(brow[rr] + wb); wv[rr][0] = q2.x; wv[rr][1 % NWL] = q2.y; }
                else wv[rr][0] = brow[rr][wb];
            }
            #pragma clang loop unroll(full)
            for (uint j = 0; j < NWL; ++j) {
            uint w = wb + j;
            #pragma clang loop unroll(full)
            for (uint c = 0; c < 4; ++c) {
                uint i0 = w * 32 + c * 8;
                float4 g0 = float4(1.0f), g1 = float4(1.0f);
                if (STAGE == 1) { g0 = suc_ld4(sc + p * IN + i0); g1 = suc_ld4(sc + p * IN + i0 + 4); }
                float xv[BT][8];
                uint4 xu[BT];
                #pragma clang loop unroll(full)
                for (int b = 0; b < BT; ++b) {
                    float4 a0 = suc_ld4(xp + b * XW + i0) * g0, a1 = suc_ld4(xp + b * XW + i0 + 4) * g1;
                    if (MODE == 0) {
                        xv[b][0] = a0.x; xv[b][1] = a0.y; xv[b][2] = a0.z; xv[b][3] = a0.w;
                        xv[b][4] = a1.x; xv[b][5] = a1.y; xv[b][6] = a1.z; xv[b][7] = a1.w;
                    } else {
                        xu[b] = uint4(as_type<uint2>(half4(a0)), as_type<uint2>(half4(a1)));
                    }
                }
                #pragma clang loop unroll(full)
                for (int rr = 0; rr < R; ++rr) {
                    uint m = wv[rr][j] >> (c * 8);
                    if (MODE == 0) {
                        #pragma clang loop unroll(full)
                        for (int b = 0; b < BT; ++b) {
                            acc[rr][b] += suc_sflip<0>(xv[b][0], m) + suc_sflip<1>(xv[b][1], m)
                                        + suc_sflip<2>(xv[b][2], m) + suc_sflip<3>(xv[b][3], m)
                                        + suc_sflip<4>(xv[b][4], m) + suc_sflip<5>(xv[b][5], m)
                                        + suc_sflip<6>(xv[b][6], m) + suc_sflip<7>(xv[b][7], m);
                        }
                    } else {
                        uint4 mk = lut[m & 0xFFu];
                        #pragma clang loop unroll(full)
                        for (int b = 0; b < BT; ++b) {
                            uint4 v = xu[b] ^ mk;
                            half2 hs = (as_type<half2>(v.x) + as_type<half2>(v.y))
                                     + (as_type<half2>(v.z) + as_type<half2>(v.w));
                            acc[rr][b] += float(hs.x) + float(hs.y);
                        }
                    }
                }
            }
            }
        }
        #pragma clang loop unroll(full)
        for (int rr = 0; rr < R; ++rr) {
            float s = 1.0f;
            if (STAGE == 2) s = float(sc[p * OUT + min(row0 + rr, uint(OUT - 1))]);
            #pragma clang loop unroll(full)
            for (int b = 0; b < BT; ++b) tot[rr][b] += s * simd_sum(acc[rr][b]);
        }
    }
    if (KS > 1) {
        if (lane == 0)
            #pragma clang loop unroll(full)
            for (int rr = 0; rr < R; ++rr) for (int b = 0; b < BT; ++b) red[(sgi * R + rr) * BT + b] = tot[rr][b];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ks != 0) return;
        #pragma clang loop unroll(full)
        for (int rr = 0; rr < R; ++rr)
            #pragma clang loop unroll(full)
            for (int b = 0; b < BT; ++b)
                #pragma clang loop unroll(full)
                for (uint k2 = 1; k2 < KS; ++k2) tot[rr][b] += red[((sgi + k2) * R + rr) * BT + b];
    }
    if (lane != 0) return;
    #pragma clang loop unroll(full)
    for (int rr = 0; rr < R; ++rr) {
        uint row = row0 + rr;
        if (row >= NROWS) continue;
        float s = 1.0f;
        if (STAGE == 1) {
            uint p = row / RP, k = row % RP;
            s = k < RANK ? float(post[p * RANK + k]) : 0.0f;
        }
        #pragma clang loop unroll(full)
        for (int b = 0; b < BT; ++b) y[b * YW + row] = static_cast<TO>(tot[rr][b] * s);
    }
"""

# ---------------------------------------------------------------------------------------------- tg (decode, x shared)
# As vec, but the threadgroup's SG·R rows share x: per chunk of CH words the x (stage 1: x ⊙ g_p) of all BT rows is
# staged once in threadgroup memory as uint4 vectors (MODE 0: float4, MODE 1: 8 halves) in a [b][q][w] layout, so
# the 32 lanes of a simdgroup (words w .. w+31) read consecutive vectors. Rows per threadgroup divide RP (≤ 32).
_TG_SRC = """
    constexpr uint NROWS = STAGE == 1 ? NP * RP : OUT;
    constexpr uint NT = STAGE == 1 ? 1 : NP;
    constexpr uint NV = MODE == 0 ? 8 : 4;           // uint4 vectors per 32-element word
    constexpr uint TPG = SG * 32;
    threadgroup uint4 lut[MODE == 1 ? 256 : 1];
    threadgroup uint4 xs[BT * NV * CH];
    uint tid = thread_index_in_threadgroup;
    if (MODE == 1) {
        for (uint v = tid; v < 256; v += TPG) {
            uint nv = ~v, q[4];
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; ++j) q[j] = (((nv >> (2 * j)) & 1u) << 15) | (((nv >> (2 * j + 1)) & 1u) << 31);
            lut[v] = uint4(q[0], q[1], q[2], q[3]);
        }
    }
    uint lane = thread_index_in_simdgroup;
    uint tgrow0 = threadgroup_position_in_grid.x * SG * R;
    uint row0 = tgrow0 + simdgroup_index_in_threadgroup * R;
    bool live = row0 < NROWS;
    float tot[R][BT];
    #pragma clang loop unroll(full)
    for (int rr = 0; rr < R; ++rr) for (int b = 0; b < BT; ++b) tot[rr][b] = 0.0f;
    for (uint p0 = 0; p0 < NT; ++p0) {
        uint p = STAGE == 1 ? tgrow0 / RP : p0;
        decltype(bits + 0) brow[R];
        #pragma clang loop unroll(full)
        for (int rr = 0; rr < R; ++rr) {
            uint row = min(row0 + rr, NROWS - 1);
            if (STAGE == 1) brow[rr] = bits + (ulong(p) * RANK + min(row % RP, uint(RANK - 1))) * W;
            else brow[rr] = bits + (ulong(p) * OUT + row) * W;
        }
        auto xp = x + (STAGE == 1 ? 0 : p * RP);
        float acc[R][BT];
        #pragma clang loop unroll(full)
        for (int rr = 0; rr < R; ++rr) for (int b = 0; b < BT; ++b) acc[rr][b] = 0.0f;
        for (uint c0 = 0; c0 < W; c0 += CH) {
            uint cw = min(uint(CH), uint(W - c0));
            for (uint idx = tid; idx < BT * cw * 4; idx += TPG) {
                uint b = idx / (cw * 4), rem = idx % (cw * 4), w = rem / 4, q = rem % 4;
                uint i0 = (c0 + w) * 32 + q * 8;
                float4 a0 = suc_ld4(xp + b * XW + i0), a1 = suc_ld4(xp + b * XW + i0 + 4);
                if (STAGE == 1) { a0 *= suc_ld4(sc + p * IN + i0); a1 *= suc_ld4(sc + p * IN + i0 + 4); }
                if (MODE == 0) {
                    xs[(b * NV + 2 * q) * CH + w] = as_type<uint4>(a0);
                    xs[(b * NV + 2 * q + 1) * CH + w] = as_type<uint4>(a1);
                } else {
                    xs[(b * NV + q) * CH + w] = uint4(as_type<uint2>(half4(a0)), as_type<uint2>(half4(a1)));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (live) {
                for (uint w = lane; w < cw; w += 32) {
                    uint wd[R];
                    #pragma clang loop unroll(full)
                    for (int rr = 0; rr < R; ++rr) wd[rr] = brow[rr][c0 + w];
                    #pragma clang loop unroll(full)
                    for (uint q = 0; q < 4; ++q) {
                        if (MODE == 0) {
                            #pragma clang loop unroll(full)
                            for (int b = 0; b < BT; ++b) {
                                float4 v0 = as_type<float4>(xs[(b * NV + 2 * q) * CH + w]);
                                float4 v1 = as_type<float4>(xs[(b * NV + 2 * q + 1) * CH + w]);
                                #pragma clang loop unroll(full)
                                for (int rr = 0; rr < R; ++rr) {
                                    uint m = wd[rr] >> (q * 8);
                                    acc[rr][b] += suc_sflip<0>(v0.x, m) + suc_sflip<1>(v0.y, m)
                                                + suc_sflip<2>(v0.z, m) + suc_sflip<3>(v0.w, m)
                                                + suc_sflip<4>(v1.x, m) + suc_sflip<5>(v1.y, m)
                                                + suc_sflip<6>(v1.z, m) + suc_sflip<7>(v1.w, m);
                                }
                            }
                        } else {
                            uint4 mk[R];
                            #pragma clang loop unroll(full)
                            for (int rr = 0; rr < R; ++rr) mk[rr] = lut[(wd[rr] >> (q * 8)) & 0xFFu];
                            #pragma clang loop unroll(full)
                            for (int b = 0; b < BT; ++b) {
                                uint4 xu = xs[(b * NV + q) * CH + w];
                                #pragma clang loop unroll(full)
                                for (int rr = 0; rr < R; ++rr) {
                                    uint4 v = xu ^ mk[rr];
                                    half2 hs = (as_type<half2>(v.x) + as_type<half2>(v.y))
                                             + (as_type<half2>(v.z) + as_type<half2>(v.w));
                                    acc[rr][b] += float(hs.x) + float(hs.y);
                                }
                            }
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma clang loop unroll(full)
        for (int rr = 0; rr < R; ++rr) {
            float s = 1.0f;
            if (STAGE == 2) s = float(sc[p * OUT + min(row0 + rr, uint(OUT - 1))]);
            #pragma clang loop unroll(full)
            for (int b = 0; b < BT; ++b) tot[rr][b] += s * simd_sum(acc[rr][b]);
        }
    }
    if (!live || lane != 0) return;
    #pragma clang loop unroll(full)
    for (int rr = 0; rr < R; ++rr) {
        uint row = row0 + rr;
        if (row >= NROWS) continue;
        float s = 1.0f;
        if (STAGE == 1) {
            uint p = row / RP, k = row % RP;
            s = k < RANK ? float(post[p * RANK + k]) : 0.0f;
        }
        #pragma clang loop unroll(full)
        for (int b = 0; b < BT; ++b) y[b * YW + row] = static_cast<TO>(tot[rr][b] * s);
    }
"""

# ---------------------------------------------------------------------------------------------- mma2 (prefill v2)
# 64 rows × 64 batch rows per threadgroup, 4 simdgroups of 32 × 32 (4 × 4 fragments 8×8), BK = 32 (one sign word per
# row), half tiles double-buffered in threadgroup memory: the raw words / scales / x of step s+1 are loaded into
# registers before the MMAs of step s and stored into the other buffer after them (one barrier per step). A = ±scale
# (stage 1 ±g_p[k], p the row's path; stage 2 ±h_p[o]); stage 1 output scaled by l at the store. TT = half only.
_MMA2_SRC = """
    constexpr uint NROWS = STAGE == 1 ? NP * RP : OUT;
    constexpr uint NT = STAGE == 1 ? 1 : NP;
    constexpr uint KW = STAGE == 1 ? IN : RP;
    constexpr uint KS = KW / 32;                     // K steps per term
    constexpr uint NS = NT * KS;
    constexpr uint ST = 32 + 8;                      // padded tile stride (halves)
    threadgroup half As[2][64 * ST];
    threadgroup half Bs[2][64 * ST];
    uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    uint row0 = threadgroup_position_in_grid.x * 64, b0 = threadgroup_position_in_grid.y * 64;
    uint ar = tid / 2, hp = tid % 2;                  // this thread loads row / batch row ar, elements 16hp .. +15
    uint arow = min(row0 + ar, NROWS - 1);
    uint ap = STAGE == 1 ? arow / RP : 0;             // stage 1: path of the row
    uint xb = min(b0 + ar, uint(NB - 1));
    bool xlive = b0 + ar < NB;
    uint wreg;
    half sreg[16];
    half xreg[16];
    auto load_regs = [&](uint st) {
        uint p = STAGE == 1 ? ap : st / KS, k0 = (st % KS) * 32;
        decltype(bits + 0) brow = STAGE == 1 ? bits + (ulong(ap) * RANK + min(arow % RP, uint(RANK - 1))) * W
                                            : bits + (ulong(p) * OUT + arow) * W;
        wreg = brow[k0 / 32] >> (16 * hp);
        if (STAGE == 1) {
            for (uint e = 0; e < 16; e += 4) {
                float4 g4 = suc_ld4(sc + ap * IN + k0 + 16 * hp + e);
                sreg[e] = half(g4.x); sreg[e + 1] = half(g4.y); sreg[e + 2] = half(g4.z); sreg[e + 3] = half(g4.w);
            }
        } else {
            half hv = half(sc[p * OUT + arow]);
            for (uint e = 0; e < 16; ++e) sreg[e] = hv;
        }
        auto xr = x + ulong(xb) * XW + (STAGE == 1 ? 0 : p * RP) + k0 + 16 * hp;
        for (uint e = 0; e < 16; e += 4) {
            float4 v = xlive ? suc_ld4(xr + e) : float4(0.0f);
            xreg[e] = half(v.x); xreg[e + 1] = half(v.y); xreg[e + 2] = half(v.z); xreg[e + 3] = half(v.w);
        }
    };
    auto store_regs = [&](uint buf) {
        for (uint e = 0; e < 16; ++e) {
            As[buf][ar * ST + 16 * hp + e] = ((wreg >> e) & 1u) ? sreg[e] : -sreg[e];
            Bs[buf][ar * ST + 16 * hp + e] = xreg[e];
        }
    };
    simdgroup_matrix<float, 8, 8> acc[4][4];
    for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    uint sm = (sg / 2) * 32, sn = (sg % 2) * 32;
    load_regs(0);
    store_regs(0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint st = 0; st < NS; ++st) {
        uint cur = st & 1;
        if (st + 1 < NS) load_regs(st + 1);
        for (uint kk = 0; kk < 4; ++kk) {
            simdgroup_matrix<half, 8, 8> am[4], bm[4];
            for (int i = 0; i < 4; ++i) simdgroup_load(am[i], As[cur], ST, ulong2(kk * 8, sm + 8 * i));
            for (int j = 0; j < 4; ++j) simdgroup_load(bm[j], Bs[cur], ST, ulong2(kk * 8, sn + 8 * j), true);
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j) simdgroup_multiply_accumulate(acc[i][j], am[i], bm[j], acc[i][j]);
        }
        if (st + 1 < NS) store_regs(cur ^ 1u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint qid = lane / 4;
    uint fm = (qid & 4) + (lane / 2) % 4;
    uint fn = (qid & 2) * 2 + (lane % 2) * 2;
    for (int i = 0; i < 4; ++i) {
        uint row = row0 + sm + 8 * i + fm;
        if (row >= NROWS) continue;
        float s = 1.0f;
        if (STAGE == 1) {
            uint k = row % RP;
            s = k < RANK ? float(post[(row / RP) * RANK + k]) : 0.0f;
        }
        for (int j = 0; j < 4; ++j) {
            uint b = b0 + sn + 8 * j + fn;
            float2 d = float2(acc[i][j].thread_elements()[0], acc[i][j].thread_elements()[1]);
            if (b < NB) y[ulong(b) * YW + row] = static_cast<TO>(d.x * s);
            if (b + 1 < NB) y[ulong(b + 1) * YW + row] = static_cast<TO>(d.y * s);
        }
    }
"""

# ---------------------------------------------------------------------------------------------- rec (decode, 1 launch)
# One launch without any inter-threadgroup synchronisation: every one of the NTG threadgroups recomputes the whole t
# (stage 1, P·RP rows) into threadgroup memory, then computes its own OUT / NTG output rows (stage 2). Stage 1 work and
# its sign reads are repeated NTG times (from L2), so it pays only for small ranks / few threadgroups. MODE 1 only
# (16-bit x): x ⊙ g_p and t are kept as half in natural order. Templates: NP, RANK, RP, IN, OUT, WIN, WR, BT, R, SG,
# NTG, TO.
_REC_SRC = """
    constexpr uint TPG = SG * 32;
    constexpr uint TW = NP * RP;
    constexpr uint ORT = (OUT + NTG - 1) / NTG;        // output rows per threadgroup
    threadgroup uint4 lut[256];
    threadgroup half xs[BT * IN];
    threadgroup half ts[BT * TW];
    uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup, sgi = simdgroup_index_in_threadgroup;
    for (uint v = tid; v < 256; v += TPG) {
        uint nv = ~v, q[4];
        for (uint j = 0; j < 4; ++j) q[j] = (((nv >> (2 * j)) & 1u) << 15) | (((nv >> (2 * j + 1)) & 1u) << 31);
        lut[v] = uint4(q[0], q[1], q[2], q[3]);
    }
    for (uint p = 0; p < NP; ++p) {
        for (uint i = tid * 4; i < BT * IN; i += TPG * 4) {
            uint b = i / IN, c = i % IN;
            float4 a = suc_ld4(x + b * IN + c) * suc_ld4(g + p * IN + c);
            *(threadgroup half4*)(xs + i) = half4(a);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k0 = sgi * R; k0 < RP; k0 += SG * R) {
            float acc[R][BT];
            #pragma clang loop unroll(full)
            for (int rr = 0; rr < R; ++rr)
                #pragma clang loop unroll(full)
                for (int b = 0; b < BT; ++b) acc[rr][b] = 0.0f;
            if (k0 < RANK) {
                decltype(vt + 0) brow[R];
                #pragma clang loop unroll(full)
                for (int rr = 0; rr < R; ++rr) brow[rr] = vt + (ulong(p) * RANK + min(k0 + rr, uint(RANK - 1))) * WIN;
                SUC_LRB_REC_ROWS(WIN, xs, IN, 0)
            }
            #pragma clang loop unroll(full)
            for (int rr = 0; rr < R; ++rr) {
                uint k = k0 + rr;
                float s = k < RANK ? float(l[p * RANK + k]) : 0.0f;
                #pragma clang loop unroll(full)
                for (int b = 0; b < BT; ++b) {
                    float v = s * simd_sum(acc[rr][b]);
                    if (lane == 0) ts[b * TW + p * RP + k] = half(v);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint obeg = threadgroup_position_in_grid.x * ORT, oend = min(obeg + ORT, uint(OUT));
    for (uint o0 = obeg + sgi * R; o0 < oend; o0 += SG * R) {
        float tot[R][BT];
        #pragma clang loop unroll(full)
        for (int rr = 0; rr < R; ++rr)
            #pragma clang loop unroll(full)
            for (int b = 0; b < BT; ++b) tot[rr][b] = 0.0f;
        for (uint p = 0; p < NP; ++p) {
            float acc[R][BT];
            #pragma clang loop unroll(full)
            for (int rr = 0; rr < R; ++rr)
                #pragma clang loop unroll(full)
                for (int b = 0; b < BT; ++b) acc[rr][b] = 0.0f;
            decltype(u + 0) brow[R];
            #pragma clang loop unroll(full)
            for (int rr = 0; rr < R; ++rr) brow[rr] = u + (ulong(p) * OUT + min(o0 + rr, uint(OUT - 1))) * WR;
            SUC_LRB_REC_ROWS(WR, ts, TW, p * RP)
            #pragma clang loop unroll(full)
            for (int rr = 0; rr < R; ++rr)
                #pragma clang loop unroll(full)
                for (int b = 0; b < BT; ++b)
                    tot[rr][b] += float(h[p * OUT + min(o0 + rr, uint(OUT - 1))]) * simd_sum(acc[rr][b]);
        }
        if (lane == 0) {
            #pragma clang loop unroll(full)
            for (int rr = 0; rr < R; ++rr)
                #pragma clang loop unroll(full)
                for (int b = 0; b < BT; ++b)
                    if (o0 + rr < oend) y[b * OUT + o0 + rr] = static_cast<TO>(tot[rr][b]);
        }
    }
"""

# rows brow[R] of NWORDS sign words against the half vector BUF (row stride BSTR, offset OFF), MODE 1 LUT sums
_REC_ROWS = r"""
#define SUC_LRB_REC_ROWS(NWORDS, BUF, BSTR, OFF)                                                              \
    for (uint w = lane; w < (NWORDS); w += 32) {                                                              \
        uint wd[R];                                                                                           \
        _Pragma("clang loop unroll(full)")                                                                    \
        for (int rr = 0; rr < R; ++rr) wd[rr] = brow[rr][w];                                                  \
        _Pragma("clang loop unroll(full)")                                                                    \
        for (uint q = 0; q < 4; ++q) {                                                                        \
            uint4 mk[R];                                                                                      \
            _Pragma("clang loop unroll(full)")                                                                \
            for (int rr = 0; rr < R; ++rr) mk[rr] = lut[(wd[rr] >> (q * 8)) & 0xFFu];                         \
            _Pragma("clang loop unroll(full)")                                                                \
            for (int b = 0; b < BT; ++b) {                                                                    \
                uint4 xu = *(threadgroup const uint4*)((BUF) + b * (BSTR) + (OFF) + w * 32 + q * 8);           \
                _Pragma("clang loop unroll(full)")                                                            \
                for (int rr = 0; rr < R; ++rr) {                                                              \
                    uint4 v = xu ^ mk[rr];                                                                    \
                    half2 hs = (as_type<half2>(v.x) + as_type<half2>(v.y))                                    \
                             + (as_type<half2>(v.z) + as_type<half2>(v.w));                                   \
                    acc[rr][b] += float(hs.x) + float(hs.y);                                                  \
                }                                                                                             \
            }                                                                                                 \
        }                                                                                                     \
    }
"""

# ---------------------------------------------------------------------------------------------- one (decode, 1 launch)
# Both stages in ONE launch (small decode shapes: the second launch costs as much as the work). NTG persistent
# threadgroups (all co-resident): phase 1 computes the P·RP rows of t (x ⊙ g_p staged in threadgroup memory, rows
# distributed over all simdgroups of the grid), writes t with device atomics; then a grid barrier on a monotonically
# increasing device counter (cnt[0]; never reset: each call waits for the next multiple of NTG); phase 2 stages t in
# threadgroup memory and computes the OUT rows. Templates as tg plus NTG; t is the second output (scratch).
_ONE_SRC = """
    constexpr uint NV = MODE == 0 ? 8 : 4;
    constexpr uint TPG = SG * 32;
    constexpr uint XWD = WIN > NP * WR ? WIN : NP * WR;    // staged words per batch row (max of both phases)
    constexpr uint TW = NP * RP;                         // row stride of t
    threadgroup uint4 lut[MODE == 1 ? 256 : 1];
    threadgroup uint4 xs[BT * NV * XWD];
    uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup, sgi = simdgroup_index_in_threadgroup;
    uint gsg = threadgroup_position_in_grid.x * SG + sgi;  // global simdgroup id
    constexpr uint NSG = NTG * SG;
    if (MODE == 1) {
        for (uint v = tid; v < 256; v += TPG) {
            uint nv = ~v, q[4];
            for (uint j = 0; j < 4; ++j) q[j] = (((nv >> (2 * j)) & 1u) << 15) | (((nv >> (2 * j + 1)) & 1u) << 31);
            lut[v] = uint4(q[0], q[1], q[2], q[3]);
        }
    }
    device atomic_uint* tq = (device atomic_uint*)(&t[0]);
    // ---------------- phase 1: t = l ⊙ (S_Vt (g ⊙ x)) per path
    for (uint p = 0; p < NP; ++p) {
        for (uint idx = tid; idx < BT * WIN * 4; idx += TPG) {
            uint b = idx / (WIN * 4), rem = idx % (WIN * 4), w = rem / 4, q = rem % 4;
            uint i0 = w * 32 + q * 8;
            float4 a0 = suc_ld4(x + b * IN + i0) * suc_ld4(g + p * IN + i0);
            float4 a1 = suc_ld4(x + b * IN + i0 + 4) * suc_ld4(g + p * IN + i0 + 4);
            if (MODE == 0) {
                xs[(b * NV + 2 * q) * XWD + w] = as_type<uint4>(a0);
                xs[(b * NV + 2 * q + 1) * XWD + w] = as_type<uint4>(a1);
            } else {
                xs[(b * NV + q) * XWD + w] = uint4(as_type<uint2>(half4(a0)), as_type<uint2>(half4(a1)));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint rg = gsg; rg < RP / R; rg += NSG) {
            uint k0 = rg * R;
            float acc[R][BT];
            #pragma clang loop unroll(full)
            for (int rr = 0; rr < R; ++rr)
                #pragma clang loop unroll(full)
                for (int b = 0; b < BT; ++b) acc[rr][b] = 0.0f;
            if (k0 < RANK) {
                decltype(vt + 0) brow[R];
                #pragma clang loop unroll(full)
                for (int rr = 0; rr < R; ++rr) brow[rr] = vt + (ulong(p) * RANK + min(k0 + rr, uint(RANK - 1))) * WIN;
                SUC_LRB_ROWS(WIN, 0)
            }
            #pragma clang loop unroll(full)
            for (int rr = 0; rr < R; ++rr) {
                uint k = k0 + rr;
                float s = k < RANK ? float(l[p * RANK + k]) : 0.0f;
                #pragma clang loop unroll(full)
                for (int b = 0; b < BT; ++b) {
                    float v = s * simd_sum(acc[rr][b]);
                    if (lane == 0) atomic_store_explicit(tq + b * TW + p * RP + k, as_type<uint>(v), memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // ---------------- grid barrier
    threadgroup_barrier(mem_flags::mem_device);
    if (tid == 0) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        device atomic_uint* c = (device atomic_uint*)(cnt);
        uint old = atomic_fetch_add_explicit(c, 1u, memory_order_relaxed);
        uint target = (old / NTG + 1u) * NTG;
        while (int(atomic_load_explicit(c, memory_order_relaxed) - target) < 0) {}
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    }
    threadgroup_barrier(mem_flags::mem_device);
    // ---------------- phase 2: y = Σ_p h_p ⊙ (S_U,p t_p)
    for (uint idx = tid; idx < BT * NP * WR * 4; idx += TPG) {
        uint b = idx / (NP * WR * 4), rem = idx % (NP * WR * 4), w = rem / 4, q = rem % 4;   // w over NP·WR words
        uint i0 = w * 32 + q * 8;
        float v[8];
        for (uint e = 0; e < 8; ++e) v[e] = as_type<float>(atomic_load_explicit(tq + b * TW + i0 + e, memory_order_relaxed));
        float4 a0 = float4(v[0], v[1], v[2], v[3]), a1 = float4(v[4], v[5], v[6], v[7]);
        if (MODE == 0) {
            xs[(b * NV + 2 * q) * XWD + w] = as_type<uint4>(a0);
            xs[(b * NV + 2 * q + 1) * XWD + w] = as_type<uint4>(a1);
        } else {
            xs[(b * NV + q) * XWD + w] = uint4(as_type<uint2>(half4(a0)), as_type<uint2>(half4(a1)));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint rg = gsg; rg < OUT / R; rg += NSG) {
        uint o0 = rg * R;
        float tot[R][BT];
        #pragma clang loop unroll(full)
        for (int rr = 0; rr < R; ++rr)
            #pragma clang loop unroll(full)
            for (int b = 0; b < BT; ++b) tot[rr][b] = 0.0f;
        for (uint p = 0; p < NP; ++p) {
            float acc[R][BT];
            #pragma clang loop unroll(full)
            for (int rr = 0; rr < R; ++rr)
                #pragma clang loop unroll(full)
                for (int b = 0; b < BT; ++b) acc[rr][b] = 0.0f;
            decltype(u + 0) brow[R];
            #pragma clang loop unroll(full)
            for (int rr = 0; rr < R; ++rr) brow[rr] = u + (ulong(p) * OUT + o0 + rr) * WR;
            SUC_LRB_ROWS(WR, p * WR)
            #pragma clang loop unroll(full)
            for (int rr = 0; rr < R; ++rr)
                #pragma clang loop unroll(full)
                for (int b = 0; b < BT; ++b) tot[rr][b] += float(h[p * OUT + o0 + rr]) * simd_sum(acc[rr][b]);
        }
        if (lane == 0) {
            #pragma clang loop unroll(full)
            for (int rr = 0; rr < R; ++rr)
                #pragma clang loop unroll(full)
                for (int b = 0; b < BT; ++b) y[b * OUT + o0 + rr] = static_cast<TO>(tot[rr][b]);
        }
    }
"""

# inner loop shared by both phases of _ONE_SRC: rows brow[R] of NWORDS sign words against xs words XOFF.. (macro)
_ONE_ROWS = r"""
#define SUC_LRB_ROWS(NWORDS, XOFF)                                                                            \
    for (uint w = lane; w < (NWORDS); w += 32) {                                                              \
        uint wd[R];                                                                                           \
        _Pragma("clang loop unroll(full)")                                                                    \
        for (int rr = 0; rr < R; ++rr) wd[rr] = brow[rr][w];                                                  \
        _Pragma("clang loop unroll(full)")                                                                    \
        for (uint q = 0; q < 4; ++q) {                                                                        \
            if (MODE == 0) {                                                                                  \
                _Pragma("clang loop unroll(full)")                                                            \
                for (int b = 0; b < BT; ++b) {                                                                \
                    float4 v0 = as_type<float4>(xs[(b * NV + 2 * q) * XWD + (XOFF) + w]);                      \
                    float4 v1 = as_type<float4>(xs[(b * NV + 2 * q + 1) * XWD + (XOFF) + w]);                  \
                    _Pragma("clang loop unroll(full)")                                                        \
                    for (int rr = 0; rr < R; ++rr) {                                                          \
                        uint m = wd[rr] >> (q * 8);                                                           \
                        acc[rr][b] += suc_sflip<0>(v0.x, m) + suc_sflip<1>(v0.y, m) + suc_sflip<2>(v0.z, m)   \
                                    + suc_sflip<3>(v0.w, m) + suc_sflip<4>(v1.x, m) + suc_sflip<5>(v1.y, m)   \
                                    + suc_sflip<6>(v1.z, m) + suc_sflip<7>(v1.w, m);                          \
                    }                                                                                         \
                }                                                                                             \
            } else {                                                                                          \
                uint4 mk[R];                                                                                  \
                _Pragma("clang loop unroll(full)")                                                            \
                for (int rr = 0; rr < R; ++rr) mk[rr] = lut[(wd[rr] >> (q * 8)) & 0xFFu];                     \
                _Pragma("clang loop unroll(full)")                                                            \
                for (int b = 0; b < BT; ++b) {                                                                \
                    uint4 xu = xs[(b * NV + q) * XWD + (XOFF) + w];                                           \
                    _Pragma("clang loop unroll(full)")                                                        \
                    for (int rr = 0; rr < R; ++rr) {                                                          \
                        uint4 v = xu ^ mk[rr];                                                                \
                        half2 hs = (as_type<half2>(v.x) + as_type<half2>(v.y))                                \
                                 + (as_type<half2>(v.z) + as_type<half2>(v.w));                               \
                        acc[rr][b] += float(hs.x) + float(hs.y);                                              \
                    }                                                                                         \
                }                                                                                             \
            }                                                                                                 \
        }                                                                                                     \
    }
"""

# ---------------------------------------------------------------------------------------------- mma (prefill)
# Template as vec, plus NB (batch rows of the launch), TT (tile type). grid = (row tiles·128, batch tiles, 1).
_MMA_SRC = """
    constexpr uint NROWS = STAGE == 1 ? NP * RP : OUT;
    constexpr uint NT = STAGE == 1 ? 1 : NP;
    constexpr uint KW = STAGE == 1 ? IN : RP;         // K extent of one term
    constexpr uint AS = 32 + 8;                       // padded tile strides (bank conflicts)
    threadgroup TT As[32 * AS];
    threadgroup TT Xs[32 * AS];
    threadgroup float Ys[32 * (32 + 4)];
    uint tid = thread_index_in_threadgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint row0 = threadgroup_position_in_grid.x * 32;
    uint b0 = threadgroup_position_in_grid.y * 32;
    simdgroup_matrix<float, 8, 8> acc[4];
    for (int nb = 0; nb < 4; ++nb) acc[nb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    uint ar = tid / 4, ap = tid % 4;                  // this thread unpacks row ar, bits 8ap .. 8ap+7
    uint arow = min(row0 + ar, NROWS - 1);
    uint xb = b0 + ar;                                // and stages batch row xb, columns 8ap .. 8ap+7
    for (uint p0 = 0; p0 < NT; ++p0) {
        uint p = STAGE == 1 ? row0 / RP : p0;
        decltype(bits + 0) brow;
        float hs = 1.0f;
        if (STAGE == 1) {
            brow = bits + (ulong(p) * RANK + min(arow % RP, uint(RANK - 1))) * W;
        } else {
            brow = bits + (ulong(p) * OUT + arow) * W;
            hs = float(sc[p * OUT + arow]);
        }
        auto xr = x + ulong(min(xb, uint(NB - 1))) * XW + (STAGE == 1 ? 0 : p * RP);
        for (uint k0 = 0; k0 < KW; k0 += 32) {
            uint m = brow[k0 / 32] >> (ap * 8);
            for (uint e = 0; e < 8; ++e) {
                float v = STAGE == 1 ? float(sc[p * IN + k0 + ap * 8 + e]) : hs;
                As[ar * AS + ap * 8 + e] = TT(((m >> e) & 1u) ? v : -v);
                Xs[ar * AS + ap * 8 + e] = xb < NB ? TT(xr[k0 + ap * 8 + e]) : TT(0);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint kk = 0; kk < 4; ++kk) {
                simdgroup_matrix<TT, 8, 8> am;
                simdgroup_load(am, As, AS, ulong2(kk * 8, sg * 8));
                for (int nb = 0; nb < 4; ++nb) {
                    simdgroup_matrix<TT, 8, 8> bm;
                    simdgroup_load(bm, Xs, AS, ulong2(kk * 8, nb * 8), true);
                    simdgroup_multiply_accumulate(acc[nb], am, bm, acc[nb]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    for (int nb = 0; nb < 4; ++nb) simdgroup_store(acc[nb], Ys, 36, ulong2(nb * 8, sg * 8));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < 1024; idx += 128) {
        uint b = idx / 32, rl = idx % 32, row = row0 + rl;
        if (row >= NROWS || b0 + b >= NB) continue;
        float s = 1.0f;
        if (STAGE == 1) {
            uint k = row % RP;
            s = k < RANK ? float(post[(row / RP) * RANK + k]) : 0.0f;
        }
        y[ulong(b0 + b) * YW + row] = static_cast<TO>(Ys[rl * 36 + b] * s);
    }
"""

# Expert stacks: tile t = grid.z uses expert eidx[t]; NB is then the tile size.
_SWITCH_PROLOGUE = """
    {
        uint suc_t = threadgroup_position_in_grid.z;
        ulong suc_e = ulong(eidx[suc_t]);
        bits += suc_e * ulong(STAGE == 1 ? NP * RANK * W : NP * OUT * W);
        sc += suc_e * ulong(STAGE == 1 ? NP * IN : NP * OUT);
        post += suc_e * ulong(STAGE == 1 ? NP * RANK : NP * OUT);
        x += ulong(suc_t) * ulong(NB * XW);
        y += ulong(suc_t) * ulong(NB * YW);
    }
"""


def _header() -> str:
    from suc.kernels.vq_matmul import _HEADER as VQ_HEADER
    return VQ_HEADER + _HEADER


@lru_cache(maxsize=None)
def _one_kernel():
    return mx.fast.metal_kernel(name="suc_lrb_one", input_names=["x", "vt", "g", "l", "u", "h", "cnt"],
                                output_names=["y", "t"], header=_header() + _ONE_ROWS, source=_ONE_SRC,
                                atomic_outputs=False)


@lru_cache(maxsize=None)
def _kernel(kind: str, switch: bool = False):
    body = (_SWITCH_PROLOGUE if switch else "") + {"vec": _VEC_SRC, "tg": _TG_SRC, "mma": _MMA_SRC, "mma2": _MMA2_SRC}[kind]
    return mx.fast.metal_kernel(name=f"suc_lrb_{'switch_' if switch else ''}{kind}",
                                input_names=["x", "bits", "sc", "post"] + (["eidx"] if switch else []),
                                output_names=["y"], header=_header(), source=body)


# ---------------------------------------------------------------------------------------------- launches

VEC_SG = 8                # simdgroups per threadgroup of the vec kernel (tg kernel: at most 32 // R)
TG_BYTES = 16384          # threadgroup x staging of the tg kernel
DECODE_KIND = "tg"        # decode kernel used by "auto" (vec: x from device memory per simdgroup)
# default rows per simdgroup by MODE and batch tile (M1 Ultra, logs of docs/littlebit_L3.md §3; R·BT beyond these
# spills registers: 10-80x slower); autotuned per device: lrb "vec_rows"
VEC_R = {0: {1: 4, 2: 2, 4: 1, 8: 1}, 1: {1: 4, 2: 4, 4: 4, 8: 2}}


def _vec_rows(bt: int, mode: int) -> int:
    from suc.kernels.autotune import lrb_choice
    c = (lrb_choice("vec_rows") or {}).get(str(mode))
    if c:
        v = c.get(str(bt)) or c.get(str(min((int(k) for k in c), key=lambda k: abs(k - bt))))
        if v:
            return int(v)
    d = VEC_R[mode]
    return d[min(d, key=lambda k: (abs(k - bt), k))]


HALF_VEC = True           # vec MODE 1 (half sums of 8 via a sign-mask LUT) for 16-bit activations


def vec_mode(dtype: mx.Dtype) -> int:
    """vec kernel MODE: 0 = float32 sign-XOR adds (float32 x), 1 = half2 adds of 8 sign-masked inputs per byte
    (fp16 / bf16 x; partial sums of 8 in half, then float32 accumulation)."""
    return 1 if HALF_VEC and dtype in (mx.float16, mx.bfloat16) else 0


TARGET_SIMDGROUPS = 2048  # split-K until a launch has about this many simdgroups (M1 Ultra: 64 cores)


def split_k(nrows: int, r: int, words: int) -> int:
    """K slices of the vec kernel: powers of two up to 8 while the launch has < TARGET_SIMDGROUPS simdgroups and
    every lane keeps at least one word per slice."""
    ks = 1
    while ks < 8 and -(-nrows // r) * ks < TARGET_SIMDGROUPS and words >= 64 * ks * 4:
        ks *= 2
    return ks


def mma_min_batch() -> int:
    from suc.kernels.autotune import lrb_choice
    c = lrb_choice("mma_min_batch")
    return int(c) if c else MMA_MIN_BATCH


def _tile_type(dtype: mx.Dtype) -> mx.Dtype:
    """mma tile type: half for 16-bit activations (both stages; bf16 x and the float32 t are rounded to half),
    float32 otherwise."""
    return mx.float16 if dtype in (mx.float16, mx.bfloat16) else mx.float32


def _stage(kind: str, stage: int, x, bits, sc, post, *, np_: int, rank: int, rp: int, inn: int, out: int,
           out_dtype, rows: int | None = None, eidx=None, n_tiles: int = 1, mode: int | None = None, tt=None, ks: int | None = None, nwl: int | None = None):
    """One stage launch over the batch rows of x (switch: n_tiles tiles of x.shape[0] // n_tiles rows each)."""
    nb = x.shape[0] // n_tiles
    w = bits.shape[-1]
    xw, yw = (inn, np_ * rp) if stage == 1 else (np_ * rp, out)
    nrows = np_ * rp if stage == 1 else out
    tmpl = [("STAGE", stage), ("NP", np_), ("RANK", rank), ("RP", rp), ("IN", inn), ("OUT", out), ("W", w),
            ("XW", xw), ("YW", yw), ("NB", nb)]
    inputs = [x, bits, sc, post] + ([eidx] if eidx is not None else [])
    k = _kernel(kind, eidx is not None)
    if kind in ("vec", "tg"):
        mode = vec_mode(x.dtype) if mode is None else mode
        r = rows or _vec_rows(nb, mode)
        sg = VEC_SG
        if kind == "vec":
            ks = split_k(nrows * n_tiles, r, w) if ks is None else ks
            if ks > 1:
                sg = ks                                      # one row group per threadgroup, ks K slices
            nwl = nwl or 1
            tmpl += [("KS", ks), ("NWL", nwl)]
        if kind == "tg":
            sg = max(1, min(VEC_SG, 32 // r))                # rows per threadgroup divide RP
            nv = 8 if mode == 0 else 4
            ch = max(1, min(w, TG_BYTES // (nb * nv * 16)))
            tmpl += [("CH", ch)]
        tmpl += [("BT", nb), ("R", r), ("SG", sg), ("MODE", mode), ("TO", out_dtype)]
        groups = -(-nrows // ((sg // (ks or 1)) * r)) if kind == "vec" else -(-nrows // (sg * r))
        grid, tg = (groups * sg * 32, 1, n_tiles), (sg * 32, 1, 1)
    elif kind == "mma2":
        tmpl += [("TO", out_dtype)]
        grid, tg = (-(-nrows // 64) * 128, -(-nb // 64), n_tiles), (128, 1, 1)
    else:
        tmpl += [("TT", tt or _tile_type(x.dtype)), ("TO", out_dtype)]
        grid, tg = (-(-nrows // MMA_TILE) * 128, -(-nb // MMA_TILE), n_tiles), (128, 1, 1)
    return k(inputs=inputs, template=tmpl, grid=grid, threadgroup=tg, output_shapes=[(x.shape[0], yw)],
             output_dtypes=[out_dtype])[0]


def _check(x, u_sign, vt_sign, h, g, l, rank: int, lead: int = 0):
    sh = lambda a: tuple(a.shape[lead:])  # noqa: E731
    np_, out, wr = sh(u_sign)
    inn = x.shape[-1]
    if inn % 32:
        raise ValueError(f"lrb kernels need in_features % 32 == 0, got {inn}")
    if wr != -(-rank // 32) or sh(vt_sign) != (np_, rank, inn // 32) or sh(h) != (np_, out) or \
            sh(g) != (np_, inn) or sh(l) != (np_, rank):
        raise ValueError(f"bad lrb shapes: u {u_sign.shape} vt {vt_sign.shape} h {h.shape} g {g.shape} "
                         f"l {l.shape}, rank {rank}, in {inn}")
    return np_, out, inn, 32 * wr


def lrb_matmul_metal(x: mx.array, u_sign: mx.array, vt_sign: mx.array, h: mx.array, g: mx.array, l: mx.array, *,
                     rank: int, path: str = "auto", out_dtype: mx.Dtype | None = None,
                     rows: int | None = None, mode: int | None = None, counter: mx.array | None = None) -> mx.array:
    """y (B, OUT) = x (B, IN) · Ŵᵀ of an lrb encoding (arrays of suc.quant.lowrank_binary, rotated basis if
    rotate_in). path "vec" (batch tiles ≤ VEC_MAX_BT), "mma", or "auto" (mma from mma_min_batch() rows)."""
    if path not in ("auto", "vec", "tg", "mma", "mma2", "one", "rec"):
        raise ValueError(f"unknown path {path!r}")
    if path == "rec":
        return lrb_rec_metal(x, u_sign, vt_sign, h, g, l, rank=rank, rows=rows, out_dtype=out_dtype)
    np_, out, inn, rp = _check(x, u_sign, vt_sign, h, g, l, rank)
    out_dtype = out_dtype or x.dtype
    b = x.shape[0]
    kind = path if path != "auto" else ("mma" if b >= mma_min_batch() else DECODE_KIND)
    if path == "auto" and (rec := rec_choice(b, np_, rp, inn, out, x.dtype)) is not None:
        return lrb_rec_metal(x, u_sign, vt_sign, h, g, l, rank=rank, ntg=rec[0], sg=rec[1], out_dtype=out_dtype)
    if path == "one":      # explicit only: the grid barrier can hang on a shared GPU (docs/littlebit_L3.md §7)
        if counter is None:
            raise ValueError("path 'one' needs a counter (new_counter())")
        return lrb_one_metal(x, u_sign, vt_sign, h, g, l, counter, rank=rank, mode=mode, out_dtype=out_dtype)
    kw = dict(np_=np_, rank=rank, rp=rp, inn=inn, out=out, rows=rows)
    if kind == "mma" and PREFILL_KIND == "mma2" and _tile_type(x.dtype) == mx.float16:
        kind = "mma2"
    if kind == "mma2":
        t = _stage("mma2", 1, x, vt_sign, g, l, out_dtype=mx.float16, **kw)
        return _stage("mma2", 2, t, u_sign, h, h, out_dtype=out_dtype, **kw)
    if kind == "mma":
        tt = _tile_type(x.dtype)
        t = _stage("mma", 1, x, vt_sign, g, l, out_dtype=mx.float32, tt=tt, **kw)
        return _stage("mma", 2, t, u_sign, h, h, out_dtype=out_dtype, tt=tt, **kw)
    ys = []
    for s0 in range(0, b, VEC_MAX_BT):
        xb = x[s0:s0 + VEC_MAX_BT]
        m = vec_mode(x.dtype) if mode is None else mode
        t = _stage(kind, 1, xb, vt_sign, g, l, out_dtype=mx.float32, mode=m, **kw)
        ys.append(_stage(kind, 2, t, u_sign, h, h, out_dtype=out_dtype, mode=m, **kw))
    return ys[0] if len(ys) == 1 else mx.concatenate(ys, axis=0)


def lrb_gather_matmul_metal(x: mx.array, u_sign: mx.array, vt_sign: mx.array, h: mx.array, g: mx.array,
                            l: mx.array, tile_experts: mx.array, *, rank: int, tile: int = 1, path: str = "auto",
                            out_dtype: mx.Dtype | None = None, rows: int | None = None,
                            mode: int | None = None) -> mx.array:
    """Expert stacks: arrays with a leading expert axis E (u_sign (E, P, OUT, WR), ...); x (T·tile, IN), tile t =
    rows [t·tile, (t+1)·tile) through expert tile_experts[t] -> (T·tile, OUT). vec for tile ≤ VEC_MAX_BT, else mma
    (path "auto")."""
    np_, out, inn, rp = _check(x, u_sign, vt_sign, h, g, l, rank, lead=1)
    n_t = tile_experts.shape[0]
    if x.shape[0] != n_t * tile:
        raise ValueError(f"x has {x.shape[0]} rows, expected {n_t} tiles x {tile}")
    kind = path if path != "auto" else ("mma" if tile > VEC_MAX_BT else DECODE_KIND)
    if kind in ("vec", "tg") and tile > VEC_MAX_BT:
        raise ValueError(f"vec tiles hold at most {VEC_MAX_BT} rows")
    out_dtype = out_dtype or x.dtype
    if kind == "mma" and PREFILL_KIND == "mma2" and _tile_type(x.dtype) == mx.float16:
        kind = "mma2"
    e = tile_experts.astype(mx.uint32)
    kw = dict(np_=np_, rank=rank, rp=rp, inn=inn, out=out, rows=rows, eidx=e, n_tiles=n_t,
              mode=(vec_mode(x.dtype) if mode is None else mode) if kind != "mma" else None,
              tt=_tile_type(x.dtype))
    t = _stage(kind, 1, x, vt_sign, g, l, out_dtype=mx.float16 if kind == "mma2" else mx.float32, **kw)
    return _stage(kind, 2, t, u_sign, h, h, out_dtype=out_dtype, **kw)


def lrb_arrays(e) -> tuple:
    """(u_sign, vt_sign, h, g, l) of an lrb Encoded (already the execution layout)."""
    a = e.arrays
    return a["u_sign"], a["vt_sign"], a["h"], a["g"], a["l"]


def lrb_matmul_reference(x: mx.array, e) -> mx.array:
    """x · Ŵᵀ in the ROTATED basis (no inverse input rotation), float32, from the Python decoder."""
    from suc.quant.lowrank_binary import decode_lrb
    from suc.quant.codecs import Encoded
    p = dict(e.params)
    p["rotate_in"] = False
    w = decode_lrb(Encoded(e.codec, e.shape, p, e.arrays))
    return x.astype(mx.float32) @ w.T


# ---------------------------------------------------------------------------------------------- single launch
ONE_NTG = 32              # persistent threadgroups of the one-launch kernel (must all be co-resident)
ONE_SG = 8
ONE_MAX_OUT = 4096        # "auto" uses the one-launch kernel up to this many output rows (B ≤ ONE_MAX_BT)
ONE_MAX_BT = 2
ONE_TG_BYTES = 28 * 1024  # threadgroup staging budget (xs + LUT)
COUNTER_WORDS = 4096      # counter buffers are large enough to be bound as device (not constant) memory


def new_counter() -> mx.array:
    """Grid-barrier counter of the one-launch kernel: one per module (never shared by concurrently running calls)."""
    return mx.zeros((COUNTER_WORDS,), mx.uint32)


def one_fits(inn: int, np_: int, wr: int, bt: int, mode: int) -> bool:
    nv = 8 if mode == 0 else 4
    return bt <= ONE_MAX_BT and bt * nv * max(inn // 32, np_ * wr) * 16 + 4096 <= ONE_TG_BYTES


def lrb_one_metal(x: mx.array, u_sign: mx.array, vt_sign: mx.array, h: mx.array, g: mx.array, l: mx.array,
                  counter: mx.array, *, rank: int, rows: int | None = None, ntg: int | None = None,
                  mode: int | None = None, out_dtype: mx.Dtype | None = None) -> mx.array:
    """y = x Ŵᵀ in ONE launch (both stages, grid barrier on `counter`, see _ONE_SRC). Decode only (B ≤ ONE_MAX_BT,
    one_fits). counter: new_counter(), owned by the caller, never used by two calls that may run concurrently."""
    np_, out, inn, rp = _check(x, u_sign, vt_sign, h, g, l, rank)
    b = x.shape[0]
    mode = vec_mode(x.dtype) if mode is None else mode
    wr = rp // 32
    if not one_fits(inn, np_, wr, b, mode):
        raise ValueError(f"one-launch kernel: shape in {inn}, paths {np_}, rank {rank}, batch {b} does not fit")
    r = rows or (2 if b > 1 else 4)
    while out % r or rp % r:
        r //= 2
    ntg = ntg or ONE_NTG
    out_dtype = out_dtype or x.dtype
    tmpl = [("NP", np_), ("RANK", rank), ("RP", rp), ("IN", inn), ("OUT", out), ("WIN", inn // 32), ("WR", wr),
            ("BT", b), ("R", r), ("SG", ONE_SG), ("NTG", ntg), ("MODE", mode), ("TO", out_dtype)]
    return _one_kernel()(inputs=[x, vt_sign, g, l, u_sign, h, counter], template=tmpl,
                         grid=(ntg * ONE_SG * 32, 1, 1), threadgroup=(ONE_SG * 32, 1, 1),
                         output_shapes=[(b, out), (b, np_ * rp)], output_dtypes=[out_dtype, mx.float32])[0]


REC_SG = 16               # simdgroups per threadgroup of the rec kernel
REC_NTG = 8               # threadgroups (each recomputes t)
REC_TG_BYTES = 28 * 1024


# "auto" uses rec at B = 1 when its redundant stage-1 work is small (M1 Ultra A/B, docs/littlebit_L3.md §7):
# out ≤ 4096 and P·RP·IN ≤ REC_MAX_BITS_SMALL sign bits -> (1 threadgroup, 24 simdgroups); larger out (MLP) only up to
# REC_MAX_BITS_LARGE -> (2, 24). Measured wins: k / v at every rate, q / o up to 1.5 bpw, gate / up at 0.55 bpw.
REC_MAX_BITS_SMALL = 12_600_000
REC_MAX_BITS_LARGE = 7_000_000
USE_REC = True


def rec_choice(b: int, np_: int, rp: int, inn: int, out: int, dtype) -> tuple[int, int] | None:
    if not USE_REC or b != 1 or dtype not in (mx.float16, mx.bfloat16) or not rec_fits(inn, np_, rp, b):
        return None
    bits = np_ * rp * inn
    if out <= ONE_MAX_OUT and bits <= REC_MAX_BITS_SMALL:
        return 1, 24
    if out > ONE_MAX_OUT and bits <= REC_MAX_BITS_LARGE:
        return 2, 24
    return None


def rec_fits(inn: int, np_: int, rp: int, bt: int) -> bool:
    return bt <= ONE_MAX_BT and 2 * bt * (inn + np_ * rp) + 4096 <= REC_TG_BYTES


@lru_cache(maxsize=None)
def _rec_kernel():
    return mx.fast.metal_kernel(name="suc_lrb_rec", input_names=["x", "vt", "g", "l", "u", "h"], output_names=["y"],
                                header=_header() + _REC_ROWS, source=_REC_SRC)


def lrb_rec_metal(x: mx.array, u_sign: mx.array, vt_sign: mx.array, h: mx.array, g: mx.array, l: mx.array, *,
                  rank: int, rows: int | None = None, ntg: int | None = None, sg: int | None = None,
                  out_dtype: mx.Dtype | None = None) -> mx.array:
    """y = x Ŵᵀ in ONE launch, t recomputed by each of the ntg threadgroups (_REC_SRC); 16-bit math (MODE 1)."""
    np_, out, inn, rp = _check(x, u_sign, vt_sign, h, g, l, rank)
    b = x.shape[0]
    if not rec_fits(inn, np_, rp, b):
        raise ValueError(f"rec kernel: in {inn}, paths {np_}, rank {rank}, batch {b} does not fit")
    r = rows or (2 if b > 1 else 4)
    ntg = ntg or REC_NTG
    sg = sg or REC_SG
    out_dtype = out_dtype or x.dtype
    tmpl = [("NP", np_), ("RANK", rank), ("RP", rp), ("IN", inn), ("OUT", out), ("WIN", inn // 32), ("WR", rp // 32),
            ("BT", b), ("R", r), ("SG", sg), ("NTG", ntg), ("TO", out_dtype)]
    return _rec_kernel()(inputs=[x, vt_sign, g, l, u_sign, h], template=tmpl, grid=(ntg * sg * 32, 1, 1),
                         threadgroup=(sg * 32, 1, 1), output_shapes=[(b, out)], output_dtypes=[out_dtype])[0]


class LrbLinear(nn.Module):
    """nn.Linear replacement running an lrb Encoded through lrb_matmul_metal (input RHT applied to x in float32 when
    the encoding has rotate_in; then the kernels run on float32 x). Output in the activation dtype."""
    n_residual = 0

    def __init__(self, e, bias: mx.array | None = None):
        super().__init__()
        self.u_sign, self.vt_sign, self.h, self.g, self.l = lrb_arrays(e)
        self._rank = int(e.params["rank"])
        self._shape = tuple(e.shape)
        if e.params.get("rotate_in"):
            from suc.quant.hadamard import random_signs
            self.signs_in = random_signs(self._shape[1], int(e.params["seed_in"]))
        if bias is not None:
            self.bias = bias

    def __call__(self, x: mx.array) -> mx.array:
        lead, inn = x.shape[:-1], x.shape[-1]
        x2 = x.reshape(-1, inn)
        if "signs_in" in self:
            from suc.kernels.suc_linear import fast_rht
            x2 = fast_rht(x2, self.signs_in)
        y = lrb_matmul_metal(x2, self.u_sign, self.vt_sign, self.h, self.g, self.l, rank=self._rank,
                             out_dtype=x.dtype)
        if "bias" in self:
            y = y + self.bias
        return y.reshape(*lead, self._shape[0])


class LrbSwitchLinear(nn.Module):
    """Drop-in replacement for mlx-lm SwitchLinear over E lrb experts of one code layout (rank, paths; no input rotation):
    arrays stacked on a leading expert axis, every routed row its own tile (lrb_gather_matmul_metal, tile = 1: the
    decode kernel "tg" for every row count, so a row's bits never depend on the other rows). The C++ runtime runs the
    same kernels through an offset table (cpp/src/metal/switch.cpp)."""
    n_residual = 0          # convert_to_compressed report rows (as MXFP4SwitchLinear)

    def __init__(self, encodings: list, bias: mx.array | None = None):
        super().__init__()
        e0 = encodings[0]
        key = lrb_layout(e0)
        for e in encodings:
            if lrb_layout(e) != key:
                raise ValueError(f"lrb experts of one stack differ in layout: {lrb_layout(e)} vs {key}")
            if e.params.get("rotate_in"):
                raise NotImplementedError("lrb expert stacks with an input rotation")
        self.u_sign, self.vt_sign, self.h, self.g, self.l = (
            mx.stack([lrb_arrays(e)[i] for e in encodings]) for i in range(5))
        self._rank = int(e0.params["rank"])
        self.out_features, self.in_features = int(e0.shape[0]), int(e0.shape[1])
        self.num_experts = len(encodings)
        if bias is not None:
            self.bias = bias

    def rows(self, x2: mx.array, eidx: mx.array) -> mx.array:
        """y (N, out) for x2 (N, in), row n through expert eidx[n]."""
        return lrb_gather_matmul_metal(x2, self.u_sign, self.vt_sign, self.h, self.g, self.l, eidx.astype(mx.uint32),
                                       rank=self._rank, tile=1, out_dtype=x2.dtype)

    def __call__(self, x: mx.array, indices: mx.array, sorted_indices: bool = False) -> mx.array:
        """SwitchLinear contract: x (*bx, R, in), indices (*bi) -> (*broadcast(bx, bi), R, out)."""
        r = x.shape[-2]
        batch = tuple(np.broadcast_shapes(tuple(x.shape[:-2]), tuple(indices.shape)))
        x2 = mx.broadcast_to(x, (*batch, r, self.in_features)).reshape(-1, self.in_features)
        e = mx.broadcast_to(indices.astype(mx.uint32).reshape(*indices.shape, 1), (*batch, r)).reshape(-1)
        y = self.rows(x2, e).reshape(*batch, r, self.out_features)
        if "bias" in self:
            y = y + mx.take(self.bias, indices, axis=0)[..., None, :]
        return y


def lrb_layout(e) -> tuple:
    """Code layout key of an lrb Encoded (experts of one stack must share it)."""
    p = e.params
    return ("lrb", int(p["rank"]), int(e.arrays["u_sign"].shape[0]), bool(p.get("rotate_in")), tuple(e.shape))


def is_lrb(e) -> bool:
    return isinstance(getattr(e, "codec", None), str) and e.codec.startswith("lrb_")


__all__ = ["LrbLinear", "LrbSwitchLinear", "lrb_layout", "is_lrb", "lrb_one_metal", "new_counter", "lrb_matmul_metal", "lrb_gather_matmul_metal", "lrb_matmul_reference", "lrb_arrays", "mma_min_batch"]
