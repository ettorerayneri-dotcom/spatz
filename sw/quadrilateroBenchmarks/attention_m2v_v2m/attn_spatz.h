// Copyright 2026 ETH Zurich and University of Bologna.
// SPDX-License-Identifier: Apache-2.0
// Author: Ettore Rayneri, ETH Zurich

// Vector lengths at LMUL 1, 2, 4, 8 (a tile of T x T is one group of 8)
#define VL1 (2 * T)
#define VL2 (4 * T)
#define VL4 (8 * T)
#define VL8 (16 * T)
_Static_assert(VL8 == TILE, "a tile is a group of 8 vector registers");

// FP32 constants (bits), loaded once into ft0..ft11
#define SCH_A 0x49b8aa3b       // ft0   2^23 / ln 2 / sqrt(D)        Schraudolph's exp (P)
#define SCH_B 0x4e7de250       // ft1   127 * 2^23 - 486411
#define LOG2E_8 0x3e38aa3b     // ft2   log2(e) / sqrt(D)            accurate exp (alpha)
#define F_M126 0xc2fc0000      // ft3   -126
#define C5 0x3aaec3ff          // ft4   2^f = 1 + C1 f + ... + C5 f^5, |f| <= 1/2
#define C4 0x3c1d955b          // ft5
#define C3 0x3d635847          // ft6
#define C2 0x3e75fdf0          // ft7
#define C1 0x3f317218          // ft8
#define F_ONE 0x3f800000       // ft9
#define F_TWO 0x40000000       // ft10                               Newton (1/l)
#define F_NINF 0xff800000      // ft11  -inf                         m of a new query tile
#define RCP_MAGIC 0x7EF311C3   //       first guess of 1/x from the bits of x
_Static_assert(D == 64, "sqrt(D) is in SCH_A and LOG2E_8");

// State saved in mlbuf: m and l of each query tile of the group (4 * T words per tile), then a ring
// of 4 slots with alpha and 1/l of block b, for its output update (4 * T words per slot).
#define ML(mlb, b) ((mlb) + BQI(b) * 4 * T)
#define ALPHA_SLOT(mlb, b) ((mlb) + QG * 4 * T + ((b) & 3) * 4 * T)

#define INLINE static inline __attribute__((always_inline))

// Vector registers. One register = 2 keys x 16 queries; what has one value per query (max, m, l, alpha)
// is kept twice, in both halves of a register.
//   v0..v15   S^T, P, T, O^T
//   v16..v23  b - a*m, then P of keys 0..15: quadrilatero's until release.mv, in the next block
//   v24 m   v25 l   v26 alpha   v28 max of keys 0..31   v29 max, then sum   v27, v30, v31 temporaries
// Every function starts and ends at LMUL 1, vl = VL1.

// ---------------------------------------------------------------- output update

// Next slice of T from quadrilatero (m12) into v0..v7; leaves LMUL 8
INLINE void take_t(void) {
  asm volatile("lock.vm m12, %0, %1" ::"i"(RMUL_2), "i"(CMUL_2) : "memory");
  asm volatile("li t0, %[vl8]                     \n\t"
               "vsetvli zero, t0, e32, m8, ta, ma \n\t"
               "li t1, 0                          \n\t"
               "move.vm v0, m12, t1               \n\t"
               :: [vl8] "i"(VL8) : "t0", "t1", "memory");
  asm volatile("release.vm m12, %0, %1" ::"i"(RMUL_2), "i"(CMUL_2) : "memory");
}

// v8..v15 times 1/l (v28)
INLINE void normalize_o(void) {
  asm volatile("vfmul.vv v8, v8, v28              \n\t"
               "vfmul.vv v9, v9, v28              \n\t"
               "vfmul.vv v10, v10, v28            \n\t"
               "vfmul.vv v11, v11, v28            \n\t"
               "vfmul.vv v12, v12, v28            \n\t"
               "vfmul.vv v13, v13, v28            \n\t"
               "vfmul.vv v14, v14, v28            \n\t"
               "vfmul.vv v15, v15, v28            \n\t"
               ::: "memory");
}

// First key block: O^T = T, and / l if it is also the last one (L = 64)
INLINE void first_o(float *o, unsigned last) {
#pragma clang loop unroll(disable)
  for (int t = 0; t < D / T; t++, o += TILE) {
    take_t();
    // a store reads registers just written by move.vm too early: through the FPU first
    asm volatile("vfmul.vf v8, v0, ft9              \n\t" ::: "memory");  // times 1
    if (last) {
      asm volatile("li t0, %[vl1]                     \n\t"
                   "vsetvli zero, t0, e32, m1, ta, ma \n\t"
                   :: [vl1] "i"(VL1) : "t0", "memory");
      normalize_o();
      asm volatile("li t0, %[vl8]                     \n\t"
                   "vsetvli zero, t0, e32, m8, ta, ma \n\t"
                   :: [vl8] "i"(VL8) : "t0", "memory");
    }
    asm volatile("vse32.v v8, (%0)                  \n\t"
                 "li t0, %[vl1]                     \n\t"
                 "vsetvli zero, t0, e32, m1, ta, ma \n\t"
                 ::"r"(o), [vl1] "i"(VL1) : "t0", "memory");
  }
}

// Other key blocks: O^T = alpha O^T + T (alpha in v27), and / l on the last one
INLINE void next_o(float *o, unsigned last) {
#pragma clang loop unroll(disable)
  for (int t = 0; t < D / T; t++, o += TILE) {
    take_t();
    asm volatile("vle32.v v8, (%0)                  \n\t"
                 "li t0, %[vl1]                     \n\t"
                 "vsetvli zero, t0, e32, m1, ta, ma \n\t"
                 "vslideup.vi v31, v15, %[t]        \n\t"   // waits for the end of the load
                 "vfmadd.vv v8, v27, v0             \n\t"   // LMUL 1: alpha is one register
                 "vfmadd.vv v9, v27, v1             \n\t"
                 "vfmadd.vv v10, v27, v2            \n\t"
                 "vfmadd.vv v11, v27, v3            \n\t"
                 "vfmadd.vv v12, v27, v4            \n\t"
                 "vfmadd.vv v13, v27, v5            \n\t"
                 "vfmadd.vv v14, v27, v6            \n\t"
                 "vfmadd.vv v15, v27, v7            \n\t"
                 ::"r"(o), [vl1] "i"(VL1), [t] "i"(T) : "t0", "memory");
    if (last) normalize_o();
    asm volatile("li t0, %[vl8]                     \n\t"
                 "vsetvli zero, t0, e32, m8, ta, ma \n\t"
                 "vse32.v v8, (%0)                  \n\t"
                 "li t0, %[vl1]                     \n\t"
                 "vsetvli zero, t0, e32, m1, ta, ma \n\t"
                 ::"r"(o), [vl8] "i"(VL8), [vl1] "i"(VL1) : "t0", "memory");
  }
}

// ---------------------------------------------------------------- softmax

// S^T of the next 32 keys from quadrilatero (m12, m8) into v0..v15
static void HOT take_s(void) {
  asm volatile("lock.vm m12, %0, %1" ::"i"(RMUL_2), "i"(CMUL_2) : "memory");
  asm volatile("li t0, %[vl8]                     \n\t"
               "vsetvli zero, t0, e32, m8, ta, ma \n\t"
               "li t1, 0                          \n\t"
               "move.vm v0, m12, t1               \n\t"
               :: [vl8] "i"(VL8) : "t0", "t1", "memory");
  asm volatile("release.vm m12, %0, %1" ::"i"(RMUL_2), "i"(CMUL_2) : "memory");
  asm volatile("lock.vm m8, %0, %1" ::"i"(RMUL_2), "i"(CMUL_2) : "memory");
  asm volatile("li t1, 0                          \n\t"
               "move.vm v8, m8, t1                \n\t"
               "li t0, %[vl1]                     \n\t"
               "vsetvli zero, t0, e32, m1, ta, ma \n\t"
               :: [vl1] "i"(VL1) : "t0", "t1", "memory");
  asm volatile("release.vm m8, %0, %1" ::"i"(RMUL_2), "i"(CMUL_2) : "memory");
}

// m (v24) and l (v25) of the query tile of block c: -inf and 0 on its first key block
static void HOT load_ml(float *mlb, unsigned c) {
  float *ml = ML(mlb, c);
  if (BKB(c) == 0)
    asm volatile("vfmv.v.f v24, ft11                \n\t"
                 "vmv.v.i v25, 0                    \n\t"
                 ::: "memory");
  else
    asm volatile("vle32.v v24, (%0)                 \n\t"
                 "vle32.v v25, (%1)" ::"r"(ml), "r"(ml + VL1) : "memory");
}

// v28 = max over keys 0..31 (v0..v15): 16 registers to 8, 4, 2, 1, then the two halves of the last
// one. In v24..v31, since quadrilatero may still be reading v16..v23.
static void HOT max_lo(void) {
  asm volatile("li t0, %[vl8]                     \n\t"
               "vsetvli zero, t0, e32, m8, ta, ma \n\t"
               "vfmax.vv v24, v0, v8              \n\t"
               "li t0, %[vl4]                     \n\t"
               "vsetvli zero, t0, e32, m4, ta, ma \n\t"
               "vfmax.vv v24, v24, v28            \n\t"
               "li t0, %[vl2]                     \n\t"
               "vsetvli zero, t0, e32, m2, ta, ma \n\t"
               "vfmax.vv v24, v24, v26            \n\t"
               "li t0, %[vl1]                     \n\t"
               "vsetvli zero, t0, e32, m1, ta, ma \n\t"
               "vfmax.vv v24, v24, v25            \n\t"
               "vslideup.vi v31, v24, %[t]        \n\t"   // waits for v24: vslidedown would read it too early
               "vslidedown.vi v30, v24, %[t]      \n\t"   // v30 = v24 with its halves swapped
               "vslideup.vi v30, v24, %[t]        \n\t"
               "vfmax.vv v28, v24, v30            \n\t"
               :: [vl8] "i"(VL8), [vl4] "i"(VL4), [vl2] "i"(VL2), [vl1] "i"(VL1), [t] "i"(T)
               : "t0", "memory");
}

// v29 = max over keys 32..63 (v0..v15). m, l and v28 leave no group of 8 free: two running maxima
// at LMUL 2, in v26 and v30.
static void HOT max_hi(void) {
  asm volatile("li t0, %[vl2]                     \n\t"
               "vsetvli zero, t0, e32, m2, ta, ma \n\t"
               "vfmax.vv v26, v0, v2              \n\t"
               "vfmax.vv v30, v4, v6              \n\t"
               "vfmax.vv v26, v26, v8             \n\t"
               "vfmax.vv v30, v30, v10            \n\t"
               "vfmax.vv v26, v26, v12            \n\t"
               "vfmax.vv v30, v30, v14            \n\t"
               "vfmax.vv v26, v26, v30            \n\t"
               "li t0, %[vl1]                     \n\t"
               "vsetvli zero, t0, e32, m1, ta, ma \n\t"
               "vfmax.vv v29, v26, v27            \n\t"
               "vslideup.vi v31, v29, %[t]        \n\t"   // as in max_lo
               "vslidedown.vi v30, v29, %[t]      \n\t"
               "vslideup.vi v30, v29, %[t]        \n\t"
               "vfmax.vv v29, v29, v30            \n\t"
               :: [vl2] "i"(VL2), [vl1] "i"(VL1), [t] "i"(T) : "t0", "memory");
}

// v29 = sum of the 8 registers v0..v7 (overwritten), as in max_lo
INLINE void sum_v0_v7(void) {
  asm volatile("li t0, %[vl4]                     \n\t"
               "vsetvli zero, t0, e32, m4, ta, ma \n\t"
               "vfadd.vv v0, v0, v4               \n\t"
               "li t0, %[vl2]                     \n\t"
               "vsetvli zero, t0, e32, m2, ta, ma \n\t"
               "vfadd.vv v0, v0, v2               \n\t"
               "li t0, %[vl1]                     \n\t"
               "vsetvli zero, t0, e32, m1, ta, ma \n\t"
               "vfadd.vv v0, v0, v1               \n\t"
               "vslideup.vi v31, v0, %[t]         \n\t"   // as in max_lo
               "vslidedown.vi v30, v0, %[t]       \n\t"
               "vslideup.vi v30, v0, %[t]         \n\t"
               "vfadd.vv v29, v0, v30             \n\t"
               :: [vl4] "i"(VL4), [vl2] "i"(VL2), [vl1] "i"(VL1), [t] "i"(T) : "t0", "memory");
}

// v29 = sum of P over keys 32..63 (v0..v15)
static void HOT sum_hi(void) {
  asm volatile("li t0, %[vl8]                     \n\t"
               "vsetvli zero, t0, e32, m8, ta, ma \n\t"
               "vfadd.vv v0, v0, v8               \n\t"
               :: [vl8] "i"(VL8) : "t0", "memory");
  sum_v0_v7();
}

// From the two maxima (v28, v29): new m (v24) and alpha = exp((m_old - m) / sqrt(d)) (v26). An
// accurate exp, 2^n * 2^f: the error of Schraudolph's would build up over the key blocks.
static void HOT sm_alpha(void) {
  asm volatile("vfmax.vv v29, v29, v28            \n\t"
               "vfmax.vv v30, v24, v29            \n\t"   // new m
               "vfsub.vv v31, v24, v30            \n\t"   // old m - new m
               "vfmax.vv v24, v24, v29            \n\t"   // m = new m
               "vfmul.vf v31, v31, ft2            \n\t"   // t = (old m - new m) log2(e) / sqrt(D)
               "vfmax.vf v31, v31, ft3            \n\t"   // t >= -126 (it may be -inf)
               "vfcvt.x.f.v v27, v31              \n\t"   // n = round(t)
               "vfcvt.f.x.v v29, v27              \n\t"
               "vfsub.vv v31, v31, v29            \n\t"   // f = t - n
               "vfmv.v.f v29, ft4                 \n\t"   // 2^f: C5 .. C1, 1 (Horner)
               "vfmul.vv v29, v29, v31            \n\t"
               "vfadd.vf v29, v29, ft5            \n\t"
               "vfmul.vv v29, v29, v31            \n\t"
               "vfadd.vf v29, v29, ft6            \n\t"
               "vfmul.vv v29, v29, v31            \n\t"
               "vfadd.vf v29, v29, ft7            \n\t"
               "vfmul.vv v29, v29, v31            \n\t"
               "vfadd.vf v29, v29, ft8            \n\t"
               "vfmul.vv v29, v29, v31            \n\t"
               "vfadd.vf v29, v29, ft9            \n\t"
               "vsll.vi v27, v27, 23              \n\t"   // n into the exponent
               "vadd.vv v26, v29, v27             \n\t"
               ::: "memory");
}

// Schraudolph's exp of a score s: the bits of P are the integer part of a*s + (b - a*m), with a in ft0
// and b in ft1. b - a*m has one value per query: it is copied over a whole register group.

// b - a*m into v16..v23, for exp_lo. The first write of v16..v23 in a block: it waits until
// quadrilatero has released the P of the block before.
static void HOT exp_const(void) {
  asm volatile("li t0, %[vl8]                     \n\t"
               "vsetvli zero, t0, e32, m8, ta, ma \n\t"
               "vfmv.v.f v16, ft1                 \n\t"
               "li t0, %[vl1]                     \n\t"
               "vsetvli zero, t0, e32, m1, ta, ma \n\t"
               "vfnmsac.vf v16, ft0, v24          \n\t"
               "vfnmsac.vf v17, ft0, v24          \n\t"
               "vfnmsac.vf v18, ft0, v24          \n\t"
               "vfnmsac.vf v19, ft0, v24          \n\t"
               "vfnmsac.vf v20, ft0, v24          \n\t"
               "vfnmsac.vf v21, ft0, v24          \n\t"
               "vfnmsac.vf v22, ft0, v24          \n\t"
               "vfnmsac.vf v23, ft0, v24          \n\t"
               :: [vl8] "i"(VL8), [vl1] "i"(VL1) : "t0", "memory");
}

// P of keys 32..63 in place (v0..v15), b - a*m in v30 / v31: v16..v23 are still quadrilatero's
static void HOT exp_hi(void) {
  asm volatile("li t0, %[vl2]                     \n\t"
               "vsetvli zero, t0, e32, m2, ta, ma \n\t"
               "vfmv.v.f v30, ft1                 \n\t"
               "li t0, %[vl1]                     \n\t"
               "vsetvli zero, t0, e32, m1, ta, ma \n\t"
               "vfnmsac.vf v30, ft0, v24          \n\t"
               "vfnmsac.vf v31, ft0, v24          \n\t"
               "li t0, %[vl2]                     \n\t"
               "vsetvli zero, t0, e32, m2, ta, ma \n\t"
               "vfmadd.vf v0, ft0, v30            \n\t"
               "vfmadd.vf v2, ft0, v30            \n\t"
               "vfmadd.vf v4, ft0, v30            \n\t"
               "vfmadd.vf v6, ft0, v30            \n\t"
               "vfmadd.vf v8, ft0, v30            \n\t"
               "vfmadd.vf v10, ft0, v30           \n\t"
               "vfmadd.vf v12, ft0, v30           \n\t"
               "vfmadd.vf v14, ft0, v30           \n\t"
               "vfcvt.rtz.xu.f.v v0, v0           \n\t"
               "vfcvt.rtz.xu.f.v v2, v2           \n\t"
               "vfcvt.rtz.xu.f.v v4, v4           \n\t"
               "vfcvt.rtz.xu.f.v v6, v6           \n\t"
               "vfcvt.rtz.xu.f.v v8, v8           \n\t"
               "vfcvt.rtz.xu.f.v v10, v10         \n\t"
               "vfcvt.rtz.xu.f.v v12, v12         \n\t"
               "vfcvt.rtz.xu.f.v v14, v14         \n\t"
               "li t0, %[vl1]                     \n\t"
               "vsetvli zero, t0, e32, m1, ta, ma \n\t"
               :: [vl2] "i"(VL2), [vl1] "i"(VL1) : "t0", "memory");
}

// v0..v15 (32 keys x 16 queries) to p
static void HOT store_32keys(float *p) {
  asm volatile("li t0, %[vl8]                     \n\t"
               "vsetvli zero, t0, e32, m8, ta, ma \n\t"
               "vse32.v v0, (%0)                  \n\t"
               "vse32.v v8, (%1)                  \n\t"
               "li t0, %[vl1]                     \n\t"
               "vsetvli zero, t0, e32, m1, ta, ma \n\t"
               ::"r"(p), "r"(p + TILE), [vl8] "i"(VL8), [vl1] "i"(VL1) : "t0", "memory");
}

// v0..v15 from p
static void HOT load_32keys(const float *p) {
  asm volatile("li t0, %[vl8]                     \n\t"
               "vsetvli zero, t0, e32, m8, ta, ma \n\t"
               "vle32.v v0, (%0)                  \n\t"
               "vle32.v v8, (%1)                  \n\t"
               "li t0, %[vl1]                     \n\t"
               "vsetvli zero, t0, e32, m1, ta, ma \n\t"
               "vslideup.vi v31, v15, %[t]        \n\t"   // waits for the end of the load, for exp_lo
               ::"r"(p), "r"(p + TILE), [vl8] "i"(VL8), [vl1] "i"(VL1), [t] "i"(T)
               : "t0", "memory");
}

// P of keys 0..31 (v0..v15), and v29 = their sum. Keys 16..31 in place and to p; keys 0..15 into
// v16..v23, for quadrilatero: free.vm of v16 (keys 0..7) and v20 (keys 8..15), after their last use
// here, since the scoreboard only remembers the last reader of a register.
static void HOT exp_lo(float *p) {
  asm volatile("li t0, %[vl8]                     \n\t"
               "vsetvli zero, t0, e32, m8, ta, ma \n\t"
               "vfmadd.vf v8, ft0, v16            \n\t"   // keys 16..31: v8 = a*v8 + v16
               "vfmacc.vf v16, ft0, v0            \n\t"   // keys 0..15: v16 = a*v0 + v16
               "vfcvt.rtz.xu.f.v v8, v8           \n\t"
               "vfcvt.rtz.xu.f.v v16, v16         \n\t"
               "vse32.v v8, (%0)                  \n\t"
               "li t0, %[vl1]                     \n\t"
               "vsetvli zero, t0, e32, m1, ta, ma \n\t"
               ::"r"(p + TILE), [vl8] "i"(VL8), [vl1] "i"(VL1) : "t0", "memory");
  asm volatile("li t0, %[vl8]                     \n\t"
               "vsetvli zero, t0, e32, m8, ta, ma \n\t"
               "vfadd.vv v0, v16, v8              \n\t"
               :: [vl8] "i"(VL8) : "t0", "memory");
  sum_v0_v7();
  asm volatile("li t0, %[vl4]                     \n\t"
               "vsetvli zero, t0, e32, m4, ta, ma \n\t"
               "free.vm v16                       \n\t"
               "free.vm v20                       \n\t"
               "li t0, %[vl1]                     \n\t"
               "vsetvli zero, t0, e32, m1, ta, ma \n\t"
               :: [vl4] "i"(VL4), [vl1] "i"(VL1) : "t0", "memory");
}

// alpha of block c, for its output update
static void HOT store_alpha(float *mlb, unsigned c) {
  asm volatile("vse32.v v26, (%0)" ::"r"(ALPHA_SLOT(mlb, c)) : "memory");
}

// l = l + sum of keys 0..31 (v29), then saved: m and l for the next key block or, after the last
// one, 1/l for the output update of block c
static void HOT store_ml(float *mlb, unsigned c) {
  float *ml = ML(mlb, c);
  asm volatile("vfadd.vv v25, v25, v29" ::: "memory");
  if (BKB(c) == NKB - 1)
    asm volatile("li t0, %1                         \n\t"
                 "vrsub.vx v27, v25, t0             \n\t"   // x = first guess of 1/l
                 "vfmul.vv v30, v25, v27            \n\t"   // 3 Newton steps: x = x (2 - l x)
                 "vfrsub.vf v30, v30, ft10          \n\t"
                 "vfmul.vv v27, v27, v30            \n\t"
                 "vfmul.vv v30, v25, v27            \n\t"
                 "vfrsub.vf v30, v30, ft10          \n\t"
                 "vfmul.vv v27, v27, v30            \n\t"
                 "vfmul.vv v30, v25, v27            \n\t"
                 "vfrsub.vf v30, v30, ft10          \n\t"
                 "vfmul.vv v27, v27, v30            \n\t"
                 "vse32.v v27, (%0)                 \n\t"
                 ::"r"(ALPHA_SLOT(mlb, c) + VL1), "i"(RCP_MAGIC) : "t0", "memory");
  else
    asm volatile("vse32.v v24, (%0)                 \n\t"
                 "vse32.v v25, (%1)" ::"r"(ml), "r"(ml + VL1) : "memory");
}

// ---------------------------------------------------------------- DMA

// Called once every few blocks: out of the hot section
#define COLD __attribute__((noinline))
static uint32_t k_tx, q_tx, v_tx, out_tx[2][QG];  // transfer ids
static int k_pend, q_pend, v_pend;                // transfers not yet waited for

// K and V of K/V block j, Q of query group g, from L3 to their buffer
static inline uint32_t dma_k(int j) {
  return dma_1d(kbuf[j & 1], QK_K_L3 + (j % NKB) * W_K, W_K * 4);
}
static inline uint32_t dma_v(int j) {
  return dma_1d(vbuf[j & 1], attn_v + (j % NKB) * W_V, W_V * 4);
}
static inline uint32_t dma_q(int g) {
  const uint32_t *q = QK_Q + g * (QG * T * QK_ROW_B / 4);
  return dma_2d(qbuf[g & 1], q, QK_ROW_B, Q_ROW_B, QK_ROW_B, QG * T);  // rows padded in the TCDM
}

// K and Q of the K/V block that starts at block b are in the TCDM
static void COLD publish_kq(int b) {
  if (k_pend) {
    dma_wait(k_tx);
    k_pend = 0;
  }
  if (q_pend) {
    dma_wait(q_tx);
    q_pend = 0;
  }
  *kq_ready = b + QG;
}

// V of the K/V block that starts at block b is in the TCDM (at b = 0 also the next one)
static void COLD publish_v(int b) {
  if (v_pend) {
    dma_wait(v_tx);
    v_pend = 0;
    *v_ready = b == 0 ? 2 * QG : b + QG;
  }
}

static void COLD start_k(int j) {
  k_tx = dma_k(j);
  k_pend = 1;
}

static void COLD start_q(int g) {
  q_tx = dma_q(g);
  q_pend = 1;
}

static void COLD start_v(int j) {
  v_tx = dma_v(j);
  v_pend = 1;
}

// O^T of the query tile of block b to L3; the scalar store waits for the vector stores of O^T
static void COLD start_out(int b, float *o) {
  asm volatile("sw zero, 0(%0)" ::"r"(dummy) : "memory");
  out_tx[BG(b) & 1][BQI(b)] = dma_2d(attn_ot + BQT(b) * T, o, T * 4, L * 4, T * 4, D);
}

// The O^T buffer of tile qi, group buffer g, has been sent
static void COLD wait_out(int g, int qi) { dma_wait(out_tx[g][qi]); }

// ---------------------------------------------------------------- kernel

// Output update of block b. Returns the O^T tile if it is finished (last key block), else 0.
// Uses v0..v15, v27, v28, v31. O^T is at a constant offset from pb0 = pbuf[0] (attn_layout.h).
static float *HOT update_o(int b, float *mlb, float *pb0) {
  unsigned kb = BKB(b), last = kb == NKB - 1;
  float *o = pb0 + (OFF_O - OFF_P) + (BG(b) & 1) * BUF_STRIDE + BQI(b) * D * T;
  const float *alpha = ALPHA_SLOT(mlb, b);
  if (kb != 0) asm volatile("vle32.v v27, (%0)" ::"r"(alpha) : "memory");
  if (last) asm volatile("vle32.v v28, (%0)" ::"r"(alpha + VL1) : "memory");
  if (kb == 0)
    first_o(o, last);
  else
    next_o(o, last);
  return last ? o : 0;
}

INLINE void output_update(int b, float *mlb, float *pb0) {
  float *o = update_o(b, mlb, pb0);
  if (o) start_out(b, o);
}

static void load_constants(void) {
  asm volatile("li t0, %[a]    \n\t"  "fmv.w.x ft0, t0  \n\t"
               "li t0, %[b]    \n\t"  "fmv.w.x ft1, t0  \n\t"
               "li t0, %[l2e]  \n\t"  "fmv.w.x ft2, t0  \n\t"
               "li t0, %[m126] \n\t"  "fmv.w.x ft3, t0  \n\t"
               "li t0, %[c5]   \n\t"  "fmv.w.x ft4, t0  \n\t"
               "li t0, %[c4]   \n\t"  "fmv.w.x ft5, t0  \n\t"
               "li t0, %[c3]   \n\t"  "fmv.w.x ft6, t0  \n\t"
               "li t0, %[c2]   \n\t"  "fmv.w.x ft7, t0  \n\t"
               "li t0, %[c1]   \n\t"  "fmv.w.x ft8, t0  \n\t"
               "li t0, %[one]  \n\t"  "fmv.w.x ft9, t0  \n\t"
               "li t0, %[two]  \n\t"  "fmv.w.x ft10, t0 \n\t"
               "li t0, %[ninf]                    \n\t"  "fmv.w.x ft11, t0"
               :: [a] "i"(SCH_A), [b] "i"(SCH_B), [l2e] "i"(LOG2E_8), [m126] "i"(F_M126),
                  [c5] "i"(C5), [c4] "i"(C4), [c3] "i"(C3), [c2] "i"(C2), [c1] "i"(C1),
                  [one] "i"(F_ONE), [two] "i"(F_TWO), [ninf] "i"(F_NINF)
               : "t0", "ft0", "ft1", "ft2", "ft3", "ft4", "ft5", "ft6", "ft7", "ft8", "ft9",
                 "ft10", "ft11", "memory");
}

// Returns the cycles from the first input DMA to the end of the last output DMA
static uint32_t HOT attn_spatz(void) {
  uint32_t t0, t1;
  float *pb0 = pbuf[0], *mlb = mlbuf;
  volatile uint32_t *pf = pflag;

  asm volatile("vsetvli zero, %0, e32, m1, ta, ma" ::"r"(VL1));
  load_constants();
  asm volatile("csrr %0, mcycle" : "=r"(t0)::"memory");

  // Q of group 0, K and V of K/V blocks 0 and 1. Block 0 only needs Q and K(0) to start.
  dma_q(0);
  uint32_t k0 = dma_k(0);
  start_k(1);
  dma_v(0);
  start_v(1);
  dma_wait(k0);
  *kq_ready = QG;

  // The 64 keys of a block would fill the register file: two halves, keys 0..31 and 32..63
  for (int c = 0; c < NB; c++) {
    int kb = BKB(c), qi = BQI(c), j = BJ(c), g = BG(c);
    // P buffer of the block. li in asm, or the compiler keeps the constant on the stack: a scalar load
    // waits for the vector stores.
    unsigned stride;
    asm volatile("li %0, %1" : "=r"(stride) : "i"(BUF_STRIDE));
    float *p = pb0 + (c & 1) * stride;

    if ((c + 1) % QG == 0 && c + 1 < NB) publish_kq(c + 1);

    take_s();                                       // keys 0..31
    max_lo();
    store_32keys(p);                                // S^T set aside in the P buffer
    load_ml(mlb, c);                                // here: max_lo uses v24 and v25
    take_s();                                       // keys 32..63
    max_hi();
    if (kb == 0 && qi == 0 && g + 1 < NG) start_q(g + 1);
    sm_alpha();
    if (kb == 0 && g >= 2) wait_out(g & 1, qi);     // the output update of c writes there
    if (qi == 0) publish_v(c);
    exp_hi();
    if (kb != 0) store_alpha(mlb, c);
    store_32keys(p + 2 * TILE);
    sum_hi();
    asm volatile("vfmadd.vv v25, v26, v29" ::: "memory");  // l = l * alpha + sum
    if (c >= 1) output_update(c - 1, mlb, pb0);     // O^T = alpha O^T + T
    load_32keys(p);                                 // S^T of keys 0..31 again
    exp_const();
    exp_lo(p);                                      // P of keys 0..15 to quadrilatero (V2M)
    asm volatile("fence rw, w" ::: "memory");       // release
    asm volatile("sw %0, 0(%1)" ::"r"(c + 1), "r"(pf) : "memory");
    // The store of pflag has waited for P(c), so G1(c) and G2(c-2) are over: the last block of a K/V
    // block frees its K here and its V two blocks later (and Q of the previous group at start_q).
    if (qi == QG - 1 && j + 2 < NJ) start_k(j + 2);
    if (c >= 2 && BQI(c - 2) == QG - 1 && BJ(c - 2) + 2 < NJ) start_v(BJ(c - 2) + 2);
    store_ml(mlb, c);
  }
  output_update(NB - 1, mlb, pb0);

  dma_wait_all();
  asm volatile("csrr %0, mcycle" : "=r"(t1)::"memory");
  return t1 - t0;
}
