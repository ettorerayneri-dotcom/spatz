// Copyright 2026 ETH Zurich and University of Bologna.
// SPDX-License-Identifier: Apache-2.0
// Author: Ettore Rayneri, ETH Zurich

// Setup and check of the gemm tests (core 0, outside the timed part).
// D: d(i,j) = (((7i + 3j) & 15) - 8) / 8, exact in FP32. Row i is row 0 shifted by 13i & 15, so one DMA
// per row copies it from a single pattern.
// Check: Spatz computes C - (A*B + D), the core compares it with GEMM_TOL_CHK. The scalar check, with
// the relative tolerance, only runs to find the first wrong element.
// No FP value may stay live across a call: the compiler would save it with fsd, illegal here (no D).

#ifndef GEMM_TOL_ABS
#define GEMM_TOL_ABS 0.02f
#endif
#ifndef GEMM_TOL_REL
#define GEMM_TOL_REL 1e-4f
#endif
#ifndef GEMM_TOL_CHK
#define GEMM_TOL_CHK 0.03f                     // vector check: absolute, covers TOL_ABS + TOL_REL*|e|
#endif

// d(i,j) = (k - 8) / 8, k = (7i + 3j) & 15, as FP32 bit patterns
static const union { float f; unsigned int u; } gemm_dval[16] = {
    {-1.0f}, {-0.875f}, {-0.75f}, {-0.625f}, {-0.5f}, {-0.375f}, {-0.25f}, {-0.125f},
    {0.0f},  {0.125f},  {0.25f},  {0.375f},  {0.5f},  {0.625f},  {0.75f},  {0.875f}};

typedef union { float f; unsigned int u; } gemm_fu_t;

// D (M x N, pitch N) at dst, TCDM or DRAM. pat: N + 16 floats in the TCDM.
// Starts the DMAs, the caller waits (snrt_dma_wait_all).
static void __attribute__((noinline)) gemm_fill_d(float *dst, int M, int N, float *pat) {
  unsigned int *p = (unsigned int *)pat;
  for (int t = 0; t < N + 16; t++) p[t] = gemm_dval[(3 * t) & 15].u;
  asm volatile("fence" ::: "memory");                  // pattern written before the DMA reads it
  for (int i = 0; i < M; i++)
    snrt_dma_start_1d(dst + i * N, pat + ((13 * i) & 15), N * sizeof(float));
}

// diff = C - (AB + D) over n elements, written over r. Only instructions of the kernels
// (vle32, vfadd, vfsub, vse32): no reduction, no scalar FP operand.
static void __attribute__((noinline))
gemm_chk_block(const float *c, float *r, const float *d, int n) {
  asm volatile(
      "1:                                  \n\t"
      "vsetvli  t0, %[n], e32, m8, ta, ma  \n\t"
      "vle32.v  v0,  (%[c])                \n\t"
      "vle32.v  v8,  (%[r])                \n\t"
      "vle32.v  v16, (%[d])                \n\t"
      "vfadd.vv v8,  v8,  v16              \n\t"   // e = AB + D
      "vfsub.vv v0,  v0,  v8               \n\t"   // C - e
      "vse32.v  v0,  (%[r])                \n\t"
      "slli     t1,  t0,  2                \n\t"
      "add      %[c], %[c], t1             \n\t"
      "add      %[r], %[r], t1             \n\t"
      "add      %[d], %[d], t1             \n\t"
      "sub      %[n], %[n], t0             \n\t"
      "bnez     %[n], 1b                   \n\t"
      : [c] "+r"(c), [r] "+r"(r), [d] "+r"(d), [n] "+r"(n)
      :
      : "t0", "t1", "memory",
        "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13",
        "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23");
  asm volatile("fence" ::: "memory");                  // Spatz stores before the core reads
}

// Wrong elements of a diff block: |diff| > GEMM_TOL_CHK, compared as bit patterns (integer only)
static int __attribute__((noinline)) gemm_count_wrong(const unsigned int *diff, int n) {
  gemm_fu_t thr = {GEMM_TOL_CHK};
  int wrong = 0;
  for (int k = 0; k < n; k++) wrong += (diff[k] & 0x7fffffffu) > thr.u;   // NaN counts as wrong
  return wrong;
}

// First wrong element (scalar, only after a failed vector check). Returns its index or -1.
static int __attribute__((noinline)) gemm_first_error(const float *c, const float *r, const float *d, int n) {
  for (int k = 0; k < n; k++) {
    float e = r[k] + d[k], df = c[k] - e, ae = e < 0 ? -e : e;
    if (df < 0) df = -df;
    if (df > GEMM_TOL_ABS + GEMM_TOL_REL * ae) return k;
  }
  return -1;
}

// c, r (golden A*B), d: M x N, pitch N, in the TCDM or in DRAM. scratch: TCDM area of
// scratch_bytes (not used by c, r, d). Returns 0 = correct, 1 = wrong.
static int __attribute__((noinline)) gemm_check(const float *c, const float *r, const float *d, int M, int N,
                                               void *scratch, unsigned int scratch_bytes) {
  const int rb = (int)(scratch_bytes / (3u * N * sizeof(float)));
  int wrong = 0, bad = -1;

  if (rb == 0) {                                       // scratch too small (tiny sizes): scalar
    bad = gemm_first_error(c, r, d, M * N);
    wrong = bad >= 0;
  } else {
    float *sc = (float *)scratch, *sr = sc + rb * N, *sd = sr + rb * N;
    for (int i0 = 0; i0 < M; i0 += rb) {
      const int rows = M - i0 < rb ? M - i0 : rb;
      const unsigned int bytes = (unsigned int)(rows * N) * sizeof(float);
      snrt_dma_start_1d(sc, c + i0 * N, bytes);
      snrt_dma_start_1d(sr, r + i0 * N, bytes);
      snrt_dma_start_1d(sd, d + i0 * N, bytes);
      snrt_dma_wait_all();
      gemm_chk_block(sc, sr, sd, rows * N);
      wrong += gemm_count_wrong((const unsigned int *)sr, rows * N);
    }
    if (wrong) bad = gemm_first_error(c, r, d, M * N);
  }

  if (wrong) {
    if (bad < 0) {
      printf("Error: vector check found %d wrong elements, scalar check none\n", wrong);
      return 1;
    }
    const int bi = bad / N, bj = bad % N;
    const int got = (int)(c[bad] * 1000), exp = (int)((r[bad] + d[bad]) * 1000), ab = (int)(r[bad] * 1000);
    printf("Error: %d wrong, first C[%d][%d] = %d/1000, expected %d/1000 (A*B %d/1000)\n", wrong, bi, bj, got, exp, ab);
    return 1;
  }
  printf("All %d elements correct\n", M * N);
  return 0;
}
