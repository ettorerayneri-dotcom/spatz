// Copyright 2026 ETH Zurich and University of Bologna.
// Solderpad Hardware License, Version 0.51, see LICENSE for details.
// SPDX-License-Identifier: SHL-0.51
//
// move.vm: matrix registers of quadrilatero (core 1) -> vector registers of Spatz (core 0).
// Core 1 loads a tile in m0.., stores it in qe (mst.rw) and lends it (free.mv); core 0 takes it
// (lock.vm, move.vm, release.vm), one vector v8 per matrix register, and stores it in qc. The two
// must be equal. The two cores go through the test cases in the same order.
// Between move.vm and the store the vector goes through the FPU (v16 = max(v8, v8)): a store
// chained directly on a move.vm reads the registers before they are written.

#include "quadrilatero_macros.h"

// Core 1: new tile of shape s in m0.., lent to Spatz
#define LEND(s, rmul, cmul)                                                    \
  do {                                                                         \
    qload_regs(4, qa);                                                         \
    QSET(s, QDT_INT32, QMAX, QMAX, QMAX);                                      \
    MST_RW(m0, qe, QN * 4);                                                    \
    qfill(qc, QM * QN, QSENTINEL);                                             \
    asm volatile("fence" ::: "memory");                                        \
    asm volatile("free.mv m0, %0, %1" ::"i"(rmul), "i"(cmul) : "memory");      \
  } while (0)

// Core 1: wait for Spatz, then compare its copy with the one of mst.rw
#define CHECK(casenum)                                                         \
  do {                                                                         \
    snrt_cluster_hw_barrier();                                                 \
    QFENCE();                                                                  \
    QCMP_INT32(casenum, qc, qe, QM * QN);                                      \
  } while (0)

// Core 0: the tile (regs registers of n words) to qc, moved with elements of sew bits
#define TAKE(sew, rmul, cmul, regs)                                            \
  do {                                                                         \
    uint32_t *dst = qc;                                                        \
    unsigned off = 0; /* offset in register rows */                            \
    asm volatile("lock.vm m0, %0, %1" ::"i"(rmul), "i"(cmul) : "memory");      \
    for (unsigned r = 0; r < (regs); r++, off += QROWS, dst += n)              \
      asm volatile("vsetvli zero, %0, e" #sew ", m8, ta, ma \n\t"              \
                   "move.vm v8, m0, %1                      \n\t"              \
                   "vsetvli zero, %2, e32, m8, ta, ma       \n\t"              \
                   "vfmax.vv v16, v8, v8                    \n\t"              \
                   "vse32.v v16, (%3)"                                         \
                   ::"r"(n * (32 / (sew))), "r"(off), "r"(n), "r"(dst) : "memory"); \
    asm volatile("release.vm m0, %0, %1" ::"i"(rmul), "i"(cmul) : "memory");   \
    snrt_cluster_hw_barrier();                                                 \
  } while (0)

// Sweep over the shapes
static void shape_1x1(int casenum) { LEND(QSHAPE_1X1, MUL_1, MUL_1); CHECK(casenum); }
static void shape_1x2(int casenum) { LEND(QSHAPE_1X2, MUL_1, MUL_2); CHECK(casenum); }
static void shape_2x1(int casenum) { LEND(QSHAPE_2X1, MUL_2, MUL_1); CHECK(casenum); }
static void shape_1x4(int casenum) { LEND(QSHAPE_1X4, MUL_1, MUL_4); CHECK(casenum); }
static void shape_4x1(int casenum) { LEND(QSHAPE_4X1, MUL_4, MUL_1); CHECK(casenum); }
static void shape_2x2(int casenum) { LEND(QSHAPE_2X2, MUL_2, MUL_2); CHECK(casenum); }

void TEST_CASE1(void) {
  shape_1x1(1);
  shape_1x2(2);
  shape_2x1(3);
  shape_1x4(4);
  shape_4x1(5);
  shape_2x2(6);
}

// Elements of 16 and 8 bits: same words
void TEST_CASE2(void) {
  shape_2x2(7);
  shape_2x2(8);
}

// Offset 1: the vector does not fit in the tile, the second move.vm leaves v16 as it was
void TEST_CASE3(void) {
  shape_1x1(9);
}

int main(void) {
  if (snrt_cluster_core_idx() == 0) {
    snrt_cluster_hw_barrier();   // qa is ready
    unsigned n = QROWS * QROWS;  // words of a matrix register
    TAKE(32, MUL_1, MUL_1, 1);   // TEST_CASE1
    TAKE(32, MUL_1, MUL_2, 2);
    TAKE(32, MUL_2, MUL_1, 2);
    TAKE(32, MUL_1, MUL_4, 4);
    TAKE(32, MUL_4, MUL_1, 4);
    TAKE(32, MUL_2, MUL_2, 4);
    TAKE(16, MUL_2, MUL_2, 4);   // TEST_CASE2
    TAKE(8, MUL_2, MUL_2, 4);
    asm volatile("lock.vm    m0, 0, 0                 \n\t" // TEST_CASE3
                 "vsetvli    zero, %0, e32, m8, ta, ma \n\t"
                 "move.vm    v8, m0, x0               \n\t"
                 "vfmax.vv   v16, v8, v8              \n\t"
                 "vse32.v    v16, (%2)                \n\t"
                 "lw         t0, (%2)                 \n\t" // waits for the store: v16 is written
                 "move.vm    v16, m0, %1              \n\t"
                 "vse32.v    v16, (%2)                \n\t"
                 "release.vm m0, 0, 0" ::"r"(n), "r"(1), "r"(qc) : "t0", "memory");
    snrt_cluster_hw_barrier();
  }

  INIT_CHECK(); // core 0 waits here for the end of the tests
  qfill_seq(qa, 4 * QROWS * QROWS, 0x10000000);
  asm volatile("fence" ::: "memory");
  snrt_cluster_hw_barrier();

  TEST_CASE1(); // move.vm, sweep over the shapes
  TEST_CASE2(); // Elements of 16 and 8 bits
  TEST_CASE3(); // Vector beyond the tile

  EXIT_CHECK();
}
