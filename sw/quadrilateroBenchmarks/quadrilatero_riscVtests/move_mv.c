// Copyright 2026 ETH Zurich and University of Bologna.
// Solderpad Hardware License, Version 0.51, see LICENSE for details.
// SPDX-License-Identifier: SHL-0.51
//
// move.mv: vector registers of Spatz (core 0) -> matrix registers of quadrilatero (core 1).
// Core 0 loads the matrix qa and lends it (free.vm), one vector (v0, v8, v16, v24) per matrix
// register; core 1 takes each vector (lock.mv, move.mv, release.mv) and checks the matrix registers.
// The two cores go through the test cases in the same order and meet at a barrier after each one:
// a vector must not be lent again before its release.mv.

#include "quadrilatero_macros.h"

#define LMUL_8 3 // lmul immediate of lock.mv / release.mv

// Core 0: words of qa from i * n (one register) to vs, lent to quadrilatero
#define LEND(vs, i)                                                            \
  if ((i) * n < words)                                                         \
  asm volatile("vsetvli zero, %0, e32, m8, ta, ma \n\t"                        \
               "vle32.v " #vs ", (%1)             \n\t"                        \
               "free.vm " #vs                                                  \
               ::"r"(words - (i) * n < n ? words - (i) * n : n), "r"(qa + (i) * n) : "memory")

static void lend(unsigned words, unsigned n) {
  LEND(v0, 0);
  LEND(v8, 1);
  LEND(v16, 2);
  LEND(v24, 3);
  snrt_cluster_hw_barrier();
}

// Core 1: vector i into the group of md, if the group has more than i registers
#define TAKE(move, md, vs, i, regs)                                            \
  if ((i) < (regs))                                                            \
  asm volatile("lock.mv    " #vs ", %1            \n\t"                        \
               #move " " #md ", " #vs ", %0       \n\t"                        \
               "release.mv " #vs ", %1"                                        \
               ::"r"((i) * QROWS), "i"(LMUL_8) : "memory") /* offset in register rows */

// move.mv.rhs.rw into a group of 1, 2, 4 registers: B (K x N), as mld.rw.rhs
static void rhs_shape(int casenum, unsigned s) {
  QSET(s, QDT_INT32, QMAX, QMAX, QMAX);
  unsigned regs = QN >> QRSH;
  TAKE(move.mv.rhs.rw, m4, v0, 0, regs);
  TAKE(move.mv.rhs.rw, m4, v8, 1, regs);
  TAKE(move.mv.rhs.rw, m4, v16, 2, regs);
  TAKE(move.mv.rhs.rw, m4, v24, 3, regs);
  MCMP_PTR(casenum, m4, qa);
}

void TEST_CASE1(void) {
  rhs_shape(1, QSHAPE_1X1);
  snrt_cluster_hw_barrier();
  rhs_shape(2, QSHAPE_1X2);
  snrt_cluster_hw_barrier();
  rhs_shape(3, QSHAPE_1X4);
  snrt_cluster_hw_barrier();
}

// move.mv.lhs.cw into a group of 1, 2, 4 registers: A transposed (K x M), as mld.cw.lhs
static void lhs_shape(int casenum, unsigned s) {
  QSET(s, QDT_INT32, QMAX, QMAX, QMAX);
  unsigned regs = QM >> QRSH;
  TAKE(move.mv.lhs.cw, m0, v0, 0, regs);
  TAKE(move.mv.lhs.cw, m0, v8, 1, regs);
  TAKE(move.mv.lhs.cw, m0, v16, 2, regs);
  TAKE(move.mv.lhs.cw, m0, v24, 3, regs);
  // Expected: the same matrix loaded with mld.cw.lhs
  MLD_CW_LHS(m4, qa, QM * 4);
  MST_RW(m4, qe, QN * 4);
  QFENCE();
  MCMP_PTR(casenum, m0, qe);
}

void TEST_CASE2(void) {
  lhs_shape(4, QSHAPE_1X1);
  snrt_cluster_hw_barrier();
  lhs_shape(5, QSHAPE_2X1);
  snrt_cluster_hw_barrier();
  lhs_shape(6, QSHAPE_4X1);
  snrt_cluster_hw_barrier();
}

// Vector one element short: the last word of the register is zero
void TEST_CASE3(void) {
  QSET(QSHAPE_1X1, QDT_INT32, QMAX, QMAX, QMAX);
  asm volatile("lock.mv        v0, %0     \n\t"
               "move.mv.rhs.rw m4, v0, x0 \n\t"
               "release.mv     v0, %0" ::"i"(LMUL_8) : "memory");
  for (unsigned i = 0; i < QM * QN; i++)
    qe[i] = i < QM * QN - 1 ? qa[i] : 0;
  MCMP_PTR(7, m4, qe);
}

// Offset 1: the vector does not fit in the register, the second move.mv writes nothing
void TEST_CASE4(void) {
  QSET(QSHAPE_1X1, QDT_INT32, QMAX, QMAX, QMAX);
  asm volatile("lock.mv        v0, %1     \n\t"
               "move.mv.rhs.rw m4, v0, x0 \n\t"
               "move.mv.rhs.rw m4, v0, %0 \n\t"
               "release.mv     v0, %1" ::"r"(1), "i"(LMUL_8) : "memory");
  MCMP_PTR(8, m4, qa);
}

int main(void) {
  if (snrt_cluster_core_idx() == 0) {
    snrt_cluster_hw_barrier();   // qa is ready
    unsigned n = QROWS * QROWS;  // words of a matrix register
    lend(1 * n, n);              // TEST_CASE1
    lend(2 * n, n);
    lend(4 * n, n);
    lend(1 * n, n);              // TEST_CASE2
    lend(2 * n, n);
    lend(4 * n, n);
    lend(1 * n - 1, n);          // TEST_CASE3
    lend(1 * n, n);              // TEST_CASE4
  }

  INIT_CHECK(); // core 0 waits here for the end of the tests
  qfill_seq(qa, 4 * QROWS * QROWS, 0x10000000);
  asm volatile("fence" ::: "memory");
  snrt_cluster_hw_barrier();

  TEST_CASE1(); // move.mv.rhs.rw, sweep over the shapes
  TEST_CASE2(); // move.mv.lhs.cw, sweep over the shapes
  TEST_CASE3(); // Vector shorter than the register
  snrt_cluster_hw_barrier();
  TEST_CASE4(); // Vector beyond the register
  snrt_cluster_hw_barrier();

  EXIT_CHECK();
}
