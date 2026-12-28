// Copyright 2026 ETH Zurich and University of Bologna.
// SPDX-License-Identifier: Apache-2.0
// Author: Ettore Rayneri, ETH Zurich

// snrt_dma_start_1d, _start_2d, _wait and _wait_all, inlined: the hot loop does not jump into the
// runtime's code (instruction cache).

#pragma once

#include <stdint.h>

// size bytes from src to dst; returns the transfer id
static inline __attribute__((always_inline)) uint32_t dma_1d(void *dst, const void *src, uint32_t size) {
  register uint32_t r_dst asm("a0") = (uint32_t)dst;
  register uint32_t r_dsth asm("a1") = 0;
  register uint32_t r_src asm("a2") = (uint32_t)src;
  register uint32_t r_srch asm("a3") = 0;
  register uint32_t r_size asm("a4") = size;
  asm volatile(".word (0b0000000 << 25) | ((13) << 20) | ((12) << 15) | (0b000 << 12) | (0b0101011 << 0)\n\t"  // dmsrc a2, a3
               ".word (0b0000001 << 25) | ((11) << 20) | ((10) << 15) | (0b000 << 12) | (0b0101011 << 0)\n\t"  // dmdst a0, a1
               ".word (0b0000010 << 25) | (0b00000 << 20) | ((14) << 15) | (0b000 << 12) | ((10) << 7) | (0b0101011 << 0)"  // dmcpyi a0, a4, 0
               : "+r"(r_dst)
               : "r"(r_dsth), "r"(r_src), "r"(r_srch), "r"(r_size)
               : "memory");
  return r_dst;
}

// repeat rows of size bytes, dst_stride / src_stride bytes apart; returns the transfer id
static inline __attribute__((always_inline)) uint32_t dma_2d(void *dst, const void *src, uint32_t size,
                                                             uint32_t dst_stride, uint32_t src_stride,
                                                             uint32_t repeat) {
  register uint32_t r_dst asm("a0") = (uint32_t)dst;
  register uint32_t r_dsth asm("a1") = 0;
  register uint32_t r_src asm("a2") = (uint32_t)src;
  register uint32_t r_srch asm("a3") = 0;
  register uint32_t r_size asm("a4") = size;
  register uint32_t r_dstr asm("a5") = dst_stride;
  register uint32_t r_srcr asm("a6") = src_stride;
  register uint32_t r_rep asm("a7") = repeat;
  asm volatile(".word (0b0000000 << 25) | ((13) << 20) | ((12) << 15) | (0b000 << 12) | (0b0101011 << 0)\n\t"  // dmsrc a2, a3
               ".word (0b0000001 << 25) | ((11) << 20) | ((10) << 15) | (0b000 << 12) | (0b0101011 << 0)\n\t"  // dmdst a0, a1
               ".word (0b0000110 << 25) | ((15) << 20) | ((16) << 15) | (0b000 << 12) | (0b0101011 << 0)\n\t"  // dmstr a5, a6
               ".word (0b0000111 << 25) | ((17) << 15) | (0b000 << 12) | (0b0101011 << 0)\n\t"                 // dmrep a7
               ".word (0b0000010 << 25) | (0b00010 << 20) | ((14) << 15) | (0b000 << 12) | ((10) << 7) | (0b0101011 << 0)"  // dmcpyi a0, a4, 2
               : "+r"(r_dst)
               : "r"(r_dsth), "r"(r_src), "r"(r_srch), "r"(r_size), "r"(r_dstr), "r"(r_srcr), "r"(r_rep)
               : "memory");
  return r_dst;
}

// Wait until transfer tid is complete (dmstati t0, 0: id of the last completed transfer)
static inline __attribute__((always_inline)) void dma_wait(uint32_t tid) {
  asm volatile("1:\n\t"
               ".word (0b0000100 << 25) | (0b00000 << 20) | (0b000 << 12) | ((5) << 7) | (0b0101011 << 0)\n\t"
               "sub t0, t0, %0\n\t"
               "blez t0, 1b" ::"r"(tid)
               : "t0", "memory");
}

// Wait until the DMA is idle (dmstati t0, 2)
static inline __attribute__((always_inline)) void dma_wait_all(void) {
  asm volatile("1:\n\t"
               ".word (0b0000100 << 25) | (0b00010 << 20) | (0b000 << 12) | ((5) << 7) | (0b0101011 << 0)\n\t"
               "bne t0, zero, 1b" ::
                   : "t0", "memory");
}
