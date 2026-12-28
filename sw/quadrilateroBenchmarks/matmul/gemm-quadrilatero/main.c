// Copyright 2023 ETH Zurich and University of Bologna.
//
// SPDX-License-Identifier: Apache-2.0
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//    http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Author: Ettore Rayneri, ETH Zurich

// C = A*B + D: A*B on quadrilatero (core 1), the sum on Spatz (core 0). The tiles go from one to the
// other through registers (M2V: free.mv, lock.vm, move.vm, release.vm), not through memory.
//   A (M x K), Bt (N x K)   FP16, packed along K (scripts/gen_matmul_data.sh); gemm_C_dram = A*B
//   D, C (M x N)            FP32, in the TCDM in tiled layout (gemm_tile.h)
// GEMM_TIME_RETILE = 1: the time includes the DMAs of D and C between DRAM (row-major) and TCDM (tiled).
// From CMake: DATAHEADER, KERNEL_H, GEMM_RMUL, GEMM_CMUL, GEMM_RN_LOG, GEMM_CN_LOG.

#include <benchmark.h>
#include <quadrilatero.h>
#include <snrt.h>
#include <stdint.h>
#include <stdio.h>

#include DATAHEADER

#if !defined(KERNEL_H) || !defined(GEMM_RMUL) || !defined(GEMM_CMUL) || !defined(GEMM_RN_LOG) || !defined(GEMM_CN_LOG)
  #error "define KERNEL_H, GEMM_RMUL, GEMM_CMUL, GEMM_RN_LOG, GEMM_CN_LOG (see CMakeLists.txt)"
#endif

#define DTA __FP16__
#define DTB __FP16__
#define DTC __FP32__
#define WIDENING 1                     // log2(32 / 16)

#include KERNEL_H                      // core 1: gemm_quad_2x2.h, gemm_quad_1x4.h or gemm_quad_4x1.h
#include "gemm_spatz.h"                // core 0
#include "gemm_tile.h"                 // core 0, tiled D and C with the DMA
#include "gemm_check.h"                // core 0: D fill and check (outside the timed part)

// Padding of the rows of A and Bt, in bytes: L words, so that the transposed loads (one row per lane) do
// not fall on the same few banks when a row is a multiple of the bank count. 0 = packed rows.
#ifndef GEMM_AB_PAD_B
#define GEMM_AB_PAD_B (QUAD_RLEN / 8)
#endif

#ifndef GEMM_TIME_RETILE
#define GEMM_TIME_RETILE 0
#endif

void *a, *b;
float *dt, *ct;                        // D and C in tiled layout, in the TCDM (gemm_tile.h)
static float d_dram[sizeof(gemm_C_dram) / sizeof(float)];   // D row-major (DRAM, .bss)
static float c_dram[sizeof(gemm_C_dram) / sizeof(float)];   // C row-major (DRAM, .bss)
float *pat;                            // D pattern (gemm_check.h)


int main() {
  const unsigned int cid = snrt_cluster_core_idx();
  const unsigned int measure_iterations = 2;
  const int M = gemm_l.M, N = gemm_l.N, K = gemm_l.K;
  const int row_ab = (K + 1) / 2 * 4;                  // bytes of a row of A and Bt (K FP16)
  const int strideA = row_ab + GEMM_AB_PAD_B;          // their pitch in the TCDM
  unsigned int timer_start, timer_end, timer = (unsigned int)-1;

  if (cid == 0) {
    a = snrt_l1alloc(M * strideA);
    b = (char *)snrt_l1alloc(N * strideA + QUAD_RLEN / 8) + QUAD_RLEN / 8;   // +L words
    snrt_dma_start_2d(a, gemm_A_dram, row_ab, strideA, row_ab, M);
    snrt_dma_start_2d(b, gemm_B_dram, row_ab, strideA, row_ab, N);
    pat = (float *)snrt_l1alloc((N + 16) * sizeof(float));
    gemm_fill_d(d_dram, M, N, pat);                    // one DMA per row
    dt = (float *)snrt_l1alloc(M * N * sizeof(float));
    ct = (float *)snrt_l1alloc(M * N * sizeof(float));
    snrt_dma_wait_all();                               // A, B and D
#if !GEMM_TIME_RETILE
    gemm_retile(d_dram, dt, M, N, 1);                  // D -> tiled (waits for the DMA)
#endif
  }
  snrt_cluster_hw_barrier();

  for (unsigned int it = 0; it < measure_iterations; ++it) {
    timer_start = benchmark_get_cycle();
    if (cid == 1) {
      start_kernel();
      gemm_quad(a, b, M, N, K, strideA, WIDENING);
    } else if (cid == 0) {
#if GEMM_TIME_RETILE
      gemm_retile(d_dram, dt, M, N, 1);                // D: DRAM row-major -> TCDM tiled
#endif
      gemm_spatz(ct, dt, M, N);
#if GEMM_TIME_RETILE
      gemm_retile(c_dram, ct, M, N, 0);                // C: TCDM tiled -> DRAM row-major
#endif
    }
    snrt_cluster_hw_barrier();
    if (cid == 1) stop_kernel();
    snrt_cluster_hw_barrier();
    timer_end = benchmark_get_cycle();
    if (cid == 0 && timer_end - timer_start < timer) timer = timer_end - timer_start;
  }

  if (cid == 0) {
    long unsigned int performance = 1000 * 2 * M * N * K / timer;
    long unsigned int utilization = performance / (2 * QUAD_RLEN/32 * QUAD_RLEN/32 * (1 << WIDENING));
    printf("\n----- (%dx%dx%d) C = A*B + D, FP16 -> FP32 -----\n", M, K, N);
    printf("The execution took %u cycles.\n", timer);
    printf("The performance is %ld OP/1000cycle (%ld%%o utilization).\n", performance, utilization);
#if !GEMM_TIME_RETILE
    gemm_retile(c_dram, ct, M, N, 0);                  // tiled C -> DRAM row-major
#endif
    int err = gemm_check(c_dram, (const float *)gemm_C_dram, d_dram, M, N, a, M * strideA);  // A is free now
    if (err) return err;
  }
  snrt_cluster_hw_barrier();
  return 0;
}
