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

// C = A*B + D: product on quadrilatero (core 1), sum on Spatz (core 0), the tiles pass from
// quadrilatero to Spatz through the matrix -> vector registers (free.mv / lock.vm / move.vm /
// release.vm), not through memory.
//   A  (M x K) and Bt (N x K) FP16, packed along K: data_t/FP16/data_M_N_K.h from
//      scripts/gen_matmul_data.sh (transA 0, transB 1); gemm_C_dram = A*B (M x N) is the golden
//   D  (M x N) FP32, filled here with small exact values, C (M x N) FP32, same pitch N*4
// DATAHEADER from CMake, as for matmul-quadrilatero.

#include <benchmark.h>
#include <quadrilatero.h>
#include <snrt.h>
#include <stdint.h>
#include <stdio.h>

#include DATAHEADER

#define DTA __FP16__
#define DTB __FP16__
#define DTC __FP32__
#define WIDENING 1                     // log2(32 / 16)

#include "abd_quad.h"                  // core 1
#include "abd_spatz.h"                 // core 0

#define TOL_ABS 0.02f
#define TOL_REL 1e-4f

void *a, *b;
float *c, *d;

static inline float d_value(int i, int j) { return (float)((i * 7 + j * 3) % 17 - 8) * 0.125f; }

// Returns 0 or 1 (the exit code is truncated to 8 bits). Counts the wrong elements.
// No float stays live across a call (printf): otherwise the compiler saves an FP callee-saved
// register with fsd, illegal on this core (rv32imaf, no D).
int check_results(int M, int N) {
  const float *exp = (const float *)gemm_C_dram;      // A*B (M x N)
  int err = 0, fi = -1, fj = -1, fgot = 0, fexp = 0, fab = 0;
  for (int i = 0; i < M; i++)
    for (int j = 0; j < N; j++) {
      float got = c[i * N + j];
      float e   = exp[i * N + j] + d_value(i, j);
      float df  = got - e, ae = e < 0 ? -e : e;
      if (df < 0) df = -df;
      if (df > TOL_ABS + TOL_REL * ae) {
        if (err == 0) {
          fi = i; fj = j;
          fgot = (int)(got * 1000); fexp = (int)(e * 1000); fab = (int)(exp[i * N + j] * 1000);
        }
        err++;
      }
    }
  if (err)
    printf("Error: %d wrong out of %d, first C[%d][%d] = %d/1000, expected %d/1000 (A*B %d/1000)\n",
           err, M * N, fi, fj, fgot, fexp, fab);
  else
    printf("All %d elements correct\n", M * N);
  return err != 0;
}

int main() {
  const unsigned int cid = snrt_cluster_core_idx();
  const unsigned int measure_iterations = 2;
  const int M = gemm_l.M, N = gemm_l.N, K = gemm_l.K;
  const int strideA = (K + 1) / 2 * 4;                 // pitch of A and Bt in bytes (K FP16)
  unsigned int timer_start, timer_end, timer = (unsigned int)-1;

  if (cid == 0) {
    c = (float *)snrt_l1alloc(M * N * sizeof(float));
    d = (float *)snrt_l1alloc(M * N * sizeof(float));
    a = snrt_l1alloc(sizeof(gemm_A_dram));
    b = snrt_l1alloc(sizeof(gemm_B_dram));
    snrt_dma_start_1d(a, gemm_A_dram, sizeof(gemm_A_dram));
    snrt_dma_start_1d(b, gemm_B_dram, sizeof(gemm_B_dram));
    for (int i = 0; i < M; i++)
      for (int j = 0; j < N; j++) d[i * N + j] = d_value(i, j);
    snrt_dma_wait_all();                               // before the first lock.vm
  }
  snrt_cluster_hw_barrier();

  for (unsigned int it = 0; it < measure_iterations; ++it) {
    timer_start = benchmark_get_cycle();
    if (cid == 1) {
      start_kernel();
      abd_quad(a, b, M, N, K, strideA, WIDENING);
    } else if (cid == 0) {
      abd_spatz(c, d, M, N, N * 4);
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
    int err = check_results(M, N);
    if (err) return err;
  }
  snrt_cluster_hw_barrier();
  return 0;
}
