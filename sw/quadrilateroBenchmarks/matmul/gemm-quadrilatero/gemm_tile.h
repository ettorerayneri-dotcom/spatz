// Copyright 2026 ETH Zurich and University of Bologna.
// SPDX-License-Identifier: Apache-2.0
// Author: Ettore Rayneri, ETH Zurich

// Tiled layout of D and C (core 0): the tiles in the order quadrilatero produces them (along N, then
// along M), one after the other without padding. One 2D DMA per tile.

static inline unsigned int gemm_rlenb(void)
{
  unsigned int r;
  asm volatile("csrr %0, 0xcc0" : "=r"(r));
  return r;
}

// to_tiled = 1: row-major (pitch N) -> tiled; 0: tiled -> row-major
static inline void gemm_retile(float *rowmajor, float *tiled, int M, int N, int to_tiled)
{
  const int rlenw = (int)(gemm_rlenb() >> 2);
  const int R = rlenw << GEMM_RN_LOG, C = rlenw << GEMM_CN_LOG;
  float *t = tiled;
  asm volatile("fence" ::: "memory");                   // core/Spatz writes before the DMA reads
  for (int tm = 0; tm < M; tm += R) {
    const int r = M - tm < R ? M - tm : R;
    for (int tn = 0; tn < N; tn += C) {
      const int c = N - tn < C ? N - tn : C;
      float *rm = rowmajor + tm * N + tn;
      if (to_tiled)
        snrt_dma_start_2d(t, rm, c * sizeof(float), c * sizeof(float), N * sizeof(float), r);
      else
        snrt_dma_start_2d(rm, t, c * sizeof(float), N * sizeof(float), c * sizeof(float), r);
      t += r * c;
    }
  }
  snrt_dma_wait_all();
}
