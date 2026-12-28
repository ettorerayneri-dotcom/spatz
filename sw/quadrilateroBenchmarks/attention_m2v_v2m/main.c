// Copyright 2026 ETH Zurich and University of Bologna.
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

// Transposed FlashAttention (forward, RLEN 256): O = softmax(Q K^T / sqrt(d)) V, with Q, K, V in L3
// and O written to L3 transposed (d x L).
//   core 1, attn_quad.h    quadrilatero: S^T = K Q^T and T = V^T P^T
//   core 0, attn_spatz.h   Spatz: softmax P^T of S^T, O^T = alpha O^T + T; DMA of Q, K, V, O^T
// S^T and T go to Spatz through registers (M2V). P^T goes to quadrilatero through registers for keys
// 0..15 of each block (V2M), through the TCDM for the others.
// Utilization: against Q K^T at the peak of its precision plus P V at the FP32 peak, as in the paper.
// Options from CMake: attn_config.h.

#include <benchmark.h>  // printf of the runtime (printf.h), not the one of newlib
#include <quadrilatero.h>
#include <snrt.h>
#include <stdint.h>

#include "attn_config.h"
#include "attn_layout.h"
#include "attn_dma.h"

#ifndef DATAHEADER
#error "define DATAHEADER (data/data_<L>.h, see CMakeLists.txt)"
#endif
#include DATAHEADER

#if ATTN_DATA_L != L || ATTN_DATA_D != D
#error "DATAHEADER is not for this L"
#endif

static float attn_ot[D * L] __attribute__((aligned(64)));  // O^T in L3

// Q and K in L3: the FP32 data, or below FP32 packed copies, converted before the measured region
#if QK_MIXED
static uint32_t qk_q[L * D / QK_PER_WORD] __attribute__((aligned(64)));
static uint32_t qk_k[L * D / QK_PER_WORD] __attribute__((aligned(64)));
#define QK_Q qk_q
#define QK_K_L3 qk_k
#else
#define QK_Q attn_q
#define QK_K_L3 attn_k
#endif

// TCDM: double buffers and flags (attn_layout.h), state of the softmax (attn_spatz.h)
float *qbuf[2], *kbuf[2], *vbuf[2], *pbuf[2], *mlbuf;
volatile uint32_t *kq_ready, *v_ready, *pflag;
uint32_t *dummy;                                // target of a synchronizing scalar store
volatile uint32_t cfg_m, cfg_n, cfg_k;          // sizes granted by quadrilatero
volatile int setup_error;

// L1 buffer aligned to 256 bytes
static void *l1alloc_aligned(uint32_t bytes) {
  uint32_t a = (uint32_t)snrt_l1alloc(bytes + 256);
  return (void *)((a + 255u) & ~255u);
}

#include "attn_quad.h"          // core 1
#include "attn_spatz.h"         // core 0

#if QK_MIXED
// FP32 bit pattern -> the Q K^T format, exact for the data (integers in -3..3)
static uint32_t to_qk(uint32_t f) {
  uint32_t s = (f >> (32 - QK_BITS)) & (1u << (QK_BITS - 1));
  if ((f & 0x7fffffffu) == 0) return s;
  return s | ((((f >> 23) & 0xffu) - (127 - QK_EXP_BIAS)) << QK_MANT) |
         ((f >> (23 - QK_MANT)) & ((1u << QK_MANT) - 1));
}

// FP32 data -> words of QK_PER_WORD consecutive values, the first in the low bits
static void to_qk_words(uint32_t *dst, const uint32_t *src) {
  for (int i = 0; i < L * D / QK_PER_WORD; i++) {
    uint32_t w = 0;
    for (int k = 0; k < QK_PER_WORD; k++) w |= to_qk(src[QK_PER_WORD * i + k]) << (QK_BITS * k);
    dst[i] = w;
  }
}
#endif

// ---------------------------------------------------------------- check

// Every element of O^T against attn_oref (scripts/gen_attn_data.py), in chunks in the TCDM. Spatz keeps
// the largest |difference| and the sum of the differences (a NaN stays in it), VL4 values each.
#define CHK_N ((BUF_STRIDE - SLACK) & ~(VL4 - 1))  // words per chunk: one double buffer for each array
#define F_TOL 0x38d1b717                           // 1e-4 (the emulated kernel is within 1e-6)

// v8, v12 = o - ref, ref - o   v16, v20 = their largest values   v24 = sum of o - ref
static void __attribute__((noinline)) chk_start(void) {
  asm volatile("vsetvli zero, %0, e32, m4, ta, ma\n\t"
               "vmv.v.i v16, 0\n\t"
               "vmv.v.i v20, 0\n\t"
               "vmv.v.i v24, 0" ::"r"(VL4)
               : "memory");
}

static void __attribute__((noinline)) chk_chunk(const float *o, const float *ref, int n) {
  asm volatile("1:\n\t"
               "vle32.v v0, (%0)\n\t"
               "vle32.v v4, (%1)\n\t"
               "vfsub.vv v8, v0, v4\n\t"
               "vfsub.vv v12, v4, v0\n\t"
               "vfmax.vv v16, v16, v8\n\t"
               "vfmax.vv v20, v20, v12\n\t"
               "vfadd.vv v24, v24, v8\n\t"
               "add  %0, %0, %3\n\t"
               "add  %1, %1, %3\n\t"
               "sub  %2, %2, %4\n\t"
               "bnez %2, 1b"
               : "+r"(o), "+r"(ref), "+r"(n)
               : "r"(VL4 * 4), "r"(VL4)
               : "memory");
}

static void __attribute__((noinline)) chk_end(float *max, float *sum) {
  asm volatile("vfmax.vv v0, v16, v20\n\t"
               "vse32.v v0, (%0)\n\t"
               "vse32.v v24, (%1)\n\t"
               "fence" ::"r"(max), "r"(sum)
               : "memory");
}

// Leaf functions on FP32 bit patterns: no FP value stays alive across a call in check (the compiler
// would save its register with fsd, illegal on this core)
typedef union { uint32_t u; float f; } fu_t;

static int __attribute__((noinline)) scaled(uint32_t x, int scale) {  // |x| < 2
  fu_t v = {x};
  return (int)(v.f * (float)scale);
}

static int __attribute__((noinline)) is_wrong(uint32_t o, uint32_t ref) {  // a NaN is wrong
  fu_t a = {o}, b = {ref}, tol = {F_TOL};
  float e = a.f - b.f;
  return !(e <= tol.f && -e <= tol.f);
}

// Returns 1 if some element is wrong (then the scalar loop counts them and prints the first ones)
static int check(int *max_nano) {
  const uint32_t *o = (const uint32_t *)attn_ot;
  float *o_l1 = qbuf[0], *ref_l1 = qbuf[1];
  chk_start();
  for (int i = 0; i < D * L; i += CHK_N) {
    int n = D * L - i < CHK_N ? D * L - i : CHK_N;
    dma_1d(o_l1, o + i, n * 4);
    dma_1d(ref_l1, attn_oref + i, n * 4);
    dma_wait_all();
    chk_chunk(o_l1, ref_l1, n);
  }
  chk_end(o_l1, ref_l1);

  const uint32_t *chk_max = (const uint32_t *)o_l1, *chk_sum = (const uint32_t *)ref_l1;
  uint32_t max = 0;
  int bad = 0;
  for (int i = 0; i < VL4; i++) {
    uint32_t m = chk_max[i] & 0x7fffffffu;            // >= 0: ordered as integers
    if (m > max) max = m;
    if ((chk_sum[i] & 0x7f800000u) == 0x7f800000u) bad = 1;  // Inf or NaN
  }
  *max_nano = max < 0x40000000u ? scaled(max, 1000000000) : 2000000000;
  if (max <= F_TOL && !bad) return 0;

  int errors = 0;
  for (int i = 0; i < D * L; i++)
    if (is_wrong(o[i], attn_oref[i])) {
      if (errors < 4)
        printf("Error: O[%d][%d] = %d/1000, expected %d/1000\n", i % L, i / L, scaled(o[i], 1000),
               scaled(attn_oref[i], 1000));
      errors++;
    }
  printf("Error: %d elements of %d wrong\n", errors, D * L);
  return 1;
}

int main() {
  const unsigned int cid = snrt_cluster_core_idx();
  int err = 0;

  if (cid == 0) {
    uint32_t vlmax;
    asm volatile("vsetvli %0, zero, e32, m1, ta, ma" : "=r"(vlmax));
    if (vlmax != VL1) {
      printf("Error: VLEN %u, the kernel is written for %d\n", vlmax * 32, VL1 * 32);
      setup_error = 1;
    }
    float *base = (float *)l1alloc_aligned((2 * BUF_STRIDE - SLACK) * 4);
    for (int i = 0; i < 2; i++) {
      qbuf[i] = base + i * BUF_STRIDE;
      kbuf[i] = qbuf[i] + OFF_K;
      vbuf[i] = qbuf[i] + OFF_V;
      pbuf[i] = qbuf[i] + OFF_P;
    }
#if QK_MIXED
    to_qk_words(qk_q, attn_q);
    to_qk_words(qk_k, attn_k);
#endif
    mlbuf = (float *)l1alloc_aligned((QG * 4 * T + 4 * 4 * T) * 4);  // attn_spatz.h
    kq_ready = (volatile uint32_t *)l1alloc_aligned(4);
    v_ready = (volatile uint32_t *)l1alloc_aligned(4);
    pflag = (volatile uint32_t *)l1alloc_aligned(4);
    dummy = (uint32_t *)l1alloc_aligned(4);
    if (!base || !mlbuf || !dummy || (uint32_t)dummy < (uint32_t)base) {  // TCDM full
      printf("Error: L1 allocation\n");
      setup_error = 1;
    }
    *kq_ready = 0;
    *v_ready = 0;
    *pflag = 0;
  }
  snrt_cluster_hw_barrier();
  if (setup_error) return 1;
  if (cid == 1) attn_quad_setup();
  snrt_cluster_hw_barrier();

  uint32_t cycles = 0;
  if (cid == 0)
    cycles = attn_spatz();
  else if (cid == 1)
    attn_quad();
  snrt_cluster_hw_barrier();

  if (cid == 0) {
    int e_cfg = cfg_m != T || cfg_n != T || cfg_k != QK_K;
    uint32_t ideal = L * L * D / (QK_PER_WORD * TW * TW) + L * L * D / (TW * TW);
    printf("\n----- transposed FlashAttention, RLEN %d, Q K^T %s, P V FP32 -----\n", QUAD_RLEN,
           QK_NAME);
    printf("L %d, d %d, tile %dx%d, key block %d, query group %d tiles, %d blocks\n",
           L, D, T, T, BK, QG, NB);
    printf("quadrilatero cfg: M %u N %u K %u%s\n",
           cfg_m, cfg_n, cfg_k, e_cfg ? " (unexpected)" : "");
    printf("cycles : %u (first input DMA to last output DMA)\n", cycles);
    printf("util   : %u per mille of peak (ideal %u cycles: Q K^T %s + P V FP32)\n",
           ideal * 1000u / cycles, ideal, QK_NAME);
#if QK_MIXED
    uint32_t ideal_qk = 2u * L * L * D / (QK_PER_WORD * TW * TW);
    printf("utilqk : %u per mille of the %s peak for both products (ideal %u cycles)\n",
           ideal_qk * 1000u / cycles, QK_NAME, ideal_qk);
#endif
    int wm;
    int e = check(&wm);
    printf("max |O - O_model| = %d e-9 (tolerance 1e-4), all the %d x %d elements\n", wm, L, D);
    err = e || e_cfg;
    printf("Check: %s\n", err ? "FAIL" : "PASS");
  }
  snrt_cluster_hw_barrier();
  return err;
}
