// Copyright 2026 ETH Zurich and University of Bologna.
// SPDX-License-Identifier: Apache-2.0
// Author: Ettore Rayneri, ETH Zurich

static void attn_quad_setup(void) {
  uint32_t m, n, k;
  asm volatile("mmac.dt %0, %1, %2" ::"i"(__FP32__), "i"(QK_DT), "i"(QK_DT));  // G1 comes first
  asm volatile("mcfgm %0, %3, %4\n\t"
               "mcfgn %1, %3, %5\n\t"
               "mcfgk %2, %6"
               : "=&r"(m), "=&r"(n), "=&r"(k)
               : "r"(T), "i"(RMUL_2), "i"(CMUL_2), "r"(QK_K));
  cfg_m = m;
  cfg_n = n;
  cfg_k = k;
}

_Static_assert(G1_STEPS % 2 == 0 && (BK / TW) % 2 == 0, "steps come in pairs");
_Static_assert(KT == 4, "S^T tiles: m12, m8, m12, m8");

static void HOT attn_quad(void) {
  register float *base asm("s0") = qbuf[0];
  register volatile uint32_t *kq asm("s2") = kq_ready;
  register volatile uint32_t *vr asm("s3") = v_ready;
  register volatile uint32_t *pf asm("s4") = pflag;
  // g1_block and g2_block: global labels for the profiling tools
  asm volatile(
      "  li   s1, %[buf_stride]              \n"
      "  li   s5, 0                          \n"   // last kq_ready read
      "  li   s6, 0                          \n"   // last v_ready read
      "  li   s7, 0                          \n"   // n
      "  li   s8, 0                          \n"   // qi: query tile of the group
      "  li   s9, 0                          \n"   // kb: key block
      "  li   s10, 0                         \n"   // offset of the Q buffer
      "  li   s11, 0                         \n"   // offset of the K/V buffer

      ".Lnext_n:                             \n"
      // ================================================================ G1: S^T = K Q^T of block n
      "  li   t6, %[nb]                      \n"   // no block n: only G2 is left
      "  bgeu s7, t6, .Lg2                   \n"
      "  addi t6, s7, 1                      \n"   // wait kq_ready > n
      "  bgeu s5, t6, .Lkq_ok                \n"
      ".Lwait_kq:                            \n"
      "  lw   s5, 0(s2)                      \n"
      "  bltu s5, t6, .Lwait_kq              \n"
      ".Lkq_ok:                              \n"
      "  fence r, rw                         \n"   // acquire
      "g1_block:                             \n"
#if QK_MIXED
      // G1 and G2 have different configurations, and mmac.dt / mcfgk also act on a running mmacc: each
      // phase stores its last tile to X, and the next one starts with a scalar load, which waits for that
      // store (drain).
      "  li   t6, 2                          \n"   // n < 2: no G2 before, same configuration
      "  bltu s7, t6, .Lg1_start             \n"
      "  lw   t0, 0(s4)                      \n"   // drain: waits for G2's store to X
      "  addi t0, t0, 0                      \n"
      "  mmac.dt %[fp32], %[qk_dt], %[qk_dt] \n"
      "  li   t5, %[qk_k]                    \n"
      "  mcfgk zero, t5                      \n"
      ".Lg1_start:                           \n"
#endif
      "  li   t6, %[q_tile]                  \n"   // a5 = Q tile qi of the group
      "  mul  a5, s8, t6                     \n"
      "  add  a5, a5, s0                     \n"
      "  add  a5, a5, s10                    \n"
      "  li   a6, %[off_k]                   \n"   // a6 = first K tile of the block
      "  add  a6, a6, s0                     \n"
      "  add  a6, a6, s11                    \n"
      "  li   t4, %[k_row]                   \n"   // row strides
      "  li   t5, %[q_row]                   \n"
      "  mld.rw.lhs m0, (a6), t4             \n"   // step 0 of the first tile
      "  mld.cw.rhs m4, (a5), t5             \n"
      "  li   a7, %[k_tiles]                 \n"

      ".Lg1_tile:                            \n"
      // ---- one S^T tile (16 keys x 16 queries); its step 0 is already in m0 / m4
      "  mzero.a acc0                        \n"
      "  mmacc acc0, m4, m0                  \n"
      "  addi t0, a6, %[d_step]              \n"   // step 1: QK_K further along d
      "  addi t1, a5, %[d_step]              \n"
      "  mld.rw.lhs m2, (t0), t4             \n"
      "  mld.cw.rhs m6, (t1), t5             \n"
      "  mmacc acc0, m6, m2                  \n"
      "  li   t3, %[g1_pairs]                \n"   // the other steps, two at a time (none in FP8)
      "  beqz t3, .Lg1_tile_end              \n"
      ".Lg1_pair:                            \n"
      "  addi t0, t0, %[d_step]              \n"
      "  addi t1, t1, %[d_step]              \n"
      "  mld.rw.lhs m0, (t0), t4             \n"
      "  mld.cw.rhs m4, (t1), t5             \n"
      "  mmacc acc0, m4, m0                  \n"
      "  addi t0, t0, %[d_step]              \n"
      "  addi t1, t1, %[d_step]              \n"
      "  mld.rw.lhs m2, (t0), t4             \n"
      "  mld.cw.rhs m6, (t1), t5             \n"
      "  mmacc acc0, m6, m2                  \n"
      "  addi t3, t3, -1                     \n"
      "  bnez t3, .Lg1_pair                  \n"
      ".Lg1_tile_end:                        \n"
      "  addi a7, a7, -1                     \n"
      "  beqz a7, .Lg1_last_tile             \n"
      "  li   t6, %[k_tile]                  \n"   // step 0 of the next tile, before the hand-off
      "  add  a6, a6, t6                     \n"
      "  mld.rw.lhs m0, (a6), t4             \n"
      "  mld.cw.rhs m4, (a5), t5             \n"
      "  andi t6, a7, 1                      \n"   // tiles 0, 2 through m12, tile 1 through m8
      "  beqz t6, .Lg1_m8                    \n"
      "  mmov.am m12, acc0                   \n"
      "  free.mv m12, %[rmul], %[cmul]       \n"
      "  j    .Lg1_tile                      \n"
      ".Lg1_m8:                              \n"
      "  mmov.am m8, acc0                    \n"
      "  free.mv m8, %[rmul], %[cmul]        \n"
      "  j    .Lg1_tile                      \n"

      ".Lg1_last_tile:                       \n"
      // ---- tile 3, through m8
#if QK_MIXED
      "  beqz s7, .Lg1_no_store              \n"   // n = 0: G1(1) follows in the same configuration
      "  li   t6, %[off_x]                   \n"   // to X before free.mv, or it waits for Spatz
      "  add  t6, t6, s0                     \n"
      "  li   t5, %[p_row]                   \n"
      "  mmov.am m8, acc0                    \n"
      "  mst.rw m8, (t6), t5                 \n"
      "  free.mv m8, %[rmul], %[cmul]        \n"
      "  j    .Lg2                           \n"
      ".Lg1_no_store:                        \n"
#endif
      "  mmov.am m8, acc0                    \n"
      "  free.mv m8, %[rmul], %[cmul]        \n"
      "  .type g1_block, @function           \n"
      "  .size g1_block, . - g1_block        \n"

      ".Lg2:                                 \n"
      // ================================================================ G2: T = V^T P^T, b = n - 1
      // No deadlock: before Spatz waits for something of G2(b) (the release of v16..v23, or T), it has
      // taken all the S^T tiles of G1(b+1).
      "  beqz s7, .Lstep_n                   \n"   // n = 0: no block b
      "  addi a4, s7, -1                     \n"   // b
      "  bgeu s6, s7, .Lwait_p               \n"   // wait v_ready > b
      ".Lwait_v:                             \n"
      "  lw   s6, 0(s3)                      \n"
      "  bltu s6, s7, .Lwait_v               \n"
      ".Lwait_p:                             \n"
      "  lw   t6, 0(s4)                      \n"   // wait pflag > b
      "  bltu t6, s7, .Lwait_p               \n"
      "  fence r, rw                         \n"   // acquire
      "  andi t6, a4, 1                      \n"   // t2 = (b & 1) * BUF_STRIDE: P buffer
      "  neg  t6, t6                         \n"
      "  and  t2, t6, s1                     \n"
      "g2_block:                             \n"
#if QK_MIXED
      "  lw   t0, 0(s4)                      \n"   // drain: waits for G1's store to X
      "  addi t0, t0, 0                      \n"
      "  mmac.dt %[fp32], %[fp32], %[fp32]   \n"
      "  li   t5, %[tw]                      \n"
      "  mcfgk zero, t5                      \n"
#endif
      "  li   a5, %[off_v]                   \n"   // a5 = V of the block, first slice of d
      "  add  a5, a5, s0                     \n"
      "  add  a5, a5, a3                     \n"
      "  li   a6, %[off_p]                   \n"   // a6 = P^T of the block
      "  add  a6, a6, s0                     \n"
      "  add  a6, a6, t2                     \n"
      "  li   t4, %[v_row]                   \n"   // row strides
      "  li   t5, %[p_row]                   \n"
      "  mld.cw.lhs m0, (a5), t4             \n"   // step 0 of the first slice
      "  lock.mv v16, %[lmul4]               \n"   // keys 0..7 of P^T from Spatz (V2M), kept in m8
      "  move.mv.rhs.rw m8, v16, x0          \n"
      "  release.mv v16, %[lmul4]            \n"
      "  li   t2, %[slices]                  \n"

      ".Lg2_slice:                           \n"
      // ---- one T slice (16 of d x 16 queries); its step 0 is already in m0 / m8
      "  mzero.a acc0                        \n"
      "  mmacc acc0, m8, m0                  \n"
      "  addi t0, a5, %[v_step]              \n"   // step 1: TW keys further in V (two addi: 2048)
      "  addi t0, t0, %[v_step]              \n"
      "  addi t3, a6, %[p_step]              \n"   // and in P^T
      "  mld.cw.lhs m2, (t0), t4             \n"
      "  li   t6, %[slices]                  \n"
      "  bne  t2, t6, .Lg2_step1             \n"
      "  lock.mv v20, %[lmul4]               \n"   // first slice: keys 8..15 (V2M), kept in m10
      "  move.mv.rhs.rw m10, v20, x0         \n"
      "  release.mv v20, %[lmul4]            \n"
      ".Lg2_step1:                           \n"
      "  mmacc acc0, m10, m2                 \n"
      "  li   t1, %[g2_pairs]                \n"   // keys 16..63 from the TCDM, two steps at a time
      "  beqz t1, .Lg2_slice_end             \n"
      ".Lg2_pair:                            \n"
      "  addi t0, t0, %[v_step]              \n"
      "  addi t0, t0, %[v_step]              \n"
      "  addi t3, t3, %[p_step]              \n"
      "  mld.cw.lhs m0, (t0), t4             \n"
      "  mld.rw.rhs m4, (t3), t5             \n"
      "  mmacc acc0, m4, m0                  \n"
      "  addi t0, t0, %[v_step]              \n"
      "  addi t0, t0, %[v_step]              \n"
      "  addi t3, t3, %[p_step]              \n"
      "  mld.cw.lhs m2, (t0), t4             \n"
      "  mld.rw.rhs m6, (t3), t5             \n"
      "  mmacc acc0, m6, m2                  \n"
      "  addi t1, t1, -1                     \n"
      "  bnez t1, .Lg2_pair                  \n"
      ".Lg2_slice_end:                       \n"
      "  addi t2, t2, -1                     \n"
      "  beqz t2, .Lg2_last_slice            \n"
      "  addi a5, a5, %[v_slice]             \n"   // step 0 of the next slice, before the hand-off
      "  mld.cw.lhs m0, (a5), t4             \n"
      "  mmov.am m12, acc0                   \n"   // waits until Spatz has taken the slice before
      "  free.mv m12, %[rmul], %[cmul]       \n"
      "  j    .Lg2_slice                     \n"

      ".Lg2_last_slice:                      \n"
      "  mmov.am m12, acc0                   \n"
#if QK_MIXED
      "  li   t6, %[off_x]                   \n"   // also stored to X, for the drain of the next G1
      "  add  t6, t6, s0                     \n"
      "  mst.rw m12, (t6), t5                \n"
#endif
      "  free.mv m12, %[rmul], %[cmul]       \n"
      "  .type g2_block, @function           \n"
      "  .size g2_block, . - g2_block        \n"

      ".Lstep_n:                             \n"
      // ================================================================ n = n + 1
      "  li   t6, %[nb]                      \n"
      "  bgeu s7, t6, .Lend                  \n"
      "  mv   a3, s11                        \n"   // V buffer of block n, for the next G2
      "  addi s8, s8, 1                      \n"   // next query tile of the group
      "  li   t6, %[qg]                      \n"
      "  bne  s8, t6, .Lstep_end             \n"
      "  li   s8, 0                          \n"   // last one: next key block, other K/V buffer
      "  xor  s11, s11, s1                   \n"
      "  addi s9, s9, 1                      \n"
      "  li   t6, %[nkb]                     \n"
      "  bne  s9, t6, .Lstep_end             \n"
      "  li   s9, 0                          \n"   // last one: next query group, other Q buffer
      "  xor  s10, s10, s1                   \n"
      ".Lstep_end:                           \n"
      "  addi s7, s7, 1                      \n"
      "  j    .Lnext_n                       \n"
      ".Lend:                                \n"
      :
      : "r"(base), "r"(kq), "r"(vr), "r"(pf),
        // sizes
        [nb] "i"(NB), [nkb] "i"(NKB), [qg] "i"(QG), [k_tiles] "i"(KT), [slices] "i"(D / T),
        [g1_pairs] "i"((G1_STEPS - 2) / 2), [g2_pairs] "i"((BK / TW - 2) / 2),
        // TCDM, in bytes: buffers, tiles, row strides, steps along d and along the keys
        [buf_stride] "i"(BUF_STRIDE * 4), [off_k] "i"(OFF_K * 4), [off_v] "i"(OFF_V * 4),
        [off_p] "i"(OFF_P * 4), [q_tile] "i"(Q_TILE * 4), [k_tile] "i"(K_TILE * 4),
        [v_slice] "i"(T * 4), [k_row] "i"(QK_ROW_B), [q_row] "i"(Q_ROW_B), [v_row] "i"(V_ROW_B),
        [p_row] "i"(T * 4), [d_step] "i"(QUAD_RLEN / 8), [v_step] "i"(TW * V_ROW_B / 2),
        [p_step] "i"(TW * T * 4),
        // register groups: 2x2 tiles, LMUL 4 (encoded)
        [rmul] "i"(RMUL_2), [cmul] "i"(CMUL_2), [lmul4] "i"(2)
#if QK_MIXED
        , [fp32] "i"(__FP32__), [qk_dt] "i"(QK_DT), [qk_k] "i"(QK_K), [tw] "i"(TW),
        [off_x] "i"(OFF_X * 4)
#endif
      : "s1", "s5", "s6", "s7", "s8", "s9", "s10", "s11", "a3", "a4", "a5", "a6", "a7", "t0",
        "t1", "t2", "t3", "t4", "t5", "t6", "memory");
}
