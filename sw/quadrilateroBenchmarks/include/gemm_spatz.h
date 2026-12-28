// Copyright 2026 ETH Zurich and University of Bologna.
// SPDX-License-Identifier: Apache-2.0
// Author: Ettore Rayneri, ETH Zurich

void __attribute__ ((noinline)) gemm_spatz(void* addrC, void* addrD, int M, int N)
{
    asm volatile(
        // =====================================================================
        // Tile size: s4 rows (RN*rlenw), s9 columns (CN*rlenw), s6 = log2(s9)
        // =====================================================================
        "csrr  s5, 0xcc0                 \n\t"   // s5 = rlenb = RLEN/8 (until the loops)
        "srli  s9, s5, 2                 \n\t"   // s9 = rlenw = RLEN/32
        "slli  s4, s9, %[rnlog]          \n\t"   // s4 = tile rows    = RN*rlenw
        "slli  s9, s9, %[cnlog]          \n\t"   // s9 = tile columns = CN*rlenw
        "sub   %[c], %[c], %[d]          \n\t"   // %[c] = C - D: C pointers from D pointers
        "mv    t6, s9                    \n\t"
        "li    s6, 0                     \n\t"
        "10:                             \n\t"
        "srli  t6, t6, 1                 \n\t"
        "beqz  t6, 11f                   \n\t"
        "addi  s6, s6, 1                 \n\t"
        "j     10b                       \n\t"
        "11:                             \n\t"

        // =====================================================================
        // Index steps: s10 = stp = max(1, VLEN/RLEN), s8 = row = CN*max(1, RLEN/VLEN), s7 = 4*stp
        // =====================================================================
        "csrr  t5, vlenb                 \n\t"   // t5 = VLEN/8
        "li    s10, 1                    \n\t"
        "mv    t6, s5                    \n\t"
        "12:                             \n\t"
        "bgeu  t6, t5, 13f               \n\t"
        "slli  t6, t6, 1                 \n\t"
        "slli  s10, s10, 1               \n\t"
        "j     12b                       \n\t"
        "13:                             \n\t"
        "li    s8, 1                     \n\t"
        "mv    t6, t5                    \n\t"
        "14:                             \n\t"
        "bgeu  t6, s5, 15f               \n\t"
        "slli  t6, t6, 1                 \n\t"
        "slli  s8, s8, 1                 \n\t"
        "j     14b                       \n\t"
        "15:                             \n\t"
        "slli  s8, s8, %[cnlog]          \n\t"   // s8 = row
        "slli  s7, s10, 2                \n\t"   // s7 = 4*stp
        "li    s2, 0                     \n\t"   // first move on set A
        "li    s0, 0                     \n\t"   // tm

        // =====================================================================
        // Loop over M (tm = s0): t3 = rows of this tile
        // =====================================================================
        "1:                              \n\t"
        "sub   t3, %[M], s0              \n\t"
        "blt   t3, s4, 2f                \n\t"
        "mv    t3, s4                    \n\t"
        "2:                              \n\t"
        "li    s1, 0                     \n\t"   // tn

        // =====================================================================
        // Loop over N (tn = s1): t4 = columns of this tile
        // =====================================================================
        "3:                              \n\t"
        "sub   t4, %[N], s1              \n\t"
        "blt   t4, s9, 4f                \n\t"
        "mv    t4, s9                    \n\t"
        "4:                              \n\t"
        "bne   t4, s9, 50f               \n\t"   // narrow tile: path 3

        // =====================================================================
        // PATH 1, full-width tile, r*C a multiple of 2*VLMAX(m4): vl = VLMAX for the whole tile,
        // two pieces (sets A and B) per iteration
        // =====================================================================
        "sll   t5, t3, s6                \n\t"   // t5 = r*C elements
        "li    s11, 0                    \n\t"   // index of the first move
        "vsetvli t6, x0, e32, m4, ta, ma  \n\t"   // vl = VLMAX(m4)
        "slli  t2, t6, 1                  \n\t"   // t2 = 2*VLMAX elements
        "addi  s5, t2, -1                 \n\t"
        "and   s5, t5, s5                 \n\t"
        "bnez  s5, 30f                    \n\t"   // not a multiple: path 2
        "slli  t1, t6, 2                  \n\t"   // t1 = bytes of one piece
        "vle32.v  v0,  (%[d])             \n\t"   // D of the first piece, before lock.vm
        "lock.vm  m12, %[rmul], %[cmul]   \n\t"   // wait for the token of the tile
        "beq   t5, t2, 21f                \n\t"   // a single pair
        "20:                             \n\t"   // a pair, not the last one of the tile
        "move.vm  v8,  m12, s11           \n\t"
        "add   s11, s11, s7               \n\t"
        "add   s5, %[d], t1               \n\t"
        "vle32.v  v4,  (s5)               \n\t"
        "move.vm  v12, m12, s11           \n\t"
        "add   s11, s11, s7               \n\t"
        "add   s3, %[d], %[c]             \n\t"   // address in C
        "vfadd.vv v16, v0, v8             \n\t"
        "vse32.v  v16, (s3)               \n\t"
        "add   s3, s3, t1                 \n\t"
        "vfadd.vv v20, v4, v12            \n\t"
        "vse32.v  v20, (s3)               \n\t"
        "add   %[d], s5, t1               \n\t"   // next pair
        "sub   t5, t5, t2                 \n\t"
        "vle32.v  v0,  (%[d])             \n\t"   // D of the next pair
        "bne   t5, t2, 20b                \n\t"
        "21:                             \n\t"   // last pair of the tile
        "move.vm  v8,  m12, s11           \n\t"
        "add   s11, s11, s7               \n\t"
        "add   s5, %[d], t1               \n\t"
        "vle32.v  v4,  (s5)               \n\t"
        "move.vm  v12, m12, s11           \n\t"
        "add   s11, s11, s7               \n\t"
        "release.vm m12, %[rmul], %[cmul] \n\t"   // last move of the tile: m12 back now
        "add   s3, %[d], %[c]             \n\t"   // address in C
        "vfadd.vv v16, v0, v8             \n\t"
        "vse32.v  v16, (s3)               \n\t"
        "add   s3, s3, t1                 \n\t"
        "vfadd.vv v20, v4, v12            \n\t"
        "vse32.v  v20, (s3)               \n\t"
        "add   %[d], s5, t1               \n\t"   // D of the next tile
        "li    s2, 0                      \n\t"   // the next tile starts on set A
        "j     5f                         \n\t"   // end of the tile

        // =====================================================================
        // PATH 2, full-width tile, any r: pieces of vl = min(left, VLMAX(m4)), sets A and B in turn
        // (AVL <= VLMAX, so vl = AVL on every RVV machine)
        // =====================================================================
        "30:                             \n\t"
        "bnez  s2, 41f                   \n\t"

        // ----- Set A: D v0, AB v8, C v16 -----
        "31:                             \n\t"   // first move of the tile
        "vsetvli t6, x0, e32, m4, ta, ma \n\t"   // t6 = VLMAX(m4)
        "mv    t0, t5                    \n\t"
        "bltu  t0, t6, 32f               \n\t"
        "mv    t0, t6                    \n\t"
        "32:                             \n\t"
        "vsetvli t0, t0, e32, m4, ta, ma \n\t"
        "vle32.v  v0,  (%[d])            \n\t"   // D, before lock.vm
        "lock.vm  m12, %[rmul], %[cmul]  \n\t"   // wait for the token of the tile
        "j     35f                       \n\t"
        "33:                             \n\t"   // next move of the same tile
        "vsetvli t6, x0, e32, m4, ta, ma \n\t"
        "mv    t0, t5                    \n\t"
        "bltu  t0, t6, 34f               \n\t"
        "mv    t0, t6                    \n\t"
        "34:                             \n\t"
        "vsetvli t0, t0, e32, m4, ta, ma \n\t"
        "vle32.v  v0,  (%[d])            \n\t"
        "35:                             \n\t"
        "move.vm  v8,  m12, s11          \n\t"
        "add      s11, s11, s7           \n\t"   // index of the next move
        "sub      t5,  t5, t0            \n\t"
        "bnez     t5,  36f               \n\t"
        "release.vm m12, %[rmul], %[cmul] \n\t"  // last move of the tile: m12 back now
        "36:                             \n\t"
        "add      s3,  %[d], %[c]        \n\t"   // address in C
        "slli     t6,  t0, 2             \n\t"
        "add      %[d], %[d], t6         \n\t"
        "vfadd.vv v16, v0, v8            \n\t"
        "vse32.v  v16, (s3)              \n\t"
        "li       s2,  1                 \n\t"   // next move on set B
        "beqz     t5,  5f                \n\t"   // end of the tile
        "j        43f                    \n\t"

        // ----- Set B: D v4, AB v12, C v20 -----
        "41:                             \n\t"   // first move of the tile
        "vsetvli t6, x0, e32, m4, ta, ma \n\t"
        "mv    t0, t5                    \n\t"
        "bltu  t0, t6, 42f               \n\t"
        "mv    t0, t6                    \n\t"
        "42:                             \n\t"
        "vsetvli t0, t0, e32, m4, ta, ma \n\t"
        "vle32.v  v4,  (%[d])            \n\t"   // D, before lock.vm
        "lock.vm  m12, %[rmul], %[cmul]  \n\t"   // wait for the token of the tile
        "j     45f                       \n\t"
        "43:                             \n\t"   // next move of the same tile
        "vsetvli t6, x0, e32, m4, ta, ma \n\t"
        "mv    t0, t5                    \n\t"
        "bltu  t0, t6, 44f               \n\t"
        "mv    t0, t6                    \n\t"
        "44:                             \n\t"
        "vsetvli t0, t0, e32, m4, ta, ma \n\t"
        "vle32.v  v4,  (%[d])            \n\t"
        "45:                             \n\t"
        "move.vm  v12, m12, s11          \n\t"
        "add      s11, s11, s7           \n\t"   // index of the next move
        "sub      t5,  t5, t0            \n\t"
        "bnez     t5,  46f               \n\t"
        "release.vm m12, %[rmul], %[cmul] \n\t"  // last move of the tile: m12 back now
        "46:                             \n\t"
        "add      s3,  %[d], %[c]        \n\t"   // address in C
        "slli     t6,  t0, 2             \n\t"
        "add      %[d], %[d], t6         \n\t"
        "vfadd.vv v20, v4, v12           \n\t"
        "vse32.v  v20, (s3)              \n\t"
        "li       s2,  0                 \n\t"   // next move on set A
        "beqz     t5,  5f                \n\t"   // end of the tile
        "j        33b                    \n\t"

        // =====================================================================
        // PATH 3, narrow tile (c < C): columns in pieces of vl = min(c - n, VLMAX(m1)), each piece
        // row by row, 4 rows per iteration
        // =====================================================================
        "50:                             \n\t"
        "slli  t5, t4, 2                 \n\t"   // t5 = row pitch of the tile in bytes
        "li    t1, 0                     \n\t"   // n = 0: first piece
        "li    t2, 0                     \n\t"   // index of the first piece
        "51:                             \n\t"
        "slli  t6, t1, 2                 \n\t"
        "add   s7, %[d], t6              \n\t"   // s7 = &D tile[0][n]
        "add   s3, s7, %[c]              \n\t"   // s3 = &C tile[0][n]
        "vsetvli t6, x0, e32, m1, ta, ma \n\t"   // t6 = VLMAX(m1)
        "sub   t0, t4, t1                \n\t"   // columns left
        "bltu  t0, t6, 52f               \n\t"
        "mv    t0, t6                    \n\t"
        "52:                             \n\t"
        "vsetvli t0, t0, e32, m1, ta, ma \n\t"
        "vle32.v v0, (s7)                \n\t"   // D[0] of the piece
        "bnez  t1, 53f                   \n\t"
        "lock.vm m12, %[rmul], %[cmul]   \n\t"   // first piece: wait for the token of the tile
        "53:                             \n\t"
        "mv    s11, t2                   \n\t"   // index of row 0 of the piece
        "mv    s5, t3                    \n\t"   // rows left
        "li    t6, 4                     \n\t"
        "blt   s5, t6, 56f               \n\t"   // fewer than 4 rows: tail only

        // Main loop: 4 rows per iteration (v0 = D[m] already loaded)
        "54:                             \n\t"
        "move.vm  v8,  m12, s11          \n\t"   // row m+0
        "add      s11, s11, s8           \n\t"
        "add      s7,  s7, t5            \n\t"
        "vle32.v  v1,  (s7)              \n\t"
        "vfadd.vv v16, v0, v8            \n\t"
        "vse32.v  v16, (s3)              \n\t"
        "add      s3,  s3, t5            \n\t"
        "move.vm  v9,  m12, s11          \n\t"   // row m+1
        "add      s11, s11, s8           \n\t"
        "add      s7,  s7, t5            \n\t"
        "vle32.v  v2,  (s7)              \n\t"
        "vfadd.vv v17, v1, v9            \n\t"
        "vse32.v  v17, (s3)              \n\t"
        "add      s3,  s3, t5            \n\t"
        "move.vm  v10, m12, s11          \n\t"   // row m+2
        "add      s11, s11, s8           \n\t"
        "add      s7,  s7, t5            \n\t"
        "vle32.v  v3,  (s7)              \n\t"
        "vfadd.vv v18, v2, v10           \n\t"
        "vse32.v  v18, (s3)              \n\t"
        "add      s3,  s3, t5            \n\t"
        "move.vm  v11, m12, s11          \n\t"   // row m+3
        "add      s11, s11, s8           \n\t"
        "addi     s5,  s5, -4            \n\t"
        "bnez     s5,  55f               \n\t"   // not the last row of the piece
        "add      t6,  t1, t0            \n\t"
        "blt      t6,  t4, 55f           \n\t"   // not the last piece
        "release.vm m12, %[rmul], %[cmul] \n\t"  // last move of the tile: m12 back now
        "55:                             \n\t"
        "add      s7,  s7, t5            \n\t"
        "vfadd.vv v19, v3, v11           \n\t"
        "vse32.v  v19, (s3)              \n\t"
        "add      s3,  s3, t5            \n\t"
        "beqz     s5,  58f               \n\t"   // end of the piece: no load past the last row
        "vle32.v  v0,  (s7)              \n\t"
        "li       t6,  4                 \n\t"
        "bge      s5,  t6, 54b           \n\t"

        // Tail: 1..3 rows, one per iteration on v0, v8, v16
        "56:                             \n\t"
        "move.vm  v8,  m12, s11          \n\t"
        "add      s11, s11, s8           \n\t"
        "addi     s5,  s5, -1            \n\t"
        "bnez     s5,  57f               \n\t"
        "add      t6,  t1, t0            \n\t"
        "blt      t6,  t4, 57f           \n\t"
        "release.vm m12, %[rmul], %[cmul] \n\t"  // last move of the tile: m12 back now
        "57:                             \n\t"
        "add      s7,  s7, t5            \n\t"
        "vfadd.vv v16, v0, v8            \n\t"
        "vse32.v  v16, (s3)              \n\t"
        "add      s3,  s3, t5            \n\t"
        "beqz     s5,  58f               \n\t"
        "vle32.v  v0,  (s7)              \n\t"
        "j        56b                    \n\t"

        // End of the piece: next piece of the same tile
        "58:                             \n\t"
        "add   t1, t1, t0                \n\t"
        "add   t2, t2, s10               \n\t"   // index of the next piece
        "blt   t1, t4, 51b               \n\t"
        // End of the tile: s7 = &D tile[r][c - vl] -> %[d] = next tile = s7 - (c - vl)*4
        "sub   t6, t4, t0                \n\t"
        "slli  t6, t6, 2                 \n\t"
        "sub   %[d], s7, t6              \n\t"
        "slli  s7, s10, 2                \n\t"   // 4*stp again

        // =====================================================================
        // Next tile along N, then along M (%[d] is already at the next tile)
        // =====================================================================
        "5:                              \n\t"
        "add   s1, s1, s9                \n\t"
        "blt   s1, %[N], 3b              \n\t"
        "add   s0, s0, s4                \n\t"
        "blt   s0, %[M], 1b              \n\t"
        : [c] "+r" (addrC), [d] "+r" (addrD)
        : [M] "r" (M), [N] "r" (N),
          [rmul] "i" (GEMM_RMUL), [cmul] "i" (GEMM_CMUL),
          [rnlog] "i" (GEMM_RN_LOG), [cnlog] "i" (GEMM_CN_LOG)
        : "t0", "t1", "t2", "t3", "t4", "t5", "t6",
          "s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "s11", "memory"
    );
}
