// C = A*B + D, vector part (core 0, Spatz):
// 1. D[0] is loaded before lock.vm (while waiting for the token from quadrilatero)
// 2. Main loop unrolled x4, one register triple per row:
//      row m+0: v0, v8,  v16
//      row m+1: v1, v9,  v17
//      row m+2: v2, v10, v18
//      row m+3: v3, v11, v19
// 3. Software pipelining inside each row:
//      move.vm AB[m] -> add s2 -> vle32 D[m+1] -> addi s5 -> vfadd C[m] -> vse32 C[m] -> add s3
//    Three independent instructions between move.vm and vfadd hide the latency of the M->V channel.
// 4. No mul/div in the loops with vector instructions in flight (a scalar mul is executed by the VFU).

void __attribute__ ((noinline)) abd_spatz(void* addrC, void* addrD, int M, int N, int ldC)
{
    asm volatile(
        // =====================================================================
        // Tile size: s4 rows (RN*rlenw), s9 columns (CN*rlenw)
        // =====================================================================
        "vsetvli s9, x0, e32, m1, ta, ma \n\t"   // s9 = VLMAX = VLEN/32 = 4*rlenw
        "srli  s9, s9, 2                 \n\t"   // s9 = rlenw
        "slli  s4, s9, %[rnlog]          \n\t"   // s4 = tile rows    = RN*rlenw
        "slli  s9, s9, %[cnlog]          \n\t"   // s9 = tile columns = CN*rlenw (<= VLMAX)
        "mul   s6, s4, %[ldC]            \n\t"   // s6 = s4 rows in bytes (the only mul, before the loops)
        "li    s7, 0                     \n\t"   // s7 = tm * ldC
        "li    s0, 0                     \n\t"   // tm

        // =====================================================================
        // Loop over M (tm = s0): t3 = rows of this tile, s8 = t3 rounded down to a multiple of 4
        // =====================================================================
        "1:                              \n\t"
        "sub   t3, %[M], s0              \n\t"
        "blt   t3, s4, 5f                \n\t"
        "mv    t3, s4                    \n\t"
        "5:                              \n\t"
        "andi  s8, t3, -4                \n\t"
        "li    s1, 0                     \n\t"   // tn

        // =====================================================================
        // Loop over N (tn = s1): t4 = columns of this tile, s2 = &D[tm][tn], s3 = &C[tm][tn]
        // =====================================================================
        "2:                              \n\t"
        "sub   t4, %[N], s1              \n\t"
        "blt   t4, s9, 6f                \n\t"
        "mv    t4, s9                    \n\t"
        "6:                              \n\t"
        "mv    t5, s7                    \n\t"
        "slli  t6, s1, 2                 \n\t"
        "add   t5, t5, t6                \n\t"
        "add   s2, %[addrD], t5          \n\t"
        "add   s3, %[addrC], t5          \n\t"

        // Start of the tile: vl = tile columns, D[0] is loaded while waiting for the token
        // of the tile from quadrilatero (lock.vm). s5 = m = row in the tile; t3 < 4: tail only.
        "vsetvli t0, t4, e32, m1, ta, ma \n\t"
        "vle32.v v0, (s2)                \n\t"
        "lock.vm m12, %[rmul], %[cmul]   \n\t"
        "li    s5, 0                     \n\t"
        "beqz  s8, 4f                    \n\t"

        // =====================================================================
        // Main loop: 4 rows per iteration, row m+i on v(i) (D), v(8+i) (AB), v(16+i) (C).
        // Each row: move.vm of AB[m] first, then the load of D[m+1] on the VLSU while M2V runs,
        // then vfadd and vse32 of C[m].
        // =====================================================================
        "3:                              \n\t"
        // Row m+0 (v0 already loaded)
        "move.vm  v8,  m12, s5, x0       \n\t"
        "add      s2,  s2, %[ldC]        \n\t"
        "vle32.v  v1,  (s2)              \n\t"
        "addi     s5,  s5, 1             \n\t"
        "vfadd.vv v16, v0, v8            \n\t"
        "vse32.v  v16, (s3)              \n\t"
        "add      s3,  s3, %[ldC]        \n\t"

        // Row m+1 (v1 already loaded)
        "move.vm  v9,  m12, s5, x0       \n\t"
        "add      s2,  s2, %[ldC]        \n\t"
        "vle32.v  v2,  (s2)              \n\t"
        "addi     s5,  s5, 1             \n\t"
        "vfadd.vv v17, v1, v9            \n\t"
        "vse32.v  v17, (s3)              \n\t"
        "add      s3,  s3, %[ldC]        \n\t"

        // Row m+2 (v2 already loaded)
        "move.vm  v10, m12, s5, x0       \n\t"
        "add      s2,  s2, %[ldC]        \n\t"
        "vle32.v  v3,  (s2)              \n\t"
        "addi     s5,  s5, 1             \n\t"
        "vfadd.vv v18, v2, v10           \n\t"
        "vse32.v  v18, (s3)              \n\t"
        "add      s3,  s3, %[ldC]        \n\t"

        // Row m+3 (v3 already loaded)
        "move.vm  v11, m12, s5, x0       \n\t"
        "add      s2,  s2, %[ldC]        \n\t"
        "addi     s5,  s5, 1             \n\t"
        "vfadd.vv v19, v3, v11           \n\t"
        "vse32.v  v19, (s3)              \n\t"
        "add      s3,  s3, %[ldC]        \n\t"
        // End of the tile: no load past the last row of D. Otherwise D[m+4], for the next
        // iteration or for the tail
        "bge      s5,  t3, 7f            \n\t"
        "vle32.v  v0,  (s2)              \n\t"
        "blt      s5,  s8, 3b            \n\t"

        // =====================================================================
        // Tail: 1..3 remaining rows (t3 % 4 != 0), one row per iteration on v0, v8, v16
        // =====================================================================
        "4:                              \n\t"
        "move.vm  v8,  m12, s5, x0       \n\t"
        "add      s2,  s2, %[ldC]        \n\t"
        "addi     s5,  s5, 1             \n\t"
        "vfadd.vv v16, v0, v8            \n\t"
        "vse32.v  v16, (s3)              \n\t"
        "add      s3,  s3, %[ldC]        \n\t"
        "bge      s5,  t3, 7f            \n\t"
        "vle32.v  v0,  (s2)              \n\t"
        "j        4b                     \n\t"

        // =====================================================================
        // End of the tile: m12 back to quadrilatero, next tile along N, then along M
        // =====================================================================
        "7:                              \n\t"
        "release.vm m12, %[rmul], %[cmul] \n\t"

        "add   s1, s1, s9                \n\t"
        "blt   s1, %[N], 2b              \n\t"
        "add   s0, s0, s4                \n\t"
        "add   s7, s7, s6                \n\t"
        "blt   s0, %[M], 1b              \n\t"
        :
        : [addrC] "r" (addrC), [addrD] "r" (addrD), [M] "r" (M), [N] "r" (N), [ldC] "r" (ldC),
          [rmul] "i" (ABD_RMUL), [cmul] "i" (ABD_CMUL),
          [rnlog] "i" (ABD_RN_LOG), [cnlog] "i" (ABD_CN_LOG)
        : "t0", "t3", "t4", "t5", "t6", "s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "memory"
    );
}