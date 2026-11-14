// C = A*B + D, matrix part (core 1, quadrilatero), fully pipelined:
// 1. Double buffering along K: block A on (m0, m4), block B on (ABD_LHS1, ABD_RHS1)
// 2. Overlap between tiles: after mmov.am m12 + mzero.a acc0 of tile t, blocks A and B of
//    tile t+1 are issued BEFORE free.mv m12 of tile t, hiding the ~20-36 cycles of
//    mmov.am m12 in the scoreboard of the decoder.

#if ABD_RMUL == 3
  // 4x1: LHS = 4 reg (m0..m3, m8..m11), RHS = 1 reg (m4, m6)
  #define ABD_LHS1 "m8"
  #define ABD_RHS1 "m6"
#elif ABD_CMUL == 3
  // 1x4: LHS = 1 reg (m0, m2), RHS = 4 reg (m4..m7, m8..m11)
  #define ABD_LHS1 "m2"
  #define ABD_RHS1 "m8"
#else
  // 2x2 (and 1x1, 2x1, 1x2): LHS = 2 reg (m0..m1, m2..m3), RHS = 2 reg (m4..m5, m6..m7)
  #define ABD_LHS1 "m2"
  #define ABD_RHS1 "m6"
#endif

void __attribute__ ((noinline)) abd_quad(void* addrA, void* addrB, int M, int N, int K,
                                         int strideA, int widening)
{
    asm volatile(
        "mmac.dt %[dtc], %[dta], %[dtb]            \n\t"
        "li    s0, 0                               \n\t" // tm = 0
        "li    s1, 0                               \n\t" // tn = 0
        "mv    s4, %[addrA]                        \n\t" // s4 = &A[tm][0]

        // =====================================================================
        // PROLOGUE: first tile (tm = 0, tn = 0)
        // =====================================================================
        "mcfgm t3, %[M], %[rmul]                   \n\t"
        "mcfgn t4, %[N], %[cmul]                   \n\t"
        "mcfgk t5, %[K]                            \n\t"
        "mv    s2, s4                              \n\t" // s2 = &A[0][0]
        "mv    s3, %[addrB]                        \n\t" // s3 = &Bt[0][0]
        "mld.rw.lhs m0, (s2), %[strideA]           \n\t"
        "mld.cw.rhs m4, (s3), %[strideA]           \n\t"
        "mzero.a acc0                              \n\t"
        "mmacc acc0, m4, m0                        \n\t"
        "sub   t2, %[K], t5                        \n\t"
        "srl   t6, t5, %[widening]                 \n\t"
        "slli  t6, t6, 2                           \n\t"
        "blez  t2, 2f                              \n\t"

        // Block B of the first tile
        "add   s2, s2, t6                          \n\t"
        "add   s3, s3, t6                          \n\t"
        "mcfgk t5, t2                              \n\t"
        "mld.rw.lhs " ABD_LHS1 ", (s2), %[strideA] \n\t"
        "mld.cw.rhs " ABD_RHS1 ", (s3), %[strideA] \n\t"
        "mmacc acc0, " ABD_RHS1 ", " ABD_LHS1 "    \n\t"
        "sub   t2, t2, t5                          \n\t"
        "srl   t6, t5, %[widening]                 \n\t"
        "slli  t6, t6, 2                           \n\t"
        "add   s2, s2, t6                          \n\t"
        "add   s3, s3, t6                          \n\t"
        "blez  t2, 2f                              \n\t"
        "mcfgk t5, t2                              \n\t"

        // K-loop of the first tile
        "1:                                        \n\t"
        "mld.rw.lhs m0, (s2), %[strideA]           \n\t"
        "mld.cw.rhs m4, (s3), %[strideA]           \n\t"
        "mmacc acc0, m4, m0                        \n\t"
        "sub   t2, t2, t5                          \n\t"
        "srl   t6, t5, %[widening]                 \n\t"
        "slli  t6, t6, 2                           \n\t"
        "add   s2, s2, t6                          \n\t"
        "add   s3, s3, t6                          \n\t"
        "blez  t2, 2f                              \n\t"

        "mcfgk t5, t2                              \n\t"
        "mld.rw.lhs " ABD_LHS1 ", (s2), %[strideA] \n\t"
        "mld.cw.rhs " ABD_RHS1 ", (s3), %[strideA] \n\t"
        "mmacc acc0, " ABD_RHS1 ", " ABD_LHS1 "    \n\t"
        "sub   t2, t2, t5                          \n\t"
        "srl   t6, t5, %[widening]                 \n\t"
        "slli  t6, t6, 2                           \n\t"
        "add   s2, s2, t6                          \n\t"
        "add   s3, s3, t6                          \n\t"
        "mcfgk t5, t2                              \n\t"
        "bgtz  t2, 1b                              \n\t"

        // =====================================================================
        // END OF THE CURRENT TILE: mmov.am m12 + mzero.a acc0
        // (free.mv m12 is not issued yet, so that the decoder is not blocked)
        // =====================================================================
        "2:                                        \n\t"
        "mmov.am m12, acc0                         \n\t"
        "mzero.a acc0                              \n\t"

        // Next tile (along N, or along M at the end of the row)
        "add   s1, s1, t4                          \n\t"
        "blt   s1, %[N], 3f                        \n\t"

        // End of the row along N -> next row along M
        "add   s0, s0, t3                          \n\t"
        "bge   s0, %[M], 10f                       \n\t" // Last tile -> epilogue
        "mul   t6, t3, %[strideA]                  \n\t"
        "add   s4, s4, t6                          \n\t" // s4 = &A[tm][0] of the new row
        "li    s1, 0                               \n\t" // tn = 0
        "sub   t0, %[M], s0                        \n\t"
        "mcfgm t3, t0, %[rmul]                     \n\t"

        // =====================================================================
        // NEXT TILE, PIPELINED:
        // blocks A and B of the new tile are issued BEFORE free.mv m12
        // =====================================================================
        "3:                                        \n\t"
        "sub   t0, %[N], s1                        \n\t"
        "mcfgn t4, t0, %[cmul]                     \n\t"
        "mv    t2, %[K]                            \n\t"
        "mcfgk t5, t2                              \n\t"
        "mv    s2, s4                              \n\t" // s2 = &A[tm][0]
        "mul   s3, s1, %[strideA]                  \n\t"
        "add   s3, s3, %[addrB]                    \n\t" // s3 = &Bt[tn][0]

        // Load and multiply block A of the new tile (while mmov.am m12 runs)
        "mld.rw.lhs m0, (s2), %[strideA]           \n\t"
        "mld.cw.rhs m4, (s3), %[strideA]           \n\t"
        "mmacc acc0, m4, m0                        \n\t"
        "sub   t2, t2, t5                          \n\t"
        "srl   t6, t5, %[widening]                 \n\t"
        "slli  t6, t6, 2                           \n\t"
        "add   s2, s2, t6                          \n\t"
        "add   s3, s3, t6                          \n\t"
        "blez  t2, 4f                              \n\t"

        // Load and multiply block B of the new tile (still before free.mv m12)
        "mcfgk t5, t2                              \n\t"
        "mld.rw.lhs " ABD_LHS1 ", (s2), %[strideA] \n\t"
        "mld.cw.rhs " ABD_RHS1 ", (s3), %[strideA] \n\t"
        "mmacc acc0, " ABD_RHS1 ", " ABD_LHS1 "    \n\t"
        "sub   t2, t2, t5                          \n\t"
        "srl   t6, t5, %[widening]                 \n\t"
        "slli  t6, t6, 2                           \n\t"
        "add   s2, s2, t6                          \n\t"
        "add   s3, s3, t6                          \n\t"
        "mcfgk t5, t2                              \n\t"
        "bgtz  t2, 5f                              \n\t"

        // K <= 2 blocks: free.mv of the PREVIOUS tile, then end of tile
        "4:                                        \n\t"
        "free.mv m12, %[rmul], %[cmul]             \n\t"
        "j     2b                                  \n\t"

        // K > 2 blocks: free.mv of the PREVIOUS tile while the two mmacc run
        "5:                                        \n\t"
        "free.mv m12, %[rmul], %[cmul]             \n\t"

        // K-loop, continuation
        "6:                                        \n\t"
        "mld.rw.lhs m0, (s2), %[strideA]           \n\t"
        "mld.cw.rhs m4, (s3), %[strideA]           \n\t"
        "mmacc acc0, m4, m0                        \n\t"
        "sub   t2, t2, t5                          \n\t"
        "srl   t6, t5, %[widening]                 \n\t"
        "slli  t6, t6, 2                           \n\t"
        "add   s2, s2, t6                          \n\t"
        "add   s3, s3, t6                          \n\t"
        "blez  t2, 2b                              \n\t"

        "mcfgk t5, t2                              \n\t"
        "mld.rw.lhs " ABD_LHS1 ", (s2), %[strideA] \n\t"
        "mld.cw.rhs " ABD_RHS1 ", (s3), %[strideA] \n\t"
        "mmacc acc0, " ABD_RHS1 ", " ABD_LHS1 "    \n\t"
        "sub   t2, t2, t5                          \n\t"
        "srl   t6, t5, %[widening]                 \n\t"
        "slli  t6, t6, 2                           \n\t"
        "add   s2, s2, t6                          \n\t"
        "add   s3, s3, t6                          \n\t"
        "mcfgk t5, t2                              \n\t"
        "bgtz  t2, 6b                              \n\t"
        "j     2b                                  \n\t"

        // =====================================================================
        // EPILOGUE: free.mv of the last tile
        // =====================================================================
        "10:                                       \n\t"
        "free.mv m12, %[rmul], %[cmul]             \n\t"
        :
        : [addrA] "r" (addrA), [addrB] "r" (addrB), [M] "r" (M), [N] "r" (N), [K] "r" (K),
          [strideA] "r" (strideA), [widening] "r" (widening),
          [dtc] "i" (DTC), [dta] "i" (DTA), [dtb] "i" (DTB),
          [rmul] "i" (ABD_RMUL), [cmul] "i" (ABD_CMUL)
        : "t0", "t2", "t3", "t4", "t5", "t6", "s0", "s1", "s2", "s3", "s4", "memory"
    );
}

#undef ABD_LHS1
#undef ABD_RHS1