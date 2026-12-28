// Copyright 2026 ETH Zurich and University of Bologna.
// SPDX-License-Identifier: Apache-2.0
// Author: Ettore Rayneri, ETH Zurich

void __attribute__ ((noinline)) gemm_quad(void* addrA, void* addrB, int M, int N, int K,
                                          int strideA, int widening)
{
    asm volatile(
        "mmac.dt %[dt_typeC], %[dt_typeA], %[dt_typeB] \n\t"
        "li    s0, 0                    \n\t"   // tm = 0
        "li    s1, 0                    \n\t"   // tn = 0
        "mv    s4, %[addrA]             \n\t"
        "li    s7, %[lanes]             \n\t"
        "mul   s7, s7, %[strideA]       \n\t"   // L rows

        // =====================================================================
        // FIRST TILE
        // =====================================================================
        "mcfgm t3, %[M], %[rmul]        \n\t"
        "mcfgn t4, %[N], %[cmul]        \n\t"
        "mcfgk t5, %[K]                 \n\t"
        "mv    s6, t3                   \n\t"   // full tile height
        "mv    s5, t4                   \n\t"   // full tile width
        "mv    t1, t5                   \n\t"   // full block along K
        "xori  t0, t3, %[rfull]         \n\t"
        "xori  s8, t4, %[cfull]         \n\t"
        "or    s8, s8, t0               \n\t"   // 0: full tile, 4 loads of one register, on both LSU ports
        "mv    s2, s4                   \n\t"
        "mv    s3, %[addrB]             \n\t"
        // Block A
        "bnez  s8, 8f                   \n\t"   // partial tile: one load
        "mld.cw.rhs m0, (s2), %[strideA] \n\t"
        "add   t0, s2, s7               \n\t"
        "mld.cw.rhs m1, (t0), %[strideA] \n\t"
        "add   t0, t0, s7               \n\t"
        "mld.cw.rhs m2, (t0), %[strideA] \n\t"
        "add   t0, t0, s7               \n\t"
        "mld.cw.rhs m3, (t0), %[strideA] \n\t"
        "mld.cw.rhs m4, (s3), %[strideA] \n\t"
        "j     9f                       \n\t"
        "8:                             \n\t"
        "mld.rw.lhs m0, (s2), %[strideA] \n\t"
        "mld.cw.rhs m4, (s3), %[strideA] \n\t"
        "9:                             \n\t"
        "mzero.a acc0                   \n\t"
        "mmacc acc0, m4, m0             \n\t"
        "sub   t2, %[K], t5             \n\t"
        "srl   t6, t5, %[widening]      \n\t"
        "slli  t6, t6, 2                \n\t"
        "blez  t2, 2f                   \n\t"
        // Block B
        "add   s2, s2, t6               \n\t"
        "add   s3, s3, t6               \n\t"
        "blt   t2, t1, 11f              \n\t"   // K of the next block
        "beq   t5, t1, 12f              \n\t"
        "11:                            \n\t"
        "mcfgk t5, t2                   \n\t"
        "12:                            \n\t"
        "bnez  s8, 8f                   \n\t"   // partial tile: one load
        "mld.cw.rhs m8, (s2), %[strideA] \n\t"
        "add   t0, s2, s7               \n\t"
        "mld.cw.rhs m9, (t0), %[strideA] \n\t"
        "add   t0, t0, s7               \n\t"
        "mld.cw.rhs m10, (t0), %[strideA] \n\t"
        "add   t0, t0, s7               \n\t"
        "mld.cw.rhs m11, (t0), %[strideA] \n\t"
        "mld.cw.rhs m6, (s3), %[strideA] \n\t"
        "j     9f                       \n\t"
        "8:                             \n\t"
        "mld.rw.lhs m8, (s2), %[strideA] \n\t"
        "mld.cw.rhs m6, (s3), %[strideA] \n\t"
        "9:                             \n\t"
        "mmacc acc0, m6, m8             \n\t"
        "sub   t2, t2, t5               \n\t"   // K left, pointers to the next block
        "srl   t6, t5, %[widening]      \n\t"
        "slli  t6, t6, 2                \n\t"
        "add   s2, s2, t6               \n\t"
        "add   s3, s3, t6               \n\t"
        "blez  t2, 2f                   \n\t"
        "blt   t2, t1, 11f              \n\t"   // K of the next block
        "beq   t5, t1, 12f              \n\t"
        "11:                            \n\t"
        "mcfgk t5, t2                   \n\t"
        "12:                            \n\t"

        // K-loop of the first tile, two blocks per iteration
        "1:                             \n\t"
        // Block A
        "bnez  s8, 8f                   \n\t"   // partial tile: one load
        "mld.cw.rhs m0, (s2), %[strideA] \n\t"
        "add   t0, s2, s7               \n\t"
        "mld.cw.rhs m1, (t0), %[strideA] \n\t"
        "add   t0, t0, s7               \n\t"
        "mld.cw.rhs m2, (t0), %[strideA] \n\t"
        "add   t0, t0, s7               \n\t"
        "mld.cw.rhs m3, (t0), %[strideA] \n\t"
        "mld.cw.rhs m4, (s3), %[strideA] \n\t"
        "j     9f                       \n\t"
        "8:                             \n\t"
        "mld.rw.lhs m0, (s2), %[strideA] \n\t"
        "mld.cw.rhs m4, (s3), %[strideA] \n\t"
        "9:                             \n\t"
        "mmacc acc0, m4, m0             \n\t"
        "sub   t2, t2, t5               \n\t"   // K left, pointers to the next block
        "srl   t6, t5, %[widening]      \n\t"
        "slli  t6, t6, 2                \n\t"
        "add   s2, s2, t6               \n\t"
        "add   s3, s3, t6               \n\t"
        "blez  t2, 2f                   \n\t"
        "blt   t2, t1, 11f              \n\t"   // K of the next block
        "beq   t5, t1, 12f              \n\t"
        "11:                            \n\t"
        "mcfgk t5, t2                   \n\t"
        "12:                            \n\t"
        // Block B
        "bnez  s8, 8f                   \n\t"   // partial tile: one load
        "mld.cw.rhs m8, (s2), %[strideA] \n\t"
        "add   t0, s2, s7               \n\t"
        "mld.cw.rhs m9, (t0), %[strideA] \n\t"
        "add   t0, t0, s7               \n\t"
        "mld.cw.rhs m10, (t0), %[strideA] \n\t"
        "add   t0, t0, s7               \n\t"
        "mld.cw.rhs m11, (t0), %[strideA] \n\t"
        "mld.cw.rhs m6, (s3), %[strideA] \n\t"
        "j     9f                       \n\t"
        "8:                             \n\t"
        "mld.rw.lhs m8, (s2), %[strideA] \n\t"
        "mld.cw.rhs m6, (s3), %[strideA] \n\t"
        "9:                             \n\t"
        "mmacc acc0, m6, m8             \n\t"
        "sub   t2, t2, t5               \n\t"   // K left, pointers to the next block
        "srl   t6, t5, %[widening]      \n\t"
        "slli  t6, t6, 2                \n\t"
        "add   s2, s2, t6               \n\t"
        "add   s3, s3, t6               \n\t"
        "blez  t2, 2f                   \n\t"
        "blt   t2, t1, 11f              \n\t"   // K of the next block
        "beq   t5, t1, 12f              \n\t"
        "11:                            \n\t"
        "mcfgk t5, t2                   \n\t"
        "12:                            \n\t"
        "j     1b                       \n\t"

        // =====================================================================
        // END OF THE TILE: result to m12. Its free.mv comes later (labels 4, 5, 7):
        // issued here it would hold the decoder until mmov.am has finished
        // =====================================================================
        "2:                             \n\t"
        "mmov.am m12, acc0              \n\t"
        "mzero.a acc0                   \n\t"

        // Next tile along N
        "add   s1, s1, t4               \n\t"
        "blt   s1, %[N], 3f             \n\t"
        // End of the row: next tile along M
        "add   s0, s0, t3               \n\t"
        "bge   s0, %[M], 7f             \n\t"   // that was the last tile
        "mul   t6, t3, %[strideA]       \n\t"
        "add   s4, s4, t6               \n\t"
        "li    s1, 0                    \n\t"
        "sub   t0, %[M], s0             \n\t"   // rows left
        "blt   t0, s6, 15f              \n\t"
        "beq   t3, s6, 16f              \n\t"
        "15:                            \n\t"
        "mcfgm t3, t0, %[rmul]          \n\t"
        "16:                            \n\t"

        // =====================================================================
        // NEXT TILE: the first two blocks are issued before the free.mv of the previous tile
        // =====================================================================
        "3:                             \n\t"
        "sub   t0, %[N], s1             \n\t"   // columns left
        "blt   t0, s5, 13f              \n\t"
        "beq   t4, s5, 14f              \n\t"
        "13:                            \n\t"
        "mcfgn t4, t0, %[cmul]          \n\t"
        "14:                            \n\t"
        "xori  t0, t3, %[rfull]         \n\t"
        "xori  s8, t4, %[cfull]         \n\t"
        "or    s8, s8, t0               \n\t"   // 0: full tile, 4 loads of one register
        "mv    t2, %[K]                 \n\t"
        "blt   t2, t1, 11f              \n\t"   // K of the next block
        "beq   t5, t1, 12f              \n\t"
        "11:                            \n\t"
        "mcfgk t5, t2                   \n\t"
        "12:                            \n\t"
        "mv    s2, s4                   \n\t"   // s2 = &A[tm][0]
        "mul   s3, s1, %[strideA]       \n\t"
        "add   s3, s3, %[addrB]         \n\t"   // s3 = &Bt[tn][0]
        // Block A
        "bnez  s8, 8f                   \n\t"   // partial tile: one load
        "mld.cw.rhs m0, (s2), %[strideA] \n\t"
        "add   t0, s2, s7               \n\t"
        "mld.cw.rhs m1, (t0), %[strideA] \n\t"
        "add   t0, t0, s7               \n\t"
        "mld.cw.rhs m2, (t0), %[strideA] \n\t"
        "add   t0, t0, s7               \n\t"
        "mld.cw.rhs m3, (t0), %[strideA] \n\t"
        "mld.cw.rhs m4, (s3), %[strideA] \n\t"
        "j     9f                       \n\t"
        "8:                             \n\t"
        "mld.rw.lhs m0, (s2), %[strideA] \n\t"
        "mld.cw.rhs m4, (s3), %[strideA] \n\t"
        "9:                             \n\t"
        "mmacc acc0, m4, m0             \n\t"
        "sub   t2, t2, t5               \n\t"   // K left, pointers to the next block
        "srl   t6, t5, %[widening]      \n\t"
        "slli  t6, t6, 2                \n\t"
        "add   s2, s2, t6               \n\t"
        "add   s3, s3, t6               \n\t"
        "blez  t2, 4f                   \n\t"
        // Block B
        "blt   t2, t1, 11f              \n\t"   // K of the next block
        "beq   t5, t1, 12f              \n\t"
        "11:                            \n\t"
        "mcfgk t5, t2                   \n\t"
        "12:                            \n\t"
        "bnez  s8, 8f                   \n\t"   // partial tile: one load
        "mld.cw.rhs m8, (s2), %[strideA] \n\t"
        "add   t0, s2, s7               \n\t"
        "mld.cw.rhs m9, (t0), %[strideA] \n\t"
        "add   t0, t0, s7               \n\t"
        "mld.cw.rhs m10, (t0), %[strideA] \n\t"
        "add   t0, t0, s7               \n\t"
        "mld.cw.rhs m11, (t0), %[strideA] \n\t"
        "mld.cw.rhs m6, (s3), %[strideA] \n\t"
        "j     9f                       \n\t"
        "8:                             \n\t"
        "mld.rw.lhs m8, (s2), %[strideA] \n\t"
        "mld.cw.rhs m6, (s3), %[strideA] \n\t"
        "9:                             \n\t"
        "mmacc acc0, m6, m8             \n\t"
        "sub   t2, t2, t5               \n\t"   // K left, pointers to the next block
        "srl   t6, t5, %[widening]      \n\t"
        "slli  t6, t6, 2                \n\t"
        "add   s2, s2, t6               \n\t"
        "add   s3, s3, t6               \n\t"
        "blez  t2, 4f                   \n\t"
        "blt   t2, t1, 11f              \n\t"   // K of the next block
        "beq   t5, t1, 12f              \n\t"
        "11:                            \n\t"
        "mcfgk t5, t2                   \n\t"
        "12:                            \n\t"
        "j     5f                       \n\t"

        // At most two blocks: free.mv of the previous tile, then end of this one
        "4:                             \n\t"
        "free.mv m12, %[rmul], %[cmul]  \n\t"
        "j     2b                       \n\t"

        // More blocks: free.mv of the previous tile while the two mmacc run
        "5:                             \n\t"
        "free.mv m12, %[rmul], %[cmul]  \n\t"

        // K-loop, two blocks per iteration
        "6:                             \n\t"
        // Block A
        "bnez  s8, 8f                   \n\t"   // partial tile: one load
        "mld.cw.rhs m0, (s2), %[strideA] \n\t"
        "add   t0, s2, s7               \n\t"
        "mld.cw.rhs m1, (t0), %[strideA] \n\t"
        "add   t0, t0, s7               \n\t"
        "mld.cw.rhs m2, (t0), %[strideA] \n\t"
        "add   t0, t0, s7               \n\t"
        "mld.cw.rhs m3, (t0), %[strideA] \n\t"
        "mld.cw.rhs m4, (s3), %[strideA] \n\t"
        "j     9f                       \n\t"
        "8:                             \n\t"
        "mld.rw.lhs m0, (s2), %[strideA] \n\t"
        "mld.cw.rhs m4, (s3), %[strideA] \n\t"
        "9:                             \n\t"
        "mmacc acc0, m4, m0             \n\t"
        "sub   t2, t2, t5               \n\t"   // K left, pointers to the next block
        "srl   t6, t5, %[widening]      \n\t"
        "slli  t6, t6, 2                \n\t"
        "add   s2, s2, t6               \n\t"
        "add   s3, s3, t6               \n\t"
        "blez  t2, 2b                   \n\t"
        "blt   t2, t1, 11f              \n\t"   // K of the next block
        "beq   t5, t1, 12f              \n\t"
        "11:                            \n\t"
        "mcfgk t5, t2                   \n\t"
        "12:                            \n\t"
        // Block B
        "bnez  s8, 8f                   \n\t"   // partial tile: one load
        "mld.cw.rhs m8, (s2), %[strideA] \n\t"
        "add   t0, s2, s7               \n\t"
        "mld.cw.rhs m9, (t0), %[strideA] \n\t"
        "add   t0, t0, s7               \n\t"
        "mld.cw.rhs m10, (t0), %[strideA] \n\t"
        "add   t0, t0, s7               \n\t"
        "mld.cw.rhs m11, (t0), %[strideA] \n\t"
        "mld.cw.rhs m6, (s3), %[strideA] \n\t"
        "j     9f                       \n\t"
        "8:                             \n\t"
        "mld.rw.lhs m8, (s2), %[strideA] \n\t"
        "mld.cw.rhs m6, (s3), %[strideA] \n\t"
        "9:                             \n\t"
        "mmacc acc0, m6, m8             \n\t"
        "sub   t2, t2, t5               \n\t"   // K left, pointers to the next block
        "srl   t6, t5, %[widening]      \n\t"
        "slli  t6, t6, 2                \n\t"
        "add   s2, s2, t6               \n\t"
        "add   s3, s3, t6               \n\t"
        "blez  t2, 2b                   \n\t"
        "blt   t2, t1, 11f              \n\t"   // K of the next block
        "beq   t5, t1, 12f              \n\t"
        "11:                            \n\t"
        "mcfgk t5, t2                   \n\t"
        "12:                            \n\t"
        "j     6b                       \n\t"

        // =====================================================================
        // EPILOGUE: free.mv of the last tile
        // =====================================================================
        "7:                             \n\t"
        "free.mv m12, %[rmul], %[cmul]  \n\t"
        :
        : [addrA] "r" (addrA), [addrB] "r" (addrB), [M] "r" (M), [N] "r" (N), [K] "r" (K),
          [strideA] "r" (strideA), [widening] "r" (widening),
          [dt_typeC] "i" (DTC), [dt_typeA] "i" (DTA), [dt_typeB] "i" (DTB),
          [lanes] "i" (QUAD_RLEN/32), [rfull] "i" (QUAD_RLEN >= 256 ? 4*QUAD_RLEN/32 : 0), [cfull] "i" (1*QUAD_RLEN/32),
          [rmul] "i" (RMUL_4), [cmul] "i" (CMUL_1)
        : "t0", "t1", "t2", "t3", "t4", "t5", "t6", "s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "memory"
    );
}
