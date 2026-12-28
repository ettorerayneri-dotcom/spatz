// Copyright 2026 ETH Zurich and University of Bologna.
// SPDX-License-Identifier: Apache-2.0
// Author: Ettore Rayneri, ETH Zurich

// TCDM layout, in 32-bit words from qbuf[0]. Everything is double buffered.
//
//   +---------------- buffer 0 -----------------+---------------- buffer 1 -----------------+
//   | Q    | K    | V    | O^T  | P    | (X)    | Q    | K    | V    | O^T  | P    | (X)    |
//   +-------------------------------------------+-------------------------------------------+
//   0      OFF_K  OFF_V  OFF_O  OFF_P  OFF_X    BUF_STRIDE
//
//        content                                         precision   buffer changes every
//   Q    query group (QG tiles), rows padded             Q K^T       query group
//   K    key block (BK keys)                             Q K^T       K/V block
//   V    key block (BK keys)                             FP32        K/V block
//   O^T  output of the query group (QG tiles of D x T)   FP32        query group
//   P    P^T of a block (BK keys x T queries)            FP32        block
//   X    scratch tile, only below FP32 (attn_quad.h)     FP32        (one is used)
//
// S^T, T = V^T P^T and P of keys 0..15 are not here: they go from core to core through registers.

#pragma once

// Q is read by columns, one element per row: rows 256 / 128 / 64 bytes apart fall on few banks, so
// the DMA writes them RLEN / 8 bytes further apart.
#define ROW_PAD_B (QUAD_RLEN / 8)
#define Q_ROW_B (QK_ROW_B + ROW_PAD_B)            // bytes between rows of Q in the TCDM
#define V_ROW_B (D * 4)                           // bytes between rows of V

#define Q_TILE (T * Q_ROW_B / 4)                  // T rows of Q in the TCDM
#define K_TILE (T * QK_ROW_B / 4)                 // T rows of K

#define W_Q (QG * Q_TILE)
#define W_K (BK * QK_ROW_B / 4)
#define W_V (BK * D)
#define W_O (QG * D * T)
#define W_P (BK * T)

#define SLACK 64                                  // words between buffers
#define OFF_K (W_Q + SLACK)
#define OFF_V (OFF_K + W_K + SLACK)
#define OFF_O (OFF_V + W_V + SLACK)
#define OFF_P (OFF_O + W_O + SLACK)
#if QK_MIXED
#define OFF_X (OFF_P + W_P + SLACK)
#define BUF_STRIDE (OFF_X + TILE + SLACK)
#else
#define BUF_STRIDE (OFF_P + W_P + SLACK)
#endif

// Flags, written by core 0 and polled by core 1: number of blocks whose K and Q (kq_ready), V (v_ready)
// and P of keys 16..63 (pflag) are in the TCDM. On Snitch a scalar store waits for all the earlier
// accesses of its accelerator, a scalar load for the earlier stores; the fences are for other cores.
