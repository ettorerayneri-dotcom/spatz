// Copyright 2026 ETH Zurich and University of Bologna.
// SPDX-License-Identifier: Apache-2.0
// Author: Ettore Rayneri, ETH Zurich

// Sizes, block order and precision of the transposed FlashAttention.
// Compile-time options: ATTN_L (64, 128, 192, 256, 384, 512), QK_BITS (32, 16, 8).

#pragma once

// The kernel is written for RLEN 256 and VLEN 1024 (checked in main): a tile is 16x16 and takes 8
// vector registers, a block of 64 keys x 16 queries the 32 of the register file.
#if QUAD_RLEN != 256
#error "written for RLEN 256"
#endif

#ifndef ATTN_L
#define ATTN_L 256
#endif

// ---------------------------------------------------------------- sizes

#define TW (QUAD_RLEN / 32) // rows of a matrix register = lanes
#define T (2 * TW)          // side of a tile (2x2 group of matrix registers)
#define TILE (T * T)        // elements of a tile
#define D 64                // head dimension
#define L ATTN_L            // queries = keys
#define BK 64               // keys per block
#define QG 2                // query tiles per query group
#define KT (BK / T)         // key tiles per block
#define NQT (L / T)         // query tiles
#define NKB (L / BK)        // key blocks
#define NB (NQT * NKB)      // blocks (one key block x one query tile)
#define NG (NQT / QG)       // query groups
#define NJ (NG * NKB)       // K/V blocks streamed from L3

#if NQT % QG != 0 || L % BK != 0
#error "L: a whole number of key blocks and of query groups"
#endif

// ---------------------------------------------------------------- block order

// The QG query tiles of a group share each K/V block, which is streamed once per group:
//   for each query group g, for each key block kb, for each query tile qi of the group: block b
// Core 0 gets the indices from b with these macros, core 1 keeps them as counters.
#define BJ(b) ((b) / QG)                // K/V block j = g * NKB + kb
#define BKB(b) (BJ(b) % NKB)            // key block kb
#define BG(b) (BJ(b) / NKB)             // query group g
#define BQI(b) ((b) % QG)               // query tile qi in its group
#define BQT(b) (BG(b) * QG + BQI(b))    // query tile in the whole sequence

// ---------------------------------------------------------------- precision

// Q K^T in FP32, FP16 or FP8 E4M3; everything else (P V, softmax, output) in FP32, as in the
// paper. Below FP32 (QK_MIXED) quadrilatero changes configuration twice per block (attn_quad.h).
#if QK_BITS == 32
#define QK_DT __FP32__
#define QK_NAME "FP32"
#elif QK_BITS == 16
#define QK_DT __FP16__
#define QK_NAME "FP16"
#define QK_EXP_BIAS 15
#define QK_MANT 10
#elif QK_BITS == 8
#define QK_DT __FP8ALT__
#define QK_NAME "FP8 E4M3"
#define QK_EXP_BIAS 7
#define QK_MANT 3
#else
#error "QK_BITS: 32, 16 or 8"
#endif
#define QK_MIXED (QK_BITS != 32)
#define QK_PER_WORD (32 / QK_BITS)        // values of Q or K per 32-bit word
#define QK_K (TW * QK_PER_WORD)           // d per mmacc of Q K^T: one register row
#define G1_STEPS (D / QK_K)               // mmacc per S^T tile: 8, 4, 2
#define QK_ROW_B (D * 4 / QK_PER_WORD)    // bytes of a row of Q or K

// Hot code of both cores in one contiguous section: under 4 KiB it fits in the instruction cache
// they share.
#define HOT __attribute__((noinline, section(".text.attn")))
