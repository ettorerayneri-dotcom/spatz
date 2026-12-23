// Copyright 2026 ETH Zurich and University of Bologna.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Author: Ettore Rayneri
//
// M2V unit: executes move.vm / release.vm, reading the registers that
// quadrilatero lends to Spatz through one channel per lane.
//   move.vm:    per lane, read requests {mreg, row}; when all the lanes have a
//               word, write it into the VRF (vd*NrWordsPerVector + w).
//   release.vm: per lane, one rel entry per register of the group.
//
// Two stages, so that consecutive instructions overlap:
//   request stage: the instruction at the head of the operation queue sends its
//                  requests and leaves as soon as they are all sent;
//   write stage:   collects the responses of the moves, in order, and writes
//                  them into the VRF. One descriptor per move in the write queue.
// The responses of each lane arrive in request order and every lane sends
// nwords requests per move, so counting words is enough to switch move.

module spatz_m2v
  import spatz_pkg::*;
  import rvv_pkg::*; #(
    // Moves whose responses are still being written
    parameter int unsigned WrQueueDepth = 2
  ) (
    input  logic                                 clk_i,
    input  logic                                 rst_ni,

    // Spatz request
    input  spatz_req_t                           spatz_req_i,
    input  logic                                 spatz_req_valid_i,
    output logic                                 spatz_req_ready_o,

    // M2V done (to the controller: frees scoreboard and running_insn)
    output logic                                 done_valid_o,
    output vsldu_rsp_t                           done_o,

    // VRF write port
    output vrf_addr_t                            vrf_waddr_o,
    output vrf_data_t                            vrf_wdata_o,
    output logic                                 vrf_we_o,
    output vrf_be_t                              vrf_wbe_o,
    input  logic                                 vrf_wvalid_i,
    output spatz_id_t                            vrf_wid_o,

    // M2V channel to quadrilatero, one per lane
    output mat_vec_pkg::m2v_req_t  [N_FU-1:0]        m2v_req_o,
    output logic                   [N_FU-1:0]        m2v_req_valid_o,
    input  logic                   [N_FU-1:0]        m2v_req_ready_i,
    input  mat_vec_pkg::m2v_rsp_t  [N_FU-1:0]        m2v_rsp_i,
    input  logic                   [N_FU-1:0]        m2v_rsp_valid_i,
    output logic                   [N_FU-1:0]        m2v_rsp_ready_o
  );

`include "common_cells/registers.svh"

  // Widths
  localparam int unsigned MaxWords = 8 * NrWordsPerVector;      // VRF words of a move with LMUL 8
  localparam int unsigned CntWidth = $clog2(MaxWords + 1);      // counts 0..MaxWords
  localparam int unsigned IdxWidth = $clog2(4 * N_FU);          // words of the largest group (4 registers)

  // The channel carries 32 bit per lane: one VRF word = N_FU elements of 32 bit
  if (ELEN != 32)
    $error("[spatz_m2v] ELEN = %0d: M2V supports only ELEN = 32", ELEN);

  ///////////////////////
  //  Operation queue  //
  ///////////////////////

  spatz_req_t spatz_req;
  logic       spatz_req_valid;
  logic       spatz_req_ready;

  spill_register #(
    .T(spatz_req_t)
  ) i_operation_queue (
    .clk_i  (clk_i                                          ),
    .rst_ni (rst_ni                                         ),
    .data_i (spatz_req_i                                    ),
    .valid_i(spatz_req_valid_i && spatz_req_i.ex_unit == M2V),
    .ready_o(spatz_req_ready_o                              ),
    .data_o (spatz_req                                      ),
    .valid_o(spatz_req_valid                                ),
    .ready_i(spatz_req_ready                                )
  );

  /////////////////////
  //  Request stage  //
  /////////////////////

  logic is_move, is_rel;
  assign is_move = spatz_req_valid && spatz_req.op == VMOVM;
  assign is_rel  = spatz_req_valid && spatz_req.op == VRELM;

  // Bytes of the move (vl SEW elements) and VRF words: ceil(vlb / VRFWordBWidth)
  vlen_t               vlb;
  logic [CntWidth-1:0] nwords;
  assign vlb    = spatz_req.vl << spatz_req.vtype.vsew;
  assign nwords = CntWidth'((vlb >> $clog2(VRFWordBWidth)) + |vlb[$clog2(VRFWordBWidth)-1:0]);

  // Group: number of registers RMUL*CMUL (codes 00/01/11 -> code+1 = 1/2/4) and aligned base
  logic [2:0] nregs;
  logic [3:0] md_base;
  assign nregs   = 3'((spatz_req.op_m2v.rmul + 3'd1) * (spatz_req.op_m2v.cmul + 3'd1));
  assign md_base = spatz_req.op_m2v.md & ~4'(nregs - 1);

  // log2(CMUL), for the translation of the move
  logic [1:0] lc;
  assign lc = spatz_req.op_m2v.cmul[1] ? 2'd2 : {1'b0, spatz_req.op_m2v.cmul[0]};

  // Move beyond the tile: its last word is past the words of the group (nregs * N_FU).
  // base is saturated by the controller, so the sum never wraps.
  logic [IdxWidth:0] tile_words;
  logic              move_beyond_tile, move_skip;
  assign tile_words       = (IdxWidth+1)'(nregs) << $clog2(N_FU);
  assign move_beyond_tile = (CntWidth+IdxWidth+1)'(spatz_req.op_m2v.base) + (CntWidth+IdxWidth+1)'(nwords) >
                            (CntWidth+IdxWidth+1)'(tile_words);
  // No request and no write: vl = 0 or beyond the tile
  assign move_skip        = (nwords == '0) || move_beyond_tile;

  // Write queue: one descriptor per move, pushed as soon as the move reaches the head
  // (before its requests: the responses must always find their descriptor)
  typedef struct packed {
    vrf_addr_t           waddr;   // vd * NrWordsPerVector
    vlen_t               vlb;     // bytes of the move
    logic [CntWidth-1:0] nwords;
    spatz_id_t           id;
  } wr_desc_t;

  wr_desc_t wq_in, wr_insn;
  logic     wq_valid_in, wq_ready_in, wq_push, wq_valid_out, wq_pop;
  logic     desc_pushed_d, desc_pushed_q;          // the descriptor of the head move is in the queue
  `FF(desc_pushed_q, desc_pushed_d, 1'b0)

  assign wq_in   = '{waddr : vrf_addr_t'(spatz_req.vd * NrWordsPerVector),
                     vlb   : vlb,
                     nwords: nwords,
                     id    : spatz_req.id};
  assign wq_valid_in = is_move && !move_skip && !desc_pushed_q;
  assign wq_push     = wq_valid_in && wq_ready_in;

  // A move sends its requests once its descriptor is in the queue (or is pushed now)
  logic move_go;
  assign move_go = desc_pushed_q || wq_push;

  logic [N_FU-1:0] req_done;                     // lane has sent all its requests (1 when idle)

  for (genvar l = 0; l < N_FU; l++) begin : gen_lane_req
    // Requests already sent by this lane for the current instruction
    logic [CntWidth-1:0] cnt_d, cnt_q;
    `FF(cnt_q, cnt_d, '0)

    // Translation of the move: word w = cnt_q of the tile, row-major
    logic [IdxWidth-1:0] idx, r;
    logic [1:0]          c;
    assign idx = IdxWidth'(spatz_req.op_m2v.base) + IdxWidth'(cnt_q);
    assign r   = idx >> lc;                                   // row of the tile
    assign c   = idx[1:0] & spatz_req.op_m2v.cmul;            // the CMUL code (00/01/11) is CMUL-1: idx % CMUL

    assign req_done[l] = is_move ? (cnt_q == nwords)
                       : is_rel  ? (cnt_q == CntWidth'(nregs))
                       : 1'b1;

    // Request: while the lane has not sent all its entries
    assign m2v_req_valid_o[l] = ~req_done[l] && (is_rel || move_go);

    always_comb begin : proc_req
      m2v_req_o[l] = '0;
      if (is_move) begin
        // mreg = md_base + (r / N_ROWS) * CMUL + c ;  row = r % N_ROWS   (N_ROWS = N_FU)
        m2v_req_o[l].mreg = md_base + 4'((r >> $clog2(N_FU)) << lc) + 4'(c);
        m2v_req_o[l].row  = quadrilatero_pkg::row_t'(r);
      end else begin
        // release: one entry per register of the group, md_base .. md_base + nregs - 1
        m2v_req_o[l].rel  = 1'b1;
        m2v_req_o[l].mreg = md_base + 4'(cnt_q);
      end
    end

    // Counter: +1 per accepted request, back to 0 when the instruction leaves the stage
    always_comb begin : proc_cnt
      cnt_d = cnt_q;
      if (m2v_req_valid_o[l] && m2v_req_ready_i[l]) cnt_d = cnt_q + CntWidth'(1);
      if (spatz_req_ready)                          cnt_d = '0;
    end
  end

  /////////////////
  //  Responses  //
  /////////////////

  // The register stages of the responses are in mat_vec_link, outside Spatz: the head
  // of each lane is at the inputs and all the lanes pop together (merge)
  logic rsp_pop;
  assign m2v_rsp_ready_o = {N_FU{rsp_pop}};

  ///////////////////
  //  Write stage  //
  ///////////////////

  stream_fifo #(
    .FALL_THROUGH (1'b0        ),
    .DEPTH        (WrQueueDepth),
    .T            (wr_desc_t   )
  ) i_wr_queue (
    .clk_i     (clk_i       ),
    .rst_ni    (rst_ni      ),
    .flush_i   (1'b0        ),
    .testmode_i(1'b0        ),
    .usage_o   (            ),
    .data_i    (wq_in       ),
    .valid_i   (wq_valid_in ),
    .ready_o   (wq_ready_in ),
    .data_o    (wr_insn     ),
    .valid_o   (wq_valid_out),
    .ready_i   (wq_pop      )
  );

  logic [CntWidth-1:0] wr_cnt_d, wr_cnt_q;      // words of the head move already written
  `FF(wr_cnt_q, wr_cnt_d, '0)

  logic all_valid;
  assign all_valid = &m2v_rsp_valid_i;          // every lane has a word

  assign vrf_we_o    = wq_valid_out && all_valid;
  assign vrf_waddr_o = wr_insn.waddr + vrf_addr_t'(wr_cnt_q);
  assign vrf_wdata_o = vrf_data_t'(m2v_rsp_i);  // lane l in [l*32 +: 32]
  assign vrf_wid_o   = wr_insn.id;

  // Byte enables: byte b of the word is byte w*VRFWordBWidth + b of the move, written
  // only if inside vl (the tail of vd is kept)
  always_comb begin : proc_wbe
    for (int unsigned b = 0; b < VRFWordBWidth; b++)
      vrf_wbe_o[b] = (wr_cnt_q * VRFWordBWidth + b < wr_insn.vlb);
  end

  assign rsp_pop = vrf_we_o && vrf_wvalid_i;    // write accepted: every lane pops its head

  // Last word of the head move written: the move is done
  logic wr_last;
  assign wr_last = rsp_pop && (wr_cnt_q == wr_insn.nwords - CntWidth'(1));
  assign wq_pop  = wr_last;

  always_comb begin : proc_wr_cnt
    wr_cnt_d = wr_cnt_q;
    if (rsp_pop) wr_cnt_d = wr_cnt_q + CntWidth'(1);
    if (wr_last) wr_cnt_d = '0;
  end

  //////////////////////////
  //  End of instruction  //
  //////////////////////////

  // Done in the request stage: release (all rel entries sent) or skipped move
  logic req_stage_done, req_stage_done_fire;
  assign req_stage_done      = (is_rel && (&req_done)) || (is_move && move_skip);
  // One done per cycle towards the controller: the write stage has priority
  assign req_stage_done_fire = req_stage_done && !wr_last;

  // The head instruction leaves the request stage
  assign spatz_req_ready = (is_move && !move_skip && desc_pushed_q && (&req_done)) ||
                           req_stage_done_fire;

  always_comb begin : proc_desc_pushed
    desc_pushed_d = desc_pushed_q;
    if (wq_push)         desc_pushed_d = 1'b1;
    if (spatz_req_ready) desc_pushed_d = 1'b0;
  end

  assign done_valid_o = wr_last || req_stage_done_fire;
  assign done_o       = '{id: wr_last ? wr_insn.id : spatz_req.id, default: '0};
endmodule