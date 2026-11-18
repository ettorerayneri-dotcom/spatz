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
    output m2v_pkg::m2v_req_t  [N_FU-1:0]        m2v_req_o,
    output logic               [N_FU-1:0]        m2v_req_valid_o,
    input  logic               [N_FU-1:0]        m2v_req_ready_i,
    input  m2v_pkg::m2v_rsp_t  [N_FU-1:0]        m2v_rsp_i,
    input  logic               [N_FU-1:0]        m2v_rsp_valid_i,
    output logic               [N_FU-1:0]        m2v_rsp_ready_o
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

  // VRF words of the move: ceil(vl / N_FU)
  logic [CntWidth-1:0] nwords;
  assign nwords = CntWidth'((spatz_req.vl >> $clog2(N_FU)) + |spatz_req.vl[$clog2(N_FU)-1:0]);

  // Group: number of registers RMUL*CMUL (codes 00/01/11 -> code+1 = 1/2/4) and aligned base
  logic [2:0] nregs;
  logic [3:0] md_base;
  assign nregs   = 3'((spatz_req.op_m2v.rmul + 3'd1) * (spatz_req.op_m2v.cmul + 3'd1));
  assign md_base = spatz_req.op_m2v.md & ~4'(nregs - 1);

  // log2(CMUL), for the translation of the move
  logic [1:0] lc;
  assign lc = spatz_req.op_m2v.cmul[1] ? 2'd2 : {1'b0, spatz_req.op_m2v.cmul[0]};

  // Write queue: one descriptor per move, pushed as soon as the move reaches the head
  // (before its requests: the responses must always find their descriptor)
  typedef struct packed {
    vrf_addr_t           waddr;   // vd * NrWordsPerVector
    vlen_t               vl;
    logic [CntWidth-1:0] nwords;
    spatz_id_t           id;
  } wr_desc_t;

  wr_desc_t wq_in, wr_insn;
  logic     wq_push, wq_pop, wq_full, wq_empty;
  logic     desc_pushed_d, desc_pushed_q;          // the descriptor of the head move is in the queue
  `FF(desc_pushed_q, desc_pushed_d, 1'b0)

  assign wq_in   = '{waddr : vrf_addr_t'(spatz_req.vd * NrWordsPerVector),
                     vl    : spatz_req.vl,
                     nwords: nwords,
                     id    : spatz_req.id};
  assign wq_push = is_move && (nwords != '0) && !desc_pushed_q && !wq_full;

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

  ////////////////////////////
  //  Per-lane responses    //
  ////////////////////////////

  logic                         rsp_pop;        // same pop for all the lanes (merge)
  logic [N_FU-1:0]              rsp_empty;
  m2v_pkg::m2v_rsp_t [N_FU-1:0] rsp_data;       // head of each FIFO

  for (genvar l = 0; l < N_FU; l++) begin : gen_lane_rsp
    logic full;

    assign m2v_rsp_ready_o[l] = ~full;

    fifo_v3 #(
      .FALL_THROUGH (1'b0               ),
      .DEPTH        (2                  ),
      .dtype        (m2v_pkg::m2v_rsp_t )
    ) i_rsp_fifo (
      .clk_i     (clk_i                       ),
      .rst_ni    (rst_ni                      ),
      .flush_i   (1'b0                        ),
      .testmode_i(1'b0                        ),
      .full_o    (full                        ),
      .empty_o   (rsp_empty[l]                ),
      .usage_o   (                            ),
      .data_i    (m2v_rsp_i[l]                ),
      .push_i    (m2v_rsp_valid_i[l] && !full ),
      .data_o    (rsp_data[l]                 ),
      .pop_i     (rsp_pop                     )
    );
  end

  ///////////////////
  //  Write stage  //
  ///////////////////

  fifo_v3 #(
    .FALL_THROUGH (1'b0        ),
    .DEPTH        (WrQueueDepth),
    .dtype        (wr_desc_t   )
  ) i_wr_queue (
    .clk_i     (clk_i   ),
    .rst_ni    (rst_ni  ),
    .flush_i   (1'b0    ),
    .testmode_i(1'b0    ),
    .full_o    (wq_full ),
    .empty_o   (wq_empty),
    .usage_o   (        ),
    .data_i    (wq_in   ),
    .push_i    (wq_push ),
    .data_o    (wr_insn ),
    .pop_i     (wq_pop  )
  );

  logic [CntWidth-1:0] wr_cnt_d, wr_cnt_q;      // words of the head move already written
  `FF(wr_cnt_q, wr_cnt_d, '0)

  logic all_valid;
  assign all_valid = &(~rsp_empty);             // every lane has a word

  assign vrf_we_o    = !wq_empty && all_valid;
  assign vrf_waddr_o = wr_insn.waddr + vrf_addr_t'(wr_cnt_q);
  assign vrf_wdata_o = vrf_data_t'(rsp_data);   // lane l in [l*32 +: 32]
  assign vrf_wid_o   = wr_insn.id;

  // Byte enables: lane l holds element w*N_FU + l, written only if inside vl
  always_comb begin : proc_wbe
    for (int unsigned l = 0; l < N_FU; l++)
      vrf_wbe_o[l*ELENB +: ELENB] = (wr_cnt_q * N_FU + l < wr_insn.vl) ? '1 : '0;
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

  // Done in the request stage: release (all rel entries sent) or move with vl = 0
  logic req_stage_done, req_stage_done_fire;
  assign req_stage_done      = (is_rel && (&req_done)) || (is_move && (nwords == '0));
  // One done per cycle towards the controller: the write stage has priority
  assign req_stage_done_fire = req_stage_done && !wr_last;

  // The head instruction leaves the request stage
  assign spatz_req_ready = (is_move && (nwords != '0) && desc_pushed_q && (&req_done)) ||
                           req_stage_done_fire;

  always_comb begin : proc_desc_pushed
    desc_pushed_d = desc_pushed_q;
    if (wq_push)         desc_pushed_d = 1'b1;
    if (spatz_req_ready) desc_pushed_d = 1'b0;
  end

  assign done_valid_o = wr_last || req_stage_done_fire;
  assign done_o       = '{id: wr_last ? wr_insn.id : spatz_req.id, default: '0};
endmodule