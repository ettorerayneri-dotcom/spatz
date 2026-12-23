// Copyright 2026 ETH Zurich and University of Bologna.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Author: Ettore Rayneri
//
// V2M unit: Spatz lends vector registers to quadrilatero (free.vm) and pushes
// their words into the matrix registers when quadrilatero asks (move.mv).
//   free.vm:    kept in a table {vs, vl, vsew, id}; a token {vs} goes to
//               quadrilatero. The instruction reads vs (scoreboard) until the
//               release.mv arrives, then it retires.
//   move.mv:    command from quadrilatero. Word w of vs goes, unchanged, into row
//               (off + w) >> log2(nregs) of register md + ((off + w) mod nregs),
//               lane by lane (straight wires). Lanes beyond vl are zero. Then one
//               close entry per register of the group ends its reservation.
//               Skipped (only close entries) if vsew != e32, vl = 0 or beyond the group.
//   release.mv: command from quadrilatero, after the moves of the same vs: the
//               free.vm retires.

module spatz_v2m
  import spatz_pkg::*;
  import rvv_pkg::*; #(
    parameter int unsigned NrFree   = 4,   // free.vm open at the same time
    parameter int unsigned CmdDepth = 2    // commands queued from quadrilatero
  ) (
    input  logic                                  clk_i,
    input  logic                                  rst_ni,

    // Spatz request (free.vm)
    input  spatz_req_t                            spatz_req_i,
    input  logic                                  spatz_req_valid_i,
    output logic                                  spatz_req_ready_o,

    // free.vm done (to the controller: frees scoreboard and running_insn)
    output logic                                  done_valid_o,
    output vsldu_rsp_t                            done_o,

    // VRF read port (through the V2M/VSLDU mux)
    output vrf_addr_t                             vrf_raddr_o,
    output logic                                  vrf_re_o,
    input  vrf_data_t                             vrf_rdata_i,
    input  logic                                  vrf_rvalid_i,
    output spatz_id_t                             vrf_rid_o,

    // V2M channel to quadrilatero
    output mat_vec_pkg::v2m_free_t                v2m_free_o,
    output logic                                  v2m_free_valid_o,
    input  mat_vec_pkg::v2m_cmd_t                 v2m_cmd_i,
    input  logic                                  v2m_cmd_valid_i,
    output logic                                  v2m_cmd_ready_o,
    output mat_vec_pkg::v2m_data_t [N_FU-1:0]     v2m_data_o,
    output logic                   [N_FU-1:0]     v2m_data_valid_o,
    input  logic                   [N_FU-1:0]     v2m_data_ready_i
  );

`include "common_cells/registers.svh"

  localparam int unsigned MaxWords = 8 * NrWordsPerVector;  // VRF words of a vector with LMUL 8
  localparam int unsigned CntWidth = $clog2(MaxWords + 1);
  localparam int unsigned OffW     = mat_vec_pkg::V2M_OFF_W;
  localparam int unsigned IdxWidth = $clog2(NrFree);

  // The channel carries 32 bit per lane: one VRF word = N_FU elements of 32 bit
  if (ELEN != 32)
    $error("[spatz_v2m] ELEN = %0d: V2M supports only ELEN = 32", ELEN);

  //////////////////////////
  //  Open free.vm table  //
  //////////////////////////

  typedef struct packed {
    logic       valid;
    logic [4:0] vs;
    vlen_t      vl;
    vew_e       vsew;
    spatz_id_t  id;
  } free_entry_t;

  free_entry_t [NrFree-1:0] tbl_d, tbl_q;
  `FF(tbl_q, tbl_d, '0)

  logic [NrFree-1:0]   tbl_empty, tbl_hit;
  logic [IdxWidth-1:0] alloc_idx, hit_idx;
  logic                tbl_full, no_hit;

  // Command at the head of the queue
  mat_vec_pkg::v2m_cmd_t cmd;
  logic                  cmd_valid, cmd_pop;

  // alloc: first free entry; hit: entry of the vs of the head command
  for (genvar i = 0; i < NrFree; i++) begin : gen_tbl
    assign tbl_empty[i] = !tbl_q[i].valid;
    assign tbl_hit[i]   =  tbl_q[i].valid && tbl_q[i].vs == cmd.vs;
  end

  lzc #(.WIDTH(NrFree)) i_alloc (.in_i(tbl_empty), .cnt_o(alloc_idx), .empty_o(tbl_full));
  lzc #(.WIDTH(NrFree)) i_hit   (.in_i(tbl_hit  ), .cnt_o(hit_idx  ), .empty_o(no_hit  ));

  /////////////////////
  //  Command queue  //
  /////////////////////

  logic cmd_full, cmd_empty;

  fifo_v3 #(
    .DEPTH (CmdDepth              ),
    .dtype (mat_vec_pkg::v2m_cmd_t)
  ) i_cmd_queue (
    .clk_i     (clk_i                       ),
    .rst_ni    (rst_ni                      ),
    .flush_i   (1'b0                        ),
    .testmode_i(1'b0                        ),
    .full_o    (cmd_full                    ),
    .empty_o   (cmd_empty                   ),
    .usage_o   (/* unused */                ),
    .data_i    (v2m_cmd_i                   ),
    .push_i    (v2m_cmd_valid_i && !cmd_full),
    .data_o    (cmd                         ),
    .pop_i     (cmd_pop                     )
  );
  assign v2m_cmd_ready_o = !cmd_full;
  assign cmd_valid       = !cmd_empty;

  ////////////////////
  //  Lane outputs  //
  ////////////////////

  // The output buffers (2 entries per lane) are the cuts in mat_vec_link, outside Spatz:
  // all the lanes take one entry together
  mat_vec_pkg::v2m_data_t [N_FU-1:0] lane_data;
  logic                              push;
  logic                              all_rdy;

  assign all_rdy          = &v2m_data_ready_i;
  assign v2m_data_o       = lane_data;
  assign v2m_data_valid_o = {N_FU{push}};

  //////////////////////////////
  //  free.vm: accept + token  //
  //////////////////////////////

  logic free_push;   // a free.vm enters the table in this cycle

  assign spatz_req_ready_o = !tbl_full;
  assign free_push = spatz_req_valid_i && spatz_req_i.ex_unit == V2M && spatz_req_ready_o;

  // Token to quadrilatero, one cycle after the free.vm is accepted
  `FF (v2m_free_valid_o, free_push,                       1'b0)
  `FFL(v2m_free_o, '{vs: spatz_req_i.vs2}, free_push, '0)

  ///////////
  //  FSM  //
  ///////////

  typedef enum logic [1:0] {Idle, Push, Close} state_e;
  state_e state_d, state_q;
  `FF(state_q, state_d, Idle)

  // Current move, latched in Idle
  typedef struct packed {
    logic [4:0]          vs;
    vlen_t               vl;
    spatz_id_t           id;
    logic [3:0]          md;
    logic [1:0]          nregs_m1;
    logic [OffW-1:0]     off;
    logic [CntWidth-1:0] nwords;
  } move_t;

  move_t               mv_d, mv_q;
  logic [CntWidth-1:0] w_d, w_q;    // next word of vs to push
  logic [1:0]          c_d, c_q;    // next register of the group to close
  `FF(mv_q, mv_d, '0)
  `FF(w_q,  w_d,  '0)
  `FF(c_q,  c_d,  '0)

  // Entry of the free.vm of the head command, words of its vector (e32: one VRF word =
  // N_FU elements) and skip test: wrong SEW, empty vector, or words beyond the group
  free_entry_t         hit;
  logic [CntWidth-1:0] nwords;
  logic                skip;
  assign hit    = tbl_q[hit_idx];
  assign nwords = CntWidth'((hit.vl + N_FU - 1) >> $clog2(N_FU));
  assign skip   = (hit.vsew != EW_32) || (nwords == '0) ||
                  ((OffW+CntWidth)'(cmd.off) + (OffW+CntWidth)'(nwords) >
                   (OffW+CntWidth)'((cmd.nregs_m1 + 3'd1) << $clog2(N_FU)));

  // Translation of word w: g = off + w -> register md + (g mod nregs), row g / nregs
  logic [OffW+CntWidth-1:0] g;
  logic [1:0]               lg;     // log2(nregs): codes 00/01/11 -> 0/1/2
  assign g  = (OffW+CntWidth)'(mv_q.off) + (OffW+CntWidth)'(w_q);
  assign lg = mv_q.nregs_m1[1] ? 2'd2 : {1'b0, mv_q.nregs_m1[0]};

  always_comb begin : proc_fsm
    // Defaults: nothing changes, nothing is sent
    state_d      = state_q;
    mv_d         = mv_q;
    w_d          = w_q;
    c_d          = c_q;
    tbl_d        = tbl_q;
    cmd_pop      = 1'b0;
    push         = 1'b0;
    lane_data    = '0;
    vrf_re_o     = 1'b0;
    vrf_raddr_o  = vrf_addr_t'(mv_q.vs * NrWordsPerVector + w_q);
    vrf_rid_o    = mv_q.id;
    done_valid_o = 1'b0;
    done_o       = '0;

    // New free.vm: write its entry in the table
    if (free_push)
      tbl_d[alloc_idx] = '{valid: 1'b1, vs: spatz_req_i.vs2, vl: spatz_req_i.vl, vsew: spatz_req_i.vtype.vsew, id: spatz_req_i.id};

    unique case (state_q)
      Idle: begin
        // A command is waiting and its free.vm is in the table
        if (cmd_valid && !no_hit) begin
          cmd_pop = 1'b1;
          if (cmd.rel) begin
            // release.mv: the moves before it are done, the free.vm retires
            done_valid_o         = 1'b1;
            done_o.id            = hit.id;
            tbl_d[hit_idx].valid = 1'b0;
          end else begin
            // move.mv: latch the command and its free.vm entry, reset the counters
            mv_d    = '{vs: hit.vs, vl: hit.vl, id: hit.id, md: cmd.md,
                        nregs_m1: cmd.nregs_m1, off: cmd.off, nwords: nwords};
            w_d     = '0;
            c_d     = '0;
            state_d = skip ? Close : Push;
          end
        end
      end
      Push: begin
        // Read word w of vs when every lane has room for its part
        vrf_re_o = all_rdy;
        if (vrf_re_o && vrf_rvalid_i) begin
          push = 1'b1;
          for (int unsigned l = 0; l < N_FU; l++) begin
            lane_data[l].close = 1'b0;
            lane_data[l].mreg  = mv_q.md + 4'(g & mv_q.nregs_m1);     // md + (g mod nregs)
            lane_data[l].row   = quadrilatero_pkg::row_t'(g >> lg);  // g / nregs
            // element w*N_FU + l of the vector, zero beyond vl
            lane_data[l].data  = (w_q * N_FU + l < mv_q.vl) ? vrf_rdata_i[32*l +: 32] : '0;
          end
          w_d = w_q + 1;
          if (w_q == mv_q.nwords - 1) state_d = Close;
        end
      end

      Close: begin
        // One close entry per register of the group (also for a skipped move)
        if (all_rdy) begin
          push = 1'b1;
          for (int unsigned l = 0; l < N_FU; l++) begin
            lane_data[l].close = 1'b1;
            lane_data[l].mreg  = mv_q.md + 4'(c_q);
          end
          c_d = c_q + 1;
          if (c_q == mv_q.nregs_m1) state_d = Idle;
        end
      end

      default: state_d = Idle;
    endcase
  end

endmodule : spatz_v2m
