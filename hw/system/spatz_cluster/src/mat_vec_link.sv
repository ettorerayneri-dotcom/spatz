// Copyright 2026 ETH Zurich and University of Bologna.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Author: Ettore Rayneri
//
// Link between Spatz and quadrilatero: register stages on the matrix/vector
// channels (for now only M2V).
// It sits in the cluster, outside both units, so that the backend can place
// its flip-flops between the lanes of the two units instead of at their edges.
//   requests:  Spatz -> quadrilatero, NumReqCuts spill registers per lane
//   responses: quadrilatero -> Spatz, NumRspCuts spill registers per lane
//   free.mv:   quadrilatero -> Spatz, NumFreeCuts plain registers (no ready)
// The spill registers cut valid, data and ready and keep one transfer per cycle.
// Neither side registers its end of the channel: with 0 cuts the request or
// response path is combinational from one unit to the other.

module mat_vec_link #(
    parameter int unsigned NrLanes     = 4,
    parameter int unsigned NumReqCuts  = 1,
    parameter int unsigned NumRspCuts  = 2,
    parameter int unsigned NumFreeCuts = 1
  ) (
    input  logic                              clk_i,
    input  logic                              rst_ni,

    // Spatz side
    input  mat_vec_pkg::m2v_req_t  [NrLanes-1:0]  spz_req_i,
    input  logic                   [NrLanes-1:0]  spz_req_valid_i,
    output logic                   [NrLanes-1:0]  spz_req_ready_o,
    output mat_vec_pkg::m2v_rsp_t  [NrLanes-1:0]  spz_rsp_o,
    output logic                   [NrLanes-1:0]  spz_rsp_valid_o,
    input  logic                   [NrLanes-1:0]  spz_rsp_ready_i,
    output mat_vec_pkg::m2v_free_t                spz_free_o,
    output logic                                  spz_free_valid_o,

    // Quadrilatero side
    output mat_vec_pkg::m2v_req_t  [NrLanes-1:0]  quad_req_o,
    output logic                   [NrLanes-1:0]  quad_req_valid_o,
    input  logic                   [NrLanes-1:0]  quad_req_ready_i,
    input  mat_vec_pkg::m2v_rsp_t  [NrLanes-1:0]  quad_rsp_i,
    input  logic                   [NrLanes-1:0]  quad_rsp_valid_i,
    output logic                   [NrLanes-1:0]  quad_rsp_ready_o,
    input  mat_vec_pkg::m2v_free_t                quad_free_i,
    input  logic                                  quad_free_valid_i
  );

`include "common_cells/registers.svh"

  /////////////
  //  Lanes  //
  /////////////

  for (genvar l = 0; l < NrLanes; l++) begin : gen_lane

    // Requests: stage 0 = Spatz, stage NumReqCuts = quadrilatero
    mat_vec_pkg::m2v_req_t [NumReqCuts:0] req;
    logic                  [NumReqCuts:0] req_valid, req_ready;

    assign req      [0]  = spz_req_i      [l];
    assign req_valid[0]  = spz_req_valid_i[l];
    assign spz_req_ready_o[l] = req_ready [0];

    for (genvar c = 0; c < NumReqCuts; c++) begin : gen_req_cut
      spill_register #(
        .T (mat_vec_pkg::m2v_req_t)
      ) i_req_spill (
        .clk_i   (clk_i         ),
        .rst_ni  (rst_ni        ),
        .valid_i (req_valid[c]  ),
        .ready_o (req_ready[c]  ),
        .data_i  (req      [c]  ),
        .valid_o (req_valid[c+1]),
        .ready_i (req_ready[c+1]),
        .data_o  (req      [c+1])
      );
    end

    assign quad_req_o      [l]          = req      [NumReqCuts];
    assign quad_req_valid_o[l]          = req_valid[NumReqCuts];
    assign req_ready       [NumReqCuts] = quad_req_ready_i[l];

    // Responses: stage 0 = quadrilatero, stage NumRspCuts = Spatz
    mat_vec_pkg::m2v_rsp_t [NumRspCuts:0] rsp;
    logic                  [NumRspCuts:0] rsp_valid, rsp_ready;

    assign rsp      [0]  = quad_rsp_i      [l];
    assign rsp_valid[0]  = quad_rsp_valid_i[l];
    assign quad_rsp_ready_o[l] = rsp_ready [0];

    for (genvar c = 0; c < NumRspCuts; c++) begin : gen_rsp_cut
      spill_register #(
        .T (mat_vec_pkg::m2v_rsp_t)
      ) i_rsp_spill (
        .clk_i   (clk_i         ),
        .rst_ni  (rst_ni        ),
        .valid_i (rsp_valid[c]  ),
        .ready_o (rsp_ready[c]  ),
        .data_i  (rsp      [c]  ),
        .valid_o (rsp_valid[c+1]),
        .ready_i (rsp_ready[c+1]),
        .data_o  (rsp      [c+1])
      );
    end

    assign spz_rsp_o      [l]          = rsp      [NumRspCuts];
    assign spz_rsp_valid_o[l]          = rsp_valid[NumRspCuts];
    assign rsp_ready      [NumRspCuts] = spz_rsp_ready_i[l];
  end

  ///////////////
  //  free.mv  //
  ///////////////

  // No backpressure: Spatz always accepts the token, a plain pipeline is enough
  mat_vec_pkg::m2v_free_t [NumFreeCuts:0] free;
  logic                   [NumFreeCuts:0] free_valid;

  assign free      [0] = quad_free_i;
  assign free_valid[0] = quad_free_valid_i;

  for (genvar c = 0; c < NumFreeCuts; c++) begin : gen_free_cut
    `FF (free_valid[c+1], free_valid[c],                 1'b0)
    `FFL(free      [c+1], free      [c], free_valid[c],  '0  )
  end

  assign spz_free_o       = free      [NumFreeCuts];
  assign spz_free_valid_o = free_valid[NumFreeCuts];

endmodule : mat_vec_link
