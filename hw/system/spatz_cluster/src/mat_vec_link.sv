// Copyright 2026 ETH Zurich and University of Bologna.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Author: Ettore Rayneri
//
// Link between Spatz and quadrilatero: register stages on the matrix/vector
// channels (M2V and V2M).
// It sits in the cluster, outside both units, so that the backend can place
// its flip-flops between the lanes of the two units instead of at their edges.
//   M2V requests:  Spatz -> quadrilatero, NumM2VReqCuts spill registers per lane
//   M2V responses: quadrilatero -> Spatz, NumM2VRspCuts spill registers per lane
//   free.mv:       quadrilatero -> Spatz, NumM2VFreeCuts plain registers (no ready)
//   V2M data:      Spatz -> quadrilatero, NumV2MDataCuts spill registers per lane
//   V2M commands:  quadrilatero -> Spatz (move.mv / release.mv), NumV2MCmdCuts spill registers
//   free.vm:       Spatz -> quadrilatero, NumV2MFreeCuts plain registers (no ready)
// The spill registers cut valid, data and ready and keep one transfer per cycle.
// Neither side registers its end of the channel: with 0 cuts the request or
// response path is combinational from one unit to the other.

module mat_vec_link #(
    parameter int unsigned NrLanes        = 4,
    // M2V
    parameter int unsigned NumM2VReqCuts  = 1,
    parameter int unsigned NumM2VRspCuts  = 2,   // also the response buffer of spatz_m2v: not only for the backend
    parameter int unsigned NumM2VFreeCuts = 1,
    // V2M: no register stage needed by the protocol, only for the backend
    parameter int unsigned NumV2MDataCuts = 1,   // also the output buffer of spatz_v2m: not only for the backend
    parameter int unsigned NumV2MCmdCuts  = 0,
    parameter int unsigned NumV2MFreeCuts = 0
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

    input  mat_vec_pkg::v2m_data_t [NrLanes-1:0]  spz_v2m_data_i,
    input  logic                   [NrLanes-1:0]  spz_v2m_data_valid_i,
    output logic                   [NrLanes-1:0]  spz_v2m_data_ready_o,
    input  mat_vec_pkg::v2m_free_t                spz_v2m_free_i,
    input  logic                                  spz_v2m_free_valid_i,
    output mat_vec_pkg::v2m_cmd_t                 spz_v2m_cmd_o,
    output logic                                  spz_v2m_cmd_valid_o,
    input  logic                                  spz_v2m_cmd_ready_i,

    // Quadrilatero side
    output mat_vec_pkg::m2v_req_t  [NrLanes-1:0]  quad_req_o,
    output logic                   [NrLanes-1:0]  quad_req_valid_o,
    input  logic                   [NrLanes-1:0]  quad_req_ready_i,
    input  mat_vec_pkg::m2v_rsp_t  [NrLanes-1:0]  quad_rsp_i,
    input  logic                   [NrLanes-1:0]  quad_rsp_valid_i,
    output logic                   [NrLanes-1:0]  quad_rsp_ready_o,
    input  mat_vec_pkg::m2v_free_t                quad_free_i,
    input  logic                                  quad_free_valid_i,

    output mat_vec_pkg::v2m_data_t [NrLanes-1:0]  quad_v2m_data_o,
    output logic                   [NrLanes-1:0]  quad_v2m_data_valid_o,
    input  logic                   [NrLanes-1:0]  quad_v2m_data_ready_i,
    output mat_vec_pkg::v2m_free_t                quad_v2m_free_o,
    output logic                                  quad_v2m_free_valid_o,
    input  mat_vec_pkg::v2m_cmd_t                 quad_v2m_cmd_i,
    input  logic                                  quad_v2m_cmd_valid_i,
    output logic                                  quad_v2m_cmd_ready_o
  );

`include "common_cells/registers.svh"

  /////////////
  //  Lanes  //
  /////////////

  for (genvar l = 0; l < NrLanes; l++) begin : gen_lane

    // Requests: stage 0 = Spatz, stage NumM2VReqCuts = quadrilatero
    mat_vec_pkg::m2v_req_t [NumM2VReqCuts:0] req;
    logic                  [NumM2VReqCuts:0] req_valid, req_ready;

    assign req      [0]  = spz_req_i      [l];
    assign req_valid[0]  = spz_req_valid_i[l];
    assign spz_req_ready_o[l] = req_ready [0];

    for (genvar c = 0; c < NumM2VReqCuts; c++) begin : gen_req_cut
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

    assign quad_req_o      [l]          = req      [NumM2VReqCuts];
    assign quad_req_valid_o[l]          = req_valid[NumM2VReqCuts];
    assign req_ready       [NumM2VReqCuts] = quad_req_ready_i[l];

    // Responses: stage 0 = quadrilatero, stage NumM2VRspCuts = Spatz
    mat_vec_pkg::m2v_rsp_t [NumM2VRspCuts:0] rsp;
    logic                  [NumM2VRspCuts:0] rsp_valid, rsp_ready;

    assign rsp      [0]  = quad_rsp_i      [l];
    assign rsp_valid[0]  = quad_rsp_valid_i[l];
    assign quad_rsp_ready_o[l] = rsp_ready [0];

    for (genvar c = 0; c < NumM2VRspCuts; c++) begin : gen_rsp_cut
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

    assign spz_rsp_o      [l]          = rsp      [NumM2VRspCuts];
    assign spz_rsp_valid_o[l]          = rsp_valid[NumM2VRspCuts];
    assign rsp_ready      [NumM2VRspCuts] = spz_rsp_ready_i[l];
  end

  ///////////////
  //  free.mv  //
  ///////////////

  // No backpressure: Spatz always accepts the token, a plain pipeline is enough
  mat_vec_pkg::m2v_free_t [NumM2VFreeCuts:0] free;
  logic                   [NumM2VFreeCuts:0] free_valid;

  assign free      [0] = quad_free_i;
  assign free_valid[0] = quad_free_valid_i;

  for (genvar c = 0; c < NumM2VFreeCuts; c++) begin : gen_free_cut
    `FF (free_valid[c+1], free_valid[c],                 1'b0)
    `FFL(free      [c+1], free      [c], free_valid[c],  '0  )
  end

  assign spz_free_o       = free      [NumM2VFreeCuts];
  assign spz_free_valid_o = free_valid[NumM2VFreeCuts];


  /////////////////
  //  V2M lanes  //
  /////////////////

  for (genvar l = 0; l < NrLanes; l++) begin : gen_v2m_lane
    // Data: stage 0 = Spatz, stage NumV2MDataCuts = quadrilatero
    mat_vec_pkg::v2m_data_t [NumV2MDataCuts:0] data;
    logic                   [NumV2MDataCuts:0] data_valid, data_ready;

    assign data      [0]           = spz_v2m_data_i      [l];
    assign data_valid[0]           = spz_v2m_data_valid_i[l];
    assign spz_v2m_data_ready_o[l] = data_ready[0];

    for (genvar c = 0; c < NumV2MDataCuts; c++) begin : gen_data_cut
      spill_register #(
        .T (mat_vec_pkg::v2m_data_t)
      ) i_data_spill (
        .clk_i   (clk_i          ),
        .rst_ni  (rst_ni         ),
        .valid_i (data_valid[c]  ),
        .ready_o (data_ready[c]  ),
        .data_i  (data      [c]  ),
        .valid_o (data_valid[c+1]),
        .ready_i (data_ready[c+1]),
        .data_o  (data      [c+1])
      );
    end

    assign quad_v2m_data_o      [l]              = data      [NumV2MDataCuts];
    assign quad_v2m_data_valid_o[l]              = data_valid[NumV2MDataCuts];
    assign data_ready           [NumV2MDataCuts] = quad_v2m_data_ready_i[l];
  end

  ////////////////////////////////
  //  V2M move.mv / release.mv  //
  ////////////////////////////////

  // Commands: stage 0 = quadrilatero, stage NumV2MCmdCuts = Spatz
  mat_vec_pkg::v2m_cmd_t [NumV2MCmdCuts:0] cmd;
  logic                  [NumV2MCmdCuts:0] cmd_valid, cmd_ready;

  assign cmd      [0]         = quad_v2m_cmd_i;
  assign cmd_valid[0]         = quad_v2m_cmd_valid_i;
  assign quad_v2m_cmd_ready_o = cmd_ready[0];

  for (genvar c = 0; c < NumV2MCmdCuts; c++) begin : gen_v2m_cmd_cut
    spill_register #(
      .T (mat_vec_pkg::v2m_cmd_t)
    ) i_cmd_spill (
      .clk_i   (clk_i         ),
      .rst_ni  (rst_ni        ),
      .valid_i (cmd_valid[c]  ),
      .ready_o (cmd_ready[c]  ),
      .data_i  (cmd      [c]  ),
      .valid_o (cmd_valid[c+1]),
      .ready_i (cmd_ready[c+1]),
      .data_o  (cmd      [c+1])
    );
  end

  assign spz_v2m_cmd_o            = cmd      [NumV2MCmdCuts];
  assign spz_v2m_cmd_valid_o      = cmd_valid[NumV2MCmdCuts];
  assign cmd_ready[NumV2MCmdCuts] = spz_v2m_cmd_ready_i;

  ///////////////
  //  free.vm  //
  ///////////////

  // No backpressure: quadrilatero always accepts the token, a plain pipeline is enough
  mat_vec_pkg::v2m_free_t [NumV2MFreeCuts:0] vfree;
  logic                   [NumV2MFreeCuts:0] vfree_valid;

  assign vfree      [0] = spz_v2m_free_i;
  assign vfree_valid[0] = spz_v2m_free_valid_i;

  for (genvar c = 0; c < NumV2MFreeCuts; c++) begin : gen_v2m_free_cut
    `FF (vfree_valid[c+1], vfree_valid[c],                 1'b0)
    `FFL(vfree      [c+1], vfree      [c], vfree_valid[c], '0  )
  end

  assign quad_v2m_free_o       = vfree      [NumV2MFreeCuts];
  assign quad_v2m_free_valid_o = vfree_valid[NumV2MFreeCuts];

endmodule : mat_vec_link
