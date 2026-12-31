// Copyright 2023 ETH Zurich and University of Bologna.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Author: Matheus Cavalcante, ETH Zurich
//
// The controller contains all of the CSR registers, the instruction decoder,
// the operation issuer, the register scoreboard, and the result write back to
// the main core.

module spatz_controller
  import spatz_pkg::*;
  import rvv_pkg::*;
`ifdef VENTAGLIO
  import vtl_pkg::*;
`endif
  import fpnew_pkg::roundmode_e;
  import fpnew_pkg::fmt_mode_t;
  #(
    parameter int  unsigned NrVregfilePorts   = 1,
    parameter int  unsigned NrWritePorts      = 1,
    parameter bit           RegisterRsp       = 0,
    parameter type          spatz_issue_req_t = logic,
    parameter type          spatz_issue_rsp_t = logic,
    parameter type          spatz_rsp_t       = logic,
    // implicit setting
    parameter int  unsigned NrReadPorts      = NrVregfilePorts - NrWritePorts
  ) (
    input  logic                                   clk_i,
    input  logic                                   rst_ni,
    // Snitch Issue
    input  logic                                   issue_valid_i,
    output logic                                   issue_ready_o,
    input  spatz_issue_req_t                       issue_req_i,
    output spatz_issue_rsp_t                       issue_rsp_o,
    output logic                                   rsp_valid_o,
    input  logic                                   rsp_ready_i,
    output spatz_rsp_t                             rsp_o,
    // FPU untimed sidechannel
    input  roundmode_e                             fpu_rnd_mode_i,
    input  fmt_mode_t                              fpu_fmt_mode_i,
    // Spatz request
    output logic                                   spatz_req_valid_o,
    output spatz_req_t                             spatz_req_o,
    // VFU
    input  logic                                   vfu_req_ready_i,
    input  logic                                   vfu_rsp_valid_i,
    output logic                                   vfu_rsp_ready_o,
    input  vfu_rsp_t                               vfu_rsp_i,
    // VLSU
    input  logic                                   vlsu_req_ready_i,
    input  logic                                   vlsu_rsp_valid_i,
    input  vlsu_rsp_t                              vlsu_rsp_i,
    // VSLDU
    input  logic                                   vsldu_req_ready_i,
    input  logic                                   vsldu_rsp_valid_i,
    input  vsldu_rsp_t                             vsldu_rsp_i,
    // M2V
    input  logic                                   m2v_req_ready_i,
    input  logic                                   m2v_rsp_valid_i,
    input  vsldu_rsp_t                             m2v_rsp_i,
    input  logic                                   m2v_free_valid_i,
    input  mat_vec_pkg::m2v_free_t                 m2v_free_i,
    // V2M
    input  logic                                   v2m_req_ready_i,
    input  logic                                   v2m_rsp_valid_i,
    input  vsldu_rsp_t                             v2m_rsp_i,
`ifdef VENTAGLIO
    // VTL (Ventaglio) — separate control path so VTL and VSLDU can share
    // the same physical VRF master port while keeping admit/retire
    // handshakes distinct. `vtl_rsp_*` only fires for vventclr; vfx ops
    // (ex_unit=VFU, op_vtl.use_vtl=1) retire via vfu_rsp.
    input  logic                                   vtl_req_ready_i,
    input  logic                                   vtl_rsp_valid_i,
    input  vsldu_rsp_t                             vtl_rsp_i,
`endif
    // VRF Scoreboard
    input  logic             [NrVregfilePorts-1:0]              sb_enable_i,
    input  logic             [NrWritePorts-1:0]                 sb_wrote_result_i,
    output logic             [NrVregfilePorts-1:0]              sb_enable_o,
    input  spatz_id_t        [NrVregfilePorts-1:0]              sb_id_i
`ifdef VENTAGLIO
    ,
    output logic             [NrVregfilePorts-NrWritePorts-1:0] sb_vtl_redirect_read_o,
    output logic             [NrWritePorts-1:0]                 sb_vtl_redirect_write_o,
    // Per-vreg "writer in flight" — combinational from write_table_q.valid
    // (which is cleared on retire). Exposed so the Ventaglio prefetch can
    // safely fire as soon as the next op's index vreg has no pending write.
    output logic             [NRVREG-1:0]                       vreg_write_pending_o
`endif
  );

// Include FF
`include "common_cells/registers.svh"

  /////////////
  // Signals //
  /////////////

  // Spatz request
  spatz_req_t spatz_req;
  logic       spatz_req_valid;
  logic       spatz_req_illegal;
`ifdef VENTAGLIO
  logic       spatz_req_vtl_illegal;
`endif

  //////////
  // CSRs //
  //////////
  typedef logic [NRVREG-1:0] vid_t;

  // CSR registers
  vlen_t   vstart_d,  vstart_q;
  vlen_t   vl_d,      vl_q;
  vtype_t  vtype_d,   vtype_q;
`ifdef VENTAGLIO
  logic    vtl_en_d,  vtl_en_q;     // VTL extension enable (1: VTL enabled; 0: VTL disabled)
  vid_t    VTLVreg_d, VTLVreg_q;    // Bit mask for register mapping in VTL (1: Vreg mapped to VTL)
  sp_cfg_t VTL_cfg_d, VTL_cfg_q;    // Formats
`endif

  `FF(vstart_q,  vstart_d,  '0)
  `FF(vl_q,      vl_d,      '0)
  `FF(vtype_q,   vtype_d,   '{vill: 1'b1, vsew: EW_8, vlmul: LMUL_1, default: '0})
`ifdef VENTAGLIO
  `FF(vtl_en_q,  vtl_en_d, 1'b0)     // VTL extension enable
  `FF(VTLVreg_q, VTLVreg_d, '0)     // VTL register setting
  `FF(VTL_cfg_q, VTL_cfg_d, '0)
`endif


  always_comb begin : proc_vcsr
    automatic logic [$clog2(MAXVL):0] vlmax = 0;

    vstart_d   = vstart_q;
    vl_d       = vl_q;
    vtype_d    = vtype_q;
`ifdef VENTAGLIO
    vtl_en_d   = vtl_en_q;   // VTL extension enable
    VTLVreg_d  = VTLVreg_q;
    VTL_cfg_d  = VTL_cfg_q;
`endif

    if (spatz_req_valid) begin
      // Reset vstart to zero if we have a new non CSR operation
      if (spatz_req.op_cfg.reset_vstart)
        vstart_d = '0;

      // Set new vstart if we have a VCSR instruction
      // that accesses the vstart register.
      if (spatz_req.op == VCSR) begin
        if (spatz_req.op_cfg.write_vstart) begin
          vstart_d = vlen_t'(spatz_req.rs1);
        end else if (spatz_req.op_cfg.set_vstart) begin
          vstart_d = vstart_q | vlen_t'(spatz_req.rs1);
        end else if (spatz_req.op_cfg.clear_vstart) begin
          vstart_d = vstart_q & ~vlen_t'(spatz_req.rs1);
`ifdef VENTAGLIO
        end else if (spatz_req.op_cfg.vtl_redirect) begin // For the VTL extensions
          if (vtl_en_q && (VTLVreg_q == vid_t'(spatz_req.rs1))) begin
            vtl_en_d            = 1'b0;                   // Disable if the same register is written again
            VTLVreg_d           =   '0;
          end else begin
            vtl_en_d  = 1'b1;
            VTLVreg_d = vid_t'(spatz_req.rs1);            // Set which registers are mapped to VTL
          end
        end else if (spatz_req.op_cfg.set_vtl_index_width) begin
          VTL_cfg_d.sp_cfg_index_width = sp_idxw_e'(spatz_req.rs1);
        end else if (spatz_req.op_cfg.set_vtl_blk_size) begin
          VTL_cfg_d.sp_cfg_blk_size    = sp_blk_e'(spatz_req.rs1);
        end else if (spatz_req.op_cfg.set_vtl_ratio) begin
          VTL_cfg_d.sp_cfg_ratio       = sp_ratio_e'(spatz_req.rs1);
`endif
        end
      end // spatz_req.op == VCSR

      // Change vtype and vl if we have a config instruction
      if (spatz_req.op == VCFG) begin
        // Check if vtype is valid
        if ((spatz_req.vtype.vsew > MAXEW) || (spatz_req.vtype.vlmul inside {LMUL_RES, LMUL_F8}) || (signed'(spatz_req.vtype.vlmul) + signed'($clog2(ELEN)) < signed'(spatz_req.vtype.vsew))) begin
          // Invalid
          vtype_d = '{vill: 1'b1, vsew: EW_8, vlmul: LMUL_1, default: '0};
          vl_d    = '0;
        end else begin
          // Valid

          // Set new vtype
          vtype_d = spatz_req.vtype;
          if (!spatz_req.op_cfg.keep_vl) begin
            // Normal stripmining mode or set to MAXVL
            vlmax = VLENB >> spatz_req.vtype.vsew;

            unique case (spatz_req.vtype.vlmul)
              LMUL_F2: vlmax >>= 1;
              LMUL_F4: vlmax >>= 2;
              LMUL_1 : vlmax <<= 0;
              LMUL_2 : vlmax <<= 1;
              LMUL_4 : vlmax <<= 2;
              LMUL_8 : vlmax <<= 3;
              default: vlmax = vlmax;
            endcase

            vl_d = (int'(vlmax) < spatz_req.rs1) ? vlmax : spatz_req.rs1;
          end else begin
            // Keep vl mode

            // If new vtype changes ration, mark as illegal
            if (($signed(spatz_req.vtype.vsew) - $signed(vtype_q.vsew)) != ($signed(spatz_req.vtype.vlmul) - $signed(vtype_q.vlmul))) begin
              vtype_d = '{vill: 1'b1, vsew: EW_8, vlmul: LMUL_1, default: '0};
              vl_d    = '0;
            end
          end
        end
      end // spatz_req.op == VCFG
    end // spatz_req_valid
  end

  //////////////
  // Decoding //
  //////////////

  // Decoder req
  decoder_req_t decoder_req;
  logic         decoder_req_valid;
  // Decoder rsp
  decoder_rsp_t decoder_rsp;
  logic         decoder_rsp_valid;

  spatz_decoder i_decoder (
    .clk_i              (clk_i            ),
    .rst_ni             (rst_ni           ),
    // Request
    .decoder_req_i      (decoder_req      ),
    .decoder_req_valid_i(decoder_req_valid),
    // Response
    .decoder_rsp_o      (decoder_rsp      ),
    .decoder_rsp_valid_o(decoder_rsp_valid),
    // FPU untimed sidechannel
    .fpu_rnd_mode_i     (fpu_rnd_mode_i   ),
    .fpu_fmt_mode_i     (fpu_fmt_mode_i   )
  );

  // Decode new instruction if new request arrives
  always_comb begin : proc_decode
    decoder_req       = '0;
    decoder_req_valid = 1'b0;

    // Decode new instruction if one is received and spatz is ready
    if (issue_valid_i && issue_ready_o) begin
      decoder_req.instr = issue_req_i.data_op;
      decoder_req.rs1   = issue_req_i.data_arga;
      decoder_req.rs2   = issue_req_i.data_argb;
      decoder_req.rsd   = issue_req_i.data_argc;
      decoder_req.rd    = issue_req_i.id;
      decoder_req.vtype = vtype_q;
      decoder_req_valid = 1'b1;
    end
  end // proc_decode

  ////////////////////
  // Request Buffer //
  ////////////////////

  // Spatz request
  spatz_req_t buffer_spatz_req;
  // Buffer state signals
  logic       req_buffer_ready, req_buffer_valid, req_buffer_pop;

  // One element wide instruction buffer
  fall_through_register #(
    .T(spatz_req_t)
  ) i_req_buffer (
    .clk_i     (clk_i                ),
    .rst_ni    (rst_ni               ),
    .clr_i     (1'b0                 ),
    .testmode_i(1'b0                 ),
    .ready_o   (req_buffer_ready     ),
    .valid_o   (req_buffer_valid     ),
    .data_i    (decoder_rsp.spatz_req),
    .valid_i   (decoder_rsp_valid    ),
    .data_o    (buffer_spatz_req     ),
    .ready_i   (req_buffer_pop       )
  );

  ////////////////
  // Scoreboard //
  ////////////////

  // Which instruction is reading and writing to each vector register? An access to a group of
  // registers (LMUL > 1, or the double-width operand of a widening / narrowing instruction)
  // takes an entry in every register of the group: an access to a single register of the group
  // then sees the dependency (with an entry in the base register only, an LMUL 1 access to v9
  // did not see an LMUL 2 writer of v8..v9).
  typedef struct packed {
    spatz_id_t id;
    logic valid;
  } [NRVREG-1:0] table_t;
  table_t read_table_d, read_table_q, write_table_d, write_table_q;

  `FF(read_table_q, read_table_d, '{default: '0})
  `FF(write_table_q, write_table_d, '{default: '0})

  // Shape of the register groups of each instruction in flight. All the groups of an instruction
  // have the same length. Written at issue, meaningful as long as the tables hold the id.
  typedef struct packed {
    vreg_t      vd;
    vreg_t      vsa, vsb;  // vs2 and vs1; the one that is not used repeats another of the three
    logic [2:0] len;       // registers per group, minus 1
    logic       v0_mask;   // v0 read as a mask, one register whatever len
`ifdef VENTAGLIO
    logic       use_idx;   // index register of vfxmacc.vrf, one register whatever len
    vreg_t      idx;
`endif
  } group_t;
  group_t [NrParallelInstructions-1:0] group_q, group_d;
  `FF(group_q, group_d, '0)

  // Two groups of the same length that overlap without being the same group
  function automatic logic misaligned(vreg_t a, vreg_t b, logic [2:0] len);
    logic [$bits(vreg_t):0] diff;
    diff = (a > b) ? a - b : b - a;
    return (diff != '0) && (diff <= len);
  endfunction

  // Port scoreboard. Keeps track of the dependencies of this instruction with other instructions
  typedef struct packed {
    logic [NrParallelInstructions-1:0] deps;
    // Dependencies through groups of a different shape (base or length): no chaining on them.
    // Chaining lets the reader follow the writer element by element, which is right only if both
    // walk the same registers in the same order; otherwise the reader waits for the writer to end.
    // Written as a whole at issue, it only counts where deps is set.
    logic [NrParallelInstructions-1:0] strict;
    logic prevent_chaining; // Prevent chaining with some "risky" instructions
  } scoreboard_metadata_t;

  scoreboard_metadata_t [NrParallelInstructions-1:0] scoreboard_q, scoreboard_d;
  `FF(scoreboard_q, scoreboard_d, '0)

`ifdef VENTAGLIO
  ///////////////
  // VTL Table //
  ///////////////

  // To track if the indices used for scatter/gather is already in the VTL buffer
  typedef struct packed {
    logic                          use_vtl;
    logic   [NrWritePorts-1:0]       write;
    logic   [NrReadPorts-1:0]         read;
  } vtl_table_t;
  vtl_table_t [NrParallelInstructions-1:0] vtl_table_d, vtl_table_q;
  `FF(vtl_table_q, vtl_table_d, '{default: '0})

  // For better wiring
  logic [NrParallelInstructions-1:0][NrVregfilePorts-1:0] vtl_table_wr;
  always_comb begin
    for (int id = 0; id < NrParallelInstructions; id++) begin
      vtl_table_wr[id] = {vtl_table_q[id].write, vtl_table_q[id].read};
    end
  end
`endif


  // Did the instruction write to the VRF in the previous cycle?
`ifdef DOUBLE_BW
  logic [NumVLSUInterfaces-1:0] [NrParallelInstructions-1:0] wrote_result_q, wrote_result_d;

  // Following counters are used only by DOUBLE_BW for tracking
  logic [NumVLSUInterfaces-1:0] [NrParallelInstructions-1:0] done_result_q, done_result_d;

  // Counter to track the vlen completed for each instruction
  vlen_t [NrParallelInstructions-1:0] vl_cnt_d, vl_cnt_q, vl_max_d, vl_max_q;

  // Is this instruction a narrowing instruction?
  logic [NrParallelInstructions-1:0] narrow_q, narrow_d;

  `FF(done_result_q, done_result_d, '0)
  `FF(vl_cnt_q, vl_cnt_d, '0)
  `FF(vl_max_q, vl_max_d, '0)
  `FF(narrow_q, narrow_d, '0)
`else
  logic [NrParallelInstructions-1:0] wrote_result_q, wrote_result_d;
`endif

  `FF(wrote_result_q, wrote_result_d, '0)

  // Is this instruction a narrowing or widening instruction?
  logic [NrParallelInstructions-1:0] narrow_wide_q, narrow_wide_d;
  `FF(narrow_wide_q, narrow_wide_d, '0)

  // Did this narrowing instruction write to the VRF in the previous cycle?
  logic [NrParallelInstructions-1:0] wrote_result_narrowing_q, wrote_result_narrowing_d;
  `FF(wrote_result_narrowing_q, wrote_result_narrowing_d, '0)

  // M2V: ids of the move.vm in flight. Their words arrive at the pace of quadrilatero,
  // so their readers chain word by word (wrote_result pulse), never on done_result.
  logic [NrParallelInstructions-1:0] m2v_insn_d, m2v_insn_q;
  `FF(m2v_insn_q, m2v_insn_d, '0)

  always_comb begin : scoreboard
    // Length of the register groups of the instruction being issued
    int unsigned sb_ew, sb_bytes, sb_span;
    logic [2:0]  sb_len;
    // Its groups, one bit per register, and the instructions in flight that it meets there
    logic [NRVREG-1:0] sb_ones, sb_vs2, sb_vs1, sb_vd;
    logic [NrParallelInstructions-1:0] raw_vs2, raw_vs1, raw_v0, waw_vd, war_vd;

    // Maintain stated
    read_table_d             = read_table_q;
    write_table_d            = write_table_q;
    group_d                  = group_q;
    scoreboard_d             = scoreboard_q;
    narrow_wide_d            = narrow_wide_q;
    wrote_result_narrowing_d = wrote_result_narrowing_q;
    m2v_insn_d               = m2v_insn_q;
`ifdef VENTAGLIO
    vtl_table_d              = vtl_table_q;
    sb_vtl_redirect_read_o    = '0;
    sb_vtl_redirect_write_o   = '0;
`endif


    // Nobody wrote to the VRF yet
    wrote_result_d = '0;
    sb_enable_o    = '0;
    {sb_ew, sb_bytes, sb_span, sb_len}          = '0;
    {sb_ones, sb_vs2, sb_vs1, sb_vd}            = '0;
    {raw_vs2, raw_vs1, raw_v0, waw_vd, war_vd}  = '0;

`ifdef DOUBLE_BW
    done_result_d        = done_result_q;
    narrow_d             = narrow_q;
    vl_cnt_d             = vl_cnt_q;
    vl_max_d             = vl_max_q;
`endif

    for (int unsigned port = 0; port < NrVregfilePorts; port++) begin
`ifdef DOUBLE_BW
      // Calculate the load-store interface id to use here for chaining
      automatic logic intID;

      // For vlsu ports use the write status of the corresponding interface
      if (port inside {SB_VLSU_VS2_RD0, SB_VLSU_VD_RD0, SB_VLSU_VD_WD0}) begin
        intID = 0;
      end else if (port inside {SB_VLSU_VS2_RD1, SB_VLSU_VD_RD1, SB_VLSU_VD_WD1}) begin
        intID = 1;
      // For non vlsu ports, use the vector length to find the interface id for write status checks
      end else begin
        intID = (vl_cnt_q[sb_id_i[port]] < vl_max_d[sb_id_i[port]]) ? 0 : 1;
      end

      // Enable the VRF port if the dependant instructions wrote in the previous cycle
      sb_enable_o[port] = sb_enable_i[port] && &(~scoreboard_q[sb_id_i[port]].deps | ((wrote_result_q[intID] | done_result_q[intID]) & ~scoreboard_q[sb_id_i[port]].strict)) && (!(|scoreboard_q[sb_id_i[port]].deps) || !scoreboard_q[sb_id_i[port]].prevent_chaining);
`else
      // Enable the VRF port if the dependant instructions wrote in the previous cycle
      // sb_enable_o[port] - scoreboard check if you can use this vrf port
      // sb_enable_i[port] - some unit want to use this vrf port
      // sb_id_i[port] - the instruction ID that is using this port
      // &(~scoreboard_q[sb_id_i[port]].deps | wrote_result_q) - we either do not care about the other instructions, or they have wrote to vrf
      //                                                         in words: All dependencies must have written their results in the previous cycle
      sb_enable_o[port] = sb_enable_i[port] && &(~scoreboard_q[sb_id_i[port]].deps | (wrote_result_q & ~scoreboard_q[sb_id_i[port]].strict)) && (!(|scoreboard_q[sb_id_i[port]].deps) || !scoreboard_q[sb_id_i[port]].prevent_chaining);
`endif

`ifdef VENTAGLIO
      if (sb_enable_o[port] && vtl_en_q) begin : proc_vtl_rw_o
        if (port < NrReadPorts) begin // read
          if (vtl_table_q[sb_id_i[port]].read[port]) begin
            sb_vtl_redirect_read_o[port] = 1'b1;
          end else begin
            sb_vtl_redirect_read_o[port] = 1'b0;
          end
        end else begin // write
          if (vtl_table_q[sb_id_i[port]].write[port - NrReadPorts]) begin
            sb_vtl_redirect_write_o[port - NrReadPorts] = 1'b1;
          end else begin
            sb_vtl_redirect_write_o[port - NrReadPorts] = 1'b0;
          end
        end
      end // proc_vtl_rw_o
`endif
    end

`ifdef DOUBLE_BW
    // Store the decisions
    for (int unsigned port = 0; port < NrVregfilePorts; port++) begin
      automatic int unsigned port_idx = port - SB_VFU_VD_WD;
      if (sb_enable_o[port]) begin
        // VFU and VSLDU: intID derived from vl_cnt progress, vl_cnt updated every successful write
        if (port inside {SB_VFU_VD_WD, SB_VSLDU_VD_WD}) begin
          automatic logic  intID  = (vl_cnt_q[sb_id_i[port]] < vl_max_d[sb_id_i[port]]) ? 0 : 1;
          automatic int VRFWriteSize = narrow_q[sb_id_i[port]] ? VRFWordBWidth >> 1 : VRFWordBWidth;

          // Update vl_cnt if actually written into the VRF
          if (sb_wrote_result_i[port_idx])
            vl_cnt_d[sb_id_i[port]] += VRFWriteSize;

          wrote_result_narrowing_d[sb_id_i[port]] = sb_wrote_result_i[port_idx] ^ narrow_wide_q[sb_id_i[port]];
          if (port == SB_VSLDU_VD_WD && m2v_insn_q[sb_id_i[port]]) begin
            // move.vm: single-port word-by-word chaining regardless of reader's intID lag
            wrote_result_d[0][sb_id_i[port]] = sb_wrote_result_i[port_idx];
            wrote_result_d[1][sb_id_i[port]] = sb_wrote_result_i[port_idx];
          end else begin
            wrote_result_d[intID][sb_id_i[port]] = sb_wrote_result_i[port_idx] && (!narrow_wide_q[sb_id_i[port]] || wrote_result_narrowing_q[sb_id_i[port]]);
            if (vl_cnt_q[sb_id_i[port]] >= (vl_max_d[sb_id_i[port]] * (intID + 1) - VRFWriteSize))
              done_result_d[intID][sb_id_i[port]] = wrote_result_d[intID][sb_id_i[port]];
          end
        end
        // VLSU: intID is fixed per interface (0 for WD0, 1 for WD1)
        if (port inside {SB_VLSU_VD_WD0, SB_VLSU_VD_WD1}) begin
          automatic int unsigned intID  = port - SB_VLSU_VD_WD0;
          wrote_result_narrowing_d[sb_id_i[port]] = sb_wrote_result_i[port_idx] ^ narrow_wide_q[sb_id_i[port]];
          wrote_result_d[intID][sb_id_i[port]]    = sb_wrote_result_i[port_idx] && (!narrow_wide_q[sb_id_i[port]] || wrote_result_narrowing_q[sb_id_i[port]]);
        end
      end
    end
`else
    // Store the decisions for all write-destination ports: VFU, VLSU, VSLDU
    for (int unsigned port = 0; port < NrVregfilePorts; port++) begin
      if (sb_enable_o[port] && (port inside {SB_VFU_VD_WD, SB_VLSU_VD_WD, SB_VSLDU_VD_WD})) begin
        automatic int unsigned port_idx = port - SB_VFU_VD_WD;
        wrote_result_narrowing_d[sb_id_i[port]] = sb_wrote_result_i[port_idx] ^ narrow_wide_q[sb_id_i[port]];
        wrote_result_d[sb_id_i[port]]           = sb_wrote_result_i[port_idx] && (!narrow_wide_q[sb_id_i[port]] || wrote_result_narrowing_q[sb_id_i[port]]);
      end
    end
`endif

    // A unit has finished its VRF access. Reset the scoreboard. For each instruction, check
    // if a dependency existed. If so, invalidate it.
    if (vfu_rsp_valid_i) begin
      for (int unsigned vreg = 0; vreg < NRVREG; vreg++) begin
        if (read_table_q[vreg].id == vfu_rsp_i.id && read_table_q[vreg].valid)
          read_table_d[vreg] = '0;
        if (write_table_q[vreg].id == vfu_rsp_i.id && write_table_q[vreg].valid)
          write_table_d[vreg] = '0;
      end

      scoreboard_d[vfu_rsp_i.id]             = '0;
      narrow_wide_d[vfu_rsp_i.id]            = 1'b0;
      wrote_result_narrowing_d[vfu_rsp_i.id] = 1'b0;
`ifdef VENTAGLIO
      vtl_table_d[vfu_rsp_i.id]              = '0;
`endif
`ifdef DOUBLE_BW
      narrow_d[vfu_rsp_i.id]                 = 1'b0;
      wrote_result_d[0][vfu_rsp_i.id]        = 1'b0;
      wrote_result_d[1][vfu_rsp_i.id]        = 1'b0;
      done_result_d[0][vfu_rsp_i.id]         = 1'b0;
      done_result_d[1][vfu_rsp_i.id]         = 1'b0;
      vl_cnt_d[vfu_rsp_i.id]                 = '0;
`endif
      for (int unsigned insn = 0; insn < NrParallelInstructions; insn++)
        scoreboard_d[insn].deps[vfu_rsp_i.id] = 1'b0;
    end
    if (vlsu_rsp_valid_i) begin
      for (int unsigned vreg = 0; vreg < NRVREG; vreg++) begin
        if (read_table_q[vreg].id == vlsu_rsp_i.id && read_table_q[vreg].valid)
          read_table_d[vreg] = '0;
        if (write_table_q[vreg].id == vlsu_rsp_i.id && write_table_q[vreg].valid)
          write_table_d[vreg] = '0;
      end
      scoreboard_d[vlsu_rsp_i.id]             = '0;
      narrow_wide_d[vlsu_rsp_i.id]            = 1'b0;
      wrote_result_narrowing_d[vlsu_rsp_i.id] = 1'b0;
`ifdef VENTAGLIO
      vtl_table_d[vlsu_rsp_i.id]              = '0;
`endif
`ifdef DOUBLE_BW
      narrow_d[vlsu_rsp_i.id]                 = 1'b0;
      wrote_result_d[0][vlsu_rsp_i.id]        = 1'b0;
      wrote_result_d[1][vlsu_rsp_i.id]        = 1'b0;
      done_result_d[0][vlsu_rsp_i.id]         = 1'b0;
      done_result_d[1][vlsu_rsp_i.id]         = 1'b0;
      vl_cnt_d[vlsu_rsp_i.id]                 = '0;
`endif
      for (int unsigned insn = 0; insn < NrParallelInstructions; insn++)
        scoreboard_d[insn].deps[vlsu_rsp_i.id] = 1'b0;
    end
    if (vsldu_rsp_valid_i) begin
      for (int unsigned vreg = 0; vreg < NRVREG; vreg++) begin
        if (read_table_q[vreg].id == vsldu_rsp_i.id && read_table_q[vreg].valid)
          read_table_d[vreg] = '0;
        if (write_table_q[vreg].id == vsldu_rsp_i.id && write_table_q[vreg].valid)
          write_table_d[vreg] = '0;
      end

      scoreboard_d[vsldu_rsp_i.id]             = '0;
      narrow_wide_d[vsldu_rsp_i.id]            = 1'b0;
      wrote_result_narrowing_d[vsldu_rsp_i.id] = 1'b0;
`ifdef VENTAGLIO
      vtl_table_d[vsldu_rsp_i.id]              = '0;
`endif
`ifdef DOUBLE_BW
      narrow_d[vsldu_rsp_i.id]                 = 1'b0;
      wrote_result_d[0][vsldu_rsp_i.id]        = 1'b0;
      wrote_result_d[1][vsldu_rsp_i.id]        = 1'b0;
      done_result_d[0][vsldu_rsp_i.id]         = 1'b0;
      done_result_d[1][vsldu_rsp_i.id]         = 1'b0;
      vl_cnt_d[vsldu_rsp_i.id]                 = '0;
`endif
      for (int unsigned insn = 0; insn < NrParallelInstructions; insn++)
        scoreboard_d[insn].deps[vsldu_rsp_i.id] = 1'b0;
    end
    // M2V
    if (m2v_rsp_valid_i) begin
      for (int unsigned vreg = 0; vreg < NRVREG; vreg++) begin
        if (read_table_q[vreg].id == m2v_rsp_i.id && read_table_q[vreg].valid)
          read_table_d[vreg] = '0;
        if (write_table_q[vreg].id == m2v_rsp_i.id && write_table_q[vreg].valid)
          write_table_d[vreg] = '0;
      end

      scoreboard_d[m2v_rsp_i.id]             = '0;
      m2v_insn_d[m2v_rsp_i.id]               = 1'b0;
      narrow_wide_d[m2v_rsp_i.id]            = 1'b0;
      wrote_result_narrowing_d[m2v_rsp_i.id] = 1'b0;
`ifdef VENTAGLIO
      vtl_table_d[m2v_rsp_i.id]              = '0;
`endif
`ifdef DOUBLE_BW
      narrow_d[m2v_rsp_i.id]                 = 1'b0;
      wrote_result_d[0][m2v_rsp_i.id]        = 1'b0;
      wrote_result_d[1][m2v_rsp_i.id]        = 1'b0;
      done_result_d[0][m2v_rsp_i.id]         = 1'b0;
      done_result_d[1][m2v_rsp_i.id]         = 1'b0;
      vl_cnt_d[m2v_rsp_i.id]                 = '0;
`endif
      for (int unsigned insn = 0; insn < NrParallelInstructions; insn++)
        scoreboard_d[insn].deps[m2v_rsp_i.id] = 1'b0;
    end
    // V2M: free.vm retired by its release.mv
    if (v2m_rsp_valid_i) begin
      for (int unsigned vreg = 0; vreg < NRVREG; vreg++) begin
        if (read_table_q[vreg].id == v2m_rsp_i.id && read_table_q[vreg].valid)
          read_table_d[vreg] = '0;
        if (write_table_q[vreg].id == v2m_rsp_i.id && write_table_q[vreg].valid)
          write_table_d[vreg] = '0;
      end

      scoreboard_d[v2m_rsp_i.id]             = '0;
      narrow_wide_d[v2m_rsp_i.id]            = 1'b0;
      wrote_result_narrowing_d[v2m_rsp_i.id] = 1'b0;
`ifdef VENTAGLIO
      vtl_table_d[v2m_rsp_i.id]              = '0;
`endif
`ifdef DOUBLE_BW
      narrow_d[v2m_rsp_i.id]                 = 1'b0;
      wrote_result_d[0][v2m_rsp_i.id]        = 1'b0;
      wrote_result_d[1][v2m_rsp_i.id]        = 1'b0;
      done_result_d[0][v2m_rsp_i.id]         = 1'b0;
      done_result_d[1][v2m_rsp_i.id]         = 1'b0;
      vl_cnt_d[v2m_rsp_i.id]                 = '0;
`endif
      for (int unsigned insn = 0; insn < NrParallelInstructions; insn++)
        scoreboard_d[insn].deps[v2m_rsp_i.id] = 1'b0;
    end
`ifdef VENTAGLIO
    if (vtl_rsp_valid_i) begin
      for (int unsigned vreg = 0; vreg < NRVREG; vreg++) begin
        if (read_table_q[vreg].id == vtl_rsp_i.id && read_table_q[vreg].valid)
          read_table_d[vreg] = '0;
        if (write_table_q[vreg].id == vtl_rsp_i.id && write_table_q[vreg].valid)
          write_table_d[vreg] = '0;
      end

      scoreboard_d[vtl_rsp_i.id]             = '0;
      narrow_wide_d[vtl_rsp_i.id]            = 1'b0;
      wrote_result_narrowing_d[vtl_rsp_i.id] = 1'b0;
      vtl_table_d[vtl_rsp_i.id]              = '0;
      for (int unsigned insn = 0; insn < NrParallelInstructions; insn++)
        scoreboard_d[insn].deps[vtl_rsp_i.id] = 1'b0;
    end
`endif

    // Initialize the scoreboard metadata if we have a new instruction issued.
    if (spatz_req_valid && spatz_req.ex_unit != CON) begin
`ifdef VENTAGLIO
      // VTL forward extension
      vtl_table_d[spatz_req.id] = '{use_vtl: 1'b0, write: '0, read: '0}; // init a table entry
      if (vtl_en_q) begin
        case (spatz_req.ex_unit)
          VFU: begin
            // First mark this instruction with VTL usage
            if (spatz_req.op_vtl.use_vtl) begin
              vtl_table_d[spatz_req.id].use_vtl = 1'b1;
            end
            // Then mark the request from which port should be redirected to VTL
            // Let's say if v8 is mapped to VTL
            // for an instruction do not use VTL, v8 is still in Vregfile
            // This is distinguished from spatz_req.op_vtl settings
            if (spatz_req.use_vs1   && |((32'b1 << spatz_req.vs1) & VTLVreg_q) ) // VFU read: vs1
              vtl_table_d[spatz_req.id].read[SB_VFU_VS1_RD] = 1'b1;
            if (spatz_req.use_vs2   && |((32'b1 << spatz_req.vs2) & VTLVreg_q) ) // VFU read: vs2
              vtl_table_d[spatz_req.id].read[SB_VFU_VS2_RD] = 1'b1;
            if (spatz_req.vd_is_src && |((32'b1 << spatz_req.vd) & VTLVreg_q) ) // VFU read: vd
              vtl_table_d[spatz_req.id].read[SB_VFU_VD_RD] = 1'b1;
            if (spatz_req.use_vd    && |((32'b1 << spatz_req.vd) & VTLVreg_q) )   // VFU write: vd
              vtl_table_d[spatz_req.id].write[SB_VFU_VD_WD-NrReadPorts] = 1'b1;
          end
          LSU: begin
            // bowwang: we do not set ld/st instruction as `use_vtl`
            //          set 'use_vtl' is to add an addtional check for scoreboard, ensuring the index is ready to use
            //          which should be changed (?) if we want to support unstructured sparsity

            // Normal ld/st instructions are considered
            // `vlx` instructions never map to VTL
            if (spatz_req.use_vd && |((32'b1 << spatz_req.op_vtl.old_vd) & VTLVreg_q) && !spatz_req.op_vtl.is_load_idx && spatz_req.op_mem.is_load) begin
              vtl_table_d[spatz_req.id].write[SB_VLSU_VD_WD-NrReadPorts] = 1'b1; // w
            end
            if (spatz_req.use_vd && |((32'b1 << spatz_req.op_vtl.old_vd) & VTLVreg_q) && !spatz_req.op_vtl.is_load_idx && !spatz_req.op_mem.is_load) begin
              vtl_table_d[spatz_req.id].read[SB_VLSU_VD_RD] = 1'b1; // r
            end
          end
          default: begin
            vtl_table_d[spatz_req.id] = '{use_vtl: 1'b0, write: '0, read: '0};
          end
        endcase
      end
`endif

      // Registers per operand: vl elements of the widest element the instruction uses (the index
      // EEW of an indexed access, twice SEW for the source of a narrowing instruction; for a
      // widening one the issue logic has already doubled vl), rounded up to whole registers, 1..8.
      // The same length for every operand: it may cover more registers than an operand uses (a
      // few false dependencies), never fewer.
      sb_ew = int'(spatz_req.vtype.vsew);
      if (spatz_req.ex_unit == LSU && int'(spatz_req.op_mem.ew) > sb_ew)
        sb_ew = int'(spatz_req.op_mem.ew);
      if (spatz_req.op_arith.is_narrowing)
        sb_ew = sb_ew + 1;
      sb_bytes = int'(spatz_req.vl) << sb_ew;
      sb_span  = (sb_bytes + VLENB - 1) / VLENB;
      if (sb_span == 0) sb_span = 1;
      if (sb_span > 8)  sb_span = 8;

      sb_len  = 3'(sb_span - 1);

      // Groups that run past v31 are cut there
      sb_ones = NRVREG'((9'd1 << sb_span) - 9'd1);
      if (spatz_req.use_vs2)                     sb_vs2 = sb_ones << spatz_req.vs2;
      if (spatz_req.use_vs1)                     sb_vs1 = sb_ones << spatz_req.vs1;
      if (spatz_req.use_vd || spatz_req.vd_is_src) sb_vd = sb_ones << spatz_req.vd;

      // RAW and WAW hazards: writers in flight of the registers of vs2, vs1, vd and of the mask
      for (int unsigned r = 0; r < NRVREG; r++)
        if (write_table_d[r].valid) begin
          if (sb_vs2[r]) raw_vs2[write_table_d[r].id] = 1'b1;
          if (sb_vs1[r]) raw_vs1[write_table_d[r].id] = 1'b1;
          if (sb_vd[r])  waw_vd [write_table_d[r].id] = 1'b1;
        end
      if (!spatz_req.op_arith.vm && write_table_d[0].valid)
        raw_v0[write_table_d[0].id] = 1'b1;

      // This instruction is now the reader of its sources
      for (int unsigned r = 0; r < NRVREG; r++)
        if (sb_vs2[r] || sb_vs1[r] || (sb_vd[r] && spatz_req.vd_is_src) || (r == 0 && !spatz_req.op_arith.vm))
          read_table_d[r] = '{id: spatz_req.id, valid: 1'b1};

`ifdef VENTAGLIO
      // RAW hazard on the explicit index vreg used by vfxmacc.vrf
      if (spatz_req.op_vtl.use_vtl) begin
        scoreboard_d[spatz_req.id].deps[write_table_d[spatz_req.op_vtl.idx_vreg].id] |=
            write_table_d[spatz_req.op_vtl.idx_vreg].valid;
        read_table_d[spatz_req.op_vtl.idx_vreg] = '{id: spatz_req.id, valid: 1'b1};
      end
`endif

      // WAR hazards: readers in flight of the registers of vd, of which this is now the writer
      if (spatz_req.use_vd)
        for (int unsigned r = 0; r < NRVREG; r++)
          if (sb_vd[r]) begin
            if (read_table_d[r].valid) war_vd[read_table_d[r].id] = 1'b1;
            write_table_d[r] = '{id: spatz_req.id, valid: 1'b1};
          end

      // Dependencies, and which of them are between groups of a different shape
      scoreboard_d[spatz_req.id].deps |= raw_vs2 | raw_vs1 | raw_v0 | waw_vd | war_vd;
      for (int unsigned insn = 0; insn < NrParallelInstructions; insn++) begin
        automatic group_t g = group_q[insn];
        scoreboard_d[spatz_req.id].strict[insn] =
            (g.len != sb_len && (raw_vs2[insn] || raw_vs1[insn] || waw_vd[insn])) ||
            (raw_vs2[insn] && g.vd != spatz_req.vs2) ||
            (raw_vs1[insn] && g.vd != spatz_req.vs1) ||
            (waw_vd [insn] && g.vd != spatz_req.vd ) ||
            (raw_v0 [insn] && (g.vd != '0 || g.len != '0)) ||
            (war_vd [insn] && ((g.v0_mask && spatz_req.vd == '0) ? sb_len != '0 : g.len != sb_len)) ||
            (war_vd [insn] && (misaligned(g.vsa, spatz_req.vd, sb_len) || misaligned(g.vsb, spatz_req.vd, sb_len) ||
                               misaligned(g.vd,  spatz_req.vd, sb_len)));
`ifdef VENTAGLIO
        if (war_vd[insn] && g.use_idx && sb_vd[g.idx] && (spatz_req.vd != g.idx || sb_len != '0))
          scoreboard_d[spatz_req.id].strict[insn] = 1'b1;
`endif
`ifdef DOUBLE_BW
        // The two VLSU interfaces access the two halves of a vector in parallel, but a move.vm
        // reports its progress word by word: the VLSU waits for the end of the move
        if (m2v_insn_q[insn] && spatz_req.ex_unit == LSU)
          scoreboard_d[spatz_req.id].strict[insn] = 1'b1;
`endif
      end
      if (spatz_req.use_vd && spatz_req.op inside {VLX})
        scoreboard_d[spatz_req.id].deps = '0;

      // Shape of this instruction, for the ones after it
      group_d[spatz_req.id].vd      = spatz_req.vd;
      group_d[spatz_req.id].vsa     = spatz_req.use_vs2 ? spatz_req.vs2 : spatz_req.use_vs1 ? spatz_req.vs1 : spatz_req.vd;
      group_d[spatz_req.id].vsb     = spatz_req.use_vs1 ? spatz_req.vs1 : group_d[spatz_req.id].vsa;
      group_d[spatz_req.id].len     = sb_len;
      group_d[spatz_req.id].v0_mask = !spatz_req.op_arith.vm;
`ifdef VENTAGLIO
      group_d[spatz_req.id].use_idx = spatz_req.op_vtl.use_vtl;
      group_d[spatz_req.id].idx     = spatz_req.op_vtl.idx_vreg;
`endif

      // Is this a risky instruction which should not chain?
      if (spatz_req.op inside {VSLIDEUP, VLSE, VLXE, VSSE, VSXE, VFREEVM})
        scoreboard_d[spatz_req.id].prevent_chaining = 1'b1;

      // Is this a narrowing or widening instruction?
      if (spatz_req.op_arith.is_narrowing || spatz_req.op_arith.widen_vs1 || spatz_req.op_arith.widen_vs2)
        narrow_wide_d[spatz_req.id] = 1'b1;

`ifdef DOUBLE_BW
      narrow_d[spatz_req.id] = spatz_req.op_arith.is_narrowing;

      // Track request vl for vector chaining, used only for DOUBLE_BW
      // Default spatz uses 1-bit credit counter using wrote_result_q for chaining
      vl_max_d[spatz_req.id] = (((spatz_req.vl << spatz_req.vtype.vsew) + (2 * VRFWordBWidth - 1)) >> $clog2(2 * VRFWordBWidth)) << $clog2(VRFWordBWidth);
      vl_cnt_d[spatz_req.id] = '0;
`endif
    end

    if (spatz_req_valid && spatz_req.ex_unit != CON)
      m2v_insn_d[spatz_req.id] = (spatz_req.op == VMOVM);

    // An instruction never depends on itself
    for (int insn = 0; insn < NrParallelInstructions; insn++)
      scoreboard_d[insn].deps[insn] = 1'b0;
  end

  // Per-vreg "writer in flight" export. Sourced from `write_table_d` (the
  // about-to-register value) rather than `write_table_q` so the signal
  // falls the same cycle the writer's response fires, not one cycle
  // later. This lets Ventaglio's `fetch_for_next` prefetch a freshly-
  // written index vreg (e.g. sp-SpMV's v20 written by vlx) one cycle
  // sooner — saving one cycle of the inter-op bubble on `rvalid_o` at
  // the VFU boundary. Issue side is unaffected: write_table_d goes high
  // the cycle a writer is admitted, same as before. Safe because the
  // _d wire is a combinational fan-in of registered inputs only
  // (write_table_q, *_rsp_valid_i, *_rsp_i.id, and the issue claims),
  // and the prefetch consumer is itself fully combinational so cycle-
  // accurate visibility is what we want.
`ifdef VENTAGLIO
  for (genvar v = 0; v < NRVREG; v++) begin : gen_vreg_pending_export
    assign vreg_write_pending_o[v] = write_table_d[v].valid;
  end
`endif

  /////////////
  // Issuing //
  /////////////

  // Retire CSR instruction and write back result to main core.
  logic retire_csr;

  // We stall issuing a new instruction if the corresponding execution unit is
  // not ready yet. Or we have a change in LMUL, for which we need to let all the
  // units finish first before scheduling a new operation (to avoid running into
  // issues with the socreboard).
  logic stall, vfu_stall, vlsu_stall, vsldu_stall, vtl_stall, m2v_stall, v2m_stall;
  assign stall       = (vfu_stall | vlsu_stall | vsldu_stall | vtl_stall | m2v_stall | v2m_stall)
                       & req_buffer_valid;
  assign vfu_stall   = ~vfu_req_ready_i & (spatz_req.ex_unit == VFU);
  assign vlsu_stall  = ~vlsu_req_ready_i & (spatz_req.ex_unit == LSU);
`ifdef VENTAGLIO
  // VSLDU stalls only for true SLD-routed non-VTL ops (the VTL/VSLDU
  // shared-port arbiter routes use_vtl ops through ventaglio instead).
  assign vsldu_stall = ~vsldu_req_ready_i &
                       (spatz_req.ex_unit == SLD && !spatz_req.op_vtl.use_vtl);
  // VTL stalls for ANY use_vtl op (vventclr = SLD-routed, vfx = VFU-routed)
  // so vfxmacc/vfxmul wait for vventclr (and other in-flight VTL ops) to
  // drain ventaglio's spill register before admitting.
  assign vtl_stall   = ~vtl_req_ready_i & spatz_req.op_vtl.use_vtl;
`else
  assign vsldu_stall = ~vsldu_req_ready_i & (spatz_req.ex_unit == SLD);
  assign vtl_stall   = 1'b0;
`endif

  // M2V free/lock/release and stalls
  logic [15:0][1:0] m2v_free_cnt_d, m2v_free_cnt_q;  // free.mv tokens not yet released, per md
  logic [15:0][1:0] m2v_cmul_d,     m2v_cmul_q;      // CMUL of the group, written by lock.vm
  logic [15:0][1:0] m2v_rmul_d,     m2v_rmul_q;      // RMUL of the group, written by lock.vm
  `FF(m2v_free_cnt_q, m2v_free_cnt_d, '0)
  `FF(m2v_cmul_q,     m2v_cmul_d,     '0)
  `FF(m2v_rmul_q,     m2v_rmul_d,     '0)

  always_comb begin : proc_m2v_state
    m2v_free_cnt_d = m2v_free_cnt_q;
    m2v_cmul_d     = m2v_cmul_q;
    m2v_rmul_d     = m2v_rmul_q;
    // Per register: +1 per free token, -1 when the release is issued to the unit
    for (int unsigned r = 0; r < 16; r++) begin
      m2v_free_cnt_d[r] = m2v_free_cnt_q[r]
                        + 2'(m2v_free_valid_i && m2v_free_i.md == r)
                        - 2'(spatz_req_valid && spatz_req.op == VRELM && spatz_req.op_m2v.md == r);
      // lock.vm saves the CMUL of the group
      m2v_cmul_d[r] = (spatz_req_valid && spatz_req.op == VLOCKM && spatz_req.op_m2v.md == r)?
                      spatz_req.op_m2v.cmul : m2v_cmul_q[r];
      m2v_rmul_d[r] = (spatz_req_valid && spatz_req.op == VLOCKM && spatz_req.op_m2v.md == r)?
                      spatz_req.op_m2v.rmul : m2v_rmul_q[r];
    end
  end
  // Stall: the M2V unit is busy (move / release), or lock.vm without a free token for its md
  assign m2v_stall = (~m2v_req_ready_i & (buffer_spatz_req.ex_unit == M2V)) |
                     (buffer_spatz_req.op == VLOCKM && m2v_free_cnt_q[buffer_spatz_req.op_m2v.md] == '0);

  // V2M: no free entry in the table of the open free.vm
  assign v2m_stall = ~v2m_req_ready_i & (buffer_spatz_req.ex_unit == V2M);

  // Running instructions
  logic      [NrParallelInstructions-1:0] running_insn_d, running_insn_q;
  spatz_id_t                              next_insn_id;
  logic                                   running_insn_full;
  `FF(running_insn_q, running_insn_d, '0)
  logic                                   insn_shortcut_en;
  spatz_id_t                              insn_shortcut_id;

  find_first_one #(
    .WIDTH(NrParallelInstructions)
  ) i_ffo_next_insn_id (
    .in_i       (~running_insn_q  ),
    .first_one_o(next_insn_id     ),
    .no_ones_o  (running_insn_full)
  );

  // Pop the buffer if we do not have a unit stall
  assign req_buffer_pop = !stall && req_buffer_valid && !running_insn_full;

  // Issue new operation to execution units
  always_comb begin : ex_issue
    retire_csr = 1'b0;

    // Define new spatz request
    spatz_req             = buffer_spatz_req;
    spatz_req.id          = next_insn_id;
`ifdef VENTAGLIO
    spatz_req_vtl_illegal = !vtl_en_q && decoder_rsp.spatz_req.op_vtl.use_vtl; // illegal if vtl is disabled but used
    spatz_req_illegal     = decoder_rsp_valid ? decoder_rsp.instr_illegal || spatz_req_vtl_illegal : 1'b0;
`else
    spatz_req_illegal     = decoder_rsp_valid ? decoder_rsp.instr_illegal : 1'b0;
`endif
    spatz_req_valid       = req_buffer_pop && !spatz_req_illegal && (!running_insn_full);

    // We have a new instruction and there is no stall.
    if (spatz_req_valid) begin
      case (spatz_req.ex_unit)
        VFU: begin
          // Overwrite all csrs in request
          spatz_req.vtype  = vtype_q;
          spatz_req.vl     = spatz_req.op_arith.widen_vs1 || spatz_req.op_arith.widen_vs2 ? vl_q * 2 : vl_q;
          spatz_req.vstart = vstart_q;

          // Is this a scalar request?
          if (spatz_req.op_arith.is_scalar) begin
            spatz_req.vtype  = buffer_spatz_req.vtype;
            spatz_req.vl     = 1;
            spatz_req.vstart = '0;
          end

`ifdef VENTAGLIO
          // Is this a VTL related instruction?
          if (spatz_req.op_vtl.use_vtl) begin
            spatz_req.op_vtl.sp_cfg = VTL_cfg_q;
          end
`endif
        end

        LSU: begin
          // Overwrite vl and vstart in request (preserve vtype with vsew)
          spatz_req.vl     = vl_q;
          spatz_req.vstart = vstart_q;
          // The decoder's load/store branches set `op_vtl.old_vd = ls_vd`
          // unconditionally (the field stays defined regardless of
          // VENTAGLIO), but they comment out the direct `spatz_req.vd = ls_vd`
          // assignment. So we copy `op_vtl.old_vd -> vd` here in the
          // controller for ALL builds. When VENTAGLIO=off this is just
          // "use the decoded ls_vd"; when VENTAGLIO=on the VTL block below
          // may further remap `vd` based on the sparsity ratio.
          spatz_req.vd     = spatz_req.op_vtl.old_vd;
`ifdef VENTAGLIO
          // If VTL is enabled, we add vtl_cfg to support vlx instruction
          if (vtl_en_q) begin
            spatz_req.op_vtl.sp_cfg = VTL_cfg_q;
          end
          if (VTLVreg_q[spatz_req.op_vtl.old_vd] && vtl_en_q) begin
            // VTL extension is enabled, the target vreg is mapped to VTL
            spatz_req.vl = (VTL_cfg_q.sp_cfg_ratio == SP_RATIO_025) ? vl_q << 2 :
                           (VTL_cfg_q.sp_cfg_ratio == SP_RATIO_050) ? vl_q << 1 : vl_q;
            spatz_req.vd = (VTL_cfg_q.sp_cfg_ratio == SP_RATIO_025) ? spatz_req.op_vtl.old_vd << 2 :
                           (VTL_cfg_q.sp_cfg_ratio == SP_RATIO_050) ? spatz_req.op_vtl.old_vd << 1 : spatz_req.op_vtl.old_vd;
          end
`endif
        end

        SLD: begin
          // Overwrite all csrs in request
          spatz_req.vtype  = vtype_q;
          spatz_req.vl     = vl_q;
          spatz_req.vstart = vstart_q;

          // Is this a scalar request?
          if (spatz_req.op_arith.is_scalar) begin
            spatz_req.vl     = 1;
            spatz_req.vstart = '0;
          end
        end

        M2V: begin
          // vl in SEW elements, as set by vsetvl (SEW 8/16/32)
          spatz_req.vtype  = vtype_q;
          spatz_req.vl     = vl_q;
          spatz_req.vstart = '0;

          if (spatz_req.op == VMOVM) begin
            spatz_req.op_m2v.cmul = m2v_cmul_q[spatz_req.op_m2v.md];   // code 00/01/11 = 1/2/4
            spatz_req.op_m2v.rmul = m2v_rmul_q[spatz_req.op_m2v.md];
            // The move reads from element x[rs1]*G, G = min(RLEN, VLEN)/SEW. With N_ROWS = N_FU,
            // VLEN >= RLEN: G elements are one register row, i.e. one M2V word, so the first
            // word of the tile is x[rs1] for any SEW. Saturated at 4*N_FU (beyond any tile).
            spatz_req.op_m2v.base = (spatz_req.rs1 > 32'(4 * N_FU)) ? $bits(spatz_req.op_m2v.base)'(4 * N_FU)
                                                                    : $bits(spatz_req.op_m2v.base)'(spatz_req.rs1);
          end
        end

        V2M: begin
          // free.vm: the V2M unit keeps vl and vsew of the vector lent to quadrilatero
          spatz_req.vtype  = vtype_q;
          spatz_req.vl     = vl_q;
          spatz_req.vstart = '0;
        end

        default: begin
          // Do not overwrite csrs, but retire new csr information.
          // lock.vm is a CON without result: no write back to the core
          retire_csr = (spatz_req.op != VLOCKM);
        end
      endcase
    end
  end // ex_issue

  always_comb begin: proc_next_insn_id
    // Maintain state
    running_insn_d = running_insn_q;

    // New instruction!
    if (spatz_req_valid && spatz_req.ex_unit != CON)
      running_insn_d[next_insn_id] = 1'b1;

    // Finished a instruction
    if (vfu_rsp_valid_i) begin
      running_insn_d[vfu_rsp_i.id] = 1'b0;
    end
    if (vlsu_rsp_valid_i) begin
      running_insn_d[vlsu_rsp_i.id] = 1'b0;
    end
    if (vsldu_rsp_valid_i) begin
      running_insn_d[vsldu_rsp_i.id] = 1'b0;
    end
    if (m2v_rsp_valid_i) begin
      running_insn_d[m2v_rsp_i.id] = 1'b0;
    end
    if (v2m_rsp_valid_i) begin
      running_insn_d[v2m_rsp_i.id] = 1'b0;
    end
`ifdef VENTAGLIO
    if (vtl_rsp_valid_i) begin
      running_insn_d[vtl_rsp_i.id] = 1'b0;
    end
`endif
  end: proc_next_insn_id

  // Respond to core about the decoded instruction.
  always_comb begin : acc_issue_resp
    issue_rsp_o = '0;

    // Is there something running on Spatz? If so, prevent Snitch from reading the fcsr register
    issue_rsp_o.isfloat = |running_insn_q;

    // We have a new valid instruction
    if (decoder_rsp_valid && !decoder_rsp.instr_illegal) begin
      // Accept the new instruction
      issue_rsp_o.accept = 1'b1;

      case (decoder_rsp.spatz_req.ex_unit)
        CON: begin
          issue_rsp_o.writeback = spatz_req.use_rd;
        end // CON
        VFU: begin
          // vtype is illegal -> illegal instruction
          if (vtype_q.vill) begin
            issue_rsp_o.accept = 1'b0;
          end
        end // VFU
        LSU: begin
          issue_rsp_o.loadstore = 1'b1;
          // vtype is illegal -> illegal instruction
          if (vtype_q.vill) begin
            issue_rsp_o.accept = 1'b0;
          end
        end // LSU
        SLD: begin
          // vtype is illegal -> illegal instruction
          if (vtype_q.vill) begin
            issue_rsp_o.accept = 1'b0;
          end
        end // SLD
        default:;
      endcase // Operation type
    // The decoding resulted in an illegal instruction
    end else if (decoder_rsp_valid && decoder_rsp.instr_illegal) begin
      // Do not accept it
      issue_rsp_o.accept = 1'b0;
    end
  end // acc_issue_resp

  //////////////
  // Retiring //
  //////////////

  vfu_rsp_t vfu_rsp;
  logic     vfu_rsp_valid;
  logic     vfu_rsp_ready;

  spill_register #(
    .T(vfu_rsp_t)
  ) i_vfu_scalar_response (
    .clk_i  (clk_i                          ),
    .rst_ni (rst_ni                         ),
    .data_i (vfu_rsp_i                      ),
    .valid_i(vfu_rsp_valid_i && vfu_rsp_i.wb),
    .ready_o(vfu_rsp_ready_o                ),
    .data_o (vfu_rsp                        ),
    .valid_o(vfu_rsp_valid                  ),
    .ready_i(vfu_rsp_ready                  )
  );

  logic       rsp_valid_d;
  logic       rsp_ready_d;
  spatz_rsp_t rsp_d;
  spill_register #(
    .T     (spatz_rsp_t ),
    .Bypass(!RegisterRsp)
  ) i_spatz_rsp_register (
    .clk_i  (clk_i       ),
    .rst_ni (rst_ni      ),
    .data_i (rsp_d       ),
    .valid_i(rsp_valid_d ),
    .ready_o(rsp_ready_d ),
    .data_o (rsp_o       ),
    .valid_o(rsp_valid_o ),
    .ready_i(rsp_ready_i )
  );

  // Retire an operation/instruction and write back result to core
  // if necessary.
  always_comb begin : retire
    rsp_d       = '0;
    rsp_valid_d = '0;

    vfu_rsp_ready = 1'b0;

    if (retire_csr) begin
`ifdef MEMPOOL_SPATZ
      rsp_d.write = 1'b1;
`endif
      // Read CSR and write back to cpu
      if (spatz_req.op == VCSR) begin
        if (spatz_req.use_rd) begin
          unique case (spatz_req.op_csr.addr)
            riscv_instr::CSR_VSTART: rsp_d.data = elen_t'(vstart_q);
            riscv_instr::CSR_VL    : rsp_d.data = elen_t'(vl_q);
            riscv_instr::CSR_VTYPE : rsp_d.data = elen_t'(vtype_q);
            riscv_instr::CSR_VLENB : rsp_d.data = elen_t'(VLENB);
            riscv_instr::CSR_VXSAT : rsp_d.data = '0;
            riscv_instr::CSR_VXRM  : rsp_d.data = '0;
            riscv_instr::CSR_VCSR  : rsp_d.data = '0;
            default: rsp_d.data                 = '0;
          endcase
        end
        rsp_d.id    = spatz_req.rd;
        rsp_valid_d = 1'b1;
      end else begin
        // Change configuration and send back vl
        rsp_d.id    = spatz_req.rd;
        rsp_d.data  = elen_t'(vl_d);
        rsp_valid_d = 1'b1;
      end
    end else if (vfu_rsp_valid) begin
      rsp_d.id      = vfu_rsp.rd;
      rsp_d.data    = vfu_rsp.result;
`ifdef MEMPOOL_SPATZ
      rsp_d.write   = 1'b1;
`endif
      rsp_valid_d   = 1'b1;
      vfu_rsp_ready = rsp_ready_d;
    end
  end // retire

  // Signal to core that Spatz is ready for a new instruction
  assign issue_ready_o = req_buffer_ready;

  // Send request off to execution units
  assign spatz_req_o       = spatz_req;
  assign spatz_req_valid_o = spatz_req_valid;

endmodule : spatz_controller
