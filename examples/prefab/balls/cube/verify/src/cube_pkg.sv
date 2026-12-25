`timescale 1ns / 1ps

package cube_pkg;
  import uvm_pkg::*;
  `include "uvm_macros.svh"

  typedef virtual bb_blink_if #(`BB_IN_BW, `BB_OUT_BW) cube_vif;

  import "DPI-C" function int unsigned cube_ref_count();
  import "DPI-C" function longint unsigned cube_ref_cycles(int unsigned idx);
  import "DPI-C" function longint unsigned cube_ref_command(
    int unsigned idx,
    int unsigned field
  );
  import "DPI-C" function int unsigned cube_ref_rows(
    int unsigned idx,
    int unsigned port
  );
  import "DPI-C" function longint unsigned cube_ref_data(
    int unsigned idx,
    int unsigned port,
    int unsigned row,
    int unsigned high
  );

  typedef enum int unsigned {
    CLEAR,
    LOAD,
    MXMM,
    QUANTIZE
  } cube_op;

  class cube_ball_test extends uvm_test;
    `uvm_component_utils(cube_ball_test)

    cube_vif vif;
    int unsigned idx, cycle, accepted;
    cube_op op;
    bit stall;
    bit [63:0] rs2;
    int unsigned read_total[18], issued[18], returned[18], last_read[18];
    bit held_read[18];
    int unsigned write_total, written, write_acked, ack_cycle;
    int unsigned response_stall_cycles, delayed_writes, skewed_reads;
    bit [3:0] operations;
    bit [1:0] multiply_formats, quantize_formats;

    function new(string name, uvm_component parent);
      super.new(name, parent);
    endfunction

    function void build_phase(uvm_phase phase);
      super.build_phase(phase);
      if (!uvm_config_db#(cube_vif)::get(this, "", "vif", vif))
        `uvm_fatal("CUBE", "Missing BLink interface")
    endfunction

    function bit [127:0] data_word(int unsigned port, int unsigned row);
      return {cube_ref_data(idx, port, row, 1), cube_ref_data(idx, port, row, 0)};
    endfunction

    task run_phase(uvm_phase phase);
      phase.raise_objection(this);
      vif.reset = 1;
      vif.cmd_req_valid = 0;
      vif.cmd_resp_ready = 0;
      vif.bank_write_req_ready[0] = 0;
      vif.bank_write_resp_valid[0] = 0;
      vif.bank_write_resp_ok[0] = 1;
      foreach (issued[p]) begin
        vif.bank_read_req_ready[p]  = 0;
        vif.bank_read_resp_valid[p] = 0;
        vif.bank_read_resp_data[p]  = '0;
      end
      repeat (4) @(negedge vif.clock);
      vif.reset = 0;
      run_cases();
      phase.drop_objection(this);
    endtask

    virtual task run_cases();
      for (idx = 0; idx < cube_ref_count(); idx++) run_command();
      repeat (2) begin
        @(posedge vif.clock);
        if (!vif.cmd_req_ready || vif.status_running || vif.cmd_resp_valid ||
            vif.bank_write_req_valid[0])
          `uvm_fatal("CUBE", "DUT did not return to idle")
        foreach (issued[p])
        if (vif.bank_read_req_valid[p])
          `uvm_fatal("CUBE", "Unexpected read after command completion")
      end
      if (operations != 4'hf || multiply_formats != 2'b11 || quantize_formats != 2'b11 ||
          response_stall_cycles == 0 || delayed_writes == 0 || skewed_reads == 0)
        `uvm_fatal("CUBE", "Required command, format or backpressure coverage is missing")
      `uvm_info(
          "CUBE",
          $sformatf(
              "%0d commands checked, %0d delayed writes, %0d skewed read cycles, %0d stalled completions",
              idx, delayed_writes, skewed_reads, response_stall_cycles), UVM_LOW)
    endtask

    function void report_performance();
      string instruction;
      case (op)
        CLEAR: instruction = "CLEAR_PE";
        LOAD: instruction = "LOAD_PE";
        MXMM: instruction = rs2[24] ? "MXMM.MXFP4" : "MXMM.MXINT8";
        QUANTIZE: instruction = rs2[48] ? "QUANTIZE.MXFP4" : "QUANTIZE.MXINT8";
      endcase
      `uvm_info("BBPERF", $sformatf(
                "BBPERF %s %0d %0d", instruction, vif.cmd_req_bits_iter, cycle - accepted), UVM_LOW)
    endfunction

    task run_command();
      bit seen_response;
      int unsigned response_cycles;
      op = cube_op'(cube_ref_command(idx, 0));
      rs2 = cube_ref_command(idx, 2);
      stall = cube_ref_command(idx, 3) != 0;
      accepted = 0;
      cycle = 0;
      written = 0;
      write_acked = 0;
      ack_cycle = 0;
      write_total = cube_ref_rows(idx, 18);
      foreach (issued[p]) begin
        read_total[p] = cube_ref_rows(idx, p);
        issued[p] = 0;
        returned[p] = 0;
        last_read[p] = 0;
        held_read[p] = 0;
        vif.bank_read_resp_valid[p] = 0;
      end
      vif.cmd_req_bits_rob_id = `BB_ROB_ID_W'(idx);
      case (op)
        CLEAR:    vif.cmd_req_bits_funct = `CLEAR_PE_FUNCT7;
        LOAD:     vif.cmd_req_bits_funct = `LOAD_PE_FUNCT7;
        MXMM:     vif.cmd_req_bits_funct = `MXMM_FUNCT7;
        QUANTIZE: vif.cmd_req_bits_funct = `QUANTIZE_FUNCT7;
      endcase
      vif.cmd_req_bits_iter = 34'(cube_ref_command(idx, 1));
      vif.cmd_req_bits_rs2 = rs2;
      vif.cmd_req_bits_op1_bank = op == LOAD ? 4 : 1;
      vif.cmd_req_bits_op2_bank = 2;
      vif.cmd_req_bits_wr_bank = op == QUANTIZE ? 5 : 3;
      vif.cmd_req_valid = 1;

      forever begin
        drive_ports(response_cycles);
        @(posedge vif.clock);
        cycle++;
        if (cycle > 1000)
          `uvm_fatal("CUBE", $sformatf("Command %0d timed out, op=%s", idx, op.name()))
        if (vif.cmd_req_valid && vif.cmd_req_ready) accepted = cycle;
        check_reads();
        check_write();
        if (seen_response && !vif.cmd_resp_valid)
          `uvm_fatal("CUBE", "Completion valid dropped under backpressure")
        if (vif.cmd_resp_valid) begin
          check_completion();
          if (!stall && 64'(cycle - accepted) != cube_ref_cycles(idx))
            `uvm_fatal("CUBE", $sformatf(
                       "Command %0d %s iter %0d took %0d cycles, BEMU expects %0d",
                       idx,
                       op.name(),
                       vif.cmd_req_bits_iter,
                       cycle - accepted,
                       cube_ref_cycles(
                           idx
                       )
                       ))
          seen_response = 1;
          if (vif.cmd_resp_ready) begin
            operations[int'(op)] = 1;
            if (op == MXMM) multiply_formats[rs2[24]] = 1;
            if (op == QUANTIZE) quantize_formats[rs2[48]] = 1;
            @(negedge vif.clock);
            return;
          end
          response_cycles++;
          response_stall_cycles++;
        end
        @(negedge vif.clock);
        if (accepted != 0) vif.cmd_req_valid = 0;
      end
    endtask

    task drive_ports(int unsigned response_cycles);
      foreach (issued[p]) begin
        vif.bank_read_req_ready[p] = !stall || (cycle + p) % 5 != 0;
        // Keep a blocked response asserted. Delay new responses independently per port.
        if (!held_read[p]) begin
          vif.bank_read_resp_valid[p] = returned[p] < issued[p] &&
                                        (!stall || (cycle + 2*p) % 7 < 3);
          if (vif.bank_read_resp_valid[p]) vif.bank_read_resp_data[p] = data_word(p, returned[p]);
        end
      end
      vif.bank_write_req_ready[0] = written == write_acked && (!stall || cycle % 4 == 0);
      vif.bank_write_resp_valid[0] = written > write_acked && cycle >= ack_cycle;
      vif.cmd_resp_ready = !stall || response_cycles >= 3;
    endtask

    function void check_reads();
      int unsigned bank_id, group_id, addr;
      bit any_request, blocked_request;
      foreach (issued[p]) begin
        held_read[p] = vif.bank_read_resp_valid[p] && !vif.bank_read_resp_ready[p];
        if (vif.bank_read_resp_valid[p] && vif.bank_read_resp_ready[p]) returned[p]++;
        if (vif.bank_read_req_valid[p] && !vif.bank_read_req_ready[p]) blocked_request = 1;
        if (!(vif.bank_read_req_ready[p] && vif.bank_read_req_valid[p])) continue;
        any_request = 1;
        bank_id = op == LOAD ? 4 : (p < 8 || p == 16 ? 1 : 2);
        group_id = op == LOAD ? int'(rs2[23:16]) : (p >= 16 ? 8 : p % 8);
        addr = (op == LOAD ? int'(rs2[15:0]) : 0) + issued[p];
        if (accepted == 0 || issued[p] >= read_total[p] ||
            vif.bank_read_bank_id[p] !== `BB_BANK_ID_W'(bank_id) ||
            vif.bank_read_group_id[p] !== `BB_GROUP_ID_W'(group_id) ||
            vif.bank_read_req_addr[p] !== 16'(addr) ||
            vif.bank_read_rob_id[p] !== `BB_ROB_ID_W'(idx))
          `uvm_fatal("CUBE", $sformatf("Command %0d unexpected read p%0d row %0d", idx, p, issued[p]
                     ))
        if (!stall && op == MXMM && p < 16 && issued[p] != 0 && cycle != last_read[p] + 1)
          `uvm_fatal("CUBE", $sformatf("Command %0d read bubble on port %0d", idx, p))
        last_read[p] = cycle;
        issued[p]++;
      end
      if (any_request && blocked_request) skewed_reads++;
    endfunction

    function void check_write();
      bit scale;
      bit [15:0] addr;
      bit [7:0] group_id;
      if (vif.bank_write_resp_valid[0] && vif.bank_write_resp_ready[0]) write_acked++;
      if (vif.bank_write_req_valid[0] && vif.bank_write_req_ready[0]) begin
        scale = op == QUANTIZE && written == write_total - 1;
        addr = scale ? rs2[31:16] : rs2[15:0] + 16'(written);
        group_id = op == QUANTIZE ? (scale ? rs2[47:40] : rs2[39:32]) : rs2[23:16];
        if (accepted == 0 || written >= write_total ||
            vif.bank_write_bank_id[0] !== `BB_BANK_ID_W'(op == QUANTIZE ? 5 : 3) ||
            vif.bank_write_rob_id[0] !== `BB_ROB_ID_W'(idx) ||
            vif.bank_write_group_id[0] !== `BB_GROUP_ID_W'(group_id) ||
            vif.bank_write_req_addr[0] !== addr ||
            vif.bank_write_req_mask[0] !== (scale ? 16'h000f : 16'hffff) ||
            vif.bank_write_req_data[0] !== data_word(
                18, written
            ))
          `uvm_fatal("CUBE", $sformatf(
                     "Command %0d write %0d mismatch: got %032h at group %0d row %0d mask %04h",
                     idx,
                     written,
                     vif.bank_write_req_data[0],
                     vif.bank_write_group_id[0],
                     vif.bank_write_req_addr[0],
                     vif.bank_write_req_mask[0]
                     ))
        written++;
        ack_cycle = cycle + (stall ? 5 : 0);
        if (stall) delayed_writes++;
      end
    endfunction

    function void check_completion();
      if (accepted == 0 || written != write_total || write_acked != written ||
          vif.cmd_req_ready || !vif.status_running ||
          vif.cmd_resp_bits_rob_id !== `BB_ROB_ID_W'(idx))
        `uvm_fatal("CUBE", $sformatf(
                   "Command %0d completed before all writes were acknowledged", idx))
      foreach (issued[p])
      if (issued[p] != read_total[p] || returned[p] != issued[p])
        `uvm_fatal("CUBE", $sformatf(
                   "Command %0d completed with unfinished reads on port %0d", idx, p))
    endfunction
  endclass

  class cube_latency_test extends cube_ball_test;
    `uvm_component_utils(cube_latency_test)

    function new(string name, uvm_component parent);
      super.new(name, parent);
    endfunction

    virtual task run_cases();
      bit measured_load;
      for (idx = 0; idx < cube_ref_count(); idx++) begin
        if (cube_ref_command(idx, 3) != 0) continue;
        run_command();
        if (op == MXMM && (rs2[25] || vif.cmd_req_bits_iter != (rs2[24] ? 2 : 1))) continue;
        if (op == LOAD && measured_load) continue;
        if (op == LOAD) measured_load = 1;
        report_performance();
      end
    endtask
  endclass

  class cube_throughput_test extends cube_ball_test;
    `uvm_component_utils(cube_throughput_test)

    function new(string name, uvm_component parent);
      super.new(name, parent);
    endfunction

    virtual task run_cases();
      for (idx = 0; idx < cube_ref_count(); idx++) begin
        if (cube_ref_command(idx, 3) != 0) continue;
        if (!(cube_ref_command(idx, 0) inside {CLEAR, MXMM})) continue;
        if ((cube_ref_command(idx, 2) & 64'h2000000) != 0) continue;
        run_command();
        if (op == MXMM && read_total[0] == 16) report_performance();
      end
    endtask
  endclass
endpackage
