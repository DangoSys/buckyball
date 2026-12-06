class aer_scoreboard extends uvm_component;
  `uvm_component_utils(aer_scoreboard)

  function new(string name, uvm_component parent);
    super.new(name, parent);
  endfunction

  function void check_counts(bit [127:0] beat0, bit [127:0] beat2, int unsigned exp_c0,
                             int unsigned exp_total);
    if (beat0[31:0] !== exp_c0) begin
      `uvm_error("AER_SB", $sformatf("class[0] mismatch: got=%0d exp=%0d", beat0[31:0], exp_c0))
    end else begin
      verification_pkg::evidence::checks++;
    end
    if (beat2[127:96] !== exp_total) begin
      `uvm_error("AER_SB", $sformatf("output_spikes mismatch: got=%0d exp=%0d", beat2[127:96],
                                     exp_total))
    end else begin
      verification_pkg::evidence::checks++;
    end
  endfunction
endclass
