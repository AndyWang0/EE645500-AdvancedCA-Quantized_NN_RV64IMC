  // Include in CVW's testbench module; out of the synthesized core.
  longint unsigned fetch_spill_cycles;

  always @(posedge clk)
    if (reset)
      fetch_spill_cycles <= 0;
    else if (dut.core.ifu.SelSpillNextF && !dut.core.ifu.IFUCacheBusStallF)
      fetch_spill_cycles <= fetch_spill_cycles + 1;

  always @(negedge clk)
    if (EndTest)
      $display("CVW_FETCH_SPILL cycles=%0d", fetch_spill_cycles);
