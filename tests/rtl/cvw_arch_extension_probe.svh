// Include in the pinned CV-Wally testbench. These counters span the whole
// reference-checked test; firmware reports the separate timed kernel window.
longint unsigned XqReadBeats, XqWriteBeats, XqLoopSetups, XqLoopBackedges;
longint unsigned XqPrefetchIssued, XqPrefetchFilled, XqPrefetchUseful, XqBranchRedirectCycles;
always @(posedge clk) begin
  if (reset) begin
    XqReadBeats <= 0;
    XqWriteBeats <= 0;
    XqLoopSetups <= 0;
    XqLoopBackedges <= 0;
    XqPrefetchIssued <= 0;
    XqPrefetchFilled <= 0;
    XqPrefetchUseful <= 0;
    XqBranchRedirectCycles <= 0;
  end else begin
    if (dut.core.LSUHTRANS[1] && dut.core.LSUHREADY) begin
      if (dut.core.LSUHWRITE) XqWriteBeats <= XqWriteBeats + 1;
      else                   XqReadBeats <= XqReadBeats + 1;
    end
    // Count a cycle once if either prediction correction requests a flush.
    // Exclude cycles where an older trap, return or CSR/fence wins.
    if ((dut.core.BPWrongE || dut.core.BPRedirectD) &&
        !(dut.core.TrapM || dut.core.RetM || dut.core.CSRWriteFenceM))
      XqBranchRedirectCycles <= XqBranchRedirectCycles + 1;
`ifdef CVW_XQLOOP
    if (dut.core.ifu.xqloop.SetupE && dut.core.InstrValidE && !dut.core.StallE && !dut.core.FlushM)
      XqLoopSetups <= XqLoopSetups + 1;
    if (dut.core.ifu.xqloop.LoopRepeatE) XqLoopBackedges <= XqLoopBackedges + 1;
`endif
`ifdef CVW_XQSTREAM
    if (dut.core.lsu.bus.dcache.ahbcacheinterface.xqstreamgen.Issued) XqPrefetchIssued <= XqPrefetchIssued + 1;
    if (dut.core.lsu.bus.dcache.ahbcacheinterface.xqstreamgen.Filled) XqPrefetchFilled <= XqPrefetchFilled + 1;
    if (dut.core.lsu.bus.dcache.ahbcacheinterface.xqstreamgen.Useful) XqPrefetchUseful <= XqPrefetchUseful + 1;
`endif
  end
end

always @(negedge clk)
  if (EndTest)
    $display("CVW_ARCH setup=%0d backedges=%0d issued=%0d filled=%0d useful=%0d read_beats=%0d write_beats=%0d branch_redirect_cycles=%0d",
             XqLoopSetups, XqLoopBackedges, XqPrefetchIssued, XqPrefetchFilled,
             XqPrefetchUseful, XqReadBeats, XqWriteBeats, XqBranchRedirectCycles);
