// Include in the VCS testbench only. The ELF supplies both retired PC markers.
localparam int ActivityWarmupCycles = 4096;
localparam int ActivitySampleCycles = 8192;
logic [P.XLEN-1:0] ActivityStartPC, ActivityEndPC;
time ActivityStartTime, ActivityStopTime;
int ActivityAge;
string ActivityFile;
bit ActivityRequested, ActivityStarted, ActivityFinished;

initial begin
  ActivityRequested = $value$plusargs("XqActivityFile=%s", ActivityFile);
  if (ActivityRequested) begin
    if (!$value$plusargs("XqActivityStart=%h", ActivityStartPC) ||
        !$value$plusargs("XqActivityEnd=%h", ActivityEndPC) ||
        ActivityStartPC == ActivityEndPC)
      $fatal(1, "A core activity run requires distinct start and end PCs");
  end
end

always @(posedge clk) begin
  if (ActivityRequested && !reset) begin
    if (!ActivityStarted && dut.core.InstrValidM && !dut.core.StallW &&
        !dut.core.FlushW && dut.core.PCM == ActivityStartPC) begin
      ActivityStarted = 1;
      ActivityAge = 0;
    end else if (ActivityStarted && !ActivityFinished) begin
      if (dut.core.InstrValidM && !dut.core.StallW && !dut.core.FlushW &&
          dut.core.PCM == ActivityEndPC)
        $fatal(1, "Kernel finished before the bounded activity window closed");
      ActivityAge = ActivityAge + 1;
      if (ActivityAge == ActivityWarmupCycles) begin
        ActivityStartTime = $time;
        $dumpfile(ActivityFile);
        $dumpvars(0, dut.core);
      end else if (ActivityAge == ActivityWarmupCycles + ActivitySampleCycles) begin
        ActivityStopTime = $time;
      end else if (ActivityAge == ActivityWarmupCycles + ActivitySampleCycles + 1) begin
        // Preserve the clock transition past the end of the requested window.
        $dumpoff;
        $dumpflush;
        ActivityFinished = 1;
        $display("CVW_ACTIVITY_DONE start_ns=%0d stop_ns=%0d", ActivityStartTime, ActivityStopTime);
      end
    end
  end
end
