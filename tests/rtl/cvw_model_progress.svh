// Testbench only; periodic reset-to-now counts, not an inference timing window.
initial begin
  forever begin
    #100000000;
    if (!reset) begin
      $display("CVW_MODEL_PROGRESS cycles=%0d instret=%0d pc=%h",
               dut.core.priv.priv.csr.counters.HPMCOUNTER_REGW[0],
               dut.core.priv.priv.csr.counters.HPMCOUNTER_REGW[2], dut.core.PCM);
      $fflush();
    end
  end
end
