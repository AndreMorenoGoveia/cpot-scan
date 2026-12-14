# Reproduce the results in results/. Run from the repository root.
PY ?= python3

.PHONY: test verify board-sim numerics ablation ptq ptq-stats yosys quartus asic asic-power fpga-power board

test: verify board-sim                       ## RTL against the golden model (needs iverilog)
	$(PY) -m scan.golden

verify:                                      ## results/rtl_verification.json
	$(PY) -m flows.verify_rtl
board-sim:                                   ## whole on-board bench in Icarus, no board needed
	$(PY) -m flows.board_bench sim

numerics:                                    ## E1-E4, results/long_range_results.json (CPU)
	$(PY) -m experiments.numerics
ablation:                                    ## trained models S0-S6, results/ablation_*.json (GPU)
	$(PY) -m experiments.train_ablation
ptq:                                         ## pretrained Mamba-2, results/ptq_*.json (GPU, run scripts/download_ptq.sh first)
	$(PY) -m experiments.ptq_mamba2 prep && $(PY) -m experiments.ptq_mamba2 run
ptq-stats:                                   ## paired tests, results/ptq_stats.json
	$(PY) -m experiments.ptq_stats

yosys:                                       ## results/yosys_dse.json
	$(PY) -m flows.synth_yosys
quartus:                                     ## results/quartus_dse.json (QUARTUS_BIN)
	$(PY) -m flows.synth_quartus
asic:                                        ## results/asic_nangate45.json (ASIC_BIN, NANGATE45)
	$(PY) -m flows.asic_flow 2.5 4.0
asic-power:                                  ## results/asic_power_real.json, real-data input activity
	$(PY) -m flows.asic_power_real
fpga-power:                                  ## results/fpga_power_real.json (QUARTUS_BIN, QUARTUS_BUILD)
	$(PY) -m flows.fpga_power_real
board:                                       ## DE0-CV at speed, results/board_de0cv.json (board on USB-Blaster)
	$(PY) -m flows.board_bench build && $(PY) -m flows.board_bench run
