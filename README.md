# cpot-scan: shifting instead of multiplying in the selective scan of Mamba-2

Code, RTL and raw results of the paper *Shifting as an Alternative to Multiplication in
Hardware Accelerators for Recurrent LLMs*.

The selective scan of a state space model multiplies every state element by a decay
$\bar A_t\in(0,1)$ at every token. This repository replaces that multiplier with a
**complementary power of two (CPoT)**, $\bar A_t h \approx h - (h \gg k)$, and shows what the
integer state needs for it to work (32 bits, 10 guard bits, rounded shifts). It contains:

* a bit-exact Python reference model of the scan lane, used both to verify the RTL and to run
  the models with the hardware arithmetic;
* the Verilog lane (CPoT, Q1.15 and Q0.8 multiplier baselines, legacy 16-bit state);
* the accuracy experiments (numerics, models trained with the lane arithmetic, pretrained
  Mamba-2 130M to 1.3B without retraining);
* the hardware flows (Icarus verification, Yosys, Quartus, OpenROAD/Nangate45, power with
  real-data activity) and the on-board test for a Terasic DE0-CV;
* every result the paper reports, as JSON in `results/`, and the script that turns them into
  the paper's tables (`scripts/paper_assets.py`).

## Layout

```
rtl/            scan_lane.v (parameters: STATE_W, GUARD, ROUND, DECAY, A_FRAC), adder_tree.v
tb/             tb_scan.v, driven by flows/verify_rtl.py
board/          scan_bench.v: at-speed bench (PLL, ROM, checker, JTAG) for the DE0-CV; sim/ stubs
scan/           golden.py (bit-exact reference), mamba2.py (quantized Mamba-2 block), paths.py
experiments/    numerics.py, train_ablation.py, merge_seeds.py, ptq_mamba2.py, ptq_stats.py
flows/          verify_rtl, synth_yosys, synth_quartus, quartus_power, fpga_power_real,
                asic_flow, asic_power_real, board_bench
scripts/        download_ptq.sh, paper_assets.py
results/        raw results (JSON) and the real Mamba-2 1.3B vectors used on the board
```

Every script runs as a module from the repository root, for example
`python -m flows.verify_rtl`. Tool outputs go to `build/` and downloads to `data/`
(both ignored by git, both relocatable with `CPOT_BUILD` and `CPOT_DATA`).

## Quick check (no FPGA, no GPU)

```
pip install -r requirements.txt
make test          # golden-model self-test, RTL vs golden model, whole board bench in Icarus
```

`make test` needs [Icarus Verilog](https://steveicarus.github.io/iverilog/) on `PATH`
(or `IVL_ROOT` pointing to its prefix). Expected output: 0 mismatches on 8,192 lane outputs.

## Reproducing the results

| Paper item | Command | Output | Needs |
|---|---|---|---|
| Dead zone, SQNR, impulse response | `make numerics` | `long_range_results.json` | CPU |
| Models trained with the lane arithmetic | `make ablation` | `ablation_*.json` | GPU |
| Pretrained Mamba-2, LAMBADA and WikiText-2 | `scripts/download_ptq.sh && make ptq ptq-stats` | `ptq_*.json`, `ptq_stats.json` | GPU, ~6 GB |
| Decay distribution of pretrained Mamba-2 (Fig. 1a) | `python -m experiments.ptq_mamba2 abar` | `abar_stats.json` | GPU, after `download_ptq.sh` |
| RTL verification | `make verify` | `rtl_verification.json` | Icarus |
| FPGA resources and timing | `make quartus` | `quartus_dse.json` | Quartus Prime Lite |
| FPGA power, real-data activity | `make fpga-power` | `fpga_power_real.json` | Quartus |
| ASIC area, timing, energy | `make asic asic-power` | `asic_nangate45.json`, `asic_power_real.json` | Yosys, OpenROAD, Nangate45 |
| On-board test | `make board` | `board_de0cv.json` | DE0-CV, USB-Blaster |
| Paper tables, macros and figure data | `python -m scripts.paper_assets OUT_DIR` | `OUT_DIR/*.tex`, `OUT_DIR/*.dat` | |

Tools used for the paper: Icarus Verilog 12.0, Quartus Prime Lite 25.1std, Yosys and OpenROAD
from OpenROAD-flow-scripts with the Nangate45 platform, PyTorch 2.10 on an NVIDIA RTX PRO 6000.
Environment variables: `QUARTUS_BIN`, `QUARTUS_BUILD` (with a Windows Quartus under WSL it must
be a `/mnt/c` path), `ASIC_BIN`, `NANGATE45`, `YOSYS`, `IVL_ROOT`.

## License

MIT, see `LICENSE`. If you use this code, please cite the paper (`CITATION.cff`).
