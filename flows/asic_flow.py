"""
Open-source ASIC flow (Yosys + OpenROAD, Nangate45 / FreePDK45) for the scan-lane
variants. Synthesis -> floorplan -> global placement -> repair_design -> CTS ->
repair_timing -> detailed placement -> global routing -> detailed routing (TritonRoute) ->
parasitic extraction (OpenRCX); timing, area and power are reported with the extracted
parasitics. No power grid: signal routing only.

Usage: python -m flows.asic_flow [period_ns ...]          (default: 2.5)
  env ASIC_BIN (dir with yosys/openroad), NANGATE45 (ORFS platforms/nangate45 dir)
Writes results/asic_nangate45.json (one entry per variant and clock period).
"""
from __future__ import annotations
import json
import os
import re
import shutil
import subprocess
import sys
import time

from flows.synth_yosys import JOBS, RTL
from scan.paths import RESULTS, BUILD as _BUILD

BIN = os.environ.get("ASIC_BIN") or os.path.dirname(shutil.which("openroad") or "/usr/bin/openroad")
PDK = os.environ.get("NANGATE45", "")     # OpenROAD-flow-scripts: flow/platforms/nangate45
LIB = f"{PDK}/lib/NangateOpenCellLibrary_typical.lib"
BUILD = os.path.join(_BUILD, "asic")
SCAN = [j for j in JOBS if j["name"].startswith("scan_")]
ACTIVITY = 0.125      # input toggle rate (same default as the Quartus power analysis)


def synth(job, period, d):
    net = os.path.join(d, "netlist.v")
    chp = " ".join(f"-set {k} {v}" for k, v in job["params"].items())
    ys = (f"read_verilog -defer {' '.join(os.path.join(RTL, s) for s in job['src'])}\n"
          f"chparam {chp} {job['top']}\n"
          f"synth -flatten -top {job['top']}\n"
          f"dfflibmap -liberty {LIB}\n"
          f"abc -D {int(period * 1000)} -liberty {LIB} -dont_use AOI211_X1 -dont_use OAI211_X1\n"
          "opt_clean -purge\n"
          "hilomap -singleton -hicell LOGIC1_X1 Z -locell LOGIC0_X1 Z\n"
          "setundef -zero\nsplitnets -ports\nopt_clean -purge\n"
          f"stat -liberty {LIB}\n"
          f"write_verilog -noattr -noexpr -nohex -nodec {net}\n")
    open(os.path.join(d, "synth.ys"), "w").write(ys)
    subprocess.run([f"{BIN}/yosys", "-q", "-l", os.path.join(d, "synth.log"), "-s", os.path.join(d, "synth.ys")],
                   check=True)
    return net


def pnr(job, period, d, net):
    tcl = f"""
set_thread_count {os.environ.get("OR_THREADS", "6")}
read_lef {PDK}/lef/NangateOpenCellLibrary.tech.lef
read_lef {PDK}/lef/NangateOpenCellLibrary.macro.mod.lef
read_liberty {LIB}
read_verilog {net}
link_design {job['top']}
create_clock -name clk -period {period} [get_ports clk]
set io [expr {{0.2 * {period}}}]
set_input_delay $io -clock clk [delete_from_list [all_inputs] [get_ports clk]]
set_output_delay $io -clock clk [all_outputs]
set_load 0.005 [all_outputs]
set_driving_cell -lib_cell BUF_X2 -pin Z [delete_from_list [all_inputs] [get_ports clk]]
source {PDK}/setRC.tcl
initialize_floorplan -utilization 45 -aspect_ratio 1 -core_space 4 -site FreePDK45_38x28_10R_NP_162NW_34O
source {PDK}/make_tracks.tcl
place_pins -hor_layers metal3 -ver_layers metal4
global_placement -density 0.65
estimate_parasitics -placement
repair_design
detailed_placement
clock_tree_synthesis -root_buf CLKBUF_X3 -buf_list CLKBUF_X3 -sink_clustering_enable
set_propagated_clock [all_clocks]
estimate_parasitics -placement
repair_timing -setup
detailed_placement
check_placement
set_routing_layers -signal metal2-metal10 -clock metal2-metal10
global_route -allow_congestion
filler_placement {{FILLCELL_X1 FILLCELL_X2 FILLCELL_X4 FILLCELL_X8 FILLCELL_X16 FILLCELL_X32}}
detailed_route -output_drc {d}/route.drc -bottom_routing_layer metal2 -top_routing_layer metal10 -droute_end_iter 20 -verbose 0
extract_parasitics -ext_model_file {PDK}/rcx_patterns.rules
set_power_activity -input -activity {ACTIVITY}
puts "RES wns [sta::worst_slack -max]"
puts "RES tns [sta::total_negative_slack -max]"
report_checks -path_delay max -to [all_registers -data_pins] -fields {{slew cap}} -digits 3
report_design_area
report_power
puts "RES done"
exit
"""
    open(os.path.join(d, "pnr.tcl"), "w").write(tcl)
    return pnr_run(d)


def pnr_run(d):
    """Runs d/pnr.tcl and returns the log."""
    log = os.path.join(d, "pnr.log")
    with open(log, "w") as f:
        p = subprocess.Popen([f"{BIN}/openroad", "-no_init", "-exit", os.path.join(d, "pnr.tcl")],
                             stdout=f, stderr=subprocess.STDOUT)
        # ponytail: with set_thread_count this OpenROAD build can spin forever at exit; the RES done marker is
        # the last output, so the process is killed once it is in the log. Drop if a newer build exits cleanly.
        # ponytail: TritonRoute hung for hours on the 16-bit lane at 2.5 ns, so each run gets 45 minutes.
        start = time.time()
        while p.poll() is None and "RES done" not in open(log).read() and time.time() - start < 2700:
            time.sleep(5)
        p.kill()
        p.wait()
    txt = open(log).read()
    if "RES done" not in txt:
        raise RuntimeError(f"OpenROAD failed, see {log}")
    return txt


def parse(txt, synth_log):
    f = lambda pat, s=txt: float(re.search(pat, s).group(1))
    wns = min(0.0, f(r"RES wns (-?[\d.eE+-]+)"))
    tot = re.search(r"^Total\s+([\d.eE+-]+)\s+([\d.eE+-]+)\s+([\d.eE+-]+)\s+([\d.eE+-]+)", txt, re.M)
    return {"synth_area_um2": f(r"Chip area for (?:top )?module.*?:\s*([\d.]+)", synth_log),
            "design_area_um2": f(r"Design area ([\d.]+) u\^2"),
            "utilization": f(r"Design area [\d.]+ u\^2 ([\d.]+)% utilization") / 100,
            "wns_ns": wns, "tns_ns": f(r"RES tns (-?[\d.eE+-]+)"),
            "power_internal_w": float(tot.group(1)), "power_switching_w": float(tot.group(2)),
            "power_leakage_w": float(tot.group(3)), "power_total_w": float(tot.group(4))}


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("scan_")]
    only = [a for a in sys.argv[1:] if a.startswith("scan_")]
    periods = [float(p) for p in args] or [2.5]
    out_p = os.path.join(RESULTS, "asic_nangate45.json")
    res = json.load(open(out_p))["results"] if os.path.exists(out_p) else []
    for period in periods:
        for job in [j for j in SCAN if not only or j["name"] in only]:
            d = os.path.join(BUILD, f"{job['name']}_T{period}")
            os.makedirs(d, exist_ok=True)
            net = synth(job, period, d)
            try:
                r = parse(pnr(job, period, d, net), open(os.path.join(d, "synth.log")).read())
            except RuntimeError as e:
                print(f"SKIP {job['name']} T{period}: {e}", flush=True)
                continue
            drc = os.path.join(d, "route.drc")
            r["drc_violations"] = open(drc).read().count("violation type") if os.path.exists(drc) else 0
            r.update(name=job["name"], params=job["params"], period_ns=period,
                     fmax_mhz=1000 / (period - r["wns_ns"]),
                     energy_pj_per_cycle=r["power_total_w"] * period * 1e3)
            print(json.dumps(r), flush=True)
            res = [x for x in res if not (x["name"] == r["name"] and x["period_ns"] == period)] + [r]
            json.dump({"pdk": "Nangate45 (FreePDK45), typical corner", "flow": "Yosys + OpenROAD, detailed route + OpenRCX extraction",
                       "input_activity": ACTIVITY, "results": res}, open(out_p, "w"), indent=2)
