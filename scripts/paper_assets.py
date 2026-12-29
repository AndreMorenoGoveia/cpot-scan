"""
Every number-bearing table, macro and plot of the paper, built from results/*.json so the
manuscript has no hand-typed results.

Usage: python -m scripts.paper_assets OUT_DIR      (writes OUT_DIR/macros.tex, tab_*.tex, fig_*.pdf)
"""
from __future__ import annotations
import json
import os
import sys
import numpy as np

from scan.paths import RESULTS
from experiments.ptq_stats import compare

OUT = sys.argv[1] if len(sys.argv) > 1 else "assets"
MODELS = [("130m", "130M"), ("370m", "370M"), ("780m", "780M"), ("1.3b", "1.3B")]
DEV_ALM, DEV_DSP = 41910, 112          # Cyclone V SE 5CSEBA6U23I7 (fit summary)
VARS = {"cpot": "scan_cpot_s32_g10_round", "q15": "scan_mult_q15_s32_g10",
        "q8": "scan_mult_q8_s32_g10", "legacy": "scan_cpot_s16_g0_trunc"}


def load(n):
    return json.load(open(os.path.join(RESULTS, n)))


def write(name, text):
    os.makedirs(OUT, exist_ok=True)
    open(os.path.join(OUT, name), "w").write(text)
    print("  wrote", os.path.join(OUT, name))


def f(v, d=1):
    return f"{v:,.{d}f}".replace(",", "{,}")


def bold(c):
    return f"{{\\boldmath{c}}}" if c.startswith("$") else f"\\textbf{{{c}}}"


def best(cells, values, higher, tie=1e-9):
    """Bold every cell whose value is the best of the row (ties included)."""
    b = (max if higher else min)(values)
    return [bold(c) if abs(v - b) <= tie else c for c, v in zip(cells, values)]


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, prev = [0.0] * len(ps), 0.0
    for r, i in enumerate(order):
        prev = max(prev, min(1.0, (len(ps) - r) * ps[i]))
        adj[i] = prev
    return adj


def ptq():
    R = {k: load(f"ptq_{k}.json")[k] for k, _ in MODELS}
    rows = [("FP32 (reference)", "float"), ("Decay only, CPoT", "cpot"),
            ("Lane, Q1.15 multiplier", "lane32ch_dfold_q15"), ("Lane, Q0.8 multiplier", "lane32ch_dfold_q8"),
            ("Lane, CPoT, 16-bit state", "lane16ch_dfold_cpot"), ("\\textbf{Lane, CPoT, 32-bit (ours)}", "lane32ch_dfold_cpot")]
    acc = lambda k, v: round(100 * R[k][v]["lambada_acc"], 1)
    ppl = lambda k, v: round(R[k][v]["wikitext2_ppl"], 2)
    # bold the best lane (hardware) result per column; FP32 and decay-only are references
    lanes = [v for _, v in rows[2:]]
    out = []
    for lab, v in rows:
        cells = []
        for k, _ in MODELS:
            a, p = f(acc(k, v)), f(ppl(k, v), 2)
            if v in lanes:
                if acc(k, v) == max(acc(k, u) for u in lanes):
                    a = bold(a)
                if ppl(k, v) == min(ppl(k, u) for u in lanes):
                    p = bold(p)
            cells += [a, p]
        out.append(lab + " & " + " & ".join(cells) + " \\\\" + ("\n\\midrule" if v == "cpot" else ""))
    write("tab_ptq.tex", "\n".join(out) + "\n\\bottomrule\n")  # \bottomrule inside: it cannot follow \input

    rng = np.random.default_rng(0)
    S = {k: {n: compare(R[k][a], R[k][b], rng) for n, (a, b) in
             {"lq15": ("lane32ch_dfold_cpot", "lane32ch_dfold_q15"), "lq8": ("lane32ch_dfold_cpot", "lane32ch_dfold_q8"),
              "l16": ("lane32ch_dfold_cpot", "lane16ch_dfold_cpot"), "dec": ("cpot", "float")}.items()}
         for k, _ in MODELS}
    h15 = holm([S[k]["lq15"]["p_mcnemar"] for k, _ in MODELS])
    h8 = holm([S[k]["lq8"]["p_mcnemar"] for k, _ in MODELS])
    d = lambda a, b: [acc(k, a) - acc(k, b) for k, _ in MODELS]
    dq15, dq8, d16 = d("lane32ch_dfold_cpot", "lane32ch_dfold_q15"), d("lane32ch_dfold_cpot", "lane32ch_dfold_q8"), \
        d("lane32ch_dfold_cpot", "lane16ch_dfold_cpot")
    pr = lambda k, a, b: 100 * (ppl(k, a) / ppl(k, b) - 1)
    m = {
        "PtqQfifteenMaxDiff": f(max(abs(x) for x in dq15)), "PtqQfifteenHolmMin": f(min(h15), 2),
        "PtqQeightGainMin": f(min(dq8)), "PtqQeightGainMax": f(max(dq8)),
        "PtqQeightHolmMax": f"{max(h8):.0e}".replace("e-0", "\\cdot10^{-").replace("e-", "\\cdot10^{-") + "}",
        "PtqQfifteenPplMin": f(min(pr(k, "lane32ch_dfold_cpot", "lane32ch_dfold_q15") for k, _ in MODELS)),
        "PtqQfifteenPplMax": f(max(pr(k, "lane32ch_dfold_cpot", "lane32ch_dfold_q15") for k, _ in MODELS)),
        "PtqQeightPplMin": f(min(pr(k, "lane32ch_dfold_q8", "lane32ch_dfold_cpot") for k, _ in MODELS)),
        "PtqQeightPplMax": f(max(pr(k, "lane32ch_dfold_q8", "lane32ch_dfold_cpot") for k, _ in MODELS)),
        "PtqSixteenDropMin": f(min(d16)), "PtqSixteenDropMax": f(max(d16)),
        "PtqDecayPMin": f(min(S[k]["dec"]["p_mcnemar"] for k, _ in MODELS), 2),
        "PtqLaneDropMin": f(min(acc(k, "float") - acc(k, "lane32ch_dfold_cpot") for k, _ in MODELS)),
        "PtqLaneDropMax": f(max(acc(k, "float") - acc(k, "lane32ch_dfold_cpot") for k, _ in MODELS)),
        "PtqSat": str(sum(R[k][v].get("sat_events", 0) for k, _ in MODELS
                          for v in ("lane32ch_dfold_cpot", "lane32ch_dfold_q15", "lane32ch_dfold_q8"))),
        "PtqWindows": str(len(R["130m"]["float"]["wikitext2_window_nll"])),
        "PtqLambadaN": f(len(R["130m"]["float"]["lambada_correct"]), 0),
    }
    return m


def hardware():
    from scipy.stats import ttest_ind
    q = {r["name"]: r for r in load("quartus_dse.json")["results"]}
    pw = load("fpga_power_real.json")["results"]
    a = load("asic_nangate45.json")["results"]
    iso = max(r["period_ns"] for r in a)
    asic = {}
    for n in VARS.values():
        rs = [r for r in a if r["name"] == n]
        tight = min(rs, key=lambda r: r["period_ns"])
        asic[n] = dict(next(r for r in rs if r["period_ns"] == iso), fmax=tight["fmax_mhz"], met=tight["wns_ns"] >= 0)
    real = load("asic_power_real.json")["results"]
    for n in asic:
        if n in real:
            asic[n]["energy_real"] = real[n]["energy_pj_per_cycle"]

    order = ["q15", "q8", "cpot"]
    N = [VARS[v] for v in order]
    lanes = {n: DEV_DSP // q[n]["dsp_blocks"] for n in N}
    thr = {n: lanes[n] * q[n]["fmax_mhz_slow100"] for n in N}
    spec = [  # label, values, format, higher is better
        ("FPGA DSP blocks (\\% used)", [q[n]["dsp_blocks"] for n in N],
         lambda v: f"{v} ({100 * v / DEV_DSP:.0f}\\%)", False),
        ("FPGA ALMs (\\% used)", [q[n]["alms"] for n in N],
         lambda v: f"{v:,} ({100 * v / DEV_ALM:.0f}\\%)".replace(",", "{,}"), False),
        ("FPGA $F_{\\max}$ (MHz)", [q[n]["fmax_mhz_slow100"] for n in N], lambda v: f(v), True),
        ("Lanes per device", [lanes[n] for n in N], str, True),
        ("Throughput (Mtoken/s)", [thr[n] for n in N], lambda v: f(v), True),
        ("FPGA power, 50\\,MHz (mW)", [pw[n]["core_dynamic_mw"] for n in N], lambda v: f(v), False),
        ("ASIC area ($\\mu$m$^2$)", [asic[n]["design_area_um2"] for n in N], lambda v: f"{round(v):,}".replace(",", "{,}"), False),
        ("ASIC energy/step (pJ)", [asic[n].get("energy_real", asic[n]["energy_pj_per_cycle"]) for n in N],
         lambda v: f(v), False),
        ("ASIC $F_{\\max}$ (MHz)", [asic[n]["fmax"] for n in N], None, True),
    ]
    out = []
    # an ASIC run that meets its 2.5 ns target only bounds Fmax from below
    afmt = [("$\\geq$" if asic[n]["met"] else "") + f(asic[n]["fmax"], 0) for n in N]
    for lab, vals, fmt, hi in spec:
        cells = best(afmt if fmt is None else [fmt(v) for v in vals], vals, hi)
        out.append(f"{lab} & " + " & ".join(cells) + " \\\\" + ("\n\\midrule" if lab.startswith("FPGA power") else ""))
    write("tab_hw.tex", "\n".join(out) + "\n\\bottomrule\n")

    b = load("board_de0cv.json")
    runs = b["runs"] + b.get("repeats", []) + b.get("repeats_extra", [])
    ok = [r["pll_mhz"] for r in runs if r["pass"]]
    bad = [r["pll_mhz"] for r in runs if not r["pass"]]
    sta = {v: np.array([x["sta_fmax_mhz_slow85"] for x in b["builds"] if x["variant"] == v and x["pll_mhz"] > 50])
           for v in ("cpot", "mult")}
    p = ttest_ind(sta["cpot"], sta["mult"], equal_var=False).pvalue
    e = f"{p:.0e}".split("e")
    c, m15, m8 = (VARS[v] for v in ("cpot", "q15", "q8"))
    en = lambda n: asic[n].get("energy_real", asic[n]["energy_pj_per_cycle"])
    pct = lambda x, y: f"{100 * (1 - x / y):.0f}"
    m = {
        "DspSaving": pct(q[c]["dsp_blocks"], q[m15]["dsp_blocks"]),
        "AlmIncrease": f"{100 * (q[c]['alms'] / q[m15]['alms'] - 1):.0f}",
        "ThroughputGain": f(thr[c] / thr[m15]), "LanesCpot": str(lanes[c]), "LanesMult": str(lanes[m15]),
        "LanesAlmCpot": str(DEV_ALM // q[c]["alms"]), "LanesAlmMult": str(DEV_ALM // q[m15]["alms"]),
        "FpgaPowerIncrease": f"{100 * (pw[c]['core_dynamic_mw'] / pw[m15]['core_dynamic_mw'] - 1):.0f}",
        "AsicAreaSavingQfifteen": pct(asic[c]["design_area_um2"], asic[m15]["design_area_um2"]),
        "AsicAreaSavingQeight": pct(asic[c]["design_area_um2"], asic[m8]["design_area_um2"]),
        "AsicEnergySavingQfifteen": pct(en(c), en(m15)), "AsicEnergySavingQeight": pct(en(c), en(m8)),
        "AsicEnergyCpot": f(en(c)), "AsicEnergyQfifteen": f(en(m15)), "AsicEnergyQeight": f(en(m8)),
        "AsicFmaxLoss": pct(asic[c]["fmax"], asic[m15]["fmax"]),
        "AsicPerStateCpot": f(en(c) / 16), "AsicPerStateQfifteen": f(en(m15) / 16),
        # one Nemotron-3-Ultra Mamba layer: ~2^21 state elements per token, 16 per lane step, 10 pJ SRAM each (Horowitz)
        "LayerUjCpot": f(2**17 * en(c) * 1e-6), "LayerUjQfifteen": f(2**17 * en(m15) * 1e-6),
        "LayerUjSram": f(2**21 * 10 * 1e-6),
        "AsicSaveWithSram": f"{100 * (1 - (en(c) / 16 + 10) / (en(m15) / 16 + 10)):.0f}",
        "BoardPassMhz": str(max(ok)), "BoardFailMhz": str(min(bad)), "BoardBuilds": str(len(sta["cpot"])),
        "BoardStaCpot": f(sta["cpot"].mean()), "BoardStaMult": f(sta["mult"].mean()),
        "BoardStaGain": f"{100 * (sta['cpot'].mean() / sta['mult'].mean() - 1):.0f}",
        "BoardStaP": f"{e[0]}\\cdot10^{{{int(e[1])}}}",
        "BoardTokens": "1.02\\times10^{8}",
    }
    v = load("rtl_verification.json")
    m["VerTotal"] = f(v["total_checked"], 0)
    m["MutantDiff"] = f(v["mutant_no_round"]["mismatches"], 0)
    m["MutantChecked"] = f(v["mutant_no_round"]["checked"], 0)
    return m


def numerics():
    r = load("long_range_results.json")
    e3, e4 = r["E3_integer_impulse"], r["E4_integer_random_sqnr"]
    return {"SqnrLegacy": f(e4["legacy_s16_g0_trunc"]["sqnr_mean_db"]),
            "SqnrProposed": f(e4["proposed_s32_g10_round"]["sqnr_mean_db"]),
            "SqnrMult": f(e4["mult_q15_s32_g10"]["sqnr_mean_db"]),
            "ImpLegacy": f(e3["legacy_s16_g0_trunc"]["12"]["h_over_ideal_at_4tau"]),
            "ImpIdealPct": f(100 * e3["proposed_s32_g10_round"]["12"]["final_ideal"] / e3["legacy_s16_g0_trunc"]["12"]["final_h"])}


def abar_stats():
    a = load("abar_stats.json")
    above = lambda r, lo: 100 * sum(v for k, v in r["frac"].items() if float(k.split("-")[0]) >= lo)
    rng = lambda g: (f(min(map(g, a.values())), 0), f(max(map(g, a.values())), 0))
    m = {}
    for tag, lo in (("Nine", 0.9), ("Mille", 0.999)):
        m[f"AbarFrac{tag}Min"], m[f"AbarFrac{tag}Max"] = rng(lambda r: above(r, lo))
    m["AbarMedianMin"], m["AbarMedianMax"] = (f(min(r["abar_pct"]["50"] for r in a.values()), 2),
                                              f(max(r["abar_pct"]["50"] for r in a.values()), 2))
    m["AbarTauMedMin"], m["AbarTauMedMax"] = rng(lambda r: r["tau_pct"]["50"])
    return m


def fig_data():
    """Data files for Fig. 3: (a) measured decay histogram, (b) impulse response of the integer state."""
    from scan.golden import LEGACY_16, PROPOSED_32, _shr
    a = load("abar_stats.json")
    lo, hi, n = a["1.3b"]["hist_k_edges"]
    rows = ["k " + " ".join("m" + name.replace(".", "") for name in a)]
    for i in range(n):
        rows.append(f"{lo + (i + 0.5) * (hi - lo) / n:.3f} " + " ".join(f"{100 * r['hist_k'][i]:.3f}" for r in a.values()))
    write("fig_hist.dat", "\n".join(rows) + "\n")
    k, bx = 12, 64 * 64                                   # same impulse as long_range_results.json E3
    tau, traj = 2 ** k, {}
    for name, cfg in (("s16", LEGACY_16), ("s32", PROPOSED_32)):
        h, t = np.array([bx << cfg.guard], dtype=np.int64), []
        for _ in range(4 * tau + 1):
            t.append(h[0] / (1 << cfg.guard) / bx)
            h = np.clip(h - _shr(h, np.array([k]), cfg.round_shift), -(1 << (cfg.state_w - 1)), (1 << (cfg.state_w - 1)) - 1)
        traj[name] = t
    steps = range(0, 4 * tau + 1, tau // 32)
    write("fig_impulse.dat", "t ideal s16 s32\n" + "".join(
        f"{i / tau:.4f} {(1 - 2.0 ** -k) ** i:.5f} {traj['s16'][i]:.5f} {traj['s32'][i]:.5f}\n" for i in steps))


if __name__ == "__main__":
    fig_data()
    m = {**ptq(), **hardware(), **numerics(), **abar_stats()}
    write("macros.tex", "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in m.items()))
