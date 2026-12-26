"""
RTL vs. golden-model verification. Generates stimulus/expected vectors from
scan/golden.py, simulates rtl/scan_lane.v with Icarus Verilog and
requires 0 mismatches. Writes results/rtl_verification.json.

Usage: python -m flows.verify_rtl      (env IVL_ROOT: prefix holding bin/iverilog when it is not on PATH)
"""

from __future__ import annotations
import json
import os
import re
import shutil
import subprocess
import numpy as np

from scan.golden import ScanCfg, scan_lane_run, encode_cpot, decode_cpot

from scan.paths import RTL, TB, RESULTS, BUILD as _BUILD
VEC = os.path.join(_BUILD, "tb", "vectors")
BUILD = os.path.join(_BUILD, "tb")


def ivl_cmds():
    if shutil.which("iverilog") and not os.environ.get("IVL_ROOT"):
        return ["iverilog"], ["vvp"]
    root = os.environ["IVL_ROOT"]     # prefix holding bin/iverilog when it is not on PATH
    lib = os.path.join(root, "lib", "x86_64-linux-gnu", "ivl")
    return ([os.path.join(root, "bin", "iverilog"), "-B", lib],
            [os.path.join(root, "bin", "vvp"), "-M", lib])


def hexw(v: int, bits: int) -> str:
    return format(int(v) & ((1 << bits) - 1), "0%dx" % ((bits + 3) // 4))


def pack_fields(fields) -> int:
    """fields: list of (value, bits) MSB first -> int."""
    out = 0
    for v, b in fields:
        out = (out << b) | (int(v) & ((1 << b) - 1))
    return out


def write_lines(path, lines):
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def simulate(tb: str, srcs, params: dict, tag: str) -> dict:
    iverilog, vvp = ivl_cmds()
    out = os.path.join(BUILD, tag + ".vvp")
    cmd = iverilog + ["-g2012", "-o", out, "-s", tb]
    for k, v in params.items():
        cmd += ["-P", f"{tb}.{k}={json.dumps(v) if isinstance(v, str) else v}"]
    cmd += [os.path.join(TB, tb + ".v")] + [os.path.join(RTL, s) for s in srcs]
    subprocess.run(cmd, check=True, cwd=TB)
    res = subprocess.run(vvp + [out], check=True, cwd=TB, capture_output=True, text=True).stdout
    line = [l for l in res.splitlines() if l.startswith("RESULT")][-1]
    checked = int(re.search(r"checked=(\d+)", line).group(1))
    mism = int(re.search(r"mismatches=(\d+)", line).group(1))
    r = {"test": tag, "checked": checked, "mismatches": mism}
    cyc = re.search(r"cycles=(\d+)", line)
    if cyc:
        r["cycles_per_matvec"] = int(cyc.group(1))
    print(f"  {tag:36s} checked={checked:6d} mismatches={mism}" + (f" cycles={r['cycles_per_matvec']}" if cyc else ""))
    return r


def test_scan(rng, cfg: ScanCfg, name, N=16, ns=4, T=512, rtl_round=None):
    """rtl_round overrides the RTL ROUND parameter only (mutation test: golden rounds, RTL truncates)."""
    toks, ys = [], []
    for _ in range(ns):
        x = rng.integers(-128, 128, size=T)
        b = rng.integers(-128, 128, size=(T, N))
        c = rng.integers(-128, 128, size=(T, N))
        abar = 1 - 10 ** rng.uniform(-3.5, -0.2, size=T)     # mostly long-memory decays
        abar[rng.random(T) < 0.15] = rng.uniform(0.02, 0.6)  # some fast-decay tokens
        m, k = encode_cpot(abar)
        j = rng.integers(0, 16, size=T)
        a_q15 = np.round(decode_cpot(m, k) * 32768).clip(0, 32767).astype(np.int64)
        if cfg.decay == "mult" and cfg.a_frac != 15:   # reduced-precision multiplier: the exact decay, rounded
            a_q15 = np.round(abar * (1 << cfg.a_frac)).clip(0, (1 << cfg.a_frac) - 1).astype(np.int64)
        y = scan_lane_run(x, b, c, m, k, j, a_q15, cfg)
        ys += [hexw(v, cfg.y_w) for v in y]
        for t in range(T):
            f = [(x[t], 8)] + [(v, 8) for v in b[t][::-1]] + [(v, 8) for v in c[t][::-1]]
            f += [(m[t], 1), (k[t], 4), (j[t], 4), (a_q15[t], 16)]
            toks.append(hexw(pack_fields(f), 8 + 16 * N + 25))
    tf, yf = (os.path.join(VEC, f"scan_{name}_{s}.hex") for s in ("tok", "y"))
    write_lines(tf, toks)
    write_lines(yf, ys)
    return simulate("tb_scan", ["scan_lane.v", "adder_tree.v"],
                    {"N": N, "STATE_W": cfg.state_w, "GUARD": cfg.guard,
                     "ROUND": int(cfg.round_shift if rtl_round is None else rtl_round), "DECAY": int(cfg.decay == "mult"), "A_FRAC": cfg.a_frac,
                     "Y_W": cfg.y_w, "NS": ns, "T": T, "TF": tf, "YF": yf}, f"scan_{name}")


def main():
    os.makedirs(VEC, exist_ok=True)
    os.makedirs(BUILD, exist_ok=True)
    rng = np.random.default_rng(2026)
    print("=== RTL vs golden model (Icarus Verilog) ===")
    results = [test_scan(rng, ScanCfg(), "cpot_s32_g10_round")]
    results.append(test_scan(rng, ScanCfg(state_w=16, guard=0, round_shift=False), "cpot_s16_g0_trunc"))
    results.append(test_scan(rng, ScanCfg(decay="mult"), "mult_q15_s32_g10"))
    results.append(test_scan(rng, ScanCfg(decay="mult", a_frac=8), "mult_q8_s32_g10"))
    total = sum(r["mismatches"] for r in results)
    mutant = test_scan(rng, ScanCfg(), "mutant_cpot_s32_g10_noround", rtl_round=0)
    killed = mutant["mismatches"] > 0
    print(f"  mutation test (rounding removed from RTL): {'detected' if killed else 'NOT detected'}")
    out = os.path.join(RESULTS, "rtl_verification.json")
    with open(out, "w") as f:
        json.dump({"simulator": "Icarus Verilog 12.0", "tests": results,
                   "total_checked": sum(r["checked"] for r in results),
                   "total_mismatches": total,
                   "mutant_no_round": {**mutant, "detected": killed}}, f, indent=2)
    print(f"[{'OK' if total == 0 else 'FAIL'}] total mismatches = {total} -> {out}")
    raise SystemExit(0 if total == 0 and killed else 1)


if __name__ == "__main__":
    main()
