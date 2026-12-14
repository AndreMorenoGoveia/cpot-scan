"""
Bit-exact integer golden model of the scan lane (rtl/scan_lane.v).

This file is the single numerical specification of the hardware: flows/verify_rtl.py
checks the RTL against scan_lane_run (DECAY = CPoT or multiplier) with 0 mismatches,
and the experiments use the same functions to evaluate models with the RTL arithmetic.

All arithmetic is plain NumPy integers (int64); arithmetic shifts are floor shifts
(same as Verilog >>> on signed values).
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np


# ------------------------------------------------------------------------------
# Selective-scan lane (one channel, N states) - Mamba-2 recurrence
#    h_t = Abar_t * h_{t-1} + Delta_t * (x_t * B_t)
#    y_t = sum_n C_t[n] * h_t[n]
# ------------------------------------------------------------------------------

@dataclass(frozen=True)
class ScanCfg:
    state_w: int = 32      # state register width (bits, signed, saturating)
    guard: int = 10        # extra fractional bits of the state w.r.t. B*x
    round_shift: bool = True  # round-to-nearest in the CPoT shift (else floor)
    decay: str = "cpot"    # "cpot": shift/sub  | "mult": fixed-point multiplier
    y_w: int = 24          # output width (saturating)
    a_frac: int = 15       # "mult": fractional bits of the unsigned decay coefficient (15: Q1.15, 8: Q0.8)


LEGACY_16 = ScanCfg(state_w=16, guard=0, round_shift=False)  # original design
PROPOSED_32 = ScanCfg()                                        # corrected design
MULT_Q15 = ScanCfg(decay="mult")                               # DSP baseline
MULT_Q8 = ScanCfg(decay="mult", a_frac=8)                      # reduced-precision multiplier baseline


def _sat(v: np.ndarray, bits: int) -> np.ndarray:
    lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    return np.clip(v, lo, hi)


def _shr(v: np.ndarray, k: np.ndarray, rnd: bool) -> np.ndarray:
    v = np.asarray(v, dtype=np.int64)
    k = np.asarray(k, dtype=np.int64)
    if rnd:
        v = v + np.where(k > 0, np.left_shift(1, np.maximum(k - 1, 0)), 0)
    return np.right_shift(v, k)


def scan_lane_step(h, x, b, c, m, k, j, a_q15, cfg: ScanCfg):
    """
    One token. Shapes broadcast: h,b,c (..., N); x,m,k,j,a_q15 (...,1) or scalars.
      x, b, c : int8
      m, k    : CPoT code (m=0 -> 2^-k, m=1 -> 1-2^-k), k in [0, 15]
      j       : Delta = 2^-j (power-of-two step), j in [0, 15]
      a_q15   : Abar in Q1.15 (only used when cfg.decay == "mult")
    Returns (h_new, y) with y = sat_{y_w}( sum_n h_new*c >>> guard ).
    """
    h = np.asarray(h, dtype=np.int64)
    if cfg.decay == "cpot":
        s = _shr(h, k, cfg.round_shift)
        h_dec = np.where(np.asarray(m) == 1, h - s, s)
    else:
        f = cfg.a_frac
        h_dec = np.right_shift(h * np.asarray(a_q15, dtype=np.int64) + (1 << (f - 1)), f)
    bx = np.asarray(b, dtype=np.int64) * np.asarray(x, dtype=np.int64)
    inj = np.right_shift(np.left_shift(bx, cfg.guard), np.asarray(j, dtype=np.int64))
    h_new = _sat(h_dec + inj, cfg.state_w)
    acc = np.sum(h_new * np.asarray(c, dtype=np.int64), axis=-1)
    y = _sat(np.right_shift(acc, cfg.guard), cfg.y_w)
    return h_new, y


def scan_lane_run(x, b, c, m, k, j, a_q15, cfg: ScanCfg):
    """Runs a whole sequence (time on axis 0). Returns y (T,)."""
    N = b.shape[1]
    h = np.zeros(N, dtype=np.int64)
    ys = []
    for t in range(len(x)):
        h, y = scan_lane_step(h, x[t], b[t], c[t], m[t], k[t], j[t], a_q15[t], cfg)
        ys.append(int(y))
    return np.array(ys, dtype=np.int64)


# ------------------------------------------------------------------------------
# 5. Encoders float -> hardware codes (used by QAT emulation and TB generation)
# ------------------------------------------------------------------------------

CPOT_THRESHOLD = 0.625


def encode_cpot(abar: np.ndarray, k_max: int = 15):
    """Abar in (0,1) -> (m, k): nearest level in the log domain of each branch."""
    a = np.clip(abar, 1e-9, 1 - 1e-9)
    m = (a > CPOT_THRESHOLD).astype(np.int64)
    k_lo = np.clip(np.round(-np.log2(a)), 1, k_max)
    k_hi = np.clip(np.round(-np.log2(1 - a)), 1, k_max)
    return m, np.where(m == 1, k_hi, k_lo).astype(np.int64)


def decode_cpot(m, k):
    return np.where(m == 1, 1.0 - 2.0 ** -k, 2.0 ** -k)


def encode_pot_delta(dt: np.ndarray, j_max: int = 15) -> np.ndarray:
    return np.clip(np.round(-np.log2(np.clip(dt, 1e-9, None))), 0, j_max).astype(np.int64)


if __name__ == "__main__":
    # CPoT decay of an impulse: the corrected 32-bit state decays, the legacy 16-bit one stalls
    for cfg in (LEGACY_16, PROPOSED_32):
        h = np.array([200 << cfg.guard], dtype=np.int64)
        for _ in range(2000):
            h = h - _shr(h, 8, cfg.round_shift)
        print(f"state_w={cfg.state_w:2d} guard={cfg.guard:2d}: 200*(1-2^-8)^2000 -> "
              f"{h[0] / (1 << cfg.guard):.3f} (ideal {200 * (1 - 2**-8) ** 2000:.3f})")
    assert abs(h[0] / (1 << PROPOSED_32.guard) - 200 * (1 - 2**-8) ** 2000) < 1
    print("[OK] golden model self-test")
