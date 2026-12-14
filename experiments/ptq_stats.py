"""Paired tests on results/ptq_<model>.json: exact McNemar on LAMBADA (same 5153 examples) and
paired bootstrap (10k resamples of the 140 WikiText-2 windows) on the perplexity ratio."""
import json
import os
import numpy as np
from scipy.stats import binomtest

from scan.paths import RESULTS
RES = RESULTS
PAIRS = [("cpot", "float"), ("lane32ch_dfold_cpot", "float"), ("lane32ch_dfold_cpot", "lane32ch_dfold_q15")]
# TCAS-II revision; own generator so the bootstrap of the pairs above is unchanged
NEW_PAIRS = [("lane32ch_dfold_cpot", "lane32ch_dfold_q8"), ("lane32ch_dfold_cpot", "lane16ch_dfold_cpot")]


def compare(a, b, rng):
    ca, cb = np.array(a["lambada_correct"]), np.array(b["lambada_correct"])
    n01, n10 = int(((ca == 1) & (cb == 0)).sum()), int(((ca == 0) & (cb == 1)).sum())
    p_mc = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    da = np.array(a["wikitext2_window_nll"]) - np.array(b["wikitext2_window_nll"])
    boot = np.exp(rng.choice(da, (10000, len(da))).mean(1))
    ratio, lo, hi = np.exp(da.mean()), *np.quantile(boot, [0.025, 0.975])
    return dict(d_acc=100 * (ca.mean() - cb.mean()), n01=n01, n10=n10, p_mcnemar=p_mc,
                ppl_ratio=ratio, ppl_ci=[lo, hi], p_boot=2 * min((boot <= 1).mean(), (boot >= 1).mean()))


if __name__ == "__main__":
    rng, rng_new = np.random.default_rng(0), np.random.default_rng(1)
    out = {}
    for m in ["130m", "370m", "780m", "1.3b"]:
        r = json.load(open(os.path.join(RES, f"ptq_{m}.json")))[m]
        for a, b, g in [(a, b, rng) for a, b in PAIRS] + [(a, b, rng_new) for a, b in NEW_PAIRS]:
            s = compare(r[a], r[b], g)
            out[f"{m}:{a}-vs-{b}"] = s
            print(f"{m:5s} {a:20s} vs {b:18s} dAcc {s['d_acc']:+5.2f} pt (McNemar p={s['p_mcnemar']:.3f})  "
                  f"ppl x{s['ppl_ratio']:.4f} [{s['ppl_ci'][0]:.4f}, {s['ppl_ci'][1]:.4f}] p={s['p_boot']:.4f}")
    json.dump(out, open(os.path.join(RES, "ptq_stats.json"), "w"), indent=2)
