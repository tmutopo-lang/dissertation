"""
subgroup_tests.py
─────────────────
Dissertation: Malicious Redirect Chain Detection
DSRM Activity 5 — Evaluation (Chapter 5: exploratory subgroup tests)

Paired comparison of the Bi-LSTM-MHA model (seed 42) with every other model on
the benign test chains of each chain-length group: difference in FPR with a
95% paired bootstrap interval, McNemar's exact test, and Holm's correction
across the comparisons made within each group. EXPLORATORY: added after the
main results, reported as such.

Usage:
  python scripts/subgroup_tests.py
"""

import argparse
from pathlib import Path

import numpy as np

from analyse_results import ARCH_NAMES, BASE_NAMES, COMP_NAMES, find
from significance import mcnemar_exact

GROUPS = [("1 redirect", 2, 2), ("2 redirects", 3, 3), ("3+ redirects", 4, 99)]
BOOT = 2000


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj, running = np.empty_like(p), 0.0
    for k, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - k) * p[i]))
        adj[i] = running
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--colab", default="results/colab/results")
    ap.add_argument("--local", default="results")
    ap.add_argument("--data", default="data/frozen/2026-11-24/dataset.npz")
    ap.add_argument("--out", default="results/analysis")
    args = ap.parse_args()
    C, Lc, out = Path(args.colab), Path(args.local), Path(args.out)
    rng = np.random.default_rng(0)

    ref = find(C / "final", "final_hybrid_s42")
    others = [(ARCH_NAMES[a], find(C / "final", f"final_{a}_s42")) for a in ARCH_NAMES if a != "hybrid"]
    others += [(COMP_NAMES[c], find(C / "comparators", f"comparator_{c}_s42"))
               for c in ("zhao2023", "wang2023", "alhassan2024")]
    others += [(f"{COMP_NAMES[c]}, {u} URL", find(Lc / "comparators", f"final_{c}_{u}"))
               for c in ("do2025", "asiri2024") for u in ("seed", "landing")]
    others += [(f"{BASE_NAMES[m]} ({v})", find(Lc / "baselines", f"final_{v}_{m}"))
               for m in BASE_NAMES for v in ("chain", "landing")]
    others = [(n, r) for n, r in others if r is not None]

    d = np.load(args.data, allow_pickle=False)
    length = dict(zip(d["seed_id"], d["lengths"].astype(int)))
    L = np.array([length.get(s, 0) for s in ref.seed_id])

    md = ["### Exploratory: paired FPR comparison with the hybrid by chain length (seed 42)", "",
          "ΔFPR = other model minus hybrid, on the same benign test chains of the group "
          "(negative = fewer false alarms than the hybrid). Holm-adjusted p across the "
          f"{len(others)} comparisons in each group.", ""]
    for gname, lo, hi in GROUPS:
        ben = (L >= lo) & (L <= hi) & (ref.y == 0)
        idx = np.where(ben)[0]
        a = ref.p[idx]
        rows, ps = [], []
        for name, r in others:
            if not np.array_equal(r.seed_id, ref.seed_id):
                raise SystemExit(f"[!] {name}: different test chains")
            b = r.p[idx]
            boots = []
            for _ in range(BOOT):
                i = rng.integers(0, len(idx), len(idx))
                boots.append(b[i].mean() - a[i].mean())
            lo_, hi_ = np.percentile(boots, [2.5, 97.5])
            p, n01, n10 = mcnemar_exact(~a, ~b)       # correct = not flagged on a benign chain
            ps.append(p)
            rows.append([name, f"{100 * b.mean():.2f}%", f"{100 * (b.mean() - a.mean()):+.2f} pp "
                         f"[{100 * lo_:+.2f}, {100 * hi_:+.2f}]", f"{p:.4f}"])
        adj = holm(ps)
        md += [f"**{gname}** ({len(idx):,} benign test chains; hybrid FPR {100 * a.mean():.2f}%)", "",
               "| Model | FPR | ΔFPR vs hybrid (95% CI) | McNemar p | Holm p |", "|---|---|---|---|---|"]
        for row, q in sorted(zip(rows, adj), key=lambda x: float(x[0][1].rstrip("%"))):
            md.append("| " + " | ".join(row + [("< 0.001" if q < 0.001 else f"{q:.3f}")]) + " |")
        md.append("")
    (out / "subgroup_tests.md").write_text("\n".join(md), encoding="utf-8")
    print(f"[✓] -> {out / 'subgroup_tests.md'}")


if __name__ == "__main__":
    main()
