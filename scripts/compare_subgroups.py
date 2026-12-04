"""
compare_subgroups.py
────────────────────
Dissertation: Malicious Redirect Chain Detection
DSRM Activity 5 — Evaluation (Chapter 5: exploratory subgroup comparison)

Test FPR and recall of every model (seed 42 / single run) in each subgroup of
the test chains: number of redirects, and benign source (Tranco homepage vs
outbound link). Each model keeps its own threshold frozen on validation.
This is an EXPLORATORY analysis added after the main results; it is reported
as such and does not replace the pre-specified comparisons.

Usage:
  python scripts/compare_subgroups.py --colab results/colab/results --local results \
      --data data/frozen/2026-11-24/dataset.npz --out results/analysis
"""

import argparse
from pathlib import Path

import numpy as np

from analyse_results import (ARCH_NAMES, BASE_NAMES, COMP_NAMES, Run, find, rate_ci)

GROUPS = [("1 redirect", 2, 2), ("2 redirects", 3, 3), ("3+ redirects", 4, 99)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--colab", default="results/colab/results")
    ap.add_argument("--local", default="results")
    ap.add_argument("--data", default="data/frozen/2026-11-24/dataset.npz")
    ap.add_argument("--out", default="results/analysis")
    args = ap.parse_args()
    C, Lc, out = Path(args.colab), Path(args.local), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)

    models = [(ARCH_NAMES[a], find(C / "final", f"final_{a}_s42")) for a in ARCH_NAMES]
    models += [(COMP_NAMES[c], find(C / "comparators", f"comparator_{c}_s42"))
               for c in ("zhao2023", "wang2023", "alhassan2024")]
    models += [(f"{COMP_NAMES[c]}, {u} URL", find(Lc / "comparators", f"final_{c}_{u}"))
               for c in ("do2025", "asiri2024") for u in ("seed", "landing")]
    models += [(f"{BASE_NAMES[m]} ({v})", find(Lc / "baselines", f"final_{v}_{m}"))
               for m in BASE_NAMES for v in ("chain", "landing")]
    models = [(n, r) for n, r in models if r is not None]

    d = np.load(args.data, allow_pickle=False)
    length = dict(zip(d["seed_id"], d["lengths"].astype(int)))

    header = ["Model"] + [f"FPR {g[0]}" for g in GROUPS] + [f"Recall {g[0]}" for g in GROUPS] + \
             ["FPR Tranco homepage", "FPR Tranco outlink"]
    rows = []
    for name, r in models:
        L = np.array([length.get(s, 0) for s in r.seed_id])
        row = [name]
        for cls in (0, 1):
            for _, lo, hi in GROUPS:
                i = (L >= lo) & (L <= hi) & (r.y == cls)
                v, c = rate_ci(int(r.p[i].sum()), int(i.sum()), rng)
                row.append(f"{100 * v:.2f}% [{100 * c[0]:.2f}, {100 * c[1]:.2f}]")
        for src in ("tranco", "tranco_outlink"):
            i = (r.source == src) & (r.y == 0)
            v, c = rate_ci(int(r.p[i].sum()), int(i.sum()), rng)
            row.append(f"{100 * v:.2f}% [{100 * c[0]:.2f}, {100 * c[1]:.2f}]")
        rows.append(row)

    ref = models[0][1]
    L = np.array([length.get(s, 0) for s in ref.seed_id])
    counts = [f"{g[0]}: {int(((L >= g[1]) & (L <= g[2]) & (ref.y == 0)).sum()):,} benign / "
              f"{int(((L >= g[1]) & (L <= g[2]) & (ref.y == 1)).sum()):,} malicious" for g in GROUPS]
    md = ["### Exploratory: test results of every model by subgroup (seed 42)", "",
          "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    md += ["| " + " | ".join(r) + " |" for r in rows]
    md += ["", "Test chains per group: " + "; ".join(counts) + ".", ""]
    (out / "subgroups.md").write_text("\n".join(md), encoding="utf-8")
    with open(out / "tables" / "subgroups.csv", "w", encoding="utf-8") as f:
        f.write(",".join(f'"{h}"' for h in header) + "\n")
        for r in rows:
            f.write(",".join(f'"{c}"' for c in r) + "\n")
    print(f"[✓] {len(rows)} models -> {out / 'subgroups.md'}")


if __name__ == "__main__":
    main()
