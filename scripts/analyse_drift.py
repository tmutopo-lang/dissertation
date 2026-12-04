"""
analyse_drift.py
────────────────
Dissertation: Malicious Redirect Chain Detection
DSRM Activity 5 — Evaluation (Chapter 5: the drift set, Table 5.15, Figure 5.12)

The drift set holds chains crawled AFTER the corpus was frozen. No model was
trained, tuned or calibrated on it: every model scores it once, at the
threshold it froze on the validation partition. This answers whether the
test-set findings hold on later, unseen data.

Outputs in --out: drift.md (tables) and figures/figure_5_12_drift.png.

Usage:
  python scripts/analyse_drift.py --colab results/colab/results --local results \
      --drift data/drift/dataset/dataset.npz --out results/analysis
"""

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analyse_results import ARCH_NAMES, BASE_NAMES, COMP_NAMES, SEEDS, rate_ci
from subgroup_tests import holm
from significance import mcnemar_exact

GROUPS = [("1 redirect", 2, 2), ("2 redirects", 3, 3), ("3+ redirects", 4, 99)]
BOOT = 2000


class DriftRun:
    def __init__(self, folder):
        f = Path(folder)
        self.dir, self.name = f, f.name
        self.r = json.loads((f / "drift_report.json").read_text())
        self.test = json.loads((f / "report.json").read_text())["test"]
        s = np.load(f / "drift_scores.npz", allow_pickle=False)
        o = np.argsort(s["seed_id"])
        self.seed_id, self.y, self.s = s["seed_id"][o], s["y"][o].astype(int), s["s"][o].astype(float)
        self.source = s["source"][o]
        self.p = self.s >= float(self.r["threshold"])
        self.m, self.ci = self.r["drift"], self.r["drift_ci95"]


def find(root, prefix):
    hits = [p.parent for p in Path(root).glob(f"{prefix}_*/drift_report.json")]
    return DriftRun(max(hits, key=lambda p: p.stat().st_mtime)) if hits else None


def pct(x):
    return f"{100 * x:.2f}%"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--colab", default="results/colab/results")
    ap.add_argument("--local", default="results")
    ap.add_argument("--drift", default="data/drift/dataset/dataset.npz")
    ap.add_argument("--out", default="results/analysis")
    args = ap.parse_args()
    C, Lc, out = Path(args.colab), Path(args.local), Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)

    seeds = {a: [find(C / "final", f"final_{a}_s{s}") for s in SEEDS] for a in ARCH_NAMES}
    ref = seeds["hybrid"][0]
    if ref is None:
        raise SystemExit("[!] the hybrid (seed 42) has not been scored on the drift set")
    models = [(ARCH_NAMES[a], seeds[a][0]) for a in ARCH_NAMES]
    models += [("Hybrid without class weighting", find(C / "ablation", "ablation_noclassweight_s42")),
               ("Hybrid with fixed threshold 0.5", find(C / "ablation", "ablation_threshold05_s42")),
               ("Bi-LSTM-MHA at matched size (64 units)", find(C / "matched", "matched64_hybrid_s42"))]
    models += [(COMP_NAMES[c], find(C / "comparators", f"drift_comparator_{c}_s42"))
               for c in ("zhao2023", "wang2023", "alhassan2024")]
    models += [(f"{COMP_NAMES[c]}, {u} URL", find(Lc / "comparators", f"drift_{c}_{u}"))
               for c in ("do2025", "asiri2024") for u in ("seed", "landing")]
    models += [(f"{BASE_NAMES[m]} ({v})", find(Lc / "baselines", f"drift_{v}_{m}"))
               for m in BASE_NAMES for v in ("chain", "landing")]
    models = [(n, r) for n, r in models if r is not None]
    for n, r in models:
        if not np.array_equal(r.seed_id, ref.seed_id):
            raise SystemExit(f"[!] {n} was scored on different drift chains")

    D = np.load(args.drift, allow_pickle=False)
    length = dict(zip(D["seed_id"], D["lengths"].astype(int)))
    L = np.array([length.get(s, 0) for s in ref.seed_id])
    y = ref.y
    md = ["## Drift set: chains crawled after the freeze", "",
          f"{len(y):,} chains ({int(y.sum()):,} malicious, {int((y == 0).sum()):,} benign; "
          f"{100 * y.mean():.1f}% malicious). Sources: "
          + ", ".join(f"{s} {int((ref.source == s).sum()):,}" for s in sorted(set(ref.source))) + ".", ""]

    # Table 5.15: every model, test vs drift
    rows = []
    for n, r in models:
        rows.append([n, pct(r.test["fpr"]), f"{pct(r.m['fpr'])} [{100 * r.ci['fpr'][0]:.2f}, {100 * r.ci['fpr'][1]:.2f}]",
                     pct(r.test["recall"]), f"{pct(r.m['recall'])} [{100 * r.ci['recall'][0]:.2f}, {100 * r.ci['recall'][1]:.2f}]",
                     f"{r.m['f1']:.4f}", f"{r.m['auc']:.4f}", "yes" if r.ci["fpr"][1] < 0.03 else "no"])
    md += ["### Table 5.15: Every model on the drift set at its frozen threshold (seed 42)", "",
           "| Model | Test FPR | Drift FPR (95% CI) | Test recall | Drift recall (95% CI) | Drift F1 | Drift AUC | FPR < 3% (upper CI) |",
           "|---|---|---|---|---|---|---|---|"] + ["| " + " | ".join(r) + " |" for r in rows] + [""]

    # three seeds of each architecture
    rows = []
    for a in ARCH_NAMES:
        rs = [r for r in seeds[a] if r is not None]
        if len(rs) == 3:
            f = np.array([r.m["fpr"] for r in rs]); c = np.array([r.m["recall"] for r in rs])
            f1 = np.array([r.m["f1"] for r in rs])
            rows.append([ARCH_NAMES[a], f"{100 * f.mean():.2f} ± {100 * f.std(ddof=1):.2f}%",
                         f"{100 * c.mean():.2f} ± {100 * c.std(ddof=1):.2f}%", f"{f1.mean():.4f} ± {f1.std(ddof=1):.4f}"])
    md += ["### Drift set: architectures over three seeds (mean ± SD)", "",
           "| Architecture | FPR | Recall | F1 |", "|---|---|---|---|"] + ["| " + " | ".join(r) + " |" for r in rows] + [""]

    # paired tests vs the hybrid, overall and by chain length
    others = [(n, r) for n, r in models if r is not ref]
    md += ["### Drift set: paired FPR comparison with the hybrid (seed 42)", "",
           "ΔFPR = other model minus hybrid on the same benign drift chains; McNemar's exact test; "
           f"Holm correction across the {len(others)} comparisons in each group.", ""]
    for gname, lo, hi in [("All chains", 0, 99)] + GROUPS:
        idx = np.where((L >= lo) & (L <= hi) & (y == 0))[0]
        if len(idx) == 0:
            continue
        a = ref.p[idx]
        res = []
        for n, r in others:
            b = r.p[idx]
            bs = [b[i].mean() - a[i].mean() for i in (rng.integers(0, len(idx), len(idx)) for _ in range(BOOT))]
            p, _, _ = mcnemar_exact(~a, ~b)
            res.append((n, b.mean(), b.mean() - a.mean(), np.percentile(bs, [2.5, 97.5]), p))
        adj = holm([x[4] for x in res])
        md += [f"**{gname}** ({len(idx):,} benign drift chains; hybrid FPR {pct(a.mean())})", "",
               "| Model | FPR | ΔFPR vs hybrid (95% CI) | McNemar p | Holm p |", "|---|---|---|---|---|"]
        for (n, f, dv, c, p), q in sorted(zip(res, adj), key=lambda x: x[0][1]):
            md.append(f"| {n} | {pct(f)} | {100 * dv:+.2f} pp [{100 * c[0]:+.2f}, {100 * c[1]:+.2f}] | "
                      f"{p:.4f} | {'< 0.001' if q < 0.001 else f'{q:.3f}'} |")
        md.append("")

    # per source
    rows = []
    for n, r in models:
        row = [n]
        for s_ in ("tranco", "tranco_outlink"):
            i = (r.source == s_) & (r.y == 0)
            v, c = rate_ci(int(r.p[i].sum()), int(i.sum()), rng)
            row.append(f"{pct(v)} [{100 * c[0]:.2f}, {100 * c[1]:.2f}]" if i.any() else "—")
        rows.append(row)
    md += ["### Drift set: FPR by benign source (seed 42)", "",
           "| Model | Tranco homepage | Tranco outlink |", "|---|---|---|"] + ["| " + " | ".join(r) + " |" for r in rows] + [""]
    (out / "drift.md").write_text("\n".join(md), encoding="utf-8")

    # Figure 5.12: test vs drift FPR
    fig, ax = plt.subplots(figsize=(6.3, 0.3 * len(models) + 0.9))
    yy = np.arange(len(models))[::-1]
    for y_, (n, r) in zip(yy, models):
        ax.plot([100 * r.test["fpr"], 100 * r.m["fpr"]], [y_, y_], color="black", lw=0.8)
        ax.plot(100 * r.test["fpr"], y_, "o", color="black", mfc="white", ms=4)
        ax.plot(100 * r.m["fpr"], y_, "s", color="black", ms=4)
    ax.axvline(3, color="black", ls="--", lw=0.8)
    ax.set_yticks(yy); ax.set_yticklabels([n for n, _ in models], fontsize=7)
    ax.set_xlabel("FPR (%): open circle = test set, filled square = drift set; dashed line = 3% target")
    fig.savefig(out / "figures" / "figure_5_12_drift.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[✓] {len(models)} models -> {out / 'drift.md'} and figure_5_12_drift.png")
    print(f"    hybrid on drift: FPR {pct(ref.m['fpr'])} [{100 * ref.ci['fpr'][0]:.2f}, {100 * ref.ci['fpr'][1]:.2f}]  "
          f"recall {pct(ref.m['recall'])}  F1 {ref.m['f1']:.4f}")


if __name__ == "__main__":
    main()
