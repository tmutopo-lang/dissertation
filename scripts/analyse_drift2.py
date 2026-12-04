"""
analyse_drift2.py
─────────────────
Dissertation: Malicious Redirect Chain Detection
DSRM iteration 2 — Evaluation on drift set 2 (see docs/iteration2_design.md)

Drift set 2 was crawled after the iteration-2 design was fixed. Every system is
scored on it once. The primary system is the iteration-2 hybrid (no temporal
features, threshold at validation FPR <= 1.5%); every other system is shown at
the same 1.5% rule, and the iteration-1 hybrid also at its original 3% rule.

Usage:
  python scripts/analyse_drift2.py --colab results/colab/results --local results \
      --drift data/drift2/dataset/dataset.npz --out results/analysis
"""

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analyse_results import ARCH_NAMES, BASE_NAMES, COMP_NAMES, rate_ci
from eval_common import bootstrap, metrics
from significance import mcnemar_exact
from subgroup_tests import holm

SEEDS = (42, 43, 44)
GROUPS = [("1 redirect", 2, 2), ("2 redirects", 3, 3), ("3+ redirects", 4, 99)]
BOOT = 2000


class Sys:
    def __init__(self, folder, scores, thr):
        s = np.load(folder / scores, allow_pickle=False)
        o = np.argsort(s["seed_id"])
        self.seed_id, self.y, self.s = s["seed_id"][o], s["y"][o].astype(int), s["s"][o].astype(float)
        self.source, self.thr = s["source"][o], float(thr)
        self.p = self.s >= self.thr
        self.m, self.ci = metrics(self.y, self.s, self.thr), bootstrap(self.y, self.s, self.thr)


def newest(root, prefix, report):
    hits = [p.parent for p in Path(root).glob(f"{prefix}_*/{report}")]
    return max(hits, key=lambda p: p.stat().st_mtime) if hits else None


def saved(root, prefix, which):
    """A saved Keras run scored by score_drift.py --name drift2 --rule 0.015."""
    f = newest(root, prefix, "drift2_report.json")
    if f is None:
        return None
    r = json.loads((f / "drift2_report.json").read_text())
    thr = r["threshold"] if which == "own" else r.get("threshold_rule", r["threshold"])
    return Sys(f, "drift2_scores.npz", thr)


def retrained(root, prefix):
    """A run retrained with --target-fpr 0.015 --drift drift set 2."""
    f = newest(root, prefix, "drift_report.json")
    if f is None:
        return None
    return Sys(f, "drift_scores.npz", json.loads((f / "drift_report.json").read_text())["threshold"])


def pct(x):
    return f"{100 * x:.2f}%"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--colab", default="results/colab/results")
    ap.add_argument("--local", default="results")
    ap.add_argument("--drift", default="data/drift2/dataset/dataset.npz")
    ap.add_argument("--out", default="results/analysis")
    args = ap.parse_args()
    C, Lc, out = Path(args.colab), Path(args.local), Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)

    it2 = [saved(C / "iter2", f"iter2_hybrid_s{s}", "own") for s in SEEDS]
    it1_rule = [saved(C / "final", f"final_hybrid_s{s}", "rule") for s in SEEDS]
    it1_orig = [saved(C / "final", f"final_hybrid_s{s}", "own") for s in SEEDS]
    if it2[0] is None:
        raise SystemExit("[!] the iteration-2 hybrid (seed 42) has not been scored on drift set 2")
    ref = it2[0]
    systems = [("**Iteration 2: hybrid, no temporal features, 1.5% rule**", ref),
               ("Iteration 1 hybrid, 1.5% rule", it1_rule[0]),
               ("Iteration 1 hybrid, 3% rule (as in Chapter 5)", it1_orig[0]),
               ("Iteration 1 hybrid, fixed threshold 0.5", saved(C / "ablation", "ablation_threshold05_s42", "own"))]
    systems += [(f"{ARCH_NAMES[a]}, 1.5% rule", saved(C / "final", f"final_{a}_s42", "rule"))
                for a in ARCH_NAMES if a != "hybrid"]
    systems += [("Hybrid without class weighting, 1.5% rule", saved(C / "ablation", "ablation_noclassweight_s42", "rule")),
                ("Bi-LSTM-MHA, 64 units, 1.5% rule", saved(C / "matched", "matched64_hybrid_s42", "rule"))]
    systems += [(f"{COMP_NAMES[c]}, 1.5% rule", retrained(C / "comparators", f"it2_comparator_{c}_s42"))
                for c in ("zhao2023", "wang2023", "alhassan2024")]
    systems += [(f"{COMP_NAMES[c]}, {u} URL, 1.5% rule", retrained(Lc / "comparators", f"it2_{c}_{u}"))
                for c in ("do2025", "asiri2024") for u in ("seed", "landing")]
    systems += [(f"{BASE_NAMES[m]} ({v}), 1.5% rule", retrained(Lc / "baselines", f"it2_{v}_{m}"))
                for m in BASE_NAMES for v in ("chain", "landing")]
    missing = [n for n, r in systems if r is None]
    systems = [(n, r) for n, r in systems if r is not None]
    for n, r in systems:
        if not np.array_equal(r.seed_id, ref.seed_id):
            raise SystemExit(f"[!] {n} was scored on different chains")

    D = np.load(args.drift, allow_pickle=False)
    length = dict(zip(D["seed_id"], D["lengths"].astype(int)))
    L = np.array([length.get(s, 0) for s in ref.seed_id])
    y = ref.y
    md = ["## Iteration 2 on drift set 2 (crawled after the design was fixed)", "",
          f"{len(y):,} chains ({int(y.sum()):,} malicious, {int((y == 0).sum()):,} benign; "
          f"{100 * y.mean():.1f}% malicious). Sources: "
          + ", ".join(f"{s} {int((ref.source == s).sum()):,}" for s in sorted(set(ref.source))) + ".", ""]
    if missing:
        md += ["Not yet scored: " + "; ".join(missing) + ".", ""]

    # primary outcome over three seeds
    def seeds_row(name, rs):
        rs = [r for r in rs if r is not None]
        f = np.array([r.m["fpr"] for r in rs]); c = np.array([r.m["recall"] for r in rs])
        f1 = np.array([r.m["f1"] for r in rs])
        sd = (lambda v, k=100, d=2: f" ± {k * v.std(ddof=1):.{d}f}") if len(rs) > 1 else (lambda v, k=100, d=2: "")
        return [name, f"{len(rs)}", f"{100 * f.mean():.2f}{sd(f)}%", f"{100 * c.mean():.2f}{sd(c)}%",
                f"{f1.mean():.4f}{sd(f1, 1, 4)}", ", ".join(pct(x) for x in f)]
    md += ["### Primary outcome: the hybrid on drift set 2 over three seeds", "",
           "| System | Seeds | FPR (mean ± SD) | Recall | F1 | FPR per seed |", "|---|---|---|---|---|---|",
           "| " + " | ".join(seeds_row("Iteration 2 (no temporal, 1.5% rule)", it2)) + " |",
           "| " + " | ".join(seeds_row("Iteration 1 at the 1.5% rule", it1_rule)) + " |",
           "| " + " | ".join(seeds_row("Iteration 1 at the 3% rule", it1_orig)) + " |", ""]
    c = ref.ci["fpr"]
    md += [f"Seed 42: FPR {pct(ref.m['fpr'])} (95% CI {100 * c[0]:.2f}–{100 * c[1]:.2f}%), recall "
           f"{pct(ref.m['recall'])}. Success in point estimate (FPR < 3%): "
           f"{'yes' if ref.m['fpr'] < 0.03 else 'no'}. Strict success (upper bound < 3%): "
           f"{'yes' if c[1] < 0.03 else 'no'}. Recall below 85%: {'yes' if ref.m['recall'] < 0.85 else 'no'}.", ""]

    # all systems
    rows = [[n, f"{pct(r.m['fpr'])} [{100 * r.ci['fpr'][0]:.2f}, {100 * r.ci['fpr'][1]:.2f}]",
             f"{pct(r.m['recall'])} [{100 * r.ci['recall'][0]:.2f}, {100 * r.ci['recall'][1]:.2f}]",
             f"{r.m['f1']:.4f}", f"{r.m['auc']:.4f}", f"{r.thr:.4f}"] for n, r in systems]
    md += ["### Every system on drift set 2 (seed 42)", "",
           "| System | FPR (95% CI) | Recall (95% CI) | F1 | AUC-ROC | Threshold |", "|---|---|---|---|---|---|"]
    md += ["| " + " | ".join(r) + " |" for r in rows] + [""]

    # paired tests vs iteration 2
    others = systems[1:]
    md += ["### Paired comparison with iteration 2 (seed 42)", "",
           "Δ = other system minus iteration 2 on the same chains; McNemar's exact test on the benign "
           f"chains (FPR) and on the malicious chains (recall); Holm correction across the {len(others)} "
           "comparisons in each group.", ""]
    for gname, lo, hi in [("All chains", 0, 99)] + GROUPS:
        ben = np.where((L >= lo) & (L <= hi) & (y == 0))[0]
        mal = np.where((L >= lo) & (L <= hi) & (y == 1))[0]
        if len(ben) == 0:
            continue
        res = []
        for n, r in others:
            a, b = ref.p[ben], r.p[ben]
            bs = [b[i].mean() - a[i].mean() for i in (rng.integers(0, len(ben), len(ben)) for _ in range(BOOT))]
            p, _, _ = mcnemar_exact(~a, ~b)
            dr = r.p[mal].mean() - ref.p[mal].mean() if len(mal) else float("nan")
            res.append((n, b.mean(), b.mean() - a.mean(), np.percentile(bs, [2.5, 97.5]), p, dr))
        adj = holm([x[4] for x in res])
        md += [f"**{gname}** ({len(ben):,} benign, {len(mal):,} malicious; iteration 2 FPR {pct(ref.p[ben].mean())})", "",
               "| System | FPR | ΔFPR (95% CI) | McNemar p | Holm p | ΔRecall |", "|---|---|---|---|---|---|"]
        for (n, f, dv, ci, p, dr), q in sorted(zip(res, adj), key=lambda x: x[0][1]):
            md.append(f"| {n} | {pct(f)} | {100 * dv:+.2f} pp [{100 * ci[0]:+.2f}, {100 * ci[1]:+.2f}] | "
                      f"{p:.4f} | {'< 0.001' if q < 0.001 else f'{q:.3f}'} | {100 * dr:+.2f} pp |")
        md.append("")

    # per source
    rows = []
    for n, r in systems:
        row = [n]
        for s_ in ("tranco", "tranco_outlink"):
            i = (r.source == s_) & (r.y == 0)
            v, ci = rate_ci(int(r.p[i].sum()), int(i.sum()), rng)
            row.append(f"{pct(v)} [{100 * ci[0]:.2f}, {100 * ci[1]:.2f}]" if i.any() else "—")
        rows.append(row)
    md += ["### FPR by benign source (seed 42)", "", "| System | Tranco homepage | Tranco outlink |",
           "|---|---|---|"] + ["| " + " | ".join(r) + " |" for r in rows] + [""]
    (out / "drift2.md").write_text("\n".join(md), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(6.3, 0.3 * len(systems) + 0.9))
    yy = np.arange(len(systems))[::-1]
    for y_, (n, r) in zip(yy, systems):
        ax.plot([100 * r.ci["fpr"][0], 100 * r.ci["fpr"][1]], [y_, y_], "k-", lw=0.8)
        ax.plot(100 * r.m["fpr"], y_, "ks" if r is ref else "ko", ms=5 if r is ref else 3.5,
                mfc="black" if r is ref else "white")
    ax.axvline(3, color="black", ls="--", lw=0.8)
    ax.set_yticks(yy); ax.set_yticklabels([n.replace("**", "") for n, _ in systems], fontsize=7)
    ax.set_xlabel("FPR on drift set 2 (%) with 95% CI; dashed line = 3% target")
    fig.savefig(out / "figures" / "figure_5_13_iteration2.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[✓] {len(systems)} systems -> {out / 'drift2.md'} and figure_5_13_iteration2.png")
    print(f"    iteration 2 (seed 42): FPR {pct(ref.m['fpr'])} [{100 * c[0]:.2f}, {100 * c[1]:.2f}]  "
          f"recall {pct(ref.m['recall'])}  F1 {ref.m['f1']:.4f}")
    if missing:
        print(f"    not yet scored: {len(missing)} systems (listed in drift2.md)")


if __name__ == "__main__":
    main()
