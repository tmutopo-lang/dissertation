"""
analyse_results.py
──────────────────
Dissertation: Malicious Redirect Chain Detection
DSRM Activity 5 — Evaluation (Chapter 5: every table and figure)

Reads the saved runs (report.json + test_scores.npz) of the GPU plan
(run_all.py) and of the local runs (baselines.py, comparators.py), and writes
the Chapter 5 and 6 tables and figures. Nothing is retrained: every number
comes from the scores saved at the time of each run, at that run's own
threshold frozen on the validation partition.

Paired comparisons (Tables 5.9-5.12, Figures 5.8-5.9) use the seed-42 run of
the tuned Bi-LSTM-MHA model as the reference, on the same test chains:
  * 95% paired bootstrap interval of the difference (other - hybrid)
  * McNemar's exact test on the benign test chains (false positives)

Outputs (in --out):
  tables.md            every table, ready to copy into Chapter 5
  tables/*.csv         the same tables as CSV
  figures/*.png        Figures 5.1-5.11 and 6.1, black and white, 300 dpi
  summary.json         the key numbers

Usage:
  python scripts/analyse_results.py --colab results/colab/results --local results \
      --data data/frozen/2026-11-24/dataset.npz --out results/analysis
"""

import argparse
import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve

from eval_common import metrics, temporal_split
from significance import mcnemar_exact

ARCH_NAMES = {
    "hybrid": "Bi-LSTM-MHA (hybrid)", "bilstm": "Bi-LSTM without attention",
    "attn": "Attention without Bi-LSTM", "lstm_attn": "Unidirectional LSTM with attention",
    "lstm": "Unidirectional LSTM", "cnn": "One-dimensional CNN",
}
FEATURE_NAMES = {
    "no_url": "Without URL features", "no_network": "Without network features",
    "no_behavioural": "Without behavioural features", "no_content": "Without content features",
    "no_temporal": "Without temporal features", "seed_hop_hidden": "Seed hop hidden",
    "url_hidden": "URL features hidden on every hop",
}
COMP_NAMES = {
    "do2025": "Do et al. (TCN-MHSA) [41]", "asiri2024": "Asiri et al. (PhishTransformer) [42]",
    "zhao2023": "Zhao et al. (CNN-AttBiLSTM) [43]", "wang2023": "Wang et al. (Res-TranBiLSTM) [44]",
    "alhassan2024": "Alhassan (SLWAM-BiLSTM) [45]",
}
BASE_NAMES = {"rf": "Random Forest", "gb": "Gradient Boosting", "svm": "SVM (RBF)"}
SEEDS = (42, 43, 44)
SAST = timezone(timedelta(hours=2))
BOOT = 2000

plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.edgecolor": "black",
                     "axes.labelcolor": "black", "xtick.color": "black", "ytick.color": "black",
                     "savefig.dpi": 300, "savefig.bbox": "tight", "axes.spines.top": False,
                     "axes.spines.right": False})


# ─── loading ─────────────────────────────────────────────────────────────────

class Run:
    def __init__(self, folder):
        self.dir = Path(folder)
        self.r = json.loads((self.dir / "report.json").read_text())
        s = np.load(self.dir / "test_scores.npz", allow_pickle=False)
        o = np.argsort(s["seed_id"])
        self.seed_id, self.y = s["seed_id"][o], s["y"][o].astype(int)
        self.s, self.source = s["s"][o].astype(float), s["source"][o]
        self.thr = float(self.r["threshold"])
        self.p = self.s >= self.thr
        self.test = self.r["test"]
        self.ci = self.r.get("test_ci95", {})


def find(root, prefix):
    """Newest finished run in root whose folder name starts with prefix_."""
    hits = [p.parent for p in Path(root).glob(f"{prefix}_*/report.json")]
    if not hits:
        return None
    return Run(max(hits, key=lambda p: p.stat().st_mtime))


def need(run, what):
    if run is None:
        raise SystemExit(f"[!] missing run: {what}")
    return run


# ─── statistics ──────────────────────────────────────────────────────────────

def paired(ref, other, rng):
    if not np.array_equal(ref.seed_id, other.seed_id):
        raise SystemExit(f"[!] {other.dir.name} was scored on different test chains")
    y, a, b = ref.y, ref.p, other.p
    ben, mal = y == 0, y == 1
    n, dfpr, drec = len(y), [], []
    for _ in range(BOOT):
        i = rng.integers(0, n, n)
        bi, mi = ben[i], mal[i]
        dfpr.append(b[i][bi].mean() - a[i][bi].mean())
        drec.append(b[i][mi].mean() - a[i][mi].mean())
    p_ben, _, _ = mcnemar_exact((a == y)[ben], (b == y)[ben])
    return {"dfpr": float(b[ben].mean() - a[ben].mean()),
            "dfpr_ci": [float(x) for x in np.nanpercentile(dfpr, [2.5, 97.5])],
            "drecall": float(b[mal].mean() - a[mal].mean()),
            "drecall_ci": [float(x) for x in np.nanpercentile(drec, [2.5, 97.5])],
            "mcnemar_p_benign": float(p_ben)}


def rate_ci(k, n, rng):
    if n == 0:
        return float("nan"), [float("nan")] * 2
    x = np.zeros(n); x[:k] = 1
    b = [x[rng.integers(0, n, n)].mean() for _ in range(BOOT)]
    return k / n, [float(v) for v in np.percentile(b, [2.5, 97.5])]


# ─── formatting ──────────────────────────────────────────────────────────────

def pct(x, d=2):
    return "—" if x is None or np.isnan(x) else f"{100 * x:.{d}f}%"


def num(x, d=4):
    return "—" if x is None or np.isnan(x) else f"{x:.{d}f}"


def ci_pct(c, d=2):
    return f"[{100 * c[0]:.{d}f}, {100 * c[1]:.{d}f}]"


def dpp(x, c):
    """Difference in percentage points with its interval."""
    return f"{100 * x:+.2f} pp [{100 * c[0]:+.2f}, {100 * c[1]:+.2f}]"


def pval(p):
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def mean_sd(runs, key, as_pct):
    v = np.array([r.test[key] for r in runs])
    if as_pct:
        return f"{100 * v.mean():.2f} ± {100 * v.std(ddof=1):.2f}%" if len(v) > 1 else pct(v[0])
    return f"{v.mean():.4f} ± {v.std(ddof=1):.4f}" if len(v) > 1 else num(v[0])


class Tables:
    def __init__(self, out):
        self.out, self.md = out, []
        (out / "tables").mkdir(parents=True, exist_ok=True)

    def add(self, key, title, header, rows, note=None):
        self.md += [f"### {title}", "", "| " + " | ".join(header) + " |",
                    "|" + "---|" * len(header)]
        self.md += ["| " + " | ".join(map(str, r)) + " |" for r in rows]
        if note:
            self.md += ["", note]
        self.md.append("")
        with open(self.out / "tables" / f"{key}.csv", "w", encoding="utf-8") as f:
            f.write(",".join(f'"{h}"' for h in header) + "\n")
            for r in rows:
                f.write(",".join(f'"{c}"' for c in r) + "\n")

    def write(self):
        (self.out / "tables.md").write_text("\n".join(self.md), encoding="utf-8")


# ─── figures ─────────────────────────────────────────────────────────────────

def save(fig, out, name):
    fig.savefig(out / "figures" / f"{name}.png")
    plt.close(fig)


def forest(ax, labels, vals, cis, xlabel):
    yy = np.arange(len(labels))[::-1]
    for y_, v, c in zip(yy, vals, cis):
        ax.plot([100 * c[0], 100 * c[1]], [y_, y_], color="black", lw=1)
        ax.plot(100 * v, y_, "s", color="black", ms=4)
    ax.axvline(0, color="black", ls="--", lw=0.8)
    ax.set_yticks(yy)
    ax.set_yticklabels(labels)
    ax.set_xlabel(xlabel)


# ─── main ────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="Chapter 5 tables and figures from saved runs")
    ap.add_argument("--colab", default="results/colab/results", help="results folder from Drive")
    ap.add_argument("--local", default="results", help="folder holding baselines/ and comparators/")
    ap.add_argument("--data", default="data/frozen/2026-11-24/dataset.npz")
    ap.add_argument("--out", default="results/analysis")
    args = ap.parse_args()

    C, Lc = Path(args.colab), Path(args.local)
    out = Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    T = Tables(out)
    rng = np.random.default_rng(0)
    summary = {}

    # runs
    final = {a: [need(find(C / "final", f"final_{a}_s{s}"), f"final_{a}_s{s}") for s in SEEDS]
             for a in ARCH_NAMES}
    ref = final["hybrid"][0]                                  # seed 42
    abl = {k: [need(find(C / "ablation", f"ablation_{k}_s{s}"), f"ablation_{k}_s{s}") for s in SEEDS]
           for k in ("noclassweight", "threshold05")}
    matched = need(find(C / "matched", "matched64_hybrid_s42"), "matched64_hybrid_s42")
    feats = {v: need(find(C / "features", f"feature_{v}_s42"), f"feature_{v}_s42") for v in FEATURE_NAMES}
    seqc = {c: need(find(C / "comparators", f"comparator_{c}_s42"), c)
            for c in ("zhao2023", "wang2023", "alhassan2024")}
    urlc = {(c, u): need(find(Lc / "comparators", f"final_{c}_{u}"), f"{c} {u}")
            for c in ("do2025", "asiri2024") for u in ("seed", "landing")}
    base = {(m, v): need(find(Lc / "baselines", f"final_{v}_{m}"), f"{m} {v}")
            for m in BASE_NAMES for v in ("chain", "landing")}
    print(f"[*] reference: {ref.dir.name}  ({len(ref.y):,} test chains)")

    # data
    d = np.load(args.data, allow_pickle=False)
    names = json.loads((Path(args.data).parent / "features.json").read_text())["names"]
    col = {n.split(":", 1)[1]: i for i, n in enumerate(names)}
    y_all, L_all, src_all = d["y"].astype(int), d["lengths"].astype(int), d["source"]
    length = dict(zip(d["seed_id"], L_all))

    # ── Table 5.4: partitions
    tr, va, te = temporal_split(len(y_all), src_all)
    rows = []
    for name, idx in (("Training", tr), ("Validation", va), ("Test", te)):
        m = int(y_all[idx].sum())
        rows.append([name, f"{len(idx):,}", f"{m:,}", f"{len(idx) - m:,}", pct(m / len(idx), 1)])
    T.add("table_5_4", "Table 5.4: Partition sizes by class",
          ["Partition", "Chains", "Malicious", "Benign", "Malicious share"], rows)

    # ── Table 5.5: search
    rows = []
    for a in ARCH_NAMES:
        f = C / "tuning" / f"{a}.json"
        if not f.exists():
            continue
        t = json.loads(f.read_text())
        p, bv = t["best_params"], t["best_validation"]
        rows.append([ARCH_NAMES[a], p["units"], p["layers"], p["heads"] if a in ("hybrid", "lstm_attn", "attn") else "—",
                     f"{p['dropout']:.2f}", f"{p['lr']:.5f}", p["batch"], p["dense"].replace("-", ", "),
                     pct(bv["val_recall"], 1), pct(bv["val_fpr"], 2), t["minutes"]])
    T.add("table_5_5", "Table 5.5: Hyperparameters selected by the search (20 trials each, validation partition)",
          ["Architecture", "Units/dir.", "Layers", "Heads", "Dropout", "Learning rate", "Batch",
           "Head widths", "Val. recall", "Val. FPR", "Search min."], rows)
    summary["hybrid_params"] = ref.r["params"]

    # ── Table 5.6: hybrid
    H = final["hybrid"]
    rows = []
    for k, lab, isp in (("fpr", "FPR", True), ("recall", "Recall (TPR)", True),
                        ("precision", "Precision", True), ("f1", "F1-score", False),
                        ("auc", "AUC-ROC", False), ("accuracy", "Accuracy", True)):
        c = ref.ci.get(k)
        rows.append([lab, mean_sd(H, k, isp), pct(ref.test[k]) if isp else num(ref.test[k]),
                     (ci_pct(c) if isp else f"[{c[0]:.4f}, {c[1]:.4f}]") if c else "—"])
    t42 = ref.test
    T.add("table_5_6", "Table 5.6: Test results of the Bi-LSTM-MHA model at the frozen threshold τ",
          ["Metric", "Mean ± SD over 3 seeds", "Seed 42", "95% CI (seed 42)"], rows,
          f"Threshold τ (seed 42) = {ref.thr:.4f}; confusion TP={t42['tp']}, FP={t42['fp']}, "
          f"TN={t42['tn']}, FN={t42['fn']}; parameters {ref.r['params']:,}; "
          f"FPR target met (upper CI bound < 3%): {'yes' if ref.ci['fpr'][1] < 0.03 else 'no'}; "
          f"seeds meeting FPR ≤ 3% on test: {sum(r.test['fpr'] <= 0.03 for r in H)}/3.")
    summary["hybrid_seed42"] = {k: t42[k] for k in ("fpr", "recall", "precision", "f1", "auc")}
    summary["hybrid_fpr_ci"] = ref.ci["fpr"]

    # ── Table 5.7: prevalence
    rec, fpr = t42["recall"], t42["fpr"]
    rows = []
    for prev in (0.001, 0.005, 0.01, 0.05, 0.10):
        prec = rec * prev / (rec * prev + fpr * (1 - prev))
        fa = fpr * (1 - prev) * 10000
        rows.append([pct(prev, 1), pct(prec, 1), f"{fa:,.0f}", f"{rec * prev * 10000:,.0f}"])
    T.add("table_5_7", "Table 5.7: Expected precision of the Bi-LSTM-MHA model at different prevalences",
          ["Malicious share", "Expected precision", "False alarms per 10,000 chains",
           "Detections per 10,000 chains"], rows,
          f"From the seed-42 test recall ({pct(rec)}) and FPR ({pct(fpr)}).")

    # ── Tables 5.8 and 5.9: ablations
    variants = [(ARCH_NAMES[a], final[a]) for a in ARCH_NAMES] + [
        ("Hybrid without class weighting", abl["noclassweight"]),
        ("Hybrid with fixed threshold 0.5", abl["threshold05"])]
    T.add("table_5_8", "Table 5.8: Test results of the hybrid and its ablation variants (mean ± SD over 3 seeds)",
          ["Variant", "FPR", "Recall", "F1-score", "AUC-ROC", "Parameters"],
          [[n, mean_sd(rs, "fpr", True), mean_sd(rs, "recall", True), mean_sd(rs, "f1", False),
            mean_sd(rs, "auc", False), f"{rs[0].r['params']:,}"] for n, rs in variants])
    rows, forest_items = [], []
    for n, rs in variants[1:]:
        c = paired(ref, rs[0], rng)
        rows.append([n, dpp(c["dfpr"], c["dfpr_ci"]), dpp(c["drecall"], c["drecall_ci"]),
                     pval(c["mcnemar_p_benign"])])
        forest_items.append((n, c))
    T.add("table_5_9", "Table 5.9: Paired differences from the hybrid on the same test chains (seed 42)",
          ["Variant", "ΔFPR (95% CI)", "ΔRecall (95% CI)", "McNemar p (benign)"], rows,
          "pp = percentage points; positive ΔFPR = more false alarms than the hybrid.")

    # ── Table 5.10: features
    rows, fitems = [[f"Full hybrid ({len(names)} features)", pct(t42["fpr"]), pct(t42["recall"]), "—", "—"]], []
    for v, lab in FEATURE_NAMES.items():
        r = feats[v]
        c = paired(ref, r, rng)
        rows.append([lab, pct(r.test["fpr"]), pct(r.test["recall"]),
                     dpp(c["dfpr"], c["dfpr_ci"]), dpp(c["drecall"], c["drecall_ci"])])
        fitems.append((lab, c))
    T.add("table_5_10", "Table 5.10: Effect of removing one feature dimension or hiding a possible shortcut (seed 42)",
          ["Variant", "FPR", "Recall", "ΔFPR (95% CI)", "ΔRecall (95% CI)"], rows)

    # ── Table 5.11: published approaches
    rows, comp_runs = [], {}
    for c in ("do2025", "asiri2024"):
        pick = max(("seed", "landing"), key=lambda u: urlc[(c, u)].r["validation"]["f1"])
        comp_runs[c] = (urlc[(c, pick)], f"{COMP_NAMES[c]}, {pick} URL")
    for c, r in seqc.items():
        comp_runs[c] = (r, COMP_NAMES[c])
    comp_runs["matched"] = (matched, "Bi-LSTM-MHA at matched size (64 units, untuned)")
    rows.append(["Bi-LSTM-MHA (tuned, seed 42)", pct(t42["fpr"]), pct(t42["recall"]), num(t42["f1"]),
                 num(t42["auc"]), "—", "—", f"{ref.r['params']:,}"])
    for key, (r, lab) in comp_runs.items():
        c = paired(ref, r, rng)
        rows.append([lab, pct(r.test["fpr"]), pct(r.test["recall"]), num(r.test["f1"]), num(r.test["auc"]),
                     dpp(c["dfpr"], c["dfpr_ci"]), pval(c["mcnemar_p_benign"]), f"{r.r.get('params', 0):,}"])
        forest_items.append((lab, c))
    T.add("table_5_11", "Table 5.11: The hybrid against the re-implemented benchmark studies (seed 42)",
          ["Model", "FPR", "Recall", "F1", "AUC", "ΔFPR vs hybrid (95% CI)", "McNemar p (benign)", "Parameters"],
          rows, "For the two single-URL detectors the URL view (clicked or landing) with the higher "
                "VALIDATION F1 is shown; both views are in Table A (appendix_url_views).")
    T.add("appendix_url_views", "Table A: Single-URL detectors in both URL views",
          ["Model", "URL", "FPR", "Recall", "F1", "AUC", "Val. F1"],
          [[COMP_NAMES[c], u, pct(r.test["fpr"]), pct(r.test["recall"]), num(r.test["f1"]),
            num(r.test["auc"]), num(r.r["validation"]["f1"])] for (c, u), r in urlc.items()])

    # ── Table 5.12: baselines
    rows = []
    for (m, v), r in base.items():
        c = paired(ref, r, rng)
        rows.append([BASE_NAMES[m], v, pct(r.test["fpr"]), pct(r.test["recall"]), num(r.test["f1"]),
                     num(r.test["auc"]), dpp(c["dfpr"], c["dfpr_ci"]), dpp(c["drecall"], c["drecall_ci"]),
                     pval(c["mcnemar_p_benign"])])
    T.add("table_5_12", "Table 5.12: Conventional baselines in chain and landing views (seed 42)",
          ["Model", "View", "FPR", "Recall", "F1", "AUC", "ΔFPR vs hybrid", "ΔRecall vs hybrid",
           "McNemar p (benign)"], rows)

    # ── Table 5.13: chain length
    L = np.array([length.get(s, 0) for s in ref.seed_id])
    buckets = [("1 redirect", 2, 2), ("2 redirects", 3, 3), ("3 redirects", 4, 4), ("4+ redirects", 5, 99)]
    rows, lens = [], []
    for lab, lo, hi in buckets:
        i = (L >= lo) & (L <= hi)
        ben, mal = i & (ref.y == 0), i & (ref.y == 1)
        f, fc = rate_ci(int(ref.p[ben].sum()), int(ben.sum()), rng)
        r_, rc = rate_ci(int(ref.p[mal].sum()), int(mal.sum()), rng)
        rows.append([lab, f"{int(ben.sum()):,}", f"{int(mal.sum()):,}", f"{pct(f)} {ci_pct(fc)}",
                     f"{pct(r_)} {ci_pct(rc)}"])
        lens.append((lab, f, fc, r_, rc))
    T.add("table_5_13", "Table 5.13: Test results of the hybrid by number of redirects (seed 42)",
          ["Chain", "Benign", "Malicious", "FPR (95% CI)", "Recall (95% CI)"], rows)

    # ── Table 5.14: by source
    rows = []
    for s in sorted(set(ref.source)):
        i = ref.source == s
        ben, mal = i & (ref.y == 0), i & (ref.y == 1)
        if ben.any():
            f, fc = rate_ci(int(ref.p[ben].sum()), int(ben.sum()), rng)
            rows.append([s, "benign", f"{int(ben.sum()):,}", f"FPR {pct(f)} {ci_pct(fc)}"])
        if mal.any():
            r_, rc = rate_ci(int(ref.p[mal].sum()), int(mal.sum()), rng)
            rows.append([s, "malicious", f"{int(mal.sum()):,}", f"Recall {pct(r_)} {ci_pct(rc)}"])
    T.add("table_5_14", "Table 5.14: Test FPR by benign source and recall by malicious source (seed 42)",
          ["Source", "Class", "Test chains", "Result (95% CI)"], rows)

    # ── Figure 5.1: per day
    days = np.array([datetime.fromtimestamp(t, SAST).date() if t > 0 else None for t in d["t"]])
    ud = sorted(x for x in set(days) if x is not None)
    mal_d = [int(((days == x) & (y_all == 1)).sum()) for x in ud]
    ben_d = [int(((days == x) & (y_all == 0)).sum()) for x in ud]
    fig, ax = plt.subplots(figsize=(6.3, 2.8))
    xs = np.arange(len(ud))
    ax.bar(xs, ben_d, color="white", edgecolor="black", lw=0.6, label="Benign")
    ax.bar(xs, mal_d, bottom=ben_d, color="black", label="Malicious")
    ax.set_xticks(xs)
    ax.set_xticklabels([x.strftime("%d %b") for x in ud], rotation=90, fontsize=7)
    ax.set_ylabel("Labelled chains")
    ax.legend(frameon=False)
    save(fig, out, "figure_5_1_chains_per_day")

    # ── Figure 5.2: redirects per chain
    red = L_all - 1
    ks = np.arange(1, 9)
    share = lambda m: [((red == k) if k < 8 else (red >= k))[m].mean() for k in ks]
    fig, ax = plt.subplots(figsize=(5.5, 2.8))
    ax.bar(ks - 0.2, share(y_all == 0), 0.4, color="white", edgecolor="black", label="Benign")
    ax.bar(ks + 0.2, share(y_all == 1), 0.4, color="black", label="Malicious")
    ax.set_xticks(ks)
    ax.set_xticklabels([str(k) for k in ks[:-1]] + ["8+"])
    ax.set_xlabel("Redirects in the chain")
    ax.set_ylabel("Share of chains")
    ax.legend(frameon=False)
    save(fig, out, "figure_5_2_redirects_per_chain")

    # ── Figure 5.3: mechanisms (every hop after the first)
    X = d["X"]
    hop = np.arange(X.shape[1])[None, :]
    valid = (hop >= 1) & (hop < L_all[:, None])
    groups = {"HTTP 3xx": [col[f"via_http_{c}"] for c in (301, 302, 303, 307, 308)],
              "Meta refresh": [col["via_meta_refresh"]], "JavaScript": [col["via_js"]],
              "Other": [col["via_other"]]}
    fig, ax = plt.subplots(figsize=(5.5, 2.8))
    hatches = ["", "///", "...", "xxx"]
    for j, (cls, lab) in enumerate(((0, "Benign"), (1, "Malicious"))):
        v = valid & (y_all == cls)[:, None]
        cnt = {g: (X[..., cols_].sum(-1)[v] > 0.5).sum() for g, cols_ in groups.items()}
        tot = max(sum(cnt.values()), 1)
        left = 0
        for (g, cols_), h in zip(groups.items(), hatches):
            sh = cnt[g] / tot
            ax.barh(j, sh, left=left, color="white" if h else "black", hatch=h, edgecolor="black",
                    label=g if j == 0 else None)
            left += sh
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Benign", "Malicious"])
    ax.set_xlabel("Share of redirect hops")
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.25))
    save(fig, out, "figure_5_3_mechanisms")

    # ── Figure 5.4: training curves (from the run log)
    log = C / "logs" / "final_hybrid_s42.log"
    if log.exists():
        txt = log.read_text(encoding="utf-8", errors="ignore").split("$ ")[-1]
        ep = [(float(a), float(b)) for a, b in re.findall(r"loss: ([\d.]+) - val_auc: ([\d.]+)", txt)]
        if ep:
            loss, vauc = zip(*ep)
            e = np.arange(1, len(ep) + 1)
            fig, ax = plt.subplots(figsize=(5.5, 2.8))
            ax.plot(e, loss, "k-o", ms=3, label="Training loss")
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Training loss")
            ax2 = ax.twinx()
            ax2.spines["right"].set_visible(True)
            ax2.plot(e, vauc, "k--s", ms=3, mfc="white", label="Validation AUC-ROC")
            ax2.set_ylabel("Validation AUC-ROC")
            best = int(np.argmax(vauc)) + 1
            ax2.axvline(best, color="black", ls=":", lw=0.8)
            ax2.annotate(f"restored epoch {best}", (best, min(vauc)), xytext=(4, 0),
                         textcoords="offset points", fontsize=8)
            h1, l1 = ax.get_legend_handles_labels()
            h2, l2 = ax2.get_legend_handles_labels()
            ax.legend(h1 + h2, l1 + l2, frameon=False, loc="center right")
            save(fig, out, "figure_5_4_training_curves")

    # ── Figure 5.5: ROC (log FPR axis, operating points)
    roc_set = [(ref, "Bi-LSTM-MHA", "k-"), (final["bilstm"][0], "Bi-LSTM", "k--"),
               (base[("rf", "chain")], "Random Forest (chain)", "k-."),
               (comp_runs["do2025"][0], "Do et al.", "k:")]
    fig, ax = plt.subplots(figsize=(5.0, 3.6))
    for r, lab, ls in roc_set:
        f, t_, _ = roc_curve(r.y, r.s)
        ax.plot(np.maximum(f, 1e-4), t_, ls, lw=1, label=f"{lab} (AUC {r.test['auc']:.3f})")
    ax.plot(t42["fpr"], t42["recall"], "ko", ms=5, mfc="white", label="Hybrid at τ")
    ax.axvline(0.03, color="black", lw=0.6, ls=(0, (1, 3)))
    ax.set_xscale("log")
    ax.set_xlim(1e-3, 1)
    ax.set_ylim(0.5, 1.0)
    ax.set_xlabel("False positive rate (log scale)")
    ax.set_ylabel("True positive rate")
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    save(fig, out, "figure_5_5_roc")

    # ── Figure 5.6: recall against the FPR limit (read from the test ROC)
    f, t_, _ = roc_curve(ref.y, ref.s)
    lim = np.linspace(0.005, 0.06, 60)
    rr = [t_[f <= l].max() for l in lim]
    fig, ax = plt.subplots(figsize=(5.0, 2.8))
    ax.plot(100 * lim, rr, "k-")
    ax.axvline(3, color="black", ls="--", lw=0.8)
    ax.annotate("3% target", (3, min(rr)), xytext=(4, 0), textcoords="offset points", fontsize=8)
    ax.set_xlabel("FPR limit (%)")
    ax.set_ylabel("Test recall")
    save(fig, out, "figure_5_6_recall_vs_fpr_limit")

    # ── Figure 5.7: confusion matrix
    cm = np.array([[t42["tn"], t42["fp"]], [t42["fn"], t42["tp"]]])
    fig, ax = plt.subplots(figsize=(3.2, 2.8))
    ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Greys", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            v = cm[i, j] / cm[i].sum()
            ax.text(j, i, f"{cm[i, j]:,}\n({100 * v:.1f}%)", ha="center", va="center",
                    color="white" if v > 0.5 else "black")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Benign", "Malicious"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["Benign", "Malicious"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.spines[:].set_visible(True)
    save(fig, out, "figure_5_7_confusion_matrix")

    # ── Figures 5.8 and 5.9: forest plots
    fig, ax = plt.subplots(figsize=(6.0, 0.32 * len(forest_items) + 0.8))
    forest(ax, [n for n, _ in forest_items], [c["dfpr"] for _, c in forest_items],
           [c["dfpr_ci"] for _, c in forest_items], "Difference in test FPR from the hybrid (percentage points)")
    save(fig, out, "figure_5_8_dfpr_forest")
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 0.32 * len(fitems) + 0.9), sharey=True)
    forest(axs[0], [n for n, _ in fitems], [c["dfpr"] for _, c in fitems], [c["dfpr_ci"] for _, c in fitems],
           "ΔFPR (pp)")
    forest(axs[1], [n for n, _ in fitems], [c["drecall"] for _, c in fitems],
           [c["drecall_ci"] for _, c in fitems], "ΔRecall (pp)")
    save(fig, out, "figure_5_9_feature_ablation")

    # ── Figure 5.10: by length
    fig, ax = plt.subplots(figsize=(5.0, 2.8))
    xs = np.arange(len(lens))
    for off, k, mk, lab in ((-0.1, 1, "s", "FPR"), (0.1, 3, "o", "Recall")):
        v = np.array([x[k] for x in lens]); c = np.array([x[k + 1] for x in lens])
        ax.errorbar(xs + off, 100 * v, yerr=[100 * (v - c[:, 0]), 100 * (c[:, 1] - v)], fmt=mk,
                    color="black", mfc="white" if lab == "FPR" else "black", capsize=3, label=lab)
    ax.set_xticks(xs); ax.set_xticklabels([x[0] for x in lens])
    ax.set_ylabel("%"); ax.legend(frameon=False)
    save(fig, out, "figure_5_10_by_length")

    # ── Figure 5.11: attention
    att_f = ref.dir / "test_attention.npz"
    if att_f.exists():
        a = np.load(att_f, allow_pickle=False)
        o = np.argsort(a["seed_id"])
        W, AL = a["w"][o].astype(float), a["lengths"][o].astype(int)
        recv = np.array([W[i, :AL[i], :AL[i]].mean(0).tolist() + [np.nan] * (W.shape[1] - AL[i])
                         for i in range(len(W))])
        long_ = AL >= 3
        picks = []
        for lab, m, key in (("Correct malicious", (ref.y == 1) & ref.p, -1),
                            ("Correct benign", (ref.y == 0) & ~ref.p, 1),
                            ("False positive", (ref.y == 0) & ref.p, -1)):
            cand = np.where(m & long_)[0] if (m & long_).any() else np.where(m)[0]
            if len(cand):
                picks.append((lab, cand[np.argsort(key * ref.s[cand])[0]]))
        if picks:
            maxl = max(AL[i] for _, i in picks)
            fig, ax = plt.subplots(figsize=(1.0 + 0.55 * maxl, 0.5 * len(picks) + 0.9))
            M = np.array([recv[i, :maxl] for _, i in picks])
            ax.imshow(np.ma.masked_invalid(M), cmap="Greys", vmin=0, aspect="auto")
            for r_, (_, i) in enumerate(picks):
                for c_ in range(AL[i]):
                    ax.text(c_, r_, f"{M[r_, c_]:.2f}", ha="center", va="center", fontsize=7,
                            color="white" if M[r_, c_] > np.nanmax(M) * 0.6 else "black")
            ax.set_yticks(range(len(picks)))
            ax.set_yticklabels([f"{lab} (p={ref.s[i]:.2f})" for lab, i in picks])
            ax.set_xticks(range(maxl))
            ax.set_xticklabels(["Seed"] + [f"Hop {k}" for k in range(1, maxl)])
            ax.spines[:].set_visible(True)
            save(fig, out, "figure_5_11_attention")
            summary["attention_examples"] = [{"case": lab, "seed_id": str(ref.seed_id[i])} for lab, i in picks]

    # ── Figure 6.1
    best_var = max(["bilstm", "attn", "lstm_attn", "lstm", "cnn"], key=lambda a: final[a][0].test["f1"])
    best_cmp = max([k for k in comp_runs if k != "matched"], key=lambda k: comp_runs[k][0].test["f1"])
    best_base = max(base, key=lambda k: base[k].test["f1"])
    items = [("Bi-LSTM-MHA", ref), (ARCH_NAMES[best_var], final[best_var][0]),
             (comp_runs[best_cmp][1], comp_runs[best_cmp][0]),
             (f"{BASE_NAMES[best_base[0]]} ({best_base[1]})", base[best_base])]
    fig, ax = plt.subplots(figsize=(6.0, 2.4))
    yy = np.arange(len(items))[::-1]
    for y_, (lab, r) in zip(yy, items):
        c = r.ci["fpr"]
        ax.plot([100 * c[0], 100 * c[1]], [y_, y_], "k-")
        ax.plot(100 * r.test["fpr"], y_, "ks", ms=4)
    ax.axvline(3, color="black", ls="--", lw=0.8)
    ax.set_yticks(yy); ax.set_yticklabels([lab for lab, _ in items])
    ax.set_xlabel("Test FPR (%) with 95% CI; dashed line = 3% target")
    save(fig, out, "figure_6_1_fpr_vs_target")

    T.write()
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(f"[✓] tables  -> {out / 'tables.md'}")
    print(f"[✓] figures -> {out / 'figures'} ({len(list((out / 'figures').glob('*.png')))} files)")
    print(f"    hybrid seed 42: FPR {pct(t42['fpr'])} {ci_pct(ref.ci['fpr'])}  recall {pct(t42['recall'])}  "
          f"F1 {t42['f1']:.4f}  AUC {t42['auc']:.4f}")


if __name__ == "__main__":
    main()
