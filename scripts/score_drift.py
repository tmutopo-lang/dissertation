"""
score_drift.py
──────────────
Dissertation: Malicious Redirect Chain Detection
DSRM Activity 5 — Evaluation (Chapter 5: the drift set)

Scores the drift set (chains crawled after the corpus was frozen) with every
saved Keras model from train_model.py, without retraining anything: each model
uses its own saved standardisation (scaler.npz) and its own threshold frozen
on the validation partition (report.json). Results are written next to each
run as drift_scores.npz and drift_report.json.

As a check that the saved models load correctly, every model first re-scores
the original test partition and must reproduce its saved test scores.

Usage (Colab):
  python score_drift.py --runs <results> --drift drift_nourl.npz --data dataset_nourl.npz
"""

import argparse
import json
from pathlib import Path

import numpy as np
import keras

from eval_common import bootstrap, calibrate, metrics, temporal_split
from train_model import MaskedMeanPool


def prepare(X, L, mu, sd):
    mask = np.arange(X.shape[1])[None, :] < L[:, None]
    Xs = (X - mu) / sd
    Xs[~mask] = 0.0
    return Xs.astype(np.float32), mask


def main():
    ap = argparse.ArgumentParser(description="Score the drift set with every saved model")
    ap.add_argument("--runs", required=True, help="results folder holding final/, ablation/, matched/")
    ap.add_argument("--drift", required=True, help="drift dataset without URL arrays")
    ap.add_argument("--data", required=True, help="main dataset (for the reload check)")
    ap.add_argument("--groups", default="final,ablation,matched,iter2")
    ap.add_argument("--name", default="drift", help="file prefix for the outputs, e.g. drift2")
    ap.add_argument("--rule", type=float, default=None,
                    help="also threshold at this validation FPR (iteration-2 rule, e.g. 0.015)")
    ap.add_argument("--features", default=None, help="features.json, to zero the temporal columns "
                    "for models trained without them")
    args = ap.parse_args()

    D = np.load(args.drift, allow_pickle=False)
    Xd, Ld, yd = D["X"], D["lengths"].astype(int), D["y"].astype(int)
    M = np.load(args.data, allow_pickle=False)
    _, va, te = temporal_split(len(M["y"]), M["source"])
    Xt, Lt = M["X"][te], M["lengths"][te].astype(int)
    Xv, Lv, yv = M["X"][va], M["lengths"][va].astype(int), M["y"][va].astype(int)
    temporal = None
    if args.features:
        names = json.loads(Path(args.features).read_text())["names"]
        temporal = np.array([n.startswith("temporal:") for n in names])
    print(f"[*] drift set: {len(yd):,} chains ({int(yd.sum()):,} malicious)")

    folders = sorted(p.parent for g in args.groups.split(",")
                     for p in (Path(args.runs) / g).glob("*/model.keras"))
    for f in folders:
        if (f / f"{args.name}_report.json").exists():
            print(f"[=] {f.name}: already scored")
            continue
        r = json.loads((f / "report.json").read_text())
        sc = np.load(f / "scaler.npz")
        model = keras.models.load_model(f / "model.keras", custom_objects={"MaskedMeanPool": MaskedMeanPool},
                                        compile=False)
        # reload check on the original test partition
        saved = np.load(f / "test_scores.npz", allow_pickle=False)
        no_temp = "no_temporal" in str(r.get("args", {}).get("data", ""))
        if no_temp and temporal is None:
            raise SystemExit(f"[!] {f.name} was trained without temporal features: pass --features")
        zero = (lambda X: np.where(temporal[None, None, :], 0.0, X)) if no_temp else (lambda X: X)
        Xs, m = prepare(zero(Xt), Lt, sc["mu"], sc["sd"])
        s_chk = model.predict([Xs, m], batch_size=512, verbose=0).ravel()
        diff = float(np.abs(s_chk - saved["s"]).max())
        if diff > 1e-3:
            raise SystemExit(f"[!] {f.name}: reloaded model does not reproduce its test scores ({diff:.4f})")

        Xs, m = prepare(zero(Xd), Ld, sc["mu"], sc["sd"])
        s = model.predict([Xs, m], batch_size=512, verbose=0).ravel()
        thr = float(r["threshold"])
        rep = {"run": r["run"], "threshold": thr, "reload_check_max_diff": diff,
               "drift": metrics(yd, s, thr), "drift_ci95": bootstrap(yd, s, thr)}
        if args.rule is not None and r["args"].get("fixed_threshold") is None:
            Xs, m = prepare(zero(Xv), Lv, sc["mu"], sc["sd"])
            s_va = model.predict([Xs, m], batch_size=512, verbose=0).ravel()
            t2 = float(calibrate(yv, s_va, args.rule))
            rep.update({"rule": args.rule, "threshold_rule": t2, "val_fpr_rule": float(((s_va >= t2) & (yv == 0)).sum() / max((yv == 0).sum(), 1)),
                        "drift_rule": metrics(yd, s, t2), "drift_rule_ci95": bootstrap(yd, s, t2)})
        dm = rep.get("drift_rule", rep["drift"])
        np.savez(f / f"{args.name}_scores.npz", y=yd, s=s, seed_id=D["seed_id"], source=D["source"])
        (f / f"{args.name}_report.json").write_text(json.dumps(rep, indent=2))
        print(f"[✓] {f.name}: {args.name} FPR {100 * dm['fpr']:.2f}%  recall {100 * dm['recall']:.2f}%  "
              f"F1 {dm['f1']:.4f}  (reload check {diff:.1e})", flush=True)
    print("[✓] every saved model scored on the drift set")


if __name__ == "__main__":
    main()
