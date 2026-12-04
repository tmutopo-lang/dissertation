"""
run_iter2.py
────────────
Dissertation: Malicious Redirect Chain Detection
DSRM iteration 2 — Design and Development (see docs/iteration2_design.md)

Trains the iteration-2 hybrid exactly as fixed in the design note, written
before drift set 2 was collected: the tuned iteration-1 hyperparameters, the
six temporal features set to zero, and the threshold calibrated to a
validation FPR of at most 1.5% instead of 3%. Seeds 42, 43 and 44. Nothing is
searched or tuned again. Finished runs are skipped, so the script can simply
be started again after an interruption.

Usage (Colab):
  python run_iter2.py --data <dir>/dataset_nourl.npz --out <dir>/results
"""

import argparse
import json
import sys
import time
from pathlib import Path

from run_all import VARIANTS, make_variant, run, tuned_args

SEEDS = [42, 43, 44]
TARGET = 0.015


def main():
    ap = argparse.ArgumentParser(description="Train the iteration-2 hybrid")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--variants", default="/content/variants")
    args = ap.parse_args()
    out = Path(args.out)
    done = out / "done"
    done.mkdir(parents=True, exist_ok=True)
    data = Path(args.variants) / "no_temporal.npz"
    make_variant(args.data, Path(args.data).parent / "features.json", VARIANTS["no_temporal"], data)
    for s in SEEDS:
        name = f"iter2_hybrid_s{s}"
        if (done / f"{name}.txt").exists():
            print(f"[=] {name}: already finished")
            continue
        print(f"\n######## {name} ########", flush=True)
        cmd = [sys.executable, "-u", "train_model.py", "--data", str(data),
               *tuned_args(out / "tuning", "hybrid"), "--seed", str(s),
               "--target-fpr", str(TARGET), "--out", str(out / "iter2"), "--tag", name]
        t0 = time.time()
        if run(cmd, out / "logs" / f"{name}.log") != 0:
            sys.exit(f"[!] {name} stopped with an error")
        runs = sorted((out / "iter2").glob(f"{name}_*"), key=lambda p: p.stat().st_mtime)
        (done / f"{name}.txt").write_text(json.dumps(
            {"run_dir": str(runs[-1]), "minutes": round((time.time() - t0) / 60, 1),
             "command": " ".join(cmd)}, indent=2))
    print("\n[✓] iteration 2 trained")


if __name__ == "__main__":
    main()
