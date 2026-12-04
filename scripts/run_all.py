"""
run_all.py
──────────
Dissertation: Malicious Redirect Chain Detection
DSRM Activity 4/5 — Demonstration and Evaluation (Chapter 5: every GPU run)

Runs the whole training plan in a fixed order and records each finished run,
so that the script can simply be started again after an interruption and it
continues with the first run that has not finished:

  1. hyperparameter search, 20 trials for each of the six architectures
     (validation partition only; tune.py --resume keeps finished trials)
  2. final runs: the six tuned architectures x 3 seeds          (Table 5.6, 5.8)
  3. FPR-mechanism ablations of the tuned hybrid x 3 seeds:
     no class weighting, fixed threshold 0.5                    (Table 5.8, 5.9)
  4. hybrid at the matched, untuned size of 64 units, seed 42  (Table 5.11)
  5. feature-dimension and shortcut variants, tuned hybrid,
     seed 42                                                    (Table 5.10)
  6. the three flow-sequence comparators, seed 42              (Table 5.11)

The single-URL comparators and the conventional baselines need the URLs or no
GPU and are run on the local machine instead (comparators.py, baselines.py).

The feature variants are made here from the main dataset by zeroing the same
columns build_dataset.py zeroes (--drop-dim, --seed-url drop,
--url-features none), so every variant has exactly the same chains in the
same order as the main dataset.

Usage:
  python run_all.py --data <dir>/dataset_nourl.npz --out <dir>/results
  python run_all.py ... --status       # list what is finished and what is left
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ARCHS = ["hybrid", "bilstm", "lstm", "lstm_attn", "attn", "cnn"]
SEEDS = [42, 43, 44]
HEADS = {"256-128": [256, 128], "128-64": [128, 64]}
VARIANTS = {                       # name -> (dimension to zero | special case)
    "no_url": "url", "no_network": "network", "no_behavioural": "behavioural",
    "no_content": "content", "no_temporal": "temporal",
    "seed_hop_hidden": "seed_hop", "url_hidden": "url_all_hops",
}
COMPARATORS = ["zhao2023", "wang2023", "alhassan2024"]


def tuned_args(tuning_dir, arch):
    p = json.loads((tuning_dir / f"{arch}.json").read_text())["best_params"]
    return ["--arch", arch, "--units", str(p["units"]), "--layers", str(p["layers"]),
            "--heads", str(p["heads"]), "--dropout", f"{p['dropout']:.4f}",
            "--lr", f"{p['lr']:.6f}", "--batch", str(p["batch"]),
            "--dense", *map(str, HEADS[p["dense"]])]


def make_variant(data, features_json, kind, path):
    if path.exists():
        return
    names = json.loads(Path(features_json).read_text())["names"]
    dims = np.array([n.split(":", 1)[0] for n in names])
    d = dict(np.load(data, allow_pickle=False))
    X = d["X"].copy()
    if kind == "seed_hop":
        X[:, 0, dims == "url"] = 0.0
    elif kind == "url_all_hops":
        X[:, :, dims == "url"] = 0.0
    else:
        assert (dims == kind).any(), f"no features in dimension {kind}"
        X[:, :, dims == kind] = 0.0
    d["X"] = X
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **d)
    col = "url" if kind in ("seed_hop", "url_all_hops") else kind
    print(f"[*] variant {path.stem}: {int((dims == col).sum())} feature columns zeroed"
          f"{' on the first hop' if kind == 'seed_hop' else ''}")


def plan(args):
    out = Path(args.out)
    tuning = out / "tuning"
    jobs = []
    for arch in ARCHS:
        for s in SEEDS:
            jobs.append((f"final_{arch}_s{s}", "final", "train",
                         lambda a=arch, s=s: tuned_args(tuning, a) + ["--seed", str(s)], args.data))
    for s in SEEDS:
        jobs.append((f"ablation_noclassweight_s{s}", "ablation", "train",
                     lambda s=s: tuned_args(tuning, "hybrid") + ["--seed", str(s), "--no-class-weight"],
                     args.data))
        jobs.append((f"ablation_threshold05_s{s}", "ablation", "train",
                     lambda s=s: tuned_args(tuning, "hybrid") + ["--seed", str(s),
                                                                 "--fixed-threshold", "0.5"],
                     args.data))
    jobs.append(("matched64_hybrid_s42", "matched", "train",
                 lambda: ["--arch", "hybrid", "--units", "64", "--layers", "1", "--seed", "42"],
                 args.data))
    for v in VARIANTS:
        jobs.append((f"feature_{v}_s42", "features", "train",
                     lambda: tuned_args(tuning, "hybrid") + ["--seed", "42"],
                     str(Path(args.variants) / f"{v}.npz")))
    for c in COMPARATORS:
        jobs.append((f"comparator_{c}_s42", "comparators", "compare",
                     lambda c=c: ["--model", c, "--seed", "42"], args.data))
    return jobs


def run(cmd, log):
    """Run a command, show its output live and keep a copy in the log file."""
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a", encoding="utf-8") as f:
        f.write(f"\n$ {' '.join(cmd)}\n")
        p = subprocess.Popen(cmd, cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, bufsize=1)
        for line in p.stdout:
            if "WARNING:tensorflow" in line or "placeholder is deprecated" in line:
                continue
            sys.stdout.write(line)
            sys.stdout.flush()
            f.write(line)
            f.flush()
        p.wait()
    return p.returncode


def main():
    ap = argparse.ArgumentParser(description="Run the full GPU training plan, resumable")
    ap.add_argument("--data", required=True, help="dataset without URL arrays")
    ap.add_argument("--out", required=True, help="results folder (on Google Drive)")
    ap.add_argument("--variants", default="/content/variants",
                    help="where the feature-variant datasets are written (local disk)")
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--status", action="store_true", help="only list finished and remaining runs")
    args = ap.parse_args()

    out = Path(args.out)
    done_dir, logs = out / "done", out / "logs"
    done_dir.mkdir(parents=True, exist_ok=True)
    jobs = plan(args)
    tuned = [a for a in ARCHS if (out / "tuning" / f"{a}.json").exists()]
    finished = [j for j in jobs if (done_dir / f"{j[0]}.txt").exists()]
    print(f"[*] search finished for {len(tuned)}/{len(ARCHS)} architectures; "
          f"{len(finished)}/{len(jobs)} runs finished")
    if args.status:
        for j in jobs:
            print(f"  {'done' if (done_dir / f'{j[0]}.txt').exists() else '    '}  {j[0]}")
        return

    # 1. hyperparameter search (resumable trial by trial)
    if len(tuned) < len(ARCHS):
        code = run([sys.executable, "-u", "tune.py", "--data", args.data, "--arch", "all",
                       "--trials", str(args.trials), "--epochs", "20", "--resume",
                       "--out", str(out / "tuning")], logs / "tuning.log")
        if code != 0:
            sys.exit(f"[!] search stopped with an error (code {code}); see {logs / 'tuning.log'}")

    # 2-6. every other run, skipping those already finished
    for name, group, kind, extra, data in jobs:
        marker = done_dir / f"{name}.txt"
        if marker.exists():
            continue
        if name.startswith("feature_"):
            v = name[len("feature_"):-len("_s42")]
            make_variant(args.data, Path(args.data).parent / "features.json", VARIANTS[v], Path(data))
        print(f"\n######## {name} ########", flush=True)
        script = "train_model.py" if kind == "train" else "comparators.py"
        cmd = [sys.executable, "-u", script, "--data", data, *extra(),
               "--out", str(out / group), "--tag", name]
        t0 = time.time()
        code = run(cmd, logs / f"{name}.log")
        if code != 0:
            sys.exit(f"[!] {name} stopped with an error (code {code}); see {logs / (name + '.log')}")
        runs = sorted((out / group).glob(f"{name}_*"), key=lambda p: p.stat().st_mtime)
        marker.write_text(json.dumps({"run_dir": str(runs[-1]) if runs else None, "minutes": round((time.time() - t0) / 60, 1),
                                      "command": " ".join(cmd)}, indent=2))

    print("\n[✓] every run in the plan is finished")


if __name__ == "__main__":
    main()
