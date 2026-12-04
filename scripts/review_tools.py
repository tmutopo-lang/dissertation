"""
review_tools.py
───────────────
Dissertation: Malicious Redirect Chain Detection
Chapter 5 — label quality, error review, domain overlap and collection counts

  python scripts/review_tools.py sample      # writes the review sheets (CSV) to review/
  python scripts/review_tools.py summarise   # after the sheets are filled in: Table 5.3 numbers
  python scripts/review_tools.py overlap     # train/test domain overlap and its effect on FPR/recall
  python scripts/review_tools.py seeds       # seeds crawled during the collection window
  python scripts/review_tools.py relink      # rewrite the VirusTotal links in the sheets (keeps judgements)
  python scripts/review_tools.py ch4         # partition dates, chains at the 15-redirect cap, package versions
  python scripts/review_tools.py recheck     # automated VirusTotal re-check of label_review.csv (needs $env:VT_API_KEY)

The review sheets hold DEFANGED URLs only (hxxp, [.]). Never open the pages
themselves: judge each chain from the URLs and from its VirusTotal report,
which the sheet links to (the link opens VirusTotal, not the page).
"""

import argparse
import csv
import glob
import hashlib
import json
import math
import os
import time
import urllib.error
import urllib.request
import random
from datetime import date
from pathlib import Path
from urllib.parse import quote, urlsplit

import numpy as np

DATA = "data/frozen/2026-11-24/dataset.npz"
RUNS = "results/colab/results/final"
OUT = Path("review")
TWO_LEVEL = {"co", "com", "org", "net", "gov", "ac", "edu", "ltd", "plc"}


def temporal_split(n, source, frac=(0.8, 0.1, 0.1)):
    """Same split as eval_common.temporal_split: rows are already in time order within each source."""
    from eval_common import temporal_split as ts
    return ts(n, source)


def defang(u):
    return str(u).replace("http", "hxxp", 1).replace(".", "[.]")


def vt_link(u):
    # VirusTotal's URL report page is keyed by the SHA-256 of the URL; the
    # /gui/search/ form fails for long URLs ("page does not exist").
    return "https://www.virustotal.com/gui/url/" + hashlib.sha256(str(u).encode()).hexdigest()


def reg_domain(u):
    """Registered domain, approximately: last two labels, or three for country second levels (co.za)."""
    host = (urlsplit(str(u)).hostname or "").lower().strip(".")
    if not host or host.replace(".", "").isdigit():
        return host
    parts = host.split(".")
    if len(parts) >= 3 and parts[-2] in TWO_LEVEL and len(parts[-1]) == 2:
        return ".".join(parts[-3:])
    return ".".join(parts[-2:])


def load():
    d = np.load(DATA, allow_pickle=False)
    return {k: d[k] for k in d.files}


def hybrid_run():
    hits = sorted(glob.glob(f"{RUNS}/final_hybrid_s42_*/report.json"))
    if not hits:
        raise SystemExit(f"[!] no final_hybrid_s42 run under {RUNS}")
    f = Path(hits[-1]).parent
    r = json.loads((f / "report.json").read_text())
    s = np.load(f / "test_scores.npz", allow_pickle=False)
    return dict(zip(s["seed_id"], s["s"])), float(r["threshold"])


def write(path, rows, header):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"[✓] {len(rows)} rows -> {path}")


def sample(args):
    d = load()
    rng = random.Random(42)
    y, L = d["y"].astype(int), d["lengths"].astype(int)
    head = ["id", "label", "source", "redirects", "seed_url (defanged)", "landing_url (defanged)",
            "virustotal_seed", "virustotal_landing", "judgement (correct / wrong / unclear)", "note"]
    rows = []
    for cls, name in ((1, "malicious"), (0, "benign")):
        idx = rng.sample(list(np.where(y == cls)[0]), 50)
        for i in idx:
            rows.append([str(d["seed_id"][i]), name, str(d["source"][i]), int(L[i] - 1),
                         defang(d["seed_url"][i]), defang(d["landing_url"][i]),
                         vt_link(d["seed_url"][i]), vt_link(d["landing_url"][i]), "", ""])
    write(OUT / "label_review.csv", rows, head)

    # false positives and false negatives of the hybrid (seed 42) on the test partition
    scores, thr = hybrid_run()
    _, _, te = temporal_split(len(y), d["source"])
    fp = [i for i in te if y[i] == 0 and scores.get(d["seed_id"][i], 0) >= thr]
    fn = [i for i in te if y[i] == 1 and scores.get(d["seed_id"][i], 1) < thr]
    head2 = ["id", "error", "source", "redirects", "score", "seed_url (defanged)", "landing_url (defanged)",
             "virustotal_landing", "kind of chain (e.g. tracker, shortener, ad, login, real phishing?)", "note"]
    rows = []
    for name, idx, k in (("false positive", fp, 30), ("false negative", fn, 20)):
        for i in rng.sample(idx, min(k, len(idx))):
            rows.append([str(d["seed_id"][i]), name, str(d["source"][i]), int(L[i] - 1),
                         f"{scores[d['seed_id'][i]]:.3f}", defang(d["seed_url"][i]),
                         defang(d["landing_url"][i]), vt_link(d["landing_url"][i]), "", ""])
    write(OUT / "error_review.csv", rows, head2)
    print(f"    test errors of the hybrid: {len(fp)} false positives, {len(fn)} false negatives")


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    c = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    m = (p + z * z / (2 * n)) / (1 + z * z / n)
    return max(0.0, m - c), min(1.0, m + c)


def summarise(args):
    text = open(OUT / "label_review.csv", encoding="utf-8-sig", errors="ignore").read()
    delim = ";" if text.splitlines()[0].count(";") > text.splitlines()[0].count(",") else ","
    rows = list(csv.DictReader(text.splitlines(), delimiter=delim))
    key = [k for k in rows[0] if k.startswith("judgement")][0]
    tot = {"correct": 0, "wrong": 0, "unclear": 0}
    print("\nTable 5.3: Manual review of 100 labelled chains")
    print(f"{'Class':<10}{'Reviewed':>9}{'Correct':>9}{'Wrong':>7}{'Unclear':>9}")
    for cls in ("malicious", "benign"):
        c = {"correct": 0, "wrong": 0, "unclear": 0}
        for r in rows:
            if r["label"] == cls:
                j = r[key].strip().lower()
                if j not in c:
                    raise SystemExit(f"[!] row {r['id']}: judgement must be correct, wrong or unclear (got '{j}')")
                c[j] += 1
        for k in c:
            tot[k] += c[k]
        print(f"{cls:<10}{sum(c.values()):>9}{c['correct']:>9}{c['wrong']:>7}{c['unclear']:>9}")
    n = tot["correct"] + tot["wrong"]
    lo, hi = wilson(tot["wrong"], n)
    print(f"\nEstimated label noise (wrong / judged): {tot['wrong']}/{n} = {100 * tot['wrong'] / n:.1f}% "
          f"(95% Wilson interval {100 * lo:.1f}–{100 * hi:.1f}%); unclear: {tot['unclear']}")


def overlap(args):
    d = load()
    y, src = d["y"].astype(int), d["source"]
    tr, _, te = temporal_split(len(y), src)
    land = np.array([reg_domain(u) for u in d["landing_url"]])
    seed = np.array([reg_domain(u) for u in d["seed_url"]])
    pair = np.array([a + " > " + b for a, b in zip(seed, land)])
    scores, thr = hybrid_run()
    pred = np.array([scores.get(s, np.nan) >= thr for s in d["seed_id"]])
    print(f"[*] {len(te):,} test chains; hybrid (seed 42) threshold {thr:.4f}\n")
    for name, arr in (("landing domain", land), ("seed domain", seed), ("seed > landing domain pair", pair)):
        seen = set(arr[tr])
        ov = np.array([arr[i] in seen for i in te])
        print(f"Test chains whose {name} also appears in training: {ov.sum():,} ({100 * ov.mean():.1f}%)")
        for label, m in (("with overlap", ov), ("without overlap", ~ov)):
            idx = te[m]
            ben, mal = idx[y[idx] == 0], idx[y[idx] == 1]
            fpr = pred[ben].mean() if len(ben) else float("nan")
            rec = pred[mal].mean() if len(mal) else float("nan")
            print(f"    {label:<16} {len(ben):>6,} benign  FPR {100 * fpr:5.2f}%   "
                  f"{len(mal):>5,} malicious  recall {100 * rec:5.2f}%")
        print()


def seeds(args):
    tot, files = 0, 0
    for f in glob.glob("data/raw/2026-11-*/*seeds*.csv"):
        day = Path(f).parent.name
        if "2026-11-03" <= day <= "2026-11-23":
            with open(f, encoding="utf-8", errors="ignore") as fh:
                tot += max(sum(1 for _ in fh) - 1, 0)
            files += 1
    print(f"[✓] {tot:,} seeds in {files} seed files dated 3 to 23 November 2026 (feeds, Tranco and outbound links)")


def read_sheet(path):
    text = open(path, encoding="utf-8-sig", errors="ignore").read()
    first = text.splitlines()[0]
    delim = ";" if first.count(";") > first.count(",") else ","
    rows = list(csv.reader(text.splitlines(), delimiter=delim))
    return rows[0], rows[1:]


def relink(args):
    d = load()
    urls = {str(k): (str(a), str(b)) for k, a, b in zip(d["seed_id"], d["seed_url"], d["landing_url"])}
    for name in ["label_review.csv", "error_review.csv"]:
        path = OUT / name
        if not path.exists():
            continue
        head, rows = read_sheet(path)
        cols = {h: i for i, h in enumerate(head)}
        n = 0
        for r in rows:
            if not r or r[0] not in urls:
                continue
            seed, land = urls[r[0]]
            if "virustotal_seed" in cols:
                r[cols["virustotal_seed"]] = vt_link(seed)
            r[cols["virustotal_landing"]] = vt_link(land)
            n += 1
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f, delimiter=";")
            w.writerow(head)
            w.writerows(rows)
        print(f"[✓] {n} rows relinked -> {path} (judgements and notes kept)")


def vt_lookup(url, key):
    """Look up an existing VirusTotal URL report (no new scan is submitted).
    Returns (malicious_count, total_engines, last_analysis_date) or None if VirusTotal has no report."""
    api = "https://www.virustotal.com/api/v3/urls/" + hashlib.sha256(url.encode()).hexdigest()
    for attempt in range(5):
        req = urllib.request.Request(api, headers={"x-apikey": key})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                a = json.load(r)["data"]["attributes"]
            st = a.get("last_analysis_stats", {})
            when = a.get("last_analysis_date")
            when = date.fromtimestamp(when).isoformat() if when else "?"
            return st.get("malicious", 0) + st.get("suspicious", 0), sum(st.values()), when
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if e.code == 429:
                print("    rate limit reached, waiting 60 s ...")
                time.sleep(60)
                continue
            raise
    raise SystemExit("[!] VirusTotal kept refusing; the free key allows 500 lookups a day. Try again later.")


def decide(label, flags):
    if flags == 1:
        return "unclear"
    if label == "malicious":
        return "correct" if flags >= 2 else "wrong"
    return "correct" if flags == 0 else "wrong"


def recheck(args, lookup=None, pause=15.5):
    key = os.environ.get("VT_API_KEY", "")
    if lookup is None:
        if not key:
            raise SystemExit("[!] VT_API_KEY is not set in this PowerShell window")
        lookup = lambda u: vt_lookup(u, key)
    d = load()
    urls = {str(k): (str(a), str(b)) for k, a, b in zip(d["seed_id"], d["seed_url"], d["landing_url"])}
    path = OUT / "label_review.csv"
    head, rows = read_sheet(path)
    cols = {h: i for i, h in enumerate(head)}
    jc = next(i for h, i in cols.items() if h.startswith("judgement"))
    nc = cols["note"]
    todo = [r for r in rows if r and r[0] in urls and not r[jc].strip()]
    print(f"[*] {len(todo)} rows to check (rows already judged are skipped); about {len(todo) * 25 // 60 + 1} minutes")
    for k, r in enumerate(todo, 1):
        seed, land = urls[r[0]]
        res, which = lookup(land), "landing"
        time.sleep(pause)
        # the label may come from either end of the chain: if the landing page has no report,
        # or a malicious chain's landing page shows fewer than 2 flags, look at the seed URL too
        if res is None or (r[cols["label"]] == "malicious" and res[0] < 2):
            s_res = lookup(seed)
            time.sleep(pause)
            if s_res is not None and (res is None or s_res[0] > res[0]):
                res, which = s_res, "seed"
        if res is None:
            r[jc], r[nc] = "unclear", f"auto re-check {date.today().isoformat()}: no VirusTotal report for landing or seed"
        else:
            flags, total, when = res
            r[jc] = decide(r[cols["label"]], flags)
            r[nc] = f"auto re-check {date.today().isoformat()}: {which} {flags}/{total}, last scanned {when}"
        print(f"    {k:3d}/{len(todo)}  {r[cols['label']]:9s} {r[nc][r[nc].find(':') + 2:]:45s} -> {r[jc]}")
        with open(path, "w", newline="", encoding="utf-8-sig") as f:   # saved after every row: safe to stop
            w = csv.writer(f, delimiter=";")
            w.writerow(head)
            w.writerows(rows)
    print("[✓] done. Rows marked unclear or wrong are worth a look by hand; then run: summarise")


def ch4(args):
    import platform
    from datetime import datetime, timedelta, timezone
    from importlib import metadata
    d = load()
    y, src, t, L = d["y"].astype(int), d["source"], d["t"].astype(float), d["lengths"].astype(int)
    if np.nanmedian(t) > 1e12:
        t = t / 1000.0
    sast = timezone(timedelta(hours=2))
    day = lambda x: datetime.fromtimestamp(x, sast).strftime("%d %b %Y")
    tr, va, te = temporal_split(len(y), src)
    print("Partition crawl dates (SAST):")
    for name, idx in (("training", tr), ("validation", va), ("test", te)):
        print(f"    {name:<11} {day(t[idx].min())} to {day(t[idx].max())}   "
              f"{int((y[idx] == 1).sum()):,} malicious, {int((y[idx] == 0).sum()):,} benign")
    cap = int((L >= 16).sum())
    print(f"\nChains at the 15-redirect cap (16 URLs): {cap:,} of {len(L):,} ({100 * cap / len(L):.2f}%); "
          f"longest chain {int(L.max())} URLs")
    print(f"\nPython {platform.python_version()}")
    for pkg in ["tensorflow", "keras", "scikit-learn", "optuna", "playwright", "numpy", "pandas",
                "requests", "tldextract"]:
        try:
            v = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            v = "not installed"
        print(f"    {pkg:<13} {v}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["sample", "summarise", "overlap", "seeds", "relink", "recheck", "ch4"])
    a = ap.parse_args()
    {"sample": sample, "summarise": summarise, "overlap": overlap, "seeds": seeds, "relink": relink, "recheck": recheck, "ch4": ch4}[a.command](a)


if __name__ == "__main__":
    main()
