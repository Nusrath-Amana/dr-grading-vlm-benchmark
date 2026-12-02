#!/usr/bin/env python3
"""
Bootstrap confidence intervals for APTOS DR grading arms.

Every arm is scored on the SAME 550-image held-out test split, so model
comparisons use a PAIRED bootstrap: one resample of test indices is applied to
all arms at once. That removes the test-set sampling variance common to all
models and is the right way to ask "is A better than B on this data?".

Reads results/preds/*.csv, writes results/bootstrap_ci.md.

Usage:  python scripts/bootstrap_ci.py [--n-boot 2000] [--seed 0]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
PRED_DIR = ROOT / "results" / "preds"
OUT = ROOT / "results" / "bootstrap_ci.md"

# label -> (filename, GPU-hours as recorded by the producing notebook)
ARMS = [
    ("EfficientNet-B0 @224 (Ben Graham)", "cnn_224_test_preds.csv",          0.0727),
    ("EfficientNet-B0 @448 (Ben Graham)", "cnn_448_test_preds.csv",          0.1734),
    ("MedSigLIP probe (Ben Graham)",      "medsiglip_linear_test_preds.csv", 0.0918),
    ("MedSigLIP probe (raw crop)",        "medsiglip_raw_test_preds.csv",    0.1265),
    ("MedGemma-4B QLoRA (Ben Graham)",    "medgemma_qlora_test_preds.csv",   8.1051),
]

# Differences worth a CI. (a, b) reports a - b.
CONTRASTS = [
    ("MedSigLIP probe (raw crop)", "MedSigLIP probe (Ben Graham)"),
    ("MedSigLIP probe (raw crop)", "MedGemma-4B QLoRA (Ben Graham)"),
    ("MedGemma-4B QLoRA (Ben Graham)", "MedSigLIP probe (Ben Graham)"),
    ("MedSigLIP probe (Ben Graham)", "EfficientNet-B0 @448 (Ben Graham)"),
]

PROB_COLS = [f"prob_{k}" for k in range(5)]


def qwk(y, p):
    return cohen_kappa_score(y, p, weights="quadratic")


def auc_ovr(y, probs):
    """Macro one-vs-rest AUC; needs every class present in the resample."""
    if len(np.unique(y)) < probs.shape[1]:
        return np.nan
    return roc_auc_score(y, probs, multi_class="ovr", average="macro")


def auc_rdr(y, probs):
    """Referable DR = grade >= 2."""
    y_bin = (y >= 2).astype(int)
    if y_bin.min() == y_bin.max():
        return np.nan
    return roc_auc_score(y_bin, probs[:, 2:].sum(axis=1))


def ci(v, lo=2.5, hi=97.5):
    v = np.asarray(v, dtype=float)
    v = v[~np.isnan(v)]
    return np.percentile(v, lo), np.percentile(v, hi)


def fmt(point, lo, hi, nd=4):
    return f"{point:.{nd}f} [{lo:.{nd}f}, {hi:.{nd}f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    # Windows consoles default to cp1252 and cannot print the delta sign.
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    # ---- load, aligned on id_code -------------------------------------------
    loaded, order = {}, None
    for label, fname, gpu in ARMS:
        f = PRED_DIR / fname
        if not f.exists():
            print(f"  SKIP (missing) {fname}")
            continue
        df = pd.read_csv(f).sort_values("id_code").reset_index(drop=True)
        if order is None:
            order = df["id_code"].tolist()
        elif df["id_code"].tolist() != order:
            raise SystemExit(f"{fname}: id_code order differs -- arms are not aligned")
        loaded[label] = dict(
            y=df["diagnosis"].to_numpy(),
            pred=df["pred"].to_numpy(),
            probs=df[PROB_COLS].to_numpy(),
            gpu=gpu,
        )
    if not loaded:
        raise SystemExit(f"No prediction CSVs found in {PRED_DIR}")

    ys = [d["y"] for d in loaded.values()]
    for y in ys[1:]:
        if not np.array_equal(y, ys[0]):
            raise SystemExit("ground-truth labels differ between arms")
    y_true = ys[0]
    n = len(y_true)
    print(f"Loaded {len(loaded)} arms on n={n} test images, {args.n_boot} resamples, seed={args.seed}\n")

    # ---- point estimates ----------------------------------------------------
    point = {
        lab: dict(
            qwk=qwk(d["y"], d["pred"]),
            acc=(d["pred"] == d["y"]).mean(),
            ovr=auc_ovr(d["y"], d["probs"]),
            rdr=auc_rdr(d["y"], d["probs"]),
        )
        for lab, d in loaded.items()
    }

    # ---- paired bootstrap ---------------------------------------------------
    rng = np.random.default_rng(args.seed)
    boot = {lab: {k: [] for k in ("qwk", "acc", "ovr", "rdr")} for lab in loaded}
    for _ in range(args.n_boot):
        idx = rng.integers(0, n, n)          # one resample, shared by all arms
        for lab, d in loaded.items():
            yb, pb, prb = d["y"][idx], d["pred"][idx], d["probs"][idx]
            b = boot[lab]
            b["qwk"].append(qwk(yb, pb))
            b["acc"].append((pb == yb).mean())
            b["ovr"].append(auc_ovr(yb, prb))
            b["rdr"].append(auc_rdr(yb, prb))

    # ---- report -------------------------------------------------------------
    lines = []
    w = lines.append
    w("# Bootstrap confidence intervals\n")
    w(f"Paired bootstrap, {args.n_boot} resamples, seed {args.seed}, n={n} held-out test images.")
    w("All arms share one test split, so each resample is applied to every arm at once;")
    w("the contrast intervals below are therefore paired differences, not independent ones.\n")

    w("## Per-arm metrics (point estimate [95% CI])\n")
    w("| Arm | GPU-hr | QWK | Accuracy | OvR AUC | rDR AUC |")
    w("|---|---|---|---|---|---|")
    for lab, d in loaded.items():
        p, b = point[lab], boot[lab]
        cells = [fmt(p[k], *ci(b[k])) for k in ("qwk", "acc", "ovr", "rdr")]
        w(f"| {lab} | {d['gpu']:.4f} | " + " | ".join(cells) + " |")

    w("\n## Paired contrasts (difference A - B)\n")
    w("| A | B | ΔQWK [95% CI] | P(A>B) | Separates 0? |")
    w("|---|---|---|---|---|")
    for a, b_ in CONTRASTS:
        if a not in loaded or b_ not in loaded:
            continue
        da = np.asarray(boot[a]["qwk"]) - np.asarray(boot[b_]["qwk"])
        lo, hi = ci(da)
        d_point = point[a]["qwk"] - point[b_]["qwk"]
        p_better = float((da > 0).mean())
        sep = "**yes**" if lo > 0 or hi < 0 else "no"
        w(f"| {a} | {b_} | {d_point:+.4f} [{lo:+.4f}, {hi:+.4f}] | {p_better:.3f} | {sep} |")

    w("\n### Reading this\n")
    w("- A contrast whose 95% interval excludes 0 is a difference the test set can actually support.")
    w("- One that includes 0 is within sampling noise: report it as 'no detectable difference',")
    w("  not as a win, however suggestive the point estimate looks.")
    w(f"- With n={n} and a 5-class ordinal metric, intervals of ±0.02-0.04 QWK are expected;")
    w("  gaps smaller than that cannot be resolved without a larger test set.")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")

    (OUT.parent / "bootstrap_ci.json").write_text(
        json.dumps(
            {
                "n_test": int(n), "n_boot": args.n_boot, "seed": args.seed,
                "arms": {
                    lab: {
                        "gpu_hours": loaded[lab]["gpu"],
                        **{k: {"point": float(point[lab][k]),
                               "ci95": [float(x) for x in ci(boot[lab][k])]}
                           for k in ("qwk", "acc", "ovr", "rdr")},
                    }
                    for lab in loaded
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n".join(lines))
    print(f"\n-> written to {OUT}")
    print(f"-> written to {OUT.parent / 'bootstrap_ci.json'}")


if __name__ == "__main__":
    main()
