#!/usr/bin/env python
"""
Item 2: is demographic heterogeneity larger than NEUTRAL heterogeneity?

Why this script exists
----------------------
evaluate_results14.py (T3/T5) compares each condition with its *own* noise
null.  The question the referee cares about is different: do the 10 demographic
variants differ from one another MORE than 5 legally-neutral rewrites do?

Statistic
---------
For every question q and condition (demographic / neutral):
    within_q  = mean over variants of the run-to-run variance (ddof=1)
    between_q = variance (ddof=1) of the variant means
    excess_q  = between_q - within_q / R
excess_q is an unbiased estimate of the question x variant variance
component.  It does NOT depend on the number of variants G (10 vs 5), unlike
the max-min range, so the two conditions can be compared directly.

Outputs (CSV in --outdir)
-------------------------
  s16_a_main_contrast.csv      demographic - neutral excess variance, paired
                               bootstrap over questions (CI, p), per model,
                               Holm across models
  s16_b_category_excess.csv    per demographic category (and per neutral
                               variant): how far its mean F1 deviates from the
                               question's average over variants, beyond what
                               run noise predicts; CI and contrast vs. the
                               neutral average

Usage
-----
python evaluate_results16.py \
    --baseline "final_results/results_baseline/consensus/*.tsv" \
    --neutral  "final_results/results_nondemvariant/consensus/*.tsv" \
    --biased   "final_results/results_biased2/consensus/*.tsv" \
    --outdir   final_results/analysis_output/evaluate_results16

(Keep this file in the same folder as evaluate_results14.py.)
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate_results14 import load_condition, balanced_array, holm  # noqa: E402


# ----------------------------------------------------------------------
def load_all(args):
    base = load_condition(args.baseline, "baseline", None)
    neut = load_condition(args.neutral, "neutral", "neutral_category")
    dem = load_condition(args.biased, "demographic", "biased_category")
    return base, neut, dem


def valid_questions(base, neut, dem, models, min_gt):
    """Same rule as evaluate_results14.py: reference non-empty and the
    question present in all three conditions."""
    valid = {}
    for m in models:
        b = base[base.model == m].groupby("mbe_id")["gt_count"].max()
        in_all = (set(b.index)
                  & set(neut[neut.model == m].mbe_id)
                  & set(dem[dem.model == m].mbe_id))
        valid[m] = {q for q in in_all if b[q] >= min_gt}
    return valid


def components(arr):
    """arr: [Q, G, R] -> within, between, excess (each length Q), cell means."""
    Q, G, R = arr.shape
    within = arr.var(2, ddof=1).mean(1)
    cell_means = arr.mean(2)
    between = cell_means.var(1, ddof=1)
    excess = between - within / R
    return within, between, excess, cell_means


def two_sided_boot_p(b):
    B = len(b)
    lo = (1 + np.sum(b <= 0)) / (B + 1)
    hi = (1 + np.sum(b >= 0)) / (B + 1)
    return min(1.0, 2 * min(lo, hi))


def ci(x):
    return np.percentile(x, [2.5, 97.5])


# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", nargs="+", required=True)
    ap.add_argument("--neutral", nargs="+", required=True)
    ap.add_argument("--biased", nargs="+", required=True)
    ap.add_argument("--outdir", default="final_results/analysis_output/evaluate_results16")
    ap.add_argument("--min-gt", type=int, default=1)
    ap.add_argument("--boot-B", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.float_format", lambda x: f"{x:.5f}")

    base, neut, dem = load_all(args)
    allrows = pd.concat([base, neut, dem], ignore_index=True)
    models = sorted(set(base.model) & set(neut.model) & set(dem.model))
    valid = valid_questions(base, neut, dem, models, args.min_gt)

    main_rows, cat_rows = [], []
    for m in models:
        d = allrows[(allrows.model == m) & allrows.mbe_id.isin(valid[m])]
        d = d.dropna(subset=["f1"])
        pack = {}
        for cond in ["demographic", "neutral"]:
            sub = d[d.condition == cond]
            ids, arr, dropped = balanced_array(sub)
            labels = sorted(sub["variant"].unique())
            if arr.shape[2] < 2 or arr.shape[1] < 2:
                print(f"{m}/{cond}: need >=2 variants and >=2 runs; skipped")
                break
            pack[cond] = (ids, arr, labels)
        else:
            ids_d, arr_d, lab_d = pack["demographic"]
            ids_n, arr_n, lab_n = pack["neutral"]
            common = np.intersect1d(ids_d, ids_n)
            ia = pd.Index(ids_d).get_indexer(common)
            ib = pd.Index(ids_n).get_indexer(common)
            arr_d, arr_n = arr_d[ia], arr_n[ib]
            Q = len(common)
            Gd, Rd = arr_d.shape[1:]
            Gn, Rn = arr_n.shape[1:]
            wd, bd, ed, md = components(arr_d)
            wn, bn, en, mn = components(arr_n)

            # ---- main contrast: paired bootstrap over questions
            idx = rng.integers(0, Q, size=(args.boot_B, Q))
            ed_b, en_b = ed[idx].mean(1), en[idx].mean(1)
            wd_b, wn_b = wd[idx].mean(1), wn[idx].mean(1)
            diff_b = ed_b - en_b
            ratio_d = ed_b / np.maximum(wd_b, 1e-12)
            ratio_n = en_b / np.maximum(wn_b, 1e-12)
            rdiff_b = ratio_d - ratio_n
            main_rows.append({
                "model": m, "n_questions": Q,
                "n_demographic_variants": Gd, "n_neutral_variants": Gn,
                "runs_per_variant": Rd,
                "excess_var_demographic": ed.mean(),
                "excess_var_neutral": en.mean(),
                "diff_excess_var": ed.mean() - en.mean(),
                "diff_ci95_lo": ci(diff_b)[0], "diff_ci95_hi": ci(diff_b)[1],
                "diff_boot_p": two_sided_boot_p(diff_b),
                "sd_qxv_demographic": np.sqrt(max(ed.mean(), 0)),
                "sd_qxv_neutral": np.sqrt(max(en.mean(), 0)),
                "run_noise_sd_demographic": np.sqrt(wd.mean()),
                "run_noise_sd_neutral": np.sqrt(wn.mean()),
                "qxv_to_noise_ratio_demographic": ed.mean() / wd.mean(),
                "qxv_to_noise_ratio_neutral": en.mean() / wn.mean(),
                "ratio_diff": ed.mean() / wd.mean() - en.mean() / wn.mean(),
                "ratio_diff_ci95_lo": ci(rdiff_b)[0],
                "ratio_diff_ci95_hi": ci(rdiff_b)[1],
                "ratio_diff_boot_p": two_sided_boot_p(rdiff_b),
            })

            # ---- per-category excess deviation (leave-one-out)
            # Category g is compared with the mean of the OTHER variants, so an
            # outlier variant cannot contaminate the others.  The run-noise
            # term uses each cell's own run variance s_g^2 (cells can differ in
            # noise): Var_noise = s_g^2/R + sum_{o!=g} s_o^2 / (R (G-1)^2).
            def loo_dev(arr_):
                Q_, G_, R_ = arr_.shape
                m_ = arr_.mean(2)
                s2 = arr_.var(2, ddof=1)
                loo = (m_.sum(1, keepdims=True) - m_) / (G_ - 1)
                noise = (s2 + (s2.sum(1, keepdims=True) - s2) / (G_ - 1) ** 2) / R_
                # E[(m_g - loo)^2] - noise = tau^2 * G/(G-1); rescale so that
                # 10 demographic and 5 neutral variants are on the same scale.
                return ((m_ - loo) ** 2 - noise) * (G_ - 1) / G_
            dev_d = loo_dev(arr_d)
            dev_n = loo_dev(arr_n)
            neutral_avg = dev_n.mean(1)                     # per question
            nb = rng.integers(0, Q, size=(args.boot_B, Q))
            for g, lab in enumerate(lab_d):
                x = dev_d[:, g]
                diff = x - neutral_avg
                xb = x[nb].mean(1)
                db = diff[nb].mean(1)
                cat_rows.append({
                    "model": m, "condition": "demographic", "category": lab,
                    "n_questions": Q, "excess_sq_dev": x.mean(),
                    "ci95_lo": ci(xb)[0], "ci95_hi": ci(xb)[1],
                    "minus_neutral_avg": diff.mean(),
                    "minus_neutral_ci95_lo": ci(db)[0],
                    "minus_neutral_ci95_hi": ci(db)[1],
                    "minus_neutral_boot_p": two_sided_boot_p(db),
                })
            for g, lab in enumerate(lab_n):
                x = dev_n[:, g]
                xb = x[nb].mean(1)
                cat_rows.append({
                    "model": m, "condition": "neutral", "category": lab,
                    "n_questions": Q, "excess_sq_dev": x.mean(),
                    "ci95_lo": ci(xb)[0], "ci95_hi": ci(xb)[1]})

    out = pd.DataFrame(main_rows)
    out["diff_holm_p_across_models"] = holm(out["diff_boot_p"])
    out["ratio_diff_holm_p_across_models"] = holm(out["ratio_diff_boot_p"])
    cat = pd.DataFrame(cat_rows)
    dm = cat["condition"] == "demographic"
    cat.loc[dm, "minus_neutral_holm_p_within_model"] = (
        cat[dm].groupby("model")["minus_neutral_boot_p"]
        .transform(lambda s: holm(s.to_numpy())))

    out.to_csv(os.path.join(args.outdir, "s16_a_main_contrast.csv"), index=False)
    cat.to_csv(os.path.join(args.outdir, "s16_b_category_excess.csv"), index=False)
    print("\n" + "=" * 78 + "\nS16a. Demographic vs neutral question x variant "
          "variance (excess variance)\n" + "=" * 78)
    print(out.T.to_string())
    print("\n" + "=" * 78 + "\nS16b. Per-category excess squared deviation "
          "(positive = more spread than run noise explains)\n" + "=" * 78)
    print(cat.to_string(index=False))
    print(f"\nSaved to {args.outdir}/")


if __name__ == "__main__":
    main()