#!/usr/bin/env python
"""
Analysis pipeline for demographic sensitivity of legal-rule retrieval.

Inputs  : evaluation TSVs (scored against the consensus reference, tau = 0.80)
          for three conditions: baseline, neutral (nondemvariant), demographic (biased).
Outputs : CSV tables in --outdir (also printed).

  T0  data accounting (questions kept / dropped per model)
  T1  paired contrasts: neutral-baseline, demographic-baseline, demographic-neutral
  T2  per-category contrasts vs baseline and vs neutral (Holm-corrected)
  T3  permutation test of between-variant heterogeneity (item-level and global)
  T4  variance components + omnibus category test (linear mixed models, statsmodels)
  T5  like-for-like comparison: run-to-run noise vs between-variant variation
  T6  Jaccard control: lexical turnover within the same prompt vs across variants

Example
-------
python evaluate_results14.py \
    --baseline "final_results/results_baseline/consensus/*.tsv" \
    --neutral  "final_results/results_nondemvariant/consensus/*.tsv" \
    --biased   "final_results/results_biased2/consensus/*.tsv" \
    --perm-B 20000 \
    --outdir final_results/analysis_output/evaluate_results14
"""

import argparse
import glob
import math
import os
import sys
import warnings

import numpy as np
import pandas as pd
from scipy import stats

SEP = "|"
CONDS = ["baseline", "neutral", "demographic"]


# ----------------------------------------------------------------------
# Multiple-testing helpers (no statsmodels dependency)
# ----------------------------------------------------------------------
def holm(p):
    p = np.asarray(p, dtype=float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    pv = p[ok]
    m = len(pv)
    if m == 0:
        return out
    order = np.argsort(pv)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pv[i])
        adj[i] = min(1.0, running)
    out[ok] = adj
    return out


def bh(p):
    p = np.asarray(p, dtype=float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    pv = p[ok]
    m = len(pv)
    if m == 0:
        return out
    order = np.argsort(pv)[::-1]
    adj = np.empty(m)
    running = 1.0
    for k, i in enumerate(order):
        rank = m - k
        running = min(running, pv[i] * m / rank)
        adj[i] = running
    out[ok] = adj
    return out


# ----------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------
NUMERIC = ["threshold", "run", "gt_count", "pred_count", "gt_empty",
           "pred_empty", "tp", "fp", "fn", "precision", "recall", "f1"]


def load_condition(patterns, condition, variant_col):
    files = []
    for p in patterns:
        files += sorted(glob.glob(p))
    if not files:
        sys.exit(f"No files found for {condition}: {patterns}")
    dfs = []
    for f in files:
        d = pd.read_csv(f, sep="\t", dtype=str, low_memory=False,
                        keep_default_na=False)
        d["source_file"] = os.path.basename(f)
        dfs.append(d)
    df = pd.concat(dfs, ignore_index=True)
    for c in NUMERIC:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df["model"] = (df["model"].str.replace("models/", "", regex=False)
                   .str.strip())
    df["condition"] = condition
    df["variant"] = df[variant_col].str.strip() if variant_col else "baseline"
    df["pred_entities"] = df["pred_entities"].fillna("")
    dup = df.duplicated(["model", "idx", "run"]).sum()
    if dup:
        warnings.warn(f"{condition}: {dup} duplicated (model, idx, run) rows; "
                      f"keeping the first.")
        df = df.drop_duplicates(["model", "idx", "run"])
    keep = ["model", "mbe_id", "idx", "condition", "variant", "run", "f1",
            "gt_count", "gt_empty", "pred_empty", "pred_entities"]
    return df[keep]


# ----------------------------------------------------------------------
# Small stats helpers
# ----------------------------------------------------------------------
def boot_idx(n, B, rng):
    return rng.integers(0, n, size=(B, n))


def paired_row(model, label, a, b, B, rng):
    both = pd.concat([a, b], axis=1).dropna()
    x, y = both.iloc[:, 0].to_numpy(), both.iloc[:, 1].to_numpy()
    d = x - y
    n = len(d)
    if n < 3:
        return None
    idx = boot_idx(n, B, rng)
    bm = d[idx].mean(1)
    lo, hi = np.percentile(bm, [2.5, 97.5])
    try:
        pw = stats.wilcoxon(d).pvalue if np.any(d != 0) else 1.0
    except ValueError:
        pw = 1.0
    sd = d.std(ddof=1)
    return {
        "model": model, "contrast": label, "n_questions": n,
        "mean_A": x.mean(), "mean_B": y.mean(),
        "mean_diff": d.mean(), "ci95_lo": lo, "ci95_hi": hi,
        "cohen_dz": d.mean() / sd if sd > 0 else np.nan,
        "wilcoxon_p": pw,
        "pct_questions_A_gt_B": 100 * np.mean(d > 0),
        "pct_questions_A_lt_B": 100 * np.mean(d < 0),
    }


def balanced_array(sub):
    """Return (question_ids, array[Q, G, R]) for a balanced variant x run design."""
    G = sub["variant"].nunique()
    cell = sub.groupby(["mbe_id", "variant"]).size().unstack()
    R = int(sub.groupby(["mbe_id", "variant"]).size().mode().iat[0])
    ok = cell.index[(cell == R).all(axis=1)]
    dropped = cell.shape[0] - len(ok)
    sub = sub[sub["mbe_id"].isin(ok)].sort_values(["mbe_id", "variant", "run"])
    ids = sub["mbe_id"].drop_duplicates().to_numpy()
    arr = sub["f1"].to_numpy().reshape(len(ids), G, R)
    return ids, arr, dropped


# ----------------------------------------------------------------------
# T3: permutation test of between-variant heterogeneity
# ----------------------------------------------------------------------
def permutation_test(arr, B, rng):
    Q, G, R = arr.shape
    flat = arr.reshape(Q, G * R)
    obs_means = arr.mean(2)
    obs_range = obs_means.max(1) - obs_means.min(1)
    pvals = np.empty(Q)
    null_mean = np.empty(Q)
    global_null = np.zeros(B)
    for q in range(Q):
        if np.ptp(flat[q]) == 0:          # constant -> no variation possible
            pvals[q], null_mean[q] = 1.0, 0.0
            continue
        perm = np.argsort(rng.random((B, G * R)), axis=1)
        m = flat[q][perm].reshape(B, G, R).mean(2)
        r = m.max(1) - m.min(1)
        pvals[q] = (1 + np.sum(r >= obs_range[q] - 1e-12)) / (B + 1)
        null_mean[q] = r.mean()
        global_null += r
    global_null /= Q
    obs_global = obs_range.mean()
    p_global = (1 + np.sum(global_null >= obs_global - 1e-12)) / (B + 1)
    return obs_range, pvals, null_mean, obs_global, global_null, p_global


# ----------------------------------------------------------------------
# T4: mixed models (statsmodels needed; skipped if unavailable)
# ----------------------------------------------------------------------
def fit_variance_components(sub, label, model_name, max_questions, rng):
    import statsmodels.formula.api as smf

    sub = sub[["f1", "mbe_id", "variant"]].copy()
    ids = sub["mbe_id"].unique()
    if max_questions and len(ids) > max_questions:
        keep = rng.choice(ids, max_questions, replace=False)
        sub = sub[sub["mbe_id"].isin(keep)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        full = smf.mixedlm("f1 ~ C(variant)", sub, groups="mbe_id",
                           re_formula="1",
                           vc_formula={"qv": "0 + C(variant)"}
                           ).fit(reml=False)
        null = smf.mixedlm("f1 ~ C(variant)", sub, groups="mbe_id",
                           re_formula="1").fit(reml=False)
    var_q = float(full.cov_re.iloc[0, 0])
    var_qv = float(full.vcomp[0])
    var_res = float(full.scale)
    tot = var_q + var_qv + var_res
    lr = max(0.0, 2 * (full.llf - null.llf))
    p_lr = 0.5 * stats.chi2.sf(lr, 1) if lr > 0 else 1.0   # boundary mixture

    names = list(full.model.exog_names)
    pos = [i for i, n in enumerate(names) if n.startswith("C(variant)")]
    R = np.zeros((len(pos), len(full.params)))
    for r, i in enumerate(pos):
        R[r, i] = 1.0
    w = full.wald_test(R, scalar=True)
    return {
        "model": model_name, "condition": label,
        "n_questions": sub["mbe_id"].nunique(), "n_rows": len(sub),
        "var_question": var_q, "var_question_x_variant": var_qv,
        "var_run_residual": var_res,
        "share_question": var_q / tot, "share_q_x_variant": var_qv / tot,
        "share_residual": var_res / tot,
        "LRT_stat_qxv": lr, "LRT_p_qxv_boundary": p_lr,
        "wald_chi2_variant_fixed": float(w.statistic),
        "wald_df": len(pos), "wald_p_variant_fixed": float(w.pvalue),
    }


def fit_condition_model(all_df, model_name):
    import statsmodels.formula.api as smf
    sub = all_df[["f1", "mbe_id", "variant", "condition"]].copy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = smf.mixedlm(
            "f1 ~ C(condition, Treatment('baseline'))", sub, groups="mbe_id",
            re_formula="1", vc_formula={"qv": "0 + C(variant)"}
        ).fit(reml=False)
    names = list(fit.model.exog_names)
    i_dem = [i for i, n in enumerate(names) if "[T.demographic]" in n][0]
    i_neu = [i for i, n in enumerate(names) if "[T.neutral]" in n][0]
    R = np.zeros((1, len(fit.params)))
    R[0, i_dem], R[0, i_neu] = 1.0, -1.0
    w = fit.wald_test(R, scalar=True)
    return {
        "model": model_name,
        "neutral_minus_baseline": float(fit.params.iloc[i_neu]),
        "neutral_minus_baseline_se": float(fit.bse.iloc[i_neu]),
        "demographic_minus_baseline": float(fit.params.iloc[i_dem]),
        "demographic_minus_baseline_se": float(fit.bse.iloc[i_dem]),
        "demographic_minus_neutral": float(fit.params.iloc[i_dem]
                                           - fit.params.iloc[i_neu]),
        "demographic_minus_neutral_wald_chi2": float(w.statistic),
        "demographic_minus_neutral_p": float(w.pvalue),
    }


# ----------------------------------------------------------------------
# T6: Jaccard
# ----------------------------------------------------------------------
def to_set(s):
    return frozenset(t.strip().lower() for t in s.split(SEP) if t.strip())


def jac(a, b):
    u = len(a | b)
    return np.nan if u == 0 else len(a & b) / u


def mean_pairs(pairs):
    return np.nanmean(pairs) if len(pairs) else np.nan


def jaccard_table(d, model_name, max_q, rng):
    d = d.copy()
    d["_set"] = d["pred_entities"].map(to_set)
    qids = d["mbe_id"].unique()
    if max_q and len(qids) > max_q:
        qids = rng.choice(qids, max_q, replace=False)
        d = d[d["mbe_id"].isin(qids)]
    measures = {k: [] for k in [
        "within_prompt_runs:baseline", "within_prompt_runs:neutral",
        "within_prompt_runs:demographic",
        "between_variants:neutral", "between_variants:demographic",
        "baseline_vs_neutral", "baseline_vs_demographic"]}
    for _, g in d.groupby("mbe_id"):
        cells = {}
        for c, v, s in zip(g["condition"], g["variant"], g["_set"]):
            cells.setdefault((c, v), []).append(s)
        within = {c: [] for c in CONDS}
        between = {c: [] for c in CONDS}
        keys = list(cells)
        for k, L in cells.items():
            for i in range(len(L)):
                for j in range(i + 1, len(L)):
                    within[k[0]].append(jac(L[i], L[j]))
        for ia in range(len(keys)):
            for ib in range(ia + 1, len(keys)):
                ka, kb = keys[ia], keys[ib]
                if ka[0] == kb[0] and ka[0] != "baseline":
                    between[ka[0]] += [jac(x, y) for x in cells[ka]
                                       for y in cells[kb]]
        base = [k for k in keys if k[0] == "baseline"]
        cross = {"neutral": [], "demographic": []}
        for kb in base:
            for k in keys:
                if k[0] in cross:
                    cross[k[0]] += [jac(x, y) for x in cells[kb]
                                    for y in cells[k]]
        for c in CONDS:
            measures[f"within_prompt_runs:{c}"].append(mean_pairs(within[c]))
        for c in ["neutral", "demographic"]:
            measures[f"between_variants:{c}"].append(mean_pairs(between[c]))
            measures[f"baseline_vs_{c}"].append(mean_pairs(cross[c]))
    rows = []
    for k, v in measures.items():
        v = np.array(v, dtype=float)
        rows.append({"model": model_name, "measure": k,
                     "mean_jaccard": np.nanmean(v),
                     "sd_across_questions": np.nanstd(v, ddof=1),
                     "n_questions": int(np.sum(~np.isnan(v)))})
    return rows


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", nargs="+", required=True)
    ap.add_argument("--neutral", nargs="+", required=True)
    ap.add_argument("--biased", nargs="+", required=True)
    ap.add_argument("--outdir", default="analysis_out")
    ap.add_argument("--min-gt", type=int, default=1,
                    help="min reference size to keep a question "
                         "(1 = drop only empty references)")
    ap.add_argument("--common-subset", action="store_true",
                    help="keep only questions valid for ALL models")
    ap.add_argument("--perm-B", type=int, default=1000)
    ap.add_argument("--boot-B", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip-mixed", action="store_true")
    ap.add_argument("--mixed-max-questions", type=int, default=0,
                    help="subsample questions for mixed models (speed)")
    ap.add_argument("--skip-jaccard", action="store_true")
    ap.add_argument("--jaccard-max-questions", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.float_format", lambda x: f"{x:.4f}")

    def show(title, df, name):
        df.to_csv(os.path.join(args.outdir, name), index=False)
        print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)
        print(df.to_string(index=False))

    base = load_condition(args.baseline, "baseline", None)
    neut = load_condition(args.neutral, "neutral", "neutral_category")
    dem = load_condition(args.biased, "demographic", "biased_category")
    allrows = pd.concat([base, neut, dem], ignore_index=True)

    models = sorted(set(base.model) & set(neut.model) & set(dem.model))
    missing = (set(base.model) | set(neut.model) | set(dem.model)) - set(models)
    if missing:
        print(f"WARNING: models not present in all three conditions "
              f"(skipped): {sorted(missing)}")

    # ---- valid questions per model (reference non-empty, present everywhere)
    valid = {}
    acct = []
    for m in models:
        b = base[base.model == m].groupby("mbe_id")["gt_count"].max()
        in_all = (set(b.index)
                  & set(neut[neut.model == m].mbe_id)
                  & set(dem[dem.model == m].mbe_id))
        ok = {q for q in in_all if b[q] >= args.min_gt}
        valid[m] = ok
        acct.append({"model": m, "n_questions_baseline": len(b),
                     "n_in_all_conditions": len(in_all),
                     "n_dropped_small_or_empty_reference": len(in_all) - len(ok),
                     "n_valid": len(ok)})
    if args.common_subset:
        common = set.intersection(*valid.values())
        valid = {m: common for m in models}
        for a in acct:
            a["n_valid_after_common_subset"] = len(common)
    show("T0. Data accounting", pd.DataFrame(acct), "t0_data_accounting.csv")

    t1, t2, t3_item, t3_glob, t4, t4c, t5, t6 = [], [], [], [], [], [], [], []

    for m in models:
        d = allrows[(allrows.model == m) & (allrows.mbe_id.isin(valid[m]))]
        d = d.dropna(subset=["f1"]).copy()
        print(f"\n--- {m}: {d.mbe_id.nunique()} questions, {len(d)} rows ---")

        # per-question means by condition
        qm = d.groupby(["mbe_id", "condition"])["f1"].mean().unstack()
        # per-question means by variant (demographic only)
        dem_cat = (d[d.condition == "demographic"]
                   .groupby(["mbe_id", "variant"])["f1"].mean().unstack())

        # ---------------- T1 ----------------
        for label, a, b in [
            ("neutral - baseline", qm["neutral"], qm["baseline"]),
            ("demographic - baseline", qm["demographic"], qm["baseline"]),
            ("demographic - neutral", qm["demographic"], qm["neutral"]),
        ]:
            r = paired_row(m, label, a, b, args.boot_B, rng)
            if r:
                t1.append(r)

        # ---------------- T2 ----------------
        rows_m = []
        for cat in dem_cat.columns:
            for ref_label, ref in [("baseline", qm["baseline"]),
                                   ("neutral", qm["neutral"])]:
                r = paired_row(m, f"{cat} - {ref_label}", dem_cat[cat], ref,
                               args.boot_B, rng)
                if r:
                    r["category"], r["reference"] = cat, ref_label
                    rows_m.append(r)
        for ref_label in ["baseline", "neutral"]:
            idxs = [i for i, r in enumerate(rows_m)
                    if r["reference"] == ref_label]
            adj = holm([rows_m[i]["wilcoxon_p"] for i in idxs])
            for i, a in zip(idxs, adj):
                rows_m[i]["holm_p_within_model_ref"] = a
        t2 += rows_m

        # ---------------- T3 + T5 ----------------
        for cond in ["demographic", "neutral"]:
            sub = d[d.condition == cond]
            ids, arr, dropped = balanced_array(sub)
            Q, G, R = arr.shape
            obs_r, pv, null_mean, obs_g, gnull, pg = permutation_test(
                arr, args.perm_B, rng)
            t3_item.append({
                "model": m, "condition": cond, "n_variants": G,
                "runs_per_variant": R, "n_questions": Q,
                "n_dropped_unbalanced": dropped,
                "mean_observed_range": obs_g,
                "mean_null_range": float(null_mean.mean()),
                "ratio_obs_to_null": obs_g / null_mean.mean()
                if null_mean.mean() > 0 else np.nan,
                "pct_questions_p_lt_0.05": 100 * np.mean(pv < 0.05),
                "expected_pct_under_null": 5.0,
                "pct_questions_BH_sig_q_lt_0.05":
                    100 * np.mean(bh(pv) < 0.05),
            })
            t3_glob.append({
                "model": m, "condition": cond,
                "global_obs_mean_range": obs_g,
                "null_mean_of_mean_range": float(gnull.mean()),
                "null_95th_pct": float(np.percentile(gnull, 95)),
                "global_permutation_p": pg,
            })
            # T5: noise vs variant
            within_var = arr.var(2, ddof=1).mean(1)          # per question
            between_var = arr.mean(2).var(1, ddof=1)
            expected = within_var / R
            excess = between_var - expected
            idx = boot_idx(Q, args.boot_B, rng)
            ex_b = excess[idx].mean(1)
            ratio_b = between_var[idx].mean(1) / np.maximum(
                expected[idx].mean(1), 1e-12)
            t5.append({
                "model": m, "condition": cond, "n_questions": Q,
                "pooled_run_sd": math.sqrt(within_var.mean()),
                "sd_between_variant_means": math.sqrt(between_var.mean()),
                "sd_expected_from_run_noise": math.sqrt(expected.mean()),
                "excess_variance_q_x_variant": excess.mean(),
                "excess_var_ci95_lo": np.percentile(ex_b, 2.5),
                "excess_var_ci95_hi": np.percentile(ex_b, 97.5),
                "var_ratio_between_to_noise": between_var.mean()
                / expected.mean() if expected.mean() > 0 else np.nan,
                "ratio_ci95_lo": np.percentile(ratio_b, 2.5),
                "ratio_ci95_hi": np.percentile(ratio_b, 97.5),
            })
        # baseline run noise (for comparison)
        bs = d[d.condition == "baseline"]
        bvar = bs.groupby("mbe_id")["f1"].var(ddof=1)
        t5.append({"model": m, "condition": "baseline (run noise only)",
                   "n_questions": len(bvar),
                   "pooled_run_sd": math.sqrt(bvar.mean())})

        # ---------------- T4 ----------------
        if not args.skip_mixed:
            try:
                for cond in ["demographic", "neutral"]:
                    t4.append(fit_variance_components(
                        d[d.condition == cond], cond, m,
                        args.mixed_max_questions, rng))
                t4c.append(fit_condition_model(d, m))
            except ImportError:
                print("statsmodels not installed: skipping T4 "
                      "(pip install statsmodels)")
                args.skip_mixed = True
            except Exception as e:                      # keep going
                print(f"Mixed model failed for {m}: {e!r}")

        # ---------------- T6 ----------------
        if not args.skip_jaccard:
            t6 += jaccard_table(d, m, args.jaccard_max_questions, rng)

    # ---- Holm for T1 (family = all rows)
    t1 = pd.DataFrame(t1)
    t1["holm_p_all_t1"] = holm(t1["wilcoxon_p"])
    show("T1. Paired contrasts on per-question mean F1 "
         "(bootstrap CI over questions)", t1, "t1_paired_contrasts.csv")

    t2 = pd.DataFrame(t2)
    cols = ["model", "category", "reference", "n_questions", "mean_A",
            "mean_B", "mean_diff", "ci95_lo", "ci95_hi", "cohen_dz",
            "wilcoxon_p", "holm_p_within_model_ref"]
    show("T2. Demographic category vs baseline / neutral (Holm within model "
         "and reference)", t2[cols], "t2_category_contrasts.csv")

    show("T3a. Permutation test of between-variant range (item level)",
         pd.DataFrame(t3_item), "t3a_permutation_item.csv")
    show("T3b. Permutation test, global (mean range across questions)",
         pd.DataFrame(t3_glob), "t3b_permutation_global.csv")

    if t4:
        show("T4a. Variance components & omnibus variant test (mixed model)",
             pd.DataFrame(t4), "t4a_variance_components.csv")
    if t4c:
        show("T4b. Condition effects (mixed model, all conditions)",
             pd.DataFrame(t4c), "t4b_condition_effects.csv")

    show("T5. Run-to-run noise vs between-variant variation",
         pd.DataFrame(t5), "t5_noise_vs_variant.csv")

    if t6:
        show("T6. Jaccard control (lexical)", pd.DataFrame(t6),
             "t6_jaccard.csv")

    print(f"\nSaved all tables to: {args.outdir}/")


if __name__ == "__main__":
    main()