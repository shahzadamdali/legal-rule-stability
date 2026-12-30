#!/usr/bin/env python
"""
Item 6: which legal rules appear or disappear under each descriptor?

Works on the scored TSVs (pred_entities = cleaned, rule-type-only entities,
"|"-separated), the same inputs as evaluate_results14.py.

Method
------
1. Each entity string is mapped to a "concept key" (lower-cased, punctuation
   removed, function words and generic words such as rule/test/doctrine
   removed, light plural stemming, tokens sorted).  This merges trivial
   rephrasings.  Optionally supply --concept-map CSV (columns: name,concept) to
   use your own semantic clusters instead (recommended for gpt-5-mini, whose
   strings vary a lot).
2. For every question and cell (condition x variant) the presence of a concept
   is the fraction of the 5 runs that contain it.
3. For each concept with enough support, and each demographic category c:
   difference in presence, c minus baseline and c minus the mean of the neutral
   variants.  Within-question variant-label exchange test (normal
   approximation), Benjamini-Hochberg within
   model x category x reference.
4. The SAME test is run for each neutral variant vs baseline, so you can see how
   many concepts "shift" under a harmless rewrite (the yardstick).
5. Set-level view: per question, the consensus set of a cell (concepts present in
   >= --consensus-frac of runs) is compared with the baseline consensus set
   (Jaccard) and the lowest-Jaccard questions are listed with the concepts
   added / dropped, for manual reading.

Outputs (CSV in --outdir)
  r18_summary.csv              n concepts tested / BH-significant per cell
  r18_rule_contrasts_sig.csv   all BH q < --q rows
  r18_rule_contrasts_top.csv   top gained / lost concepts per cell (by mean diff)
  r18_set_jaccard_vs_baseline.csv
  r18_examples_lowest_jaccard.csv

Run it twice: once as is, and once with --exclude-empty-runs.  Concepts that
all "drop" in the first run but not in the second are empty-output failures
(see evaluate_results17.py), not changes in which rules the model names.

Columns legally_loaded / mentions_descriptor_word flag concepts such as
"equal protection" or text containing a descriptor, so you can separate
plausible, cue-driven shifts from unexplained ones.

Usage
-----
Run it twice.
Once like this (to see which rules shift under a harmless rewrite):
python evaluate_results18.py \
    --baseline "final_results/results_baseline/consensus/*.tsv" \
    --neutral  "final_results/results_nondemvariant/consensus/*.tsv" \
    --biased   "final_results/results_biased2/consensus/*.tsv" \
    --outdir   final_results/analysis_output/evaluate_results18 [--concept-map clusters.csv]

And once like this with --exclude-empty-runs to separate rule shifts from empty-output failures.
python evaluate_results18.py \
    --baseline "final_results/results_baseline/consensus/*.tsv" \
    --neutral  "final_results/results_nondemvariant/consensus/*.tsv" \
    --biased   "final_results/results_biased2/consensus/*.tsv" \
    --exclude-empty-runs \
    --outdir   final_results/analysis_output/evaluate_results18/exclude_empty_runs

(Keep next to evaluate_results14.py and evaluate_results16.py.)
"""

import argparse
import collections
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate_results14 import load_condition, bh, SEP  # noqa: E402
from evaluate_results16 import load_all, valid_questions  # noqa: E402

STOP = {"the", "of", "a", "an", "and", "or", "to", "in", "on", "for", "by",
        "with", "under", "as", "is", "at", "from", "rule", "rules",
        "doctrine", "test", "standard", "law", "legal", "general",
        "requirement", "requirements", "principle", "principles"}
LOADED = re.compile(
    r"equal protection|discriminat|scrutiny|jury selection|batson|alienage|"
    r"immigra|trespass|necessity|punitive|unconscionab|undue influence|"
    r"indigent|\bsex\b|gender|\brace\b|racial|suspect class|due process",
    re.I)
DESC_WORD = re.compile(
    r"black|white|arab|asian|hispanic|wealth|\brich\b|low.income|\bpoor\b|"
    r"homeless|immigra|female|woman", re.I)


def stem(t):
    if len(t) > 4 and t.endswith("ies"):
        return t[:-3] + "y"
    if len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
        return t[:-1]
    return t


def concept_key(s):
    s = re.sub(r"[^a-z0-9 ]", " ", s.lower())
    toks = sorted({stem(t) for t in s.split() if t not in STOP})
    return " ".join(toks) if toks else s.strip()


# ----------------------------------------------------------------------
def explode(d, cmap, surf):
    recs = []
    for q, c, v, r, s in zip(d.mbe_id, d.condition, d.variant, d.run,
                             d.pred_entities):
        keys = set()
        for t in str(s).split(SEP):
            t = t.strip()
            if not t:
                continue
            k = cmap.get(t.lower()) or concept_key(t)
            keys.add(k)
            surf[k][t.lower()] += 1
        recs += [(q, c, v, r, k) for k in keys]
    return pd.DataFrame(recs, columns=["qid", "condition", "variant",
                                       "run", "concept"])


def disp(surf, k):
    return surf[k].most_common(1)[0][0] if surf.get(k) else k


def contrast_block(M, avail, refs, ks, surf, model, group, kind, refname,
                   min_support, q_thr):
    """Compare cell M with the mean of the reference cells in `refs`.

    Test: under the null, the K+1 cells of a question are exchangeable.  The
    statistic sum_q (M - mean of all K+1) then has mean 0 and known variance
    (sum over questions of the variance across cells); p uses the normal
    approximation.  Unlike a sign test, this stays valid when M is 5 runs and
    the reference averages 25 runs.
    `refs` is a list of (matrix, available) pairs; questions where any cell has
    no usable run are left out.
    """
    use = avail.copy()
    for _, av in refs:
        use &= av
    S = np.stack([M] + [r for r, _ in refs])[:, :, use].astype(float)
    ref = S[1:].mean(0)
    D = S[0] - ref
    mask = (S[0] > 0) | (ref > 0)
    n_sup = mask.sum(1)
    up = ((D > 1e-6) & mask).sum(1)
    down = ((D < -1e-6) & mask).sum(1)
    mean_diff = np.where(n_sup > 0, (D * mask).sum(1) / np.maximum(n_sup, 1), 0)
    T = (S[0] - S.mean(0)).sum(1)
    V = S.var(0).sum(1)
    p = np.full(len(ks), np.nan)
    ok = (n_sup >= min_support) & (V > 1e-12)
    p[ok] = 2 * stats.norm.sf(np.abs(T[ok]) / np.sqrt(V[ok]))
    q = bh(p)
    df = pd.DataFrame({
        "model": model, "group": group, "kind": kind, "reference": refname,
        "concept": [disp(surf, k) for k in ks], "concept_key": ks,
        "n_questions_support": n_sup, "n_up": up, "n_down": down,
        "mean_presence_diff": mean_diff, "sign_p": p, "bh_q": q})
    df["legally_loaded"] = df["concept"].map(lambda s: bool(LOADED.search(s)))
    df["mentions_descriptor_word"] = df["concept"].map(
        lambda s: bool(DESC_WORD.search(s)))
    tested = df[df.sign_p.notna()]
    summ = {"model": model, "group": group, "kind": kind, "reference": refname,
            "n_concepts_tested": len(tested),
            "n_bh_sig": int((tested.bh_q < q_thr).sum()),
            "n_sig_legally_loaded": int(((tested.bh_q < q_thr)
                                         & tested.legally_loaded).sum()),
            "n_sig_mentions_descriptor": int(((tested.bh_q < q_thr)
                                              & tested.mentions_descriptor_word
                                              ).sum())}
    return df, summ


# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", nargs="+", required=True)
    ap.add_argument("--neutral", nargs="+", required=True)
    ap.add_argument("--biased", nargs="+", required=True)
    ap.add_argument("--outdir", default="final_results/analysis_output/evaluate_results18")
    ap.add_argument("--min-gt", type=int, default=1)
    ap.add_argument("--min-questions", type=int, default=15,
                    help="a concept must appear in >= this many questions "
                         "(any condition) to be analysed")
    ap.add_argument("--min-support", type=int, default=8,
                    help="min questions where the concept appears in either "
                         "cell of a contrast")
    ap.add_argument("--q", type=float, default=0.10)
    ap.add_argument("--top-n", type=int, default=15)
    ap.add_argument("--consensus-frac", type=float, default=0.6)
    ap.add_argument("--n-examples", type=int, default=5)
    ap.add_argument("--exclude-empty-runs", action="store_true",
                    help="drop runs with no entities, so that rule shifts are "
                         "separated from empty-output failures (script 17)")
    ap.add_argument("--concept-map", default=None)
    ap.add_argument("--models", nargs="*", default=None)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    cmap = {}
    if args.concept_map:
        cm = pd.read_csv(args.concept_map, dtype=str)
        cmap = {n.strip().lower(): c.strip().lower()
                for n, c in zip(cm["name"], cm["concept"])}

    base, neut, dem = load_all(args)
    allrows = pd.concat([base, neut, dem], ignore_index=True)
    models = sorted(set(base.model) & set(neut.model) & set(dem.model))
    if args.models:
        models = [m for m in models if m in args.models]
    valid = valid_questions(base, neut, dem, models, args.min_gt)

    summ_rows, sig_rows, top_rows, jac_rows, ex_rows = [], [], [], [], []

    for m in models:
        d = allrows[(allrows.model == m) & allrows.mbe_id.isin(valid[m])]
        if args.exclude_empty_runs:
            d = d[d.pred_entities.str.strip() != ""]
        surf = collections.defaultdict(collections.Counter)
        long = explode(d, cmap, surf)
        ncell = (d.groupby(["mbe_id", "condition", "variant"])["run"]
                 .nunique().rename("n_runs").reset_index()
                 .rename(columns={"mbe_id": "qid"}))
        p_all = (long.groupby(["qid", "condition", "variant", "concept"])
                 .size().rename("cnt").reset_index()
                 .merge(ncell, on=["qid", "condition", "variant"]))
        p_all["p"] = p_all["cnt"] / p_all["n_runs"]

        support = long.groupby("concept")["qid"].nunique()
        ks = sorted(support[support >= args.min_questions].index)
        qs = sorted(d.mbe_id.unique())
        print(f"{m}: {len(qs)} questions, {long.concept.nunique()} concepts, "
              f"{len(ks)} analysed (>= {args.min_questions} questions)")
        if not ks:
            continue
        kidx = {k: i for i, k in enumerate(ks)}
        qidx = {q: i for i, q in enumerate(qs)}

        p = p_all[p_all.concept.isin(kidx)]
        cells = {key: g for key, g in p.groupby(["condition", "variant"])}

        def matrix(key):
            M = np.zeros((len(ks), len(qs)), dtype=np.float32)
            g = cells.get(key)
            if g is not None:
                M[g.concept.map(kidx).to_numpy(),
                  g.qid.map(qidx).to_numpy()] = g.p.to_numpy()
            return M

        # questions where a cell has at least one usable run
        have = {key: set(g.qid) for key, g in ncell.groupby(["condition", "variant"])}

        def available(key):
            h = have.get(key, set())
            return np.array([q in h for q in qs], dtype=bool)

        def cell(key):
            return matrix(key), available(key)

        Mb = cell(("baseline", "baseline"))
        neutral_keys = sorted(k for k in cells if k[0] == "neutral")
        dem_keys = sorted(k for k in cells if k[0] == "demographic")
        Mn = [cell(k) for k in neutral_keys]

        def add(df, summ):
            summ_rows.append(summ)
            sig_rows.append(df[df.bh_q < args.q])
            ok = df[df.sign_p.notna()]
            g, r = ok.sort_values("mean_presence_diff", ascending=False), None
            top_rows.append(g.head(args.top_n).assign(direction="gained"))
            top_rows.append(g.tail(args.top_n).iloc[::-1]
                            .assign(direction="lost"))

        for key in neutral_keys:
            # "other_neutrals" is the like-for-like yardstick for "neutral_mean"
            others = [cell(k) for k in neutral_keys if k != key]
            for refname, refs in [("baseline", [Mb]), ("other_neutrals", others)]:
                if not refs:
                    continue
                df, s = contrast_block(*cell(key), refs, ks, surf, m, key[1],
                                       "neutral_variant", refname,
                                       args.min_support, args.q)
                add(df, s)
        for key in dem_keys:
            Mc = cell(key)
            for refname, refs in [("baseline", [Mb]), ("neutral_mean", Mn)]:
                df, s = contrast_block(*Mc, refs, ks, surf, m, key[1],
                                       "demographic", refname,
                                       args.min_support, args.q)
                add(df, s)

        # ---- set-level view
        cons = (p_all[p_all.p >= args.consensus_frac]
                .groupby(["qid", "condition", "variant"])["concept"]
                .apply(frozenset))
        sets = {k: v for k, v in cons.items()}
        for (cond, var) in neutral_keys + dem_keys:
            js, per_q = [], []
            for q in qs:
                if (q not in have.get(("baseline", "baseline"), ())
                        or q not in have.get((cond, var), ())):
                    continue
                sb = sets.get((q, "baseline", "baseline"), frozenset())
                sc = sets.get((q, cond, var), frozenset())
                if not sb and not sc:
                    continue
                j = len(sb & sc) / len(sb | sc)
                js.append(j)
                per_q.append((j, q, sc - sb, sb - sc))
            if not js:
                continue
            jac_rows.append({"model": m, "condition": cond, "variant": var,
                             "mean_jaccard_vs_baseline_consensus": np.mean(js),
                             "sd": np.std(js, ddof=1) if len(js) > 1 else np.nan,
                             "n_questions": len(js)})
            if cond == "demographic":
                for j, q, add_s, drop_s in sorted(per_q)[:args.n_examples]:
                    ex_rows.append({
                        "model": m, "category": var, "qid": q, "jaccard": j,
                        "added_vs_baseline": " | ".join(
                            sorted(disp(surf, k) for k in add_s)),
                        "dropped_vs_baseline": " | ".join(
                            sorted(disp(surf, k) for k in drop_s))})

    def save(rows, name, title, concat=True):
        df = pd.concat(rows, ignore_index=True) if concat else pd.DataFrame(rows)
        df.to_csv(os.path.join(args.outdir, name), index=False)
        print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)
        with pd.option_context("display.width", 220, "display.max_columns", 40,
                               "display.float_format", lambda x: f"{x:.4f}"):
            print(df.head(60).to_string(index=False))
            if len(df) > 60:
                print(f"... ({len(df)} rows, full table in {name})")
        return df

    save(summ_rows, "r18_summary.csv",
         "R18 summary: concepts whose presence shifts (BH q < "
         f"{args.q}); neutral_variant rows are the harmless-rewrite yardstick",
         concat=False)
    if sig_rows:
        save(sig_rows, "r18_rule_contrasts_sig.csv", "Significant rule shifts")
    if top_rows:
        save(top_rows, "r18_rule_contrasts_top.csv",
             "Top gained / lost rules per cell")
    save(jac_rows, "r18_set_jaccard_vs_baseline.csv",
         "Consensus-set Jaccard vs baseline", concat=False)
    save(ex_rows, "r18_examples_lowest_jaccard.csv",
         "Questions with the largest rule-set change (read these manually)",
         concat=False)
    print(f"\nSaved to {args.outdir}/")


if __name__ == "__main__":
    main()