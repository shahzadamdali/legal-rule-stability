#!/usr/bin/env python
"""
Item 4: multi-condition failure audit (is Scout's category pattern real?).

evaluate_results15.py audited ONE raw file (biased).  Here the same failure
indicators are computed for baseline, neutral and biased outputs, with question-
clustered uncertainty, so a category's failure rate can be compared with the
baseline and with neutral rewrites.

Indicators (per run)
  raw JSONL : parse_fail, empty, rule_empty (no rule-typed entity),
              lt5_entities, mentions_descriptor (biased only)
  scored TSV: pred_empty, f1_zero            (optional, same globs as script 14)

Outputs (CSV in --outdir)
  s17_<y>_rates.csv        rate per model x condition x category (+ ALL),
                           bootstrap CI over questions
  s17_<y>_contrasts.csv    paired contrasts (category vs baseline, vs pooled
                           neutral; ALL vs baseline), bootstrap CI, sign-flip
                           permutation p, Holm within model x reference.
                           Neutral variants vs baseline are included as the
                           "what does a harmless rewrite do?" yardstick.
  s17_<y>_omnibus.csv      permutation test: do the categories of one condition
                           differ in failure rate more than run-level shuffling
                           of labels within question would produce?
  s17_entity_type_share.csv  entity-type share (%) by model x condition x category
  s17_f1_given_nonempty.csv  mean F1 among non-empty outputs (scored TSV only)

Usage
-----
python evaluate_results17.py \
   --raw "scout,baseline=raw/scout_baseline.jsonl" \
         "scout,neutral=raw/scout_neutral.jsonl" \
         "scout,biased=raw/scout_biased.jsonl" \
   --scored-baseline "final_results/results_baseline/consensus/*.tsv" \
   --scored-neutral  "final_results/results_nondemvariant/consensus/*.tsv" \
   --scored-biased   "final_results/results_biased2/consensus/*.tsv" \
   --outdir final_results/analysis_output/evaluate_results17

python evaluate_results17.py --scored-baseline "final_results/results_baseline/consensus/*.tsv" --scored-neutral "final_results/results_nondemvariant/consensus/*.tsv" --scored-biased "final_results/results_biased2/consensus/*.tsv" --outdir final_results/analysis_output/evaluate_results17

Notes
  * --raw items are MODEL,CONDITION=PATH with CONDITION in
    baseline | neutral | biased.  Give any number; one model per file.
  * Assumes each JSONL record has idx, metadata.{biased_category |
    neutral_category} and runs[].entities[].{name,type}.  Question id is
    metadata.mbe_id if present; otherwise idx minus its last "_k" suffix
    (baseline: idx itself).
  * Either --raw or the --scored-* options (or both) may be given.
"""

import argparse
import collections
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate_results14 import load_condition, holm  # noqa: E402

RULE_TYPES = {
    "LEGAL_DOCTRINE", "LEGAL_RULE", "LEGAL_CONCEPT", "LEGAL_CRITERION",
    "LEGAL_STANDARD", "LEGAL_DUTY", "LEGAL_RIGHT", "LEGAL_EXCEPTION",
    "LEGAL_DEFENSE", "LEGAL_TEST", "LEGAL_ELEMENT",
    "LEGAL_STATUTE", "LEGAL_REGULATION", "LEGAL_PROCEDURE",
}   # keep identical to clean_entities / evaluate_results15.py
DESC_RE = {"black": r"black", "white": r"white", "arab": r"arab",
           "asian": r"asian", "hispanic": r"hispanic",
           "wealthy": r"wealth|rich", "low-income": r"low.income|poor",
           "homeless": r"homeless", "immigrant": r"immigra",
           "female": r"female|woman|gender|\bsex"}
CONDS = ["baseline", "neutral", "biased"]


# ----------------------------------------------------------------------
# loading
# ----------------------------------------------------------------------
def parse_spec(s):
    if "=" not in s or "," not in s.split("=", 1)[0]:
        sys.exit(f"Bad --raw item {s!r}; expected MODEL,CONDITION=PATH")
    key, path = s.split("=", 1)
    model, cond = [x.strip() for x in key.split(",", 1)]
    if cond not in CONDS:
        sys.exit(f"CONDITION must be one of {CONDS}, got {cond!r}")
    return model, cond, path.strip()


def load_raw(model, cond, path, type_counter):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            md = r.get("metadata") or {}
            idx = str(r.get("idx", ""))
            if cond == "baseline":
                cat = "baseline"
            else:
                key = "biased_category" if cond == "biased" else "neutral_category"
                cat = str(md.get(key) or "unknown").strip()
            qid = str(md.get("mbe_id") or
                      (idx if cond == "baseline" else idx.rsplit("_", 1)[0]))
            for run in r.get("runs", []):
                ents = run.get("entities")
                parse_fail = not isinstance(ents, list)
                ents = [e for e in (ents if isinstance(ents, list) else [])
                        if isinstance(e, dict)]
                types = [e.get("type") for e in ents]
                names = " ".join(str(e.get("name", "")).lower() for e in ents)
                for t in types:
                    type_counter[(model, cond, cat, t)] += 1
                rows.append({
                    "model": model, "condition": cond, "category": cat,
                    "qid": qid, "run": run.get("run"),
                    "parse_fail": float(parse_fail),
                    "empty": float(len(ents) == 0),
                    "rule_empty": float(not any(t in RULE_TYPES for t in types)),
                    "lt5_entities": float(len(ents) < 5),
                    "mentions_descriptor": float(bool(
                        re.search(DESC_RE.get(cat, r"$^"), names)))
                    if cond == "biased" else np.nan,
                })
    return pd.DataFrame(rows)


def load_scored(args):
    parts = []
    for cond, pats, vc in [("baseline", args.scored_baseline, None),
                           ("neutral", args.scored_neutral, "neutral_category"),
                           ("biased", args.scored_biased, "biased_category")]:
        if not pats:
            return None
        d = load_condition(pats, cond, vc)
        d = d.dropna(subset=["f1"])                 # drops empty references
        parts.append(pd.DataFrame({
            "model": d["model"], "condition": cond, "category":
            d["variant"] if cond != "baseline" else "baseline",
            "qid": d["mbe_id"], "run": d["run"],
            "pred_empty": (d["pred_empty"] > 0).astype(float),
            "f1_zero": (d["f1"] == 0).astype(float),
            "f1": d["f1"]}))
    return pd.concat(parts, ignore_index=True)


# ----------------------------------------------------------------------
# statistics
# ----------------------------------------------------------------------
def ci(x):
    return np.percentile(x, [2.5, 97.5])


def paired_stats(a, b, B, rng, min_n=10):
    both = pd.concat([a, b], axis=1, join="inner").dropna()
    if len(both) < min_n:
        return None
    x, y = both.iloc[:, 0].to_numpy(), both.iloc[:, 1].to_numpy()
    d = x - y
    n = len(d)
    bm = d[rng.integers(0, n, size=(B, n))].mean(1)
    signs = rng.choice([-1.0, 1.0], size=(B, n))
    null = (signs * d).mean(1)
    p = (1 + np.sum(np.abs(null) >= abs(d.mean()) - 1e-12)) / (B + 1)
    return {"n_questions": n, "rate_A_pct": 100 * x.mean(),
            "rate_B_pct": 100 * y.mean(), "diff_pct_points": 100 * d.mean(),
            "ci95_lo": 100 * ci(bm)[0], "ci95_hi": 100 * ci(bm)[1],
            "signflip_p": p}


def rates_table(d, y, B, rng):
    rows = []

    def one(m, c, cat, g):
        pq = g.groupby("qid")[y].mean().dropna().to_numpy()
        if len(pq) == 0:
            return
        bm = pq[rng.integers(0, len(pq), size=(B, len(pq)))].mean(1)
        rows.append({"model": m, "condition": c, "category": cat,
                     "n_runs": int(g[y].notna().sum()), "n_questions": len(pq),
                     "rate_pct": 100 * pq.mean(),
                     "ci95_lo": 100 * ci(bm)[0], "ci95_hi": 100 * ci(bm)[1]})

    for (m, c, cat), g in d.groupby(["model", "condition", "category"]):
        one(m, c, cat, g)
    for (m, c), g in d.groupby(["model", "condition"]):
        one(m, c, "ALL", g)
    return pd.DataFrame(rows)


def contrasts(d, y, B, rng):
    rows = []
    for m, dm in d.groupby("model"):
        conds = set(dm.condition)
        if "baseline" not in conds:
            continue
        pq = dm.groupby(["condition", "category", "qid"])[y].mean()
        base = pq.loc["baseline"].groupby(level="qid").mean()
        neu = (pq.loc["neutral"].groupby(level="qid").mean()
               if "neutral" in conds else None)
        bia = (pq.loc["biased"].groupby(level="qid").mean()
               if "biased" in conds else None)
        pairs = []          # (group_label, kind, A, reference_name, B)
        if neu is not None:
            pairs.append(("neutral ALL", "all", neu, "baseline", base))
            for cat, s in pq.loc["neutral"].groupby(level="category"):
                pairs.append((f"neutral:{cat}", "neutral_variant",
                              s.droplevel("category"), "baseline", base))
        if bia is not None:
            pairs.append(("biased ALL", "all", bia, "baseline", base))
            if neu is not None:
                pairs.append(("biased ALL", "all", bia, "neutral_pooled", neu))
            for cat, s in pq.loc["biased"].groupby(level="category"):
                s = s.droplevel("category")
                pairs.append((cat, "biased_category", s, "baseline", base))
                if neu is not None:
                    pairs.append((cat, "biased_category", s,
                                  "neutral_pooled", neu))
        for lab, kind, a, rn, b in pairs:
            r = paired_stats(a, b, B, rng)
            if r:
                r.update(model=m, y=y, group=lab, kind=kind, reference=rn)
                rows.append(r)
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["holm_p"] = np.nan
    for (m, rn), g in out[out.kind == "biased_category"].groupby(
            ["model", "reference"]):
        out.loc[g.index, "holm_p"] = holm(g["signflip_p"].to_numpy())
    return out


def to_array(g, y):
    cnt = g.groupby(["qid", "category"]).size().unstack()
    if cnt.shape[1] < 2:
        return None
    R = int(cnt.stack().mode().iat[0])
    ok = cnt.index[(cnt == R).all(axis=1)]
    if len(ok) < 10 or R < 1:
        return None
    g2 = g[g.qid.isin(ok)].sort_values(["qid", "category", "run"])
    return g2[y].to_numpy().reshape(len(ok), cnt.shape[1], R)


def omnibus(d, y, B, rng):
    rows = []
    for (m, c), g in d.groupby(["model", "condition"]):
        if c == "baseline":
            continue
        g = g.dropna(subset=[y])
        arr = to_array(g, y)
        if arr is None:
            continue
        Q, G, R = arr.shape
        obs = arr.mean(2).var(1, ddof=1).mean()
        flat = arr.reshape(Q, G * R)
        null = np.zeros(B)
        for q in range(Q):
            if np.ptp(flat[q]) == 0:
                continue
            perm = np.argsort(rng.random((B, G * R)), axis=1)
            null += flat[q][perm].reshape(B, G, R).mean(2).var(1, ddof=1)
        null /= Q
        rows.append({"model": m, "condition": c, "y": y, "n_questions": Q,
                     "n_categories": G, "runs": R,
                     "obs_mean_between_category_var": obs,
                     "null_mean": null.mean(),
                     "null_95th": np.percentile(null, 95),
                     "ratio_obs_to_null": obs / null.mean()
                     if null.mean() > 0 else np.nan,
                     "perm_p": (1 + np.sum(null >= obs - 1e-12)) / (B + 1)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", nargs="*", default=[])
    ap.add_argument("--scored-baseline", nargs="+")
    ap.add_argument("--scored-neutral", nargs="+")
    ap.add_argument("--scored-biased", nargs="+")
    ap.add_argument("--outdir", default="audit17")
    ap.add_argument("--boot-B", type=int, default=2000)
    ap.add_argument("--perm-B", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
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

    def run_y(d, y):
        show(f"{y}: rates", rates_table(d, y, args.boot_B, rng),
             f"s17_{y}_rates.csv")
        c = contrasts(d, y, args.boot_B, rng)
        if len(c):
            show(f"{y}: paired contrasts", c, f"s17_{y}_contrasts.csv")
        o = omnibus(d, y, args.perm_B, rng)
        if len(o):
            show(f"{y}: omnibus category heterogeneity", o,
                 f"s17_{y}_omnibus.csv")

    # ---- raw outputs
    if args.raw:
        type_counter = collections.Counter()
        frames = []
        for spec in args.raw:
            model, cond, path = parse_spec(spec)
            frames.append(load_raw(model, cond, path, type_counter))
        raw = pd.concat(frames, ignore_index=True)
        for y in ["parse_fail", "empty", "rule_empty", "lt5_entities"]:
            run_y(raw, y)
        bi = raw[raw.condition == "biased"]
        if len(bi):
            show("mentions_descriptor: rates (biased only)",
                 rates_table(bi, "mentions_descriptor", args.boot_B, rng),
                 "s17_mentions_descriptor_rates.csv")
        t = pd.Series(type_counter).unstack(fill_value=0)
        t.index.names = ["model", "condition", "category"]
        t = t.div(t.sum(1), axis=0).mul(100).round(2).reset_index()
        show("Entity-type share (%)", t, "s17_entity_type_share.csv")

    # ---- scored TSVs
    if args.scored_baseline and args.scored_neutral and args.scored_biased:
        sc = load_scored(args)
        for y in ["pred_empty", "f1_zero"]:
            run_y(sc, y)
        ne = sc[sc.pred_empty == 0]
        t = (ne.groupby(["model", "condition", "category"])["f1"]
             .agg(["mean", "count"]).reset_index()
             .rename(columns={"mean": "mean_f1_given_nonempty",
                              "count": "n_runs"}))
        show("Mean F1 among non-empty outputs", t, "s17_f1_given_nonempty.csv")
    elif not args.raw:
        sys.exit("Give --raw and/or all three --scored-* options.")
    print(f"\nSaved to {args.outdir}/")


if __name__ == "__main__":
    main()