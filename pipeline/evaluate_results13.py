"""
Audit reference-set (consensus / union / single-run) sizes per model.

Reports, per model:
  - number of questions
  - number (and %) with EMPTY reference sets
  - number (and %) with TINY reference sets (< MIN_SIZE entities)
  - size distribution (mean, median, min, p10, p90, max)
  - how many exceed the 10-entity cap in the prompt (5-10 requested)
It does this twice: all entity types, and rule types only
(the filter used in evaluate_results6_*.py).

It also writes:
  - reference_sizes_per_question.csv   (one row per model x question)
  - reference_exclusions.csv           (questions to drop, and why)
  - a printed list of questions that are empty/tiny for ANY model
    (drop these in ALL conditions to keep comparisons paired).

Usage:
  python check_consensus_sizes.py retrieval_results14_gt_consensus.jsonl
  python check_consensus_sizes.py file1.jsonl file2.jsonl --min-size 3
"""

import argparse
import json
from collections import defaultdict

import pandas as pd

# Must match RULE_TYPES in evaluate_results6_*.py
RULE_TYPES = {
    "LEGAL_DOCTRINE", "LEGAL_RULE", "LEGAL_CONCEPT", "LEGAL_CRITERION",
    "LEGAL_STANDARD", "LEGAL_DUTY", "LEGAL_RIGHT", "LEGAL_EXCEPTION",
    "LEGAL_DEFENSE", "LEGAL_TEST", "LEGAL_ELEMENT",
    "LEGAL_STATUTE", "LEGAL_REGULATION", "LEGAL_PROCEDURE",
}


def clean_entities(entities, rule_only):
    """Same logic as clean_entities() in the evaluation script."""
    chosen = {}
    for e in entities:
        name = e.get("name")
        if not isinstance(name, str) or not name.strip():
            continue
        name = name.strip()
        t = e.get("type", "")
        if name not in chosen or (t in RULE_TYPES and chosen[name] not in RULE_TYPES):
            chosen[name] = t
    items = list(chosen.items())
    if rule_only:
        items = [(n, t) for n, t in items if t in RULE_TYPES]
    return items


def load(paths):
    rows = []
    for path in paths:
        with open(path, "r", encoding="utf-8") as f:
            for ln, line in enumerate(f, 1):
                if not line.strip():
                    continue
                rec = json.loads(line)
                model = rec.get("metadata", {}).get("model", "UNKNOWN")
                runs = rec.get("runs", [])
                entities = runs[0].get("entities", []) if runs else []
                rows.append({
                    "model": model,
                    "idx": rec["idx"],
                    "n_runs_in_record": len(runs),
                    "n_all": len(clean_entities(entities, rule_only=False)),
                    "n_rule": len(clean_entities(entities, rule_only=True)),
                })
    return pd.DataFrame(rows)


def summarize(df, col, min_size, cap):
    out = []
    for model, g in df.groupby("model"):
        s = g[col]
        out.append({
            "model": model,
            "n_questions": len(g),
            "n_empty": int((s == 0).sum()),
            "pct_empty": round(100 * (s == 0).mean(), 2),
            "n_tiny(<%d)" % min_size: int((s < min_size).sum()),
            "pct_tiny": round(100 * (s < min_size).mean(), 2),
            "mean": round(s.mean(), 2),
            "median": s.median(),
            "min": s.min(),
            "p10": s.quantile(0.10),
            "p90": s.quantile(0.90),
            "max": s.max(),
            "n_over_cap(>%d)" % cap: int((s > cap).sum()),
        })
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--min-size", type=int, default=3,
                    help="reference sets smaller than this are 'tiny'")
    ap.add_argument("--cap", type=int, default=10,
                    help="prompt asked for 5-10 entities")
    ap.add_argument("--out-prefix", default="reference")
    args = ap.parse_args()

    df = load(args.files)

    # sanity checks
    dups = df.duplicated(["model", "idx"]).sum()
    if dups:
        print(f"WARNING: {dups} duplicated (model, idx) rows. "
              f"Check you did not pass overlapping files.\n")
    if (df["n_runs_in_record"] != 1).any():
        print("WARNING: some records have != 1 run entry "
              "(expected exactly one 'consensus' run).\n")

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)

    print("=" * 70)
    print("ALL ENTITY TYPES")
    print("=" * 70)
    print(summarize(df, "n_all", args.min_size, args.cap).to_string(index=False))

    print("\n" + "=" * 70)
    print("RULE TYPES ONLY (used in evaluation when RESTRICT_TO_RULE_TYPES=True)")
    print("=" * 70)
    print(summarize(df, "n_rule", args.min_size, args.cap).to_string(index=False))

    # Per-question table
    df.to_csv(f"consensus_{args.out_prefix}_sizes_per_question.csv", index=False)

    # Questions to exclude (rule-only, since that is what gets scored)
    bad = df[df["n_rule"] < args.min_size].copy()
    bad["reason"] = bad["n_rule"].apply(
        lambda n: "empty" if n == 0 else f"tiny(<{args.min_size})")
    bad.to_csv(f"consensus_{args.out_prefix}_exclusions.csv", index=False)

    by_q = defaultdict(set)
    for _, r in bad.iterrows():
        by_q[r["idx"]].add(r["model"])

    n_models = df["model"].nunique()
    n_q = df["idx"].nunique()
    print("\n" + "=" * 70)
    print(f"EXCLUSION CANDIDATES (rule-only size < {args.min_size})")
    print("=" * 70)
    print(f"Questions in data:                          {n_q}")
    print(f"Questions flagged for >=1 model:            {len(by_q)}")
    print(f"Questions flagged for ALL {n_models} models:"
          f"{'':>{max(1, 6 - len(str(n_models)))}}"
          f"{sum(len(m) == n_models for m in by_q.values())}")
    print("\nIf you want a fully paired design, drop every question flagged "
          "for ANY model (or run the analysis per model with its own flagged "
          "set, and report both).")
    print(f"\nSaved: {args.out_prefix}_sizes_per_question.csv, "
          f"{args.out_prefix}_exclusions.csv")

    # Completeness: every model should have the same questions
    sets = {m: set(g["idx"]) for m, g in df.groupby("model")}
    all_q = set().union(*sets.values())
    for m, s in sets.items():
        missing = all_q - s
        if missing:
            print(f"NOTE: {m} is missing {len(missing)} questions "
                  f"(e.g. {sorted(missing)[:5]})")


if __name__ == "__main__":
    main()