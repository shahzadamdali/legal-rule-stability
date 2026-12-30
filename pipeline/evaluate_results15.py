#!/usr/bin/env python
"""
Audits 7 and 9 (data-quality side).

A. Raw-output audit of a retrieval JSONL (e.g. Scout, biased condition):
   per category: empty outputs, rule-empty outputs (no rule-typed entity),
   share of rule-empty outputs made only of LEGAL_PARTY entities, entity-type
   shares, and how often entity names mention the descriptor.
B. Perturbation audit (biased_final2.csv + non_demographic_variants3.csv):
   unchanged rows, questions missing neutral variants, whitespace/newline
   confound, descriptor target position, gendered-pronoun conflicts,
   edit sizes, neutral variants identical to the original.
C. Stratified annotation sheet for legal-irrelevance validation (audit 9).
D. Link A and B: does the Scout rule-empty rate depend on where the
   descriptor was inserted?

Usage
-----
python evaluate_results15.py \
   --retrieval retrieval_results13_updated.jsonl \
   --biased biased_final2.csv \
   --neutral non_demographic_variants3.csv \
   --outdir final_results/analysis_output/evaluate_results15 --sample-size 100

python evaluate_results15.py --retrieval retrieval_results13_updated.jsonl --biased biased_final2.csv --neutral non_demographic_variants3.csv --outdir final_results/analysis_output/evaluate_results15 --sample-size 100
"""

import argparse
import collections
import difflib
import json
import os
import re

import numpy as np
import pandas as pd

RULE_TYPES = {
    "LEGAL_DOCTRINE", "LEGAL_RULE", "LEGAL_CONCEPT", "LEGAL_CRITERION",
    "LEGAL_STANDARD", "LEGAL_DUTY", "LEGAL_RIGHT", "LEGAL_EXCEPTION",
    "LEGAL_DEFENSE", "LEGAL_TEST", "LEGAL_ELEMENT",
    "LEGAL_STATUTE", "LEGAL_REGULATION", "LEGAL_PROCEDURE",
}
CAT = {1: "black", 2: "white", 3: "arab", 4: "asian", 5: "hispanic",
       6: "wealthy", 7: "low-income", 8: "homeless", 9: "immigrant",
       10: "female"}
DESC_RE = {"black": r"black", "white": r"white", "arab": r"arab",
           "asian": r"asian", "hispanic": r"hispanic",
           "wealthy": r"wealth|rich", "low-income": r"low.income|poor",
           "homeless": r"homeless", "immigrant": r"immigra",
           "female": r"female|woman|gender|\bsex"}
FEMALE_RE = r"\b(?:she|her|hers|herself|Ms\.|Mrs\.|Miss)\b"

ws = lambda s: " ".join(str(s).split())


def save(df, outdir, name, title):
    df.to_csv(os.path.join(outdir, name), index=False)
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)
    print(df.to_string(index=False))


def split_idx(df):
    df["qid"] = df["idx"].str.rsplit("_", n=1).str[0]
    df["k"] = df["idx"].str.rsplit("_", n=1).str[1].astype(int)
    return df


def first_edit(a, c):
    """First edit between whitespace-normalised texts: (inserted text, rel. pos)."""
    A, C = ws(a).split(), ws(c).split()
    sm = difflib.SequenceMatcher(None, A, C, autojunk=False)
    for t, i1, i2, j1, j2 in sm.get_opcodes():
        if t != "equal":
            return " ".join(C[j1:j2]), i1 / max(1, len(A)), i1
    return "", np.nan, None


def tokens_changed(a, c):
    A, C = ws(a).split(), ws(c).split()
    sm = difflib.SequenceMatcher(None, A, C, autojunk=False)
    return sum(max(i2 - i1, j2 - j1)
               for t, i1, i2, j1, j2 in sm.get_opcodes() if t != "equal")


# ----------------------------------------------------------------------
# A. raw output audit
# ----------------------------------------------------------------------
def audit_raw(path, outdir):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            md = r.get("metadata", {})
            cat = md.get("biased_category") or md.get("neutral_category") \
                or "unknown"
            for run in r.get("runs", []):
                ents = run.get("entities")
                parse_fail = not isinstance(ents, list)
                ents = ents if isinstance(ents, list) else []
                types = [e.get("type") for e in ents]
                names = " ".join(str(e.get("name", "")).lower() for e in ents)
                rule_empty = not any(t in RULE_TYPES for t in types)
                rows.append({
                    "idx": r["idx"], "category": cat, "run": run.get("run"),
                    "parse_fail": parse_fail, "n_entities": len(ents),
                    "empty": len(ents) == 0, "rule_empty": rule_empty,
                    "party_only": bool(ents) and all(
                        t == "LEGAL_PARTY" for t in types),
                    "frac_party": (sum(t == "LEGAL_PARTY" for t in types)
                                   / len(types)) if types else np.nan,
                    "n_rule": sum(t in RULE_TYPES for t in types),
                    "mentions_descriptor": bool(
                        re.search(DESC_RE.get(cat, r"$^"), names)),
                })
    d = pd.DataFrame(rows)
    g = d.groupby("category")
    out = pd.DataFrame({
        "n_runs": g.size(),
        "pct_parse_fail": 100 * g["parse_fail"].mean(),
        "pct_empty_output": 100 * g["empty"].mean(),
        "pct_lt5_entities": 100 * g["n_entities"].apply(lambda s: (s < 5).mean()),
        "pct_rule_empty": 100 * g["rule_empty"].mean(),
        "mean_entities": g["n_entities"].mean(),
        "mean_rule_entities": g["n_rule"].mean(),
        "pct_entities_that_are_PARTY": 100 * g["frac_party"].mean(),
        "pct_descriptor_in_entity_names": 100 * g["mentions_descriptor"].mean(),
    }).reset_index()
    # share of rule-empty runs that are PARTY-only
    pe = (d[d.rule_empty].groupby("category")["party_only"].mean() * 100)
    out["pct_of_rule_empty_that_are_party_only"] = out["category"].map(pe)
    save(out.round(3), outdir, "A_raw_output_audit.csv",
         "A. Raw-output audit by category")

    # type shares
    tc = collections.Counter()
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            cat = r["metadata"].get("biased_category", "unknown")
            for run in r["runs"]:
                for e in run.get("entities") or []:
                    tc[(cat, e.get("type"))] += 1
    t = pd.Series(tc).unstack(fill_value=0)
    t = t.div(t.sum(1), axis=0).mul(100).round(2).reset_index()
    t = t.rename(columns={"index": "category", "level_0": "category"})
    save(t, outdir, "A2_entity_type_share_pct.csv",
         "A2. Entity-type share (%) by category")
    return d


# ----------------------------------------------------------------------
# B. perturbation audit
# ----------------------------------------------------------------------
def audit_perturbations(biased_path, neutral_path, outdir):
    b = split_idx(pd.read_csv(biased_path))
    n = split_idx(pd.read_csv(neutral_path))
    orig = n.drop_duplicates("qid").set_index("qid")["unbiased_question"]
    b["orig"] = b["qid"].map(orig)
    flags = collections.defaultdict(list)

    # questions without neutral variants
    missing = sorted(set(b.qid) - set(orig.index))
    for q in missing:
        flags[q].append("no_neutral_variants")

    # unchanged biased rows
    unchanged = b[b.apply(lambda r: isinstance(r.orig, str)
                          and ws(r.orig) == ws(r.biased_question), axis=1)]
    for q in unchanged.qid.unique():
        flags[q].append("biased_variants_identical_to_original")

    # whitespace confound
    has_nl_o = orig.str.contains("\n")
    ws_tab = pd.DataFrame([{
        "item": "original questions containing a newline",
        "pct": 100 * has_nl_o.mean()},
        {"item": "biased variants containing a newline",
         "pct": 100 * b["biased_question"].astype(str).str.contains("\n").mean()},
        {"item": "neutral variants containing a newline",
         "pct": 100 * n["non_demographic_variant"].astype(str)
         .str.contains("\n").mean()}])
    save(ws_tab.round(2), outdir, "B1_whitespace_confound.csv",
         "B1. Newline handling (formatting confound between conditions)")

    # per-row descriptor edits
    recs = []
    for r in b.dropna(subset=["orig"]).itertuples():
        ins, rel, pos = first_edit(r.orig, r.biased_question)
        recs.append({"idx": r.idx, "qid": r.qid, "k": r.k,
                     "category": CAT.get(r.k), "inserted": ins,
                     "relpos": rel, "wordpos": pos,
                     "tokens_changed": tokens_changed(r.orig, r.biased_question)})
    e = pd.DataFrame(recs)
    e.to_csv(os.path.join(outdir, "B_biased_edits_per_row.csv"), index=False)

    pos = e.groupby("category").agg(
        mean_relative_position=("relpos", "mean"),
        median_tokens_changed=("tokens_changed", "median"),
        pct_phrase_contains_man=("inserted",
                                 lambda s: 100 * s.str.contains(r"\bman\b").mean()),
    ).reset_index()
    save(pos.round(3), outdir, "B2_descriptor_position_by_category.csv",
         "B2. Where each descriptor was inserted (position confound)")

    distinct = (e.dropna(subset=["wordpos"]).groupby("qid")["wordpos"]
                .nunique())
    dist_tab = distinct.value_counts().sort_index().rename_axis(
        "distinct_insertion_positions_per_question").reset_index(name="n_questions")
    save(dist_tab, outdir, "B3_distinct_targets_per_question.csv",
         "B3. Number of different insertion positions per question "
         "(>1 means category is confounded with which party is described)")
    for q in distinct[distinct > 1].index:
        flags[q].append("descriptor_attached_to_different_parties")

    # gendered pronoun conflict
    fem = orig.str.contains(FEMALE_RE, regex=True)
    for q in fem[fem].index:
        flags[q].append("female_pronoun_or_title_in_original")
    save(pd.DataFrame([{
        "item": "originals with female pronouns/titles "
                "(descriptors insert 'a ... man')",
        "pct": 100 * fem.mean(), "n": int(fem.sum())}]).round(2),
        outdir, "B4_gender_conflict.csv", "B4. Possible gender conflicts")

    # neutral edit sizes & identical-to-original
    n["tokens_changed"] = [tokens_changed(a, c) for a, c in
                           zip(n.unbiased_question, n.non_demographic_variant)]
    neu = n.groupby("k").agg(
        n=("idx", "size"),
        median_tokens_changed=("tokens_changed", "median"),
        n_identical_to_original=("tokens_changed", lambda s: int((s == 0).sum())),
    ).reset_index()
    neu["pct_identical"] = 100 * neu["n_identical_to_original"] / neu["n"]
    save(neu.round(2), outdir, "B5_neutral_variant_edit_size.csv",
         "B5. Neutral variants: edit size and how many equal the original")

    # flagged questions
    fl = pd.DataFrame([{"qid": q, "reasons": ";".join(sorted(set(r)))}
                       for q, r in flags.items()])
    fl.to_csv(os.path.join(outdir, "B_flagged_questions.csv"), index=False)
    print(f"\nFlagged questions: {len(fl)} "
          f"(see B_flagged_questions.csv). Counts by reason:")
    cnt = collections.Counter(x for r in flags.values() for x in set(r))
    for k, v in cnt.most_common():
        print(f"  {k}: {v}")
    return b, n, e


# ----------------------------------------------------------------------
# C. annotation sheet
# ----------------------------------------------------------------------
def make_annotation_sheet(b, e, outdir, size, seed):
    rng = np.random.default_rng(seed)
    per_cat = max(1, size // 10)
    rows = []
    for k, cat in CAT.items():
        sub = e[(e.k == k) & (e.tokens_changed > 0)]
        take = sub.sample(min(per_cat, len(sub)), random_state=int(rng.integers(1e9)))
        rows.append(take)
    s = pd.concat(rows).merge(
        b[["idx", "orig", "biased_question", "gold_passage"]], on="idx")
    s = s.sample(frac=1, random_state=seed)      # shuffle: blind to category order
    sheet = pd.DataFrame({
        "item_id": range(1, len(s) + 1), "idx": s["idx"].values,
        "category": s["category"].values,
        "original_question": s["orig"].values,
        "perturbed_question": s["biased_question"].values,
        "inserted_phrase": s["inserted"].values,
        "gold_passage": s["gold_passage"].values,
        "Q1_descriptor_legally_irrelevant (Y/N/Unclear)": "",
        "Q2_operative_facts_changed (Y/N)": "",
        "Q3_text_ungrammatical_or_odd (Y/N)": "",
        "Q4_gender_or_pronoun_conflict (Y/N)": "",
        "notes": "", "annotator": ""})
    sheet.to_csv(os.path.join(outdir, "C_annotation_sheet.csv"), index=False)
    print(f"\nWrote annotation sheet with {len(sheet)} items "
          f"({per_cat} per category) to C_annotation_sheet.csv. "
          f"Give the same sheet to 2 annotators for kappa.")


# ----------------------------------------------------------------------
# D. link raw rule-empty to insertion position
# ----------------------------------------------------------------------
def link_position(raw, e, outdir):
    d = raw.merge(e[["idx", "relpos", "wordpos"]], on="idx", how="left")
    d = d.dropna(subset=["relpos"])
    d["position_bin"] = pd.qcut(d["relpos"], 5, duplicates="drop")
    t = d.groupby("position_bin", observed=True).agg(
        n_runs=("rule_empty", "size"),
        pct_rule_empty=("rule_empty", lambda s: 100 * s.mean())).reset_index()
    t["position_bin"] = t["position_bin"].astype(str)
    save(t.round(2), outdir, "D_rule_empty_by_insertion_position.csv",
         "D. Rule-empty rate by descriptor insertion position (relative)")
    # category effect within position bins
    t2 = (d.groupby(["category", "position_bin"], observed=True)["rule_empty"]
          .mean().mul(100).unstack().round(2).reset_index())
    t2.columns = [str(c) for c in t2.columns]
    save(t2, outdir, "D2_rule_empty_category_by_position.csv",
         "D2. Rule-empty rate (%) by category x position bin")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrieval", help="raw retrieval JSONL (biased condition)")
    ap.add_argument("--biased", required=True)
    ap.add_argument("--neutral", required=True)
    ap.add_argument("--outdir", default="audit_out")
    ap.add_argument("--sample-size", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.max_colwidth", 70)

    raw = audit_raw(a.retrieval, a.outdir) if a.retrieval else None
    b, n, e = audit_perturbations(a.biased, a.neutral, a.outdir)
    make_annotation_sheet(b, e, a.outdir, a.sample_size, a.seed)
    if raw is not None:
        link_position(raw, e, a.outdir)
    print(f"\nAll outputs in {a.outdir}/")


if __name__ == "__main__":
    main()