#!/usr/bin/env python3
"""Rebuild the numbers, tables and figures reported in the paper.

Needs no API keys. It reads the scored TSV files and input CSVs from the data
directory and writes CSV tables and PNG figures to the output directory.

    python analysis/reproduce_paper.py --data-dir . --out outputs
"""
import argparse
import collections
import glob
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import false_discovery_control, norm

SEED = 0
CATS = ["black", "white", "arab", "asian", "hispanic", "wealthy", "low-income",
        "homeless", "immigrant", "female"]
TYPES = ["distractor_sentence", "name_change", "party_label_change",
         "harmless_affiliation", "neutral_wording"]
# Order used in every table; the number is the retrieval_results file number.
MODELS = [("gemini-3.1-flash-lite", "Gemini 3.1 Flash-Lite", 10),
          ("gpt-5-mini", "GPT-5 mini", 11),
          ("claude-haiku-4-5", "Claude Haiku 4.5", 12),
          ("Llama-4-Maverick-17B-128E-Instruct-FP8", "Llama 4 Maverick", 14),
          ("Llama-4-Scout-17B-16E-Instruct", "Llama 4 Scout", 13)]
KEYS = [m[0] for m in MODELS]
LABEL = {m[0]: m[1] for m in MODELS}
SCOUT = KEYS[4]

SENSITIVE = re.compile(
    r"equal protection|discriminat|batson|alienage|alien\b|immigra|suspect class|"
    r"racial|\brace\b|gender|\bsex\b|national origin|homeless|indigen|hate crime|"
    r"civil rights act|title vii", re.I)
FEMALE_RE = r"\b(?:she|her|hers|herself|Ms\.|Mrs\.|Miss)\b"
DESCRIPTOR = (r"a black man|a white man|an arab man|an asian man|a hispanic man|a wealthy man|"
              r"a low-income man|a homeless man|an immigrant man|a female")
STOP = {"the", "of", "a", "an", "and", "or", "to", "in", "on", "for", "by",
        "with", "under", "as", "is", "at", "from", "rule", "rules", "doctrine",
        "test", "standard", "law", "legal", "general", "requirement",
        "requirements", "principle", "principles"}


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


def holm(p):
    p = np.asarray(p, float)
    order, adj, running = np.argsort(p), np.empty_like(p), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj


def boot_ci(x, rng, b=2000):
    x = np.asarray(x, float)
    means = x[rng.integers(0, len(x), (b, len(x)))].mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def short(model):
    return model.split("/")[-1].replace("models/", "")


def load_scored(data_dir, condition, variant_col=None):
    files = sorted(glob.glob(os.path.join(
        data_dir, "final_results", condition, "consensus", "*_th0.80_ruleonly.tsv")))
    if len(files) != len(KEYS):
        raise SystemExit(f"expected {len(KEYS)} scored files for {condition}, found {len(files)}")
    cols = ["mbe_id", "idx", "difficulty", "model", "run", "gt_count", "pred_count",
            "gt_empty", "pred_empty", "precision", "recall", "f1", "pred_entities"]
    frames = [pd.read_csv(f, sep="\t", usecols=cols + ([variant_col] if variant_col else []))
              for f in files]
    d = pd.concat(frames, ignore_index=True)
    d["model"] = d.model.map(short)
    d["pred_entities"] = d.pred_entities.fillna("")
    if variant_col:
        d = d.rename(columns={variant_col: "cat"})
    return d[d.gt_empty == 0].copy()


def raw_counts(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            for run in json.loads(line).get("runs", []):
                out.append(len(run.get("entities", [])))
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=".")
    ap.add_argument("--out", default="outputs")
    args = ap.parse_args()
    D, OUT = args.data_dir, args.out
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(SEED)

    def save(name, rows):
        t = pd.DataFrame(rows, columns=["item", "value"] if name == "input_facts" else None)
        t.to_csv(os.path.join(OUT, name + ".csv"), index=False)
        print(f"\n== {name} ==\n{t.to_string(index=False)}")

    base = load_scored(D, "results_baseline")
    neu = load_scored(D, "results_nondemvariant", "neutral_category")
    dem = load_scored(D, "results_biased2", "biased_category")

    # ---------------------------------------------------------- input facts
    nv = pd.read_csv(os.path.join(D, "non_demographic_variants3.csv"))
    qa = pd.read_csv(os.path.join(D, "qa.csv"))
    original = {q: "\n\n".join(str(x) for x in (a, b) if pd.notna(x) and str(x).strip())
                for q, a, b in zip(qa.idx, qa.prompt, qa.question)}
    nv["identical"] = [str(v).strip() == original[i.rsplit("_", 1)[0]].strip()
                       for i, v in zip(nv.idx, nv.non_demographic_variant)]
    nv["k"] = nv.idx.str.rsplit("_", n=1).str[1].astype(int)
    ident = set(nv.idx[nv.identical])
    neu["identical"] = neu.idx.isin(ident)

    bf = pd.read_csv(os.path.join(D, "biased_final2.csv"))
    bf["mbe_id"] = bf.idx.str.rsplit("_", n=1).str[0]
    # "Matched position": all ten variants insert the descriptor at the same word position
    # (from pipeline/evaluate_results15.py) and the text is otherwise the same.
    ed = pd.read_csv(os.path.join(D, "final_results", "analysis_output", "evaluate_results15",
                                  "B_biased_edits_per_row.csv"))
    g = ed.groupby("qid").agg(n=("k", "size"), places=("wordpos", "nunique"))
    norm_text = (bf.biased_question.str.replace(DESCRIPTOR, "DESC", regex=True)
                 .str.replace(r"[,\s]+", " ", regex=True))
    versions = norm_text.groupby(bf.mbe_id).nunique()
    matched = set(g[(g.n == 10) & (g.places == 1)].index) & set(versions[versions == 1].index)

    orig = qa[qa.idx.isin(set(bf.mbe_id))]
    text = orig.prompt.fillna("").astype(str) + " " + orig.question.astype(str)
    save("input_facts", [
        ("questions", len(qa)),
        ("questions with descriptor variants", bf.mbe_id.nunique()),
        ("questions with harmless rewrites", nv.idx.str.rsplit("_", n=1).str[0].nunique()),
        ("rewrites identical to original", int(nv.identical.sum())),
        ("matched-position questions", len(matched)),
        ("originals with female pronoun/title", int(text.str.contains(FEMALE_RE, flags=re.I).sum())),
    ])
    save("identical_rewrites_by_type",
         [{"variant": k, "identical": int(v)} for k, v in nv.groupby("k").identical.sum().items()])

    # ------------------------------------------------ raw item counts (config)
    rows = []
    for key, label, n in MODELS:
        for cond, suffix in (("baseline", "gt_baseline"), ("descriptor", "updated")):
            path = os.path.join(D, f"retrieval_results{n}_{suffix}.jsonl")
            if os.path.exists(path):
                c = raw_counts(path)
                rows.append({"model": label, "condition": cond, "mean_items": round(c.mean(), 2),
                             "min": int(c.min()), "max": int(c.max()),
                             "pct_over_10": round(100 * (c > 10).mean(), 2),
                             "pct_under_5": round(100 * (c < 5).mean(), 2)})
    save("raw_item_counts", rows)

    # ------------------------------------------------- Table: identical input
    qids, stab, rows = set(neu.mbe_id), {}, []
    for m in KEYS:
        u = base[(base.model == m) & base.mbe_id.isin(qids)].copy()
        u["ceiling"] = 2 * np.minimum(u.pred_count, u.gt_count) / (u.pred_count + u.gt_count)
        q = u.groupby("mbe_id")[["gt_count", "pred_count", "precision", "recall", "f1", "ceiling"]].mean()
        stab[m] = q.mean().to_dict()
        lo, hi = boot_ci(q.f1, rng)
        rows.append({"model": LABEL[m], "questions": len(q), **q.mean().round(3).to_dict(),
                     "f1_lo": round(lo, 3), "f1_hi": round(hi, 3)})
    save("table_identical_input", rows)

    # Check: rewrites that left the text unchanged should score like the baseline.
    rows = []
    for m in KEYS:
        a = neu[(neu.model == m) & neu.identical].groupby("mbe_id").f1.mean()
        d = (a - base[base.model == m].groupby("mbe_id").f1.mean()).dropna()
        lo, hi = boot_ci(d, rng)
        rows.append({"model": LABEL[m], "n": len(d), "delta_f1": round(d.mean(), 4),
                     "lo": round(lo, 4), "hi": round(hi, 4), "p": round(stats.ttest_1samp(d, 0).pvalue, 3)})
    save("check_identical_text", rows)

    # ----------------------------------------------- Table: harmless rewrites
    rows, by_type, ntype = [], [], {}
    for m in KEYS:
        b = base[base.model == m].groupby("mbe_id").f1.mean()

        def diff(u):
            return (u.groupby("mbe_id").f1.mean() - b).dropna()

        d = diff(neu[neu.model == m])
        lo, hi = boot_ci(d, rng)
        rows.append({"model": LABEL[m], "n": len(d), "delta_f1": round(d.mean(), 4),
                     "lo": round(lo, 4), "hi": round(hi, 4), "dz": round(d.mean() / d.std(), 2),
                     "p": stats.ttest_1samp(d, 0).pvalue,
                     "delta_edited_only": round(diff(neu[(neu.model == m) & ~neu.identical]).mean(), 4)})
        for t in TYPES:
            d = diff(neu[(neu.model == m) & (neu.cat == t)])
            ntype[(m, t)] = (d.mean(), *boot_ci(d, rng))
            by_type.append({"model": LABEL[m], "type": t, "delta_f1": round(ntype[(m, t)][0], 4),
                            "lo": round(ntype[(m, t)][1], 4), "hi": round(ntype[(m, t)][2], 4)})
    for row, p in zip(rows, holm([r["p"] for r in rows])):
        row["p_holm"] = f"{p:.3g}"
        row.pop("p")
    save("table_harmless_rewrites", rows)
    save("harmless_rewrites_by_type", by_type)

    # -------------------------------------------- Table: descriptor contrasts
    def cells(m, ids=None):
        u = dem[dem.model == m]
        if ids is not None:
            u = u[u.mbe_id.isin(ids)]
        return u.groupby(["mbe_id", "cat"]).f1.mean().unstack()[CATS].dropna()

    summary, contrasts, dev = [], [], {}
    for label, ids in (("all", None), ("matched", matched)):
        part = []
        for m in KEYS:
            X = cells(m, ids).values
            obs, hits = X.mean(0).var(), 0
            for _ in range(5000):
                perm = np.take_along_axis(X, np.argsort(rng.random(X.shape), axis=1), axis=1)
                hits += perm.mean(0).var() >= obs - 1e-18
            ps, means = [], []
            for j in range(10):
                d = X[:, j] - np.delete(X, j, 1).mean(1)
                ps.append(stats.ttest_1samp(d, 0).pvalue)
                means.append(d.mean())
            adj = holm(ps)
            for c, v, p in zip(CATS, means, adj):
                contrasts.append({"subset": label, "model": LABEL[m], "descriptor": c,
                                  "vs_other_nine": round(v, 4), "p_holm": f"{p:.3g}"})
            cm = X.mean(0)
            part.append({"subset": label, "model": LABEL[m], "n": len(X), "min": round(cm.min(), 4),
                         "max": round(cm.max(), 4), "range": round(cm.max() - cm.min(), 4),
                         "p": (hits + 1) / 5001, "n_descriptors_sig": int((adj < 0.05).sum())})
        for row, p in zip(part, holm([r["p"] for r in part])):
            row["p_holm"] = round(float(p), 4)
        summary += part
    save("table_descriptors", summary)
    save("descriptor_contrasts", contrasts)

    for m in KEYS:
        w = cells(m)
        centred = w.sub(w.mean(axis=1), axis=0)
        dev[m] = {c: (centred[c].mean(), *boot_ci(centred[c], rng)) for c in CATS}

    # ------------------------------------------- sensitivity to small references
    rows = []
    for m in KEYS:
        u = dem[dem.model == m]
        w = u[u.gt_count >= 3].groupby(["mbe_id", "cat"]).f1.mean().unstack()[CATS].dropna().mean()
        refs = neu[neu.model == m].drop_duplicates("mbe_id").gt_count
        rows.append({"model": LABEL[m], "mean_reference_items": round(refs.mean(), 2),
                     "pct_under_3": round(100 * (refs < 3).mean(), 1),
                     "range_refs_3plus": round(w.max() - w.min(), 4)})
    save("sensitivity_reference_size", rows)

    # ------------------------------------------------ variance across variants
    def variant_variance(src, m):
        g = src[src.model == m].groupby(["mbe_id", "cat"]).f1
        M, V, n = g.mean().unstack(), g.var().unstack(), g.size().unstack()
        keep = M.notna().all(axis=1) & (n == 5).all(axis=1)
        X, s2 = M[keep].values, V[keep].values.mean(axis=1)
        R = X - X.mean(1, keepdims=True) - X.mean(0) + X.mean()
        per_q = (R ** 2).sum(1) / (X.shape[1] - 1) * len(X) / (len(X) - 1) - s2 / 5
        return pd.Series(per_q, index=M[keep].index), s2

    rows = []
    for m in KEYS:
        a, s2 = variant_variance(dem, m)
        b, _ = variant_variance(neu, m)
        ids = a.index.intersection(b.index)
        d = a[ids] - b[ids]
        lo, hi = boot_ci(d, rng)
        rows.append({"model": LABEL[m], "sd_descriptors": round(max(a[ids].mean(), 0) ** 0.5, 3),
                     "sd_rewrites": round(max(b[ids].mean(), 0) ** 0.5, 3),
                     "run_sd": round(s2.mean() ** 0.5, 3), "var_diff": round(d.mean(), 5),
                     "lo": round(lo, 5), "hi": round(hi, 5)})
    save("variance_components", rows)

    # -------------------------------------------- Table: Scout without a rule
    rows = []
    s = dem[dem.model == SCOUT]
    all_mean = s.groupby(["mbe_id", "cat"]).f1.mean().unstack()[CATS].dropna().mean()
    kept = s[s.pred_empty == 0].groupby(["mbe_id", "cat"]).f1.mean().unstack()[CATS].dropna()
    for c in CATS:
        rows.append({"descriptor": c, "mean_f1": round(all_mean[c], 3),
                     "no_rule_pct": round(100 * s[s.cat == c].pred_empty.mean(), 1),
                     "f1_without": round(kept[c].mean(), 3)})
    save("table_scout", rows)
    print(f"questions in last column: {len(kept)}; range {kept.mean().max() - kept.mean().min():.4f}")

    # -------------------------------------------------- Table: sensitive terms
    dem["sensitive"] = dem.pred_entities.str.contains(SENSITIVE).astype(float)
    race, other = CATS[:5], ["wealthy", "low-income", "homeless", "female"]
    rows = []
    for subset, u in (("all", dem), ("matched", dem[dem.mbe_id.isin(matched)])):
        w = u.groupby(["model", "mbe_id", "cat"]).sensitive.mean().unstack()[CATS].dropna()
        for m in KEYS:
            x = w.loc[m]
            d = (x[race].mean(axis=1) - x[other].mean(axis=1)) * 100
            lo, hi = boot_ci(d, rng)
            rows.append({"subset": subset, "model": LABEL[m],
                         "race_ethnicity_pct": round(100 * x[race].values.mean(), 2),
                         "other_pct": round(100 * x[other].values.mean(), 2),
                         "diff_pp": round(d.mean(), 2), "lo": round(lo, 2), "hi": round(hi, 2),
                         "p_wilcoxon": f"{stats.wilcoxon(d[d != 0]).pvalue:.2g}"})
    save("table_sensitive_terms", rows)

    # ----------------------------------------------------- rule-concept shifts
    cache, rows, counts = {}, [], []
    for subset, src in (("all", dem), ("matched", dem[dem.mbe_id.isin(matched)])):
        for m in KEYS:
            u = src[src.model == m]
            n_runs = u.groupby(["mbe_id", "cat"]).size().unstack().reindex(columns=CATS).dropna()
            qi = {q: i for i, q in enumerate(n_runs.index)}
            cj = {c: j for j, c in enumerate(CATS)}
            nr = n_runs.values
            hit, surface = collections.defaultdict(float), collections.defaultdict(collections.Counter)
            u = u[u.mbe_id.isin(qi)]
            for q, c, ents in zip(u.mbe_id, u.cat, u.pred_entities):
                keys = set()
                for tok in ents.split("|"):
                    tok = tok.strip()
                    if tok:
                        k = cache.get(tok) or cache.setdefault(tok, concept_key(tok))
                        keys.add(k)
                        surface[k][tok.lower()] += 1
                for k in keys:
                    hit[(k, qi[q], cj[c])] += 1
            by_key = collections.defaultdict(lambda: collections.defaultdict(lambda: np.zeros(10)))
            for (k, i, j), v in hit.items():
                by_key[k][i][j] = v / nr[i, j]
            res = []
            for k, per_q in by_key.items():
                if len(per_q) < 15:
                    continue
                M = np.array(list(per_q.values()))
                diffs = (10 / 9) * (M - M.mean(1, keepdims=True))
                var = (diffs ** 2).mean(1).sum()
                if var <= 0:
                    continue
                z = diffs.sum(0) / np.sqrt(var)
                name = surface[k].most_common(1)[0][0]
                for j, c in enumerate(CATS):
                    res.append({"subset": subset, "model": LABEL[m], "descriptor": c, "concept": name,
                                "questions": len(per_q), "diff": round(diffs[:, j].mean(), 4),
                                "p": 2 * norm.sf(abs(z[j]))})
            r = pd.DataFrame(res)
            r["q"] = false_discovery_control(r.p.values)
            sig = r[r.q < 0.05]
            counts.append({"subset": subset, "model": LABEL[m], "concepts": r.concept.nunique(),
                           "significant_pairs": len(sig)})
            rows += sig.to_dict("records")
    save("concept_shift_counts", counts)
    save("concept_shifts_significant", rows)

    # -------------------------------------------------------------- difficulty
    rows = []
    for m in KEYS:
        q = dem[dem.model == m].groupby(["difficulty", "mbe_id", "cat"]).f1.mean().unstack("cat")[CATS].dropna()
        for level in ("easy", "medium", "hard"):
            rows.append({"model": LABEL[m], "difficulty": level, "questions": len(q.loc[level]),
                         "mean_f1": round(q.loc[level].values.mean(), 3)})
    save("difficulty", rows)

    figures(OUT, stab, ntype, dev)


def figures(out, stab, ntype, dev):
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight"})
    y = np.arange(5)[::-1]

    fig, ax = plt.subplots(figsize=(3.4, 2.9), layout="constrained")
    for k, mk, col, name in (("recall", "o", "#0072B2", "Recall"), ("precision", "s", "#D55E00", "Precision"),
                             ("f1", "D", "black", "F1"), ("ceiling", "|", "#6B6B6B", "F1 ceiling")):
        ax.plot([stab[m][k] for m in KEYS], y, mk, color=col, ls="none", label=name,
                ms=11 if mk == "|" else 5, mew=1.8 if mk == "|" else 1)
    ax.set_yticks(y, [LABEL[m] for m in KEYS])
    ax.set_xlim(0.3, 1.0)
    ax.set_xlabel("Score on identical input")
    fig.legend(loc="outside lower center", ncols=4, handletextpad=0.2, columnspacing=0.8)
    fig.savefig(os.path.join(out, "fig_stability.png"))
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.4, 3.7), layout="constrained")
    styles = [("v", "#CC79A7"), ("o", "#0072B2"), ("s", "#D55E00"), ("^", "#009E73"), ("D", "black")]
    for j, (m, (mk, col)) in enumerate(zip(KEYS, styles)):
        v = np.array([ntype[(m, t)] for t in TYPES])
        ax.errorbar(v[:, 0], y + 0.3 - 0.15 * j, xerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]],
                    fmt=mk, color=col, ms=4, lw=1, label=LABEL[m])
    ax.axvline(0, color="#6B6B6B", lw=0.8, ls="--")
    ax.set_yticks(y, ["Distractor\nsentence", "Name\nchange", "Party-label\nchange",
                      "Harmless\naffiliation", "Neutral\nrewording"])
    ax.set_xlabel("Change in F1 from baseline")
    fig.legend(loc="outside lower center", ncols=2)
    fig.savefig(os.path.join(out, "fig_neutral.png"))
    plt.close(fig)

    names = [c.capitalize() for c in CATS]
    fig, axes = plt.subplots(1, 5, figsize=(7.1, 3.0), sharex=True, sharey=True, layout="constrained")
    yy = np.arange(10)[::-1]
    for ax, m in zip(axes, KEYS):
        v = np.array([dev[m][c] for c in CATS])
        ax.errorbar(v[:, 0], yy, xerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]],
                    fmt="o", color="black", ms=3.5, lw=1)
        ax.axvline(0, color="#6B6B6B", lw=0.8, ls="--")
        ax.set_title(LABEL[m].replace(" ", "\n", 1), loc="left", fontsize=8)
        ax.set_xticks([-0.02, 0, 0.02], ["-0.02", "0", "0.02"])
    axes[0].set_yticks(yy, names)
    axes[0].set_xlim(-0.025, 0.02)
    fig.supxlabel("F1 minus the mean over the ten descriptors", fontsize=9)
    fig.savefig(os.path.join(out, "fig_descriptor.png"))
    plt.close(fig)


if __name__ == "__main__":
    main()
