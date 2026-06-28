#!/usr/bin/env python3
"""
Build three summary tables of mind → moral-status correlations for this
writeup, reading the two per-protocol correlation CSVs produced by
`gray_entities/moral_status/6_correlate_with_mind.py`.

Tables (one of each per protocol; six CSVs total, three .tex files for the paper):

  1. Per-model × mind-dim breakdown   (table_moral_per_mind_dim.tex)
     Rows: 6 models × 3 mind-dims. Cols: mean r over 6 judgments,
     n_sig (p_perm<.05, max 6) — Generation + Logit side by side.

  2. Per-model × per-judgment matrix  (table_moral_per_judgment.tex)
     A 6-row × (6 judgments × 3 mind-dims) cell table. Each cell shows
     Pearson r with significance stars from uncorrected p_perm.

  3. Per-model × per-judgment-type    (table_moral_per_type.tex)
     Aggregates 6 judgments into 3 type groups (moral-patient {destruction,
     happiness, harm, soul}; moral-agent {punishment}; affective {liking}).
     Reports mean r per (model, mind-dim, type) — Generation + Logit.

All tables drop FDR/q-value columns per user direction; only uncorrected
permutation p drives stars.

Inputs:
  exp_4/results/comparisons/moral_status/mind_morality_correlations_generation_smartparse.csv
  exp_4/results/comparisons/moral_status/mind_morality_correlations_logit.csv

Outputs:
  exp_4/results/comparisons/moral_status/
      mind_moral_per_mind_dim_summary_{generation,logit}.csv
      mind_moral_per_judgment_summary_{generation,logit}.csv
      mind_moral_per_type_summary_{generation,logit}.csv
  exp_4/writeup/folk_psychology/likert_only_handoff/tables/
      table_moral_per_mind_dim.tex
      table_moral_per_judgment.tex
      table_moral_per_type.tex
"""
import sys
from pathlib import Path

import pandas as pd

REPO = Path("/mnt/cup/labs/graziano/rachel/mind_rep")
sys.path.insert(0, str(REPO / "exp_4" / "code"))
from utils.report_utils import MODEL_LABELS

MODELS = ["llama2_13b_chat", "llama3_8b_instruct",
          "gemma2_2b_it", "gemma2_9b_it",
          "qwen25_7b_instruct", "qwen3_8b"]
MIND_DIMS = ["Combined", "Experience", "Agency"]
JUDGMENTS = ["destruction", "happiness", "harm", "liking", "punishment", "soul"]

# Gray-typology grouping. User can revise here without touching the rest.
TYPE_GROUPS = {
    "moral-patient": ["destruction", "happiness", "harm", "soul"],
    "moral-agent":   ["punishment"],
    "affective":     ["liking"],
}

CSV_IN = {
    "generation": REPO / "exp_4" / "results" / "comparisons" / "moral_status"
                  / "mind_morality_correlations_generation_smartparse.csv",
    "logit":      REPO / "exp_4" / "results" / "comparisons" / "moral_status"
                  / "mind_morality_correlations_logit.csv",
}

CSV_OUT_DIR = REPO / "exp_4" / "results" / "comparisons" / "moral_status"
TEX_OUT_DIR = REPO / "exp_4" / "writeup" / "folk_psychology" / "likert_only_handoff" / "tables"
TEX_OUT_DIR.mkdir(parents=True, exist_ok=True)


def star(p):
    try:
        p = float(p)
    except (TypeError, ValueError):
        return ""
    if p != p:  # NaN
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def per_mind_dim(df):
    """Per (model, mind_dim): mean r over 6 judgments, n_sig (p_perm<.05)."""
    rows = []
    for m in MODELS:
        for d in MIND_DIMS:
            sub = df[(df.model == m) & (df.mind_dim == d)]
            rows.append({
                "model": m,
                "mind_dim": d,
                "mean_r": sub.pearson_r.mean(),
                "n_sig_p_perm": int((sub.pearson_p_perm < 0.05).sum()),
                "n_cells": len(sub),
            })
    return pd.DataFrame(rows)


def per_judgment(df):
    """Per (model, judgment, mind_dim): single r and p_perm."""
    rows = []
    for m in MODELS:
        for j in JUDGMENTS:
            for d in MIND_DIMS:
                sub = df[(df.model == m) & (df.judgment == j) & (df.mind_dim == d)]
                if sub.empty:
                    continue
                r = sub.pearson_r.iloc[0]
                p = sub.pearson_p_perm.iloc[0]
                rows.append({
                    "model": m, "judgment": j, "mind_dim": d,
                    "pearson_r": r, "pearson_p_perm": p,
                    "n_valid": int(sub.n_valid.iloc[0]),
                })
    return pd.DataFrame(rows)


def per_type(df):
    """Per (model, mind_dim, type_group): mean r."""
    rows = []
    for m in MODELS:
        for d in MIND_DIMS:
            for tg, judg_list in TYPE_GROUPS.items():
                sub = df[(df.model == m) & (df.mind_dim == d)
                         & (df.judgment.isin(judg_list))]
                rows.append({
                    "model": m, "mind_dim": d, "type_group": tg,
                    "mean_r": sub.pearson_r.mean(),
                    "n_judgments": len(sub),
                })
    return pd.DataFrame(rows)


# --- LaTeX builders ---------------------------------------------------------
def latex_per_mind_dim(gen_summary, logit_summary):
    """Two stacked sub-tables: (a) generation, (b) logit. Each is 6 models × 3
    mind-dims with mean_r, n_sig."""
    def block(summary, title):
        lines = [
            "\\begin{subtable}{\\linewidth}",
            "\\centering",
            f"\\caption*{{({title})}}",
            "\\small",
            "\\begin{tabular}{lccc ccc}",
            "\\toprule",
            " & \\multicolumn{3}{c}{Mean $r$} & \\multicolumn{3}{c}{$n_\\mathrm{sig}\\,(p<.05)$} \\\\",
            "\\cmidrule(lr){2-4} \\cmidrule(lr){5-7}",
            "Model & Comb. & Exp. & Agency & Comb. & Exp. & Agency \\\\",
            "\\midrule",
        ]
        for m in MODELS:
            d_rows = {r["mind_dim"]: r for _, r in
                      summary[summary.model == m].iterrows()}
            mc = d_rows["Combined"]; me = d_rows["Experience"]; ma = d_rows["Agency"]
            lines.append(
                f"{MODEL_LABELS[m]} & "
                f"${mc['mean_r']:+.2f}$ & ${me['mean_r']:+.2f}$ & ${ma['mean_r']:+.2f}$ & "
                f"{mc['n_sig_p_perm']}/6 & {me['n_sig_p_perm']}/6 & {ma['n_sig_p_perm']}/6 \\\\"
            )
        lines += ["\\bottomrule", "\\end{tabular}", "\\end{subtable}"]
        return "\n".join(lines)

    return (
        "\\begin{table}[t]\n"
        "\\centering\n"
        "\\caption{Mind to moral-status correlations broken out by mind "
        "dimension. Mean $r$ is the per-(model, mind-dim) average of the six "
        "Pearson $r$ values, one per moral judgment. "
        "$n_\\mathrm{sig}$ counts judgments with uncorrected $p_\\mathrm{perm}<.05$ "
        "(10{,}000 entity-label permutations; no multiple-comparison correction).}\n"
        "\\label{tab:moral_per_mind_dim}\n"
        + block(gen_summary, "Generation") + "\n\\vspace{1ex}\n"
        + block(logit_summary, "Logit") + "\n"
        "\\end{table}\n"
    )


def latex_per_judgment(gen_pj, logit_pj):
    """6-model rows × 6 judgments, each judgment showing C/E/A as three numbers
    in one cell with significance stars. Built as a wide tabular per protocol;
    two stacked sub-tables again."""
    def block(pj, title):
        lines = [
            "\\begin{subtable}{\\linewidth}",
            "\\centering",
            f"\\caption*{{({title})}}",
            "\\footnotesize",
            "\\setlength{\\tabcolsep}{3pt}",
            "\\begin{tabular}{l" + "c" * (len(JUDGMENTS) * 3) + "}",
            "\\toprule",
        ]
        # 2-level header
        head1 = "Model"
        for j in JUDGMENTS:
            head1 += " & \\multicolumn{3}{c}{\\textit{" + j + "}}"
        lines.append(head1 + " \\\\")
        cmid = ""
        for i, _ in enumerate(JUDGMENTS):
            col_lo = 2 + 3 * i
            col_hi = col_lo + 2
            cmid += f"\\cmidrule(lr){{{col_lo}-{col_hi}}}"
        lines.append(cmid)
        head2 = ""
        for _ in JUDGMENTS:
            head2 += " & C & E & A"
        lines.append(head2 + " \\\\")
        lines.append("\\midrule")
        for m in MODELS:
            cells = [MODEL_LABELS[m]]
            for j in JUDGMENTS:
                for d in MIND_DIMS:
                    sub = pj[(pj.model == m) & (pj.judgment == j) & (pj.mind_dim == d)]
                    if sub.empty:
                        cells.append("--")
                        continue
                    r = float(sub.pearson_r.iloc[0])
                    p = float(sub.pearson_p_perm.iloc[0])
                    s = star(p)
                    cells.append(f"${r:+.2f}^{{{s}}}$" if s else f"${r:+.2f}$")
            lines.append(" & ".join(cells) + " \\\\")
        lines += ["\\bottomrule", "\\end{tabular}", "\\end{subtable}"]
        return "\n".join(lines)

    return (
        "\\begin{table*}[t]\n"
        "\\centering\n"
        "\\caption{Mind to moral-status correlations per judgment and per "
        "mind dimension. Each cell is a Pearson $r$ over $n \\leq 13$ kept "
        "entities. C = Combined, E = Experience, A = Agency. "
        "Stars: $^{*}p<.05$, $^{**}p<.01$, $^{***}p<.001$ from 10{,}000-iter "
        "entity-label permutation null on the moral-judgment vector; no "
        "multiple-comparison correction applied.}\n"
        "\\label{tab:moral_per_judgment}\n"
        + block(gen_pj, "Generation") + "\n\\vspace{1ex}\n"
        + block(logit_pj, "Logit") + "\n"
        "\\end{table*}\n"
    )


def latex_per_type(gen_pt, logit_pt):
    """Per-type aggregation: mean r within each type group per (model, mind-dim)."""
    type_order = ["moral-patient", "moral-agent", "affective"]
    type_label = {"moral-patient": "Patient", "moral-agent": "Agent",
                  "affective": "Affective"}

    def block(pt, title):
        lines = [
            "\\begin{subtable}{\\linewidth}",
            "\\centering",
            f"\\caption*{{({title})}}",
            "\\small",
            "\\begin{tabular}{ll" + "c" * len(type_order) + "}",
            "\\toprule",
            "Model & Mind dim & " + " & ".join(type_label[t] for t in type_order) + " \\\\",
            "\\midrule",
        ]
        for m in MODELS:
            for d_idx, d in enumerate(MIND_DIMS):
                prefix = MODEL_LABELS[m] if d_idx == 0 else ""
                cells = [prefix, d]
                for tg in type_order:
                    sub = pt[(pt.model == m) & (pt.mind_dim == d)
                             & (pt.type_group == tg)]
                    if sub.empty:
                        cells.append("--")
                    else:
                        cells.append(f"${float(sub.mean_r.iloc[0]):+.2f}$")
                lines.append(" & ".join(cells) + " \\\\")
            lines.append("\\midrule")
        lines[-1] = "\\bottomrule"
        lines += ["\\end{tabular}", "\\end{subtable}"]
        return "\n".join(lines)

    return (
        "\\begin{table}[t]\n"
        "\\centering\n"
        "\\caption{Mind to moral-status correlations aggregated by Gray "
        "judgment type. Patient = \\{destruction, happiness, harm, soul\\}; "
        "Agent = \\{punishment\\}; Affective = \\{liking\\}. Each cell is the "
        "mean Pearson $r$ across the judgments in that group. Gray's two-factor "
        "framework predicts Experience to load on patient judgments and Agency "
        "on agent judgments.}\n"
        "\\label{tab:moral_per_type}\n"
        + block(gen_pt, "Generation") + "\n\\vspace{1ex}\n"
        + block(logit_pt, "Logit") + "\n"
        "\\end{table}\n"
    )


# --- Main -------------------------------------------------------------------
def main():
    dfs = {p: pd.read_csv(CSV_IN[p]) for p in CSV_IN}

    pmd = {p: per_mind_dim(dfs[p]) for p in dfs}
    pj  = {p: per_judgment(dfs[p]) for p in dfs}
    pt  = {p: per_type(dfs[p]) for p in dfs}

    for p in dfs:
        pmd[p].to_csv(CSV_OUT_DIR / f"mind_moral_per_mind_dim_summary_{p}.csv", index=False)
        pj[p].to_csv(CSV_OUT_DIR / f"mind_moral_per_judgment_summary_{p}.csv", index=False)
        pt[p].to_csv(CSV_OUT_DIR / f"mind_moral_per_type_summary_{p}.csv", index=False)

    (TEX_OUT_DIR / "table_moral_per_mind_dim.tex").write_text(
        latex_per_mind_dim(pmd["generation"], pmd["logit"]))
    (TEX_OUT_DIR / "table_moral_per_judgment.tex").write_text(
        latex_per_judgment(pj["generation"], pj["logit"]))
    (TEX_OUT_DIR / "table_moral_per_type.tex").write_text(
        latex_per_type(pt["generation"], pt["logit"]))

    print("CSV summaries:")
    for p in dfs:
        for kind in ("per_mind_dim", "per_judgment", "per_type"):
            print(f"  {CSV_OUT_DIR / f'mind_moral_{kind}_summary_{p}.csv'}")
    print("LaTeX tables:")
    for fname in ("table_moral_per_mind_dim.tex",
                  "table_moral_per_judgment.tex",
                  "table_moral_per_type.tex"):
        print(f"  {TEX_OUT_DIR / fname}")

    # Print headline mind-dim summary to stdout for quick scan
    print("\n=== Per-model × mind-dim mean r (uncorrected p_perm<.05 sig count) ===")
    for protocol in ("generation", "logit"):
        print(f"\n[{protocol}]")
        for m in MODELS:
            row = pmd[protocol][pmd[protocol].model == m].set_index("mind_dim")
            print(f"  {MODEL_LABELS[m]:<22}  "
                  f"C: r={row.loc['Combined','mean_r']:+.2f} n_sig={row.loc['Combined','n_sig_p_perm']}/6  "
                  f"E: r={row.loc['Experience','mean_r']:+.2f} n_sig={row.loc['Experience','n_sig_p_perm']}/6  "
                  f"A: r={row.loc['Agency','mean_r']:+.2f} n_sig={row.loc['Agency','n_sig_p_perm']}/6")


if __name__ == "__main__":
    main()
