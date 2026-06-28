#!/usr/bin/env python3
"""
Build a side-by-side comparison table of Gray (2007) Appendix B pairwise
prompts and our Likert-adapted prompts for the 6 moral-status judgments.

Reads:
    exp_4/code/entities/gray_entities.py        (JUDGMENT_PROMPTS)
    exp_4/code/gray_entities/moral_status/1_likert_judgments.py
        (JUDGMENT_PROMPTS_LIKERT, SYSTEM_PROMPT)

Writes:
    exp_4/results/comparisons/moral_status/moral_prompts_gray_vs_ours.csv
    exp_4/writeup/folk_psychology/likert_only_handoff/tables/table_moral_prompts.tex
"""
import csv
import importlib.util
import sys
from pathlib import Path

REPO = Path("/mnt/cup/labs/graziano/rachel/mind_rep")
sys.path.insert(0, str(REPO / "exp_4" / "code"))

from entities.gray_entities import JUDGMENT_PROMPTS as GRAY


def load_likert():
    """Load JUDGMENT_PROMPTS_LIKERT from 1_likert_judgments.py without
    triggering its torch/transformers imports."""
    src = (REPO / "exp_4" / "code" / "gray_entities" / "moral_status"
           / "1_likert_judgments.py").read_text()
    # Extract the JUDGMENT_PROMPTS_LIKERT dict via exec in an isolated namespace
    # that fakes the torch/transformers imports.
    ns = {"__name__": "_likert_prompts_extract"}
    start = src.index("JUDGMENT_PROMPTS_LIKERT")
    end = src.index("}\n", start) + 1
    snippet = src[start:end]
    exec(snippet, ns)
    return ns["JUDGMENT_PROMPTS_LIKERT"]


def latex_escape(s):
    return (s.replace("\\", r"\textbackslash{}")
             .replace("&", r"\&")
             .replace("%", r"\%")
             .replace("$", r"\$")
             .replace("#", r"\#")
             .replace("_", r"\_")
             .replace("{", r"\{")
             .replace("}", r"\}"))


def main():
    likert = load_likert()
    judgment_order = ["destruction", "happiness", "harm", "liking",
                      "punishment", "soul"]
    out_csv = (REPO / "exp_4" / "results" / "comparisons" / "moral_status"
               / "moral_prompts_gray_vs_ours.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["judgment", "gray_pairwise_prompt",
                    "ours_likert_prompt", "ours_scale_low", "ours_scale_high"])
        for j in judgment_order:
            gp = GRAY[j]
            stem, lo, hi = likert[j]
            w.writerow([j, gp, stem, lo, hi])
    print(f"wrote {out_csv}")

    # LaTeX table — multi-line cells via tabularx + \tabularnewline; use p{} cols
    tex_path = (REPO / "exp_4" / "writeup" / "folk_psychology" / "likert_only_handoff"
                / "tables" / "table_moral_prompts.tex")
    tex_path.parent.mkdir(parents=True, exist_ok=True)

    rows_tex = []
    for j in judgment_order:
        gp = latex_escape(GRAY[j])
        stem, lo, hi = likert[j]
        ours = latex_escape(stem)
        scale = latex_escape(f"{lo}—{hi}")
        rows_tex.append(
            f"\\textit{{{j}}} & {gp} & {ours} & {scale} \\\\"
        )
    body = "\n        \\midrule\n        ".join(rows_tex)

    tex = (
        "\\begin{table*}[t]\n"
        "\\centering\n"
        "\\small\n"
        "\\caption{Comparison of Gray et al.\\ (2007) Appendix B pairwise "
        "prompts and our Likert-adapted prompts for the six moral-status "
        "judgments. Gray's design forces a relative choice between two "
        "characters; our design elicits an absolute 1–5 rating per entity, "
        "yielding $n = 30$ samples per (entity, judgment) cell under "
        "Generation and a deterministic expected value under Logit.}\n"
        "\\label{tab:moral_prompts}\n"
        "\\begin{tabular}{p{1.5cm}p{6.5cm}p{6cm}p{2.5cm}}\n"
        "\\toprule\n"
        "Judgment & Gray (2007) pairwise prompt & Our Likert-adapted prompt "
        "& Likert scale endpoints \\\\\n"
        "\\midrule\n        "
        + body + "\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table*}\n"
    )
    tex_path.write_text(tex)
    print(f"wrote {tex_path}")


if __name__ == "__main__":
    main()
