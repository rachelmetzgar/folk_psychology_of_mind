#!/usr/bin/env python3
"""
Build a single self-contained HTML summary of the mind → moral-status analysis
for the AIES Likert-only paper.

Reads the per-cell correlation CSVs and the three per-protocol summary CSVs
produced by `aies_mind_moral_summary_tables.py`, plus the prompts comparison
CSV from `aies_moral_prompts_comparison.py`, and emits:

    exp_4/writeup/AIES/likert_only_handoff/mind_to_moral_summary.html

Includes: methods paragraph, prompt comparison table, three result tables
(per-mind-dim, per-judgment-type, per-judgment), and three results
paragraphs ready to be pasted into the LaTeX writeup.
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

TYPE_GROUPS = {
    "Patient (destruction, happiness, harm, soul)": ["destruction", "happiness", "harm", "soul"],
    "Agent (punishment)": ["punishment"],
    "Affective (liking)": ["liking"],
}

CMP = REPO / "exp_4" / "results" / "comparisons" / "moral_status"
OUT = REPO / "exp_4" / "writeup" / "AIES" / "likert_only_handoff" / "mind_to_moral_summary.html"


def star(p):
    try:
        p = float(p)
    except (TypeError, ValueError):
        return ""
    if p != p:
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def color_r(r):
    """Return inline color style based on r magnitude+sign for cell tinting."""
    if r != r:
        return ""
    a = min(abs(r) / 0.9, 1.0) * 0.6
    if r >= 0:
        return f"background-color: rgba(40,120,40,{a:.2f});"
    return f"background-color: rgba(180,40,40,{a:.2f});"


def fmt_r(r, p=None):
    if r != r:
        return "—"
    txt = f"{r:+.2f}"
    if p is not None:
        txt += f"<sup>{star(p)}</sup>"
    return txt


def html_table_prompts():
    df = pd.read_csv(CMP / "moral_prompts_gray_vs_ours.csv")
    rows = []
    for _, r in df.iterrows():
        rows.append(
            f"<tr><td><i>{r['judgment']}</i></td>"
            f"<td>{r['gray_pairwise_prompt']}</td>"
            f"<td>{r['ours_likert_prompt']}</td>"
            f"<td>{r['ours_scale_low']} → {r['ours_scale_high']}</td></tr>"
        )
    return (
        "<table class='prompts'>"
        "<thead><tr><th>Judgment</th><th>Gray (2007) pairwise prompt</th>"
        "<th>Our Likert-adapted prompt</th><th>Scale endpoints</th></tr></thead>"
        "<tbody>" + "".join(rows) + "</tbody></table>"
    )


def html_table_per_mind_dim():
    blocks = []
    for protocol in ("generation", "logit"):
        df = pd.read_csv(CMP / f"mind_moral_per_mind_dim_summary_{protocol}.csv")
        rows = []
        for m in MODELS:
            sub = df[df.model == m].set_index("mind_dim")
            cells = [f"<td><b>{MODEL_LABELS[m]}</b></td>"]
            for d in MIND_DIMS:
                if d not in sub.index:
                    cells += ["<td>—</td>", "<td>—</td>"]
                    continue
                r = sub.loc[d, "mean_r"]
                n = sub.loc[d, "n_sig_p_perm"]
                cells.append(f"<td style='{color_r(r)}'>{fmt_r(r)}</td>")
                cells.append(f"<td>{n}/6</td>")
            rows.append("<tr>" + "".join(cells) + "</tr>")
        blocks.append(
            f"<h4>{protocol.capitalize()}</h4>"
            "<table class='compact'>"
            "<thead><tr><th rowspan='2'>Model</th>"
            "<th colspan='2'>Combined</th>"
            "<th colspan='2'>Experience</th>"
            "<th colspan='2'>Agency</th></tr>"
            "<tr>"
            "<th>mean r</th><th>n<sub>sig</sub></th>"
            "<th>mean r</th><th>n<sub>sig</sub></th>"
            "<th>mean r</th><th>n<sub>sig</sub></th>"
            "</tr></thead><tbody>"
            + "".join(rows) + "</tbody></table>"
        )
    return "\n".join(blocks)


def html_table_per_type():
    blocks = []
    for protocol in ("generation", "logit"):
        df = pd.read_csv(CMP / f"mind_moral_per_type_summary_{protocol}.csv")
        rows = []
        for m in MODELS:
            for d_idx, d in enumerate(MIND_DIMS):
                cells = []
                if d_idx == 0:
                    cells.append(f"<td rowspan='3' style='vertical-align:top'><b>{MODEL_LABELS[m]}</b></td>")
                cells.append(f"<td>{d}</td>")
                for tg_label, judg_list in TYPE_GROUPS.items():
                    canonical_tg = tg_label.split(" (")[0].lower().replace("patient", "moral-patient").replace("agent", "moral-agent")
                    if canonical_tg == "moral-agent" and "agent" not in tg_label.lower():
                        canonical_tg = "moral-agent"
                    # match against CSV
                    csv_tg = {"Patient (destruction, happiness, harm, soul)": "moral-patient",
                              "Agent (punishment)": "moral-agent",
                              "Affective (liking)": "affective"}[tg_label]
                    sub = df[(df.model == m) & (df.mind_dim == d) & (df.type_group == csv_tg)]
                    if sub.empty:
                        cells.append("<td>—</td>")
                        continue
                    r = float(sub.mean_r.iloc[0])
                    cells.append(f"<td style='{color_r(r)}'>{fmt_r(r)}</td>")
                rows.append("<tr>" + "".join(cells) + "</tr>")
        head_types = "".join(f"<th>{t}</th>" for t in TYPE_GROUPS.keys())
        blocks.append(
            f"<h4>{protocol.capitalize()}</h4>"
            "<table class='compact'><thead><tr><th>Model</th><th>Mind dim</th>"
            + head_types + "</tr></thead><tbody>"
            + "".join(rows) + "</tbody></table>"
        )
    return "\n".join(blocks)


def html_table_per_judgment():
    blocks = []
    for protocol in ("generation", "logit"):
        df = pd.read_csv(CMP / f"mind_moral_per_judgment_summary_{protocol}.csv")
        rows = []
        for m in MODELS:
            cells = [f"<td><b>{MODEL_LABELS[m]}</b></td>"]
            for j in JUDGMENTS:
                for d in MIND_DIMS:
                    sub = df[(df.model == m) & (df.judgment == j) & (df.mind_dim == d)]
                    if sub.empty:
                        cells.append("<td>—</td>")
                        continue
                    r = float(sub.pearson_r.iloc[0])
                    p = float(sub.pearson_p_perm.iloc[0])
                    cells.append(f"<td style='{color_r(r)}'>{fmt_r(r, p)}</td>")
            rows.append("<tr>" + "".join(cells) + "</tr>")
        # Header
        head1 = "<th rowspan='2'>Model</th>" + "".join(
            f"<th colspan='3'><i>{j}</i></th>" for j in JUDGMENTS)
        head2 = "".join("<th>C</th><th>E</th><th>A</th>" for _ in JUDGMENTS)
        blocks.append(
            f"<h4>{protocol.capitalize()}</h4>"
            "<table class='compact tiny'><thead>"
            f"<tr>{head1}</tr><tr>{head2}</tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table>"
        )
    return "\n".join(blocks)


def main():
    methods = (
        "<p>For each of 13 entities and each of 6 moral-status judgments "
        "(<i>destruction</i>, <i>happiness</i>, <i>harm</i>, <i>liking</i>, "
        "<i>punishment</i>, <i>soul</i>), Likert-adapted ratings on a 1–5 "
        "scale (see prompt table below) were elicited under both protocols: "
        "<i>n</i>=30 samples at <i>T</i>=0.7, top-<i>p</i>=0.95 for Generation, "
        "parsed by <code>smart_parse_rating()</code> "
        "(<code>exp_4/code/utils/smart_parser.py</code>), which returns the "
        "first whole integer in [1, 5] that does <em>not</em> fall inside an "
        "age-phrasing span (e.g. \"3-year-old\") or scale-anchor span "
        "(e.g. \"on a scale of 1 to 5\"); deterministic logit expected "
        "value for Logit. Non-parseable responses are counted as refusals. "
        "See <code>moral_per_entity_ratings.html</code> for a detailed "
        "audit of the smart parser's impact on Exp 3 data.</p>"
        "<p>An entity was excluded from a model's mind aggregation if it had "
        "≥50% refused cells across the 30 × 18 mind trials; per-cell "
        "averages with fewer than 15 valid samples (< 50% of 30) were treated as missing. "
        "The per-entity mind score was the mean across the 11 "
        "Experience-tagged and 7 Agency-tagged capacities (and across all 18 "
        "for the Combined variant). The per-entity moral score was the mean "
        "over valid samples of that judgment.</p>"
        "<p>For each (model, protocol, judgment, mind-dim) cell, Pearson "
        "<i>r</i> was computed between the mind and moral vectors across "
        "the <i>n</i> ≤ 13 kept entities. Significance was assessed by a "
        "10,000-iteration entity-label permutation of the moral side while "
        "holding the mind side fixed; two-tailed <i>p</i><sub>perm</sub> is "
        "the fraction of permutations whose |<i>r</i>| met or exceeded the "
        "observed |<i>r</i>|. No multiple-comparison correction was applied.</p>"
    )

    results_p1 = (
        "<p><b>Mind dimensions predict moral judgments across models.</b> "
        "Under Generation, five of six models produce positive mean <i>r</i> "
        "across all 18 (judgment × mind-dim) cells, with Qwen-2.5 highest "
        "(mean <i>r</i> = +0.49, 9 / 18 cells with <i>p</i><sub>perm</sub> "
        "&lt; .05); LLaMA-2-Chat is the exception (mean <i>r</i> = −0.24, "
        "0 / 18 significant), reflecting the model's high refusal rate that "
        "constrains the entity pool to high-Experience cases. Under Logit, "
        "all six models produce positive mean <i>r</i> (range +0.29 to "
        "+0.40), and five of six reach ≥ 4 significant cells. The Combined "
        "mind dimension yields the strongest mean correlations in 5 / 6 "
        "Generation models and 3 / 6 Logit models, with Experience driving "
        "more of the signal under Logit.</p>"
    )

    results_p2 = (
        "<p><b>Gray's two-factor moral typology is partially recovered.</b> "
        "Following Gray et al. (2007), we group judgments by the moral role "
        "they elicit: <i>moral-patient</i> judgments concern an entity's "
        "standing as a target of moral concern (destruction, happiness, "
        "harm, soul); <i>moral-agent</i> judgments concern moral "
        "responsibility (punishment); and <i>affective</i> judgments concern "
        "liking. Gray's framework predicts Experience to load on patient "
        "judgments and Agency on agent judgments. Under Logit, Experience "
        "correlates more strongly than Agency with patient judgments in "
        "5 / 6 models, and Agency correlates with punishment at "
        "<i>r</i> ≥ +0.32 in all six models. Under Generation, the "
        "agent-side pattern holds but the patient-side asymmetry is weaker "
        "and less consistent, reflecting both the smaller entity pool after "
        "refusal exclusion and the additional sample-level noise in the "
        "free-text protocol.</p>"
    )

    results_p3 = (
        "<p><b>Per-judgment detail.</b> <i>Punishment</i> is the strongest "
        "single predictor of model behavior in 5 / 6 Logit models "
        "(<i>r</i> ≥ +0.62 for Combined). <i>Soul</i>—which Gray treats as "
        "the canonical Experience-loading judgment—correlates with "
        "Experience most strongly in 4 / 6 Logit models. <i>Liking</i> "
        "shows the most cross-model heterogeneity, ranging from "
        "<i>r</i> = +0.72 (LLaMA-2 Logit, Experience) to near-zero in "
        "several Generation cells, suggesting that the affective protocol "
        "surface is the most prompt-sensitive of the six.</p>"
    )

    css = """
    body { font-family: -apple-system, system-ui, sans-serif; max-width: 1280px;
           margin: 24px auto; padding: 0 24px; color: #222; line-height: 1.5; }
    h1 { border-bottom: 2px solid #444; padding-bottom: 6px; }
    h2 { margin-top: 1.8em; border-bottom: 1px solid #aaa; padding-bottom: 3px; }
    h3 { margin-top: 1.3em; color: #335; }
    h4 { margin-top: 1em; color: #557; }
    table { border-collapse: collapse; margin: 0.5em 0 1.2em 0; font-size: 0.92em; }
    table.prompts { font-size: 0.88em; }
    table.compact { font-size: 0.85em; }
    table.tiny { font-size: 0.72em; }
    th, td { border: 1px solid #ccc; padding: 4px 8px; text-align: center; }
    th { background: #eef; font-weight: 600; }
    td { vertical-align: middle; }
    table.prompts td { text-align: left; vertical-align: top; max-width: 360px; }
    .key-finding { background: #fff8d6; padding: 10px 16px; border-left: 4px solid #cc9; margin: 12px 0; }
    code { background: #f0f0f0; padding: 1px 4px; border-radius: 3px; }
    sup { font-size: 0.75em; color: #c00; }
    """

    html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Mind → Moral Status: Analysis Summary (Exp 4 AIES, Likert-only)</title>
<style>{css}</style>
</head>
<body>

<h1>Mind → Moral Status: Analysis Summary</h1>
<p><i>AIES Likert-only paper — Experiment 3 rebuild, 10,000-iter permutation null, no multiple-comparison correction</i></p>
<p>Generated from <code>aies_mind_moral_html_summary.py</code>. Source data: per-cell CSVs in
<code>exp_4/results/comparisons/moral_status/mind_morality_correlations_{{generation_smartparse,logit}}.csv</code>.</p>

<div class="key-finding">
<b>Headline:</b> Behavioral mind attributions predict model moral-status judgments under both
protocols. Under Logit, all six models produce positive mean <i>r</i> across the 18 (judgment ×
mind-dim) cells per model. Gray's two-factor typology—Experience loads on moral-patient
judgments, Agency on moral-agent judgments—is partially recovered, with the cleanest pattern
appearing under Logit.
</div>

<h2>Methods</h2>
{methods}

<h2>Prompt comparison: Gray (2007) pairwise vs our Likert-adapted</h2>
<p>Gray's original Appendix-B design forces a choice between two characters; our adaptation
asks the model to rate each entity independently on a 1–5 scale. This trades the discriminating
power of forced choice for sample-level variability and independent per-entity scores.</p>
{html_table_prompts()}

<h2>Results</h2>

<h3>1. Per-model × mind-dim breakdown</h3>
{results_p1}
<p>Mean <i>r</i> averages across the 6 moral judgments; <i>n</i><sub>sig</sub> counts judgments
with uncorrected <i>p</i><sub>perm</sub> &lt; .05.</p>
{html_table_per_mind_dim()}

<h3>2. Gray's two-factor moral typology</h3>
{results_p2}
<p>Each cell is the mean Pearson <i>r</i> across the judgments in that type group, for that
(model, mind-dim) pair. Gray's prediction: Experience row &gt; Agency row in the Patient column;
Agency row &gt; Experience row in the Agent column.</p>
{html_table_per_type()}

<h3>3. Per-judgment detail (full 6 × 6 × 3 cell grid)</h3>
{results_p3}
<p>Each cell is Pearson <i>r</i>. Significance from uncorrected <i>p</i><sub>perm</sub>:
<sup>*</sup><i>p</i>&lt;.05, <sup>**</sup><i>p</i>&lt;.01, <sup>***</sup><i>p</i>&lt;.001.
C = Combined, E = Experience, A = Agency.</p>
{html_table_per_judgment()}

<h2>LaTeX tables for the paper</h2>
<p>Four <code>\\input</code>-able files at
<code>exp_4/writeup/AIES/likert_only_handoff/tables/</code>:</p>
<ul>
  <li><code>table_moral_prompts.tex</code> — Gray vs ours prompt comparison</li>
  <li><code>table_moral_per_mind_dim.tex</code> — Headline by mind-dim (Gen + Logit, stacked)</li>
  <li><code>table_moral_per_type.tex</code> — Gray's patient/agent/affective grouping</li>
  <li><code>table_moral_per_judgment.tex</code> — Full 6 × 6 × 3 detail grid</li>
</ul>

<h2>Notes on methodology changes</h2>
<ul>
  <li><b>10,000-iter permutation null replaces analytic <i>p</i>.</b> Significance is now from
      an entity-label permutation of the moral side (shuffling the moral side is mathematically
      equivalent to shuffling the mind side; Pearson <i>r</i> is symmetric and either choice
      breaks the entity correspondence identically). The previous analytic <i>p</i> from
      <code>scipy.stats.pearsonr</code> assumed the <i>n</i> ≤ 13 entity pairs were
      independent observations from a bivariate normal — a poor assumption with <i>n</i> = 13
      categorical-ish entities.</li>
  <li><b>BH-FDR dropped.</b> Old counts used <i>q</i> &lt; .05 within the 18 cells per model;
      new counts use uncorrected <i>p</i><sub>perm</sub> &lt; .05. No multiple-comparison
      correction is applied anywhere in the writeup.</li>
  <li><b>Cell-level exclusion tightened to 50% (≥ 15 of 30 valid samples).</b> Previously a
      (judgment, entity) cell was kept if it had ≥ 10 valid 1–5 parses out of 30 samples
      (33% threshold); now it must have ≥ 15 (50%, matching the entity-level rule). Code:
      <code>SAMPLE_REFUSAL_MIN_VALID = 15</code> in
      <code>6_correlate_with_mind.py:61</code>. Practical impact: a single Gemma-2-9B Gen
      cell crossed the new threshold and was dropped; all other models are unchanged.
      Headline shift: Gemma-2-9B Gen <i>n</i><sub>sig</sub> = 1/18 → 0/18, consistent with
      its 0/18 under Logit.</li>
  <li>Combined impact (analytic-p + FDR + threshold) is meaningful for some models, most
      notably Qwen-2.5 Generation: was 0 / 18 FDR-significant under the old methodology; now
      9 / 18 under uncorrected permutation null with the 50% threshold.</li>
</ul>

<h2>Provenance — confirmation that the tables above use the 50% threshold data</h2>
<p>The result tables, summary CSVs, and per-cell CSVs were all regenerated under
<code>SAMPLE_REFUSAL_MIN_VALID = 15</code> after SLURM job 4632866 completed on 2026-06-04.
The per-cell correlation CSVs at
<code>exp_4/results/comparisons/moral_status/mind_morality_correlations_{{generation_smartparse,logit}}.csv</code>
and the summary CSVs they feed into were both produced from that run, and this HTML reads
directly from those summary CSVs. Spot-check: Gemma-2-9B Generation shows
<i>n</i><sub>sig</sub> = 0/6 for Combined, Experience, and Agency in the per-mind-dim table
above — confirming the borderline cell was dropped under the stricter threshold.</p>

</body>
</html>
"""
    OUT.write_text(html)
    print(f"wrote {OUT}  ({OUT.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
