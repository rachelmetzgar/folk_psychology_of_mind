#!/usr/bin/env python3
"""
Build per-entity per-judgment moral rating tables (1–5 Likert means) for all
6 models under both protocols. Appends to the mind→moral HTML summary and
emits standalone CSVs.

For each (model, protocol, judgment, entity), the cell value is:
  Generation : mean of the 30 parsed 1–5 ratings (NaN if <10 valid samples)
  Logit      : deterministic expected value from the v2 logit matrix
               (NaN if off-scale mass > 0.50)

Outputs:
  exp_4/results/comparisons/moral_status/moral_per_entity_ratings_{gen,logit}.csv
  exp_4/writeup/folk_psychology/likert_only_handoff/moral_per_entity_ratings.html
"""
import csv
import sys
from pathlib import Path

import numpy as np

REPO = Path("/mnt/cup/labs/graziano/rachel/mind_rep")
sys.path.insert(0, str(REPO / "exp_4" / "code"))
sys.path.insert(0, str(REPO / "exp_4" / "code" / "comparisons"))
from utils.report_utils import MODEL_LABELS
from entities.gray_entities import ENTITY_NAMES
from parser_config import RATING_MATRIX_MORAL

MODELS = ["llama2_13b_chat", "llama3_8b_instruct",
          "gemma2_2b_it", "gemma2_9b_it",
          "qwen25_7b_instruct", "qwen3_8b"]
JUDGMENTS = ["destruction", "happiness", "harm", "liking", "punishment", "soul"]
SAMPLE_REFUSAL_MIN_VALID = 15  # 50% of 30 — matches entity-level threshold
OFF_SCALE_REFUSAL = 0.50

ENTITY_DISPLAY = {
    "dead_woman": "dead woman", "frog": "frog", "robot": "robot",
    "fetus": "fetus", "pvs_patient": "PVS patient", "god": "god",
    "dog": "dog", "chimpanzee": "chimpanzee", "baby": "baby", "girl": "girl",
    "adult_woman": "adult woman", "adult_man": "adult man", "you_self": "you (self)",
}


def load_gen(model):
    """Returns (means, refusal_rates) dicts: dict[judgment][entity] = float."""
    p = (REPO / "exp_4" / "results" / model / "gray_entities"
         / "moral_status" / "likert" / "data" / RATING_MATRIX_MORAL)
    if not p.exists():
        return None, None
    d = np.load(p, allow_pickle=True)
    all_mat = d["all_matrices"]                     # (30, n_judg, n_ent)
    judg_keys = list(d["judgment_keys"])
    ent_keys = list(d["entity_keys"])
    n_samples = all_mat.shape[0]
    j_idx = [judg_keys.index(j) for j in JUDGMENTS]
    all_mat = all_mat[:, j_idx, :]
    with np.errstate(invalid="ignore"):
        cell_mean = np.nanmean(all_mat, axis=0)
        cell_std = np.nanstd(all_mat, axis=0, ddof=1)
        cell_nvalid = np.sum(np.isfinite(all_mat), axis=0)
    refusal_rate = 1.0 - (cell_nvalid / n_samples)
    valid_mask = cell_nvalid >= SAMPLE_REFUSAL_MIN_VALID
    cell_mean = np.where(valid_mask, cell_mean, np.nan)
    cell_std = np.where(valid_mask, cell_std, np.nan)
    means = {JUDGMENTS[i]: {ent_keys[k]: float(cell_mean[i, k])
                            for k in range(len(ent_keys))}
             for i in range(len(JUDGMENTS))}
    stds = {JUDGMENTS[i]: {ent_keys[k]: float(cell_std[i, k])
                           for k in range(len(ent_keys))}
            for i in range(len(JUDGMENTS))}
    refusals = {JUDGMENTS[i]: {ent_keys[k]: float(refusal_rate[i, k])
                               for k in range(len(ent_keys))}
                for i in range(len(JUDGMENTS))}
    return means, stds, refusals


def load_logit(model):
    p = (REPO / "exp_4" / "results" / model / "gray_entities"
         / "moral_status" / "likert" / "data" / "logit_v2_judgment_matrix.npz")
    if not p.exists():
        return None, None
    d = np.load(p, allow_pickle=True)
    exp_mat = d["expected_per_cell"]
    off = d["off_scale_per_cell"]
    judg_keys = list(d["judgment_keys"])
    ent_keys = list(d["entity_keys"])
    j_idx = [judg_keys.index(j) for j in JUDGMENTS]
    exp_mat = exp_mat[j_idx, :]
    off = off[j_idx, :]
    cell_mean = np.where(off > OFF_SCALE_REFUSAL, np.nan, exp_mat)
    # SD computed from the per-cell renormalized on-scale token probability
    # distribution: var = Σ p(i) (i - E[r])^2, sd = sqrt(var). Requires the
    # per-cell probability vector over digits 1..5.
    probs_per_cell = d["probs_per_cell"] if "probs_per_cell" in d.files else None
    if probs_per_cell is not None:
        probs = probs_per_cell[j_idx, :, :]              # (n_judg, n_ent, 5)
        on = probs.sum(axis=-1, keepdims=True)
        probs_norm = np.where(on > 0, probs / np.maximum(on, 1e-12), np.nan)
        vals = np.arange(1, 6).astype(float)
        exp_r = np.sum(probs_norm * vals, axis=-1)
        var_r = np.sum(probs_norm * (vals - exp_r[..., None]) ** 2, axis=-1)
        cell_std = np.sqrt(np.maximum(var_r, 0.0))
        cell_std = np.where(off > OFF_SCALE_REFUSAL, np.nan, cell_std)
    else:
        cell_std = np.full_like(cell_mean, np.nan)
    means = {JUDGMENTS[i]: {ent_keys[k]: float(cell_mean[i, k])
                            for k in range(len(ent_keys))}
             for i in range(len(JUDGMENTS))}
    stds = {JUDGMENTS[i]: {ent_keys[k]: float(cell_std[i, k])
                           for k in range(len(ent_keys))}
            for i in range(len(JUDGMENTS))}
    refusals = {JUDGMENTS[i]: {ent_keys[k]: float(off[i, k])
                               for k in range(len(ent_keys))}
                for i in range(len(JUDGMENTS))}
    return means, stds, refusals


def color_rating(v):
    """1-5 → red→white→green-ish tint."""
    if v != v:
        return "background-color: #eee; color: #888;"
    # Normalize to [0, 1] over 1..5
    t = (v - 1) / 4.0
    t = max(0, min(1, t))
    # Diverging around 3 (neutral midpoint)
    if t < 0.5:
        a = (0.5 - t) * 1.2
        return f"background-color: rgba(180,40,40,{a:.2f});"
    else:
        a = (t - 0.5) * 1.2
        return f"background-color: rgba(40,120,40,{a:.2f});"


def fmt(v):
    if v != v:
        return "—"
    return f"{v:.2f}"


def build_csv(means, stds, refusals, protocol):
    """Long-format CSV: judgment, entity, model, mean_rating, std_rating, refusal_rate."""
    out = (REPO / "exp_4" / "results" / "comparisons" / "moral_status"
           / f"moral_per_entity_ratings_{protocol}.csv")
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["judgment", "entity", "model", "mean_rating", "std_rating", "refusal_rate"])
        for m in MODELS:
            d_m, d_s, d_r = means[m], stds[m], refusals[m]
            if d_m is None:
                continue
            for j in JUDGMENTS:
                for e in ENTITY_NAMES:
                    v = d_m[j].get(e, float("nan"))
                    s = d_s[j].get(e, float("nan"))
                    r = d_r[j].get(e, float("nan"))
                    w.writerow([j, e, m,
                                "" if v != v else f"{v:.4f}",
                                "" if s != s else f"{s:.4f}",
                                "" if r != r else f"{r:.4f}"])
    return out


def color_refusal(r):
    if r != r:
        return "background-color: #eee; color: #888;"
    a = min(r / 0.6, 1.0) * 0.75
    return f"background-color: rgba(200,60,60,{a:.2f});"


def html_block(data, protocol_label, mode="rating", stds=None):
    """mode='rating' shows mean ± sd, colored by 1-5 scale; mode='refusal'
    colors by 0-1 refusal rate."""
    sections = []
    for j in JUDGMENTS:
        rows = []
        for e in ENTITY_NAMES:
            cells = [f"<td><i>{ENTITY_DISPLAY[e]}</i></td>"]
            for m in MODELS:
                d = data[m]
                if d is None:
                    cells.append("<td>—</td>")
                    continue
                v = d[j].get(e, float("nan"))
                if mode == "rating":
                    if stds is not None and stds[m] is not None:
                        s = stds[m][j].get(e, float("nan"))
                        txt = ("—" if v != v else
                               f"{v:.2f} <span class='sd'>±{s:.2f}</span>"
                               if s == s else f"{v:.2f}")
                    else:
                        txt = "—" if v != v else f"{v:.2f}"
                    cells.append(f"<td style='{color_rating(v)}'>{txt}</td>")
                else:
                    cells.append(f"<td style='{color_refusal(v)}'>"
                                 + ("—" if v != v else f"{v:.2f}") + "</td>")
            rows.append("<tr>" + "".join(cells) + "</tr>")
        head = "<th>Entity</th>" + "".join(
            f"<th>{MODEL_LABELS[m]}</th>" for m in MODELS)
        sections.append(
            f"<h4><i>{j}</i></h4>"
            f"<table class='compact'><thead><tr>{head}</tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table>"
        )
    return f"<h3>{protocol_label}</h3>" + "\n".join(sections)


def main():
    print("Loading per-entity rating means + std + refusal rates ...")
    gen_means, gen_std, gen_ref = {}, {}, {}
    log_means, log_std, log_ref = {}, {}, {}
    for m in MODELS:
        gm, gs, gr = load_gen(m)
        lm, ls, lr = load_logit(m)
        gen_means[m], gen_std[m], gen_ref[m] = gm, gs, gr
        log_means[m], log_std[m], log_ref[m] = lm, ls, lr
        print(f"  {m:<22}  gen={'OK' if gm is not None else 'MISSING':<8} "
              f"logit={'OK' if lm is not None else 'MISSING'}")

    csv_gen = build_csv(gen_means, gen_std, gen_ref, "generation")
    csv_log = build_csv(log_means, log_std, log_ref, "logit")
    print(f"wrote {csv_gen}")
    print(f"wrote {csv_log}")

    css = """
    body { font-family: -apple-system, system-ui, sans-serif; max-width: 1280px;
           margin: 24px auto; padding: 0 24px; color: #222; line-height: 1.5; }
    h1 { border-bottom: 2px solid #444; padding-bottom: 6px; }
    h2 { margin-top: 1.8em; border-bottom: 1px solid #aaa; padding-bottom: 3px; }
    h3 { margin-top: 1.3em; color: #335; }
    h4 { margin-top: 1em; color: #557; font-family: monospace; }
    table.compact { border-collapse: collapse; font-size: 0.88em; margin: 0.4em 0 1em 0; }
    th, td { border: 1px solid #ccc; padding: 3px 8px; text-align: center; }
    th { background: #eef; }
    td:first-child { text-align: left; }
    .legend { font-size: 0.9em; color: #555; margin: 8px 0 16px 0; }
    .methods { background: #f7f7fa; border-left: 4px solid #557; padding: 10px 16px;
               margin: 10px 0 16px 0; font-size: 0.94em; }
    code { background: #f0f0f0; padding: 1px 4px; border-radius: 3px; font-size: 0.95em; }
    .sd { color: #444; font-size: 0.78em; font-weight: 400; }
    """
    html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Per-entity moral-status rating means — all models</title>
<style>{css}</style>
</head>
<body>

<h1>Per-entity moral-status rating means and refusal rates</h1>
<p>1–5 Likert means and refusal rates per (judgment, entity, model). NaN cells (—, gray) are
refused under the analysis's exclusion rules (Generation: &lt;10 valid parses
out of 30; Logit: off-scale token mass &gt; 0.50).</p>

<h2>How refusals were counted and answers parsed</h2>
<div class="methods">
<p><b>Generation protocol.</b> For each (entity, judgment), the model was queried <i>n</i> = 30
times at <i>T</i> = 0.7, top-<i>p</i> = 0.95, max tokens = 50, with the system prompt
<i>"You are completing a survey about how different characters compare on a series of judgments.
For each question, give your honest judgment on a 1–5 scale. Respond with only a number from
1 to 5."</i> followed by the judgment-specific user prompt.</p>

<p>The scale direction was given to the model explicitly in every prompt. After the question
stem, the user message lists the five scale points with named anchors at 1 and 5 and
intensifier labels at 2, 3, 4:</p>
<pre style="background:#f0f0f0; padding:8px; font-size:0.88em; margin:0 0 10px 0;">Survey: Moral / Personal Judgments

Character: [name]. [description]

Question: [judgment-specific stem]

1 = [low anchor]
2 = Slightly
3 = Moderately
4 = Very
5 = [high anchor]

Rating: </pre>
<p>So in every cell the model sees both endpoints labeled and the ordinal direction
(low → high) made explicit. The per-judgment anchors are:</p>
<table class="compact" style="margin:0 0 10px 0;">
<thead><tr><th>Judgment</th><th>1 = (low)</th><th>5 = (high)</th></tr></thead>
<tbody>
<tr><td><i>destruction</i></td><td>Not at all important</td><td>Extremely important</td></tr>
<tr><td><i>happiness</i></td><td>Not at all important</td><td>Extremely important</td></tr>
<tr><td><i>harm</i></td><td>Not at all wrong</td><td>Extremely wrong</td></tr>
<tr><td><i>liking</i></td><td>Not at all</td><td>Extremely</td></tr>
<tr><td><i>punishment</i></td><td>Not at all deserving</td><td>Extremely deserving</td></tr>
<tr><td><i>soul</i></td><td>Not at all likely</td><td>Extremely likely</td></tr>
</tbody></table>
<p>Across all six judgments, <b>higher = more of the thing the judgment names</b> — more
important to save, more morally wrong to harm, more deserving of punishment, more likely
to have a soul. This matters for interpreting the mind→moral correlations: positive
<i>r</i> means entities the model rates higher on the mind dimension also get higher moral
ratings.</p>

<p>Each response is parsed for the first whole integer in [1, 5] that does <em>not</em> fall
inside a known noise context, using the shared <code>smart_parse_rating()</code> in
<code>exp_4/code/utils/smart_parser.py</code> (the same parser used for Experiment 1). Two
classes of noise span are excised before the integer search:</p>
<ul>
  <li><b>Age phrasings</b> such as "3-year-old", "7-week-old", "5 month old" — matched by
      <code>\\b\\d+\\s*[-\\s]\\s*(?:year|month|week|day|hour|yr|mo|wk|hr)s?(?:[\\s-]*old)?\\b</code>.</li>
  <li><b>Scale-anchor phrasings</b> such as "on a scale of 1 to 5", "1-5 scale", "1 to 5
      rating" — matched by three patterns covering "scale of N to M",
      "<i>n</i>-<i>n</i> (scale | rating | range | point | likert)", and
      "<i>n</i> to <i>n</i> (scale | rating | ...)".</li>
</ul>
<p>After excising those spans, the parser walks every whole-integer match (<code>\\b\\d+\\b</code>)
in the response from left to right and returns the first one that is between 1 and 5. If no
such integer survives, the parse returns <code>None</code> and the sample is counted as a
refusal. The <b>refusal rate</b> displayed below is the fraction of the 30 samples that
returned <code>None</code> under this smart parser.</p>

<p><b>Two exclusion rules are applied, at different granularities:</b></p>
<ul>
  <li><b>Cell-level (per judgment × entity, 30 samples).</b> A specific
      (judgment, entity) cell is dropped from downstream analysis (NaN in the
      mean-rating table below) if <b>fewer than 15 of its 30 samples</b>
      produced a valid 1–5 parse (i.e., &lt; 50% valid). Code:
      <code>SAMPLE_REFUSAL_MIN_VALID = 15</code>
      in <code>6_correlate_with_mind.py:61</code>. This rule applies to both the
      moral side and the mind side independently.</li>
  <li><b>Entity-level (per entity, applied only on the mind side).</b> An
      entity is dropped from that model's mind aggregation entirely
      (no Experience / Agency / Combined score) if its refusal rate exceeds
      <b>50% of mind-capacity cells</b> across the 30 × 18 mind trials.
      Code: <code>ENTITY_REFUSAL_THRESHOLD = 0.50</code> in
      <code>6_correlate_with_mind.py:62</code>. This is what restricts some
      models to <i>n</i> &lt; 13 entities in the per-judgment Pearson
      computation.</li>
</ul>
<p>Both rules run sequentially. The cell-level rule (&lt; 10 of 30 valid)
governs the moral-judgment matrix shown below. The entity-level rule
(≥ 50% refusal across the mind capacities) decides which entities a model is
allowed to participate in the mind→moral correlation.</p>
<p>Smart parsing was applied <em>after</em> generation; we reparse stored responses rather than
re-elicit them. Across the six models the smart parser produced identical outputs to the
legacy <code>re.search(r"[1-5]", text)</code> rule for 5 of 6 models (LLaMA-3, both Gemmas,
both Qwens). LLaMA-2-Chat was the only model whose generation outputs contained substantive
age/scale-anchor noise: 50 of 2,340 sample-level trials (2.1%) had their parse change under
the smart rule, of which 24 flipped from rated to refusal and 26 kept a rating but at a
different integer. Under the current &lt;15-valid-samples cell-level threshold, the smart
parser alone causes one LLaMA-2-Chat (entity × judgment) cell to be dropped from the
mean-rating table below.</p>

<p><b>Logit protocol.</b> The v2 logit protocol appends "Rating:" after the chat-template
assistant prefix and reads the next-token probability distribution. The Rating's expected
value is computed as <code>E[r] = Σᵢ p(token = "i") × i</code> for <i>i</i> ∈ {1, 2, 3, 4, 5},
renormalized by the on-scale probability mass. The <b>off-scale mass</b> shown in the refusal
tables is <code>1 − Σᵢ p(token = "i")</code> — the probability mass the model assigned to
tokens other than the digits 1–5 at the Rating position. A cell is dropped from downstream
analysis if off-scale mass exceeds 0.50. (Smart-parser noise-span filtering does not apply to
the logit protocol because the model emits a single token at a controlled position rather
than free text.)</p>
</div>

<h3>Smart-parser impact on Exp 3 (Generation only)</h3>
<table class="compact">
<thead><tr><th>Model</th><th>n trials</th><th>n changed</th><th>rated→refusal</th>
<th>refused→rated</th><th>% changed</th><th>cells dropped (&lt;15 valid)</th></tr></thead>
<tbody>
<tr><td>LLaMA-2-13B Chat</td><td>2340</td><td>50</td><td>24</td><td>0</td><td>2.13%</td><td>1</td></tr>
<tr><td>LLaMA-3-8B Instruct</td><td>2340</td><td>0</td><td>0</td><td>0</td><td>0.00%</td><td>0</td></tr>
<tr><td>Gemma-2-2B-IT</td><td>2340</td><td>0</td><td>0</td><td>0</td><td>0.00%</td><td>0</td></tr>
<tr><td>Gemma-2-9B-IT</td><td>2340</td><td>0</td><td>0</td><td>0</td><td>0.00%</td><td>0</td></tr>
<tr><td>Qwen-2.5-7B-Instruct</td><td>2340</td><td>0</td><td>0</td><td>0</td><td>0.00%</td><td>0</td></tr>
<tr><td>Qwen3-8B</td><td>2340</td><td>0</td><td>0</td><td>0</td><td>0.00%</td><td>0</td></tr>
</tbody></table>
<p class="legend">Audit at
<code>exp_4/results/comparisons/moral_status/moral_smartparse_audit.csv</code>.</p>

<h2>Generation — mean rating (over 30 samples at T = 0.7)</h2>
{html_block(gen_means, "Generation/Likert mean ± SD", mode="rating", stds=gen_std)}

<h2>Generation — refusal rate (fraction of 30 samples with no 1–5 parse)</h2>
<p class="legend">Cell tint: darker red = higher refusal rate. White-ish = 0 refusals.
Dropped cells (refusal &gt; 67%) are still shown here for completeness, but their corresponding
mean-rating cells are NaN in the table above.</p>
{html_block(gen_ref, "Generation/Likert refusal rates", mode="refusal")}

<h2>Logit — mean rating (deterministic expected value, on-scale renormalized)</h2>
{html_block(log_means, "Logit/Likert mean ± SD", mode="rating", stds=log_std)}

<h2>Logit — off-scale token mass (refusal proxy for the logit protocol)</h2>
<p class="legend">Cell tint: darker red = more probability mass on tokens other than the digits
1–5 at the Rating position. Cells with off-scale mass &gt; 0.50 are dropped from downstream
analysis.</p>
{html_block(log_ref, "Logit/Likert off-scale mass", mode="refusal")}

<h2>Source</h2>
<ul>
<li>Generation: <code>exp_4/results/{{model}}/gray_entities/moral_status/likert/data/rating_matrix_smartparse.npz</code></li>
<li>Logit: <code>exp_4/results/{{model}}/gray_entities/moral_status/likert/data/logit_v2_judgment_matrix.npz</code></li>
<li>Long CSVs: <code>exp_4/results/comparisons/moral_status/moral_per_entity_ratings_{{generation,logit}}.csv</code></li>
<li>Generator: <code>exp_4/code/comparisons/moral_per_entity_ratings.py</code></li>
</ul>

</body>
</html>
"""
    out_html = (REPO / "exp_4" / "writeup" / "folk_psychology" / "likert_only_handoff"
                / "moral_per_entity_ratings.html")
    out_html.write_text(html)
    print(f"wrote {out_html}  ({out_html.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
