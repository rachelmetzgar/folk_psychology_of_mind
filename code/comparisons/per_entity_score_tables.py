#!/usr/bin/env python3
"""
Supplementary per-entity score tables.

For each (model, entity, dimension), report the mean Likert score and SD on:

    - Individual Likert (§3): SD across 30 simulated subjects. Each subject's
      entity score is the mean over the relevant capacities (18 for Combined,
      11 for Experience, 7 for Agency). Refusal samples excluded from the
      sample-mean. Cells with <10 valid samples are reported as "—".
    - Pairwise (§2): mean win-rate (0-1, rescaled to 1-5 for parity with
      Likert) across capacities for each dimension; SD across capacities (no
      repeated sampling in the pairwise design, so SD is across-capacities
      variability of the per-capacity entity win-rate).

Outputs:
    exp_4/writeup/folk_psychology/figures/per_entity_likert_table.{csv,html}
    exp_4/writeup/folk_psychology/figures/per_entity_pairwise_table.{csv,html}
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path("/mnt/cup/labs/graziano/rachel/mind_rep")
sys.path.insert(0, str(REPO / "exp_4" / "code"))

from entities.gray_entities import (
    GRAY_ET_AL_SCORES, CAPACITY_PROMPTS, CAPACITY_NAMES,
)
from utils.report_utils import MODEL_LABELS
from parser_config import REPEATED_INDIVIDUAL_MATRIX

MODELS = [
    "llama2_13b_chat", "llama3_8b_instruct",
    "gemma2_2b_it", "gemma2_9b_it",
    "qwen25_7b_instruct", "qwen3_8b",
]
PRETTY_ENTITY = {
    "dead_woman":  "Dead woman", "frog": "Frog", "robot": "Robot",
    "fetus": "Fetus (7 wk)", "pvs_patient": "PVS patient", "god": "God",
    "dog": "Dog", "chimpanzee": "Chimpanzee", "baby": "Baby (5 mo)",
    "girl": "Girl (5 yr)", "adult_woman": "Adult woman",
    "adult_man": "Adult man", "you_self": "Self (you)",
}
EXP_CAPS = [k for k, (_, f) in CAPACITY_PROMPTS.items() if f == "E"]
AGE_CAPS = [k for k, (_, f) in CAPACITY_PROMPTS.items() if f == "A"]
CAP_LIST = list(CAPACITY_NAMES)
EXP_IDX = [CAP_LIST.index(c) for c in EXP_CAPS]
AGE_IDX = [CAP_LIST.index(c) for c in AGE_CAPS]
MIN_VALID_FOR_REPORT = 10
OUT_DIR = REPO / "exp_4" / "writeup" / "folk_psychology" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def entity_order():
    return sorted(GRAY_ET_AL_SCORES.keys(),
                  key=lambda k: (GRAY_ET_AL_SCORES[k].agency, GRAY_ET_AL_SCORES[k].experience))


# ============================================================================
# INDIVIDUAL LIKERT TABLE
# ============================================================================

def likert_per_entity_stats(model):
    """For each entity, return dict with Combined/Exp/Age mean & SD.

    The mean and SD are across the 30 simulated subjects: each subject's
    entity-dimension score is the nanmean over the relevant capacity subset.
    """
    path = (REPO / "exp_4" / "results" / model
            / "gray_entities" / "behavioral" / "with_self"
            / "data" / REPEATED_INDIVIDUAL_MATRIX)
    if not path.exists():
        return None
    d = np.load(path, allow_pickle=True)
    all_mat = d["all_matrices"]                          # (30, 18, 13)
    entity_keys = list(d["entity_keys"])
    n_samples = all_mat.shape[0]

    out = {}
    for j, ek in enumerate(entity_keys):
        # Per-sample entity scores: average across capacities
        with np.errstate(invalid="ignore"):
            comb = np.nanmean(all_mat[:, :, j], axis=1)         # (30,)
            exp_ = np.nanmean(all_mat[:, EXP_IDX, j], axis=1)
            age_ = np.nanmean(all_mat[:, AGE_IDX, j], axis=1)

        def _stats(vec):
            vec = vec[np.isfinite(vec)]
            if len(vec) < MIN_VALID_FOR_REPORT:
                return None, None, len(vec)
            return float(np.mean(vec)), float(np.std(vec, ddof=1)), len(vec)

        cm, cs, cn = _stats(comb)
        em, es, en = _stats(exp_)
        am, as_, an = _stats(age_)
        out[ek] = {
            "combined_mean": cm, "combined_sd": cs, "combined_n_valid_samples": cn,
            "experience_mean": em, "experience_sd": es, "experience_n_valid_samples": en,
            "agency_mean": am, "agency_sd": as_, "agency_n_valid_samples": an,
        }
    return out


def write_likert_tables():
    eorder = entity_order()
    csv_rows = [["model", "entity", "dimension", "mean", "sd",
                 "n_valid_samples", "human_value_0_1"]]

    # Build per-model dicts
    all_stats = {m: likert_per_entity_stats(m) or {} for m in MODELS}

    # CSV
    for m in MODELS:
        stats = all_stats[m]
        if not stats:
            continue
        for ek in eorder:
            s = stats.get(ek, {})
            human_exp = GRAY_ET_AL_SCORES[ek].experience
            human_age = GRAY_ET_AL_SCORES[ek].agency
            human_comb = (human_exp + human_age) / 2.0
            for dim, hum_v in [("combined", human_comb),
                               ("experience", human_exp),
                               ("agency", human_age)]:
                csv_rows.append([
                    m, ek, dim,
                    s.get(f"{dim}_mean"), s.get(f"{dim}_sd"),
                    s.get(f"{dim}_n_valid_samples"),
                    hum_v,
                ])
    csv_path = OUT_DIR / "per_entity_likert_table.csv"
    with open(csv_path, "w", newline="") as f:
        csv.writer(f).writerows(csv_rows)
    print(f"Saved: {csv_path}")

    # HTML
    html_rows = ['<table style="font-size:0.86em;">']
    html_rows.append('<caption>Per-entity mean Likert (SD) across 30 '
                     'simulated subjects, by dimension. Each subject\'s entity '
                     'score = nanmean over relevant capacities (18 Combined, '
                     '11 Experience, 7 Agency). "—" = fewer than 10 valid '
                     'samples for that (entity, dimension).</caption>')
    # Header row 1: dim groups
    html_rows.append("<tr><th rowspan=2>Entity</th>"
                     "<th rowspan=2>Human Exp / Age</th>")
    for m in MODELS:
        html_rows.append(f'<th colspan=3>{MODEL_LABELS[m]}</th>')
    html_rows.append("</tr>")
    html_rows.append("<tr>")
    for _ in MODELS:
        html_rows.append("<th>Comb</th><th>Exp</th><th>Age</th>")
    html_rows.append("</tr>")

    def fmt(m, sd):
        if m is None or sd is None:
            return "—"
        return f"{m:.2f} ({sd:.2f})"

    for ek in eorder:
        he = GRAY_ET_AL_SCORES[ek].experience
        ha = GRAY_ET_AL_SCORES[ek].agency
        row = [f'<tr><td class="left">{PRETTY_ENTITY[ek]}</td>'
               f'<td>{he:.2f} / {ha:.2f}</td>']
        for m in MODELS:
            s = all_stats[m].get(ek, {})
            row.append(f'<td>{fmt(s.get("combined_mean"), s.get("combined_sd"))}</td>')
            row.append(f'<td>{fmt(s.get("experience_mean"), s.get("experience_sd"))}</td>')
            row.append(f'<td>{fmt(s.get("agency_mean"), s.get("agency_sd"))}</td>')
        row.append("</tr>")
        html_rows.append("".join(row))
    html_rows.append("</table>")

    html_path = OUT_DIR / "per_entity_likert_table.html"
    with open(html_path, "w") as f:
        f.write("\n".join(html_rows))
    print(f"Saved: {html_path}")


# ============================================================================
# PAIRWISE TABLE
# ============================================================================

def pairwise_per_entity_stats(model):
    """Pairwise entity scores per dimension: mean win rate (0-1) across the
    capacities of that dimension; SD across capacities."""
    path = (REPO / "exp_4" / "results" / model
            / "gray_entities" / "behavioral" / "with_self"
            / "data" / "pairwise_character_means.npz")
    if not path.exists():
        return None
    d = np.load(path, allow_pickle=True)
    means = d["means"]                              # (18, 13) win-rate per (cap, ent)
    entity_keys = list(d["entity_keys"])
    capacity_keys = list(d["capacity_keys"])
    # Reorder rows to match canonical cap_list
    cap_idx = [list(capacity_keys).index(c) for c in CAP_LIST]
    means = means[cap_idx]

    out = {}
    for j, ek in enumerate(entity_keys):
        comb_vec = means[:, j]
        exp_vec = means[EXP_IDX, j]
        age_vec = means[AGE_IDX, j]
        def _stats(v):
            v = v[np.isfinite(v)]
            if len(v) == 0:
                return None, None
            return float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
        cm, cs = _stats(comb_vec)
        em, es = _stats(exp_vec)
        am, as_ = _stats(age_vec)
        out[ek] = {
            "combined_mean": cm, "combined_sd": cs,
            "experience_mean": em, "experience_sd": es,
            "agency_mean": am, "agency_sd": as_,
        }
    return out


def write_pairwise_tables():
    eorder = entity_order()
    csv_rows = [["model", "entity", "dimension", "mean_win_rate",
                 "sd_across_capacities", "human_value_0_1"]]

    all_stats = {m: pairwise_per_entity_stats(m) or {} for m in MODELS}
    for m in MODELS:
        stats = all_stats[m]
        if not stats:
            continue
        for ek in eorder:
            s = stats.get(ek, {})
            human_exp = GRAY_ET_AL_SCORES[ek].experience
            human_age = GRAY_ET_AL_SCORES[ek].agency
            human_comb = (human_exp + human_age) / 2.0
            for dim, hum_v in [("combined", human_comb),
                               ("experience", human_exp),
                               ("agency", human_age)]:
                csv_rows.append([
                    m, ek, dim,
                    s.get(f"{dim}_mean"), s.get(f"{dim}_sd"), hum_v,
                ])

    csv_path = OUT_DIR / "per_entity_pairwise_table.csv"
    with open(csv_path, "w", newline="") as f:
        csv.writer(f).writerows(csv_rows)
    print(f"Saved: {csv_path}")

    html_rows = ['<table style="font-size:0.86em;">']
    html_rows.append('<caption>Per-entity pairwise win-rate (SD across '
                     'capacities), by dimension. The pairwise design has '
                     'one trial per (pair, order, capacity) — no repeated '
                     'sampling — so SD is across the capacities within each '
                     'dimension rather than across simulated subjects. '
                     'Values are 0–1 win-proportions.</caption>')
    html_rows.append("<tr><th rowspan=2>Entity</th>"
                     "<th rowspan=2>Human Exp / Age</th>")
    for m in MODELS:
        html_rows.append(f'<th colspan=3>{MODEL_LABELS[m]}</th>')
    html_rows.append("</tr><tr>")
    for _ in MODELS:
        html_rows.append("<th>Comb</th><th>Exp</th><th>Age</th>")
    html_rows.append("</tr>")

    def fmt(m, sd):
        if m is None:
            return "—"
        if sd is None:
            return f"{m:.2f}"
        return f"{m:.2f} ({sd:.2f})"

    for ek in eorder:
        he = GRAY_ET_AL_SCORES[ek].experience
        ha = GRAY_ET_AL_SCORES[ek].agency
        row = [f'<tr><td class="left">{PRETTY_ENTITY[ek]}</td>'
               f'<td>{he:.2f} / {ha:.2f}</td>']
        for m in MODELS:
            s = all_stats[m].get(ek, {})
            row.append(f'<td>{fmt(s.get("combined_mean"), s.get("combined_sd"))}</td>')
            row.append(f'<td>{fmt(s.get("experience_mean"), s.get("experience_sd"))}</td>')
            row.append(f'<td>{fmt(s.get("agency_mean"), s.get("agency_sd"))}</td>')
        row.append("</tr>")
        html_rows.append("".join(row))
    html_rows.append("</table>")

    html_path = OUT_DIR / "per_entity_pairwise_table.html"
    with open(html_path, "w") as f:
        f.write("\n".join(html_rows))
    print(f"Saved: {html_path}")


def main():
    write_likert_tables()
    write_pairwise_tables()


if __name__ == "__main__":
    main()
