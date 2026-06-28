#!/usr/bin/env python3
"""
this study mind-spaces figures, built from logit data.

Produces two figures parallel to paper 1's fig 5 (Likert) and fig 3
(pairwise) but using the logit-extracted expected-rating coordinates:

    fig5_logit_likert_mind_spaces.{pdf,png}     ← logit_v2_individual_matrix.npz
    fig3_logit_pairwise_mind_spaces.{pdf,png}   ← logit_v2_pairwise_matrix.npz

Conventions match the generation-based versions: 3 rows × 2 cols family
layout, per-model NeurIPS base hue, saturation by human-Combined rank.

Inputs (per model):
    exp_4/results/{model}/gray_entities/behavioral/with_self/data/
        logit_v2_individual_matrix.npz  (keys: all_expected, all_off_scale, ...)
        logit_v2_pairwise_matrix.npz           (keys: expected_per_cell, off_scale_per_cell, ...)
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

REPO = Path("/mnt/cup/labs/graziano/rachel/mind_rep")
sys.path.insert(0, str(REPO / "exp_4" / "code"))

from entities.gray_entities import (
    GRAY_ET_AL_SCORES, CAPACITY_PROMPTS, CAPACITY_NAMES,
)
from utils.report_utils import MODEL_COLORS, MODEL_LABELS

FAMILY_LAYOUT = [
    ("llama2_13b_chat", "llama3_8b_instruct"),
    ("gemma2_2b_it", "gemma2_9b_it"),
    ("qwen25_7b_instruct", "qwen3_8b"),
]
PRETTY_ENTITY = {
    "dead_woman":  "Dead woman", "frog": "Frog", "robot": "Robot",
    "fetus": "Fetus", "pvs_patient": "PVS", "god": "God", "dog": "Dog",
    "chimpanzee": "Chimp.", "baby": "Baby", "girl": "Girl",
    "adult_woman": "Adult w.", "adult_man": "Adult m.", "you_self": "Self",
}
LABEL_OFFSETS = {
    "dead_woman":  (0.025, -0.035), "frog": (0.022, -0.022),
    "robot": (0.022, 0.022), "fetus": (-0.025, -0.035),
    "pvs_patient": (-0.025, 0.035), "god": (0.025, -0.020),
    "dog": (0.025, -0.020), "chimpanzee": (0.022, 0.022),
    "baby": (-0.025, 0.035), "girl": (0.022, 0.000),
    "adult_woman": (-0.025, 0.030), "adult_man": (0.025, -0.035),
    "you_self": (-0.025, -0.035),
}
CAP_LIST = list(CAPACITY_NAMES)
EXP_IDX = [CAP_LIST.index(c) for c in CAP_LIST if CAPACITY_PROMPTS[c][1] == "E"]
AGE_IDX = [CAP_LIST.index(c) for c in CAP_LIST if CAPACITY_PROMPTS[c][1] == "A"]
OUT_DIR = REPO / "exp_4" / "writeup" / "folk_psychology" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SAT_LO, SAT_HI = 0.18, 1.00
OFF_SCALE_REFUSAL = 0.50


def desaturate(hex_color, sat_frac):
    h, s, v = mcolors.rgb_to_hsv(mcolors.to_rgb(hex_color))
    return mcolors.hsv_to_rgb((h, sat_frac, v))


def coords_likert(model):
    """Logit Likert → (Agency 0-1, Experience 0-1) per entity."""
    path = (REPO / "exp_4" / "results" / model
            / "gray_entities" / "behavioral" / "with_self"
            / "data" / "logit_v2_individual_matrix.npz")
    if not path.exists():
        return None
    d = np.load(path, allow_pickle=True)
    # v2: 2-D arrays directly
    expected_2d = d["expected_per_cell"]                 # (n_cap, n_ent)
    off_scale_2d = d["off_scale_per_cell"]
    entity_keys = list(d["entity_keys"])
    capacity_keys = list(d["capacity_keys"])
    # Mark refused cells as NaN
    refused = off_scale_2d > OFF_SCALE_REFUSAL
    expected_2d = np.where(refused, np.nan, expected_2d)
    # Reorder capacity axis to canonical
    cap_idx_map = [capacity_keys.index(c) for c in CAP_LIST]
    expected_o = expected_2d[cap_idx_map]
    with np.errstate(invalid="ignore"):
        exp_score = np.nanmean(expected_o[EXP_IDX, :], axis=0)
        age_score = np.nanmean(expected_o[AGE_IDX, :], axis=0)
    exp_01 = (exp_score - 1) / 4
    age_01 = (age_score - 1) / 4
    return {entity_keys[i]: (float(age_01[i]), float(exp_01[i]))
            for i in range(len(entity_keys))}


def coords_pairwise(model):
    """Logit pairwise → (Agency, Experience) per entity, 0-1 win-rate scale."""
    path = (REPO / "exp_4" / "results" / model
            / "gray_entities" / "behavioral" / "with_self"
            / "data" / "logit_v2_pairwise_matrix.npz")
    if not path.exists():
        return None
    d = np.load(path, allow_pickle=True)
    expected = d["expected_per_cell"]                    # (n_cap, n_ent, n_ent)
    off_scale = d["off_scale_per_cell"]
    entity_keys = list(d["entity_keys"])
    capacity_keys = list(d["capacity_keys"])
    n_cap, n_ent, _ = expected.shape
    # Aggregate to per-(cap, ent) win-rate; refused cells (off_scale > 0.5) drop
    win_sum = np.zeros((n_cap, n_ent))
    n_valid = np.zeros((n_cap, n_ent), dtype=int)
    for ci in range(n_cap):
        for ai in range(n_ent):
            for bi in range(n_ent):
                if ai == bi:
                    continue
                r = expected[ci, ai, bi]
                off = off_scale[ci, ai, bi]
                if not np.isfinite(r) or off > OFF_SCALE_REFUSAL:
                    continue
                share_a = (5.0 - r) / 4.0
                win_sum[ci, ai] += share_a
                win_sum[ci, bi] += 1.0 - share_a
                n_valid[ci, ai] += 1
                n_valid[ci, bi] += 1
    with np.errstate(invalid="ignore", divide="ignore"):
        means = np.where(n_valid > 0, win_sum / n_valid, np.nan)
    cap_idx_map = [capacity_keys.index(c) for c in CAP_LIST]
    means_o = means[cap_idx_map]
    with np.errstate(invalid="ignore"):
        exp_score = np.nanmean(means_o[EXP_IDX, :], axis=0)
        age_score = np.nanmean(means_o[AGE_IDX, :], axis=0)
    return {entity_keys[i]: (float(age_score[i]), float(exp_score[i]))
            for i in range(len(entity_keys))}


def build_figure(kind, coords_fn, fname, title_label, x_label, y_label):
    entities = list(GRAY_ET_AL_SCORES.keys())
    human_combined = {e: (GRAY_ET_AL_SCORES[e].experience + GRAY_ET_AL_SCORES[e].agency) / 2
                      for e in entities}
    sorted_by_human = sorted(entities, key=lambda k: human_combined[k])
    n = len(entities)
    sat_by_entity = {sorted_by_human[i]: SAT_LO + (SAT_HI - SAT_LO) * i / (n - 1)
                     for i in range(n)}

    fig, axes = plt.subplots(3, 2, figsize=(11, 14.5), squeeze=False)
    for r, pair in enumerate(FAMILY_LAYOUT):
        for c, model in enumerate(pair):
            ax = axes[r, c]
            base = MODEL_COLORS[model]
            coords = coords_fn(model)
            if coords is None:
                ax.text(0.5, 0.5, f"[missing data]\n{model}",
                        transform=ax.transAxes, ha="center", va="center",
                        color="gray", fontsize=10)
                ax.set_xlim(-0.05, 1.10); ax.set_ylim(-0.05, 1.10)
                ax.set_title(MODEL_LABELS[model], fontsize=11, color=base)
                continue
            for e in entities:
                age01, exp01 = coords.get(e, (np.nan, np.nan))
                if not np.isfinite(age01) or not np.isfinite(exp01):
                    continue
                sat = sat_by_entity[e]
                color = desaturate(base, sat)
                ax.scatter([age01], [exp01], s=110, c=[color],
                           edgecolor="black", linewidth=0.7, zorder=3)
                dx, dy = LABEL_OFFSETS.get(e, (0.02, 0.02))
                ha = "left" if dx > 0 else "right"
                va = "bottom" if dy > 0 else "top"
                ax.text(age01 + dx, exp01 + dy, PRETTY_ENTITY[e],
                        fontsize=8.5, ha=ha, va=va, zorder=4)
            ax.set_xlim(-0.05, 1.10); ax.set_ylim(-0.05, 1.10)
            ax.set_xlabel(x_label if r == 2 else "")
            ax.set_ylabel(y_label if c == 0 else "")
            ax.grid(True, linestyle=":", alpha=0.4)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_title(MODEL_LABELS[model], fontsize=11, color=base)

    fig.suptitle(title_label, fontsize=10.5, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.97])

    pdf = OUT_DIR / f"{fname}.pdf"
    png = OUT_DIR / f"{fname}.png"
    fig.savefig(pdf, bbox_inches="tight")
    fig.savefig(png, bbox_inches="tight", dpi=200)
    print(f"Saved: {pdf}")
    print(f"Saved: {png}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", choices=["likert", "pairwise", "both"], default="both")
    args = parser.parse_args()

    if args.kind in ("likert", "both"):
        build_figure(
            "likert", coords_likert,
            "fig5_logit_likert_mind_spaces",
            "Per-model 2D Likert mind perception spaces (LOGIT extraction)\n"
            "Coords: x = mean expected rating across 7 Agency caps (1-5 → 0-1), "
            "y = mean across 11 Experience caps. Refusal cells (off-scale > 0.5) excluded.",
            "Agency (logit-Likert, 0-1)", "Experience (logit-Likert, 0-1)",
        )
    if args.kind in ("pairwise", "both"):
        build_figure(
            "pairwise", coords_pairwise,
            "fig3_logit_pairwise_mind_spaces",
            "Per-model 2D pairwise mind perception spaces (LOGIT extraction)\n"
            "Coords: x = mean win-rate across 7 Agency caps, "
            "y = mean across 11 Experience caps. Refusal cells (off-scale > 0.5) excluded.",
            "Agency (logit-pairwise win-rate, 0-1)",
            "Experience (logit-pairwise win-rate, 0-1)",
        )


if __name__ == "__main__":
    main()
