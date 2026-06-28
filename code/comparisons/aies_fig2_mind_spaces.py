#!/usr/bin/env python3
"""
Regenerate Figure 2 — per-model 2-D mind-perception spaces, generation vs logit.

A 6-row × 2-col figure: rows are the six instruction-tuned models, columns are
the Generation and Logit protocols. Each panel places the 13 entities at their
(Agency, Experience) coordinates on [0, 1] using the Gray, Gray, and Wegner
(2007) entity icons; a dashed diagonal marks the line of equal Experience and
Agency. Leader lines indicate the original coordinate when an icon was nudged to
avoid overlap.

Per-entity coordinates are built from this repo's parsed matrices:
  Generation: mean over n=30 samples of the 1-5 Likert ratings, averaged across
              the 11 Experience-factor and 7 Agency-factor capacities, rescaled
              (r-1)/4 to [0, 1].
  Logit:      the per-cell expected rating from the next-token distribution,
              same factor averaging and rescaling; cells with off-scale mass
              > 0.5 are treated as refusals (NaN).

Inputs (this repo's snapshot):
  data/exp1_behavioral/parsed_matrices/{model}/repeated_individual_matrix_smartparse.npz
  data/exp1_behavioral/parsed_matrices/{model}/logit_v2_individual_matrix.npz
  code/entities/entity_icons/*.png

Output:
  results/figures/exp1/fig2_mind_maps_combined.{pdf,png}
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))   # so `entities` package imports resolve
from aies_paper_labels import REPO_ROOT, MODELS
from aies_mind_space_icons import plot_entity_icons
from entities.gray_entities import CAPACITY_PROMPTS, CAPACITY_NAMES

from utils.report_utils import MODEL_LABELS

CAP_LIST = list(CAPACITY_NAMES)
EXP_IDX = [CAP_LIST.index(c) for c in CAP_LIST if CAPACITY_PROMPTS[c][1] == "E"]
AGE_IDX = [CAP_LIST.index(c) for c in CAP_LIST if CAPACITY_PROMPTS[c][1] == "A"]
OFF_SCALE_REFUSAL = 0.50
MAT_DIR = REPO_ROOT / "data" / "exp1_behavioral" / "parsed_matrices"
OUT_DIR = REPO_ROOT / "results" / "figures" / "exp1"


def _factor_coords(exp_score, age_score, entity_keys):
    exp01 = (exp_score - 1.0) / 4.0
    age01 = (age_score - 1.0) / 4.0
    return {entity_keys[i]: (float(age01[i]), float(exp01[i]))
            for i in range(len(entity_keys))}


def gen_coords(model):
    d = np.load(MAT_DIR / model / "repeated_individual_matrix_smartparse.npz",
                allow_pickle=True)
    all_mat = d["all_matrices"]                          # (30, 18, 13), 1-5
    entity_keys = [str(x) for x in d["entity_keys"]]
    cap_keys = [str(x) for x in d["capacity_keys"]]
    cap_idx_map = [cap_keys.index(c) for c in CAP_LIST]
    am = all_mat[:, cap_idx_map, :]
    with np.errstate(invalid="ignore"):
        cell_mean = np.nanmean(am, axis=0)               # (18, 13)
        exp_score = np.nanmean(cell_mean[EXP_IDX, :], axis=0)
        age_score = np.nanmean(cell_mean[AGE_IDX, :], axis=0)
    return _factor_coords(exp_score, age_score, entity_keys)


def logit_coords(model):
    d = np.load(MAT_DIR / model / "logit_v2_individual_matrix.npz",
                allow_pickle=True)
    expected = d["expected_per_cell"].astype(float)      # (n_cap, n_ent)
    off_scale = d["off_scale_per_cell"]
    entity_keys = [str(x) for x in d["entity_keys"]]
    cap_keys = [str(x) for x in d["capacity_keys"]]
    expected = np.where(off_scale > OFF_SCALE_REFUSAL, np.nan, expected)
    cap_idx_map = [cap_keys.index(c) for c in CAP_LIST]
    expected = expected[cap_idx_map]
    with np.errstate(invalid="ignore"):
        exp_score = np.nanmean(expected[EXP_IDX, :], axis=0)
        age_score = np.nanmean(expected[AGE_IDX, :], axis=0)
    return _factor_coords(exp_score, age_score, entity_keys)


def main():
    fig, axes = plt.subplots(6, 2, figsize=(8.8, 22.0), squeeze=False)
    for r, m in enumerate(MODELS):
        for c, (proto_label, loader) in enumerate(
            [("Generation", gen_coords), ("Logit", logit_coords)]
        ):
            ax = axes[r, c]
            coords = loader(m)
            plot_entity_icons(ax, coords)
            ax.set_xlim(-0.05, 1.05)
            ax.set_ylim(-0.05, 1.05)
            ax.set_aspect("equal")
            if r == 0:
                ax.set_title(proto_label, fontsize=13)
            if c == 0:
                ax.set_ylabel(f"{MODEL_LABELS[m]}\nExperience", fontsize=9)
            if r == len(MODELS) - 1:
                ax.set_xlabel("Agency", fontsize=10)
    fig.suptitle("Per-model 2-D mind-perception spaces (generation vs logit)",
                 fontsize=12, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pdf = OUT_DIR / "fig2_mind_maps_combined.pdf"
    png = OUT_DIR / "fig2_mind_maps_combined.png"
    fig.savefig(pdf, bbox_inches="tight")
    fig.savefig(png, bbox_inches="tight", dpi=200)
    print(f"wrote {pdf.relative_to(REPO_ROOT)}")
    print(f"wrote {png.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
