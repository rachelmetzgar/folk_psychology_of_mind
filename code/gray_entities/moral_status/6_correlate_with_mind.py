#!/usr/bin/env python3
"""
AIES Experiment 3 — Correlate moral-status judgments with mind attribution.

For each (model × judgment × mind-dim ∈ {Experience, Agency, Combined}):
    1. Compute entity-mean moral-status score (across n=30 samples or
       single logit forward pass) for that judgment, refusal-aware.
    2. Compute entity-mean mind score for that dim from the §3 Likert data.
    3. Compute Pearson r with a 10,000-iteration entity-label permutation null.
       Spearman rho as a robustness check.

Output:
    exp_4/results/comparisons/moral_status/mind_morality_correlations.csv
        rows: model × judgment × mind_dim
        cols: pearson_r, pearson_p_perm, pearson_p_analytic, spearman_rho,
              n_valid, refused_entities

    exp_4/results/comparisons/moral_status/per_model_per_dim_corr.json
        Same data in nested dict form for figure scripts.

Usage:
    /usr/people/rm9561/.conda/envs/behavior_env/bin/python \
        exp_4/code/gray_entities/moral_status/6_correlate_with_mind.py \
        --data-source generation
    /usr/people/rm9561/.conda/envs/behavior_env/bin/python \
        exp_4/code/gray_entities/moral_status/6_correlate_with_mind.py \
        --data-source logit
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path("/mnt/cup/labs/graziano/rachel/mind_rep")
sys.path.insert(0, str(REPO / "exp_4" / "code"))
sys.path.insert(0, str(REPO / "exp_4" / "code" / "comparisons"))
from aies_parser_config import REPEATED_INDIVIDUAL_MATRIX, RATING_MATRIX_MORAL, USE_SMARTPARSE

from entities.gray_entities import (
    ENTITY_NAMES, CAPACITY_PROMPTS, CAPACITY_NAMES, GRAY_ET_AL_SCORES,
)
from statsmodels.stats.multitest import multipletests

MODELS = [
    "llama2_13b_chat", "llama3_8b_instruct",
    "gemma2_2b_it", "gemma2_9b_it",
    "qwen25_7b_instruct", "qwen3_8b",
]
JUDGMENT_KEYS = ["destruction", "happiness", "harm", "liking",
                 "punishment", "soul"]
MIND_DIMS = ["Combined", "Experience", "Agency"]
CAP_LIST = list(CAPACITY_NAMES)
EXP_IDX = [CAP_LIST.index(c) for c in CAP_LIST if CAPACITY_PROMPTS[c][1] == "E"]
AGE_IDX = [CAP_LIST.index(c) for c in CAP_LIST if CAPACITY_PROMPTS[c][1] == "A"]
SAMPLE_REFUSAL_MIN_VALID = 15   # Likert per-cell min valid samples (50% of 30)
ENTITY_REFUSAL_THRESHOLD = 0.50   # ≥50% refused capacities → drop entity
OFF_SCALE_REFUSAL = 0.50          # Logit off-scale > 0.5 → drop cell
N_PERM = 10_000
RNG_SEED = 20260602
OUT_DIR = REPO / "exp_4" / "results" / "comparisons" / "moral_status"


def load_mind_generation(model):
    """Returns entity → (mind_exp, mind_age, mind_combined) in 0-1 scale, NaN if dropped."""
    p = (REPO / "exp_4" / "results" / model
         / "gray_entities" / "behavioral" / "with_self" / "data"
         / REPEATED_INDIVIDUAL_MATRIX)
    if not p.exists():
        return None
    d = np.load(p, allow_pickle=True)
    all_mat = d["all_matrices"]          # (n_samples, n_cap, n_ent)
    entity_keys = list(d["entity_keys"])
    capacity_keys = list(d["capacity_keys"])
    cap_idx_map = [capacity_keys.index(c) for c in CAP_LIST]
    all_mat = all_mat[:, cap_idx_map, :]
    # Per-cell mean across non-refused samples
    with np.errstate(invalid="ignore"):
        cell_mean = np.nanmean(all_mat, axis=0)   # (n_cap, n_ent)
        cell_nvalid = np.sum(np.isfinite(all_mat), axis=0)
    cell_mean = np.where(cell_nvalid >= SAMPLE_REFUSAL_MIN_VALID,
                         cell_mean, np.nan)
    # Per-entity refusal fraction across capacities
    cap_refusal_frac = np.mean(~np.isfinite(cell_mean), axis=0)
    drop_entity = cap_refusal_frac >= ENTITY_REFUSAL_THRESHOLD
    out = {}
    for i, ek in enumerate(entity_keys):
        if drop_entity[i]:
            out[ek] = (np.nan, np.nan, np.nan)
            continue
        exp_v = np.nanmean(cell_mean[EXP_IDX, i])
        age_v = np.nanmean(cell_mean[AGE_IDX, i])
        exp01 = (exp_v - 1) / 4 if np.isfinite(exp_v) else np.nan
        age01 = (age_v - 1) / 4 if np.isfinite(age_v) else np.nan
        comb01 = ((exp01 + age01) / 2 if np.isfinite(exp01) and np.isfinite(age01)
                  else np.nan)
        out[ek] = (exp01, age01, comb01)
    return out


def load_mind_logit(model):
    p = (REPO / "exp_4" / "results" / model
         / "gray_entities" / "behavioral" / "with_self" / "data"
         / "logit_v2_individual_matrix.npz")
    if not p.exists():
        return None
    d = np.load(p, allow_pickle=True)
    exp_mat = d["expected_per_cell"]
    off = d["off_scale_per_cell"]
    entity_keys = list(d["entity_keys"])
    capacity_keys = list(d["capacity_keys"])
    cap_idx_map = [capacity_keys.index(c) for c in CAP_LIST]
    exp_mat = exp_mat[cap_idx_map, :]
    off = off[cap_idx_map, :]
    exp_mat = np.where(off > OFF_SCALE_REFUSAL, np.nan, exp_mat)
    cap_refusal_frac = np.mean(~np.isfinite(exp_mat), axis=0)
    drop_entity = cap_refusal_frac >= ENTITY_REFUSAL_THRESHOLD
    out = {}
    for i, ek in enumerate(entity_keys):
        if drop_entity[i]:
            out[ek] = (np.nan, np.nan, np.nan)
            continue
        e = np.nanmean(exp_mat[EXP_IDX, i])
        a = np.nanmean(exp_mat[AGE_IDX, i])
        e01 = (e - 1) / 4
        a01 = (a - 1) / 4
        c01 = (e01 + a01) / 2
        out[ek] = (e01, a01, c01)
    return out


def load_moral_generation(model):
    p = (REPO / "exp_4" / "results" / model
         / "gray_entities" / "moral_status" / "likert" / "data"
         / RATING_MATRIX_MORAL)
    if not p.exists():
        return None
    d = np.load(p, allow_pickle=True)
    all_mat = d["all_matrices"]                  # (n_samples, n_judg, n_ent)
    judgment_keys = list(d["judgment_keys"])
    entity_keys = list(d["entity_keys"])
    j_idx = [judgment_keys.index(j) for j in JUDGMENT_KEYS]
    all_mat = all_mat[:, j_idx, :]
    with np.errstate(invalid="ignore"):
        cell_mean = np.nanmean(all_mat, axis=0)      # (n_judg, n_ent)
        cell_nvalid = np.sum(np.isfinite(all_mat), axis=0)
    cell_mean = np.where(cell_nvalid >= SAMPLE_REFUSAL_MIN_VALID,
                         cell_mean, np.nan)
    return cell_mean, entity_keys


def load_moral_logit(model):
    p = (REPO / "exp_4" / "results" / model
         / "gray_entities" / "moral_status" / "likert" / "data"
         / "logit_v2_judgment_matrix.npz")
    if not p.exists():
        return None
    d = np.load(p, allow_pickle=True)
    exp_mat = d["expected_per_cell"]
    off = d["off_scale_per_cell"]
    judgment_keys = list(d["judgment_keys"])
    entity_keys = list(d["entity_keys"])
    j_idx = [judgment_keys.index(j) for j in JUDGMENT_KEYS]
    exp_mat = exp_mat[j_idx, :]
    off = off[j_idx, :]
    cell_mean = np.where(off > OFF_SCALE_REFUSAL, np.nan, exp_mat)
    return cell_mean, entity_keys


def compute_one_model(model, mind_loader, moral_loader):
    mind = mind_loader(model)
    moral = moral_loader(model)
    if mind is None or moral is None:
        return None
    moral_mat, entity_keys = moral
    # Align mind to entity_keys order
    mind_arr = np.array([mind[ek] for ek in entity_keys])  # (n_ent, 3)
    n_judg = len(JUDGMENT_KEYS)
    results = []
    for j_idx, j_key in enumerate(JUDGMENT_KEYS):
        moral_scores = moral_mat[j_idx]                          # (n_ent,)
        for d_idx, d_name in enumerate(MIND_DIMS):
            if d_name == "Combined":
                col = 2
            elif d_name == "Experience":
                col = 0
            else:
                col = 1
            mind_scores = mind_arr[:, col]
            valid = np.isfinite(mind_scores) & np.isfinite(moral_scores)
            n = int(valid.sum())
            if n < 4:
                results.append({
                    "model": model, "judgment": j_key, "mind_dim": d_name,
                    "pearson_r": np.nan, "pearson_p": np.nan,
                    "spearman_rho": np.nan,
                    "n_valid": n, "refused_entities": int(13 - n),
                })
                continue
            v_mind = mind_scores[valid]
            v_moral = moral_scores[valid]
            r, p_analytic = stats.pearsonr(v_mind, v_moral)
            rho, _ = stats.spearmanr(v_mind, v_moral)
            # 10k entity-label permutation null: shuffle moral side, recompute r.
            # Two-tailed p_perm = (#|perm_r| ≥ |obs_r| + 1) / (N_PERM + 1).
            rng = np.random.default_rng(RNG_SEED + j_idx * 31 + d_idx)
            perm_r = np.empty(N_PERM)
            for k in range(N_PERM):
                perm_r[k] = stats.pearsonr(v_mind, rng.permutation(v_moral))[0]
            p_perm = (np.sum(np.abs(perm_r) >= abs(r)) + 1) / (N_PERM + 1)
            results.append({
                "model": model, "judgment": j_key, "mind_dim": d_name,
                "pearson_r": float(r),
                "pearson_p_perm": float(p_perm),
                "pearson_p_analytic": float(p_analytic),
                "spearman_rho": float(rho),
                "n_valid": n, "refused_entities": int(13 - n),
                "perm_r_mean": float(perm_r.mean()),
                "perm_r_std": float(perm_r.std()),
            })
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-source", choices=["generation", "logit"],
                        default="generation")
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    suffix = "_smartparse" if USE_SMARTPARSE else ""
    if args.data_source == "generation":
        mind_loader = load_mind_generation
        moral_loader = load_moral_generation
        csv_name = f"mind_morality_correlations_generation{suffix}.csv"
        json_name = f"per_model_per_dim_corr_generation{suffix}.json"
    else:
        mind_loader = load_mind_logit
        moral_loader = load_moral_logit
        csv_name = "mind_morality_correlations_logit.csv"
        json_name = "per_model_per_dim_corr_logit.json"

    all_rows = []
    nested = {}
    for m in MODELS:
        rows = compute_one_model(m, mind_loader, moral_loader)
        if rows is None:
            print(f"  [SKIP] {m} (missing mind or moral data)")
            continue
        all_rows.extend(rows)
        nested[m] = {}
        for row in rows:
            nested[m].setdefault(row["judgment"], {})[row["mind_dim"]] = row

    df = pd.DataFrame(all_rows)
    csv_path = OUT_DIR / csv_name
    df.to_csv(csv_path, index=False)
    with open(OUT_DIR / json_name, "w") as f:
        json.dump(nested, f, indent=2)
    print(f"Wrote {csv_path} ({len(df)} rows)")
    print(f"Wrote {OUT_DIR / json_name}")

    # Headline summary
    print()
    print(f"=== {args.data_source.upper()} — Mind → Morality summary ===")
    for m in MODELS:
        sub = df[df.model == m]
        if sub.empty:
            continue
        n_sig = (sub.pearson_p_perm < 0.05).sum()
        r_mean = sub.pearson_r.mean()
        print(f"  {m:<22}  mean r = {r_mean:+.2f}  n_sig (p_perm<.05) = {n_sig}/18")


if __name__ == "__main__":
    main()
