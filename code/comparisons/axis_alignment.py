#!/usr/bin/env python3
"""
Axis-alignment 2x2 Pearson-r analysis.

For each (model, protocol in {generation, logit}, elicitation in {pairwise, Likert}):
  - load per-entity (Agency_m, Experience_m) coordinates on [0,1]
  - compute 2x2 Pearson r against human (Agency_h, Experience_h):
       r_EE = Pearson(E_m, E_h),   r_EA = Pearson(E_m, A_h)
       r_AE = Pearson(A_m, E_h),   r_AA = Pearson(A_m, A_h)
  - 5000-iter entity-label permutation null on the human side
  - BH-FDR within the 4 cells per (model, protocol, elicitation)
  - classify per row:
       'axes recovered'    : diag (r_EE, r_AA) both FDR-sig AND r_EE > r_EA AND r_AA > r_AE
       'rotated/scrambled' : an off-diagonal cell is FDR-sig
       'neither'           : nothing FDR-sig

Outputs:
    exp_4/results/comparisons/axis_alignment_summary.csv
    exp_4/writeup/folk_psychology/figures/fig_axis_alignment.{pdf,png}

Env: behavior_env (login node, CPU only)
"""
import csv
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
from scipy.linalg import orthogonal_procrustes

REPO = Path("/mnt/cup/labs/graziano/rachel/mind_rep")
sys.path.insert(0, str(REPO / "exp_4" / "code"))
sys.path.insert(0, str(REPO / "exp_4" / "code" / "comparisons"))

from entities.gray_entities import GRAY_ET_AL_SCORES, CAPACITY_PROMPTS, CAPACITY_NAMES
from utils.report_utils import MODEL_LABELS
from parser_config import REPEATED_INDIVIDUAL_MATRIX, PAIRWISE_REFUSAL_AWARE

# Reuse the canonical coordinate extractors for logit
from fig_logit_mind_spaces import coords_likert as logit_coords_likert
from fig_logit_mind_spaces import coords_pairwise as logit_coords_pairwise

MODELS = [
    "llama2_13b_chat", "llama3_8b_instruct",
    "gemma2_2b_it", "gemma2_9b_it",
    "qwen25_7b_instruct", "qwen3_8b",
]
CAP_LIST = list(CAPACITY_NAMES)
EXP_IDX = [CAP_LIST.index(c) for c in CAP_LIST if CAPACITY_PROMPTS[c][1] == "E"]
AGE_IDX = [CAP_LIST.index(c) for c in CAP_LIST if CAPACITY_PROMPTS[c][1] == "A"]

N_PERM = 10_000
RNG_SEED = 20260521


def gen_coords_likert(model):
    """Generation/Likert per-entity coords (Agency_01, Experience_01)."""
    path = (REPO / "exp_4" / "results" / model / "gray_entities"
            / "behavioral" / "with_self" / "data" / REPEATED_INDIVIDUAL_MATRIX)
    if not path.exists():
        return None
    d = np.load(path, allow_pickle=True)
    all_mat = d["all_matrices"]                       # (30, 18, 13)
    entity_keys = list(d["entity_keys"])
    capacity_keys = list(d["capacity_keys"])
    cap_idx_map = [capacity_keys.index(c) for c in CAP_LIST]
    am = all_mat[:, cap_idx_map, :]
    with np.errstate(invalid="ignore"):
        cell_mean = np.nanmean(am, axis=0)            # (18, 13) on 1-5
        exp_score = np.nanmean(cell_mean[EXP_IDX, :], axis=0)
        age_score = np.nanmean(cell_mean[AGE_IDX, :], axis=0)
    exp_01 = (exp_score - 1.0) / 4.0
    age_01 = (age_score - 1.0) / 4.0
    return {entity_keys[i]: (float(age_01[i]), float(exp_01[i]))
            for i in range(len(entity_keys))}


def gen_coords_pairwise(model):
    """Generation/Pairwise per-entity coords from refusal-aware win-rate matrix."""
    path = (REPO / "exp_4" / "results" / model / "gray_entities"
            / "behavioral" / "with_self" / "data" / PAIRWISE_REFUSAL_AWARE)
    if not path.exists():
        return None
    d = np.load(path, allow_pickle=True)
    means = d["means_winrate"]                        # (18, 13), 0-1
    entity_keys = list(d["entity_keys"])
    capacity_keys = list(d["capacity_keys"])
    cap_idx_map = [capacity_keys.index(c) for c in CAP_LIST]
    m = means[cap_idx_map]
    with np.errstate(invalid="ignore"):
        exp_score = np.nanmean(m[EXP_IDX, :], axis=0)
        age_score = np.nanmean(m[AGE_IDX, :], axis=0)
    return {entity_keys[i]: (float(age_score[i]), float(exp_score[i]))
            for i in range(len(entity_keys))}


def axis_alignment_stats(coords, rng):
    """coords: dict entity -> (A_m, E_m). Returns 2x2 r matrix + Procrustes alignment +
    per-entity post-Procrustes residuals, all with label-permutation p-values."""
    entity_keys = [e for e, (a, x) in coords.items()
                   if np.isfinite(a) and np.isfinite(x) and e in GRAY_ET_AL_SCORES]
    if len(entity_keys) < 4:
        return None
    A_m = np.array([coords[e][0] for e in entity_keys])
    E_m = np.array([coords[e][1] for e in entity_keys])
    # GRAY_ET_AL_SCORES stores (Experience, Agency) — index 0 is Experience,
    # index 1 is Agency. Verified by sentinel entities: god=(0.20, 0.80) means
    # low Experience / high Agency (matches Gray's published Fig 1).
    E_h = np.array([GRAY_ET_AL_SCORES[e].experience for e in entity_keys])
    A_h = np.array([GRAY_ET_AL_SCORES[e].agency for e in entity_keys])
    n = len(entity_keys)

    # --- 2x2 axis-alignment matrix and dimension-wise Pearson r ---
    r_EE = float(pearsonr(E_m, E_h)[0])
    r_EA = float(pearsonr(E_m, A_h)[0])
    r_AE = float(pearsonr(A_m, E_h)[0])
    r_AA = float(pearsonr(A_m, A_h)[0])

    # --- Procrustes: align model configuration to human in (A, E) space ---
    M = np.column_stack([A_m, E_m])       # (n, 2)
    H = np.column_stack([A_h, E_h])       # (n, 2)
    M_c = M - M.mean(axis=0)
    H_c = H - H.mean(axis=0)
    R, sc = orthogonal_procrustes(M_c, H_c)
    # scipy returns sc = sum of singular values of M_c.T @ H_c, NOT the optimal
    # scale. The optimal scale for min ||s*M_c@R - H_c||^2 is s = sc / ||M_c||^2.
    M_norm_sq = float((M_c ** 2).sum())
    s_opt = sc / max(M_norm_sq, 1e-9)
    M_aligned = s_opt * M_c @ R           # best rigid+scale alignment to H_c
    # Norms for residual fraction (in [0, ~1] for sensible alignments)
    H_var = float((H_c ** 2).sum())
    residual = float(((M_aligned - H_c) ** 2).sum() / max(H_var, 1e-9))
    # rotation angle in degrees (signed, from R = [[cosθ, -sinθ], [sinθ, cosθ]])
    rot_deg = float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))
    # Procrustes scale factor: ratio of configuration sizes after optimal alignment
    proc_scale = float(s_opt * np.linalg.norm(M_c) / max(np.linalg.norm(H_c), 1e-9))
    # Per-entity post-Procrustes residuals (Euclidean distance in (A, E))
    per_entity_resid = np.linalg.norm(M_aligned - H_c, axis=1).tolist()

    # --- Label-permutation null on the human side for all of the above ---
    perm_r = np.empty((N_PERM, 4))
    perm_resid = np.empty(N_PERM)
    perm_rot = np.empty(N_PERM)
    for k in range(N_PERM):
        idx = rng.permutation(n)
        E_h_p = E_h[idx]; A_h_p = A_h[idx]
        perm_r[k, 0] = pearsonr(E_m, E_h_p)[0]
        perm_r[k, 1] = pearsonr(E_m, A_h_p)[0]
        perm_r[k, 2] = pearsonr(A_m, E_h_p)[0]
        perm_r[k, 3] = pearsonr(A_m, A_h_p)[0]
        H_p = np.column_stack([A_h_p, E_h_p])
        H_p_c = H_p - H_p.mean(axis=0)
        R_p, sc_p = orthogonal_procrustes(M_c, H_p_c)
        s_p = sc_p / max(M_norm_sq, 1e-9)
        M_p = s_p * M_c @ R_p
        perm_resid[k] = ((M_p - H_p_c) ** 2).sum() / max((H_p_c ** 2).sum(), 1e-9)
        perm_rot[k] = np.degrees(np.arctan2(R_p[1, 0], R_p[0, 0]))

    obs_r = np.array([r_EE, r_EA, r_AE, r_AA])
    p_r_two = ((np.abs(perm_r) >= np.abs(obs_r)).sum(axis=0) + 1) / (N_PERM + 1)
    # Procrustes residual: smaller-than-null → better alignment than chance (one-tailed)
    p_resid = (np.sum(perm_resid <= residual) + 1) / (N_PERM + 1)

    return {
        "n_entities": n,
        "kept_entities": entity_keys,
        "r": obs_r.tolist(),
        "p_r": p_r_two.tolist(),
        "combined_r": float((r_EE + r_AA) / 2),
        "procrustes_residual": residual,
        "procrustes_rotation_deg": rot_deg,
        "procrustes_scale": proc_scale,
        "procrustes_p_perm": float(p_resid),
        "per_entity_residuals": per_entity_resid,
    }


def bh_fdr(p):
    p = np.asarray(p, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranks = np.empty(n, dtype=float)
    for i, idx in enumerate(order):
        ranks[idx] = i + 1
    q = p * n / ranks
    q_sorted = np.minimum.accumulate(q[order][::-1])[::-1]
    out = np.empty_like(q)
    for i, idx in enumerate(order):
        out[idx] = min(q_sorted[i], 1.0)
    return out.tolist()


def classify(r, q):
    r_EE, r_EA, r_AE, r_AA = r
    q_EE, q_EA, q_AE, q_AA = q
    diag_sig = (q_EE < 0.05 and q_AA < 0.05)
    off_sig = (q_EA < 0.05 or q_AE < 0.05)
    diag_dominant = (r_EE > r_EA and r_AA > r_AE)
    if diag_sig and diag_dominant:
        return "axes recovered"
    if off_sig and not diag_dominant:
        return "rotated/scrambled"
    if diag_sig or off_sig:
        return "partial"
    return "neither"


COORD_LOADERS = {
    ("generation", "Likert"):   gen_coords_likert,
    ("generation", "Pairwise"): gen_coords_pairwise,
    ("logit",      "Likert"):   logit_coords_likert,
    ("logit",      "Pairwise"): logit_coords_pairwise,
}


def main():
    rng = np.random.default_rng(RNG_SEED)
    rows = [["model", "protocol", "elicitation", "n_entities",
             "r_EE", "r_EA", "r_AE", "r_AA",
             "p_EE", "p_EA", "p_AE", "p_AA",
             "q_EE", "q_EA", "q_AE", "q_AA",
             "combined_r", "q_dimwise_E", "q_dimwise_A",
             "procrustes_residual", "procrustes_rotation_deg",
             "procrustes_scale", "procrustes_p_perm", "classification"]]
    all_results = {}  # for figure
    for m in MODELS:
        for proto in ("generation", "logit"):
            for elic in ("Pairwise", "Likert"):
                loader = COORD_LOADERS[(proto, elic)]
                coords = loader(m)
                if coords is None:
                    print(f"  [SKIP] {m} {proto}/{elic}: no coords")
                    continue
                stats = axis_alignment_stats(coords, rng)
                if stats is None:
                    print(f"  [SKIP] {m} {proto}/{elic}: <4 entities")
                    continue
                # 4-cell FDR over the axis-alignment matrix
                q_4 = bh_fdr(stats["p_r"])
                # 2-cell FDR over dimension-wise diagonal (E_m vs E_h, A_m vs A_h)
                q_dim = bh_fdr([stats["p_r"][0], stats["p_r"][3]])
                cls = classify(stats["r"], q_4)
                rows.append([
                    m, proto, elic, stats["n_entities"],
                    *stats["r"], *stats["p_r"], *q_4,
                    stats["combined_r"], q_dim[0], q_dim[1],
                    stats["procrustes_residual"],
                    stats["procrustes_rotation_deg"],
                    stats["procrustes_scale"],
                    stats["procrustes_p_perm"], cls,
                ])
                all_results[(m, proto, elic)] = {
                    "r": stats["r"], "q": q_4, "cls": cls,
                    "n": stats["n_entities"],
                    "combined_r": stats["combined_r"],
                    "q_dim": q_dim,
                    "procrustes_residual": stats["procrustes_residual"],
                    "procrustes_rotation_deg": stats["procrustes_rotation_deg"],
                    "procrustes_scale": stats["procrustes_scale"],
                    "procrustes_p_perm": stats["procrustes_p_perm"],
                    "kept_entities": stats["kept_entities"],
                    "per_entity_residuals": stats["per_entity_residuals"],
                }
                print(f"  {m:<22} {proto:<11} {elic:<9} "
                      f"r_EE={stats['r'][0]:+.2f}({q_dim[0]:.3f}) "
                      f"r_AA={stats['r'][3]:+.2f}({q_dim[1]:.3f})  "
                      f"Combined={stats['combined_r']:+.2f}  "
                      f"Procr resid={stats['procrustes_residual']:.3f} "
                      f"rot={stats['procrustes_rotation_deg']:+.0f}° "
                      f"scale={stats['procrustes_scale']:.2f}  [{cls}]")
    out_csv = REPO / "exp_4" / "results" / "comparisons" / "axis_alignment_summary.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        csv.writer(f).writerows(rows)
    print(f"\nWrote {out_csv}")
    return all_results


def stars(q):
    if q < 0.001: return "***"
    if q < 0.01: return "**"
    if q < 0.05: return "*"
    return ""


def figure(all_results):
    """6 rows × 4 cols of 2×2 heatmaps. Rows = models. Cols = (Pairwise gen, Pairwise logit, Likert gen, Likert logit)."""
    fig, axes = plt.subplots(6, 4, figsize=(11, 14), squeeze=False)
    col_specs = [("generation", "Pairwise"), ("logit", "Pairwise"),
                 ("generation", "Likert"),    ("logit", "Likert")]
    col_titles = ["Pairwise (Gen)", "Pairwise (Logit)", "Likert (Gen)", "Likert (Logit)"]
    for r, m in enumerate(MODELS):
        for c, (proto, elic) in enumerate(col_specs):
            ax = axes[r, c]
            res = all_results.get((m, proto, elic))
            if res is None:
                ax.text(0.5, 0.5, "—", ha="center", va="center",
                        transform=ax.transAxes, fontsize=14, color="0.6")
                ax.set_xticks([]); ax.set_yticks([])
                continue
            r_EE, r_EA, r_AE, r_AA = res["r"]
            q_EE, q_EA, q_AE, q_AA = res["q"]
            mat = np.array([[r_EE, r_EA], [r_AE, r_AA]])
            im = ax.imshow(mat, cmap="RdBu_r", vmin=-1.0, vmax=1.0)
            for i in range(2):
                for j in range(2):
                    q = (q_EE, q_EA, q_AE, q_AA)[i * 2 + j]
                    v = mat[i, j]
                    txt = f"{v:+.2f}{stars(q)}"
                    color = "white" if abs(v) > 0.55 else "black"
                    ax.text(j, i, txt, ha="center", va="center",
                            fontsize=8.5, color=color)
            ax.set_xticks([0, 1]); ax.set_xticklabels(["E$_h$", "A$_h$"], fontsize=8)
            ax.set_yticks([0, 1]); ax.set_yticklabels(["E$_m$", "A$_m$"], fontsize=8)
            if r == 0:
                ax.set_title(col_titles[c], fontsize=10)
            if c == 0:
                ax.set_ylabel(MODEL_LABELS[m], fontsize=9)
    fig.suptitle("Axis-alignment 2x2 Pearson-r tables\n"
                 "Diagonals (E$_m$-E$_h$, A$_m$-A$_h$) should dominate off-diagonals if the model recovers Gray's axes.\n"
                 "Within-model BH-FDR across the 4 cells. * q<.05, ** q<.01, *** q<.001.",
                 fontsize=10, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_dir = REPO / "exp_4" / "writeup" / "folk_psychology" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "fig_axis_alignment.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "fig_axis_alignment.png", bbox_inches="tight", dpi=200)
    plt.close(fig)
    print(f"Saved fig_axis_alignment.pdf/png")


if __name__ == "__main__":
    res = main()
    figure(res)
