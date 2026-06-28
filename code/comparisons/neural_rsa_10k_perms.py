#!/usr/bin/env python3
"""Neural layerwise RSA with 10,000 permutations (fMRI-standard).

Produces three figures in three subfolders + raw JSON:
  exp_4/writeup/folk_psychology/neural_rsa_10k_perms/
    uncorrected/fig_neural_rsa_uncorrected.{pdf,png}
    fdr_full/fig_neural_rsa_fdr_full.{pdf,png}
    cluster/fig_neural_rsa_cluster.{pdf,png}
    neural_rsa_10k_perms.json   (raw per-layer rhos, p_perm, cluster stats)
    summary.html                 (table + embedded fig overview)

Each figure: 6 rows (models) × 3 cols (Combined, Experience, Agency).

Env: behavior_env (CPU only). Submitted via SLURM.
"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from scipy.stats import rankdata
from statsmodels.stats.multitest import multipletests

REPO = Path("/mnt/cup/labs/graziano/rachel/mind_rep")
sys.path.insert(0, str(REPO/"exp_4"/"code"))
from entities.gray_entities import GRAY_ET_AL_SCORES
from utils.utils import (compute_human_rdm_combined,
                          compute_human_rdm_experience,
                          compute_human_rdm_agency)
from utils.report_utils import MODEL_COLORS, MODEL_LABELS

MODELS = ["llama2_13b_chat","llama3_8b_instruct","gemma2_2b_it",
          "gemma2_9b_it","qwen25_7b_instruct","qwen3_8b"]
VARIANTS = [("combined", "Combined"),
            ("experience", "Experience"),
            ("agency", "Agency")]
N_PERM = 10000
RNG_SEED = 20260601
CLUSTER_THRESHOLD = 0.05

OUT_BASE = REPO/"exp_4"/"writeup" / "folk_psychology"/"neural_rsa_10k_perms"
for sub in ("uncorrected", "fdr_full", "cluster"):
    (OUT_BASE/sub).mkdir(parents=True, exist_ok=True)


def upper_tri(M): return M[np.triu_indices(M.shape[0], k=1)]
def desaturate(c, f=0.35):
    h, s, v = mcolors.rgb_to_hsv(mcolors.to_rgb(c))
    return mcolors.hsv_to_rgb((h, s * f, v))


def find_clusters(p, abs_r, thresh):
    out = []
    n = len(p)
    i = 0
    while i < n:
        if np.isfinite(p[i]) and p[i] < thresh:
            j = i
            while j < n and np.isfinite(p[j]) and p[j] < thresh:
                j += 1
            out.append((i, j, float(np.sum(abs_r[i:j]))))
            i = j
        else: i += 1
    return out


def run_one(model_rdms, human_rdm, rng):
    """Returns dict: rhos, p_perm, cluster stats (incl. p_cluster)."""
    n_ent = human_rdm.shape[0]
    n_layers = model_rdms.shape[0]
    iu = np.triu_indices(n_ent, k=1)

    # Observed per-layer rho
    h_up = human_rdm[iu]
    h_ranks = rankdata(h_up); h_c = h_ranks - h_ranks.mean(); h_n = np.linalg.norm(h_c)
    rhos = np.full(n_layers, np.nan)
    m_cache = []
    for L in range(n_layers):
        m_up = model_rdms[L][iu]
        if not np.all(np.isfinite(m_up)) or np.std(m_up) < 1e-12:
            m_cache.append(None); continue
        m_ranks = rankdata(m_up); m_c = m_ranks - m_ranks.mean(); m_n = np.linalg.norm(m_c)
        rhos[L] = np.dot(m_c, h_c) / (m_n * h_n)
        m_cache.append((m_c, m_n))

    # Build N_PERM × n_layers null rho matrix
    null_rhos = np.full((N_PERM, n_layers), np.nan)
    for k in range(N_PERM):
        idx = rng.permutation(n_ent)
        h_perm = human_rdm[np.ix_(idx, idx)][iu]
        h_p_ranks = rankdata(h_perm)
        h_p_c = h_p_ranks - h_p_ranks.mean(); h_p_n = np.linalg.norm(h_p_c)
        for L in range(n_layers):
            if m_cache[L] is None: continue
            m_c, m_n = m_cache[L]
            null_rhos[k, L] = np.dot(m_c, h_p_c) / (m_n * h_p_n)

    # Per-layer two-tailed p_perm
    p_perm = np.full(n_layers, np.nan)
    for L in range(n_layers):
        if not np.isfinite(rhos[L]): continue
        col = null_rhos[:, L]
        col = col[np.isfinite(col)]
        if len(col) == 0: continue
        p_perm[L] = (np.sum(np.abs(col) >= abs(rhos[L])) + 1) / (len(col) + 1)

    # Cluster-based: observed
    obs_clusters = find_clusters(p_perm, np.abs(rhos), CLUSTER_THRESHOLD)
    obs_max_mass = max((c[2] for c in obs_clusters), default=0.0)

    # Null cluster mass distribution: for each perm row, get per-layer p
    # using the leave-one-out style (each layer's p = fraction of OTHER
    # perm rows ≥ this value). To keep tractable, use rank-based.
    abs_null = np.abs(null_rhos)
    per_layer_p_null = np.full_like(abs_null, np.nan)
    for L in range(n_layers):
        col = abs_null[:, L]
        valid = np.isfinite(col)
        if not valid.any(): continue
        valid_col = col[valid]
        asc_ranks = rankdata(valid_col, method="max")
        frac_ge = (len(valid_col) - asc_ranks + 1) / len(valid_col)
        per_layer_p_null[valid, L] = frac_ge

    null_max_masses = np.zeros(N_PERM)
    for k in range(N_PERM):
        clusters = find_clusters(per_layer_p_null[k], abs_null[k], CLUSTER_THRESHOLD)
        null_max_masses[k] = max((c[2] for c in clusters), default=0.0)

    p_cluster = (float((np.sum(null_max_masses >= obs_max_mass) + 1) / (N_PERM + 1))
                  if obs_max_mass > 0 else 1.0)

    peak_L = int(np.nanargmax(np.abs(rhos)))
    return {
        "rhos": rhos.tolist(),
        "p_perm": p_perm.tolist(),
        "obs_clusters": [{"start": a, "end": b, "mass": m} for (a, b, m) in obs_clusters],
        "obs_max_mass": obs_max_mass,
        "p_cluster": p_cluster,
        "peak_layer": peak_L,
        "peak_rho": float(rhos[peak_L]),
        "n_layers": n_layers,
    }


# Compute everything
all_results = {}
print(f"Running neural RSA with N_PERM={N_PERM}...", flush=True)
for m in MODELS:
    base = REPO/"exp_4"/"results"/m/"gray_entities"/"neural"/"with_self"/"data"
    d = np.load(base/"rdm_cosine_per_layer.npz", allow_pickle=True)
    model_rdms = d["model_rdm"]; ent = list(d["entity_keys"])
    humans = {"combined":   compute_human_rdm_combined(ent, GRAY_ET_AL_SCORES),
              "experience": compute_human_rdm_experience(ent, GRAY_ET_AL_SCORES),
              "agency":     compute_human_rdm_agency(ent, GRAY_ET_AL_SCORES)}
    rng = np.random.default_rng(RNG_SEED)
    per_m = {}
    for v_key, _ in VARIANTS:
        per_m[v_key] = run_one(model_rdms, humans[v_key], rng)
    all_results[m] = per_m
    print(f"  {m}: cluster p — C={per_m['combined']['p_cluster']:.4f}  "
          f"E={per_m['experience']['p_cluster']:.4f}  "
          f"A={per_m['agency']['p_cluster']:.4f}", flush=True)


# Save raw data
with open(OUT_BASE/"neural_rsa_10k_perms.json", "w") as f:
    json.dump(all_results, f, indent=1)
print(f"\nSaved raw: {OUT_BASE}/neural_rsa_10k_perms.json", flush=True)


# ===== Figure helpers =====
def gen_fig(sig_fn, title, legend, out_path, draw_cutoff=False):
    fig, axes = plt.subplots(6, 3, figsize=(13, 14), squeeze=False, sharey="row")
    ymin, ymax = -0.20, 0.55
    for r_idx, m in enumerate(MODELS):
        base_c = MODEL_COLORS[m]; pale_c = desaturate(base_c, 0.35)
        for c_idx, (v_key, v_label) in enumerate(VARIANTS):
            ax = axes[r_idx, c_idx]
            res = all_results[m][v_key]
            n = res["n_layers"]
            rhos = [r if np.isfinite(r) else 0 for r in res["rhos"]]
            p_perm = res["p_perm"]
            sig_layers, caption = sig_fn(res)
            uncorr = [np.isfinite(p) and p < 0.05 for p in p_perm]
            colors = []
            for i in range(n):
                if sig_layers[i]: colors.append(base_c)
                elif uncorr[i]:    colors.append(pale_c)
                else:              colors.append("0.78")
            ax.bar(range(n), rhos, color=colors, width=0.85, edgecolor="none")
            ax.axhline(0, color="black", lw=0.4)
            if draw_cutoff:
                cutoff = int(0.2 * n)
                ax.axvspan(-0.5, cutoff - 0.5, color="0.96", zorder=-1)
            ax.set_xlim(-0.5, n - 0.5); ax.set_ylim(ymin, ymax)
            ax.set_xticks([0, n//2, n-1]); ax.set_xticklabels([0, n//2, n-1], fontsize=7)
            ax.grid(True, axis="y", linestyle=":", alpha=0.4)
            ax.spines[["top","right"]].set_visible(False)
            if r_idx == 5: ax.set_xlabel("Layer", fontsize=8)
            if c_idx == 0: ax.set_ylabel(MODEL_LABELS[m], fontsize=9,
                                          color=base_c, rotation=0, ha="right",
                                          va="center", labelpad=20)
            if r_idx == 0: ax.set_title(v_label, fontsize=11, fontweight="bold")
            ax.text(0.97, 0.97,
                    f"ρ={res['peak_rho']:+.2f} (L{res['peak_layer']})\n{caption}",
                    ha="right", va="top", transform=ax.transAxes, fontsize=7,
                    bbox=dict(boxstyle="round,pad=0.25", facecolor="white",
                              edgecolor="0.7", lw=0.4))
    fig.suptitle(title + "\n" + legend, fontsize=11, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".png"), bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  saved {out_path}.{{pdf,png}}", flush=True)


def sig_uncorr(res):
    n = res["n_layers"]; p = res["p_perm"]
    sig = [np.isfinite(p[i]) and p[i] < 0.05 for i in range(n)]
    n_sig = sum(sig)
    return sig, f"uncorr: {n_sig}/{n}"

def sig_fdr_full(res):
    n = res["n_layers"]; p = res["p_perm"]
    valid_idx = [i for i in range(n) if np.isfinite(p[i])]
    sig = [False] * n
    if valid_idx:
        reject, _, _, _ = multipletests([p[i] for i in valid_idx], method="fdr_bh", alpha=0.05)
        for j, i in enumerate(valid_idx):
            sig[i] = bool(reject[j])
    n_sig = sum(sig)
    return sig, f"FDR full: {n_sig}/{n}"

def sig_cluster(res):
    n = res["n_layers"]
    p_cluster = res["p_cluster"]
    sig = [False] * n
    if p_cluster < 0.05:
        for c in res["obs_clusters"]:
            for L in range(c["start"], c["end"]):
                sig[L] = True
    star = "*" if p_cluster < 0.05 else ""
    return sig, f"p_cluster={p_cluster:.3f}{star}"


# Generate figures
print("\nBuilding figures...", flush=True)
gen_fig(sig_uncorr,
        f"Neural layerwise RSA — Uncorrected ({N_PERM:,}-iter permutation)",
        "Saturated bar = single-layer permutation p < .05 (no multiple-comparison correction). pale = same.",
        OUT_BASE/"uncorrected"/"fig_neural_rsa_uncorrected")

gen_fig(sig_fdr_full,
        f"Neural layerwise RSA — Full BH-FDR ({N_PERM:,}-iter permutation)",
        "Saturated bar = BH-FDR-significant within (model, variant) across all layers; pale = uncorrected p < .05 only.",
        OUT_BASE/"fdr_full"/"fig_neural_rsa_fdr_full")

gen_fig(sig_cluster,
        f"Neural layerwise RSA — Cluster-based permutation ({N_PERM:,}-iter)",
        "Saturated bar = layer in cluster with p_cluster<.05 under max-cluster-mass permutation; pale = uncorrected p<.05 but cluster not significant.",
        OUT_BASE/"cluster"/"fig_neural_rsa_cluster")


# Summary HTML
def stars(p):
    if p < 0.001: return "***"
    if p < 0.01: return "**"
    if p < 0.05: return "*"
    return ""

rows = []
for m in MODELS:
    for v_key, v_label in VARIANTS:
        r = all_results[m][v_key]
        n_uncorr = sum(1 for p in r["p_perm"] if np.isfinite(p) and p < 0.05)
        valid_p = [p for p in r["p_perm"] if np.isfinite(p)]
        n_fdr_full = 0
        if valid_p:
            rej, _, _, _ = multipletests(valid_p, method="fdr_bh", alpha=0.05)
            n_fdr_full = int(rej.sum())
        rows.append(f"<tr><td>{MODEL_LABELS[m]}</td><td>{v_label}</td>"
                    f"<td>{r['peak_rho']:+.3f}</td><td>L{r['peak_layer']}</td>"
                    f"<td>{n_uncorr}/{r['n_layers']}</td>"
                    f"<td>{n_fdr_full}/{r['n_layers']}</td>"
                    f"<td>{r['p_cluster']:.4f}<sup>{stars(r['p_cluster'])}</sup></td></tr>")

html = f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<title>Neural RSA — {N_PERM:,} perms</title>
<style>body{{font-family:-apple-system,sans-serif;max-width:1200px;margin:1em auto;padding:1em;}}
table{{border-collapse:collapse;margin:1em 0;}}th,td{{border:1px solid #ddd;padding:6px 12px;text-align:center;}}
th{{background:#f0f0f0;}}td:first-child{{text-align:left;}}sup{{color:#c0392b;font-weight:bold;}}
.note{{color:#555;font-size:0.9em;line-height:1.5;}}</style></head><body>
<h1>Neural RSA — {N_PERM:,}-iteration permutation testing</h1>
<p class="note"><b>Method:</b> per-layer Spearman ρ between model cosine-distance RDM and human RDM,
with {N_PERM:,}-iteration entity-label permutation null. Three significance frames reported:
<b>uncorrected</b> (single-layer p<.05), <b>full BH-FDR</b> across all layers within each (model, variant),
<b>cluster-based permutation</b> (cluster-defining p<.05, max-cluster-mass null).</p>
<h2>Summary</h2>
<table><tr><th>Model</th><th>Variant</th><th>Peak ρ</th><th>Peak L</th>
<th>Uncorrected sig (n_sig/n)</th><th>FDR-full sig (n_sig/n)</th><th>p_cluster</th></tr>
{''.join(rows)}</table>
<h2>Figures</h2>
<p>See subfolders: <code>uncorrected/</code>, <code>fdr_full/</code>, <code>cluster/</code>.</p>
</body></html>"""
(OUT_BASE/"summary.html").write_text(html)
print(f"\nSaved summary: {OUT_BASE}/summary.html", flush=True)
print("\nDone.", flush=True)
