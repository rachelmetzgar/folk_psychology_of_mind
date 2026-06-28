#!/usr/bin/env python3
"""
Re-parse all generation-stage responses with the smart parser
(exp_4/code/utils/smart_parser.py) and rebuild downstream matrices
under *new* filenames with a `_smartparse` suffix.

Original `*_responses.json` and `*_matrix.npz` files are READ ONLY and
never modified — they contain the canonical LLM outputs.

Outputs (per model, under exp_4/results/{model}/gray_entities/):
    behavioral/with_self/data/
        repeated_individual_responses_smartparse.json
        repeated_individual_matrix_smartparse.npz
        pairwise_n30_responses_smartparse.json
        pairwise_n30_matrix_smartparse.npz
        pairwise_character_means_refusal_aware_smartparse.npz
    moral_status/likert/data/
        responses_smartparse.json
        rating_matrix_smartparse.npz

Cross-model summary: exp_4/writeup/folk_psychology/figures/smartparse_audit_summary.csv

Env: behavior_env (login node, CPU only). ~3 min wall-clock total.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path("/mnt/cup/labs/graziano/rachel/mind_rep")
sys.path.insert(0, str(REPO / "exp_4" / "code" / "utils"))
from smart_parser import smart_parse_rating

MODELS = [
    "llama2_13b_chat", "llama3_8b_instruct",
    "gemma2_2b_it", "gemma2_9b_it",
    "qwen25_7b_instruct", "qwen3_8b",
]

WIN_SHARE_A = {1: 1.0, 2: 0.75, 3: 0.5, 4: 0.25, 5: 0.0}


def _old_rating(r):
    """Parse the canonical 'rating' field as int, or None for refusals."""
    v = r.get("rating")
    if v is None or v == "" or v == "None":
        return None
    try:
        n = int(v)
        return n if 1 <= n <= 5 else None
    except (TypeError, ValueError):
        return None


def reparse_likert(model: str, audit: dict):
    """Likert (individual) — rebuild matrix from raw responses."""
    base = REPO / "exp_4" / "results" / model / "gray_entities" / "behavioral" / "with_self" / "data"
    in_resp = base / "repeated_individual_responses.json"
    in_mat = base / "repeated_individual_matrix.npz"
    out_resp = base / "repeated_individual_responses_smartparse.json"
    out_mat = base / "repeated_individual_matrix_smartparse.npz"

    responses = json.load(open(in_resp))
    d = np.load(in_mat, allow_pickle=True)
    entity_keys = list(d["entity_keys"])
    capacity_keys = list(d["capacity_keys"])
    n_samples = int(d["n_samples"])
    temperature = float(d["temperature"])
    n_caps = len(capacity_keys)
    n_ent = len(entity_keys)

    all_mat = np.full((n_samples, n_caps, n_ent), np.nan)
    out_responses = []
    n_chg = n_lost = n_gain = 0
    for r in responses:
        txt = r.get("response") or ""
        old = _old_rating(r)
        new = smart_parse_rating(txt)
        out = {**r, "smart_rating": new}
        out_responses.append(out)
        if old != new:
            n_chg += 1
            if old is not None and new is None:
                n_lost += 1
            if old is None and new is not None:
                n_gain += 1
        # Place into matrix (Likert schema uses 'entity' and 'sample')
        ek = r.get("entity") or r.get("entity_key")
        ck = r.get("capacity")
        s = r.get("sample") if r.get("sample") is not None else r.get("sample_idx")
        if (ek in entity_keys) and (ck in capacity_keys) and (s is not None) and (new is not None):
            ei = entity_keys.index(ek)
            ci = capacity_keys.index(ck)
            si = int(s)
            if 0 <= si < n_samples:
                all_mat[si, ci, ei] = new

    with np.errstate(invalid="ignore"):
        mean_matrix = np.nanmean(all_mat, axis=0)
        std_matrix = np.nanstd(all_mat, axis=0, ddof=1)
    n_valid = np.sum(np.isfinite(all_mat), axis=0)

    json.dump(out_responses, open(out_resp, "w"), indent=1)
    np.savez_compressed(
        out_mat,
        mean_matrix=mean_matrix,
        std_matrix=std_matrix,
        n_valid=n_valid,
        all_matrices=all_mat,
        entity_keys=np.array(entity_keys),
        capacity_keys=np.array(capacity_keys),
        n_samples=n_samples,
        temperature=temperature,
    )
    audit.append([model, "likert", len(responses), n_chg, n_lost, n_gain])
    print(f"  [likert]   {model}: {len(responses)} trials, {n_chg} changed ({n_lost} → refusal, {n_gain} → rated)")


def reparse_pairwise(model: str, audit: list):
    """Pairwise — rebuild per-cell matrix AND refusal-aware win-rate matrix."""
    base = REPO / "exp_4" / "results" / model / "gray_entities" / "behavioral" / "with_self" / "data"
    in_resp = base / "pairwise_n30_responses.json"
    in_mat = base / "pairwise_n30_matrix.npz"
    out_resp = base / "pairwise_n30_responses_smartparse.json"
    out_mat = base / "pairwise_n30_matrix_smartparse.npz"
    out_winrate = base / "pairwise_character_means_refusal_aware_smartparse.npz"

    responses = json.load(open(in_resp))
    d = np.load(in_mat, allow_pickle=True)
    entity_keys = list(d["entity_keys"])
    capacity_keys = list(d["capacity_keys"])
    n_samples = int(d["n_samples"])
    temperature = float(d["temperature"])
    n_caps = len(capacity_keys)
    n_ent = len(entity_keys)

    # Per-sample (cap, A, B) rating
    all_mat = np.full((n_samples, n_caps, n_ent, n_ent), np.nan)
    out_responses = []
    n_chg = n_lost = n_gain = 0
    for r in responses:
        txt = r.get("response") or ""
        old = _old_rating(r)
        new = smart_parse_rating(txt)
        out = {**r, "smart_rating": new}
        out_responses.append(out)
        if old != new:
            n_chg += 1
            if old is not None and new is None:
                n_lost += 1
            if old is None and new is not None:
                n_gain += 1
        ea = r.get("entity_a"); eb = r.get("entity_b")
        ck = r.get("capacity"); s = r.get("sample")
        if (ea in entity_keys and eb in entity_keys and ck in capacity_keys
                and s is not None and new is not None):
            ai = entity_keys.index(ea); bi = entity_keys.index(eb)
            ci = capacity_keys.index(ck); si = int(s)
            if 0 <= si < n_samples:
                all_mat[si, ci, ai, bi] = new

    mean_rating = np.nanmean(all_mat, axis=0)
    n_valid_per_cell = np.sum(np.isfinite(all_mat), axis=0)

    # Refusal-aware win-rate aggregation (mirror 4k_n30_aggregate_to_winrate.py)
    win_sum = np.zeros((n_caps, n_ent))
    n_valid_agg = np.zeros((n_caps, n_ent), dtype=int)
    n_refused_agg = np.zeros((n_caps, n_ent), dtype=int)
    for ci in range(n_caps):
        for ai in range(n_ent):
            for bi in range(n_ent):
                if ai == bi:
                    continue
                for si in range(n_samples):
                    r = all_mat[si, ci, ai, bi]
                    if np.isnan(r):
                        # Only count refusal if a generation slot was attempted
                        # (we assume all sample slots were attempted; matches 4k)
                        n_refused_agg[ci, ai] += 1
                        n_refused_agg[ci, bi] += 1
                        continue
                    rating = int(r)
                    if rating not in WIN_SHARE_A:
                        n_refused_agg[ci, ai] += 1
                        n_refused_agg[ci, bi] += 1
                        continue
                    share_a = WIN_SHARE_A[rating]
                    win_sum[ci, ai] += share_a
                    win_sum[ci, bi] += 1.0 - share_a
                    n_valid_agg[ci, ai] += 1
                    n_valid_agg[ci, bi] += 1
    with np.errstate(invalid="ignore", divide="ignore"):
        means_winrate = np.where(n_valid_agg > 0, win_sum / n_valid_agg, np.nan)
    n_total = n_valid_agg + n_refused_agg
    with np.errstate(invalid="ignore", divide="ignore"):
        entity_refusal_rate = n_refused_agg.sum(axis=0) / np.maximum(n_total.sum(axis=0), 1)
        capacity_refusal_rate = n_refused_agg.sum(axis=1) / np.maximum(n_total.sum(axis=1), 1)

    json.dump(out_responses, open(out_resp, "w"), indent=1)
    np.savez_compressed(
        out_mat,
        mean_rating=mean_rating,
        n_valid=n_valid_per_cell,
        all_ratings=all_mat,
        entity_keys=np.array(entity_keys),
        capacity_keys=np.array(capacity_keys),
        n_samples=n_samples,
        temperature=temperature,
    )
    np.savez_compressed(
        out_winrate,
        means_winrate=means_winrate,
        n_valid=n_valid_agg,
        n_refused=n_refused_agg,
        n_total=n_total,
        entity_refusal_rate=entity_refusal_rate,
        capacity_refusal_rate=capacity_refusal_rate,
        entity_keys=np.array(entity_keys),
        capacity_keys=np.array(capacity_keys),
        n_samples_per_cell=n_samples,
    )
    audit.append([model, "pairwise", len(responses), n_chg, n_lost, n_gain])
    print(f"  [pairwise] {model}: {len(responses)} trials, {n_chg} changed ({n_lost} → refusal, {n_gain} → rated)")


def reparse_moral(model: str, audit: list):
    """Moral-status (Likert) — rebuild rating_matrix from raw responses."""
    base = REPO / "exp_4" / "results" / model / "gray_entities" / "moral_status" / "likert" / "data"
    in_resp = base / "responses.json"
    in_mat = base / "rating_matrix.npz"
    out_resp = base / "responses_smartparse.json"
    out_mat = base / "rating_matrix_smartparse.npz"
    if not in_resp.exists() or not in_mat.exists():
        print(f"  [moral]    {model}: SKIPPED (missing inputs)")
        return

    bundle = json.load(open(in_resp))
    d = np.load(in_mat, allow_pickle=True)
    entity_keys = list(d["entity_keys"])
    judgment_keys = list(d["judgment_keys"])
    n_samples = int(d["n_samples"])
    temperature = float(d["temperature"])
    n_jdg = len(judgment_keys); n_ent = len(entity_keys)

    all_mat = np.full((n_samples, n_jdg, n_ent), np.nan)
    out_responses = []
    n_chg = n_lost = n_gain = 0
    for r in bundle["responses"]:
        txt = r.get("raw") or ""
        # Old rating may live in 'rating' (string) field
        old_raw = r.get("rating")
        try:
            old = int(old_raw) if old_raw not in (None, "", "None") else None
            if old is not None and not (1 <= old <= 5):
                old = None
        except (TypeError, ValueError):
            old = None
        new = smart_parse_rating(txt)
        out = {**r, "smart_rating": new}
        out_responses.append(out)
        if old != new:
            n_chg += 1
            if old is not None and new is None: n_lost += 1
            if old is None and new is not None: n_gain += 1
        ek = r.get("entity"); jk = r.get("judgment"); s = r.get("sample")
        if (ek in entity_keys and jk in judgment_keys and s is not None and new is not None):
            ei = entity_keys.index(ek); ji = judgment_keys.index(jk); si = int(s)
            if 0 <= si < n_samples:
                all_mat[si, ji, ei] = new
    with np.errstate(invalid="ignore"):
        mean_matrix = np.nanmean(all_mat, axis=0)
        std_matrix = np.nanstd(all_mat, axis=0, ddof=1)
    n_valid = np.sum(np.isfinite(all_mat), axis=0)

    out_bundle = {**bundle, "responses": out_responses}
    json.dump(out_bundle, open(out_resp, "w"), indent=1)
    np.savez_compressed(
        out_mat,
        mean_matrix=mean_matrix,
        std_matrix=std_matrix,
        n_valid=n_valid,
        all_matrices=all_mat,
        judgment_keys=np.array(judgment_keys),
        entity_keys=np.array(entity_keys),
        n_samples=n_samples,
        temperature=temperature,
    )
    audit.append([model, "moral", len(bundle["responses"]), n_chg, n_lost, n_gain])
    print(f"  [moral]    {model}: {len(bundle['responses'])} trials, {n_chg} changed ({n_lost} → refusal, {n_gain} → rated)")


def main():
    audit = [["model", "stage", "n_trials", "n_changed", "n_was_rated_now_refused", "n_was_refused_now_rated"]]
    for m in MODELS:
        print(f"\n=== {m} ===")
        reparse_likert(m, audit)
        reparse_pairwise(m, audit)
        reparse_moral(m, audit)
    out_csv = REPO / "exp_4" / "writeup" / "folk_psychology" / "figures" / "smartparse_audit_summary.csv"
    with open(out_csv, "w", newline="") as f:
        csv.writer(f).writerows(audit)
    print(f"\nAudit summary → {out_csv}")


if __name__ == "__main__":
    main()
