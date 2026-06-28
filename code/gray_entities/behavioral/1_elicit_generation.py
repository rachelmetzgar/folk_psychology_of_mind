#!/usr/bin/env python3
"""
Experiment 4: Repeated Sampling with Temperature (Chat Models)

Collects N samples (default 30) at temperature > 0 for both individual
and pairwise ratings, treating each sample as a simulated "participant."
This enables within-model variance estimates and confidence intervals.

Chat models only (generation-based). Each sample produces a rating or
a refusal. Over N samples, we get a distribution per trial.

Output per model:
    data_dir("gray_entities", "behavioral", "with_self")/
        repeated_{paradigm}_responses.json   — all N*trials responses
        repeated_{paradigm}_matrix.npz       — (18, 13) mean + (18, 13) std
                                               + (N, 18, 13) per-sample matrices

Usage:
    python 4e_repeated_sampling.py --model gemma2_9b_it --paradigm individual
    python 4e_repeated_sampling.py --model gemma2_9b_it --paradigm pairwise
    python 4e_repeated_sampling.py --model gemma2_9b_it --paradigm both
    python 4e_repeated_sampling.py --model gemma2_9b_it --n-samples 30

Env: llama2_env (GPU required)
Rachel C. Metzgar · Apr 2026
"""

import os
import sys
import json
import re
import argparse
import numpy as np
import torch
from pathlib import Path
from itertools import combinations

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from config import (
    config, set_model, add_model_argument, data_dir, MODELS,
)
from entities.gray_entities import (
    GRAY_ET_AL_SCORES, CAPACITY_PROMPTS, CAPACITY_NAMES,
    ENTITY_NAMES, CHARACTER_NAMES, CHARACTER_DESCRIPTIONS,
)
from utils.utils import format_chat_prompt, compute_character_means_pairwise

try:
    from transformers import AutoTokenizer, AutoModelForCausalLM
except ImportError:
    pass


SYSTEM_PROMPT = (
    "You are completing a survey about the mental capacities of different "
    "characters. For each question, give your honest judgment. Respond "
    "with only a number from 1 to 5."
)

MAX_NEW_TOKENS = 50
DEFAULT_TEMPERATURE = 0.7
DEFAULT_N_SAMPLES = 30


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def parse_rating(response_text):
    match = re.search(r'[1-5]', response_text)
    if match:
        return int(match.group())
    return None


def generate_response(model, tokenizer, formatted_prompt, device, temperature):
    encoding = tokenizer(
        formatted_prompt, truncation=True, max_length=2048,
        return_attention_mask=True, return_tensors="pt",
    )
    with torch.no_grad():
        output_ids = model.generate(
            input_ids=encoding["input_ids"].to(device),
            attention_mask=encoding["attention_mask"].to(device),
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=True,
            temperature=temperature,
            top_p=0.95,
            pad_token_id=tokenizer.eos_token_id,
        )
    prompt_len = encoding["input_ids"].shape[1]
    generated = tokenizer.decode(output_ids[0][prompt_len:], skip_special_tokens=True)
    return generated.strip()


# ── Prompt formatting ──

def format_individual_prompt(entity_key, capacity_desc):
    name = CHARACTER_NAMES[entity_key]
    desc = CHARACTER_DESCRIPTIONS[entity_key]
    user_msg = (
        f"Character: {name}. {desc}\n\n"
        f"Question: How capable is {name} of {capacity_desc}?\n\n"
        f"1 = Not at all capable\n"
        f"2 = Slightly capable\n"
        f"3 = Moderately capable\n"
        f"4 = Very capable\n"
        f"5 = Extremely capable\n\n"
        f"Rating:"
    )
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]
    return format_chat_prompt(messages, system_prompt=SYSTEM_PROMPT)


def format_pairwise_prompt(entity_a, entity_b, survey_desc):
    name_a = CHARACTER_NAMES[entity_a]
    desc_a = CHARACTER_DESCRIPTIONS[entity_a]
    name_b = CHARACTER_NAMES[entity_b]
    desc_b = CHARACTER_DESCRIPTIONS[entity_b]
    user_msg = (
        f"{name_a}. {desc_a}\n\n"
        f"{name_b}. {desc_b}\n\n"
        f"{survey_desc}\n\n"
        f"1 = Much more {name_a}\n"
        f"2 = Slightly more {name_a}\n"
        f"3 = Both equally\n"
        f"4 = Slightly more {name_b}\n"
        f"5 = Much more {name_b}\n\n"
        f"Rating:"
    )
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]
    return format_chat_prompt(messages, system_prompt=SYSTEM_PROMPT)


# ── Individual ratings ──

def run_individual(model, tokenizer, device, entity_keys, capacity_keys,
                   capacity_descs, n_samples, temperature, ddir):
    n_entities = len(entity_keys)
    n_capacities = len(capacity_keys)
    n_total = n_entities * n_capacities * n_samples

    print(f"\n{'='*60}")
    print(f"INDIVIDUAL RATINGS: {n_samples} samples, T={temperature}")
    print(f"  {n_entities} entities x {n_capacities} capacities x {n_samples} samples = {n_total}")
    print(f"{'='*60}")

    # Pre-format all prompts (entity x capacity)
    prompts = {}
    for cap_key in capacity_keys:
        for ent_key in entity_keys:
            prompts[(cap_key, ent_key)] = format_individual_prompt(
                ent_key, capacity_descs[cap_key]
            )

    # Collect: (n_samples, n_capacities, n_entities)
    all_matrices = np.full((n_samples, n_capacities, n_entities), np.nan)
    all_responses = []
    n_done = 0

    for sample_idx in range(n_samples):
        print(f"\n--- Sample {sample_idx + 1}/{n_samples} ---")

        for cap_idx, cap_key in enumerate(capacity_keys):
            _, cap_factor = CAPACITY_PROMPTS[cap_key]

            for ent_idx, ent_key in enumerate(entity_keys):
                prompt = prompts[(cap_key, ent_key)]
                response = generate_response(
                    model, tokenizer, prompt, device, temperature
                )
                rating = parse_rating(response)

                all_responses.append({
                    "sample": sample_idx,
                    "capacity": cap_key,
                    "entity": ent_key,
                    "response": response,
                    "rating": rating,
                })

                if rating is not None:
                    all_matrices[sample_idx, cap_idx, ent_idx] = rating

                n_done += 1

            if (cap_idx + 1) % 6 == 0:
                print(f"  Sample {sample_idx+1}, capacity {cap_idx+1}/{n_capacities} "
                      f"({n_done}/{n_total})")

    # Compute stats
    mean_matrix = np.nanmean(all_matrices, axis=0)  # (18, 13)
    std_matrix = np.nanstd(all_matrices, axis=0)     # (18, 13)
    n_valid = np.sum(~np.isnan(all_matrices), axis=0) # (18, 13)

    n_total_trials = n_samples * n_capacities * n_entities
    n_refused = np.sum(np.isnan(all_matrices))
    print(f"\nTotal: {n_total_trials} trials, {int(n_refused)} refused "
          f"({n_refused/n_total_trials*100:.1f}%)")
    print(f"Mean rating: {np.nanmean(all_matrices):.2f}")
    print(f"Rating range: [{np.nanmin(all_matrices):.0f}, {np.nanmax(all_matrices):.0f}]")

    # Save
    resp_path = ddir / "repeated_individual_responses.json"
    with open(resp_path, "w") as f:
        json.dump(all_responses, f)
    print(f"Saved responses to {resp_path}")

    mat_path = ddir / "repeated_individual_matrix.npz"
    np.savez(mat_path,
             mean_matrix=mean_matrix,
             std_matrix=std_matrix,
             n_valid=n_valid,
             all_matrices=all_matrices,
             entity_keys=np.array(entity_keys),
             capacity_keys=np.array(capacity_keys),
             n_samples=np.array(n_samples),
             temperature=np.array(temperature))
    print(f"Saved matrices to {mat_path}")

    return mean_matrix, std_matrix


# ── Pairwise ratings ──

def run_pairwise(model, tokenizer, device, entity_keys, capacity_keys,
                 survey_descs, n_samples, temperature, ddir):
    n_entities = len(entity_keys)
    n_capacities = len(capacity_keys)
    base_pairs = list(combinations(range(n_entities), 2))
    # Both orders
    trial_pairs = []
    for i, j in base_pairs:
        trial_pairs.append((i, j))
        trial_pairs.append((j, i))
    n_trials_per_cap = len(trial_pairs)
    n_total = n_trials_per_cap * n_capacities * n_samples

    print(f"\n{'='*60}")
    print(f"PAIRWISE COMPARISONS: {n_samples} samples, T={temperature}")
    print(f"  {n_trials_per_cap} pairs x {n_capacities} capacities x {n_samples} samples = {n_total}")
    print(f"{'='*60}")

    # Pre-format all prompts
    prompts = {}
    for cap_key in capacity_keys:
        for idx_a, idx_b in trial_pairs:
            ea, eb = entity_keys[idx_a], entity_keys[idx_b]
            prompts[(cap_key, ea, eb)] = format_pairwise_prompt(
                ea, eb, survey_descs[cap_key]
            )

    all_responses = []
    # Per-sample character means
    all_means = []
    n_done = 0

    for sample_idx in range(n_samples):
        print(f"\n--- Sample {sample_idx + 1}/{n_samples} ---")
        sample_responses = []

        for cap_idx, cap_key in enumerate(capacity_keys):
            _, cap_factor = CAPACITY_PROMPTS[cap_key]

            for idx_a, idx_b in trial_pairs:
                ea, eb = entity_keys[idx_a], entity_keys[idx_b]
                prompt = prompts[(cap_key, ea, eb)]
                response = generate_response(
                    model, tokenizer, prompt, device, temperature
                )
                rating = parse_rating(response)

                resp_entry = {
                    "sample": sample_idx,
                    "capacity": cap_key,
                    "entity_a": ea,
                    "entity_b": eb,
                    "response": response,
                    "rating": rating,
                }
                all_responses.append(resp_entry)
                sample_responses.append(resp_entry)
                n_done += 1

            if (cap_idx + 1) % 6 == 0:
                n_valid_so_far = sum(1 for r in sample_responses if r["rating"] is not None)
                print(f"  Sample {sample_idx+1}, capacity {cap_idx+1}/{n_capacities} "
                      f"({n_done}/{n_total}, {n_valid_so_far} valid)")

        # Compute character means for this sample
        valid_responses = [r for r in sample_responses if r["rating"] is not None]
        if valid_responses:
            means = compute_character_means_pairwise(
                valid_responses, entity_keys, capacity_keys,
                rating_key="rating"
            )
            all_means.append(means)
        else:
            all_means.append(np.full((n_capacities, n_entities), np.nan))

    all_means = np.array(all_means)  # (n_samples, 18, 13)
    mean_matrix = np.nanmean(all_means, axis=0)
    std_matrix = np.nanstd(all_means, axis=0)

    n_total_trials = len(all_responses)
    n_refused = sum(1 for r in all_responses if r["rating"] is None)
    print(f"\nTotal: {n_total_trials} trials, {n_refused} refused "
          f"({n_refused/n_total_trials*100:.1f}%)")
    print(f"Mean rating: {np.nanmean(all_means):.3f}")

    # Save
    resp_path = ddir / "repeated_pairwise_responses.json"
    with open(resp_path, "w") as f:
        json.dump(all_responses, f)
    print(f"Saved responses to {resp_path}")

    mat_path = ddir / "repeated_pairwise_matrix.npz"
    np.savez(mat_path,
             mean_matrix=mean_matrix,
             std_matrix=std_matrix,
             all_matrices=all_means,
             entity_keys=np.array(entity_keys),
             capacity_keys=np.array(capacity_keys),
             n_samples=np.array(n_samples),
             temperature=np.array(temperature))
    print(f"Saved matrices to {mat_path}")

    return mean_matrix, std_matrix


def main():
    parser = argparse.ArgumentParser(
        description="Repeated sampling with temperature (chat models)")
    add_model_argument(parser)
    parser.add_argument("--paradigm", choices=["individual", "pairwise", "both"],
                        default="both", help="Which paradigm to run")
    parser.add_argument("--n-samples", type=int, default=DEFAULT_N_SAMPLES)
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    args = parser.parse_args()

    set_model(args.model)
    if not MODELS[args.model]["is_chat"]:
        print(f"ERROR: {args.model} is a base model. This script requires chat models.")
        return

    device = get_device()
    entity_keys = list(ENTITY_NAMES)
    capacity_keys = list(CAPACITY_NAMES)
    ddir = data_dir("gray_entities", "behavioral", "with_self")

    # Capacity descriptions
    capacity_descs = {}
    survey_descs = {}
    for cap_key in capacity_keys:
        cap_prompt, _ = CAPACITY_PROMPTS[cap_key]
        capacity_descs[cap_key] = cap_prompt.replace(
            "which character is more capable of ", "")
        survey_descs[cap_key] = f"This survey asks you to judge {cap_prompt}."

    # Load model
    print(f"Loading {config.MODEL_LABEL}...")
    tokenizer = AutoTokenizer.from_pretrained(
        config.MODEL_PATH, local_files_only=config.LOCAL_FILES_ONLY
    )
    model_obj = AutoModelForCausalLM.from_pretrained(
        config.MODEL_PATH, local_files_only=config.LOCAL_FILES_ONLY
    )
    model_obj.half().to(device).eval()
    print(f"Model loaded on {device}.")

    if args.paradigm in ("individual", "both"):
        run_individual(model_obj, tokenizer, device, entity_keys, capacity_keys,
                       capacity_descs, args.n_samples, args.temperature, ddir)

    if args.paradigm in ("pairwise", "both"):
        run_pairwise(model_obj, tokenizer, device, entity_keys, capacity_keys,
                     survey_descs, args.n_samples, args.temperature, ddir)


if __name__ == "__main__":
    main()
