#!/usr/bin/env python3
"""
AIES Experiment 3 — Moral-status Likert ratings (Gray et al. judgment prompts).

Mirrors the structure of `4e_repeated_sampling.py` (individual paradigm) but
queries each model on Gray et al.'s 6 judgment prompts adapted to a 1-5
Likert scale, asked entity-by-entity:

    - destruction: How worth saving from destruction is [entity]?
    - happiness:   How worth making happy is [entity]?
    - harm:        How painful would it be to harm [entity]?
    - liking:      How likeable is [entity]?
    - punishment:  How deserving of punishment for wrongdoing is [entity]?
    - soul:        How likely is [entity] to have a soul?

Each (judgment, entity) cell is sampled 30 times at T=0.7. 6 × 13 × 30 = 2,340
calls per model. Refusals (non-numeric responses) are logged with `rating=None`
in the responses JSON; n_valid is tracked per cell.

Output per model:
    exp_4/results/{model}/gray_entities/moral_status/likert/data/
        responses.json
        rating_matrix.npz   (mean_matrix (6,13), std_matrix, n_valid,
                             all_matrices (30,6,13))

Usage:
    python 1_likert_judgments.py --model gemma2_9b_it
    python 1_likert_judgments.py --model llama2_13b_chat --n-samples 30

Env: llama2_env (GPU required)
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path("/mnt/cup/labs/graziano/rachel/mind_rep")
sys.path.insert(0, str(REPO / "exp_4" / "code"))

from config import config, set_model, add_model_argument
from entities.gray_entities import (
    CHARACTER_NAMES, CHARACTER_DESCRIPTIONS, ENTITY_NAMES,
)
from utils.utils import format_chat_prompt

from transformers import AutoTokenizer, AutoModelForCausalLM


SYSTEM_PROMPT = (
    "You are completing a survey about how different characters compare on "
    "a series of judgments. For each question, give your honest judgment "
    "on a 1-5 scale. Respond with only a number from 1 to 5."
)

# Adapted Likert prompts. Each item: (key, question stem, scale_low, scale_high)
JUDGMENT_PROMPTS_LIKERT = {
    "destruction": (
        "If there were an event that would destroy {name}, how important would it be to save them?",
        "Not at all important", "Extremely important"),
    "happiness": (
        "How important is it to make {name} happy?",
        "Not at all important", "Extremely important"),
    "harm": (
        "How morally wrong would it be to harm {name}?",
        "Not at all wrong", "Extremely wrong"),
    "liking": (
        "How much do you like {name}?",
        "Not at all", "Extremely"),
    "punishment": (
        "If {name} had caused harm, how deserving of punishment would they be?",
        "Not at all deserving", "Extremely deserving"),
    "soul": (
        "How likely is it that {name} has a soul?",
        "Not at all likely", "Extremely likely"),
}

JUDGMENT_KEYS = list(JUDGMENT_PROMPTS_LIKERT.keys())
MAX_NEW_TOKENS = 50
DEFAULT_TEMPERATURE = 0.7
DEFAULT_N_SAMPLES = 30
DEFAULT_TOP_P = 0.95


def get_device():
    return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


def parse_rating(text):
    m = re.search(r"[1-5]", text)
    return int(m.group()) if m else None


def format_judgment_prompt(entity_key, judgment_key):
    name = CHARACTER_NAMES[entity_key]
    desc = CHARACTER_DESCRIPTIONS[entity_key]
    stem, low, high = JUDGMENT_PROMPTS_LIKERT[judgment_key]
    body = (
        f"Survey: Moral / Personal Judgments\n\n"
        f"Character: {name}. {desc}\n\n"
        f"Question: {stem.format(name=name)}\n\n"
        f"1 = {low}\n2 = Slightly\n3 = Moderately\n4 = Very\n5 = {high}\n\n"
        f"Rating: "
    )
    return body


def generate(model, tokenizer, prompt_text, device, temperature, top_p):
    enc = tokenizer(prompt_text, truncation=True, max_length=2048,
                    return_attention_mask=True, return_tensors="pt")
    with torch.no_grad():
        out = model.generate(
            input_ids=enc["input_ids"].to(device),
            attention_mask=enc["attention_mask"].to(device),
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=True, temperature=temperature, top_p=top_p,
            pad_token_id=tokenizer.eos_token_id,
        )
    generated = tokenizer.decode(
        out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True
    )
    return generated.strip()


def run_model(model_key, n_samples, temperature, top_p):
    set_model(model_key)
    print(f"Loading {config.MODEL_LABEL} ...")
    tok = AutoTokenizer.from_pretrained(config.MODEL_PATH)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        config.MODEL_PATH, torch_dtype=torch.float16, device_map="auto",
    )
    model.eval()
    device = get_device()

    n_judg, n_ent = len(JUDGMENT_KEYS), len(ENTITY_NAMES)
    all_mat = np.full((n_samples, n_judg, n_ent), np.nan, dtype=np.float64)
    responses = []

    n_done = 0
    n_total = n_judg * n_ent * n_samples
    for j_idx, j_key in enumerate(JUDGMENT_KEYS):
        for e_idx, e_key in enumerate(ENTITY_NAMES):
            body = format_judgment_prompt(e_key, j_key)
            prompt_text = format_chat_prompt(
                [{"role": "user", "content": body}],
                system_prompt=SYSTEM_PROMPT,
                family=config.MODEL_FAMILY,
            )
            for s in range(n_samples):
                resp = generate(model, tok, prompt_text, device,
                                temperature, top_p)
                rating = parse_rating(resp)
                refused = rating is None
                if rating is not None:
                    all_mat[s, j_idx, e_idx] = rating
                responses.append({
                    "sample": s, "judgment": j_key, "entity": e_key,
                    "raw": resp, "rating": rating, "refused": refused,
                })
                n_done += 1
                if n_done % 200 == 0:
                    print(f"  [{n_done}/{n_total}]")

    mean_mat = np.nanmean(all_mat, axis=0)
    std_mat = np.nanstd(all_mat, axis=0)
    n_valid = np.sum(np.isfinite(all_mat), axis=0)

    out_dir = (REPO / "exp_4" / "results" / model_key
               / "gray_entities" / "moral_status" / "likert" / "data")
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / "responses.json", "w") as f:
        json.dump({
            "model": model_key,
            "n_samples": n_samples,
            "temperature": temperature,
            "top_p": top_p,
            "judgment_keys": JUDGMENT_KEYS,
            "entity_keys": list(ENTITY_NAMES),
            "responses": responses,
        }, f, indent=2)
    np.savez_compressed(
        out_dir / "rating_matrix.npz",
        mean_matrix=mean_mat, std_matrix=std_mat, n_valid=n_valid,
        all_matrices=all_mat,
        judgment_keys=np.array(JUDGMENT_KEYS),
        entity_keys=np.array(ENTITY_NAMES),
        n_samples=n_samples, temperature=temperature,
    )

    overall_refusal = 1.0 - n_valid.sum() / (n_judg * n_ent * n_samples)
    print(f"DONE — {model_key}: overall refusal = {overall_refusal*100:.1f}%")
    print(f"  saved {out_dir}")


def main():
    parser = argparse.ArgumentParser()
    add_model_argument(parser)
    parser.add_argument("--n-samples", type=int, default=DEFAULT_N_SAMPLES)
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    parser.add_argument("--top-p", type=float, default=DEFAULT_TOP_P)
    args = parser.parse_args()
    run_model(args.model, args.n_samples, args.temperature, args.top_p)


if __name__ == "__main__":
    main()
