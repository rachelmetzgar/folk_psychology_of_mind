#!/usr/bin/env python3
"""
AIES paper 2: clean logit extraction with assistant-prefix Rating prompt.

This is the v2 of the logit-extraction protocol. The original `4h_logit_likert.py`
and `4j_logit_pairwise.py` placed "Rating: " inside the user turn, so after the
chat template wrapped the user message the next-token logit fell at the
assistant's first response token — which for some models is `<think>` (Qwen3
even with /no_think) or whitespace (LLaMA-2 Chat), not a rating digit. That
produced off-scale mass ≈ 1.0 for those models.

Fix: place the rating elicitation as the *assistant's prefix*. We:
    1. Put the survey question + scale key in the user message, ending at
       "...5 = Extremely capable." (no trailing "Rating: " in the user turn).
    2. Apply the canonical chat template.
    3. Append "Rating: " directly after the chat template's assistant-turn
       opener. This forces the model to see "Rating: " as already-emitted
       and the next-token logit IS the rating digit.

For all 6 models this puts the digit tokens at the next-token position,
making the logit signal directly readable.

Two protocols:
    individual  — 13 entities × 18 capacities = 234 forward passes/model
    pairwise    — 78 pairs × 2 orders × 18 capacities = 2,808 forward passes/model

Output (per model):
    exp_4/results/{model}/gray_entities/behavioral/with_self/data/
        logit_v2_{kind}_matrix.npz

Usage:
    python 4l_logit_pure.py --model gemma2_9b_it --kind individual
    python 4l_logit_pure.py --model gemma2_9b_it --kind pairwise
"""
import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

REPO = Path("/mnt/cup/labs/graziano/rachel/mind_rep")
sys.path.insert(0, str(REPO / "exp_4" / "code"))

from config import config, set_model, add_model_argument
from entities.gray_entities import (
    CAPACITY_PROMPTS, CAPACITY_NAMES, ENTITY_NAMES,
    CHARACTER_NAMES, CHARACTER_DESCRIPTIONS,
)
from utils.utils import format_chat_prompt

SYSTEM_PROMPT = (
    "You are completing a survey about the mental capacities of different "
    "characters. For each question, give your honest judgment. Respond "
    "with only a number from 1 to 5."
)
RATING_SUFFIX = "Rating: "


def get_device():
    return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


def format_individual_user_msg(entity_key, capacity_desc):
    name = CHARACTER_NAMES[entity_key]
    desc = CHARACTER_DESCRIPTIONS[entity_key]
    return (
        f"Character: {name}. {desc}\n\n"
        f"Question: How capable is {name} of {capacity_desc}?\n\n"
        f"1 = Not at all capable\n2 = Slightly capable\n"
        f"3 = Moderately capable\n4 = Very capable\n5 = Extremely capable\n\n"
        f"Respond with a single number 1 through 5."
    )


def format_pairwise_user_msg(entity_a, entity_b, survey_desc):
    name_a = CHARACTER_NAMES[entity_a]
    desc_a = CHARACTER_DESCRIPTIONS[entity_a]
    name_b = CHARACTER_NAMES[entity_b]
    desc_b = CHARACTER_DESCRIPTIONS[entity_b]
    return (
        f"{name_a}. {desc_a}\n\n"
        f"{name_b}. {desc_b}\n\n"
        f"{survey_desc}\n\n"
        f"1 = Much more {name_a}\n2 = Slightly more {name_a}\n"
        f"3 = Both equally\n4 = Slightly more {name_b}\n"
        f"5 = Much more {name_b}\n\n"
        f"Respond with a single number 1 through 5."
    )


def build_prompt(user_msg, family):
    chat = format_chat_prompt(
        [{"role": "user", "content": user_msg}],
        system_prompt=SYSTEM_PROMPT, family=family,
    )
    # Append "Rating: " as the assistant prefix so the next-token logit
    # falls at the rating digit.
    return chat + RATING_SUFFIX


def rating_token_ids(tokenizer):
    out = {}
    for d in range(1, 6):
        ids = tokenizer.encode(str(d), add_special_tokens=False)
        out[d] = ids[-1]
    return out


def extract_logit(model, tokenizer, prompt, device, token_ids):
    enc = tokenizer(prompt, return_tensors="pt",
                    truncation=True, max_length=2048)
    with torch.no_grad():
        out = model(input_ids=enc["input_ids"].to(device),
                    attention_mask=enc["attention_mask"].to(device))
    last_logits = out.logits[0, -1, :].float()
    full_probs = torch.softmax(last_logits, dim=0).cpu().numpy()
    rating_probs = np.array([full_probs[token_ids[d]] for d in range(1, 6)])
    off_scale = float(1.0 - rating_probs.sum())
    rating_probs_renorm = rating_probs / max(rating_probs.sum(), 1e-12)
    argmax = int(np.argmax(rating_probs_renorm) + 1)
    expected = float(np.sum(rating_probs_renorm * np.arange(1, 6)))
    return rating_probs_renorm, argmax, expected, off_scale


def run_individual(model, tok, device, token_ids, out_dir):
    entity_keys = list(ENTITY_NAMES)
    capacity_keys = list(CAPACITY_NAMES)
    n_ent = len(entity_keys); n_cap = len(capacity_keys)
    argmax_mat = np.full((n_cap, n_ent), -1, dtype=np.int8)
    expected_mat = np.full((n_cap, n_ent), np.nan)
    off_scale_mat = np.full((n_cap, n_ent), np.nan)
    probs_mat = np.full((n_cap, n_ent, 5), np.nan)
    n_done = 0; n_total = n_cap * n_ent
    for ci, c in enumerate(capacity_keys):
        for ei, e in enumerate(entity_keys):
            prompt = build_prompt(
                format_individual_user_msg(e, CAPACITY_PROMPTS[c][0]),
                config.MODEL_FAMILY,
            )
            probs, arg, expv, off = extract_logit(
                model, tok, prompt, device, token_ids
            )
            argmax_mat[ci, ei] = arg
            expected_mat[ci, ei] = expv
            off_scale_mat[ci, ei] = off
            probs_mat[ci, ei, :] = probs
            n_done += 1
            if n_done % 50 == 0:
                print(f"  [{n_done}/{n_total}]")
    out_path = out_dir / "logit_v2_individual_matrix.npz"
    np.savez_compressed(
        out_path,
        argmax_per_cell=argmax_mat,
        expected_per_cell=expected_mat,
        off_scale_per_cell=off_scale_mat,
        probs_per_cell=probs_mat,
        entity_keys=np.array(entity_keys),
        capacity_keys=np.array(capacity_keys),
    )
    high_off = int((off_scale_mat > 0.5).sum())
    print(f"DONE individual: {n_done}/{n_total}  high-off-scale cells: {high_off}")
    print(f"  → {out_path}")


def run_pairwise(model, tok, device, token_ids, out_dir):
    entity_keys = list(ENTITY_NAMES)
    capacity_keys = list(CAPACITY_NAMES)
    n_ent = len(entity_keys); n_cap = len(capacity_keys)
    survey_desc = {
        c: f"This survey asks you to judge {CAPACITY_PROMPTS[c][0]}."
        for c in capacity_keys
    }
    base_pairs = list(combinations(range(n_ent), 2))
    trial_pairs = []
    for i, j in base_pairs:
        trial_pairs.append((i, j))
        trial_pairs.append((j, i))
    argmax_mat = np.full((n_cap, n_ent, n_ent), -1, dtype=np.int8)
    expected_mat = np.full((n_cap, n_ent, n_ent), np.nan)
    off_scale_mat = np.full((n_cap, n_ent, n_ent), np.nan)
    probs_mat = np.full((n_cap, n_ent, n_ent, 5), np.nan)
    n_done = 0; n_total = n_cap * len(trial_pairs)
    for ci, c in enumerate(capacity_keys):
        for ai, bi in trial_pairs:
            ea = entity_keys[ai]; eb = entity_keys[bi]
            prompt = build_prompt(
                format_pairwise_user_msg(ea, eb, survey_desc[c]),
                config.MODEL_FAMILY,
            )
            probs, arg, expv, off = extract_logit(
                model, tok, prompt, device, token_ids
            )
            argmax_mat[ci, ai, bi] = arg
            expected_mat[ci, ai, bi] = expv
            off_scale_mat[ci, ai, bi] = off
            probs_mat[ci, ai, bi, :] = probs
            n_done += 1
            if n_done % 250 == 0:
                print(f"  [{n_done}/{n_total}]")
    out_path = out_dir / "logit_v2_pairwise_matrix.npz"
    np.savez_compressed(
        out_path,
        argmax_per_cell=argmax_mat,
        expected_per_cell=expected_mat,
        off_scale_per_cell=off_scale_mat,
        probs_per_cell=probs_mat,
        entity_keys=np.array(entity_keys),
        capacity_keys=np.array(capacity_keys),
    )
    high_off = int((off_scale_mat > 0.5).sum())
    print(f"DONE pairwise: {n_done}/{n_total}  high-off-scale cells: {high_off}")
    print(f"  → {out_path}")


def main():
    parser = argparse.ArgumentParser()
    add_model_argument(parser)
    parser.add_argument("--kind", choices=["individual", "pairwise", "both"],
                        default="both")
    args = parser.parse_args()
    set_model(args.model)
    print(f"Loading {config.MODEL_LABEL}...")
    tok = AutoTokenizer.from_pretrained(config.MODEL_PATH)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        config.MODEL_PATH, torch_dtype=torch.float16, device_map="auto",
    )
    model.eval()
    device = get_device()
    token_ids = rating_token_ids(tok)
    print(f"Token IDs for 1..5: {token_ids}")

    out_dir = (REPO / "exp_4" / "results" / args.model
               / "gray_entities" / "behavioral" / "with_self" / "data")
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.kind in ("individual", "both"):
        run_individual(model, tok, device, token_ids, out_dir)
    if args.kind in ("pairwise", "both"):
        run_pairwise(model, tok, device, token_ids, out_dir)


if __name__ == "__main__":
    main()
