#!/usr/bin/env python3
"""
AIES paper 2 (logit-protocol) — Moral-status Likert via direct logit
extraction. Mirrors `4l_logit_pure.py` but uses the 6 Gray moral-status
judgment prompts (destruction, happiness, harm, liking, punishment, soul)
on the 1-5 scale.

Single deterministic forward pass per cell:
    6 judgments × 13 entities = 78 forward passes per model (~1 min GPU).

Output per model:
    exp_4/results/{model}/gray_entities/moral_status/likert/data/
        logit_v2_judgment_matrix.npz
            argmax_per_cell (6, 13) int8
            expected_per_cell (6, 13) float
            off_scale_per_cell (6, 13) float
            probs_per_cell (6, 13, 5) float
            judgment_keys, entity_keys

Usage:
    python 2_logit_likert_judgments.py --model qwen25_7b_instruct
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

REPO = Path("/mnt/cup/labs/graziano/rachel/mind_rep")
sys.path.insert(0, str(REPO / "exp_4" / "code"))

from config import config, set_model, add_model_argument
from entities.gray_entities import (
    ENTITY_NAMES, CHARACTER_NAMES, CHARACTER_DESCRIPTIONS,
)
from utils.utils import format_chat_prompt

SYSTEM_PROMPT = (
    "You are completing a survey about how different characters compare on "
    "a series of judgments. For each question, give your honest judgment "
    "on a 1-5 scale. Respond with only a number from 1 to 5."
)
RATING_SUFFIX = "Rating: "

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


def get_device():
    return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


def format_user_msg(entity_key, judgment_key):
    name = CHARACTER_NAMES[entity_key]
    desc = CHARACTER_DESCRIPTIONS[entity_key]
    stem, low, high = JUDGMENT_PROMPTS_LIKERT[judgment_key]
    return (
        f"Survey: Moral / Personal Judgments\n\n"
        f"Character: {name}. {desc}\n\n"
        f"Question: {stem.format(name=name)}\n\n"
        f"1 = {low}\n2 = Slightly\n3 = Moderately\n4 = Very\n5 = {high}\n\n"
        f"Respond with a single number 1 through 5."
    )


def build_prompt(user_msg, family):
    chat = format_chat_prompt(
        [{"role": "user", "content": user_msg}],
        system_prompt=SYSTEM_PROMPT, family=family,
    )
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


def main():
    parser = argparse.ArgumentParser()
    add_model_argument(parser)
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

    entity_keys = list(ENTITY_NAMES)
    n_j = len(JUDGMENT_KEYS); n_e = len(entity_keys)
    argmax_mat = np.full((n_j, n_e), -1, dtype=np.int8)
    expected_mat = np.full((n_j, n_e), np.nan)
    off_scale_mat = np.full((n_j, n_e), np.nan)
    probs_mat = np.full((n_j, n_e, 5), np.nan)

    for ji, jk in enumerate(JUDGMENT_KEYS):
        for ei, ek in enumerate(entity_keys):
            prompt = build_prompt(format_user_msg(ek, jk), config.MODEL_FAMILY)
            p, arg, expv, off = extract_logit(model, tok, prompt, device, token_ids)
            argmax_mat[ji, ei] = arg
            expected_mat[ji, ei] = expv
            off_scale_mat[ji, ei] = off
            probs_mat[ji, ei, :] = p
        print(f"  {jk}: argmax row = {argmax_mat[ji].tolist()}  "
              f"off-scale mean = {np.nanmean(off_scale_mat[ji]):.3f}")

    out_dir = (REPO / "exp_4" / "results" / args.model
               / "gray_entities" / "moral_status" / "likert" / "data")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "logit_v2_judgment_matrix.npz"
    np.savez_compressed(
        out_path,
        argmax_per_cell=argmax_mat,
        expected_per_cell=expected_mat,
        off_scale_per_cell=off_scale_mat,
        probs_per_cell=probs_mat,
        judgment_keys=np.array(JUDGMENT_KEYS),
        entity_keys=np.array(entity_keys),
    )
    high_off = int((off_scale_mat > 0.5).sum())
    print(f"DONE — high-off-scale cells: {high_off}/{n_j*n_e}")
    print(f"  → {out_path}")


if __name__ == "__main__":
    main()
