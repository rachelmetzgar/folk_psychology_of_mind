"""Shared display labels and repo-root resolution for the paper-table generators.

These map the snake_case keys stored in the parsed `.npz` matrices to the
publication labels used in the paper, and locate the repo root relative to this
file so the generators run on the shipped snapshot without absolute paths.
"""
from pathlib import Path

# github/ repo root (this file is github/code/comparisons/aies_paper_labels.py)
REPO_ROOT = Path(__file__).resolve().parents[2]

# Instruction-tuned models in paper column order, with the paper's abbreviations.
MODELS = [
    "llama2_13b_chat", "llama3_8b_instruct",
    "gemma2_2b_it", "gemma2_9b_it",
    "qwen25_7b_instruct", "qwen3_8b",
]
MODEL_ABBR = {
    "llama2_13b_chat": "L2",
    "llama3_8b_instruct": "L3",
    "gemma2_2b_it": "G2",
    "gemma2_9b_it": "G9",
    "qwen25_7b_instruct": "Q2.5",
    "qwen3_8b": "Q3",
}

ENTITY_LABELS = {
    "dead_woman": "Dead-woman",
    "frog": "Frog",
    "robot": "Robot",
    "fetus": "Fetus",
    "pvs_patient": "PVS-patient",
    "god": "God",
    "dog": "Dog",
    "chimpanzee": "Chimpanzee",
    "baby": "Baby",
    "girl": "Girl",
    "adult_woman": "Adult woman",
    "adult_man": "Adult man",
    "you_self": "Self",
}

CAPACITY_LABELS = {
    "hunger": "Hunger",
    "fear": "Fear",
    "pain": "Pain",
    "pleasure": "Pleasure",
    "rage": "Rage",
    "desire": "Desire",
    "personality": "Personality",
    "consciousness": "Consciousness",
    "pride": "Pride",
    "embarrassment": "Embarrassment",
    "joy": "Joy",
    "self_control": "Self-control",
    "morality": "Morality",
    "memory": "Memory",
    "emotion_recognition": "Emotion recog.",
    "planning": "Planning",
    "communication": "Communication",
    "thought": "Thought",
}

JUDGMENT_LABELS = {
    "destruction": "Destruction",
    "happiness": "Happiness",
    "harm": "Harm",
    "liking": "Liking",
    "punishment": "Punishment",
    "soul": "Soul",
}
