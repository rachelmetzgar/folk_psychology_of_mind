# Folk Psychological Structure of Mind Predicts Moral Judgments in Large Language Models

Code, results, and figures for a study of the folk-psychological structure of
mind in large language models (Metzgar, Princeton University).

The study asks whether six instruction-tuned LLMs across three architectural
families inherit the two-factor Experience / Agency structure of human folk
psychology documented by Gray, Gray, and Wegner (2007), and whether the
structure they show in explicit mind attributions (a) is also carried in their
internal representations and (b) predicts their downstream moral-status
judgments. It comprises three experiments, reported as **Figures 1–3** and
**Tables 1–7**.

## Experiments → figures and tables

| Item | What | Produced by |
|---|---|---|
| **Fig. 1** | Human reference geometry (Gray et al. 2007) | `results/figures/reference/fig1_gray_2007_published.png` |
| **Fig. 2** | Per-model 2-D mind-perception spaces (generation vs logit) | `code/comparisons/aies_fig2_mind_spaces.py` |
| **Fig. 3** | Layerwise neural RDM–RSA (uncorrected permutation p) | `code/comparisons/aies_neural_rsa_10k_perms.py` |
| **Table 1** | Exp 1 per-entity / per-capacity refusal rates | `code/comparisons/aies_refusal_tables.py` |
| **Table 2** | Exp 1 axis-alignment 2×2 Pearson correlations | `code/comparisons/aies_axis_alignment.py` |
| **Table 3** | Exp 1 orthogonal Procrustes alignment | `code/comparisons/aies_procrustes_table.py` |
| **Table 4** | Exp 3 moral-status judgment prompts | `code/comparisons/aies_moral_prompts_comparison.py` |
| **Table 5** | Exp 3 per-entity / per-judgment refusal rates | `code/comparisons/aies_refusal_tables.py` |
| **Table 6** | Exp 3 mind→moral Pearson r per (model, mind-dim, judgment) | `code/comparisons/aies_mind_moral_summary_tables.py` |
| **Table 7** | Exp 3 mind→moral r grouped by Gray's moral typology | `code/comparisons/aies_mind_moral_summary_tables.py` |

## Repository layout

```
github/
├── code/                       Python source for all three experiments
│   ├── entities/               Gray-Appendix entities, capacities, icons
│   │   ├── gray_entities.py    HumanCoords + capacity prompts (E/A factor tags)
│   │   ├── characters.py       Verbatim Gray Appendix A character descriptions
│   │   ├── entity_icons/       Gray-style entity icons used in Fig. 2
│   │   └── gray2007.txt        Source extract from Gray et al. 2007
│   ├── utils/                  Shared utilities
│   │   ├── smart_parser.py     1–5 Likert parser with noise-context filtering
│   │   ├── utils.py            Human-RDM builders (2D Euclidean / 1D abs-diff)
│   │   └── report_utils.py     Model labels & color palette
│   ├── gray_entities/
│   │   ├── behavioral/         Exp 1 elicitation
│   │   │   ├── 1_elicit_generation.py    n=30 Likert samples at T=0.7
│   │   │   └── 2_elicit_logit.py         deterministic logit-readout protocol
│   │   ├── neural/             Exp 2 activation extraction
│   │   │   └── 1_extract_entity_representations.py
│   │   └── moral_status/       Exp 3 elicitation + analysis
│   │       ├── 1_likert_judgments.py     n=30 moral-status samples
│   │       ├── 2_logit_likert_judgments.py
│   │       └── 6_correlate_with_mind.py  10k-perm Pearson r per cell
│   ├── comparisons/            Cross-model aggregation, RSA, figures, tables
│   │   ├── aies_paper_labels.py          Shared display labels (table generators)
│   │   ├── aies_axis_alignment.py        Axis-alignment 2×2 + Procrustes (Tables 2, 3)
│   │   ├── aies_procrustes_table.py      Procrustes LaTeX (Table 3)
│   │   ├── aies_refusal_tables.py        Refusal-rate LaTeX (Tables 1, 5)
│   │   ├── aies_fig2_mind_spaces.py      Combined mind-space figure (Fig. 2)
│   │   ├── aies_fig_logit_mind_spaces.py Logit per-entity coords (used by axis alignment)
│   │   ├── aies_mind_space_icons.py      Icon-plotting helper for Fig. 2
│   │   ├── aies_neural_rsa_10k_perms.py  Exp 2 layerwise 10k-perm Spearman ρ (Fig. 3)
│   │   ├── aies_parser_config.py         Canonical (smart-parse) matrix filenames
│   │   ├── aies_smart_reparse.py         Build smart-parsed matrices from raw responses
│   │   ├── aies_mind_moral_summary_tables.py    Exp 3 summary tables (Tables 6, 7)
│   │   ├── aies_mind_moral_html_summary.py      Exp 3 self-contained HTML
│   │   ├── aies_moral_per_entity_ratings.py     Exp 3 per-cell rating tables
│   │   ├── aies_moral_prompts_comparison.py     Judgment-prompt table (Table 4)
│   │   ├── aies_per_entity_score_tables.py      Per-entity score tables (supplementary)
│   │   └── aies_refusal_audit_for_paper.py      Sampled refusal examples (discussion)
│   └── slurm/                  SLURM submission wrappers
│       ├── aies_axis_alignment.sh
│       ├── aies_neural_rsa_10k_perms.sh
│       └── aies_moral_status_correlations.sh
├── data/                       Generation outputs and parsed matrices
│   ├── exp1_behavioral/
│   │   ├── raw/{model}/        Raw 18-capacity × 13-entity × 30-sample JSONs (generation)
│   │   └── parsed_matrices/{model}/  Smart-parsed .npz matrices + logit v2 expected values
│   ├── exp2_neural/{model}/    Layerwise final-token hidden-state matrices for each entity
│   └── exp3_moral/
│       ├── raw/{model}/        Raw 6-judgment × 13-entity × 30-sample JSONs (generation)
│       └── parsed_matrices/{model}/  Smart-parsed .npz + logit v2 expected values
└── results/                    Analysis outputs, paper figures, and LaTeX tables
    ├── exp1_behavioral/        Axis alignment, Procrustes, refusal rates, per-entity scores
    ├── exp2_neural/            10k-perm layerwise Spearman ρ + per-model JSONs
    ├── exp3_moral/             Mind→moral correlations + summaries + HTML reports
    ├── figures/
    │   ├── reference/          Fig. 1 — Gray et al. (2007) reference geometry
    │   ├── exp1/               Fig. 2 — fig2_mind_maps_combined.{pdf,png}
    │   └── exp2/               Fig. 3 — fig_neural_rsa_uncorrected.{pdf,png}
    └── tables/                 LaTeX `\input`-able tables
        ├── table_refusal_exp1.tex            (Table 1)
        ├── table_axis_alignment_likert_uncorr.tex (Table 2)
        ├── table_procrustes.tex              (Table 3)
        ├── table_moral_prompts.tex           (Table 4)
        ├── table_refusal_exp3.tex            (Table 5)
        ├── table_moral_per_judgment.tex      (Table 6)
        ├── table_moral_per_type.tex          (Table 7)
        └── table_moral_per_mind_dim.tex      (supplementary summary)
```

Earlier-draft analyses that are **not** in the final paper (a behavioral
2-D RSA, a Williams' t-test, and an entity-frequency / partial-correlation
control) plus the superseded naive-parse data layer have been moved to
`../github_archive/` (a sibling of this repo); see its `README.md`.

## What's not in this repo

- **Model weights.** All six models are public on Hugging Face; the elicitation
  scripts download via `transformers.AutoModelForCausalLM.from_pretrained()`
  using each model's standard HF identifier.

Everything else — the full code, all generation outputs (raw response JSONs),
all parsed rating/judgment matrices (.npz), the final-token neural activations
used for Experiment 2, and the parsed analysis CSVs — is included here.

## Models

| Symbol | Hugging Face ID | n layers |
|---|---|---|
| LLaMA-2-13B Chat (L2) | `meta-llama/Llama-2-13b-chat-hf` | 41 |
| LLaMA-3-8B Instruct (L3) | `meta-llama/Meta-Llama-3-8B-Instruct` | 33 |
| Gemma-2-2B-IT (G2) | `google/gemma-2-2b-it` | 27 |
| Gemma-2-9B-IT (G9) | `google/gemma-2-9b-it` | 43 |
| Qwen-2.5-7B-Instruct (Q2.5) | `Qwen/Qwen2.5-7B-Instruct` | 29 |
| Qwen3-8B (Q3) | `Qwen/Qwen3-8B` | 37 |

## Software environment

The analysis pipeline runs on Python 3.11 with PyTorch 2.x and Hugging Face
Transformers 4.x. A minimal environment for re-running the analyses (not the
elicitation, which requires GPU access and the model checkpoints):

```
numpy >= 1.24
scipy >= 1.11
pandas >= 2.0
statsmodels >= 0.14
matplotlib >= 3.7
torch >= 2.0
transformers >= 4.40
```

For elicitation jobs (Exp 1 generation, Exp 1 logit, Exp 2 activation
extraction, Exp 3 generation, Exp 3 logit) you will also need GPU access
(A100 / H100-class for the 13B models; smaller GPUs sufficient for the 2–9B
models).

## Reproduction

### Path setup

The elicitation and cross-model aggregation scripts contain absolute paths to
the original project directory layout:

```python
REPO = Path("/mnt/cup/labs/graziano/rachel/mind_rep")
```

To reproduce locally, either (a) replicate that directory structure, or
(b) search-replace the `REPO =` line in each script to point at your local
clone. The **standalone table and figure generators**
(`aies_refusal_tables.py`, `aies_procrustes_table.py`, `aies_fig2_mind_spaces.py`)
resolve their paths relative to this repo and run directly on the bundled
snapshot — no path edits needed.

### Re-running the tables and figures (no elicitation needed)

```
# Tables 1 & 5 — refusal rates (runs on the bundled snapshot)
python code/comparisons/aies_refusal_tables.py

# Table 3 — Procrustes (reads results/exp1_behavioral/axis_alignment_summary.csv)
python code/comparisons/aies_procrustes_table.py

# Figure 2 — combined generation/logit mind spaces (runs on the bundled snapshot)
python code/comparisons/aies_fig2_mind_spaces.py

# Table 2 — axis alignment (≈30 sec)
python code/comparisons/aies_axis_alignment.py

# Tables 6 & 7 — mind→moral summaries
python code/comparisons/aies_mind_moral_summary_tables.py

# Figure 3 — 10k-perm layerwise neural RSA (≈1 hour on SLURM)
sbatch code/slurm/aies_neural_rsa_10k_perms.sh
```

### Re-eliciting model data

GPU + Hugging Face access required. From the project root (with `MODEL` set to
one of the six model keys above):

```
python code/gray_entities/behavioral/1_elicit_generation.py --model MODEL  # Exp 1 generation, n=30, T=0.7
python code/gray_entities/behavioral/2_elicit_logit.py      --model MODEL  # Exp 1 logit v2
python code/gray_entities/neural/1_extract_entity_representations.py --model MODEL  # Exp 2 hidden states
python code/gray_entities/moral_status/1_likert_judgments.py        --model MODEL  # Exp 3 generation
python code/gray_entities/moral_status/2_logit_likert_judgments.py  --model MODEL  # Exp 3 logit v2
```

Then apply the smart parser to the stored generation responses to produce the
canonical `*_smartparse.npz` matrices the analyses consume:

```
python code/comparisons/aies_smart_reparse.py
```

## Key methodological decisions

These are documented in detail in the study's Methods and in
`results/exp3_moral/mind_to_moral_summary.html`. A short summary:

- **Smart Likert parser.** Each generation response is parsed for the first
  whole integer in [1, 5] that does *not* fall inside a known noise context
  (entity-age phrasings like "3-year-old", or scale-anchor phrasings like "on a
  scale of 1 to 5"). Responses with no parseable rating are coded as refusals.
  See `code/utils/smart_parser.py`. This is the single parser used throughout
  the study.
- **Two-tier refusal exclusion.** A specific (entity, judgment) cell is dropped
  if fewer than 15 of its 30 samples produce a valid rating (≥50% refusal at the
  cell level). On the mind side, an entity is dropped entirely from a model's
  aggregation if at least 50% of its 30 × 18 mind trials are refusals
  (entity-level rule).
- **Permutation null throughout.** All significance tests use a 10,000-iteration
  entity-label permutation null on the relevant 13-entity (or 78-pair
  upper-triangle) vector. The two-tailed p_perm is the fraction of permutations
  whose |r| or |ρ| meets or exceeds the observed value. The neural RSA figure
  (Fig. 3) reports the uncorrected permutation p; no multiple-comparison
  correction is applied.
- **Logit v2 protocol.** The "Rating:" anchor is appended after the
  chat-template assistant prefix, not inside the user message; the next-token
  distribution over the digit tokens 1–5 is renormalized to the on-scale mass;
  off-scale mass is the refusal proxy.

## Citation

If you use this code or data, please cite the associated paper:

> Metzgar, R. (2026). Folk psychological structure of mind predicts moral
> judgments in large language models.

## License

Code is released under the MIT License. Source extract from Gray, Gray, & Wegner
(2007) in `code/entities/gray2007.txt` is reproduced under fair use for
replication purposes.

## Contact

Rachel Metzgar — `rachel.metzgar@princeton.edu`
