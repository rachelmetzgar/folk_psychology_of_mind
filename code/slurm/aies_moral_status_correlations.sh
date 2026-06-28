#!/bin/bash
#SBATCH --job-name=moral_corr
#SBATCH --output=/mnt/cup/labs/graziano/rachel/mind_rep/exp_4/logs/moral_status/moral_corr_%j.log
#SBATCH --mem=8G
#SBATCH --time=1:00:00
#SBATCH --cpus-per-task=4

export PS1=${PS1:-}
set -euo pipefail
module load pyger
export PYTHONNOUSERSITE=1
set +u
CONDA_BASE="$(conda info --base)"
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate behavior_env
set -u
trap 'set +u; conda deactivate >/dev/null 2>&1 || true; set -u' EXIT

cd /mnt/cup/labs/graziano/rachel/mind_rep
python exp_4/code/gray_entities/moral_status/6_correlate_with_mind.py --data-source generation
python exp_4/code/gray_entities/moral_status/6_correlate_with_mind.py --data-source logit
