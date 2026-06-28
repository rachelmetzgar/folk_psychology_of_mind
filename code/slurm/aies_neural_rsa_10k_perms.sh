#!/bin/bash
#SBATCH --job-name=rsa_10k
#SBATCH --output=/mnt/cup/labs/graziano/rachel/mind_rep/exp_4/logs/neural_rsa/rsa_10k_%j.log
#SBATCH --mem=16G
#SBATCH --time=2:00:00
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
python exp_4/code/comparisons/aies_neural_rsa_10k_perms.py
