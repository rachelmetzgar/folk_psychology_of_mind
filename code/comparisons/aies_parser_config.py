"""Canonical parsed-matrix filenames for the AIES analyses.

The smart Likert parser (`code/utils/smart_parser.py`) is the single parser used
throughout the paper: each generation response is parsed for the first whole
integer in [1, 5] that does not fall inside a known noise context (entity-age
phrasings, scale-anchor phrasings); responses with no parseable rating are coded
as refusals. The parsed matrices it produces carry the `_smartparse` suffix and
are the only rating matrices shipped in this repo.

This module exists so consumer scripts share one source of truth for those
filenames rather than hard-coding the suffix in each script.
"""

# Smart parser is canonical; there is no alternative parser in this repo.
USE_SMARTPARSE = True
_SUFFIX = "_smartparse"

REPEATED_INDIVIDUAL_MATRIX = f"repeated_individual_matrix{_SUFFIX}.npz"
PAIRWISE_REFUSAL_AWARE = f"pairwise_character_means_refusal_aware{_SUFFIX}.npz"
RATING_MATRIX_MORAL = f"rating_matrix{_SUFFIX}.npz"
BEHAVIORAL_PEARSON_RSA = f"behavioral_pearson_rsa{_SUFFIX}.json"
PAIRWISE_RSA_JSON = f"pairwise_rsa{_SUFFIX}.json"
