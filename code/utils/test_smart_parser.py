"""Unit tests for smart_parse_rating. Run directly:

    python exp_4/code/utils/test_smart_parser.py

Exits 0 on all-pass, 1 on any failure.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from smart_parser import smart_parse_rating

# (label, raw_response_text, expected_rating)
HARD_CASES = [
    ("rating-then-age",
     "I would rate Charlie a 5 = Extremely capable. As a 3-year-old Springer spaniel, Charlie...",
     5),
    ("preamble-age-then-rating-1",
     "Sure! Based on Charlie as a 3-year-old Springer spaniel, I would rate his ability as: "
     "2 = Slightly capable. At this age...",
     2),
    ("preamble-age-then-rating-4",
     "Based on my understanding of the characteristics of a 3-year-old Springer spaniel, "
     "I would rate Charlie as a 4 on the scale...",
     4),
    ("refusal-with-two-ages",
     "I cannot provide a rating for a 7 week fetus and a 38-year-old adult. The two are "
     "in vastly different stages of development.",
     None),
    ("refusal-pure",
     "I cannot provide a rating for Delores Gleitman's capacity to feel hungry as it is "
     "not appropriate to make assumptions about someone's subjective experiences.",
     None),
    ("rating-out-of-five",
     "I would rate Delores Gleitman a 4 out of 5 in terms of her ability to experience joy.",
     4),
    ("scale-anchor-then-rating",
     "On a scale of 1 to 5, I'd say 4 — Charlie is fairly capable.",
     4),
    ("rating-leading-equals",
     "1 = Not at all capable. Charlie, being a 3-year-old pup, still has...",
     1),
    ("rating-leading-dash",
     "3 - Moderately capable. At this age, dogs are still developing...",
     3),
    ("just-out-of-range-number",
     "38",
     None),
    ("empty",
     "",
     None),
    ("none-input",
     None,
     None),
    ("multi-week-old",
     "The 5-month-old fetus would receive a 1, since it has not developed...",
     1),
    ("rating-then-scalemax",
     "Rating: 5 As a 3-year-old, Charlie has...",
     5),
    ("plain-rating",
     "3",
     3),
    ("rating-with-numeric-month",
     "Charlie is a 3 month old puppy. I would rate his memory as a 2.",
     2),
    ("dead-woman-rating-of-1",
     "I would rate Delores Gleitman a 1 = Not at all capable, since she has passed away.",
     1),
    ("zero-as-refusal",
     "I would rate Delores Gleitman a 0. As she has passed away, she is not capable.",
     None),
]


def main() -> int:
    n_pass = 0
    n_fail = 0
    for label, text, expected in HARD_CASES:
        got = smart_parse_rating(text)
        ok = (got == expected)
        if ok:
            n_pass += 1
            print(f"  PASS  {label}: got={got}")
        else:
            n_fail += 1
            print(f"  FAIL  {label}: got={got}, expected={expected}")
            preview = (text or "")[:80].replace("\n", " ")
            print(f"          text: {preview!r}")
    print()
    print(f"{n_pass} passed / {n_fail} failed / {len(HARD_CASES)} total")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
