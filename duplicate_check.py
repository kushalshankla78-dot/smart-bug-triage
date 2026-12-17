"""Check if a new bug description is similar to an existing bug report."""

from pathlib import Path
from typing import Optional, Tuple

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA_PATH = Path(__file__).resolve().parent / "data" / "bugs.csv"


def check_duplicate(
    new_bug: str, threshold: float = 0.45
) -> Tuple[bool, float, Optional[str]]:
    """Return (is_duplicate, similarity_score, closest_existing_bug)."""
    if not new_bug.strip() or not DATA_PATH.exists():
        return False, 0.0, None

    df = pd.read_csv(DATA_PATH)
    existing_bugs = df["bug_text"].dropna().tolist()
    if not existing_bugs:
        return False, 0.0, None

    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(existing_bugs + [new_bug])
    similarities = cosine_similarity(matrix[-1], matrix[:-1]).flatten()

    best_idx = int(similarities.argmax())
    best_score = float(similarities[best_idx])
    closest_bug = existing_bugs[best_idx]

    return best_score >= threshold, round(best_score, 3), closest_bug
