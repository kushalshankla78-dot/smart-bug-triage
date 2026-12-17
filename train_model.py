"""Train ML models to predict bug priority and category from bug descriptions."""

import pickle
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "bugs.csv"
MODEL_PATH = BASE_DIR / "model.pkl"


def build_pipeline() -> Pipeline:
    """Create a TF-IDF + Logistic Regression text classification pipeline."""
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), stop_words="english")),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]
    )


def train_and_save() -> None:
    """Load bug dataset, train priority and category models, evaluate, and save."""
    df = pd.read_csv(DATA_PATH)
    X = df["bug_text"]
    y_priority = df["priority"]
    y_category = df["category"]

    Xp_train, Xp_test, yp_train, yp_test = train_test_split(
        X, y_priority, test_size=0.2, random_state=42, stratify=y_priority
    )
    priority_model = build_pipeline()
    priority_model.fit(Xp_train, yp_train)
    priority_acc = accuracy_score(yp_test, priority_model.predict(Xp_test))

    Xc_train, Xc_test, yc_train, yc_test = train_test_split(
        X, y_category, test_size=0.2, random_state=42, stratify=y_category
    )
    category_model = build_pipeline()
    category_model.fit(Xc_train, yc_train)
    category_acc = accuracy_score(yc_test, category_model.predict(Xc_test))

    # Retrain on full dataset before saving for best live predictions
    priority_model.fit(X, y_priority)
    category_model.fit(X, y_category)

    bundle = {
        "priority_model": priority_model,
        "category_model": category_model,
        "priority_accuracy": round(float(priority_acc), 3),
        "category_accuracy": round(float(category_acc), 3),
        "total_samples": len(df),
    }

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(bundle, f)

    print(f"Loaded {len(df)} bug reports from {DATA_PATH.name}")
    print(f"Priority Model Test Accuracy : {priority_acc:.1%}")
    print(f"Category Model Test Accuracy : {category_acc:.1%}")
    print(f"Saved trained models to {MODEL_PATH}")


if __name__ == "__main__":
    train_and_save()
