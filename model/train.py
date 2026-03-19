from __future__ import annotations

import pickle
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model_store.pkl"


def train_model(df: pd.DataFrame):
    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        min_df=1,
        max_features=20000,
    )
    tfidf_matrix = vectorizer.fit_transform(df["content"])
    return vectorizer, tfidf_matrix


def save_model(df: pd.DataFrame, vectorizer, tfidf_matrix, path: Path | None = None):
    save_path = path or MODEL_PATH
    payload = {
        "df": df,
        "vectorizer": vectorizer,
        "tfidf_matrix": tfidf_matrix,
    }
    with open(save_path, "wb") as f:
        pickle.dump(payload, f)


def load_model(path: Path | None = None):
    load_path = path or MODEL_PATH
    with open(load_path, "rb") as f:
        return pickle.load(f)