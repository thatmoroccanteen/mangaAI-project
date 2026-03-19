from __future__ import annotations

from pathlib import Path

from model.preprocess import load_and_clean_data
from model.train import save_model, train_model

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "manga.csv"
MODEL_PATH = BASE_DIR / "model" / "model_store.pkl"


def main():
    df = load_and_clean_data(DATA_PATH)
    vectorizer, tfidf_matrix = train_model(df)
    save_model(df, vectorizer, tfidf_matrix, MODEL_PATH)
    print(f"Model trained and saved successfully on {len(df)} manga entries.")


if __name__ == "__main__":
    main()