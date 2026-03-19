from __future__ import annotations

import re
from difflib import get_close_matches
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from model.train import load_model

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model_store.pkl"


def _safe_float(x) -> float:
    try:
        return float(x)
    except Exception:
        return 0.0


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).strip().lower())


try:
    MODEL = load_model(MODEL_PATH)
    df: pd.DataFrame = MODEL["df"]
    tfidf_matrix = MODEL["tfidf_matrix"]
    vectorizer = MODEL["vectorizer"]
except FileNotFoundError:
    df = pd.DataFrame()
    tfidf_matrix = None
    vectorizer = None

if df.empty:
    _GENRE_TOKENS: list[set[str]] = []
    _THEME_TOKENS: list[set[str]] = []
else:
    _GENRE_TOKENS = []
    _THEME_TOKENS = []


def find_title_index(title: str):
    if df.empty:
        return None

    cleaned = _normalize(title)

    exact = df[df["title_clean"] == cleaned]
    if not exact.empty:
        return exact.index[0]

    alt = df[df["all_titles_clean"].str.contains(cleaned, regex=False, na=False)]
    if not alt.empty:
        return alt.index[0]

    return None


def suggest_titles(title: str, limit: int = 5) -> list[str]:
    if df.empty:
        return []

    cleaned = _normalize(title)

    choices = list(set(df["title_clean"].tolist() + df["all_titles_clean"].tolist()))
    close = get_close_matches(cleaned, choices, n=limit, cutoff=0.35)

    suggestions = []
    if close:
        for c in close:
            rows = df[df["all_titles_clean"].str.contains(c, regex=False, na=False)]
            for _, row in rows.iterrows():
                if row["title"] not in suggestions:
                    suggestions.append(row["title"])
                if len(suggestions) >= limit:
                    return suggestions

    contains = df[df["all_titles_clean"].str.contains(cleaned, regex=False, na=False)]["title"].tolist()
    for t in contains:
        if t not in suggestions:
            suggestions.append(t)
        if len(suggestions) >= limit:
            break

    return suggestions[:limit]


def _token_set(raw: str) -> set[str]:
    if not raw:
        return set()
    text = str(raw).replace("|", " ").replace("/", " ").replace(",", " ")
    parts = [p.strip().lower() for p in text.split()]
    return {p for p in parts if p}


for idx in range(len(df)):
    _GENRE_TOKENS.append(_token_set(df.iloc[idx].get("genres", "")))
    _THEME_TOKENS.append(_token_set(df.iloc[idx].get("themes", "")))


def _overlap_bonus(query_tokens: set[str], candidate_tokens: set[str], weight: float = 0.20) -> float:
    if not query_tokens or not candidate_tokens:
        return 0.0
    overlap = len(query_tokens & candidate_tokens) / max(len(query_tokens | candidate_tokens), 1)
    return weight * overlap


def _top_candidate_indices(similarities, limit: int, exclude: set[int] | None = None) -> list[int]:
    if len(similarities) == 0:
        return []

    exclude = exclude or set()
    candidate_pool = min(max(limit, 50), len(similarities))
    indices = np.argpartition(similarities, -candidate_pool)[-candidate_pool:]
    ranked = sorted(indices, key=lambda i: float(similarities[i]), reverse=True)
    return [int(i) for i in ranked if int(i) not in exclude]


def recommend(title: str, top_k: int = 5):
    idx = find_title_index(title)

    if idx is None:
        return {
            "error": f"Manga '{title}' not found.",
            "suggestions": suggest_titles(title),
        }

    similarities = cosine_similarity(tfidf_matrix[idx], tfidf_matrix)[0]
    query_genres = _GENRE_TOKENS[idx]
    query_themes = _THEME_TOKENS[idx]
    candidate_indices = _top_candidate_indices(similarities, limit=max(top_k * 20, 200), exclude={idx})

    ranked = []
    for candidate_idx in candidate_indices:
        text_score = similarities[candidate_idx]
        genre_bonus = _overlap_bonus(query_genres, _GENRE_TOKENS[candidate_idx])
        theme_bonus = _overlap_bonus(query_themes, _THEME_TOKENS[candidate_idx])
        rating_bonus = min(_safe_float(df.iloc[candidate_idx].get("score", 0)) / 100.0, 0.10)
        pop_value = _safe_float(df.iloc[candidate_idx].get("members", 0)) + _safe_float(
            df.iloc[candidate_idx].get("favorites", 0)
        )
        popularity_bonus = min(np.log1p(pop_value) / 100.0, 0.05) if pop_value > 0 else 0.0
        ranked.append((candidate_idx, float(text_score) + genre_bonus + theme_bonus + rating_bonus + popularity_bonus))

    ranked.sort(key=lambda x: x[1], reverse=True)

    results = []
    for candidate_idx, score in ranked[:top_k]:
        row = df.iloc[candidate_idx]
        results.append(
            {
                "title": row["title"],
                "title_english": row.get("title_english", ""),
                "genres": row.get("genres", ""),
                "themes": row.get("themes", ""),
                "score": round(float(score), 4),
            }
        )

    return results


def recommend_multiple(titles: Iterable[str], top_k: int = 5):
    cleaned_titles = [str(t).strip() for t in titles if str(t).strip()]
    indices = []
    missing = []

    for title in cleaned_titles:
        idx = find_title_index(title)
        if idx is None:
            missing.append(
                {
                    "title": title,
                    "suggestions": suggest_titles(title),
                }
            )
        else:
            indices.append(idx)

    if not indices:
        return {
            "error": "None of the manga titles were found.",
            "missing": missing,
        }

    avg_vector = np.asarray(tfidf_matrix[indices].mean(axis=0))
    similarities = cosine_similarity(avg_vector, tfidf_matrix)[0]
    query_genres = set()
    query_themes = set()
    for idx in indices:
        query_genres |= _GENRE_TOKENS[idx]
        query_themes |= _THEME_TOKENS[idx]

    excluded_indices = {idx for idx in indices}
    candidate_indices = _top_candidate_indices(similarities, limit=max(top_k * 30, 300), exclude=excluded_indices)

    ranked = []
    for candidate_idx in candidate_indices:
        base_score = similarities[candidate_idx]

        candidate_genres = _GENRE_TOKENS[candidate_idx]
        candidate_themes = _THEME_TOKENS[candidate_idx]

        genre_bonus = 0.0
        if candidate_genres and query_genres:
            overlap = len(candidate_genres & query_genres) / max(len(candidate_genres | query_genres), 1)
            genre_bonus = 0.20 * overlap

        theme_bonus = 0.0
        if candidate_themes and query_themes:
            overlap = len(candidate_themes & query_themes) / max(len(candidate_themes | query_themes), 1)
            theme_bonus = 0.20 * overlap

        rating_bonus = min(_safe_float(df.iloc[candidate_idx].get("score", 0)) / 100.0, 0.10)

        pop_value = _safe_float(df.iloc[candidate_idx].get("members", 0)) + _safe_float(
            df.iloc[candidate_idx].get("favorites", 0)
        )
        popularity_bonus = min(np.log1p(pop_value) / 100.0, 0.05) if pop_value > 0 else 0.0

        final_score = float(base_score) + genre_bonus + theme_bonus + rating_bonus + popularity_bonus
        ranked.append((candidate_idx, final_score))

    ranked.sort(key=lambda x: x[1], reverse=True)

    results = []
    for candidate_idx, score in ranked[:top_k]:
        row = df.iloc[candidate_idx]
        results.append(
            {
                "title": row["title"],
                "title_english": row.get("title_english", ""),
                "genres": row.get("genres", ""),
                "themes": row.get("themes", ""),
                "score": round(float(score), 4),
            }
        )

    return {
        "liked": cleaned_titles,
        "missing": missing,
        "recommendations": results,
    }


def search_by_keywords(query: str, top_k: int = 5):
    if df.empty or vectorizer is None or tfidf_matrix is None:
        return []

    query_clean = _normalize(query)
    query_vector = vectorizer.transform([query_clean])
    similarities = cosine_similarity(query_vector, tfidf_matrix)[0]

    ranked = []
    for idx, sim in enumerate(similarities):
        row = df.iloc[idx]

        keyword_bonus = 0.0
        whole_text = " ".join([
            row.get("genres", ""),
            row.get("themes", ""),
            row.get("demographics", ""),
            row.get("synopsis", ""),
            row.get("background", ""),
            row.get("all_titles", ""),
        ]).lower()

        for token in query_clean.split():
            if token in whole_text:
                keyword_bonus += 0.03

        rating_bonus = min(_safe_float(row.get("score", 0)) / 100.0, 0.10)

        final_score = float(sim) + keyword_bonus + rating_bonus
        ranked.append((idx, final_score))

    ranked.sort(key=lambda x: x[1], reverse=True)

    results = []
    for idx, score in ranked[:top_k]:
        row = df.iloc[idx]
        results.append(
            {
                "title": row["title"],
                "title_english": row.get("title_english", ""),
                "genres": row.get("genres", ""),
                "themes": row.get("themes", ""),
                "score": round(float(score), 4),
            }
        )

    return results
