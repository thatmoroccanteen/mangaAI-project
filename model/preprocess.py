from __future__ import annotations

import ast
import re
from pathlib import Path

import pandas as pd


BASE_COLUMNS = [
    "title",
    "title_english",
    "title_japanese",
    "title_synonyms",
    "genres",
    "themes",
    "demographics",
    "authors",
    "synopsis",
    "background",
    "score",
    "members",
    "favorites",
]


def _normalize_text(value) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip().lower()


def _extract_names(value) -> str:
    if pd.isna(value):
        return ""

    text = str(value).strip()
    if not text:
        return ""

    try:
        parsed = ast.literal_eval(text)

        if isinstance(parsed, list):
            parts = []
            for item in parsed:
                if isinstance(item, dict):
                    if "name" in item:
                        parts.append(str(item["name"]))
                    elif "title" in item:
                        parts.append(str(item["title"]))
                    else:
                        parts.extend(str(v) for v in item.values())
                else:
                    parts.append(str(item))
            return " ".join(parts).strip().lower()

        if isinstance(parsed, dict):
            if "name" in parsed:
                return str(parsed["name"]).strip().lower()
            if "title" in parsed:
                return str(parsed["title"]).strip().lower()
            return " ".join(str(v) for v in parsed.values()).strip().lower()
    except Exception:
        pass

    cleaned = re.sub(r"[\[\]\{\}'\"]", " ", text)
    cleaned = cleaned.replace(",", " ")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned.lower()


def _safe_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").fillna(0)


def _load_main_dataset(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [str(c).strip() for c in df.columns]

    required = BASE_COLUMNS
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in manga.csv: {missing}")

    df = df[BASE_COLUMNS].copy()
    for col in df.columns:
        df[col] = df[col].fillna("")

    for col in ["genres", "themes", "demographics", "authors"]:
        df[col] = df[col].apply(_extract_names)

    for col in ["title", "title_english", "title_japanese", "synopsis", "background"]:
        df[col] = df[col].apply(_normalize_text)

    df["title_synonyms"] = df["title_synonyms"].apply(_extract_names)

    for col in ["score", "members", "favorites"]:
        df[col] = _safe_numeric(df[col])

    return df


def _load_details_dataset(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [str(c).strip() for c in df.columns]

    required = ["name", "description", "tags", "rating", "followers", "year"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in manga_details.csv: {missing}")

    df = df[required].copy().fillna("")
    df = df.rename(
        columns={
            "name": "title",
            "description": "synopsis",
            "tags": "genres",
            "rating": "score",
            "followers": "members",
            "year": "year",
        }
    )

    for col in BASE_COLUMNS:
        if col not in df.columns:
            df[col] = ""

    df["title"] = df["title"].apply(_normalize_text)
    df["synopsis"] = df["synopsis"].apply(_normalize_text)
    df["genres"] = df["genres"].apply(_normalize_text)
    df["background"] = df["year"].apply(lambda v: _normalize_text(f"published in {v}") if str(v).strip() else "")
    df["themes"] = ""
    df["demographics"] = ""
    df["authors"] = ""
    df["title_english"] = ""
    df["title_japanese"] = ""
    df["title_synonyms"] = ""
    df["favorites"] = 0

    for col in ["score", "members", "favorites"]:
        df[col] = _safe_numeric(df[col])

    return df[BASE_COLUMNS]


def _merge_details(main_df: pd.DataFrame, details_df: pd.DataFrame) -> pd.DataFrame:
    main_df = main_df.copy()
    details_df = details_df.copy()

    main_df["title_clean"] = main_df["title"].str.strip().str.lower()
    details_df["title_clean"] = details_df["title"].str.strip().str.lower()
    details_df = details_df[details_df["title_clean"].str.len() > 0].drop_duplicates(subset=["title_clean"], keep="first")

    merged = main_df.merge(
        details_df,
        on="title_clean",
        how="left",
        suffixes=("", "_details"),
    )

    text_fill_columns = ["genres", "synopsis", "background", "title_english", "title_japanese", "title_synonyms"]
    for col in text_fill_columns:
        detail_col = f"{col}_details"
        if detail_col in merged.columns:
            merged[col] = merged[col].where(merged[col].astype(str).str.strip() != "", merged[detail_col])

    numeric_fill_columns = ["score", "members", "favorites"]
    for col in numeric_fill_columns:
        detail_col = f"{col}_details"
        if detail_col in merged.columns:
            merged[col] = merged[col].where(_safe_numeric(merged[col]) > 0, merged[detail_col])

    matched_detail_titles = set(merged["title_clean"].dropna())
    new_rows = details_df[~details_df["title_clean"].isin(matched_detail_titles)].copy()

    final_df = pd.concat([merged[BASE_COLUMNS + ["title_clean"]], new_rows], ignore_index=True, sort=False)
    final_df["title_clean"] = final_df["title_clean"].fillna(final_df["title"].str.strip().str.lower())
    return final_df


def load_and_clean_data(path: str | Path) -> pd.DataFrame:
    main_path = Path(path)
    df = _load_main_dataset(main_path)

    details_path = main_path.with_name("manga_details.csv")
    if details_path.exists():
        details_df = _load_details_dataset(details_path)
        df = _merge_details(df, details_df)
    else:
        df["title_clean"] = df["title"].str.strip().str.lower()

    df = df[df["title"].astype(str).str.strip() != ""].copy()
    df = df.drop_duplicates(subset=["title_clean"], keep="first").reset_index(drop=True)

    for col in BASE_COLUMNS:
        if col not in df.columns:
            df[col] = ""

    text_columns = [
        "title",
        "title_english",
        "title_japanese",
        "title_synonyms",
        "genres",
        "themes",
        "demographics",
        "authors",
        "synopsis",
        "background",
    ]
    for col in text_columns:
        df[col] = df[col].fillna("").astype(str)

    for col in ["score", "members", "favorites"]:
        df[col] = _safe_numeric(df[col])

    df["all_titles"] = (
        df["title"].astype(str) + " "
        + df["title_english"].astype(str) + " "
        + df["title_japanese"].astype(str) + " "
        + df["title_synonyms"].astype(str)
    ).str.strip()

    df["content"] = (
        (df["title"] + " ") * 3
        + (df["title_english"] + " ") * 2
        + (df["title_japanese"] + " ") * 2
        + (df["title_synonyms"] + " ") * 3
        + (df["genres"] + " ") * 4
        + (df["themes"] + " ") * 4
        + (df["demographics"] + " ") * 2
        + (df["authors"] + " ")
        + (df["synopsis"] + " ") * 2
        + (df["background"] + " ")
        + df["score"].astype(str) + " "
        + df["members"].astype(str) + " "
        + df["favorites"].astype(str)
    ).str.strip()

    df["all_titles_clean"] = df["all_titles"].str.strip().str.lower()
    return df
