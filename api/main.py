from __future__ import annotations

from pathlib import Path
from typing import List

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from app import main as train_pipeline
from model.recommend import (
    recommend,
    recommend_multiple,
    search_by_keywords,
    suggest_titles,
)

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "model" / "model_store.pkl"
TEMPLATES_DIR = BASE_DIR / "templates"

if not MODEL_PATH.exists():
    train_pipeline()

app = FastAPI(title="Manga Recommender Chatbot")
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


class ChatRequest(BaseModel):
    message: str


def looks_like_keyword_query(message: str) -> bool:
    msg = message.lower().strip()

    keyword_signals = [
        "recommend me",
        "i want",
        "something",
        "manga like",
        "dark",
        "romance",
        "action",
        "psychological",
        "sad",
        "funny",
        "school",
        "fantasy",
        "horror",
        "seinen",
        "shounen",
        "shoujo",
        "thriller",
        "mystery",
        "revenge",
        "violent",
        "less violent",
        "popular",
    ]

    return any(signal in msg for signal in keyword_signals)


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/recommend")
def get_recommend(title: str):
    return {"recommendations": recommend(title)}


@app.get("/recommend_multiple")
def get_recommend_multiple(titles: str):
    titles_list: List[str] = [t.strip() for t in titles.split(",") if t.strip()]
    return recommend_multiple(titles_list)


@app.get("/search_titles")
def search_titles_route(q: str):
    return {"matches": suggest_titles(q, limit=10)}


@app.post("/chat")
def chat(request: ChatRequest):
    user_message = request.message.strip()
    lower_msg = user_message.lower()

    if lower_msg in {"hi", "hello", "hey", "yo"}:
        return {
            "reply": "Hey! Tell me a manga title, an alternative title, or describe what kind of manga you want."
        }

    if "," in user_message:
        titles = [t.strip() for t in user_message.split(",") if t.strip()]
        multi_result = recommend_multiple(titles)

        if "error" in multi_result:
            return {
                "reply": multi_result["error"],
                "missing": multi_result.get("missing", []),
            }

        return {
            "reply": "Here are some recommendations based on your manga list:",
            "recommendations": multi_result.get("recommendations", []),
            "missing": multi_result.get("missing", []),
        }

    title_result = recommend(user_message)

    if not (isinstance(title_result, dict) and "error" in title_result):
        return {
            "reply": f"Because you liked {user_message}, you may also enjoy:",
            "recommendations": title_result,
        }

    if looks_like_keyword_query(user_message):
        keyword_results = search_by_keywords(user_message, top_k=5)
        if keyword_results:
            return {
                "reply": f"I found these manga based on your description: {user_message}",
                "recommendations": keyword_results,
            }

    return {
        "reply": f"I couldn't find '{user_message}'.",
        "suggestions": title_result.get("suggestions", []),
    }