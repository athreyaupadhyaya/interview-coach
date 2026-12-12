"""Gemini: generate interview questions and grade the content of an answer.

Only the TEXT transcript is ever sent to Gemini, never video or audio.
"""
import os
import time
import tomllib
from pathlib import Path

from google import genai
from google.genai import errors, types
from pydantic import BaseModel

MODELS = ["models/gemini-3.8-flash", "models/gemini-3.7-flash", "models/gemini-3.6-flash"]
ROOT = Path(__file__).resolve().parent.parent


# ---------------- API key & client ----------------
def get_api_key():
    """Streamlit secrets (app / cloud) -> environment variable -> .streamlit/secrets.toml (notebooks)."""
    try:
        import streamlit as st
        if "GEMINI_API_KEY" in st.secrets:
            return st.secrets["GEMINI_API_KEY"]
    except Exception:
        pass
    if os.environ.get("GEMINI_API_KEY"):
        return os.environ["GEMINI_API_KEY"]
    with open(ROOT / ".streamlit" / "secrets.toml", "rb") as f:
        return tomllib.load(f)["GEMINI_API_KEY"]


_client = None


def get_client():
    global _client
    if _client is None:
        _client = genai.Client(api_key=get_api_key())
    return _client


def generate(contents, config):
    """Call Gemini, retrying and falling back to older models when busy (429/500/503)."""
    last_error = None
    for model in MODELS:
        for _ in range(2):
            try:
                return get_client().models.generate_content(model=model, contents=contents, config=config)
            except errors.APIError as e:
                last_error = e
                if e.code not in (429, 500, 503):
                    raise
                time.sleep(3)
    raise last_error


# ---------------- Schemas ----------------
class Question(BaseModel):
    question: str
    key_points: list[str]


class Scores(BaseModel):
    relevance: int
    technical_accuracy: int
    completeness: int
    structure: int
    clarity: int


class Feedback(BaseModel):
    overall_score: int
    scores: Scores
    summary: str
    strengths: list[str]
    missing_points: list[str]
    improvements: list[str]
    improved_answer: str


# ---------------- Question generation ----------------
def generate_question(role, topic="", difficulty="Intermediate"):
    prompt = (
        f"Write ONE interview question for a {difficulty.lower()}-level candidate applying for "
        f"the role: {role}. "
        + (f"The question must be about: {topic}. " if topic.strip() else "")
        + "It should be answerable verbally in 1-2 minutes, without code or a whiteboard. "
        "Also list 3-5 key points a strong answer should cover."
    )
    config = types.GenerateContentConfig(
        temperature=0.9, response_mime_type="application/json", response_schema=Question)
    return generate(prompt, config).parsed


# ---------------- Answer grading ----------------
SYSTEM = """You are an experienced technical interviewer grading the CONTENT of a candidate's spoken answer.
The answer is an automatic speech-recognition (ASR) transcript:
- Ignore transcription artefacts (e.g. "d -h" means DH, "end -effector" means end-effector) and punctuation.
- Ignore filler words, pace and pauses. Delivery is assessed separately, so never comment on it.

Score each criterion from 1 to 10:
- relevance: does it answer the question that was asked?
- technical_accuracy: are the statements correct?
- completeness: does it cover the key points?
- structure: is it logically organised (definition -> explanation -> example)?
- clarity: is it concise and easy to follow, without repetition?
Rubric: 1-3 = wrong or off-topic, 4-6 = partly correct with notable gaps,
7-8 = good with minor gaps, 9-10 = excellent and interview-ready.
overall_score is your holistic 1-10 judgement of the content.

summary: 1-2 sentences. strengths, missing_points, improvements: at most 4 items each,
specific and actionable. improved_answer: a model spoken answer of 80-120 words in the
first person that the candidate could say out loud."""


def evaluate_answer(question, transcript, role="Robotics Engineering Intern", key_points=None):
    prompt = f"Role: {role}\nQuestion: {question}\n"
    if key_points:
        prompt += "Key points a strong answer covers:\n" + "\n".join(f"- {p}" for p in key_points) + "\n"
    prompt += f"\nCandidate's transcribed answer:\n\"\"\"{transcript}\"\"\""
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM, temperature=0.2,
        response_mime_type="application/json", response_schema=Feedback)
    return generate(prompt, config).parsed
