# grader.py
# Phase 3 – Core grading logic extracted from result.ipynb

import json
import re
import requests
import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# -----------------------------
# CONFIG
# -----------------------------

CONF_THRESHOLD = 0.5

MODEL_DIR = "phase1_model"   # model folder saved in Phase 1

from dotenv import load_dotenv
import os

load_dotenv()
GROQ_API_KEY = os.environ["GROQ_API_KEY"]


GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"

ID2LABEL = {
    0: "correct",
    1: "correct_but_incomplete",
    2: "contradictory",
    3: "incorrect"
}

# -----------------------------
# LOAD TRANSFORMER MODEL
# -----------------------------

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
model.eval()



LLM_GRADING_PROMPT = """
You are an automated physics grading assistant.

Question:
{question}

Reference Answer(s):
{reference}

Student Answer:
{student_answer}

Task:
Classify the student answer into exactly ONE of the following labels:
- correct
- correct_but_incomplete
- contradictory
- incorrect

Respond ONLY in valid JSON using this format:
{{
  "label": "correct|correct_but_incomplete|contradictory|incorrect",
  "confidence": 0.0,
  "rationale": ["point 1", "point 2"]
}}

Confidence guidelines:
- Use confidence >= 0.8 only if the answer fully matches the reference with no ambiguity
- Use confidence between 0.5 and 0.79 if the answer is mostly correct but incomplete
- Use confidence between 0.3 and 0.49 if the answer shows weak or partial understanding
- Use confidence < 0.3 if the answer is incorrect or contradictory
- Be conservative; avoid extreme confidence unless clearly justified
"""






# -----------------------------
# UTIL: JSON extraction
# -----------------------------


def extract_json_from_text(text: str) -> dict:
    match = re.search(r"\{.*?\}", text, re.DOTALL)
    if not match:
        raise ValueError(f"LLM response does not contain JSON:\n{text}")

    try:
        return json.loads(match.group())
    except json.JSONDecodeError as e:
        raise ValueError(
            f"Invalid JSON from LLM:\n{match.group()}\n\nOriginal text:\n{text}"
        ) from e


# -----------------------------
# TRANSFORMER PREDICTION
# -----------------------------

def transformer_predict(question: str, reference: str, student_answer: str) -> dict:
    text = (
        "Question: " + question.strip()
        + " Reference Answers: " + reference.strip()
        + " Student Answer: " + student_answer.strip()
    )

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=512
    )

    with torch.no_grad():
        outputs = model(**inputs)

    probs = F.softmax(outputs.logits, dim=1)
    confidence, pred_id = torch.max(probs, dim=1)

    return {
        "label": ID2LABEL[pred_id.item()],
        "confidence": confidence.item()
    }


# -----------------------------
# LLM FALLBACK (Groq)
# -----------------------------

def call_llm(prompt: str) -> dict:
    payload = {
        "model": "llama-3.1-8b-instant",
        "messages": [
            {
                "role": "system",
                "content": "You are a strict JSON-only grading assistant."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        "temperature": 0.2,
        "max_tokens": 300
    }

    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json"
    }

    response = requests.post(
        GROQ_URL,
        headers=headers,
        json=payload,
        timeout=30
    )

    if response.status_code != 200:
        raise RuntimeError(f"Groq error: {response.text}")

    content = response.json()["choices"][0]["message"]["content"]
    return extract_json_from_text(content)


def grade_response(question: str, references: str, student_answer: str) -> dict:
    """
    Required Output Contract:
    {
      "label": "...",
      "confidence": 0.0-1.0,
      "decision": "AUTO_GRADE|NEEDS_REVIEW",
      "rationale": [...]
    }
    """

    base = transformer_predict(question, references, student_answer)

    if base["confidence"] >= CONF_THRESHOLD:
        return {
            "label": base["label"],
            "confidence": round(base["confidence"], 2),
            "decision": "AUTO_GRADE",
            "rationale": ["High confidence transformer prediction"]
        }

    llm_out = call_llm(
        LLM_GRADING_PROMPT.format(
            question=question,
            reference=references,
            student_answer=student_answer
        )
    )

    return {
        "label": llm_out.get("label", "incorrect"),
        "confidence": float(llm_out.get("confidence", 0.0)),
        "decision": "NEEDS_REVIEW",
        "rationale": llm_out.get("rationale", [])
    }

