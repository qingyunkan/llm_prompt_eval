"""Prompt templates for the three strategies and a parser for model replies."""

import re

import pandas as pd

LABELS = ["World", "Sports", "Business", "Sci/Tech"]
SYSTEM = "You are a news topic classifier." 
INSTRUCTION = f"Classify the news article into exactly one category: {', '.join(LABELS)}."
DIRECT_FORMAT = "Answer with the category name only."
REASONING_FORMAT = (
    "First give a one-sentence reason. "
    "Then, on a new line, write 'Label: 'followed by the category name."
)

def user_message(text: str, answer_format: str) -> dict:
    content = f"{INSTRUCTION}\n{answer_format}\n\nArticle: {text}"
    return {"role": "user", "content": content}


def build_direct(text: str) -> list[dict]:
    return [user_message(text, DIRECT_FORMAT)]


def build_few_shot(text: str, shots: pd.DataFrame) -> list[dict]:
    messages = []
    for _, row in shots.iterrows():
        messages.append(user_message(row["text"], DIRECT_FORMAT))
        messages.append({"role": "assistant", "content": row["label_name"]})
    messages.append(user_message(text, DIRECT_FORMAT))
    return messages


def build_reasoning(text: str) -> list[dict]:
    return [user_message(text, REASONING_FORMAT)]


def parse_label(reply: str) -> str | None:
    """Return the category named in a reply, or None if it cannot be read."""
    match = re.search(r"label:\s*(.+)", reply, flags=re.IGNORECASE)
    candidate = (match.group(1) if match else reply).strip().strip(".*\"'")
    for label in LABELS:
        if candidate.lower() == label.lower():
            return label
    return None