import pandas as pd
import pytest

from src.prompts import (
    INSTRUCTION,
    LABELS,
    build_direct,
    build_few_shot,
    build_reasoning,
    parse_label,
)


@pytest.mark.parametrize(
    "reply, expected",
    [
        ("Sports", "Sports"),
        ("sports.", "Sports"),
        ("**Business**", "Business"),
        ("Reason.\nLabel: sci/tech", "Sci/Tech"),
        ("Label: **World**", "World"),
        ("I think it is sports", None),
        ("Business and Sports", None),
        ("", None),
    ],
)
def test_parse_label(reply, expected):
    assert parse_label(reply) == expected


def test_few_shot_alternates_user_and_assistant():
    shots = pd.DataFrame({"text": ["a", "b"], "label_name": ["World", "Sports"]})
    messages = build_few_shot("question", shots)
    roles = [m["role"] for m in messages]
    assert roles == ["user", "assistant", "user", "assistant", "user"]
    assert messages[1]["content"] == "World"
    assert "question" in messages[-1]["content"]


def test_strategies_share_the_same_instruction():
    for messages in (build_direct("x"), build_reasoning("x")):
        content = messages[0]["content"]
        assert INSTRUCTION in content
        assert all(label in content for label in LABELS)