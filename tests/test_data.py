import pandas as pd

from src.data import balanced_sample


def make_frame() -> pd.DataFrame:
    labels = ["World"] * 10 + ["Sports"] * 10
    return pd.DataFrame({"text": [f"t{i}" for i in range(20)], "label_name": labels})


def test_balanced_sample_has_equal_class_counts():
    sample = balanced_sample(make_frame(), n_per_class=3)
    assert sample["label_name"].value_counts().to_dict() == {"World": 3, "Sports": 3}


def test_balanced_sample_is_reproducible():
    assert balanced_sample(make_frame(), 3).equals(balanced_sample(make_frame(), 3))