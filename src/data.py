"""Build the evaluation set and the few-shot pool from the AG News dataset."""

from pathlib import Path

import pandas as pd
from datasets import load_dataset

SEED = 42
N_PER_CLASS = 50
N_SHOTS_PER_CLASS = 2
DATA_DIR = Path("data")

def load_split(split: str) -> pd.DataFrame:
    """Load one AG News split and add readable label names."""
    ds = load_dataset("fancyzhx/ag_news", split=split)
    df = ds.to_pandas()
    names = ds.features["label"].names
    df["label_name"] = df["label"].map(lambda i: names[i])
    return df


def balanced_sample(df: pd.DataFrame, n_per_class: int) -> pd.DataFrame:
    """Draw the same number of rows per class, then shuffle them."""
    sample = df.groupby("label_name").sample(n=n_per_class, random_state=SEED)
    return sample.sample(frac=1, random_state=SEED).reset_index(drop=True)


def main() -> None:
    eval_set = balanced_sample(load_split("test"), N_PER_CLASS)
    eval_set.insert(0, "id", range(len(eval_set)))

    # Few-shot examples come from the train split so they never leak into evaluation.
    shots = balanced_sample(load_split("train"), N_SHOTS_PER_CLASS)
    assert not set(eval_set["text"]) & set(shots["text"]), "few-shot leakage"

    DATA_DIR.mkdir(exist_ok=True)
    eval_set.to_csv(DATA_DIR / "ag_news_200.csv", index=False)
    shots.to_csv(DATA_DIR / "fewshot_pool.csv", index=False)

    print(eval_set["label_name"].value_counts())
    print(eval_set["label_name"].head(10).tolist())

if __name__ == "__main__":
    main()