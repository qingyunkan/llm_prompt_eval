"""Run every prompt strategy over the evaluation set and save the predictions."""

import argparse
from pathlib import Path

import pandas as pd

from src.llm import CachedClaude
from src.prompts import SYSTEM, build_direct, build_few_shot, build_reasoning, parse_label

DATA_DIR = Path("data")
RESULTS_DIR = Path("results")


def run(eval_set: pd.DataFrame, shots: pd.DataFrame, llm: CachedClaude) -> pd.DataFrame:
    """Run one row per (article, strategy) with the model's prediction."""
    strategies = {
        "direct": build_direct,
        "few_shot": lambda text: build_few_shot(text, shots),
        "reasoning": build_reasoning,
    }
    rows = []
    for name, build in strategies.items():
        for _, row in eval_set.iterrows():
            result = llm.complete(SYSTEM, build(row["text"]))
            rows.append(
                {
                    "id": row["id"],
                    "strategy": name,
                    "true_label": row["label_name"],
                    "predicted": parse_label(result["reply"]),
                    "reply": result["reply"],
                    "stop_reason": result["stop_reason"],
                    "input_tokens": result["input_tokens"],
                    "output_tokens": result["output_tokens"],
                }
            )
        print(f"{name}: done")
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, help="only run the first N articles")
    args = parser.parse_args()

    eval_set = pd.read_csv(DATA_DIR / "ag_news_200.csv")
    if args.limit:
        eval_set = eval_set.head(args.limit)
    shots = pd.read_csv(DATA_DIR / "fewshot_pool.csv")

    predictions = run(eval_set, shots, CachedClaude())
    RESULTS_DIR.mkdir(exist_ok=True)
    out_path = RESULTS_DIR / f"predictions_{len(eval_set)}.csv"
    predictions.to_csv(out_path, index=False)

    predictions["correct"] = predictions["predicted"] == predictions["true_label"]
    predictions["unparsed"] = predictions["predicted"].isna()
    print(predictions.groupby("strategy")[["correct", "unparsed"]].mean())
    print(predictions.groupby("strategy")[["input_tokens", "output_tokens"]].sum())
    print(predictions["stop_reason"].value_counts())
    print(f"saved to {out_path}")


if __name__ == "__main__":
    main()
