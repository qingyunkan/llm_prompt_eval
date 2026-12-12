"""Break down prediction errors by class and show where the strategies fail"""

import pandas as pd

PREDICTIONS_PATH = "results/predictions_200.csv"


def load_predictions(path: str = PREDICTIONS_PATH) -> pd.DataFrame:
    """Load saved predictions and mark each one as correct (1) or wrong (0)"""
    df = pd.read_csv(path)
    df["correct"] = (df["predicted"] == df["true_label"]).astype(int)
    return df


def main() -> None:
    df = load_predictions()

    print("Accuracy by class")
    print(df.pivot_table(index="true_label", columns="strategy", values="correct"))

    for name, group in df.groupby("strategy"):
        print(f"\nConfusion matrix: {name} (rows = true, column = predicted)")
        print(pd.crosstab(group["true_label"], group["predicted"]))

    wrong_per_article = 3 - df.groupby("id")["correct"].sum()
    print(f"\nArticles all three got wrong: {(wrong_per_article == 3).sum()}")
    print(f"Articles only some got wrong: {wrong_per_article.between(1, 2).sum()}")


if __name__ == "__main__":
    main()