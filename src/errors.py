"""Print the articles that every strategy got wrong, for manual review."""

import pandas as pd

from src.analyse import load_predictions


def main() -> None:
    predictions = load_predictions()
    right_per_article = predictions.groupby("id")["correct"].sum()
    hard_ids = right_per_article[right_per_article == 0].index

    guesses = predictions.pivot(index="id", columns="strategy", values="predicted")
    articles = pd.read_csv("data/ag_news_200.csv").set_index("id")

    for article_id in hard_ids:
        article, guess = articles.loc[article_id], guesses.loc[article_id]
        print(f"\n[{article_id}] true={article['label_name']} direct={guess['direct']} "
              f"few_shot={guess['few_shot']} reasoning={guess['reasoning']}")
        print(article["text"])


if __name__ == "__main__":
    main()
