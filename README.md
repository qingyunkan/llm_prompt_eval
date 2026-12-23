# Comparing prompt strategies for news classification with Claude

A small, reproducible evaluation of three prompting strategies (direct, few-shot and short written reasoning) on a four-class news topic task, using Claude Haiku 5.5. The focus is on measuring differences properly (confidence intervals, a paired significance test, error analysis) rather than reporting a single accuracy number.

## Key findings

- Accuracy was 89.5% to 92.0% across the three strategies on 200 articles. **No pairwise difference was statistically significant** (exact McNemar test, p between 0.23 and 0.63).
- Cost differed a lot. Few-shot cost about 7 times as much as direct prompting and did not score higher (89.5% vs 91.0%).
- All three strategies were wrong on the same 13 articles. On manual review, 12 looked like dataset label issues and 1 was ambiguous; none was a clear model error. This suggests an accuracy ceiling of about 93.5% on this sample, which the best strategy (92.0%) is already close to.

## Task and data

- Dataset: [AG News](https://huggingface.co/datasets/fancyzhx/ag_news) (World, Sports, Business, Sci/Tech). The data is not included in this repository; `src/data.py` downloads it.
- Evaluation set: 200 articles from the test split, 50 per class, drawn with a fixed seed (42) and shuffled.
- Few-shot examples: 8 articles (2 per class) from the **train** split. The script asserts that none of them appear in the evaluation set.

## Strategies

All three use the same system prompt and the same task instruction. Only the answer format and the examples differ, so differences in accuracy can be attributed to the strategy.

| Strategy | What the model is asked to do |
|---|---|
| direct | Answer with the category name only |
| few-shot | Same as direct, after 8 worked examples given as earlier chat turns |
| reasoning | Give a one-sentence reason, then `Label: <category>` |

Model: `claude-haiku-5-5`, run in December 2026 with thinking disabled, so that the reasoning strategy is the only one that reasons. Sampling parameters were left at their defaults. A reply that cannot be mapped to one of the four labels is recorded as unparsed and counted as wrong; there were none.

## Results

| Strategy | Accuracy | 95% bootstrap CI | Input tokens | Output tokens | Approx. cost |
|---|---|---|---|---|---|
| direct | 91.0% | 87.0 to 94.5 | 29,847 | 1,026 | $0.0035 |
| few-shot | 89.5% | 85.0 to 93.5 | 239,247 | 1,044 | $0.024 |
| reasoning | 92.0% | 88.0 to 95.5 | 34,847 | 10,277 | $0.0086 |

Cost uses list prices of $0.10 per million input tokens and $0.50 per million output tokens (as of November 2026; check current pricing). The full run cost about $0.04.

Paired comparisons use an exact McNemar test on the articles where two strategies disagree, and a bootstrap interval for the accuracy difference (first minus second).

| Comparison | Only first right | Only second right | p | Difference (95% CI) |
|---|---|---|---|---|
| direct vs few-shot | 5 | 2 | 0.453 | +1.5 points (-1.0 to +4.0) |
| direct vs reasoning | 1 | 3 | 0.625 | -1.0 points (-3.0 to +1.0) |
| few-shot vs reasoning | 3 | 8 | 0.227 | -2.5 points (-6.0 to +0.5) |

Failing to find a significant difference does not show the strategies are equivalent. Each pair disagreed on only 4 to 11 articles, so the test could not detect differences of a few points. As a rough estimate, assuming about 5% of articles differ between two strategies, around 1,000 articles would be needed to detect a 2-point difference with 80% power.

Accuracy by class:

| Class | direct | few-shot | reasoning |
|---|---|---|---|
| Business | 0.94 | 0.88 | 0.96 |
| Sci/Tech | 0.82 | 0.84 | 0.82 |
| Sports | 0.98 | 0.96 | 0.98 |
| World | 0.90 | 0.90 | 0.92 |

The most common error was a Sci/Tech article predicted as Business (7, 5 and 8 articles for the three strategies, against 1, 4 and 1 for the reverse). The few-shot examples moved this boundary rather than removing the confusion.

## Error analysis

See [docs/error_analysis.md](docs/error_analysis.md). All three strategies were wrong on 13 articles, and a further 11 were wrong for only some strategies. Of the 13, I judged 12 to be label issues and 1 ambiguous. Most were news about technology companies (funding, results, appointments, regulation), where the dataset label seems to follow the company's industry while the model followed the story's main event. This is a hypothesis; I did not check the original source categories.

## Limitations

- One model, one dataset, one run of 200 articles. Results may not transfer to other models or tasks.
- The sample is small; see the power note above.
- Model outputs are not fully deterministic between runs. Responses are cached, so re-running the analysis reproduces these numbers exactly, but re-running without the cache may differ slightly.
- AG News is public and may have appeared in the model's training data.
- The error analysis is my own judgement as a single reviewer.
- Thinking was disabled. Results may differ when the model reasons on its own.

## Reproducing

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then add your ANTHROPIC_API_KEY
```

```bash
python -m src.data           # download AG News and build the sample
python -m src.run            # 600 API calls, about $0.04; responses are cached
python -m src.analyse        # per-class accuracy and confusion matrices
python -m src.significance   # confidence intervals and McNemar tests
python -m src.errors         # print articles every strategy got wrong
python -m pytest             # unit tests (no API calls)
```

`results/predictions_200.csv` is included, so `src.analyse` and `src.significance` run without an API key.

## Project structure

```
src/
  data.py          sampling and few-shot pool
  prompts.py       the three strategies and the reply parser
  llm.py           Claude client with an on-disk cache
  run.py           runs every strategy over the evaluation set
  analyse.py       per-class accuracy and confusion matrices
  significance.py  bootstrap intervals and McNemar tests
  errors.py        lists articles every strategy got wrong
tests/             pytest unit tests; the API is replaced by a fake client
docs/              error analysis
results/           predictions from the full run
```