# Error analysis

All three strategies (direct, few-shot, reasoning) gave a wrong answer on 13 of the 200 evaluation articles. I read each one and assigned it to a category, judging by the article's main subject and key terms.

- **Label issue**: the dataset label does not fit the article's main subject.
- **Ambiguous**: the main subject can reasonably be read either way.
- **Model error**: the correct label is clear and the model got it wrong.

Article texts are not reproduced here. See the dataset by id (`data/ag_news_200.csv`).

| id | dataset label | model answer | category | why |
|----|---------------|--------------|----------|-----|
| 15 | World | Business | Label issue | Reports a sharp rise in US producer prices, an economic story. Business fits and World does not. |
| 16 | Sci/Tech | World | Label issue | Reports a study on food and water shortages in southern Africa. The main subject is a regional humanitarian crisis, so World fits better than Sci/Tech. |
| 40 | Sci/Tech | Business | Label issue | Reports a venture funding round for a network-security company. The main event is financing, so Business fits better than Sci/Tech. |
| 74 | Sports | Business | Label issue | A newspaper is switching from broadsheet to tabloid format. This is a media-industry story with no sports content, so Sports looks wrong. |
| 84 | World | Sci/Tech | Label issue | Reports research on biological differences between men and women. This is science and health news, so Sci/Tech fits better than World. |
| 107 | Sci/Tech | Business | Label issue | A networking-equipment maker restates its results after its auditor resigns. The main event is a financial restatement, so Business fits better. |
| 120 | Business | Sci/Tech | Label issue | Reports on consumer awareness of spyware. This is a computer-security topic, so Sci/Tech fits better than Business. |
| 141 | World | Sports | Label issue | Live coverage of British athletes competing at the Olympics. This is sports news, so the World label looks wrong. |
| 146 | Business | World | Label issue | Reports a knife attack on security guards at the UK intelligence service headquarters. This is a security and crime story with no business content, so World fits better. |
| 167 | Sci/Tech | Business | Label issue | A software company is set to appoint a new CEO. The main event is an executive appointment, so Business fits better. |
| 168 | World | Sci/Tech | Label issue | Reports a study on how vehicle stability-control technology could save lives. This is road-safety technology news, so Sci/Tech fits better than World. |
| 186 | Sci/Tech | Business | Ambiguous | An internet software company moves into paid online content. The main event is a business-strategy shift, but internet content is also a technology topic, so both labels are defensible. |
| 197 | Sci/Tech | Business | Label issue | EU regulators extend their review of a deal between a software company and a media company. The main event is a regulatory review of a deal, so Business fits better. |

## Summary

Of the 13 articles, 12 are label issues, 1 is ambiguous and none is a clear model error. Most of the mismatches are news about technology companies (funding, results, appointments, regulation). The dataset label seems to follow the company's industry, while the model followed the story's main event. This is a hypothesis: I did not check the original source categories.

The shared errors therefore reflect the labels rather than the prompts. If none of these 13 can be fixed, the best achievable accuracy on this sample is about 93.5% (187 of 200), and the best strategy (reasoning, 92.0%) is already close to that ceiling. This also helps explain why no pairwise difference was significant: only 11 articles were left on which the strategies could disagree.

Limitations: the categories are my own judgements as a single reviewer.

Possible follow-up: test a prompt that tells the model whether to classify by the story's main event or by the company's industry. This must use a fresh sample, because tuning on these 13 articles and then evaluating on the same 200 would leak the evaluation set.