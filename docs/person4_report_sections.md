# Person 4: report sections

> Draft status: every score below is from the **validation** split. Fill the fields marked `[TEST]` from `results/` after the final test run. Delete this note before submission.

## Chapter 2 subsection: Evaluating taggers and earlier Amharic results

Part-of-speech taggers are usually scored by token accuracy, the share of tokens that receive the correct tag. Accuracy alone can mislead when a few tags dominate, so we also report precision, recall and F1 per tag. Macro F1 gives every tag equal weight and exposes weak performance on rare tags, while weighted F1 reflects the tag distribution of the corpus. A most-frequent-tag baseline shows how much of the score comes from the words alone, without context.

Gambäck et al. (2009) applied three existing taggers to Amharic using three different tagsets. A maximum entropy tagger gave the best results, with HMM-based and SVM-based taggers performing comparably. Tachbelie and Menzel (2009) also built HMM and SVM taggers for Amharic, using TnT and SVMTool, to support factored language modelling. Scores from these studies cannot be compared directly with ours unless the corpus version, split and tagset are the same.

## Chapter 5 section: Evaluation on WIC

### Procedure

The model was chosen on the validation split (k = 1, α = 0.01) and frozen before the test evaluation. The evaluation program stops if the model or decoder differs from the recorded freeze. Both systems were scored on the same tokens with the original 31-tag WIC inventory. A word counts as known if it is in the retained training vocabulary of 12,122 words; every other word is mapped to `<UNK>`.

Where a score was undefined because a tag was never predicted or never occurred, it was set to 0. Macro F1 is the mean over all 31 tags.

### HMM and baseline

| Split | System | Accuracy | Known words | Unknown words | Macro F1 | Weighted F1 |
|---|---|---:|---:|---:|---:|---:|
| Validation | HMM | 78.88% | 89.49% | 34.13% | 0.4996 | 0.7852 |
| Validation | Most-frequent-tag baseline | 78.48% | 90.26% | 28.76% | 0.4992 | 0.7741 |
| **Test** | **HMM** | `[TEST]` | `[TEST]` | `[TEST]` | `[TEST]` | `[TEST]` |
| **Test** | **Most-frequent-tag baseline** | `[TEST]` | `[TEST]` | `[TEST]` | `[TEST]` | `[TEST]` |

Validation contains 21,215 tokens: 17,151 known and 4,064 unknown (19.2%).

On validation the HMM is only 0.40 percentage points more accurate than the baseline. The transition model helps on unknown words (+5.4 points), where the previous tag is useful evidence, but the HMM is slightly worse on known words (−0.8 points). The HMM alone is right on 983 tokens and the baseline alone on 898, so most of what context gains is lost again elsewhere.

Unknown words are the main weakness. They make up 19.2% of validation tokens but 59.8% of the HMM's errors (2,677 of 4,480). All of them share one `<UNK>` emission probability per tag, so the model cannot use the prefixes and suffixes that carry much of the grammatical information in an Amharic word.

### Strongest and weakest tags

| Tag (validation) | Support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| PUNC | 1,455 | 0.998 | 0.994 | 0.996 |
| PREP | 579 | 0.884 | 0.912 | 0.898 |
| N | 7,553 | 0.859 | 0.881 | 0.870 |
| VP | 1,717 | 0.536 | 0.583 | 0.559 |
| VPC | 99 | 0.375 | 0.091 | 0.146 |
| PRONPC | 8 | 0.000 | 0.000 | 0.000 |

PUNC is nearly perfect because punctuation marks are a small, closed set. PREP is also strong, probably because it covers a limited set of frequent words. The weakest tags are mostly rare ones, such as ADJPC, NUMPC and PRONPC, with fewer than ten validation tokens each. VP is the important exception: it is frequent but still reaches only 0.559.

### Most frequent confusions

| Rank | Gold tag | Predicted tag | Validation tokens | Share of the gold tag |
|---:|---|---|---:|---:|
| 1 | N | NP | 418 | 5.5% |
| 2 | VP | NP | 264 | 15.4% |
| 3 | NP | N | 241 | 6.7% |
| 4 | NP | VP | 218 | 6.1% |
| 5 | VP | N | 183 | 10.7% |

All five are confusions among N, NP and VP. In WIC, NP and VP mark nouns and verbs with an attached preposition. The difference therefore often lies inside the word, which a whole-word model cannot see when the word is unknown.

`[TEST]` Insert the test table from `results/top5_confusions.csv`, the figure `results/confusion_matrix.png` (gold tags in rows, predictions in columns, each row sums to 1), and check whether these patterns also hold on the test set.

### Reproducibility

`python -m src.pipeline` rebuilds the split, the model and the evaluation from the raw WIC file in a clean directory. It then compares the results with the saved files. The article split uses seed 42, and training and decoding contain no other random step. Package versions are fixed in `requirements.txt`.

## References

- Gambäck, B., Olsson, F., Alemu Argaw, A., & Asker, L. (2009). Methods for Amharic Part-of-Speech Tagging. *Proceedings of the First Workshop on Language Technologies for African Languages*, 104–111. https://aclanthology.org/W09-0715/
- Tachbelie, M. Y., & Menzel, W. (2009). Amharic Part-of-Speech Tagger for Factored Language Modeling. *Proceedings of RANLP-2009*, 428–433. https://aclanthology.org/R09-1077/
