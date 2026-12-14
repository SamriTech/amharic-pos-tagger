# Person 4: report sections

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
| **Test** | **HMM** | **79.55%** | **90.45%** | **31.31%** | **0.5308** | **0.7920** |
| **Test** | **Most-frequent-tag baseline** | 79.12% | 90.85% | 27.18% | 0.5154 | 0.7806 |

The test split contains 20,526 tokens: 16,744 known and 3,782 unknown (18.4%). Validation contains 21,215 tokens: 17,151 known and 4,064 unknown (19.2%). Test accuracy is close to validation accuracy for both systems, so there is no sign that the chosen settings were overfitted to the validation split.

On the test set the HMM is only 0.43 percentage points more accurate than the baseline. The transition model helps on unknown words (+4.1 points), where the previous tag is useful evidence, but the HMM is slightly worse on known words (−0.4 points). The HMM alone is right on 873 tokens and the baseline alone on 784, so most of what context gains is lost again elsewhere.

Unknown words are the main weakness. They make up 18.4% of test tokens but 61.9% of the HMM's errors (2,598 of 4,197). All of them share one `<UNK>` emission probability per tag, so the model cannot use the prefixes and suffixes that carry much of the grammatical information in an Amharic word.

### Strongest and weakest tags

| Tag (test) | Support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| PUNC | 1,379 | 0.998 | 0.994 | 0.996 |
| PREP | 547 | 0.854 | 0.960 | 0.904 |
| N | 7,410 | 0.864 | 0.891 | 0.878 |
| VP | 1,533 | 0.536 | 0.599 | 0.566 |
| VPC | 106 | 0.290 | 0.085 | 0.131 |
| PRONPC | 13 | 0.000 | 0.000 | 0.000 |

PUNC is nearly perfect because punctuation marks are a small, closed set. PREP is also strong, probably because it covers a limited set of frequent words. The weakest tags are mostly rare ones: NUMC, NUMPC, PREPC, PRONC and PRONPC all score 0 and have at most 13 test tokens each. INT does not occur in the test split, so its F1 is also set to 0; macro F1 over the 30 tags that do occur is 0.5485. VP is the important exception: it is frequent but still reaches only 0.566.

### Most frequent confusions

| Rank | Gold tag | Predicted tag | Test tokens | Share of the gold tag |
|---:|---|---|---:|---:|
| 1 | N | NP | 382 | 5.2% |
| 2 | VP | NP | 261 | 17.0% |
| 3 | NP | N | 223 | 6.7% |
| 4 | NP | VP | 174 | 5.2% |
| 5 | N | VP | 159 | 2.1% |

All five are confusions among N, NP and VP. In WIC, NP and VP mark nouns and verbs with an attached preposition. The difference therefore often lies inside the word, which a whole-word model cannot see when the word is unknown. The first four confusions are the same, in the same order, as on validation; only the fifth differs (VP tagged as N on validation).

![Row-normalised confusion matrix of the HMM on the test set](../results/confusion_matrix.png)

*Confusion matrix of the HMM on the test set. Gold tags are in rows and predicted tags in columns. Each row with gold tokens sums to 1.*

### Reproducibility

`python -m src.pipeline` rebuilds the split, the model and the evaluation from the raw WIC file in a clean directory. It then compares the results with the saved files. The article split uses seed 42, and training and decoding contain no other random step. Package versions are fixed in `requirements.txt`.

## References

- Gambäck, B., Olsson, F., Alemu Argaw, A., & Asker, L. (2009). Methods for Amharic Part-of-Speech Tagging. *Proceedings of the First Workshop on Language Technologies for African Languages*, 104–111. https://aclanthology.org/W09-0715/
- Tachbelie, M. Y., & Menzel, W. (2009). Amharic Part-of-Speech Tagger for Factored Language Modeling. *Proceedings of RANLP-2009*, 428–433. https://aclanthology.org/R09-1077/
