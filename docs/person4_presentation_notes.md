# Person 4: presentation notes

Scores here are from validation. Replace them with the test scores after the final run.

## Slide 1: How we evaluated
- The model was fixed before we touched the test set.
- Same 31 tags and same vocabulary for both systems.
- **Say:** "We chose the settings on validation data. The test set was kept for one final evaluation, so the result is not tuned to it."

## Slide 2: HMM and baseline
- HMM 78.9%, baseline 78.5%.
- Known words: 89.5% and 90.3%. Unknown words: 34.1% and 28.8%.
- **Say:** "The baseline ignores context and gives each word its usual tag. It is hard to beat. Context helps mainly when the word is unknown."

## Slide 3: Where it goes wrong
- Show the confusion matrix. Rows are correct tags, columns are predictions.
- The top five confusions are all among N, NP and VP.
- Unknown words are 19% of tokens but 60% of errors.

## Slide 4: Reproducing the results
- Run `python -m src.pipeline`. It rebuilds the results and compares them with the saved files.

## Likely questions
- **Why is macro F1 (0.50) much lower than accuracy (79%)?** Macro F1 counts all 31 tags equally, and the model fails on several very rare tags.
- **Why is the HMM slightly worse on known words?** A common tag sequence can outweigh a word's usual tag, even when the usual tag is right.
- **What is a known word?** One that appears at least twice in training, because k = 1 turns words seen once into `<UNK>`.
- **Precision or recall?** Precision: of the tokens we tagged N, how many are N. Recall: of the real N tokens, how many we found.
- **How would you improve it?** Use prefixes and suffixes to guess the tags of unknown words.
