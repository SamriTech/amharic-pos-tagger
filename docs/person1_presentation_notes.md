# Person 1: Presentation Notes (2 Slides)

**Role:** Problem overview, WIC inspection & article-level split, and live CLI demonstration.  
**Artifacts:** `src/inspect_wic.py`, `src/preprocess.py`, `src/tokenize.py`, `src/cli.py`, `results/corpus_summary.csv`, `results/preprocessing_log.csv`, `results/cli_demo.tsv`.

---

## Slide 1: WIC Inspection, Cleaning & Article-Level Split

- **Goal:** Supervised first-order HMM POS tagger for Amharic (`31` original WIC tags; log-space Viterbi from scratch).
- **Raw WIC inspection (`wic.vert.gz`, SHA-256 recorded):**
  - 3 columns (`word | POS tag | transliteration`); `1,065` `<doc>` articles; **no `<s>` tags** (sentences split on `</title>`, `<doc>`, `[።, !, ?]`).
  - **47 malformed lines caught:** `1` missing `PUNC` tag fixed (`10941: ።\t::`), `46` dropped (`15` stray footer numbers + `31` empty words).
  - **Exact reconciliation:** `200,561 − 46 = 200,515` retained tokens (`8,078` sentences); punctuation & all `31` tags kept.
- **Leak-free 80/10/10 split by article (`seed = 42`, zero article overlap):**
  - Train: `852` articles (`6,417` sents, `158,774` tokens, `31` tags)
  - Validation: `106` articles (`847` sents, `21,215` tokens, `30` tags)
  - Test: `107` articles (`814` sents, `20,526` tokens, `30` tags)
- **Say:** "Before coding the parser, we inspected `wic.vert.gz` and found three columns, no `<s>` tags, and 47 malformed lines. We fixed one missing full-stop tag, dropped 46 invalid entries, and reconciled all 200,515 tokens exactly. To prevent leakage across sentences from the same story, we split strictly by article ID using seed 42."

---

## Slide 2: Shared Tokeniser & Live CLI Demonstration

- **Shared tokeniser (`src/tokenize.py`):** separates Ethiopic & standard punctuation (`።`, `፣`, `፤`, etc.) while preserving decimals (`6.8`); reused by CLI and GPAC.
- **Standalone CLI (`src/cli.py`):** loads frozen `model/parameters.npz` and `model/metadata.json` from disk (**no retraining**), calls `src.viterbi.decode`, prints original words, predicted tags, `[KNOWN]` / `[<UNK>]` markers, and log score.
- **Live demo command (5 non-WIC sentences → `results/cli_demo.tsv`):**
  `PYTHONUTF8=1 python -m src.cli --model-dir model --input-file data/demo_sentences.txt --output-tsv results/cli_demo.tsv`
- **Observed output (`42` tokens: `32` known, `10` `<UNK>`):** context recovers plausible tags for unseen words like `የነገውን` (`NP`) and `ለማለፍ` (`VP`), while unseen `ጠዋት` (`VP`) and news-biased `ዘነበ` (`N`) illustrate OOV and domain-shift limits.
- **Say:** "Here is our runnable CLI tagging five newly written sentences not in WIC. It loads the saved model directly from disk without retraining, preserves original Amharic text, and explicitly marks every out-of-vocabulary token as `<UNK>`."

---

## Likely Questions

- **Why split by article instead of sentence?** Adjacent sentences in one news article share vocabulary and topics; splitting by article prevents data leakage into validation and test.
- **Why keep punctuation tokens?** In verb-final Amharic syntax, punctuation provides strong transition cues (e.g., `V → PUNC` and `AUX → PUNC`).
- **Why did validation and test have 30 tags instead of 31?** The rarest tag (`INT`) occurs only twice in WIC, and both occurrences landed in the training split.
