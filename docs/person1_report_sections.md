# Person 1: Report Sections

This document contains Person 1's report contributions for Deliverable D08 (Technical Report):

1. **Chapter 1 — Introduction**
2. **Chapter 2 — Literature Review (Section 2.1: POS Tagging and Amharic Corpora)**
3. **Chapter 3 — Data and Preprocessing**
4. **Chapter 4 — Method (Tokenisation Policy and Integrated CLI Tagger)**

---

## Chapter 1 — Introduction

### 1.1 Background and Motivation

Part-of-speech (POS) tagging is the sequence labeling task of assigning each token in a sentence its contextually appropriate grammatical category (such as noun, verb, adjective, or preposition). Accurate POS tags serve as foundational features for downstream natural language processing (NLP) tasks, including syntactic parsing, named entity recognition, lemmatization, information extraction, and machine translation.

Amharic—a Semitic language and the working language of the federal government of Ethiopia—poses substantial challenges for statistical POS tagging. Its rich inflectional and derivational morphology attaches prepositional prefixes (`በ-`, `ለ-`, `ከ-`, `የ-`), object/possessive suffixes, and enclitic conjunctions (`-ና`, `-ም`) directly to stems, creating a large surface vocabulary and high out-of-vocabulary (OOV) rates. In addition, the Ethiopic script (_Fidel_) exhibits orthographic variation and provides no capitalization cues.

### 1.2 Problem Statement

Given an Amharic sentence $W = (w_1, w_2, \dots, w_n)$, the task is to predict the most probable tag sequence $\hat{T} = (t_1, t_2, \dots, t_n)$ over the original 31-tag Walta Information Center (WIC) tagset using a supervised probabilistic sequence model trained solely on manually annotated news text, implemented without external HMM or tagging libraries.

### 1.3 Objectives and Scope

This project accomplishes the following objectives:

1. Inspect and parse the vertical-format WIC corpus into clean, sentence-level word–tag sequences with a leak-free, seeded 80/10/10 article-level split.
2. Estimate first-order Hidden Markov Model (HMM) parameters ($\pi, A, B$) strictly from training data via Maximum Likelihood Estimation (MLE) with add-$\alpha$ smoothing and `<UNK>` handling selected on validation data.
3. Implement log-space Viterbi decoding with backpointers from scratch, verified through a worked hand trace and a float64 underflow demonstration.
4. Build a runnable command-line POS tagger that loads frozen parameters from disk without retraining, applies a shared tokenisation policy, and explicitly marks unknown words.
5. Evaluate the frozen model once on the held-out WIC test split against a most-frequent-tag baseline, apply it to at least 500 unannotated sentences from the General-Purpose Amharic Corpus (GPAC), evaluate against a manually tagged 20-sentence GPAC sample, and analyse errors across both corpora.

Unsupervised parameter estimation algorithms (Forward–Backward and Baum–Welch) are outside scope because supervised gold annotations are available in WIC.

---

## Chapter 2 — Literature Review (Section 2.1)

### 2.1 Part-of-Speech Tagging and Amharic Annotated Data

POS tagging resolves lexical ambiguity—where one surface word can play multiple grammatical roles—by combining lexical probability with local syntactic context (Jurafsky & Martin, 2024). Statistical sequence models learn these word–tag and tag–tag regularities directly from manually annotated corpora rather than relying on hand-written rules.

For Amharic, the Walta Information Center (WIC) news corpus is a widely used manually annotated POS resource (Demeke & Getachew, 2006). Because Amharic attaches prepositions and conjunctions to content words, the 31-tag WIC tagset encodes compound morphosyntactic categories (such as `NP`, `VP`, `NPC`, `VPC`, and `VREL`) alongside basic tags (`N`, `V`, `ADJ`, `ADV`, `PREP`). While WIC enables supervised training in the news domain, evaluating domain generalization requires unannotated multi-domain Amharic text such as the General-Purpose Amharic Corpus (GPAC) (Gereme et al., 2021).

---

## Chapter 3 — Data and Preprocessing

### 3.1 Raw WIC Format Inspection

Before writing parser code, `data/raw/wic.vert.gz` (source: `https://nlp.fi.muni.cz/projects/habit/download/wic.vert.gz`; SHA-256: `b15d9bbd299f184cc0c4c48cd4176da197e99bebc47ccec766cfa8ecf0723f35`) was inspected using `src/inspect_wic.py`, `src/inspect_details.py`, and `src/inspect_edge_cases.py`. Inspection revealed four structural properties:

1. **Three tab-separated columns:** Standard token lines (`200,545` lines) store `(Amharic word, POS tag, SERA transliteration)`, e.g., `ልዩ	ADJ	lyu`.
2. **Article markup without `<s>` tags:** The file contains `1,065` `<doc id="...">` headers, `1,065` `<title>...</title>` blocks, and `1,065` `<dateline ... />` tags, with no `</doc>` or explicit `<s>`/`</s>` tags.
3. **Sentence boundaries:** Sentences end at `</title>`, at `<doc>` transitions, and on tokens ending with sentence-final punctuation (`።`, `!`, `?`). Periods (`.`) appear inside decimals and abbreviations (e.g., `6.8`, `8.5621`) and were not used as sentence breaks.
4. **Malformed lines:** Inspection found `16` two-column lines missing a POS tag and `31` empty-word lines (`['', 'PUNC', '']`, `['', 'V', '']`, `['', 'VN', '']`). Context checks showed line `10941` (`።	::`) was a sentence-final Ethiopic full stop missing its `PUNC` tag, while the other `15` two-column lines (`1	1`, `75	75`, `1 298	1 298`) were stray article-footer numbers.

### 3.2 Cleaning Decisions, Punctuation Policy, and Tagset Preservation

All corpus-changing decisions were logged with exact counts in `results/preprocessing_log.csv` (`src/preprocess.py`):

- **Original tagset preserved:** All `31` original WIC tags were kept without renaming or merging.
- **Punctuation retained:** Punctuation tokens keep their original `PUNC` tag because they provide strong boundary signals (e.g., `V → PUNC`).
- **Gold alignment preserved:** Labelled WIC tokens were never re-tokenised.

**Table 3.1: Summary of logged WIC preprocessing decisions (`results/preprocessing_log.csv`).**

| Decision         | Reason                                                  |       Count | Example                                             |
| ---------------- | ------------------------------------------------------- | ----------: | --------------------------------------------------- |
| `fixed_tag`      | Missing `PUNC` tag on sentence-final Ethiopic full stop |           1 | Line 10941: `።\t::` → `('።', 'PUNC')`               |
| `dropped_token`  | Malformed 2-column stray article-footer numbers         |          15 | Lines 34243 (`1 298`), 42943 (`1`), 121081 (`75`)   |
| `dropped_token`  | Empty word token field                                  |          31 | `28 PUNC`, `2 V`, `1 VN` (e.g., lines 20093, 23201) |
| **Net retained** | `200,561` raw token lines − `46` dropped                | **200,515** | `8,078` sentences, `31` original WIC tags           |

### 3.3 Seeded Article-Level Split and Leakage Controls

WIC was split **by article (`article_id`)**, never by sentence or token, using `seed = 42` (`random.Random(42)` on sorted article IDs). Articles were allocated 80% / 10% / 10% using round-half-to-even with the remainder assigned to test (`852` train, `106` validation, `107` test; saved in `data/split_manifest.csv`). Automated checks confirm empty pairwise `article_id` intersections across splits, every article retained once, and equal non-zero word and tag lengths for every sentence.

### 3.4 Measured Corpus Statistics and Tag Inventory

Table 3.2 reports the exact measured statistics across subsets (`results/corpus_summary.csv`), and Table 3.3 summarizes the tag distribution (`results/tag_inventory.csv`).

**Table 3.2: Measured WIC corpus statistics by article-level split (`seed = 42`).**

| Subset           |  Articles | Sentences |      Tokens | Distinct Word Types | Unique Tags |
| ---------------- | --------: | --------: | ----------: | ------------------: | ----------: |
| Train (80%)      |       852 |     6,417 |     158,774 |              29,095 |          31 |
| Validation (10%) |       106 |       847 |      21,215 |               7,816 |          30 |
| Test (10%)       |       107 |       814 |      20,526 |               7,474 |          30 |
| **Overall**      | **1,065** | **8,078** | **200,515** |          **33,912** |      **31** |

All 31 original tags occur in training; validation and test each observe 30 tags because the rarest tag (`INT`, 2 total occurrences) lands solely in training.

**Table 3.3: Top 10 WIC POS tags across all 200,515 retained tokens (`results/tag_inventory.csv`).**

| Tag                 |    Count | Share (%) | Tag                 |       Count |   Share (%) |
| ------------------- | -------: | --------: | ------------------- | ----------: | ----------: |
| `N`                 |   71,283 |    35.55% | `ADJ`               |       8,925 |       4.45% |
| `NP`                |   33,456 |    16.69% | `VREL`              |       7,481 |       3.73% |
| `VP`                |   15,411 |     7.69% | `NUMCR`             |       5,791 |       2.89% |
| `PUNC`              |   13,783 |     6.87% | `PREP`              |       5,536 |       2.76% |
| `V`                 |   12,535 |     6.25% | `VN`                |       5,236 |       2.61% |
| _Remaining 21 tags_ | _21,078_ |  _10.51%_ | **Total (31 tags)** | **200,515** | **100.00%** |

---

## Chapter 4 — Method (Tokenisation and Integrated CLI Tagger)

### 4.X Shared Raw-Text Tokenisation Policy (`src/tokenize.py`)

For raw unannotated Amharic text (CLI inputs and GPAC), `src/tokenize.py` implements a shared tokenisation policy aligned with WIC's punctuation conventions:

- `tokenize_sentence(text)`: separates Ethiopic punctuation (`።`, `፣`, `፤`, `፥`, `፦`, `፧`, `፨`, `፡`) and standard punctuation (`!`, `?`, `,`, `;`, `:`, `"`, `'`, `(`, `)`, `[`, `]`, `/`, quotes) into standalone tokens while preserving decimal numbers (`6.8`, `8.5621`) via `(?<!\d)\.(?!\d)`.
- `split_sentences(text)`: segments raw multi-sentence text on sentence-ending punctuation (`።`, `!`, `?`) followed by whitespace or line breaks.

### 4.X Integrated Command-Line POS Tagger (`src/cli.py`)

`src/cli.py` loads the frozen model artifacts (`model/parameters.npz` and `model/metadata.json`) from disk without retraining, tokenises raw input via `src/tokenize.py`, invokes log-space Viterbi (`src.viterbi.decode`), and prints each original Amharic word beside its predicted tag, `[KNOWN]` / `[<UNK>]` status, and sentence log score. The optional GUI was deferred to prioritize a verified, reproducible CLI.

**CLI Usage Instructions:**

- **Interactive mode:** `PYTHONUTF8=1 python -m src.cli --model-dir model`
- **Single sentence mode:** `PYTHONUTF8=1 python -m src.cli --model-dir model --text "ኢትዮጵያ በአፍሪካ ቀንድ የምትገኝ ሀገር ናት።"`
- **Batch file mode (5 non-WIC demo sentences):** `PYTHONUTF8=1 python -m src.cli --model-dir model --input-file data/demo_sentences.txt --output-tsv results/cli_demo.tsv`

**Demonstration on Five Non-WIC Sentences (`data/demo_sentences.txt` → `results/cli_demo.tsv`):**
Tagging five newly written non-WIC Amharic sentences produced 42 tokens (`32` `KNOWN`, `10` `<UNK>`):

1. `ኢትዮጵያ በአፍሪካ ቀንድ የምትገኝ ታሪካዊ ሀገር ናት።` — log score `-51.3993` (`<UNK>`: `የምትገኝ` → `VP`, `ናት` → `V`)
2. `ተማሪዎቹ የነገውን ፈተና በጥሩ ሁኔታ ለማለፍ እየተዘጋጁ ነው።` — log score `-60.4940` (`<UNK>`: `የነገውን` → `NP`, `ለማለፍ` → `VP`)
3. `ዛሬ ጠዋት በአዲስ አበባ ቀላል ዝናብ ዘነበ።` — log score `-59.2615` (`<UNK>`: `ጠዋት` → `VP`)
4. `ቴክኖሎጂ በትምህርትና በጤና ዘርፍ ትልቅ ለውጥ እያመጣ ይገኛል።` — log score `-62.9763` (`<UNK>`: `እያመጣ` → `VP`)
5. `ጓደኛዬ ከዩኒቨርሲቲ ከተመረቀ በኋላ አዲስ ሥራ ጀመረ።` — log score `-37.5062` (`<UNK>`: `ጓደኛዬ` → `NP`, `ከዩኒቨርሲቲ` → `N`, `ከተመረቀ` → `NP`, `ሥራ` → `N`)

These outputs verify that the CLI runs solely from saved parameters, preserves original Amharic orthography, marks every token mapped to `<UNK>`, and illustrates how transitions disambiguate unseen forms (`የነገውን` → `NP`, `ለማለፍ` → `VP`) while failing on OOV/domain-shifted tokens such as `ጠዋት` (`VP`) and `ዘነበ` (`N`).

---

## References

- Demeke, G. A., & Getachew, M. (2006). Manual annotation of Amharic news documents with part-of-speech tags. Ethiopian Languages Research Center (ELRC) / Walta Information Center (WIC) Corpus.
- Gereme, F. B., Zhu, W., Ayall, T., & Alemu, D. (2021). Combating fake news in "low-resource" languages: Amharic fake news detection accompanied by resource crafting. _Information_, 12(1), 20. https://doi.org/10.3390/info12010020
- Jurafsky, D., & Martin, J. H. (2024). _Speech and Language Processing_ (3rd ed. draft), Chapter 8: Sequence Labeling for Parts of Speech and Named Entities.
