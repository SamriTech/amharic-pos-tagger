# Report Sections — Person 1 (Data, Preprocessing, Tokenisation, and CLI)

This document contains Person 1's report contributions for Deliverable D08 (Technical Report):

1. **Chapter 1 — Introduction** (draft for team verification)
2. **Chapter 2 — Literature Review (Section 2.1: POS Tagging & Amharic Corpora)**
3. **Chapter 3 — Data and Preprocessing** (complete chapter with measured WIC statistics)
4. **Chapter 4 — Method (Tokenisation Policy & Integrated Command-Line Tagger)**

---

## Chapter 1 — Introduction

### 1.1 Background and Motivation

Part-of-speech (POS) tagging is the sequence labeling task of assigning each token in a sentence its contextually appropriate grammatical category (such as noun, verb, adjective, or preposition). Accurate POS tags serve as foundational features for downstream natural language processing (NLP) applications, including syntactic parsing, named entity recognition, lemmatization, information extraction, and machine translation.

Amharic—a Semitic language and the working language of the federal government of Ethiopia—presents substantial challenges for statistical POS tagging. Its rich inflectional and derivational morphology combines stems with prepositional prefixes (`በ-`, `ለ-`, `ከ-`, `የ-`), object/possessive suffixes, and enclitic conjunctions (`-ና`, `-ም`), producing large numbers of surface word forms and high out-of-vocabulary (OOV) rates. In addition, the Amharic Ethiopic script (_Fidel_) exhibits orthographic variation and lacks capitalization cues.

### 1.2 Problem Statement

Given a raw Amharic sentence $W = (w_1, w_2, \dots, w_n)$, the task is to predict the most probable tag sequence $\hat{T} = (t_1, t_2, \dots, t_n)$ drawn from the original 31-tag Walta Information Center (WIC) tagset using a supervised probabilistic sequence model trained solely on manually annotated news data, without relying on external HMM or tagging libraries.

### 1.3 Objectives and Scope

The project fulfills the following objectives:

1. Inspect and parse the vertical-format WIC corpus into clean, sentence-level word–tag sequences with a leak-free, seeded 80/10/10 article-level split.
2. Estimate first-order Hidden Markov Model (HMM) parameters ($\pi, A, B$) strictly from training data using Maximum Likelihood Estimation (MLE) with add-$\alpha$ smoothing and `<UNK>` rare-word handling tuned on validation data.
3. Implement log-space Viterbi decoding with backpointers from scratch, verified via a full worked hand trace and a float64 underflow demonstration.
4. Build a runnable command-line POS tagger that loads frozen parameters from disk without retraining, applies a consistent raw-text tokenisation policy, and marks unknown words.
5. Evaluate the frozen model once on the held-out WIC test set against a most-frequent-tag baseline, apply it to at least 500 unannotated sentences from the General-Purpose Amharic Corpus (GPAC), perform a manual 20-sentence GPAC evaluation, and analyse errors across both corpora.

Iterative unsupervised estimation methods (Forward–Backward and Baum–Welch) are explicitly outside scope because supervised gold annotations are available in WIC.

---

## Chapter 2 — Literature Review (Section 2.1)

### 2.1 Part-of-Speech Tagging and Amharic Annotated Resources

POS tagging resolves lexical ambiguity by combining lexical evidence (which tags a word can take) with syntactic context (which tag sequences are probable in the language) (Jurafsky & Martin, 2024). While rule-based taggers depend on hand-crafted morphological and contextual rules, statistical sequence models such as HMMs learn lexical and contextual regularities directly from manually annotated corpora.

For Amharic, the Walta Information Center (WIC) news corpus—manually annotated with a 31-tag morphosyntactic tagset designed to capture fused prepositions and conjunctions (e.g., `NP`, `VP`, `NPC`, `VPC`, `VREL`)—has served as the standard benchmark for Amharic POS tagging research (Demeke & Getachew, 2006; Gambäck et al., 2009; Tachbelie & Menzel, 2009). Prior studies note that because Amharic attaches prepositions and conjunctions directly to content words, tagsets either encode compound morphosyntactic tags (as in WIC) or rely on morphological segmentation prior to tagging. To assess out-of-domain generalization beyond news text, the unannotated General-Purpose Amharic Corpus (GPAC) provides broader web and multi-domain Amharic text (Gereme et al., 2021).

---

## Chapter 3 — Data and Preprocessing

### 3.1 Raw WIC Format Inspection

Before writing parser code, the raw downloaded file `data/raw/wic.vert.gz` (source: `https://nlp.fi.muni.cz/projects/habit/download/wic.vert.gz`, SHA-256: `b15d9bbd299f184cc0c4c48cd4176da197e99bebc47ccec766cfa8ecf0723f35`) was inspected programmatically (`src/inspect_wic.py`, `src/inspect_details.py`, `src/inspect_edge_cases.py`). Inspection revealed four critical structural properties:

1. **Three tab-separated columns:** Standard token lines contain three fields: `(Amharic word, POS tag, SERA transliteration)` (200,545 lines), e.g., `ልዩ	ADJ	lyu`.
2. **Article and metadata markup without `<s>` tags:** The corpus contains exactly `1,065` `<doc id="...">` article headers, `1,065` `<title>...</title>` blocks, and `1,065` `<dateline ... />` tags, with no `</doc>` or explicit `<s>`/`</s>` sentence tags.
3. **Sentence boundaries:** Sentences terminate at `</title>`, at article transitions (`<doc>`), and on tokens ending with sentence-final punctuation (`።`, `!`, `?`). Periods (`.`) appear inside abbreviations and decimals (e.g., `6.8`, `8.5621`) and were therefore not treated as sentence breaks.
4. **Malformed lines:** Inspection identified `16` two-column lines missing a POS tag column and `31` lines with empty word tokens (`['', 'PUNC', '']`, `['', 'V', '']`, `['', 'VN', '']`). Context inspection showed that line `10941` (`።	::`) was a sentence-final Ethiopic full stop missing its `PUNC` label, whereas the remaining `15` two-column lines (`1	1`, `75	75`, `1 298	1 298`) were stray article-footer numbers.

### 3.2 Cleaning Decisions, Punctuation Policy, and Tagset Preservation

All preprocessing decisions were logged with exact counts in `results/preprocessing_log.csv` (`src/preprocess.py`):

- **Tagset preservation:** All `31` original WIC POS tags were retained without renaming or merging.
- **Punctuation handling:** Punctuation tokens were kept with their original WIC `PUNC` tag because sentence-final and clause-internal punctuation carry strong transition signals (e.g., `V → PUNC` in verb-final Amharic syntax).
- **Token alignment:** Existing WIC token–tag boundaries were never re-tokenised.
- **Malformed entry resolution and token reconciliation:**
  - **Fixed (1 token):** Line `10941` (`።	::`) was restored to `('።', 'PUNC')`.
  - **Dropped (46 tokens):** `15` stray 2-column footer number lines lacking POS tags and `31` empty-word lines (`28` `PUNC`, `2` `V`, `1` `VN`) were dropped.
  - **Exact reconciliation:** `200,561` raw non-markup lines $-$ `46` dropped tokens $=$ `200,515` retained tokens across `8,078` sentences.

### 3.3 Seeded Article-Level Split and Leakage Controls

To prevent topical or lexical leakage across subsets, WIC was split **by article (`article_id`)**, never by sentence or token, using a fixed deterministic seed (`seed = 42`). Sorted article IDs were shuffled with `random.Random(42)` and allocated 80% / 10% / 10% using round-half-to-even with the remainder assigned to test (`852` train, `106` validation, `107` test; saved in `data/split_manifest.csv`). Automated assertions verify that pairwise article-ID intersections among `train.jsonl`, `validation.jsonl`, and `test.jsonl` are empty, every article appears exactly once, and every sentence has equal non-zero word and tag lengths.

### 3.4 Measured Corpus Statistics and Tag Inventory

Table 3.1 reports the exact measured counts across subsets (`results/corpus_summary.csv`).

**Table 3.1: Measured WIC corpus statistics by article-level split (`seed = 42`).**

| Subset           |  Articles | Sentences |      Tokens | Distinct Word Types | Unique Tags |
| ---------------- | --------: | --------: | ----------: | ------------------: | ----------: |
| Train (80%)      |       852 |     6,417 |     158,774 |              29,095 |          31 |
| Validation (10%) |       106 |       847 |      21,215 |               7,816 |          30 |
| Test (10%)       |       107 |       814 |      20,526 |               7,474 |          30 |
| **Overall**      | **1,065** | **8,078** | **200,515** |          **33,912** |      **31** |

All 31 original WIC tags occur in training; validation and test each observe 30 tags because the rarest tag (`INT`, 2 total occurrences in WIC) appears only in the training split. The distribution is highly skewed (`results/tag_inventory.csv`): nouns (`N`: 71,283; 35.55%) and prepositional noun phrases (`NP`: 33,456; 16.69%) together account for over half (52.24%) of all tokens, followed by `VP` (15,411; 7.69%), `PUNC` (13,783; 6.87%), `V` (12,535; 6.25%), `ADJ` (8,925; 4.45%), `VREL` (7,481; 3.73%), `NUMCR` (5,791; 2.89%), `PREP` (5,536; 2.76%), and `VN` (5,236; 2.61%).

---

## Chapter 4 — Method (Tokenisation and Integrated CLI Tagger)

### 4.X Shared Raw-Text Tokenisation Policy (`src/tokenize.py`)

While WIC retains its gold token alignments, raw Amharic input (for both the CLI and GPAC) must be segmented consistently with WIC's punctuation conventions. `src/tokenize.py` implements:

- `tokenize_sentence(text)`: separates Ethiopic punctuation (`።`, `፣`, `፤`, `፥`, `፦`, `፧`, `፨`, `፡`) and standard punctuation (`!`, `?`, `,`, `;`, `:`, `"`, `'`, `(`, `)`, `[`, `]`, `/`, quotes) into standalone tokens while preserving decimal numbers such as `6.8` or `8.5621` via lookaround matching `(?<!\d)\.(?!\d)`.
- `split_sentences(text)`: segments multi-sentence raw text on sentence-ending punctuation (`።`, `!`, `?`) followed by whitespace or line breaks.

### 4.X Integrated Command-Line POS Tagger (`src/cli.py`)

To deliver a standalone inference tool without retraining, `src/cli.py` loads the frozen model artifacts (`model/parameters.npz` and `model/metadata.json`) directly from disk, tokenises input sentences with `src/tokenize.py`, invokes Person 3's log-space Viterbi decoder (`src.viterbi.decode`), and prints each original Amharic surface word beside its predicted tag, `[KNOWN]` / `[<UNK>]` vocabulary status, and sentence log probability.

The CLI supports three modes: interactive stdin (`python -m src.cli --model-dir model`), single-string tagging (`--text "..."`), and batch file processing with TSV export (`--input-file ... --output-tsv ...`).

**Demonstration on Five Non-WIC Sentences (`data/demo_sentences.txt` → `results/cli_demo.tsv`):**
Running `PYTHONUTF8=1 python -m src.cli --model-dir model --input-file data/demo_sentences.txt --output-tsv results/cli_demo.tsv` tagged 5 newly written non-WIC Amharic sentences (42 tokens total: 32 `KNOWN`, 10 `<UNK>`):

1. `ኢትዮጵያ በአፍሪካ ቀንድ የምትገኝ ታሪካዊ ሀገር ናት።` — log score `-51.3993` (`<UNK>`: `የምትገኝ` → `VP`, `ናት` → `V`)
2. `ተማሪዎቹ የነገውን ፈተና በጥሩ ሁኔታ ለማለፍ እየተዘጋጁ ነው።` — log score `-60.4940` (`<UNK>`: `የነገውን` → `NP`, `ለማለፍ` → `VP`)
3. `ዛሬ ጠዋት በአዲስ አበባ ቀላል ዝናብ ዘነበ።` — log score `-59.2615` (`<UNK>`: `ጠዋት` → `VP`)
4. `ቴክኖሎጂ በትምህርትና በጤና ዘርፍ ትልቅ ለውጥ እያመጣ ይገኛል።` — log score `-62.9763` (`<UNK>`: `እያመጣ` → `VP`)
5. `ጓደኛዬ ከዩኒቨርሲቲ ከተመረቀ በኋላ አዲስ ሥራ ጀመረ።` — log score `-37.5062` (`<UNK>`: `ጓደኛዬ` → `NP`, `ከዩኒቨርሲቲ` → `N`, `ከተመረቀ` → `NP`, `ሥራ` → `N`)

These examples confirm that the CLI operates independently of training data, preserves original Amharic orthography, flags every OOV word mapped to `<UNK>`, and illustrates realistic OOV disambiguation (for instance, correctly predicting `የነገውን` as `NP` and `ለማለፍ` as `VP`, while misclassifying the unseen adverb `ጠዋት` as `VP` and unseen noun `ጓደኛዬ` as `NP` due to context-driven transition probabilities).
