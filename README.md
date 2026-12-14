# Amharic POS Tagger: First-Order HMM & Log-Space Viterbi

A supervised, first-order Hidden Markov Model (HMM) part-of-speech (POS) tagger for Amharic implemented from scratch in Python. Model parameters ($\pi, A, B$) are estimated via relative-frequency maximum likelihood with add-$\alpha$ smoothing on the Walta Information Center (WIC) corpus, decoded with a custom log-space Viterbi algorithm, evaluated once on a strictly isolated held-out WIC test split, and applied to the unannotated General-Purpose Amharic Corpus (GPAC) for out-of-domain evaluation and error analysis.

---

## 1. Overview

### 1.1 Technical Constraints & Permitted Tooling
* **Runtime:** Python 3.13
* **Permitted Libraries:** `numpy`, `pandas`, `matplotlib`, `seaborn`, and `scikit-learn` (strictly for evaluation metrics such as precision, recall, F1, and confusion matrices).
* **Prohibited Frameworks:** External HMM or sequence-tagging libraries (`nltk`, `hmmlearn`, `spaCy`, etc.) are **prohibited** for parameter estimation, smoothing, or decoding. All core modeling and decoding logic is implemented from scratch.

### 1.2 Mathematical & Modeling Specifications
* **First-Order Markov Assumption:** Each tag $t_i$ depends solely on the immediately preceding tag $t_{i-1}$ within the same sentence, and each observed token $w_i$ depends solely on its current tag $t_i$.
* **Strictly Within-Sentence Transitions:** Sentence boundaries are respected during both estimation and decoding. Transitions are counted only between adjacent tokens inside the same sentence ($C_{\text{pair}}(u, t)$ with valid successor denominator $C_{\text{out}}(u)$), never across sentence boundaries.
* **Relative-Frequency MLE with Add-$\alpha$ Smoothing:** Initial ($\pi$), transition ($A$), and emission ($B$) probabilities are estimated exclusively from the training split using add-$\alpha$ smoothing, with $|V| + 1$ vocabulary support to accommodate out-of-vocabulary tokens mapped to `<UNK>`.
* **Log-Space Viterbi Decoding:** Decoding is performed in log space ($\log \pi$, $\log A$, $\log B$) to prevent IEEE-754 float64 underflow on long sequences, tracking optimal predecessor states via backpointers with $O(n|T|^2)$ time complexity and $O(n|T|)$ space complexity.
* **Strict Test-Set Isolation:** All hyperparameter selection ($\alpha$, rare-word threshold $k$) and preprocessing/tokenization decisions are finalized on the training and validation splits only. `data/processed/test.jsonl` is evaluated exactly once under frozen model settings.

### 1.3 Verified WIC Corpus Statistics & Token Reconciliation
* **Raw Source (`data/raw/wic.vert.gz`):** https://nlp.fi.muni.cz/projects/habit/download/wic.vert.gz (`SHA-256: b15d9bbd299f184cc0c4c48cd4176da197e99bebc47ccec766cfa8ecf0723f35`)
* **Corpus Totals:** 1,065 news articles, 8,078 sentences, 200,515 retained tokens, and 31 unique original WIC POS tags.
* **Token Reconciliation:**
  * Raw token lines parsed: `200,561`
  * Dropped malformed tokens: `-46` (`15` missing-tag tokens, `31` empty-word tokens)
  * Tag corrections applied in-place: `1` (`line 10941: ። -> PUNC`)
  * **Retained tokens:** `200,515`
* **Deterministic Article-Level 80/10/10 Split (`seed=42`):**

| Split | Articles | Sentences | Tokens |
|---|---:|---:|---:|
| **Train** | 852 | 6,417 | 158,774 |
| **Validation** | 106 | 847 | 21,215 |
| **Test** | 107 | 814 | 20,526 |
| **Total** | **1,065** | **8,078** | **200,515** |

---

## 2. Architecture & Repository Layout

```text
amharic-pos-tagger/
├── .gitignore
├── requirements.txt
├── README.md
│
├── data/
│   ├── raw/
│   │   ├── wic.vert.gz                  # [Implemented] Raw WIC corpus (immutable)
│   │   └── gpac.txt                     # [Download, not in git] Raw GPAC corpus (1 GB)
│   ├── processed/
│   │   ├── train.jsonl                  # [Implemented] 80% article split (852 articles)
│   │   ├── validation.jsonl             # [Implemented] 10% article split (106 articles)
│   │   └── test.jsonl                   # [Implemented] 10% article split (107 articles)
│   ├── split_manifest.csv               # [Implemented] Article-to-split mapping & random seed
│   ├── demo_sentences.txt               # [Implemented] 5 non-WIC Amharic sentences for CLI demo
│   ├── gpac_sample_500.txt              # [Implemented] 500 sampled GPAC sentences
│   └── gpac_gold_20.tsv                 # [Implemented] 20 hand-tagged gold sentences (373 tokens)
│   ├── annotation/                      # [Implemented] Annotation sheets, filled by hand
│
├── model/
│   ├── .gitkeep                         # [Implemented]
│   ├── parameters.npz                   # [Implemented] Smoothed pi, A, B & log arrays
│   └── metadata.json                    # [Implemented] Tag order, vocab V, <UNK>, alpha, k
│
├── results/
│   ├── corpus_summary.csv               # [Implemented] Subset & overall WIC corpus counts
│   ├── tag_inventory.csv                # [Implemented] 31 original WIC tags, counts, and shares
│   ├── preprocessing_log.csv            # [Implemented] Auditable log of all corpus cleaning actions
│   ├── wic_inspection.txt               # [Implemented] Initial raw format & SHA-256 inspection
│   ├── wic_details.txt                  # [Implemented] Column, PUNC, and tag distribution checks
│   ├── wic_edge_cases.txt               # [Implemented] Context dump for malformed/empty lines
│   ├── cli_demo.tsv                     # [Implemented] Tagged CLI demo output
│   ├── pi.csv                           # [Implemented] Initial probability vector
│   ├── A.csv                            # [Implemented] Transition probability matrix
│   ├── A_heatmap.png                    # [Implemented] Transition matrix visualization
│   ├── B_top_words.csv                  # [Implemented] Top emitted tokens per POS tag
│   ├── validation_grid.csv              # [Implemented] Hyperparameter grid search log
│   ├── viterbi_trace.txt                # [Implemented] Step-by-step 3–4 word trace
│   ├── underflow_demo.txt               # [Implemented] Float64 underflow vs. log-space
│   ├── viterbi_samples.tsv              # [Implemented] Decoded sample sentences w/ <UNK>
│   ├── test_evaluation.csv              # [Implemented] Frozen test metrics (overall/per-tag)
│   ├── baseline_comparison.csv          # [Implemented] HMM vs. Most-Frequent-Tag baseline
│   ├── confusion_matrix.png             # [Implemented] Row-normalized 31x31 matrix
│   ├── top5_confusions.csv              # [Implemented] Top 5 off-diagonal tag confusions
│   ├── gpac_auto.tsv                    # [Implemented] 500 auto-tagged GPAC sentences
│   ├── gpac_annotation_agreement.csv    # [Implemented] Inter-annotator agreement (77.2%)
│   ├── gpac_adjudication.tsv            # [Implemented] Settled annotator disagreements, with reasons
│   ├── gpac_evaluation.csv              # [Implemented] GPAC accuracy and macro F1 against the gold sample
│   ├── gpac_per_tag.csv                 # [Implemented] GPAC per-tag precision, recall and F1
│   └── error_analysis.csv               # [Implemented] 10 analysed errors (5 WIC test, 5 GPAC)
│
└── src/
    ├── __init__.py                      # [Implemented]
    ├── inspect_wic.py                   # [Implemented] Raw WIC format & SHA-256 verification
    ├── inspect_details.py               # [Implemented] Detailed column, PUNC, and tag audits
    ├── inspect_edge_cases.py            # [Implemented] Malformed/empty-line context extraction
    ├── preprocess.py                    # [Implemented] WIC parser, cleaner, & 80/10/10 article splitter
    ├── tokenize.py                      # [Implemented] Shared raw-text Amharic tokenizer
    ├── cli.py                           # [Implemented] Saved-model command-line POS tagger
    ├── train.py                         # [Implemented] HMM estimation & grid search
    ├── viterbi.py                       # [Implemented] Log-space Viterbi decoder
    ├── baseline.py                      # [Implemented] Most-frequent-tag baseline
    ├── evaluate.py                      # [Implemented] Metrics & confusion matrix generator
    ├── pipeline.py                      # [Implemented] End-to-end reproduction runner
    ├── gpac.py                          # [Implemented] GPAC sampling and tagging
    └── gpac_annotation.py               # [Implemented] Annotation sheets, agreement, gold file, scores
```

---

## 3. Installation, Environment Setup & Git Workflow

### 3.1 Environment Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/SamriTech/amharic-pos-tagger.git
   cd amharic-pos-tagger
   ```

2. **Create and activate a Python 3.13 virtual environment:**
   ```bash
   python -m venv .venv

   # Windows (Git Bash)
   source .venv/Scripts/activate

   # macOS / Linux
   source .venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

### 3.2 Git Collaboration Workflow

Contributors should follow a clean branch-and-pull workflow to keep `main` reproducible at all times:

```bash
# 1. Sync local main before starting work
git checkout main
git pull origin main

# 2. Create a focused feature branch
git checkout -b feat/module-name

# 3. Stage, commit, and push changes
git add src/your_module.py results/your_artifact.csv
git commit -m "feat(module): concise description of changes"
git push -u origin feat/module-name
```

Open a pull request against `main` once all verification checks pass. Do not commit untracked virtual environments (`.venv/`) or modify `data/raw/wic.vert.gz`.

---

## 4. Pipeline & Module Specifications

### 4.1 Implemented Modules

| Module | Purpose & Responsibilities | Key Outputs |
|---|---|---|
| `src/inspect_wic.py` | Computes SHA-256 checksum and inspects raw verticalized WIC structure. | `results/wic_inspection.txt` |
| `src/inspect_details.py` | Audits column structure, `PUNC` alignment, and the 31-tag inventory. | `results/wic_details.txt` |
| `src/inspect_edge_cases.py` | Extracts surrounding context for malformed and empty token lines. | `results/wic_edge_cases.txt` |
| `src/preprocess.py` | Parses `wic.vert.gz`, drops 46 malformed lines, fixes line `10941`, and performs deterministic article-level 80/10/10 splitting (`seed=42`). | `data/processed/*.jsonl`, `data/split_manifest.csv`, `results/corpus_summary.csv`, `results/tag_inventory.csv`, `results/preprocessing_log.csv` |
| `src/tokenize.py` | Shared Amharic raw-text tokenizer separating Ethiopic punctuation (`።`, `፣`, `፤`, `፥`, `፧`, etc.) and standard punctuation from lexical tokens. | Imported by `src/cli.py` and planned downstream modules |
| `src/cli.py` | Loads serialized model artifacts from `model/` and tags interactive or file-based Amharic input. | `results/cli_demo.tsv` (when invoked with `--output-tsv`) |

### 4.2 Modelling, Evaluation & GPAC Modules

* **`src/train.py`** `[Implemented]`
  * Computes $C_{\text{start}}(t)$, $C_{\text{pair}}(u, t)$, $C_{\text{out}}(u)$, and $C(t, w)$ strictly from `data/processed/train.jsonl`.
  * Runs grid search over $\alpha \in \{1.0, 0.1, 0.01\} \times k \in \{1, 2\}$ on `data/processed/validation.jsonl`.
  * Serializes the selected model to `model/parameters.npz` and `model/metadata.json`, and exports `results/pi.csv`, `results/A.csv`, `results/A_heatmap.png`, `results/B_top_words.csv`, and `results/validation_grid.csv`.

* **`src/viterbi.py`** `[Implemented]`
  * Implements log-space Viterbi decoding from scratch with backpointers.
  * Required public interface consumed by `src/cli.py` and `src/evaluate.py`:
    ```python
    def decode(words: list[str], model: dict) -> tuple[list[str], float]:
        """Decode a tokenized sentence into (predicted_tags, log_score)."""
    ```
  * Generates `results/viterbi_trace.txt`, `results/underflow_demo.txt`, and `results/viterbi_samples.tsv`.

* **`src/baseline.py`** `[Implemented]`
  * Most-Frequent-Tag (MFT) baseline from `data/processed/train.jsonl`. Known words get their most frequent training tag; unknown words get the most frequent tag overall.
  * Uses the HMM's retained vocabulary, so both systems treat the same tokens as unknown. Ties go to the tag that is more frequent overall, then alphabetical order.

* **`src/evaluate.py`** `[Implemented]`
  * Scores the frozen HMM and the MFT baseline: overall/known/`<UNK>` accuracy, per-tag precision/recall/F1, macro and weighted F1, raw and row-normalised confusion matrices, and the five most frequent confusions.
  * Macro F1 covers all 31 tags, with undefined scores set to 0. Macro F1 over only the tags present in the split is also reported.
  * Stops if the model or decoder differs from `results/decoder/model_freeze.json`. The first test run is recorded in `results/test_run.json`; later runs must reproduce it exactly.

* **`src/pipeline.py`** `[Implemented]`
  * Rebuilds the results from the raw corpus in `build/pipeline/`, then compares each file with the committed copy. It never overwrites the frozen model. Also rebuilds the GPAC sample, tags, agreement and scores (see 5.5).

* **`src/gpac.py`** `[Implemented]`
  * Streams the raw corpus, writes GPAC's `፡፡` and `::` full stops as `።`, splits sentences after `።`, `?`, `!` and `፧`, and keeps sentences of 5–60 tokens that end in one of these and are at least half Amharic.
  * Takes a seeded sample (`seed=42`) of 500 distinct sentences, tokenizes with `src/tokenize.py`, tags with the frozen model and reports the `<UNK>` share and examples.

* **`src/gpac_annotation.py`** `[Implemented]`
  * Makes blank annotation sheets for 20 of the sampled sentences, computes inter-annotator agreement, builds the gold file and reports accuracy and macro F1. Tags are entered by people only.

---

## 5. Usage & CLI

All commands below should be executed from the repository root with `PYTHONUTF8=1` to ensure consistent UTF-8 I/O for Ethiopic script on both Windows (Git Bash) and POSIX terminals.

### 5.1 Corpus Inspection & Preprocessing
```bash
PYTHONUTF8=1 python src/inspect_wic.py
PYTHONUTF8=1 python src/inspect_details.py
PYTHONUTF8=1 python src/inspect_edge_cases.py
PYTHONUTF8=1 python src/preprocess.py
```

### 5.2 Shared Tokenizer Verification
```bash
PYTHONUTF8=1 python src/tokenize.py
```

### 5.3 Command-Line POS Tagger
Once `model/parameters.npz`, `model/metadata.json`, and `src/viterbi.py` are present:
```bash
# Interactive mode
PYTHONUTF8=1 python -m src.cli --model-dir model

# Batch tagging on non-WIC demo sentences
PYTHONUTF8=1 python -m src.cli --model-dir model --input-file data/demo_sentences.txt --output-tsv results/cli_demo.tsv
```

### 5.4 Evaluation
```bash
# Validation split: for development, can be repeated freely -> results/validation_evaluation/
PYTHONUTF8=1 python -m src.evaluate

# Test split: once, after the model is frozen and reviewed -> results/
PYTHONUTF8=1 python -m src.evaluate --split test --final
```

### 5.5 Full End-to-End Pipeline
```bash
PYTHONUTF8=1 python -m src.pipeline
```
Rebuilds the split, model, decoder evidence, CLI demo and evaluation from `data/raw/wic.vert.gz` and reports whether each file matches the saved one. The exit code is 0 only if all of them match. The test set is included once `results/test_run.json` exists.

### 5.6 GPAC Application and Evaluation
Download `GPAC.txt` (about 1 GB) from [the assignment's dataset link](https://drive.google.com/file/d/1jEOAORylTBAiNKes_JerD6gFF7cnLFyr/view?usp=sharing) and save it as `data/raw/gpac.txt`. Its checksum is in `results/gpac_source.json`. Only `inspect` and `sample` need the raw file.
```bash
PYTHONUTF8=1 python -m src.gpac inspect   # -> results/gpac_source.json
PYTHONUTF8=1 python -m src.gpac sample    # -> data/gpac_sample_500.txt, results/gpac_selection.csv, gpac_exclusions.csv
PYTHONUTF8=1 python -m src.gpac           # -> results/gpac_auto.tsv, gpac_unknown_*.csv

PYTHONUTF8=1 python -m src.gpac_annotation sheets      # blank sheets in data/annotation/ (never overwrites)
# Two annotators per sentence:
PYTHONUTF8=1 python -m src.gpac_annotation agreement   # then fill agreed_tag and reason in results/gpac_adjudication.tsv
PYTHONUTF8=1 python -m src.gpac_annotation gold
# Or one person who tagged all five *_primary.tsv sheets (no agreement score):
PYTHONUTF8=1 python -m src.gpac_annotation gold --single-annotator "Full Name"
PYTHONUTF8=1 python -m src.gpac_annotation score       # -> results/gpac_evaluation.csv, gpac_per_tag.csv
```
With two annotators per sentence, record who did each batch using the `primary` and `second` columns of `data/annotation/gold_ids.csv` and the team roster in the report.

The full pipeline (5.5) repeats the sampling only when `data/raw/gpac.txt` is present; otherwise it tags the committed sample and says that sampling was skipped.

### 5.7 Automated Tests
```bash
PYTHONUTF8=1 python -m pytest -q
```

---

## 6. Quality Gates & Verification

Before merging changes to `main`, verify the following gates:

1. **No External Tagging Libraries:** `grep` / code review confirms zero imports from `nltk`, `hmmlearn`, `spacy`, or equivalent sequence-labeling packages.
2. **Test-Set Isolation:** `data/processed/test.jsonl` is never referenced in `src/train.py` or hyperparameter selection scripts; it is read exclusively during final evaluation in `src/evaluate.py`.
3. **Deterministic Reproducibility:** Re-running `src/preprocess.py` with `seed=42` reproduces exact split counts (`852 / 106 / 107` articles; `158,774 / 21,215 / 20,526` tokens) and `200,515` retained tokens across 31 tags.
4. **Numerical Stability:** `src/viterbi.py` operates strictly in log space and produces finite log-probabilities on sequences where linear float64 products underflow to `0.0`.
5. **UTF-8 Encoding Safety:** All file reads/writes explicitly specify UTF-8 encoding and run cleanly under `PYTHONUTF8=1`.

---

## 7. References

* **Walta Information Center (WIC) Amharic POS Corpus:** Annotated Amharic news corpus comprising 1,065 articles and 31 POS tags (source: https://nlp.fi.muni.cz/projects/habit/download/wic.vert.gz).
* **General-Purpose Amharic Corpus (GPAC):** Unannotated Amharic text corpus used for out-of-domain tagging, `<UNK>` rate measurement, and manual gold-standard evaluation.
* **Rabiner, L. R. (1989).** *A Tutorial on Hidden Markov Models and Selected Applications in Speech Recognition.* Proceedings of the IEEE, 77(2), 257–286.
* **Jurafsky, D., & Martin, J. H.** *Speech and Language Processing* — Chapter on Hidden Markov Models and Part-of-Speech Tagging.
