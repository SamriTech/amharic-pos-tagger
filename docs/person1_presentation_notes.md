# Presentation Slides & Speaking Notes — Person 1

**Role in Presentation (D10):** Problem overview, WIC corpus inspection & article-level split, and live saved-model CLI demonstration.  
**Supporting Artifacts:** `src/inspect_wic.py`, `src/preprocess.py`, `src/tokenize.py`, `src/cli.py`, `results/corpus_summary.csv`, `results/preprocessing_log.csv`, `results/cli_demo.tsv`.

---

## Slide 1 — Problem Statement & WIC Format Inspection

### Slide Bullets
- **Goal:** Supervised first-order HMM POS tagger for Amharic (WIC tagset, 31 tags), decoded from scratch with log-space Viterbi
- **Raw WIC inspection (`wic.vert.gz`, SHA-256 recorded) before writing parser code:**
  - 3 tab-separated columns: `word | POS tag | transliteration`
  - `1,065` `<doc>` articles (`<title>`, `<dateline>`), **no `<s>` tags** → sentences delimited by `</title>`, `<doc>`, and `[።, !, ?]`
  - Found **47 malformed lines**: 1 missing `PUNC` tag (`10941: ።\t::` → fixed), 15 stray 2-col footer numbers + 31 empty-word lines → dropped
- **Exact token reconciliation:** `200,561 − 46 = 200,515` retained tokens (`8,078` sentences, `31` original WIC tags kept; punctuation preserved)

### Speaker Notes (~45 sec)
> "Our project builds a supervised first-order HMM POS tagger for Amharic from scratch. Before writing any parser code, we inspected `wic.vert.gz` and caught two key details: WIC uses three columns—word, POS tag, and transliteration—and has no `<s>` sentence tags, so sentences end at `</title>` and Ethiopic full stops. Inspection also caught 47 malformed lines: we restored one missing `PUNC` tag on line 10,941 and dropped 46 invalid empty or stray numeric lines, reconciling all 200,515 retained tokens exactly."

---

## Slide 2 — Leak-Free 80/10/10 Article-Level Split

### Slide Bullets
- **Split by article (`article_id`), NOT by sentence** (`seed = 42`, saved in `data/split_manifest.csv`)
- **Zero article overlap** verified across `train`, `validation`, and `test`:
  - **Train (80%):** `852` articles | `6,417` sentences | `158,774` tokens | `31` tags
  - **Validation (10%):** `106` articles | `847` sentences | `21,215` tokens | `30` tags
  - **Test (10%):** `107` articles | `814` sentences | `20,526` tokens | `30` tags
- **Top tags:** `N` (35.6%), `NP` (16.7%), `VP` (7.7%), `PUNC` (6.9%), `V` (6.3%)

### Speaker Notes (~35 sec)
> "To prevent data leakage from sentences in the same news story appearing in both training and test, we split WIC strictly by article ID using seed 42: 852 train, 106 validation, and 107 held-out test articles. The test split was locked away until all hyperparameters were frozen."

---

## Slide 3 — Shared Tokeniser & Live CLI Demonstration

### Slide Bullets
- **Shared tokeniser (`src/tokenize.py`):** separates Ethiopic & standard punctuation (`።`, `፣`, `፤`, etc.) while keeping decimals (`6.8`) intact; reused by CLI and GPAC
- **Runnable CLI (`src/cli.py`):** loads frozen `model/parameters.npz` & `model/metadata.json` directly from disk (**no retraining**), calls Viterbi, prints original words, predicted tags, and `[<UNK>]` markers
- **Live Demo Command:**
  ```bash
  PYTHONUTF8=1 python -m src.cli --model-dir model --input-file data/demo_sentences.txt --output-tsv results/cli_demo.tsv
  