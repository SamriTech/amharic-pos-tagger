# Pending Items — Person 1 & Person 2

**Project:** Amharic POS Tagger (HMM + Viterbi)  
**Target Deadline:** 13 December 2026  
**Basis:** [Ass-2 Amharic_POS_Tagger.pdf](Ass-2%20Amharic_POS_Tagger.pdf), [Amharic_POS_Tagger_Five_Person_Plan.docx](Amharic_POS_Tagger_Five_Person_Plan.docx), and current repository state.

---

## Quick Dependency & Timing Overview

| Timing | Person 1 | Person 2 |
|---|---|---|
| **Do Now (No Blockers)** | Peer-review Person 2 (`P1 → P2`); minor doc cleanups; draft Report Chapters 1, 2 (POS/data), 3, and 4 (tokenisation/CLI) | Stage & commit P2 code/outputs/docs on feature branch; collect Ch. 2 subsections from teammates once ready |
| **As Soon as P3 Adds `src/viterbi.py`** | Run & verify `cli_demo.tsv` on `data/demo_sentences.txt`; confirm interactive CLI | Re-run `python -m src.train` so `src.viterbi.decode` is used and freeze `model/`; peer-review Person 3 (`P2 → P3`); resolve any P1 review findings |
| **As Soon as P5 Sends GPAC Batch** | Manually tag `G01–G04` (primary) and `G05–G08` (second annotator); adjudicate with P5 & P2 | Manually tag `G05–G08` (primary) and `G09–G12` (second annotator); adjudicate with P1 & P3 |
| **After P4 Freezes & Runs Test Eval** | Submit 1 WIC test error + 1 manual GPAC error; update `README.md`; rehearse live CLI demo | Submit 1 WIC test error + 1 manual GPAC error (citing `validation_grid.csv` $\alpha$ results); final number check & presentation rehearsal |

---

## Person 1 — Pending Items (Tasks 1 & 4, Review of P2, Shared Work)

### Completed So Far
- WIC raw inspection (`src/inspect_wic.py`, `src/inspect_details.py`, `src/inspect_edge_cases.py`, `results/wic_*.txt`).
- WIC preprocessing & deterministic `seed=42` article-level 80/10/10 split (`src/preprocess.py`, `data/processed/{train,validation,test}.jsonl`, `data/split_manifest.csv`, `results/{corpus_summary,tag_inventory,preprocessing_log}.csv`).
- Shared raw-text tokenizer (`src/tokenize.py`), CLI skeleton (`src/cli.py`), 5 non-WIC demo sentences (`data/demo_sentences.txt`), and `README.md`.

### Still Pending

1. **Peer-Review Person 2’s Package (`P1 → P2`) — _Do Now_**
   - **Files to review:** `src/train.py`, `tests/test_train.py`, `model/metadata.json`, `model/parameters.npz`, `results/validation_grid.csv`, `results/pi.csv`, `results/A.csv`, `results/A_heatmap.png`, `results/B_top_words.csv`.
   - **Checks required by plan:**
     - Counts come strictly from `data/processed/train.jsonl` (no validation/test leakage).
     - Sentence-start (`C_start`, denominator $N = 6{,}417$) and within-sentence transition/successor denominators (`C_out`, no cross-sentence transitions, sentence-final tokens excluded) are exact.
     - Add-$\alpha$ smoothing applied to $\pi$, $A$, and $B$; `<UNK>` counted once ($|V| + 1$); all rows sum to `1.0`.
     - Both $k \in \{1, 2\}$ and at least 3 $\alpha$ values ($\{1.0, 0.1, 0.01\}$) tested on validation.
     - Saved `model/` loads cleanly in `src/cli.py` without retraining.
   - **Output:** Record review findings/approval (`APPROVED` or `CHANGES REQUESTED`) in the team review log.

2. **Run & Verify the Saved-Model CLI Demo (`D04`) — _Right After P3 Adds `src/viterbi.py`_**
   - **Command:**
     ```bash
     PYTHONUTF8=1 python -m src.cli --model-dir model --input-file data/demo_sentences.txt --output-tsv results/cli_demo.tsv
     ```
   - Also test `--text` and interactive mode once `src/viterbi.py` is present.
   - **Verify:** Loads `model/` without retraining, preserves original Amharic words, marks every token outside `vocab` with `<UNK>`, and saves `results/cli_demo.tsv` cleanly with UTF-8 encoding.

3. **Minor Documentation & Repo Cleanups — _Do Now / Before Final Audit_**
   - Record the raw WIC download source URL (`https://nlp.fi.muni.cz/projects/habit/download/wic.vert.gz`) explicitly in `README.md` or `results/wic_inspection.txt` alongside the SHA-256 checksum.
   - Update `README.md` status tags (`[Module Planned]` → `[Implemented]`) for `results/cli_demo.tsv` and downstream modules once integrated.
   - Confirm whether `Ass-2 Amharic_POS_Tagger.pdf` and `Amharic_POS_Tagger_Five_Person_Plan.docx` should stay untracked or be organized cleanly before final packaging.

4. **Manual GPAC Annotation (`G01–G04` Primary, `G05–G08` Secondary) — _When P5 Sends Frozen 20-Sentence Batch_**
   - Independently tag sentences `G01–G04` (primary) and `G05–G08` (second annotator for P2) using the 31 original WIC tags **without viewing model predictions or P2/P5’s labels**.
   - Return raw labels to P5 for pre-adjudication agreement calculation, then adjudicate disagreements on `G01–G04` (with P5) and `G05–G08` (with P2), documenting reasons.

5. **Error Analysis Cases (`D07`) — _After P4 Runs Frozen Test Eval & P5 Finalizes GPAC Gold_**
   - Submit **2 verified error cases**: 1 from WIC test predictions and 1 from manually labelled GPAC (sentence ID, full sentence/context, target word, gold tag, predicted tag, known/unknown status, and likely cause).

6. **Report Writing & Live Demo Preparation (`D08`, `D10`) — _Draft Now, Finalize Before Submission_**
   - **Chapter 1 (Introduction):** Draft POS tagging background, downstream NLP importance, problem statement, objectives, and scope.
   - **Chapter 2 (Literature review):** Supply POS tagging & Amharic dataset background subsection to P2.
   - **Chapter 3 (Data and preprocessing):** Document WIC format inspection, preprocessing decisions & counts (`200,561` raw → `46` dropped, `1` fixed → `200,515` retained), punctuation policy, 31-tag inventory, and seeded `80/10/10` article split (`852 / 106 / 107`).
   - **Chapter 4 (Method):** Write raw-text tokenisation policy (`src/tokenize.py`) and saved-model CLI architecture (`src/cli.py`).
   - **Presentation (`D10`):** Prepare and rehearse the WIC split explanation and live CLI demonstration (`src/cli.py`).

---

## Person 2 — Pending Items (Task 2, Review of P3, Chapter 2 Assembly, Shared Work)

### Completed So Far
- Implemented `src/train.py` (training-only counts, `<UNK>` replacement for $k \in \{1, 2\}$, MLE + add-$\alpha$ smoothing, 6-setting validation grid search, model serialization to `model/parameters.npz` and `model/metadata.json`, exports to `results/{validation_grid,pi,A,B_top_words}.csv` and `results/A_heatmap.png`).
- Implemented and passed `tests/test_train.py` (5/5 unit & integration checks) and verified `src.cli.load_model("model")` reload compatibility.
- Drafted Person 2 report sections (Chapter 2 HMM subsection + assembly scaffold, Chapter 4 HMM/smoothing/`<UNK>`, Chapter 5 validation tuning & parameter analysis) in `docs/person2_report_sections.md`.
- Created Person 2 presentation slides, speaker notes, and Q&A prep in `docs/person2_presentation_notes.md`.

### Still Pending

1. **Re-Run Training with Person 3’s Official `src.viterbi.decode` — _Right After P3 Adds `src/viterbi.py`_**
   - Currently `model/metadata.json` records `"decoder_source": "internal_viterbi_fallback"` because `src/viterbi.py` is not in the repo yet.
   - As soon as P3 commits `src/viterbi.py`, run:
     ```bash
     PYTHONUTF8=1 python -m unittest tests/test_train.py -v
     PYTHONUTF8=1 python -m src.train
     ```
   - **Verify:** `model/metadata.json` updates to `"decoder_source": "src.viterbi.decode"`, `results/validation_grid.csv` matches (`k=1, alpha=0.01` or updated winner if tie-breaking differs), and frozen `model/` + `results/` are locked **before** P4 runs the one-time WIC test evaluation.

2. **Address P1 Peer-Review Findings & Commit P2 Work — _Before P4 Test Freeze_**
   - Resolve any findings raised in Person 1’s review (`P1 → P2`) and obtain `APPROVED` sign-off.
   - Stage and commit `src/train.py`, `tests/__init__.py`, `tests/test_train.py`, `model/metadata.json`, `model/parameters.npz`, `results/validation_grid.csv`, `results/pi.csv`, `results/A.csv`, `results/A_heatmap.png`, and `results/B_top_words.csv` on a feature branch / PR to `main` (per `README.md` git workflow).

3. **Peer-Review Person 3’s Package (`P2 → P3`) — _As Soon as P3 Delivers `src/viterbi.py`_**
   - **Files/outputs to verify:** `src/viterbi.py`, worked 3–4 word trace (`results/viterbi_trace.txt`), 3 Amharic example outputs (`results/viterbi_samples.tsv`), and underflow demo (`results/underflow_demo.txt`).
   - **Checks required by plan:**
     - `decode(words, model)` runs strictly in log space with separated initialisation, recursion, backpointers, termination, and backtracking (no banned HMM libraries).
     - Transition indexing direction matches `log_A[prev_tag, next_tag]` ($A(u \to t)$).
     - Handles 1-word sentences, empty input, unknown words (`unk_idx`), and deterministic ties cleanly.
     - Code output matches the 3–4 word hand trace step-by-step.
     - Underflow demonstration uses a genuinely long sequence whose true float64 product reaches `0.0` while log-space score remains finite (not hard-coded).
   - Record review status and findings in the team review log.

4. **Manual GPAC Annotation (`G05–G08` Primary, `G09–G12` Secondary) — _When P5 Sends Frozen 20-Sentence Batch_**
   - Independently label `G05–G08` (primary) and `G09–G12` (second annotator for P3) using the 31 WIC tags **before seeing any HMM predictions or peer labels**.
   - Submit raw labels to P5, then adjudicate disagreements on `G05–G08` (with P1) and `G09–G12` (with P3), recording rationale.

5. **Error Analysis Cases (`D07`) — _After P4 Runs Frozen Test Eval & P5 Finalizes GPAC Gold_**
   - Submit **2 verified error cases**: 1 from WIC test predictions and 1 from manually labelled GPAC (full context, gold tag, predicted tag, known/unknown status, cause).
   - Provide smoothing interpretation referencing the measured validation accuracy across $\alpha \in \{1.0, 0.1, 0.01\}$ in `results/validation_grid.csv`.

6. **Finalize Chapter 2 Assembly & Rehearse Presentation (`D08`, `D10`) — _When Teammate Subsections Arrive_**
   - Person 2’s drafts (`docs/person2_report_sections.md`) and slides/notes (`docs/person2_presentation_notes.md`) are ready.
   - Remaining: collect Chapter 2 subsections from P1, P3, P4, and P5 into the Chapter 2 scaffold, re-confirm validation figures if anything changes under `src.viterbi.decode`, hand off assembled Chapter 2 + Chapters 4/5 sections to P5, and rehearse the team presentation.

---

## Final Release Checklist (Before Submission Cutoff Today, 13 Dec 2026)
- [ ] `P1 → P2` review marked `APPROVED` (no open BLOCKER/MAJOR findings).
- [ ] `P2 → P3` review marked `APPROVED`.
- [ ] `src/train.py` re-run with `src.viterbi.decode` and frozen `model/` committed.
- [ ] `results/cli_demo.tsv` generated and verified by P1.
- [ ] GPAC batches `G01–G04`, `G05–G08`, `G09–G12` annotated and adjudicated.
- [ ] 2 error cases submitted each by P1 and P2.
- [ ] Report Chapters 1, 2 (assembled by P2), 3, 4, and 5 validation section delivered to P5.
- [ ] P4 clean one-command reproduction verified and both P1 & P2 ready to explain the entire end-to-end pipeline in the live demo.
