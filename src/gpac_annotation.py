"""Manual GPAC gold sample: blank sheets, agreement, gold file and scores.

    python -m src.gpac_annotation sheets     # 20 sentences -> blank sheets in data/annotation/
    python -m src.gpac_annotation agreement  # filled sheets -> agreement + adjudication table
    python -m src.gpac_annotation gold       # adjudicated table -> data/gpac_gold_20.tsv
    python -m src.gpac_annotation score      # gold vs results/gpac_auto.tsv

If one person tagged all 20 sentences (in the five *_primary.tsv sheets), skip
`agreement` and run: gold --single-annotator "Full Name"

People type the tags. Nothing here fills them in, and the sheets hold no predictions.
"""

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path

from .cli import load_model
from .evaluate import compute_metrics, number
from .gpac import SAMPLE_PATH, SEED, read_sample, write_table

ANNOTATION_DIR = "data/annotation"
GOLD_PATH = "data/gpac_gold_20.tsv"
PEOPLE = ("P1", "P2", "P3", "P4", "P5")
# Batch k (G01-G04, ...) has primary annotator P(k) and second annotator below.
SECOND = {"P1": "P5", "P2": "P1", "P3": "P2", "P4": "P3", "P5": "P4"}
SHEET_HEADER = ["gold_id", "sentence_id", "token_index", "word", "tag"]


def read_table(path) -> list:
    with open(path, newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle, delimiter="\t", quoting=csv.QUOTE_NONE))


def choose_batches(sentences, seed: int = SEED, per_batch: int = 4) -> dict:
    """Pick 20 sentences at random, then give the five batches similar token counts."""
    eligible = [s for s in sentences if len(s[1]) <= 40]
    picked = random.Random(seed).sample(eligible, per_batch * len(PEOPLE))
    batches = {person: [] for person in PEOPLE}
    for item in sorted(picked, key=lambda s: (-len(s[1]), s[0])):
        open_batches = [p for p in PEOPLE if len(batches[p]) < per_batch]
        lightest = min(open_batches, key=lambda p: (sum(len(s[1]) for s in batches[p]), p))
        batches[lightest].append(item)
    return batches


def make_sheets(sample_path: str, out_dir: str) -> None:
    out = Path(out_dir)
    if list(out.glob("*.tsv")):
        raise SystemExit(f"{out} already has sheets; not overwriting anyone's labels")
    batches = choose_batches(read_sample(sample_path))
    sheets, manifest, gold_number = {}, [], 0
    for person in PEOPLE:
        rows = []
        for sentence_id, words in batches[person]:
            gold_number += 1
            gold_id = f"G{gold_number:02d}"
            manifest.append([gold_id, sentence_id, len(words), person, SECOND[person]])
            rows += [[gold_id, sentence_id, i, word, ""] for i, word in enumerate(words)]
        sheets[person] = rows
    for person in PEOPLE:
        write_table(out / f"{person}_primary.tsv", SHEET_HEADER, sheets[person], delimiter="\t")
        write_table(out / f"{SECOND[person]}_second.tsv", SHEET_HEADER, sheets[person], delimiter="\t")
    write_table(out / "gold_ids.csv", ["gold_id", "sentence_id", "tokens", "primary", "second"], manifest)
    print(f"Wrote 10 blank sheets to {out}/")


def assignments(out_dir: str) -> dict:
    """gold_id -> its row in gold_ids.csv. An empty primary or second means nobody has that role."""
    with open(Path(out_dir) / "gold_ids.csv", encoding="utf-8") as handle:
        return {row["gold_id"]: row for row in csv.DictReader(handle)}


def read_labels(out_dir: str, role: str, tags: set) -> dict:
    """(gold_id, token_index) -> (sentence_id, word, tag) for the sentences assigned in one role."""
    assigned = assignments(out_dir)
    labels, problems = {}, []
    for person in sorted({row[role] for row in assigned.values() if row[role]}):
        path = Path(out_dir) / f"{person}_{role}.tsv"
        wanted = {gold_id: int(row["tokens"]) for gold_id, row in assigned.items() if row[role] == person}
        missing, found = 0, 0
        for row in read_table(path):
            if row["gold_id"] not in wanted:
                continue
            found += 1
            tag = (row["tag"] or "").strip().upper()
            if not tag:
                missing += 1
            elif tag not in tags:
                problems.append(f"{path}: {row['gold_id']} token {row['token_index']}: unknown tag '{tag}'")
            labels[row["gold_id"], int(row["token_index"])] = (row["sentence_id"], row["word"], tag)
        if missing:
            problems.append(f"{path}: {missing} tokens have no tag")
        if found != sum(wanted.values()):
            problems.append(f"{path}: {found} rows for its sentences, expected {sum(wanted.values())}")
    if problems:
        raise SystemExit("Sheets are not ready:\n  " + "\n  ".join(problems))
    return labels


def read_both(out_dir: str, tags: set) -> tuple:
    """Both label sets, after checking that every sentence has at least one annotator."""
    uncovered = [g for g, row in assignments(out_dir).items() if not (row["primary"] or row["second"])]
    if uncovered:
        raise SystemExit(f"Nobody is assigned to {', '.join(uncovered)}")
    first, second = read_labels(out_dir, "primary", tags), read_labels(out_dir, "second", tags)
    if any(first[key][:2] != second[key][:2] for key in first.keys() & second.keys()):
        raise SystemExit("Primary and second sheets do not hold the same words; do not edit words or rows")
    return first, second


def agreement(out_dir: str, model_dir: str, results_dir: str) -> None:
    results = Path(results_dir)
    adjudication = results / "gpac_adjudication.tsv"
    if adjudication.exists() and any(row["agreed_tag"] for row in read_table(adjudication)):
        raise SystemExit(f"{adjudication} already has decisions; move it away first")
    first, second = read_both(out_dir, set(load_model(model_dir)["tags"]))
    shared = sorted(first.keys() & second.keys())
    if not shared:
        raise SystemExit("No sentence has two annotators, so there is no agreement to measure")
    assigned = assignments(out_dir)
    matched, total, disagreements = defaultdict(int), defaultdict(int), []
    for key in shared:
        gold_id, index = key
        sentence_id, word, a = first[key]
        b = second[key][2]
        for group in (f"{assigned[gold_id]['primary']}+{assigned[gold_id]['second']}", "all"):
            total[group] += 1
            matched[group] += a == b
        if a != b:
            disagreements.append([gold_id, sentence_id, index, word, a, b, "", ""])
    write_table(results / "gpac_annotation_agreement.csv", ["pair", "matching_tokens", "tokens", "agreement"],
                [[g, matched[g], total[g], f"{matched[g] / total[g]:.6f}"] for g in sorted(total)])
    write_table(adjudication,
                ["gold_id", "sentence_id", "token_index", "word", "primary_tag", "second_tag", "agreed_tag", "reason"],
                disagreements, delimiter="\t")
    print(f"Agreement {matched['all']}/{total['all']} = {matched['all'] / total['all']:.1%} "
          f"on {len({key[0] for key in shared})} double-tagged sentences; "
          f"fill agreed_tag and reason for {len(disagreements)} tokens in {adjudication}")


def build_single_gold(out_dir: str, model_dir: str, results_dir: str, gold_path: str, name: str) -> None:
    """Gold from one person's labels. There is no second set, so no agreement score."""
    results = Path(results_dir)
    if (results / "gpac_annotation_agreement.csv").exists():
        raise SystemExit("An agreement score exists, so two sets were annotated; use `gold` without --single-annotator")
    if not name.strip():
        raise SystemExit("Give the annotator's name")
    labels = read_labels(out_dir, "primary", set(load_model(model_dir)["tags"]))
    if {key[0] for key in labels} != set(assignments(out_dir)):
        raise SystemExit("A single annotator must tag all the sentences in the primary sheets")
    write_gold(gold_path, [[key[0], value[0], key[1], value[1], value[2]] for key, value in sorted(labels.items())])
    write_table(results / "gpac_annotators.csv", ["annotator", "sentences", "tokens", "agreement_check"],
                [[name.strip(), len({key[0] for key in labels}), len(labels), "none (single annotator)"]])


def write_gold(gold_path: str, rows: list) -> None:
    write_table(gold_path, ["gold_id", "sentence_id", "token_index", "word", "gold_tag"], rows, delimiter="\t")
    print(f"Wrote {len(rows)} gold tokens to {gold_path}")


def build_gold(out_dir: str, model_dir: str, results_dir: str, gold_path: str) -> None:
    tags = set(load_model(model_dir)["tags"])
    first, second = read_both(out_dir, tags)
    decided = {(r["gold_id"], int(r["token_index"])): r
               for r in read_table(Path(results_dir) / "gpac_adjudication.tsv")}
    rows = []
    for key in sorted(first.keys() | second.keys()):
        sentence_id, word, tag = first.get(key) or second[key]
        if key in first and key in second and tag != second[key][2]:
            row = decided.get(key)
            tag = (row["agreed_tag"] or "").strip().upper() if row else ""
            if tag not in tags or not (row["reason"] or "").strip():
                raise SystemExit(f"{key[0]} token {key[1]}: adjudication needs a valid agreed_tag and a reason")
        rows.append([key[0], sentence_id, key[1], word, tag])
    write_gold(gold_path, rows)


def aligned_rows(gold_path: str, auto_path: str) -> list:
    """Gold rows with the automatic tag added, checked word by word."""
    predicted = defaultdict(list)
    for row in read_table(auto_path):
        predicted[row["Sentence ID"]].append((row["Word"], row["Predicted tag"]))
    rows = read_table(gold_path)
    for row in rows:
        word, tag = predicted[row["sentence_id"]][int(row["token_index"])]
        if word != row["word"]:
            raise SystemExit(f"{row['sentence_id']} token {row['token_index']}: gold '{row['word']}' != '{word}'")
        row["predicted_tag"] = tag
    return rows


def score(gold_path: str, model_dir: str, results_dir: str) -> None:
    results = Path(results_dir)
    model = load_model(model_dir)
    rows = aligned_rows(gold_path, results / "gpac_auto.tsv")
    metrics = compute_metrics([r["gold_tag"] for r in rows], [r["predicted_tag"] for r in rows],
                              [r["word"] not in model["vocab"] for r in rows], list(model["tags"]))
    write_table(results / "gpac_evaluation.csv",
                ["sentences", "tokens", "accuracy", "known_accuracy", "unknown_accuracy",
                 "macro_f1", "macro_f1_present_tags", "tags_present", "weighted_f1"],
                [[len({r["sentence_id"] for r in rows}), len(rows), number(metrics["overall"]["accuracy"]),
                  number(metrics["known"]["accuracy"]), number(metrics["unknown"]["accuracy"]),
                  number(metrics["macro_f1"]), number(metrics["macro_f1_present_tags"]),
                  metrics["tags_present"], number(metrics["weighted_f1"])]])
    write_table(results / "gpac_per_tag.csv", ["tag", "support", "predicted", "correct", "precision", "recall", "f1"],
                [[r["tag"], r["support"], r["predicted"], r["correct"], number(r["precision"]),
                  number(r["recall"]), number(r["f1"])] for r in metrics["per_tag"]])
    print(f"GPAC accuracy {metrics['overall']['accuracy']:.4f}, macro F1 {metrics['macro_f1']:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Manual GPAC gold sample.")
    parser.add_argument("command", choices=["sheets", "agreement", "gold", "score"])
    parser.add_argument("--sample", default=SAMPLE_PATH)
    parser.add_argument("--annotation-dir", default=ANNOTATION_DIR)
    parser.add_argument("--gold", default=GOLD_PATH)
    parser.add_argument("--model-dir", default="model")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--single-annotator", metavar="NAME",
                        help="with `gold`: one person tagged the primary sheets; no agreement check")
    args = parser.parse_args()
    if args.command == "sheets":
        make_sheets(args.sample, args.annotation_dir)
    elif args.command == "agreement":
        agreement(args.annotation_dir, args.model_dir, args.results_dir)
    elif args.command == "gold" and args.single_annotator is not None:
        build_single_gold(args.annotation_dir, args.model_dir, args.results_dir, args.gold, args.single_annotator)
    elif args.command == "gold":
        build_gold(args.annotation_dir, args.model_dir, args.results_dir, args.gold)
    else:
        score(args.gold, args.model_dir, args.results_dir)


if __name__ == "__main__":
    main()
