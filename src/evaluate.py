"""Evaluate the frozen HMM and the most-frequent-tag baseline on one WIC split.

    python -m src.evaluate                        # validation (development)
    python -m src.evaluate --split test --final   # held-out test set

Policies (disclose these in the report):
* Labels: the full 31-tag WIC inventory. An undefined precision, recall or F1
  (zero denominator) counts as 0, so a tag that is absent from the split and
  never predicted lowers macro F1. Macro F1 over only the tags that occur in
  the gold data is reported beside it.
* Known/unknown: membership of the HMM's retained training vocabulary V.
* Confusion matrix: gold tags are rows, predicted tags are columns. The top
  five confusions are ranked by raw count, not by row percentage.
* Test isolation: the test split needs --final. The first run is recorded in
  results/test_run.json. Later runs are accepted only as verification: same
  model, same data, same predictions.

The metrics are plain arithmetic so each number can be traced by hand;
tests/test_evaluate.py checks them against scikit-learn.
"""

import argparse
import csv
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Sequence

from .baseline import MostFrequentTagBaseline

TEXT_SUFFIXES = {".json", ".jsonl", ".csv", ".tsv", ".txt", ".py"}


# ---------------------------------------------------------------- input files

def file_sha256(path) -> str:
    """SHA-256 that ignores Windows line endings in text files."""
    path = Path(path)
    data = path.read_bytes()
    if path.suffix in TEXT_SUFFIXES:
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def matches_digest(path, expected: str) -> bool:
    """Compare with a recorded checksum, whichever line endings it was taken with."""
    path = Path(path)
    data = path.read_bytes()
    versions = [data]
    if path.suffix in TEXT_SUFFIXES:
        unix = data.replace(b"\r\n", b"\n")
        versions += [unix, unix.replace(b"\n", b"\r\n")]
    return any(hashlib.sha256(version).hexdigest() == expected for version in versions)


def load_sentences(path) -> List[dict]:
    sentences = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                record = json.loads(line)
                if not record["words"] or len(record["words"]) != len(record["tags"]):
                    raise ValueError(f"Malformed sentence {record.get('sentence_id')} in {path}")
                sentences.append(record)
    return sentences


def check_frozen_model(model_dir, freeze_path) -> dict:
    """Stop if the model or decoding code differs from the recorded freeze."""
    freeze = json.loads(Path(freeze_path).read_text(encoding="utf-8"))
    model_dir = Path(model_dir)
    expected = {
        model_dir / "parameters.npz": freeze["model_parameters_sha256"],
        model_dir / "metadata.json": freeze["model_metadata_sha256"],
    }
    for source in ("src/viterbi.py", "src/hmm_model.py"):
        expected[Path(source)] = freeze["source_sha256"][source]
    changed = [str(path) for path, digest in expected.items() if not matches_digest(path, digest)]
    if changed:
        raise SystemExit(f"Not the frozen model/decoder recorded in {freeze_path}. Changed: {changed}")
    return freeze


# -------------------------------------------------------------------- metrics

def ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def confusion_counts(gold: Sequence[str], predicted: Sequence[str], labels: Sequence[str]) -> List[List[int]]:
    """counts[i][j] = tokens whose gold tag is labels[i] and prediction is labels[j]."""
    if len(gold) != len(predicted):
        raise ValueError(f"Gold and predicted lengths differ: {len(gold)} != {len(predicted)}")
    index = {label: i for i, label in enumerate(labels)}
    outside = (set(gold) | set(predicted)) - index.keys()
    if outside:
        raise ValueError(f"Tags outside the evaluated label set: {sorted(outside)}")
    counts = [[0] * len(labels) for _ in labels]
    for g, p in zip(gold, predicted):
        counts[index[g]][index[p]] += 1
    return counts


def compute_metrics(gold: Sequence[str], predicted: Sequence[str],
                    unknown: Sequence[bool], labels: Sequence[str]) -> dict:
    if len(unknown) != len(gold):
        raise ValueError("The unknown-word mask must have one entry per token")
    if not gold:
        raise ValueError("Nothing to evaluate")
    matrix = confusion_counts(gold, predicted, labels)
    total = len(gold)

    per_tag = []
    for i, label in enumerate(labels):
        tp = matrix[i][i]
        support = sum(matrix[i])                  # TP + FN
        predicted_count = sum(row[i] for row in matrix)  # TP + FP
        precision, recall = ratio(tp, predicted_count), ratio(tp, support)
        per_tag.append({
            "tag": label, "precision": precision, "recall": recall,
            "f1": ratio(2 * precision * recall, precision + recall),
            "support": support, "predicted": predicted_count, "correct": tp,
        })

    def group(mask_value):
        hits = [g == p for g, p, u in zip(gold, predicted, unknown) if u is mask_value]
        # An empty group has no accuracy; None is written as N/A.
        return {"tokens": len(hits), "correct": sum(hits),
                "accuracy": sum(hits) / len(hits) if hits else None}

    present = [row for row in per_tag if row["support"]]
    correct = sum(row["correct"] for row in per_tag)
    return {
        "overall": {"tokens": total, "correct": correct, "accuracy": correct / total},
        "known": group(False),
        "unknown": group(True),
        "macro_f1": sum(row["f1"] for row in per_tag) / len(labels),
        "macro_f1_present_tags": sum(row["f1"] for row in present) / len(present),
        "tags_present": len(present),
        "weighted_f1": sum(row["f1"] * row["support"] for row in per_tag) / total,
        "per_tag": per_tag,
        "confusion": matrix,
    }


def top_confusions(matrix: List[List[int]], labels: Sequence[str], n: int = 5) -> List[dict]:
    total_errors = sum(sum(row) - row[i] for i, row in enumerate(matrix))
    cells = [(count, labels[i], labels[j], sum(row))
             for i, row in enumerate(matrix) for j, count in enumerate(row) if i != j and count]
    cells.sort(key=lambda cell: (-cell[0], cell[1], cell[2]))
    return [{"rank": rank, "gold_tag": gold, "predicted_tag": predicted, "count": count,
             "share_of_gold_tag": count / support, "share_of_all_errors": count / total_errors}
            for rank, (count, gold, predicted, support) in enumerate(cells[:n], start=1)]


# ----------------------------------------------------------------- prediction

def predict_split(sentences, model, decode, baseline) -> List[dict]:
    rows = []
    for sentence in sentences:
        words = sentence["words"]
        hmm_tags, _ = decode(words, model)
        baseline_tags = baseline.predict(words)
        if not len(words) == len(hmm_tags) == len(baseline_tags):
            raise AssertionError(f"Prediction length mismatch in {sentence['sentence_id']}")
        for i, (word, gold, hmm, base) in enumerate(zip(words, sentence["tags"], hmm_tags, baseline_tags)):
            rows.append({
                "article_id": sentence["article_id"], "sentence_id": sentence["sentence_id"],
                "token_index": i, "word": word, "gold_tag": gold, "hmm_tag": hmm,
                "baseline_tag": base, "is_unknown": word not in model["vocab"],
            })
    return rows


# -------------------------------------------------------------------- outputs

def number(value) -> str:
    return "N/A" if value is None else f"{value:.6f}"


def write_rows(path, fieldnames, rows, delimiter=",") -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames, delimiter=delimiter, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def plot_confusion(normalised, labels, title, path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import seaborn as sns

    values = np.array(normalised, dtype=float)
    figure, axis = plt.subplots(figsize=(16, 13))
    sns.heatmap(values, ax=axis, xticklabels=labels, yticklabels=labels, cmap="Blues",
                vmin=0, vmax=1, linewidths=0.3, linecolor="#e0e0e0", annot=values,
                fmt=".2f", annot_kws={"size": 6}, mask=values < 0.005,
                cbar_kws={"label": "Share of the gold tag's tokens"})
    axis.set_title(title, fontsize=14, pad=14)
    axis.set_xlabel("Predicted tag", fontsize=12)
    axis.set_ylabel("Gold tag", fontsize=12)
    plt.xticks(rotation=60, ha="right", fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    plt.close(figure)


def write_results(out_dir, split, rows, results: Dict[str, dict], labels) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    write_rows(out_dir / f"{split}_predictions.tsv",
               ["article_id", "sentence_id", "token_index", "word", "gold_tag", "hmm_tag", "baseline_tag", "is_unknown"],
               rows, delimiter="\t")

    long_rows = []
    for system, m in results.items():
        for scope in ("overall", "known", "unknown"):
            long_rows.append({"system": system, "scope": scope, "label": "ALL", "support": m[scope]["tokens"],
                              "correct": m[scope]["correct"], "accuracy": number(m[scope]["accuracy"])})
        long_rows.append({"system": system, "scope": "macro_avg", "label": f"{len(labels)} tags",
                          "support": m["overall"]["tokens"], "f1": number(m["macro_f1"])})
        long_rows.append({"system": system, "scope": "macro_avg_present", "label": f"{m['tags_present']} tags",
                          "support": m["overall"]["tokens"], "f1": number(m["macro_f1_present_tags"])})
        long_rows.append({"system": system, "scope": "weighted_avg", "label": "ALL",
                          "support": m["overall"]["tokens"], "f1": number(m["weighted_f1"])})
        for row in m["per_tag"]:
            long_rows.append({"system": system, "scope": "tag", "label": row["tag"], "support": row["support"],
                              "predicted": row["predicted"], "correct": row["correct"],
                              "precision": number(row["precision"]), "recall": number(row["recall"]),
                              "f1": number(row["f1"])})
    write_rows(out_dir / f"{split}_evaluation.csv",
               ["system", "scope", "label", "support", "predicted", "correct", "accuracy", "precision", "recall", "f1"],
               long_rows)

    write_rows(out_dir / "baseline_comparison.csv",
               ["system", "accuracy", "known_accuracy", "unknown_accuracy", "macro_f1", "macro_f1_present_tags", "weighted_f1"],
               [{"system": system, "accuracy": number(m["overall"]["accuracy"]),
                 "known_accuracy": number(m["known"]["accuracy"]), "unknown_accuracy": number(m["unknown"]["accuracy"]),
                 "macro_f1": number(m["macro_f1"]), "macro_f1_present_tags": number(m["macro_f1_present_tags"]),
                 "weighted_f1": number(m["weighted_f1"])} for system, m in results.items()])

    matrix = results["HMM"]["confusion"]
    normalised = [[ratio(count, sum(row)) for count in row] for row in matrix]
    for name, table, fmt in (("raw", matrix, str), ("normalised", normalised, number)):
        write_rows(out_dir / f"confusion_matrix_{name}.csv", ["gold_tag", *labels],
                   [{"gold_tag": label, **{l: fmt(v) for l, v in zip(labels, row)}} for label, row in zip(labels, table)])

    confusions = top_confusions(matrix, labels)
    for row in confusions:
        row["share_of_gold_tag"] = number(row["share_of_gold_tag"])
        row["share_of_all_errors"] = number(row["share_of_all_errors"])
    write_rows(out_dir / "top5_confusions.csv",
               ["rank", "gold_tag", "predicted_tag", "count", "share_of_gold_tag", "share_of_all_errors"], confusions)

    plot_confusion(normalised, labels,
                   f"HMM confusion matrix on the WIC {split} split (row-normalised)",
                   out_dir / "confusion_matrix.png")


def record_test_run(path, identity: dict, rows, results) -> str:
    """Record the first test run, or verify that a later run reproduces it."""
    path = Path(path)
    tags = "\n".join(f"{r['sentence_id']}\t{r['token_index']}\t{r['hmm_tag']}\t{r['baseline_tag']}" for r in rows)
    identity = {**identity, "predictions_sha256": hashlib.sha256(tags.encode("utf-8")).hexdigest()}
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        different = [key for key, value in identity.items() if previous.get(key) != value]
        if different:
            raise SystemExit(f"The test set was already evaluated with a different setup ({different}); see {path}. "
                             "Do not re-evaluate a changed model on the test set.")
        return "verified: identical to the recorded test run"
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"first_run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), **identity,
              "accuracy": {system: m["overall"]["accuracy"] for system, m in results.items()},
              "macro_f1": {system: m["macro_f1"] for system, m in results.items()}}
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return f"first test run recorded in {path}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the frozen HMM and the baseline on a WIC split.")
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--final", action="store_true", help="required for --split test: the model is frozen and reviewed")
    parser.add_argument("--model-dir", default="model")
    parser.add_argument("--data-dir", default="data/processed")
    parser.add_argument("--results-dir", default="results")
    args = parser.parse_args()
    if args.split == "test" and not args.final:
        parser.error("the test split is for the final evaluation only; add --final when the model is frozen and reviewed")

    from .cli import load_model
    from .viterbi import decode

    results_dir, data_dir = Path(args.results_dir), Path(args.data_dir)
    freeze = check_frozen_model(args.model_dir, results_dir / "decoder/model_freeze.json")
    train_path, split_path = data_dir / "train.jsonl", data_dir / f"{args.split}.jsonl"
    if not matches_digest(train_path, freeze["train_sha256"]):
        raise SystemExit(f"{train_path} is not the data the frozen model was trained on")
    train, sentences = load_sentences(train_path), load_sentences(split_path)
    if {s["article_id"] for s in train} & {s["article_id"] for s in sentences}:
        raise SystemExit(f"Data leak: the training and {args.split} splits share articles")

    model = load_model(args.model_dir)
    baseline = MostFrequentTagBaseline.train(train, model["vocab"])
    labels = list(model["tags"])
    rows = predict_split(sentences, model, decode, baseline)
    gold = [r["gold_tag"] for r in rows]
    unknown = [r["is_unknown"] for r in rows]
    results = {"HMM": compute_metrics(gold, [r["hmm_tag"] for r in rows], unknown, labels),
               "Most-frequent-tag baseline": compute_metrics(gold, [r["baseline_tag"] for r in rows], unknown, labels)}

    if args.split == "test":
        # Normalised checksums, so a rebuild on another operating system still matches.
        identity = {"model_metadata_sha256": file_sha256(Path(args.model_dir) / "metadata.json"),
                    "test_sha256": file_sha256(split_path), "k": freeze["k"], "alpha": freeze["alpha"]}
        print(record_test_run(results_dir / "test_run.json", identity, rows, results))
        out_dir = results_dir
    else:
        out_dir = results_dir / "validation_evaluation"
    write_results(out_dir, args.split, rows, results, labels)

    print(f"{args.split}: {len(sentences)} sentences, {len(rows)} tokens, {sum(unknown)} unknown")
    for system, m in results.items():
        print(f"  {system}: accuracy {number(m['overall']['accuracy'])} | known {number(m['known']['accuracy'])} | "
              f"unknown {number(m['unknown']['accuracy'])} | macro F1 {number(m['macro_f1'])} | "
              f"weighted F1 {number(m['weighted_f1'])}")
    print(f"Saved results to {out_dir}/")


if __name__ == "__main__":
    main()
