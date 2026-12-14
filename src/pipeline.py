"""One command that rebuilds every reported number from the raw corpus.

    python -m src.pipeline                # rebuild and compare
    python -m src.pipeline --final-test   # the first time only: also run the WIC test set

The work happens in a clean copy under build/pipeline/, never on the frozen
model in model/. Each rebuilt file is then compared with the committed one:
text exactly, numbers within 1e-9. The exit code is 0 only if all match.

Stages: preprocess/split -> train + validation grid -> Viterbi evidence ->
CLI demo -> evaluation on validation -> evaluation on test -> GPAC sampling,
tagging, annotation agreement, gold file and scores.
The test stage runs once results/test_run.json exists (a verification rerun)
or when --final-test is given. GPAC is re-sampled from data/raw/gpac.txt (1 GB, not in git) when that file is
present; otherwise the committed sample is tagged and sampling is reported as
skipped. The manual labels and adjudication decisions are fixed inputs.
"""

import argparse
import csv
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOLERANCE = 1e-9
SPLITS = ("train", "validation", "test")
EVALUATION_FILES = ("baseline_comparison.csv", "confusion_matrix_raw.csv", "confusion_matrix_normalised.csv",
                    "top5_confusions.csv")


def same_value(left: str, right: str) -> bool:
    if left == right:
        return True
    try:
        return abs(float(left) - float(right)) <= TOLERANCE
    except ValueError:
        return False


def same_table(left: Path, right: Path) -> bool:
    delimiter = "\t" if left.suffix == ".tsv" else ","

    def read(path):
        with open(path, newline="", encoding="utf-8") as handle:
            return list(csv.reader(handle, delimiter=delimiter))

    a, b = read(left), read(right)
    return len(a) == len(b) and all(
        len(x) == len(y) and all(map(same_value, x, y)) for x, y in zip(a, b))


def same_model(left: Path, right: Path) -> bool:
    import numpy as np
    with np.load(left, allow_pickle=False) as a, np.load(right, allow_pickle=False) as b:
        return set(a.files) == set(b.files) and all(
            a[name].shape == b[name].shape and np.allclose(a[name], b[name], rtol=0, atol=TOLERANCE)
            for name in a.files)


def same_text(left: Path, right: Path) -> bool:
    return left.read_bytes().replace(b"\r\n", b"\n") == right.read_bytes().replace(b"\r\n", b"\n")


def compare(reference: Path, rebuilt: Path) -> str:
    if not rebuilt.exists():
        return "NOT REBUILT"
    if not reference.exists():
        return "NO SAVED COPY"
    if reference.suffix in {".csv", ".tsv"}:
        equal = same_table(reference, rebuilt)
    elif reference.suffix == ".npz":
        equal = same_model(reference, rebuilt)
    else:
        equal = same_text(reference, rebuilt)
    return "match" if equal else "DIFFERENT"


def prepare_workspace(workspace: Path) -> None:
    """Start clean, with only code and fixed inputs. No saved model or results."""
    if workspace.exists():
        shutil.rmtree(workspace)
    workspace.mkdir(parents=True)
    shutil.copytree(ROOT / "src", workspace / "src", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(ROOT / "data/raw", workspace / "data/raw",
                    ignore=shutil.ignore_patterns("gpac.txt"))  # 1 GB; tagging uses the committed sample
    for item in (ROOT / "data").iterdir():
        if item.is_file() and item.name != "split_manifest.csv":
            shutil.copy2(item, workspace / "data" / item.name)
    (workspace / "results").mkdir()
    # GPAC tagging and scoring check the frozen model and read the manual gold file.
    (workspace / "results/decoder").mkdir()
    shutil.copy2(ROOT / "results/decoder/model_freeze.json", workspace / "results/decoder")
    test_record = ROOT / "results/test_run.json"
    if test_record.exists():
        shutil.copy2(test_record, workspace / "results/test_run.json")


def run(workspace: Path, name: str, *arguments: str) -> None:
    print(f"\n=== {name}", flush=True)
    started = time.perf_counter()
    environment = {**os.environ, "PYTHONUTF8": "1", "PYTHONPATH": str(workspace)}
    subprocess.run([sys.executable, "-m", *arguments], cwd=workspace, env=environment, check=True)
    print(f"    done in {time.perf_counter() - started:.1f}s", flush=True)


def run_gpac(workspace: Path) -> tuple[list, list]:
    """Rebuild the GPAC numbers. Returns (files to compare, what was skipped)."""
    outputs, skipped = [], []
    raw = ROOT / "data/raw/gpac.txt"
    if raw.exists():
        run(workspace, "GPAC source facts", "src.gpac", "inspect", "--raw", str(raw))
        run(workspace, "GPAC sampling from the raw corpus", "src.gpac", "sample", "--raw", str(raw))
        outputs += ["data/gpac_sample_500.txt", "results/gpac_source.json",
                    "results/gpac_selection.csv", "results/gpac_exclusions.csv"]
    else:
        skipped.append("GPAC sampling (put the raw corpus at data/raw/gpac.txt)")
    run(workspace, "GPAC tagging", "src.gpac")
    outputs += [f"results/{name}" for name in (
        "gpac_auto.tsv", "gpac_unknown_summary.csv", "gpac_unknown_examples.csv")]

    gold = ROOT / "data/gpac_gold_20.tsv"
    if not gold.exists():
        skipped.append("GPAC gold evaluation (no data/gpac_gold_20.tsv yet)")
        return outputs, skipped
    shutil.copytree(ROOT / "data/annotation", workspace / "data/annotation")
    if (ROOT / "results/gpac_annotation_agreement.csv").exists():
        run(workspace, "GPAC annotator agreement", "src.gpac_annotation", "agreement")
        shutil.copy2(ROOT / "results/gpac_adjudication.tsv", workspace / "results/gpac_adjudication.tsv")
        run(workspace, "GPAC gold file", "src.gpac_annotation", "gold")
        outputs.append("results/gpac_annotation_agreement.csv")
    else:
        with open(ROOT / "results/gpac_annotators.csv", newline="", encoding="utf-8") as handle:
            name = next(csv.DictReader(handle))["annotator"]
        run(workspace, "GPAC gold file", "src.gpac_annotation", "gold", "--single-annotator", name)
    run(workspace, "GPAC scores", "src.gpac_annotation", "score")
    outputs += ["data/gpac_gold_20.tsv", "results/gpac_evaluation.csv", "results/gpac_per_tag.csv"]
    return outputs, skipped


def main() -> int:
    parser = argparse.ArgumentParser(description="Rebuild all reported results from the raw corpus and compare them.")
    parser.add_argument("--final-test", action="store_true",
                        help="allow the first evaluation on the WIC test set (model frozen and reviewed)")
    args = parser.parse_args()

    workspace = ROOT / "build/pipeline"
    run_test = args.final_test or (ROOT / "results/test_run.json").exists()
    prepare_workspace(workspace)

    run(workspace, "Preprocess WIC and split by article", "src.preprocess")
    run(workspace, "Train and choose k and alpha on validation", "src.train")
    run(workspace, "Viterbi trace, examples and underflow", "src.decoder_evidence")
    run(workspace, "CLI demo", "src.cli", "--input-file", "data/demo_sentences.txt", "--output-tsv", "results/cli_demo.tsv")
    run(workspace, "Evaluate on validation", "src.evaluate", "--split", "validation")
    if run_test:
        run(workspace, "Evaluate on the WIC test set", "src.evaluate", "--split", "test", "--final")
    gpac_outputs, gpac_skipped = run_gpac(workspace)

    outputs = [f"data/processed/{split}.jsonl" for split in SPLITS]
    outputs += ["data/split_manifest.csv", "model/parameters.npz", "model/metadata.json"]
    outputs += [f"results/{name}" for name in (
        "corpus_summary.csv", "tag_inventory.csv", "preprocessing_log.csv", "validation_grid.csv", "pi.csv",
        "A.csv", "B_top_words.csv", "viterbi_samples.tsv", "cli_demo.tsv")]
    outputs += [f"results/validation_evaluation/{name}"
                for name in ("validation_evaluation.csv", "validation_predictions.tsv", *EVALUATION_FILES)]
    if run_test:
        outputs += [f"results/{name}" for name in ("test_evaluation.csv", "test_predictions.tsv", *EVALUATION_FILES)]

    outputs += gpac_outputs

    print("\n=== Compare with the saved files")
    statuses = {name: compare(ROOT / name, workspace / name) for name in outputs}
    for name, status in statuses.items():
        print(f"  {status:<14} {name}")
    if not run_test:
        print("  skipped        WIC test set (no recorded run; see --final-test)")
    for reason in gpac_skipped:
        print(f"  skipped        {reason}")
    matched = sum(status == "match" for status in statuses.values())
    print(f"\n{matched} of {len(statuses)} files match. Rebuilt files are in {workspace}")
    return 0 if matched == len(statuses) else 1


if __name__ == "__main__":
    raise SystemExit(main())
