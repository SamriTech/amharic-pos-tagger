"""Sample GPAC sentences and tag them with the frozen HMM.

    python -m src.gpac inspect   # raw file -> results/gpac_source.json
    python -m src.gpac sample    # raw file -> data/gpac_sample_500.txt + selection manifest
    python -m src.gpac           # committed sample -> results/gpac_auto.tsv + unknown-word report

The default command does not need the raw corpus, which is too large for git.
"""

import argparse
import csv
import hashlib
import heapq
import json
import re
from collections import Counter
from pathlib import Path

from .cli import load_model
from .evaluate import check_frozen_model
from .tokenize import tokenize_sentence
from .viterbi import decode

SOURCE_URL = "https://drive.google.com/file/d/1jEOAORylTBAiNKes_JerD6gFF7cnLFyr/view?usp=sharing"
RAW_PATH = "data/raw/gpac.txt"
SAMPLE_PATH = "data/gpac_sample_500.txt"
SEED = 42
SAMPLE_SIZE = 500
MIN_TOKENS, MAX_TOKENS = 5, 60
MIN_ETHIOPIC_SHARE = 0.5
TERMINATORS = "።?!፧"

# A sentence ends at a newline, or after a run of terminators (no space needed).
BOUNDARY_RE = re.compile(rf"\n+|(?<=[{TERMINATORS}])(?![{TERMINATORS}])")
ETHIOPIC_LETTER_RE = re.compile("[ሀ-ፚ]")


def normalise(text: str) -> str:
    """Write every full stop the way WIC does: GPAC often types it as ፡፡ or ::."""
    return text.replace("፡፡", "።").replace("::", "።")


def iter_sentences(handle, chunk_size: int = 1 << 20):
    """Stream normalised sentences from a file that may have very long lines."""
    carry = ""
    while True:
        chunk = handle.read(chunk_size)
        if not chunk:
            break
        parts = BOUNDARY_RE.split(normalise(carry + chunk))
        carry = parts.pop()
        for part in parts:
            if part.strip():
                yield part.strip()
    if carry.strip():
        yield normalise(carry).strip()


def rejection_reason(sentence: str, tokens: list) -> str | None:
    if "�" in sentence:
        return "undecodable_characters"
    if len(tokens) < MIN_TOKENS:
        return "too_short"
    if len(tokens) > MAX_TOKENS:
        return "too_long"
    if tokens[-1][-1] not in TERMINATORS:
        return "no_final_punctuation"
    ethiopic = sum(bool(ETHIOPIC_LETTER_RE.search(token)) for token in tokens)
    if ethiopic / len(tokens) < MIN_ETHIOPIC_SHARE:
        return "mostly_not_amharic"
    return None


def select_sentences(sentences, size: int = SAMPLE_SIZE, seed: int = SEED):
    """Uniform seeded sample of distinct eligible sentences, in corpus order.

    Each sentence gets a fixed pseudo-random key; the `size` smallest keys win,
    so the whole corpus never has to be held in memory.
    """
    heap, chosen, counts = [], {}, Counter()
    for index, sentence in enumerate(sentences, start=1):
        counts["segmented"] += 1
        tokens = tokenize_sentence(sentence)
        reason = rejection_reason(sentence, tokens)
        if reason:
            counts[reason] += 1
            continue
        counts["eligible"] += 1
        text = " ".join(tokens)
        key = int.from_bytes(hashlib.sha256(f"{seed}|{text}".encode("utf-8")).digest()[:16], "big")
        if key in chosen:
            continue
        if len(heap) < size:
            heapq.heappush(heap, -key)
        elif key < -heap[0]:
            del chosen[-heapq.heappushpop(heap, -key)]
        else:
            continue
        chosen[key] = (index, text)
    return sorted(chosen.values()), counts


def file_sha256(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_table(path, header, rows, delimiter=",") -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, delimiter=delimiter, lineterminator="\n",
                            quoting=csv.QUOTE_NONE if delimiter == "\t" else csv.QUOTE_MINIMAL,
                            quotechar=None if delimiter == "\t" else '"')
        writer.writerow(header)
        writer.writerows(rows)


def read_sample(path=SAMPLE_PATH) -> list:
    """Sentences as token lists; sentence i has the ID GPAC-000i."""
    with open(path, encoding="utf-8") as handle:
        return [(f"GPAC-{i:04d}", line.split()) for i, line in enumerate(handle, start=1) if line.strip()]


def inspect(raw_path: str, out_path: str) -> None:
    marks = ("\n", "።", "፡፡", "::", "?", "!", "<")
    totals, characters, carry = Counter(), 0, ""
    with open(raw_path, encoding="utf-8", errors="replace") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), ""):
            characters += len(chunk)
            joined = carry + chunk
            for mark in (*marks, "�"):
                totals[mark] += joined.count(mark) - carry.count(mark)
            carry = chunk[-1]
    record = {
        "source_url": SOURCE_URL,
        "file_name": "GPAC.txt",
        "bytes": Path(raw_path).stat().st_size,
        "sha256": file_sha256(raw_path),
        "characters": characters,
        "newlines": totals["\n"],
        "full_stop_ethiopic": totals["።"],
        "full_stop_two_wordspaces": totals["፡፡"],
        "full_stop_two_colons": totals["::"],
        "question_marks": totals["?"],
        "exclamation_marks": totals["!"],
        "angle_brackets": totals["<"],
        "undecodable_characters": totals["�"],
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, ensure_ascii=False, indent=2))


def sample(raw_path: str, sample_path: str, results_dir: str) -> None:
    with open(raw_path, encoding="utf-8", errors="replace") as handle:
        chosen, counts = select_sentences(iter_sentences(handle))
    if len(chosen) < SAMPLE_SIZE:
        raise SystemExit(f"Only {len(chosen)} eligible sentences; need {SAMPLE_SIZE}")
    Path(sample_path).write_text("".join(text + "\n" for _, text in chosen), encoding="utf-8", newline="\n")
    results = Path(results_dir)
    write_table(results / "gpac_selection.csv",
                ["sentence_id", "source_sentence_number", "tokens", "seed"],
                [[f"GPAC-{i:04d}", index, len(text.split()), SEED] for i, (index, text) in enumerate(chosen, start=1)])
    write_table(results / "gpac_exclusions.csv", ["item", "sentences"], counts.most_common())
    print(f"Sampled {len(chosen)} of {counts['eligible']} eligible sentences -> {sample_path}")


def tag(sample_path: str, model_dir: str, results_dir: str) -> None:
    results = Path(results_dir)
    check_frozen_model(model_dir, results / "decoder/model_freeze.json")
    model = load_model(model_dir)
    rows, unknown, tokens_total, sentences = [], Counter(), 0, read_sample(sample_path)
    for sentence_id, words in sentences:
        tags, _ = decode(words, model)
        for word, predicted in zip(words, tags):
            rows.append([sentence_id, word, predicted])
            tokens_total += 1
            if word not in model["vocab"]:
                unknown[word] += 1
    write_table(results / "gpac_auto.tsv", ["Sentence ID", "Word", "Predicted tag"], rows, delimiter="\t")
    unknown_total = sum(unknown.values())
    write_table(results / "gpac_unknown_summary.csv",
                ["sentences", "tokens", "unknown_tokens", "unknown_share", "unknown_types"],
                [[len(sentences), tokens_total, unknown_total, f"{unknown_total / tokens_total:.6f}", len(unknown)]])
    examples = sorted(unknown.items(), key=lambda item: (-item[1], item[0]))[:30]
    write_table(results / "gpac_unknown_examples.csv", ["word", "count"], examples)
    print(f"Tagged {len(sentences)} sentences, {tokens_total} tokens; "
          f"{unknown_total} unknown ({unknown_total / tokens_total:.1%})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample and tag GPAC sentences.")
    parser.add_argument("command", nargs="?", choices=["inspect", "sample", "tag"], default="tag")
    parser.add_argument("--raw", default=RAW_PATH)
    parser.add_argument("--sample", default=SAMPLE_PATH)
    parser.add_argument("--model-dir", default="model")
    parser.add_argument("--results-dir", default="results")
    args = parser.parse_args()
    if args.command == "inspect":
        inspect(args.raw, str(Path(args.results_dir) / "gpac_source.json"))
    elif args.command == "sample":
        sample(args.raw, args.sample, args.results_dir)
    else:
        tag(args.sample, args.model_dir, args.results_dir)


if __name__ == "__main__":
    main()
