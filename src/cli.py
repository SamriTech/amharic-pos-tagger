import argparse
import json
import os
import sys
import numpy as np

from src.tokenize import split_sentences, tokenize_sentence


def load_model(model_dir: str):
    """Load saved HMM parameters and metadata from disk without retraining."""
    meta_path = os.path.join(model_dir, "metadata.json")
    param_path = os.path.join(model_dir, "parameters.npz")

    if not os.path.exists(meta_path) or not os.path.exists(param_path):
        raise FileNotFoundError(
            f"Saved model files not found in '{model_dir}'. "
            "Expected 'metadata.json' and 'parameters.npz' from Person 2."
        )

    with open(meta_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    # Arrays are materialised below; close the NPZ handle after loading.
    with np.load(param_path, allow_pickle=False) as saved:
        params = {name: saved[name] for name in saved.files}
    vocab = set(metadata["vocab"])
    unk_token = metadata.get("unk_token", "<UNK>")

    model = {
        "tags": metadata["tags"],
        "tag_to_idx": {t: i for i, t in enumerate(metadata["tags"])},
        "vocab": vocab,
        "word_to_idx": metadata.get("word_to_idx", {}),
        "unk_token": unk_token,
        "unk_idx": metadata.get("unk_idx"),
        "pi": params["pi"] if "pi" in params else np.exp(params["log_pi"]),
        "A": params["A"] if "A" in params else np.exp(params["log_A"]),
        "B": params["B"] if "B" in params else np.exp(params["log_B"]),
        "log_pi": params["log_pi"] if "log_pi" in params else np.log(params["pi"]),
        "log_A": params["log_A"] if "log_A" in params else np.log(params["A"]),
        "log_B": params["log_B"] if "log_B" in params else np.log(params["B"]),
    }
    return model


def tag_sentence(sentence: str, model: dict, decode_fn):
    tokens = tokenize_sentence(sentence)
    if not tokens:
        return [], [], 0.0, []

    tags, log_score = decode_fn(tokens, model)
    is_unk = [tok not in model["vocab"] for tok in tokens]
    return tokens, tags, log_score, is_unk


def format_tagged_output(tokens, tags, is_unk, log_score):
    lines = []
    for tok, tag, unk in zip(tokens, tags, is_unk):
        marker = "<UNK>" if unk else "KNOWN"
        lines.append(f"  {tok}\t{tag}\t[{marker}]")
    lines.append(f"  -- log score: {log_score:.4f}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(
        description="Amharic HMM POS Tagger CLI (loads saved model; no retraining)."
    )
    parser.add_argument(
        "--model-dir", default="model", help="Directory containing metadata.json and parameters.npz"
    )
    parser.add_argument(
        "--text", type=str, default=None, help="Amharic text to tag directly"
    )
    parser.add_argument(
        "--input-file", type=str, default=None, help="Path to UTF-8 text file (one sentence per line)"
    )
    parser.add_argument(
        "--output-tsv", type=str, default=None, help="Optional TSV file to save tagged output"
    )
    args = parser.parse_args()

    try:
        from src.viterbi import decode as viterbi_decode
    except ImportError as exc:
        print(
            "Error: src/viterbi.py (with function `decode(words, model)`) is required from Person 3.",
            file=sys.stderr,
        )
        raise SystemExit(1) from exc

    model = load_model(args.model_dir)

    # Collect sentences
    if args.text is not None:
        sentences = split_sentences(args.text)
    elif args.input_file is not None:
        with open(args.input_file, "r", encoding="utf-8") as f:
            sentences = [line.strip() for line in f if line.strip()]
    else:
        print("Amharic POS Tagger CLI ready. Type an Amharic sentence and press Enter (empty line or Ctrl+C to quit):")
        sentences = None

    tsv_rows = []

    if sentences is not None:
        for idx, sent in enumerate(sentences, start=1):
            tokens, tags, score, is_unk = tag_sentence(sent, model, viterbi_decode)
            print(f"\nSentence {idx}: {sent}")
            print(format_tagged_output(tokens, tags, is_unk, score))
            for tok, tag, unk in zip(tokens, tags, is_unk):
                tsv_rows.append(f"{idx}\t{tok}\t{tag}\t{'<UNK>' if unk else 'KNOWN'}")

        if args.output_tsv:
            os.makedirs(os.path.dirname(args.output_tsv) or ".", exist_ok=True)
            with open(args.output_tsv, "w", encoding="utf-8") as out:
                out.write("sentence_id\tword\tpredicted_tag\tstatus\n")
                out.write("\n".join(tsv_rows) + "\n")
            print(f"\nSaved tagged output to {args.output_tsv}")
    else:
        while True:
            try:
                line = input("\n> ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nExiting.")
                break
            if not line:
                print("Exiting.")
                break
            for sent in split_sentences(line):
                tokens, tags, score, is_unk = tag_sentence(sent, model, viterbi_decode)
                print(format_tagged_output(tokens, tags, is_unk, score))


if __name__ == "__main__":
    main()
