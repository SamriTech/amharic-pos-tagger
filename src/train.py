import argparse
import csv
import hashlib
import json
import os
from collections import Counter
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

TRAIN_PATH = "data/processed/train.jsonl"
VAL_PATH = "data/processed/validation.jsonl"
MODEL_DIR = "model"
RESULTS_DIR = "results"

UNK_TOKEN = "<UNK>"
DEFAULT_K_GRID = (1, 2)
DEFAULT_ALPHA_GRID = (1.0, 0.1, 0.01)
SPLIT_SEED = 42


TEXT_SUFFIXES = {".json", ".jsonl", ".csv", ".tsv", ".txt", ".py"}


def file_sha256(path: str) -> str:
    """Compute SHA-256 hex digest, ignoring Windows CRLF line endings on text files."""
    with open(path, "rb") as f:
        data = f.read()
    if os.path.splitext(path)[1].lower() in TEXT_SUFFIXES:
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def load_sentences_jsonl(path: str) -> List[dict]:
    """Load preprocessed sentence records from a JSONL file."""
    sentences: List[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if len(rec["words"]) != len(rec["tags"]) or not rec["words"]:
                raise ValueError(f"Malformed sentence record in {path}: {rec.get('sentence_id')}")
            sentences.append(rec)
    return sentences


def extract_tag_inventory(train_sentences: Sequence[dict]) -> List[str]:
    """Return deterministic sorted tag list derived strictly from training sentences."""
    tags = sorted({tag for sent in train_sentences for tag in sent["tags"]})
    if not tags:
        raise ValueError("No tags found in training sentences.")
    return tags


def build_vocab(train_sentences: Sequence[dict], k: int) -> Tuple[List[str], Dict[str, int], int, Counter]:
    """Build retained training vocabulary V (freq > k), separate from <UNK>."""
    if k < 0:
        raise ValueError(f"Rare-word threshold k must be >= 0, got {k}")

    word_freq: Counter = Counter(word for sent in train_sentences for word in sent["words"])
    if UNK_TOKEN in word_freq:
        raise ValueError(f"Reserved token {UNK_TOKEN!r} appears literally in training data.")

    vocab = sorted(word for word, freq in word_freq.items() if freq > k)
    word_to_idx = {word: idx for idx, word in enumerate(vocab)}
    unk_idx = len(vocab)
    return vocab, word_to_idx, unk_idx, word_freq


def count_hmm_events(
    train_sentences: Sequence[dict],
    tags: Sequence[str],
    word_to_idx: Dict[str, int],
    unk_idx: int,
) -> Dict[str, np.ndarray]:
    """Count C_start, C_pair, C_out, C_emit, and C_tag strictly within training sentences."""
    num_tags = len(tags)
    vocab_support = unk_idx + 1  # |V| ordinary words + 1 <UNK> entry
    tag_to_idx = {t: i for i, t in enumerate(tags)}

    c_start = np.zeros(num_tags, dtype=np.int64)
    c_pair = np.zeros((num_tags, num_tags), dtype=np.int64)
    c_out = np.zeros(num_tags, dtype=np.int64)
    c_emit = np.zeros((num_tags, vocab_support), dtype=np.int64)
    c_tag = np.zeros(num_tags, dtype=np.int64)

    total_tokens = 0
    for sent in train_sentences:
        words = sent["words"]
        sent_tags = sent["tags"]
        total_tokens += len(words)

        first_idx = tag_to_idx[sent_tags[0]]
        c_start[first_idx] += 1

        for pos, (word, tag) in enumerate(zip(words, sent_tags)):
            t_idx = tag_to_idx[tag]
            w_idx = word_to_idx.get(word, unk_idx)
            c_emit[t_idx, w_idx] += 1
            c_tag[t_idx] += 1

            # Count transitions strictly within the same sentence (never across boundaries)
            if pos > 0:
                prev_idx = tag_to_idx[sent_tags[pos - 1]]
                c_pair[prev_idx, t_idx] += 1
                c_out[prev_idx] += 1

    num_sentences = len(train_sentences)
    assert int(c_start.sum()) == num_sentences, "Sentence-start counts do not match N."
    assert np.array_equal(c_out, c_pair.sum(axis=1)), "C_out must equal row sums of C_pair."
    assert int(c_out.sum()) == total_tokens - num_sentences, (
        "Total transitions must equal total_tokens - num_sentences."
    )
    assert np.array_equal(c_tag, c_emit.sum(axis=1)), "C_tag must equal row sums of C_emit."
    assert int(c_tag.sum()) == total_tokens, "Total tag counts must equal total_tokens."

    return {
        "c_start": c_start,
        "c_pair": c_pair,
        "c_out": c_out,
        "c_emit": c_emit,
        "c_tag": c_tag,
        "num_sentences": np.int64(num_sentences),
        "total_tokens": np.int64(total_tokens),
    }


def estimate_parameters(counts: Dict[str, np.ndarray], alpha: float) -> Dict[str, np.ndarray]:
    """Compute unsmoothed MLE and add-alpha smoothed pi, A, B and their natural logs."""
    if alpha <= 0.0:
        raise ValueError(f"Smoothing parameter alpha must be > 0, got {alpha}")

    c_start = counts["c_start"].astype(np.float64)
    c_pair = counts["c_pair"].astype(np.float64)
    c_out = counts["c_out"].astype(np.float64)
    c_emit = counts["c_emit"].astype(np.float64)
    c_tag = counts["c_tag"].astype(np.float64)

    num_sentences = float(counts["num_sentences"])
    num_tags = c_start.shape[0]
    vocab_support = c_emit.shape[1]  # |V| + 1

    # Unsmoothed MLE (for reporting)
    pi_mle = c_start / num_sentences
    a_mle = np.divide(
        c_pair,
        c_out[:, None],
        out=np.zeros_like(c_pair, dtype=np.float64),
        where=c_out[:, None] > 0,
    )
    b_mle = np.divide(
        c_emit,
        c_tag[:, None],
        out=np.zeros_like(c_emit, dtype=np.float64),
        where=c_tag[:, None] > 0,
    )

    # Add-alpha smoothed probabilities
    pi = (c_start + alpha) / (num_sentences + alpha * num_tags)
    a_mat = (c_pair + alpha) / (c_out[:, None] + alpha * num_tags)
    b_mat = (c_emit + alpha) / (c_tag[:, None] + alpha * vocab_support)

    log_pi = np.log(pi)
    log_a = np.log(a_mat)
    log_b = np.log(b_mat)

    verify_distributions(pi, a_mat, b_mat, log_pi, log_a, log_b)

    return {
        "pi_mle": pi_mle,
        "A_mle": a_mle,
        "B_mle": b_mle,
        "pi": pi,
        "A": a_mat,
        "B": b_mat,
        "log_pi": log_pi,
        "log_A": log_a,
        "log_B": log_b,
    }


def verify_distributions(
    pi: np.ndarray,
    a_mat: np.ndarray,
    b_mat: np.ndarray,
    log_pi: np.ndarray,
    log_a: np.ndarray,
    log_b: np.ndarray,
    tol: float = 1e-9,
) -> None:
    """Assert valid probability simplex, positivity, and finiteness of logs."""
    if not np.isclose(pi.sum(), 1.0, atol=tol):
        raise AssertionError(f"pi does not sum to 1: {pi.sum()}")
    if not np.allclose(a_mat.sum(axis=1), 1.0, atol=tol):
        raise AssertionError("Not all rows of A sum to 1.")
    if not np.allclose(b_mat.sum(axis=1), 1.0, atol=tol):
        raise AssertionError("Not all rows of B sum to 1.")

    for name, arr, log_arr in [("pi", pi, log_pi), ("A", a_mat, log_a), ("B", b_mat, log_b)]:
        if not (np.all(arr > 0.0) and np.all(np.isfinite(arr))):
            raise AssertionError(f"Smoothed {name} contains non-positive or non-finite values.")
        if not np.all(np.isfinite(log_arr)):
            raise AssertionError(f"log_{name} contains non-finite values.")


def build_model_dict(
    tags: Sequence[str],
    vocab: Sequence[str],
    word_to_idx: Dict[str, int],
    unk_idx: int,
    params: Dict[str, np.ndarray],
) -> dict:
    """Build in-memory model dict matching src.cli.load_model() and P3 decoder interface."""
    tag_list = list(tags)
    return {
        "tags": tag_list,
        "tag_to_idx": {t: i for i, t in enumerate(tag_list)},
        "vocab": set(vocab),
        "word_to_idx": word_to_idx,
        "unk_token": UNK_TOKEN,
        "unk_idx": unk_idx,
        "pi": params["pi"],
        "A": params["A"],
        "B": params["B"],
        "log_pi": params["log_pi"],
        "log_A": params["log_A"],
        "log_B": params["log_B"],
    }


def _fallback_viterbi_decode(words: List[str], model: dict) -> Tuple[List[str], float]:
    """Internal log-space Viterbi helper used only if src.viterbi.decode is not yet present."""
    if not words:
        return [], 0.0

    tags = model["tags"]
    num_tags = len(tags)
    num_words = len(words)
    word_to_idx = model["word_to_idx"]
    unk_idx = model["unk_idx"]
    log_pi = model["log_pi"]
    log_a = model["log_A"]
    log_b = model["log_B"]

    obs_indices = [word_to_idx.get(w, unk_idx) for w in words]

    v_score = np.empty((num_words, num_tags), dtype=np.float64)
    bp = np.zeros((num_words, num_tags), dtype=np.int64)

    # Initialisation
    v_score[0] = log_pi + log_b[:, obs_indices[0]]

    # Recursion
    for i in range(1, num_words):
        cand = v_score[i - 1][:, None] + log_a  # shape: (|T|, |T|)
        best_prev = np.argmax(cand, axis=0)
        bp[i] = best_prev
        v_score[i] = cand[best_prev, np.arange(num_tags)] + log_b[:, obs_indices[i]]

    # Termination & Backtracking
    best_last = int(np.argmax(v_score[-1]))
    best_log_score = float(v_score[-1, best_last])

    path = [best_last]
    cur = best_last
    for i in range(num_words - 1, 0, -1):
        cur = int(bp[i, cur])
        path.append(cur)
    path.reverse()

    return [tags[idx] for idx in path], best_log_score


def resolve_decoder(decode_fn: Optional[Callable] = None) -> Tuple[Callable, str]:
    """Prefer Person 3's src.viterbi.decode when available; fall back otherwise."""
    if decode_fn is not None:
        return decode_fn, "custom_callable"
    try:
        from src.viterbi import decode as p3_decode  # type: ignore
        return p3_decode, "src.viterbi.decode"
    except ImportError:
        return _fallback_viterbi_decode, "internal_viterbi_fallback"


def score_validation(
    val_sentences: Sequence[dict],
    model: dict,
    decode_fn: Callable[[List[str], dict], Tuple[List[str], float]],
) -> Dict[str, float]:
    """Evaluate a model dict on validation sentences for overall, known, and <UNK> accuracy."""
    vocab = model["vocab"]
    total = 0
    correct = 0
    known_total = 0
    known_correct = 0
    unk_total = 0
    unk_correct = 0

    for sent in val_sentences:
        words = sent["words"]
        gold_tags = sent["tags"]
        pred_tags, _ = decode_fn(words, model)
        if len(pred_tags) != len(gold_tags):
            raise AssertionError(
                f"Decoder length mismatch on {sent.get('sentence_id')}: "
                f"{len(pred_tags)} != {len(gold_tags)}"
            )

        for w, g, p in zip(words, gold_tags, pred_tags):
            is_match = int(g == p)
            total += 1
            correct += is_match
            if w in vocab:
                known_total += 1
                known_correct += is_match
            else:
                unk_total += 1
                unk_correct += is_match

    return {
        "val_tokens": total,
        "val_known_tokens": known_total,
        "val_unk_tokens": unk_total,
        "val_unk_rate": unk_total / total if total else 0.0,
        "val_accuracy": correct / total if total else 0.0,
        "val_known_accuracy": known_correct / known_total if known_total else 0.0,
        "val_unk_accuracy": unk_correct / unk_total if unk_total else 0.0,
    }


def run_validation_grid(
    train_sentences: Sequence[dict],
    val_sentences: Sequence[dict],
    tags: Sequence[str],
    k_grid: Sequence[int] = DEFAULT_K_GRID,
    alpha_grid: Sequence[float] = DEFAULT_ALPHA_GRID,
    decode_fn: Optional[Callable] = None,
) -> Tuple[List[dict], dict, str]:
    """Evaluate all (k, alpha) combinations on validation and select the best configuration."""
    decoder, decoder_source = resolve_decoder(decode_fn)
    grid_rows: List[dict] = []
    candidates: List[Tuple[dict, dict, dict, List[str], Dict[str, int], int]] = []

    for k in k_grid:
        vocab, word_to_idx, unk_idx, _ = build_vocab(train_sentences, k=k)
        counts = count_hmm_events(train_sentences, tags, word_to_idx, unk_idx)
        train_tokens = int(counts["total_tokens"])
        train_unk_tokens = int(counts["c_emit"][:, unk_idx].sum())

        for alpha in alpha_grid:
            params = estimate_parameters(counts, alpha=alpha)
            model = build_model_dict(tags, vocab, word_to_idx, unk_idx, params)
            metrics = score_validation(val_sentences, model, decoder)

            row = {
                "k": int(k),
                "alpha": float(alpha),
                "vocab_size": len(vocab),
                "train_tokens": train_tokens,
                "train_unk_tokens": train_unk_tokens,
                "train_unk_rate": train_unk_tokens / train_tokens if train_tokens else 0.0,
                **metrics,
                "selected": False,
            }
            grid_rows.append(row)
            candidates.append((row, counts, params, vocab, word_to_idx, unk_idx))

    # Deterministic selection: highest val_accuracy, then smaller k, then smaller alpha
    best_idx = min(
        range(len(candidates)),
        key=lambda idx: (
            -candidates[idx][0]["val_accuracy"],
            candidates[idx][0]["k"],
            candidates[idx][0]["alpha"],
        ),
    )
    grid_rows[best_idx]["selected"] = True
    best_row, best_counts, best_params, best_vocab, best_word_to_idx, best_unk_idx = candidates[best_idx]

    selected_bundle = {
        "row": best_row,
        "counts": best_counts,
        "params": best_params,
        "vocab": best_vocab,
        "word_to_idx": best_word_to_idx,
        "unk_idx": best_unk_idx,
        "tags": list(tags),
        "decoder_source": decoder_source,
    }
    return grid_rows, selected_bundle, decoder_source


def save_model_artifacts(
    model_dir: str,
    bundle: dict,
    train_path: str,
    val_path: str,
) -> None:
    """Persist frozen parameters and metadata for src.cli and downstream evaluation."""
    os.makedirs(model_dir, exist_ok=True)
    params = bundle["params"]
    row = bundle["row"]
    tags = bundle["tags"]
    vocab = bundle["vocab"]

    param_path = os.path.join(model_dir, "parameters.npz")
    np.savez(
        param_path,
        pi=params["pi"],
        A=params["A"],
        B=params["B"],
        log_pi=params["log_pi"],
        log_A=params["log_A"],
        log_B=params["log_B"],
    )

    metadata = {
        "tags": tags,
        "tag_to_idx": {t: i for i, t in enumerate(tags)},
        "vocab": vocab,
        "word_to_idx": bundle["word_to_idx"],
        "unk_token": UNK_TOKEN,
        "unk_idx": int(bundle["unk_idx"]),
        "vocab_size": len(vocab),
        "emission_support_size": len(vocab) + 1,
        "tag_count": len(tags),
        "alpha": float(row["alpha"]),
        "k": int(row["k"]),
        "seed": SPLIT_SEED,
        "selection_rule": "max(val_accuracy), tie-break min(k) then min(alpha)",
        "decoder_source": bundle["decoder_source"],
        "num_train_sentences": int(bundle["counts"]["num_sentences"]),
        "num_train_tokens": int(bundle["counts"]["total_tokens"]),
        "train_unk_tokens": int(row["train_unk_tokens"]),
        "val_accuracy": float(row["val_accuracy"]),
        "val_known_accuracy": float(row["val_known_accuracy"]),
        "val_unk_accuracy": float(row["val_unk_accuracy"]),
        "train_sha256": file_sha256(train_path),
        "validation_sha256": file_sha256(val_path),
    }

    meta_path = os.path.join(model_dir, "metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)


def export_results(
    results_dir: str,
    grid_rows: Sequence[dict],
    bundle: dict,
    top_n_words: int = 10,
) -> None:
    """Write validation grid, pi table, A matrix + heatmap, and top-words B table."""
    os.makedirs(results_dir, exist_ok=True)
    tags = bundle["tags"]
    counts = bundle["counts"]
    params = bundle["params"]
    vocab = bundle["vocab"]
    unk_idx = bundle["unk_idx"]

    # 1. results/validation_grid.csv
    grid_df = pd.DataFrame(grid_rows)
    grid_df.to_csv(os.path.join(results_dir, "validation_grid.csv"), index=False, encoding="utf-8")

    # 2. results/pi.csv
    pi_df = pd.DataFrame(
        {
            "tag": tags,
            "c_start": counts["c_start"],
            "pi_mle": params["pi_mle"],
            "pi_smoothed": params["pi"],
        }
    )
    pi_df.to_csv(os.path.join(results_dir, "pi.csv"), index=False, encoding="utf-8")

    # 3. results/A.csv
    a_df = pd.DataFrame(params["A"], index=tags, columns=tags)
    a_df.index.name = "prev_tag"
    a_df.to_csv(os.path.join(results_dir, "A.csv"), encoding="utf-8")

    # 4. results/A_heatmap.png
    fig, ax = plt.subplots(figsize=(16, 13))
    sns.heatmap(
        a_df,
        ax=ax,
        cmap="YlGnBu",
        vmin=0.0,
        vmax=float(np.max(params["A"])),
        linewidths=0.3,
        linecolor="#e0e0e0",
        cbar_kws={"label": "Smoothed Transition Probability A(u -> t)"},
    )
    ax.set_title(
        f"HMM Tag Transition Matrix A (Add-alpha={bundle['row']['alpha']}, k={bundle['row']['k']})",
        fontsize=14,
        pad=14,
    )
    ax.set_xlabel("Next Tag (t)", fontsize=12)
    ax.set_ylabel("Previous Tag (u)", fontsize=12)
    plt.xticks(rotation=60, ha="right", fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()
    fig.savefig(os.path.join(results_dir, "A_heatmap.png"), dpi=200)
    plt.close(fig)

    # 5. results/B_top_words.csv
    idx_to_token = list(vocab) + [UNK_TOKEN]
    c_emit = counts["c_emit"]
    b_mle = params["B_mle"]
    b_smooth = params["B"]

    b_rows: List[dict] = []
    for t_idx, tag in enumerate(tags):
        # Rank by count descending, then smoothed probability descending, then word
        order = np.lexsort((idx_to_token, -b_smooth[t_idx], -c_emit[t_idx]))
        for rank, w_idx in enumerate(order[:top_n_words], start=1):
            b_rows.append(
                {
                    "tag": tag,
                    "rank": rank,
                    "word": idx_to_token[w_idx],
                    "count": int(c_emit[t_idx, w_idx]),
                    "b_mle": float(b_mle[t_idx, w_idx]),
                    "b_smoothed": float(b_smooth[t_idx, w_idx]),
                    "is_unk": bool(w_idx == unk_idx),
                }
            )

    with open(os.path.join(results_dir, "B_top_words.csv"), "w", newline="", encoding="utf-8") as f:
        fieldnames = ["tag", "rank", "word", "count", "b_mle", "b_smoothed", "is_unk"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(b_rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Person 2: Train first-order HMM parameters and run validation grid search."
    )
    parser.add_argument("--train-path", default=TRAIN_PATH)
    parser.add_argument("--val-path", default=VAL_PATH)
    parser.add_argument("--model-dir", default=MODEL_DIR)
    parser.add_argument("--results-dir", default=RESULTS_DIR)
    parser.add_argument("--k-grid", type=int, nargs="+", default=list(DEFAULT_K_GRID))
    parser.add_argument("--alpha-grid", type=float, nargs="+", default=list(DEFAULT_ALPHA_GRID))
    parser.add_argument("--top-n-words", type=int, default=10)
    args = parser.parse_args()

    train_sentences = load_sentences_jsonl(args.train_path)
    val_sentences = load_sentences_jsonl(args.val_path)
    tags = extract_tag_inventory(train_sentences)

    grid_rows, selected_bundle, decoder_source = run_validation_grid(
        train_sentences=train_sentences,
        val_sentences=val_sentences,
        tags=tags,
        k_grid=args.k_grid,
        alpha_grid=args.alpha_grid,
    )

    save_model_artifacts(
        model_dir=args.model_dir,
        bundle=selected_bundle,
        train_path=args.train_path,
        val_path=args.val_path,
    )
    export_results(
        results_dir=args.results_dir,
        grid_rows=grid_rows,
        bundle=selected_bundle,
        top_n_words=args.top_n_words,
    )

    best = selected_bundle["row"]
    print("=== HMM TRAINING & VALIDATION GRID COMPLETE ===")
    print(f"Decoder used       : {decoder_source}")
    print(f"Training sentences : {int(selected_bundle['counts']['num_sentences'])}")
    print(f"Training tokens    : {int(selected_bundle['counts']['total_tokens'])}")
    print(f"Tag inventory |T|  : {len(tags)}")
    print("\n--- Validation Grid ---")
    print(f"{'k':>3} {'alpha':>8} {'|V|':>8} {'val_unk%':>9} {'val_acc':>10} {'known_acc':>10} {'unk_acc':>10} {'sel':>5}")
    for r in grid_rows:
        mark = "*" if r["selected"] else ""
        print(
            f"{r['k']:>3} {r['alpha']:>8.4f} {r['vocab_size']:>8} "
            f"{r['val_unk_rate'] * 100:>8.2f}% {r['val_accuracy'] * 100:>9.2f}% "
            f"{r['val_known_accuracy'] * 100:>9.2f}% {r['val_unk_accuracy'] * 100:>9.2f}% {mark:>5}"
        )
    print(
        f"\nSelected config: k={best['k']}, alpha={best['alpha']}, "
        f"|V|={best['vocab_size']} (+1 <UNK>), val_accuracy={best['val_accuracy']:.6f}"
    )
    print(f"Saved model to '{args.model_dir}/' and exports to '{args.results_dir}/'.")


if __name__ == "__main__":
    main()
