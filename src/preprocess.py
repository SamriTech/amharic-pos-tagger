import csv
import gzip
import hashlib
import json
import os
import random
import re
from collections import Counter, defaultdict

RAW_PATH = "data/raw/wic.vert.gz"
PROCESSED_DIR = "data/processed"
RESULTS_DIR = "results"
MANIFEST_PATH = "data/split_manifest.csv"

SEED = 42
TRAIN_RATIO = 0.80
VAL_RATIO = 0.10
SPLIT_POLICY = "80/10/10_article_round_half_to_even_remainder_to_test"
SENTENCE_END_CHARS = ("።", "!", "?")

DOC_OPEN_RE = re.compile(r"^<doc\b([^>]*)>", re.IGNORECASE)
DOC_ID_RE = re.compile(r'\bid\s*=\s*["\']([^"\']+)["\']', re.IGNORECASE)


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_wic(path):
    articles = defaultdict(list)  # article_id -> list of sentence dicts
    article_order = []
    seen_articles = set()

    log_counts = Counter()
    log_examples = defaultdict(list)

    raw_token_lines = 0
    dropped_tokens = 0
    fixed_tokens = 0

    current_article_id = None
    sent_counter_in_article = 0
    cur_words = []
    cur_tags = []

    def record_log(decision, reason, example):
        key = (decision, reason)
        log_counts[key] += 1
        if len(log_examples[key]) < 3:
            log_examples[key].append(example)

    def flush_sentence():
        nonlocal sent_counter_in_article, cur_words, cur_tags
        if cur_words:
            sent_counter_in_article += 1
            articles[current_article_id].append({
                "article_id": current_article_id,
                "sentence_id": f"{current_article_id}_s{sent_counter_in_article}",
                "words": cur_words,
                "tags": cur_tags,
            })
            cur_words = []
            cur_tags = []

    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        for line_no, raw in enumerate(f, start=1):
            line = raw.rstrip("\r\n")
            stripped = line.strip()

            if not stripped:
                record_log("ignored_line", "blank_line", f"line {line_no}")
                continue

            # New article (<doc id="...">)
            m_doc = DOC_OPEN_RE.match(stripped)
            if m_doc:
                if current_article_id is not None:
                    flush_sentence()
                m_id = DOC_ID_RE.search(m_doc.group(1))
                current_article_id = m_id.group(1) if m_id else f"doc_{len(article_order)+1:04d}"
                if current_article_id not in seen_articles:
                    seen_articles.add(current_article_id)
                    article_order.append(current_article_id)
                sent_counter_in_article = 0
                continue

            # Title / dateline markup
            if stripped == "<title>":
                continue
            if stripped == "</title>":
                flush_sentence()
                continue
            if stripped.startswith("<dateline"):
                continue
            if stripped.startswith("<") and stripped.endswith(">"):
                record_log("ignored_markup", "other_xml_tag", stripped)
                continue

            # Token line
            raw_token_lines += 1
            parts = line.split("\t")

            # Fix the known missing-tag punctuation line: ['።', '::']
            if len(parts) == 2 and parts[0].strip() == "።" and parts[1].strip() == "::":
                word, tag = "።", "PUNC"
                fixed_tokens += 1
                record_log("fixed_tag", "missing_punc_tag_for_full_stop", f"line {line_no}: {line}")
            elif len(parts) == 2:
                dropped_tokens += 1
                record_log("dropped_token", "malformed_2col_missing_pos_tag", f"line {line_no}: {line}")
                continue
            elif len(parts) != 3:
                dropped_tokens += 1
                record_log("dropped_token", f"unexpected_{len(parts)}_columns", f"line {line_no}: {line}")
                continue
            else:
                word = parts[0].strip()
                tag = parts[1].strip()

            if not word or not tag:
                dropped_tokens += 1
                record_log("dropped_token", "empty_word_or_tag", f"line {line_no}: {repr(line)}")
                continue

            cur_words.append(word)
            cur_tags.append(tag)

            if word.endswith(SENTENCE_END_CHARS):
                flush_sentence()

    if current_article_id is not None:
        flush_sentence()

    return articles, article_order, log_counts, log_examples, raw_token_lines, dropped_tokens, fixed_tokens


def split_articles(article_ids, seed=SEED):
    ids = sorted(article_ids)
    rng = random.Random(seed)
    rng.shuffle(ids)

    n = len(ids)
    n_train = round(n * TRAIN_RATIO)
    n_val = round(n * VAL_RATIO)
    n_test = n - n_train - n_val

    train_ids = set(ids[:n_train])
    val_ids = set(ids[n_train : n_train + n_val])
    test_ids = set(ids[n_train + n_val :])

    assert len(train_ids & val_ids) == 0, "Train/Val article overlap!"
    assert len(train_ids & test_ids) == 0, "Train/Test article overlap!"
    assert len(val_ids & test_ids) == 0, "Val/Test article overlap!"
    assert len(train_ids) + len(val_ids) + len(test_ids) == n, "Articles lost or duplicated!"

    return {"train": train_ids, "validation": val_ids, "test": test_ids}


def compute_stats(sentences):
    articles = set()
    vocab = set()
    tag_counts = Counter()
    tokens = 0
    for s in sentences:
        assert len(s["words"]) == len(s["tags"]) > 0
        articles.add(s["article_id"])
        tokens += len(s["words"])
        vocab.update(s["words"])
        tag_counts.update(s["tags"])
    return {
        "articles": len(articles),
        "sentences": len(sentences),
        "tokens": tokens,
        "word_types": len(vocab),
        "unique_tags": len(tag_counts),
        "tag_counts": tag_counts,
    }


def main():
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    sha = file_sha256(RAW_PATH)
    articles, article_order, log_counts, log_examples, raw_lines, dropped, fixed = parse_wic(RAW_PATH)
    splits = split_articles(article_order, seed=SEED)

    # 1. Write train/validation/test JSONL and split_manifest.csv
    split_sentences = {}
    with open(MANIFEST_PATH, "w", newline="", encoding="utf-8") as mf:
        writer = csv.writer(mf)
        writer.writerow(["article_id", "subset", "num_sentences", "num_tokens", "seed", "policy"])
        for subset in ["train", "validation", "test"]:
            sents = []
            out_path = os.path.join(PROCESSED_DIR, f"{subset}.jsonl")
            with open(out_path, "w", encoding="utf-8", newline="\n") as jf:
                for aid in article_order:
                    if aid not in splits[subset]:
                        continue
                    art_sents = articles[aid]
                    art_toks = sum(len(s["words"]) for s in art_sents)
                    writer.writerow([aid, subset, len(art_sents), art_toks, SEED, SPLIT_POLICY])
                    for s in art_sents:
                        sents.append(s)
                        jf.write(json.dumps(s, ensure_ascii=False) + "\n")
            split_sentences[subset] = sents

    # 2. Write corpus_summary.csv
    all_sents = split_sentences["train"] + split_sentences["validation"] + split_sentences["test"]
    summary_rows = []
    overall_tags = Counter()
    overall_tokens = 0

    for name in ["train", "validation", "test", "overall"]:
        sents = all_sents if name == "overall" else split_sentences[name]
        st = compute_stats(sents)
        summary_rows.append([
            name, st["articles"], st["sentences"], st["tokens"], st["word_types"], st["unique_tags"]
        ])
        if name == "overall":
            overall_tags = st["tag_counts"]
            overall_tokens = st["tokens"]

    with open(os.path.join(RESULTS_DIR, "corpus_summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["subset", "articles", "sentences", "tokens", "word_types", "tags"])
        w.writerows(summary_rows)

    # 3. Write tag_inventory.csv
    with open(os.path.join(RESULTS_DIR, "tag_inventory.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["tag", "count", "share", "percentage"])
        for tag, cnt in overall_tags.most_common():
            share = cnt / overall_tokens
            w.writerow([tag, cnt, f"{share:.6f}", f"{share * 100:.2f}%"])

    # 4. Write preprocessing_log.csv
    with open(os.path.join(RESULTS_DIR, "preprocessing_log.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["decision", "reason", "count", "examples"])
        for (dec, reason), cnt in sorted(log_counts.items()):
            w.writerow([dec, reason, cnt, " | ".join(log_examples[(dec, reason)])])

    # 5. Acceptance check: exact token reconciliation
    assert raw_lines - dropped == overall_tokens, (
        f"Token mismatch: raw={raw_lines}, dropped={dropped}, retained={overall_tokens}"
    )

    print("=== PREPROCESSING & SPLIT COMPLETE ===")
    print(f"Raw SHA-256      : {sha}")
    print(f"Raw token lines  : {raw_lines}")
    print(f"Dropped tokens   : {dropped}")
    print(f"Fixed tokens     : {fixed}")
    print(f"Retained tokens  : {overall_tokens} (reconciled: {raw_lines} - {dropped} = {overall_tokens})")
    print("\n=== CORPUS SUMMARY ===")
    print(f"{'subset':<12} {'articles':>8} {'sentences':>10} {'tokens':>10} {'types':>10} {'tags':>6}")
    for row in summary_rows:
        print(f"{row[0]:<12} {row[1]:>8} {row[2]:>10} {row[3]:>10} {row[4]:>10} {row[5]:>6}")


if __name__ == "__main__":
    main()
    