import json
import os
import tempfile
import unittest

import numpy as np

from src.cli import load_model, tag_sentence
from src.train import (
    UNK_TOKEN,
    _fallback_viterbi_decode,
    build_model_dict,
    build_vocab,
    count_hmm_events,
    estimate_parameters,
    extract_tag_inventory,
    file_sha256,
    load_sentences_jsonl,
    run_validation_grid,
    save_model_artifacts,
)


class TestHMMTraining(unittest.TestCase):
    def setUp(self):
        # Toy corpus with 3 sentences and 3 tags: N, V, PUNC
        # Word frequencies:
        #   "cat": 2, "runs": 1, "dog": 1, "barks": 2, "።": 2, "stop": 1
        # Note sentence 3 is 1 token ("stop"/PUNC) to test zero-transition sentences
        # and a tag ("PUNC") with sentence-final occurrences.
        self.toy_sentences = [
            {"article_id": "a1", "sentence_id": "a1_s1", "words": ["cat", "runs", "።"], "tags": ["N", "V", "PUNC"]},
            {"article_id": "a1", "sentence_id": "a1_s2", "words": ["dog", "barks", "።"], "tags": ["N", "V", "PUNC"]},
            {"article_id": "a2", "sentence_id": "a2_s1", "words": ["cat", "barks"], "tags": ["N", "V"]},
            {"article_id": "a2", "sentence_id": "a2_s2", "words": ["stop"], "tags": ["PUNC"]},
        ]
        self.tags = extract_tag_inventory(self.toy_sentences)  # ['N', 'PUNC', 'V']

    def test_hand_counts_k1_and_smoothing(self):
        # With k=1, freq > 1 retained: "cat"(2), "barks"(2), "።"(2) -> |V|=3, |V|+1=4
        vocab, word_to_idx, unk_idx, _ = build_vocab(self.toy_sentences, k=1)
        self.assertEqual(vocab, ["barks", "cat", "።"])
        self.assertEqual(unk_idx, 3)
        self.assertNotIn(UNK_TOKEN, vocab)

        counts = count_hmm_events(self.toy_sentences, self.tags, word_to_idx, unk_idx)
        # Tags sorted: 0=N, 1=PUNC, 2=V
        # Starts: s1=N, s2=N, s3=N, s4=PUNC -> C_start = [3, 1, 0]
        np.testing.assert_array_equal(counts["c_start"], [3, 1, 0])

        # Within-sentence transitions ONLY (no PUNC->N across s1->s2 or s2->s3!):
        # s1: N->V, V->PUNC
        # s2: N->V, V->PUNC
        # s3: N->V
        # s4: (1 token, 0 transitions)
        expected_pair = np.array([
            [0, 0, 3],  # from N
            [0, 0, 0],  # from PUNC (never has a successor!)
            [0, 2, 0],  # from V
        ])
        np.testing.assert_array_equal(counts["c_pair"], expected_pair)
        np.testing.assert_array_equal(counts["c_out"], [3, 0, 2])

        # Emissions (columns: barks=0, cat=1, ።=2, <UNK>=3)
        # N: cat(2), dog-><UNK>(1)
        # PUNC: ።(2), stop-><UNK>(1)
        # V: runs-><UNK>(1), barks(2)
        expected_emit = np.array([
            [0, 2, 0, 1],  # N (total 3)
            [0, 0, 2, 1],  # PUNC (total 3)
            [2, 0, 0, 1],  # V (total 3)
        ])
        np.testing.assert_array_equal(counts["c_emit"], expected_emit)
        np.testing.assert_array_equal(counts["c_tag"], [3, 3, 3])

        alpha = 0.5
        params = estimate_parameters(counts, alpha=alpha)

        # pi(N) = (3 + 0.5) / (4 + 0.5 * 3) = 3.5 / 5.5
        self.assertAlmostEqual(params["pi"][0], 3.5 / 5.5)
        # PUNC has C_out=0 -> smoothed row A[1, :] must be uniform 1/3
        np.testing.assert_allclose(params["A"][1], [1 / 3, 1 / 3, 1 / 3])
        # B(N, <UNK>) = (1 + 0.5) / (3 + 0.5 * 4) = 1.5 / 5.0 = 0.3
        self.assertAlmostEqual(params["B"][0, unk_idx], 0.3)

    def test_hand_counts_k2(self):
        # With k=2, all words have freq <= 2 -> |V|=0, only <UNK> at idx 0
        vocab, word_to_idx, unk_idx, _ = build_vocab(self.toy_sentences, k=2)
        self.assertEqual(vocab, [])
        self.assertEqual(unk_idx, 0)
        counts = count_hmm_events(self.toy_sentences, self.tags, word_to_idx, unk_idx)
        np.testing.assert_array_equal(counts["c_emit"], [[3], [3], [3]])

    def test_save_and_cli_reload_equivalence(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            train_path = os.path.join(tmpdir, "train.jsonl")
            val_path = os.path.join(tmpdir, "val.jsonl")
            model_dir = os.path.join(tmpdir, "model")

            with open(train_path, "w", encoding="utf-8") as f:
                for s in self.toy_sentences:
                    f.write(json.dumps(s, ensure_ascii=False) + "\n")
            with open(val_path, "w", encoding="utf-8") as f:
                f.write(json.dumps(self.toy_sentences[0], ensure_ascii=False) + "\n")

            grid_rows, bundle, _ = run_validation_grid(
                train_sentences=self.toy_sentences,
                val_sentences=[self.toy_sentences[0]],
                tags=self.tags,
                k_grid=[1, 2],
                alpha_grid=[1.0, 0.1, 0.01],
                decode_fn=_fallback_viterbi_decode,
            )
            self.assertEqual(len(grid_rows), 6)
            self.assertEqual(sum(1 for r in grid_rows if r["selected"]), 1)

            save_model_artifacts(model_dir, bundle, train_path, val_path)
            reloaded = load_model(model_dir)
            in_mem = build_model_dict(
                bundle["tags"], bundle["vocab"], bundle["word_to_idx"], bundle["unk_idx"], bundle["params"]
            )

            np.testing.assert_allclose(reloaded["pi"], in_mem["pi"])
            np.testing.assert_allclose(reloaded["A"], in_mem["A"])
            np.testing.assert_allclose(reloaded["B"], in_mem["B"])
            np.testing.assert_allclose(reloaded["log_B"], in_mem["log_B"])
            self.assertEqual(reloaded["vocab"], in_mem["vocab"])
            self.assertEqual(reloaded["unk_idx"], in_mem["unk_idx"])

            # Verify CLI tag_sentence flags unseen tokens as unknown while preserving words
            toks, tags, _, is_unk = tag_sentence("cat unknownword ።", reloaded, _fallback_viterbi_decode)
            self.assertEqual(toks, ["cat", "unknownword", "።"])
            self.assertEqual(len(tags), 3)
            self.assertEqual(is_unk, [False, True, False])

    def test_no_test_leakage_or_banned_imports(self):
        with open("src/train.py", "r", encoding="utf-8") as f:
            src_text = f.read()
        self.assertNotIn("test.jsonl", src_text)
        for banned in ("import nltk", "from nltk", "hmmlearn", "spacy"):
            self.assertNotIn(banned, src_text)

    def test_file_sha256_normalizes_crlf(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            crlf = os.path.join(tmpdir, "a.jsonl")
            lf = os.path.join(tmpdir, "b.jsonl")
            with open(crlf, "wb") as f:
                f.write(b'{"a": 1}\r\n{"b": 2}\r\n')
            with open(lf, "wb") as f:
                f.write(b'{"a": 1}\n{"b": 2}\n')
            self.assertEqual(file_sha256(crlf), file_sha256(lf))

    def test_real_train_invariants_if_present(self):
        train_path = "data/processed/train.jsonl"
        if not os.path.exists(train_path):
            self.skipTest("Processed train.jsonl not present.")
        train_sents = load_sentences_jsonl(train_path)
        tags = extract_tag_inventory(train_sents)
        self.assertEqual(len(tags), 31)
        vocab, word_to_idx, unk_idx, _ = build_vocab(train_sents, k=1)
        counts = count_hmm_events(train_sents, tags, word_to_idx, unk_idx)
        self.assertEqual(int(counts["c_start"].sum()), 6417)
        self.assertEqual(int(counts["total_tokens"]), 158774)
        self.assertEqual(int(counts["c_out"].sum()), 158774 - 6417)


if __name__ == "__main__":
    unittest.main()
