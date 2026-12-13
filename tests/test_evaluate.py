"""Person 4 checks: metric arithmetic, baseline rules and test-set protection."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from src.baseline import MostFrequentTagBaseline
from src.evaluate import compute_metrics, confusion_counts, file_sha256, matches_digest, record_test_run, top_confusions

# Hand-labelled example. X never occurs and is never predicted.
LABELS = ["ADJ", "N", "V", "X"]
GOLD = ["N", "N", "N", "V", "V", "ADJ"]
PRED = ["N", "N", "V", "V", "N", "N"]
UNKNOWN = [False, False, True, False, True, True]


class MetricTests(unittest.TestCase):
    def setUp(self):
        self.m = compute_metrics(GOLD, PRED, UNKNOWN, LABELS)
        self.tags = {row["tag"]: row for row in self.m["per_tag"]}

    def test_accuracy_overall_known_unknown(self):
        self.assertAlmostEqual(self.m["overall"]["accuracy"], 3 / 6)
        self.assertEqual(self.m["known"], {"tokens": 3, "correct": 3, "accuracy": 1.0})
        self.assertEqual(self.m["unknown"], {"tokens": 3, "correct": 0, "accuracy": 0.0})

    def test_per_tag_scores_match_hand_calculation(self):
        # N: TP=2, FP=2, FN=1.  V: TP=1, FP=1, FN=1.
        self.assertAlmostEqual(self.tags["N"]["precision"], 2 / 4)
        self.assertAlmostEqual(self.tags["N"]["recall"], 2 / 3)
        self.assertAlmostEqual(self.tags["N"]["f1"], 4 / 7)
        self.assertAlmostEqual(self.tags["V"]["f1"], 1 / 2)
        self.assertEqual((self.tags["ADJ"]["f1"], self.tags["X"]["f1"]), (0.0, 0.0))

    def test_averages(self):
        self.assertAlmostEqual(self.m["macro_f1"], (4 / 7 + 1 / 2) / 4)
        self.assertAlmostEqual(self.m["macro_f1_present_tags"], (4 / 7 + 1 / 2) / 3)
        self.assertAlmostEqual(self.m["weighted_f1"], (3 * 4 / 7 + 2 * 1 / 2) / 6)

    def test_confusion_rows_are_gold_and_ranking_uses_raw_counts(self):
        matrix = confusion_counts(GOLD, PRED, LABELS)
        self.assertEqual(matrix, [[0, 1, 0, 0], [0, 2, 1, 0], [0, 1, 1, 0], [0, 0, 0, 0]])
        # 5 of 100 N tokens outranks 2 of 2 ADJ tokens.
        ranked = top_confusions([[0, 2, 0], [0, 95, 5], [0, 0, 1]], ["ADJ", "N", "V"])
        self.assertEqual([(r["gold_tag"], r["predicted_tag"], r["count"]) for r in ranked],
                         [("N", "V", 5), ("ADJ", "N", 2)])

    def test_empty_group_and_invalid_input(self):
        self.assertIsNone(compute_metrics(["N"], ["N"], [False], LABELS)["unknown"]["accuracy"])
        with self.assertRaises(ValueError):
            confusion_counts(["N"], ["N", "V"], LABELS)
        with self.assertRaises(ValueError):
            confusion_counts(["N"], ["OTHER"], LABELS)

    def test_matches_scikit_learn(self):
        try:
            from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
        except ImportError:
            self.skipTest("scikit-learn is not installed")
        p, r, f, s = precision_recall_fscore_support(GOLD, PRED, labels=LABELS, zero_division=0)
        for i, row in enumerate(self.m["per_tag"]):
            self.assertAlmostEqual(row["precision"], p[i])
            self.assertAlmostEqual(row["recall"], r[i])
            self.assertAlmostEqual(row["f1"], f[i])
            self.assertEqual(row["support"], s[i])
        self.assertEqual(self.m["confusion"], confusion_matrix(GOLD, PRED, labels=LABELS).tolist())
        for average in ("macro", "weighted"):
            expected = precision_recall_fscore_support(GOLD, PRED, labels=LABELS, average=average, zero_division=0)[2]
            self.assertAlmostEqual(self.m[f"{average}_f1"], expected)


class BaselineTests(unittest.TestCase):
    TRAIN = [{"words": ["a", "a", "a", "b", "b", "rare"], "tags": ["V", "V", "N", "N", "V", "V"]},
             {"words": ["c", "c", "c"], "tags": ["N", "N", "N"]}]

    def test_known_unknown_and_ties(self):
        baseline = MostFrequentTagBaseline.train(self.TRAIN, {"a", "b", "c"})
        self.assertEqual(baseline.default_tag, "N")              # N=5, V=4
        # b is tied N/V, so the more frequent tag overall wins. "rare" was seen
        # as V but is outside V, so it is unknown here exactly as in the HMM.
        self.assertEqual(baseline.predict(["a", "b", "rare", "new"]), ["V", "N", "N", "N"])

    def test_vocabulary_must_come_from_training(self):
        with self.assertRaises(ValueError):
            MostFrequentTagBaseline.train(self.TRAIN, {"a", "never-seen"})


class ChecksumTests(unittest.TestCase):
    def test_line_endings_are_ignored_but_content_is_not(self):
        with tempfile.TemporaryDirectory() as folder:
            windows, unix = Path(folder) / "a.json", Path(folder) / "b.json"
            windows.write_bytes(b"{\r\n}\r\n")
            unix.write_bytes(b"{\n}\n")
            self.assertEqual(file_sha256(windows), file_sha256(unix))
            for path in (windows, unix):
                for recorded in (windows, unix):
                    self.assertTrue(matches_digest(path, hashlib.sha256(recorded.read_bytes()).hexdigest()))
                self.assertFalse(matches_digest(path, hashlib.sha256(b"{1}").hexdigest()))


class TestSetProtection(unittest.TestCase):
    ROWS = [{"sentence_id": "s1", "token_index": 0, "hmm_tag": "N", "baseline_tag": "N"}]
    RESULTS = {"HMM": {"overall": {"accuracy": 1.0}, "macro_f1": 1.0}}

    def test_second_run_must_be_identical(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "test_run.json"
            self.assertIn("first", record_test_run(path, {"k": 1}, self.ROWS, self.RESULTS))
            before = json.loads(path.read_text(encoding="utf-8"))
            self.assertIn("verified", record_test_run(path, {"k": 1}, self.ROWS, self.RESULTS))
            with self.assertRaises(SystemExit):
                record_test_run(path, {"k": 2}, self.ROWS, self.RESULTS)
            with self.assertRaises(SystemExit):
                record_test_run(path, {"k": 1}, [{**self.ROWS[0], "hmm_tag": "V"}], self.RESULTS)
            self.assertEqual(before, json.loads(path.read_text(encoding="utf-8")))


if __name__ == "__main__":
    unittest.main()
